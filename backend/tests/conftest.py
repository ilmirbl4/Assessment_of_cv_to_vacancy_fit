"""Disposable PostgreSQL, deterministic inference and test mail fixtures."""

import json
import os
import re
import shutil
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from time import monotonic, sleep
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import asyncpg
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.domain.clock import ManualClock
from app.domain.models import RequirementType, VacancyRequirement
from app.ml.factory import MlComponents
from app.ml.fragments import RuleResumeSegmenter
from app.monitoring.service import Monitoring
from tests.data import ADMIN, EMAIL, NOW, PASSWORD, catalog, docx

ROOT = Path(__file__).resolve().parents[2]
API = "/api/v1"


class Mailbox:
    """Collect outgoing messages in memory and hand links to the intended test."""

    def __init__(self):
        self.messages = Queue()

    def link(self, email, path):
        try:
            to, _, body = self.messages.get(timeout=5)
        except Empty:
            pytest.fail("Письмо не поступило в тестовый ящик")
        assert to == email
        link = re.search(r"https?://[^\s]+", body).group().rstrip(".")
        assert urlsplit(link).path == path
        return link

    def token(self, email, path):
        return parse_qs(urlsplit(self.link(email, path)).query)["token"][0]

    def send(self, to, subject, text):
        self.messages.put((to, subject, text))


class Encoder:
    version = "synthetic-encoder-v1"
    dim = 3

    def encode(self, texts):
        return [(1.0, 0.0, 0.0) for _ in texts]


class Extractor:
    version = "synthetic-extractor-v1"

    def extract(self, vacancy):
        requirements = []
        cursor = 0
        for part in vacancy.requirements.split(";"):
            text = part.lstrip("- ").strip()
            if text:
                start = cursor + part.index(text)
                requirements.append(
                    VacancyRequirement(RequirementType.HARD_SKILL, text, "requirements", start, start + len(text))
                )
            cursor += len(part) + 1
        return requirements

    def extract_many(self, vacancies):
        return [self.extract(vacancy) for vacancy in vacancies]


class Scorer:
    version = "synthetic-scorer-v1"

    def score(self, pairs):
        scores = {"Python": 0.9, "SQL": 0.6}
        return [scores.get(requirement, 0.1) if requirement in phrase else 0.1 for requirement, phrase in pairs]


@pytest.fixture(scope="session")
def postgres(tmp_path_factory):
    """Start an unprivileged cluster on a unique loopback port and remove it."""
    pg_bin = Path(os.environ.get("CVFIT_PG_BIN", "/usr/lib/postgresql/16/bin"))
    for name in ("initdb", "pg_ctl", "createdb", "dropdb"):
        if not (pg_bin / name).is_file():
            pytest.skip(f"Не найден {pg_bin / name}; задайте CVFIT_PG_BIN")
    if port := os.environ.get("CVFIT_TEST_PG_PORT"):
        # A disposable loopback PG with pgvector and the cvfit test role.
        yield pg_bin, int(port)
        return
    work = tmp_path_factory.mktemp("postgres")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [str(pg_bin / "pg_ctl"), "-D", str(work / "data")]
    subprocess.run(
        [pg_bin / "initdb", "-D", work / "data", "-U", "cvfit", "-A", "trust", "--no-locale", "-E", "UTF8"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [*command, "-l", str(work / "postgres.log"), "-o", f"-h 127.0.0.1 -p {port} -k {work}", "-w", "start"],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        yield pg_bin, port
    finally:
        subprocess.run([*command, "-m", "fast", "-w", "stop"], check=True, capture_output=True)
        shutil.rmtree(work / "data")


@pytest.fixture
def database(postgres):
    """Allocate a fresh DB and reclaim it after FastAPI shuts down."""
    pg_bin, port = postgres
    name = f"test_{uuid4().hex}"
    args = ["-h", "127.0.0.1", "-p", str(port), "-U", "cvfit"]
    subprocess.run([pg_bin / "createdb", *args, name], check=True)
    try:
        yield pg_bin, port, name
    finally:
        subprocess.run([pg_bin / "dropdb", *args, name], check=True)


async def prepare_test_reference(self, _job, *, publish_progress=True):
    """Install 40 known reference features. Subsequent drift calculations remain real."""
    import numpy as np

    self.manifest = {"snapshot_utc": "2026-11-30T00:00:00Z"}
    self.centroid = np.asarray([1.0, 0.0, 0.0])
    self.vocabulary = {"python", "sql", "kubernetes"}
    await self._store_reference_batch(
        [
            (
                f"ref-{n:03}",
                str(n),
                {
                    "category": "Информационные технологии",
                    "skills": sorted(self.vocabulary),
                    "skills_count": 3,
                    "embedding": [1.0, 0.0, 0.0],
                },
            )
            for n in range(40)
        ]
    )


@dataclass
class Stand:
    client: TestClient
    app: object
    mail: Mailbox
    clock: ManualClock
    settings: Settings
    db: tuple

    def sql(self, query, *args, method="fetchval"):
        async def execute():
            pool = self.app.state.container.database.pool
            return await getattr(pool, method)(query, *args)

        return self.client.portal.call(execute)

    def use_vacancies(self, count):
        """Activate v001..v<count> and leave an inactive best match (v102)."""
        self.sql(
            """UPDATE vacancy SET is_active=substring(source_id from 2)::int <= $1,
            closed_at=CASE WHEN substring(source_id from 2)::int <= $1 THEN NULL ELSE $2::timestamptz END""",
            count,
            self.clock.now(),
            method="execute",
        )


def eventually(read, expected, timeout=15):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        actual = read()
        if expected(actual):
            return actual
        sleep(0.05)
    pytest.fail("Ожидаемое состояние не достигнуто за отведённое время")


@pytest.fixture
def make_stand(database, tmp_path, monkeypatch):
    """Build the real FastAPI app with test-only boundaries explicitly supplied."""
    from contextlib import contextmanager

    monkeypatch.setenv("DB_MODE", "managed")
    monkeypatch.setenv("POSTGRES_HOST", "db")
    monkeypatch.setenv("APP_ENV", "test")
    from app.main import create_app

    @contextmanager
    def open_stand(*, real_ml=False, overrides=None, source=None, base_url="http://testserver", test_ml=None):
        _, port, name = database
        initial = tmp_path / "initial.json"
        initial.write_text(json.dumps({"vacancies": catalog()}, ensure_ascii=False))
        incoming = tmp_path / "incoming"
        incoming.mkdir(exist_ok=True)
        reference = tmp_path / "reference"
        reference.mkdir(exist_ok=True)
        (reference / "manifest.json").write_text('{"reference_id": "synthetic-v1"}')
        settings = Settings(
            _env_file=None,
            app_env="test",
            db_mode="external",
            postgres_host="127.0.0.1",
            postgres_port=port,
            postgres_user="cvfit",
            postgres_db=name,
            postgres_password="",
            cookie_secure=False,
            public_base_url=base_url,
            log_level="WARNING",
            admin_email=ADMIN,
            admin_password=PASSWORD,
            collector_enabled=False,
            collector_source="json",
            initial_vacancies_path=str(initial),
            incremental_vacancies_dir=str(incoming),
            monitoring_reference_path=str(reference),
            monitoring_score_reference="",
            monitoring_resume_reference="",
            monitoring_favorite_reference="",
            monitoring_min_samples=10,
            ml_embedding_dim=768 if real_ml else 3,
            ml_ner_path=str(ROOT / "models/gliner-n13"),
            ml_ner_python=os.environ.get("CVFIT_NER_PYTHON", str(ROOT / "backend/.venv-ner/bin/python")),
            ml_ner_max_tokens=None,
            ml_ner_overlap=None,
            ml_ner_batch_size=1,
            ml_bi_encoder_path=str(ROOT / "models/user2-base"),
            ml_e4_path=str(ROOT / "models/e4-coverage"),
            ml_cross_encoder_path=str(ROOT / "models/mmarco-mMiniLMv2-L12-H384-v1"),
            ml_manifest_path=str(ROOT / "models/manifest.json"),
        ).model_copy(update=overrides or {})
        mail = Mailbox()

        async def check_extension():
            conn = await asyncpg.connect(settings.database_url)
            try:
                return await conn.fetchval("SELECT default_version FROM pg_available_extensions WHERE name='vector'")
            finally:
                await conn.close()

        import asyncio

        if not asyncio.run(check_extension()):
            pytest.skip("В тестовом PostgreSQL отсутствует расширение pgvector")
        clock = ManualClock(NOW)
        if real_ml:

            async def no_reference(self, _job, *, publish_progress=True):
                self.manifest = {"snapshot_utc": "2026-11-30T00:00:00Z"}

            monkeypatch.setattr(Monitoring, "prepare_reference", no_reference)
        else:
            monkeypatch.setattr(Monitoring, "prepare_reference", prepare_test_reference)
        ml = None if real_ml else (test_ml or MlComponents(Extractor(), RuleResumeSegmenter(), Encoder(), Scorer()))
        app = create_app(settings, ml=ml, sender=mail, clock=clock, client_factory=source)
        with TestClient(app, base_url=base_url) as client:
            stop = monotonic() + (600 if real_ml else 25)
            while monotonic() < stop:
                state = client.get(API + "/status").json()
                assert not state["error"], state["error"]
                if state["matching_ready"]:
                    break
                sleep(0.05)
            else:
                pytest.fail(f"Приложение не готово, фаза: {state['phase']}")
            yield Stand(client, app, mail, clock, settings, database)

    return open_stand


@pytest.fixture
def stand(make_stand):
    with make_stand() as running:
        running.use_vacancies(11)
        yield running


def register_payload(client, email=EMAIL, password=PASSWORD, accepted=True):
    return {
        "email": email,
        "password": password,
        "consent_accepted": accepted,
        "consent_version": client.get(API + "/consent/current").json()["version"],
    }


def create_seeker(stand, email=EMAIL, password=PASSWORD):
    assert (
        stand.client.post(API + "/auth/register", json=register_payload(stand.client, email, password)).status_code
        == 201
    )
    token = stand.mail.token(email, "/confirm-email")
    assert stand.client.post(API + "/auth/confirm-email", json={"token": token}).status_code == 200


def login(client, email=EMAIL, password=PASSWORD):
    response = client.post(API + "/auth/login", json={"email": email, "password": password})
    assert response.status_code == 200
    return response.json()


def upload_ready(client, name="resume.docx", content=None, timeout=15):
    response = client.put(API + "/resume", files={"file": (name, docx() if content is None else content)})
    assert response.status_code in {200, 202}
    return eventually(
        lambda: client.get(API + "/resume").json(),
        lambda value: value.get("file_name") == name and value.get("status") == "ready",
        timeout,
    )


@pytest.fixture
def seeker(stand):
    create_seeker(stand)
    login(stand.client)
    return stand


@pytest.fixture
def ready(seeker):
    upload_ready(seeker.client)
    return seeker
