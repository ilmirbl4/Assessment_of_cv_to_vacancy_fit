"""Operations checks with synthetic upstream, metrics and disposable backups."""

import json
import os
import subprocess
from datetime import timedelta
from pathlib import Path
from time import monotonic
from uuid import uuid4
from zoneinfo import ZoneInfo

import asyncpg
import httpx
import pytest

from app.collector.client import ApiClient
from app.domain.models import RunMode
from tests.conftest import API, ROOT, create_seeker, eventually, login, upload_ready
from tests.data import ADMIN, NOW, vacancy

pytestmark = pytest.mark.integration
DASH = API + "/admin/"


def run_api_collection(stand, full=False):
    controller = stand.app.state.container.controller

    async def execute():
        run_id = await controller.start(full=full)
        return run_id, await controller.current

    return stand.client.portal.call(execute)


def test_COL_09_incremental_retry_and_closure(make_stand, record_property):
    old_modified = "2026-11-30T12:00:00+0300"
    new_modified = "2026-12-01T04:30:00+0300"
    upstream = [vacancy(1, prefix="src", date_modify=old_modified), vacancy(2, prefix="src")]
    requests = []
    down = False

    def serve(request):
        params = request.url.params
        requests.append(dict(params))
        if down:
            return httpx.Response(503)
        selected = upstream if params.get("industry", "Sales") == "Sales" else []
        if params.get("modifiedFrom"):
            selected = [raw for raw in selected if raw["date_modify"] == new_modified]
        return httpx.Response(
            200,
            json={
                "meta": {"total": len(selected)},
                "results": {"vacancies": [{"vacancy": raw} for raw in selected[: int(params["limit"])]]},
            },
        )

    def client():
        return ApiClient(
            "https://source.example.test", transport=httpx.MockTransport(serve), max_attempts=2, sleep=lambda _: None
        )

    with make_stand(overrides={"collector_source": "api", "collector_workers": 1}, source=client) as stand:
        create_seeker(stand)
        login(stand.client)
        upload_ready(stand.client)
        initial = stand.sql("SELECT array_agg(title ORDER BY source_id) FROM vacancy")
        assert len(initial) == 2
        stand.clock.advance(hours=1)
        down = True
        failed_id, ok = run_api_collection(stand)
        assert not ok
        assert stand.sql("SELECT status::text FROM ingestion_run WHERE id=$1", failed_id) == "failed"
        assert stand.sql("SELECT array_agg(title ORDER BY source_id) FROM vacancy") == initial
        match = stand.client.post(API + "/matching/runs", json={"filters": {}})
        assert match.status_code == 201 and match.json()["total"] == 2

        down = False
        requests.clear()
        stand.clock.advance(hours=1)
        upstream[:] = [
            vacancy(1, prefix="src", date_modify=new_modified, **{"job-name": "Обновлённая вакансия"}),
            vacancy(2, prefix="src"),
            vacancy(3, prefix="src", date_modify=new_modified),
        ]
        recovered_id, ok = run_api_collection(stand)
        assert ok
        state = stand.sql(
            "SELECT modified_from,inserted,updated,received FROM ingestion_run WHERE id=$1",
            recovered_id,
            method="fetchrow",
        )
        assert tuple(state.values()) == (NOW - timedelta(minutes=10), 1, 1, 2)
        assert {req["modifiedFrom"] for req in requests} == {"2026-11-30T23:50:00Z"}
        assert stand.sql("SELECT count(*) FROM vacancy") == 3
        assert stand.sql("SELECT title FROM vacancy WHERE source_id='src001'") == "Обновлённая вакансия"
        assert stand.sql("SELECT count(*) FROM vacancy WHERE model_version IS NOT NULL") == 3
        assert stand.sql("SELECT count(*) FROM vacancy_requirement") == 9

        taken_down = stand.clock.now()
        upstream.pop(1)
        assert stand.client.post(API + "/favorites", json={"vacancy_id": "src002"}).status_code == 201
        stand.clock.advance(hours=24)
        closed_id, ok = run_api_collection(stand, full=True)
        assert ok
        assert stand.sql("SELECT closed_at FROM vacancy WHERE source_id='src002'") - taken_down == timedelta(hours=24)
        record_property("simulated_hours_until_exclusion", 24)
        current = stand.client.post(API + "/matching/runs", json={"filters": {}}).json()
        assert {item["id"] for item in current["items"]} == {"src001", "src003"}
        assert stand.client.get(API + "/favorites").json()[0]["is_active"] is False
        assert stand.client.post(API + "/auth/logout").status_code == 204
        login(stand.client, ADMIN)
        dashboard = stand.client.get(DASH + "collection").json()
        runs = {run["id"]: run for run in dashboard["runs"]}
        assert dashboard["active_vacancies_total"] == 2
        assert runs[closed_id]["deactivated_count"] == 1
        assert runs[recovered_id]["new_count"] == 1 and runs[recovered_id]["updated_count"] == 1
        assert runs[failed_id]["error_count"] == 1
        assert all(run["finished_at"] for run in runs.values())


def test_capped_initial_collection_keeps_source_checkpoint(make_stand, tmp_path):
    source = tmp_path / "snapshot.json"
    source.write_text(json.dumps({"vacancies": [vacancy(n, prefix="cap") for n in range(1, 5)]}))
    settings = {
        "initial_vacancies_path": str(source),
        "initial_vacancies_limit": 3,
        "collector_batch_size": 2,
        "monitoring_defer_reference": True,
    }
    with make_stand(overrides=settings) as stand:
        status = stand.client.get(API + "/status").json()
        assert (status["phase"], status["matching_ready"], status["progress"], status["total"]) == ("ready", True, 3, 3)
        assert stand.sql("SELECT count(*) FROM vacancy WHERE is_active") == 3
        assert stand.sql("SELECT cursor FROM source_batch WHERE NOT complete") == 3
        (Path(stand.settings.incremental_vacancies_dir) / source.name).write_bytes(source.read_bytes())
        assert run_api_collection(stand)[1]
        assert stand.sql("SELECT cursor FROM source_batch WHERE complete") == 4
        assert stand.sql("SELECT count(*) FROM vacancy WHERE is_active") == 4


def test_COL_10_recover_interrupted_json_and_repeat(stand, monkeypatch):
    folder = Path(stand.settings.incremental_vacancies_dir)
    (folder / "test.json").write_text(
        json.dumps(
            {
                "vacancies": [vacancy(1, prefix="ch"), vacancy(2, prefix="ch"), vacancy(3, prefix="ch")],
            }
        )
    )
    stand.settings.collector_batch_size = 1
    ingestor = stand.app.state.container.ingestor
    original = ingestor.ingest

    async def interrupted(batch, *args):
        if batch[0]["id"] == "ch002":
            raise RuntimeError("controlled interruption")
        return await original(batch, *args)

    monkeypatch.setattr(ingestor, "ingest", interrupted)
    _, ok = run_api_collection(stand)
    assert not ok
    assert stand.sql("SELECT cursor FROM source_batch WHERE file_name='test.json'") == 1
    assert stand.sql("SELECT count(*) FROM vacancy WHERE source_id LIKE 'ch%'") == 1
    monkeypatch.setattr(ingestor, "ingest", original)
    assert run_api_collection(stand)[1]
    assert run_api_collection(stand)[1]
    assert stand.sql("SELECT count(*) FROM vacancy WHERE source_id LIKE 'ch%'") == 3
    assert stand.sql("SELECT cursor FROM source_batch WHERE file_name='test.json' AND complete") == 3
    assert stand.sql("SELECT count(*) FROM source_batch WHERE file_name='test.json'") == 1


def test_COL_11_running_status_recovered_on_restart(stand):
    container = stand.app.state.container

    async def simulate_restart():
        run = await container.repos.collection_runs.get_running()
        assert run is None
        await container.collection.recover()

    run_id = uuid4()
    stand.sql(
        "INSERT INTO ingestion_run(id,mode,snapshot_at,started_at) VALUES($1,$2,$3,$3)",
        run_id,
        RunMode.INCREMENTAL.value,
        NOW,
        method="execute",
    )

    async def recover():
        assert (await container.repos.collection_runs.get_running()).id == str(run_id)
        await container.collection.recover()

    stand.client.portal.call(recover)
    stand.client.portal.call(simulate_restart)
    row = stand.sql(
        "SELECT status::text,finished_at,error_message FROM ingestion_run WHERE id=$1", run_id, method="fetchrow"
    )
    assert row["status"] == "failed" and row["finished_at"] == NOW and row["error_message"]


def test_COL_12_duplicate_upstream_page_is_incomplete():
    from app.collector.crawler import Crawler

    items = [vacancy(n) for n in range(1, 101)]
    saved = []

    def serve(request):
        params = request.url.params
        selected = items[:1] if params["limit"] == "1" or params["offset"] == "1" else items
        return httpx.Response(
            200,
            json={
                "meta": {"total": 101},
                "results": {
                    "vacancies": [{"vacancy": raw} for raw in selected],
                },
            },
        )

    client = ApiClient("https://source.example.test", transport=httpx.MockTransport(serve))
    try:
        result = Crawler(client, ["Sales"], [], saved.extend, workers=1).run(NOW)
    finally:
        client.close()
    assert not result.complete and result.failed
    assert len({row["id"] for row in saved}) == len(saved) == 100


def test_ADM_01_speed_and_journal_30_day_boundary(stand):
    login(stand.client, ADMIN)
    border = NOW - timedelta(days=30)
    for at, duration in [(border, 100), (border + timedelta(seconds=1), 300), (border - timedelta(seconds=1), 500)]:
        stand.sql("INSERT INTO matching_event VALUES($1,$2,$3,0)", uuid4(), at, duration, method="execute")
        stand.sql(
            "INSERT INTO ingestion_run(id,mode,snapshot_at,started_at) VALUES($1,'incremental',$2,$2)",
            uuid4(),
            at,
            method="execute",
        )
    days = stand.client.get(DASH + "matching-speed").json()["days"]
    assert days == [{"date": str(border.date()), "count": 2, "avg_ms": 200.0, "p95_ms": 290.0}]
    collection = stand.client.get(DASH + "collection").json()
    assert collection["active_vacancies_total"] == 11
    assert len(collection["runs"]) == 3
    assert stand.client.post(DASH + "collection/runs").status_code == 202


@pytest.mark.parametrize("shifted", [False, True], ids=["MON-05-control", "MON-06-shift"])
def test_input_drift(stand, shifted, record_property):
    container = stand.app.state.container
    monitor = container.monitoring
    batch = stand.sql("SELECT id FROM ingestion_run LIMIT 1")
    stand.sql("DELETE FROM feature_observation", method="execute")
    category = "Новая профессия" if shifted else "Информационные технологии"
    skills = ["новый навык"] if shifted else ["python", "sql", "kubernetes"]
    data = {
        "category": category,
        "skills": skills,
        "skills_count": len(skills),
        "embedding": [0.0, 1.0, 0.0] if shifted else [1.0, 0.0, 0.0],
    }
    for order in range(40):
        key = f"current-{order:03}"
        stand.sql(
            "INSERT INTO feature_observation VALUES($1,$1,$1,$2,$3,$4,$5,$6)",
            key,
            monitor.feature_id,
            monitor.reference_id,
            batch,
            NOW,
            data,
            method="execute",
        )
    login(stand.client, ADMIN)
    response = stand.client.get(DASH + "drift", params={"from": "2026-12-01", "to": "2026-12-01", "batch": str(batch)})
    assert response.status_code == 200
    result = response.json()
    assert result["current_size"] == result["reference_size"] == 40
    assert result["batch_id"] == str(batch)
    assert result["psi_threshold"] == 0.2
    inputs = {i["key"]: i for i in result["indicators"] if i["entity"] == "vacancies"}
    assert set(inputs) == {"skills_per_vacancy", "professional_area", "vacancy_embeddings", "unknown_skills"}
    assert all(i["status"] == "ready" for i in inputs.values())
    observed = {key: info["psi"] for key, info in inputs.items()}
    for key, value in observed.items():
        record_property(key, value)
    auc = result["adversarial"]["roc_auc"]
    record_property("roc_auc", auc)
    assert auc == pytest.approx(1.0 if shifted else 0.5)
    assert result["adversarial"]["roc_auc_threshold"] == 0.6
    assert len(result["adversarial"]["top_features"]) <= 5
    assert observed["professional_area"] > 0.2 if shifted else set(observed.values()) == {0.0}
    assert result["model_scores"]["status"] == "reference_missing"
    assert result["model_scores"]["reason"]
    assert result["favorite_rate"]["status"] == "reference_missing"
    assert next(i for i in result["indicators"] if i["entity"] == "resumes")["status"] == "reference_missing"
    assert stand.client.get(DASH + "drift", params={"from": "2026-12-02", "to": "2026-12-01"}).status_code == 422


@pytest.mark.parametrize(
    ("case", "count", "expected"),
    [
        ("foreign", 10, "reference_incompatible"),
        ("compatible", 9, "insufficient_data"),
        ("compatible", 10, "ready"),
    ],
    ids=["MON-07-incompatible", "MON-08-small", "MON-09-ks"],
)
def test_score_reference_states(stand, tmp_path, case, count, expected, record_property):
    pipeline = stand.app.state.container.pipeline_id
    target = tmp_path / "scores.json"
    target.write_text(
        json.dumps(
            {
                "reference_id": "scores-fixture",
                "provenance": "synthetic",
                "pipeline_id": pipeline if case == "compatible" else "other-pipeline",
                "scores": [0.0] * 10,
            }
        )
    )
    stand.settings.monitoring_score_reference = str(target)
    for _ in range(count):
        run = uuid4()
        stand.sql("INSERT INTO matching_event VALUES($1,$2,100,1,$3)", run, NOW, pipeline, method="execute")
        stand.sql("INSERT INTO score_observation VALUES($1,$2,1.0)", run, pipeline, method="execute")
    login(stand.client, ADMIN)
    scores = stand.client.get(DASH + "drift").json()["model_scores"]
    assert scores["status"] == expected and scores["alpha"] == 0.05
    if expected == "ready":
        assert scores["statistic"] == 1.0
        # Exact two-sided p for complete separation of two groups of size 10.
        assert scores["p_value"] == pytest.approx(2 / 184_756)
        record_property("p_value", scores["p_value"])
    else:
        assert scores["reason"] and scores["p_value"] is None


def test_MON_10_favorite_matured_cohort(stand, tmp_path):
    pipeline = stand.app.state.container.pipeline_id
    target = tmp_path / "feedback.json"
    target.write_text(
        json.dumps(
            {
                "reference_id": "favorites-fixture",
                "provenance": "synthetic",
                "pipeline_id": pipeline,
                "runs": 20,
                "runs_with_favorite": 11,
            }
        )
    )
    stand.settings.monitoring_favorite_reference = str(target)
    # The dashboard compares maturity with PostgreSQL's clock, so anchor the cohort there.
    database_now = stand.sql("SELECT now()")
    stand.clock.advance(seconds=(database_now - stand.clock.now()).total_seconds())
    at = database_now - timedelta(days=3)
    for offset in range(3):
        run = uuid4()
        start = at if offset < 2 else database_now
        stand.sql("INSERT INTO matching_event VALUES($1,$2,100,1,$3)", run, start, pipeline, method="execute")
        stand.sql(
            "INSERT INTO favorite_from_run_event VALUES($1,$2)",
            run,
            start + timedelta(hours=24, seconds=offset),
            method="execute",
        )
    login(stand.client, ADMIN)
    data = stand.client.get(DASH + "drift").json()["favorite_rate"]
    assert data["status"] == "ready"
    assert data["reference_share"] == 0.55 and data["max_drop"] == 0.05
    local_date = at.astimezone(ZoneInfo(stand.settings.app_timezone)).date()
    assert data["days"] == [{"date": str(local_date), "runs": 2, "runs_with_favorite": 1, "share": 0.5}]


def test_BAK_01_rotate_and_restore(ready, tmp_path, record_property):
    pg_bin, port, db_name = ready.db
    bin_path = tmp_path / "bin"
    bin_path.mkdir()
    # Represent eight successive UTC dates without changing the host clock.
    fake_date = bin_path / "date"
    fake_date.write_text(
        '#!/bin/sh\ncase "$*" in\n  "-u +%Y%m%dT%H%M%SZ") echo "${CVFIT_BACKUP_DAY}T030000Z";;\n'
        '  "+%F") echo "${CVFIT_BACKUP_DAY}";;\n  *) exec /usr/bin/date "$@";;\nesac\n'
    )
    fake_date.chmod(0o700)
    archives = tmp_path / "archives"
    env = {
        **os.environ,
        "PATH": f"{bin_path}:{pg_bin}:{os.environ['PATH']}",
        "POSTGRES_HOST": "127.0.0.1",
        "POSTGRES_PORT": str(port),
        "POSTGRES_DB": db_name,
        "POSTGRES_USER": "cvfit",
        "POSTGRES_PASSWORD": "",
        "BACKUP_DIR": str(archives),
        "BACKUP_RETENTION": "7",
        "BACKUP_TIMEZONE": "Europe/Moscow",
    }
    for day in range(1, 9):
        env["CVFIT_BACKUP_DAY"] = f"202612{day:02}"
        subprocess.run(["sh", ROOT / "deploy/backup.sh", "once"], env=env, check=True, capture_output=True)
    copies = sorted(archives.glob("*.dump"))
    assert [file.name for file in copies] == [f"202612{day:02}T030000Z.dump" for day in range(2, 9)]
    assert len(list(archives.glob("*.dump.*"))) == 14
    target = f"restored_{uuid4().hex}"
    start = monotonic()
    try:
        subprocess.run(["sh", ROOT / "deploy/restore.sh", copies[-1], target], env=env, check=True, capture_output=True)

        import asyncio

        async def verify():
            conn = await asyncpg.connect(host="127.0.0.1", port=port, user="cvfit", database=target)
            try:
                return await conn.fetchrow("""
                    SELECT (SELECT count(*) FROM vacancy) AS vacancies, (SELECT count(*) FROM app_user) AS users,
                    (SELECT count(*) FROM resume_analysis a JOIN resume r ON r.id=a.resume_id
                     JOIN app_user u ON u.id=r.user_id WHERE r.file_name='resume.docx') AS linked
                """)
            finally:
                await conn.close()

        observed = asyncio.run(verify())
        assert tuple(observed.values()) == (102, 2, 1)
        elapsed = monotonic() - start
        record_property("restore_seconds_with_validation", elapsed)
        record_property("backup_bytes", copies[-1].stat().st_size)
        assert elapsed <= 2 * 60 * 60
    finally:
        subprocess.run(
            [pg_bin / "dropdb", "-h", "127.0.0.1", "-p", str(port), "-U", "cvfit", "--if-exists", target], check=True
        )


def test_COL_13_scheduler_observes_virtual_deadline(make_stand):
    with make_stand(overrides={"collector_enabled": True, "collector_tick_s": 0.02}) as stand:
        due = stand.sql("SELECT next_collection_at FROM pipeline_state")
        assert due == NOW + timedelta(hours=48)
        package = Path(stand.settings.incremental_vacancies_dir) / "scheduled.json"
        package.write_text(json.dumps({"vacancies": [vacancy(1, prefix="scheduled")]}))
        stand.clock.advance(minutes=2879)
        assert not stand.sql("SELECT EXISTS(SELECT FROM vacancy WHERE source_id='scheduled001')")
        stand.clock.advance(minutes=1)
        eventually(
            lambda: stand.sql("SELECT EXISTS(SELECT FROM vacancy WHERE source_id='scheduled001')"),
            bool,
            timeout=5,
        )
        eventually(
            lambda: stand.sql("SELECT next_collection_at FROM pipeline_state"),
            lambda value: value == due + timedelta(hours=48),
            timeout=5,
        )


def test_MON_11_compatible_resume_reference(stand, tmp_path):
    pipeline = stand.app.state.container.ml.resume_model_version
    target = tmp_path / "resume-reference.json"
    target.write_text(
        json.dumps(
            {
                "reference_id": "resume-fixture",
                "provenance": "synthetic",
                "pipeline_id": pipeline,
                "projections": [[1.0, 0.0, 0.0]] * 10,
            }
        )
    )
    stand.settings.monitoring_resume_reference = str(target)
    stand.sql(
        """INSERT INTO resume_observation(observed_at,pipeline_id,features)
        SELECT $1,$2,'{"projection":[1.0,0.0,0.0]}'::jsonb FROM generate_series(1,10)""",
        NOW,
        pipeline,
        method="execute",
    )
    login(stand.client, ADMIN)
    result = stand.client.get(DASH + "drift").json()
    indicator = next(row for row in result["indicators"] if row["key"] == "resume_embeddings")
    assert indicator["status"] == "ready"
    assert indicator["reference_size"] == indicator["current_size"] == 10
    assert indicator["psi"] == 0.0
