"""Lossless N13, coverage and PostgreSQL regression scenarios."""

import asyncio
import hashlib
import json
import re
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import asyncpg
import pytest

from app.bootstrap.rebuild import apply_staged, rebuild
from app.bootstrap.rollback import rollback
from app.collector.ingest import base_vacancy
from app.collector.normalizer import InvalidVacancyError, normalize
from app.container import build_container
from app.db.database import Database
from app.db.migrate import MIGRATIONS_DIR, migrate
from app.domain.models import Modality, RequirementType
from app.domain.ner_input import NerInput, make_text
from app.ml.factory import MlComponents, model_specs
from app.ml.fragments import RuleResumeSegmenter
from app.ml.gliner_onnx import flat_candidates, gl_windows
from app.ml.matcher import MatcherConfig, RequirementMatcher
from app.ml.ner_result import RawSpan, decode_spans, logical_requirements
from app.ml.vacancy_text import content_hash, vacancy_embedding_text
from app.repositories.errors import ConcurrentVacancyUpdateError
from app.repositories.postgres.ner_cache import PgNerCache
from app.services.vacancy_analysis import VacancyAnalysis
from tests.conftest import API, Encoder, Scorer, create_seeker, login, upload_ready
from tests.data import vacancy


def raw_spans(inp):
    result = []
    for field, index, source in (
        ("requirements_raw", None, inp.requirements_raw),
        *(("skills_raw", i, s) for i, s in enumerate(inp.skills_raw)),
    ):
        for match in re.finditer(
            r"Python|SQL|Docker|Kubernetes|опыт работы|диплом|высшее|среднее профессиональное", source
        ):
            label = {
                "опыт работы": "EXPERIENCE",
                "диплом": "CERTIFICATION",
                "высшее": "EDUCATION",
                "среднее профессиональное": "EDUCATION",
            }.get(match[0], "HARD_SKILL")
            result.append(RawSpan(field, index, match.start(), match.end(), match[0], label, 0.9))
    return result


class CountingExtractor:
    def __init__(self, version="counting-n13-v1"):
        self.version = version
        self.calls = Counter()
        self.fail_once = set()
        self.windows = 1

    def predict_raw(self, inp):
        self.calls[inp] += 1
        if inp in self.fail_once:
            self.fail_once.remove(inp)
            raise RuntimeError("fake ORT failure")
        return raw_spans(inp)


class CountingEncoder(Encoder):
    def __init__(self):
        self.calls = Counter()

    def encode(self, texts):
        self.calls.update(texts)
        return super().encode(texts)


class CountingScorer(Scorer):
    def __init__(self):
        self.calls = Counter()

    def score(self, pairs):
        self.calls.update(pairs)
        return super().score(pairs)


def fake_ml(extractor=None, encoder=None, scorer=None):
    return MlComponents(
        extractor or CountingExtractor(),
        RuleResumeSegmenter(),
        encoder or CountingEncoder(),
        scorer or CountingScorer(),
    )


def package(path, vacancies):
    path.write_text(json.dumps({"vacancies": vacancies}, ensure_ascii=False))
    return {"initial_vacancies_path": str(path)}


@pytest.mark.unit
def test_exact_input_and_coordinates():
    inp = NerInput.from_fields("  <p>Ё🧪\u00a0C++</p>\n", [{"skill": "Python"}, "", "Python"])
    raw = vacancy(1, requirements=inp.requirements_raw, skills=[*inp.skills_raw], duty="Исключить из NER")
    assert normalize({"vacancy": raw}).ner_input == inp
    text, segments = make_text(inp.requirements_raw, inp.skills_raw)
    assert text == "ТРЕБОВАНИЯ:\n  <p>Ё🧪\u00a0C++</p>\n\n\nНАВЫКИ:\n• Python\n• Python\n"
    assert [s.item_index for s in segments] == [None, 0, 2]
    assert [text[s.start : s.end] for s in segments] == [inp.requirements_raw, "Python", "Python"]
    expected = json.dumps(
        [inp.requirements_raw, list(inp.skills_raw)],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    assert inp.digest == hashlib.sha256(expected).digest()
    for other in (("PYTHON", "", "Python"), ("", "Python", "Python"), ("Python", "")):
        assert inp.digest != NerInput(inp.requirements_raw, other).digest
    assert NerInput.from_fields(None, None).empty
    assert NerInput("\r\n\u00a0", (" ",)).empty
    assert not NerInput("без опыта").empty
    for changes in ({"requirements": {}}, {"requirements": "x\0"}, {"skills": [[]]}, {"skills": ["\ud800"]}):
        with pytest.raises(InvalidVacancyError):
            normalize(vacancy(1, **changes))


@pytest.mark.unit
def test_flat_decoder_and_oversize_window():
    assert flat_candidates(
        [(0, 2, "EDUCATION", 0.4), (0, 2, "EDUCATION", 0.3), (1, 3, "LANGUAGE", 0.4), (2, 3, "LANGUAGE", 0.4)], 0.4
    ) == [
        (0, 2, "EDUCATION", 0.4),
        (2, 3, "LANGUAGE", 0.4),
    ]

    class Tok:
        model_max_length = 384

        def __call__(self, inputs, **_):
            return {"input_ids": [[0] * (16 + 2 * len(inputs[0]))]}

    model = SimpleNamespace(
        config=SimpleNamespace(max_len=256),
        data_processor=SimpleNamespace(
            words_splitter=lambda text: [(m[0], m.start(), m.end()) for m in re.finditer(r"\S+", text)],
            transformer_tokenizer=Tok(),
            prepare_inputs=lambda words, _: (words, None),
        ),
    )
    text = "C++ .NET 🧪" + " SQL" * 650
    windows = list(gl_windows(model, text, ["навык"], 384, 64))
    assert len(windows) > 3
    assert len({offset for _, offsets in windows for offset in offsets}) == 653
    assert max(len(words) for words, _ in windows) < 256
    with pytest.raises(ValueError, match="лимит"):
        list(gl_windows(model, text, ["навык"], 16, 64))


@pytest.mark.unit
def test_groups_guard_modality_and_scoring():
    inp = NerInput(
        "- Python\nPython, Python; Python basic, Python advanced\n"
        "Опыт не требуется: опыт работы\nжелательны SQL\nPython или SQL\nнужен диплом",
        ("Python", "", "Python", "SQL"),
    )
    raw = raw_spans(inp)
    groups = logical_requirements(inp, raw)
    assert groups == logical_requirements(inp, list(reversed(raw)))
    python = groups[0]
    assert [r.source_item_index for r in python.occurrences if r.source_field == "skills"] == [0, 2]
    assert len(python.occurrences) == 4
    assert sum(r.text == "Python" for r in groups) == 4
    assert next(r for r in groups if r.text == "опыт работы").modality == Modality.NOT_REQUIRED
    assert next(r for r in groups if r.text == "диплом").type == RequirementType.CERTIFICATE
    assert {r.modality for r in groups if r.text == "SQL"} == {
        Modality.REQUIRED,
        Modality.PREFERRED,
        Modality.UNSPECIFIED,
    }
    scorer = CountingScorer()
    matcher = RequirementMatcher(scorer, MatcherConfig(), Encoder())
    baseline = NerInput("Python; SQL; Docker; Kubernetes")
    repeats = NerInput(baseline.requirements_raw, ("Python", "Python", "Kubernetes", "Kubernetes"))
    before, after = [logical_requirements(doc, raw_spans(doc)) for doc in (baseline, repeats)]
    phrases = ("Python SQL Docker",)
    vectors = {text: (1.0, 0.0, 0.0) for text in (*phrases, *(r.text for r in before))}
    results = [matcher.match([("v", requirements)], phrases, vectors)[0] for requirements in (before, after)]
    assert results[0].match_percent == results[1].match_percent
    assert len(results[1].verdicts) == 4
    assert set(scorer.calls.values()) == {2}
    with pytest.raises(ValueError, match="спан"):
        decode_spans(
            [
                {
                    "field": "skills_raw",
                    "item_index": 0,
                    "start_char": 0,
                    "end_char": 6,
                    "text": "Python",
                    "label": "HARD_SKILL",
                    "score": float("nan"),
                }
            ],
            repeats,
        )


@pytest.mark.integration
def test_n13_persistent_ingest_and_api(make_stand, tmp_path):
    a = vacancy(1, requirements="Python", skills=["Python", "", "Python"], duty="Обычные обязанности")
    b = vacancy(
        2,
        requirements=a["requirements"],
        skills=a["skills"],
        duty="Другое",
        category={"specialisation": "Строительство"},
    )
    c = vacancy(3, requirements=None, skills=[], duty="Только обязанности")
    d = vacancy(4, requirements="Нераспознанное условие", skills=[])
    ml = fake_ml()
    with make_stand(test_ml=ml, overrides=package(tmp_path / "n13.json", [a, b, c, d])) as stand:
        container = stand.app.state.container
        first = normalize(a)
        assert ml.extractor.calls == {first.ner_input: 1, normalize(d).ner_input: 1}
        assert stand.sql("SELECT count(*) FROM ner_result_cache") == 2
        assert stand.sql("SELECT count(*) FROM ner_result_cache WHERE entities='[]'::jsonb") == 1
        assert stand.sql("SELECT count(*) FROM vacancy_requirement") == 6
        assert stand.sql("SELECT count(*) FROM vacancy_requirement WHERE is_representative") == 2
        create_seeker(stand)
        login(stand.client)
        upload_ready(stand.client)
        assert stand.client.post(API + "/matching/runs", json={"filters": {}}).status_code == 201
        assert stand.sql("SELECT count(*) FROM requirement_coverage") == 2
        response = stand.client.get(API + "/vacancies/v001")
        assert response.status_code == 200
        detail = response.json()
        assert len(detail["requirements"]) == 1
        assert detail["ner_sources"] == {"requirements_raw": "Python", "skills_raw": ["Python", "", "Python"]}
        assert [o["source_item_index"] for o in detail["requirements"][0]["occurrences"]] == [None, 0, 2]
        assert all((o["span_start"], o["span_end"]) == (0, 6) for o in detail["requirements"][0]["occurrences"])

        ingest = container.ingestor.ingest
        corpus_calls = ml.bi_encoder.calls.copy()
        old_observation = stand.clock.now()
        stand.clock.advance(minutes=1)
        changed = a | {"salary_min": 81_000}
        stand.client.portal.call(ingest, [changed])
        assert stand.sql("SELECT salary_min FROM vacancy WHERE source_id='v001'") == 81_000
        assert ml.bi_encoder.calls == corpus_calls
        assert stand.sql("SELECT count(*) FROM recommendation_set") == 0

        changed |= {"skills": ["Python", "SQL"]}
        stand.client.portal.call(ingest, [changed])
        assert ml.extractor.calls[normalize(changed).ner_input] == 1
        assert ml.bi_encoder.calls["SQL"] == 1
        old_text = vacancy_embedding_text(first.title, first.requirements, first.duties)
        assert ml.bi_encoder.calls[old_text] == corpus_calls[old_text]
        changed |= {"duty": "Новая рабочая функция"}
        stand.client.portal.call(ingest, [changed])
        assert ml.extractor.calls[normalize(changed).ner_input] == 1
        norm = normalize(changed)
        assert ml.bi_encoder.calls[vacancy_embedding_text(norm.title, norm.requirements, norm.duties)] == 1
        repo = container.repos.vacancies
        older = normalize(a | {"date_modify": "2026-01-01T00:00:00+0300"})
        same_revision = base_vacancy(first, ml, old_observation)
        for stale_row in (base_vacancy(older, ml, stand.clock.now()), same_revision):
            result = stand.client.portal.call(repo.upsert_batch, [stale_row])
            assert result.unchanged == 1
        with pytest.raises(ConcurrentVacancyUpdateError, match="во время импорта"):

            async def stale_snapshot():
                await repo.upsert_batch([base_vacancy(first, ml, stand.clock.now())], keep_analysis=[first.id])

            stand.client.portal.call(stale_snapshot)
        latest = stand.client.portal.call(repo.get, first.id)
        assert latest.ner_input == norm.ner_input and latest.salary_from == 81_000

        async def restart_and_retry():
            db = Database(stand.settings.database_url, 1, 4)
            await db.connect()
            try:
                new = fake_ml()
                engine = VacancyAnalysis(new, PgNerCache(db))
                norms = [normalize(v) for v in [b, c, d, changed]]
                assert await engine.requirements(norms) == await container.analysis.requirements(norms)
                assert not new.extractor.calls
                newer = fake_ml(CountingExtractor("updated-model"))
                await VacancyAnalysis(newer, PgNerCache(db)).requirements(norms)
                assert sum(newer.extractor.calls.values()) == 3
            finally:
                await db.close()

        stand.client.portal.call(restart_and_retry)


@pytest.mark.integration
def test_cache_retry_collision_and_concurrent_claim(make_stand, tmp_path):
    ml = fake_ml()
    no_ner = vacancy(1, requirements="")
    a = vacancy(11, requirements="Python")
    b = vacancy(12, requirements="Docker")
    ia, ib = normalize(a).ner_input, normalize(b).ner_input
    with make_stand(test_ml=ml, overrides=package(tmp_path / "n13.json", [no_ner])) as stand:
        c = stand.app.state.container
        ml.extractor.fail_once.add(ib)
        with pytest.raises(RuntimeError, match="fake ORT"):
            stand.client.portal.call(c.ingestor.ingest, [a, b])
        assert stand.sql("SELECT count(*) FROM vacancy") == 1
        assert stand.sql("SELECT count(*) FROM ner_result_cache") == 1
        stand.client.portal.call(c.ingestor.ingest, [a, b])
        assert ml.extractor.calls == {ia: 1, ib: 2}

        async def concurrent():
            target = normalize(vacancy(20, requirements="SQL"))
            other = fake_ml()
            contender = VacancyAnalysis(other, PgNerCache(c.database))
            # Independent inference executors share the PostgreSQL claim.
            left, right = await asyncio.gather(c.analysis.requirements([target]), contender.requirements([target]))
            assert left == right
            assert ml.extractor.calls[target.ner_input] + other.extractor.calls[target.ner_input] == 1
            other._executor.shutdown()
            cache = PgNerCache(c.database)
            cancelled = normalize(vacancy(21, requirements="Kubernetes"))
            async with cache.claim(ml.extractor.version, cancelled.ner_input.digest):
                with pytest.raises(TimeoutError):
                    async with asyncio.timeout(0.1):
                        await c.analysis.requirements([cancelled])
            async with asyncio.timeout(3):
                first = await c.analysis.requirements([cancelled])
                second = await c.analysis.requirements([cancelled])
            assert first == second and ml.extractor.calls[cancelled.ner_input] == 1

        stand.client.portal.call(concurrent)
        stand.sql(
            "UPDATE ner_result_cache SET requirements_raw='invalid' WHERE input_hash=$1", ia.digest, method="execute"
        )
        with pytest.raises(ValueError, match="payload"):
            stand.client.portal.call(c.analysis.requirements, [normalize(a)])


@pytest.mark.integration
def test_old_migration_resumable_backfill_and_activation(database):
    _, port, name = database
    dsn = f"postgresql://cvfit@127.0.0.1:{port}/{name}"
    raw = vacancy(1, requirements="Python; высшее или среднее профессиональное", skills=["Python", "", "Python"])
    norm = normalize(raw)
    prior_hash = content_hash(norm.title, norm.requirements, norm.duties)

    async def verify():
        from app.config import Settings
        from app.domain.clock import ManualClock
        from tests.conftest import Mailbox
        from tests.data import NOW

        con = await asyncpg.connect(dsn)
        try:
            await con.execute(
                "CREATE TABLE schema_migration(version text PRIMARY KEY, applied_at timestamptz DEFAULT now())"
            )
            for path in sorted(MIGRATIONS_DIR.glob("000[1-3]_*.sql")):
                await con.execute(path.read_text())
                await con.execute("INSERT INTO schema_migration(version) VALUES($1)", path.stem)
            await con.execute(
                "INSERT INTO ml_model(kind,name,version,artifact_uri,status) "
                "VALUES('ner','frida','old','fixture','active')"
            )
            await con.execute(
                "INSERT INTO ml_model(kind,name,version,artifact_uri,embedding_dim,status) "
                "VALUES('bi_encoder','deepvk/USER-bge-m3','synthetic-encoder-v1','fixture',3,'active')"
            )
            await con.execute("INSERT INTO company(source_code,name) VALUES('fixture','fixture')")
            await con.execute(
                """INSERT INTO vacancy(source_id,company_id,title,vacancy_url,published_at,source_modified_at,
                first_seen_at,last_seen_at,updated_at,content_hash,raw_payload,model_version)
                VALUES('v001',1,'fixture','https://fixture.test',current_date,now(),now(),now(),now(),$1,$2,'prior')""",
                prior_hash,
                json.dumps(raw),
            )
            await con.execute(
                "INSERT INTO vacancy_requirement(vacancy_id,extractor_model_id,requirement_type,"
                "text,source_field,span_start,span_end) VALUES(1,1,'HARD_SKILL','Python','duties',0,6)"
            )
            await con.execute(
                "INSERT INTO vacancy_embedding(vacancy_id,model_id,dim,embedding,content_hash) "
                "VALUES(1,2,3,'[1,0,0]'::halfvec,$1)",
                prior_hash,
            )
            await con.execute(
                """INSERT INTO ml_model(kind,name,version,artifact_uri,status)
                VALUES('cross_encoder','cross-encoder/mmarco-mMiniLMv2-L12-H384-v1',
                    'synthetic-scorer-v1','fixture','active')"""
            )
            await con.execute("UPDATE pipeline_state SET pipeline_id='prior',initial_complete=true")
            assert await migrate(con) == [
                "0004_gliner_n13",
                "0005_requirement_review",
                "0006_candidate_retrieval",
                "0007_frida_coverage",
                "0008_e4_coverage",
            ]
            assert await migrate(con) == []
        finally:
            await con.close()
        db = Database(dsn, 1, 6)
        await db.connect()
        ml = fake_ml()
        c = build_container(
            Settings(_env_file=None, app_env="test"), db, ml=ml, clock=ManualClock(NOW), sender=Mailbox()
        )
        try:
            await c.repos.models.stage(model_specs(ml, c.settings))
            job = await rebuild(c, c.pipeline_id, limit=1)
            assert await db.pool.fetchval("SELECT pipeline_id FROM pipeline_state") == "prior"
            assert ml.bi_encoder.calls["Python"] == 1
            await c.monitoring._prepare_reference_batch([norm], job)
            assert ml.bi_encoder.calls["Python"] == 1
            assert await db.pool.fetchval("SELECT features->>'skills_count' FROM reference_features") == "1"
            await db.pool.execute("UPDATE vacancy SET raw_payload=jsonb_set(raw_payload,'{skills,2}','\"SQL\"')")
            with pytest.raises(RuntimeError, match="изменились анализы"):
                await apply_staged(c, job, c.pipeline_id)
            await rebuild(c, c.pipeline_id, limit=1)
            await apply_staged(c, job, c.pipeline_id)
            assert await db.pool.fetchval("SELECT pipeline_id FROM pipeline_state") == c.pipeline_id
            assert await db.pool.fetchval("SELECT count(*) FROM vacancy_requirement WHERE source_field='duties'") == 1
            observed = await c.repos.vacancies.get("v001")
            assert observed.ner_input.skills_raw == ("Python", "", "SQL")
            assert [r.text for r in observed.requirements if r.should_score] == ["Python", "SQL"]
            reviews = [r.review for r in observed.requirements if r.review]
            assert len(reviews) == 2 and reviews[0] == reviews[1]
            assert reviews[0].text == "высшее или среднее профессиональное"
            assert ml.bi_encoder.calls["Python"] == ml.bi_encoder.calls["SQL"] == 1
            with patch("app.ml.factory.REVIEW_VERSION", "review-v2-fixture"):
                fresh = build_container(c.settings, db, ml=ml, clock=ManualClock(NOW), sender=Mailbox())
                assert fresh.pipeline_id != c.pipeline_id
                assert fresh.ml.extractor.version == c.ml.extractor.version
                await fresh.repos.models.stage(model_specs(ml, fresh.settings))
                job = await rebuild(fresh, fresh.pipeline_id, limit=1)
                await apply_staged(fresh, job, fresh.pipeline_id)
            assert sum(ml.extractor.calls.values()) == 2
            assert ml.bi_encoder.calls["Python"] == ml.bi_encoder.calls["SQL"] == 1
            await rollback(db, c.pipeline_id)
            assert await db.pool.fetchval("SELECT pipeline_id FROM pipeline_state") == c.pipeline_id
            restored = await c.repos.vacancies.get("v001")
            assert [r.review for r in restored.requirements if r.review] == reviews
            await rollback(db, "prior")
            assert await db.pool.fetchval("SELECT pipeline_id FROM pipeline_state") == "prior"
            assert await db.pool.fetchval("SELECT name FROM ml_model WHERE kind='ner' AND status='active'") == "frida"
            assert await db.pool.fetchval("SELECT content_hash FROM vacancy WHERE id=1") == prior_hash
        finally:
            ml._executor.shutdown()
            await db.close()

    asyncio.run(verify())


@pytest.mark.unit
def test_manifest_requires_exact_files_and_version(tmp_path):
    from app.ml.ner_manifest import MANIFEST, REQUIRED_FILES, RUN_ID, RUNTIME, WINDOWS, file_digest, load_manifest

    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path)
    for name in REQUIRED_FILES:
        (tmp_path / name).write_bytes(name.encode())
    manifest_path = tmp_path / MANIFEST
    manifest = {
        "schema": "cvfit-n13-onnx-v1",
        "config": {
            "run_id": RUN_ID,
            "model": "urchade/gliner_multi-v2.1",
            "seed": 3407,
            "checkpoint": "best",
            "gliner": "0.2.27",
            "language": "ru",
            "threshold": 0.4,
            "labels": [
                [kind, kind.lower()]
                for kind in (
                    "HARD_SKILL",
                    "SOFT_SKILL",
                    "EXPERIENCE",
                    "EDUCATION",
                    "LANGUAGE",
                    "CERTIFICATION",
                )
            ],
            **WINDOWS,
        },
        "export": {"precision": "fp32", "opset": 19},
        "runtime": RUNTIME,
        "files": {name: file_digest(tmp_path / name) for name in REQUIRED_FILES},
    }
    manifest_path.write_text(json.dumps(manifest))
    identity, _ = load_manifest(tmp_path)
    assert len(identity) == 64
    manifest["config"]["threshold"] = 0.5
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="контракту"):
        load_manifest(tmp_path)
    manifest["config"]["threshold"] = 0.4
    (tmp_path / "weights.data").write_bytes(b"fixture")
    manifest["files"]["weights.data"] = file_digest(tmp_path / "weights.data")
    manifest_path.write_text(json.dumps(manifest))
    assert load_manifest(tmp_path)[0] != identity
    (tmp_path / "weights.data").unlink()
    with pytest.raises(ValueError, match="Состав"):
        load_manifest(tmp_path)
    (tmp_path / "weights.data").write_bytes(b"changed")
    with pytest.raises(ValueError, match="сумма"):
        load_manifest(tmp_path)


@pytest.mark.unit
def test_worker_preserves_virtualenv_symlink(tmp_path, monkeypatch):
    from app.ml.n13 import N13RequirementExtractor

    monkeypatch.chdir(tmp_path)
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv/python").symlink_to("/usr/bin/python3")
    monkeypatch.setattr("app.ml.n13.load_manifest", lambda _: ("unit", {}))
    monkeypatch.setattr(N13RequirementExtractor, "_start", lambda _: None)
    worker = N13RequirementExtractor(".", "venv/python", 4)
    assert worker._command[0] == str(tmp_path / "venv/python")


def manual_groups(text, entities):
    inp = NerInput(text)
    spans = [
        RawSpan("requirements_raw", None, text.index(part), text.index(part) + len(part), part, label, 0.9)
        for part, label in entities
    ]
    return logical_requirements(inp, spans)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "entities"),
    [
        ("Опыт работы не требуется", [("Опыт работы", "EXPERIENCE", "NOT_REQUIRED")]),
        (
            "Без опыта работы, знание Excel обязательно",
            [
                ("опыта работы", "EXPERIENCE", "NOT_REQUIRED"),
                ("Excel", "HARD_SKILL", "REQUIRED"),
            ],
        ),
        ("Опыт работы не менее 3 лет", [("Опыт работы", "EXPERIENCE", "REQUIRED")]),
        (
            "Желательно знание Python; SQL обязателен",
            [
                ("Python", "HARD_SKILL", "PREFERRED"),
                ("SQL", "HARD_SKILL", "REQUIRED"),
            ],
        ),
        (
            "Python и SQL будут плюсом. Docker обязателен",
            [
                ("Python", "HARD_SKILL", "PREFERRED"),
                ("SQL", "HARD_SKILL", "PREFERRED"),
                ("Docker", "HARD_SKILL", "REQUIRED"),
            ],
        ),
        ("Не обязательно высшее образование", [("высшее образование", "EDUCATION", "NOT_REQUIRED")]),
        (
            "Не только знание Python, но и SQL",
            [
                ("Python", "HARD_SKILL", "REQUIRED"),
                ("SQL", "HARD_SKILL", "REQUIRED"),
            ],
        ),
        ("Опыт желателен, но не обязателен", [("Опыт", "EXPERIENCE", "PREFERRED")]),
        ("Знание Python не может не требоваться", [("Python", "HARD_SKILL", "UNSPECIFIED")]),
        (
            "Желательно владение языками: немецкий — B2, китайский — HSK-5.",
            [
                ("немецкий — B2", "LANGUAGE", "PREFERRED"),
                ("китайский — HSK-5", "LANGUAGE", "PREFERRED"),
            ],
        ),
        (
            "Можно бeз oпытa, знание Excel обязательно",
            [
                ("бeз oпытa", "EXPERIENCE", "NOT_REQUIRED"),
                ("Excel", "HARD_SKILL", "REQUIRED"),
            ],
        ),
        (
            "Высшее образование (желательно экономика). Ответственность",
            [
                ("Высшее образование", "EDUCATION", "REQUIRED"),
                ("Ответственность", "SOFT_SKILL", "REQUIRED"),
            ],
        ),
    ],
)
def test_modality_scope(text, entities):
    groups = manual_groups(text, [(part, label) for part, label, _ in entities])
    assert [g.modality.value for g in groups] == [mode for _, _, mode in entities]


@pytest.mark.unit
def test_standalone_skill_modality():
    text = "Ответственность"
    inp = NerInput("", (text,))
    span = RawSpan("skills_raw", 0, 0, len(text), text, "SOFT_SKILL", 0.9)
    assert logical_requirements(inp, [span])[0].modality == Modality.REQUIRED


@pytest.mark.unit
@pytest.mark.parametrize(
    ("block", "entities", "needs_review"),
    [
        ("Высшее образование", [("Высшее образование", "EDUCATION")], False),
        ("Высшее или диплом", [("Высшее", "EDUCATION"), ("диплом", "CERTIFICATION")], True),
        (
            "Высшее образование; сертификат",
            [("Высшее образование", "EDUCATION"), ("сертификат", "CERTIFICATION")],
            False,
        ),
        (
            "Образование: высшее или среднее профессиональное",
            [
                ("высшее", "EDUCATION"),
                ("среднее профессиональное", "EDUCATION"),
            ],
            True,
        ),
        (
            "Высшее образование по специальности «геология» либо «гидрология»",
            [
                ("Высшее образование", "EDUCATION"),
                ("гидрология", "EDUCATION"),
            ],
            True,
        ),
        ("Высшее образование (математика или статистика)", [("Высшее образование", "EDUCATION")], True),
        (
            "Диплом, если профессиональное образование получено за рубежом",
            [
                ("Диплом", "CERTIFICATION"),
                ("профессиональное образование", "EDUCATION"),
            ],
            True,
        ),
        (
            "Высшее образование; либо среднее профессиональное",
            [
                ("Высшее образование", "EDUCATION"),
                ("среднее профессиональное", "EDUCATION"),
            ],
            True,
        ),
        (
            "Среднее профессиональное образование, Python, SQL",
            [("Среднее профессиональное образование", "EDUCATION")],
            False,
        ),
        (
            "Специалитет по лечебному делу, ординатура по хирургии, действующая аккредитация либо "
            "специалитет по педиатрии, профессиональная переподготовка по хирургии и сертификат",
            [
                ("Специалитет по лечебному делу", "EDUCATION"),
                ("ординатура по хирургии", "EDUCATION"),
                ("действующая аккредитация", "CERTIFICATION"),
                ("специалитет по педиатрии", "EDUCATION"),
                ("профессиональная переподготовка по хирургии", "EDUCATION"),
                ("сертификат", "CERTIFICATION"),
            ],
            True,
        ),
        (
            "Знание теории, практики, методов и стандартов разработки",
            [("методов и стандартов разработки", "HARD_SKILL")],
            False,
        ),
        (
            "Высшее образование с подтверждённой профильной подготовкой по направлению деятельности предприятия",
            [("Высшее образование с подтверждённой профильной подготовкой", "EDUCATION")],
            False,
        ),
        (
            "Опыт работы в цехе или мастерской от 3 лет",
            [("Опыт работы в цехе или мастерской от 3 лет", "EXPERIENCE")],
            False,
        ),
    ],
)
def test_education_review_boundaries(block, entities, needs_review):
    text = f"🧪 - {block}; Python"
    groups = manual_groups(text, [*entities, ("Python", "HARD_SKILL")])
    for req in groups[:-1]:
        assert bool(req.review) == needs_review
        if req.review:
            assert req.review.text.removeprefix("🧪 - ") == block
            assert text[req.review.start_char : req.review.end_char] == req.review.text
            assert not req.should_score
    assert groups[-1].review is None and groups[-1].should_score


@pytest.mark.integration
def test_review_api_excludes_alternatives_and_preserves_partial_coverage(make_stand, tmp_path):
    block = "Образование: высшее или среднее профессиональное"
    a = vacancy(1, requirements=block + "; Python")
    b = vacancy(2, requirements=block)
    ml = fake_ml()
    with make_stand(test_ml=ml, overrides=package(tmp_path / "review.json", [a, b])) as stand:
        create_seeker(stand)
        login(stand.client)
        upload_ready(stand.client)
        run = stand.client.post(API + "/matching/runs", json={"filters": {}}).json()
        assert {item["id"]: item["coverage_partial"] for item in run["items"]} == {"v001": True}
        for ident, expected in (("v001", 33), ("v002", None)):
            detail = stand.client.get(f"{API}/vacancies/{ident}").json()
            assert detail["match_percent"] == expected
            assert detail["unassessed_count"] == 2
            assert detail["coverage_partial"] and detail["has_ready_resume"]
            review_rows = detail["requirements"][:2]
            assert [req["modality"] for req in review_rows] == ["REQUIRED", "REQUIRED"]
            assert all(not req["evaluated"] and req["resume_quote"] is None for req in review_rows)
            assert all(req["occurrences"][0]["review"]["text"] == block for req in review_rows)
            assert detail == stand.client.get(f"{API}/vacancies/{ident}").json()
        assert stand.sql("SELECT count(*) FROM vacancy_requirement WHERE review IS NOT NULL") == 4
        assert stand.sql("SELECT count(*) FROM requirement_coverage") == 1
        cached = stand.sql("""SELECT c.result FROM match_cache c JOIN vacancy v ON v.id=c.vacancy_id
                              WHERE v.source_id='v002'""")
        assert cached["percent"] is None and cached["coverage"] is None
        assert all(text == "Python" for text, _ in ml.scorer.calls)


@pytest.mark.unit
def test_worker_timeout_closes_partial_response_and_restarts(tmp_path, monkeypatch):
    import sys

    from app.ml.n13 import N13RequirementExtractor

    script = """
import json
import sys
import time
from pathlib import Path

marker = Path(sys.argv[1])
print('{"ready":true}', flush=True)
for line in sys.stdin:
    if not marker.exists():
        marker.touch()
        print('{"spans":', end='', flush=True)
        time.sleep(60)
    print(json.dumps({"spans": [], "windows": 0, "rss_mib": 0, "cpu_seconds": 0}), flush=True)
"""
    monkeypatch.setattr("app.ml.n13.load_manifest", lambda _: ("unit", {}))
    monkeypatch.setattr("app.ml.n13.PREDICTION_TIMEOUT_SECONDS", 0.2)
    start = N13RequirementExtractor._start

    def boot(self):
        self._command = [sys.executable, "-u", "-c", script, str(tmp_path / "called")]
        start(self)

    monkeypatch.setattr(N13RequirementExtractor, "_start", boot)
    worker = N13RequirementExtractor(str(tmp_path), sys.executable, 4)
    try:
        process = worker._process
        with pytest.raises(TimeoutError, match="время"):
            worker.predict_raw(NerInput("Python"))
        assert process.poll() is not None
        assert worker._process is None
        assert worker.predict_raw(NerInput("Python")) == []
    finally:
        worker.close()
