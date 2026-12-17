"""Offline plumbing check using all three production ML artifacts."""

import os
from time import perf_counter

import pytest

from tests.conftest import API, ROOT, create_seeker, login, upload_ready
from tests.data import RU_TEXT, docx, vacancy

pytestmark = pytest.mark.real_ml


def test_ML_07_offline_production_smoke(make_stand, tmp_path, record_property, caplog, monkeypatch):
    if os.environ.get("CVFIT_REAL_ML") != "1":
        pytest.skip("Укажите CVFIT_REAL_ML=1 и установите локальные артефакты из models/README.md")
    if not (ROOT / "models/user2-base/model.safetensors").exists():
        pytest.skip("Отсутствуют локальные веса моделей")
    if not (ROOT / "models/gliner-n13/n13_manifest.json").exists():
        pytest.skip("Отсутствует проверенный ONNX-экспорт N13")
    import json

    source = tmp_path / "real.json"
    cases = [vacancy(n, requirements="Опыт разработки на Python. Написание SQL-запросов.") for n in range(1, 4)]
    cases[0]["requirements"] += " Ответственность и коммуникабельность."
    cases[0]["duty"] = "Разработка REST API на Python. Поддержка CI/CD."
    cases[0]["skills"] = ["Python", "", "Python"]
    cases.append(vacancy(4, requirements="", duty="Работа с PostgreSQL. Написание SQL-запросов."))
    source.write_text(json.dumps({"vacancies": cases}))
    resume_text = f"{RU_TEXT} Опыт разработки на Python. Написание SQL-запросов. Ответственность и коммуникабельность."
    threads = int(os.environ.get("CVFIT_NER_THREADS", "4"))
    start = perf_counter()
    with make_stand(
        real_ml=True, overrides={"initial_vacancies_path": str(source), "ml_ner_threads": threads}
    ) as stand:
        startup = perf_counter() - start
        record_property("startup_seconds", startup)
        record_property("ner_threads", threads)
        create_seeker(stand)
        login(stand.client)
        upload_ready(stand.client, content=docx(resume_text), timeout=35)
        assert stand.sql("SELECT dim FROM resume_analysis") == 768
        requirements = stand.sql(
            """SELECT v.source_id, r.source_field, r.requirement_type, r.text
               FROM vacancy_requirement r JOIN vacancy v ON v.id=r.vacancy_id""",
            method="fetch",
        )
        assert {
            ("v001", "requirements", "SOFT_SKILL", "Ответственность"),
            ("v001", "skills", "HARD_SKILL", "Python"),
        } <= {tuple(row) for row in requirements}
        assert all(row["source_field"] != "duties" and row["source_id"] != "v004" for row in requirements)
        matching_start = perf_counter()
        page = stand.client.post(API + "/matching/runs", json={"filters": {}})
        matching = perf_counter() - matching_start
        record_property("uncached_match_seconds", matching)
        assert page.status_code == 201
        record_property("result_count", page.json()["total"])
        observed = stand.client.get(API + "/vacancies/v001")
        assert observed.status_code == 200
        by_text = {r["text"]: r for r in observed.json()["requirements"]}
        assert "Ответственность" in by_text
        python = by_text["Python"]
        assert {o["source_item_index"] for o in python["occurrences"] if o["source_field"] == "skills"} == {0, 2}
        record_property("manual_expected_hit_v001_percent", observed.json()["match_percent"])
        record_property("manual_expected_hit_v001_statuses", [r["status"] for r in observed.json()["requirements"]])
        cached = stand.sql(
            """SELECT c.result FROM match_cache c JOIN vacancy v ON v.id=c.vacancy_id WHERE v.source_id='v001'"""
        )
        assert observed.json()["match_percent"] == cached["percent"]
        assert len(cached["verdicts"]) == len(observed.json()["requirements"])
        assert any(verdict["score"] > 0 for verdict in cached["verdicts"])
        for row in observed.json()["requirements"]:
            if row["resume_quote"]:
                assert row["resume_quote"] in resume_text
        if page.json()["items"]:
            selected = page.json()["items"][0]
            detail = stand.client.get(API + f"/vacancies/{selected['id']}").json()
            record_property("top_percent", detail["match_percent"])
            assert detail["match_percent"] == selected["match_percent"]
            assert any(row["resume_quote"] and row["resume_quote"] in resume_text for row in detail["requirements"])
        times = {
            "ner_threads": threads,
            "startup_seconds": startup,
            "uncached_match_seconds": matching,
            "pipeline_id": stand.app.state.container.pipeline_id,
        }
        print("N13 smoke", json.dumps(times))
        if validation_path := os.environ.get("CVFIT_NER_VALIDATION"):
            _run_n13_pilot(stand, validation_path, record_property, caplog, monkeypatch)


def _run_n13_pilot(stand, validation_path, record_property, caplog, monkeypatch):
    """Measure a bounded real-model import and warm replay on the test database."""
    import asyncio
    import json
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from itertools import batched
    from pathlib import Path

    import numpy as np

    from app.collector.normalizer import normalize

    rows = [json.loads(line) for line in Path(validation_path).read_text().splitlines() if line.strip()][:100]
    inputs = [
        vacancy(index, prefix="pilot", requirements=row["requirements_raw"], skills=row["skills_raw"], duty="Работа.")
        for index, row in enumerate(rows)
    ]
    inputs.extend(
        vacancy(i + 100, prefix="pilot", requirements=row["requirements_raw"], skills=row["skills_raw"])
        for i, row in enumerate(rows[:10])
    )
    inputs.extend(vacancy(i + 110, prefix="pilot", requirements="", skills=["", " "]) for i in range(3))
    c = stand.app.state.container
    norms = [normalize(raw) for raw in inputs]
    keys = {v.ner_input.digest for v in norms if not v.ner_input.empty}
    prior_rows = stand.sql("SELECT input_hash FROM ner_result_cache", method="fetch")
    prior = {bytes(row["input_hash"]) for row in prior_rows}

    totals = {"cold": Counter(), "warm": Counter()}
    ner_seconds = {"cold": 0.0, "warm": 0.0}
    original = c.analysis.requirements
    phase = "cold"

    async def timed(batch):
        started = perf_counter()
        result = await original(batch)
        ner_seconds[phase] += perf_counter() - started
        return result

    monkeypatch.setattr(c.analysis, "requirements", timed)
    caplog.set_level("INFO", logger="app.services.vacancy_analysis")

    def counts():
        for record in caplog.records:
            if record.name == "app.services.vacancy_analysis" and record.msg.startswith("Vacancy NER:"):
                totals[phase].update(record.args[0])
        caplog.clear()

    async def cold():
        start = perf_counter()
        for batch in batched(inputs, 32):
            result = await c.ingestor.ingest(batch)
            assert result.errors == 0
            await asyncio.sleep(0)
        return perf_counter() - start

    async def warm():
        start = perf_counter()
        for batch in batched(norms, 32):
            await c.analysis.requirements(batch)
        return perf_counter() - start

    def online():
        timings = []
        for _ in range(8):
            start = perf_counter()
            response = stand.client.get(API + "/vacancies/v001")
            assert response.status_code == 200
            timings.append((perf_counter() - start) * 1000)
        return {"p50_ms": float(np.median(timings)), "p95_ms": float(np.quantile(timings, 0.95))}

    baseline = online()
    with ThreadPoolExecutor(max_workers=1) as executor:
        background = executor.submit(stand.client.portal.call, cold)
        concurrent = online()
        elapsed = background.result()
    counts()
    cache_after = stand.sql("SELECT count(*) FROM ner_result_cache")
    assert cache_after - len(prior) == len(keys - prior)
    phase = "warm"
    stand.client.portal.call(warm)
    counts()
    assert stand.sql("SELECT count(*) FROM ner_result_cache") == cache_after
    assert stand.sql("SELECT count(*) FROM vacancy WHERE source_id LIKE 'pilot%'") == len(inputs)
    for counts_by_phase in totals.values():
        assert counts_by_phase["records"] == (
            counts_by_phase["empty"]
            + counts_by_phase["duplicates_within_batch"]
            + counts_by_phase["persistent_hit"]
            + counts_by_phase["unique_miss"]
        )
    assert totals["cold"]["successful_inferences"] == totals["cold"]["unique_miss"] == cache_after - len(prior)
    assert totals["warm"]["successful_inferences"] == totals["warm"]["unique_miss"] == 0
    assert totals["cold"]["occurrences"] == totals["warm"]["occurrences"]
    assert totals["cold"]["logical_requirements"] == totals["warm"]["logical_requirements"]
    report = {
        "input_records": len(inputs),
        "vacancies": len({v.id for v in norms}),
        "actual_ort_documents": totals["cold"]["successful_inferences"],
        "successful_cache_writes": cache_after - len(prior),
        "failed_inferences": totals["cold"]["failed_inferences"],
        "retries": 0,
        "counters": {p: dict(stats) for p, stats in totals.items()},
        "empty": sum(v.ner_input.empty for v in norms),
        "unique_misses": len(keys - prior),
        "prior_hit_keys": len(keys & prior),
        "cold_full_ingest_seconds": elapsed,
        "ner_and_grouping_seconds": ner_seconds,
        "baseline_detail": baseline,
        "concurrent_detail": concurrent,
        "occurrences": stand.sql(
            "SELECT count(*) FROM vacancy_requirement r JOIN vacancy v ON v.id=r.vacancy_id "
            "WHERE v.source_id LIKE 'pilot%'"
        ),
        "groups": stand.sql(
            "SELECT count(*) FROM vacancy_requirement r JOIN vacancy v ON v.id=r.vacancy_id "
            "WHERE v.source_id LIKE 'pilot%' AND r.is_representative"
        ),
    }
    print("N13 pilot", json.dumps(report, ensure_ascii=False))
    record_property("n13_pilot", json.dumps(report, ensure_ascii=False))


def test_n13_worker_archived_spans():
    """Compare the deployed worker's raw coordinates, labels and scores with the export fixtures."""
    import json
    from dataclasses import asdict
    from pathlib import Path

    from app.domain.ner_input import NerInput
    from app.ml.n13 import N13RequirementExtractor

    kit = os.environ.get("CVFIT_RETRIEVAL_KIT")
    interpreter = os.environ.get("CVFIT_NER_PYTHON")
    if not kit or not interpreter:
        pytest.skip("Укажите CVFIT_RETRIEVAL_KIT и CVFIT_NER_PYTHON")
    reference = json.loads((Path(kit) / "fixtures/ner.json").read_text())
    start = perf_counter()
    model = N13RequirementExtractor(str(ROOT / "models/gliner-n13"), interpreter, 4)
    seen_labels = set()
    try:
        for case in reference["cases"]:
            inp = NerInput.from_fields(case["requirements_raw"], case["skills_raw"])
            spans = model.predict_raw(inp)
            assert model.windows == case["expected_windows"]
            assert len(spans) == len(case["onnx"])
            for span, expected in zip(spans, case["onnx"], strict=True):
                span.validate(inp)
                seen_labels.add(span.label)
                actual = asdict(span)
                assert actual.pop("score") == pytest.approx(expected["score"], rel=0, abs=reference["score_tolerance"])
                assert actual == {k: v for k, v in expected.items() if k != "score"}
            if spans:
                assert spans == model.predict_raw(inp)
            print(f"N13 worker {case['vacancy_id']}: {len(spans)} spans, {model.windows} windows")
    finally:
        model.close()
    assert len(seen_labels) == 6
    print(f"N13 worker cold start and replay: {perf_counter() - start:.3f}s")
