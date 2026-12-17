"""Stage C end-to-end verification on 5 PDFs and Section 6 separated performance benchmark.

Runs the full production FastAPI application with real offline models:
GLiNER N13 -> Gate LR -> Candidate Retrieval (R03, cosine >= 0.7325733304023743, RRF 0.9/0.1)
-> Chunk Retrieval (64/16, Top-5, RRF 0.9/0.1, no cosine cutoff) -> E4 (Typed Rules + Frozen LR3)
-> Coverage Aggregation, backed by an isolated PostgreSQL 16 + pgvector database.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.domain.clock import SystemClock
from app.main import create_app
from app.ml.e4 import E4CoverageEngine, build_resume_profile
from app.ml.retrieval import CANDIDATE_COSINE_THRESHOLD, CHUNK_LIMIT, CHUNK_OVERLAP, CHUNK_WIDTH
from app.monitoring.service import Monitoring

API = "/api/v1"
PDF_FILES = [
    "layer_soft_skills.pdf",
    "doctor_soft_skills.pdf",
    "montage_soft_skills.pdf",
    "Резюме.pdf",
    "LLM.pdf",
]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    arr = sorted(values)
    if len(arr) == 1:
        return float(arr[0])
    # Nearest-rank / linear interpolation standard summary; report exact linear percentile
    return float(np.percentile(arr, q))


def stats_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(values),
        "p50_ms": round(percentile(values, 50), 2),
        "p95_ms": round(percentile(values, 95), 2),
        "mean_ms": round(float(np.mean(values)), 2),
        "min_ms": round(float(min(values)), 2),
        "max_ms": round(float(max(values)), 2),
    }


def _make_domain_vacancies() -> list[dict[str, Any]]:
    """15 realistic Trudvsem-schema vacancies spanning Law, Medicine, Montage, ML/Python, and LLM/AI."""
    specs = [
        # Law (for layer_soft_skills.pdf)
        (
            "c0000001-0000-4000-8000-000000000001",
            "Младший юрисконсульт",
            "Юриспруденция",
            "7700000000000",
            "Москва",
            "Подготовка проектов гражданско-правовых договоров, дополнительных соглашений и протоколов разногласий. "
            "Правовой анализ входящей документации, ведение реестра договоров, подготовка претензий и ответов на запросы.",
            "Высшее юридическое образование; знание гражданского и договорного права; работа со справочно-правовыми "
            "системами КонсультантПлюс и Гарант; внимательность к формулировкам; грамотная письменная речь.",
            ["Договорная работа", "КонсультантПлюс", "Гражданское право"],
            "Высшее",
            0,
        ),
        (
            "c0000001-0000-4000-8000-000000000002",
            "Помощник юриста по договорной и претензионной работе",
            "Юриспруденция",
            "7700000000000",
            "Москва",
            "Проверка комплектности документов контрагентов, подготовка проектов претензий и исковых заявлений, "
            "контроль сроков рассмотрения обращений, взаимодействие с подразделениями компании.",
            "Высшее юридическое образование; опыт работы от 1 года; уверенное владение MS Word и КонсультантПлюс; "
            "умение работать в команде.",
            ["Претензионная работа", "Арбитражный процесс"],
            "Высшее",
            1,
        ),
        (
            "c0000001-0000-4000-8000-000000000003",
            "Ведущий корпоративный юрист",
            "Юриспруденция",
            "7800000000000",
            "Санкт-Петербург",
            "Полное правовое сопровождение хозяйственной деятельности общества, судебное представительство в арбитражных судах, "
            "корпоративное право и сопровождение сделок.",
            "Высшее юридическое образование; опыт работы от 3 лет; судебное представительство в арбитражных судах; "
            "английский язык не ниже B2.",
            ["Корпоративное право", "Судебная практика"],
            "Высшее",
            3,
        ),
        # Medicine (for doctor_soft_skills.pdf)
        (
            "c0000002-0000-4000-8000-000000000001",
            "Врач-терапевт участковый",
            "Здравоохранение",
            "7700000000000",
            "Москва",
            "Амбулаторный приём пациентов терапевтического профиля, сбор анамнеза, назначение обследований и лечения "
            "в соответствии с клиническими рекомендациями, диспансерное наблюдение пациентов с хроническими заболеваниями, "
            "ведение электронной медицинской документации в ЕМИАС/МИС.",
            "Высшее медицинское образование по специальности «Лечебное дело»; действующая аккредитация специалиста по терапии; "
            "опыт работы от 1 года; ведение медицинской документации в МИС; внимательное отношение к пациентам.",
            ["Терапия", "Амбулаторный прием", "МИС"],
            "Высшее",
            1,
        ),
        (
            "c0000002-0000-4000-8000-000000000002",
            "Врач-терапевт поликлинического отделения",
            "Здравоохранение",
            "7700000000000",
            "Москва",
            "Первичный и повторный осмотр пациентов, интерпретация лабораторных и инструментальных исследований (ЭКГ, анализы), "
            "оформление листков нетрудоспособности и направлений к профильным специалистам.",
            "Высшее медицинское образование; ординатура или аккредитация по специальности «Терапия»; опыт работы от 3 лет; "
            "знание клинических рекомендаций Минздрава РФ.",
            ["Клинические рекомендации", "Диспансеризация"],
            "Высшее",
            3,
        ),
        (
            "c0000002-0000-4000-8000-000000000003",
            "Врач общей практики (семейный врач)",
            "Здравоохранение",
            "7800000000000",
            "Санкт-Петербург",
            "Оказание первичной медико-санитарной помощи взрослому населению, профилактические осмотры, маршрутизация пациентов.",
            "Высшее медицинское образование; действующий сертификат или свидетельство об аккредитации; опыт амбулаторного приёма.",
            ["Первичная медико-санитарная помощь"],
            "Высшее",
            2,
        ),
        # Low-voltage montage (for montage_soft_skills.pdf)
        (
            "c0000003-0000-4000-8000-000000000001",
            "Старший монтажник слаботочных систем (СКУД, ОПС, видеонаблюдение)",
            "Строительство, монтаж",
            "7700000000000",
            "Москва",
            "Монтаж, расключение и пусконаладка слаботочных систем: пожарная и охранная сигнализация (ОПС), СКУД, "
            "системы IP-видеонаблюдения и СКС. Чтение рабочих чертежей и кабельных журналов, организация работы звена монтажников.",
            "Среднее профессиональное техническое образование; опыт монтажа слаботочных систем от 3 лет; чтение проектной "
            "и рабочей документации; удостоверение по электробезопасности 3 группа; водительское удостоверение категории B.",
            ["СКУД", "ОПС", "Видеонаблюдение", "СКС"],
            "Среднее профессиональное",
            3,
        ),
        (
            "c0000003-0000-4000-8000-000000000002",
            "Монтажник систем безопасности и связи",
            "Строительство, монтаж",
            "7700000000000",
            "Москва",
            "Прокладка кабельных трасс в лотках и гофротрубе, установка датчиков, считывателей, контроллеров Болид и IP-камер, "
            "прозвонка и маркировка линий.",
            "Опыт работы от 1 года по монтажу ОПС и СКУД; умение работать с электроинструментом и мультиметром; "
            "соблюдение техники безопасности и охраны труда.",
            ["Монтаж слаботочных сетей", "Болид"],
            "Среднее профессиональное",
            1,
        ),
        (
            "c0000003-0000-4000-8000-000000000003",
            "Инженер пусконаладки систем противопожарной защиты и СКУД",
            "Строительство, монтаж",
            "5000000000000",
            "Московская область",
            "Настройка приборов приёмно-контрольных, интеграция СКУД и систем видеонаблюдения, сдача смонтированных систем заказчику.",
            "Высшее техническое или среднее профессиональное образование; опыт работы от 3 лет; 4 группа по электробезопасности; "
            "знание AutoCAD.",
            ["Пусконаладочные работы", "AutoCAD"],
            "Высшее",
            3,
        ),
        # ML / Python Developer (for Резюме.pdf)
        (
            "c0000004-0000-4000-8000-000000000001",
            "Junior ML-разработчик / Инженер машинного обучения (Python)",
            "Информационные технологии",
            "7700000000000",
            "Москва",
            "Разработка и обучение моделей машинного обучения и обработки естественного языка (NLP), подготовка пайплайнов данных "
            "на Python, проведение офлайн-экспериментов, интеграция моделей в backend-сервисы на FastAPI и Docker.",
            "Уверенное знание Python, PyTorch, scikit-learn, pandas и NumPy; понимание классического ML и трансформеров; "
            "базовые знания SQL и PostgreSQL; владение Git и Docker; английский язык не ниже B1.",
            ["Python", "PyTorch", "scikit-learn", "SQL", "Docker"],
            "Неполное высшее",
            0,
        ),
        (
            "c0000004-0000-4000-8000-000000000002",
            "Python Backend / ML Engineer",
            "Информационные технологии",
            "7700000000000",
            "Москва",
            "Разработка микросервисов инференса ML-моделей на FastAPI, оптимизация моделей в ONNX Runtime, работа с PostgreSQL и pgvector.",
            "Опыт разработки на Python от 1 года; знание FastAPI, PostgreSQL, Docker, Linux; опыт работы с PyTorch и Hugging Face Transformers.",
            ["Python", "FastAPI", "PostgreSQL", "ONNX"],
            "Высшее",
            1,
        ),
        (
            "c0000004-0000-4000-8000-000000000003",
            "Data Scientist / NLP-инженер",
            "Информационные технологии",
            "1600000000000",
            "Республика Татарстан",
            "Построение систем информационного поиска (Retrieval, BM25, dense embeddings), дообучение языковых моделей и оценка метрик качества.",
            "Высшее техническое или математическое образование; Python, PyTorch, CatBoost, scikit-learn; опыт с задачами NLP и информационного поиска.",
            ["NLP", "Information Retrieval", "CatBoost", "PyTorch"],
            "Высшее",
            1,
        ),
        # AI / LLM Engineer (for LLM.pdf)
        (
            "c0000005-0000-4000-8000-000000000001",
            "AI / LLM Engineer (RAG & Agentic Systems)",
            "Информационные технологии",
            "7700000000000",
            "Москва",
            "Проектирование и внедрение RAG-пайплайнов и агентных систем на базе больших языковых моделей (LLM), гибридный поиск "
            "(dense embeddings + BM25 / RRF), оценка качества генерации и извлечения, деплой сервисов на Python, FastAPI и Docker.",
            "Опыт коммерческой разработки на Python от 2 лет; практический опыт работы с LLM, RAG, векторными базами данных (pgvector, Qdrant); "
            "знание PyTorch и Transformers; английский язык не ниже B2.",
            ["LLM", "RAG", "Python", "FastAPI", "Vector Databases"],
            "Высшее",
            2,
        ),
        (
            "c0000005-0000-4000-8000-000000000002",
            "Senior Generative AI Engineer",
            "Информационные технологии",
            "7700000000000",
            "Москва",
            "Разработка платформ инференса LLM (vLLM, ONNX), промпт-инжиниринг, fine-tuning (LoRA/PEFT), мониторинг качества и задержек в продакшене.",
            "Высшее образование в области Computer Science или прикладной математики; опыт в ML/NLP от 3 лет; владение Python, PyTorch, Docker, Kubernetes.",
            ["Generative AI", "vLLM", "LoRA", "PyTorch", "Kubernetes"],
            "Высшее",
            3,
        ),
        # Special isolated region ("8700000000000" Чукотский АО) industrial boilermaker vacancy for empty-result filter check
        (
            "c0000099-0000-4000-8000-000000000099",
            "Котельщик судовой 6 разряда",
            "Судостроение",
            "8700000000000",
            "Чукотский автономный округ",
            "Сборка, правка и гибка сложных секций судовых котлов и корпусных металлоконструкций на стапеле судоремонтного завода.",
            "Среднее профессиональное образование; котельщик судовой 6 разряда; чтение судостроительных чертежей; удостоверение стропальщика.",
            ["Судостроение", "Котельные работы"],
            "Среднее профессиональное",
            3,
        ),
    ]

    out = []
    for vid, title, cat, reg_code, reg_name, duty, reqs, skills, edu, exp_years in specs:
        out.append({
            "id": vid,
            "job-name": title,
            "duty": duty,
            "requirements": reqs,
            "skills": skills,
            "category": {"specialisation": cat},
            "company": {
                "companycode": "1027700132195",
                "inn": "7707083893",
                "kpp": "773601001",
                "ogrn": "1027700132195",
                "name": "ООО «Тестовый Интеграционный Контур»",
                "url": "https://trudvsem.ru/company/1027700132195",
            },
            "region": {"region_code": reg_code, "name": reg_name},
            "requirement": {"education": edu, "experience": exp_years},
            "employment": "Полная занятость",
            "schedule": "Полный рабочий день",
            "salary_min": 90000,
            "salary_max": 160000,
            "creation-date": "2026-11-25",
            "date_modify": "2026-12-01T12:00:00+0300",
            "vac_url": f"https://trudvsem.ru/vacancy/card/1027700132195/{vid}",
        })
    return out


class SilentSender:
    def __init__(self) -> None:
        self.last_body = ""

    def send(self, to: str, subject: str, text: str) -> None:
        self.last_body = text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pg-port", type=int, required=True)
    parser.add_argument("--pg-db", type=str, default="stage_c_bench")
    parser.add_argument("--pg-user", type=str, default="cvfit")
    parser.add_argument("--ner-python", type=str, default="/opt/ner/bin/python")
    parser.add_argument("--root", type=str, default="/work")
    parser.add_argument("--models", type=str, default="/models")
    parser.add_argument("--out", type=str, default="/work/FINALIZATION_C/benchmark_results.json")
    args = parser.parse_args()

    root = Path(args.root)
    models_dir = Path(args.models)
    demo_data = json.loads((root / "data/demo/initial.json").read_text(encoding="utf-8"))["vacancies"]
    domain_data = _make_domain_vacancies()
    all_vacancies = [*demo_data, *domain_data]  # 25 + 15 = 40 vacancies

    tmp_dir = Path("/tmp/stage_c_bench_work")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    empty_initial = tmp_dir / "empty_initial.json"
    empty_initial.write_text(json.dumps({"vacancies": []}, ensure_ascii=False), encoding="utf-8")
    inc_dir = tmp_dir / "incoming"
    inc_dir.mkdir(exist_ok=True)
    ref_dir = tmp_dir / "reference"
    ref_dir.mkdir(exist_ok=True)
    (ref_dir / "manifest.json").write_text('{"reference_id": "stage-c-bench-v1"}', encoding="utf-8")

    async def no_reference(self: Any, _job: str, *, publish_progress: bool = True) -> None:
        self.manifest = {"snapshot_utc": "2026-12-17T00:00:00Z"}

    Monitoring.prepare_reference = no_reference  # type: ignore[method-assign]

    settings = Settings(
        _env_file=None,
        app_env="test",
        db_mode="external",
        postgres_host="127.0.0.1",
        postgres_port=args.pg_port,
        postgres_user=args.pg_user,
        postgres_db=args.pg_db,
        postgres_password="",
        cookie_secure=False,
        public_base_url="http://testserver",
        log_level="WARNING",
        admin_email="admin@stagec.test",
        admin_password="StageCPassword123",
        collector_enabled=False,
        collector_source="json",
        initial_vacancies_path=str(empty_initial),
        incremental_vacancies_dir=str(inc_dir),
        monitoring_reference_path=str(ref_dir),
        monitoring_score_reference="",
        monitoring_resume_reference="",
        monitoring_favorite_reference="",
        monitoring_min_samples=10,
        ml_embedding_dim=768,
        ml_ner_path=str(models_dir / "gliner-n13"),
        ml_ner_python=args.ner_python,
        ml_ner_max_tokens=None,
        ml_ner_overlap=None,
        ml_ner_batch_size=1,
        ml_ner_threads=4,
        ml_torch_threads=4,
        ml_encoder_batch_size=8,
        ml_bi_encoder_path=str(models_dir / "user2-base"),
        ml_e4_path=str(models_dir / "e4-coverage"),
        ml_manifest_path=str(models_dir / "manifest.json"),
    )

    t_boot0 = time.perf_counter()
    sender = SilentSender()
    app = create_app(settings, sender=sender, clock=SystemClock())
    with TestClient(app, base_url="http://testserver") as client:
        deadline = time.perf_counter() + 180
        while time.perf_counter() < deadline:
            st = client.get(API + "/status").json()
            assert not st["error"], st["error"]
            if st["matching_ready"]:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError(f"App failed to become ready: {st}")
        boot_seconds = time.perf_counter() - t_boot0

        container = app.state.container
        ml = container.ml
        assert ml.uses_e4 and isinstance(ml.scorer, E4CoverageEngine)
        scorer: E4CoverageEngine = ml.scorer

        # Verify active models in PostgreSQL ml_model registry
        active_models = client.portal.call(
            container.database.pool.fetch,
            "SELECT kind, name, version, embedding_dim FROM ml_model WHERE status='active' ORDER BY kind",
        )
        active_registry = [dict(r) for r in active_models]

        # -------------------------------------------------------------------
        # 1. Benchmark: New Vacancy Processing Time (single incoming vacancy)
        # -------------------------------------------------------------------
        # Warm up GLiNER N13 ONNX + USER2 + Gate LR on 1 dummy vacancy and delete it
        warmup_vac = dict(domain_data[0], id="c0000000-0000-4000-8000-999999999999")
        client.portal.call(container.ingestor.ingest, [warmup_vac])
        client.portal.call(
            container.database.pool.execute,
            "DELETE FROM vacancy WHERE source_id='c0000000-0000-4000-8000-999999999999'",
        )
        client.portal.call(container.database.pool.execute, "DELETE FROM ner_result_cache")
        client.portal.call(container.database.pool.execute, "DELETE FROM requirement_gate_cache")
        client.portal.call(container.database.pool.execute, "DELETE FROM requirement_embedding")

        vacancy_latencies_ms: list[float] = []
        per_vacancy_records: list[dict[str, Any]] = []
        for raw_vac in all_vacancies:
            t0 = time.perf_counter()
            ing_res = client.portal.call(container.ingestor.ingest, [raw_vac])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert ing_res.new == 1 and ing_res.errors == 0
            vacancy_latencies_ms.append(dt_ms)
            saved_vac = client.portal.call(container.repos.vacancies.get, raw_vac["id"])
            assert saved_vac is not None
            per_vacancy_records.append({
                "id": raw_vac["id"],
                "title": raw_vac.get("job-name", ""),
                "latency_ms": round(dt_ms, 2),
                "requirements_count": len(saved_vac.requirements),
                "scorable_count": sum(1 for r in saved_vac.requirements if r.should_score),
            })

        # Ensure HNSW index is fresh over all 40 active vacancies
        client.portal.call(container.repos.models.index)
        gate_cache_rows = client.portal.call(
            container.database.pool.fetchval, "SELECT count(*) FROM requirement_gate_cache"
        )
        req_emb_rows = client.portal.call(
            container.database.pool.fetchval, "SELECT count(*) FROM requirement_embedding"
        )

        # Register & confirm seeker account
        consent_ver = client.get(API + "/consent/current").json()["version"]
        r_reg = client.post(
            API + "/auth/register",
            json={
                "email": "seeker@stagec.test",
                "password": "StageCPassword123",
                "consent_accepted": True,
                "consent_version": consent_ver,
            },
        )
        assert r_reg.status_code == 201, r_reg.text
        import re
        from urllib.parse import parse_qs, urlsplit

        link = re.search(r"https?://[^\s]+", sender.last_body)
        assert link is not None
        tok = parse_qs(urlsplit(link.group(0).rstrip(".")).query)["token"][0]
        assert client.post(API + "/auth/confirm-email", json={"token": tok}).status_code == 200
        assert (
            client.post(
                API + "/auth/login",
                json={"email": "seeker@stagec.test", "password": "StageCPassword123"},
            ).status_code
            == 200
        )

        # -------------------------------------------------------------------
        # 2 & 3. Preliminary Resume Processing + 5-PDF End-to-End Matching
        # -------------------------------------------------------------------
        user2_tok = ml.bi_encoder.tokenizer
        tok_counter = lambda s: len(user2_tok(s, add_special_tokens=False, truncation=False, verbose=False)["input_ids"])

        # Warmup resume upload once
        first_bytes = (root / PDF_FILES[0]).read_bytes()
        r_up = client.put(API + "/resume", files={"file": (PDF_FILES[0], first_bytes, "application/pdf")})
        assert r_up.status_code in (200, 202)
        while client.get(API + "/resume").json()["status"] != "ready":
            time.sleep(0.02)

        resume_upload_latencies_ms: list[float] = []
        resume_profile_latencies_ms: list[float] = []
        full_match_uncached_ms: list[float] = []
        full_match_cached_ms: list[float] = []
        rules_exec_ms_list: list[float] = []
        lr3_exec_ms_list: list[float] = []
        lr3_pair_calls_list: list[int] = []

        pdf_trial_reports: list[dict[str, Any]] = []

        for pdf_name in PDF_FILES:
            pdf_path = root / pdf_name
            assert pdf_path.is_file(), f"Missing required PDF: {pdf_path}"
            pdf_bytes = pdf_path.read_bytes()

            # 3 preliminary processing repeats per PDF (15 total across 5 PDFs)
            this_pdf_upload_ms: list[float] = []
            for _rep in range(3):
                t_r0 = time.perf_counter()
                resp_up = client.put(API + "/resume", files={"file": (pdf_name, pdf_bytes, "application/pdf")})
                assert resp_up.status_code in (200, 202), resp_up.text
                while True:
                    st_res = client.get(API + "/resume").json()
                    if st_res["status"] == "ready":
                        break
                    if st_res["status"] == "failed":
                        raise RuntimeError(f"Resume processing failed for {pdf_name}: {st_res}")
                    time.sleep(0.01)
                dt_up_ms = (time.perf_counter() - t_r0) * 1000.0
                this_pdf_upload_ms.append(dt_up_ms)
                resume_upload_latencies_ms.append(dt_up_ms)

            # Inspect stored resume & fragments (verify 64/16 segmentation)
            seeker_id = client.get(API + "/auth/me").json()["id"]
            stored_resume = client.portal.call(container.repos.resumes.get, seeker_id)
            assert stored_resume is not None and stored_resume.embedding is not None
            assert len(stored_resume.embedding) == 768
            for frag in stored_resume.fragments:
                assert stored_resume.text[frag.span_start : frag.span_end] == frag.text
                assert tok_counter(frag.text) <= CHUNK_WIDTH

            # Measure standalone ResumeProfile structuring time (3 repeats)
            this_prof_ms: list[float] = []
            for _ in range(3):
                prof = build_resume_profile(stored_resume.id, stored_resume.text, tok_counter)
                p_ms = prof.parse_seconds * 1000.0
                this_prof_ms.append(p_ms)
                resume_profile_latencies_ms.append(p_ms)

            # 5 uncached full-matching runs per PDF (25 total across 5 PDFs)
            this_uncached_ms: list[float] = []
            this_rules_ms: list[float] = []
            this_lr3_ms: list[float] = []
            this_lr3_calls: list[int] = []
            last_page: dict[str, Any] = {}
            last_e4_stats = None

            for _ in range(5):
                client.portal.call(container.database.pool.execute, "DELETE FROM match_cache")
                t_m0 = time.perf_counter()
                m_resp = client.post(API + "/matching/runs", json={"filters": {}})
                dt_m_ms = (time.perf_counter() - t_m0) * 1000.0
                assert m_resp.status_code == 201, m_resp.text
                last_page = m_resp.json()
                last_e4_stats = scorer.last_stats
                assert last_e4_stats is not None

                this_uncached_ms.append(dt_m_ms)
                full_match_uncached_ms.append(dt_m_ms)

                r_ms = last_e4_stats.rules_s * 1000.0
                l_ms = last_e4_stats.lr3_s * 1000.0
                this_rules_ms.append(r_ms)
                this_lr3_ms.append(l_ms)
                this_lr3_calls.append(last_e4_stats.lr3_pair_calls)

                rules_exec_ms_list.append(r_ms)
                lr3_exec_ms_list.append(l_ms)
                lr3_pair_calls_list.append(last_e4_stats.lr3_pair_calls)

            # 3 warm-cache full-matching runs per PDF (15 total across 5 PDFs)
            this_cached_ms: list[float] = []
            for _ in range(3):
                t_c0 = time.perf_counter()
                c_resp = client.post(API + "/matching/runs", json={"filters": {}})
                dt_c_ms = (time.perf_counter() - t_c0) * 1000.0
                assert c_resp.status_code == 201
                assert c_resp.json()["total"] == last_page["total"]
                this_cached_ms.append(dt_c_ms)
                full_match_cached_ms.append(dt_c_ms)

            # Inspect top matched vacancies & verify all quote/formula/100% invariants via API
            status_counts: Counter[str] = Counter()
            source_counts: Counter[str] = Counter()
            quote_char_lengths: list[int] = []
            top_details_summary: list[dict[str, Any]] = []

            for card in last_page["items"][:5]:
                det_resp = client.get(f"{API}/vacancies/{card['id']}")
                assert det_resp.status_code == 200, det_resp.text
                det = det_resp.json()
                assert det["match_percent"] == card["match_percent"]

                reqs = det["requirements"]
                applicable = [r for r in reqs if r["modality"] != "NOT_REQUIRED"]
                if det["match_percent"] == 100:
                    assert applicable, "100% cannot occur with 0 applicable requirements"
                    assert all(r["status"] == "covered" for r in applicable), (
                        f"100% violated invariant on {card['id']}: {[r['status'] for r in applicable]}"
                    )
                if any(r["status"] in ("partially_covered", "not_assessable") for r in applicable):
                    assert det["match_percent"] is None or det["match_percent"] <= 99

                for req in reqs:
                    st_name = req["status"]
                    status_counts[st_name] += 1
                    if req.get("decision_source"):
                        source_counts[req["decision_source"]] += 1
                    if st_name in ("covered", "partially_covered"):
                        assert req["resume_quote"], f"Missing quote on positive requirement in {card['id']}"
                        assert req["resume_quote_span"] is not None
                        assert len(req["evidence_spans"]) >= 1
                        reconstructed = "\n".join(
                            stored_resume.text[sp["span_start"] : sp["span_end"]] for sp in req["evidence_spans"]
                        )
                        assert reconstructed == req["resume_quote"], (
                            f"Quote mismatch vs exact spans in {pdf_name} / {card['id']}"
                        )
                        quote_char_lengths.append(len(req["resume_quote"]))
                    else:
                        assert req["resume_quote"] is None
                        assert req["evidence_spans"] == []

                top_details_summary.append({
                    "id": det["id"],
                    "title": det["title"],
                    "match_percent": det["match_percent"],
                    "unassessed_count": det["unassessed_count"],
                    "requirements_total": len(reqs),
                })

            # Also verify empty output & Candidate Retrieval filtering on isolated Chukotka ship-boilermaker vacancy
            empty_check = client.post(
                API + "/matching/runs",
                json={"filters": {"region_codes": ["8700000000000"]}},
            )
            assert empty_check.status_code == 201
            empty_page = empty_check.json()

            assert last_e4_stats is not None
            pdf_trial_reports.append({
                "pdf": pdf_name,
                "chars": len(stored_resume.text),
                "full_tokens": tok_counter(stored_resume.text),
                "chunks_64_16": len(stored_resume.fragments),
                "resume_upload_stats": stats_summary(this_pdf_upload_ms),
                "resume_profile_stats": stats_summary(this_prof_ms),
                "uncached_match_stats": stats_summary(this_uncached_ms),
                "cached_match_stats": stats_summary(this_cached_ms),
                "rules_exec_stats": stats_summary(this_rules_ms),
                "lr3_exec_stats": stats_summary(this_lr3_ms),
                "candidates_passed_threshold": last_page["total"],
                "e4_telemetry_per_run": {
                    "gate_na_reqs": last_e4_stats.gate_na_reqs,
                    "rule_decided_reqs": last_e4_stats.rule_decided_reqs,
                    "lr3_fallback_reqs": last_e4_stats.lr3_fallback_reqs,
                    "lr3_pair_calls": last_e4_stats.lr3_pair_calls,
                },
                "top5_verdict_statuses": dict(status_counts),
                "top5_decision_sources": dict(source_counts),
                "top5_quote_chars_mean": round(float(np.mean(quote_char_lengths)), 1) if quote_char_lengths else 0.0,
                "top5_quote_chars_max": max(quote_char_lengths) if quote_char_lengths else 0,
                "top_matches": top_details_summary,
                "irrelevant_region_filter_total": empty_page["total"],
            })

    summary = {
        "architecture": "GLiNER N13 -> Gate LR -> Candidate Retrieval (R03, cosine>=0.7325733304023743, RRF 0.9/0.1) -> Chunk Retrieval (64/16, Top-5, RRF 0.9/0.1, no cosine cutoff) -> E4 (Typed Rules + Frozen LR3) -> Coverage Summary",
        "locked_parameters": {
            "gate_threshold": scorer.gate.threshold,
            "candidate_cosine_threshold": CANDIDATE_COSINE_THRESHOLD,
            "chunk_width": CHUNK_WIDTH,
            "chunk_overlap": CHUNK_OVERLAP,
            "chunk_top_k": CHUNK_LIMIT,
            "chunk_cosine_threshold": None,
            "rrf_weights": [0.9, 0.1],
        },
        "active_ml_models": active_registry,
        "startup_seconds": round(boot_seconds, 2),
        "corpus": {
            "active_vacancies": len(all_vacancies),
            "demo_trudvsem_vacancies": len(demo_data),
            "domain_trial_vacancies": len(domain_data),
            "unique_gate_cache_entries": gate_cache_rows,
            "unique_assessable_requirement_vectors": req_emb_rows,
        },
        "performance": {
            "new_vacancy_processing_ms": stats_summary(vacancy_latencies_ms),
            "preliminary_resume_processing_ms": stats_summary(resume_upload_latencies_ms),
            "resume_profile_structuring_ms": stats_summary(resume_profile_latencies_ms),
            "full_matching_uncached_ms": stats_summary(full_match_uncached_ms),
            "full_matching_warm_cache_ms": stats_summary(full_match_cached_ms),
            "specialized_rules_only_ms": stats_summary(rules_exec_ms_list),
            "lr3_inference_only_ms": stats_summary(lr3_exec_ms_list),
            "lr3_pair_calls_per_uncached_run": {
                "min": min(lr3_pair_calls_list),
                "p50": int(round(percentile([float(x) for x in lr3_pair_calls_list], 50))),
                "p95": int(round(percentile([float(x) for x in lr3_pair_calls_list], 95))),
                "max": max(lr3_pair_calls_list),
                "mean": round(float(np.mean(lr3_pair_calls_list)), 1),
                "total_across_25_uncached_runs": sum(lr3_pair_calls_list),
            },
        },
        "pdf_trials": pdf_trial_reports,
        "per_vacancy_ingest_sample": per_vacancy_records[:10],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("STAGE_C_BENCH_OK")
    print(json.dumps(summary["performance"], ensure_ascii=False, indent=2))
    for item in pdf_trial_reports:
        print(
            f"PDF {item['pdf']}: chars={item['chars']} chunks={item['chunks_64_16']} "
            f"candidates={item['candidates_passed_threshold']} "
            f"uncached_p50={item['uncached_match_stats']['p50_ms']}ms "
            f"rules_p50={item['rules_exec_stats']['p50_ms']}ms "
            f"lr3_pairs={item['e4_telemetry_per_run']['lr3_pair_calls']} "
            f"irrelevant_filter_total={item['irrelevant_region_filter_total']} "
            f"top1={item['top_matches'][0]['title'] if item['top_matches'] else 'NONE'} "
            f"({item['top_matches'][0]['match_percent'] if item['top_matches'] else None}%)"
        )


if __name__ == "__main__":
    main()
