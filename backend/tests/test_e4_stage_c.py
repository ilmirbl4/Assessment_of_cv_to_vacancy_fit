"""Stage C verification suite for production E4 integration (Section 5 checks 1-8)."""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict

import numpy as np
import pytest
from tokenizers import Tokenizer

from app.domain.models import (
    Modality,
    RequirementStatus,
    RequirementType,
    RequirementVerdict,
    ResumeFragment,
    VacancyRequirement,
)
from app.ml.e4 import (
    ABSTAIN,
    E4_CACHE_SCHEMA,
    E4CoverageEngine,
    build_resume_profile,
)
from app.ml.factory import MlComponents
from app.ml.fragments import RuleResumeSegmenter
from app.ml.matcher import MatcherConfig, RequirementMatcher, coverage_summary
from app.ml.retrieval import CANDIDATE_COSINE_THRESHOLD, CHUNK_LIMIT, CHUNK_OVERLAP, CHUNK_WIDTH
from app.ml.user2 import REVISION
from app.repositories.postgres._mapping import vector_to_text
from app.repositories.postgres.candidate_index import document_features, publish_documents
from tests.conftest import API, ROOT, Encoder, Extractor, create_seeker, login, upload_ready
from tests.data import vacancy


@pytest.fixture(scope="module")
def e4_engine() -> E4CoverageEngine:
    model_dir = ROOT / "models/e4-coverage"
    if not (model_dir / "gate_lr.joblib").is_file():
        pytest.skip("Отсутствуют локальные артефакты models/e4-coverage")
    return E4CoverageEngine(str(model_dir), str(ROOT / "models/manifest.json"))


@pytest.fixture(scope="module")
def user2_tok() -> Tokenizer:
    tok_path = ROOT / "models/user2-base/tokenizer.json"
    if not tok_path.is_file():
        pytest.skip("Отсутствует локальный токенизатор models/user2-base/tokenizer.json")
    tok = Tokenizer.from_file(str(tok_path))
    tok.no_truncation()
    tok.no_padding()
    return tok


def _tok_len(tok: Tokenizer, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False).ids)


def _single_window_hits(
    text: str, cos: float = 0.85
) -> tuple[list[tuple[int, float, float, float]], list[tuple[int, int]]]:
    return [(0, cos, 2.5, 1.0 / 61.0)], [(0, len(text))]


@pytest.mark.unit
def test_locked_retrieval_and_e4_parameters(e4_engine: E4CoverageEngine) -> None:
    """Check that all Stage B / B+ locked parameters are loaded without drift."""
    assert CHUNK_WIDTH == 64
    assert CHUNK_OVERLAP == 16
    assert CHUNK_LIMIT == 5
    assert pytest.approx(0.7325733304023743, abs=1e-15) == CANDIDATE_COSINE_THRESHOLD
    assert e4_engine.gate.threshold == pytest.approx(0.450755143029518, abs=1e-15)
    assert len(e4_engine.lr3.NAMES) == 17


@pytest.mark.unit
def test_all_seven_specialized_handlers(e4_engine: E4CoverageEngine, user2_tok: Tokenizer) -> None:
    """Check 1: verify each of the 7 specialized handlers (QUALIFICATION, LANGUAGE, EDUCATION,
    CERTIFICATION, EXPERIENCE, HARD_SKILL, SOFT_SKILL) and explicit ABSTAIN semantics."""

    def cnt(s: str) -> int:
        return _tok_len(user2_tok, s)

    # 1. QUALIFICATION (triggered via rank/разряд)
    res_qual = "Опыт работы: слесарь механосборочных работ 5 разряда на машиностроительном заводе."
    prof_qual = build_resume_profile("r_qual", res_qual, cnt)
    hits, wins = _single_window_hits(res_qual)
    cls, spans, h_name, _ = e4_engine.evaluate_rule("слесарь 4 разряда", "QUALIFICATION", prof_qual, hits, wins)
    assert (cls, h_name) == (0, "QUALIFICATION") and spans and res_qual[spans[0].start : spans[0].end] == spans[0].text
    cls_p, _, _, _ = e4_engine.evaluate_rule("слесарь 6 разряда", "HARD_SKILL", prof_qual, hits, wins)
    assert cls_p == 1  # res_rank < req_rank -> PARTIALLY_COVERED
    cls_n, spans_n, _, _ = e4_engine.evaluate_rule("электрогазосварщик 6 разряда", "HARD_SKILL", prof_qual, hits, wins)
    assert cls_n == 2 and spans_n == []

    # 2. LANGUAGE
    res_lang = "Навыки: Английский язык — уровень B2 (Upper-Intermediate), чтение технической документации."
    prof_lang = build_resume_profile("r_lang", res_lang, cnt)
    hits, wins = _single_window_hits(res_lang)
    cls, spans, h_name, _ = e4_engine.evaluate_rule("Английский язык не ниже B1", "LANGUAGE", prof_lang, hits, wins)
    assert (cls, h_name) == (0, "LANGUAGE") and "Английский" in spans[0].text
    cls_p, _, _, _ = e4_engine.evaluate_rule("Свободный английский C1", "LANGUAGE", prof_lang, hits, wins)
    assert cls_p == 1
    cls_n, _, _, _ = e4_engine.evaluate_rule("Знание китайского языка", "LANGUAGE", prof_lang, hits, wins)
    assert cls_n == 2

    # 3. EDUCATION
    res_edu = "Образование: МГТУ им. Баумана, высшее техническое образование, диплом магистра информатики."
    prof_edu = build_resume_profile("r_edu", res_edu, cnt)
    hits, wins = _single_window_hits(res_edu)
    cls, spans, h_name, _ = e4_engine.evaluate_rule("Высшее техническое образование", "EDUCATION", prof_edu, hits, wins)
    assert (cls, h_name) == (0, "EDUCATION") and spans
    cls_med, _, _, _ = e4_engine.evaluate_rule("Высшее медицинское образование", "EDUCATION", prof_edu, hits, wins)
    assert cls_med == 2  # Regulated medical field absent -> NOT_COVERED

    res_eng = "Образование: МГТУ им. Баумана, высшее образование, факультет машиностроения."
    prof_eng = build_resume_profile("r_eng", res_eng, cnt)
    hits_eng, wins_eng = _single_window_hits(res_eng)
    cls_p, _, _, _ = e4_engine.evaluate_rule(
        "Высшее образование по направлению радиотехника", "EDUCATION", prof_eng, hits_eng, wins_eng
    )
    assert cls_p == 1  # Matching degree + engineering domain, different narrow specialty -> PARTIALLY_COVERED

    res_school = "Образование: Средняя общеобразовательная школа №12, 11 классов."
    prof_school = build_resume_profile("r_school", res_school, cnt)
    hits_s, wins_s = _single_window_hits(res_school)
    cls_n, _, _, _ = e4_engine.evaluate_rule("Высшее образование", "EDUCATION", prof_school, hits_s, wins_s)
    assert cls_n == 2

    # 4. CERTIFICATION (including domain enum "CERTIFICATE" -> "CERTIFICATION")
    res_cert = "Допуски: Водительское удостоверение категории B, C.\nУдостоверение по электробезопасности 4 группа."
    prof_cert = build_resume_profile("r_cert", res_cert, cnt)
    hits, wins = _single_window_hits(res_cert)
    cls, spans, h_name, _ = e4_engine.evaluate_rule(
        "Водительское удостоверение категории B", "CERTIFICATE", prof_cert, hits, wins
    )
    assert (cls, h_name) == (0, "CERTIFICATION") and "категории B" in spans[0].text
    cls_d, _, _, _ = e4_engine.evaluate_rule(
        "Водительское удостоверение категории D", "CERTIFICATE", prof_cert, hits, wins
    )
    assert cls_d == 2
    cls_el_p, _, _, _ = e4_engine.evaluate_rule(
        "5 группа по электробезопасности", "CERTIFICATION", prof_cert, hits, wins
    )
    assert cls_el_p == 1

    # 5. EXPERIENCE (multi-period summation + domain alignment)
    res_exp = (
        "Опыт работы:\n"
        "**Разработчик Python · 2020-01 — 2022-01**\nРазрабатывал backend сервисы на Python и PostgreSQL.\n"
        "**Старший разработчик Python · 2022-03 — 2024-03**\nПроектировал API на Python и FastAPI."
    )
    prof_exp = build_resume_profile("r_exp", res_exp, cnt)
    hits, wins = _single_window_hits(res_exp)
    cls, spans, h_name, _ = e4_engine.evaluate_rule(
        "Опыт работы разработчиком Python от 3 лет", "EXPERIENCE", prof_exp, hits, wins
    )
    assert (cls, h_name) == (0, "EXPERIENCE") and len(spans) >= 1
    cls_short, _, _, _ = e4_engine.evaluate_rule(
        "Опыт работы разработчиком Python от 6 лет", "EXPERIENCE", prof_exp, hits, wins
    )
    assert cls_short == 1  # ~49 months >= 0.5 * 72 months -> PARTIALLY_COVERED

    # 6. HARD_SKILL (exact lexical + cosine; partial multi-tool; abstain on negation/missing without false NOT_COVERED)
    res_hs = "Ключевые навыки: уверенное владение AutoCAD, разработка чертежей и схем."
    prof_hs = build_resume_profile("r_hs", res_hs, cnt)
    hits_hi, wins_hs = _single_window_hits(res_hs, cos=0.80)
    cls, spans, h_name, _ = e4_engine.evaluate_rule("Владение AutoCAD", "HARD_SKILL", prof_hs, hits_hi, wins_hs)
    assert (cls, h_name) == (0, "HARD_SKILL") and "AutoCAD" in spans[0].text
    cls_multi, _, _, _ = e4_engine.evaluate_rule(
        "Знание программ AutoCAD, ArchiCAD, Revit", "HARD_SKILL", prof_hs, hits_hi, wins_hs
    )
    assert cls_multi == 1  # 1 of 2 tools present -> PARTIALLY_COVERED
    cls_abs, _, _, _reason = e4_engine.evaluate_rule("Знание Kubernetes", "HARD_SKILL", prof_hs, hits_hi, wins_hs)
    assert cls_abs == ABSTAIN  # Absence of mention is NOT treated as direct rule proof of absence!

    # 7. SOFT_SKILL (conservative: abstains on generic trait without direct evidence; covered on explicit evidence)
    res_ss_no = "Инженер-конструктор. Проектирование узлов и агрегатов в САПР."
    prof_ss_no = build_resume_profile("r_ss_no", res_ss_no, cnt)
    hits_no, wins_no = _single_window_hits(res_ss_no, cos=0.72)
    cls_ss_abs, _, h_ss, _ = e4_engine.evaluate_rule("стрессоустойчивость", "SOFT_SKILL", prof_ss_no, hits_no, wins_no)
    assert (cls_ss_abs, h_ss) == (ABSTAIN, "SOFT_SKILL")

    res_ss_yes = "Личные качества и стиль работы: высокая стрессоустойчивость при работе с аварийными заявками."
    prof_ss_yes = build_resume_profile("r_ss_yes", res_ss_yes, cnt)
    hits_yes, wins_yes = _single_window_hits(res_ss_yes, cos=0.82)
    cls_ss_cov, spans_ss, _, _ = e4_engine.evaluate_rule(
        "стрессоустойчивость", "SOFT_SKILL", prof_ss_yes, hits_yes, wins_yes
    )
    assert cls_ss_cov == 0 and "стрессоустойчивость" in spans_ss[0].text.lower()


@pytest.mark.unit
def test_lr3_fallback_and_semantic_distinctions(e4_engine: E4CoverageEngine, user2_tok: Tokenizer) -> None:
    """Checks 2, 3, 4: verify ABSTAIN -> LR3 fallback, Gate -> NOT_ASSESSABLE, rule -> COVERED/NOT_COVERED,
    exact quotes & character spans."""
    resume_text = (
        "Опыт работы: инженер-программист Python, 2021-01 — 2024-06. "
        "Разрабатывал веб-сервисы, писал SQL-запросы и тесты.\n"
        "Образование: высшее техническое, МГТУ.\n"
        "Языки: Английский язык — B2."
    )
    fragments = [
        ResumeFragment(0, resume_text[:112], 0, 112),
        ResumeFragment(1, resume_text[90:], 90, len(resume_text)),
    ]
    phrases = [f.text for f in fragments]
    # Synthetic unit vectors for retrieval
    chunk_vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    reqs = [
        # 1. GATE_NA -> NOT_ASSESSABLE ("разряд 4 6" has p_na >= 0.450755)
        VacancyRequirement(RequirementType.CERTIFICATE, "разряд 4 6", "requirements", 0, 10),
        # 2. TYPED_RULE COVERED (LANGUAGE)
        VacancyRequirement(RequirementType.LANGUAGE, "Английский язык B1", "requirements", 12, 30),
        # 3. TYPED_RULE NOT_COVERED (LANGUAGE missing)
        VacancyRequirement(RequirementType.LANGUAGE, "Немецкий язык B2", "requirements", 32, 48),
        # 4. ABSTAIN -> LR3_FALLBACK (SOFT_SKILL without literal word in resume)
        VacancyRequirement(RequirementType.SOFT_SKILL, "коммуникабельность", "requirements", 50, 68),
    ]
    req_vecs = {r.text: [1.0, 0.0, 0.0] for r in reqs}

    matcher = RequirementMatcher(e4_engine, MatcherConfig(phrases_per_requirement=5), Encoder())
    results = matcher.match(
        [("vac-1", reqs)],
        phrases,
        req_vecs,
        chunk_vecs,
        resume_id="res-1",
        resume_text=resume_text,
        resume_fragments=fragments,
        tok_size_fn=lambda s: _tok_len(user2_tok, s),
    )
    assert len(results) == 1
    verdicts = {v.text: v for v in results[0].verdicts}
    stats = e4_engine.last_stats
    assert stats is not None
    assert stats.gate_na_reqs == 1
    assert stats.rule_decided_reqs == 2
    assert stats.lr3_fallback_reqs == 1
    assert stats.lr3_pair_calls == 2  # 2 chunks scored by LR3 only for the 1 ABSTAIN requirement!

    assert verdicts["разряд 4 6"].status == RequirementStatus.NOT_ASSESSABLE
    assert verdicts["разряд 4 6"].decision_source == "GATE"
    assert verdicts["разряд 4 6"].resume_quote is None and verdicts["разряд 4 6"].quote_spans == ()

    v_lang_c = verdicts["Английский язык B1"]
    assert v_lang_c.status == RequirementStatus.COVERED
    assert v_lang_c.decision_source == "TYPED_RULE"
    assert v_lang_c.resume_quote is not None and len(v_lang_c.quote_spans) == 1
    sa, sb = v_lang_c.quote_spans[0]
    assert resume_text[sa:sb] == v_lang_c.resume_quote

    v_lang_n = verdicts["Немецкий язык B2"]
    assert v_lang_n.status == RequirementStatus.NOT_COVERED
    assert v_lang_n.decision_source == "TYPED_RULE"
    assert v_lang_n.resume_quote is None and v_lang_n.quote_spans == ()

    v_lr3 = verdicts["коммуникабельность"]
    assert v_lr3.decision_source == "LR3_FALLBACK"
    assert v_lr3.status in {
        RequirementStatus.COVERED,
        RequirementStatus.PARTIALLY_COVERED,
        RequirementStatus.NOT_COVERED,
    }


@pytest.mark.unit
def test_final_matching_formula_and_no_false_100_percent() -> None:
    """Checks 5 & 6: verify coverage_summary formula and strict absence of 100% when any requirement
    is PARTIALLY_COVERED or NOT_ASSESSABLE."""
    # Even 249 COVERED + 1 PARTIALLY_COVERED (99.8%) must NEVER round to 100%
    almost = [RequirementVerdict(i, f"r{i}", RequirementStatus.COVERED, "q") for i in range(1, 250)]
    almost.append(RequirementVerdict(250, "r250", RequirementStatus.PARTIALLY_COVERED, "q"))
    cov_almost = coverage_summary(almost)
    assert cov_almost.percent == 99

    # 249 COVERED + 1 NOT_ASSESSABLE must NEVER produce 100%
    with_na = [RequirementVerdict(i, f"r{i}", RequirementStatus.COVERED, "q") for i in range(1, 250)]
    with_na.append(RequirementVerdict(250, "r250", RequirementStatus.NOT_ASSESSABLE, None))
    cov_na = coverage_summary(with_na)
    assert cov_na.percent == 99 and cov_na.unassessed == 1

    # NOT_REQUIRED modality is excluded from denominator; all remaining COVERED -> 100%
    r_cov = VacancyRequirement(RequirementType.HARD_SKILL, "Python", "requirements", 0, 6, modality=Modality.REQUIRED)
    r_not_req = VacancyRequirement(
        RequirementType.EXPERIENCE, "Без опыта", "requirements", 8, 17, modality=Modality.NOT_REQUIRED
    )
    cov_100 = coverage_summary(
        [
            RequirementVerdict(1, "Python", RequirementStatus.COVERED, "Python", r_cov),
            RequirementVerdict(2, "Без опыта", RequirementStatus.NOT_ASSESSABLE, None, r_not_req),
        ]
    )
    assert cov_100.percent == 100 and cov_100.lower == 1.0


@pytest.mark.unit
def test_exact_stage_b_plus_parity_on_full300(e4_engine: E4CoverageEngine, user2_tok: Tokenizer) -> None:
    """Check 8: verify that production E4CoverageEngine + RequirementMatcher reproduces saved Stage B+
    E4_typed_lr3 results on all 300 requirements across 45 full resumes (statuses, quotes, spans, LR3 calls)."""
    b_dir = ROOT / "FINALIZATION_/FINALIZATION_B"
    ds_zip = ROOT.parent / "Retrieval/ce_v3_1_final_dataset.zip"
    pred_path = ROOT / "FINALIZATION_B_PLUS/predictions.jsonl"
    if not (b_dir.exists() and ds_zip.exists() and pred_path.exists()):
        pytest.skip("Артефакты Stage B+ не найдены по ожидаемым путям")

    with zipfile.ZipFile(ds_zip) as zf:
        rows = [json.loads(line) for line in zf.open("ce_v3_1_final/validation_resume_coverage.jsonl")]
    saved_e4 = [
        json.loads(line)
        for line in pred_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line)["config"] == "E4_typed_lr3"
    ]
    assert len(rows) == 300 and len(saved_e4) == 300

    vecs: dict[str, np.ndarray] = {}
    for npz_file in sorted(b_dir.glob("vec_*.npz")):
        with np.load(npz_file, allow_pickle=False) as z:
            vecs.update(zip(z["keys"], z["vectors"], strict=False))

    def vget(role: str, text: str) -> list[float]:
        import hashlib

        key = hashlib.sha256((REVISION + "\0" + role + "\0" + text).encode()).hexdigest()
        return vecs[key].tolist()

    windows_by_resume: dict[str, list[tuple[int, int]]] = json.loads(
        (b_dir / "full_offsets.json").read_text(encoding="utf-8")
    )["w64"]

    by_resume: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        by_resume[row["resume_id"]].append((idx, row))

    matcher = RequirementMatcher(e4_engine, MatcherConfig(phrases_per_requirement=5), Encoder())

    def tok_fn(s: str) -> int:
        return _tok_len(user2_tok, s)

    label_map = {
        RequirementStatus.COVERED: "COVERED",
        RequirementStatus.PARTIALLY_COVERED: "PARTIALLY_COVERED",
        RequirementStatus.NOT_COVERED: "NOT_COVERED",
        RequirementStatus.NOT_ASSESSABLE: "NOT_ASSESSABLE",
    }
    type_map = {
        "HARD_SKILL": RequirementType.HARD_SKILL,
        "SOFT_SKILL": RequirementType.SOFT_SKILL,
        "EXPERIENCE": RequirementType.EXPERIENCE,
        "EDUCATION": RequirementType.EDUCATION,
        "LANGUAGE": RequirementType.LANGUAGE,
        "CERTIFICATION": RequirementType.CERTIFICATE,  # Tests CERTIFICATE -> CERTIFICATION mapping too!
    }

    actual_by_idx: dict[int, RequirementVerdict] = {}
    total_lr3_pairs = 0
    total_rules = 0
    total_lr3_reqs = 0
    total_gate_na = 0

    for rid, items in by_resume.items():
        r_text = items[0][1]["chunk_text"]
        wins = windows_by_resume[rid]
        fragments = [ResumeFragment(j, r_text[a:b], a, b) for j, (a, b) in enumerate(wins)]
        phrases = [f.text for f in fragments]
        chunk_vecs = [vget("document", p) for p in phrases]

        vac_reqs: list[VacancyRequirement] = []
        req_vecs: dict[str, list[float]] = {}
        for idx, row in items:
            txt = row["requirement_text"]
            vac_reqs.append(
                VacancyRequirement(
                    type=type_map[row["requirement_type"]],
                    text=txt,
                    source_field="requirements",
                    span_start=idx * 10,
                    span_end=idx * 10 + len(txt),
                )
            )
            req_vecs[txt] = vget("query", txt)

        res = matcher.match(
            [(f"vac_{rid}", vac_reqs)],
            phrases,
            req_vecs,
            chunk_vecs,
            resume_id=rid,
            resume_text=r_text,
            resume_fragments=fragments,
            tok_size_fn=tok_fn,
        )
        assert e4_engine.last_stats is not None
        total_lr3_pairs += e4_engine.last_stats.lr3_pair_calls
        total_rules += e4_engine.last_stats.rule_decided_reqs
        total_lr3_reqs += e4_engine.last_stats.lr3_fallback_reqs
        total_gate_na += e4_engine.last_stats.gate_na_reqs

        for (idx, _row), verdict in zip(items, res[0].verdicts, strict=True):
            actual_by_idx[idx] = verdict

    assert len(actual_by_idx) == 300
    assert total_gate_na == 10
    assert total_rules == 75
    assert total_lr3_reqs == 215
    assert total_lr3_pairs == 953

    for idx, expected in enumerate(saved_e4):
        assert expected["row_index"] == idx
        verdict = actual_by_idx[idx]
        assert label_map[verdict.status] == expected["pred_label"], f"Row {idx} status mismatch"
        exp_spans = tuple((int(sp["start"]), int(sp["end"])) for sp in expected["evidence_spans"])
        assert verdict.quote_spans == exp_spans, f"Row {idx} spans mismatch"
        if exp_spans:
            exp_quote = "\n".join(sp["text"] for sp in expected["evidence_spans"])
            assert verdict.resume_quote == exp_quote, f"Row {idx} quote mismatch"
        else:
            assert verdict.resume_quote is None


@pytest.mark.integration
def test_e4_db_roundtrip_cache_isolation_and_candidate_filtering(make_stand, tmp_path) -> None:
    """Checks 3, 4, 7 & Section 4: verify E4 end-to-end DB/API persistence, stale FRIDA cache rejection,
    safe handling of previously loaded vacancies, and Candidate Retrieval cosine filtering + empty output."""

    class TypedExtractor(Extractor):
        def extract(self, vac):
            mapping = {
                "Английский язык B1": RequirementType.LANGUAGE,
                "Высшее образование по направлению радиотехника": RequirementType.EDUCATION,
                "Немецкий язык C1": RequirementType.LANGUAGE,
                "разряд 4 6": RequirementType.CERTIFICATE,
            }
            reqs = []
            cursor = 0
            for part in vac.requirements.split(";"):
                text = part.lstrip("- ").strip()
                if text:
                    start = cursor + part.index(text)
                    reqs.append(
                        VacancyRequirement(
                            mapping.get(text, RequirementType.HARD_SKILL),
                            text,
                            "requirements",
                            start,
                            start + len(text),
                        )
                    )
                cursor += len(part) + 1
            return reqs

    source = tmp_path / "e4_cases.json"
    cases = [
        vacancy(
            1,
            requirement={"experience": 0},
            requirements=(
                "Английский язык B1; Высшее образование по направлению радиотехника; Немецкий язык C1; разряд 4 6"
            ),
        ),
        vacancy(2, requirement={"experience": 0}, requirements="Английский язык B1"),
    ]
    source.write_text(json.dumps({"vacancies": cases}, ensure_ascii=False))

    engine = E4CoverageEngine(str(ROOT / "models/e4-coverage"), str(ROOT / "models/manifest.json"))
    ml = MlComponents(TypedExtractor(), RuleResumeSegmenter(), Encoder(), engine)

    with make_stand(test_ml=ml, overrides={"initial_vacancies_path": str(source)}) as stand:
        client = stand.client
        create_seeker(stand)
        login(client)

        from tests.data import docx

        resume_body = (
            "Образование: МГТУ им. Баумана, высшее образование, факультет машиностроения.\n"
            "Иностранные языки: Английский язык — уровень B2 (Upper-Intermediate).\n"
            "Опыт работы: инженер-разработчик Python."
        )
        upload_ready(client, content=docx(resume_body))

        # Poison match_cache with a stale FRIDA schema entry and drop gate/embedding caches
        # to verify both stale FRIDA cache rejection AND safe handling of previously loaded vacancies!
        resume_id = stand.sql("SELECT id::text FROM resume LIMIT 1")
        vac1_id = stand.sql("SELECT id FROM vacancy WHERE source_id='v001'")
        vac1_hash = stand.sql("SELECT content_hash FROM vacancy WHERE source_id='v001'")
        pid = stand.app.state.container.matching._pipeline_id
        stand.sql(
            """INSERT INTO match_cache(resume_id, vacancy_id, pipeline_id, content_hash, result)
            VALUES($1::uuid, $2, $3, $4, $5::jsonb)""",
            resume_id,
            vac1_id,
            pid,
            vac1_hash,
            {"schema": "frida4-verdict-v2", "percent": 100, "score": 1.0, "verdicts": []},
            method="execute",
        )
        stand.sql("DELETE FROM requirement_gate_cache", method="execute")
        stand.sql("DELETE FROM requirement_embedding", method="execute")

        resp = client.post(API + "/matching/runs", json={"filters": {}})
        assert resp.status_code == 201, resp.text
        page = resp.json()
        by_id = {item["id"]: item for item in page["items"]}
        assert by_id["v002"]["match_percent"] == 100
        # v001 has 1 COVERED (1.0) + 1 PARTIALLY_COVERED (0.5) + 1 NOT_COVERED (0.0) + 1 NOT_ASSESSABLE -> 1.5/4 = 38%
        assert by_id["v001"]["match_percent"] == 38
        assert by_id["v001"]["unassessed_count"] == 1

        # Verify match_cache was overwritten with E4_CACHE_SCHEMA, rejecting stale FRIDA schema
        cached_schema = stand.sql(
            "SELECT result->>'schema' FROM match_cache WHERE vacancy_id=$1 AND pipeline_id=$2",
            vac1_id,
            pid,
        )
        assert cached_schema == E4_CACHE_SCHEMA

        # Verify all 4 classes, exact quotes, spans, and decision_source via both current run and detail endpoint
        detail = client.get(API + "/vacancies/v001").json()
        assert detail["match_percent"] == 38
        reqs_out = {r["text"]: r for r in detail["requirements"]}
        assert reqs_out["Английский язык B1"]["status"] == "covered"
        assert reqs_out["Высшее образование по направлению радиотехника"]["status"] == "partially_covered"
        assert reqs_out["Немецкий язык C1"]["status"] == "not_covered"
        assert reqs_out["разряд 4 6"]["status"] == "not_assessable"

        eng_out = reqs_out["Английский язык B1"]
        assert eng_out["decision_source"] == "TYPED_RULE"
        assert eng_out["resume_quote"] and "Английский" in eng_out["resume_quote"]
        assert eng_out["resume_quote_span"] is not None
        assert len(eng_out["evidence_spans"]) == 1
        assert reqs_out["Немецкий язык C1"]["resume_quote"] is None
        assert reqs_out["Немецкий язык C1"]["evidence_spans"] == []
        assert reqs_out["разряд 4 6"]["resume_quote"] is None

        # Verify Candidate Retrieval threshold filtering (0.7325733304023743) & empty output without backfilling
        async def check_candidate_threshold(container) -> None:
            repo = container.repos.vacancies
            db = container.database
            q_vec = [1.0, 0.0, *([0.0] * 766)]
            # Vacancy 1: cosine = 0.72 (< 0.7325733304023743), even with strong BM25 match -> MUST BE FILTERED OUT
            low_vec = [0.72, float(np.sqrt(1.0 - 0.72**2)), *([0.0] * 766)]
            # Vacancy 2: cosine = 0.80 (>= 0.7325733304023743) -> PASSES
            high_vec = [0.80, float(np.sqrt(1.0 - 0.80**2)), *([0.0] * 766)]

            async with db.pool.acquire() as conn, conn.transaction():
                m_id = await conn.fetchval(
                    """INSERT INTO ml_model(kind,name,version,artifact_uri,embedding_dim,config)
                    VALUES('bi_encoder','cand-thr-test','v1','local',768,'{}') RETURNING id"""
                )
                v_rows = await conn.fetch(
                    "SELECT id, source_id, content_hash, embedding_input_hash FROM vacancy ORDER BY source_id"
                )
                for row, vec, _txt in zip(
                    v_rows,
                    [low_vec, high_vec],
                    ["python инженер инженер", "другой текст"],
                    strict=True,
                ):
                    await conn.execute(
                        """INSERT INTO vacancy_embedding(
                            vacancy_id,model_id,dim,embedding,content_hash,embedding_input_hash
                        )
                        VALUES($1,$2,768,$3::text::halfvec,$4,$5)""",
                        row["id"],
                        m_id,
                        vector_to_text(vec),
                        row["content_hash"],
                        row["embedding_input_hash"],
                    )
                docs = [
                    (
                        row["id"],
                        row["source_id"],
                        txt,
                        row["embedding_input_hash"],
                        document_features(txt),
                    )
                    for row, txt in zip(v_rows, ["python инженер инженер", "другой текст"], strict=True)
                ]
                await publish_documents(conn, m_id, docs)

            active = repo._active
            prev = (active.bi_id, active.bi_dim, active.hybrid)
            active.bi_id, active.bi_dim, active.hybrid = m_id, 768, True
            try:
                from app.domain.models import MatchFilters

                await container.repos.models.index()
                passed = await repo.search_candidates(q_vec, MatchFilters(), 100, query_text="python инженер")
                assert [c.id for c in passed] == ["v002"]

                # Orthogonal query (cosine = 0.0 < threshold for all vacancies) -> empty result []
                ortho_vec = [0.0, 0.0, 1.0, *([0.0] * 765)]
                empty = await repo.search_candidates(ortho_vec, MatchFilters(), 100, query_text="python инженер")
                assert empty == []
            finally:
                active.bi_id, active.bi_dim, active.hybrid = prev

        stand.client.portal.call(check_candidate_threshold, stand.app.state.container)
