"""Experimental coverage architectures E1, E2, E3, and E4 for Stage B+.

- E1: Semantic baseline (USER2 cosine similarity + 2 thresholds; cosine is NOT treated as probability).
- E2: Lexical baseline (normalized stems, key terms, bigrams, Stage B PairFeatures, negations & numeric bounds).
- E3: Typed matching (7 conservative specialized handlers with explicit ABSTAIN when uncertain).
- E4: Hybrid typed matching + frozen Stage B LR3 fallback on abstentions.
"""

from __future__ import annotations

import re
import time

import numpy as np
from common import ABSTAIN, ChunkRetrievalBundle, LR3Runtime, load_gate_decisions
from resume_profile import (
    EDU_DOMAINS,
    LANGUAGE_PATTERNS,
    ROMAN_TO_INT,
    WORD_NUM_TO_INT,
    ResumeProfile,
    ResumeSpan,
    build_resume_profile,
    parse_driver_categories,
    parse_lang_level,
)
from text_norm import (
    extract_numeric_constraints,
    has_negated_stem,
    key_tokens_and_stems,
    norm_text,
    norm_tokens,
    parse_required_months,
    stem_seq,
    stem_word,
)


# ---------------------------------------------------------------------------
# E1 — Semantic Baseline (USER2 cosine + 2 thresholds)
# ---------------------------------------------------------------------------
def run_e1_semantic(
    bundle: ChunkRetrievalBundle,
    t_low: float,
    t_high: float,
    k: int = 5,
) -> tuple[list[dict], dict[str, float]]:
    assert t_low < t_high
    gate_na, _ = load_gate_decisions(bundle.rows)
    topk = bundle.select_topk(k)

    t0 = time.perf_counter()
    preds: list[dict] = []
    for i, (r, hits) in enumerate(zip(bundle.rows, topk, strict=True)):
        if gate_na[i]:
            preds.append({"pred": 3, "reason": "GATE_NA"})
            continue
        if not hits:
            preds.append({"pred": 2, "reason": "NO_RETRIEVED_EVIDENCE"})
            continue
        best_j, best_cos, _, _ = max(hits, key=lambda h: h[1])
        if best_cos >= t_high:
            cls = 0
        elif best_cos >= t_low:
            cls = 1
        else:
            cls = 2

        item: dict = {
            "pred": cls,
            "score_kind": "cosine_similarity",
            "score": float(best_cos),
            "reason": "E1_COSINE_THRESHOLD",
        }
        if cls in (0, 1):
            rid = r["resume_id"]
            a, b = bundle.windows[rid][best_j]
            item["resume_id"] = rid
            item["start"] = a
            item["end"] = b
            item["evidence_spans"] = [{"start": a, "end": b, "text": bundle.texts[rid][a:b]}]
        preds.append(item)

    matching_s = time.perf_counter() - t0
    return preds, {"resume_struct_s": 0.0, "ranking_s": bundle.ranking_s, "matching_s": matching_s}


# ---------------------------------------------------------------------------
# E2 — Lexical Baseline (stems, bigrams, Stage B PairFeatures, negation & numbers)
# ---------------------------------------------------------------------------
def _lexical_chunk_score(rt: LR3Runtime, req: str, chunk: str, req_type: str, req_num: dict) -> tuple[float, bool]:
    """Return (lexical_score, cap_to_partial) using Stage B lexical features + key-term stems/bigrams."""
    feats = rt.lexical_one(req, chunk, req_type)
    bm25, q_ov, jacc, _ql, _cl, q_nums, _num_ov, miss_num, q_neg, c_neg = feats[:10]

    q_kt, q_ks = key_tokens_and_stems(req)
    c_kt, c_ks = key_tokens_and_stems(chunk)
    c_all_stems = set(stem_seq(chunk))

    if not q_ks:
        q_kt = norm_tokens(req)
        q_ks = stem_seq(req)

    q_ks_unique = list(dict.fromkeys(q_ks))
    matched_stems = {st for st in q_ks_unique if st in c_all_stems}

    # Check local negation conflict: chunk negates a matched stem while query itself has no negation
    if matched_stems and not q_neg and c_neg and has_negated_stem(chunk, matched_stems):
        return 0.0, False

    # IDF-weighted key-term stem recall using Stage B Fit DF statistics
    weights = [max(0.5, rt.idf(tok)) for tok in q_kt] if q_kt else [1.0 for _ in q_ks]
    tot_w = sum(weights) or 1.0
    hit_w = sum(w for tok, st, w in zip(q_kt or q_ks, q_ks, weights) if st in c_all_stems)
    kw_cov = hit_w / tot_w

    # Key-stem bigram phrase overlap
    if len(q_ks) >= 2 and len(c_ks) >= 2:
        q_bg = set(zip(q_ks, q_ks[1:]))
        c_bg = set(zip(c_ks, c_ks[1:]))
        bg_cov = len(q_bg & c_bg) / len(q_bg)
    else:
        bg_cov = kw_cov

    bm_norm = min(1.0, bm25 / 12.0)
    score = 0.55 * kw_cov + 0.15 * q_ov + 0.15 * bm_norm + 0.15 * bg_cov + 0.05 * jacc

    # Numeric constraint enforcement
    cap_partial = False
    if req_num["exact_codes"]:
        c_norm = norm_text(chunk).replace(",", ".")
        missing_exact = [code for code in req_num["exact_codes"] if code not in c_norm]
        if missing_exact:
            cap_partial = True
            score *= 0.65
    elif q_nums > 0 and miss_num:
        # Check if requirement has duration bound and chunk has an explicit smaller duration
        c_months, _ = parse_required_months(chunk)
        if req_num["min_months"] and c_months is not None:
            if c_months < req_num["min_months"]:
                cap_partial = True
                score *= 0.75
        else:
            cap_partial = True
            score *= 0.80

    return float(score), cap_partial


def run_e2_lexical(
    bundle: ChunkRetrievalBundle,
    rt: LR3Runtime,
    lex_low: float,
    lex_high: float,
    k: int = 5,
) -> tuple[list[dict], dict[str, float]]:
    assert lex_low < lex_high
    gate_na, _ = load_gate_decisions(bundle.rows)
    topk = bundle.select_topk(k)

    t0 = time.perf_counter()
    preds: list[dict] = []
    for i, (r, hits) in enumerate(zip(bundle.rows, topk, strict=True)):
        if gate_na[i]:
            preds.append({"pred": 3, "reason": "GATE_NA"})
            continue
        if not hits:
            preds.append({"pred": 2, "reason": "NO_RETRIEVED_EVIDENCE"})
            continue

        rid = r["resume_id"]
        req_txt = r["requirement_text"]
        req_typ = r["requirement_type"]
        req_num = extract_numeric_constraints(req_txt)

        best_j = hits[0][0]
        best_s = -1.0
        best_cap = False
        for j, _cos, _bm, _rrf in hits:
            s, cap = _lexical_chunk_score(rt, req_txt, bundle.chunks[rid][j], req_typ, req_num)
            if s > best_s:
                best_s = s
                best_j = j
                best_cap = cap

        if best_s >= lex_high and not best_cap:
            cls = 0
        elif best_s >= lex_low:
            cls = 1
        else:
            cls = 2

        item: dict = {
            "pred": cls,
            "score_kind": "lexical_overlap_score",
            "score": float(best_s),
            "reason": "E2_LEXICAL_THRESHOLD",
        }
        if cls in (0, 1):
            a, b = bundle.windows[rid][best_j]
            item["resume_id"] = rid
            item["start"] = a
            item["end"] = b
            item["evidence_spans"] = [{"start": a, "end": b, "text": bundle.texts[rid][a:b]}]
        preds.append(item)

    matching_s = time.perf_counter() - t0
    return preds, {"resume_struct_s": 0.0, "ranking_s": bundle.ranking_s, "matching_s": matching_s}


# ---------------------------------------------------------------------------
# E3 — Typed Matching (7 specialized handlers with conservative abstention)
# ---------------------------------------------------------------------------
_QUAL_TRIGGER_RE = re.compile(
    r"\b(?:[1-8]\s*(?:-?[йгому]+\s*)?разряд\w*|разряд\w*\s+не\s+ниже|"
    r"(?:высш\w*|перв\w*|втор\w*)\s+(?:квалификационн\w*\s+)?категори\w*|"
    r"квалификационн\w*\s+(?:категори\w*|уров\w*|разряд\w*)|классн\w*\s+чин\w*)\b",
    re.I,
)
_DRIVER_GUARD_RE = re.compile(r"\b(?:водительск\w*|прав\w*\s+категори\w*|тракторист\w*|тракторн\w*)\b", re.I)

# Abstract single-trait soft skills where absence of self-description is NOT evidence of absence
_ABSTRACT_TRAIT_STEMS = frozenset({
    stem_word(w)
    for w in (
        "ответственность", "ответсвенность", "аккуратность", "внимательность", "дисциплинированность",
        "исполнительность", "коммуникабельность", "пунктуальность", "стрессоустойчивость",
        "доброжелательность", "добросовестность", "добросовестно", "честность", "порядочность",
        "вежливость", "тактичность", "инициативность", "самостоятельность", "обучаемость",
        "трудолюбие", "отзывчивость", "терпеливость", "толерантность", "хладнокровие",
        "многозадачность", "целеустремленность", "стрессоустойчивый", "ответственный",
        "системно", "аналитический", "активность", "энергичность", "усидчивость",
    )
})


def _extract_quoted_groups(text: str) -> list[tuple[str, ...]]:
    """Extract stem tuples for quoted specialty/certificate phrases ("..." or «...»)."""
    groups = []
    for m in re.finditer(r'["«]([^"»]{3,80})["»]', text):
        _, ks = key_tokens_and_stems(m.group(1))
        if ks:
            groups.append(ks)
    return groups


def _best_spans_in_window(profile: ResumeProfile, win_a: int, win_b: int, target_stems: set[str]) -> list[ResumeSpan]:
    """Select atomic non-wish line/sentence span(s) inside a chunk window matching target stems."""
    overlapping = [
        sp for sp in profile.spans if not sp.is_wish and sp.end > win_a and sp.start < win_b
    ]
    if not overlapping:
        return []
    scored = sorted(
        overlapping,
        key=lambda sp: (len(sp.stem_set & target_stems), -sp.start),
        reverse=True,
    )
    if target_stems and (scored[0].stem_set & target_stems):
        chosen = [scored[0]]
        rem = target_stems - set(scored[0].stem_set)
        if rem and len(scored) > 1 and (scored[1].stem_set & rem):
            chosen.append(scored[1])
        chosen.sort(key=lambda sp: sp.start)
        return chosen
    return [overlapping[0]]


def handle_qualification(req_text: str, profile: ResumeProfile) -> tuple[int, list[ResumeSpan], str]:
    nt = norm_text(req_text)
    rm = re.search(r"\b([1-8])\s*(?:-?[йгому]+\s*)?разряд\w*", nt)
    req_rank = int(rm.group(1)) if rm else None

    req_cat = None
    if not _DRIVER_GUARD_RE.search(nt):
        cm = re.search(r"\b(высш\w*|перв\w*|втор\w*|1|2)\s*(?:квалификационн\w*\s+)?категори\w*", nt)
        if cm:
            cw = cm.group(1)
            req_cat = 3 if cw.startswith("высш") else (2 if (cw.startswith("перв") or cw == "1") else 1)

    qm = re.search(r"\b([1-9]|перв\w*|втор\w*|трет\w*|четверт\w*)\s*квалификационн\w*\s+уров\w*", nt)
    req_ql = None
    if qm:
        qw = qm.group(1)
        req_ql = int(qw) if qw.isdigit() else int(WORD_NUM_TO_INT.get(qw, 0)) or None

    if req_rank is None and req_cat is None and req_ql is None:
        return ABSTAIN, [], "QUAL_UNPARSED"

    _, q_ks = key_tokens_and_stems(req_text)
    qual_stop = {stem_word(w) for w in ("разряд", "категория", "квалификация", "квалификационный", "уровень", "высшая", "первая", "вторая", "удостоверение", "свидетельство", "рабочий")}
    prof_stems = {s for s in q_ks if s not in qual_stop}

    if not profile.qual_entries:
        return 2, [], "QUAL_NOT_FOUND_IN_RESUME"

    for qe in profile.qual_entries:
        if prof_stems and not (qe.stems & prof_stems) and not (profile.all_confirmed_stems & prof_stems):
            continue
        if req_rank is not None and qe.rank is not None:
            return (0 if qe.rank >= req_rank else 1), [qe.span], "QUAL_RANK_CMP"
        if req_cat is not None and qe.category is not None:
            return (0 if qe.category >= req_cat else 1), [qe.span], "QUAL_CAT_CMP"
        if req_ql is not None and qe.qual_level is not None:
            return (0 if qe.qual_level >= req_ql else 1), [qe.span], "QUAL_LEVEL_CMP"

    return 2, [], "QUAL_MISMATCH"


def handle_language(req_text: str, profile: ResumeProfile) -> tuple[int, list[ResumeSpan], str]:
    nt = norm_text(req_text)
    target_langs = [lid for lid, pat in LANGUAGE_PATTERNS.items() if pat.search(nt)]
    generic_foreign = bool(re.search(r"\bиностранн\w*\s+язык\w*\b", nt))

    # Guard against NER tag noise (e.g. 'основ Конституции РФ', 'законодательства о гражданской службе')
    if not target_langs and not generic_foreign:
        return ABSTAIN, [], "LANG_NO_LANGUAGE_ENTITY"

    req_level = parse_lang_level(nt)

    matched: list = []
    if generic_foreign:
        matched = [le for le in profile.lang_entries if le.lang != "ru"]
    else:
        matched = [le for le in profile.lang_entries if le.lang in target_langs]

    if not matched:
        return 2, [], "LANG_ABSENT_IN_RESUME"

    best = max(matched, key=lambda le: le.level or 2)
    cv_level = best.level
    if req_level is None:
        if cv_level == 1:
            return 1, [best.span], "LANG_BASIC_ONLY"
        return 0, [best.span], "LANG_PRESENT"
    if cv_level is None:
        return (1 if req_level >= 3 else 0), [best.span], "LANG_UNSPECIFIED_LEVEL"
    if cv_level >= req_level:
        return 0, [best.span], "LANG_LEVEL_MET"
    return 1, [best.span], "LANG_LEVEL_LOWER"


def handle_certification(req_text: str, profile: ResumeProfile) -> tuple[int, list[ResumeSpan], str]:
    nt = norm_text(req_text)

    if re.search(r"\b(?:медицинск\w*\s+книжк\w*|санитарн\w*\s+книжк\w*|лмк|санитарн\w*\s+минимум|санминимум)\b", nt):
        hits = [c for c in profile.cert_entries if c.kind == "med_book"]
        return (0, [hits[0].span], "CERT_MEDBOOK_HIT") if hits else (2, [], "CERT_MEDBOOK_ABSENT")

    if re.search(r"\b(?:медицинск\w*\s+осмотр\w*|медосмотр\w*|приказ\w*\s*(?:№\s*)?(?:29н|302н))\b", nt):
        hits = [c for c in profile.cert_entries if c.kind == "med_exam"]
        return (0, [hits[0].span], "CERT_MEDEXAM_HIT") if hits else (2, [], "CERT_MEDEXAM_ABSENT")

    if re.search(r"\b(?:отсутств\w*\s+судимост\w*|несудимост\w*)\b", nt):
        hits = [c for c in profile.cert_entries if c.kind == "no_criminal"]
        return (0, [hits[0].span], "CERT_NOCRIM_HIT") if hits else (2, [], "CERT_NOCRIM_ABSENT")

    if re.search(r"электробезопасн\w*", nt):
        hits = [c for c in profile.cert_entries if c.kind == "electro"]
        if not hits:
            return 2, [], "CERT_ELECTRO_ABSENT"
        gm = re.search(r"\b([2-5]|ii|iii|iv|v)\s*(?:-?[яйго]+\s*)?групп", nt)
        req_g = (int(gm.group(1)) if gm.group(1).isdigit() else ROMAN_TO_INT.get(gm.group(1))) if gm else None
        req_above = bool(re.search(r"(?:до\s+и\s+выше|выше|свыше)\s*1000", nt))
        best = hits[0]
        if req_g and (best.electro_group is None or best.electro_group < req_g):
            return 1, [best.span], "CERT_ELECTRO_PARTIAL"
        if req_above and not best.electro_above_1000:
            return 1, [best.span], "CERT_ELECTRO_VOLTAGE_PARTIAL"
        return 0, [best.span], "CERT_ELECTRO_MET"

    if re.search(r"\b(?:водительск\w*\s+(?:удостоверен\w*|прав\w*)|прав\w*\s+категори\w*|водитель\s+категори\w*|тракторн\w*\s+прав\w*|удостоверен\w*\s+тракторист\w*)\b", nt):
        hits = [c for c in profile.cert_entries if c.kind == "driver"]
        if not hits:
            return 2, [], "CERT_DRIVER_ABSENT"
        req_cats = parse_driver_categories(req_text)
        cv_cats = frozenset().union(*(h.driver_cats for h in hits))
        if not req_cats or (cv_cats and req_cats <= cv_cats):
            return 0, [hits[0].span], "CERT_DRIVER_MET"
        if cv_cats & req_cats or not cv_cats:
            return 1, [hits[0].span], "CERT_DRIVER_PARTIAL"
        return 2, [], "CERT_DRIVER_CAT_MISMATCH"

    # Named accreditations / specialist certificates / permits
    is_accr = bool(re.search(r"\bаккредитац\w*\b", nt))
    is_cert_doc = bool(re.search(r"\b(?:сертификат\w*|удостоверен\w*|свидетельств\w*|допуск\w*|аттестац\w*|лицензи\w*|накс)\b", nt))
    if not (is_accr or is_cert_doc):
        return ABSTAIN, [], "CERT_UNSTRUCTURED"

    quoted = _extract_quoted_groups(req_text)
    _, q_ks = key_tokens_and_stems(req_text)
    doc_stop = {
        stem_word(w)
        for w in (
            "сертификат", "аккредитация", "свидетельство", "удостоверение", "допуск", "аттестация",
            "лицензия", "специалист", "квалификационный", "квалификация", "документ", "подтверждающий",
            "первичная", "периодическая", "одна", "одной",
        )
    }
    topic_stems = {s for s in q_ks if s not in doc_stop}

    # Vague requirement without any specialty/topic ("наличие документа, подтверждающего квалификацию")
    if not quoted and not topic_stems:
        if is_accr:
            acc_hits = [c for c in profile.cert_entries if c.kind in ("accreditation", "certificate")]
            if acc_hits:
                # If 'действующей' requested without specialty, conservative PARTIALLY_COVERED or COVERED
                cls = 1 if "действующ" in nt else 0
                return cls, [acc_hits[0].span], "CERT_GENERIC_ACCR_HIT"
            return 2, [], "CERT_GENERIC_ACCR_ABSENT"
        return ABSTAIN, [], "CERT_VAGUE_NO_TOPIC"

    relevant_kinds = {"accreditation", "certificate"} if is_accr else {"accreditation", "certificate", "permit"}
    doc_hits = [c for c in profile.cert_entries if c.kind in relevant_kinds]

    def matches_topic(st_set: frozenset[str]) -> bool:
        if quoted:
            # Quoted alternatives ('Сестринское дело' или 'Операционное дело'): any complete quoted group matches
            return any(all(s in st_set for s in grp) for grp in quoted)
        overlap = len(st_set & topic_stems)
        return overlap >= max(1, int(np.ceil(0.6 * len(topic_stems))))

    for dh in doc_hits:
        if matches_topic(dh.stems):
            return 0, [dh.span], "CERT_NAMED_MET"

    # Check if candidate completed professional training in that exact certificate topic (e.g. обучение машиниста)
    train_hits = [c for c in profile.cert_entries if c.kind == "training" and matches_topic(c.stems)]
    if train_hits and not is_accr:
        return 1, [train_hits[0].span], "CERT_TRAINING_ONLY_PARTIAL"

    return 2, [], "CERT_NAMED_ABSENT"


def handle_education(req_text: str, profile: ResumeProfile) -> tuple[int, list[ResumeSpan], str]:
    nt = norm_text(req_text)
    allows_or_spo = bool(re.search(r"высш\w*[^.\n]{0,25}\bили\s+средн\w*", nt))
    req_postgrad = bool(re.search(r"\b(?:ординатур\w*|интернатур\w*)\b", nt))
    req_higher = bool(
        re.search(r"\b(?:высш\w*(?:\s+\w+)?\s+образован\w*|высш\w*\s+(?:медицинск|юридическ|экономическ|техническ|педагогическ|профессиональн)\w*|специалитет\w*|бакалавр\w*|магистр\w*)\b", nt)
    )
    req_spo = bool(
        re.search(r"\b(?:средн\w*[-\s]+профессиональн\w*|средн\w*[-\s]+специальн\w*|средн\w*[-\s]+техническ\w*|колледж\w*|техникум\w*|училищ\w*)\b", nt)
    )
    req_dpo = bool(
        re.search(r"\b(?:дополнительн\w*\s+профессиональн\w*|переподготовк\w*|повышен\w*\s+квалификац\w*|дпо|курс\w*\s+повышен\w*)\b", nt)
    )
    req_school = bool(re.search(r"\bсредн\w*\s+(?:полн\w*\s+)?общ\w*\s+образован\w*", nt))

    _, q_ks = key_tokens_and_stems(req_text)
    req_domains = set()
    for dom, prefs in EDU_DOMAINS.items():
        if any(any(st.startswith(p) for p in prefs) for st in q_ks):
            req_domains.add(dom)

    if not any([req_postgrad, req_higher, req_spo, req_dpo, req_school]) and not req_domains:
        return ABSTAIN, [], "EDU_UNSTRUCTURED"

    if not profile.edu_entries:
        return 2, [], "EDU_NONE_IN_RESUME"

    quoted = _extract_quoted_groups(req_text)
    edu_stop = {
        stem_word(w)
        for w in (
            "образование", "высшее", "среднее", "профессиональное", "специальное", "техническое",
            "медицинское", "юридическое", "экономическое", "педагогическое", "дополнительное",
            "специалитет", "бакалавриат", "магистратура", "ординатура", "интернатура",
            "программа", "программы", "подготовка", "переподготовка", "повышение", "квалификация",
            "квалифицированный", "квалифицированных", "служащий", "служащих", "звено", "звена",
            "вид", "деятельность", "профиль", "дпо", "курс",
        )
    }
    narrow_stems = {s for s in q_ks if s not in edu_stop}

    # Pure DPO requirement (without HIGHER/SPO)
    if req_dpo and not (req_higher or req_spo or req_postgrad):
        dpo_entries = [e for e in profile.edu_entries if "DPO" in e.levels]
        if not dpo_entries:
            return 2, [], "EDU_DPO_ABSENT"
        if quoted:
            for e in dpo_entries:
                if any(all(s in e.stems for s in grp) for grp in quoted):
                    return 0, [e.span], "EDU_DPO_EXACT"
            return 2, [], "EDU_DPO_TOPIC_MISMATCH"
        return 1, [dpo_entries[0].span], "EDU_DPO_GENERIC_PARTIAL"

    # Evaluate level compatibility per edu_entry
    min_rank = 1
    if req_postgrad and not req_dpo:
        min_rank = 4
    elif req_higher and not allows_or_spo:
        min_rank = 3
    elif req_spo:
        min_rank = 2

    if profile.highest_edu_rank < min_rank:
        return 2, [], "EDU_LEVEL_BELOW_REQUIRED"

    # Select candidate edu entries satisfying the required level
    def entry_rank(e) -> int:
        if "POSTGRAD_MED" in e.levels:
            return 4
        if "HIGHER" in e.levels:
            return 3
        if "SPO" in e.levels:
            return 2
        if "SCHOOL" in e.levels:
            return 1
        return 0

    # Note: if requirement explicitly asks for SPO + a specific narrow specialty (e.g. 'СПО "Сестринское дело"'),
    # check specialty across all entries; if no narrow specialty, SPO or HIGHER satisfies SPO level when no conflicting specialty.
    level_ok_entries = [e for e in profile.edu_entries if entry_rank(e) >= min_rank]
    if req_spo and not req_higher and not quoted and not narrow_stems:
        spo_exact = [e for e in profile.edu_entries if "SPO" in e.levels]
        if spo_exact:
            return 0, [spo_exact[0].span], "EDU_SPO_MET"

    all_edu_stems = frozenset().union(*(e.stems for e in level_ok_entries))
    all_edu_domains = frozenset().union(*(e.domains for e in level_ok_entries))
    best_entry = max(level_ok_entries, key=lambda e: (len(e.stems & narrow_stems), len(e.domains & req_domains), entry_rank(e)))

    # Check quoted narrow specialties if present
    if quoted:
        # Notice medical requirements often have two parts: специалитет "Лечебное дело" И ординатура "Акушерство и гинекология"
        matched_groups = [any(all(s in e.stems for s in grp) for e in level_ok_entries) for grp in quoted]
        if " и " in nt and not (" или " in nt and len(quoted) > 1):
            if all(matched_groups):
                cls = 1 if (req_dpo and not profile.has_dpo) else 0
                return cls, [best_entry.span], "EDU_QUOTED_ALL_MET"
            if any(matched_groups) or (req_domains and (req_domains & all_edu_domains)):
                # Only if target final specialty matches (last quoted group) -> partial, else not covered
                if matched_groups[-1]:
                    return 1, [best_entry.span], "EDU_QUOTED_PARTIAL_MET"
            return 2, [], "EDU_QUOTED_SPECIALTY_MISMATCH"
        else:
            if any(matched_groups):
                cls = 1 if (req_dpo and not profile.has_dpo) else 0
                return cls, [best_entry.span], "EDU_QUOTED_OR_MET"
            return 2, [], "EDU_QUOTED_OR_MISMATCH"

    # Unquoted specialty / domain check
    if narrow_stems:
        overlap = len(all_edu_stems & narrow_stems)
        min_needed = 1 if " или " in nt else max(1, int(np.ceil(0.5 * len(narrow_stems))))
        if overlap >= min_needed:
            if req_dpo and not profile.has_dpo:
                return 1, [best_entry.span], "EDU_MISSING_DPO_ADDON"
            return 0, [best_entry.span], "EDU_SPECIALTY_MET"
        if req_domains and (req_domains & all_edu_domains):
            return 1, [best_entry.span], "EDU_BROAD_DOMAIN_ONLY_PARTIAL"
        return 2, [], "EDU_SPECIALTY_MISMATCH"

    if req_domains:
        if req_domains & all_edu_domains:
            cls = 1 if (req_dpo and not profile.has_dpo) else 0
            return cls, [best_entry.span], "EDU_DOMAIN_MET"
        return 2, [], "EDU_DOMAIN_MISMATCH"

    cls = 1 if (req_dpo and not profile.has_dpo) else 0
    return cls, [best_entry.span], "EDU_LEVEL_MET"


def handle_experience(req_text: str, profile: ResumeProfile) -> tuple[int, list[ResumeSpan], str]:
    req_months, no_exp_ok = parse_required_months(req_text)
    if no_exp_ok:
        spans = [e.span for e in profile.exp_entries[:1]] or profile.spans[:1]
        return 0, spans, "EXP_NO_REQUIREMENT"

    _, q_ks = key_tokens_and_stems(req_text)
    exp_stop = {
        stem_word(w)
        for w in (
            "опыт", "стаж", "работа", "практический", "профессиональный", "аналогичный",
            "должность", "специальность", "профессия", "направление", "профиль",
            "не", "менее", "более", "свыше", "год", "лет", "месяц", "один", "два", "три", "пять", "шесть",
        )
    }
    domain_stems = {s for s in q_ks if s not in exp_stop and not any(ch.isdigit() for ch in s)}

    # Case 1: Explicit domain/role/task specified inside requirement_text
    if domain_stems:
        matching_work = [
            e for e in profile.exp_entries if not e.is_practice and (e.context_stems & domain_stems)
        ]
        matching_prac = [
            e for e in profile.exp_entries if e.is_practice and (e.context_stems & domain_stems)
        ]
        # Also check non-wish experience/task paragraphs in case dates were on a parent heading
        matching_lines = [
            sp for sp in profile.spans
            if not sp.is_wish and sp.section in ("HEADER", "EXPERIENCE", "TASK_EXAMPLE") and (sp.stem_set & domain_stems)
        ]

        if not matching_work and not matching_prac and not matching_lines:
            return 2, [], "EXP_DOMAIN_ABSENT"

        matched_union = set()
        for e in matching_work + matching_prac:
            matched_union.update(e.context_stems & domain_stems)
        for sp in matching_lines:
            matched_union.update(sp.stem_set & domain_stems)
        stem_cov = len(matched_union) / len(domain_stems)

        # Build 1-2 tight evidence quotes (period heading + task line if separate)
        quotes: list[ResumeSpan] = []
        if matching_work:
            quotes.append(matching_work[0].span)
        elif matching_prac:
            quotes.append(matching_prac[0].span)
        elif profile.exp_entries:
            quotes.append(profile.exp_entries[0].span)
        if matching_lines and (not quotes or matching_lines[0].start != quotes[0].start):
            quotes.append(matching_lines[0])
        quotes = sorted(quotes[:2], key=lambda s: s.start)

        # Practice-only -> PARTIALLY_COVERED
        if not matching_work and (matching_prac or profile.total_work_months == 0):
            return 1, quotes, "EXP_PRACTICE_ONLY_PARTIAL"

        eff_months = sum(e.months for e in matching_work) if matching_work else profile.total_work_months
        min_m = req_months if req_months is not None else 6.0
        if eff_months < min_m or stem_cov < 0.85:
            return 1, quotes, "EXP_DURATION_OR_MODIFIER_PARTIAL"
        return 0, quotes, "EXP_DOMAIN_AND_DURATION_MET"

    # Case 2: Generic duration/role requirement without named profession in requirement_text
    if profile.total_work_months == 0 and profile.total_practice_months == 0:
        return 2, [], "EXP_ZERO_WORK_AND_PRACTICE"

    if profile.total_work_months == 0 and profile.total_practice_months > 0:
        prac_spans = [e.span for e in profile.exp_entries if e.is_practice][:1] or profile.spans[:1]
        return 1, prac_spans, "EXP_GENERIC_PRACTICE_ONLY"

    work_spans = [e.span for e in profile.exp_entries if not e.is_practice][:2] or profile.spans[:1]
    if req_months is not None and profile.total_work_months < req_months:
        return 1, work_spans, "EXP_GENERIC_BELOW_DURATION"

    # Candidate has >= required work months, but requirement_text does not specify WHICH profession/role
    # (e.g. 'опыт работы от 5 лет', 'стаж работы в должности не менее 3 лет').
    # Because protocol evaluates profile fit against vacancy_title (unavailable in requirement_text),
    # abstain when role-bound or ambiguous so we never overclaim full profile match without context.
    return ABSTAIN, [], "EXP_GENERIC_MISSING_VACANCY_CONTEXT"


def handle_hard_skill(
    req_text: str,
    profile: ResumeProfile,
    hits: list[tuple[int, float, float, float]],
    windows: list[tuple[int, int]],
    params: dict,
) -> tuple[int, list[ResumeSpan], str]:
    _, q_ks = key_tokens_and_stems(req_text)
    q_stems = list(dict.fromkeys(q_ks))
    if not q_stems:
        return ABSTAIN, [], "HS_EMPTY_KEY_STEMS"

    if not hits:
        return 2, [], "HS_NO_CHUNKS"

    max_cos = max(h[1] for h in hits)
    q_set = set(q_stems)
    resume_overlap = len(q_set & profile.all_confirmed_stems) / len(q_set)
    req_num = extract_numeric_constraints(req_text)

    # Check chunk-level lexical + semantic match across Top-5 retrieved chunks
    best_cov = 0.0
    best_cos_at_cov = -1.0
    best_win = windows[hits[0][0]]
    best_matched: set[str] = set()
    neg_blocked = False

    for j, cos, _bm, _rrf in hits:
        wa, wb = windows[j]
        chunk_txt = profile.text[wa:wb]
        c_stems = set(stem_seq(chunk_txt))
        m_stems = q_set & c_stems
        if m_stems and has_negated_stem(chunk_txt, m_stems) and not has_negated_stem(req_text, m_stems):
            neg_blocked = True
            continue
        cov = len(m_stems) / len(q_set)
        if (cov, cos) > (best_cov, best_cos_at_cov):
            best_cov = cov
            best_cos_at_cov = cos
            best_win = (wa, wb)
            best_matched = m_stems

    # 1. Confident NOT_COVERED: neither lexical overlap nor semantic proximity suggests paraphrase
    if best_cov == 0.0 and resume_overlap == 0.0 and max_cos < params["hs_neg_max_cos"]:
        return 2, [], "HS_LEX_ZERO_AND_LOW_COS"
    if neg_blocked and best_cov == 0.0:
        return 2, [], "HS_NEGATED"

    # Check exact code/number mismatch if present
    missing_code = False
    if req_num["exact_codes"]:
        win_norm = norm_text(profile.text[best_win[0] : best_win[1]]).replace(",", ".")
        missing_code = any(code not in win_norm for code in req_num["exact_codes"])

    # 2. Confident COVERED: high key-term stem coverage + semantic confirmation + no missing exact code
    if (
        best_cov >= params["hs_cov_min_lex"]
        and best_cos_at_cov >= params["hs_cov_min_cos"]
        and not missing_code
        and len(q_set) >= 1
    ):
        quotes = _best_spans_in_window(profile, best_win[0], best_win[1], best_matched)
        if quotes:
            return 0, quotes, "HS_LEX_SEM_CONFIRMED"

    # 3. Confident PARTIALLY_COVERED: explicit parenthetical / comma enumeration with partial item coverage
    has_enum = bool(re.search(r"\([^)]{6,}\)|(?:,\s*\w+){2,}", req_text))
    if (
        (has_enum or missing_code)
        and 0.25 <= best_cov < params["hs_cov_min_lex"]
        and best_cos_at_cov >= params["hs_part_min_cos"]
    ):
        quotes = _best_spans_in_window(profile, best_win[0], best_win[1], best_matched)
        if quotes:
            return 1, quotes, "HS_ENUM_OR_NUM_PARTIAL"

    # 4. Semantic paraphrase / borderline lexical zone -> conservative ABSTAIN
    return ABSTAIN, [], "HS_UNCERTAIN_PARAPHRASE_ZONE"


def handle_soft_skill(
    req_text: str,
    profile: ResumeProfile,
    hits: list[tuple[int, float, float, float]],
    windows: list[tuple[int, int]],
    params: dict,
) -> tuple[int, list[ResumeSpan], str]:
    nt = norm_text(req_text)
    _, q_ks = key_tokens_and_stems(req_text)
    q_set = set(q_ks)

    # Explicit teamwork / collective action marker (direct textual evidence, not personality guessing)
    if re.search(r"\b(?:в\s+команд\w*|командн\w*\s+работ\w*|работ\w*\s+в\s+коллектив\w*)\b", nt):
        team_re = re.compile(
            r"\b(?:в\s+команд\w*|в\s+составе\s+(?:бригад\w*|отделен\w*|подразделен\w*|групп\w*|смен\w*)|"
            r"совместно\s+с\s+|вместе\s+с\s+(?:коллег\w*|ответственн\w*|наставник\w*|врач\w*|мастер\w*))\b",
            re.I,
        )
        for sp in profile.spans:
            if not sp.is_wish and team_re.search(sp.effective_text):
                return 0, [sp], "SS_EXPLICIT_TEAMWORK_EVIDENCE"

    if not q_set:
        return ABSTAIN, [], "SS_EMPTY_KEY_STEMS"

    # Check direct explicit lexical evidence in Top-5 chunks (non-negated)
    max_cos = max((h[1] for h in hits), default=-1.0)
    for j, cos, _bm, _rrf in hits:
        wa, wb = windows[j]
        chunk_txt = profile.text[wa:wb]
        c_stems = set(stem_seq(chunk_txt))
        m_stems = q_set & c_stems
        if not m_stems or has_negated_stem(chunk_txt, m_stems):
            continue
        cov = len(m_stems) / len(q_set)
        if cov >= 0.80 and cos >= params["ss_pos_min_cos"]:
            quotes = _best_spans_in_window(profile, wa, wb, m_stems)
            if quotes:
                return 0, quotes, "SS_EXPLICIT_LEXICAL_EVIDENCE"

    # Abstract personal traits without literal mention -> MUST ABSTAIN (do not infer character, do not claim absence)
    if q_set <= _ABSTRACT_TRAIT_STEMS or len(q_set) == 1 and next(iter(q_set)) in _ABSTRACT_TRAIT_STEMS:
        return ABSTAIN, [], "SS_ABSTRACT_TRAIT_NO_EXPLICIT_TEXT"

    # Concrete situational soft skill (e.g. 'готовность работать с людьми с ОВЗ') with zero object overlap & low cosine
    concrete_stems = q_set - _ABSTRACT_TRAIT_STEMS
    if concrete_stems and not (concrete_stems & profile.all_confirmed_stems) and max_cos < params["ss_neg_max_cos"]:
        return 2, [], "SS_CONCRETE_OBJECT_ABSENT"

    return ABSTAIN, [], "SS_UNCERTAIN_BEHAVIORAL_EVIDENCE"


def run_e3_typed(
    bundle: ChunkRetrievalBundle,
    params: dict,
    k: int = 5,
    precomputed_profiles: dict[str, ResumeProfile] | None = None,
) -> tuple[list[dict], dict[str, float], dict[str, ResumeProfile]]:
    gate_na, _ = load_gate_decisions(bundle.rows)
    topk = bundle.select_topk(k)

    if precomputed_profiles is None:
        t_p0 = time.perf_counter()
        profiles = {rid: build_resume_profile(rid, txt) for rid, txt in bundle.texts.items()}
        resume_struct_s = time.perf_counter() - t_p0
    else:
        profiles = precomputed_profiles
        resume_struct_s = 0.0

    t0 = time.perf_counter()
    preds: list[dict] = []
    for i, (r, hits) in enumerate(zip(bundle.rows, topk, strict=True)):
        if gate_na[i]:
            preds.append({"pred": 3, "reason": "GATE_NA", "handler": "GATE"})
            continue

        rid = r["resume_id"]
        req_txt = r["requirement_text"]
        req_typ = r["requirement_type"]
        prof = profiles[rid]
        wins = bundle.windows[rid]

        # Dispatch QUALIFICATION first if pattern matches (excluding driver's licenses)
        if req_typ == "QUALIFICATION" or (
            _QUAL_TRIGGER_RE.search(req_txt) and not _DRIVER_GUARD_RE.search(req_txt)
        ):
            handler_name = "QUALIFICATION"
            cls, q_spans, reason = handle_qualification(req_txt, prof)
        elif req_typ == "LANGUAGE":
            handler_name = "LANGUAGE"
            cls, q_spans, reason = handle_language(req_txt, prof)
        elif req_typ == "CERTIFICATION":
            handler_name = "CERTIFICATION"
            cls, q_spans, reason = handle_certification(req_txt, prof)
        elif req_typ == "EDUCATION":
            handler_name = "EDUCATION"
            cls, q_spans, reason = handle_education(req_txt, prof)
        elif req_typ == "EXPERIENCE":
            handler_name = "EXPERIENCE"
            cls, q_spans, reason = handle_experience(req_txt, prof)
        elif req_typ == "HARD_SKILL":
            handler_name = "HARD_SKILL"
            cls, q_spans, reason = handle_hard_skill(req_txt, prof, hits, wins, params)
        elif req_typ == "SOFT_SKILL":
            handler_name = "SOFT_SKILL"
            cls, q_spans, reason = handle_soft_skill(req_txt, prof, hits, wins, params)
        else:
            handler_name = "UNKNOWN"
            cls, q_spans, reason = ABSTAIN, [], "UNSUPPORTED_TYPE"

        item: dict = {
            "pred": int(cls),
            "handler": handler_name,
            "reason": reason,
        }
        if cls in (0, 1):
            assert q_spans, f"Handler {handler_name} returned positive {cls} without quote"
            item["resume_id"] = rid
            item["start"] = q_spans[0].start
            item["end"] = q_spans[0].end
            item["evidence_spans"] = [sp.to_quote() for sp in q_spans]
        preds.append(item)

    matching_s = time.perf_counter() - t0
    timing = {
        "resume_struct_s": resume_struct_s,
        "ranking_s": bundle.ranking_s,
        "matching_s": matching_s,
    }
    return preds, timing, profiles


# ---------------------------------------------------------------------------
# E4 — Hybrid Typed Matching + Frozen Stage B LR3 Fallback
# ---------------------------------------------------------------------------
def run_e4_hybrid(
    bundle: ChunkRetrievalBundle,
    rt: LR3Runtime,
    vecs: dict[str, np.ndarray],
    params: dict,
    k: int = 5,
) -> tuple[list[dict], dict[str, float], dict[str, int]]:
    gate_na, _ = load_gate_decisions(bundle.rows)
    topk = bundle.select_topk(k)

    # 1. One-time resume structuring (measured separately)
    t_p0 = time.perf_counter()
    profiles = {rid: build_resume_profile(rid, txt) for rid, txt in bundle.texts.items()}
    resume_struct_s = time.perf_counter() - t_p0

    # 2. Typed rule pass + LR3 fallback on ABSTAIN (measured together as matching_s)
    t_m0 = time.perf_counter()
    e3_preds, _, _ = run_e3_typed(bundle, params, k=k, precomputed_profiles=profiles)

    unique_pairs: dict[tuple[str, str, str], int] = {}
    fallback_hits: dict[int, list[tuple[int, int]]] = {}
    rule_decided_reqs = 0
    lr3_fallback_reqs = 0

    for i, (r, p3, hits) in enumerate(zip(bundle.rows, e3_preds, topk, strict=True)):
        if gate_na[i]:
            continue
        if p3["pred"] != ABSTAIN:
            rule_decided_reqs += 1
            continue
        lr3_fallback_reqs += 1
        rid = r["resume_id"]
        pair_refs: list[tuple[int, int]] = []
        for j, _cos, _bm, _rrf in hits:
            chunk_txt = bundle.chunks[rid][j]
            key = (r["requirement_text"], chunk_txt, r["requirement_type"])
            p_idx = unique_pairs.setdefault(key, len(unique_pairs))
            pair_refs.append((j, p_idx))
        fallback_hits[i] = pair_refs

    pairs_list = list(unique_pairs.keys())
    x_mat = rt.features(pairs_list, vecs)
    proba = rt.predict_lr3(x_mat)

    final_preds: list[dict] = []
    for i, (r, p3) in enumerate(zip(bundle.rows, e3_preds, strict=True)):
        if p3["pred"] != ABSTAIN:
            item = dict(p3)
            item["source"] = "GATE" if p3.get("reason") == "GATE_NA" else "TYPED_RULE"
            final_preds.append(item)
            continue

        refs = fallback_hits.get(i, [])
        if not refs:
            final_preds.append(
                {"pred": 2, "source": "LR3_FALLBACK", "handler": p3["handler"], "reason": "NO_RETRIEVED_EVIDENCE"}
            )
            continue

        # Exact Stage B LR3 aggregation rule: C > P > N, max probability within winning class
        cls = min(int(proba[n].argmax()) for _j, n in refs)
        win_j, win_n = max(
            ((j, n) for j, n in refs if int(proba[n].argmax()) == cls),
            key=lambda pair: float(proba[pair[1], cls]),
        )
        item = {
            "pred": cls,
            "source": "LR3_FALLBACK",
            "handler": p3["handler"],
            "fallback_from": p3["reason"],
            "reason": "LR3_STAGE_B_FALLBACK",
            "confidence": float(proba[win_n, cls]),
        }
        if cls in (0, 1):
            rid = r["resume_id"]
            a, b = bundle.windows[rid][win_j]
            item["resume_id"] = rid
            item["start"] = a
            item["end"] = b
            item["evidence_spans"] = [{"start": a, "end": b, "text": bundle.texts[rid][a:b]}]
        final_preds.append(item)

    matching_s = time.perf_counter() - t_m0
    timing = {
        "resume_struct_s": resume_struct_s,
        "ranking_s": bundle.ranking_s,
        "matching_s": matching_s,
    }
    stats = {
        "classifier_calls": len(pairs_list),
        "classifier_reqs": lr3_fallback_reqs,
        "rule_reqs": rule_decided_reqs,
    }
    return final_preds, timing, stats
