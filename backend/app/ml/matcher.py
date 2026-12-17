"""Сопоставление требований вакансий с фразами резюме (логика поверх ``PairScorer``)."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.domain.models import (
    MatchResult,
    Modality,
    RequirementStatus,
    RequirementType,
    RequirementVerdict,
    ResumeFragment,
    VacancyRequirement,
)
from app.ml.e4 import (
    ABSTAIN,
    STATUS_BY_CLASS_ID,
    E4CoverageEngine,
    E4Stats,
    ResumeProfile,
    build_resume_profile,
    canonical_req_type,
)
from app.ml.frida_cross_encoder import LABELS, FridaPairScorer, PairClassification
from app.ml.interfaces import BiEncoder, PairScorer
from app.ml.retrieval import CHUNK_LIMIT, ChunkRanker
from app.ml.user2 import User2Encoder


def round_half_up(value: float) -> int:
    """Округление «половина вверх» (в отличие от банковского ``round``)."""
    return math.floor(value + 0.5)


log = logging.getLogger(__name__)

PARTIAL_CREDIT = 0.5
COVERAGE_VERSION = "coverage-v3-lower"


def _credit(status: RequirementStatus) -> float:
    if status == RequirementStatus.COVERED:
        return 1.0
    return PARTIAL_CREDIT if status == RequirementStatus.PARTIALLY_COVERED else 0.0


@dataclass(frozen=True, slots=True)
class Coverage:
    """Доли по оценённым и по всем применимым требованиям и целый процент для интерфейса."""

    known: float | None
    lower: float | None
    unassessed: int
    percent: int | None


def coverage_summary(
    verdicts: Sequence[RequirementVerdict], type_weights: Mapping[RequirementType, float] | None = None
) -> Coverage:
    """Считаем представителя логического требования один раз, независимо от числа цитат."""
    weights = type_weights or {}
    gained = known = total = 0.0
    unassessed = 0
    complete = True
    seen: set[VacancyRequirement | int] = set()
    for verdict in verdicts:
        req = verdict.requirement
        if req is not None and req.modality == Modality.NOT_REQUIRED:
            continue
        key = req if req is not None else verdict.number
        if key in seen:
            continue
        seen.add(key)
        weight = weights.get(req.type, 1.0) if req is not None else 1.0
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Вес требования должен быть положительным и конечным")
        total += weight
        if (
            verdict.evaluation_error
            or verdict.status == RequirementStatus.NOT_ASSESSABLE
            or (req is not None and not req.should_score)
        ):
            unassessed += 1
            complete = False
            continue
        known += weight
        gained += weight * _credit(verdict.status)
        complete &= verdict.status == RequirementStatus.COVERED
    if not known:
        return Coverage(None, None, unassessed, None)
    lower = gained / total
    percent = 100 if complete else min(99, round_half_up(100 * gained / total))
    return Coverage(gained / known, lower, unassessed, percent)


def coverage_score(
    verdicts: Sequence[RequirementVerdict], type_weights: Mapping[RequirementType, float] | None = None
) -> float | None:
    """Подтверждённая доля всех применимых требований."""
    return coverage_summary(verdicts, type_weights).lower


def match_percent(
    verdicts: Sequence[RequirementVerdict], type_weights: Mapping[RequirementType, float] | None = None
) -> int | None:
    """Целое соответствие по ТЗ. Только полное покрытие даёт 100%."""
    return coverage_summary(verdicts, type_weights).percent


def aggregate_frida(
    ranked: Sequence[tuple[int, PairClassification]],
) -> tuple[RequirementStatus, int, float, bool]:
    """Use class precedence, then confidence and the original retrieval rank."""
    if not ranked:
        raise ValueError("Chunk Retrieval не вернул фрагменты для оценки требования")
    labels = [result.label for _, result in ranked]
    chosen = next(label for label in LABELS if label in labels)
    positions = [item for label, item in zip(labels, ranked, strict=True) if label == chosen]
    ord_, result = max(positions, key=lambda item: item[1].confidence)
    mixed = "NOT_ASSESSABLE" in labels and chosen != "NOT_ASSESSABLE"
    return result.status, ord_, result.confidence, mixed


@dataclass(frozen=True, slots=True)
class MatcherConfig:
    """Параметры сопоставления."""

    phrases_per_requirement: int = CHUNK_LIMIT
    covered_threshold: float = 0.75
    partial_threshold: float = 0.45
    type_weights: Mapping[RequirementType, float] = field(default_factory=dict)


def _best_overlapping_fragment(windows: Sequence[tuple[int, int]], span_a: int, span_b: int) -> int | None:
    if not windows:
        return None
    best_ord = 0
    best_ov = -1
    for idx, (wa, wb) in enumerate(windows):
        ov = max(0, min(wb, span_b) - max(wa, span_a))
        if ov > best_ov:
            best_ov = ov
            best_ord = idx
    return best_ord


class RequirementMatcher:
    """Выносит вердикты по требованиям: E4 (Gate LR -> специализированные правила -> пакетный LR3)."""

    def __init__(
        self,
        scorer: E4CoverageEngine | PairScorer | FridaPairScorer,
        config: MatcherConfig,
        encoder: BiEncoder | User2Encoder,
    ) -> None:
        """Создаёт сопоставитель."""
        self._scorer = scorer
        self._encoder = encoder
        self._config = config

    def _match_e4(
        self,
        scorer: E4CoverageEngine,
        vacancies: Sequence[tuple[str, Sequence[VacancyRequirement]]],
        phrases: Sequence[str],
        prepared_vectors: Mapping[str, Sequence[float]] | None,
        prepared_chunks: Sequence[Sequence[float]] | None,
        *,
        resume_id: str,
        resume_text: str | None,
        resume_fragments: Sequence[ResumeFragment] | None,
        resume_profile: ResumeProfile | None,
        gate_decisions: Mapping[str, tuple[float, bool]] | None,
        tok_size_fn: Callable[[str], int] | None,
        precomputed_ranks: Mapping[tuple[int, str], Sequence[tuple[int, float, float, float]]] | None,
    ) -> list[MatchResult]:
        t_start = time.perf_counter()
        stats = E4Stats()
        vectors = dict(prepared_vectors or {})

        # 1. Resolve Gate LR decisions for all scorable requirements
        scorable_texts = [r.text for _, reqs in vacancies for r in reqs if r.should_score]
        resolved_gate: dict[str, tuple[float, bool]] = dict(gate_decisions or {})
        missing_gate = [t for t in dict.fromkeys(scorable_texts) if t not in resolved_gate]
        if missing_gate:
            resolved_gate.update(scorer.gate.score_many(missing_gate))

        # Only assessable requirements need query vectors and chunk retrieval
        if (
            phrases
            and precomputed_ranks is None
            and any(
                r.should_score and resolved_gate[r.text][1] and r.text not in vectors
                for _, reqs in vacancies
                for r in reqs
            )
        ):
            raise RuntimeError("Не подготовлены векторы требований вакансий")

        if prepared_chunks is None:
            if isinstance(self._encoder, User2Encoder):
                if phrases:
                    raise RuntimeError("Не подготовлены document-векторы чанков резюме")
                prepared_chunks = []
            else:
                missing_phrases = [text for text in dict.fromkeys(phrases) if text not in vectors]
                vectors.update(zip(missing_phrases, self._encoder.encode(missing_phrases), strict=True))
                prepared_chunks = [vectors[p] for p in phrases]
        if len(prepared_chunks) != len(phrases):
            raise RuntimeError("Число векторов не совпадает с числом чанков резюме")

        # 2. Reconstruct lossless windows and one-time ResumeProfile
        if resume_text is not None and resume_fragments is not None:
            if len(resume_fragments) != len(phrases):
                raise ValueError("Фрагменты резюме не совпадают со списком чанков")
            full_text = resume_text
            windows = [(f.span_start, f.span_end) for f in resume_fragments]
        else:
            parts: list[str] = []
            windows = []
            pos = 0
            for idx, ph in enumerate(phrases):
                if idx > 0:
                    parts.append("\n")
                    pos += 1
                windows.append((pos, pos + len(ph)))
                parts.append(ph)
                pos += len(ph)
            full_text = resume_text if resume_text is not None else "".join(parts)

        if resume_profile is not None:
            profile = resume_profile
            stats.resume_profile_s = 0.0
        else:
            counter_fn = tok_size_fn
            if counter_fn is None and isinstance(self._encoder, User2Encoder):
                tok = self._encoder.tokenizer

                def _count_tokens(s: str) -> int:
                    return len(tok(s, add_special_tokens=False, truncation=False, verbose=False)["input_ids"])

                counter_fn = _count_tokens
            profile = build_resume_profile(resume_id, full_text, counter_fn)
            stats.resume_profile_s = profile.parse_seconds

        # 3. Chunk Retrieval (64/16, Top-5, Weighted RRF 0.9/0.1, no cosine cutoff)
        ranker = ChunkRanker(phrases, prepared_chunks) if phrases and precomputed_ranks is None else None
        ranked_cache: dict[str, list[tuple[int, float, float, float]]] = {}

        def get_hits(flat_idx: int, text: str) -> Sequence[tuple[int, float, float, float]]:
            if not phrases:
                return ()
            if precomputed_ranks is not None:
                return precomputed_ranks[flat_idx, text]
            if ranker is None:
                return ()
            cached_hits = ranked_cache.get(text)
            if cached_hits is None:
                cached_hits = ranker.rank_detailed(text, vectors[text], self._config.phrases_per_requirement)
                ranked_cache[text] = cached_hits
            return cached_hits

        retrieval_s = time.perf_counter() - t_start

        # 4. E3 Specialized Rules Pass; collect ABSTAIN items for batched LR3 fallback
        t_rules = time.perf_counter()
        pending_verdicts: list[dict[str, Any]] = []
        unique_triples: dict[tuple[str, str, str], int] = {}
        triples_with_cos: list[tuple[str, str, str, float]] = []

        flat_cursor = 0
        for _vacancy_id, requirements in vacancies:
            for req in requirements:
                row_idx = flat_cursor
                flat_cursor += 1
                if not req.should_score:
                    pending_verdicts.append(
                        {
                            "kind": "DIRECT",
                            "status": RequirementStatus.NOT_ASSESSABLE,
                            "quote": None,
                            "spans": (),
                            "ord": None,
                            "confidence": None,
                            "source": "MODALITY_OR_REVIEW",
                            "reason": "NOT_SCORABLE",
                        }
                    )
                    continue

                p_na, is_assessable = resolved_gate[req.text]
                if not is_assessable:
                    stats.gate_na_reqs += 1
                    pending_verdicts.append(
                        {
                            "kind": "DIRECT",
                            "status": RequirementStatus.NOT_ASSESSABLE,
                            "quote": None,
                            "spans": (),
                            "ord": None,
                            "confidence": p_na,
                            "source": "GATE",
                            "reason": "GATE_NA",
                        }
                    )
                    continue

                hits = get_hits(row_idx, req.text)
                if not hits:
                    pending_verdicts.append(
                        {
                            "kind": "DIRECT",
                            "status": RequirementStatus.NOT_COVERED,
                            "quote": None,
                            "spans": (),
                            "ord": None,
                            "confidence": None,
                            "source": "NO_EVIDENCE",
                            "reason": "NO_RETRIEVED_EVIDENCE",
                        }
                    )
                    continue

                cls, q_spans, handler_name, reason = scorer.evaluate_rule(
                    req.text, req.type.value, profile, hits, windows
                )
                if cls != ABSTAIN:
                    stats.rule_decided_reqs += 1
                    st = STATUS_BY_CLASS_ID[cls]
                    if cls in (0, 1):
                        if not q_spans:
                            raise ValueError(f"Обработчик {handler_name} вернул положительный класс без цитаты")
                        q_txt = "\n".join(sp.text for sp in q_spans)
                        q_coords = tuple((sp.start, sp.end) for sp in q_spans)
                        best_ord = _best_overlapping_fragment(windows, q_spans[0].start, q_spans[0].end)
                    else:
                        q_txt = None
                        q_coords = ()
                        best_ord = None
                    pending_verdicts.append(
                        {
                            "kind": "DIRECT",
                            "status": st,
                            "quote": q_txt,
                            "spans": q_coords,
                            "ord": best_ord,
                            "confidence": None,
                            "source": "TYPED_RULE",
                            "reason": f"{handler_name}:{reason}",
                        }
                    )
                else:
                    stats.lr3_fallback_reqs += 1
                    c_typ = canonical_req_type(req.type.value)
                    refs: list[tuple[int, int]] = []
                    for j, cos, _bm, _rrf in hits:
                        chunk_txt = phrases[j]
                        key = (req.text, chunk_txt, c_typ)
                        t_idx = unique_triples.get(key)
                        if t_idx is None:
                            t_idx = len(triples_with_cos)
                            unique_triples[key] = t_idx
                            triples_with_cos.append((req.text, chunk_txt, c_typ, float(cos)))
                        refs.append((j, t_idx))
                    pending_verdicts.append(
                        {
                            "kind": "LR3",
                            "refs": refs,
                            "abstain_from": f"{handler_name}:{reason}",
                        }
                    )

        stats.rules_s = time.perf_counter() - t_rules

        # 5. Batched Frozen LR3 Fallback
        t_lr3 = time.perf_counter()
        stats.lr3_pair_calls = len(triples_with_cos)
        proba = scorer.lr3.predict_proba(triples_with_cos)
        if len(proba) != len(triples_with_cos):
            raise ValueError("LR3 вернул неполный пакет предсказаний")
        stats.lr3_s = time.perf_counter() - t_lr3
        scorer.last_stats = stats

        # 6. Assemble Verdicts and Aggregate Vacancy Coverage
        results: list[MatchResult] = []
        cursor = 0
        for vacancy_id, requirements in vacancies:
            verdicts: list[RequirementVerdict] = []
            for number, req in enumerate(requirements, start=1):
                entry = pending_verdicts[cursor]
                cursor += 1
                if entry["kind"] == "DIRECT":
                    st = entry["status"]
                    quote = entry["quote"]
                    spans = entry["spans"]
                    best_ord = entry["ord"]
                    conf = entry["confidence"]
                    src = entry["source"]
                    rsn = entry["reason"]
                else:
                    refs = entry["refs"]
                    cls = min(int(proba[n].argmax()) for _j, n in refs)
                    win_j, win_n = max(
                        ((j, n) for j, n in refs if int(proba[n].argmax()) == cls),
                        key=lambda p: float(proba[p[1], cls]),
                    )
                    st = STATUS_BY_CLASS_ID[cls]
                    conf = float(proba[win_n, cls])
                    src = "LR3_FALLBACK"
                    rsn = f"{entry['abstain_from']}->LR3"
                    if cls in (0, 1):
                        wa, wb = windows[win_j]
                        quote = phrases[win_j]
                        spans = ((wa, wb),)
                        best_ord = win_j
                    else:
                        quote = None
                        spans = ()
                        best_ord = None

                verdicts.append(
                    RequirementVerdict(
                        number=number,
                        text=req.text,
                        status=st,
                        resume_quote=quote,
                        requirement=req,
                        score=_credit(st),
                        fragment_ord=best_ord,
                        confidence=conf,
                        quote_spans=spans,
                        decision_source=src,
                        rule_reason=rsn,
                    )
                )
            coverage = coverage_summary(verdicts, self._config.type_weights)
            results.append(MatchResult(vacancy_id, coverage.percent, tuple(verdicts), coverage.lower))

        log.info(
            "E4 matching: gate_na=%d rules=%d lr3_reqs=%d lr3_pairs=%d "
            "profile_s=%.4f retrieval_s=%.4f rules_s=%.4f lr3_s=%.4f",
            stats.gate_na_reqs,
            stats.rule_decided_reqs,
            stats.lr3_fallback_reqs,
            stats.lr3_pair_calls,
            stats.resume_profile_s,
            retrieval_s,
            stats.rules_s,
            stats.lr3_s,
        )
        return results

    def match(
        self,
        vacancies: Sequence[tuple[str, Sequence[VacancyRequirement]]],
        phrases: Sequence[str],
        prepared_vectors: Mapping[str, Sequence[float]] | None = None,
        prepared_chunks: Sequence[Sequence[float]] | None = None,
        *,
        resume_id: str = "resume",
        resume_text: str | None = None,
        resume_fragments: Sequence[ResumeFragment] | None = None,
        resume_profile: ResumeProfile | None = None,
        gate_decisions: Mapping[str, tuple[float, bool]] | None = None,
        tok_size_fn: Callable[[str], int] | None = None,
        precomputed_ranks: Mapping[tuple[int, str], Sequence[tuple[int, float, float, float]]] | None = None,
    ) -> list[MatchResult]:
        """Сопоставляет вакансии (идентификатор и требования) с резюме."""
        if isinstance(self._scorer, E4CoverageEngine):
            return self._match_e4(
                self._scorer,
                vacancies,
                phrases,
                prepared_vectors,
                prepared_chunks,
                resume_id=resume_id,
                resume_text=resume_text,
                resume_fragments=resume_fragments,
                resume_profile=resume_profile,
                gate_decisions=gate_decisions,
                tok_size_fn=tok_size_fn,
                precomputed_ranks=precomputed_ranks,
            )
        start = time.perf_counter()
        vectors = dict(prepared_vectors or {})
        if phrases and any(
            r.should_score and r.text not in vectors for _, requirements in vacancies for r in requirements
        ):
            raise RuntimeError("Не подготовлены векторы требований вакансий")
        hybrid = isinstance(self._encoder, User2Encoder)
        if prepared_chunks is None:
            if isinstance(self._encoder, User2Encoder):
                if phrases:
                    raise RuntimeError("Не подготовлены document-векторы чанков резюме")
                prepared_chunks = []
            else:
                missing_phrases = [text for text in dict.fromkeys(phrases) if text not in vectors]
                vectors.update(zip(missing_phrases, self._encoder.encode(missing_phrases), strict=True))
                prepared_chunks = [vectors[p] for p in phrases]
        if len(prepared_chunks) != len(phrases):
            raise RuntimeError("Число векторов не совпадает с числом чанков резюме")
        ranker = ChunkRanker(phrases, prepared_chunks) if hybrid else None
        phrase_vectors = np.asarray(prepared_chunks, dtype=np.float32)
        ranked_by_text: dict[str, list[int]] = {}

        def rank(text: str) -> list[int]:
            if not phrases:
                return []
            if ranker is not None:
                return [i for i, _ in ranker.rank(text, vectors[text])]
            similarity = phrase_vectors @ np.asarray(vectors[text])
            return sorted(range(len(phrases)), key=lambda i: (-float(similarity[i]), i))[
                : self._config.phrases_per_requirement
            ]

        pair_positions: dict[tuple[str, str], int] = {}
        pairs: list[tuple[str, str]] = []
        index: list[list[tuple[int, int]]] = []  # на каждое требование: (позиция фразы, позиция пары)
        for _, requirements in vacancies:
            for requirement in requirements:
                if not requirement.should_score:
                    index.append([])
                    continue
                if requirement.text not in ranked_by_text:
                    ranked_by_text[requirement.text] = rank(requirement.text)
                ranked = ranked_by_text[requirement.text]
                item: list[tuple[int, int]] = []
                for phrase_pos in ranked:
                    pair = (requirement.text, phrases[phrase_pos])
                    if pair not in pair_positions:
                        pair_positions[pair] = len(pairs)
                        pairs.append(pair)
                    item.append((phrase_pos, pair_positions[pair]))
                index.append(item)
        retrieval_seconds = time.perf_counter() - start
        inference_seconds = 0.0
        frida = isinstance(self._scorer, FridaPairScorer)
        if isinstance(self._scorer, FridaPairScorer):
            inference_start = time.perf_counter()
            predictions = self._scorer.classify(pairs)
            inference_seconds = time.perf_counter() - inference_start
            if len(predictions) != len(pairs):
                raise ValueError("FRIDA4-07 вернула неполный пакет")
            scores = []
        else:
            predictions = []
            scores = self._scorer.score(pairs) if pairs else []
            if len(scores) != len(pairs) or not all(math.isfinite(value) for value in scores):
                raise ValueError("Модель вернула неполный или некорректный пакет")
        assessed = conflicts = 0

        results: list[MatchResult] = []
        cursor = 0
        for vacancy_id, requirements in vacancies:
            verdicts: list[RequirementVerdict] = []
            for number, requirement in enumerate(requirements, start=1):
                selections = index[cursor]
                cursor += 1
                best_phrase: int | None = None
                confidence = None
                if not requirement.should_score:
                    status, score = RequirementStatus.NOT_ASSESSABLE, 0.0
                elif not selections:
                    raise ValueError("Нет фрагментов для оценки требования")
                elif frida:
                    status, best_phrase, confidence, mixed = aggregate_frida(
                        [(position, predictions[pair]) for position, pair in selections]
                    )
                    assessed += 1
                    conflicts += int(mixed)
                    score = _credit(status)
                else:
                    best_score = -1.0
                    for phrase_pos, pair_pos in selections:
                        if scores[pair_pos] > best_score:
                            best_score, best_phrase = scores[pair_pos], phrase_pos
                    status = self._status(best_score)
                    score = min(1.0, max(0.0, best_score))
                if status not in (RequirementStatus.COVERED, RequirementStatus.PARTIALLY_COVERED):
                    best_phrase = None
                quote = phrases[best_phrase] if best_phrase is not None else None
                verdicts.append(
                    RequirementVerdict(
                        number,
                        requirement.text,
                        status,
                        quote,
                        requirement,
                        score,
                        best_phrase,
                        confidence,
                    )
                )
            coverage = coverage_summary(verdicts, self._config.type_weights)
            results.append(
                MatchResult(
                    vacancy_id,
                    coverage.percent,
                    tuple(verdicts),
                    coverage.lower,
                )
            )
        if isinstance(self._scorer, FridaPairScorer) and assessed:
            log.info(
                "FRIDA4 matching: pairs=%d assessed=%d conflicting_assessability=%d "
                "chunk_retrieval_s=%.3f frida_s=%.3f",
                len(pairs),
                assessed,
                conflicts,
                retrieval_seconds,
                inference_seconds,
            )
        return results

    def _status(self, score: float) -> RequirementStatus:
        if score >= self._config.covered_threshold:
            return RequirementStatus.COVERED
        if score >= self._config.partial_threshold:
            return RequirementStatus.PARTIALLY_COVERED
        return RequirementStatus.NOT_COVERED
