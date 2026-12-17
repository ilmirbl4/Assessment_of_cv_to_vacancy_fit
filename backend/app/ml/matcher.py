"""Сопоставление требований вакансий с фразами резюме (логика поверх ``PairScorer``)."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from app.domain.models import (
    MatchResult,
    Modality,
    RequirementStatus,
    RequirementType,
    RequirementVerdict,
    VacancyRequirement,
)
from app.ml.frida_cross_encoder import LABELS, FridaPairScorer, PairClassification
from app.ml.interfaces import BiEncoder, PairScorer
from app.ml.retrieval import ChunkRanker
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

    phrases_per_requirement: int = 3
    covered_threshold: float = 0.75
    partial_threshold: float = 0.45
    type_weights: Mapping[RequirementType, float] = field(default_factory=dict)


class RequirementMatcher:
    """Выносит вердикты по требованиям; все пары оцениваются одним пакетным вызовом."""

    def __init__(
        self, scorer: PairScorer | FridaPairScorer, config: MatcherConfig, encoder: BiEncoder | User2Encoder
    ) -> None:
        """Создаёт сопоставитель."""
        self._scorer = scorer
        self._encoder = encoder
        self._config = config

    def match(
        self,
        vacancies: Sequence[tuple[str, Sequence[VacancyRequirement]]],
        phrases: Sequence[str],
        prepared_vectors: Mapping[str, Sequence[float]] | None = None,
        prepared_chunks: Sequence[Sequence[float]] | None = None,
    ) -> list[MatchResult]:
        """Сопоставляет вакансии (идентификатор и требования) с фразами резюме.

        Args:
            vacancies: пары «идентификатор вакансии — требования».
            phrases: тексты фрагментов резюме; позиция фразы равна ``ord`` фрагмента.
            prepared_vectors: готовые query-векторы требований.
            prepared_chunks: document-векторы чанков в порядке ord.

        Returns:
            Результаты в порядке ``vacancies``.
        """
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
