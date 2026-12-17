"""Загрузка пакета сырых вакансий: нормализация, выделение требований, запись (раздел 8.4)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from itertools import batched
from time import perf_counter
from typing import Any

from app.collector.normalizer import InvalidVacancyError, normalize
from app.domain.clock import Clock
from app.domain.models import NormalizedVacancy, Vacancy
from app.ml.e4 import E4CoverageEngine
from app.ml.factory import MlComponents
from app.repositories.interfaces import VacancyRepository
from app.services.requirement_vectors import REQUIREMENT_BATCH_SIZE, store_requirement_batch
from app.services.vacancy_analysis import VacancyAnalysis

log = logging.getLogger("app.collector.ingest")


@dataclass(slots=True)
class IngestResult:
    """Итог загрузки пакета."""

    new: int = 0
    updated: int = 0
    unchanged: int = 0
    errors: int = 0
    seen_ids: set[str] = field(default_factory=set)


def base_vacancy(norm: NormalizedVacancy, ml: MlComponents, now: datetime) -> Vacancy:
    """Доменная вакансия без требований и вектора (для неизменённых: анализ остаётся прежним)."""
    return Vacancy(
        id=norm.id,
        title=norm.title,
        salary_from=norm.salary_from,
        salary_to=norm.salary_to,
        employer_name=norm.employer_name,
        published_at=norm.published_at,
        region_code=norm.region_code,
        region_name=norm.region_name,
        employment_code=norm.employment_code,
        schedule_code=norm.schedule_code,
        experience_code=norm.experience_code,
        professional_area=norm.professional_area,
        source_url=norm.source_url,
        source_fields=norm.source_fields,
        requirements=(),
        embedding=None,
        model_version=ml.vacancy_model_version,
        date_modify=norm.date_modify,
        is_active=True,
        first_seen_at=now,
        updated_at=now,
        raw=norm.raw,
        requirements_section=norm.requirements,
        duties_section=norm.duties,
        qualification=norm.qualification,
        education=norm.education,
        experience_years=norm.experience_years,
        employer=norm.employer,
        content_hash=norm.content_hash,
        embedding_input_hash=norm.embedding_input_hash,
        ner_input=norm.ner_input if hasattr(ml.extractor, "predict_raw") else None,
        retrieval_text=norm.retrieval_text,
    )


class VacancyIngestor:
    """Конвейер загрузки пакетов вакансий (общий для сбора и демо-данных)."""

    def __init__(
        self, repo: VacancyRepository, ml: MlComponents, clock: Clock, timezone: str, analysis: VacancyAnalysis
    ) -> None:
        """Создаёт конвейер."""
        self._repo = repo
        self._ml = ml
        self._clock = clock
        self._timezone = timezone
        self._analysis = analysis
        self._seen_values: set[str] = set()

    async def ingest(
        self, batch: Sequence[Mapping[str, Any]], run_id: str | None = None, checkpoint: tuple[str, int] | None = None
    ) -> IngestResult:
        """Нормализует и сохраняет пакет; неизменённые не пересчитываются, ошибочные считаются и пропускаются."""
        start = perf_counter()
        result = IngestResult()
        now = self._clock.now()
        unique: dict[str, NormalizedVacancy] = {}
        for raw in batch:
            try:
                norm = normalize(raw, self._seen_values, self._timezone, use_r03=self._ml.hybrid_retrieval)
            except InvalidVacancyError as exc:
                result.errors += 1
                log.warning("Запись %s пропущена: %s", raw.get("id"), exc)
                continue
            result.seen_ids.add(norm.id)
            known = unique.get(norm.id)
            if known is None or norm.date_modify > known.date_modify:
                unique[norm.id] = norm
        if result.errors and checkpoint:
            raise ValueError(f"Некорректных записей в пакете: {result.errors}")
        if not unique:
            return result
        states = await self._repo.get_ingest_states(list(unique), self._ml.vacancy_model_version)
        stale = {vid for vid, state in states.items() if state.date_modify > unique[vid].date_modify}
        fresh = stale | {
            vid
            for vid, norm in unique.items()
            if (state := states.get(vid)) is not None
            and state.analysis_fresh
            and state.content_hash == norm.content_hash
        }
        pending = [vac for vid, vac in unique.items() if vid not in fresh]
        requirements = await self._analysis.requirements(pending)
        vectors = await self._analysis.embeddings(
            [v for v in pending if not (v.id in states and states[v.id].embedding_input_hash == v.embedding_input_hash)]
        )
        analysed = [
            replace(base_vacancy(v, self._ml, now), requirements=requirements[v.id], embedding=vectors.get(v.id))
            for v in pending
        ]
        vector_start = perf_counter()
        scorable_texts = list(
            dict.fromkeys(r.text for vacancy in analysed for r in vacancy.requirements if r.should_score)
        )
        if isinstance(self._ml.scorer, E4CoverageEngine) and scorable_texts:
            gate_ver = self._ml.scorer.gate.version
            gate_decisions = await self._repo.get_gate_decisions(gate_ver, scorable_texts)
            missing_gate = [t for t in scorable_texts if t not in gate_decisions]
            if missing_gate:
                fresh_gate = await self._ml.run(self._ml.scorer.gate.score_many, missing_gate)
                await self._repo.save_gate_decisions(gate_ver, fresh_gate)
                gate_decisions.update(fresh_gate)
            texts = [t for t in scorable_texts if gate_decisions[t][1]]
        else:
            texts = list(dict.fromkeys(r.text for vacancy in analysed for r in vacancy.requirements))
        missing_vectors = await self._repo.missing_requirement_vectors(texts)
        for texts_batch in batched(missing_vectors, REQUIREMENT_BATCH_SIZE):
            await store_requirement_batch(self._ml, self._repo, texts_batch)
        kept = [base_vacancy(unique[vid], self._ml, now) for vid in fresh]
        storage_start = perf_counter()
        stored = await self._repo.upsert_batch(
            [*analysed, *kept], keep_analysis=fresh, ingestion_run_id=run_id, checkpoint=checkpoint
        )
        result.new, result.updated, result.unchanged = stored.new, stored.updated, stored.unchanged
        result.errors += len(stored.failed_ids)
        log.info(
            "Vacancy ingest: records=%s stale=%s reused_analysis=%s requirement_vectors=%s "
            "requirement_vectors_s=%.3f storage_s=%.3f total_s=%.3f",
            len(unique),
            len(stale),
            len(fresh - stale),
            len(missing_vectors),
            storage_start - vector_start,
            perf_counter() - storage_start,
            perf_counter() - start,
        )
        return result
