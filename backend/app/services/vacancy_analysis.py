"""Shared bounded vacancy inference for collection, staging and reference features."""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import Coroutine, Sequence
from itertools import batched
from time import perf_counter
from typing import Any

from app.domain.models import Embedding, NormalizedVacancy, VacancyRequirement
from app.domain.ner_input import NerInput
from app.ml.factory import MlComponents
from app.ml.ner_result import RawSpan, group_counts, logical_requirements
from app.ml.vacancy_text import vacancy_embedding_text
from app.repositories.postgres.ner_cache import PgNerCache

log = logging.getLogger(__name__)


def _predict(extractor: Any, inp: NerInput) -> tuple[list[RawSpan], int, float]:
    start = perf_counter()
    spans = extractor.predict_raw(inp)
    return spans, int(getattr(extractor, "windows", 0)), perf_counter() - start


async def _finish_claim(
    work: Coroutine[Any, Any, tuple[list[RawSpan], int, float, float]],
) -> tuple[list[RawSpan], int, float, float]:
    """Keep the session claim until a started inference has finished persisting."""
    task = asyncio.create_task(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Keep a reference and let the database commit a successful result
        # before cancellation releases the advisory lock.
        await task
        raise


class VacancyAnalysis:
    """Use one raw cache and one domain postprocessor everywhere vacancies are analyzed."""

    def __init__(self, ml: MlComponents, cache: PgNerCache | None) -> None:
        """Bind inference and the permanent cache."""
        self.ml, self.cache = ml, cache

    async def embeddings(self, batch: Sequence[NormalizedVacancy]) -> dict[str, Embedding]:
        """Schedule bounded bi-encoder batches using the versioned vacancy representation."""
        start = perf_counter()
        vectors: dict[str, Embedding] = {}
        for chunk in batched(batch, 16):
            texts = [
                v.retrieval_text
                if v.retrieval_text is not None
                else vacancy_embedding_text(v.title, v.requirements, v.duties)
                for v in chunk
            ]
            encoded = await self.ml.run(self.ml.encode, texts, "document")
            vectors.update(zip((v.id for v in chunk), encoded, strict=True))
        if batch:
            log.info("Vacancy embeddings: count=%s seconds=%.3f", len(batch), perf_counter() - start)
        return vectors

    async def _fill(
        self, cache: PgNerCache, conn: Any, inp: NerInput, digest: bytes, vacancy_id: str, stats: Counter[str]
    ) -> tuple[list[RawSpan], int, float, float]:
        extractor = self.ml.extractor
        try:
            spans, windows, elapsed = await self.ml.run(_predict, extractor, inp)
        except Exception:
            stats["failed_inferences"] += 1
            log.warning("NER failed: vacancy_id=%s input_hash=%s", vacancy_id, digest.hex())
            raise
        start = perf_counter()
        persisted = await cache.save(conn, extractor.version, digest, inp, spans)
        return persisted, windows, elapsed, perf_counter() - start

    async def requirements(self, batch: Sequence[NormalizedVacancy]) -> dict[str, tuple[VacancyRequirement, ...]]:
        """Extract per unique nonempty input and map every vacancy's result independently."""
        if not batch:
            return {}
        extractor = self.ml.extractor
        cache = self.cache
        if not hasattr(extractor, "predict_raw"):
            # Existing in-memory test doubles and the explicit legacy rollback command.
            values = await self.ml.run(extractor.extract_many, batch)
            return {v.id: tuple(result) for v, result in zip(batch, values, strict=True)}
        if cache is None:
            raise RuntimeError("Для N13 требуется постоянный кеш")
        start = perf_counter()
        stats: Counter[str] = Counter(records=len(batch))
        inputs: dict[bytes, tuple[str, NerInput]] = {}
        keys: dict[str, bytes] = {}
        results: dict[str, tuple[VacancyRequirement, ...]] = {}
        for vacancy in batch:
            inp = vacancy.ner_input
            if inp.empty:
                stats["empty"] += 1
                results[vacancy.id] = ()
                continue
            key = keys[vacancy.id] = inp.digest
            if key in inputs:
                if inputs[key][1] != inp:
                    raise ValueError(f"Коллизия хешей входа NER: {key.hex()}")
                stats["duplicates_within_batch"] += 1
            else:
                inputs[key] = (vacancy.id, inp)
        lookup_start = perf_counter()
        rows = await cache.lookup(extractor.version, inputs.keys())
        lookup_seconds = perf_counter() - lookup_start
        lock_seconds = inference_seconds = storage_seconds = 0.0
        predictions: dict[bytes, list[RawSpan]] = {}
        try:
            for digest, (vacancy_id, inp) in inputs.items():
                if digest in rows:
                    stats["persistent_hit"] += 1
                    predictions[digest] = cache.validate(rows[digest], inp)
                    continue
                lock_start = perf_counter()
                async with cache.claim(extractor.version, digest) as conn:
                    row = await cache.get(conn, extractor.version, digest)
                    lock_seconds += perf_counter() - lock_start
                    if row is not None:
                        stats["persistent_hit"] += 1
                        predictions[digest] = cache.validate(row, inp)
                        continue
                    stats["unique_miss"] += 1
                    predictions[digest], windows, elapsed, storage_elapsed = await _finish_claim(
                        self._fill(cache, conn, inp, digest, vacancy_id, stats)
                    )
                    stats["successful_inferences"] += 1
                    stats["forward_windows"] += windows
                    inference_seconds += elapsed
                    storage_seconds += storage_elapsed
            for vacancy in batch:
                if vacancy.id in keys:
                    results[vacancy.id] = logical_requirements(vacancy.ner_input, predictions[keys[vacancy.id]])
                    stats.update(group_counts(results[vacancy.id]))
        finally:
            attempted = stats["persistent_hit"] + stats["unique_miss"]
            log.info(
                "Vacancy NER: %s hit_rate=%.4f lookup_s=%.3f claim_s=%.3f inference_s=%.3f "
                "store_s=%.3f total_s=%.3f worker_rss_mib=%.1f worker_cpu_s=%.3f",
                dict(stats),
                stats["persistent_hit"] / attempted if attempted else 0,
                lookup_seconds,
                lock_seconds,
                inference_seconds,
                storage_seconds,
                perf_counter() - start,
                float(getattr(extractor, "peak_rss_mib", 0)),
                float(getattr(extractor, "cpu_seconds", 0)),
            )
        return results
