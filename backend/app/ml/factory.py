"""Mandatory offline models and a bounded shared inference executor."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from app.config import Settings
from app.domain.models import ModelSpec
from app.ml.artifacts import fingerprint
from app.ml.fragments import RuleResumeSegmenter
from app.ml.interfaces import BiEncoder, PairScorer, RequirementExtractor, ResumeSegmenter
from app.ml.matcher import COVERAGE_VERSION
from app.ml.ner_result import DEDUP_VERSION, MAPPING_VERSION, MODALITY_VERSION, REVIEW_VERSION
from app.ml.normalization import VERSION as NORMALIZATION_VERSION

CURRENT_PROCESSING = {
    "content_hash": "ner-pair-and-embedding-text-v1",
    "embedding_hash": "sha256-encoder-text-v1",
    "normalization": NORMALIZATION_VERSION,
}


@dataclass(slots=True)
class MlComponents:
    """Shared models; only one CPU inference runs at a time."""

    extractor: RequirementExtractor
    segmenter: ResumeSegmenter
    bi_encoder: BiEncoder
    scorer: PairScorer
    max_pending: int = 12
    _pending: int = 0
    _executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=1))

    @property
    def ner_analysis_version(self) -> str:
        """Version stored occurrences and their grouping independently of the raw NER cache."""
        return fingerprint([self.extractor.version, MAPPING_VERSION, MODALITY_VERSION, DEDUP_VERSION, REVIEW_VERSION])

    @property
    def vacancy_model_version(self) -> str:
        """Version the derived vacancy analysis independently of resume preparation."""
        return fingerprint([self.ner_analysis_version, self.bi_encoder.version, CURRENT_PROCESSING])

    @property
    def resume_model_version(self) -> str:
        """Identity of resume preparation: segmentation and the embedding model only."""
        return fingerprint([self.segmenter.version, self.bi_encoder.version])

    async def run(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Bound the queue and keep the slot until a cancelled thread actually completes."""
        if self._pending >= self.max_pending:
            from fastapi import HTTPException

            raise HTTPException(503, "Очередь обработки заполнена. Повторите запрос позже.")
        job = self._executor.submit(partial(fn, *args))
        future = asyncio.wrap_future(job)
        self._pending += 1

        def release_slot(done: asyncio.Future[Any]) -> None:
            self._pending -= 1
            if not done.cancelled():
                done.exception()  # A timed-out caller may no longer be waiting for this result.

        future.add_done_callback(release_slot)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            job.cancel()
            raise


def build_ml(settings: Settings) -> MlComponents:
    """Load all mandatory artifacts; never fall back to lexical scores."""
    from app.ml.bi_encoder import SentenceTransformersBiEncoder
    from app.ml.cross_encoder import OnnxPairScorer
    from app.ml.n13 import N13RequirementExtractor

    if settings.ml_ner_batch_size != 1 or settings.ml_ner_max_tokens is not None or settings.ml_ner_overlap is not None:
        raise ValueError("N13 требует ML_NER_BATCH_SIZE=1. Уберите ML_NER_MAX_TOKENS и ML_NER_OVERLAP")
    extractor = N13RequirementExtractor(settings.ml_ner_path, settings.ml_ner_python, settings.ml_ner_threads)
    try:
        bi_encoder = SentenceTransformersBiEncoder(settings.ml_bi_encoder_path, settings.ml_torch_threads, settings)
        scorer = OnnxPairScorer(
            settings.ml_cross_encoder_path,
            settings.ml_manifest_path,
            settings.ml_batch_size,
            settings.ml_torch_threads,
            workers=settings.ml_cross_encoder_workers,
        )
    except BaseException:
        extractor.close()
        raise
    return MlComponents(
        extractor,
        RuleResumeSegmenter(),
        bi_encoder,
        scorer,
        settings.ml_max_pending,
    )


def pipeline_id(ml: MlComponents, settings: Settings) -> str:
    """Coverage cache includes selection, extraction, aggregation and thresholds."""
    return fingerprint(
        [
            ml.resume_model_version,
            ml.vacancy_model_version,
            ml.scorer.version,
            settings.match_phrases_per_requirement,
            settings.ml_partial_threshold,
            settings.ml_covered_threshold,
            "semantic-topk-v1",
            COVERAGE_VERSION,
        ]
    )


def model_specs(ml: MlComponents, settings: Settings) -> list[ModelSpec]:
    """Mathematical model identity is separate from thresholds and deployment paths."""
    return [
        ModelSpec(
            "ner",
            "gliner-n13" if hasattr(ml.extractor, "predict_raw") else "test-requirement-extractor",
            ml.ner_analysis_version,
            settings.ml_ner_path,
            None,
            {
                **getattr(ml.extractor, "config", {}),
                "raw_version": ml.extractor.version,
                "mapping": MAPPING_VERSION,
                "modality": MODALITY_VERSION,
                "dedup": DEDUP_VERSION,
                "review": REVIEW_VERSION,
            },
        ),
        ModelSpec(
            "bi_encoder",
            "deepvk/USER-bge-m3",
            ml.bi_encoder.version,
            settings.ml_bi_encoder_path,
            ml.bi_encoder.dim,
            getattr(ml.bi_encoder, "config", {}),
        ),
        ModelSpec(
            "cross_encoder",
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            ml.scorer.version,
            settings.ml_cross_encoder_path,
            None,
            getattr(ml.scorer, "config", {}),
        ),
    ]
