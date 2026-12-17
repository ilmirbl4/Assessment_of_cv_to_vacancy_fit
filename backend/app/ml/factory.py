"""Mandatory offline models and a bounded shared inference executor."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal

from app.config import Settings
from app.domain.models import Embedding, ModelSpec
from app.ml.artifacts import fingerprint
from app.ml.frida_cross_encoder import ARTIFACT_KEY, FRIDA_COVERAGE_PROFILE, FridaPairScorer
from app.ml.frida_cross_encoder import MODEL_NAME as FRIDA_MODEL_NAME
from app.ml.interfaces import BiEncoder, PairScorer, RequirementExtractor, ResumeSegmenter
from app.ml.matcher import COVERAGE_VERSION
from app.ml.ner_result import DEDUP_VERSION, MAPPING_VERSION, MODALITY_VERSION, REVIEW_VERSION
from app.ml.normalization import VERSION as NORMALIZATION_VERSION
from app.ml.retrieval import CANDIDATE_PROFILE, CHUNK_PROFILE
from app.ml.user2 import MODEL_ID, User2Encoder, User2ResumeSegmenter

log = logging.getLogger(__name__)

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
    bi_encoder: BiEncoder | User2Encoder
    scorer: PairScorer | FridaPairScorer
    max_pending: int = 12
    _pending: int = 0
    _executor: ThreadPoolExecutor = field(default_factory=lambda: ThreadPoolExecutor(max_workers=1))

    @property
    def hybrid_retrieval(self) -> bool:
        """Indicate that the encoder uses the selected retrieval profile."""
        return isinstance(self.bi_encoder, User2Encoder)

    @property
    def uses_frida(self) -> bool:
        """Identify matching flows with class verdicts."""
        return isinstance(self.scorer, FridaPairScorer)

    def encode(self, texts: Sequence[str], role: Literal["query", "document", "requirement"]) -> list[Embedding]:
        """Keep roles explicit at the inference call sites."""
        if isinstance(self.bi_encoder, User2Encoder):
            if role == "requirement":
                return self.bi_encoder.encode_requirements(texts)
            return self.bi_encoder.encode(texts, role)
        return self.bi_encoder.encode(texts)

    @property
    def ner_analysis_version(self) -> str:
        """Version stored occurrences and their grouping independently of the raw NER cache."""
        return fingerprint([self.extractor.version, MAPPING_VERSION, MODALITY_VERSION, DEDUP_VERSION, REVIEW_VERSION])

    @property
    def vacancy_model_version(self) -> str:
        """Version the derived vacancy analysis independently of resume preparation."""
        processing = dict(CURRENT_PROCESSING)
        if self.hybrid_retrieval:
            processing["embedding_hash"] = "sha256-r03-v1"
        return fingerprint([self.ner_analysis_version, self.bi_encoder.version, processing])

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
    from app.ml.cross_encoder import OnnxPairScorer
    from app.ml.n13 import N13RequirementExtractor

    if settings.ml_ner_batch_size != 1 or settings.ml_ner_max_tokens is not None or settings.ml_ner_overlap is not None:
        raise ValueError("N13 требует ML_NER_BATCH_SIZE=1. Уберите ML_NER_MAX_TOKENS и ML_NER_OVERLAP")
    extractor = N13RequirementExtractor(settings.ml_ner_path, settings.ml_ner_python, settings.ml_ner_threads)
    try:
        bi_encoder = User2Encoder(
            settings.ml_bi_encoder_path,
            settings.ml_manifest_path,
            settings.ml_torch_threads,
            settings.ml_encoder_batch_size,
        )
        scorer: PairScorer | FridaPairScorer
        if Path(settings.ml_cross_encoder_path).name == ARTIFACT_KEY:
            scorer = FridaPairScorer(
                settings.ml_cross_encoder_path,
                settings.ml_manifest_path,
                settings.ml_frida_batch_size,
                threads=settings.ml_frida_threads,
                sort_by_length=settings.ml_frida_sort_by_length,
            )
            log.info(
                "FRIDA4-07 CPU runtime: threads=%d batch_size=%d sort_by_length=%s",
                settings.ml_frida_threads,
                settings.ml_frida_batch_size,
                settings.ml_frida_sort_by_length,
            )
        else:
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
    log.info(
        "Pair scorer: %s fingerprint=%s",
        FRIDA_MODEL_NAME if isinstance(scorer, FridaPairScorer) else "mmarco-mMiniLMv2-L12-H384-v1",
        scorer.version,
    )
    return MlComponents(
        extractor,
        User2ResumeSegmenter(bi_encoder),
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
            None if ml.hybrid_retrieval else settings.match_phrases_per_requirement,
            None if ml.uses_frida else settings.ml_partial_threshold,
            None if ml.uses_frida else settings.ml_covered_threshold,
            [CANDIDATE_PROFILE, CHUNK_PROFILE] if ml.hybrid_retrieval else "semantic-topk-v1",
            FRIDA_COVERAGE_PROFILE if ml.uses_frida else COVERAGE_VERSION,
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
            MODEL_ID if ml.hybrid_retrieval else "deepvk/USER-bge-m3",
            ml.bi_encoder.version,
            settings.ml_bi_encoder_path,
            ml.bi_encoder.dim,
            getattr(ml.bi_encoder, "config", {}),
        ),
        ModelSpec(
            "cross_encoder",
            FRIDA_MODEL_NAME if ml.uses_frida else "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
            ml.scorer.version,
            settings.ml_cross_encoder_path,
            None,
            ml.scorer.config
            if isinstance(ml.scorer, FridaPairScorer)
            else {**getattr(ml.scorer, "config", {}), "usage": "temporary-pair-scorer"},
        ),
    ]
