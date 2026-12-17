"""Offline inference and Unicode-safe windows for the selected USER2 snapshot."""

from __future__ import annotations

import json
from array import array
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from app.domain.models import Embedding, ResumeFragment
from app.ml.artifacts import artifact_files, fingerprint
from app.ml.retrieval import CHUNK_OVERLAP, CHUNK_PROFILE, CHUNK_WIDTH

MODEL_ID = "deepvk/USER2-base"
REVISION = "94bbff0cc696f26dc93b275fc874657727df0c29"
DIM = 768
MAX_TOKENS = 512
PREFIX = {"query": "search_query: ", "document": "search_document: "}


class User2Encoder:
    """Use the verified SentenceTransformers modules, including masked mean pooling."""

    dim = DIM

    def __init__(self, path: str, manifest: str, threads: int, batch_size: int) -> None:
        """Verify files and load the fixed model locally on CPU."""
        import torch
        from sentence_transformers import SentenceTransformer

        entry = json.loads(Path(manifest).read_text(encoding="utf-8"))["models"]["user2-base"]
        files = artifact_files(path)
        if entry["revision"] != REVISION or files != entry["files"]:
            raise ValueError("Файлы USER2-base или ревизия не совпадают с манифестом")
        self.config = {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "files": files,
            "dim": DIM,
            "pooling": "masked-mean-include-prompt",
            "normalize": "L2-fp32",
            "precision": "fp32",
            "attention": "eager",
            "reference_compile": False,
            "prefix": PREFIX,
            "max_tokens": MAX_TOKENS,
            "preprocessing": "prefix-then-fast-tokenizer-special-tokens-right-truncation",
        }
        self.version = fingerprint(self.config)
        self._torch = torch
        self._batch_size = batch_size
        torch.set_num_threads(threads)
        st_cls: Any = SentenceTransformer
        self.model = st_cls(
            path,
            device="cpu",
            trust_remote_code=False,
            local_files_only=True,
            model_kwargs={"torch_dtype": torch.float32, "attn_implementation": "eager"},
            config_kwargs={"reference_compile": False},
            tokenizer_kwargs={"local_files_only": True},
        )
        self.model.max_seq_length = MAX_TOKENS
        self.model.eval()
        self.tokenizer: Any = self.model.tokenizer
        pool = self.model[1]
        modes = {k for k, v in vars(pool).items() if k.startswith("pooling_mode_") and v is True}
        is_mean_pool = modes == {"pooling_mode_mean_tokens"} or getattr(pool, "pooling_mode", None) == "mean"
        if (
            not self.tokenizer.is_fast
            or self.tokenizer.padding_side != "right"
            or self.tokenizer.truncation_side != "right"
            or not is_mean_pool
            or not pool.include_prompt
            or any(p.dtype != torch.float32 for p in self.model.parameters())
        ):
            raise ValueError("Параметры USER2-base не соответствуют эксперименту")

    def input_length(self, text: str, role: Literal["query", "document"]) -> int:
        """Count the complete model input before truncation."""
        return len(self.tokenizer(PREFIX[role] + text, truncation=False, verbose=False)["input_ids"])

    def encode(self, texts: Sequence[str], role: Literal["query", "document"]) -> list[Embedding]:
        """Embed an explicitly prompted batch and verify normalized FP32 vectors."""
        if not texts:
            return []
        with self._torch.inference_mode():
            output = self.model.encode(
                list(texts),
                batch_size=self._batch_size,
                prompt=PREFIX[role],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        vectors = np.asarray(output, dtype=np.float32)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        if (
            vectors.shape != (len(texts), DIM)
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5, rtol=0)
        ):
            raise ValueError("Некорректные векторы USER2-base")
        return [array("f", vector) for vector in vectors]

    def encode_requirements(self, texts: Sequence[str]) -> list[Embedding]:
        """Enforce the complete query budget used by Chunk Retrieval."""
        if any(self.input_length(text, "query") > MAX_TOKENS for text in texts):
            raise ValueError("Требование превышает лимит USER2 с префиксом")
        return self.encode(texts, "query")


class User2ResumeSegmenter:
    """Match the pilot's 256-content-token windows with Unicode offset boundaries."""

    def __init__(self, encoder: User2Encoder) -> None:
        """Use the same tokenizer for segmentation and for model input."""
        self._encoder = encoder
        self.version = fingerprint([encoder.version, CHUNK_PROFILE["window"]])

    def split(self, text: str) -> list[ResumeFragment]:
        """Return original substrings covering the text through its final character."""
        if not text.strip():
            return []
        tokenizer = self._encoder.tokenizer
        offsets = tokenizer(
            text, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False
        )["offset_mapping"]
        if not offsets:
            return [ResumeFragment(0, text, 0, len(text))]
        n = len(offsets)
        if any(not 0 <= start < end <= len(text) for start, end in offsets):
            raise ValueError("Некорректные смещения USER2")

        def boundary(i: int) -> bool:
            return i == 0 or i == n or offsets[i - 1][1] <= offsets[i][0]

        chunks: list[ResumeFragment] = []
        start = 0
        while start < n:
            end = min(start + CHUNK_WIDTH, n)
            begin_char = 0 if start == 0 else offsets[start][0]
            while end > start:
                if boundary(end):
                    end_char = len(text) if end == n else offsets[end][0]
                    chunk = text[begin_char:end_char]
                    content = tokenizer(chunk, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
                    if len(content) <= CHUNK_WIDTH and self._encoder.input_length(chunk, "document") <= MAX_TOKENS:
                        break
                end -= 1
            if end == start:
                raise ValueError("Невозможно выделить чанк USER2 в пределах токенного бюджета")
            chunks.append(ResumeFragment(len(chunks), chunk, begin_char, end_char))
            if end == n:
                break
            next_start = max(start + 1, end - CHUNK_OVERLAP)
            while next_start > start and not boundary(next_start):
                next_start -= 1
            start = end if next_start == start else next_start
        return chunks
