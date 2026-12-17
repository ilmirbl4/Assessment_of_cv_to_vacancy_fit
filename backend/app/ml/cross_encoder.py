"""Офлайн-инференс кросс-энкодера с 8-битной квантизацией."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from app.ml.artifacts import identity

MODEL_FILE = "onnx/model_quint8_avx2.onnx"


class OnnxPairScorer:
    """Оценивает пары требования и фрагмента на CPU через ONNX Runtime."""

    def __init__(self, path: str, manifest_path: str, batch_size: int, threads: int, *, workers: int = 1) -> None:
        """Проверяет локальный граф и загружает его с исходным токенизатором."""
        from onnxruntime import InferenceSession, SessionOptions  # type: ignore[import-untyped]
        from transformers import AutoTokenizer

        self.version, self.config = identity(
            "cross_encoder", path, {"pair_batch_size": batch_size}, manifest_path, onnx_file=MODEL_FILE
        )
        options = SessionOptions()
        # Parallel batches already occupy CPU threads. Keep each ONNX run single-threaded in that mode.
        options.intra_op_num_threads = threads if workers == 1 else 1
        self._session = InferenceSession(
            str(Path(path) / MODEL_FILE), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_names = tuple(node.name for node in self._session.get_inputs())
        tokenizer_factory: Any = AutoTokenizer
        self._tokenizer: Any = tokenizer_factory.from_pretrained(path, local_files_only=True)
        self._batch_size = batch_size
        self._workers = workers

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Группирует пары по длине и возвращает оценки в порядке входа."""
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        batches = [order[start : start + self._batch_size] for start in range(0, len(order), self._batch_size)]
        # The tokenizer changes its padding and truncation settings, so only ONNX runs in the pool.
        inputs = (self._batch_inputs(pairs, indices) for indices in batches)
        workers = min(self._workers, len(batches))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cross-encoder") as executor:
                batch_scores = list(executor.map(self._score_batch, inputs))
        else:
            batch_scores = list(map(self._score_batch, inputs))

        scores = [0.0] * len(pairs)
        for indices, values in zip(batches, batch_scores, strict=True):
            for index, value in zip(indices, values, strict=True):
                scores[index] = value
        return scores

    def _batch_inputs(self, pairs: Sequence[tuple[str, str]], indices: Sequence[int]) -> dict[str, NDArray[np.int64]]:
        batch = self._tokenizer(
            [pairs[i][0] for i in indices],
            [pairs[i][1] for i in indices],
            padding=True,
            truncation="longest_first",
            return_tensors="np",
        )
        return {name: batch[name] for name in self._input_names}

    def _score_batch(self, inputs: dict[str, NDArray[np.int64]]) -> list[float]:
        logits = self._session.run(["logits"], inputs)[0]
        if logits.shape != (inputs["input_ids"].shape[0], 1):
            raise ValueError("Кросс-энкодер должен возвращать один логит на пару")
        return [sigmoid(float(logit)) for logit in logits[:, 0]]


def sigmoid(value: float) -> float:
    """Apply exactly one stable sigmoid to a finite raw logit."""
    if not math.isfinite(value):
        raise ValueError("Кросс-энкодер вернул нечисловой логит")
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)
