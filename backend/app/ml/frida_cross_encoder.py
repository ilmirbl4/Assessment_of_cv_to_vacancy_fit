"""Offline FRIDA4-07 inference with the export's ordered four-class contract."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from app.domain.models import RequirementStatus
from app.ml.artifacts import fingerprint

if TYPE_CHECKING:
    from tokenizers import Encoding

ARTIFACT_KEY = "rubert-mini-frida-stage2-onnx"
MODEL_NAME = "FRIDA4-07"
BASE_REVISION = "bca23f9a824edac256234f60193345cf299356e1"
LABELS = ("COVERED", "PARTIALLY_COVERED", "NOT_COVERED", "NOT_ASSESSABLE")
MAX_LENGTH = 256
CPU_THREADS = 4
FRIDA_COVERAGE_PROFILE = {
    "classifier": "softmax-argmax",
    "aggregation": "covered-partial-negative-before-abstain",
    "evidence": "selected-class-probability-then-retrieval-rank",
    "coverage": "credit-1-0.5-0-lower-all-applicable",
    "cache": "frida4-verdict-v2",
}
INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")


@dataclass(frozen=True, slots=True)
class PairClassification:
    """FRIDA scores in the documented class order."""

    logits: tuple[float, ...]
    probabilities: tuple[float, ...]

    @property
    def confidence(self) -> float:
        """Return the winning class probability."""
        return max(self.probabilities)

    @property
    def status(self) -> RequirementStatus:
        """Map the model label to the corresponding public coverage status."""
        return RequirementStatus(self.label.lower())

    @property
    def label(self) -> str:
        """Return the export's argmax with the first class winning ties."""
        return LABELS[max(range(len(LABELS)), key=self.probabilities.__getitem__)]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class FridaPairScorer:
    """Score batched requirement/chunk pairs with one CPU ORT session."""

    def __init__(
        self,
        path: str,
        manifest_path: str,
        batch_size: int,
        *,
        threads: int = CPU_THREADS,
        sort_by_length: bool = False,
    ) -> None:
        """Validate the bundled checkpoint and load the FP32 graph on CPU."""
        import onnxruntime as ort  # type: ignore[import-untyped]
        from tokenizers import Tokenizer

        if batch_size < 1:
            raise ValueError("Размер пакета FRIDA4-07 должен быть положительным")
        if not 1 <= threads <= 6:
            raise ValueError("FRIDA4-07 поддерживает от 1 до 6 потоков CPU")
        root = Path(path)
        entry = _read_json(Path(manifest_path))["models"][ARTIFACT_KEY]
        files = entry["files"]
        required = ("model.onnx", "config.json", "tokenizer.json", "inference_spec.json", "verification.json")
        if (
            entry["base_revision"] != BASE_REVISION
            or not set(required) <= files.keys()
            or any(_digest(root / name) != checksum for name, checksum in files.items())
        ):
            raise ValueError("Артефакты FRIDA4-07 не совпадают с манифестом")
        spec = _read_json(root / "inference_spec.json")
        config = _read_json(root / "config.json")
        export = _read_json(root / "verification.json")
        if (
            spec["config"]["id"] != MODEL_NAME
            or spec["best"]["epoch"] != 9
            or spec["revision"] != BASE_REVISION
            or spec["pair_order"] != ["chunk", "requirement"]
            or spec["config"]["max_length"] != MAX_LENGTH
            or tuple(config["id2label"][str(i)] for i in range(len(LABELS))) != LABELS
            or config["label2id"] != {label: i for i, label in enumerate(LABELS)}
            or export["export"] != {"format": "ONNX", "opset": 17, "precision": "FP32", "external_data": False}
        ):
            raise ValueError("Конфигурация FRIDA4-07 не соответствует контракту экспорта")

        self.config = {
            "files": {name: files[name] for name in required[:3]},
            "model": MODEL_NAME,
            "base_revision": BASE_REVISION,
            "stage": 2,
            "epoch": 9,
            "onnx": export["export"],
            "labels": LABELS,
            "pair_order": spec["pair_order"],
            "max_length": MAX_LENGTH,
            "tokenization": "bert-pair-special-tokens-longest-first-right-padding",
            "coverage_profile": FRIDA_COVERAGE_PROFILE,
        }
        self.version = fingerprint(self.config)
        self._batch_size = batch_size
        self._pad_id = config["pad_token_id"]
        self._tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=MAX_LENGTH, strategy="longest_first", direction="right")
        self._unpadded_tokenizer = Tokenizer.from_str(self._tokenizer.to_str()) if sort_by_length else None
        if self._unpadded_tokenizer is not None:
            self._unpadded_tokenizer.no_padding()
        self._tokenizer.enable_padding(
            direction="right",
            pad_id=self._pad_id,
            pad_type_id=0,
            pad_token="[PAD]",  # noqa: S106
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(
            str(root / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inputs = {node.name: node for node in self._session.get_inputs()}
        outputs = self._session.get_outputs()
        if (
            self._session.get_providers() != ["CPUExecutionProvider"]
            or set(inputs) != set(INPUT_NAMES)
            or any(node.type != "tensor(int64)" or len(node.shape) != 2 for node in inputs.values())
            or len(outputs) != 1
            or outputs[0].name != "logits"
            or outputs[0].type != "tensor(float)"
            or len(outputs[0].shape) != 2
            or outputs[0].shape[1] != len(LABELS)
        ):
            raise ValueError("Недопустимый контракт ONNX FRIDA4-07")

    def encode(self, pairs: Sequence[tuple[str, str]]) -> dict[str, NDArray[np.int64]]:
        """Convert application pairs (requirement, chunk) to the export's input order."""
        encoded = self._tokenizer.encode_batch([(chunk, requirement) for requirement, chunk in pairs])
        return {
            "input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": np.asarray([item.attention_mask for item in encoded], dtype=np.int64),
            "token_type_ids": np.asarray([item.type_ids for item in encoded], dtype=np.int64),
        }

    def _pad_batch(self, batch: list[Encoding]) -> dict[str, NDArray[np.int64]]:
        width = len(batch[-1].ids)
        shape = (len(batch), width)
        input_ids = np.full(shape, self._pad_id, dtype=np.int64)
        masks = np.zeros(shape, dtype=np.int64)
        type_ids = np.zeros(shape, dtype=np.int64)
        for row, item in enumerate(batch):
            size = len(item.ids)
            input_ids[row, :size] = item.ids
            masks[row, :size] = item.attention_mask
            type_ids[row, :size] = item.type_ids
        return {"input_ids": input_ids, "attention_mask": masks, "token_type_ids": type_ids}

    def _batches(self, pairs: Sequence[tuple[str, str]]) -> Iterator[tuple[list[int], dict[str, NDArray[np.int64]]]]:
        unpadded = self._unpadded_tokenizer
        if unpadded is not None and len(pairs) > self._batch_size:
            encoded = unpadded.encode_batch([(chunk, requirement) for requirement, chunk in pairs])
            order = sorted(range(len(pairs)), key=lambda index: len(encoded[index].ids))
            for start in range(0, len(order), self._batch_size):
                indices = order[start : start + self._batch_size]
                yield indices, self._pad_batch([encoded[index] for index in indices])
            return
        for start in range(0, len(pairs), self._batch_size):
            stop = min(start + self._batch_size, len(pairs))
            yield list(range(start, stop)), self.encode(pairs[start:stop])

    def classify(self, pairs: Sequence[tuple[str, str]]) -> list[PairClassification]:
        """Emit full logits and stable softmax in the supplied pair order."""
        result: dict[int, PairClassification] = {}
        for indices, inputs in self._batches(pairs):
            try:
                (logits,) = self._session.run(["logits"], inputs)
            except Exception as exc:
                raise RuntimeError("Инференс ONNX Runtime FRIDA4-07 не завершился") from exc
            if (
                logits.dtype != np.float32
                or logits.shape != (len(indices), len(LABELS))
                or not np.isfinite(logits).all()
            ):
                raise ValueError("FRIDA4-07 вернула некорректные логиты")
            probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            result.update(
                (index, PairClassification(tuple(row.tolist()), tuple(scores.tolist())))
                for index, row, scores in zip(indices, logits, probabilities, strict=True)
            )
        return [result[index] for index in range(len(pairs))]
