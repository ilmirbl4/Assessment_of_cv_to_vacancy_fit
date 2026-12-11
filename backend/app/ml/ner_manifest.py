"""Integrity checks and semantic identity for the private N13 export."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.domain.ner_input import CLASSES, HASH_VERSION, OFFSET_SCHEMA
from app.ml.artifacts import fingerprint

RUN_ID = "gliner_ft_w32_seed3407_auto_v1_top12_noemb"
MANIFEST = "n13_manifest.json"
RUNTIME = {
    "gliner": "0.2.27",
    "transformers": "4.51.3",
    "tokenizers": "0.21.4",
    "torch": "2.8.0",
    "onnxruntime": "1.32.0",
    "sentencepiece": "0.2.3",
}
WINDOWS = {"width": 32, "word_limit": 256, "subword_limit": 384, "overlap": 64}
REQUIRED_FILES = {
    "model.onnx",
    "gliner_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "spm.model",
    "special_tokens_map.json",
    "added_tokens.json",
}


def read_json(path: Path) -> dict[str, Any]:
    """Read an object from a UTF-8 manifest."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: ожидался JSON-объект")
    return value


def file_digest(path: Path) -> str:
    """Hash a model file without loading it into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files(root: Path, expected: dict[str, str], *, manifest: str) -> None:
    """Reject missing, additional and symlinked resources before loading ORT."""
    entries = list(root.rglob("*"))
    if any(entry.is_symlink() for entry in entries) or (root / manifest).is_symlink():
        raise ValueError("Экспорт N13 содержит символическую ссылку")
    actual = {file.relative_to(root).as_posix() for file in entries if file.is_file()} - {manifest}
    if not actual >= REQUIRED_FILES or actual != expected.keys():
        raise ValueError("Состав файлов экспорта N13 отличается от manifest")
    for name in sorted(actual):
        if file_digest(root / name) != expected[name]:
            raise ValueError(f"Контрольная сумма файла N13 не совпадает: {name}")


def load_manifest(root: Path) -> tuple[str, dict[str, Any]]:
    """Validate N13 configuration, package and independent raw-cache identity."""
    data = read_json(root / MANIFEST)
    config = data["config"]
    labels = config["labels"]
    if (
        data["schema"] != "cvfit-n13-onnx-v1"
        or config["run_id"] != RUN_ID
        or config["model"] != "urchade/gliner_multi-v2.1"
        or config["seed"] != 3407
        or config["checkpoint"] != "best"
        or config["gliner"] != RUNTIME["gliner"]
        or config["language"] != "ru"
        or config["threshold"] != 0.4
        or [k for k, _ in labels] != list(CLASSES)
        or len({v for _, v in labels}) != len(CLASSES)
        or not all(isinstance(v, str) and v for _, v in labels)
        or any(config.get(name) != value for name, value in WINDOWS.items())
        or data["export"]["precision"] != "fp32"
        or data["export"]["opset"] != 19
        or data["runtime"] != RUNTIME
    ):
        raise ValueError("Манифест не соответствует контракту GLiNER N13")
    verify_files(root, data["files"], manifest=MANIFEST)
    semantic = {
        "config": config,
        "files": data["files"],
        "runtime": data["runtime"],
        "export": data["export"],
        "hash": HASH_VERSION,
        "offsets": OFFSET_SCHEMA,
        "preprocess": "n13-make-text-gl-windows-v1",
        "decoder": "n13-flat-argmax-v1",
        "result": "typed-spans-v1",
    }
    return fingerprint(semantic), semantic
