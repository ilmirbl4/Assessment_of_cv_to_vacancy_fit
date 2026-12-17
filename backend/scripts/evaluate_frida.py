"""Evaluate FRIDA4-07 offline with optional full-resume Chunk Retrieval replay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score

from app.documents.extract import normalize_text
from app.ml.frida_cross_encoder import LABELS, FridaPairScorer
from app.ml.matcher import aggregate_frida
from app.ml.retrieval import ChunkRanker
from app.ml.user2 import User2Encoder, User2ResumeSegmenter
from app.repositories.postgres._mapping import vector_to_text


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path: Path, expected: int) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != expected or any(row["coverage_label"] not in LABELS for row in rows):
        raise ValueError(f"{path.name}: expected {expected} labeled rows")
    return rows


def metrics(gold: list[str], prediction: list[str]) -> dict[str, Any]:
    eligible = sum(label != "NOT_ASSESSABLE" for label in gold)
    false_exclusions = sum(
        a != "NOT_ASSESSABLE" and b == "NOT_ASSESSABLE" for a, b in zip(gold, prediction, strict=True)
    )
    positives = {"COVERED", "PARTIALLY_COVERED"}
    y_true = [item in positives for item in gold]
    y_pred = [item in positives for item in prediction]
    report = classification_report(gold, prediction, labels=list(LABELS), output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(gold, prediction)),
        "macro_f1": report["macro avg"]["f1-score"],
        "balanced_accuracy": report["macro avg"]["recall"],
        "per_class": {label: report[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(gold, prediction, labels=list(LABELS)).tolist(),
        "coverage_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "coverage_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "false_exclusions": false_exclusions,
        "false_exclusion_denominator": eligible,
    }


def coverage_replay(
    rows: list[dict[str, Any]], scorer: FridaPairScorer, encoder: User2Encoder
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    segmenter = User2ResumeSegmenter(encoder)
    resumes: dict[str, tuple[Any, Any, Any]] = {}
    queries = list(dict.fromkeys(row["requirement_text"] for row in rows))
    # Reproduce the text serialization and halfvec rounding of requirement vectors.
    encoded = encoder.encode_requirements(queries)
    vectors = {
        query: np.asarray(json.loads(vector_to_text(vector)), dtype=np.float16).astype(np.float32)
        for query, vector in zip(queries, encoded, strict=True)
    }
    output: list[dict[str, Any]] = []
    evidence = {"eligible": 0, "any": 0, "all": 0, "excluded_after_normalization": 0}
    for row in rows:
        key, raw, requirement = row["resume_id"], row["chunk_text"], row["requirement_text"]
        if key not in resumes:
            chunks = segmenter.split(normalize_text(raw))
            texts = [chunk.text for chunk in chunks]
            resumes[key] = (raw, chunks, ChunkRanker(texts, encoder.encode(texts, "document")))
        original, chunks, ranker = resumes[key]
        if original != raw:
            raise ValueError(f"Different resume text for resume_id={key}")
        ranked = ranker.rank(requirement, vectors[requirement])
        predictions = scorer.classify([(requirement, chunks[ord_].text) for ord_, _ in ranked])
        status, selected, confidence, mixed = aggregate_frida(
            [(ord_, pred) for (ord_, _), pred in zip(ranked, predictions, strict=True)]
        )
        offsets = [[chunks[ord_].span_start, chunks[ord_].span_end] for ord_, _ in ranked]
        spans = row.get("evidence_spans", [])
        if spans and raw != normalize_text(raw):
            evidence["excluded_after_normalization"] += 1
        elif spans:
            # Evidence here is meaningful only for explicit character intervals.
            endpoints = [(span["span_start"], span["span_end"]) for span in spans]
            if any(not (0 <= start < end <= len(raw)) for start, end in endpoints):
                raise ValueError(f"Invalid evidence coordinates for resume_id={key}")
            covered = [any(a <= start and b >= end for a, b in offsets) for start, end in endpoints]
            evidence["eligible"] += 1
            evidence["any"] += int(any(covered))
            evidence["all"] += int(all(covered))
        output.append(
            {
                "resume_id": key,
                "requirement_id": row["requirement_id"],
                "gold": row["coverage_label"],
                "predicted": status.value.upper(),
                "top3": [
                    {
                        "ord": ord_,
                        "span_start": offsets[i][0],
                        "span_end": offsets[i][1],
                        "rrf": score,
                        "label": predictions[i].label,
                        "probabilities": predictions[i].probabilities,
                    }
                    for i, (ord_, score) in enumerate(ranked)
                ],
                "confidence": confidence,
                "quote_ord": selected if status.value in {"covered", "partially_covered"} else None,
                "mixed_assessability": mixed,
            }
        )
    return output, evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Local verified root with FREEZE_MANIFEST and validation JSONL")
    parser.add_argument("--models", type=Path, default=Path("../models"))
    parser.add_argument("--output", type=Path, required=True, help="Separate local directory for measurements")
    args = parser.parse_args()
    root = args.dataset
    if not (root / "FREEZE_MANIFEST.json").is_file():
        parser.error("Dataset FREEZE_MANIFEST.json is missing")
    if args.output.resolve().is_relative_to(root.resolve()):
        parser.error("Measurements must be outside the frozen dataset")
    paths = {
        name: root / name
        for name in ("validation.jsonl", "validation_rare_synthetic.jsonl", "validation_resume_coverage.jsonl")
    }
    validation, rare, full = (
        read_rows(path, count) for (path, count) in zip(paths.values(), [1100, 38, 300], strict=True)
    )
    manifest = str(args.models / "manifest.json")
    scorer = FridaPairScorer(str(args.models / "rubert-mini-frida-stage2-onnx"), manifest, 8)
    encoder = User2Encoder(str(args.models / "user2-base"), manifest, 2, 4)
    report: dict[str, Any] = {
        "scorer": scorer.version,
        "encoder": encoder.version,
        "label_order": LABELS,
        "inputs_sha256": {name: digest(path) for name, path in paths.items()},
        "freeze_manifest_sha256": digest(root / "FREEZE_MANIFEST.json"),
    }
    for name, rows in (("validation", validation), ("rare", rare)):
        result = scorer.classify([(r["requirement_text"], r["chunk_text"]) for r in rows])
        report[name] = metrics([r["coverage_label"] for r in rows], [r.label for r in result])
    predicted, evidence = coverage_replay(full, scorer, encoder)
    report["full"] = {
        **metrics([r["gold"] for r in predicted], [r["predicted"] for r in predicted]),
        "evidence": evidence,
        "mixed_assessability": sum(r["mixed_assessability"] for r in predicted),
        "pairs": len(predicted),
        "unique_resumes": len({r["resume_id"] for r in predicted}),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "full_resume_top3.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in predicted) + "\n", encoding="utf-8"
    )
    (args.output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
