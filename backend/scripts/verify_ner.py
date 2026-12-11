"""Require per-vacancy N13 parity and measure the production adapter on validation."""

import argparse
import json
import math
import platform
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.domain.ner_input import CLASSES, NerInput
from app.ml.n13 import N13RequirementExtractor
from app.ml.ner_manifest import MANIFEST, file_digest, read_json
from app.ml.ner_result import RawSpan, decode_spans, group_counts, logical_requirements


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def key(span):
    return span.field, span.item_index, span.start_char, span.end_char, span.label, span.text


def display_diff(vacancy, expected, actual):
    for action, diff in (("missing", expected - actual), ("unexpected", actual - expected)):
        for field, index, left, right, label, _ in diff:
            print(vacancy, action, field, index, left, right, label, file=sys.stderr)


def metrics(gold, pred, predicate):
    tp = fp = fn = 0
    for target, predicted in zip(gold, pred, strict=True):
        want = Counter(key(s)[:-1] for s in target if predicate(s))
        got = Counter(key(s)[:-1] for s in predicted if predicate(s))
        tp += sum((want & got).values())
        fp += sum((got - want).values())
        fn += sum((want - got).values())
    return {"f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0, "support": tp + fn, "tp": tp, "fp": fp, "fn": fn}


def verify(args):
    model_path = args.model.resolve()
    data_sha = file_digest(args.validation)
    manifest = read_json(model_path / MANIFEST)
    data = rows(args.validation)
    reference = {row["vacancy_id"]: row["entities"] for row in rows(args.reference)}
    if data_sha != manifest["validation_sha256"] or len(data) != 158 or len(reference) != len(data):
        raise ValueError("Ожидался полный оригинальный validation N13 и соответствующие FP32 прогнозы")
    if len({row["vacancy_id"] for row in data}) != 158 or set(reference) != {row["vacancy_id"] for row in data}:
        raise ValueError("ID сохранённых прогнозов отличаются от validation")
    inputs = [NerInput.from_fields(row["requirements_raw"], row["skills_raw"]) for row in data]
    gold = [
        [
            RawSpan(
                **{k: span[k] for k in ("field", "item_index", "start_char", "end_char", "label", "text")}, score=1.0
            )
            for span in row["annotation"]["entities"]
        ]
        for row in data
    ]
    start = perf_counter()
    model = N13RequirementExtractor(str(model_path), args.ner_python, args.threads)
    load_time = perf_counter() - start
    try:
        predicted = []
        mismatches = max_score_delta = windows = 0
        inference_seconds = 0.0
        grouped = Counter()
        for row, inp in zip(data, inputs, strict=True):
            ident = row["vacancy_id"]
            expected = decode_spans(reference[ident], inp)
            actual = model.predict_raw(inp)
            predicted.append(actual)
            windows += model.windows
            inference_seconds += model.inference_seconds
            want, got = Counter(map(key, expected)), Counter(map(key, actual))
            different = want != got
            if different:
                display_diff(ident, want, got)
            left, right = ({k: [] for k in want}, {k: [] for k in got})
            for span in expected:
                left[key(span)].append(span.score)
            for span in actual:
                right[key(span)].append(span.score)
            for position in left.keys() & right.keys():
                for expected_score, actual_score in zip(sorted(left[position]), sorted(right[position]), strict=False):
                    delta = abs(expected_score - actual_score)
                    max_score_delta = max(max_score_delta, delta)
                    if delta > args.score_tolerance:
                        field, index, a, b, label, _ = position
                        print(ident, "score", field, index, a, b, label, delta, file=sys.stderr)
                        different = True
            mismatches += different
            groups = logical_requirements(inp, actual)
            reverse = []
            for group in groups:
                for occurrence in (group, *group.occurrences):
                    reverse.append(
                        (
                            "requirements_raw" if occurrence.source_field == "requirements" else "skills_raw",
                            occurrence.source_item_index,
                            occurrence.span_start,
                            occurrence.span_end,
                            "CERTIFICATION" if occurrence.type.value == "CERTIFICATE" else occurrence.type.value,
                            occurrence.text,
                        )
                    )
            if Counter(reverse) != got:
                raise RuntimeError(f"Domain mapping/provenance отличается для {ident}")
            grouped.update(group_counts(groups))
        by_class = {c: metrics(gold, predicted, lambda s, c=c: s.label == c) for c in CLASSES}
        f1 = {
            "requirements_f1": metrics(gold, predicted, lambda s: s.field == "requirements_raw")["f1"],
            "micro_f1": metrics(gold, predicted, lambda _: True)["f1"],
            "macro_f1": mean(result["f1"] for result in by_class.values() if result["support"]),
        }
        passed = mismatches == 0 and all(
            math.isclose(value, target, rel_tol=0, abs_tol=0.000015)
            for value, target in zip(f1.values(), (0.87107, 0.92299, 0.88872), strict=True)
        )
        report = {
            "passed": passed,
            "version": model.version,
            "validation_sha256": data_sha,
            "reference_sha256": file_digest(args.reference),
            "documents": len(data),
            "mismatches": mismatches,
            "max_score_delta": max_score_delta,
            "score_tolerance": args.score_tolerance,
            **f1,
            "by_class": by_class,
            "grouping": dict(grouped),
            "forward_windows": windows,
            "validation_inference_seconds": inference_seconds,
            "load_seconds": load_time,
            "worker_runtime": manifest["runtime"],
            "platform": platform.platform(),
        }
        if args.benchmark:
            indices = np.random.default_rng(42).choice(len(inputs), size=50, replace=False)
            sample = [inputs[i] for i in indices]
            for inp in sample[:5]:
                model.predict_raw(inp)
            elapsed = []
            for _ in range(3):
                for inp in sample:
                    model.predict_raw(inp)
                    elapsed.append(model.inference_seconds)
            report["benchmark"] = {
                "documents": len(elapsed),
                "threads": args.threads,
                "batch": 1,
                "warmup": 5,
                "throughput_per_s": len(elapsed) / sum(elapsed),
                "p50_ms": float(np.median(elapsed)) * 1000,
                "p95_ms": float(np.quantile(elapsed, 0.95)) * 1000,
                "elapsed_seconds": sum(elapsed),
            }
        report["worker_peak_rss_mib"] = model.peak_rss_mib
    finally:
        model.close()
    if args.predictions:
        with args.predictions.open("x", encoding="utf-8") as stream:
            for row, spans in zip(data, predicted, strict=True):
                stream.write(
                    json.dumps(
                        {"vacancy_id": row["vacancy_id"], "entities": [asdict(s) for s in spans]}, ensure_ascii=False
                    )
                    + "\n"
                )
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ner-python", default=sys.executable)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--score-tolerance", type=float, default=1e-4)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--predictions", type=Path)
    sys.exit(verify(parser.parse_args()))
