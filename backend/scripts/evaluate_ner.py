"""Score development data or run the frozen production N13 on the independent splits."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from verify_ner import key, rows

from app.domain.models import Modality
from app.domain.ner_input import CLASSES, NerInput
from app.ml.n13 import N13RequirementExtractor
from app.ml.ner_manifest import MANIFEST, file_digest, load_manifest, read_json
from app.ml.ner_result import RawSpan, decode_spans, group_counts, logical_requirements, modality_reason

ROOT = Path(__file__).resolve().parents[2]
SCORER_VERSION = "n13-strict-evaluation-v1"
SPLITS = {"main": 30, "targeted": 4, "all": 34}
MODES = tuple(Modality)
SELECTION_FIELDS = (
    "stratum",
    "role",
    "probability",
    "weight",
    "eligible_population",
    "sample_target",
    "seed",
    "selection_reason",
    "duplicate_group_id",
    "source_pool",
    "historical_role",
    "scenario_id",
)


def inputs(record):
    return NerInput.from_fields(record["requirements_raw"], record["skills_raw"])


def records(path):
    data = rows(path)
    indexed = {str(record["vacancy_id"]): record for record in data}
    if len(indexed) != len(data):
        raise ValueError(f"{path.name}: повторяющиеся vacancy_id")
    return indexed


def quality(tp, fp, fn):
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "predictions": tp + fp,
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / (tp + fn) if tp + fn else 0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0,
    }


def compare(want, got):
    return quality(sum((want & got).values()), sum((got - want).values()), sum((want - got).values()))


def macro(results):
    supported = [result for result in results if result["support"]]
    return {metric: mean(r[metric] for r in supported) if supported else 0 for metric in ("precision", "recall", "f1")}


def occurrence_key(req):
    return (
        "requirements_raw" if req.source_field == "requirements" else "skills_raw",
        req.source_item_index,
        req.span_start,
        req.span_end,
        "CERTIFICATION" if req.type.value == "CERTIFICATE" else req.type.value,
        req.text,
    )


def annotate(inp, spans):
    groups = logical_requirements(inp, spans)
    occurrences = {occurrence_key(req): req for group in groups for req in (group, *group.occurrences)}
    if Counter(occurrences.keys()) != Counter(map(key, spans)):
        raise ValueError("Domain mapping/provenance отличается от raw NER")
    return groups, occurrences


def diagnostic(split, ident, span_key, inp, gold, predicted, rule=None):
    from app.ml.ner_result import _context

    field, index, left, right, label, text = span_key
    source = inp.source(field, index)
    return {
        "split": split,
        "vacancy_id": ident,
        "field": field,
        "item_index": index,
        "start": left,
        "end": right,
        "label": label,
        "text": text,
        "clause": _context(source, left, right)[0],
        "context": source[max(0, left - 100) : right + 100],
        "gold_modality": gold,
        "predicted_modality": predicted,
        "rule_id": rule,
        "category": "",
        "proposed_fix": "",
        "verdict": "",
    }


def assess(split, data, predicted, output):
    gold_counts, pred_counts = Counter(), Counter()
    gold_modes, pred_modes = Counter(), Counter()
    matrix = {g: dict.fromkeys(MODES, 0) for g in MODES}
    grouping = Counter()
    reviewed_required = excluded_required = 0
    diagnostics = defaultdict(list)
    with (output / f"predictions_{split}.jsonl").open("x", encoding="utf-8") as predictions:
        for ident, record in data.items():
            inp, spans = inputs(record), predicted[ident]
            raw_by_key = {key(span): span for span in spans}
            groups, occurrences = annotate(inp, spans)
            grouping.update(group_counts(groups))
            gold = defaultdict(Counter)
            for entity in record["annotation"]["entities"]:
                fields = {k: entity[k] for k in ("field", "item_index", "start_char", "end_char", "text", "label")}
                span = RawSpan(**fields, score=1.0)
                span.validate(inp)
                gold[key(span)][Modality(entity["modality"])] += 1
            predictions.write(
                json.dumps(
                    {
                        "vacancy_id": ident,
                        "selection": {f: record[f] for f in SELECTION_FIELDS if f in record},
                        "entities": [
                            asdict(span)
                            | {
                                "modality": occurrences[key(span)].modality,
                                "review": asdict(review) if (review := occurrences[key(span)].review) else None,
                            }
                            for span in spans
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            for span_key in gold.keys() | occurrences.keys():
                typed = (ident, *span_key)
                targets = gold[span_key]
                gold_counts[typed] = sum(targets.values())
                gold_modes.update({(*typed, mode): count for mode, count in targets.items()})
                req = occurrences.get(span_key)
                if req:
                    assert req.modality is not None
                    pred_counts[typed] += 1
                    pred_modes[(*typed, req.modality)] += 1
                    if targets:
                        matched = req.modality if targets[req.modality] else min(targets)
                        targets[matched] -= 1
                        matrix[matched][req.modality] += 1
                        if matched == Modality.REQUIRED:
                            excluded_required += int(not req.should_score)
                            reviewed_required += int(req.review is not None)
                        if matched != req.modality:
                            rule = modality_reason(inp, raw_by_key[span_key])
                            diagnostics["errors"].append(
                                diagnostic(split, ident, span_key, inp, matched, req.modality, rule)
                            )
                    else:
                        diagnostics["unmatched_predictions"].append(
                            diagnostic(split, ident, span_key, inp, None, req.modality)
                        )
                for mode in targets.elements():
                    diagnostics["missed_entities"].append(diagnostic(split, ident, span_key, inp, mode, None))
    for name in ("errors", "missed_entities", "unmatched_predictions"):
        with (output / f"modality_{name}_{split}.csv").open("x", encoding="utf-8", newline="") as stream:
            fields = (
                "split",
                "vacancy_id",
                "field",
                "item_index",
                "start",
                "end",
                "label",
                "text",
                "clause",
                "context",
                "gold_modality",
                "predicted_modality",
                "rule_id",
                "category",
                "proposed_fix",
                "verdict",
            )
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(
                sorted(
                    diagnostics[name],
                    key=lambda row: (
                        row["vacancy_id"],
                        row["field"],
                        row["item_index"] or 0,
                        row["start"],
                        row["label"],
                    ),
                )
            )

    raw = compare(gold_counts, pred_counts)
    by_class = {
        c: compare(
            Counter({k: n for k, n in gold_counts.items() if k[-2] == c}),
            Counter({k: n for k, n in pred_counts.items() if k[-2] == c}),
        )
        for c in CLASSES
    }
    by_field = {
        f: compare(
            Counter({k: n for k, n in gold_counts.items() if k[1] == f}),
            Counter({k: n for k, n in pred_counts.items() if k[1] == f}),
        )
        for f in ("requirements_raw", "skills_raw")
    }
    by_mode = {
        m: quality(
            matrix[m][m],
            sum(matrix[g][m] for g in MODES if g != m),
            sum(matrix[m][p] for p in MODES if p != m),
        )
        for m in MODES
    }
    correct = sum(matrix[m][m] for m in MODES)
    wrong = raw["tp"] - correct
    return {
        "documents": len(data),
        "typed": raw,
        "by_class": by_class,
        "by_field": by_field,
        "macro": macro(by_class.values()),
        "grouping": dict(grouping),
        "provenance_preserved": True,
        "modality": {
            "confusion": matrix,
            "matched_by_class": by_mode,
            "matched_micro": quality(correct, wrong, wrong),
            "matched_macro": macro(by_mode.values()),
            "matched_accuracy": correct / raw["tp"] if raw["tp"] else None,
            "gold_support": {m: sum(n for k, n in gold_modes.items() if k[-1] == m) for m in MODES},
            "prediction_support": {m: sum(n for k, n in pred_modes.items() if k[-1] == m) for m in MODES},
            "end_to_end": compare(gold_modes, pred_modes),
            "end_to_end_by_class": {
                m: compare(
                    Counter({k: n for k, n in gold_modes.items() if k[-1] == m}),
                    Counter({k: n for k, n in pred_modes.items() if k[-1] == m}),
                )
                for m in MODES
            },
            "false_required": {g: matrix[g][Modality.REQUIRED] for g in MODES if g != Modality.REQUIRED},
            "required_excluded_from_score": excluded_required,
            "required_under_manual_review": reviewed_required,
            "required_to_excluded_modality": sum(
                matrix[Modality.REQUIRED][m] for m in (Modality.NOT_REQUIRED, Modality.UNSPECIFIED)
            ),
            "missed_by_ner": raw["fn"],
        },
        "macro_policy": "Unweighted mean over classes with gold support. Undefined per-class ratios are 0.",
    }


def source_hashes():
    backend = ROOT / "backend"
    paths = [
        *backend.glob("app/**/*.py"),
        *backend.glob("app/**/*.json"),
        *backend.glob("app/db/migrations/*.sql"),
        *backend.glob("scripts/*.py"),
        *backend.glob("tests/test_n13.py"),
        *backend.glob("tests/test_real_models.py"),
        *backend.glob("tests/test_ner_evaluation.py"),
        *backend.glob("tests/test_browser.py"),
        *(ROOT / "frontend/src").glob("**/*.ts*"),
        ROOT / "frontend/package-lock.json",
        ROOT / "frontend/package.json",
        *ROOT.glob("frontend/vite.config.*"),
        *backend.glob("requirements*.txt"),
        backend / "Dockerfile",
        backend / "pyproject.toml",
        ROOT / "docker-compose.yml",
    ]
    return {p.relative_to(ROOT).as_posix(): file_digest(p) for p in sorted(paths)}


def runtime_info(python):
    code = (
        "import importlib.metadata as m, json, platform, onnxruntime; "
        "print(json.dumps({'python':platform.python_version(), "
        "'provider':onnxruntime.get_available_providers(),"
        "'libraries':{k:m.version(k) for k in "
        "('gliner','transformers','tokenizers','torch','onnxruntime','sentencepiece')}}))"
    )
    return json.loads(subprocess.check_output([os.path.abspath(python) if os.sep in python else python, "-c", code]))


def verify_freeze(args):
    freeze = read_json(args.freeze)
    if freeze["status"] != "FROZEN_CANDIDATE" or freeze["final_test_status"] != "not_run":
        raise ValueError("Отсутствует принятый freeze кандидата")
    if freeze["evaluation"]["scorer_version"] != SCORER_VERSION or freeze["source"]["files"] != source_hashes():
        raise ValueError("Исходники или оценщик отличаются от freeze")
    version, semantic = load_manifest(args.model.resolve())
    if freeze["raw"]["identity"] != version or freeze["raw"]["semantic"] != semantic:
        raise ValueError("Модель отличается от freeze")
    if freeze["raw"]["files"] != (semantic["files"] | {MANIFEST: file_digest(args.model / MANIFEST)}):
        raise ValueError("Runtime-файлы отличаются от freeze")
    runtime = runtime_info(args.ner_python)
    if runtime != freeze["deployment"]["observed_worker"]:
        raise ValueError("Окружение worker отличается от freeze")
    if args.threads != freeze["deployment"]["evaluation_threads"]:
        raise ValueError("Число потоков отличается от профиля оценки freeze")
    return freeze


def leak_features(data):
    return {
        "ids": set(data),
        "inputs": {inputs(row).digest for row in data.values()},
        "groups": {
            str(group) for row in data.values() if (group := row.get("duplicate_group_id")) is not None and group != ""
        },
    }


def overlaps(a, b):
    left, right = leak_features(a), leak_features(b)
    return {column: len(values & right[column]) for column, values in left.items()}


def load_final(args):
    paths = {split: args.final_dir / f"final_test_{split}.jsonl" for split in SPLITS}
    datasets = {split: records(path) for split, path in paths.items()}
    for split, expected in SPLITS.items():
        if len(datasets[split]) != expected:
            raise ValueError(f"{split}: ожидалось {expected} уникальных вакансий")
    main, targeted, combined = (datasets[k] for k in SPLITS)
    if main.keys() & targeted.keys() or (main | targeted) != combined:
        raise ValueError("Разбиение main/targeted/all не соответствует протоколу")
    return paths, datasets


def predict(args, data):
    model = N13RequirementExtractor(str(args.model), args.ner_python, args.threads)
    try:
        return {ident: model.predict_raw(inputs(record)) for ident, record in data.items()}
    finally:
        model.close()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def output_directory(path):
    # Some project mounts cannot enforce Unix modes.
    path.mkdir(mode=0o700)
    if path.stat().st_mode & 0o077:
        raise ValueError("Выберите каталог на файловой системе с поддержкой приватных прав (0700)")


def development(args):
    output_directory(args.output)
    data = records(args.dataset)
    if args.predictions:
        stored = records(args.predictions)
        if data.keys() != stored.keys():
            raise ValueError("ID сохранённых прогнозов отличаются от набора")
        predicted = {ident: decode_spans(stored[ident]["entities"], inputs(record)) for ident, record in data.items()}
    else:
        predicted = predict(args, data)
    result = assess(args.split, data, predicted, args.output)
    write_json(args.output / "metrics.json", result | {"dataset_sha256": file_digest(args.dataset)})


def final_eval(args):
    freeze = verify_freeze(args)  # No test files are accessed before validation of the freeze.
    paths, datasets = load_final(args)
    dataset_hashes = {k: file_digest(path) for k, path in paths.items()}
    comparisons = {"main_targeted": overlaps(datasets["main"], datasets["targeted"])}
    comparison_sources = {}
    for split, path in (("validation", args.validation), ("audit_dev", args.audit_dev), ("train", args.train)):
        if path is None or not path.is_file():
            comparisons[split] = "unavailable"
            continue
        digest = file_digest(path)
        if split != "train" and digest != freeze["development"][split]["sha256"]:
            raise ValueError(f"{split}: SHA-256 отличается от freeze")
        comparison_sources[split] = {"name": path.name, "sha256": digest}
        previous = records(path)
        comparisons[split] = {k: overlaps(dataset, previous) for k, dataset in datasets.items()}
    output_directory(args.output)
    predicted = predict(args, datasets["all"])
    if dataset_hashes != {k: file_digest(path) for k, path in paths.items()}:
        raise ValueError("Файл независимого теста изменился во время инференса")
    results = {}
    for split, dataset in datasets.items():
        results[split] = assess(split, dataset, predicted, args.output)
        write_json(args.output / f"final_metrics_{split}.json", results[split])
    with (args.output / "final_metrics_summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "metric", "tp", "fp", "fn", "support", "precision", "recall", "f1"))
        for split, result in results.items():
            for name, scores in {
                "typed": result["typed"],
                **result["by_field"],
                **result["by_class"],
                "modality_e2e": result["modality"]["end_to_end"],
                **result["modality"]["end_to_end_by_class"],
            }.items():
                writer.writerow(
                    (split, name, *(scores[m] for m in ("tp", "fp", "fn", "support", "precision", "recall", "f1")))
                )
    write_json(
        args.output / "final_eval_manifest.json",
        {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "scorer": SCORER_VERSION,
            "freeze_sha256": file_digest(args.freeze),
            "source": freeze["source"],
            "raw": freeze["raw"]["identity"],
            "downstream": freeze["downstream"],
            "splits": {
                k: {"name": p.name, "sha256": dataset_hashes[k], "documents": len(datasets[k])}
                for k, p in paths.items()
            },
            "overlaps": comparisons,
            "overlap_sources": comparison_sources,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("development", "check-freeze", "final-eval"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--model", type=Path, required=True)
        cmd.add_argument("--ner-python", default=sys.executable)
        cmd.add_argument("--threads", type=int, default=4, choices=(2, 4))
        if name != "check-freeze":
            cmd.add_argument("--output", type=Path, required=True)
        if name != "development":
            cmd.add_argument("--freeze", type=Path, required=True)
        else:
            cmd.add_argument("--dataset", type=Path, required=True)
            cmd.add_argument("--split", choices=("validation", "audit_dev"), required=True)
            cmd.add_argument("--predictions", type=Path)
        if name == "final-eval":
            cmd.add_argument("--final-dir", type=Path, required=True)
            cmd.add_argument("--validation", type=Path, required=True)
            cmd.add_argument("--audit-dev", type=Path, required=True)
            cmd.add_argument("--train", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    {"development": development, "check-freeze": verify_freeze, "final-eval": final_eval}[args.action](args)


if __name__ == "__main__":
    main()
