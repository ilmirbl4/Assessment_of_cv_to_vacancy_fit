"""Rebuild the combined CSV and SHA-256 manifest from locked outputs without scoring."""

import csv
import json
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
from data_b import ART, DS, OUT, REP, dump, sha


def read(n):
    return json.loads((OUT / (n + ".json")).read_text())


def csv_value(v):
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    return v


records = []


def add(stage, line, **kw):
    merged = {"stage": stage, **kw, **line}
    records.append({k: csv_value(v) for k, v in merged.items()})


models = read("models")
settings = read("chunk_lock")
for model, params in models["models"].items():
    add("train", dict(model=model, n=models["fit"], support=models["support"], **params), split="fit")
for row in read("gate_audit")["metrics"] + read("gate_alternative")["metrics"]:
    add("gate", row, model="gate_lr.joblib" if row["method"] != "alternate" else "gate_alt")
for row in read("candidate_eval"):
    add("candidate", row, config="R03 USER2 + BM25, RRF 9:1 k60, depth=200+200, cap=100")
for row in read("candidate_lock")["points"]:
    add("candidate_frontier", row)
for row in read("red_report"):
    add("chunk", row, split="RED train", gate_threshold=settings["gate"])
for row in read("red_budget"):
    add("token_budget", row, split="RED train", config="min(256,resume_tokens) unique tokens, diagnostic")
for row in read("development") + read("pairs") + read("full"):
    row = dict(row)
    scope = row.pop("scope", "full300")
    add(
        "coverage",
        row,
        split=scope,
        gate_threshold=settings["gate"] if row["model"] != "FRIDA4-07" else None,
        first_page_target_s=1,
        first_page_p95_s=None,
    )
headers = [
    "stage",
    "split",
    "model",
    "method",
    "mode",
    "k",
    "threshold",
    "gate_threshold",
    "n",
    "macro_f1",
    "precision_cp",
    "recall_cp",
    "f1_c",
    "f1_p",
    "f1_n",
    "f1_na",
    "scorer_pairs",
    "total_s",
    "first_page_target_s",
    "first_page_p95_s",
]
headers += sorted(set().union(*(set(x) for x in records)) - set(headers))
with open("FINAL_EXPERIMENTS.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=headers, lineterminator="\n")
    w.writeheader()
    w.writerows(records)
# Validate vector counts and disjoint role/text keys using only stage B matrices.
keys = set()
for file in sorted(OUT.glob("vec_*.npz")):
    with np.load(file, allow_pickle=False) as z:
        a = z["vectors"]
        k = z["keys"].tolist()
        assert (
            a.shape == (len(k), 768)
            and a.dtype == np.float32
            and np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)
        )
        assert not keys.intersection(k) and len(set(k)) == len(k)
        keys.update(k)
files = [
    DS,
    REP,
    Path("FINAL_EXPERIMENTS.csv"),
    Path("CE_V3_1_model_selection_2h_quality_first.ipynb"),
    Path("CE_V3_1_stage2_light_experiments.ipynb"),
]
files += [
    ART / f
    for f in [
        "gate/gate_lr.joblib",
        "gate/gate_inference_spec.json",
        "candidate/qrels_expanded.jsonl",
        "candidate/representation_experiment_evaluated.zip",
        "chunk/coverage_pilot.jsonl",
        "chunk/pilot_resumes.jsonl",
        "chunk/vacancy_requirements.jsonl",
    ]
]
files += sorted(Path("scripts/stage_b").glob("*.py"))
files += [Path("backend/app/ml") / n for n in ("retrieval.py", "user2.py", "frida_cross_encoder.py")]
files += [Path("models/manifest.json"), Path("integration_kit/config/chunk.json")]
files += [Path("models/rubert-mini-frida-stage2-onnx") / n for n in ("model.onnx", "inference_spec.json")]
files += [
    p
    for p in sorted(OUT.iterdir())
    if p.is_file() and p.suffix in (".npz", ".cbm", ".json", ".csv") and p.name != "manifest.json"
]
dump(
    "manifest.json",
    {
        "stage": "B",
        "release": False,
        "encoder_env": read("encoder_versions"),
        "offline_python": sys.version,
        "versions": {
            n: version(n)
            for n in ("joblib", "numpy", "catboost", "scikit-learn", "scipy", "onnxruntime", "tokenizers")
        },
        "candidate": read("candidate_lock")["winner"],
        "gate": read("gate_lock"),
        "chunk": settings,
        "model_lock": read("model_lock"),
        "label_order": models["labels"],
        "gate_classes": ["ASSESSABLE", "NOT_ASSESSABLE"],
        "user2_unique": len(keys),
        "rows": len(records),
        "sha256": {str(p): sha(p.read_bytes()) for p in files},
    },
)
print("records", Counter(r["stage"] for r in records), "hashes", len(files), "vectors", len(keys))
