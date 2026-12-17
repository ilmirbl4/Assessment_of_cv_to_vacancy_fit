"""Metrics common to pair, RED and final full-resume evaluations."""

import json
import time

import numpy as np
from app.ml.frida_cross_encoder import FridaPairScorer
from coverage_b import LABELS, Runtime, eligible, pair
from data_b import OUT, dump, rows, split
from embed import load
from gate import digest
from sklearn.metrics import confusion_matrix


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=int)
    cm = confusion_matrix(y, p, labels=[0, 1, 2, 3])
    supp = cm.sum(axis=1)
    diag = cm.diagonal()
    f = 2 * diag / np.maximum(supp + cm.sum(axis=0), 1)
    rec = diag / np.maximum(supp, 1)
    pos = (y < 2) & (p < 2)
    result = {
        "n": len(y),
        "cm": cm.tolist(),
        "support": supp.tolist(),
        "macro_f1": float(f[supp > 0].mean()),
        "accuracy": float((y == p).mean()),
        "precision_cp": float(pos.sum() / max(1, (p < 2).sum())),
        "recall_cp": float(pos.sum() / max(1, (y < 2).sum())),
        "positive_predictions": int((p < 2).sum()),
    }
    for i, k in enumerate(["c", "p", "n", "na"]):
        result["f1_" + k] = float(f[i]) if supp[i] else None
        result["recall_" + k] = float(rec[i]) if supp[i] else None
    return result


def gate_mask(a):
    spec = json.loads((OUT / "gate_lock.json").read_text())
    scores = json.loads((OUT / "gate_scores.json").read_text())
    return np.array([scores[digest(r["requirement_text"])] >= spec["threshold"] for r in a])


def batch(rt, vectors, pairs, model):
    start = time.perf_counter()
    x = rt.f.base(pairs, vectors)
    mid = time.perf_counter()
    prob = rt.proba(x, model) if pairs else np.empty((0, 3))
    end = time.perf_counter()
    return prob, {
        "scorer_pairs": len(pairs),
        "feature_s": mid - start,
        "predict_s": end - mid,
        "total_s": end - start,
    }


def frida():
    return FridaPairScorer(
        "models/rubert-mini-frida-stage2-onnx", "models/manifest.json", 2, threads=6, sort_by_length=True
    )


def native(ce, pairs):
    start = time.perf_counter()
    pred = ce.classify([(q, d) for q, d, t in pairs])
    duration = time.perf_counter() - start
    return np.array([p.probabilities for p in pred]), {
        "scorer_pairs": len(pairs),
        "predict_s": duration,
        "total_s": duration,
    }


def predict_pairs(scope, a, rt, vectors):
    mask = gate_mask(a)
    ys = [LABELS.index(r["label"]) for r in a]
    pairs = [pair(r) for i, r in enumerate(a) if not mask[i]]
    result = []
    for name in ["LR3", "CatBoost3"]:
        probs, times = batch(rt, vectors, pairs, name)
        pred = np.full(len(a), 3)
        pred[~mask] = probs.argmax(axis=1)
        result.append(dict(scope=scope, model=name, gate_na=int(mask.sum()), **metrics(ys, pred), **times))
        dump("pred_" + name + "_" + scope + ".json", pred.tolist())
    return result


def development():
    rt = Runtime()
    vectors = load()
    sp = split()
    a = rows("train")
    results = []
    for part, size in [("dev", 832), ("calibration", 842)]:
        data = [r for r in a if sp[r["sample_id"]] == part + "_group" and eligible(r)]
        assert len(data) == size
        results.extend(predict_pairs(part, data, rt, vectors))
    dump("development.json", results)
    # Choose only on Dev, never on final 1100, 38 or 300.
    dev = [r for r in results if r["scope"] == "dev"]
    highest = max(r["precision_cp"] for r in dev)
    close = [r for r in dev if r["precision_cp"] >= highest - 0.02]
    best = max(r["macro_f1"] for r in close)
    chosen = next(r for r in close if r["macro_f1"] >= best - 0.01)
    dump(
        "model_lock.json",
        {
            "model": chosen["model"],
            "rule": "Dev precision CP within 0.02 of best, then macro F1 within 0.01, LR first",
        },
    )
    print("chosen", chosen["model"])
    for r in results:
        print(r["scope"], r["model"], r["macro_f1"], r["precision_cp"])


def final_pairs(ce):
    rt = Runtime()
    vectors = load()
    result = []
    for name, scope in [("validation", "pair1100"), ("validation_rare_synthetic", "rare38")]:
        a = rows(name)
        pred, t = native(ce, list(map(pair, a)))
        p = pred.argmax(1)
        result.append(
            dict(scope=scope, model="FRIDA4-07", **metrics([LABELS.index(r["label"]) for r in a], p), **t)
        )
        dump("pred_FRIDA4-07_" + scope + ".json", p.tolist())
        result.extend(predict_pairs(scope, a, rt, vectors))
        dump("pairs.json", result)
    for r in result:
        print(r["scope"], r["model"], r["macro_f1"], r["precision_cp"])


if __name__ == "__main__":
    development()
