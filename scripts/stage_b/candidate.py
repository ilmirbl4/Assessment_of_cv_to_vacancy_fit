"""Re-fuse raw R03 ranks. A score outside a saved top-200 is censored, never a zero."""

import csv
import json
import zipfile

import numpy as np
from app.ml.retrieval import (
    BM25_B,
    BM25_K1,
    CANDIDATE_DEPTH,
    CANDIDATE_LIMIT,
    DENSE_WEIGHT,
    RRF_K,
    fuse,
)
from data_b import ART, OUT, dump, local, sha
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

z = zipfile.ZipFile(ART / "candidate/representation_experiment_evaluated.zip")
meta = json.loads(z.read("evaluation/metrics_manifest.json"))
cfg = json.loads(z.read("experiment_config.json"))
assert sha(z.read("top200_runs.jsonl")) == meta["experiment_02_top200_sha256"]
assert sha((ART / "candidate/qrels_expanded.jsonl").read_bytes()) == meta["qrels_sha256"]
assert (
    cfg["dense"]["revision"] == "94bbff0cc696f26dc93b275fc874657727df0c29" and cfg["dense"]["l2_normalized"]
)
assert "exact cosine" in cfg["dense"]["search"]
assert (CANDIDATE_DEPTH, CANDIDATE_LIMIT, RRF_K, DENSE_WEIGHT) == (200, 100, 60, 9)
assert (cfg["bm25"]["k1"], cfg["bm25"]["b"]) == (BM25_K1, BM25_B)
qr = local("candidate/qrels_expanded")
gold = {(r["query_id"], r["doc_id"]): r["relevance"] for r in qr}
assert len(gold) == len(qr) and set(gold.values()) == {0, 1, 2}
qs = sorted({q for q, d in gold}, key=lambda q: sha(("42:" + q).encode()))
assert len(qs) == 15
groups = {"fit": qs[:5], "cal": qs[5:10], "hold": qs[10:]}
runs = {}
for line in z.open("top200_runs.jsonl"):
    r = json.loads(line)
    if r["method"] not in ["R03_dense", "R03_sparse"]:
        continue
    scores = {h["doc_id"]: h["score"] for h in r["hits"]}
    assert len(scores) == 200 and list(scores.values()) == sorted(scores.values(), reverse=True)
    runs[r["query_id"], r["method"][4:]] = scores
data = {}
for q in qs:
    d, s = runs[q, "dense"], runs[q, "sparse"]
    assert min(d.values()) >= -1 and max(d.values()) <= 1
    data[q] = [
        {
            "query_id": q,
            "doc_id": i,
            "cosine": d.get(i),
            "bm25": s.get(i),
            "lexical": (int(s[i] > 0) if i in s else None),
            "bm25_cut": min(s.values()),
            "rrf": v,
            "gold": gold.get((q, i)),
        }
        for i, v in fuse(list(d), list(s), 400)
    ]


def evaluate(part, method, t, rel, negative=False):
    nq = len(groups[part])
    tot = tp = known = empty = pool = 0
    mr = []
    for q in groups[part]:
        out = [
            x
            for x in data[q]
            if (not negative or x["gold"] == 0)
            and (method == "none" or (x.get(method) is not None and x[method] >= t))
        ][:100]
        tot += len(out)
        empty += not out
        labels = [x["gold"] for x in out if x["gold"] is not None]
        hits = sum(g >= rel for g in labels)
        known += len(labels)
        tp += hits
        n = pos[q, rel] if not negative else 0
        pool += n
        if n:
            mr.append(hits / n)
    return {
        "method": method,
        "split": part,
        "criterion": rel,
        "threshold": t,
        "negative_only": negative,
        "queries": nq,
        "returned": tot,
        "judged": known,
        "unknown": tot - known,
        "unknown_rate": (tot - known) / tot if tot else None,
        "positive_pool": pool,
        "tp": tp,
        "precision": tp / known if known else None,
        "recall_pool": tp / pool if pool else None,
        "macro_recall": float(np.mean(mr)) if mr else None,
        "empty": empty,
        "empty_rate": empty / nq,
    }


pos = {(q, k): sum(a == q and v >= k for (a, i), v in gold.items()) for q in qs for k in (1, 2)}
curves = []
selected = {}
examples = []


def sweep(method):
    thresholds = sorted({x[method] for q in groups["cal"] for x in data[q] if x.get(method) is not None})
    for k in [1, 2]:
        pts = [evaluate("cal", method, t, k) for t in thresholds]
        curves.extend(pts)
        for floor in (0.7, 0.8, 0.9):
            good = [p for p in pts if (p["precision"] or 0) >= floor]
            if not good:
                continue
            best = max(good, key=lambda p: (p["recall_pool"], p["precision"], p["threshold"]))
            examples.append(dict(target=floor, **best))
            if floor == 0.9:
                selected[method, k] = best


sweep("cosine")
lr = None
if selected.get(("cosine", 1), {}).get("recall_pool", 0) < 0.5:
    # Excess over the last sparse score is exactly zero outside its top 200.
    def features(x):
        return [x["cosine"], max(0, (x["bm25"] or 0) - x["bm25_cut"])]

    train = [x for q in groups["fit"] for x in data[q] if x["gold"] is not None and x["cosine"] is not None]
    scale = StandardScaler().fit([features(x) for x in train])
    clf = LogisticRegression(C=1, random_state=42, max_iter=1000).fit(
        scale.transform([features(x) for x in train]), [x["gold"] >= 1 for x in train]
    )
    lr = {
        "n": len(train),
        "scale": scale.scale_.tolist(),
        "mean": scale.mean_.tolist(),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
    }
    for q in qs:
        items = [x for x in data[q] if x["cosine"] is not None]
        for x, p in zip(items, clf.predict_proba(scale.transform([features(x) for x in items]))[:, 1]):
            x["lr"] = float(p)
    sweep("lr")
opts = [p for (m, k), p in selected.items() if k == 1]
winner = (
    max(opts, key=lambda p: (p["recall_pool"], p["precision"], p["method"] == "cosine")) if opts else None
)
dump(
    "candidate_lock.json",
    {"groups": groups, "meta": meta, "config": cfg, "lr": lr, "winner": winner, "points": examples},
)
report = []
for part in ["cal", "hold"]:
    for k in [1, 2]:
        report.append(evaluate(part, "none", None, k))
        for (m, criterion), v in selected.items():
            report.append(dict(tuned_for=criterion, **evaluate(part, m, v["threshold"], k)))
    if winner:
        report.append(evaluate(part, winner["method"], winner["threshold"], 1, True))
dump("candidate_eval.json", report)
for name, a in [("candidate_curve", curves), ("candidate_raw", [x for q in qs for x in data[q]])]:
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for x in a for k in x)))
        w.writeheader()
        w.writerows(a)
print("winner", winner)
for p in report:
    if p["split"] == "hold":
        print(
            p["method"],
            p["criterion"],
            p.get("tuned_for"),
            p["tp"],
            p["judged"],
            p["positive_pool"],
            p["empty"],
            p["unknown"],
        )
