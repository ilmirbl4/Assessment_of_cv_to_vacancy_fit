"""RED-only selection, followed by frozen 300-row comparison in a separate invocation."""

import json
import sys
import time

import numpy as np
from coverage_b import LABELS, Runtime
from data_b import OUT, dump
from embed import load
from eval_b import batch, final_pairs, frida, gate_mask, metrics, native
from retrieve import Rankings
from segment import size


def classify(ranking, selected, name, rt, vectors, ce=None, stage="red", tag=""):
    rows = ranking.rows
    mask = np.zeros(len(rows), dtype=bool) if ce else gate_mask(rows)
    unique = {}
    indices = []
    for r, idx, skip in zip(rows, selected, mask, strict=True):
        hits = []
        if not skip:
            for j in idx:
                t = ranking.chunks[r["resume_id"]][j]
                key = (r["requirement_text"], t, r["requirement_type"])
                hits.append((j, unique.setdefault(key, len(unique))))
        indices.append(hits)
    pairs = list(unique)
    saved = OUT / f"{stage}_{name}_{ranking.mode}_{tag}_pred.json"
    if saved.exists():
        out = json.loads(saved.read_text())
        assert len(out) == len(rows)
        quotes = [size(ranking.texts[x["resume_id"]][x["start"] : x["end"]]) for x in out if "start" in x]
        matched = sum(
            any(x["start"] <= s["start"] and s["end"] <= x["end"] for s in r["evidence_spans"])
            for x, r in zip(out, rows)
            if "start" in x
        )
        summary = metrics([LABELS.index(r["coverage_label"]) for r in rows], [x["pred"] for x in out])
        return dict(
            model=name,
            **summary,
            scorer_pairs=len(pairs),
            gate_na=int(mask.sum()),
            quote_count=len(quotes),
            quote_avg=sum(quotes) / max(1, len(quotes)),
            quote_max=max(quotes, default=0),
            quote_contains_span=matched,
            no_evidence=sum(x.get("reason") == "NO_RETRIEVED_EVIDENCE" for x in out),
        )
    proba, timing = native(ce, pairs) if ce else batch(rt, vectors, pairs, name)
    output = []
    quotes = []
    matched_spans = 0
    start = time.perf_counter()
    for i, (r, hits) in enumerate(zip(rows, indices, strict=True)):
        if mask[i]:
            output.append({"pred": 3, "reason": "GATE_NA"})
            continue
        if not hits:
            output.append({"pred": 2, "reason": "NO_RETRIEVED_EVIDENCE"})
            continue
        # Both CE3 and FRIDA follow C > P > N, FRIDA alone can abstain.
        cls = min(int(proba[n].argmax()) for j, n in hits)
        j, n = max(((j, n) for j, n in hits if proba[n].argmax() == cls), key=lambda p: proba[p[1], cls])
        item = {"pred": cls, "confidence": float(proba[n, cls])}
        if cls in (0, 1):
            rid = r["resume_id"]
            a, b = ranking.windows[rid][j]
            assert ranking.texts[rid][a:b] == pairs[n][1]
            item.update(resume_id=rid, start=a, end=b)
            quotes.append(ranking.lengths[rid][j])
            if not ce and ranking.mode != "w256":
                assert quotes[-1] <= 64
            matched_spans += any(a <= e["start"] and b >= e["end"] for e in r["evidence_spans"])
        output.append(item)
    agg = time.perf_counter() - start
    dump(f"{stage}_{name}_{ranking.mode}_{tag}_pred.json", output)
    summary = metrics([LABELS.index(r["coverage_label"]) for r in rows], [x["pred"] for x in output])
    return dict(
        model=name,
        **summary,
        **timing,
        aggregate_s=agg,
        quote_count=len(quotes),
        quote_avg=sum(quotes) / max(1, len(quotes)),
        quote_max=max(quotes, default=0),
        quote_contains_span=matched_spans,
        gate_na=int(mask.sum()),
        no_evidence=sum(x.get("reason") == "NO_RETRIEVED_EVIDENCE" for x in output),
    )


def pilot():
    model = json.loads((OUT / "model_lock.json").read_text())["model"]
    rt = Runtime()
    v = load()
    curves = []
    report = []
    comparison = []
    for mode in ["w256", "w32", "w64", "sem64"]:
        r = Rankings("red", mode, v)
        comparison.append(r.measure(r.select(10000), budget=256))
        for k in [3] if mode == "w256" else [3, 5]:
            if mode == "w256":
                configs = [dict(k=3, threshold=None, **r.measure(r.select(3)))]
            else:
                base, best, points = r.curve(k)
                curves.extend(points)
                configs = [base]
                if best and best["pairs"] < base["pairs"]:
                    configs.append(best)
            for x in configs:
                t = x["threshold"]
                result = classify(
                    r, r.select(k, t), model, rt, v, tag=f"{k}_" + ("cut" if t is not None else "open")
                )
                report.append(dict(**x, **{key: val for key, val in result.items() if key != "n"}))
        print(mode, len(report))
    dump("red_curves.json", curves)
    dump("red_budget.json", comparison)
    dump("red_report.json", report)
    long = report[0]
    short = report[1:]
    # Prefer retaining absolute support as well as relative recall at each K.
    valid = [
        r
        for r in short
        if all(r[x] >= 0.95 * long[x] for x in ["span_recall", "token_recall", "complete_rows"])
    ]
    fallback = not valid
    if fallback:
        # Restrict to the best evidence tradeoffs before considering the supervised fit-overlapping pilot.
        best = max(
            min(r[x] / long[x] for x in ["span_recall", "token_recall", "complete_rows"]) for r in short
        )
        valid = [
            r
            for r in short
            if min(r[x] / long[x] for x in ["span_recall", "token_recall", "complete_rows"]) >= best - 0.02
        ]
    precision = max(r["precision_cp"] for r in valid)
    pool = [r for r in valid if r["precision_cp"] >= precision - 0.02]
    f = max(r["macro_f1"] for r in pool)
    chosen = min(
        [r for r in pool if r["macro_f1"] >= f - 0.03],
        key=lambda r: (r["scorer_pairs"], -r["token_precision"], r["k"]),
    )
    lock = {k: chosen[k] for k in ("mode", "k", "threshold", "model")}
    lock["insufficient_vs_long"] = fallback
    lock["gate"] = json.loads((OUT / "gate_lock.json").read_text())["threshold"]
    dump("chunk_lock.json", lock)
    print(lock)
    for r in report:
        print(
            r["mode"],
            r["k"],
            round(r["threshold"] or 0, 4),
            r["pairs"],
            r["full_union"],
            r["complete_rows"],
            r["lost_all"],
            round(r["macro_f1"], 4),
            round(r["precision_cp"], 4),
        )


def final():
    cfg = json.loads((OUT / "chunk_lock.json").read_text())
    rt = Runtime()
    v = load()
    ce = frida()
    results = []
    for mode, k, t, names in [
        ("w256", 3, None, ["FRIDA4-07"]),
        (cfg["mode"], cfg["k"], cfg["threshold"], ["LR3", "CatBoost3"]),
    ]:
        r = Rankings("full", mode, v)
        sel = r.select(k, t)
        m = r.measure(sel)
        for name in names:
            d = classify(r, sel, name, rt, v, ce if name == "FRIDA4-07" else None, stage="full", tag=str(k))
            results.append({**m, **d, "k": k, "threshold": t})
            dump("full.json", results)
            print(name, d["macro_f1"], d["precision_cp"], d["scorer_pairs"])
    final_pairs(ce)


if __name__ == "__main__":
    if sys.argv[1] == "red":
        pilot()
    elif sys.argv[1] == "full":
        final()
    else:
        raise ValueError(sys.argv[1])
