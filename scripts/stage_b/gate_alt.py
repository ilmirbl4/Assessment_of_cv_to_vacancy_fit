"""One secondary experiment. The supplied gate remains locked for the comparison."""

import time

import numpy as np
from data_b import OUT, dump, rows, split
from gate import load_gate, norm, stats
from sklearn.base import clone

if (OUT / "gate_alternative.json").exists():
    raise FileExistsError("alternative already completed")
gate, spec = load_gate()
sp = split()
keys = {name: set() for name in set(sp.values())}
for r in rows("train"):
    keys[sp[r["sample_id"]]].add(norm(r["requirement_text"]))
fit = keys["fit"]
dev = keys["dev_group"] - fit
cal = keys["calibration_group"] - fit - dev
train = {norm(r["requirement_text"]): r["label_id"] for r in rows("views/assessability/train")}
val = {norm(r["requirement_text"]): r["label_id"] for r in rows("views/assessability/validation")}
assert set(train) == (fit | dev | cal) & set(train) and not train.keys() & val.keys()
groups = {
    k: {x: y for x, y in train.items() if x in s}
    for k, s in [("fit", fit), ("dev", dev), ("calibration", cal)]
}
assert sum(map(len, groups.values())) == len(train)
a = groups["fit"]
m = clone(gate)
start = time.monotonic()
m.fit(list(a), list(a.values()))
elapsed = time.monotonic() - start
c = groups["calibration"]
probs = m.predict_proba(list(c))[:, 1]
curve = [stats(np.array(list(c.values())), probs, t) for t in np.unique(probs)]
best = max(
    [r for r in curve if r["false_exclusions"] <= 0.05 and r["tp"]],
    key=lambda r: (r["recall_na"], -r["false_exclusions"], r["threshold"]),
)
groups["validation"] = val
report = {
    "seconds": elapsed,
    "sizes": {k: len(v) for k, v in groups.items()},
    "fit_cal_overlap": len(a.keys() & c.keys()),
    "threshold": best["threshold"],
    "metrics": [],
}
for part in ["dev", "calibration", "validation"]:
    data = groups[part]
    p = probs if part == "calibration" else m.predict_proba(list(data))[:, 1]
    report["metrics"].append(
        dict(method="alternate", split=part, **stats(np.array(list(data.values())), p, best["threshold"]))
    )
dump("gate_alternative.json", report)
print(report["sizes"], best["threshold"], report["metrics"][-1])
