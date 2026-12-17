"""Audit the provided stage-2 gate, using its original CE split."""

import io
import json
import unicodedata

import numpy as np
from data_b import ART, dump, local, rep, rows, sha, split
from joblib.numpy_pickle import NumpyArrayWrapper, NumpyUnpickler
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def norm(t):
    return " ".join(unicodedata.normalize("NFKC", t).casefold().split())


def digest(t):
    return sha(norm(t).encode())


def load_gate():
    # Only the supplied artifact, immutable bytes and a restricted class table.
    path = ART / "gate/gate_lr.joblib"
    raw = path.read_bytes()
    if sha(raw) != "b7e645d6c1bcf6e16239f8ec708576ad3260d3e15fe04e0d1e529639ad67269e":
        raise ValueError("gate hash changed")
    allow = {
        (c.__module__, c.__name__): c
        for c in [
            Pipeline,
            FeatureUnion,
            TfidfVectorizer,
            TfidfTransformer,
            LogisticRegression,
            NumpyArrayWrapper,
            np.ndarray,
            np.dtype,
            np.float64,
        ]
    }

    class Checked(NumpyUnpickler):
        def find_class(self, mod, name):
            return allow[mod, name]

    model = Checked(str(path), io.BytesIO(raw), True).load()
    spec = json.loads((path.parent / "gate_inference_spec.json").read_text())
    assert (
        spec["normalization"] == "NFKC_casefold_whitespace"
        and spec["positive_label"] == "NOT_ASSESSABLE"
        and spec["gate_model"] == path.name
    )
    assert model.classes_.tolist() == [0, 1] and 0 < spec["threshold"] < 1
    return model, spec


def stats(y, p, t):
    pred = p >= t
    tn, fp, fn, tp = map(int, np.bincount(y * 2 + pred, minlength=4))
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return {
        "n": len(y),
        "support_na": tp + fn,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "threshold": float(t),
        "precision_na": tp / max(1, tp + fp),
        "recall_na": tp / max(1, tp + fn),
        "false_exclusions": fp / max(1, tn + fp),
        "f1_na": f1,
        "macro_f1": (f1 + 2 * tn / max(1, 2 * tn + fp + fn)) / 2,
    }


if __name__ == "__main__":
    gate, spec = load_gate()
    assert (
        sha(rep("internal_split.csv")) == "1728dee99cabc6434aea61e2a5f2c8520a637be0fdfa494dee1ccbfa37968e6c"
    )
    sp = split()
    raw = {x: {} for x in ("fit", "dev_group", "calibration_group")}
    allkeys = {}
    for r in rows("train"):
        key = norm(r["requirement_text"])
        y = int(r["label"] == "NOT_ASSESSABLE")
        assert allkeys.setdefault(key, y) == y
        raw[sp[r["sample_id"]]][key] = y
    fit, d0, c0 = raw.values()
    dev = {k: v for k, v in d0.items() if k not in fit}
    cal = {k: v for k, v in c0.items() if k not in fit and k not in d0}
    assert [len(x) for x in [fit, dev, cal]] == [
        spec[k] for k in ["fit_unique", "dev_unseen_unique", "cal_unseen_unique"]
    ]
    assert not (set(fit) & set(cal) or set(dev) & set(cal) or set(fit) & set(dev))
    print(
        "split",
        len(fit),
        len(dev),
        len(cal),
        "raw overlaps",
        len(fit.keys() & c0.keys()),
        len(d0.keys() & c0.keys()),
    )
    # Verify vocabulary and IDF against Fit without refitting the classifier.
    feat = gate.named_steps["features"]
    check = clone(feat).fit(list(fit))
    for (n, v), (nn, w) in zip(feat.transformer_list, check.transformer_list, strict=True):
        assert n == nn and v.vocabulary_ == w.vocabulary_ and np.allclose(v.idf_, w.idf_, rtol=0, atol=1e-12)

    def view(part):
        a = rows("views/assessability/" + part)
        assert all((r["label"] == "NOT_ASSESSABLE") == (r["label_id"] == 1) for r in a)
        return {norm(r["requirement_text"]): r["label_id"] for r in a}

    tr, val = view("train"), view("validation")
    groups = {"dev": dev, "calibration": cal}
    more = [r["requirement_text"] for r in local("chunk/coverage_pilot")]
    for f in ["validation", "validation_resume_coverage", "validation_rare_synthetic"]:
        more.extend(r["requirement_text"] for r in rows(f))
    keys = sorted(set(allkeys) | set(val) | set(map(norm, more)))
    prob = dict(zip(keys, gate.predict_proba(keys)[:, 1].tolist()))

    def measure(group, t):
        return stats(np.array(list(group.values())), np.array([prob[k] for k in group]), t)

    curve = [measure(cal, t) for t in sorted({prob[k] for k in cal} | {spec["threshold"], 1.0})]
    valid = [r for r in curve if r["false_exclusions"] <= 0.05 and r["tp"]]
    best = (
        max(valid, key=lambda r: (r["recall_na"], -r["false_exclusions"], r["threshold"]))["threshold"]
        if valid
        else 1.0
    )
    lock = {
        "threshold": best,
        "original": spec["threshold"],
        "class_order": gate.classes_.tolist(),
        "model_sha256": sha((ART / "gate/gate_lr.joblib").read_bytes()),
    }
    dump("gate_lock.json", lock)
    groups.update(
        validation=val,
        validation_unseen={k: v for k, v in val.items() if k not in allkeys},
        validation_unseen_fit={k: v for k, v in val.items() if k not in fit},
    )
    report = {
        "lock": lock,
        "raw_fit_cal_overlap": len(fit.keys() & c0.keys()),
        "raw_dev_cal_overlap": len(d0.keys() & c0.keys()),
        "effective_fit_cal_overlap": len(fit.keys() & cal.keys()),
        "split": [len(fit), len(dev), len(cal)],
        "tfidf_exact": True,
        "config": str(gate),
        "view_train": len(tr),
        "view_val": len(val),
        "view_overlap": len(tr.keys() & val.keys()),
        "metrics": [],
    }
    for kind, t in [("original", spec["threshold"]), ("calibrated", best)]:
        for name, g in groups.items():
            report["metrics"].append(dict(method=kind, split=name, **measure(g, t)))
    dump("gate_scores.json", {digest(k): v for k, v in prob.items()})
    dump("gate_audit.json", report)
    dump("gate_curve.json", curve)
    print(lock)
    for r in report["metrics"]:
        if r["split"] in ["calibration", "validation_unseen"]:
            print(r["method"], r["split"], r["n"], r["tp"], r["fp"], round(r["macro_f1"], 4))
