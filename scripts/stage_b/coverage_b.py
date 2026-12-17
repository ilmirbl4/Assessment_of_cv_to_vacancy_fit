"""CE3 training and portable inference. No pickle loading and no neural training."""

import json
import math
import platform
import re
import time
import unicodedata
from collections import Counter
from functools import lru_cache
from importlib.metadata import version

import numpy as np
from data_b import OUT, ce3, dump, rep, sha
from embed import get, load
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LABELS = ["COVERED", "PARTIALLY_COVERED", "NOT_COVERED", "NOT_ASSESSABLE"]
TYPES = ["HARD_SKILL", "SOFT_SKILL", "EXPERIENCE", "EDUCATION", "LANGUAGE", "CERTIFICATION"]
NAMES = (
    [
        "bm25",
        "query_overlap",
        "jaccard",
        "q_len",
        "c_len",
        "q_numbers",
        "number_overlap",
        "missing_number",
        "q_negation",
        "c_negation",
    ]
    + TYPES
    + ["cosine"]
)
NUM = re.compile(r"\d+(?:[.,]\d+)?")
NEG = {"не", "нет", "без", "отсутствует"}


@lru_cache(maxsize=25000)
def tokens(s):
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold().replace("ё", "е")))


def pair(r):
    return r["requirement_text"], r["chunk_text"], r["requirement_type"]


def eligible(r):
    return r["source_kind"] == "stratified_vacancy_sampling" or (
        r["requirement_type"] in TYPES[-2:] and r["label"] in LABELS[:2]
    )


class PairFeatures:
    def fit(self, pairs):
        docs = [tokens(d) for d in sorted({d for _, d, _ in pairs})]
        self.n_docs = len(docs)
        self.avgdl = max(1.0, float(np.mean([len(t) for t in docs])))
        self.df = Counter(w for t in docs for w in set(t))
        return self

    def lexical_one(self, q, d, typ):
        if typ not in TYPES:
            raise ValueError(typ)
        qt, ct = tokens(q), tokens(d)
        qs, cs = set(qt), set(ct)
        inter = len(qs & cs)
        counts = Counter(ct)
        bm = 0.0
        for w in sorted(qs):
            tf = counts[w]
            df = self.df[w]
            if tf:
                bm += (
                    math.log1p((self.n_docs - df + 0.5) / (df + 0.5))
                    * tf
                    * 2.2
                    / (tf + 1.2 * (0.25 + 0.75 * len(ct) / self.avgdl))
                )
        a, b = set(NUM.findall(q)), set(NUM.findall(d))
        return [
            bm,
            inter / max(1, len(qs)),
            inter / max(1, len(qs | cs)),
            len(qt),
            len(ct),
            len(a),
            len(a & b),
            int(bool(a - b)),
            int(bool(qs & NEG)),
            int(bool(cs & NEG)),
        ] + [int(typ == t) for t in TYPES]

    def base(self, pairs, vectors):
        cache = {}
        result = []
        for q, d, t in pairs:
            if (q, d) not in cache:
                cache[q, d] = float(
                    np.clip(get(vectors, "query", q) @ get(vectors, "document", d), -1.0, 1.0)
                )
            result.append(self.lexical_one(q, d, t) + [cache[q, d]])
        x = np.asarray(result, np.float32).reshape(-1, len(NAMES))
        assert np.isfinite(x).all()
        return x

    def save(self, scaler):
        dump(
            "pair_features.json",
            {
                "n_docs": self.n_docs,
                "avgdl": self.avgdl,
                "df": self.df,
                "names": NAMES,
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "k1": 1.2,
                "b": 0.75,
            },
        )


def weights(y, pairs, c):
    counts = np.bincount(y, minlength=3).astype(float)
    base = (len(y) / (3 * counts)) ** c["weight_alpha"]
    base /= np.mean(base[y])
    rare = np.array([p[2] in TYPES[-2:] for p in pairs]) & (y < 2)
    w = np.minimum(base[y] * np.where(rare, c["rare_boost"], 1.0), 6.0)
    return (w / w.mean()).astype(np.float32), base.tolist()


class Runtime:
    def __init__(self):
        from catboost import CatBoostClassifier

        s = json.loads((OUT / "pair_features.json").read_text())
        assert s["names"] == NAMES
        self.f = PairFeatures()
        self.f.n_docs = s["n_docs"]
        self.f.avgdl = s["avgdl"]
        self.f.df = Counter(s["df"])
        self.mean = np.array(s["mean"])
        self.scale = np.array(s["scale"])
        a = json.loads((OUT / "LR3.json").read_text())
        assert a["classes"] == [0, 1, 2]
        self.w = np.array(a["coef"])
        self.b = np.array(a["intercept"])
        self.cb = CatBoostClassifier()
        self.cb.load_model(str(OUT / "CatBoost3.cbm"))
        assert self.cb.classes_.tolist() == [0, 1, 2]

    def scale_lr(self, x):
        a = x.copy()
        a -= self.mean
        a /= self.scale
        return a

    def proba(self, x, m):
        if m == "LR3":
            return softmax(self.scale_lr(x) @ self.w.T + self.b, axis=1)
        if m == "CatBoost3":
            return self.cb.predict_proba(x, thread_count=4)
        raise ValueError(m)


def train():
    from catboost import CatBoostClassifier

    if any((OUT / name).exists() for name in ["LR3.json", "CatBoost3.cbm", "pair_features.json"]):
        raise FileExistsError("Refusing to overwrite stage B fit artifacts")
    source = json.loads(rep("selected_configurations.json"))
    assert json.loads(rep("feature_spec.json"))["feature_names"] == NAMES
    data = [r for p, r in ce3() if p == "fit"]
    assert len(data) == 3784
    pairs = list(map(pair, data))
    y = np.asarray([LABELS.index(r["label"]) for r in data])
    assert np.array_equal(y, [r["label_id"] for r in data])
    vectors = load()
    f = PairFeatures().fit(pairs)
    x = f.base(pairs, vectors)
    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    f.save(scaler)
    manifest = {
        "fit": len(y),
        "support": np.bincount(y).tolist(),
        "n_docs": f.n_docs,
        "labels": LABELS[:3],
        "seed": 42,
        "features": NAMES,
        "models": {},
        "user2": json.loads((OUT / "encoder.json").read_text()),
        "python": platform.python_version(),
        "versions": {n: version(n) for n in ["numpy", "scipy", "joblib", "scikit-learn", "catboost"]},
        "fit_id_sha256": sha("\n".join(r["sample_id"] for r in data).encode()),
    }
    idx = np.linspace(0, len(pairs) - 1, 64, dtype=int)
    reference = {}
    for name, k in [("LR3", "Logistic Regression"), ("CatBoost3", "CatBoost")]:
        c = source[k]["config"]
        weight, cls = weights(y, pairs, c)
        if name == "LR3":
            model = LogisticRegression(
                solver=c["solver"], C=c["C"], penalty=c["penalty"], max_iter=1000, tol=1e-4, random_state=42
            )
            mat = scaled
        else:
            kw = {
                k: v
                for k, v in c.items()
                if k not in ("features", "weight_alpha", "rare_boost", "best_iterations")
            }
            model = CatBoostClassifier(
                **kw,
                iterations=c["best_iterations"],
                loss_function="MultiClass",
                eval_metric="MultiClass",
                random_seed=42,
                thread_count=4,
                allow_writing_files=False,
                verbose=False,
                task_type="CPU",
            )
            mat = x
        path = OUT / (name + (".json" if name == "LR3" else ".cbm"))
        if path.exists():
            raise FileExistsError("Refusing to train twice: " + name)
        start = time.perf_counter()
        model.fit(mat, y, sample_weight=weight)
        secs = time.perf_counter() - start
        assert model.classes_.tolist() == [0, 1, 2]
        if name == "LR3":
            dump(
                path.name,
                {
                    "coef": model.coef_.tolist(),
                    "intercept": model.intercept_.tolist(),
                    "classes": model.classes_.tolist(),
                },
            )
        else:
            model.save_model(str(path))
        reference[name] = model.predict_proba(mat[idx])
        manifest["models"][name] = {
            "config": c,
            "seconds": secs,
            "base_class_weights": cls,
            "weight_hash": sha(weight.tobytes()),
            "sha256": sha(path.read_bytes()),
        }
        print(name, len(data), round(secs, 3))
    np.savez(OUT / "parity_reference.npz", idx=idx, x=x[idx], scaled=scaled[idx], **reference)
    manifest["features_sha256"] = sha((OUT / "pair_features.json").read_bytes())
    dump("models.json", manifest)
    rt = Runtime()
    fresh = rt.f.base([pairs[i] for i in idx], vectors)
    comparison = {
        "n": len(idx),
        "features_max_abs": float(np.max(abs(fresh - x[idx]))),
        "scaled_max_abs": float(np.max(abs(rt.scale_lr(fresh) - scaled[idx]))),
    }
    assert comparison["features_max_abs"] < 1e-5 and comparison["scaled_max_abs"] < 1e-5
    for m, p in reference.items():
        out = rt.proba(fresh, m)
        comparison[m] = {
            "max_abs": float(np.max(abs(out - p))),
            "class_mismatches": int((p.argmax(1) != out.argmax(1)).sum()),
        }
        assert np.allclose(out, p, atol=1e-6) and not comparison[m]["class_mismatches"]
    dump("parity.json", comparison)
    print(comparison)


if __name__ == "__main__":
    train()
