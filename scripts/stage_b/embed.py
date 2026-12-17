"""One USER2 pass per distinct role and source string, checkpointed by digest."""

import json
import sys
import time

import numpy as np
from app.ml.user2 import REVISION, User2Encoder
from data_b import OUT, ce3, dump, rows, sha


def key(role, t):
    return sha((REVISION + "\0" + role + "\0" + t).encode())


def load():
    d = {}
    for file in sorted(OUT.glob("vec_*.npz")):
        with np.load(file, allow_pickle=False) as z:
            d.update(zip(z["keys"], z["vectors"]))
    return d


def get(d, role, t):
    return d[key(role, t)]


if __name__ == "__main__":
    cache = load()
    model = User2Encoder("/models/user2-base", "/models/manifest.json", 6, 12)
    start = time.monotonic()
    dump("encoder.json", model.config)

    def encode(stage, role, texts):
        texts = sorted({t for t in texts if key(role, t) not in cache}, key=lambda t: (len(t), t))
        print(stage, role, len(texts), flush=True)
        for i in range(0, len(texts), 96):
            b = texts[i : i + 96]
            out = np.asarray(model.encode(b, role), dtype=np.float32)
            keys = [key(role, t) for t in b]
            np.savez(OUT / ("vec_" + keys[0] + ".npz"), keys=keys, vectors=out)
            cache.update(zip(keys, out))
            print(stage, role, len(cache), round(time.monotonic() - start, 1), flush=True)

    for stage in sys.argv[1:]:
        if stage == "fit":
            a = [r for p, r in ce3() if p == "fit"]
        elif stage == "dev":
            a = [r for p, r in ce3() if p != "fit"]
        elif stage == "pairs":
            a = rows("validation") + rows("validation_rare_synthetic")
        else:
            a = json.loads((OUT / (stage + "_inputs.json")).read_text())
        for role, field in [("query", "requirement_text"), ("document", "chunk_text")]:
            encode(stage, role, [r[field] for r in a if field in r])
