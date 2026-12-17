"""Frozen input access. Paths relative to repository root."""

import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

OUT = Path("FINALIZATION_B")
ART = Path("FINALIZATION_ARTIFACTS")
DS = Path("ce_v3_1_final_dataset.zip")
REP = Path("ce_v31_quality_first_budget_20261215_023602_report.zip")
ROOT = "ce_v3_1_final/"


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(name):
    with zipfile.ZipFile(DS) as z:
        return [json.loads(l) for l in z.open(ROOT + name + ".jsonl")]


def local(name):
    return [json.loads(l) for l in (ART / (name + ".jsonl")).open()]


def rep(name):
    with zipfile.ZipFile(REP) as z:
        return z.read(name)


def split():
    parts = list(csv.DictReader(io.StringIO(rep("internal_split.csv").decode())))
    assert len({r["sample_id"] for r in parts}) == len(parts)
    assert len({(r["group"], r["partition"]) for r in parts}) == len({r["group"] for r in parts})
    return {r["sample_id"]: r["partition"] for r in parts}


def ce3():
    s = split()
    return [(s[r["sample_id"]], r) for r in rows("views/ce3/train") if r["sample_id"] in s]


if __name__ == "__main__":
    with zipfile.ZipFile(DS) as z:
        m = json.loads(z.read(ROOT + "FREEZE_MANIFEST.json"))
        assert m["frozen"]
        files = {}
        for line in z.read(ROOT + "EXPORT_SHA256SUMS").decode().splitlines():
            h, n = line.split(None, 1)
            assert sha(z.read(ROOT + n)) == h, n
            files[n] = h
        assert all(files[n] == h for n, h in m["main_hashes"].items())
        assert files["validation_rare_synthetic.jsonl"] == m["rare_sha256"]
        print(
            "hashes",
            len(files),
            "split",
            Counter(split().values()),
            "CE3",
            Counter(a for a, r in ce3()),
            "labels",
            Counter((r["label"], r["label_id"]) for a, r in ce3()),
        )
        dump(
            "integrity.json",
            {
                "frozen": m,
                "hashes": files,
                "split": Counter(split().values()),
                "ce3": Counter(a for a, r in ce3()),
                "report": sha(REP.read_bytes()),
                "dataset": sha(DS.read_bytes()),
            },
        )
