"""Verify outputs without repeating inference or training."""

import csv
import json
from pathlib import Path

import numpy as np
from data_b import OUT, sha
from segment import dataset, size


def read(n):
    return json.loads((OUT / (n + ".json")).read_text())


manifest = read("manifest")
for name, h in manifest["sha256"].items():
    assert sha(Path(name).read_bytes()) == h, name
with open("FINAL_EXPERIMENTS.csv") as f:
    table = list(csv.DictReader(f))
assert len(table) == manifest["rows"]
for r in table:
    if r["cm"]:
        cm = np.array(json.loads(r["cm"]))
        assert cm.sum() == int(r["n"]) and cm.sum(1).tolist() == json.loads(r["support"])
        assert not r["first_page_p95_s"]
    if r["stage"] == "candidate":
        assert int(r["returned"]) == int(r["unknown"]) + int(r["judged"])
        assert int(r["returned"]) <= 100 * int(r["queries"])
ref = json.loads(Path("integration_kit/config/chunk.json").read_text())["pilot_reference"]
base = read("red_report")[0]
assert base["ref_single_span_macro"] == ref["span_recall"]
assert base["ref_complete_multi"] == ref["complete_multispan_sets"]
assert base["pairs"] == ref["returned_pairs"]
check = read("token_budget_check")
for stage in ("red", "full"):
    a, texts = dataset(stage)
    for m, parts in read(stage + "_offsets").items():
        sizes = [size(texts[k][s:e]) for k, w in parts.items() for s, e in w]
        assert sha(json.dumps(sizes).encode()) == check[stage + "_" + m]["sizes_hash"]
    if stage == "full":
        for r in read("full"):
            pred = read(f"full_{r['model']}_{r['mode']}_{r['k']}_pred")
            assert len(pred) == len(a) == 300
            for sample, item in zip(a, pred, strict=True):
                assert ("start" in item) == (item["pred"] in (0, 1))
                if "start" in item:
                    assert sample["resume_id"] == item["resume_id"]
                    quote = texts[item["resume_id"]][item["start"] : item["end"]]
                    assert quote.strip() and size(quote) <= int(r["mode"][1:])
print(
    "OK", len(manifest["sha256"]), "digests,", len(table), "records, tokenizer lengths, matrices and quotes"
)
