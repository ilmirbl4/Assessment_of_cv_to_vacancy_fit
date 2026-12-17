"""Needed for end-to-end Dev & Calibration when gate misses an NA."""

from coverage_b import LABELS, eligible
from data_b import dump, rows, split

sp = split()
a = [r for r in rows("train") if sp[r["sample_id"]] != "fit" and eligible(r) and r["label"] == LABELS[3]]
dump(
    "extra_inputs.json",
    [{"requirement_text": r["requirement_text"], "chunk_text": r["chunk_text"]} for r in a],
)
print("NA before gate", len(a))
