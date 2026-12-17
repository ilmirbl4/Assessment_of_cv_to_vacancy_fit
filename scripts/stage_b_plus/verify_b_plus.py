"""Independent integrity and protocol verification for Stage B+ outputs."""

from __future__ import annotations

import csv
import json
from collections import Counter

import numpy as np
from common import ABSTAIN, LABELS, OUT_DIR, STATUS_NAMES, load_stage_dataset, tok_size


def main() -> None:
    rows, texts = load_stage_dataset("full")
    assert len(rows) == 300 and len(texts) == 45

    csv_path = OUT_DIR / "ARCHITECTURE_EXPERIMENTS.csv"
    pred_path = OUT_DIR / "predictions.jsonl"
    det_path = OUT_DIR / "detailed_report.json"
    lock_path = OUT_DIR / "locked_params.json"

    for p in (csv_path, pred_path, det_path, lock_path):
        assert p.exists(), f"Missing required artifact: {p}"

    with csv_path.open(encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    assert len(table) == 8, f"Expected 8 rows (6 full_300 + 2 views of E3_typed), got {len(table)}"

    for r in table:
        cm = np.array(json.loads(r["confusion_matrix"]))
        if r["eval_view"] == "processed_only":
            assert cm.shape == (4, 4)
            assert int(cm.sum()) == int(r["processed_count"])
        else:
            assert cm.shape == (4, 5)
            assert int(cm.sum()) == int(r["n_total"]) == 300

    preds = [json.loads(line) for line in pred_path.open(encoding="utf-8")]
    assert len(preds) == 1200, f"Expected 1200 prediction rows (4 configs x 300), got {len(preds)}"

    by_cfg = Counter(p["config"] for p in preds)
    assert by_cfg == {
        "E1_semantic": 300,
        "E2_lexical": 300,
        "E3_typed": 300,
        "E4_typed_lr3": 300,
    }

    for p in preds:
        idx = p["row_index"]
        sample = rows[idx]
        assert p["resume_id"] == sample["resume_id"]
        assert p["gold_label"] == sample["coverage_label"]
        assert p["pred_label"] == STATUS_NAMES[p["pred_id"]]
        assert p["is_abstain"] == (p["pred_id"] == ABSTAIN)
        if p["is_abstain"]:
            assert p["pred_label"] == "ABSTAIN" and p["pred_label"] != "NOT_ASSESSABLE"

        spans = p["evidence_spans"]
        if p["pred_id"] in (0, 1):
            assert spans, f"Missing quote on positive prediction: {p['config']} row {idx}"
            t_sum = 0
            r_txt = texts[p["resume_id"]]
            for s in spans:
                a, b = s["start"], s["end"]
                assert 0 <= a < b <= len(r_txt)
                assert r_txt[a:b] == s["text"] and s["text"].strip()
                t_sum += tok_size(s["text"])
            assert p["quote_tokens"] == t_sum
        else:
            assert not spans and p["quote_tokens"] == 0

    print("VERIFY OK: CSV (8 rows), predictions.jsonl (1200 rows), exact quote coordinates, and abstention semantics.")


if __name__ == "__main__":
    main()
