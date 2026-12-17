"""Parameter calibration strictly on RED Pilot (231 rows, 0 overlap with full300) and Calibration/Dev.

Locks all thresholds and code digests into FINALIZATION_B_PLUS/locked_params.json
prior to any evaluation on the 300-requirement control set.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
from common import (
    B_DIR,
    LABELS,
    OUT_DIR,
    TYPES,
    ChunkRetrievalBundle,
    LR3Runtime,
    evaluate_predictions,
    load_gate_decisions,
    load_stage_dataset,
    load_train_splits,
    load_vectors,
    sha256_bytes,
    vget,
)
from methods import _lexical_chunk_score, run_e1_semantic, run_e2_lexical, run_e3_typed, run_e4_hybrid
from text_norm import extract_numeric_constraints


def _macro_f1_3or4(y: np.ndarray, p: np.ndarray) -> float:
    f1s = []
    for c in range(4):
        supp = int((y == c).sum())
        if supp > 0:
            tp = int(((y == c) & (p == c)).sum())
            fp = int(((y != c) & (p == c)).sum())
            f1s.append(2.0 * tp / max(1, 2 * tp + fp + (supp - tp)))
    return float(np.mean(f1s))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify zero overlap between RED Pilot and full300
    red_rows, red_texts = load_stage_dataset("red")
    full_rows, full_texts = load_stage_dataset("full")
    red_hashes = {sha256_bytes(t.encode()) for t in red_texts.values()}
    full_hashes = {sha256_bytes(t.encode()) for t in full_texts.values()}
    assert not (set(red_texts) & set(full_texts)), "Resume ID overlap between RED and full300!"
    assert not (red_hashes & full_hashes), "Resume text overlap between RED and full300!"

    vecs = load_vectors()
    rt = LR3Runtime()
    red_bundle = ChunkRetrievalBundle("red", "w64", vecs, recompute_timing=False)

    # Also load Calibration split (842 rows) for mild regularization against small-sample threshold collapse
    splits = load_train_splits()

    def eligible(r: dict) -> bool:
        return r["source_kind"] == "stratified_vacancy_sampling" or (
            r["requirement_type"] in TYPES[-2:] and r["label"] in LABELS[:2]
        )

    cal_rows = [r for r in splits["calibration_group"] if eligible(r)]
    assert len(cal_rows) == 842
    cal_y = np.array([LABELS.index(r["label"]) for r in cal_rows], dtype=int)
    cal_gate, gate_thr = load_gate_decisions(cal_rows)
    cal_cos = np.array(
        [float(vget(vecs, "query", r["requirement_text"]) @ vget(vecs, "document", r["chunk_text"])) for r in cal_rows]
    )

    red_y = np.array([LABELS.index(r["coverage_label"]) for r in red_rows], dtype=int)
    red_gate, _ = load_gate_decisions(red_rows)
    red_topk = red_bundle.select_topk(5)
    red_max_cos = np.array([max((h[1] for h in hits), default=-1.0) for hits in red_topk])

    # --- Calibrate E1 (two cosine thresholds) ---
    # Require non-degenerate 3-way thresholds (at least 5% predicted C and 5% predicted P on RED)
    best_e1 = (-1.0, 0.70, 0.76)
    grid_cos = np.linspace(0.65, 0.83, 73)
    for tl in grid_cos:
        for th in grid_cos:
            if th < tl + 0.02:
                continue
            pr = np.where(red_gate, 3, np.where(red_max_cos >= th, 0, np.where(red_max_cos >= tl, 1, 2)))
            if (pr == 0).sum() < 10 or (pr == 1).sum() < 10:
                continue
            pc = np.where(cal_gate, 3, np.where(cal_cos >= th, 0, np.where(cal_cos >= tl, 1, 2)))
            score = 0.75 * _macro_f1_3or4(red_y, pr) + 0.25 * _macro_f1_3or4(cal_y, pc)
            if score > best_e1[0]:
                best_e1 = (score, float(round(tl, 4)), float(round(th, 4)))

    e1_t_low, e1_t_high = best_e1[1], best_e1[2]

    # --- Calibrate E2 (two lexical score thresholds) ---
    red_lex_scores = []
    red_lex_caps = []
    for r, hits in zip(red_rows, red_topk, strict=True):
        rid = r["resume_id"]
        rn = extract_numeric_constraints(r["requirement_text"])
        best_s, best_cap = -1.0, False
        for j, *_ in hits:
            s, cap = _lexical_chunk_score(rt, r["requirement_text"], red_bundle.chunks[rid][j], r["requirement_type"], rn)
            if s > best_s:
                best_s, best_cap = s, cap
        red_lex_scores.append(best_s)
        red_lex_caps.append(best_cap)
    red_lex_arr = np.array(red_lex_scores)
    red_cap_arr = np.array(red_lex_caps, dtype=bool)

    cal_lex_scores = []
    cal_lex_caps = []
    for r in cal_rows:
        rn = extract_numeric_constraints(r["requirement_text"])
        s, cap = _lexical_chunk_score(rt, r["requirement_text"], r["chunk_text"], r["requirement_type"], rn)
        cal_lex_scores.append(s)
        cal_lex_caps.append(cap)
    cal_lex_arr = np.array(cal_lex_scores)
    cal_cap_arr = np.array(cal_lex_caps, dtype=bool)

    best_e2 = (-1.0, 0.20, 0.55)
    grid_lex = np.linspace(0.08, 0.80, 73)
    for ll in grid_lex:
        for lh in grid_lex:
            if lh < ll + 0.06:
                continue
            pr = np.where(
                red_gate, 3, np.where((red_lex_arr >= lh) & (~red_cap_arr), 0, np.where(red_lex_arr >= ll, 1, 2))
            )
            if (pr == 0).sum() < 5 or (pr == 1).sum() < 5:
                continue
            pc = np.where(
                cal_gate, 3, np.where((cal_lex_arr >= lh) & (~cal_cap_arr), 0, np.where(cal_lex_arr >= ll, 1, 2))
            )
            score = 0.75 * _macro_f1_3or4(red_y, pr) + 0.25 * _macro_f1_3or4(cal_y, pc)
            if score > best_e2[0]:
                best_e2 = (score, float(round(ll, 4)), float(round(lh, 4)))

    e2_lex_low, e2_lex_high = best_e2[1], best_e2[2]

    # --- Calibrate E3 / E4 continuous thresholds on RED Pilot ---
    best_e34 = (-1.0, None)
    for hs_neg_cos in (0.68, 0.70, 0.72):
        for hs_cov_lex in (0.65, 0.75, 0.85):
            for hs_cov_cos in (0.71, 0.73, 0.75):
                cand = {
                    "hs_neg_max_cos": hs_neg_cos,
                    "hs_cov_min_lex": hs_cov_lex,
                    "hs_cov_min_cos": hs_cov_cos,
                    "hs_part_min_cos": 0.70,
                    "ss_pos_min_cos": 0.72,
                    "ss_neg_max_cos": 0.69,
                }
                p3, t3, _ = run_e3_typed(red_bundle, cand, k=5)
                m3 = evaluate_predictions(red_bundle, p3, "E3", t3, 0)
                p4, t4, st4 = run_e4_hybrid(red_bundle, rt, vecs, cand, k=5)
                m4 = evaluate_predictions(red_bundle, p4, "E4", t4, st4["classifier_calls"])
                # Balance E3 precision/macro-F1 on decided subset (with >=35% rule coverage) and E4 overall macro-F1
                if m3["coverage_rate"] < 0.35:
                    continue
                obj = 0.45 * m3["macro_f1_processed"] + 0.55 * m4["macro_f1_all"]
                if obj > best_e34[0]:
                    best_e34 = (obj, cand)

    assert best_e34[1] is not None
    e3_params = best_e34[1]

    # Evaluate all 4 on RED Pilot + LR3 on RED Pilot for reference
    p1, t1 = run_e1_semantic(red_bundle, e1_t_low, e1_t_high, k=5)
    m1 = evaluate_predictions(red_bundle, p1, "E1_semantic", t1, 0)

    p2, t2 = run_e2_lexical(red_bundle, rt, e2_lex_low, e2_lex_high, k=5)
    m2 = evaluate_predictions(red_bundle, p2, "E2_lexical", t2, 0)

    p3, t3, _ = run_e3_typed(red_bundle, e3_params, k=5)
    m3 = evaluate_predictions(red_bundle, p3, "E3_typed", t3, 0)

    p4, t4, st4 = run_e4_hybrid(red_bundle, rt, vecs, e3_params, k=5)
    m4 = evaluate_predictions(
        red_bundle, p4, "E4_typed_lr3", t4, st4["classifier_calls"], st4["classifier_reqs"], st4["rule_reqs"]
    )

    code_files = [
        "scripts/stage_b_plus/common.py",
        "scripts/stage_b_plus/text_norm.py",
        "scripts/stage_b_plus/resume_profile.py",
        "scripts/stage_b_plus/methods.py",
    ]
    code_hashes = {f: sha256_bytes(Path(f).read_bytes()) for f in code_files}

    locked = {
        "locked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "calibration_sources": ["RED Pilot (231 rows, 12 resumes, 0 overlap with full300)", "CE3 Calibration (842 rows)"],
        "red_full300_id_overlap": 0,
        "red_full300_text_overlap": 0,
        "gate_threshold": gate_thr,
        "chunk_retrieval": {"mode": "w64", "tokens": 64, "overlap": 16, "k": 5, "cosine_cutoff": None},
        "e1_semantic": {"t_low": e1_t_low, "t_high": e1_t_high},
        "e2_lexical": {"lex_low": e2_lex_low, "lex_high": e2_lex_high},
        "e3_typed": e3_params,
        "code_sha256": code_hashes,
        "red_pilot_summary": {
            "E1_semantic": {"macro_f1": m1["macro_f1_all"], "precision_cp": m1["precision_cp_all"], "recall_cp": m1["recall_cp_all"]},
            "E2_lexical": {"macro_f1": m2["macro_f1_all"], "precision_cp": m2["precision_cp_all"], "recall_cp": m2["recall_cp_all"]},
            "E3_typed": {
                "coverage_rate": m3["coverage_rate"],
                "abstain_rate": m3["abstain_rate"],
                "macro_f1_processed": m3["macro_f1_processed"],
                "precision_cp_processed": m3["precision_cp_processed"],
                "recall_cp_processed": m3["recall_cp_processed"],
                "macro_f1_all": m3["macro_f1_all"],
                "quote_avg_tokens": m3["quote_avg_tokens"],
                "per_type": m3["per_type"],
            },
            "E4_typed_lr3": {
                "macro_f1": m4["macro_f1_all"],
                "precision_cp": m4["precision_cp_all"],
                "recall_cp": m4["recall_cp_all"],
                "classifier_calls": m4["classifier_calls"],
                "rule_reqs": m4["rule_reqs"],
                "classifier_reqs": m4["classifier_reqs"],
                "per_type": m4["per_type"],
            },
        },
    }
    (OUT_DIR / "locked_params.json").write_text(json.dumps(locked, ensure_ascii=False, indent=2) + "\n")

    print("LOCKED PARAMS:")
    print("  E1:", locked["e1_semantic"], "-> RED Macro-F1:", round(m1["macro_f1_all"], 4))
    print("  E2:", locked["e2_lexical"], "-> RED Macro-F1:", round(m2["macro_f1_all"], 4))
    print(
        "  E3:",
        locked["e3_typed"],
        f"-> RED cov={m3['coverage_rate']:.3f} proc_Macro-F1={m3['macro_f1_processed']:.4f} "
        f"proc_PrecCP={m3['precision_cp_processed']:.4f} quote_avg={m3['quote_avg_tokens']:.1f} tok",
    )
    print(
        "  E4 -> RED Macro-F1:",
        round(m4["macro_f1_all"], 4),
        f"PrecCP={m4['precision_cp_all']:.4f} RecCP={m4['recall_cp_all']:.4f} "
        f"calls={m4['classifier_calls']} (rule_reqs={m4['rule_reqs']}, lr3_reqs={m4['classifier_reqs']})",
    )
    print("\nE3 RED per-type:")
    for t, d in m3["per_type"].items():
        print(
            f"  {t:14s} supp={d['support_total']:3d} proc={d['support_processed']:3d} "
            f"cov={d['coverage_rate']:.2f} proc_F1={d['macro_f1_processed']} all_F1={d['macro_f1_all']:.4f}"
        )


if __name__ == "__main__":
    main()
