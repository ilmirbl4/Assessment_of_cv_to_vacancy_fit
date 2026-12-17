"""Frozen evaluation of E1, E2, E3, E4 and Stage B baselines on the 300-requirement control set.

Requires FINALIZATION_B_PLUS/locked_params.json to exist and verifies code SHA-256 digests
before touching the 300 control rows.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from common import (
    ABSTAIN,
    B_DIR,
    LABELS,
    OUT_DIR,
    STATUS_NAMES,
    TYPES,
    ChunkRetrievalBundle,
    LR3Runtime,
    evaluate_predictions,
    load_gate_decisions,
    load_vectors,
    sha256_bytes,
    tok_size,
)
from methods import _QUAL_TRIGGER_RE, _DRIVER_GUARD_RE, run_e1_semantic, run_e2_lexical, run_e3_typed, run_e4_hybrid


def _run_live_lr3(
    bundle: ChunkRetrievalBundle,
    rt: LR3Runtime,
    vecs: dict[str, np.ndarray],
    k: int = 5,
) -> tuple[list[dict], dict[str, float], int]:
    """Run frozen Stage B LR3 with the exact same timing boundaries as E1-E4 and verify parity."""
    gate_na, _ = load_gate_decisions(bundle.rows)
    topk = bundle.select_topk(k)

    t0 = time.perf_counter()
    unique: dict[tuple[str, str, str], int] = {}
    row_refs: list[list[tuple[int, int]]] = []
    for i, (r, hits) in enumerate(zip(bundle.rows, topk, strict=True)):
        refs = []
        if not gate_na[i]:
            rid = r["resume_id"]
            for j, *_ in hits:
                key = (r["requirement_text"], bundle.chunks[rid][j], r["requirement_type"])
                refs.append((j, unique.setdefault(key, len(unique))))
        row_refs.append(refs)

    pairs = list(unique.keys())
    x = rt.features(pairs, vecs)
    proba = rt.predict_lr3(x)

    preds: list[dict] = []
    for i, (r, refs) in enumerate(zip(bundle.rows, row_refs, strict=True)):
        if gate_na[i]:
            preds.append({"pred": 3, "reason": "GATE_NA"})
            continue
        if not refs:
            preds.append({"pred": 2, "reason": "NO_RETRIEVED_EVIDENCE"})
            continue
        cls = min(int(proba[n].argmax()) for _j, n in refs)
        win_j, win_n = max(
            ((j, n) for j, n in refs if int(proba[n].argmax()) == cls),
            key=lambda p: float(proba[p[1], cls]),
        )
        item: dict = {"pred": cls, "confidence": float(proba[win_n, cls])}
        if cls in (0, 1):
            rid = r["resume_id"]
            a, b = bundle.windows[rid][win_j]
            item.update(
                resume_id=rid,
                start=a,
                end=b,
                evidence_spans=[{"start": a, "end": b, "text": bundle.texts[rid][a:b]}],
            )
        preds.append(item)
    matching_s = time.perf_counter() - t0
    return preds, {"resume_struct_s": 0.0, "ranking_s": bundle.ranking_s, "matching_s": matching_s}, len(pairs)


def main() -> None:
    lock_path = OUT_DIR / "locked_params.json"
    assert lock_path.exists(), "Must lock parameters via calibrate.py before evaluating full300!"
    locked = json.loads(lock_path.read_text())

    # Verify frozen code hashes
    for fpath, expected_sha in locked["code_sha256"].items():
        actual_sha = sha256_bytes(Path(fpath).read_bytes())
        assert actual_sha == expected_sha, f"Code changed after parameter lock: {fpath}"

    vecs = load_vectors()
    rt = LR3Runtime()

    # Median of 3 runs for stable CPU timing with identical boundaries
    bundle_w64 = ChunkRetrievalBundle("full", "w64", vecs, recompute_timing=True)
    rank_times = [bundle_w64.ranking_s]
    for _ in range(2):
        _, rt_s = bundle_w64._compute_ranks(vecs)
        rank_times.append(rt_s)
    bundle_w64.ranking_s = float(np.median(rank_times))

    bundle_w256 = ChunkRetrievalBundle("full", "w256", vecs, recompute_timing=False)
    stage_b_full = {r["model"]: r for r in json.loads((B_DIR / "full.json").read_text())}

    # --- 1. Stage B Controls ---
    frida_saved = json.loads((B_DIR / "full_FRIDA4-07_w256_3_pred.json").read_text())
    cb_saved = json.loads((B_DIR / "full_CatBoost3_w64_5_pred.json").read_text())
    lr_saved = json.loads((B_DIR / "full_LR3_w64_5_pred.json").read_text())

    # Live LR3 check & uniform timing
    lr_live_runs = [_run_live_lr3(bundle_w64, rt, vecs, k=5) for _ in range(3)]
    lr_preds, _, lr_calls = lr_live_runs[0]
    lr_timing = {
        "resume_struct_s": 0.0,
        "ranking_s": bundle_w64.ranking_s,
        "matching_s": float(np.median([r[1]["matching_s"] for r in lr_live_runs])),
    }
    # Assert 100% prediction & span parity with Stage B saved LR3 predictions
    for a, b in zip(lr_preds, lr_saved, strict=True):
        assert a["pred"] == b["pred"] and a.get("start") == b.get("start") and a.get("end") == b.get("end")
    assert lr_calls == 1272

    m_frida = evaluate_predictions(
        bundle_w256,
        frida_saved,
        "B_FRIDA4-07",
        {
            "resume_struct_s": 0.0,
            "ranking_s": float(stage_b_full["FRIDA4-07"]["ranking_s"]),
            "matching_s": float(stage_b_full["FRIDA4-07"]["total_s"] + stage_b_full["FRIDA4-07"]["aggregate_s"]),
        },
        classifier_calls=int(stage_b_full["FRIDA4-07"]["scorer_pairs"]),
        classifier_reqs=300,
        rule_reqs=0,
    )
    m_lr3 = evaluate_predictions(
        bundle_w64,
        lr_preds,
        "B_LR3",
        lr_timing,
        classifier_calls=lr_calls,
        classifier_reqs=290,
        rule_reqs=0,
    )
    m_cb3 = evaluate_predictions(
        bundle_w64,
        cb_saved,
        "B_CatBoost3",
        {
            "resume_struct_s": 0.0,
            "ranking_s": bundle_w64.ranking_s,
            "matching_s": float(stage_b_full["CatBoost3"]["total_s"] + stage_b_full["CatBoost3"]["aggregate_s"]),
        },
        classifier_calls=int(stage_b_full["CatBoost3"]["scorer_pairs"]),
        classifier_reqs=290,
        rule_reqs=0,
    )

    # --- 2. New Configurations E1..E4 (median CPU timing over 3 passes) ---
    e1_cfg = locked["e1_semantic"]
    e1_runs = [run_e1_semantic(bundle_w64, e1_cfg["t_low"], e1_cfg["t_high"], k=5) for _ in range(3)]
    e1_preds = e1_runs[0][0]
    e1_timing = {
        "resume_struct_s": 0.0,
        "ranking_s": bundle_w64.ranking_s,
        "matching_s": float(np.median([r[1]["matching_s"] for r in e1_runs])),
    }
    m_e1 = evaluate_predictions(bundle_w64, e1_preds, "E1_semantic", e1_timing, classifier_calls=0, classifier_reqs=0, rule_reqs=290)

    e2_cfg = locked["e2_lexical"]
    e2_runs = [run_e2_lexical(bundle_w64, rt, e2_cfg["lex_low"], e2_cfg["lex_high"], k=5) for _ in range(3)]
    e2_preds = e2_runs[0][0]
    e2_timing = {
        "resume_struct_s": 0.0,
        "ranking_s": bundle_w64.ranking_s,
        "matching_s": float(np.median([r[1]["matching_s"] for r in e2_runs])),
    }
    m_e2 = evaluate_predictions(bundle_w64, e2_preds, "E2_lexical", e2_timing, classifier_calls=0, classifier_reqs=0, rule_reqs=290)

    e3_cfg = locked["e3_typed"]
    e3_runs = [run_e3_typed(bundle_w64, e3_cfg, k=5) for _ in range(3)]
    e3_preds = e3_runs[0][0]
    e3_timing = {
        "resume_struct_s": float(np.median([r[1]["resume_struct_s"] for r in e3_runs])),
        "ranking_s": bundle_w64.ranking_s,
        "matching_s": float(np.median([r[1]["matching_s"] for r in e3_runs])),
    }
    e3_rule_reqs = sum(x["pred"] != ABSTAIN and x.get("reason") != "GATE_NA" for x in e3_preds)
    m_e3 = evaluate_predictions(
        bundle_w64, e3_preds, "E3_typed", e3_timing, classifier_calls=0, classifier_reqs=0, rule_reqs=e3_rule_reqs
    )

    e4_runs = [run_e4_hybrid(bundle_w64, rt, vecs, e3_cfg, k=5) for _ in range(3)]
    e4_preds, _, e4_stats = e4_runs[0]
    e4_timing = {
        "resume_struct_s": float(np.median([r[1]["resume_struct_s"] for r in e4_runs])),
        "ranking_s": bundle_w64.ranking_s,
        "matching_s": float(np.median([r[1]["matching_s"] for r in e4_runs])),
    }
    m_e4 = evaluate_predictions(
        bundle_w64,
        e4_preds,
        "E4_typed_lr3",
        e4_timing,
        classifier_calls=e4_stats["classifier_calls"],
        classifier_reqs=e4_stats["classifier_reqs"],
        rule_reqs=e4_stats["rule_reqs"],
    )

    all_summaries = [m_frida, m_lr3, m_cb3, m_e1, m_e2, m_e3, m_e4]

    # Check QUALIFICATION sub-handler invocations specifically on full300
    qual_rows = [
        i
        for i, r in enumerate(bundle_w64.rows)
        if _QUAL_TRIGGER_RE.search(r["requirement_text"]) and not _DRIVER_GUARD_RE.search(r["requirement_text"])
    ]
    qual_diag = {
        "matching_rows": len(qual_rows),
        "examples": [
            {
                "idx": i,
                "annotated_type": bundle_w64.rows[i]["requirement_type"],
                "gold": bundle_w64.rows[i]["coverage_label"],
                "e3_pred": STATUS_NAMES[e3_preds[i]["pred"]],
                "e3_handler": e3_preds[i].get("handler"),
                "e3_reason": e3_preds[i].get("reason"),
            }
            for i in qual_rows
        ],
    }

    # --- 3. Write predictions.jsonl for all new configurations (E1..E4) ---
    pred_path = OUT_DIR / "predictions.jsonl"
    new_configs = [
        ("E1_semantic", e1_preds),
        ("E2_lexical", e2_preds),
        ("E3_typed", e3_preds),
        ("E4_typed_lr3", e4_preds),
    ]
    with pred_path.open("w", encoding="utf-8") as f:
        for cfg_name, plist in new_configs:
            for idx, (r, p) in enumerate(zip(bundle_w64.rows, plist, strict=True)):
                spans = p.get("evidence_spans") or []
                q_toks = sum(tok_size(s["text"]) for s in spans)
                record = {
                    "config": cfg_name,
                    "row_index": idx,
                    "blind_id": r["blind_id"],
                    "requirement_id": r["requirement_id"],
                    "vacancy_id": r["vacancy_id"],
                    "resume_id": r["resume_id"],
                    "requirement_type": r["requirement_type"],
                    "requirement_modality": r["requirement_modality"],
                    "requirement_text": r["requirement_text"],
                    "gold_label": r["coverage_label"],
                    "pred_label": STATUS_NAMES[int(p["pred"])],
                    "pred_id": int(p["pred"]),
                    "is_abstain": bool(int(p["pred"]) == ABSTAIN),
                    "handler": p.get("handler"),
                    "source": p.get("source", "GATE" if p.get("reason") == "GATE_NA" else cfg_name),
                    "reason": p.get("reason"),
                    "evidence_spans": spans,
                    "quote_tokens": q_toks if spans else 0,
                }
                if "score" in p:
                    record["score_kind"] = p.get("score_kind")
                    record["score"] = p["score"]
                if "confidence" in p:
                    record["confidence"] = p["confidence"]
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # --- 4. Write ARCHITECTURE_EXPERIMENTS.csv ---
    # For methods with abstention (E3), we output TWO rows:
    #   - E3_typed (processed_only): quality on the processed subset with coverage_rate / abstain_rate explicit
    #   - E3_typed (end_to_end_300): strict recall view across all 300 rows where ABSTAIN is counted as non-hit
    csv_fields = [
        "config",
        "eval_view",
        "chunk_mode",
        "top_k",
        "gate_threshold",
        "n_total",
        "processed_count",
        "coverage_rate",
        "abstain_count",
        "abstain_rate",
        "rule_reqs",
        "rule_share_all",
        "classifier_reqs",
        "classifier_share_all",
        "classifier_calls",
        "accuracy",
        "macro_f1",
        "precision_cp",
        "recall_cp",
        "f1_cp",
        "precision_c",
        "recall_c",
        "f1_c",
        "precision_p",
        "recall_p",
        "f1_p",
        "precision_n",
        "recall_n",
        "f1_n",
        "precision_na",
        "recall_na",
        "f1_na",
        "f1_HARD_SKILL",
        "supp_HARD_SKILL",
        "f1_SOFT_SKILL",
        "supp_SOFT_SKILL",
        "f1_EXPERIENCE",
        "supp_EXPERIENCE",
        "f1_CERTIFICATION",
        "supp_CERTIFICATION",
        "f1_LANGUAGE",
        "supp_LANGUAGE",
        "f1_EDUCATION",
        "supp_EDUCATION",
        "quote_count",
        "quote_fragment_count",
        "quote_avg_tokens",
        "quote_max_tokens",
        "quote_span_precision",
        "quote_span_recall",
        "quote_token_precision",
        "quote_token_recall",
        "resume_struct_s",
        "ranking_s",
        "matching_s",
        "total_cpu_s",
        "confusion_matrix",
    ]

    def make_csv_row(m: dict, view: str) -> dict:
        is_proc = view == "processed_only"
        suf = "_processed" if is_proc else "_all"
        c_mode = "w256" if m["config"] == "B_FRIDA4-07" else "w64"
        tk = 3 if m["config"] == "B_FRIDA4-07" else 5
        g_thr = "" if m["config"] == "B_FRIDA4-07" else f"{locked['gate_threshold']:.15f}"
        row = {
            "config": m["config"],
            "eval_view": view,
            "chunk_mode": c_mode,
            "top_k": tk,
            "gate_threshold": g_thr,
            "n_total": m["n_total"],
            "processed_count": m["processed_count"],
            "coverage_rate": round(m["coverage_rate"], 6),
            "abstain_count": m["abstain_count"],
            "abstain_rate": round(m["abstain_rate"], 6),
            "rule_reqs": m["rule_reqs"],
            "rule_share_all": round(m["rule_reqs"] / m["n_total"], 6),
            "classifier_reqs": m["classifier_reqs"],
            "classifier_share_all": round(m["classifier_reqs"] / m["n_total"], 6),
            "classifier_calls": m["classifier_calls"],
            "accuracy": round(m[f"accuracy{suf}"], 6),
            "macro_f1": round(m[f"macro_f1{suf}"], 6),
            "precision_cp": round(m[f"precision_cp{suf}"], 6),
            "recall_cp": round(m[f"recall_cp{suf}"], 6),
            "f1_cp": round(m[f"f1_cp{suf}"], 6),
            "quote_count": m["quote_count"],
            "quote_fragment_count": m["quote_fragment_count"],
            "quote_avg_tokens": round(m["quote_avg_tokens"], 3),
            "quote_max_tokens": m["quote_max_tokens"],
            "quote_span_precision": round(m["quote_span_precision"], 6),
            "quote_span_recall": round(m["quote_span_recall"], 6),
            "quote_token_precision": round(m["quote_token_precision"], 6),
            "quote_token_recall": round(m["quote_token_recall"], 6),
            "resume_struct_s": round(m["resume_struct_s"], 6),
            "ranking_s": round(m["ranking_s"], 6),
            "matching_s": round(m["matching_s"], 6),
            "total_cpu_s": round(m["total_cpu_s"], 6),
            "confusion_matrix": json.dumps(m["cm_processed_4x4"] if is_proc else m["cm_4x5"]),
        }
        for cls_tag in ("c", "p", "n", "na"):
            for metric_name in ("precision", "recall", "f1"):
                v = m[f"{metric_name}_{cls_tag}{suf}"]
                row[f"{metric_name}_{cls_tag}"] = round(v, 6) if v is not None else ""
        for typ in TYPES:
            td = m["per_type"][typ]
            tf1 = td["macro_f1_processed"] if is_proc else td["macro_f1_all"]
            tsupp = td["support_processed"] if is_proc else td["support_total"]
            row[f"f1_{typ}"] = round(tf1, 6) if tf1 is not None else ""
            row[f"supp_{typ}"] = tsupp
        return row

    csv_rows = []
    for m in all_summaries:
        if m["abstain_count"] > 0:
            csv_rows.append(make_csv_row(m, "processed_only"))
            csv_rows.append(make_csv_row(m, "end_to_end_300"))
        else:
            csv_rows.append(make_csv_row(m, "full_300"))

    csv_path = OUT_DIR / "ARCHITECTURE_EXPERIMENTS.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    # Reason & handler breakdown for E3 / E4
    e3_reasons = Counter((p.get("handler", ""), p.get("reason", ""), STATUS_NAMES[p["pred"]]) for p in e3_preds)
    detailed = {
        "locked_params": locked,
        "summaries": {m["config"]: m for m in all_summaries},
        "qualification_dispatch_diag": qual_diag,
        "e3_handler_reason_counts": [
            {"handler": h, "reason": rsn, "status": st, "count": cnt}
            for (h, rsn, st), cnt in sorted(e3_reasons.items(), key=lambda x: (-x[1], x[0]))
        ],
    }
    (OUT_DIR / "detailed_report.json").write_text(json.dumps(detailed, ensure_ascii=False, indent=2) + "\n")

    print("=== FULL300 SUMMARY ===")
    for m in all_summaries:
        if m["abstain_count"] > 0:
            print(
                f"{m['config']:14s} [PROCESSED {m['processed_count']}/300 cov={m['coverage_rate']:.3f} abst={m['abstain_rate']:.3f}] "
                f"Acc={m['accuracy_processed']:.4f} MacroF1={m['macro_f1_processed']:.4f} "
                f"PrecCP={m['precision_cp_processed']:.4f} RecCP={m['recall_cp_processed']:.4f} "
                f"QuoteAvg={m['quote_avg_tokens']:.1f}t CPU={m['total_cpu_s']:.4f}s"
            )
            print(
                f"{m['config']:14s} [END-TO-END 300 strict] "
                f"Acc={m['accuracy_all']:.4f} MacroF1={m['macro_f1_all']:.4f} "
                f"PrecCP={m['precision_cp_all']:.4f} RecCP={m['recall_cp_all']:.4f}"
            )
        else:
            print(
                f"{m['config']:14s} [FULL 300] "
                f"Acc={m['accuracy_all']:.4f} MacroF1={m['macro_f1_all']:.4f} "
                f"PrecCP={m['precision_cp_all']:.4f} RecCP={m['recall_cp_all']:.4f} "
                f"Calls={m['classifier_calls']:4d} QuoteAvg={m['quote_avg_tokens']:.1f}t CPU={m['total_cpu_s']:.4f}s"
            )


if __name__ == "__main__":
    main()
