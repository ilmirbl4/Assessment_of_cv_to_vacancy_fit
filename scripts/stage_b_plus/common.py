"""Shared data loading, Stage B artifact reuse, and evaluation metrics for Stage B+."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import time
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from app.ml.retrieval import ChunkBM25, fuse
from app.ml.user2 import REVISION
from scipy.special import softmax
from sklearn.metrics import confusion_matrix
from tokenizers import Tokenizer

B_DIR = Path("FINALIZATION_/FINALIZATION_B")
ART_DIR = Path("FINALIZATION_/FINALIZATION_ARTIFACTS")
RET_DIR = Path("../Retrieval")
OUT_DIR = Path("FINALIZATION_B_PLUS")

DS_ZIP = RET_DIR / "ce_v3_1_final_dataset.zip"
REP_ZIP = RET_DIR / "ce_v31_quality_first_budget_20261215_023602_report.zip"
TOK_PATH = RET_DIR / "integration_kit/models/user2-base/tokenizer.json"

LABELS = ["COVERED", "PARTIALLY_COVERED", "NOT_COVERED", "NOT_ASSESSABLE"]
ABSTAIN = 4
STATUS_NAMES = LABELS + ["ABSTAIN"]
TYPES = ["HARD_SKILL", "SOFT_SKILL", "EXPERIENCE", "EDUCATION", "LANGUAGE", "CERTIFICATION"]

NUM_RE_STR = r"\d+(?:[.,]\d+)?"
NEG_WORDS = {"не", "нет", "без", "отсутствует"}

_TOK = Tokenizer.from_file(str(TOK_PATH))
_TOK.no_truncation()
_TOK.no_padding()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tok_offsets(text: str) -> list[tuple[int, int]]:
    return _TOK.encode(text, add_special_tokens=False).offsets


def tok_size(text: str) -> int:
    return len(tok_offsets(text))


def gate_norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def gate_digest(text: str) -> str:
    return sha256_bytes(gate_norm(text).encode())


def load_gate_decisions(rows: list[dict]) -> tuple[np.ndarray, float]:
    spec = json.loads((B_DIR / "gate_lock.json").read_text())
    scores = json.loads((B_DIR / "gate_scores.json").read_text())
    thr = float(spec["threshold"])
    mask = np.array([scores[gate_digest(r["requirement_text"])] >= thr for r in rows], dtype=bool)
    return mask, thr


def vkey(role: str, text: str) -> str:
    return sha256_bytes((REVISION + "\0" + role + "\0" + text).encode())


def load_vectors() -> dict[str, np.ndarray]:
    vecs: dict[str, np.ndarray] = {}
    for file in sorted(B_DIR.glob("vec_*.npz")):
        with np.load(file, allow_pickle=False) as z:
            vecs.update(zip(z["keys"], z["vectors"]))
    return vecs


def vget(vecs: dict[str, np.ndarray], role: str, text: str) -> np.ndarray:
    return vecs[vkey(role, text)]


def load_stage_dataset(stage: str) -> tuple[list[dict], dict[str, str]]:
    if stage == "red":
        texts = {
            r["resume_id"]: r["resume_text"]
            for r in map(json.loads, (ART_DIR / "chunk/pilot_resumes.jsonl").open())
        }
        rows = [json.loads(line) for line in (ART_DIR / "chunk/coverage_pilot.jsonl").open()]
        assert len(rows) == 231
        for r in rows:
            assert r["split"] == "train"
            assert r["resume_sha256"] == sha256_bytes(texts[r["resume_id"]].encode())
            r.update(
                requirement_type=r["requirement_class"],
                coverage_label=r["coverage"],
                evidence_spans=r["evidence"],
            )
    elif stage == "full":
        with zipfile.ZipFile(DS_ZIP) as z:
            rows = [json.loads(line) for line in z.open("ce_v3_1_final/validation_resume_coverage.jsonl")]
        texts = {r["resume_id"]: r["chunk_text"] for r in rows}
        assert len(rows) == 300 and len(texts) == 45
        assert all(r["chunk_text"] == texts[r["resume_id"]] for r in rows)
    else:
        raise ValueError(f"Unknown stage: {stage}")

    for r in rows:
        t = texts[r["resume_id"]]
        for e in r["evidence_spans"]:
            assert e["text"] == t[e["start"] : e["end"]] and e["text"].strip()
    return rows, texts


def load_train_splits() -> dict[str, list[dict]]:
    with zipfile.ZipFile(REP_ZIP) as z:
        parts = list(csv.DictReader(io.StringIO(z.read("internal_split.csv").decode())))
    sp = {r["sample_id"]: r["partition"] for r in parts}
    with zipfile.ZipFile(DS_ZIP) as z:
        train_rows = [json.loads(line) for line in z.open("ce_v3_1_final/train.jsonl")]
    out: dict[str, list[dict]] = defaultdict(list)
    for r in train_rows:
        part = sp.get(r["sample_id"])
        if part:
            out[part].append(r)
    return out


class LR3Runtime:
    """Exact portable Stage B PairFeatures + StandardScaler + LR3 inference (frozen)."""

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

    def __init__(self) -> None:
        import re

        self._word_re = re.compile(r"[^\W_]+")
        self._num_re = re.compile(NUM_RE_STR)
        s = json.loads((B_DIR / "pair_features.json").read_text())
        assert s["names"] == self.NAMES
        self.n_docs: int = int(s["n_docs"])
        self.avgdl: float = float(s["avgdl"])
        self.df: Counter = Counter(s["df"])
        self.mean = np.asarray(s["mean"], dtype=np.float64)
        self.scale = np.asarray(s["scale"], dtype=np.float64)

        lr = json.loads((B_DIR / "LR3.json").read_text())
        assert lr["classes"] == [0, 1, 2]
        self.w = np.asarray(lr["coef"], dtype=np.float64)
        self.b = np.asarray(lr["intercept"], dtype=np.float64)
        self._tok_cache: dict[str, tuple[str, ...]] = {}

    def tokens(self, s: str) -> tuple[str, ...]:
        res = self._tok_cache.get(s)
        if res is None:
            norm = unicodedata.normalize("NFKC", s).casefold().replace("ё", "е")
            res = tuple(self._word_re.findall(norm))
            self._tok_cache[s] = res
        return res

    def idf(self, word: str) -> float:
        df = self.df[word]
        return math.log1p((self.n_docs - df + 0.5) / (df + 0.5))

    def lexical_one(self, q: str, d: str, typ: str) -> list[float]:
        if typ not in TYPES:
            raise ValueError(typ)
        qt, ct = self.tokens(q), self.tokens(d)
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
        a, b = set(self._num_re.findall(q)), set(self._num_re.findall(d))
        return [
            bm,
            inter / max(1, len(qs)),
            inter / max(1, len(qs | cs)),
            len(qt),
            len(ct),
            len(a),
            len(a & b),
            int(bool(a - b)),
            int(bool(qs & NEG_WORDS)),
            int(bool(cs & NEG_WORDS)),
        ] + [int(typ == t) for t in TYPES]

    def features(self, pairs: list[tuple[str, str, str]], vecs: dict[str, np.ndarray]) -> np.ndarray:
        if not pairs:
            return np.empty((0, len(self.NAMES)), dtype=np.float32)
        cos_cache: dict[tuple[str, str], float] = {}
        rows = []
        for q, d, t in pairs:
            key = (q, d)
            c = cos_cache.get(key)
            if c is None:
                c = float(np.clip(vget(vecs, "query", q) @ vget(vecs, "document", d), -1.0, 1.0))
                cos_cache[key] = c
            rows.append(self.lexical_one(q, d, t) + [c])
        x = np.asarray(rows, dtype=np.float32).reshape(-1, len(self.NAMES))
        assert np.isfinite(x).all()
        return x

    def predict_lr3(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.empty((0, 3), dtype=np.float64)
        scaled = (x.astype(np.float64) - self.mean) / self.scale
        return softmax(scaled @ self.w.T + self.b, axis=1)


class ChunkRetrievalBundle:
    """Reuses Stage B lossless windows and measures fresh CPU ranking time uniformly."""

    def __init__(self, stage: str, mode: str, vecs: dict[str, np.ndarray], recompute_timing: bool = True):
        self.stage = stage
        self.mode = mode
        self.rows, self.texts = load_stage_dataset(stage)
        self.windows: dict[str, list[tuple[int, int]]] = json.loads(
            (B_DIR / f"{stage}_offsets.json").read_text()
        )[mode]
        self.chunks: dict[str, list[str]] = {
            rid: [self.texts[rid][a:b] for a, b in parts] for rid, parts in self.windows.items()
        }
        self.resume_tok_offsets: dict[str, list[tuple[int, int]]] = {
            rid: tok_offsets(t) for rid, t in self.texts.items()
        }
        self.chunk_tok_sets: dict[str, list[set[int]]] = {
            rid: [self.tokens_in_span(rid, a, b) for a, b in parts] for rid, parts in self.windows.items()
        }
        self.chunk_lengths: dict[str, list[int]] = {
            rid: [tok_size(c) for c in cs] for rid, cs in self.chunks.items()
        }
        self.gold_tok_spans: list[list[set[int]]] = []
        self.by_resume: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(self.rows):
            rid = r["resume_id"]
            self.by_resume[rid].append(i)
            g = [self.tokens_in_span(rid, e["start"], e["end"]) for e in r["evidence_spans"]]
            assert all(g)
            self.gold_tok_spans.append(g)

        saved_ranks = json.loads((B_DIR / f"{stage}_{mode}_ranks.json").read_text())
        if recompute_timing:
            ranks, elapsed = self._compute_ranks(vecs)
            # Verify exact rank order parity with Stage B saved ranks
            for r1, r2 in zip(ranks, saved_ranks, strict=True):
                assert [x[0] for x in r1[:5]] == [x[0] for x in r2[:5]]
            self.ranks = saved_ranks
            self.ranking_s = elapsed
        else:
            self.ranks = saved_ranks
            self.ranking_s = 0.0

    def _compute_ranks(self, vecs: dict[str, np.ndarray]) -> tuple[list[list], float]:
        ranks: list[list] = [None] * len(self.rows)  # type: ignore[list-item]
        t0 = time.perf_counter()
        for rid, indices in self.by_resume.items():
            docs = self.chunks[rid]
            bm25 = ChunkBM25(docs)
            queries = [self.rows[i]["requirement_text"] for i in indices]
            dense = (
                np.stack([vget(vecs, "query", q) for q in queries])
                @ np.stack([vget(vecs, "document", d) for d in docs]).T
            )
            for i, q, cos in zip(indices, queries, dense, strict=True):
                bm = bm25.score(q)
                d_ord = sorted(range(len(docs)), key=lambda j: (-float(cos[j]), j))
                s_ord = sorted(np.flatnonzero(bm > 0).tolist(), key=lambda j: (-float(bm[j]), j))
                ranks[i] = [
                    (j, float(cos[j]), float(bm[j]), score) for j, score in fuse(d_ord, s_ord, len(docs))
                ]
        return ranks, time.perf_counter() - t0

    def tokens_in_span(self, rid: str, start: int, end: int) -> set[int]:
        return {i for i, (l, r) in enumerate(self.resume_tok_offsets[rid]) if l < end and r > start}

    def select_topk(self, k: int) -> list[list[tuple[int, float, float, float]]]:
        return [rnk[:k] for rnk in self.ranks]


def _prf_from_cm4(cm4: np.ndarray) -> dict:
    """Compute Accuracy, Macro-F1, per-class P/R/F1, and combined C+P P/R from a 4xK matrix (K in {4,5})."""
    supp = cm4.sum(axis=1)
    pred_totals = cm4[:, :4].sum(axis=0)
    diag = np.array([cm4[i, i] for i in range(4)], dtype=float)

    prec = np.divide(diag, np.maximum(pred_totals, 1))
    rec = np.divide(diag, np.maximum(supp, 1))
    f1 = np.divide(2 * diag, np.maximum(supp + pred_totals, 1))

    valid = supp > 0
    macro_f1 = float(f1[valid].mean()) if valid.any() else 0.0
    total_n = int(supp.sum())
    acc = float(diag.sum() / max(1, total_n))

    # Combined C+P: gold in {0,1} and pred in {0,1}
    cp_tp = float(cm4[:2, :2].sum())
    cp_pred = float(cm4[:, :2].sum())
    cp_gold = float(supp[:2].sum())
    prec_cp = float(cp_tp / max(1.0, cp_pred))
    rec_cp = float(cp_tp / max(1.0, cp_gold))
    f1_cp = float(2 * cp_tp / max(1.0, cp_pred + cp_gold))

    out = {
        "n": total_n,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "precision_cp": prec_cp,
        "recall_cp": rec_cp,
        "f1_cp": f1_cp,
        "positive_predictions": int(cp_pred),
        "support": supp.astype(int).tolist(),
    }
    for i, tag in enumerate(["c", "p", "n", "na"]):
        has_s = bool(supp[i] > 0)
        has_p = bool(pred_totals[i] > 0)
        out[f"precision_{tag}"] = float(prec[i]) if (has_s or has_p) else None
        out[f"recall_{tag}"] = float(rec[i]) if has_s else None
        out[f"f1_{tag}"] = float(f1[i]) if has_s else None
    return out


def evaluate_predictions(
    bundle: ChunkRetrievalBundle,
    preds: list[dict],
    config_name: str,
    timing: dict[str, float],
    classifier_calls: int,
    classifier_reqs: int = 0,
    rule_reqs: int = 0,
) -> dict:
    rows = bundle.rows
    assert len(preds) == len(rows)
    y_all = np.array([LABELS.index(r["coverage_label"]) for r in rows], dtype=int)
    p_all = np.array([int(x["pred"]) for x in preds], dtype=int)

    abstain_mask = p_all == ABSTAIN
    abstain_count = int(abstain_mask.sum())
    processed_count = int((~abstain_mask).sum())
    n_total = len(rows)

    # 4x5 matrix (rows: gold 0..3, cols: pred 0..4 where 4 is ABSTAIN)
    cm_full_5 = confusion_matrix(y_all, p_all, labels=[0, 1, 2, 3, 4])[:4, :]
    end_to_end = _prf_from_cm4(cm_full_5)

    # Processed-only 4x4 matrix
    if processed_count > 0:
        cm_proc_4 = confusion_matrix(y_all[~abstain_mask], p_all[~abstain_mask], labels=[0, 1, 2, 3])
        proc_metrics = _prf_from_cm4(cm_proc_4)
    else:
        cm_proc_4 = np.zeros((4, 4), dtype=int)
        proc_metrics = _prf_from_cm4(cm_proc_4)

    # Per-type metrics (both end-to-end and processed-only)
    per_type: dict[str, dict] = {}
    for typ in TYPES:
        idx = np.array([r["requirement_type"] == typ for r in rows], dtype=bool)
        supp_tot = int(idx.sum())
        idx_proc = idx & (~abstain_mask)
        supp_proc = int(idx_proc.sum())
        cm_t_all = confusion_matrix(y_all[idx], p_all[idx], labels=[0, 1, 2, 3, 4])[:4, :]
        m_t_all = _prf_from_cm4(cm_t_all)
        if supp_proc > 0:
            cm_t_proc = confusion_matrix(y_all[idx_proc], p_all[idx_proc], labels=[0, 1, 2, 3])
            m_t_proc = _prf_from_cm4(cm_t_proc)
        else:
            m_t_proc = {"macro_f1": None, "f1_cp": None, "accuracy": None}
        per_type[typ] = {
            "support_total": supp_tot,
            "support_processed": supp_proc,
            "abstain_count": supp_tot - supp_proc,
            "coverage_rate": supp_proc / max(1, supp_tot),
            "macro_f1_all": m_t_all["macro_f1"],
            "f1_cp_all": m_t_all["f1_cp"],
            "accuracy_all": m_t_all["accuracy"],
            "macro_f1_processed": m_t_proc["macro_f1"],
            "f1_cp_processed": m_t_proc["f1_cp"],
            "accuracy_processed": m_t_proc["accuracy"],
        }

    # Evidence interval and quote length evaluation
    quote_tok_lengths: list[int] = []
    quote_char_lengths: list[int] = []
    quote_fragment_count = 0
    quote_contains_any_gold = 0

    gold_pos_spans_total = 0
    gold_pos_spans_contained = 0
    gold_pos_tokens_total = 0
    pred_pos_tokens_total = 0
    pred_pos_tokens_on_gold_pos = 0
    hit_tokens_total = 0

    for i, (r, pred, gold_sets) in enumerate(zip(rows, preds, bundle.gold_tok_spans, strict=True)):
        rid = r["resume_id"]
        txt = bundle.texts[rid]
        spans = pred.get("evidence_spans") or []
        if "start" in pred and "end" in pred and not spans:
            spans = [{"start": pred["start"], "end": pred["end"], "text": txt[pred["start"] : pred["end"]]}]

        is_pos_pred = int(pred["pred"]) in (0, 1)
        if is_pos_pred:
            assert spans, f"Positive prediction missing quote at row {i} in {config_name}"
        else:
            assert not spans, f"Non-positive prediction should not carry shown quote at row {i}"

        pred_tok_union: set[int] = set()
        if spans:
            tok_len_sum = 0
            char_len_sum = 0
            for s in spans:
                a, b = int(s["start"]), int(s["end"])
                assert 0 <= a < b <= len(txt)
                slice_txt = txt[a:b]
                assert slice_txt.strip()
                if "text" in s:
                    assert s["text"] == slice_txt
                tok_len_sum += tok_size(slice_txt)
                char_len_sum += b - a
                pred_tok_union.update(bundle.tokens_in_span(rid, a, b))
            quote_fragment_count += len(spans)
            quote_tok_lengths.append(tok_len_sum)
            quote_char_lengths.append(char_len_sum)
            pred_pos_tokens_total += len(pred_tok_union)

            if any(
                any(int(s["start"]) <= g["start"] and g["end"] <= int(s["end"]) for s in spans)
                for g in r["evidence_spans"]
            ):
                quote_contains_any_gold += 1

        if r["coverage_label"] in ("COVERED", "PARTIALLY_COVERED") and gold_sets:
            gold_union = set().union(*gold_sets)
            gold_pos_tokens_total += len(gold_union)
            gold_pos_spans_total += len(r["evidence_spans"])
            if spans:
                pred_pos_tokens_on_gold_pos += len(pred_tok_union)
                hit_tokens_total += len(gold_union & pred_tok_union)
                for g_span, g_toks in zip(r["evidence_spans"], gold_sets, strict=True):
                    # Full character containment in a predicted span OR full token containment in union of predicted spans
                    if any(
                        int(s["start"]) <= g_span["start"] and g_span["end"] <= int(s["end"]) for s in spans
                    ) or (g_toks <= pred_tok_union):
                        gold_pos_spans_contained += 1

    resume_struct_s = float(timing.get("resume_struct_s", 0.0))
    ranking_s = float(timing.get("ranking_s", 0.0))
    matching_s = float(timing.get("matching_s", 0.0))
    total_cpu_s = resume_struct_s + ranking_s + matching_s

    return {
        "config": config_name,
        "n_total": n_total,
        "processed_count": processed_count,
        "abstain_count": abstain_count,
        "abstain_rate": abstain_count / n_total,
        "coverage_rate": processed_count / n_total,
        # Processed-only metrics (primary quality view for abstaining methods; identical to all for 0-abstain methods)
        "accuracy_processed": proc_metrics["accuracy"],
        "macro_f1_processed": proc_metrics["macro_f1"],
        "precision_cp_processed": proc_metrics["precision_cp"],
        "recall_cp_processed": proc_metrics["recall_cp"],
        "f1_cp_processed": proc_metrics["f1_cp"],
        "precision_c_processed": proc_metrics["precision_c"],
        "recall_c_processed": proc_metrics["recall_c"],
        "f1_c_processed": proc_metrics["f1_c"],
        "precision_p_processed": proc_metrics["precision_p"],
        "recall_p_processed": proc_metrics["recall_p"],
        "f1_p_processed": proc_metrics["f1_p"],
        "precision_n_processed": proc_metrics["precision_n"],
        "recall_n_processed": proc_metrics["recall_n"],
        "f1_n_processed": proc_metrics["f1_n"],
        "precision_na_processed": proc_metrics["precision_na"],
        "recall_na_processed": proc_metrics["recall_na"],
        "f1_na_processed": proc_metrics["f1_na"],
        # End-to-end metrics on all 300 rows (ABSTAIN penalized as unanswered / missed recall)
        "accuracy_all": end_to_end["accuracy"],
        "macro_f1_all": end_to_end["macro_f1"],
        "precision_cp_all": end_to_end["precision_cp"],
        "recall_cp_all": end_to_end["recall_cp"],
        "f1_cp_all": end_to_end["f1_cp"],
        "precision_c_all": end_to_end["precision_c"],
        "recall_c_all": end_to_end["recall_c"],
        "f1_c_all": end_to_end["f1_c"],
        "precision_p_all": end_to_end["precision_p"],
        "recall_p_all": end_to_end["recall_p"],
        "f1_p_all": end_to_end["f1_p"],
        "precision_n_all": end_to_end["precision_n"],
        "recall_n_all": end_to_end["recall_n"],
        "f1_n_all": end_to_end["f1_n"],
        "precision_na_all": end_to_end["precision_na"],
        "recall_na_all": end_to_end["recall_na"],
        "f1_na_all": end_to_end["f1_na"],
        "cm_4x5": cm_full_5.tolist(),
        "cm_processed_4x4": cm_proc_4.tolist(),
        "support_total": end_to_end["support"],
        "support_processed": proc_metrics["support"],
        "per_type": per_type,
        # Quotes & evidence intervals
        "quote_count": len(quote_tok_lengths),
        "quote_fragment_count": quote_fragment_count,
        "quote_avg_tokens": float(sum(quote_tok_lengths) / max(1, len(quote_tok_lengths))),
        "quote_max_tokens": int(max(quote_tok_lengths, default=0)),
        "quote_avg_chars": float(sum(quote_char_lengths) / max(1, len(quote_char_lengths))),
        "quote_max_chars": int(max(quote_char_lengths, default=0)),
        "quote_contains_span_count": quote_contains_any_gold,
        "quote_span_precision": float(quote_contains_any_gold / max(1, len(quote_tok_lengths))),
        "quote_span_recall": float(gold_pos_spans_contained / max(1, gold_pos_spans_total)),
        "quote_token_recall": float(hit_tokens_total / max(1, gold_pos_tokens_total)),
        "quote_token_precision": float(hit_tokens_total / max(1, pred_pos_tokens_total)),
        "quote_token_precision_on_pos": float(hit_tokens_total / max(1, pred_pos_tokens_on_gold_pos)),
        # Timing & calls
        "resume_struct_s": resume_struct_s,
        "ranking_s": ranking_s,
        "matching_s": matching_s,
        "total_cpu_s": total_cpu_s,
        "classifier_calls": int(classifier_calls),
        "classifier_reqs": int(classifier_reqs),
        "rule_reqs": int(rule_reqs),
        "gate_na_reqs": int(sum(x.get("reason") == "GATE_NA" for x in preds)),
    }
