"""Only ranking and interval measurements. No repeated encoding and no label transfer to short chunks."""

import json
import time
from collections import defaultdict

import numpy as np
from app.ml.retrieval import ChunkBM25, fuse
from data_b import OUT, dump
from embed import get
from segment import dataset, offsets, size


class Rankings:
    def __init__(self, stage, mode, vectors):
        self.rows, self.texts = dataset(stage)
        self.mode = mode
        self.windows = json.loads((OUT / (stage + "_offsets.json")).read_text())[mode]
        self.chunks = {key: [self.texts[key][a:b] for a, b in parts] for key, parts in self.windows.items()}
        self.tokens = {key: offsets(t) for key, t in self.texts.items()}
        self.token_sets = {
            key: [self.in_range(key, a, b) for a, b in parts] for key, parts in self.windows.items()
        }
        self.lengths = {key: [size(t) for t in texts] for key, texts in self.chunks.items()}
        self.gold = []
        self.by_resume = defaultdict(list)
        for i, r in enumerate(self.rows):
            key = r["resume_id"]
            self.by_resume[key].append(i)
            spans = [self.in_range(key, e["start"], e["end"]) for e in r["evidence_spans"]]
            assert all(spans)
            self.gold.append(spans)
        path = OUT / (stage + "_" + mode + "_ranks.json")
        if path.exists():
            self.ranks = json.loads(path.read_text())
            self.rank_time = None
            return
        self.ranks = [None] * len(self.rows)
        begin = time.perf_counter()
        for key, indices in self.by_resume.items():
            docs = self.chunks[key]
            bm25 = ChunkBM25(docs)
            queries = [self.rows[i]["requirement_text"] for i in indices]
            dense = (
                np.stack([get(vectors, "query", q) for q in queries])
                @ np.stack([get(vectors, "document", t) for t in docs]).T
            )
            for i, q, cos in zip(indices, queries, dense, strict=True):
                bm = bm25.score(q)
                d = sorted(range(len(docs)), key=lambda j: (-float(cos[j]), j))
                s = sorted(np.flatnonzero(bm > 0).tolist(), key=lambda j: (-float(bm[j]), j))
                self.ranks[i] = [
                    (j, float(cos[j]), float(bm[j]), score) for j, score in fuse(d, s, len(docs))
                ]
        self.rank_time = time.perf_counter() - begin
        dump(stage + "_" + mode + "_ranks.json", self.ranks)

    def in_range(self, key, a, b):
        return {i for i, (l, r) in enumerate(self.tokens[key]) if l < b and r > a}

    def select(self, k, t=None):
        # No refill from a lower rank after the cosine cut.
        return [[j for j, c, _, _ in rank[:k] if t is None or c >= t] for rank in self.ranks]

    def measure(self, take, budget=None):
        returned = zero = support = span_count = 0
        complete = complete_single = complete_rows = complete_multi = 0
        all_multi = ref_n = hit_tokens = gold_tokens = out_tokens = out_all = 0
        any_loss = []
        no_complete = []
        ref = []
        ref_union = []
        per_row = []
        lengths = []
        for i, (r, idx, spans) in enumerate(zip(self.rows, take, self.gold, strict=True)):
            key = r["resume_id"]
            covered = set()
            pieces = []
            for j in idx:
                ids = self.token_sets[key][j]
                if budget is not None:
                    # Equal evidence-budget diagnostic only. No cropped text enters a scorer.
                    ids = (ids & covered) | set(sorted(ids - covered)[: budget - len(covered)])
                covered.update(ids)
                pieces.append(ids)
                if budget and len(covered) >= budget:
                    break
            returned += len(pieces)
            zero += not pieces
            out_all += len(covered)
            lengths.extend(self.lengths[key][j] for j in idx[: len(pieces)])
            if not spans:
                continue
            # Same full character containment rule as backend/scripts/evaluate_frida.py.
            if budget is None:
                single = [
                    any(
                        self.windows[key][j][0] <= e["start"] and e["end"] <= self.windows[key][j][1]
                        for j in idx
                    )
                    for e in r["evidence_spans"]
                ]
            else:
                single = [any(s <= p for p in pieces) for s in spans]
            whole = [s <= covered for s in spans]
            ref.append(sum(single) / len(spans))
            ref_union.append(sum(whole) / len(spans))
            if len(spans) > 1:
                all_multi += 1
                ref_n += all(single)
            if r["coverage_label"] not in ("COVERED", "PARTIALLY_COVERED"):
                continue
            gold = set().union(*spans)
            support += 1
            span_count += len(spans)
            complete += sum(whole)
            complete_single += sum(single)
            sets = r.get("evidence_sets") or [list(range(len(spans)))]
            ok = any(all(whole[j] for j in group) for group in sets)
            complete_rows += ok
            complete_multi += ok and len(spans) > 1
            if not gold & covered:
                any_loss.append(i)
            if not any(whole):
                no_complete.append(i)
            hit_tokens += len(gold & covered)
            gold_tokens += len(gold)
            out_tokens += len(covered)
            per_row.append(sum(whole) / len(spans))
        return {
            "mode": self.mode,
            "n": len(take),
            "pairs": returned,
            "zero": zero,
            "empty_rate": zero / len(take),
            "ref_n": len(ref),
            "ref_single_span_macro": sum(ref) / len(ref),
            "ref_union_span_macro": sum(ref_union) / len(ref),
            "ref_all_multi": all_multi,
            "ref_complete_multi": ref_n,
            "support_evidence": support,
            "spans": span_count,
            "full_single": complete_single,
            "full_union": complete,
            "span_recall": complete / span_count,
            "span_macro": sum(per_row) / support,
            "complete_rows": complete_rows,
            "complete_multi": complete_multi,
            "lost_all": len(any_loss),
            "no_whole": len(no_complete),
            "gold_tokens": gold_tokens,
            "tokens": out_all,
            "tokens_positive": out_tokens,
            "hits": hit_tokens,
            "token_recall": hit_tokens / gold_tokens,
            "token_precision": hit_tokens / max(1, out_tokens),
            "token_precision_all": hit_tokens / max(1, out_all),
            "mean_chunk_tokens": sum(lengths) / max(1, len(lengths)),
            "ranking_s": self.rank_time,
        }

    def curve(self, k):
        cuts = sorted({c for rank in self.ranks for _, c, _, _ in rank[:k]})
        base = self.measure(self.select(k))
        points = []
        for t in cuts:
            row = self.measure(self.select(k, t))
            points.append(dict(k=k, threshold=t, **row))
        eligible = [
            p
            for p in points
            if all(
                p[f] >= 0.95 * base[f]
                for f in ("span_recall", "token_recall", "complete_rows", "ref_single_span_macro")
            )
        ]
        best = (
            min(eligible, key=lambda p: (p["pairs"], -p["full_union"], -p["threshold"])) if eligible else None
        )
        return dict(k=k, threshold=None, **base), best, points
