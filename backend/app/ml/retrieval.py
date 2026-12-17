"""Ranking primitives from Candidate Experiment 03 and Chunk Experiments 03/04."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

CANDIDATE_DEPTH = 200
CANDIDATE_LIMIT = 100
CANDIDATE_COSINE_THRESHOLD = 0.7325733304023743
CHUNK_WIDTH = 64
CHUNK_OVERLAP = 16
CHUNK_LIMIT = 5
CHUNK_COSINE_THRESHOLD: float | None = None
BM25_K1 = 1.2
BM25_B = 0.75
DENSE_WEIGHT = 9
RRF_K = 60

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
CANDIDATE_PROFILE = {
    "representation": "R03-NFKC-clean-redact-v1",
    "dense": "halfvec-cosine-hnsw-v1",
    "cosine_threshold": CANDIDATE_COSINE_THRESHOLD,
    "bm25": [BM25_K1, BM25_B, "nfkc-casefold-yo-alnum-binary-log1p", "active-catalog", "include-zero"],
    "rrf": [DENSE_WEIGHT, 10 - DENSE_WEIGHT, RRF_K, CANDIDATE_DEPTH, CANDIDATE_LIMIT, "source-id"],
}
CHUNK_PROFILE = {
    "window": [CHUNK_WIDTH, CHUNK_OVERLAP, "unicode-safe-retokenized-content-v1"],
    "cosine_threshold": CHUNK_COSINE_THRESHOLD,
    "bm25": [BM25_K1, BM25_B, "nfkc-casefold-yo-alnum-binary-log1p", "one-resume", "positive-only"],
    "rrf": [DENSE_WEIGHT, 10 - DENSE_WEIGHT, RRF_K, "all-chunks", CHUNK_LIMIT, "ord"],
}


def tokens(text: str) -> list[str]:
    """Tokenize the whole unprompted text using the experiment's BM25 tokenizer."""
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold().replace("ё", "е"))


@lru_cache(maxsize=32)
def _reciprocal_gains(depth: int) -> tuple[int, tuple[int, ...]]:
    divisors = range(RRF_K + 1, RRF_K + depth + 1)
    denominator = math.lcm(*divisors)
    return denominator, tuple(denominator // divisor for divisor in divisors)


def fuse[Id: (str, int)](dense: Sequence[Id], sparse: Sequence[Id], limit: int) -> list[tuple[Id, float]]:
    """Fuse 1-based ranks exactly, breaking ties by source ID or chunk ord."""
    denominator, gains = _reciprocal_gains(max(len(dense), len(sparse)))
    weights = {doc: DENSE_WEIGHT * gain for doc, gain in zip(dense, gains, strict=False)}
    for doc, gain in zip(sparse, gains, strict=False):
        weights[doc] = weights.get(doc, 0) + (10 - DENSE_WEIGHT) * gain
    order = sorted(weights, key=lambda doc: (-weights[doc], doc))
    return [(doc, weights[doc] / (10 * denominator)) for doc in order[:limit]]


class ChunkBM25:
    """Precompute the lexical postings and BM25 weights for one resume."""

    def __init__(self, chunks: Sequence[str]) -> None:
        """Use document counts and lengths from all chunks of this resume."""
        postings: dict[str, list[tuple[int, int]]] = {}
        lengths = []
        for i, chunk in enumerate(chunks):
            terms = tokens(chunk)
            lengths.append(len(terms))
            for term, freq in Counter(terms).items():
                postings.setdefault(term, []).append((i, freq))
        self._size = len(chunks)
        average = sum(lengths) / max(self._size, 1) or 1.0
        self._postings = {}
        for term, entries in postings.items():
            df = len(entries)
            idf = math.log1p((self._size - df + 0.5) / (df + 0.5))
            self._postings[term] = [
                (i, idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * lengths[i] / average)))
                for i, tf in entries
            ]

    def score(self, query: str) -> NDArray[np.float64]:
        """Score every chunk, visiting each query term once in sorted order."""
        scores = np.zeros(self._size, dtype=np.float64)
        for term in sorted(set(tokens(query))):
            for i, value in self._postings.get(term, ()):
                scores[i] += value
        return scores


class ChunkRanker:
    """Rank chunks from one resume using a shared dense matrix and lexical index."""

    def __init__(self, chunks: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        """Prepare features once for all requirements."""
        self._matrix = np.asarray(vectors, dtype=np.float32)
        self._lexical = ChunkBM25(chunks)

    def rank_detailed(
        self, query: str, vector: Sequence[float], limit: int = CHUNK_LIMIT
    ) -> list[tuple[int, float, float, float]]:
        """Return top chunk indices with (ord, dense_cosine, bm25_score, rrf_score)."""
        if not len(self._matrix):
            return []
        dense_scores = (np.asarray([vector], dtype=np.float32) @ self._matrix.T)[0]
        sparse_scores = self._lexical.score(query)
        dense = sorted(range(len(dense_scores)), key=lambda i: (-float(dense_scores[i]), i))
        positive = np.flatnonzero(sparse_scores > 0).tolist()
        sparse = sorted(positive, key=lambda i: (-float(sparse_scores[i]), i))
        return [
            (j, float(dense_scores[j]), float(sparse_scores[j]), rrf_score)
            for j, rrf_score in fuse(dense, sparse, limit)
        ]

    def rank(self, query: str, vector: Sequence[float]) -> list[tuple[int, float]]:
        """Return at most CHUNK_LIMIT positions and their RRF scores."""
        return [(j, rrf_score) for j, _cos, _bm, rrf_score in self.rank_detailed(query, vector, CHUNK_LIMIT)]
