"""Transactional R03 postings and BM25 search in the active model's corpus."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Sequence
from typing import Any

import asyncpg

from app.ml.retrieval import BM25_B, BM25_K1, CANDIDATE_DEPTH, tokens
from app.repositories.postgres._mapping import sql_template


def _term_key(term: str) -> bytes:
    # A fixed-length key lets a B-tree index even an arbitrarily long Unicode token.
    return hashlib.sha256(term.encode()).digest()


def document_features(text: str) -> dict[str, int]:
    """Prepare term frequencies for publication or durable staging."""
    return {_term_key(term).hex(): freq for term, freq in Counter(tokens(text)).items()}


async def publish_documents(
    conn: asyncpg.Connection, model: int, documents: Sequence[tuple[int, str, str, bytes, dict[str, int]]]
) -> None:
    """Replace R03 and postings atomically with the caller's vector and vacancy writes."""
    if not documents:
        return
    changed = await conn.fetch(
        """INSERT INTO candidate_document(model_id,vacancy_id,source_id,r03,input_hash,doc_length)
        SELECT $1,d.id,d.source_id,d.r03,d.hash,d.length
        FROM unnest($2::bigint[],$3::text[],$4::text[],$5::bytea[],$6::int[]) AS d(id,source_id,r03,hash,length)
        ORDER BY d.id ON CONFLICT(model_id,vacancy_id) DO UPDATE
        SET r03=excluded.r03,input_hash=excluded.input_hash,doc_length=excluded.doc_length
        WHERE candidate_document.input_hash IS DISTINCT FROM excluded.input_hash RETURNING vacancy_id""",
        model,
        [row[0] for row in documents],
        [row[1] for row in documents],
        [row[2] for row in documents],
        [row[3] for row in documents],
        [sum(row[4].values()) for row in documents],
    )
    by_id = {row[0]: row[4] for row in documents}
    await replace_postings(conn, model, [(row["vacancy_id"], by_id[row["vacancy_id"]]) for row in changed])


async def replace_postings(
    conn: asyncpg.Connection, model: int, documents: Sequence[tuple[int, dict[str, int]]]
) -> None:
    """Refresh only documents that gained or changed their R03."""
    if not documents:
        return
    ids, terms = zip(*documents, strict=True)
    await conn.execute(
        "DELETE FROM candidate_posting WHERE model_id=$1 AND vacancy_id=ANY($2::bigint[])", model, list(ids)
    )
    await conn.execute(
        """INSERT INTO candidate_posting(model_id,term,vacancy_id,tf)
        SELECT $1,decode(t.key,'hex'),d.vacancy_id,t.value::int
        FROM unnest($2::bigint[],$3::jsonb[]) d(vacancy_id,terms)
        CROSS JOIN LATERAL jsonb_each_text(d.terms) t""",
        model,
        list(ids),
        list(terms),
    )


async def search_bm25(
    conn: asyncpg.Connection, model: int, text: str, filters: Sequence[str], params: list[Any]
) -> list[asyncpg.Record]:
    """Score only matches, then fill any remaining ranks with eligible zero scores."""
    sql = sql_template(
        """
        WITH query_terms AS MATERIALIZED (
            SELECT term, ord FROM unnest($2::bytea[]) WITH ORDINALITY AS q(term,ord)
        ), idfs AS MATERIALIZED (
            SELECT q.term,q.ord,ln(1.0::float8 +
                (c.doc_count - f.df + 0.5)::float8 / (f.df + 0.5)::float8) AS idf,
                coalesce(nullif(c.total_length::float8 / nullif(c.doc_count,0),0),1) AS avg_len
            FROM candidate_corpus c CROSS JOIN query_terms q
            CROSS JOIN LATERAL (
                SELECT count(*) AS df FROM candidate_posting p WHERE p.model_id=$1 AND p.term=q.term
            ) f
            WHERE c.model_id=$1 AND f.df > 0
        ), positive AS MATERIALIZED (
            SELECT d.source_id,v.published_at,sum(
                q.idf * p.tf * ($3::float8 + 1) / (p.tf + $3 * (1 - $4::float8 + $4::float8 * d.doc_length / q.avg_len))
                ORDER BY q.ord
            ) AS score
            FROM idfs q JOIN candidate_posting p ON p.model_id=$1 AND p.term=q.term
            JOIN candidate_document d ON d.model_id=p.model_id AND d.vacancy_id=p.vacancy_id
            JOIN vacancy v ON v.id=d.vacancy_id
            WHERE d.input_hash=v.embedding_input_hash AND {filters}
            GROUP BY d.source_id,v.published_at ORDER BY score DESC,d.source_id LIMIT $5
        ), zeroes AS (
            SELECT d.source_id,v.published_at,0::float8 AS score
            FROM candidate_document d JOIN vacancy v ON v.id=d.vacancy_id
            WHERE d.model_id=$1 AND d.input_hash=v.embedding_input_hash AND {filters}
                AND NOT EXISTS (SELECT FROM positive p WHERE p.source_id=d.source_id)
            ORDER BY d.source_id LIMIT (SELECT $5 - count(*) FROM positive)
        )
        SELECT * FROM positive UNION ALL SELECT * FROM zeroes ORDER BY score DESC,source_id
        """,
        filters=" AND ".join(filters),
    )
    rows: list[asyncpg.Record] = await conn.fetch(
        sql, model, [_term_key(term) for term in sorted(set(tokens(text)))], BM25_K1, BM25_B, CANDIDATE_DEPTH, *params
    )
    return rows
