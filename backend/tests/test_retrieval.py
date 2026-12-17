"""Regression checks for the selected retrieval profiles and their offline fixtures."""

import json
import os
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from app.domain.models import MatchFilters
from app.ml.r03 import r03_from_vacancy, render_r03
from app.ml.retrieval import CANDIDATE_DEPTH, CANDIDATE_LIMIT, ChunkBM25, ChunkRanker, fuse, tokens
from app.ml.user2 import PREFIX, User2Encoder, User2ResumeSegmenter
from app.repositories.postgres.candidate_index import document_features, publish_documents
from tests.conftest import ROOT


@pytest.mark.unit
def test_r03_and_independent_retrieval_channels():
    raw = {
        "job-name": " <b>Инженер</b> ООО Небо ",
        "duty": "Монтаж &amp; пуск https://example.com",
        "company": {"name": "ООО Небо"},
        "requirements": "Секретные требования",
    }
    assert r03_from_vacancy(raw) == "Название: Инженер\nОбязанности: Монтаж & пуск"
    assert render_r03("", "текст") == "Обязанности: текст"
    assert tokens("ЁЖ ёж\uff3f\uff21\uff22\uff23, x-y/10") == ["еж", "еж", "abc", "x", "y", "10"]
    assert fuse([], [], 100) == []
    assert fuse([], ["b", "a"], 3) == [("b", 0.1 / 61), ("a", 0.1 / 62)]
    assert fuse(["d"], ["s", "d"], 3) == [("d", 0.9 / 61 + 0.1 / 62), ("s", 0.1 / 61)]
    keys = [str(n) for n in range(220)]
    assert len(fuse(keys[:CANDIDATE_DEPTH], keys[20:], CANDIDATE_LIMIT)) == 100
    corpus = ChunkBM25(["ёж ёж", "ёж лиса", "рысь"])
    scores = corpus.score("Ёж Ёж")
    assert scores[0] > scores[1] > scores[2] == 0
    assert np.array_equal(scores, corpus.score("еж"))
    ranker = ChunkRanker(["ёж", "еж", "сова", "лиса"], [[1, 0]] * 4)
    assert [i for i, _ in ranker.rank("сова", [1, 0])] == [2, 0, 1, 3]
    assert [i for i, _ in ranker.rank("без совпадений", [1, 0])] == [0, 1, 2, 3]


@pytest.mark.real_ml
def test_archived_retrieval_replay():
    path = os.environ.get("CVFIT_RETRIEVAL_KIT")
    if not path:
        pytest.skip("Укажите CVFIT_RETRIEVAL_KIT с проверенным integration_kit")
    root = Path(path)
    candidate = json.loads((root / "fixtures/candidate.json").read_text())
    chunk = json.loads((root / "fixtures/chunk.json").read_text())
    encoder = User2Encoder(str(ROOT / "models/user2-base"), str(ROOT / "models/manifest.json"), 2, 4)
    segmenter = User2ResumeSegmenter(encoder)
    ids = sorted(candidate["fields"])
    docs = [render_r03(**candidate["fields"][key]) for key in ids]
    assert dict(zip(ids, docs, strict=True)) == candidate["texts"]
    for row in candidate["raw_cases"]:
        assert r03_from_vacancy(row["raw"]) == row["expected"]
    matrix = np.asarray(encoder.encode(docs, "document"), dtype=np.float32)
    lexical = ChunkBM25(docs)
    for row in candidate["queries"]:
        text = row["resume_text"]
        assert encoder.input_length(text, "query") == row["full_token_count"]
        assert encoder.model.tokenize([PREFIX["query"] + text])["input_ids"][0].tolist() == row["token_ids"]
        query = np.asarray(encoder.encode([text], "query")[0], dtype=np.float32)
        cosine, sparse = matrix @ query, lexical.score(text)
        np.testing.assert_allclose(cosine, row["miniature"]["cosine"], atol=1e-4, rtol=0)
        np.testing.assert_allclose(sparse, row["miniature"]["bm25"], atol=1e-12, rtol=0)
        dense_ranks = [ids[i] for i in np.argsort(-cosine, kind="stable")]
        sparse_ranks = [ids[i] for i in np.argsort(-sparse, kind="stable")]
        assert fuse(dense_ranks, sparse_ranks, 100) == list(map(tuple, row["miniature"]["expected"]))
        assert fuse(row["dense_top200"], row["bm25_top200"], 100) == list(map(tuple, row["expected_top100"]))
    for resume_id, row in chunk["resumes"].items():
        text = row["text"]
        windows = segmenter.split(text)
        assert [(w.span_start, w.span_end) for w in windows] == [
            (w["char_start"], w["char_end"]) for w in row["expected_windows"]
        ]
        assert all(w.text == text[w.span_start : w.span_end] for w in windows)
        assert [w.ord for w in windows] == list(range(len(windows)))
        assert windows[-1].span_end == len(text)
        texts = [w.text for w in windows]
        ranker = ChunkRanker(texts, encoder.encode(texts, "document"))
        for case in chunk["queries"]:
            if case["resume_id"] == resume_id:
                req = case["requirement_text"]
                vector = encoder.encode_requirements([req])[0]
                by_id = [w["chunk_id"] for w in row["expected_windows"]]
                assert [(by_id[i], score) for i, score in ranker.rank(req, vector)] == [
                    (hit["chunk_id"], hit["score"]) for hit in case["expected_top3"]
                ]
    unicode_text = " 👩🏽‍💻 Ёж №42 — тест A\u0301. " * 150
    windows = segmenter.split(unicode_text)
    assert windows[0].span_start == 0 and windows[-1].span_end == len(unicode_text)
    assert all(a.span_end >= b.span_start for a, b in pairwise(windows))
    assert all(w.text == unicode_text[w.span_start : w.span_end] for w in windows)
    assert len(segmenter.split("Один 👍🏽")) == 1


@pytest.mark.integration
def test_versioned_bm25_and_filters(make_stand, tmp_path):
    """Check independent Top-200 inputs, zero fill, freshness, reindexing and close."""
    from app.repositories.postgres._mapping import vector_to_text
    from app.repositories.postgres.candidate_index import search_bm25
    from tests.data import vacancy

    source = tmp_path / "retrieval.json"
    source.write_text(json.dumps({"vacancies": [vacancy(n) for n in range(1, 241)]}))

    async def check(c):
        repo = c.repos.vacancies
        db = c.database
        vector = [1.0, *([0.0] * 767)]
        args = vector_to_text(vector)
        async with db.pool.acquire() as conn, conn.transaction():
            model = await conn.fetchval(
                """INSERT INTO ml_model(kind,name,version,artifact_uri,embedding_dim,config)
                VALUES('bi_encoder','retrieval-test','fixture','local',768,'{}') RETURNING id"""
            )
            previous = await conn.fetchval(
                """INSERT INTO ml_model(kind,name,version,artifact_uri,embedding_dim,config)
                VALUES('bi_encoder','archived-test','fixture','local',1024,'{}') RETURNING id"""
            )
            await conn.execute(
                """INSERT INTO vacancy_embedding(vacancy_id,model_id,dim,embedding,content_hash,embedding_input_hash)
                SELECT id,$1,768,$2::text::halfvec,content_hash,embedding_input_hash FROM vacancy""",
                model,
                args,
            )
            await conn.execute(
                """INSERT INTO vacancy_embedding(vacancy_id,model_id,dim,embedding,content_hash,embedding_input_hash)
                SELECT id,$1,1024,$2::text::halfvec,content_hash,embedding_input_hash FROM vacancy LIMIT 1""",
                previous,
                vector_to_text([*vector, *([0.0] * 256)]),
            )
            rows = await conn.fetch("SELECT id,source_id,embedding_input_hash FROM vacancy ORDER BY source_id")
            await conn.execute("UPDATE vacancy SET salary_min=NULL,salary_max=1 WHERE id <> $1", rows[-1]["id"])
            await conn.execute("UPDATE vacancy SET salary_min=NULL,salary_max=1000 WHERE id=$1", rows[-1]["id"])
            docs = [
                (r["id"], r["source_id"], text, r["embedding_input_hash"], document_features(text))
                for i, r in enumerate(rows)
                for text in ["слон слон" if i == 238 else "код" if i < 238 else "слон"]
            ]
            await publish_documents(conn, model, docs)
            await publish_documents(conn, model, docs)
            assert await conn.fetchval("SELECT doc_count FROM candidate_corpus WHERE model_id=$1", model) == 240
            raw = await search_bm25(conn, model, "слон", ["v.is_active"], [])
            assert len(raw) == 200 and [r["source_id"] for r in raw[:2]] == [rows[i]["source_id"] for i in (238, 239)]
            assert raw[-1]["score"] == 0
            oracle = ChunkBM25([d[2] for d in docs]).score("слон")
            np.testing.assert_allclose([r["score"] for r in raw[:2]], oracle[[238, 239]], atol=1e-14)
        active = repo._active
        old = active.bi_id, active.bi_dim, active.hybrid
        active.bi_id, active.bi_dim, active.hybrid = model, 768, True
        try:
            await c.repos.models.index()
            index = await db.pool.fetchval("SELECT pg_get_indexdef(to_regclass($1))", f"ix_vemb_hnsw_m{model}")
            assert "halfvec(768)" in index and "halfvec_cosine_ops" in index
            filtered = await repo.search_candidates(vector, MatchFilters(min_salary=500), 100, query_text="слон")
            assert [r.id for r in filtered] == [docs[-1][1]]
            assert filtered[0].score == 1 / 61
            async with db.pool.acquire() as conn, conn.transaction():
                last_id, last_source, _, _, _ = docs[-1]
                changed_hash = bytes(32)
                await conn.execute("UPDATE vacancy SET embedding_input_hash=$2 WHERE id=$1", last_id, changed_hash)
                stale = await search_bm25(conn, model, "слон", ["v.is_active", "v.salary_max > 1"], [])
                assert not stale
                await conn.execute(
                    "UPDATE vacancy_embedding SET embedding_input_hash=$3 WHERE model_id=$1 AND vacancy_id=$2",
                    model,
                    last_id,
                    changed_hash,
                )
                await publish_documents(
                    conn, model, [(last_id, last_source, "кит кит кит", changed_hash, document_features("кит кит кит"))]
                )
                changed = await search_bm25(conn, model, "кит", ["v.is_active"], [])
                assert changed[0]["source_id"] == last_source and changed[0]["score"] > 0
                assert await conn.fetchval("SELECT total_length FROM candidate_corpus WHERE model_id=$1", model) == 243
                await conn.execute("UPDATE vacancy SET is_active=false,closed_at=now() WHERE id=$1", last_id)
                assert await conn.fetchval("SELECT doc_count FROM candidate_corpus WHERE model_id=$1", model) == 239
                assert await conn.fetchval("SELECT count(*) FROM candidate_posting WHERE vacancy_id=$1", last_id) == 0
            assert not await repo.search_candidates(vector, MatchFilters(min_salary=500), 100, query_text="кит")
            assert (
                await db.pool.fetchval(
                    "SELECT vector_dims(embedding) FROM vacancy_embedding WHERE model_id=$1", previous
                )
                == 1024
            )
        finally:
            active.bi_id, active.bi_dim, active.hybrid = old

    with make_stand(overrides={"initial_vacancies_path": str(source)}) as stand:
        stand.client.portal.call(check, stand.app.state.container)


@pytest.mark.integration
def test_api_can_wait_for_first_manual_collection(make_stand, tmp_path):
    overrides = {
        "collector_source": "api",
        "collector_bootstrap_api": False,
        "initial_vacancies_path": str(tmp_path / "does-not-exist.json"),
    }
    with make_stand(overrides=overrides) as stand:
        assert stand.client.get("/api/v1/status").json()["matching_ready"] is True
        assert stand.sql("SELECT count(*) FROM vacancy") == 0
        assert stand.sql("SELECT count(*) FROM ingestion_run") == 0
        stand.sql("UPDATE pipeline_state SET phase='reference'", method="execute")
    with make_stand(overrides=overrides) as restarted:
        assert restarted.client.get("/api/v1/status").json()["phase"] == "ready"
        assert restarted.sql("SELECT count(*) FROM ingestion_run") == 0


@pytest.mark.unit
def test_pdf_page_limit_is_reported():
    import io

    from pypdf import PdfWriter

    from app.documents.extract import MAX_PDF_PAGES, extract_pdf
    from app.services.errors import FileUnreadableError

    writer = PdfWriter()
    for _ in range(MAX_PDF_PAGES + 1):
        writer.add_blank_page(width=100, height=100)
    output = io.BytesIO()
    writer.write(output)
    with pytest.raises(FileUnreadableError, match=str(MAX_PDF_PAGES)):
        extract_pdf(output.getvalue())
