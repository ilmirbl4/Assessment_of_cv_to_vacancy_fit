"""Prepare changed analysis separately and switch the corpus atomically."""

from __future__ import annotations

import logging
from itertools import batched
from typing import Any

from app.collector.normalizer import InvalidVacancyError, normalize
from app.ml.e4 import E4CoverageEngine
from app.ml.vacancy_text import content_hash as legacy_content_hash
from app.repositories.postgres.candidate_index import document_features, publish_documents
from app.repositories.postgres.requirement_rows import (
    INSERT_COLUMNS,
    RECORD_COLUMNS,
    SELECT_COLUMNS,
    serialize_occurrences,
)
from app.services.requirement_vectors import REQUIREMENT_BATCH_SIZE, store_requirement_batch

log = logging.getLogger(__name__)
BATCH_SIZE = 32
# Both the normalized fingerprint and the original source revision protect against
# old writers that do not yet include skills in vacancy.content_hash.
SOURCE_REVISION = "sha256(convert_to(jsonb_build_array(v.is_active,v.raw_payload)::text,'UTF8'))"


async def rebuild(container: Any, pid: str, limit: int | None = None) -> str:
    """Stage an optional bounded number of new analyses; durable rows are the resume checkpoint."""
    db, ml, engine = container.database, container.ml, container.analysis
    ids = container.repos.models._active
    job = "rebuild:" + pid
    total = await db.pool.fetchval("SELECT count(*) FROM vacancy")
    await db.pool.execute(
        """INSERT INTO processing_job(id,kind,total) VALUES($1,'rebuild',$2)
        ON CONFLICT(id) DO UPDATE SET total=excluded.total,status='running',updated_at=now()""",
        job,
        total,
    )
    cursor = prepared = 0
    while limit is None or prepared < limit:
        rows = await db.pool.fetch(
            f"""SELECT v.id,v.source_id,v.is_active,v.content_hash,v.raw_payload,{SOURCE_REVISION} AS source_revision,
                v.model_version,v.requirements,v.duties,v.embedding_input_hash AS previous_embedding_key,
                e.embedding_input_hash AS vector_key,e.content_hash AS legacy_vector_key
            FROM vacancy v
            LEFT JOIN staged_vacancy s ON s.vacancy_id=v.id AND s.job_id=$4
            LEFT JOIN vacancy_embedding e ON e.vacancy_id=v.id AND e.model_id=$2 AND e.dim=$6
            LEFT JOIN vacancy_analysis a ON a.vacancy_id=v.id AND a.pipeline_id=$3 AND a.ner_id=$7 AND a.bi_id=$2
            WHERE v.id>$1
                AND NOT coalesce(s.content_hash=v.content_hash AND s.source_revision={SOURCE_REVISION},false)
                AND NOT coalesce(v.model_version=$3 AND a.content_hash=v.content_hash
                    AND (NOT v.is_active OR (e.embedding_input_hash=v.embedding_input_hash AND (NOT $8 OR EXISTS (
                        SELECT FROM candidate_document d WHERE d.vacancy_id=v.id AND d.model_id=$2
                        AND d.input_hash=v.embedding_input_hash
                    )))),false)
            ORDER BY v.id LIMIT $5""",  # noqa: S608
            cursor,
            ids.bi_id,
            ml.vacancy_model_version,
            job,
            BATCH_SIZE if limit is None else min(BATCH_SIZE, limit - prepared),
            ids.bi_dim,
            ids.ner_id,
            ml.hybrid_retrieval,
        )
        if not rows:
            break
        norms = []
        legacy_keys = {}
        for row in rows:
            try:
                norm = normalize(
                    row["raw_payload"] or {}, timezone=container.settings.app_timezone, use_r03=ml.hybrid_retrieval
                )
                if norm.id != row["source_id"]:
                    raise InvalidVacancyError("ID в raw_payload отличается от ID вакансии")
            except InvalidVacancyError as exc:
                log.error("Backfill: нужен корректный raw_payload для source_id=%s", row["source_id"])
                raise ValueError(f"Backfill: некорректный raw_payload для {row['source_id']}") from exc
            norms.append(norm)
            legacy_keys[norm.id] = legacy_content_hash(norm.title, norm.requirements, norm.duties)
        requirements = await engine.requirements(norms)
        vectors = await engine.embeddings(
            [
                v
                for row, v in zip(rows, norms, strict=True)
                if row["is_active"]
                and not (
                    row["vector_key"] == v.embedding_input_hash
                    or (not ml.hybrid_retrieval and row["legacy_vector_key"] == legacy_keys[v.id])
                )
            ]
        )
        await store_missing_groups(container, requirements)
        staged = []
        for row, v in zip(rows, norms, strict=True):
            inp = v.ner_input
            analysis = {
                "hash": v.content_hash.hex(),
                "requirements_text": v.requirements,
                "duties_text": v.duties,
                "embedding_hash": v.embedding_input_hash.hex(),
                "legacy_hash": legacy_keys[v.id].hex(),
                "ner_input": [inp.requirements_raw, inp.skills_raw] if ids.ner_runtime_version else None,
                "ner_hash": inp.digest.hex() if ids.ner_runtime_version and not inp.empty else None,
                "requirements": serialize_occurrences(requirements[v.id]),
                "previous": {
                    "version": row["model_version"],
                    "requirements": row["requirements"],
                    "duties": row["duties"],
                    "embedding_hash": row["previous_embedding_key"].hex() if row["previous_embedding_key"] else None,
                },
            }
            if v.retrieval_text is not None and row["is_active"]:
                analysis["r03"] = v.retrieval_text
                analysis["terms"] = document_features(v.retrieval_text)
            if v.id in vectors:
                analysis["embedding"] = list(vectors[v.id])
            staged.append((job, row["id"], row["content_hash"], analysis, row["source_revision"]))
        cursor = rows[-1]["id"]
        prepared += len(rows)
        async with db.pool.acquire() as conn, conn.transaction():
            await conn.executemany(
                """INSERT INTO staged_vacancy(job_id,vacancy_id,content_hash,analysis,source_revision)
                VALUES($1,$2,$3,$4,$5) ON CONFLICT(job_id,vacancy_id) DO UPDATE
                SET content_hash=excluded.content_hash,analysis=excluded.analysis,
                    source_revision=excluded.source_revision""",
                staged,
            )
            await conn.execute("UPDATE processing_job SET cursor=$2,updated_at=now() WHERE id=$1", job, cursor)
    log.info("Vacancy backfill: job=%s prepared_this_run=%s", job, prepared)
    return job


async def store_missing_groups(container: Any, groups: Any) -> None:
    """Reuse the existing requirement gate and embedding caches for logical representatives."""
    repo = container.repos.vacancies
    ml = container.ml
    if isinstance(ml.scorer, E4CoverageEngine):
        scorable = list(dict.fromkeys(r.text for reqs in groups.values() for r in reqs if r.should_score))
        gate_ver = ml.scorer.gate.version
        decisions = await repo.get_gate_decisions(gate_ver, scorable)
        missing_gate = [t for t in scorable if t not in decisions]
        if missing_gate:
            fresh_gate = await ml.run(ml.scorer.gate.score_many, missing_gate)
            await repo.save_gate_decisions(gate_ver, fresh_gate)
            decisions.update(fresh_gate)
        texts = [t for t in scorable if decisions[t][1]]
    else:
        texts = list(dict.fromkeys(r.text for reqs in groups.values() for r in reqs))
    missing = await repo.missing_requirement_vectors(texts)
    for batch in batched(missing, REQUIREMENT_BATCH_SIZE):
        await store_requirement_batch(ml, repo, batch)


async def stage_resumes(container: Any) -> None:
    """Prepare resume analysis only for a changed resume pipeline."""
    db = container.database
    current = container.ml.resume_model_version
    async with db.pool.acquire() as conn, conn.transaction():
        async for row in conn.cursor(
            """SELECT r.id,r.text FROM resume r WHERE r.status='ready' AND r.model_version IS DISTINCT FROM $1
            AND NOT EXISTS (SELECT FROM resume_analysis a WHERE a.resume_id=r.id AND a.pipeline_id=$1)""",
            current,
            prefetch=32,
        ):
            await container.resumes.stage_analysis(row["id"], row["text"])


async def require_complete(conn: Any, container: Any, job: str) -> None:
    """Check that every vacancy has a fresh analysis or a current staged result."""
    ml, ids = container.ml, container.repos.models._active
    missing = await conn.fetchval(
        f"""SELECT count(*) FROM vacancy v
        LEFT JOIN staged_vacancy s ON s.job_id=$1 AND s.vacancy_id=v.id
            AND s.content_hash=v.content_hash AND s.source_revision={SOURCE_REVISION}
            AND s.analysis ? 'requirements'
        LEFT JOIN vacancy_analysis a ON a.vacancy_id=v.id AND a.pipeline_id=$2 AND a.ner_id=$3 AND a.bi_id=$4
        LEFT JOIN vacancy_embedding e ON e.vacancy_id=v.id AND e.model_id=$4 AND e.dim=$5
        WHERE s.vacancy_id IS NULL AND NOT coalesce(v.model_version=$2 AND a.content_hash=v.content_hash
            AND (NOT v.is_active OR e.embedding_input_hash=v.embedding_input_hash),false)""",  # noqa: S608
        job,
        ml.vacancy_model_version,
        ids.ner_id,
        ids.bi_id,
        ids.bi_dim,
    )
    if missing:
        raise RuntimeError(f"Не готовы или изменились анализы {missing} вакансий; повторите backfill")


async def apply_staged(container: Any, job: str, pid: str) -> None:
    """Publish only a complete, current corpus in the existing model-registry transaction."""
    db, ml, registry = container.database, container.ml, container.repos.models
    ids = registry._active
    async with db.pool.acquire() as conn, conn.transaction():
        await conn.execute("LOCK TABLE vacancy IN SHARE ROW EXCLUSIVE MODE")
        await require_complete(conn, container, job)
        await conn.execute(
            f"""INSERT INTO vacancy_embedding(vacancy_id,model_id,dim,embedding,content_hash,embedding_input_hash)
            SELECT s.vacancy_id,$2,$3,(s.analysis->>'embedding')::halfvec,
                decode(s.analysis->>'legacy_hash','hex'),decode(s.analysis->>'embedding_hash','hex')
            FROM staged_vacancy s JOIN vacancy v ON v.id=s.vacancy_id
            WHERE s.job_id=$1 AND s.content_hash=v.content_hash AND s.source_revision={SOURCE_REVISION}
                AND v.is_active AND s.analysis ? 'embedding'
            ON CONFLICT(vacancy_id,model_id) DO UPDATE SET dim=excluded.dim,embedding=excluded.embedding,
                content_hash=excluded.content_hash,embedding_input_hash=excluded.embedding_input_hash""",  # noqa: S608
            job,
            ids.bi_id,
            ids.bi_dim,
        )
        await conn.execute(
            f"""UPDATE vacancy_embedding e SET embedding_input_hash=decode(s.analysis->>'embedding_hash','hex')
            FROM staged_vacancy s JOIN vacancy v ON v.id=s.vacancy_id
            WHERE s.job_id=$1 AND s.content_hash=v.content_hash AND s.source_revision={SOURCE_REVISION}
                AND e.vacancy_id=v.id AND e.model_id=$2
                AND e.embedding_input_hash IS DISTINCT FROM decode(s.analysis->>'embedding_hash','hex')
                AND NOT $3 AND e.content_hash=decode(s.analysis->>'legacy_hash','hex')""",  # noqa: S608
            job,
            ids.bi_id,
            ml.hybrid_retrieval,
        )
        await conn.execute(
            f"""DELETE FROM vacancy_requirement r USING staged_vacancy s JOIN vacancy v ON v.id=s.vacancy_id
            WHERE s.job_id=$1 AND s.content_hash=v.content_hash AND s.source_revision={SOURCE_REVISION}
                AND r.vacancy_id=v.id AND r.extractor_model_id=$2""",  # noqa: S608
            job,
            ids.ner_id,
        )
        await conn.execute(
            f"""INSERT INTO vacancy_requirement({INSERT_COLUMNS})
            SELECT s.vacancy_id,$2,{SELECT_COLUMNS}
            FROM staged_vacancy s JOIN vacancy v ON v.id=s.vacancy_id
            CROSS JOIN LATERAL jsonb_to_recordset(s.analysis->'requirements') AS r({RECORD_COLUMNS})
            WHERE s.job_id=$1 AND s.content_hash=v.content_hash AND s.source_revision={SOURCE_REVISION}""",  # noqa: S608
            job,
            ids.ner_id,
        )
        await conn.execute(
            f"""INSERT INTO vacancy_analysis(vacancy_id,pipeline_id,content_hash,ner_id,bi_id,
                ner_input_hash,ner_runtime_version,ner_input,embedding_input_hash)
            SELECT s.vacancy_id,$2,decode(s.analysis->>'hash','hex'),$3,$4,
                decode(s.analysis->>'ner_hash','hex'),$5,nullif(s.analysis->'ner_input','null'::jsonb),
                decode(s.analysis->>'embedding_hash','hex')
            FROM staged_vacancy s JOIN vacancy v ON v.id=s.vacancy_id
            WHERE s.job_id=$1 AND s.content_hash=v.content_hash AND s.source_revision={SOURCE_REVISION}
            ON CONFLICT(vacancy_id,pipeline_id) DO UPDATE SET content_hash=excluded.content_hash,
                ner_input_hash=excluded.ner_input_hash,ner_runtime_version=excluded.ner_runtime_version,
                ner_input=excluded.ner_input,embedding_input_hash=excluded.embedding_input_hash""",  # noqa: S608
            job,
            ml.vacancy_model_version,
            ids.ner_id,
            ids.bi_id,
            ids.ner_runtime_version,
        )
        await conn.execute(
            f"""UPDATE vacancy v SET requirements=s.analysis->>'requirements_text',duties=s.analysis->>'duties_text',
            content_hash=decode(s.analysis->>'hash','hex'),embedding_input_hash=decode(s.analysis->>'embedding_hash','hex'),
            model_version=$2
            FROM staged_vacancy s WHERE s.job_id=$1 AND v.id=s.vacancy_id
                AND s.content_hash=v.content_hash AND s.source_revision={SOURCE_REVISION}""",  # noqa: S608
            job,
            ml.vacancy_model_version,
        )
        if ml.hybrid_retrieval:
            cursor = 0
            while rows := await conn.fetch(
                """SELECT v.id,v.source_id,v.embedding_input_hash,s.analysis->>'r03' AS r03,
                    s.analysis->'terms' AS terms
                FROM staged_vacancy s JOIN vacancy v ON v.id=s.vacancy_id
                WHERE s.job_id=$1 AND v.id>$2 AND v.is_active AND s.analysis ? 'r03'
                    AND v.embedding_input_hash=decode(s.analysis->>'embedding_hash','hex')
                ORDER BY v.id LIMIT $3""",
                job,
                cursor,
                BATCH_SIZE,
            ):
                await publish_documents(
                    conn,
                    ids.bi_id,
                    [(r["id"], r["source_id"], r["r03"], r["embedding_input_hash"], r["terms"]) for r in rows],
                )
                cursor = rows[-1]["id"]
            missing_lexical = await conn.fetchval(
                """SELECT count(*) FROM vacancy v WHERE v.is_active AND NOT EXISTS
                (SELECT FROM candidate_document d WHERE d.vacancy_id=v.id AND d.model_id=$1
                    AND d.input_hash=v.embedding_input_hash)""",
                ids.bi_id,
            )
            if missing_lexical:
                raise RuntimeError(f"Не готов индекс BM25 для {missing_lexical} вакансий")
        missing = await conn.fetchval(
            """SELECT count(*) FROM vacancy v WHERE v.is_active AND NOT EXISTS
            (SELECT FROM vacancy_embedding e WHERE e.vacancy_id=v.id AND e.model_id=$1
                AND e.embedding_input_hash=v.embedding_input_hash AND e.dim=$2)""",
            ids.bi_id,
            ids.bi_dim,
        )
        if missing:
            raise RuntimeError(f"Не готовы векторы {missing} вакансий")
        from app.domain.models import ResumeFragment

        resume_rows = await conn.fetch(
            """SELECT r.id,a.fragments FROM resume r JOIN resume_analysis a ON a.resume_id=r.id
            WHERE a.pipeline_id=$1 AND r.model_version IS DISTINCT FROM a.pipeline_id""",
            ml.resume_model_version,
        )
        for row in resume_rows:
            await conn.execute("DELETE FROM resume_fragment WHERE resume_id=$1", row["id"])
            await container.repos.resumes._insert_fragments(
                conn,
                row["id"],
                [ResumeFragment(f["ord"], f["text"], f["span_start"], f["span_end"]) for f in row["fragments"]],
            )
        await conn.execute(
            """UPDATE resume r SET embedding=a.embedding,embedding_model_id=a.model_id,
            embedding_dim=a.dim,model_version=a.pipeline_id FROM resume_analysis a
            WHERE a.resume_id=r.id AND a.pipeline_id=$1""",
            ml.resume_model_version,
        )
        previous = await conn.fetchval("SELECT pipeline_id FROM pipeline_state")
        if previous != pid:
            behind = await conn.fetchval(
                "SELECT coalesce(jsonb_object_agg(kind,id),'{}'::jsonb) FROM ml_model WHERE status='active'"
            )
            await conn.execute(
                """UPDATE processing_job SET metadata=metadata || jsonb_build_object(
                    'previous_pipeline',$2::text,'previous_models',$3::jsonb) WHERE id=$1""",
                job,
                previous,
                behind,
            )
            await invalidate_matching(conn)
        await registry.ensure_index(conn)
        await registry.commit(conn)
        await conn.execute("UPDATE processing_job SET status='success',updated_at=now() WHERE id=$1", job)
        await conn.execute(
            "UPDATE pipeline_state SET pipeline_id=$1,phase='ready',progress=total,error=NULL,updated_at=now()", pid
        )


async def activate_ce_only(container: Any, previous: dict[str, int]) -> dict[str, int]:
    """Activate a changed scorer after checking existing analysis and index identities."""
    db, ids = container.database, container.repos.models._active
    registry = container.repos.models
    if previous.get("ner") != ids.ner_id or previous.get("bi_encoder") != ids.bi_id:
        raise RuntimeError("Активация только CE требует прежних моделей GLiNER и USER2")
    async with db.pool.acquire() as conn, conn.transaction():
        await conn.execute("LOCK TABLE vacancy IN SHARE ROW EXCLUSIVE MODE")
        state = await conn.fetchrow("SELECT pipeline_id,phase,initial_complete FROM pipeline_state FOR UPDATE")
        if not state or state["phase"] != "ready" or not state["initial_complete"]:
            raise RuntimeError("Завершите подготовку каталога до смены CE")
        await require_complete(conn, container, "ce-only-verification")
        bad_resumes = await conn.fetchval(
            """SELECT count(*) FROM resume r WHERE r.status='ready' AND (
                r.model_version IS DISTINCT FROM $1 OR NOT EXISTS (
                    SELECT FROM resume_analysis a WHERE a.resume_id=r.id AND a.pipeline_id=$1
                        AND a.model_id=$2 AND a.dim=$3
                )
            )""",
            container.ml.resume_model_version,
            ids.bi_id,
            ids.bi_dim,
        )
        if bad_resumes:
            raise RuntimeError(f"Несовместимый анализ у {bad_resumes} готовых резюме")
        if ids.hybrid:
            missing = await conn.fetchval(
                """SELECT count(*) FROM vacancy v WHERE v.is_active AND NOT EXISTS (
                    SELECT FROM candidate_document d WHERE d.vacancy_id=v.id AND d.model_id=$1
                        AND d.input_hash=v.embedding_input_hash
                )""",
                ids.bi_id,
            )
            if missing:
                raise RuntimeError(f"Отсутствует актуальный BM25 для {missing} вакансий")
        index = await conn.fetchval(
            "SELECT indisvalid AND indisready FROM pg_index WHERE indexrelid=to_regclass($1)",
            f"ix_vemb_hnsw_m{ids.bi_id}",
        )
        if index is not True:
            raise RuntimeError("Индекс HNSW активного энкодера недоступен")
        reused = dict(
            await conn.fetchrow(
                """SELECT (SELECT count(*) FROM vacancy_analysis WHERE pipeline_id=$1) AS vacancy_analysis,
                (SELECT count(*) FROM vacancy_embedding WHERE model_id=$2) AS vacancy_embeddings,
                (SELECT count(*) FROM requirement_embedding WHERE model_id=$2) AS requirement_embeddings,
                (SELECT count(*) FROM resume_analysis WHERE pipeline_id=$3) AS resumes""",
                container.ml.vacancy_model_version,
                ids.bi_id,
                container.ml.resume_model_version,
            )
        )
        if state["pipeline_id"] != container.pipeline_id:
            # Current recommendations are dependent on the scorer. Scalar coverage
            # and cache records stay isolated by their old model/pipeline IDs.
            await conn.execute("DELETE FROM recommendation_set")
            await registry.commit(conn)
            await conn.execute(
                "UPDATE pipeline_state SET pipeline_id=$1,error=NULL,updated_at=now()", container.pipeline_id
            )
    log.info("Scorer activation: reused=%s recomputed_ner=0 recomputed_embeddings=0", reused)
    return reused


async def invalidate_matching(conn: Any) -> None:
    """Coverage and recommendation entries are bound to the previously active pipeline."""
    await conn.execute("DELETE FROM recommendation_set")
    await conn.execute("DELETE FROM requirement_coverage")
    # match_cache is keyed by the complete pipeline and may be reused on a safe
    # rollback only if its input is current. Clearing here also bounds old entries.
    await conn.execute("DELETE FROM match_cache")
