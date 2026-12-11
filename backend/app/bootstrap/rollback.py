"""Atomic rollback of a staged NER-only transition with an unchanged source snapshot."""

from __future__ import annotations

from app.bootstrap.rebuild import SOURCE_REVISION, invalidate_matching
from app.db.database import Database


async def rollback(db: Database, target: str) -> None:
    """Restore the known previous registry and analysis after checking all source revisions."""
    async with db.pool.acquire() as conn, conn.transaction():
        await conn.execute("LOCK TABLE vacancy IN SHARE ROW EXCLUSIVE MODE")
        current = await conn.fetchval("SELECT pipeline_id FROM pipeline_state FOR UPDATE")
        job = "rebuild:" + (current or "")
        metadata = await conn.fetchval("SELECT metadata FROM processing_job WHERE id=$1 AND status='success'", job)
        if not metadata or metadata.get("previous_pipeline") != target:
            raise RuntimeError("Указанный pipeline не является предыдущим подтверждённым pipeline")
        previous_ids = metadata["previous_models"]
        models = {r["kind"]: r["id"] for r in await conn.fetch("SELECT kind,id FROM ml_model WHERE status='active'")}
        if not all(previous_ids.get(kind) == models.get(kind) for kind in ("bi_encoder", "cross_encoder")):
            raise RuntimeError("Для rollback после смены encoder используйте предыдущий образ и пересчёт")
        if "ner" not in previous_ids or "bi_encoder" not in previous_ids:
            raise RuntimeError("Неполный реестр предыдущего pipeline")
        missing = await conn.fetchval(
            f"""SELECT count(*) FROM vacancy v
            LEFT JOIN staged_vacancy s ON s.vacancy_id=v.id AND s.job_id=$1
                AND s.source_revision={SOURCE_REVISION} AND s.analysis ? 'previous'
            LEFT JOIN vacancy_embedding e ON e.vacancy_id=v.id AND e.model_id=$2
            WHERE s.vacancy_id IS NULL OR (v.is_active AND NOT coalesce(
                CASE WHEN s.analysis#>>'{{previous,embedding_hash}}' IS NULL
                    THEN e.content_hash=s.content_hash
                    ELSE e.embedding_input_hash=decode(s.analysis#>>'{{previous,embedding_hash}}','hex') END,
                false))""",  # noqa: S608
            job,
            previous_ids["bi_encoder"],
        )
        if missing:
            raise RuntimeError(
                f"Изменились данные или векторы {missing} вакансий. "
                "Нужен штатный пересчёт предыдущей версии на текущем снимке БД"
            )
        await conn.execute(
            """UPDATE vacancy v SET content_hash=s.content_hash,
            model_version=s.analysis#>>'{previous,version}', requirements=s.analysis#>>'{previous,requirements}',
            duties=s.analysis#>>'{previous,duties}',
            embedding_input_hash=decode(s.analysis#>>'{previous,embedding_hash}','hex')
            FROM staged_vacancy s WHERE s.job_id=$1 AND s.vacancy_id=v.id""",
            job,
        )
        await conn.execute("UPDATE ml_model SET status='archived' WHERE status='active' AND id=$1", models["ner"])
        await conn.execute("UPDATE ml_model SET status='active' WHERE id=$1", previous_ids["ner"])
        await invalidate_matching(conn)
        await conn.execute(
            "UPDATE pipeline_state SET pipeline_id=$1,phase='ready',error=NULL,updated_at=now()",
            target,
        )
