"""Operator-controlled N13 plan, resumable preparation and atomic activation."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from app.bootstrap.rebuild import (
    SOURCE_REVISION,
    activate_ce_only,
    apply_staged,
    rebuild,
    require_complete,
    stage_resumes,
)
from app.bootstrap.rollback import rollback
from app.bootstrap.service import BOOTSTRAP_LOCK
from app.collector.controller import COLLECTION_LOCK
from app.collector.normalizer import InvalidVacancyError, normalize
from app.config import Settings
from app.container import build_container
from app.db.database import Database
from app.db.migrate import require_migrated
from app.ml.factory import model_specs
from app.ml.ner_manifest import MANIFEST, read_json


async def plan(db: Database, target: str | None = None) -> dict[str, Any]:
    """Report source coverage and staged freshness without mutating the DB."""
    row = await db.pool.fetchrow(
        f"""SELECT count(*) AS vacancies,count(*) FILTER (WHERE v.is_active) AS active_vacancies,
        count(*) FILTER (WHERE v.raw_payload IS NULL OR v.raw_payload='{{}}'::jsonb) AS missing_raw,
        count(*) FILTER (WHERE s.content_hash=v.content_hash AND s.source_revision={SOURCE_REVISION}) AS staged_current,
        count(*) FILTER (WHERE s.vacancy_id IS NOT NULL AND
            (s.content_hash IS DISTINCT FROM v.content_hash OR s.source_revision IS DISTINCT FROM {SOURCE_REVISION}))
            AS staged_stale
        FROM vacancy v LEFT JOIN staged_vacancy s ON s.vacancy_id=v.id AND s.job_id=$1""",  # noqa: S608
        "rebuild:" + target if target else None,
    )
    state = await db.pool.fetchrow("SELECT pipeline_id,phase,initial_complete FROM pipeline_state")
    return {"target": target, **dict(state), **dict(row)}


async def list_invalid_raw(conn: Any, timezone: str) -> None:
    """Stream source IDs requiring re-import without printing source payloads."""
    seen: set[str] = set()
    async with conn.transaction(readonly=True):
        async for row in conn.cursor("SELECT source_id,raw_payload FROM vacancy ORDER BY id", prefetch=32):
            try:
                norm = normalize(row["raw_payload"] or {}, seen, timezone)
                if norm.id != row["source_id"]:
                    raise InvalidVacancyError("ID в raw_payload отличается от ID вакансии")
            except InvalidVacancyError:
                print(json.dumps({"invalid_source_id": row["source_id"]}, ensure_ascii=False))


async def run(args: argparse.Namespace, settings: Settings) -> None:
    """Prepare or publish with the same components as the application."""
    if not settings.database_url:
        raise ValueError("DATABASE_URL не задан")
    db = Database(settings.database_url, min_size=1, max_size=max(4, settings.db_pool_max))
    await db.connect()
    container = None
    try:
        async with db.pool.acquire() as conn:
            await require_migrated(conn)
            if args.action == "plan":
                print(json.dumps(await plan(db, args.pipeline_id), ensure_ascii=False))
                if args.list_invalid_raw:
                    await list_invalid_raw(conn, settings.app_timezone)
                return
            if not await conn.fetchval("SELECT pg_try_advisory_lock($1)", BOOTSTRAP_LOCK):
                raise RuntimeError("Уже выполняется подготовка pipeline")
            collection_locked = False
            try:
                if args.action != "backfill":
                    collection_locked = await conn.fetchval("SELECT pg_try_advisory_lock($1)", COLLECTION_LOCK)
                    if not collection_locked:
                        raise RuntimeError("Дождитесь завершения активного сбора перед переключением pipeline")
                if args.action == "rollback":
                    await rollback(db, args.pipeline_id)
                    print(json.dumps(await plan(db, args.pipeline_id), ensure_ascii=False))
                    return
                container = await asyncio.to_thread(build_container, settings, db)
                current = await plan(db, container.pipeline_id)
                if not current["vacancies"]:
                    raise RuntimeError("Пустую БД инициализирует обычный запуск backend")
                previous = await container.repos.models.stage(model_specs(container.ml, settings))
                if args.action == "activate-ce":
                    reused = await activate_ce_only(container, previous)
                    print(json.dumps({**await plan(db, container.pipeline_id), "reused": reused}, ensure_ascii=False))
                    return
                if args.action == "backfill":
                    job = await rebuild(container, container.pipeline_id, args.limit)
                    if args.reference:
                        await container.monitoring.prepare_reference(job)
                    print(json.dumps(await plan(db, container.pipeline_id), ensure_ascii=False))
                    return
                active_ner = await conn.fetchval("SELECT id FROM ml_model WHERE kind='ner' AND status='active'")
                if active_ner != container.repos.models._active.ner_id:
                    if args.parity_report is None:
                        raise ValueError("Для смены NER передайте --parity-report от verify_ner")
                    report = read_json(args.parity_report)
                    model = Path(settings.ml_ner_path)
                    if (
                        report.get("passed") is not True
                        or report.get("version") != container.ml.extractor.version
                        or report.get("documents") != 158
                        or report.get("mismatches") != 0
                        or report.get("validation_sha256") != read_json(model / MANIFEST)["validation_sha256"]
                    ):
                        raise ValueError("Для активации нужен успешный отчёт verify_ner для этой версии N13")
                job = "rebuild:" + container.pipeline_id
                await require_complete(conn, container, job)
                await stage_resumes(container)
                await container.monitoring.prepare_reference(job)
                await apply_staged(container, job, container.pipeline_id)
                print(json.dumps(await plan(db, container.pipeline_id), ensure_ascii=False))
            finally:
                if collection_locked:
                    await conn.execute("SELECT pg_advisory_unlock($1)", COLLECTION_LOCK)
                await conn.execute("SELECT pg_advisory_unlock($1)", BOOTSTRAP_LOCK)
    finally:
        if container is not None:
            container.ml._executor.shutdown(wait=True)
            close = getattr(container.ml.extractor, "close", None)
            if close is not None:
                close()
        await db.close()


def main() -> None:
    """CLI entry point. Backfill and activation require individual operator invocations."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    planner = modes.add_parser("plan")
    planner.add_argument("--pipeline-id")
    planner.add_argument("--list-invalid-raw", action="store_true")
    backfill = modes.add_parser("backfill")
    backfill.add_argument("--limit", type=int)
    backfill.add_argument("--reference", action="store_true", help="Also prepare monitoring reference features")
    modes.add_parser("activate").add_argument("--parity-report", type=Path, help="Required when changing active NER")
    modes.add_parser("activate-ce", help="Activate only the scorer on a ready compatible corpus")
    modes.add_parser("rollback").add_argument("--pipeline-id", required=True)
    args = parser.parse_args()
    if args.action == "backfill" and args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run(args, Settings()))


if __name__ == "__main__":
    main()
