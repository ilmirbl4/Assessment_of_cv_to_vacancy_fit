"""Вакансии, требования и векторы на PostgreSQL."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import asyncpg

from app.db.database import Database
from app.domain.models import (
    Embedding,
    Employer,
    IngestState,
    MatchFilters,
    SourceField,
    UpsertResult,
    Vacancy,
    VacancyCandidate,
    VacancyRequirement,
)
from app.domain.ner_input import NerInput
from app.ml.artifacts import fingerprint
from app.ml.e4 import gate_text_hash
from app.ml.retrieval import CANDIDATE_COSINE_THRESHOLD, CANDIDATE_DEPTH, CANDIDATE_LIMIT, fuse
from app.ml.vacancy_text import content_hash as legacy_content_hash
from app.reference import Option, normalize_label
from app.repositories.errors import ConcurrentVacancyUpdateError
from app.repositories.postgres._mapping import NO_REGION, sanitize, sql_template, vector_from_text, vector_to_text
from app.repositories.postgres.candidate_index import document_features, publish_documents, search_bm25
from app.repositories.postgres.registry import ActiveModels
from app.repositories.postgres.requirement_rows import (
    INSERT_COLUMNS,
    RECORD_COLUMNS,
    SELECT_COLUMNS,
    group_rows,
    serialize_occurrences,
)

log = logging.getLogger("app.repositories.postgres.vacancies")

# (колонка, тип элемента массива, выражение в SELECT; ``{}`` — имя колонки t).
_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("source_id", "text", "{}"),
    ("company_id", "bigint", "{}"),
    ("region_code", "varchar", "{}"),
    ("category_id", "integer", "{}"),
    ("employment_code", "text", "{}"),
    ("schedule_code", "text", "{}"),
    ("experience_code", "text", "{}"),
    ("education", "text", "{}::education_level"),
    ("title", "text", "{}"),
    ("requirements", "text", "{}"),
    ("duties", "text", "{}"),
    ("qualification", "text", "{}"),
    ("experience_years", "smallint", "{}"),
    ("salary_min", "integer", "{}"),
    ("salary_max", "integer", "{}"),
    ("vacancy_url", "text", "{}"),
    ("published_at", "date", "{}"),
    ("source_modified_at", "timestamptz", "{}"),
    ("first_seen_at", "timestamptz", "{}"),
    ("last_seen_at", "timestamptz", "{}"),
    ("updated_at", "timestamptz", "{}"),
    ("is_active", "boolean", "{}"),
    ("closed_at", "timestamptz", "{}"),
    ("content_hash", "bytea", "{}"),
    ("embedding_input_hash", "bytea", "{}"),
    ("raw_payload", "text", "{}::jsonb"),
    ("source_fields", "text", "{}::jsonb"),
    ("model_version", "text", "{}"),
    ("last_ingestion_id", "uuid", "{}"),
)
_COL_NAMES = [c[0] for c in _COLUMNS]
_UNNEST = ", ".join(f"${i}::{t}[]" for i, (_, t, _) in enumerate(_COLUMNS, start=1))
_SELECT = ", ".join(expr.format(f"t.{name}") for name, _, expr in _COLUMNS)
_NAMES = ", ".join(_COL_NAMES)
_INSERT_SQL = sql_template(
    "INSERT INTO vacancy ({names}) SELECT {select} FROM unnest({unnest}) AS t({names}) "
    "ORDER BY t.source_id RETURNING id, source_id",
    names=_NAMES,
    select=_SELECT,
    unnest=_UNNEST,
)
_UPDATE_SQL = sql_template(
    "UPDATE vacancy v SET {assign} FROM (SELECT {select} FROM unnest({unnest}) AS t({names})) s "
    "WHERE v.source_id = s.source_id RETURNING v.id, v.source_id",
    assign=", ".join(f"{name} = s.{name}" for name in _COL_NAMES if name not in ("source_id", "first_seen_at")),
    select=_SELECT,
    unnest=_UNNEST,
    names=_NAMES,
)


@dataclass(slots=True)
class _Refs:
    """Идентификаторы справочников, нужные строкам пакета."""

    companies: dict[str, int]
    categories: dict[str, int]


def _company_code(vac: Vacancy) -> str:
    if vac.employer is not None:
        return vac.employer.source_code
    return "name:" + hashlib.sha1(vac.employer_name.encode("utf-8"), usedforsecurity=False).hexdigest()


class PgVacancyRepository:
    """Вакансии в таблицах ``vacancy``, ``vacancy_requirement``, ``vacancy_embedding``."""

    def __init__(self, db: Database, active: ActiveModels, ef_search: int) -> None:
        """Создаёт репозиторий; ``ef_search`` — значение ``hnsw.ef_search`` при отборе кандидатов."""
        self.monitoring: Any = None
        self._db = db
        self._active = active
        self._ef_search = ef_search
        self._categories: dict[str, int] = {}

    # ---------- чтение ----------

    async def get(self, vacancy_id: str, *, include_raw: bool = False) -> Vacancy | None:
        """Возвращает вакансию по идентификатору источника."""
        return (await self.get_many([vacancy_id], include_raw=include_raw)).get(vacancy_id)

    async def get_many(self, ids: Collection[str], *, include_raw: bool = False) -> dict[str, Vacancy]:
        """Возвращает найденные вакансии; исходная запись нужна для подробного просмотра."""
        if not ids:
            return {}
        async with self._db.pool.acquire() as conn, conn.transaction(isolation="repeatable_read", readonly=True):
            rows = await conn.fetch(
                "SELECT v.id, v.source_id, v.title, v.salary_min, v.salary_max, v.published_at, v.region_code, "
                "v.employment_code, v.schedule_code, v.experience_code, v.vacancy_url, v.source_fields, "
                "v.model_version, v.source_modified_at, v.is_active, v.first_seen_at, v.updated_at, v.closed_at, "
                "v.requirements, v.duties, v.qualification, v.education::text AS education, v.experience_years, "
                "v.content_hash, v.embedding_input_hash, a.ner_input, c.name AS company_name, "
                "c.source_code, c.inn, c.ogrn, c.kpp, c.site_url, "
                "r.name AS region_name, pc.name AS category, CASE WHEN $2 THEN v.raw_payload END AS raw_payload "
                "FROM vacancy v JOIN company c ON c.id = v.company_id "
                "LEFT JOIN vacancy_analysis a ON a.vacancy_id=v.id AND a.pipeline_id=v.model_version "
                "AND a.content_hash=v.content_hash AND a.ner_id=$3 "
                "LEFT JOIN region r ON r.code = v.region_code "
                "LEFT JOIN profession_category pc ON pc.id = v.category_id "
                "WHERE v.source_id = ANY($1::text[])",
                list(ids),
                include_raw,
                self._active.ner_id,
            )
            reqs = await conn.fetch(
                "SELECT r.vacancy_id, requirement_type, text, source_field, span_start, span_end, is_preferred, "
                "source_item_index, confidence, offset_schema, modality, logical_group, is_representative, r.review "
                "FROM vacancy_requirement r JOIN vacancy v ON v.id=r.vacancy_id "
                "WHERE r.vacancy_id = ANY($1::bigint[]) AND r.extractor_model_id = $2 "
                "AND (r.offset_schema <> 'raw-codepoints-v1' OR EXISTS (SELECT FROM vacancy_analysis a "
                "WHERE a.vacancy_id=v.id AND a.ner_id=$2 AND a.pipeline_id=v.model_version "
                "AND a.content_hash=v.content_hash)) "
                "ORDER BY vacancy_id, (source_field <> 'requirements'), source_item_index, span_start, span_end",
                [r["id"] for r in rows],
                self._active.ner_id,
            )
        by_vacancy: dict[int, list[asyncpg.Record]] = {}
        for req in reqs:
            by_vacancy.setdefault(req["vacancy_id"], []).append(req)
        return {r["source_id"]: self._vacancy(r, group_rows(by_vacancy.get(r["id"], ()))) for r in rows}

    async def list_regions(self) -> list[Option]:
        """Возвращает регионы с активными вакансиями."""
        rows = await self._db.pool.fetch(
            "SELECT r.code, r.name FROM region r "
            "WHERE EXISTS (SELECT 1 FROM vacancy v WHERE v.region_code = r.code AND v.is_active)"
        )
        return sorted(
            (Option(r["code"], r["name"]) for r in rows), key=lambda option: (normalize_label(option.name), option.code)
        )

    @staticmethod
    def _vacancy(row: asyncpg.Record, requirements: tuple[VacancyRequirement, ...]) -> Vacancy:
        labels = {"requirements": "Требования", "duties": "Обязанности"}
        fields = []
        for field in row["source_fields"]:
            if "label" in field:
                fields.append(SourceField(field["label"], field["value"]))
            elif (name := field.get("source_field")) in labels:
                fields.append(SourceField(labels[name], row[name] or ""))
        return Vacancy(
            id=row["source_id"],
            title=row["title"],
            salary_from=row["salary_min"],
            salary_to=row["salary_max"],
            employer_name=row["company_name"],
            published_at=row["published_at"],
            region_code=row["region_code"],
            region_name=row["region_name"] or NO_REGION,
            employment_code=row["employment_code"],
            schedule_code=row["schedule_code"],
            experience_code=row["experience_code"],
            professional_area=row["category"],
            source_url=row["vacancy_url"],
            source_fields=tuple(fields),
            requirements=requirements,
            embedding=None,
            model_version=row["model_version"],
            date_modify=row["source_modified_at"],
            is_active=row["is_active"],
            first_seen_at=row["first_seen_at"],
            updated_at=row["updated_at"],
            deactivated_at=row["closed_at"],
            raw=row["raw_payload"] or {},
            requirements_section=row["requirements"] or "",
            duties_section=row["duties"] or "",
            qualification=row["qualification"],
            education=row["education"],
            experience_years=row["experience_years"],
            employer=Employer(row["source_code"], row["inn"], row["ogrn"], row["kpp"], row["site_url"]),
            content_hash=bytes(row["content_hash"]),
            embedding_input_hash=row["embedding_input_hash"] or b"",
            ner_input=NerInput.from_fields(*row["ner_input"]) if row["ner_input"] is not None else None,
        )

    @staticmethod
    def _filters(filters: MatchFilters, args: list[Any]) -> list[str]:
        conditions = ["v.is_active"]

        def param(value: Any) -> str:
            args.append(value)
            return f"${len(args)}"

        if codes := filters.selected_regions:
            conditions.append(f"v.region_code = ANY({param(list(codes))}::varchar[])")
        if filters.employment_type is not None:
            conditions.append(f"v.employment_code = {param(filters.employment_type)}")
        if filters.schedule is not None:
            conditions.append(f"v.schedule_code = {param(filters.schedule)}")
        if filters.experience is not None:
            conditions.append(f"v.experience_code = {param(filters.experience)}")
        if filters.only_with_salary:
            conditions.append("(v.salary_min IS NOT NULL OR v.salary_max IS NOT NULL)")
        if filters.min_salary is not None:
            conditions.append(f"coalesce(v.salary_max, v.salary_min) >= {param(filters.min_salary)}")
        return conditions

    def search_sql(self, query: Embedding, filters: MatchFilters, limit: int) -> tuple[str, list[Any]]:
        """Build the filtered dense query against the index of the selected model."""
        dim, model_id = self._active.bi_dim, self._active.bi_id
        args: list[Any] = [vector_to_text(query)]
        conditions = self._filters(filters, args)
        conditions.append("e.model_id = {model_id}")
        operator = "<=>" if self._active.hybrid else "<#>"
        distance = f"e.embedding::halfvec({{dim}}) {operator} $1::text::halfvec({{dim}})"
        score = "1 - " if self._active.hybrid else "-"
        if self._active.hybrid:
            conditions.append("e.embedding_input_hash=v.embedding_input_hash")
        args.append(limit)
        # Keep the distance-only inner order usable by HNSW, including boundary ties.
        # Apply the tie-break in SQL so a common vector cannot return an unbounded row set.
        cap = f"${len(args)}"
        tie_order = 'source_id COLLATE "C"' if self._active.hybrid else 'published_at DESC, source_id COLLATE "C"'
        sql = sql_template(
            """SELECT source_id,published_at,score FROM (
                SELECT v.source_id,v.published_at,{score}({distance}) AS score
                FROM vacancy_embedding e JOIN vacancy v ON v.id=e.vacancy_id
                WHERE {filters} ORDER BY {distance} FETCH FIRST {cap} ROWS WITH TIES
            ) nearest ORDER BY score DESC,{tie_order} LIMIT {cap}""",
            score=score,
            distance=distance,
            filters=" AND ".join(conditions),
            cap=cap,
            tie_order=tie_order,
            model_id=model_id,
            dim=dim,
        )
        return sql, args

    async def search_candidates(
        self, query: Embedding, filters: MatchFilters, limit: int, *, query_text: str = ""
    ) -> list[VacancyCandidate]:
        """Get both filtered source rankings from the same database snapshot."""
        hybrid = self._active.hybrid
        if hybrid and len(query) != self._active.bi_dim:
            raise ValueError("Размерность запроса не совпадает с активным энкодером")
        depth = CANDIDATE_DEPTH if hybrid else limit
        sql, args = self.search_sql(query, filters, depth)
        async with self._db.pool.acquire() as conn, conn.transaction(isolation="repeatable_read", readonly=True):
            await conn.execute(f"SET LOCAL hnsw.ef_search = {int(self._ef_search)}")
            await conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            await conn.execute("SET LOCAL plan_cache_mode = force_custom_plan")
            dense = await conn.fetch(sql, *args)
            if hybrid:
                # The first five parameters belong to the BM25 scorer.
                sparse_args: list[Any] = [None] * 5
                sparse_filters = self._filters(filters, sparse_args)
                sparse = await search_bm25(conn, self._active.bi_id, query_text, sparse_filters, sparse_args[5:])
        found = [VacancyCandidate(r["source_id"], r["published_at"], float(r["score"])) for r in dense]
        if not hybrid:
            found.sort(key=lambda c: (-c.score, -c.published_at.toordinal(), c.id))
            return found[:limit]
        found.sort(key=lambda c: (-c.score, c.id))
        dense_top = found[:depth]
        dense_scores = {c.id: c.score for c in dense_top}
        dates = {row["source_id"]: row["published_at"] for row in (*dense, *sparse)}
        sparse_ids = [row["source_id"] for row in sparse]
        fused = fuse([c.id for c in dense_top], sparse_ids, len(dense_top) + len(sparse_ids))
        cap = min(limit, CANDIDATE_LIMIT)
        passed = [
            VacancyCandidate(key, dates[key], score)
            for key, score in fused
            if key in dense_scores and dense_scores[key] >= CANDIDATE_COSINE_THRESHOLD
        ]
        return passed[:cap]

    async def get_ingest_states(self, ids: Collection[str], model_version: str) -> dict[str, IngestState]:
        """Состояние вакансий; ``analysis_fresh`` — активна, совпала ``model_version`` и есть вектор активной модели."""
        if not ids:
            return {}
        rows = await self._db.pool.fetch(
            """SELECT v.source_id, v.source_modified_at, v.content_hash, v.is_active,
            (v.is_active AND v.model_version=$2 AND e.embedding_input_hash=v.embedding_input_hash
                AND a.content_hash=v.content_hash AND (NOT $5 OR EXISTS (
                    SELECT FROM candidate_document d WHERE d.vacancy_id=v.id AND d.model_id=$3
                    AND d.input_hash=v.embedding_input_hash
                ))) AS fresh,
            e.embedding_input_hash
            FROM vacancy v LEFT JOIN vacancy_embedding e ON e.vacancy_id=v.id AND e.model_id=$3
            LEFT JOIN vacancy_analysis a ON a.vacancy_id=v.id AND a.pipeline_id=$2 AND a.ner_id=$4 AND a.bi_id=$3
            WHERE v.source_id=ANY($1::text[])""",
            list(ids),
            model_version,
            self._active.bi_id,
            self._active.ner_id,
            self._active.hybrid,
        )
        return {
            r["source_id"]: IngestState(
                r["source_modified_at"],
                bytes(r["content_hash"]),
                r["is_active"],
                bool(r["fresh"]),
                r["embedding_input_hash"],
            )
            for r in rows
        }

    def _requirement_key(self, text: str) -> str:
        # The model ID also binds the revision, query prompt and input limits.
        return fingerprint(["query", text]) if self._active.hybrid else fingerprint(text)

    async def missing_requirement_vectors(self, texts: Collection[str]) -> list[str]:
        """Возвращает требования, для которых ещё нет вектора текущей модели."""
        if not texts:
            return []
        by_hash = {self._requirement_key(text): text for text in texts}
        rows = await self._db.pool.fetch(
            "SELECT text_hash FROM requirement_embedding WHERE model_id=$1 AND text_hash=ANY($2::text[])",
            self._active.bi_id,
            list(by_hash),
        )
        existing = {row["text_hash"] for row in rows}
        return [text for key, text in by_hash.items() if key not in existing]

    async def get_requirement_vectors(self, texts: Collection[str]) -> dict[str, Embedding]:
        """Читает готовые векторы NER-требований для текущей модели."""
        if not texts:
            return {}
        by_hash = {self._requirement_key(text): text for text in texts}
        rows = await self._db.pool.fetch(
            "SELECT text_hash,embedding::text AS vector FROM requirement_embedding "
            "WHERE model_id=$1 AND text_hash=ANY($2::text[])",
            self._active.bi_id,
            list(by_hash),
        )
        return {by_hash[row["text_hash"]]: vector_from_text(row["vector"]) for row in rows}

    async def save_requirement_vectors(self, vectors: Mapping[str, Embedding]) -> None:
        """Записывает общий кэш по тексту и версии би-энкодера."""
        await self._db.pool.executemany(
            """INSERT INTO requirement_embedding(text_hash,model_id,dim,embedding)
            VALUES($1,$2,$3,$4::text::halfvec) ON CONFLICT DO NOTHING""",
            [
                (self._requirement_key(text), self._active.bi_id, self._active.bi_dim, vector_to_text(vector))
                for text, vector in sorted(vectors.items())
            ],
        )

    async def get_gate_decisions(self, gate_version: str, texts: Collection[str]) -> dict[str, tuple[float, bool]]:
        """Читает кешированные решения Gate LR (p_na, is_assessable) для текущей версии gate."""
        if not texts:
            return {}
        by_hash: dict[str, list[str]] = {}
        for text in texts:
            by_hash.setdefault(gate_text_hash(text), []).append(text)
        rows = await self._db.pool.fetch(
            "SELECT text_hash, p_na, is_assessable FROM requirement_gate_cache "
            "WHERE gate_version = $1 AND text_hash = ANY($2::text[])",
            gate_version,
            list(by_hash),
        )
        out: dict[str, tuple[float, bool]] = {}
        for row in rows:
            decision = (float(row["p_na"]), bool(row["is_assessable"]))
            for text in by_hash[row["text_hash"]]:
                out[text] = decision
        return out

    async def save_gate_decisions(
        self, gate_version: str, decisions: Mapping[str, tuple[float, bool]]
    ) -> None:
        """Записывает версионированные решения Gate LR (p_na, is_assessable)."""
        if not decisions:
            return
        by_hash: dict[str, tuple[float, bool]] = {}
        for text, decision in decisions.items():
            by_hash[gate_text_hash(text)] = (float(decision[0]), bool(decision[1]))
        await self._db.pool.executemany(
            """INSERT INTO requirement_gate_cache(gate_version, text_hash, p_na, is_assessable)
            VALUES($1, $2, $3, $4)
            ON CONFLICT(gate_version, text_hash) DO UPDATE
            SET p_na = EXCLUDED.p_na, is_assessable = EXCLUDED.is_assessable, computed_at = now()""",
            [(gate_version, key, p_na, is_ok) for key, (p_na, is_ok) in sorted(by_hash.items())],
        )

    # ---------- запись ----------

    async def upsert_batch(
        self,
        vacancies: Sequence[Vacancy],
        *,
        keep_analysis: Collection[str] = (),
        ingestion_run_id: str | None = None,
        checkpoint: tuple[str, int] | None = None,
    ) -> UpsertResult:
        """Пишет пакет одной транзакцией; при ошибке данных повторяет построчно в отдельных savepoint."""
        batch = sorted(vacancies, key=lambda v: v.id)
        if not batch:
            return UpsertResult(0, 0, 0)
        keep = set(keep_analysis)
        try:
            async with self._db.pool.acquire() as conn, conn.transaction():
                result, fresh = await self._write(conn, batch, keep, ingestion_run_id)
                if ingestion_run_id:
                    await conn.execute(
                        """UPDATE ingestion_run SET inserted=inserted+$2,updated=updated+$3,
                        unchanged=unchanged+$4,received=received+$5 WHERE id=$1""",
                        ingestion_run_id,
                        result.new,
                        result.updated,
                        result.unchanged,
                        len(batch),
                    )
                if checkpoint:
                    await conn.execute("UPDATE source_batch SET cursor=$2 WHERE checksum=$1", *checkpoint)
            self._categories.update(fresh)
            return result
        except (asyncpg.DataError, asyncpg.IntegrityConstraintViolationError) as exc:
            if checkpoint:
                raise
            log.warning("Пакет вакансий не записан целиком (%s), повтор построчно", type(exc).__name__)
        new = updated = unchanged = 0
        failed: list[str] = []
        async with self._db.pool.acquire() as conn, conn.transaction():
            for vac in batch:
                try:
                    async with conn.transaction():
                        part, fresh = await self._write(conn, [vac], keep, ingestion_run_id)
                except (asyncpg.DataError, asyncpg.IntegrityConstraintViolationError) as exc:
                    log.warning("Вакансия %s не записана: %s", vac.id, exc)
                    failed.append(vac.id)
                    continue
                new, updated, unchanged = new + part.new, updated + part.updated, unchanged + part.unchanged
                self._categories.update(fresh)
        return UpsertResult(new, updated, unchanged, tuple(failed))

    async def _write(
        self, conn: asyncpg.Connection, batch: list[Vacancy], keep: set[str], run_id: str | None
    ) -> tuple[UpsertResult, dict[str, int]]:
        existing = {
            r["source_id"]: r
            for r in await conn.fetch(
                "SELECT id, source_id, source_modified_at, content_hash, model_version, is_active, "
                "raw_payload, embedding_input_hash, updated_at FROM vacancy "
                "WHERE source_id = ANY($1::text[]) ORDER BY source_id FOR UPDATE",
                [v.id for v in batch],
            )
        }
        to_insert: list[Vacancy] = []
        to_update: list[Vacancy] = []
        unchanged: list[Vacancy] = []
        for vac in batch:
            old = existing.get(vac.id)
            if old is not None and (old["source_modified_at"], old["updated_at"]) > (vac.date_modify, vac.updated_at):
                unchanged.append(vac)
                continue
            if vac.id in keep and (old is None or bytes(old["content_hash"]) != vac.content_hash):
                raise ConcurrentVacancyUpdateError(f"Анализ вакансии {vac.id} изменился во время импорта")
            if old is None:
                to_insert.append(vac)
            elif (
                old["source_modified_at"] != vac.date_modify
                or bytes(old["content_hash"]) != vac.content_hash
                or old["model_version"] != vac.model_version
                or not old["is_active"]
                or vac.id not in keep
                or old["raw_payload"] != vac.raw
            ):
                to_update.append(vac)
            else:
                unchanged.append(vac)
        ids: dict[str, int] = {}
        fresh: dict[str, int] = {}
        if to_insert or to_update:
            refs, fresh = await self._reference_rows(conn, [*to_insert, *to_update])
        for rows, sql in ((to_insert, _INSERT_SQL), (to_update, _UPDATE_SQL)):
            if rows:
                columns = self._columns(rows, refs, existing, keep, run_id)
                ids.update({r["source_id"]: r["id"] for r in await conn.fetch(sql, *columns)})
        if unchanged:
            await conn.execute(
                "UPDATE vacancy SET last_seen_at = greatest(last_seen_at, $2), "
                "last_ingestion_id = coalesce($3, last_ingestion_id) "
                "WHERE source_id = ANY($1::text[])",
                [v.id for v in unchanged],
                max(v.updated_at for v in unchanged),
                run_id,
            )
        changed = [v for v in (*to_insert, *to_update) if v.id not in keep]
        if to_update:
            await conn.execute(
                """DELETE FROM recommendation_set WHERE user_id IN
                (SELECT user_id FROM recommendation_item WHERE vacancy_id=ANY($1::bigint[]))""",
                [ids[v.id] for v in to_update],
            )
        if changed:
            await conn.execute(
                "DELETE FROM match_cache WHERE vacancy_id=ANY($1::bigint[])", [ids[v.id] for v in changed]
            )
        await self._write_analysis(conn, changed, ids)
        if self._active.hybrid:
            documents = []
            for v in changed:
                if v.is_active:
                    if v.retrieval_text is None:
                        raise ValueError("Отсутствует R03 для активной вакансии")
                    documents.append(
                        (ids[v.id], v.id, v.retrieval_text, v.embedding_input_hash, document_features(v.retrieval_text))
                    )
            await publish_documents(conn, self._active.bi_id, documents)
        for v in changed:
            monitoring = self.monitoring
            if monitoring and v.is_active:
                from app.monitoring.service import features

                vector = v.embedding
                if vector is None:
                    stored_vector = await conn.fetchval(
                        "SELECT embedding::text FROM vacancy_embedding WHERE vacancy_id=$1 AND model_id=$2",
                        ids[v.id],
                        self._active.bi_id,
                    )
                    vector = vector_from_text(stored_vector)
                f = features(
                    v.professional_area, [{"type": r.type.value, "text": r.text} for r in v.requirements], vector
                )
                await conn.execute(
                    """INSERT INTO feature_observation(event_key,source_id,content_hash,pipeline_id,
                    reference_id,batch_id,features) VALUES($1,$2,$3,$4,$5,$6,$7) ON CONFLICT DO NOTHING""",
                    fingerprint([run_id, v.id, v.content_hash.hex(), monitoring.feature_id]),
                    v.id,
                    v.content_hash.hex(),
                    monitoring.feature_id,
                    monitoring.reference_id,
                    run_id,
                    f,
                )
            await conn.execute(
                """INSERT INTO vacancy_analysis(vacancy_id,pipeline_id,content_hash,ner_id,bi_id,
                ner_input_hash,ner_runtime_version,ner_input,embedding_input_hash)
                VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9) ON CONFLICT(vacancy_id,pipeline_id)
                DO UPDATE SET content_hash=excluded.content_hash,ner_input_hash=excluded.ner_input_hash,
                ner_runtime_version=excluded.ner_runtime_version,ner_input=excluded.ner_input,
                embedding_input_hash=excluded.embedding_input_hash""",
                ids[v.id],
                v.model_version,
                v.content_hash,
                self._active.ner_id,
                self._active.bi_id,
                v.ner_input.digest if v.ner_input is not None and not v.ner_input.empty else None,
                self._active.ner_runtime_version if v.ner_input is not None else None,
                [v.ner_input.requirements_raw, v.ner_input.skills_raw] if v.ner_input is not None else None,
                v.embedding_input_hash,
            )
        return UpsertResult(len(to_insert), len(to_update), len(unchanged)), fresh

    async def _reference_rows(self, conn: asyncpg.Connection, batch: list[Vacancy]) -> tuple[_Refs, dict[str, int]]:
        regions: dict[str, str] = {}
        for vac in batch:
            if vac.region_code is not None and (vac.region_code not in regions or vac.region_name != NO_REGION):
                regions[vac.region_code] = vac.region_name or NO_REGION
        if regions:
            codes = sorted(regions)
            await conn.execute(
                "INSERT INTO region (code, name) SELECT * FROM unnest($1::varchar[], $2::text[]) "
                "ON CONFLICT (code) DO UPDATE SET name = EXCLUDED.name "
                "WHERE EXCLUDED.name <> $3 AND region.name <> EXCLUDED.name",
                codes,
                [sanitize(regions[c]) for c in codes],
                NO_REGION,
            )
        employers: dict[str, tuple[str, Employer]] = {}
        for vac in batch:
            code = _company_code(vac)
            employers.setdefault(code, (vac.employer_name, vac.employer or Employer(code)))
        codes = sorted(employers)
        stamp = max(v.updated_at for v in batch)
        company_rows = await conn.fetch(
            "INSERT INTO company (source_code, name, inn, ogrn, kpp, site_url, updated_at) "
            "SELECT * FROM unnest($1::text[], $2::text[], $3::varchar[], $4::varchar[], $5::varchar[], $6::text[], "
            "$7::timestamptz[]) ORDER BY 1 "
            "ON CONFLICT (source_code) DO UPDATE SET name = EXCLUDED.name, "
            "inn = coalesce(EXCLUDED.inn, company.inn), ogrn = coalesce(EXCLUDED.ogrn, company.ogrn), "
            "kpp = coalesce(EXCLUDED.kpp, company.kpp), site_url = coalesce(EXCLUDED.site_url, company.site_url), "
            "updated_at = EXCLUDED.updated_at RETURNING id, source_code",
            codes,
            [sanitize(employers[c][0]) for c in codes],
            [employers[c][1].inn for c in codes],
            [employers[c][1].ogrn for c in codes],
            [employers[c][1].kpp for c in codes],
            [sanitize(employers[c][1].site_url) for c in codes],
            [stamp] * len(codes),
        )
        names = sorted({sanitize(v.professional_area) for v in batch if v.professional_area})
        missing = [n for n in names if n not in self._categories]
        fresh: dict[str, int] = {}
        if missing:
            await conn.execute(
                "INSERT INTO profession_category (name) SELECT n FROM unnest($1::text[]) AS n "
                "WHERE NOT EXISTS (SELECT 1 FROM profession_category c WHERE c.name = n) ORDER BY n "
                "ON CONFLICT DO NOTHING",
                missing,
            )
            fresh = {
                r["name"]: r["id"]
                for r in await conn.fetch(
                    "SELECT id, name FROM profession_category WHERE name = ANY($1::text[])", missing
                )
            }
        categories = {**{n: self._categories[n] for n in names if n in self._categories}, **fresh}
        return _Refs({r["source_code"]: r["id"] for r in company_rows}, categories), fresh

    @staticmethod
    def _columns(
        rows: list[Vacancy], refs: _Refs, existing: dict[str, asyncpg.Record], keep: set[str], run_id: str | None
    ) -> list[list[Any]]:
        values: dict[str, list[Any]] = {name: [] for name in _COL_NAMES}
        for vac in rows:
            old = existing.get(vac.id)
            kept = vac.id in keep and old is not None
            closed = None if vac.is_active else (vac.deactivated_at or vac.updated_at)
            row = {
                "source_id": vac.id,
                "company_id": refs.companies[_company_code(vac)],
                "region_code": vac.region_code,
                "category_id": refs.categories.get(sanitize(vac.professional_area)) if vac.professional_area else None,
                "employment_code": vac.employment_code,
                "schedule_code": vac.schedule_code,
                "experience_code": vac.experience_code,
                "education": vac.education,
                "title": sanitize(vac.title),
                "requirements": sanitize(vac.requirements_section) or None,
                "duties": sanitize(vac.duties_section) or None,
                "qualification": sanitize(vac.qualification),
                "experience_years": vac.experience_years,
                "salary_min": vac.salary_from,
                "salary_max": vac.salary_to,
                "vacancy_url": vac.source_url,
                "published_at": vac.published_at,
                "source_modified_at": vac.date_modify,
                "first_seen_at": vac.first_seen_at,
                "last_seen_at": vac.updated_at,
                "updated_at": vac.updated_at,
                "is_active": vac.is_active,
                "closed_at": closed,
                "content_hash": vac.content_hash,
                "embedding_input_hash": vac.embedding_input_hash,
                "raw_payload": _json(sanitize(dict(vac.raw))),
                "source_fields": _json([{"label": f.label, "value": sanitize(f.value)} for f in vac.source_fields]),
                "model_version": old["model_version"] if kept and old is not None else vac.model_version,
                "last_ingestion_id": run_id,
            }
            for name in _COL_NAMES:
                values[name].append(row[name])
        return [values[name] for name in _COL_NAMES]

    async def _write_analysis(self, conn: asyncpg.Connection, rows: list[Vacancy], ids: dict[str, int]) -> None:
        """Заменяет требования и вектор активных моделей у вакансий вне ``keep_analysis``."""
        if not rows:
            return
        all_ids = [ids[v.id] for v in rows]
        await conn.execute(
            "DELETE FROM vacancy_requirement WHERE vacancy_id = ANY($1::bigint[]) AND extractor_model_id = $2",
            all_ids,
            self._active.ner_id,
        )
        await conn.executemany(
            f"""INSERT INTO vacancy_requirement ({INSERT_COLUMNS})
            SELECT $1,$2,{SELECT_COLUMNS} FROM jsonb_to_recordset($3) AS r({RECORD_COLUMNS})""",  # noqa: S608
            [(ids[v.id], self._active.ner_id, serialize_occurrences(v.requirements)) for v in rows if v.requirements],
        )
        with_vector = [v for v in rows if v.embedding is not None and v.is_active]
        reused = [ids[v.id] for v in rows if v.embedding is None and v.is_active]
        if reused:
            present = await conn.fetchval(
                """SELECT count(*) FROM vacancy_embedding e JOIN vacancy v ON v.id=e.vacancy_id
                WHERE v.id=ANY($1::bigint[]) AND e.model_id=$2 AND e.embedding_input_hash=v.embedding_input_hash""",
                reused,
                self._active.bi_id,
            )
            if present != len(reused):
                raise RuntimeError("Вектор вакансии изменился во время анализа; повторите пакет")
        if with_vector:
            vectors = [v.embedding for v in with_vector if v.embedding is not None]
            await conn.execute(
                "INSERT INTO vacancy_embedding (vacancy_id, model_id, dim, embedding, content_hash, "
                "embedding_input_hash) "
                "SELECT t.vid, $1, t.dim, t.emb::halfvec, t.hash, t.embedding_hash "
                "FROM unnest($2::bigint[], $3::int[], $4::text[], $5::bytea[], $6::bytea[]) "
                "AS t(vid, dim, emb, hash, embedding_hash) "
                "ORDER BY t.vid ON CONFLICT (vacancy_id, model_id) DO UPDATE SET dim = EXCLUDED.dim, "
                "embedding = EXCLUDED.embedding, content_hash = EXCLUDED.content_hash, "
                "embedding_input_hash = EXCLUDED.embedding_input_hash, created_at = now()",
                self._active.bi_id,
                [ids[v.id] for v in with_vector],
                [len(vec) for vec in vectors],
                [vector_to_text(vec) for vec in vectors],
                [legacy_content_hash(v.title, v.requirements_section, v.duties_section) for v in with_vector],
                [v.embedding_input_hash for v in with_vector],
            )

    async def _close(self, conn: asyncpg.Connection, rows: list[asyncpg.Record]) -> int:
        if rows:
            ids = [r["id"] for r in rows]
            await conn.execute("DELETE FROM vacancy_embedding WHERE vacancy_id = ANY($1::bigint[])", ids)
        return len(rows)

    async def deactivate_missing(self, seen_ids: Collection[str], at: datetime) -> int:
        """Деактивирует активные вакансии вне ``seen_ids`` и удаляет их векторы."""
        async with self._db.pool.acquire() as conn, conn.transaction():
            rows = await conn.fetch(
                "UPDATE vacancy v SET is_active = false, closed_at = $2, updated_at = $2 "
                "WHERE v.is_active AND NOT EXISTS (SELECT 1 FROM unnest($1::text[]) s(id) WHERE s.id = v.source_id) "
                "RETURNING v.id",
                list(seen_ids),
                at,
            )
            return await self._close(conn, rows)

    async def deactivate_ids(self, ids: Collection[str], at: datetime) -> int:
        """Деактивирует перечисленные активные вакансии и удаляет их векторы."""
        if not ids:
            return 0
        async with self._db.pool.acquire() as conn, conn.transaction():
            rows = await conn.fetch(
                "UPDATE vacancy SET is_active = false, closed_at = $2, updated_at = $2 "
                "WHERE is_active AND source_id = ANY($1::text[]) RETURNING id",
                list(ids),
                at,
            )
            return await self._close(conn, rows)

    async def count_active(self) -> int:
        """Число активных вакансий."""
        count: int = await self._db.pool.fetchval("SELECT count(*) FROM vacancy WHERE is_active")
        return count


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)
