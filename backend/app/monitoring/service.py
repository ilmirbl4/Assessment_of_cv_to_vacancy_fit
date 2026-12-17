"""Immutable vacancy reference, observations and persisted monitoring results."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from datetime import datetime, time, timedelta
from itertools import batched
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import ks_2samp

from app.collector.json_source import checksum, records
from app.collector.normalizer import normalize
from app.domain.models import NormalizedVacancy
from app.ml.artifacts import fingerprint
from app.ml.vacancy_text import content_hash as legacy_content_hash
from app.monitoring.statistics import adversarial, indicator
from app.repositories.postgres._mapping import vector_from_text

SKILL_TYPES = {"HARD_SKILL", "SOFT_SKILL", "LANGUAGE"}
REFERENCE_BATCH_SIZE = 32


def skill_key(value: Any) -> Any:
    """Normalizes a skill name for comparison and deduplication."""
    return " ".join(value.casefold().replace("ё", "е").split())


def features(category: Any, requirements: Any, embedding: Any) -> Any:
    """Builds the versioned feature snapshot of one vacancy."""
    skills = sorted({skill_key(r["text"]) for r in requirements if r["type"] in SKILL_TYPES})
    return {
        "category": category or "__missing__",
        "skills": skills,
        "skills_count": len(skills),
        "embedding": [float(x) for x in embedding],
    }


class Monitoring:
    """Owns the immutable vacancy reference and the persisted monitoring dashboard."""

    def __init__(self, c: Any) -> None:
        """Creates the service around a fully built container."""
        self.c = c
        self.reference_id = ""
        self.feature_id = fingerprint([c.ml.vacancy_model_version, "skills-HARD-SOFT-LANGUAGE-dedup-v1", "features-v1"])
        self.manifest: dict[str, Any] = {}
        self.centroid: Any = None
        self.vocabulary: set[str] = set()

    async def _store_reference_batch(self, rows: Sequence[tuple[str, str, dict[str, Any]]]) -> None:
        await self.c.database.pool.executemany(
            """INSERT INTO reference_features(reference_id,pipeline_id,source_id,content_hash,features)
            VALUES($1,$2,$3,$4,$5) ON CONFLICT (reference_id,pipeline_id,source_id) DO UPDATE
            SET content_hash=excluded.content_hash,features=excluded.features
            WHERE reference_features.content_hash IS DISTINCT FROM excluded.content_hash""",
            [(self.reference_id, self.feature_id, source_id, content_hash, f) for source_id, content_hash, f in rows],
        )

    async def _prepare_reference_batch(self, vacancies: Sequence[NormalizedVacancy], rebuild_job: str) -> None:
        c = self.c
        ids = c.repos.models._active
        rows = await c.database.pool.fetch(
            """SELECT b.source_id,e.embedding::text AS stored_vector,s.analysis->'embedding' AS staged_vector,
            CASE
                WHEN s.analysis ? 'requirements' THEN (SELECT coalesce(jsonb_agg(item),'[]'::jsonb)
                    FROM jsonb_array_elements(s.analysis->'requirements') item WHERE (item->>'is_representative')::bool)
                WHEN a.vacancy_id IS NOT NULL OR (v.content_hash=b.content_hash AND v.model_version=$6) THEN COALESCE(
                    (SELECT jsonb_agg(jsonb_build_object('type',r.requirement_type,'text',r.text))
                     FROM vacancy_requirement r
                     WHERE r.vacancy_id=v.id AND r.extractor_model_id=$7 AND r.is_representative),
                    '[]'::jsonb)
            END AS requirements
            FROM unnest($1::text[],$2::bytea[],$8::bytea[],$9::bytea[])
                AS b(source_id,content_hash,embedding_hash,legacy_hash)
            LEFT JOIN vacancy v ON v.source_id=b.source_id
            LEFT JOIN vacancy_embedding e ON e.vacancy_id=v.id AND e.model_id=$3 AND e.dim=$4
                AND (e.embedding_input_hash=b.embedding_hash OR (NOT $10 AND e.content_hash=b.legacy_hash))
            LEFT JOIN vacancy_analysis a ON a.vacancy_id=v.id AND a.pipeline_id=$6
                AND a.content_hash=b.content_hash AND a.ner_id=$7
            LEFT JOIN staged_vacancy s ON s.vacancy_id=v.id AND s.job_id=$5 AND s.content_hash=v.content_hash
                AND s.analysis->>'hash'=encode(b.content_hash,'hex')""",
            [v.id for v in vacancies],
            [v.content_hash for v in vacancies],
            ids.bi_id,
            ids.bi_dim,
            rebuild_job,
            c.ml.vacancy_model_version,
            ids.ner_id,
            [v.embedding_input_hash for v in vacancies],
            [legacy_content_hash(v.title, v.requirements, v.duties) for v in vacancies],
            c.ml.hybrid_retrieval,
        )
        embeddings: dict[str, Sequence[float]] = {}
        requirements: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            source_id = row["source_id"]
            if row["staged_vector"] is not None:
                embeddings[source_id] = row["staged_vector"]
            elif row["stored_vector"] is not None:
                embeddings[source_id] = vector_from_text(row["stored_vector"])
            if row["requirements"] is not None:
                requirements[source_id] = row["requirements"]
        embeddings.update(await c.analysis.embeddings([v for v in vacancies if v.id not in embeddings]))
        extracted = await c.analysis.requirements([v for v in vacancies if v.id not in requirements])
        requirements.update(
            {vid: [{"type": r.type.value, "text": r.text} for r in groups] for vid, groups in extracted.items()}
        )
        await self._store_reference_batch(
            [
                (v.id, v.content_hash.hex(), features(v.professional_area, requirements[v.id], embeddings[v.id]))
                for v in vacancies
            ]
        )

    async def prepare_reference(self, rebuild_job: str, *, publish_progress: bool = True) -> Any:
        """Verifies the reference package and reuses compatible cached features."""
        c = self.c
        db = c.database
        s = c.settings
        root = Path(s.monitoring_reference_path)
        manifest = json.loads((root / "manifest.json").read_text())
        for name, sha in manifest["files"].items():
            if await asyncio.to_thread(checksum, root / name) != sha:
                raise ValueError("Повреждён эталон: " + name)
        total = manifest["count"]
        if total <= 0 or (s.app_env != "test" and total != 20000):
            raise ValueError("Общий эталон должен содержать 20000 вакансий")
        self.reference_id = manifest["reference_id"]
        self.manifest = manifest
        saved = {
            r["source_id"]: r["content_hash"]
            for r in await db.pool.fetch(
                "SELECT source_id,content_hash FROM reference_features WHERE reference_id=$1 AND pipeline_id=$2",
                self.reference_id,
                self.feature_id,
            )
        }
        updated = False
        precomputed = manifest.get("precomputed_features", {})
        if precomputed.get("pipeline_id") == self.feature_id and len(saved) < total:
            cache_path = root / precomputed["file"]
            if await asyncio.to_thread(checksum, cache_path) != precomputed["sha256"]:
                raise ValueError("Повреждён кэш эталона")
            for batch in batched(records(cache_path, s.json_max_bytes), REFERENCE_BATCH_SIZE):
                rows = [
                    (item["source_id"], item["content_hash"], item["features"])
                    for item in batch
                    if item["source_id"] not in saved
                ]
                if rows:
                    await self._store_reference_batch(rows)
                    saved.update((source_id, content_hash) for source_id, content_hash, _ in rows)
                    updated = True
        if publish_progress:
            await db.pool.execute(
                "UPDATE pipeline_state SET phase='reference',progress=$1,total=$2,updated_at=now()",
                min(len(saved), total),
                total,
            )
        seen: set[str] = set()
        seen_values: set[str] = set()
        for batch in batched(records(root / "vacancies.jsonl.gz", s.json_max_bytes), REFERENCE_BATCH_SIZE):
            pending = []
            for raw in batch:
                norm = normalize(raw, seen_values, use_r03=c.ml.hybrid_retrieval)
                if norm.id in seen:
                    raise ValueError("Повтор source_id в эталоне")
                seen.add(norm.id)
                if saved.get(norm.id) != norm.content_hash.hex():
                    pending.append(norm)
            if pending:
                await self._prepare_reference_batch(pending, rebuild_job)
                updated = True
                if publish_progress:
                    await db.pool.execute(
                        "UPDATE pipeline_state SET progress=greatest(progress,$1),updated_at=now()",
                        min(len(seen), total),
                    )
        if len(seen) != total:
            raise ValueError("Неполный эталон")
        cache_key = "reference:" + self.reference_id + ":" + self.feature_id
        cache = await db.pool.fetchval("SELECT payload FROM monitoring_cache WHERE cache_key=$1", cache_key)
        if cache and not updated:
            self.centroid = np.asarray(cache["centroid"])
            self.vocabulary = set(cache["vocabulary"])
            return
        vector_sum = np.zeros(c.ml.bi_encoder.dim, dtype=float)
        cursor = ""
        while rows := await db.pool.fetch(
            """SELECT source_id,features FROM reference_features
            WHERE reference_id=$1 AND pipeline_id=$2 AND source_id>$3
            ORDER BY source_id LIMIT 64""",
            self.reference_id,
            self.feature_id,
            cursor,
        ):
            for row in rows:
                f = row["features"]
                vector_sum += np.asarray(f["embedding"])
                self.vocabulary.update(f["skills"])
            cursor = rows[-1]["source_id"]
        self.centroid = vector_sum / np.linalg.norm(vector_sum)
        await db.pool.execute(
            """INSERT INTO monitoring_cache(cache_key,payload) VALUES($1,$2)
            ON CONFLICT(cache_key) DO UPDATE SET payload=excluded.payload""",
            cache_key,
            {"centroid": self.centroid.tolist(), "vocabulary": sorted(self.vocabulary)},
        )

    def enrich(self, rows: Any) -> Any:
        """Adds centroid distance and unknown-skill share to stored features."""
        result = []
        for row in rows:
            f = dict(row["features"])
            v = np.asarray(f.pop("embedding"), dtype=float)
            f["distance"] = float(1 - np.dot(v, self.centroid) / max(np.linalg.norm(v), 1e-12))
            f["unknown_share"] = sum(x not in self.vocabulary for x in f["skills"]) / max(1, len(f["skills"]))
            f["source_id"] = row["source_id"]
            result.append(f)
        return result

    async def _load_features(self, reference: Any, start: Any, end: Any, batch: Any) -> Any:
        """Loads paginated features of the reference or of the current cohort."""
        db = self.c.database
        out = []
        cursor = ""
        while True:
            if reference:
                rows = await db.pool.fetch(
                    """SELECT source_id,features FROM reference_features
                    WHERE reference_id=$1 AND pipeline_id=$2 AND source_id>$3
                    ORDER BY source_id LIMIT 128""",
                    self.reference_id,
                    self.feature_id,
                    cursor,
                )
            else:
                rows = await db.pool.fetch(
                    """SELECT DISTINCT ON(source_id) source_id,features FROM feature_observation
                    WHERE pipeline_id=$1 AND observed_at>=$2 AND observed_at<$3
                    AND ($4::uuid IS NULL OR batch_id=$4)
                    AND source_id>$5 ORDER BY source_id,observed_at DESC LIMIT 128""",
                    self.feature_id,
                    start,
                    end,
                    batch,
                    cursor,
                )
            if not rows:
                break
            out.extend(self.enrich(rows))
            cursor = rows[-1]["source_id"]
        return out

    def optional(self, path: Any, version: Any) -> Any:
        """Loads an optional fixed monitoring artifact and reports its availability."""
        if not path:
            return None, "reference_missing"
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return None, "reference_missing"
        if data.get("pipeline_id") != version:
            return None, "reference_incompatible"
        if not data.get("provenance") or not data.get("reference_id"):
            return None, "reference_incompatible"
        return data, "ready"

    async def dashboard(self, from_date: Any = None, to_date: Any = None, batch: Any = None) -> Any:
        """Builds and persists the PSI, AUC, KS and feedback dashboard."""
        c = self.c
        s = c.settings
        tz = ZoneInfo(s.app_timezone)
        today = c.clock.now().astimezone(tz).date()
        begin = from_date or today - timedelta(days=29)
        end_date = to_date or today
        start = datetime.combine(begin, time(), tz)
        end = datetime.combine(end_date + timedelta(days=1), time(), tz)
        if begin > end_date:
            raise ValueError("Начало периода позже конца")
        reference = await self._load_features(True, start, end, batch) if self.centroid is not None else []
        current = await self._load_features(False, start, end, batch) if self.centroid is not None else []
        pairs = [
            ("skills_per_vacancy", "Число навыков", "skills_count", False),
            ("professional_area", "Профессиональная область", "category", True),
            ("vacancy_embeddings", "Расстояние до центроида", "distance", False),
            ("unknown_skills", "Навыки вне словаря эталона", "unknown_share", False),
        ]
        indicators = [
            indicator(
                key,
                name,
                [r[field] for r in reference],
                [r[field] for r in current],
                s.monitoring_min_samples,
                s.monitoring_bins,
                categorical=cat,
            )
            for key, name, field, cat in pairs
        ]
        adv = await asyncio.to_thread(adversarial, reference, current, s.monitoring_min_samples, s.monitoring_seed)
        adv["roc_auc_threshold"] = s.monitoring_auc_threshold
        adv["periods"] = (
            [{"from": str(begin), "to": str(end_date), "roc_auc": adv["roc_auc"]}] if adv["roc_auc"] is not None else []
        )
        resume_ref, status = self.optional(s.monitoring_resume_reference, c.ml.resume_model_version)
        observations = await c.database.pool.fetch(
            "SELECT features FROM resume_observation WHERE pipeline_id=$1 AND observed_at>=$2 AND observed_at<$3",
            c.ml.resume_model_version,
            start,
            end,
        )
        ri = indicator(
            "resume_embeddings", "Расстояние резюме до центроида", [], [], s.monitoring_min_samples, entity="resumes"
        )
        if resume_ref:
            rv = np.asarray(resume_ref["projections"])
            cv = np.asarray([r["features"]["projection"] for r in observations])
            centroid = rv.mean(axis=0)
            centroid /= max(np.linalg.norm(centroid), 1e-12)

            def distances(v: Any) -> Any:
                return (1 - v @ centroid / np.maximum(np.linalg.norm(v, axis=1), 1e-12)).tolist() if len(v) else []

            ri = indicator(
                "resume_embeddings",
                "Расстояние резюме до центроида",
                distances(rv),
                distances(cv),
                s.monitoring_min_samples,
                entity="resumes",
            )
        else:
            ri.update(
                status=status, reason="Отдельный совместимый эталон резюме не подключён", current_size=len(observations)
            )
        indicators.append(ri)
        scores, status = self.optional(s.monitoring_score_reference, c.pipeline_id)
        current_scores = [
            r["score"]
            for r in await c.database.pool.fetch(
                """SELECT o.score FROM score_observation o JOIN matching_event e USING(run_id)
                WHERE o.pipeline_id=$1 AND e.at>=$2 AND e.at<$3""",
                c.pipeline_id,
                start,
                end,
            )
        ]
        score_ref = scores.get("scores", []) if scores else []
        ks = dict(
            status=status,
            reason="Эталон реальных оценок не подключён",
            statistic=None,
            p_value=None,
            alpha=s.monitoring_ks_alpha,
            reference_size=len(score_ref),
            current_size=len(current_scores),
            reference=[],
            current=[],
        )
        if scores:
            hist = indicator("scores", "Оценки", score_ref, current_scores, s.monitoring_min_samples)
            ks.update(
                status=hist["status"], reason=hist["reason"], reference=hist["reference"], current=hist["current"]
            )
            if hist["status"] == "ready":
                test = ks_2samp(score_ref, current_scores)
                ks.update(statistic=float(test.statistic), p_value=float(test.pvalue))
        feedback, status = self.optional(s.monitoring_favorite_reference, c.pipeline_id)
        days = await c.database.pool.fetch(
            """SELECT (e.at AT TIME ZONE $4)::date date,count(*) runs,
            count(f.run_id) FILTER(WHERE f.at>=e.at AND f.at<=e.at+$5::interval) runs_with_favorite
            FROM matching_event e LEFT JOIN favorite_from_run_event f USING(run_id)
            WHERE e.pipeline_id=$1 AND e.at>=$2 AND e.at<$3 AND e.at+$5::interval<=now()
            GROUP BY 1 ORDER BY 1""",
            c.pipeline_id,
            start,
            end,
            s.app_timezone,
            timedelta(hours=s.monitoring_favorite_window_hours),
        )
        rate = dict(
            status=status,
            reason="Фиксированный эталон отклика не подключён",
            reference_share=None,
            max_drop=s.monitoring_favorite_max_drop,
            days=[{**dict(d), "date": str(d["date"]), "share": d["runs_with_favorite"] / d["runs"]} for d in days],
        )
        if feedback:
            denominator = feedback.get("runs", 0)
            rate.update(
                reference_share=feedback["runs_with_favorite"] / denominator if denominator else None,
                status="ready" if denominator and days else "insufficient_data",
                reason=None if denominator and days else "Нет завершённых когорт",
            )
        result = dict(
            reference_period={
                "from": self.manifest.get("snapshot_utc", "")[:10],
                "to": self.manifest.get("snapshot_utc", "")[:10],
            },
            current_period={"from": str(begin), "to": str(end_date)},
            reference_id=self.reference_id,
            pipeline_id=self.feature_id,
            reference_size=len(reference),
            current_size=len(current),
            batch_id=str(batch) if batch else None,
            checked_at=c.clock.now().isoformat(),
            psi_threshold=s.monitoring_psi_threshold,
            indicators=indicators,
            adversarial=adv,
            model_scores=ks,
            favorite_rate=rate,
        )
        key = fingerprint([self.feature_id, self.reference_id, str(begin), str(end_date), str(batch)])
        await c.database.pool.execute(
            """INSERT INTO monitoring_cache(cache_key,payload) VALUES($1,$2)
            ON CONFLICT(cache_key) DO UPDATE SET payload=excluded.payload,computed_at=now()""",
            key,
            result,
        )
        return result

    async def refresh(self) -> Any:
        """Recomputes the dashboard after an ingestion run when the reference is ready."""
        if self.centroid is not None:
            await self.dashboard()
