"""Global immutable cache for typed NER spans."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any

from app.db.database import Database
from app.domain.ner_input import HASH_VERSION, NerInput
from app.ml.ner_result import RawSpan, decode_spans


class PgNerCache:
    """Persistent lookup and cross-process single-flight for each exact model/input pair."""

    def __init__(self, database: Database) -> None:
        """Bind the cache to the application's database."""
        self._db = database

    async def lookup(self, version: str, keys: Collection[bytes]) -> dict[bytes, Any]:
        """Read a bounded batch of unique keys."""
        if not keys:
            return {}
        rows = await self._db.pool.fetch(
            """SELECT input_hash, requirements_raw, skills_raw, entities FROM ner_result_cache
            WHERE extractor_version=$1 AND hash_version=$2 AND input_hash=ANY($3::bytea[])""",
            version,
            HASH_VERSION,
            list(keys),
        )
        return {bytes(row["input_hash"]): row for row in rows}

    @staticmethod
    def validate(row: Any, inp: NerInput) -> list[RawSpan]:
        """Distinguish a valid empty result from a miss or payload mismatch."""
        if (row["requirements_raw"], row["skills_raw"]) != (inp.requirements_raw, list(inp.skills_raw)):
            raise ValueError(f"Несовпадение payload кеша NER: {inp.digest.hex()}")
        return decode_spans(row["entities"], inp)

    @asynccontextmanager
    async def claim(self, version: str, digest: bytes) -> AsyncIterator[Any]:
        """Hold a session advisory lock without an open inference transaction."""
        key = int.from_bytes(
            hashlib.sha256(version.encode() + HASH_VERSION.encode() + digest).digest()[:8], "big", signed=True
        )
        async with self._db.pool.acquire() as conn:
            await conn.execute("SELECT pg_advisory_lock($1)", key)
            try:
                yield conn
            finally:
                await conn.execute("SELECT pg_advisory_unlock($1)", key)

    @staticmethod
    async def get(conn: Any, version: str, digest: bytes) -> Any:
        """Recheck the cache after acquiring the session lock."""
        return await conn.fetchrow(
            """SELECT requirements_raw, skills_raw, entities FROM ner_result_cache
            WHERE extractor_version=$1 AND hash_version=$2 AND input_hash=$3""",
            version,
            HASH_VERSION,
            digest,
        )

    async def save(self, conn: Any, version: str, digest: bytes, inp: NerInput, spans: list[RawSpan]) -> list[RawSpan]:
        """Persist only successful responses and validate the winning immutable row."""
        serialized = [asdict(span) for span in spans]
        decode_spans(serialized, inp)
        await conn.execute(
            """INSERT INTO ner_result_cache(
                extractor_version,hash_version,input_hash,requirements_raw,skills_raw,entities)
            VALUES($1,$2,$3,$4,$5,$6) ON CONFLICT DO NOTHING""",
            version,
            HASH_VERSION,
            digest,
            inp.requirements_raw,
            list(inp.skills_raw),
            serialized,
        )
        return self.validate(await self.get(conn, version, digest), inp)
