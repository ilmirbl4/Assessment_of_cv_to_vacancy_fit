"""Пакетная запись векторов требований до их использования в подборе."""

from collections.abc import Sequence

from app.ml.factory import MlComponents
from app.repositories.interfaces import VacancyRepository

REQUIREMENT_BATCH_SIZE = 128


async def store_requirement_batch(ml: MlComponents, repo: VacancyRepository, texts: Sequence[str]) -> None:
    """Кодирует и сохраняет пакет недостающих текстов."""
    vectors = await ml.run(ml.encode, texts, "requirement")
    await repo.save_requirement_vectors(dict(zip(texts, vectors, strict=True)))
