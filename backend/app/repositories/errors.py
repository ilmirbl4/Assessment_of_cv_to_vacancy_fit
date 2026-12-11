"""Ошибки хранилища."""


class AlreadyExistsError(Exception):
    """Запись с таким ключом уже существует (нарушение уникальности)."""


class ConcurrentVacancyUpdateError(RuntimeError):
    """The vacancy analysis read before ingestion changed before commit."""
