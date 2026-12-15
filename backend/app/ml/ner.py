"""Адаптер дообученного rubert-mini-frida для требований и обязанностей."""

from collections.abc import Sequence
from typing import Any

from app.config import Settings
from app.domain.models import NormalizedVacancy, RequirementType, VacancyRequirement
from app.ml.artifacts import fingerprint, identity
from app.ml.inference import Inference
from app.ml.normalization import prepare_text


class FridaRequirementExtractor:
    """Выделяет требования со смещениями внутри нормализованного поля."""

    def __init__(self, path: str, threads: int, settings: Settings) -> None:
        """Load a BIO export; label order comes from config.json."""
        inference = dict(
            max_tokens=(settings.ml_ner_max_tokens or 512),
            overlap_tokens=(128 if settings.ml_ner_overlap is None else settings.ml_ner_overlap),
            batch_size=settings.ml_ner_batch_size,
        )
        model_version, self.config = identity("ner", path, inference, settings.ml_manifest_path)
        self.config["postprocessing"] = "drop-symbol-only-v1"
        self.config["source_fields"] = ["requirements", "duties"]
        self.version = fingerprint([model_version, self.config["postprocessing"], self.config["source_fields"]])
        self.model = Inference("ner", path, threads, inference)

    def extract(self, vacancy: NormalizedVacancy) -> list[VacancyRequirement]:
        """Возвращает сущности из полей «Требования» и «Обязанности»."""
        (requirements,) = self.extract_many([vacancy])
        return requirements

    def extract_many(self, vacancies: Sequence[NormalizedVacancy]) -> list[list[VacancyRequirement]]:
        """Прогоняет окна разных вакансий одним вызовом и сохраняет порядок."""
        rows: list[dict[str, Any]] = []
        positions: list[int] = []
        requirements: list[list[VacancyRequirement]] = [[] for _ in vacancies]
        for index, vacancy in enumerate(vacancies):
            text, bodies, sections = prepare_text(vacancy.raw.get("requirements"), vacancy.raw.get("duty"))
            if text:
                positions.append(index)
                rows.append({"model_text": text, "fields": {**bodies, "source_fields": sections}})

        if not rows:
            return requirements
        for index, (entities, _) in zip(positions, self.model.predict(rows), strict=True):
            if not isinstance(entities, list):
                raise RuntimeError("NER вернула результат неожиданного типа")
            requirements[index] = [
                VacancyRequirement(
                    RequirementType(e["requirement_type"]),
                    e["text"],
                    e["source_field"],
                    e["span_start"],
                    e["span_end"],
                    e["is_preferred"],
                )
                for e in entities
                if any(char.isalnum() for char in e["text"])
            ]
        return requirements
