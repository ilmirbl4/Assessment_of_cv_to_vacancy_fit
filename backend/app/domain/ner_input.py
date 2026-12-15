"""Lossless inputs and coordinate contract for vacancy NER."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

HASH_VERSION = "exact_json_sha256_v1"
OFFSET_SCHEMA = "raw-codepoints-v1"
CLASSES = ("HARD_SKILL", "SOFT_SKILL", "EXPERIENCE", "EDUCATION", "LANGUAGE", "CERTIFICATION")


def _text(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field}: ожидалась строка")
    if "\0" in value or any(0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError(f"{field}: текст не представим в PostgreSQL UTF-8")
    return value


@dataclass(frozen=True, slots=True)
class NerInput:
    """The pair of raw fields, independent of vacancy metadata."""

    requirements_raw: str = ""
    skills_raw: tuple[str, ...] = ()

    @classmethod
    def from_fields(cls, requirements: object, skills: object) -> NerInput:
        """Read API values, adapting dictionary skills in corpus priority order."""
        req = _text("" if requirements is None else requirements, "requirements")
        if skills is None:
            return cls(req)
        if not isinstance(skills, list):
            raise ValueError("skills: ожидался массив")
        values = []
        for index, item in enumerate(skills):
            if isinstance(item, Mapping):
                item = next(
                    (item[k] for k in ("name", "skill", "title", "value") if item.get(k) not in (None, "")), None
                )
            values.append(_text(item, f"skills[{index}]"))
        return cls(req, tuple(values))

    @property
    def empty(self) -> bool:
        """Match the corpus definition of an empty input."""
        return not (self.requirements_raw.strip() or any(value.strip() for value in self.skills_raw))

    @property
    def digest(self) -> bytes:
        """Hash the exact JSON pair, preserving whitespace, order and duplicates."""
        payload = json.dumps(
            [self.requirements_raw, self.skills_raw],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).digest()

    def source(self, name: str, index: int | None) -> str:
        """Resolve a model field and its original array index."""
        if name == "requirements_raw" and index is None:
            return self.requirements_raw
        if name == "skills_raw" and type(index) is int and 0 <= index < len(self.skills_raw):
            return self.skills_raw[index]
        raise ValueError("Некорректный источник спана NER")


@dataclass(frozen=True, slots=True)
class Segment:
    """Part of the model text coming from one real field or skill item."""

    field: str
    item_index: int | None
    start: int
    end: int


def make_text(requirements_raw: str, skills_raw: Sequence[str]) -> tuple[str, list[Segment]]:
    """Build the exact input and segment offsets from the N13 experiment."""
    text = "ТРЕБОВАНИЯ:\n"
    segments = []

    def add(field: str, idx: int | None, value: str) -> None:
        nonlocal text
        start = len(text)
        text += value
        segments.append(Segment(field, idx, start, len(text)))

    if requirements_raw.strip():
        add("requirements_raw", None, requirements_raw)
    else:
        text += "Не указаны"
    text += "\n\nНАВЫКИ:\n"
    skills = [(i, s) for i, s in enumerate(skills_raw) if s.strip()]
    if skills:
        for i, s in skills:
            text += "• "
            add("skills_raw", i, s)
            text += "\n"
    else:
        text += "Не указаны"
    return text, segments
