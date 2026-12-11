"""Common SQL and storage mapping for logical requirements and their occurrences."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, replace
from typing import Any

from app.domain.models import Modality, RequirementReview, RequirementType, VacancyRequirement

INSERT_COLUMNS = """vacancy_id,extractor_model_id,requirement_type,text,source_field,span_start,span_end,
    is_preferred,source_item_index,confidence,offset_schema,modality,logical_group,is_representative,review"""
RECORD_COLUMNS = """type text,text text,source_field text,span_start int,span_end int,is_preferred boolean,
    source_item_index int,confidence double precision,offset_schema text,modality text,logical_group int,
    is_representative boolean,review jsonb"""
SELECT_COLUMNS = """r.type,r.text,r.source_field,r.span_start,r.span_end,r.is_preferred,r.source_item_index,
    r.confidence,r.offset_schema,r.modality,r.logical_group,r.is_representative,r.review"""


def serialize_occurrences(groups: Sequence[VacancyRequirement]) -> list[dict[str, Any]]:
    """Expand each logical group, marking its stable representative."""
    rows = []
    for index, group in enumerate(groups):
        for pos, occurrence in enumerate((replace(group, occurrences=()), *group.occurrences)):
            value = asdict(occurrence)
            del value["occurrences"]
            value["logical_group"] = index if occurrence.modality is not None else None
            value["is_representative"] = pos == 0
            rows.append(value)
    return rows


def occurrence_from_row(row: Any) -> VacancyRequirement:
    """Read both old normalized and new raw coordinates."""
    return VacancyRequirement(
        RequirementType(row["requirement_type"]),
        row["text"],
        row["source_field"],
        row["span_start"],
        row["span_end"],
        row["is_preferred"],
        row["source_item_index"],
        row["confidence"],
        row["offset_schema"],
        Modality(row["modality"]) if row["modality"] else None,
        review=RequirementReview(**row["review"]) if row["review"] else None,
    )


def group_rows(rows: Sequence[Any]) -> tuple[VacancyRequirement, ...]:
    """Restore one logical requirement per representative in source order."""
    representatives = []
    extras: dict[int, list[VacancyRequirement]] = {}
    for row in rows:
        occurrence = occurrence_from_row(row)
        if row["is_representative"]:
            representatives.append((row["logical_group"], occurrence))
        else:
            extras.setdefault(row["logical_group"], []).append(occurrence)
    return tuple(
        replace(req, occurrences=tuple(extras.get(key, ()))) if key in extras else req for key, req in representatives
    )
