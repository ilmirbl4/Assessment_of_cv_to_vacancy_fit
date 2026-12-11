"""Typed N13 spans, modality rules and within-vacancy requirement grouping."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from app.domain.models import Modality, RequirementReview, RequirementType, VacancyRequirement
from app.domain.ner_input import CLASSES, OFFSET_SCHEMA, NerInput

MODALITY_VERSION = "local-marker-scope-v2"
REVIEW_VERSION = "education-alternative-review-v1"
DEDUP_VERSION = "exact-text-type-modality-clause-review-v2"
MAPPING_VERSION = "n13-certificate-map-v1"

_BOUNDARY = re.compile(
    r"[\r\n;•]+(?![\r\n;•]|\s*(?:[-–—•]\s*)?(?i:или|либо)\b)"
    r"|(?<=[.!?])[ \t]+(?=[А-ЯЁA-Z])|(?<=[а-яё]{4}\.)[ \t]+(?=[а-яё])"
)
_PREFERRED = re.compile(
    r"\b(?:желателен|желательн\w*|предпочтительн\w*|приветству(?:ется|ются)|"
    r"буд(?:ет|ут)\s+(?:(?:являться|вашим)\s+)?(?:плюсом|преимуществом)|преимуществом будет)\b",
    re.I,
)
_NEGATED_PREFERENCE = re.compile(r"\bне\s+(?:приветству\w*|желатель\w*|предпочтитель\w*)\b", re.I)
_MANDATORY = re.compile(r"\bобязател(?:ен|ьн\w*)\b", re.I)
_NOT_REQUIRED = re.compile(
    r"\b(?:не\s+(?:требу\w*|нуж\w*|важ\w*|обязател\w*)|необязател\w*|нет\s+требований)\b",
    re.I,
)
_NO_EXPERIENCE = re.compile(r"\b(?:без\s+опыта|без\s+(?:предъявления\s+)?требований\s+к\s+стажу)\b", re.I)
_NO_EDUCATION_OR_EXPERIENCE = re.compile(
    r"\bбез\s+(?:предъявления\s+)?требований\s+к\s+образованию(?:\s+и\s+опыту)?\b", re.I
)
_ALTERNATIVE = re.compile(r"\b(?:или|либо)\b", re.I)
_DOUBLE_NEGATION = re.compile(r"\bне\s+(?:может|должн\w*|следует)\s+не\b", re.I)
_CONDITIONAL = re.compile(r"\bесли\b", re.I)
_SCOPE = re.compile(
    r"\([^()]*\)|[,](?!\s*(?:или|либо|если|но\s+не\s+обязател\w*)\b)"
    r"|,?(?<!\w)\s+но\s+(?!не\s+обязател\w*\b|и\b)"
    r"|\s+(?=(?-i:Опыт работы|Возможность|Образование|Место проживания)\b)"
    r"|\s+и\s+(?=[^,;]{0,80}\bобязател\w*\b)",
    re.I,
)
_NON_MANDATORY_TAIL = re.compile(r"\b(?:но\s+)?не\s+обязател\w*\b", re.I)
_INNER_PREFERENCE = re.compile(r"\(\s*(?:желательн\w*|предпочтительн\w*)[,\s]+[^()]+\)", re.I)
_LOOKALIKE = str.maketrans("aceopxyABCEHKMOPTXY", "асеорхуаВСЕНКМОРТХУ")
_DURATION = re.compile(r"\b(?:не\s+менее|от)\s+(?:\d+|[а-яё]+)(?:[-–][а-яё]+)?\s+(?:лет|год\w*|месяц\w*)\b", re.I)
_EDUCATION = re.compile(
    r"\b(?:образовани\w*|направлени\w*\s+подготовки|"
    r"специалитет\w*|ординатур\w*|интернатур\w*|переподготовк\w*|бакалавриат\w*)\b",
    re.I,
)
_TRAJECTORY = re.compile(r"\b(?:специалитет\w*|ординатур\w*|интернатур\w*|переподготовк\w*|аккредитаци\w*)\b", re.I)
_BULLET = re.compile(r"^(?:[-–—*]|[0-9]+[.)])\s+")


@dataclass(frozen=True, slots=True)
class RawSpan:
    """One decoded N13 prediction, before any domain interpretation."""

    field: str
    item_index: int | None
    start_char: int
    end_char: int
    text: str
    label: str
    score: float

    def validate(self, inp: NerInput) -> None:
        """Reject corrupt or incompatible persisted and freshly decoded spans."""
        source = inp.source(self.field, self.item_index)
        if (
            type(self.start_char) is not int
            or type(self.end_char) is not int
            or not 0 <= self.start_char < self.end_char <= len(source)
            or source[self.start_char : self.end_char] != self.text
            or self.label not in CLASSES
            or type(self.score) not in (int, float)
            or not math.isfinite(self.score)
            or not 0 <= self.score <= 1
        ):
            raise ValueError("Некорректный спан NER")


def decode_spans(payload: Any, inp: NerInput) -> list[RawSpan]:
    """Validate the serialized typed spans, including flatness and source order."""
    if not isinstance(payload, list):
        raise ValueError("Ожидался массив спанов NER")
    result = []
    previous: dict[tuple[str, int | None], int] = {}
    for value in payload:
        span = RawSpan(**value)
        span.validate(inp)
        key = (span.field, span.item_index)
        if previous.get(key, 0) > span.start_char:
            raise ValueError("Спаны NER пересекаются или не упорядочены")
        previous[key] = span.end_char
        result.append(span)
    return result


def _context(source: str, start: int, end: int) -> tuple[str, int]:
    """Return the enclosing clause, retaining any qualifier outside the model span."""
    left, right = 0, len(source)
    for match in _BOUNDARY.finditer(source):
        if match.end() <= start:
            left = match.end()
        if match.start() >= end:
            right = match.start()
            break
    clause = source[left:right]
    leading_space = len(clause) - len(clause.lstrip())
    context = clause.strip()
    bullet = _BULLET.match(context)
    if bullet is not None and left + leading_space + bullet.end() <= start:
        leading_space += bullet.end()
        context = context[bullet.end() :]
    return context, start - left - leading_space


def _scope(context: str, start: int, end: int) -> tuple[int, int]:
    """Bound marker propagation by independent conditions and retain parentheses."""
    left, right = 0, len(context)
    for boundary in _SCOPE.finditer(context):
        if boundary[0].startswith("("):
            inner = boundary[0][1:-1].strip()
            if boundary.end() <= start and _PREFERRED.fullmatch(inner):
                left = boundary.end()
            continue
        if boundary.end() <= start:
            left = boundary.end()
        if boundary.start() >= end:
            right = boundary.start()
            break
    return left, right


def _classify(context: str, kind: RequirementType, start: int, end: int) -> tuple[Modality, str]:
    left, right = _scope(context, start, end)
    local = _INNER_PREFERENCE.sub(lambda m: " " * len(m[0]), context[left:right]).lower().translate(_LOOKALIKE)
    entity = local[start - left : end - left]
    if _NEGATED_PREFERENCE.search(local) or _DOUBLE_NEGATION.search(local):
        return Modality.UNSPECIFIED, "negated_preference"
    preferred = _PREFERRED.search(local)
    negated = _NOT_REQUIRED.search(local)
    no_education = _NO_EDUCATION_OR_EXPERIENCE.search(local)
    if preferred and negated and _NON_MANDATORY_TAIL.fullmatch(negated[0]) and negated.start() > preferred.end():
        return Modality.PREFERRED, "preferred_explicitly_optional"
    if (
        _NOT_REQUIRED.search(entity)
        or (kind == RequirementType.EXPERIENCE and _NO_EXPERIENCE.search(entity))
        or (
            no_education
            and (
                kind == RequirementType.EDUCATION
                or (kind == RequirementType.EXPERIENCE and no_education[0].endswith("опыту"))
            )
        )
    ):
        return Modality.NOT_REQUIRED, "explicit_local_negation"
    if negated or (kind == RequirementType.EXPERIENCE and _NO_EXPERIENCE.search(local)):
        if kind == RequirementType.EXPERIENCE and _DURATION.search(entity):
            return Modality.REQUIRED, "explicit_experience_duration"
        return Modality.NOT_REQUIRED, "scoped_negation"
    if preferred:
        if _MANDATORY.search(local):
            return Modality.UNSPECIFIED, "conflicting_markers"
        return Modality.PREFERRED, "scoped_preference"
    heading, separator, _ = context[:start].partition(":")
    if separator and _PREFERRED.match(heading) and not _MANDATORY.search(local):
        return Modality.PREFERRED, "preferred_list_heading"
    if _CONDITIONAL.search(local):
        return Modality.UNSPECIFIED, "conditional_scope"
    if _ALTERNATIVE.search(context[left:right]):
        if kind == RequirementType.EXPERIENCE and _DURATION.search(entity):
            return Modality.REQUIRED, "explicit_experience_duration"
        if kind != RequirementType.EDUCATION and not _EDUCATION.search(context[left:right]):
            return Modality.UNSPECIFIED, "ambiguous_alternative"
    return Modality.REQUIRED, "default_required"


def modality_reason(inp: NerInput, span: RawSpan) -> str:
    """Explain a decision on the original raw coordinates."""
    context, position = _context(inp.source(span.field, span.item_index), span.start_char, span.end_char)
    return _classify(context, _kind(span), position, position + len(span.text))[1]


def _kind(span: RawSpan) -> RequirementType:
    return RequirementType.CERTIFICATE if span.label == "CERTIFICATION" else RequirementType(span.label)


def _review(context: str, position: int, span: RawSpan, kind: RequirementType) -> RequirementReview | None:
    end = position + len(span.text)
    left, right = _scope(context, position, end)
    local = context[left:right]
    if _ALTERNATIVE.search(context) and len(_TRAJECTORY.findall(context)) >= 2:
        left, right, local = 0, len(context), context
    if not (_ALTERNATIVE.search(local) or _CONDITIONAL.search(local)):
        return None
    if kind != RequirementType.EDUCATION and not _EDUCATION.search(local):
        return None
    lead = len(local) - len(local.lstrip())
    block = local.strip()
    start = span.start_char - position + left + lead
    reason = "education_alternative" if _ALTERNATIVE.search(local) else "education_condition"
    return RequirementReview(reason, block, start, start + len(block))


def logical_requirements(inp: NerInput, spans: Sequence[RawSpan]) -> tuple[VacancyRequirement, ...]:
    """Group exact text/class/modality only when the complete local clauses also agree."""
    ordered = sorted(
        spans, key=lambda s: (s.field != "requirements_raw", s.item_index or 0, s.start_char, s.end_char, s.label)
    )
    contextualized = []
    review_blocks: dict[tuple[str, int | None, int], set[RequirementReview]] = defaultdict(set)
    for span in ordered:
        span.validate(inp)
        source = inp.source(span.field, span.item_index)
        kind = _kind(span)
        context, position = _context(source, span.start_char, span.end_char)
        clause_key = (span.field, span.item_index, span.start_char - position)
        contextualized.append((span, kind, context, position, clause_key))
        if review := _review(context, position, span, kind):
            review_blocks[clause_key].add(review)

    groups: dict[tuple[str, RequirementType, Modality, str, int, str | None], list[VacancyRequirement]] = {}
    for span, kind, context, position, clause_key in contextualized:
        mode, _ = _classify(context, kind, position, position + len(span.text))
        review = max(
            (
                block
                for block in review_blocks.get(clause_key, ())
                if block.start_char < span.end_char and span.start_char < block.end_char
            ),
            key=lambda block: (len(block.text), -block.start_char),
            default=None,
        )
        # Repeated bare values form one exact list. In qualified clauses also
        # preserve the span's relative position to avoid binding it to a
        # qualifier belonging to another occurrence in the same clause.
        if all(part.strip() == span.text for part in context.split(",")):
            context, position = span.text, 0
        occurrence = VacancyRequirement(
            kind,
            span.text,
            "requirements" if span.field == "requirements_raw" else "skills",
            span.start_char,
            span.end_char,
            mode == Modality.PREFERRED,
            span.item_index,
            span.score,
            OFFSET_SCHEMA,
            mode,
            review=review,
        )
        groups.setdefault((span.text, kind, mode, context, position, review.text if review else None), []).append(
            occurrence
        )
    return tuple(replace(group[0], occurrences=tuple(group[1:])) for group in groups.values())


def group_counts(groups: Sequence[VacancyRequirement]) -> dict[str, int]:
    """Count eliminated occurrences by field, plus groups repeated across fields."""
    counts: Counter[str] = Counter(logical_requirements=len(groups))
    for group in groups:
        counts["excluded_groups"] += int(not group.should_score)
        counts["review_groups"] += int(group.review is not None)
        counts["occurrences"] += 1 + len(group.occurrences)
        counts["eliminated_occurrences"] += len(group.occurrences)
        fields = Counter(r.source_field for r in (group, *group.occurrences))
        counts["repeat_requirements"] += max(0, fields["requirements"] - 1)
        counts["repeat_skills"] += max(0, fields["skills"] - 1)
        counts["cross_field_groups"] += int(bool(fields["requirements"] and fields["skills"]))
    return dict(counts)
