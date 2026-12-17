"""Схемы API. Модели ответов не имеют значений по умолчанию: поля всегда присутствуют."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, StrictBool, StrictInt, StringConstraints

from app.domain import models as dm

MAX_SALARY = 10_000_000


def iso(moment: datetime, timezone: str) -> str:
    """Момент времени в ISO 8601 с точностью до секунды в заданном поясе."""
    return moment.astimezone(ZoneInfo(timezone)).replace(microsecond=0).isoformat()


# ---------- ответы ----------


class Empty(BaseModel):
    """Пустой объект успешного ответа."""


class HealthStatus(BaseModel):
    """Состояние сервиса."""

    status: str


class ErrorInfo(BaseModel):
    """Описание ошибки."""

    code: str
    message: str
    fields: dict[str, str] | None = None


class ApiErrorBody(BaseModel):
    """Тело ответа с ошибкой."""

    error: ErrorInfo


class User(BaseModel):
    """Пользователь."""

    id: str
    email: str
    role: Literal["seeker", "admin"]


class Option(BaseModel):
    """Элемент справочника."""

    code: str
    name: str


class Dictionaries(BaseModel):
    """Справочники фильтров."""

    regions: list[Option]
    employment_types: list[Option]
    schedules: list[Option]
    experience: list[Option]


class Consent(BaseModel):
    """Согласие на обработку ПДн."""

    version: str
    text: str
    published_at: str


class Resume(BaseModel):
    """Резюме."""

    file_name: str
    uploaded_at: str
    status: Literal["processing", "ready", "failed"]
    error_message: str | None


class MatchFilters(BaseModel):
    """Фильтры подбора в ответе (все поля обязательны)."""

    region_code: str | None
    region_codes: list[str]
    min_salary: int | None
    only_with_salary: bool
    employment_type: str | None
    schedule: str | None
    experience: str | None


class VacancyCard(BaseModel):
    """Карточка вакансии в подборе."""

    id: str
    title: str
    salary_from: int | None
    salary_to: int | None
    employer_name: str
    region_name: str
    published_at: str
    match_percent: int | None
    coverage_partial: bool = False
    unassessed_count: int = 0


class FavoriteVacancy(BaseModel):
    """Карточка вакансии в избранном (без степени соответствия)."""

    id: str
    title: str
    salary_from: int | None
    salary_to: int | None
    employer_name: str
    published_at: str


class MatchPage(BaseModel):
    """Страница результатов подбора."""

    run_id: str
    created_at: str
    filters: MatchFilters
    total: int
    page: int
    page_size: Literal[10]
    total_pages: int
    items: list[VacancyCard]


class RequirementOccurrence(BaseModel):
    """Provenance of a logical requirement, in half-open Unicode code point offsets."""

    source_field: str
    source_item_index: int | None
    span_start: int
    span_end: int
    offset_schema: str
    type: dm.RequirementType
    confidence: float | None
    modality: dm.Modality | None
    review: dm.RequirementReview | None = None


class NerSources(BaseModel):
    """Original strings used to resolve raw occurrence intervals."""

    requirements_raw: str
    skills_raw: list[str]


class ResumeQuoteSpan(BaseModel):
    """Selected resume chunk and its half-open Unicode code point offsets."""

    ord: int
    span_start: int
    span_end: int


class Requirement(BaseModel):
    """Требование вакансии и вердикт по нему."""

    number: int
    text: str
    status: Literal["covered", "partially_covered", "not_covered", "not_assessable"]
    resume_quote: str | None
    resume_quote_span: ResumeQuoteSpan | None = None
    evidence_spans: list[ResumeQuoteSpan] = Field(default_factory=list)
    decision_source: str | None = None
    confidence: float | None = None
    evaluated: bool = True
    evaluation_error: bool = False
    modality: dm.Modality | None = None
    occurrences: list[RequirementOccurrence] = Field(default_factory=list)


class SourceField(BaseModel):
    """Поле страницы вакансии."""

    label: str
    value: str


class VacancyDetail(BaseModel):
    """Страница вакансии."""

    id: str
    title: str
    salary_from: int | None
    salary_to: int | None
    employer_name: str
    published_at: str
    match_percent: int | None
    region_name: str
    source_url: str
    is_active: bool
    is_favorite: bool
    source_fields: list[SourceField]
    requirements: list[Requirement]
    ner_sources: NerSources | None = None
    coverage_partial: bool = False
    unassessed_count: int = 0
    has_ready_resume: bool = False
    score_known: float | None = None
    score_lower: float | None = None


class FavoriteItem(BaseModel):
    """Элемент избранного."""

    vacancy: FavoriteVacancy
    is_active: bool
    added_at: str


# ---------- запросы ----------

Email = Annotated[str, StringConstraints(strip_whitespace=True, max_length=254)]


class RegisterRequest(BaseModel):
    """Регистрация."""

    email: Email
    password: Annotated[str, StringConstraints(max_length=128)]
    consent_accepted: StrictBool
    consent_version: str


class LoginRequest(BaseModel):
    """Вход."""

    email: str
    password: str


class TokenRequest(BaseModel):
    """Токен из письма."""

    token: str


class EmailRequest(BaseModel):
    """Адрес электронной почты."""

    email: str


class PasswordResetConfirmRequest(BaseModel):
    """Подтверждение сброса пароля."""

    token: str
    new_password: str


class MatchFiltersRequest(BaseModel):
    """Фильтры подбора во входе (все поля необязательны)."""

    region_code: str | None = None
    region_codes: list[str] = Field(default_factory=list)
    min_salary: Annotated[StrictInt, Field(ge=0, le=MAX_SALARY)] | None = None
    only_with_salary: StrictBool = False
    employment_type: str | None = None
    schedule: str | None = None
    experience: str | None = None


class MatchRunRequest(BaseModel):
    """Запуск подбора."""

    filters: MatchFiltersRequest


class FavoriteRequest(BaseModel):
    """Добавление в избранное."""

    vacancy_id: Annotated[str, StringConstraints(max_length=64)]


# ---------- преобразования ----------


def user_out(user: dm.User) -> User:
    """Доменный пользователь → схема."""
    return User(id=user.id, email=user.email, role="admin" if user.role == dm.Role.ADMIN else "seeker")


def date_str(value: date) -> str:
    """Дата публикации ``YYYY-MM-DD``."""
    return value.isoformat()


RESUME_STATUS: dict[dm.ResumeStatus, Literal["processing", "ready", "failed"]] = {
    dm.ResumeStatus.PROCESSING: "processing",
    dm.ResumeStatus.READY: "ready",
    dm.ResumeStatus.FAILED: "failed",
}
REQUIREMENT_STATUS: dict[
    dm.RequirementStatus, Literal["covered", "partially_covered", "not_covered", "not_assessable"]
] = {
    dm.RequirementStatus.COVERED: "covered",
    dm.RequirementStatus.PARTIALLY_COVERED: "partially_covered",
    dm.RequirementStatus.NOT_COVERED: "not_covered",
    dm.RequirementStatus.NOT_ASSESSABLE: "not_assessable",
}


def resume_out(resume: dm.Resume, timezone: str) -> Resume:
    """Доменное резюме → схема."""
    return Resume(
        file_name=resume.file_name,
        uploaded_at=iso(resume.uploaded_at, timezone),
        status=RESUME_STATUS[resume.status],
        error_message=resume.error_message if resume.status == dm.ResumeStatus.FAILED else None,
    )


def filters_out(filters: dm.MatchFilters) -> MatchFilters:
    """Доменные фильтры → схема ответа."""
    codes = filters.selected_regions
    return MatchFilters(
        region_code=codes[0] if len(codes) == 1 else None,
        region_codes=list(codes),
        min_salary=filters.min_salary,
        only_with_salary=filters.only_with_salary,
        employment_type=filters.employment_type,
        schedule=filters.schedule,
        experience=filters.experience,
    )


def card_out(vacancy: dm.Vacancy, percent: int | None, unassessed_count: int = 0) -> VacancyCard:
    """Карточка вакансии подбора."""
    return VacancyCard(
        id=vacancy.id,
        title=vacancy.title,
        salary_from=vacancy.salary_from,
        salary_to=vacancy.salary_to,
        employer_name=vacancy.employer_name,
        region_name=vacancy.region_name,
        published_at=date_str(vacancy.published_at),
        match_percent=percent,
        unassessed_count=unassessed_count,
        coverage_partial=any(req.needs_review for req in vacancy.requirements),
    )


def favorite_vacancy_out(vacancy: dm.Vacancy) -> FavoriteVacancy:
    """Карточка вакансии избранного."""
    return FavoriteVacancy(
        id=vacancy.id,
        title=vacancy.title,
        salary_from=vacancy.salary_from,
        salary_to=vacancy.salary_to,
        employer_name=vacancy.employer_name,
        published_at=date_str(vacancy.published_at),
    )
