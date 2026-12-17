"""Справочники, подбор вакансий, страница вакансии и избранное."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Response

from app.api.deps import ContainerDep, Seeker
from app.api.routers.common import errors
from app.config import MAX_PAGE, PAGE_SIZE
from app.domain.models import MatchFilters as DomainFilters
from app.domain.models import RequirementStatus, RequirementVerdict
from app.ml.matcher import coverage_summary
from app.reference import EMPLOYMENT, EXPERIENCE, SCHEDULES
from app.schemas.models import (
    REQUIREMENT_STATUS,
    Dictionaries,
    Empty,
    FavoriteItem,
    FavoriteRequest,
    MatchPage,
    MatchRunRequest,
    NerSources,
    Option,
    Requirement,
    RequirementOccurrence,
    ResumeQuoteSpan,
    SourceField,
    VacancyDetail,
    card_out,
    date_str,
    favorite_vacancy_out,
    filters_out,
    iso,
)
from app.services.matching import MatchPageData

router = APIRouter()


def _page_out(data: MatchPageData, timezone: str) -> MatchPage:
    return MatchPage(
        run_id=data.run.id,
        created_at=iso(data.run.created_at, timezone),
        filters=filters_out(data.run.filters),
        total=len(data.run.results),
        page=data.page,
        page_size=PAGE_SIZE,
        total_pages=data.total_pages,
        items=[
            card_out(vacancy, result.match_percent, coverage_summary(result.verdicts).unassessed)
            for vacancy, result in data.items
        ],
    )


@router.get(
    "/dictionaries",
    response_model=Dictionaries,
    summary="Справочники фильтров",
    description="Регионы, типы занятости, графики работы и требуемый опыт.",
)
async def dictionaries(response: Response, container: ContainerDep) -> Dictionaries:
    """Справочники фильтров."""
    response.headers["Cache-Control"] = "no-store"
    return Dictionaries(
        regions=[Option(code=o.code, name=o.name) for o in await container.repos.vacancies.list_regions()],
        employment_types=[Option(code=o.code, name=o.name) for o in EMPLOYMENT],
        schedules=[Option(code=o.code, name=o.name) for o in SCHEDULES],
        experience=[Option(code=o.code, name=o.name) for o in EXPERIENCE],
    )


@router.post(
    "/matching/runs",
    status_code=201,
    response_model=MatchPage,
    summary="Запуск подбора",
    description="Подбирает вакансии под резюме и фильтры с учётом настроенного лимита кандидатов. "
    "Возвращает первую страницу.",
    responses=errors(401, 403, 409, 422),
)
async def start_matching(body: MatchRunRequest, user: Seeker, container: ContainerDep) -> MatchPage:
    """Запуск подбора."""
    f = body.filters
    filters = DomainFilters(
        region_code=f.region_code,
        min_salary=f.min_salary,
        only_with_salary=f.only_with_salary,
        employment_type=f.employment_type,
        schedule=f.schedule,
        experience=f.experience,
        region_codes=tuple(dict.fromkeys(f.region_codes)),
    )
    data = await container.matching.start(user, filters)
    return _page_out(data, container.settings.app_timezone)


@router.get(
    "/matching/runs/current",
    response_model=MatchPage,
    summary="Страница текущего подбора",
    description="Возвращает страницу результатов последнего подбора пользователя.",
    responses=errors(401, 403, 404, 422),
)
async def current_matching(
    user: Seeker, container: ContainerDep, page: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 1
) -> MatchPage:
    """Страница текущего подбора."""
    return _page_out(await container.matching.current(user, page), container.settings.app_timezone)


@router.get(
    "/vacancies/{vacancy_id:path}",
    response_model=VacancyDetail,
    summary="Страница вакансии",
    description="Вакансия со всеми полями источника и вердиктами по требованиям.",
    responses=errors(401, 403, 404),
)
async def vacancy_detail(vacancy_id: str, user: Seeker, container: ContainerDep) -> VacancyDetail:
    """Страница вакансии."""
    data = await container.matching.detail(user, vacancy_id)
    v = data.vacancy
    fragments = {f.ord: f for f in data.resume_fragments}
    coverage = coverage_summary(data.verdicts)
    positive = (RequirementStatus.COVERED, RequirementStatus.PARTIALLY_COVERED)

    def _best_ord_for_span(sa: int, sb: int, fallback: int | None) -> int:
        best_ord = fallback if fallback is not None else 0
        best_ov = -1
        for frag in data.resume_fragments:
            ov = max(0, min(frag.span_end, sb) - max(frag.span_start, sa))
            if ov > best_ov:
                best_ov = ov
                best_ord = frag.ord
        return best_ord

    def _evidence_spans(r: RequirementVerdict) -> list[ResumeQuoteSpan]:
        if r.status not in positive or r.evaluation_error:
            return []
        if r.quote_spans:
            return [
                ResumeQuoteSpan(
                    ord=_best_ord_for_span(sa, sb, r.fragment_ord),
                    span_start=sa,
                    span_end=sb,
                )
                for sa, sb in r.quote_spans
            ]
        if r.fragment_ord is not None and (f := fragments.get(r.fragment_ord)) and f.text == r.resume_quote:
            return [ResumeQuoteSpan(ord=f.ord, span_start=f.span_start, span_end=f.span_end)]
        return []

    return VacancyDetail(
        id=v.id,
        title=v.title,
        salary_from=v.salary_from,
        salary_to=v.salary_to,
        employer_name=v.employer_name,
        published_at=date_str(v.published_at),
        match_percent=data.match_percent,
        unassessed_count=coverage.unassessed if data.has_ready_resume else 0,
        score_known=None if coverage.known is None else 100 * coverage.known,
        score_lower=None if coverage.lower is None else 100 * coverage.lower,
        has_ready_resume=data.has_ready_resume,
        coverage_partial=any(req.needs_review for req in v.requirements),
        region_name=v.region_name,
        source_url=v.source_url,
        is_active=v.is_active,
        is_favorite=data.is_favorite,
        source_fields=[SourceField(label=f.label, value=f.value) for f in v.source_fields],
        requirements=[
            Requirement(
                number=r.number,
                text=r.text,
                status=REQUIREMENT_STATUS[r.status],
                resume_quote=r.resume_quote if r.status in positive and not r.evaluation_error else None,
                resume_quote_span=(spans[0] if (spans := _evidence_spans(r)) else None),
                evidence_spans=spans,
                decision_source=r.decision_source,
                confidence=r.confidence,
                evaluation_error=r.evaluation_error,
                evaluated=(
                    data.has_ready_resume
                    and not r.evaluation_error
                    and (data.match_percent is not None or r.status.value == "not_assessable")
                    and (r.requirement is None or r.requirement.should_score)
                ),
                modality=r.requirement.modality if r.requirement else None,
                occurrences=[
                    RequirementOccurrence(
                        source_field=occ.source_field,
                        source_item_index=occ.source_item_index,
                        span_start=occ.span_start,
                        span_end=occ.span_end,
                        offset_schema=occ.offset_schema,
                        type=occ.type,
                        confidence=occ.confidence,
                        modality=occ.modality,
                        review=occ.review,
                    )
                    for occ in (r.requirement, *r.requirement.occurrences)
                ]
                if r.requirement is not None
                else [],
            )
            for r in data.verdicts
        ],
        ner_sources=NerSources(
            requirements_raw=v.ner_input.requirements_raw,
            skills_raw=list(v.ner_input.skills_raw),
        )
        if v.ner_input is not None
        else None,
    )


@router.get(
    "/favorites",
    response_model=list[FavoriteItem],
    summary="Избранное",
    description="Избранные вакансии по убыванию даты добавления.",
    responses=errors(401, 403),
)
async def list_favorites(user: Seeker, container: ContainerDep) -> list[FavoriteItem]:
    """Список избранного."""
    tz = container.settings.app_timezone
    return [
        FavoriteItem(vacancy=favorite_vacancy_out(v), is_active=v.is_active, added_at=iso(fav.added_at, tz))
        for fav, v in await container.matching.favorites(user)
    ]


@router.post(
    "/favorites",
    status_code=201,
    response_model=Empty,
    summary="Добавить в избранное",
    description="Добавляет вакансию в избранное.",
    responses=errors(401, 403, 404, 409, 422),
)
async def add_favorite(body: FavoriteRequest, user: Seeker, container: ContainerDep) -> Empty:
    """Добавление в избранное."""
    await container.matching.add_favorite(user, body.vacancy_id)
    return Empty()


@router.delete(
    "/favorites/{vacancy_id}",
    status_code=204,
    response_class=Response,
    summary="Удалить из избранного",
    description="Удаляет вакансию из избранного; повторное удаление не считается ошибкой.",
    responses=errors(401, 403),
)
async def remove_favorite(vacancy_id: str, user: Seeker, container: ContainerDep) -> Response:
    """Удаление из избранного."""
    await container.matching.remove_favorite(user, vacancy_id)
    return Response(status_code=204)
