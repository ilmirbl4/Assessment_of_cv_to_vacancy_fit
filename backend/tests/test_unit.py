"""Model-independent structural and functional checks."""

from datetime import UTC, datetime, timedelta
from io import BytesIO

import httpx
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject

from app.collector.client import ApiClient, NonJsonError, PageFailedError, WindowExceededError, check_window
from app.collector.normalizer import InvalidVacancyError, normalize
from app.collector.scheduler import next_full_run
from app.documents.extract import extract_docx, extract_pdf, normalize_text
from app.domain.models import RequirementStatus, RequirementType, VacancyRequirement
from app.ml.fragments import RuleResumeSegmenter
from app.ml.matcher import MatcherConfig, RequirementMatcher
from app.monitoring.statistics import indicator, psi
from tests.conftest import Encoder
from tests.data import EN_TEXT, RU_TEXT, docx, pdf, vacancy

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("content", "extract", "expected"),
    [
        (docx(), extract_docx, RU_TEXT),
        (pdf(), extract_pdf, EN_TEXT),
        (pdf(""), extract_pdf, ""),
    ],
    ids=["DOC-01-docx", "DOC-02-pdf", "DOC-03-no-layer"],
)
def test_extract_documents(content, extract, expected):
    assert normalize_text(extract(content)) == expected


def test_extract_pdf_reassembles_positioned_words():
    lines = ["Developed Python services.", "Maintained automated tests."]
    writer = PdfWriter(BytesIO(pdf()))
    operations = []
    for row, line in enumerate(lines):
        x = 20
        for column, word in enumerate(line.split()):
            y = 740 - row * 32 - (column % 2) * 9
            operations.append(f"BT /F1 10 Tf 1 0 0 1 {x} {y} Tm ({word}) Tj ET")
            x += 6 * (len(word) + 1)
    stream = DecodedStreamObject()
    stream.set_data("\n".join(operations).encode("ascii"))
    writer.pages[0].replace_contents(stream)
    content = BytesIO()
    writer.write(content)

    assert normalize_text(extract_pdf(content.getvalue())).split("\n\n") == lines


def test_DOC_04_fragments_preserve_source_spans():
    fragments = RuleResumeSegmenter().split(RU_TEXT)
    assert len(fragments) >= 2
    assert [f.ord for f in fragments] == list(range(len(fragments)))
    assert all(RU_TEXT[f.span_start : f.span_end] == f.text for f in fragments)


@pytest.mark.parametrize(
    ("score", "status", "percent"),
    [
        (0.0, RequirementStatus.NOT_COVERED, 0),
        (0.449, RequirementStatus.NOT_COVERED, 0),
        (0.45, RequirementStatus.PARTIALLY_COVERED, 50),
        (0.749, RequirementStatus.PARTIALLY_COVERED, 50),
        (0.75, RequirementStatus.COVERED, 100),
        (1.0, RequirementStatus.COVERED, 100),
    ],
    ids=["ML-01-zero", "ML-02-below-partial", "ML-03-at-partial", "ML-04-below-full", "ML-05-at-full", "ML-06-one"],
)
def test_verdict_thresholds(score, status, percent):
    class FixedScorer:
        def score(self, pairs):
            return [score] * len(pairs)

    text = "Опыт разработки на Python"
    requirement = VacancyRequirement(RequirementType.HARD_SKILL, "Python", "requirements", 0, 6)
    matcher = RequirementMatcher(FixedScorer(), MatcherConfig(), Encoder())
    (result,) = matcher.match([("v", [requirement])], [text], {"Python": (1, 0, 0)})
    (verdict,) = result.verdicts
    assert result.match_percent == percent
    assert verdict.status == status
    assert verdict.resume_quote == (None if percent == 0 else text)


def test_COL_01_normalize_known_source_json():
    item = normalize(vacancy(1, salary_min=90_000, salary_max=60_000))
    assert item.id == "v001"
    assert item.date_modify == datetime(2026, 11, 30, 9, tzinfo=UTC)
    assert item.salary_from == 60_000 and item.salary_to == 90_000
    assert item.region_code == "7700000000000"
    assert item.schedule_code == "fullDay"
    assert item.experience_code == "between1And3"
    assert item.employment_code == "full"
    assert item.employer_name == "Учебный работодатель"


@pytest.mark.parametrize("changes", [{"vac_url": ""}, {"date_modify": "broken"}], ids=["COL-02-url", "COL-03-date"])
def test_normalize_rejects_bad_vacancy(changes):
    with pytest.raises(InvalidVacancyError):
        normalize(vacancy(1, **changes))


def test_COL_04_check_window():
    check_window(99, 100)
    with pytest.raises(WindowExceededError):
        check_window(100, 100)


@pytest.mark.parametrize(
    ("statuses", "expected", "attempts"),
    [
        ([503, 200], None, 2),
        ([503, 503], PageFailedError, 2),
        ([200], NonJsonError, 1),
    ],
    ids=["COL-05-retry", "COL-06-unavailable", "COL-07-bad-json"],
)
def test_source_retry_policy(statuses, expected, attempts):
    replies = iter(statuses)
    calls = []

    def respond(request):
        calls.append(request)
        status = next(replies)
        if expected is NonJsonError:
            return httpx.Response(200, text="html")
        return httpx.Response(
            status, json={"meta": {"total": 1}, "results": {"vacancies": [{"vacancy": {"id": "v001"}}]}}
        )

    client = ApiClient(
        "https://source.example.test", transport=httpx.MockTransport(respond), sleep=lambda _: None, max_attempts=2
    )
    try:
        if expected is None:
            result = client.fetch("/vacancies")
            assert result.total == 1
            assert result.vacancies == [{"id": "v001"}]
        else:
            with pytest.raises(expected):
                client.fetch("/vacancies")
        assert len(calls) == attempts
        assert client.stats.retries == attempts - 1
    finally:
        client.close()


def test_COL_08_daily_full_schedule():
    start = datetime(2026, 11, 30, 23, 59, tzinfo=UTC)
    next_run = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    assert next_full_run(start, "03:00", "Europe/Moscow") == next_run
    assert next_full_run(next_run, "03:00", "Europe/Moscow") == next_run + timedelta(days=1)


def test_MON_01_psi_independent_result():
    # 2 terms 0.25 ln(2) and 0.25 ln(1.5).
    assert psi([0.25, 0.75], [0.50, 0.50]) == pytest.approx(0.2746530721670274)
    assert psi([0.25, 0.75], [0.25, 0.75]) == 0.0


@pytest.mark.parametrize("count", [9, 10, 11], ids=["MON-02-small", "MON-03-at-minimum", "MON-04-above-minimum"])
def test_indicator_sample_boundary(count):
    result = indicator("fixture", "Счётчик", list(range(count)), list(range(count)), 10)
    if count < 10:
        assert result["status"] == "insufficient_data"
        assert result["reason"]
        assert result["psi"] is None
    else:
        assert result["status"] == "ready"
        assert result["psi"] == 0.0
