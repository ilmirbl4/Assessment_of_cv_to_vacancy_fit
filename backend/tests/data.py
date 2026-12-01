"""Reproducible, entirely synthetic resume and source fixtures."""

import io
import zipfile
from datetime import UTC, datetime, timedelta

from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

NOW = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
EMAIL = "seeker@example.test"
ADMIN = "admin@example.test"
PASSWORD = "SyntheticTest123"  # noqa: S105
MOSCOW = "7700000000000"
KAZAN = "1600000000000"
RU_TEXT = (
    "Разрабатывал сервисы на Python и писал SQL-запросы. Поддерживал тесты и анализировал ошибки обработки данных."
)
EN_TEXT = (
    "Developed Python services and wrote SQL queries. "
    "Maintained automated tests and investigated data processing errors."
)
REQUIREMENTS = "Python; SQL; Kubernetes"
LIMIT = 5_242_880


def docx(text=RU_TEXT, size=None):
    """Produce a genuine DOCX padded via an uncompressed ZIP member."""
    document = Document()
    document.add_paragraph(text)
    result = io.BytesIO()
    document.save(result)
    if size is not None:
        member = "test-padding.bin"
        overhead = 76 + 2 * len(member)
        with zipfile.ZipFile(result, "a") as archive:
            archive.writestr(member, b"\0" * (size - result.getbuffer().nbytes - overhead))
        assert result.getbuffer().nbytes == size
    return result.getvalue()


def pdf(text=EN_TEXT):
    """Write a one-page PDF with selectable ASCII text or an empty text layer."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    if text:
        name = NameObject
        page[name("/Resources")] = DictionaryObject(
            {
                name("/Font"): DictionaryObject(
                    {
                        name("/F1"): DictionaryObject(
                            {
                                name("/Type"): name("/Font"),
                                name("/Subtype"): name("/Type1"),
                                name("/BaseFont"): name("/Helvetica"),
                            }
                        ),
                    }
                ),
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 10 Tf 20 740 Td ({text}) Tj ET".encode("ascii"))
        page.replace_contents(stream)
    result = io.BytesIO()
    writer.write(result)
    return result.getvalue()


def vacancy(number, *, prefix="v", **changes):
    """Generate an API-shaped vacancy; larger numbers are published later."""
    source_id = f"{prefix}{number:03}"
    return {
        "id": source_id,
        "job-name": f"Тестовая вакансия {source_id}",
        "vac_url": f"https://trudvsem.ru/vacancy/card/1234567890123/{source_id}",
        "creation-date": (NOW.date() - timedelta(days=103 - number)).isoformat(),
        "date_modify": "2026-11-30T12:00:00+0300",
        "requirements": REQUIREMENTS,
        "company": {"name": "Учебный работодатель", "companycode": "1234567890123"},
        "region": {"name": "Москва", "region_code": MOSCOW},
        "category": {"specialisation": "Информационные технологии"},
        "employment": "Полная занятость",
        "schedule": "Полный рабочий день",
        "requirement": {"experience": 1},
        "salary_min": 70_000,
        "salary_max": 90_000,
        **changes,
    }


def catalog():
    """Generate one-factor contrasts plus vacancies for ranking and pagination."""
    differences = {
        1: {"region": {"name": "Республика Татарстан", "region_code": KAZAN}},
        2: {"salary_min": 40_000, "salary_max": 49_999},
        3: {"salary_min": None, "salary_max": None},
        4: {"employment": "Частичная занятость"},
        5: {"schedule": "Сменная работа"},
        6: {"requirement": {"experience": 0}},
        7: {"salary_max": None},
        8: {"salary_min": None},
        10: {"requirements": "Python"},
        102: {"requirements": "Python"},
    }
    return [vacancy(n, **differences.get(n, {})) for n in range(1, 103)]
