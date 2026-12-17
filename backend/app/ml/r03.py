"""Title and duty cleaning from the Candidate Retrieval R03 corpus builder."""

import html
import json
import re
import unicodedata
from collections.abc import Mapping
from typing import Any

_TAG = re.compile(r"<[^>]+>")
_ZERO = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\xad\x00]")
_PATTERNS = [
    re.compile(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", re.I),
    re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-zа-я]{2,}\b|(?:https?://|www\.)\S+", re.I),
    re.compile(r"(?<!\w)(?:\+7|8)[\s(.-]*\d{3}[\s) .-]*\d{3}[\s.-]*\d{2}[\s.-]*\d{2}(?!\d)"),
    re.compile(r"(?i)\d[\d\s.,]*(?:\s*[-–—]\s*\d[\d\s.,]*)?\s*(?:тыс\.?\s*)?(?:руб(?:лей|ля|ль)?\.?|₽)(?!\w)"),
]


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    value = unicodedata.normalize("NFKC", html.unescape(_TAG.sub(" ", html.unescape(str(value)))))
    return " ".join(_ZERO.sub("", value).split())


def render_r03(title: str, duties: str) -> str:
    """Render the prepared R03 fields in order, omitting empty fields."""
    return "\n".join(f"{label}: {value}" for label, value in (("Название", title), ("Обязанности", duties)) if value)


def r03_from_vacancy(raw: Mapping[str, Any]) -> str:
    """Build R03 from the inner Trudvsem object with corpus metadata redaction."""
    company = raw.get("company")
    region = raw.get("region")
    contacts = raw.get("contact_list")
    values = [raw.get(k) for k in ("id", "code_profession", "contact_person", "salary")]
    if isinstance(region, Mapping):
        values.extend(region.get(k) for k in ("name", "region_code"))
    if isinstance(company, Mapping):
        values.extend(company.get(k) for k in ("name", "inn", "ogrn", "kpp", "companycode", "email", "url", "site"))
    if isinstance(contacts, list):
        values.extend(item.get("contact_value") for item in contacts if isinstance(item, Mapping))
    # Process longer values first, stabilizing equal-length values from the experiment's set.
    literals = sorted({text for value in values if len(text := _clean(value)) >= 3}, key=lambda t: (-len(t), t))

    def redact(value: Any) -> str:
        text = _clean(value)
        for literal in literals:
            text = re.sub(r"(?<!\w)" + re.escape(literal) + r"(?!\w)", " ", text, flags=re.I)
        for pattern in _PATTERNS:
            text = pattern.sub(" ", text)
        return " ".join(text.split()).strip(" ,;:-")

    return render_r03(redact(raw.get("job-name")), redact(raw.get("duty")))
