"""Production E4 coverage architecture: Gate LR + Typed Specialized Handlers + Frozen LR3 fallback.

Implements the exact locked algorithm and parameters from Stage B / Stage B+ without modifications:
  1. Gate LR (gate_lr.joblib, threshold P(NA) >= 0.450755143029518) -> NOT_ASSESSABLE.
  2. One-time ResumeProfile structured extraction (atomic lossless line/sentence spans <= 64 USER2 tokens).
  3. Specialized typed handlers (QUALIFICATION, LANGUAGE, CERTIFICATION, EDUCATION, EXPERIENCE,
     HARD_SKILL, SOFT_SKILL) with explicit ABSTAIN distinct from NOT_ASSESSABLE and NOT_COVERED.
  4. Frozen Stage B LR3 fallback (17 PairFeatures + StandardScaler + LR3 weights, C > P > N aggregation)
     invoked exclusively when a typed handler returns ABSTAIN.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from joblib.numpy_pickle import NumpyArrayWrapper, NumpyUnpickler
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from app.domain.models import RequirementStatus
from app.ml.artifacts import fingerprint
from app.ml.retrieval import CANDIDATE_COSINE_THRESHOLD, CHUNK_COSINE_THRESHOLD, CHUNK_LIMIT, CHUNK_OVERLAP, CHUNK_WIDTH

ARTIFACT_KEY = "e4-coverage"
MODEL_NAME = "e4-typed-lr3"
E4_CACHE_SCHEMA = "e4-typed-lr3-v1"

LABELS = ("COVERED", "PARTIALLY_COVERED", "NOT_COVERED", "NOT_ASSESSABLE")
ABSTAIN = 4
TYPES = ("HARD_SKILL", "SOFT_SKILL", "EXPERIENCE", "EDUCATION", "LANGUAGE", "CERTIFICATION")
NEG_WORDS = frozenset({"не", "нет", "без", "отсутствует"})
NEG_TOKENS = frozenset({"не", "нет", "без", "отсутствует", "отсутствие", "отсутствием", "никаких"})

E4_COVERAGE_PROFILE = {
    "architecture": "gate-lr-then-typed-rules-then-lr3-fallback",
    "aggregation": "rule-direct-or-lr3-c-gt-p-gt-n",
    "evidence": "atomic-resume-spans-or-winning-chunk",
    "coverage": "credit-1-0.5-0-lower-all-applicable-strict-100",
    "cache": E4_CACHE_SCHEMA,
}

# ---------------------------------------------------------------------------
# Exact Stage B+ Text Normalization, Stemming, Negation & Numeric Constraints
# ---------------------------------------------------------------------------
WORD_RE = re.compile(r"[^\W_]+")
NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")

STOPWORDS = frozenset(
    {
        "и",
        "в",
        "во",
        "на",
        "с",
        "со",
        "по",
        "для",
        "от",
        "до",
        "из",
        "к",
        "ко",
        "у",
        "о",
        "об",
        "обо",
        "при",
        "или",
        "либо",
        "а",
        "но",
        "да",
        "как",
        "так",
        "же",
        "ли",
        "бы",
        "то",
        "за",
        "над",
        "под",
        "между",
        "через",
        "после",
        "перед",
        "около",
        "среди",
        "внутри",
        "вне",
        "кроме",
        "включая",
        "это",
        "этот",
        "эта",
        "эти",
        "этих",
        "этим",
        "тот",
        "та",
        "те",
        "тех",
        "все",
        "всех",
        "всей",
        "свой",
        "своих",
        "своей",
        "своего",
        "его",
        "ее",
        "их",
        "который",
        "которая",
        "которые",
        "которых",
        "быть",
        "есть",
        "был",
        "была",
        "были",
        "будет",
        "может",
        "должен",
        "должна",
        "должны",
        "знание",
        "знания",
        "знаний",
        "знать",
        "знаком",
        "знакомство",
        "умение",
        "умения",
        "уметь",
        "навык",
        "навыки",
        "навыков",
        "навыками",
        "владение",
        "владеть",
        "уверенный",
        "уверенное",
        "уверенного",
        "базовый",
        "базовые",
        "наличие",
        "иметь",
        "имеющий",
        "имеющие",
        "опыт",
        "опыта",
        "стаж",
        "стажа",
        "работа",
        "работы",
        "работе",
        "работать",
        "рабочий",
        "рабочих",
        "область",
        "области",
        "сфера",
        "сфере",
        "направление",
        "направлению",
        "часть",
        "части",
        "основа",
        "основы",
        "основ",
        "правило",
        "правила",
        "правил",
        "порядок",
        "порядка",
        "принцип",
        "принципы",
        "принципов",
        "норма",
        "нормы",
        "норм",
        "требование",
        "требования",
        "требований",
        "способность",
        "готовность",
        "желание",
        "стремление",
        "обязателен",
        "обязательно",
        "желателен",
        "желательно",
        "приветствуется",
        "преимуществом",
        "уровень",
        "уровне",
        "уровня",
        "высокий",
        "высоком",
        "хороший",
        "хорошее",
        "проведение",
        "проведения",
        "выполнение",
        "выполнения",
        "осуществление",
        "осуществления",
        "обеспечение",
        "обеспечения",
        "организация",
        "организации",
        "соблюдение",
        "соблюдения",
        "использование",
        "использования",
        "использованием",
        "применение",
        "применения",
        "применением",
        "участие",
        "участия",
        "понимание",
        "понимания",
        "ведение",
        "ведения",
        "контроль",
        "контроля",
        "соответствующий",
        "соответствующей",
        "соответствии",
        "установленный",
        "установленном",
        "действующий",
        "действующей",
        "действующих",
        "действующего",
        "современный",
        "современных",
        "различный",
        "различных",
        "основной",
        "основных",
        "основные",
        "общий",
        "общие",
        "общих",
        "профессиональный",
        "профессиональной",
        "профессионального",
        "профессиональных",
        "специальность",
        "специальности",
        "профессия",
        "профессии",
        "должность",
        "должности",
        "не",
        "нет",
        "без",
        "менее",
        "более",
        "свыше",
        "год",
        "года",
        "лет",
        "месяц",
        "месяца",
        "месяцев",
    }
)

_RU_ENDINGS = (
    "иями",
    "ями",
    "ами",
    "его",
    "ого",
    "ему",
    "ому",
    "ыми",
    "ими",
    "ать",
    "ять",
    "ить",
    "еть",
    "уть",
    "ться",
    "тся",
    "вши",
    "ивш",
    "ывш",
    "ющ",
    "ащ",
    "ящ",
    "ущ",
    "ем",
    "им",
    "ом",
    "ым",
    "ая",
    "яя",
    "ое",
    "ее",
    "ые",
    "ие",
    "ой",
    "ей",
    "ий",
    "ый",
    "ую",
    "юю",
    "ам",
    "ям",
    "ах",
    "ях",
    "ов",
    "ев",
    "ии",
    "ия",
    "ию",
    "ием",
    "ью",
    "ья",
    "ье",
    "ла",
    "ли",
    "ло",
    "ть",
    "ти",
    "а",
    "я",
    "о",
    "е",
    "ы",
    "и",
    "у",
    "ю",
    "й",
    "ь",
)

ROMAN_TO_INT = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}
WORD_NUM_TO_INT = {
    "один": 1,
    "одного": 1,
    "одной": 1,
    "первый": 1,
    "первой": 1,
    "первого": 1,
    "первая": 1,
    "два": 2,
    "двух": 2,
    "второй": 2,
    "второго": 2,
    "вторая": 2,
    "три": 3,
    "трех": 3,
    "третий": 3,
    "третьего": 3,
    "третья": 3,
    "четыре": 4,
    "четырех": 4,
    "четвертый": 4,
    "четвертого": 4,
    "пять": 5,
    "пяти": 5,
    "пятый": 5,
    "пятого": 5,
    "шесть": 6,
    "шести": 6,
    "семь": 7,
    "семи": 7,
    "восемь": 8,
    "десять": 10,
    "полгода": 0.5,
    "полугода": 0.5,
}


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_req_type(req_type: str) -> str:
    """Map domain RequirementType ('CERTIFICATE') to Stage B/B+ feature name ('CERTIFICATION')."""
    if req_type == "CERTIFICATE":
        return "CERTIFICATION"
    return req_type


def gate_norm(text: str) -> str:
    """Normalize text for Gate LR caching and inference."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def gate_text_hash(text: str) -> str:
    """Compute SHA-256 hex digest of normalized Gate LR input."""
    return hashlib.sha256(gate_norm(text).encode("utf-8")).hexdigest()


def norm_text(s: str) -> str:
    """Normalize Unicode text and lowercase with ё->е folding."""
    return unicodedata.normalize("NFKC", s).casefold().replace("ё", "е")


@lru_cache(maxsize=32000)
def norm_tokens(s: str) -> tuple[str, ...]:
    """Tokenize normalized text into word tokens."""
    return tuple(WORD_RE.findall(norm_text(s)))


@lru_cache(maxsize=64000)
def stem_word(w: str) -> str:
    """Return lightweight Russian/English stem for a token."""
    if len(w) <= 3 or w.isdigit():
        return w
    if not any("а" <= ch <= "я" for ch in w):
        return w.rstrip("s") if len(w) > 4 else w
    for suf in _RU_ENDINGS:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            base = w[: -len(suf)]
            for adj in ("тельн", "ическ", "онн", "енн", "ск", "н"):
                if base.endswith(adj) and len(base) - len(adj) >= 4:
                    return base[: -len(adj)]
            return base
    return w


@lru_cache(maxsize=32000)
def stem_seq(s: str) -> tuple[str, ...]:
    """Return sequence of stemmed tokens for text."""
    return tuple(stem_word(w) for w in norm_tokens(s))


@lru_cache(maxsize=32000)
def key_tokens_and_stems(s: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract non-stopword tokens and their stems."""
    toks = norm_tokens(s)
    kt = []
    ks = []
    for w in toks:
        if w in STOPWORDS or (len(w) <= 1 and not w.isdigit()):
            continue
        if w.isdigit():
            continue
        kt.append(w)
        ks.append(stem_word(w))
    return tuple(kt), tuple(ks)


def has_negated_stem(text: str, target_stems: set[str], window: int = 3) -> bool:
    """Check if any target stem appears within a negation window."""
    if not target_stems:
        return False
    toks = norm_tokens(text)
    stems = [stem_word(t) for t in toks]
    for idx, st in enumerate(stems):
        if st in target_stems:
            lo = max(0, idx - window)
            if any(toks[k] in NEG_TOKENS for k in range(lo, idx)):
                return True
    return False


_LOWER_BOUND_RE = re.compile(
    r"(?:от|не\s+менее|свыше|более|старше|минимум)\s*(\d+(?:[.,]\d+)?)"
    r"(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?(?:\s*[-хxгомуй]+)?\s*"
    r"(лет|года?|г\.|месяц\w*|мес\.?)",
    re.I,
)
_RANGE_DUR_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*[-–]\s*(\d+(?:[.,]\d+)?)\s*(лет|года?|месяц\w*)", re.I)
_PLAIN_DUR_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)(?:\s*[-хxгомуй]+)?\s*(лет|года?|месяц\w*)", re.I)
_WORD_DUR_RE = re.compile(
    r"(?:не\s+менее|от|более)?\s*\b(одного|одной|двух|трех|четырех|пяти|шести|полугода|полгода)\s*(лет|года?|месяц\w*)?",
    re.I,
)
_EXACT_ID_NUM_RE = re.compile(r"\b(\d+[а-яa-z]+|[а-яa-z]+\d+|\d+(?:[.,]\d+)?)\b", re.I)


def parse_required_months(text: str) -> tuple[float | None, bool]:
    """Parse required experience duration in months and no-experience flag."""
    nt = norm_text(text)
    if re.search(r"\bбез\s+(?:предъявления\s+)?(?:требован\w+\s+к\s+)?(?:опыт\w*|стаж\w*)", nt):
        return 0.0, True

    m = _LOWER_BOUND_RE.search(nt)
    if m:
        val = float(m.group(1).replace(",", "."))
        unit = m.group(2)
        return (val * 12.0 if unit.startswith(("л", "г")) else val), False

    m = _RANGE_DUR_RE.search(nt)
    if m:
        val = float(m.group(1).replace(",", "."))
        unit = m.group(3)
        return (val * 12.0 if unit.startswith(("л", "г")) else val), False

    m = _PLAIN_DUR_RE.search(nt)
    if m:
        val = float(m.group(1).replace(",", "."))
        unit = m.group(2)
        return (val * 12.0 if unit.startswith(("л", "г")) else val), False

    m = _WORD_DUR_RE.search(nt)
    if m:
        w = m.group(1)
        unit = m.group(2) or "год"
        if w in ("полгода", "полугода"):
            return 6.0, False
        if m.group(2):
            val = float(WORD_NUM_TO_INT[w])
            return (val * 12.0 if unit.startswith(("л", "г")) else val), False

    return None, False


def extract_numeric_constraints(text: str) -> dict[str, Any]:
    """Extract duration and exact code constraints from requirement text."""
    nt = norm_text(text)
    min_months, no_exp = parse_required_months(nt)
    dur_spans = [m.span() for m in _LOWER_BOUND_RE.finditer(nt)] + [m.span() for m in _PLAIN_DUR_RE.finditer(nt)]

    def in_dur(pos: tuple[int, int]) -> bool:
        return any(pos[0] >= a and pos[1] <= b for a, b in dur_spans)

    exact_codes: set[str] = set()
    for m in _EXACT_ID_NUM_RE.finditer(nt):
        if in_dur(m.span()):
            continue
        tok = m.group(1).replace(",", ".")
        if any(c.isdigit() for c in tok):
            exact_codes.add(tok)
    return {"min_months": min_months, "no_exp": no_exp, "exact_codes": exact_codes}


# ---------------------------------------------------------------------------
# One-Time Structured ResumeProfile (Exact Stage B+ Implementation)
# ---------------------------------------------------------------------------
REF_YEAR = 2026
REF_MONTH = 6
REF_YM = REF_YEAR * 12 + REF_MONTH

MONTH_MAP = {
    "январ": 1,
    "феврал": 2,
    "март": 3,
    "апрел": 4,
    "ма": 5,
    "май": 5,
    "мая": 5,
    "мае": 5,
    "июн": 6,
    "июл": 7,
    "август": 8,
    "сентябр": 9,
    "октябр": 10,
    "ноябр": 11,
    "декабр": 12,
}

_WISH_SPLIT_RE = re.compile(
    r"(?:[;.]|\s+—\s+|\s+)?\b(?:рассматриваю\s+переход|хочу\s+перейти|планирую\s+переход|"
    r"ищу\s+(?:начальную\s+)?(?:позицию|работу|должность)|при\s+переходе\s+хочу\s+освоить)\b.*$",
    re.I,
)

_PRACTICE_RE = re.compile(
    r"\b(?:учебн\w*\s+практик\w*|производственн\w*\s+практик\w*|практик\w*\s+с\s+наставником|"
    r"практик\w*\s+в\s+|стажировк\w*|дипломн\w*\s+работ\w*)\b",
    re.I,
)

_ISO_RANGE_RE = re.compile(
    r"\b(19\d{2}|20\d{2})[-./](0[1-9]|1[0-2])\s*[—–-]\s*"
    r"(?:(19\d{2}|20\d{2})[-./](0[1-9]|1[0-2])|(настоящ\w*\s+врем\w*|по\s+н\.?\s*в\.?))",
    re.I,
)
_MON_WORDS = (
    r"(?:январ[ьяею]?|феврал[ьяею]?|март[аеу]?|апрел[ьяею]?|ма[йяею]|июн[ьяею]?|"
    r"июл[ьяею]?|август[аеу]?|сентябр[ьяею]?|октябр[ьяею]?|ноябр[ьяею]?|декабр[ьяею]?)"
)
_RU_MON_YEAR_RANGE_RE = re.compile(
    rf"(?:с\s+)?({_MON_WORDS})\s+(19\d{{2}}|20\d{{2}})(?:\s*(?:г\.?|года))?\s*"
    rf"(?:[—–-]|\s+по\s+)\s*"
    rf"(?:({_MON_WORDS})\s+(19\d{{2}}|20\d{{2}})(?:\s*(?:г\.?|года))?|(настоящ\w*\s+врем\w*|по\s+н\.?\s*в\.?))",
    re.I,
)
_RU_MON_SAME_YEAR_RE = re.compile(rf"\b({_MON_WORDS})\s*[—–-]\s*({_MON_WORDS})\s+(19\d{{2}}|20\d{{2}})\b", re.I)
_SINCE_MON_YEAR_RE = re.compile(rf"\bс\s+({_MON_WORDS})\s+(19\d{{2}}|20\d{{2}})\s*(?:г\.?|года)\b(?!\s*по\b)", re.I)
_SINCE_YEAR_WORK_RE = re.compile(
    r"(?:работаю[^.\n]{0,50}?\bс\s+(19\d{2}|20\d{2})\s*(?:г\.?|года)|\bс\s+(19\d{2}|20\d{2})\s*(?:г\.?|года)\s+работаю)",
    re.I,
)

LANGUAGE_PATTERNS: dict[str, re.Pattern[str]] = {
    "en": re.compile(r"\b(?:английск\w*|english)\b", re.I),
    "de": re.compile(r"\b(?:немецк\w*|german|deutsch)\b", re.I),
    "fr": re.compile(r"\b(?:французск\w*|french)\b", re.I),
    "zh": re.compile(r"\b(?:китайск\w*|chinese)\b", re.I),
    "es": re.compile(r"\b(?:испанск\w*|spanish)\b", re.I),
    "it": re.compile(r"\b(?:итальянск\w*|italian)\b", re.I),
    "ar": re.compile(r"\b(?:арабск\w*|arabic)\b", re.I),
    "tr": re.compile(r"\b(?:турецк\w*|turkish)\b", re.I),
    "ja": re.compile(r"\b(?:японск\w*|japanese)\b", re.I),
    "ko": re.compile(r"\b(?:корейск\w*|korean)\b", re.I),
    "hi": re.compile(r"\b(?:хинди|hindi)\b", re.I),
    "vi": re.compile(r"\b(?:вьетнамск\w*|vietnamese)\b", re.I),
    "pt": re.compile(r"\b(?:португальск\w*|portuguese)\b", re.I),
    "pl": re.compile(r"\b(?:польск\w*|polish)\b", re.I),
    "tt": re.compile(r"\b(?:татарск\w*)\b", re.I),
    "ba": re.compile(r"\b(?:башкирск\w*)\b", re.I),
    "kk": re.compile(r"\b(?:казахск\w*)\b", re.I),
    "uz": re.compile(r"\b(?:узбекск\w*)\b", re.I),
    "ru": re.compile(
        r"(?:\bрусск\w*\s+язык\w*|\bязык\w*\s+русск\w*|"
        r"государственн\w*\s+язык\w*\s+(?:российск\w*\s+федерац\w*|рф)\b)",
        re.I,
    ),
}

EDU_DOMAINS: dict[str, tuple[str, ...]] = {
    "med": (
        "медицин",
        "лечеб",
        "педиатр",
        "сестрин",
        "стоматолог",
        "фармацевт",
        "акушер",
        "гинеколог",
        "терапи",
        "хирург",
        "кардиолог",
        "фельдшер",
    ),
    "law": ("юрид", "юриспруденц", "правов", "правовед", "судеб", "уголовн", "гражданск"),
    "econ": ("эконом", "финанс", "бухгалтер", "налог", "кредит", "аудит", "банков"),
    "ped": ("педагог", "учител", "воспитател", "дошкольн", "преподава"),
    "tech": (
        "технич",
        "технолог",
        "инженер",
        "машиностр",
        "механ",
        "электро",
        "теплотехн",
        "теплов",
        "автоматиз",
        "приборостр",
        "металлург",
        "свароч",
        "радиотехн",
        "энергет",
    ),
    "build": ("строител", "архитектур", "монтаж", "промышленн", "гражданск"),
    "it": ("информатик", "программ", "информац", "компьютер", "вычислит", "математ"),
    "agro": ("агроном", "сельск", "ветеринар", "зоотехн", "лесн"),
    "food": ("повар", "кулинар", "пищев", "общественн"),
}

CYR_TO_LAT_CAT = str.maketrans({"А": "A", "В": "B", "С": "C", "Д": "D", "Е": "E", "М": "M"})


def _month_num(word: str) -> int:
    w = norm_text(word)
    for pref, idx in MONTH_MAP.items():
        if w.startswith(pref):
            return idx
    raise ValueError(f"Unknown month: {word}")


def parse_lang_level(text: str) -> int | None:
    """Parse language proficiency level (1..4) from text."""
    nt = norm_text(text)
    if re.search(
        r"\b(?:c1|c2|с1|с2|advanced|proficiency|свободн\w*|в\s+совершенстве|"
        r"совершенств\w*|родн\w*|высок\w*\s+уров\w*)\b",
        nt,
    ):
        return 4
    if re.search(
        r"\b(?:b2|в2|upper[-\s]?intermediate|выше\s+среднего|уверенн\w*\s+уров\w*|рабоч\w*\s+уров\w*)\b",
        nt,
    ):
        return 3
    if re.search(
        r"\b(?:b1|в1|pre[-\s]?intermediate|intermediate|средн\w*\s+уров\w*|"
        r"читаю\s+(?:несложн|техническ|профессиональн)|чтени\w+\s+(?:и\s+перевод|техническ|документац))\b",
        nt,
    ):
        return 2
    if re.search(r"\b(?:a1|a2|а1|а2|elementary|beginner|базов\w*|начальн\w*|со\s+словарем)\b", nt):
        return 1
    return None


def parse_driver_categories(text: str) -> frozenset[str]:
    """Parse driver license categories from text."""
    cats: set[str] = set()
    for m in re.finditer(
        r"(?:категори[яиюейм]*|прав\w*\s+кат\.?)\s*[:№«\"']?\s*([АВСТДЕМABCTDEM,\s/иили]+)",
        text,
        re.I,
    ):
        chunk = m.group(1).upper().translate(CYR_TO_LAT_CAT)
        for tok in re.findall(r"\b(?:BE|CE|DE|[ABCDE]+)\b", chunk):
            if tok in ("BE", "CE", "DE"):
                cats.add(tok)
            elif len(tok) <= 3 and set(tok) <= {"A", "B", "C", "D", "E"}:
                cats.update(tok)
    return frozenset(cats)


@dataclass
class ResumeSpan:
    """Atomic lossless span extracted from resume text."""

    start: int
    end: int
    text: str
    effective_text: str
    section: str
    is_wish: bool
    is_practice: bool
    tokens: tuple[str, ...]
    stems: tuple[str, ...]
    stem_set: frozenset[str]
    key_stems: tuple[str, ...]
    key_stem_set: frozenset[str]


@dataclass
class ExpEntry:
    """Parsed work or practice experience entry."""

    span: ResumeSpan
    ym_start: int
    ym_end: int
    months: int
    is_practice: bool
    context_stems: frozenset[str]


@dataclass
class EduEntry:
    """Parsed education entry."""

    span: ResumeSpan
    levels: frozenset[str]
    domains: frozenset[str]
    stems: frozenset[str]


@dataclass
class LangEntry:
    """Parsed language proficiency entry."""

    span: ResumeSpan
    lang: str
    level: int | None


@dataclass
class CertEntry:
    """Parsed certificate, license, or clearance entry."""

    span: ResumeSpan
    kind: str
    stems: frozenset[str]
    electro_group: int | None = None
    electro_above_1000: bool = False
    driver_cats: frozenset[str] = field(default_factory=frozenset)


@dataclass
class QualEntry:
    """Parsed qualification rank or category entry."""

    span: ResumeSpan
    rank: int | None
    category: int | None
    qual_level: int | None
    stems: frozenset[str] = field(default_factory=frozenset)


@dataclass
class ResumeProfile:
    """Structured resume representation for E4 typed handlers."""

    resume_id: str
    text: str
    spans: list[ResumeSpan]
    all_confirmed_stems: frozenset[str]
    exp_entries: list[ExpEntry]
    total_work_months: int
    total_practice_months: int
    career_start: bool
    edu_entries: list[EduEntry]
    highest_edu_rank: int
    has_dpo: bool
    lang_entries: list[LangEntry]
    cert_entries: list[CertEntry]
    qual_entries: list[QualEntry]
    parse_seconds: float = 0.0


def _default_tok_counter(s: str) -> int:
    # Fallback approximate subword estimator only if no USER2 tokenizer is supplied
    return max(1, len(WORD_RE.findall(s)) * 2)


def _split_atomic_spans(text: str, tok_size_fn: Callable[[str], int]) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    section = "HEADER"
    pos = 0
    for raw_line in text.splitlines(keepends=True):
        a = pos
        b = pos + len(raw_line)
        pos = b
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a >= b:
            continue
        line_str = text[a:b]
        low = norm_text(line_str)
        if line_str.startswith("#"):
            if any(k in low for k in ("образован", "обучен", "диплом")):
                section = "EDUCATION"
            elif any(
                k in low
                for k in ("опыт", "путь", "практик", "участок", "служба", "бригада", "сети", "монтаж", "подряд")
            ):
                section = "EXPERIENCE"
            elif any(k in low for k in ("дополнительн", "навык", "сертификат", "квалификац")):
                section = "SKILLS_CERT"
            elif "пример" in low or "задач" in low:
                section = "TASK_EXAMPLE"

        if tok_size_fn(line_str) <= 64:
            out.append((a, b, section))
        else:
            cuts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?;])\s+", line_str)] + [len(line_str)]
            cur = 0
            for idx in range(1, len(cuts)):
                nxt = cuts[idx]
                if tok_size_fn(line_str[cur:nxt]) > 64 and nxt > cuts[idx - 1] and cur < cuts[idx - 1]:
                    sa, sb = a + cur, a + cuts[idx - 1]
                    while sa < sb and text[sa].isspace():
                        sa += 1
                    while sb > sa and text[sb - 1].isspace():
                        sb -= 1
                    if sa < sb:
                        out.append((sa, sb, section))
                    cur = cuts[idx - 1]
            if cur < len(line_str):
                rem_a, rem_b = a + cur, b
                while rem_a < rem_b and text[rem_a].isspace():
                    rem_a += 1
                while rem_b > rem_a and text[rem_b - 1].isspace():
                    rem_b -= 1
                if rem_a < rem_b:
                    while tok_size_fn(text[rem_a:rem_b]) > 64:
                        mid = rem_a + max(40, (rem_b - rem_a) // 2)
                        sp_pos = text.rfind(" ", rem_a + 20, min(rem_b, rem_a + 260))
                        cut_p = sp_pos if sp_pos > rem_a else mid
                        while cut_p > rem_a and tok_size_fn(text[rem_a:cut_p]) > 64:
                            sp2 = text.rfind(" ", rem_a + 10, cut_p - 1)
                            cut_p = sp2 if sp2 > rem_a else cut_p - 10
                        if cut_p <= rem_a:
                            cut_p = min(rem_b, rem_a + 80)
                        sb2 = cut_p
                        while sb2 > rem_a and text[sb2 - 1].isspace():
                            sb2 -= 1
                        if sb2 > rem_a:
                            out.append((rem_a, sb2, section))
                        rem_a = cut_p
                        while rem_a < rem_b and text[rem_a].isspace():
                            rem_a += 1
                    if rem_a < rem_b:
                        out.append((rem_a, rem_b, section))
    return out


def _extract_date_intervals(line: str) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    for m in _ISO_RANGE_RE.finditer(line):
        y1, m1 = int(m.group(1)), int(m.group(2))
        ym2 = REF_YM if m.group(5) else int(m.group(3)) * 12 + int(m.group(4))
        ym1 = y1 * 12 + m1
        if ym2 >= ym1:
            intervals.append((ym1, ym2))
    if intervals:
        return intervals

    for m in _RU_MON_YEAR_RANGE_RE.finditer(line):
        m1, y1 = _month_num(m.group(1)), int(m.group(2))
        ym2 = REF_YM if m.group(5) else int(m.group(4)) * 12 + _month_num(m.group(3))
        ym1 = y1 * 12 + m1
        if ym2 >= ym1:
            intervals.append((ym1, ym2))
    if intervals:
        return intervals

    for m in _RU_MON_SAME_YEAR_RE.finditer(line):
        m1, m2, y = _month_num(m.group(1)), _month_num(m.group(2)), int(m.group(3))
        ym1, ym2 = y * 12 + m1, y * 12 + m2
        if ym2 >= ym1:
            intervals.append((ym1, ym2))

    for m in _SINCE_MON_YEAR_RE.finditer(line):
        ym1 = int(m.group(2)) * 12 + _month_num(m.group(1))
        if ym1 <= REF_YM:
            intervals.append((ym1, REF_YM))

    for m in _SINCE_YEAR_WORK_RE.finditer(line):
        yr = int(m.group(1) or m.group(2))
        ym1 = yr * 12 + 6
        if ym1 <= REF_YM:
            intervals.append((ym1, REF_YM))
    return intervals


def _merge_months(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    s_int = sorted(intervals)
    merged = [s_int[0]]
    for a, b in s_int[1:]:
        la, lb = merged[-1]
        if a <= lb + 1:
            merged[-1] = (la, max(lb, b))
        else:
            merged.append((a, b))
    return sum(max(1, b - a + 1) for a, b in merged)


def _detect_domains(stems: frozenset[str]) -> frozenset[str]:
    found = set()
    for dom, prefs in EDU_DOMAINS.items():
        if any(any(st.startswith(p) for p in prefs) for st in stems):
            found.add(dom)
    return frozenset(found)


def build_resume_profile(
    resume_id: str,
    text: str,
    tok_size_fn: Callable[[str], int] | None = None,
) -> ResumeProfile:
    """Build structured ResumeProfile once per resume."""
    t0 = time.perf_counter()
    counter_fn = tok_size_fn or _default_tok_counter
    raw_spans = _split_atomic_spans(text, counter_fn)
    spans: list[ResumeSpan] = []
    all_confirmed: set[str] = set()
    career_start = bool(re.search(r"\bначало\s+карьеры\b", text, re.I))

    for a, b, sec in raw_spans:
        raw_s = text[a:b]
        eff = _WISH_SPLIT_RE.sub("", raw_s).strip(" #-*·;,.")
        is_wish = len(eff) == 0
        is_prac = bool(_PRACTICE_RE.search(raw_s))
        toks = norm_tokens(eff) if not is_wish else ()
        st = stem_seq(eff) if not is_wish else ()
        _, ks = key_tokens_and_stems(eff) if not is_wish else ((), ())
        sp = ResumeSpan(
            start=a,
            end=b,
            text=raw_s,
            effective_text=eff,
            section=sec,
            is_wish=is_wish,
            is_practice=is_prac,
            tokens=toks,
            stems=st,
            stem_set=frozenset(st),
            key_stems=ks,
            key_stem_set=frozenset(ks),
        )
        spans.append(sp)
        if not is_wish:
            all_confirmed.update(st)

    exp_entries: list[ExpEntry] = []
    work_intervals: list[tuple[int, int]] = []
    prac_intervals: list[tuple[int, int]] = []
    edu_entries: list[EduEntry] = []
    lang_entries: list[LangEntry] = []
    cert_entries: list[CertEntry] = []
    qual_entries: list[QualEntry] = []

    for idx, sp in enumerate(spans):
        if sp.is_wish:
            continue
        nt = norm_text(sp.effective_text)

        d_ints = _extract_date_intervals(sp.effective_text)
        if d_ints and sp.section != "EDUCATION":
            ctx_stems = set(sp.stem_set)
            for nxt in spans[idx + 1 : idx + 6]:
                if nxt.text.startswith("#") or nxt.text.startswith("**") or nxt.section == "EDUCATION":
                    break
                if not nxt.is_wish:
                    ctx_stems.update(nxt.stem_set)
            for ym1, ym2 in d_ints:
                dur = max(1, ym2 - ym1 + 1)
                exp_entries.append(
                    ExpEntry(
                        span=sp,
                        ym_start=ym1,
                        ym_end=ym2,
                        months=dur,
                        is_practice=sp.is_practice,
                        context_stems=frozenset(ctx_stems),
                    )
                )
                if sp.is_practice:
                    prac_intervals.append((ym1, ym2))
                else:
                    work_intervals.append((ym1, ym2))
        elif sp.is_practice and not d_ints:
            exp_entries.append(
                ExpEntry(span=sp, ym_start=REF_YM, ym_end=REF_YM, months=1, is_practice=True, context_stems=sp.stem_set)
            )
            prac_intervals.append((REF_YM, REF_YM))

        levels: set[str] = set()
        if re.search(r"\b(?:ординатур\w*|интернатур\w*)\b", nt):
            levels.add("POSTGRAD_MED")
            levels.add("HIGHER")
        if re.search(
            r"\b(?:высш\w*\s+(?:\w+\s+)?образован\w*|университет\w*|академи[яиюей]|"
            r"бакалавр\w*|магистр\w*|специалитет\w*|вуз\b|институт\w*)\b",
            nt,
        ) and (
            "институт" not in nt
            or sp.section == "EDUCATION"
            or re.search(r"\b(?:19|20)\d{2}\s*(?:г\.?|год)", nt)
            or "окончил" in nt
        ):
            levels.add("HIGHER")
        if re.search(
            r"\b(?:средн\w*[-\s]+профессиональн\w*|средн\w*[-\s]+специальн\w*|средн\w*[-\s]+техническ\w*|"
            r"колледж\w*|техникум\w*|училищ\w*)\b",
            nt,
        ):
            levels.add("SPO")
        if re.search(
            r"\b(?:переподготовк\w*|повышен\w*\s+квалификац\w*|профессиональн\w*\s+(?:обучен\w*|подготовк\w*)|"
            r"дпо|курс\w*\s+(?:повышен|подготовк|переподготовк))\b",
            nt,
        ):
            levels.add("DPO")
        if re.search(r"\b(?:средн\w*\s+(?:полн\w*\s+)?общ\w*\s+образован\w*|11\s+класс\w*|9\s+класс\w*)\b", nt):
            levels.add("SCHOOL")

        if levels:
            edu_entries.append(
                EduEntry(span=sp, levels=frozenset(levels), domains=_detect_domains(sp.stem_set), stems=sp.stem_set)
            )

        for lang_id, pat in LANGUAGE_PATTERNS.items():
            if pat.search(nt):
                lang_entries.append(LangEntry(span=sp, lang=lang_id, level=parse_lang_level(nt)))

        if re.search(
            r"\b(?:медицинск\w*\s+книжк\w*|санитарн\w*\s+книжк\w*|лмк|санитарн\w*\s+минимум|санминимум)\b",
            nt,
        ):
            cert_entries.append(CertEntry(span=sp, kind="med_book", stems=sp.stem_set))
        if re.search(r"\b(?:медицинск\w*\s+осмотр\w*|медосмотр\w*|приказ\w*\s*(?:№\s*)?(?:29н|302н))\b", nt):
            cert_entries.append(CertEntry(span=sp, kind="med_exam", stems=sp.stem_set))
        if re.search(r"\b(?:отсутств\w*\s+судимост\w*|несудимост\w*)\b", nt):
            cert_entries.append(CertEntry(span=sp, kind="no_criminal", stems=sp.stem_set))
        if re.search(r"электробезопасн\w*", nt):
            grp = None
            gm = re.search(r"\b([2-5]|ii|iii|iv|v)\s*(?:-?[яйго]+\s*)?групп", nt)
            if gm:
                raw_g = gm.group(1)
                grp = int(raw_g) if raw_g.isdigit() else ROMAN_TO_INT.get(raw_g)
            above = bool(re.search(r"(?:до\s+и\s+выше|выше|свыше)\s*1000", nt))
            cert_entries.append(
                CertEntry(span=sp, kind="electro", stems=sp.stem_set, electro_group=grp, electro_above_1000=above)
            )
        if re.search(
            r"\b(?:водительск\w*\s+(?:удостоверен\w*|прав\w*)|прав\w*\s+категори\w*|"
            r"удостоверен\w*\s+тракторист\w*|тракторн\w*\s+прав\w*)\b",
            nt,
        ):
            cert_entries.append(
                CertEntry(
                    span=sp,
                    kind="driver",
                    stems=sp.stem_set,
                    driver_cats=parse_driver_categories(sp.effective_text),
                )
            )
        if re.search(r"\bаккредитац\w*\b", nt):
            cert_entries.append(CertEntry(span=sp, kind="accreditation", stems=sp.stem_set))
        if re.search(r"\b(?:сертификат\w*|накс)\b", nt):
            cert_entries.append(CertEntry(span=sp, kind="certificate", stems=sp.stem_set))
        if re.search(r"\b(?:удостоверен\w*|свидетельств\w*|допуск\w*|аттестац\w*|лицензи\w*)\b", nt):
            cert_entries.append(CertEntry(span=sp, kind="permit", stems=sp.stem_set))
        if "DPO" in levels:
            cert_entries.append(CertEntry(span=sp, kind="training", stems=sp.stem_set))

        rm = re.search(r"\b([1-8])\s*(?:-?[йгому]+\s*)?разряд\w*", nt)
        rank_val = int(rm.group(1)) if rm else None

        cat_val = None
        if not re.search(r"\b(?:водительск\w*|прав\w*|тракторист\w*)\b", nt):
            cm = re.search(
                r"\b(высш\w*|перв\w*|втор\w*|1|2)\s*(?:-?[яйая]+\s*)?(?:квалификационн\w*\s+)?категори\w*",
                nt,
            )
            if cm:
                cw = cm.group(1)
                if cw.startswith("высш"):
                    cat_val = 3
                elif cw.startswith("перв") or cw == "1":
                    cat_val = 2
                elif cw.startswith("втор") or cw == "2":
                    cat_val = 1

        ql_val = None
        qm = re.search(
            r"\b([1-9]|перв\w*|втор\w*|трет\w*|четверт\w*|пят\w*)\s*(?:-?[йгому]+\s*)?квалификационн\w*\s+уров\w*",
            nt,
        )
        if qm:
            qw = qm.group(1)
            ql_val = int(qw) if qw.isdigit() else int(WORD_NUM_TO_INT.get(qw, 0)) or None

        if rank_val is not None or cat_val is not None or ql_val is not None:
            qual_entries.append(
                QualEntry(span=sp, rank=rank_val, category=cat_val, qual_level=ql_val, stems=sp.stem_set)
            )

    highest_rank = 0
    has_dpo = False
    for e in edu_entries:
        if "DPO" in e.levels:
            has_dpo = True
        if "POSTGRAD_MED" in e.levels:
            highest_rank = max(highest_rank, 4)
        elif "HIGHER" in e.levels:
            highest_rank = max(highest_rank, 3)
        elif "SPO" in e.levels:
            highest_rank = max(highest_rank, 2)
        elif "SCHOOL" in e.levels:
            highest_rank = max(highest_rank, 1)

    return ResumeProfile(
        resume_id=resume_id,
        text=text,
        spans=spans,
        all_confirmed_stems=frozenset(all_confirmed),
        exp_entries=exp_entries,
        total_work_months=_merge_months(work_intervals),
        total_practice_months=_merge_months(prac_intervals),
        career_start=career_start,
        edu_entries=edu_entries,
        highest_edu_rank=highest_rank,
        has_dpo=has_dpo,
        lang_entries=lang_entries,
        cert_entries=cert_entries,
        qual_entries=qual_entries,
        parse_seconds=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Seven Specialized Typed Handlers (Exact Stage B+ Implementation)
# ---------------------------------------------------------------------------
_QUAL_TRIGGER_RE = re.compile(
    r"\b(?:[1-8]\s*(?:-?[йгому]+\s*)?разряд\w*|разряд\w*\s+не\s+ниже|"
    r"(?:высш\w*|перв\w*|втор\w*)\s+(?:квалификационн\w*\s+)?категори\w*|"
    r"квалификационн\w*\s+(?:категори\w*|уров\w*|разряд\w*)|классн\w*\s+чин\w*)\b",
    re.I,
)
_DRIVER_GUARD_RE = re.compile(r"\b(?:водительск\w*|прав\w*\s+категори\w*|тракторист\w*|тракторн\w*)\b", re.I)

_ABSTRACT_TRAIT_STEMS = frozenset(
    {
        stem_word(w)
        for w in (
            "ответственность",
            "ответсвенность",
            "аккуратность",
            "внимательность",
            "дисциплинированность",
            "исполнительность",
            "коммуникабельность",
            "пунктуальность",
            "стрессоустойчивость",
            "доброжелательность",
            "добросовестность",
            "добросовестно",
            "честность",
            "порядочность",
            "вежливость",
            "тактичность",
            "инициативность",
            "самостоятельность",
            "обучаемость",
            "трудолюбие",
            "отзывчивость",
            "терпеливость",
            "толерантность",
            "хладнокровие",
            "многозадачность",
            "целеустремленность",
            "стрессоустойчивый",
            "ответственный",
            "системно",
            "аналитический",
            "активность",
            "энергичность",
            "усидчивость",
        )
    }
)


def _extract_quoted_groups(text: str) -> list[tuple[str, ...]]:
    groups = []
    for m in re.finditer(r'["«]([^"»]{3,80})["»]', text):
        _, ks = key_tokens_and_stems(m.group(1))
        if ks:
            groups.append(ks)
    return groups


def _best_spans_in_window(profile: ResumeProfile, win_a: int, win_b: int, target_stems: set[str]) -> list[ResumeSpan]:
    overlapping = [sp for sp in profile.spans if not sp.is_wish and sp.end > win_a and sp.start < win_b]
    if not overlapping:
        return []
    scored = sorted(overlapping, key=lambda sp: (len(sp.stem_set & target_stems), -sp.start), reverse=True)
    if target_stems and (scored[0].stem_set & target_stems):
        chosen = [scored[0]]
        rem = target_stems - set(scored[0].stem_set)
        if rem and len(scored) > 1 and (scored[1].stem_set & rem):
            chosen.append(scored[1])
        chosen.sort(key=lambda sp: sp.start)
        return chosen
    return [overlapping[0]]


def handle_qualification(req_text: str, profile: ResumeProfile) -> tuple[int, list[ResumeSpan], str]:
    """Evaluate qualification rank, category, or level requirement."""
    nt = norm_text(req_text)
    rm = re.search(r"\b([1-8])\s*(?:-?[йгому]+\s*)?разряд\w*", nt)
    req_rank = int(rm.group(1)) if rm else None

    req_cat = None
    if not _DRIVER_GUARD_RE.search(nt):
        cm = re.search(r"\b(высш\w*|перв\w*|втор\w*|1|2)\s*(?:квалификационн\w*\s+)?категори\w*", nt)
        if cm:
            cw = cm.group(1)
            req_cat = 3 if cw.startswith("высш") else (2 if (cw.startswith("перв") or cw == "1") else 1)

    qm = re.search(r"\b([1-9]|перв\w*|втор\w*|трет\w*|четверт\w*)\s*квалификационн\w*\s+уров\w*", nt)
    req_ql = None
    if qm:
        qw = qm.group(1)
        req_ql = int(qw) if qw.isdigit() else int(WORD_NUM_TO_INT.get(qw, 0)) or None

    if req_rank is None and req_cat is None and req_ql is None:
        return ABSTAIN, [], "QUAL_UNPARSED"

    _, q_ks = key_tokens_and_stems(req_text)
    qual_stop = {
        stem_word(w)
        for w in (
            "разряд",
            "категория",
            "квалификация",
            "квалификационный",
            "уровень",
            "высшая",
            "первая",
            "вторая",
            "удостоверение",
            "свидетельство",
            "рабочий",
        )
    }
    prof_stems = {s for s in q_ks if s not in qual_stop}

    if not profile.qual_entries:
        return 2, [], "QUAL_NOT_FOUND_IN_RESUME"

    for qe in profile.qual_entries:
        if prof_stems and not (qe.stems & prof_stems) and not (profile.all_confirmed_stems & prof_stems):
            continue
        if req_rank is not None and qe.rank is not None:
            return (0 if qe.rank >= req_rank else 1), [qe.span], "QUAL_RANK_CMP"
        if req_cat is not None and qe.category is not None:
            return (0 if qe.category >= req_cat else 1), [qe.span], "QUAL_CAT_CMP"
        if req_ql is not None and qe.qual_level is not None:
            return (0 if qe.qual_level >= req_ql else 1), [qe.span], "QUAL_LEVEL_CMP"

    return 2, [], "QUAL_MISMATCH"


def handle_language(req_text: str, profile: ResumeProfile) -> tuple[int, list[ResumeSpan], str]:
    """Evaluate language proficiency requirement."""
    nt = norm_text(req_text)
    target_langs = [lid for lid, pat in LANGUAGE_PATTERNS.items() if pat.search(nt)]
    generic_foreign = bool(re.search(r"\bиностранн\w*\s+язык\w*\b", nt))

    if not target_langs and not generic_foreign:
        return ABSTAIN, [], "LANG_NO_LANGUAGE_ENTITY"

    req_level = parse_lang_level(nt)
    if generic_foreign:
        matched = [le for le in profile.lang_entries if le.lang != "ru"]
    else:
        matched = [le for le in profile.lang_entries if le.lang in target_langs]

    if not matched:
        return 2, [], "LANG_ABSENT_IN_RESUME"

    best = max(matched, key=lambda le: le.level or 2)
    cv_level = best.level
    if req_level is None:
        if cv_level == 1:
            return 1, [best.span], "LANG_BASIC_ONLY"
        return 0, [best.span], "LANG_PRESENT"
    if cv_level is None:
        return (1 if req_level >= 3 else 0), [best.span], "LANG_UNSPECIFIED_LEVEL"
    if cv_level >= req_level:
        return 0, [best.span], "LANG_LEVEL_MET"
    return 1, [best.span], "LANG_LEVEL_LOWER"


def handle_certification(req_text: str, profile: ResumeProfile) -> tuple[int, list[ResumeSpan], str]:
    """Evaluate certification, license, or clearance requirement."""
    nt = norm_text(req_text)

    if re.search(r"\b(?:медицинск\w*\s+книжк\w*|санитарн\w*\s+книжк\w*|лмк|санитарн\w*\s+минимум|санминимум)\b", nt):
        hits = [c for c in profile.cert_entries if c.kind == "med_book"]
        return (0, [hits[0].span], "CERT_MEDBOOK_HIT") if hits else (2, [], "CERT_MEDBOOK_ABSENT")

    if re.search(r"\b(?:медицинск\w*\s+осмотр\w*|медосмотр\w*|приказ\w*\s*(?:№\s*)?(?:29н|302н))\b", nt):
        hits = [c for c in profile.cert_entries if c.kind == "med_exam"]
        return (0, [hits[0].span], "CERT_MEDEXAM_HIT") if hits else (2, [], "CERT_MEDEXAM_ABSENT")

    if re.search(r"\b(?:отсутств\w*\s+судимост\w*|несудимост\w*)\b", nt):
        hits = [c for c in profile.cert_entries if c.kind == "no_criminal"]
        return (0, [hits[0].span], "CERT_NOCRIM_HIT") if hits else (2, [], "CERT_NOCRIM_ABSENT")

    if re.search(r"электробезопасн\w*", nt):
        hits = [c for c in profile.cert_entries if c.kind == "electro"]
        if not hits:
            return 2, [], "CERT_ELECTRO_ABSENT"
        gm = re.search(r"\b([2-5]|ii|iii|iv|v)\s*(?:-?[яйго]+\s*)?групп", nt)
        req_g = (int(gm.group(1)) if gm.group(1).isdigit() else ROMAN_TO_INT.get(gm.group(1))) if gm else None
        req_above = bool(re.search(r"(?:до\s+и\s+выше|выше|свыше)\s*1000", nt))
        best = hits[0]
        if req_g and (best.electro_group is None or best.electro_group < req_g):
            return 1, [best.span], "CERT_ELECTRO_PARTIAL"
        if req_above and not best.electro_above_1000:
            return 1, [best.span], "CERT_ELECTRO_VOLTAGE_PARTIAL"
        return 0, [best.span], "CERT_ELECTRO_MET"

    if re.search(
        r"\b(?:водительск\w*\s+(?:удостоверен\w*|прав\w*)|прав\w*\s+категори\w*|"
        r"водитель\s+категори\w*|тракторн\w*\s+прав\w*|удостоверен\w*\s+тракторист\w*)\b",
        nt,
    ):
        hits = [c for c in profile.cert_entries if c.kind == "driver"]
        if not hits:
            return 2, [], "CERT_DRIVER_ABSENT"
        req_cats = parse_driver_categories(req_text)
        cv_cats = frozenset().union(*(h.driver_cats for h in hits))
        if not req_cats or (cv_cats and req_cats <= cv_cats):
            return 0, [hits[0].span], "CERT_DRIVER_MET"
        if cv_cats & req_cats or not cv_cats:
            return 1, [hits[0].span], "CERT_DRIVER_PARTIAL"
        return 2, [], "CERT_DRIVER_CAT_MISMATCH"

    is_accr = bool(re.search(r"\bаккредитац\w*\b", nt))
    is_cert_doc = bool(
        re.search(r"\b(?:сертификат\w*|удостоверен\w*|свидетельств\w*|допуск\w*|аттестац\w*|лицензи\w*|накс)\b", nt)
    )
    if not (is_accr or is_cert_doc):
        return ABSTAIN, [], "CERT_UNSTRUCTURED"

    quoted = _extract_quoted_groups(req_text)
    _, q_ks = key_tokens_and_stems(req_text)
    doc_stop = {
        stem_word(w)
        for w in (
            "сертификат",
            "аккредитация",
            "свидетельство",
            "удостоверение",
            "допуск",
            "аттестация",
            "лицензия",
            "специалист",
            "квалификационный",
            "квалификация",
            "документ",
            "подтверждающий",
            "первичная",
            "периодическая",
            "одна",
            "одной",
        )
    }
    topic_stems = {s for s in q_ks if s not in doc_stop}

    if not quoted and not topic_stems:
        if is_accr:
            acc_hits = [c for c in profile.cert_entries if c.kind in ("accreditation", "certificate")]
            if acc_hits:
                cls = 1 if "действующ" in nt else 0
                return cls, [acc_hits[0].span], "CERT_GENERIC_ACCR_HIT"
            return 2, [], "CERT_GENERIC_ACCR_ABSENT"
        return ABSTAIN, [], "CERT_VAGUE_NO_TOPIC"

    relevant_kinds = {"accreditation", "certificate"} if is_accr else {"accreditation", "certificate", "permit"}
    doc_hits = [c for c in profile.cert_entries if c.kind in relevant_kinds]

    def matches_topic(st_set: frozenset[str]) -> bool:
        if quoted:
            return any(all(s in st_set for s in grp) for grp in quoted)
        overlap = len(st_set & topic_stems)
        return overlap >= max(1, int(np.ceil(0.6 * len(topic_stems))))

    for dh in doc_hits:
        if matches_topic(dh.stems):
            return 0, [dh.span], "CERT_NAMED_MET"

    train_hits = [c for c in profile.cert_entries if c.kind == "training" and matches_topic(c.stems)]
    if train_hits and not is_accr:
        return 1, [train_hits[0].span], "CERT_TRAINING_ONLY_PARTIAL"

    return 2, [], "CERT_NAMED_ABSENT"


def handle_education(req_text: str, profile: ResumeProfile) -> tuple[int, list[ResumeSpan], str]:
    """Evaluate education level and specialty requirement."""
    nt = norm_text(req_text)
    allows_or_spo = bool(re.search(r"высш\w*[^.\n]{0,25}\bили\s+средн\w*", nt))
    req_postgrad = bool(re.search(r"\b(?:ординатур\w*|интернатур\w*)\b", nt))
    req_higher = bool(
        re.search(
            r"\b(?:высш\w*(?:\s+\w+)?\s+образован\w*|высш\w*\s+(?:медицинск|юридическ|экономическ|"
            r"техническ|педагогическ|профессиональн)\w*|специалитет\w*|бакалавр\w*|магистр\w*)\b",
            nt,
        )
    )
    req_spo = bool(
        re.search(
            r"\b(?:средн\w*[-\s]+профессиональн\w*|средн\w*[-\s]+специальн\w*|средн\w*[-\s]+техническ\w*|"
            r"колледж\w*|техникум\w*|училищ\w*)\b",
            nt,
        )
    )
    req_dpo = bool(
        re.search(
            r"\b(?:дополнительн\w*\s+профессиональн\w*|переподготовк\w*|повышен\w*\s+квалификац\w*|"
            r"дпо|курс\w*\s+повышен\w*)\b",
            nt,
        )
    )
    req_school = bool(re.search(r"\bсредн\w*\s+(?:полн\w*\s+)?общ\w*\s+образован\w*", nt))

    _, q_ks = key_tokens_and_stems(req_text)
    req_domains = set()
    for dom, prefs in EDU_DOMAINS.items():
        if any(any(st.startswith(p) for p in prefs) for st in q_ks):
            req_domains.add(dom)

    if not any([req_postgrad, req_higher, req_spo, req_dpo, req_school]) and not req_domains:
        return ABSTAIN, [], "EDU_UNSTRUCTURED"

    if not profile.edu_entries:
        return 2, [], "EDU_NONE_IN_RESUME"

    quoted = _extract_quoted_groups(req_text)
    edu_stop = {
        stem_word(w)
        for w in (
            "образование",
            "высшее",
            "среднее",
            "профессиональное",
            "специальное",
            "техническое",
            "медицинское",
            "юридическое",
            "экономическое",
            "педагогическое",
            "дополнительное",
            "специалитет",
            "бакалавриат",
            "магистратура",
            "ординатура",
            "интернатура",
            "программа",
            "программы",
            "подготовка",
            "переподготовка",
            "повышение",
            "квалификация",
            "квалифицированный",
            "квалифицированных",
            "служащий",
            "служащих",
            "звено",
            "звена",
            "вид",
            "деятельность",
            "профиль",
            "дпо",
            "курс",
        )
    }
    narrow_stems = {s for s in q_ks if s not in edu_stop}

    if req_dpo and not (req_higher or req_spo or req_postgrad):
        dpo_entries = [e for e in profile.edu_entries if "DPO" in e.levels]
        if not dpo_entries:
            return 2, [], "EDU_DPO_ABSENT"
        if quoted:
            for e in dpo_entries:
                if any(all(s in e.stems for s in grp) for grp in quoted):
                    return 0, [e.span], "EDU_DPO_EXACT"
            return 2, [], "EDU_DPO_TOPIC_MISMATCH"
        return 1, [dpo_entries[0].span], "EDU_DPO_GENERIC_PARTIAL"

    min_rank = 1
    if req_postgrad and not req_dpo:
        min_rank = 4
    elif req_higher and not allows_or_spo:
        min_rank = 3
    elif req_spo:
        min_rank = 2

    if profile.highest_edu_rank < min_rank:
        return 2, [], "EDU_LEVEL_BELOW_REQUIRED"

    def entry_rank(e: EduEntry) -> int:
        if "POSTGRAD_MED" in e.levels:
            return 4
        if "HIGHER" in e.levels:
            return 3
        if "SPO" in e.levels:
            return 2
        if "SCHOOL" in e.levels:
            return 1
        return 0

    level_ok_entries = [e for e in profile.edu_entries if entry_rank(e) >= min_rank]
    if req_spo and not req_higher and not quoted and not narrow_stems:
        spo_exact = [e for e in profile.edu_entries if "SPO" in e.levels]
        if spo_exact:
            return 0, [spo_exact[0].span], "EDU_SPO_MET"

    all_edu_stems = frozenset().union(*(e.stems for e in level_ok_entries))
    all_edu_domains = frozenset().union(*(e.domains for e in level_ok_entries))
    best_entry = max(
        level_ok_entries,
        key=lambda e: (len(e.stems & narrow_stems), len(e.domains & req_domains), entry_rank(e)),
    )

    if quoted:
        matched_groups = [any(all(s in e.stems for s in grp) for e in level_ok_entries) for grp in quoted]
        if " и " in nt and not (" или " in nt and len(quoted) > 1):
            if all(matched_groups):
                cls = 1 if (req_dpo and not profile.has_dpo) else 0
                return cls, [best_entry.span], "EDU_QUOTED_ALL_MET"
            if (any(matched_groups) or (req_domains and (req_domains & all_edu_domains))) and matched_groups[-1]:
                return 1, [best_entry.span], "EDU_QUOTED_PARTIAL_MET"
            return 2, [], "EDU_QUOTED_SPECIALTY_MISMATCH"
        if any(matched_groups):
            cls = 1 if (req_dpo and not profile.has_dpo) else 0
            return cls, [best_entry.span], "EDU_QUOTED_OR_MET"
        return 2, [], "EDU_QUOTED_OR_MISMATCH"

    if narrow_stems:
        overlap = len(all_edu_stems & narrow_stems)
        min_needed = 1 if " или " in nt else max(1, int(np.ceil(0.5 * len(narrow_stems))))
        if overlap >= min_needed:
            if req_dpo and not profile.has_dpo:
                return 1, [best_entry.span], "EDU_MISSING_DPO_ADDON"
            return 0, [best_entry.span], "EDU_SPECIALTY_MET"
        if req_domains and (req_domains & all_edu_domains):
            return 1, [best_entry.span], "EDU_BROAD_DOMAIN_ONLY_PARTIAL"
        return 2, [], "EDU_SPECIALTY_MISMATCH"

    if req_domains:
        if req_domains & all_edu_domains:
            cls = 1 if (req_dpo and not profile.has_dpo) else 0
            return cls, [best_entry.span], "EDU_DOMAIN_MET"
        return 2, [], "EDU_DOMAIN_MISMATCH"

    cls = 1 if (req_dpo and not profile.has_dpo) else 0
    return cls, [best_entry.span], "EDU_LEVEL_MET"


def handle_experience(req_text: str, profile: ResumeProfile) -> tuple[int, list[ResumeSpan], str]:
    """Evaluate work experience duration and domain requirement."""
    req_months, no_exp_ok = parse_required_months(req_text)
    if no_exp_ok:
        spans = [e.span for e in profile.exp_entries[:1]] or profile.spans[:1]
        return 0, spans, "EXP_NO_REQUIREMENT"

    _, q_ks = key_tokens_and_stems(req_text)
    exp_stop = {
        stem_word(w)
        for w in (
            "опыт",
            "стаж",
            "работа",
            "практический",
            "профессиональный",
            "аналогичный",
            "должность",
            "специальность",
            "профессия",
            "направление",
            "профиль",
            "не",
            "менее",
            "более",
            "свыше",
            "год",
            "лет",
            "месяц",
            "один",
            "два",
            "три",
            "пять",
            "шесть",
        )
    }
    domain_stems = {s for s in q_ks if s not in exp_stop and not any(ch.isdigit() for ch in s)}

    if domain_stems:
        matching_work = [e for e in profile.exp_entries if not e.is_practice and (e.context_stems & domain_stems)]
        matching_prac = [e for e in profile.exp_entries if e.is_practice and (e.context_stems & domain_stems)]
        matching_lines = [
            sp
            for sp in profile.spans
            if (
                not sp.is_wish
                and sp.section in ("HEADER", "EXPERIENCE", "TASK_EXAMPLE")
                and (sp.stem_set & domain_stems)
            )
        ]

        if not matching_work and not matching_prac and not matching_lines:
            return 2, [], "EXP_DOMAIN_ABSENT"

        matched_union: set[str] = set()
        for e in matching_work + matching_prac:
            matched_union.update(e.context_stems & domain_stems)
        for sp in matching_lines:
            matched_union.update(sp.stem_set & domain_stems)
        stem_cov = len(matched_union) / len(domain_stems)

        quotes: list[ResumeSpan] = []
        if matching_work:
            quotes.append(matching_work[0].span)
        elif matching_prac:
            quotes.append(matching_prac[0].span)
        elif profile.exp_entries:
            quotes.append(profile.exp_entries[0].span)
        if matching_lines and (not quotes or matching_lines[0].start != quotes[0].start):
            quotes.append(matching_lines[0])
        quotes = sorted(quotes[:2], key=lambda s: s.start)

        if not matching_work and (matching_prac or profile.total_work_months == 0):
            return 1, quotes, "EXP_PRACTICE_ONLY_PARTIAL"

        eff_months = sum(e.months for e in matching_work) if matching_work else profile.total_work_months
        min_m = req_months if req_months is not None else 6.0
        if eff_months < min_m or stem_cov < 0.85:
            return 1, quotes, "EXP_DURATION_OR_MODIFIER_PARTIAL"
        return 0, quotes, "EXP_DOMAIN_AND_DURATION_MET"

    if profile.total_work_months == 0 and profile.total_practice_months == 0:
        return 2, [], "EXP_ZERO_WORK_AND_PRACTICE"

    if profile.total_work_months == 0 and profile.total_practice_months > 0:
        prac_spans = [e.span for e in profile.exp_entries if e.is_practice][:1] or profile.spans[:1]
        return 1, prac_spans, "EXP_GENERIC_PRACTICE_ONLY"

    work_spans = [e.span for e in profile.exp_entries if not e.is_practice][:2] or profile.spans[:1]
    if req_months is not None and profile.total_work_months < req_months:
        return 1, work_spans, "EXP_GENERIC_BELOW_DURATION"

    return ABSTAIN, [], "EXP_GENERIC_MISSING_VACANCY_CONTEXT"


def handle_hard_skill(
    req_text: str,
    profile: ResumeProfile,
    hits: Sequence[tuple[int, float, float, float]],
    windows: Sequence[tuple[int, int]],
    params: Mapping[str, float],
) -> tuple[int, list[ResumeSpan], str]:
    """Evaluate hard skill requirement with lexical and cosine confirmation."""
    _, q_ks = key_tokens_and_stems(req_text)
    q_stems = list(dict.fromkeys(q_ks))
    if not q_stems:
        return ABSTAIN, [], "HS_EMPTY_KEY_STEMS"
    if not hits:
        return 2, [], "HS_NO_CHUNKS"

    max_cos = max(h[1] for h in hits)
    q_set = set(q_stems)
    resume_overlap = len(q_set & profile.all_confirmed_stems) / len(q_set)
    req_num = extract_numeric_constraints(req_text)

    best_cov = 0.0
    best_cos_at_cov = -1.0
    best_win = windows[hits[0][0]]
    best_matched: set[str] = set()
    neg_blocked = False

    for j, cos, _bm, _rrf in hits:
        wa, wb = windows[j]
        chunk_txt = profile.text[wa:wb]
        c_stems = set(stem_seq(chunk_txt))
        m_stems = q_set & c_stems
        if m_stems and has_negated_stem(chunk_txt, m_stems) and not has_negated_stem(req_text, m_stems):
            neg_blocked = True
            continue
        cov = len(m_stems) / len(q_set)
        if (cov, cos) > (best_cov, best_cos_at_cov):
            best_cov = cov
            best_cos_at_cov = cos
            best_win = (wa, wb)
            best_matched = m_stems

    if best_cov == 0.0 and resume_overlap == 0.0 and max_cos < params["hs_neg_max_cos"]:
        return 2, [], "HS_LEX_ZERO_AND_LOW_COS"
    if neg_blocked and best_cov == 0.0:
        return 2, [], "HS_NEGATED"

    missing_code = False
    if req_num["exact_codes"]:
        win_norm = norm_text(profile.text[best_win[0] : best_win[1]]).replace(",", ".")
        missing_code = any(code not in win_norm for code in req_num["exact_codes"])

    if (
        best_cov >= params["hs_cov_min_lex"]
        and best_cos_at_cov >= params["hs_cov_min_cos"]
        and not missing_code
        and len(q_set) >= 1
    ):
        quotes = _best_spans_in_window(profile, best_win[0], best_win[1], best_matched)
        if quotes:
            return 0, quotes, "HS_LEX_SEM_CONFIRMED"

    has_enum = bool(re.search(r"\([^)]{6,}\)|(?:,\s*\w+){2,}", req_text))
    if (
        (has_enum or missing_code)
        and 0.25 <= best_cov < params["hs_cov_min_lex"]
        and best_cos_at_cov >= params["hs_part_min_cos"]
    ):
        quotes = _best_spans_in_window(profile, best_win[0], best_win[1], best_matched)
        if quotes:
            return 1, quotes, "HS_ENUM_OR_NUM_PARTIAL"

    return ABSTAIN, [], "HS_UNCERTAIN_PARAPHRASE_ZONE"


def handle_soft_skill(
    req_text: str,
    profile: ResumeProfile,
    hits: Sequence[tuple[int, float, float, float]],
    windows: Sequence[tuple[int, int]],
    params: Mapping[str, float],
) -> tuple[int, list[ResumeSpan], str]:
    """Evaluate soft skill requirement conservatively."""
    nt = norm_text(req_text)
    _, q_ks = key_tokens_and_stems(req_text)
    q_set = set(q_ks)

    if re.search(r"\b(?:в\s+команд\w*|командн\w*\s+работ\w*|работ\w*\s+в\s+коллектив\w*)\b", nt):
        team_re = re.compile(
            r"\b(?:в\s+команд\w*|в\s+составе\s+(?:бригад\w*|отделен\w*|подразделен\w*|групп\w*|смен\w*)|"
            r"совместно\s+с\s+|вместе\s+с\s+(?:коллег\w*|ответственн\w*|наставник\w*|врач\w*|мастер\w*))\b",
            re.I,
        )
        for sp in profile.spans:
            if not sp.is_wish and team_re.search(sp.effective_text):
                return 0, [sp], "SS_EXPLICIT_TEAMWORK_EVIDENCE"

    if not q_set:
        return ABSTAIN, [], "SS_EMPTY_KEY_STEMS"

    max_cos = max((h[1] for h in hits), default=-1.0)
    for j, cos, _bm, _rrf in hits:
        wa, wb = windows[j]
        chunk_txt = profile.text[wa:wb]
        c_stems = set(stem_seq(chunk_txt))
        m_stems = q_set & c_stems
        if not m_stems or has_negated_stem(chunk_txt, m_stems):
            continue
        cov = len(m_stems) / len(q_set)
        if cov >= 0.80 and cos >= params["ss_pos_min_cos"]:
            quotes = _best_spans_in_window(profile, wa, wb, m_stems)
            if quotes:
                return 0, quotes, "SS_EXPLICIT_LEXICAL_EVIDENCE"

    if q_set <= _ABSTRACT_TRAIT_STEMS or (len(q_set) == 1 and next(iter(q_set)) in _ABSTRACT_TRAIT_STEMS):
        return ABSTAIN, [], "SS_ABSTRACT_TRAIT_NO_EXPLICIT_TEXT"

    concrete_stems = q_set - _ABSTRACT_TRAIT_STEMS
    if concrete_stems and not (concrete_stems & profile.all_confirmed_stems) and max_cos < params["ss_neg_max_cos"]:
        return 2, [], "SS_CONCRETE_OBJECT_ABSENT"

    return ABSTAIN, [], "SS_UNCERTAIN_BEHAVIORAL_EVIDENCE"


# ---------------------------------------------------------------------------
# Gate LR & Frozen LR3 Runtime & Unified E4CoverageEngine
# ---------------------------------------------------------------------------
class GateModel:
    """Verified immutable Gate LR artifact with restricted unpickler and locked Stage B+ threshold."""

    EXPECTED_MODEL_SHA256 = "b7e645d6c1bcf6e16239f8ec708576ad3260d3e15fe04e0d1e529639ad67269e"

    def __init__(self, joblib_path: Path, spec_path: Path, locked_threshold: float) -> None:
        """Load and verify frozen Gate LR model."""
        raw = joblib_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != self.EXPECTED_MODEL_SHA256:
            raise ValueError("Контрольная сумма gate_lr.joblib не совпадает с зафиксированным артефактом")
        allow = {
            (c.__module__, c.__name__): c
            for c in (
                Pipeline,
                FeatureUnion,
                TfidfVectorizer,
                TfidfTransformer,
                LogisticRegression,
                NumpyArrayWrapper,
                np.ndarray,
                np.dtype,
                np.float64,
            )
        }

        class CheckedUnpickler(NumpyUnpickler):  # type: ignore[misc]
            def find_class(self, mod: str, name: str) -> Any:
                return allow[mod, name]

        self._model = CheckedUnpickler(str(joblib_path), io.BytesIO(raw), True).load()
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        if (
            spec.get("normalization") != "NFKC_casefold_whitespace"
            or spec.get("positive_label") != "NOT_ASSESSABLE"
            or self._model.classes_.tolist() != [0, 1]
            or not (0.0 < locked_threshold < 1.0)
        ):
            raise ValueError("Некорректная спецификация Gate LR")
        self.threshold = float(locked_threshold)
        self.model_sha256 = digest
        self.version = fingerprint({"model_sha256": digest, "threshold": self.threshold, "norm": "NFKC_casefold_ws"})

    def score_many(self, texts: Sequence[str]) -> dict[str, tuple[float, bool]]:
        """Evaluate P(NOT_ASSESSABLE) and is_assessable once per unique raw requirement string."""
        if not texts:
            return {}
        norm_to_raws: dict[str, list[str]] = {}
        for t in texts:
            norm_to_raws.setdefault(gate_norm(t), []).append(t)
        unique_norms = list(norm_to_raws.keys())
        probs = self._model.predict_proba(unique_norms)[:, 1].tolist()
        out: dict[str, tuple[float, bool]] = {}
        for n_txt, p_na in zip(unique_norms, probs, strict=True):
            p_val = float(p_na)
            assessable = p_val < self.threshold
            for raw_t in norm_to_raws[n_txt]:
                out[raw_t] = (p_val, assessable)
        return out


class LR3Scorer:
    """Exact frozen Stage B PairFeatures (17 features in locked order) + StandardScaler + LR3 weights."""

    NAMES: ClassVar[list[str]] = [
        "bm25",
        "query_overlap",
        "jaccard",
        "q_len",
        "c_len",
        "q_numbers",
        "number_overlap",
        "missing_number",
        "q_negation",
        "c_negation",
        *TYPES,
        "cosine",
    ]

    def __init__(self, lr3_path: Path, pair_features_path: Path) -> None:
        """Load LR3 weights and pair feature normalization statistics."""
        pf = json.loads(pair_features_path.read_text(encoding="utf-8"))
        if pf.get("names") != self.NAMES:
            raise ValueError("Порядок признаков pair_features.json не совпадает со спецификацией LR3")
        self.n_docs = int(pf["n_docs"])
        self.avgdl = float(pf["avgdl"])
        self.df: Counter[str] = Counter(pf["df"])
        self.mean = np.asarray(pf["mean"], dtype=np.float64)
        self.scale = np.asarray(pf["scale"], dtype=np.float64)

        lr = json.loads(lr3_path.read_text(encoding="utf-8"))
        if lr.get("classes") != [0, 1, 2]:
            raise ValueError("Классы LR3.json должны быть [0, 1, 2]")
        self.w = np.asarray(lr["coef"], dtype=np.float64)
        self.b = np.asarray(lr["intercept"], dtype=np.float64)
        self._tok_cache: dict[str, tuple[str, ...]] = {}

    def _tokens(self, s: str) -> tuple[str, ...]:
        res = self._tok_cache.get(s)
        if res is None:
            norm = unicodedata.normalize("NFKC", s).casefold().replace("ё", "е")
            res = tuple(WORD_RE.findall(norm))
            if len(self._tok_cache) < 32000:
                self._tok_cache[s] = res
        return res

    def lexical_one(self, q: str, d: str, req_type: str) -> list[float]:
        """Compute 16 lexical and requirement-type features for a (req, chunk) pair."""
        typ = canonical_req_type(req_type)
        if typ not in TYPES:
            raise ValueError(f"Неизвестный тип требования для LR3: {req_type}")
        qt, ct = self._tokens(q), self._tokens(d)
        qs, cs = set(qt), set(ct)
        inter = len(qs & cs)
        counts = Counter(ct)
        bm = 0.0
        for w in sorted(qs):
            tf = counts[w]
            df = self.df[w]
            if tf:
                bm += (
                    math.log1p((self.n_docs - df + 0.5) / (df + 0.5))
                    * tf
                    * 2.2
                    / (tf + 1.2 * (0.25 + 0.75 * len(ct) / self.avgdl))
                )
        a, b = set(NUM_RE.findall(q)), set(NUM_RE.findall(d))
        return [
            bm,
            inter / max(1, len(qs)),
            inter / max(1, len(qs | cs)),
            len(qt),
            len(ct),
            len(a),
            len(a & b),
            int(bool(a - b)),
            int(bool(qs & NEG_WORDS)),
            int(bool(cs & NEG_WORDS)),
        ] + [int(typ == t) for t in TYPES]

    def predict_proba(self, triples_with_cos: Sequence[tuple[str, str, str, float]]) -> np.ndarray:
        """Compute 17 features and return (N, 3) softmax probabilities [COVERED, PARTIALLY_COVERED, NOT_COVERED]."""
        if not triples_with_cos:
            return np.empty((0, 3), dtype=np.float64)
        rows = [[*self.lexical_one(q, d, t), float(np.clip(cos, -1.0, 1.0))] for q, d, t, cos in triples_with_cos]
        x = np.asarray(rows, dtype=np.float32).reshape(-1, len(self.NAMES))
        if not np.isfinite(x).all():
            raise ValueError("Некорректные значения признаков LR3")
        scaled = (x.astype(np.float64) - self.mean) / self.scale
        proba = softmax(scaled @ self.w.T + self.b, axis=1)
        if proba.shape != (len(triples_with_cos), 3) or not np.isfinite(proba).all():
            raise ValueError("LR3 вернул некорректные вероятности")
        return np.asarray(proba, dtype=np.float64)


@dataclass(slots=True)
class E4Stats:
    """Telemetry of the most recent E4 batch call."""

    resume_profile_s: float = 0.0
    rules_s: float = 0.0
    lr3_s: float = 0.0
    gate_na_reqs: int = 0
    rule_decided_reqs: int = 0
    lr3_fallback_reqs: int = 0
    lr3_pair_calls: int = 0


class E4CoverageEngine:
    """Production E4 coverage engine verified against manifest.json and locked_params.json."""

    def __init__(self, path: str, manifest_path: str) -> None:
        """Load and verify all E4 artifacts against manifest.json and locked_params.json."""
        root = Path(path)
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["models"]
        if ARTIFACT_KEY not in manifest:
            raise ValueError(f"В manifest.json отсутствует запись {ARTIFACT_KEY}")
        expected_files: dict[str, str] = manifest[ARTIFACT_KEY]["files"]
        required = (
            "gate_lr.joblib",
            "gate_inference_spec.json",
            "LR3.json",
            "pair_features.json",
            "locked_params.json",
            "candidate_lock.json",
        )
        if not set(required) <= expected_files.keys():
            raise ValueError("Неполный набор файлов e4-coverage в manifest.json")
        for fname, checksum in expected_files.items():
            fpath = root / fname
            if not fpath.is_file() or _file_sha256(fpath) != checksum:
                raise ValueError(f"Артефакт {fpath} отсутствует или не совпадает с manifest.json")

        locked = json.loads((root / "locked_params.json").read_text(encoding="utf-8"))
        cand_lock = json.loads((root / "candidate_lock.json").read_text(encoding="utf-8"))

        chunk_cfg = locked["chunk_retrieval"]
        if (
            chunk_cfg.get("tokens") != CHUNK_WIDTH
            or chunk_cfg.get("overlap") != CHUNK_OVERLAP
            or chunk_cfg.get("k") != CHUNK_LIMIT
            or chunk_cfg.get("cosine_cutoff") is not CHUNK_COSINE_THRESHOLD
        ):
            raise ValueError("Параметры Chunk Retrieval не совпадают с locked_params.json")
        if abs(float(cand_lock["winner"]["threshold"]) - CANDIDATE_COSINE_THRESHOLD) > 1e-12:
            raise ValueError("Порог Candidate Retrieval не совпадает с candidate_lock.json")

        self.gate = GateModel(
            root / "gate_lr.joblib", root / "gate_inference_spec.json", float(locked["gate_threshold"])
        )
        self.lr3 = LR3Scorer(root / "LR3.json", root / "pair_features.json")
        self.rule_params: dict[str, float] = {k: float(v) for k, v in locked["e3_typed"].items()}
        self.candidate_threshold = float(cand_lock["winner"]["threshold"])

        self.config: dict[str, Any] = {
            "model": MODEL_NAME,
            "files": {k: expected_files[k] for k in required},
            "gate_threshold": self.gate.threshold,
            "candidate_cosine_threshold": self.candidate_threshold,
            "chunk": chunk_cfg,
            "e3_typed": self.rule_params,
            "profile": E4_COVERAGE_PROFILE,
        }
        self.version = fingerprint(self.config)
        self.last_stats = E4Stats()

    def evaluate_rule(
        self,
        req_text: str,
        req_type: str,
        profile: ResumeProfile,
        hits: Sequence[tuple[int, float, float, float]],
        windows: Sequence[tuple[int, int]],
    ) -> tuple[int, list[ResumeSpan], str, str]:
        """Run the specialized typed handler; return (cls_id_or_ABSTAIN, spans, handler_name, reason)."""
        typ = canonical_req_type(req_type)
        if typ == "QUALIFICATION" or (_QUAL_TRIGGER_RE.search(req_text) and not _DRIVER_GUARD_RE.search(req_text)):
            cls, spans, reason = handle_qualification(req_text, profile)
            return cls, spans, "QUALIFICATION", reason
        if typ == "LANGUAGE":
            cls, spans, reason = handle_language(req_text, profile)
            return cls, spans, "LANGUAGE", reason
        if typ == "CERTIFICATION":
            cls, spans, reason = handle_certification(req_text, profile)
            return cls, spans, "CERTIFICATION", reason
        if typ == "EDUCATION":
            cls, spans, reason = handle_education(req_text, profile)
            return cls, spans, "EDUCATION", reason
        if typ == "EXPERIENCE":
            cls, spans, reason = handle_experience(req_text, profile)
            return cls, spans, "EXPERIENCE", reason
        if typ == "HARD_SKILL":
            cls, spans, reason = handle_hard_skill(req_text, profile, hits, windows, self.rule_params)
            return cls, spans, "HARD_SKILL", reason
        if typ == "SOFT_SKILL":
            cls, spans, reason = handle_soft_skill(req_text, profile, hits, windows, self.rule_params)
            return cls, spans, "SOFT_SKILL", reason
        return ABSTAIN, [], "UNKNOWN", "UNSUPPORTED_TYPE"


STATUS_BY_CLASS_ID: dict[int, RequirementStatus] = {
    0: RequirementStatus.COVERED,
    1: RequirementStatus.PARTIALLY_COVERED,
    2: RequirementStatus.NOT_COVERED,
    3: RequirementStatus.NOT_ASSESSABLE,
}
