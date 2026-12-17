"""Deterministic morphological stemming, key-term extraction, negation, and numeric constraint utilities.

No synonym dictionaries derived from control examples. Uses only standard Russian inflectional rules
and general grammatical/boilerplate stopword filtering.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

WORD_RE = re.compile(r"[^\W_]+")
NEG_TOKENS = {"не", "нет", "без", "отсутствует", "отсутствие", "отсутствием", "никаких"}

# Grammatical function words + generic vacancy requirement framing words
STOPWORDS = {
    "и", "в", "во", "на", "с", "со", "по", "для", "от", "до", "из", "к", "ко", "у", "о", "об", "обо",
    "при", "или", "либо", "а", "но", "да", "как", "так", "же", "ли", "бы", "то", "за", "над", "под",
    "между", "через", "после", "перед", "около", "среди", "внутри", "вне", "кроме", "включая",
    "это", "этот", "эта", "эти", "этих", "этим", "тот", "та", "те", "тех", "все", "всех", "всей",
    "свой", "своих", "своей", "своего", "его", "ее", "их", "который", "которая", "которые", "которых",
    "быть", "есть", "был", "была", "были", "будет", "может", "должен", "должна", "должны",
    # Generic framing words in vacancy requirements
    "знание", "знания", "знаний", "знать", "знаком", "знакомство",
    "умение", "умения", "уметь",
    "навык", "навыки", "навыков", "навыками",
    "владение", "владеть", "уверенный", "уверенное", "уверенного", "базовый", "базовые",
    "наличие", "иметь", "имеющий", "имеющие",
    "опыт", "опыта", "стаж", "стажа", "работа", "работы", "работе", "работать", "рабочий", "рабочих",
    "область", "области", "сфера", "сфере", "направление", "направлению", "часть", "части",
    "основа", "основы", "основ", "правило", "правила", "правил", "порядок", "порядка",
    "принцип", "принципы", "принципов", "норма", "нормы", "норм", "требование", "требования", "требований",
    "способность", "готовность", "желание", "стремление",
    "обязателен", "обязательно", "желателен", "желательно", "приветствуется", "преимуществом",
    "уровень", "уровне", "уровня", "высокий", "высоком", "хороший", "хорошее",
    "проведение", "проведения", "выполнение", "выполнения", "осуществление", "осуществления",
    "обеспечение", "обеспечения", "организация", "организации", "соблюдение", "соблюдения",
    "использование", "использования", "использованием", "применение", "применения", "применением",
    "участие", "участия", "понимание", "понимания", "ведение", "ведения", "контроль", "контроля",
    "соответствующий", "соответствующей", "соответствии", "установленный", "установленном",
    "действующий", "действующей", "действующих", "действующего", "современный", "современных",
    "различный", "различных", "основной", "основных", "основные", "общий", "общие", "общих",
    "профессиональный", "профессиональной", "профессионального", "профессиональных",
    "специальность", "специальности", "профессия", "профессии", "должность", "должности",
    "не", "нет", "без", "менее", "более", "свыше", "год", "года", "лет", "месяц", "месяца", "месяцев",
}

# Standard Russian inflectional endings (ordered longest first) for light Porter/Snowball-style stemming
_RU_ENDINGS = (
    "иями", "ями", "ами", "его", "ого", "ему", "ому", "ыми", "ими", "ать", "ять", "ить", "еть", "уть",
    "ться", "тся", "вши", "ивш", "ывш", "ющ", "ащ", "ящ", "ущ", "ем", "им", "ом", "ым",
    "ая", "яя", "ое", "ее", "ые", "ие", "ой", "ей", "ий", "ый", "ую", "юю",
    "ам", "ям", "ах", "ях", "ов", "ев", "ии", "ия", "ию", "ием", "ью", "ья", "ье",
    "ла", "ли", "ло", "ть", "ти",
    "а", "я", "о", "е", "ы", "и", "у", "ю", "й", "ь",
)

ROMAN_TO_INT = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}
WORD_NUM_TO_INT = {
    "один": 1, "одного": 1, "одной": 1, "первый": 1, "первой": 1, "первого": 1, "первая": 1,
    "два": 2, "двух": 2, "второй": 2, "второго": 2, "вторая": 2,
    "три": 3, "трех": 3, "третий": 3, "третьего": 3, "третья": 3,
    "четыре": 4, "четырех": 4, "четвертый": 4, "четвертого": 4,
    "пять": 5, "пяти": 5, "пятый": 5, "пятого": 5,
    "шесть": 6, "шести": 6, "семь": 7, "семи": 7, "восемь": 8, "десять": 10,
    "полгода": 0.5, "полугода": 0.5,
}


def norm_text(s: str) -> str:
    return unicodedata.normalize("NFKC", s).casefold().replace("ё", "е")


@lru_cache(maxsize=32000)
def norm_tokens(s: str) -> tuple[str, ...]:
    return tuple(WORD_RE.findall(norm_text(s)))


@lru_cache(maxsize=64000)
def stem_word(w: str) -> str:
    if len(w) <= 3 or w.isdigit():
        return w
    # Keep short abbreviations intact
    if not any("а" <= ch <= "я" for ch in w):
        return w.rstrip("s") if len(w) > 4 else w
    for suf in _RU_ENDINGS:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            base = w[: -len(suf)]
            # Strip derivational adjective suffix lightly so 'строительный'/'строительных'/'строительном' align
            for adj in ("тельн", "ическ", "онн", "енн", "ск", "н"):
                if base.endswith(adj) and len(base) - len(adj) >= 4:
                    return base[: -len(adj)]
            return base
    return w


@lru_cache(maxsize=32000)
def stem_seq(s: str) -> tuple[str, ...]:
    return tuple(stem_word(w) for w in norm_tokens(s))


@lru_cache(maxsize=32000)
def key_tokens_and_stems(s: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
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
    """Return True if any matched stem in `text` is preceded within `window` tokens by a negation token."""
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


# Numeric constraint extraction
_LOWER_BOUND_RE = re.compile(
    r"(?:от|не\s+менее|свыше|более|старше|минимум)\s*(\d+(?:[.,]\d+)?)"
    r"(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?(?:\s*[-хxгомуй]+)?\s*"
    r"(лет|года?|г\.|месяц\w*|мес\.?)",
    re.I,
)
_RANGE_DUR_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s*[-–]\s*(\d+(?:[.,]\d+)?)\s*(лет|года?|месяц\w*)",
    re.I,
)
_PLAIN_DUR_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)(?:\s*[-хxгомуй]+)?\s*(лет|года?|месяц\w*)",
    re.I,
)
_WORD_DUR_RE = re.compile(
    r"(?:не\s+менее|от|более)?\s*\b(одного|одной|двух|трех|четырех|пяти|шести|полугода|полгода)\s*(лет|года?|месяц\w*)?",
    re.I,
)
_EXACT_ID_NUM_RE = re.compile(
    r"\b(\d+[а-яa-z]+|[а-яa-z]+\d+|\d+(?:[.,]\d+)?)\b",
    re.I,
)


def parse_required_months(text: str) -> tuple[float | None, bool]:
    """Return (required_min_months, no_experience_ok) from a requirement text."""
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


def extract_numeric_constraints(text: str) -> dict:
    """Extract structured numeric constraints for E2 lexical comparison."""
    nt = norm_text(text)
    min_months, no_exp = parse_required_months(nt)
    # Exact numbers/codes (like '29н', '1000', '4', '8.3', '302н') excluding duration numbers already captured
    dur_spans = [m.span() for m in _LOWER_BOUND_RE.finditer(nt)] + [
        m.span() for m in _PLAIN_DUR_RE.finditer(nt)
    ]

    def in_dur(pos: tuple[int, int]) -> bool:
        return any(pos[0] >= a and pos[1] <= b for a, b in dur_spans)

    exact_codes: set[str] = set()
    for m in _EXACT_ID_NUM_RE.finditer(nt):
        if in_dur(m.span()):
            continue
        tok = m.group(1).replace(",", ".")
        # Ignore trivial hyphenated endings like '2-х'
        if any(c.isdigit() for c in tok):
            exact_codes.add(tok)

    return {
        "min_months": min_months,
        "no_exp": no_exp,
        "exact_codes": exact_codes,
    }
