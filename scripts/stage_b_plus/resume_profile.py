"""One-time structured attribute extraction from full resume text for E3 and E4.

Extracts atomic lossless line/sentence spans (with exact [start, end) character offsets)
and typed attributes: experience periods & durations, education levels & domains,
languages & CEFR/proficiency levels, certifications/permits/licenses, and qualifications/ranks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from common import tok_size
from text_norm import (
    ROMAN_TO_INT,
    WORD_NUM_TO_INT,
    key_tokens_and_stems,
    norm_text,
    norm_tokens,
    stem_seq,
    stem_word,
)

# Reference year-month matching the frozen dataset generation horizon (June 2026)
REF_YEAR = 2026
REF_MONTH = 6
REF_YM = REF_YEAR * 12 + REF_MONTH

MONTH_MAP = {
    "январ": 1, "феврал": 2, "март": 3, "апрел": 4, "ма": 5, "май": 5, "мая": 5, "мае": 5,
    "июн": 6, "июл": 7, "август": 8, "сентябр": 9, "октябр": 10, "ноябр": 11, "декабр": 12,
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

# Date patterns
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
_RU_MON_SAME_YEAR_RE = re.compile(
    rf"\b({_MON_WORDS})\s*[—–-]\s*({_MON_WORDS})\s+(19\d{{2}}|20\d{{2}})\b",
    re.I,
)
_SINCE_MON_YEAR_RE = re.compile(
    rf"\bс\s+({_MON_WORDS})\s+(19\d{{2}}|20\d{{2}})\s*(?:г\.?|года)\b(?!\s*по\b)",
    re.I,
)
_SINCE_YEAR_WORK_RE = re.compile(
    r"(?:работаю[^.\n]{0,50}?\bс\s+(19\d{2}|20\d{2})\s*(?:г\.?|года)|\bс\s+(19\d{2}|20\d{2})\s*(?:г\.?|года)\s+работаю)",
    re.I,
)

# Language dictionary (canonical id -> regex)
LANGUAGE_PATTERNS: dict[str, re.Pattern] = {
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

# Broad education / profession domain groupings (general Russian domain roots, no test leakage)
EDU_DOMAINS: dict[str, tuple[str, ...]] = {
    "med": ("медицин", "лечеб", "педиатр", "сестрин", "стоматолог", "фармацевт", "акушер", "гинеколог", "терапи", "хирург", "кардиолог", "фельдшер"),
    "law": ("юрид", "юриспруденц", "правов", "правовед", "судеб", "уголовн", "гражданск"),
    "econ": ("эконом", "финанс", "бухгалтер", "налог", "кредит", "аудит", "банков"),
    "ped": ("педагог", "учител", "воспитател", "дошкольн", "преподава"),
    "tech": ("технич", "технолог", "инженер", "машиностр", "механ", "электро", "теплотехн", "теплов", "автоматиз", "приборостр", "металлург", "свароч", "радиотехн", "энергет"),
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
    nt = norm_text(text)
    if re.search(r"\b(?:c1|c2|с1|с2|advanced|proficiency|свободн\w*|в\s+совершенстве|совершенств\w*|родн\w*|высок\w*\s+уров\w*)\b", nt):
        return 4
    if re.search(r"\b(?:b2|в2|upper[-\s]?intermediate|выше\s+среднего|уверенн\w*\s+уров\w*|рабоч\w*\s+уров\w*)\b", nt):
        return 3
    if re.search(r"\b(?:b1|в1|pre[-\s]?intermediate|intermediate|средн\w*\s+уров\w*|читаю\s+(?:несложн|техническ|профессиональн)|чтени\w+\s+(?:и\s+перевод|техническ|документац))\b", nt):
        return 2
    if re.search(r"\b(?:a1|a2|а1|а2|elementary|beginner|базов\w*|начальн\w*|со\s+словарем)\b", nt):
        return 1
    return None


@dataclass
class ResumeSpan:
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

    def to_quote(self) -> dict:
        return {"start": self.start, "end": self.end, "text": self.text}


@dataclass
class ExpEntry:
    span: ResumeSpan
    ym_start: int
    ym_end: int
    months: int
    is_practice: bool
    context_stems: frozenset[str]


@dataclass
class EduEntry:
    span: ResumeSpan
    levels: frozenset[str]  # {'POSTGRAD_MED', 'HIGHER', 'SPO', 'DPO', 'SCHOOL'}
    domains: frozenset[str]
    stems: frozenset[str]


@dataclass
class LangEntry:
    span: ResumeSpan
    lang: str
    level: int | None


@dataclass
class CertEntry:
    span: ResumeSpan
    kind: str  # 'med_book', 'med_exam', 'no_criminal', 'electro', 'driver', 'accreditation', 'certificate', 'permit', 'training'
    stems: frozenset[str]
    electro_group: int | None = None
    electro_above_1000: bool = False
    driver_cats: frozenset[str] = field(default_factory=frozenset)


@dataclass
class QualEntry:
    span: ResumeSpan
    rank: int | None  # worker разряд 1..8
    category: int | None  # квалификационная категория: 1 (вторая), 2 (первая), 3 (высшая)
    qual_level: int | None  # квалификационный уровень
    stems: frozenset[str] = field(default_factory=frozenset)


@dataclass
class ResumeProfile:
    resume_id: str
    text: str
    spans: list[ResumeSpan]
    all_confirmed_stems: frozenset[str]
    exp_entries: list[ExpEntry]
    total_work_months: int
    total_practice_months: int
    career_start: bool
    edu_entries: list[EduEntry]
    highest_edu_rank: int  # 0=unknown, 1=SCHOOL, 2=SPO, 3=HIGHER, 4=POSTGRAD_MED
    has_dpo: bool
    lang_entries: list[LangEntry]
    cert_entries: list[CertEntry]
    qual_entries: list[QualEntry]


def _split_atomic_spans(text: str) -> list[tuple[int, int, str]]:
    """Split resume into lossless non-empty line/sentence spans, each <= 64 USER2 tokens."""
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
            elif any(k in low for k in ("опыт", "путь", "практик", "участок", "служба", "бригада", "сети", "монтаж", "подряд")):
                section = "EXPERIENCE"
            elif any(k in low for k in ("дополнительн", "навык", "сертификат", "квалификац")):
                section = "SKILLS_CERT"
            elif "пример" in low or "задач" in low:
                section = "TASK_EXAMPLE"

        if tok_size(line_str) <= 64:
            out.append((a, b, section))
        else:
            # Split long paragraph on sentence boundaries while keeping <= 64 USER2 tokens
            cuts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?;])\s+", line_str)] + [len(line_str)]
            cur = 0
            for idx in range(1, len(cuts)):
                nxt = cuts[idx]
                if tok_size(line_str[cur:nxt]) > 64 and nxt > cuts[idx - 1] and cur < cuts[idx - 1]:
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
                    # Hard split if single sentence still > 64 tokens
                    while tok_size(text[rem_a:rem_b]) > 64:
                        mid = rem_a + max(40, (rem_b - rem_a) // 2)
                        sp_pos = text.rfind(" ", rem_a + 20, min(rem_b, rem_a + 260))
                        cut_p = sp_pos if sp_pos > rem_a else mid
                        while cut_p > rem_a and tok_size(text[rem_a:cut_p]) > 64:
                            sp2 = text.rfind(" ", rem_a + 10, cut_p - 1)
                            cut_p = sp2 if sp2 > rem_a else cut_p - 10
                        sb2 = cut_p
                        while sb2 > rem_a and text[sb2 - 1].isspace():
                            sb2 -= 1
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
        if m.group(5):
            ym2 = REF_YM
        else:
            ym2 = int(m.group(3)) * 12 + int(m.group(4))
        ym1 = y1 * 12 + m1
        if ym2 >= ym1:
            intervals.append((ym1, ym2))

    if intervals:
        return intervals

    for m in _RU_MON_YEAR_RANGE_RE.finditer(line):
        m1, y1 = _month_num(m.group(1)), int(m.group(2))
        if m.group(5):
            ym2 = REF_YM
        else:
            ym2 = int(m.group(4)) * 12 + _month_num(m.group(3))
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
        if REF_YM >= ym1:
            intervals.append((ym1, REF_YM))

    for m in _SINCE_YEAR_WORK_RE.finditer(line):
        yr = int(m.group(1) or m.group(2))
        ym1 = yr * 12 + 6
        if REF_YM >= ym1:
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


def parse_driver_categories(text: str) -> frozenset[str]:
    # Extract category letters near 'категори*' or 'прав*'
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


def build_resume_profile(resume_id: str, text: str) -> ResumeProfile:
    raw_spans = _split_atomic_spans(text)
    spans: list[ResumeSpan] = []
    all_confirmed: set[str] = set()
    career_start = bool(re.search(r"\bначало\s+карьеры\b", text, re.I))

    for a, b, sec in raw_spans:
        raw_s = text[a:b]
        assert raw_s == text[a:b] and raw_s.strip()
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

        # 1. Experience intervals (gather context stems from current + next 4 lines in same section)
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
            # Explicit undated classroom/workshop practice
            exp_entries.append(
                ExpEntry(
                    span=sp,
                    ym_start=REF_YM,
                    ym_end=REF_YM,
                    months=1,
                    is_practice=True,
                    context_stems=sp.stem_set,
                )
            )
            prac_intervals.append((REF_YM, REF_YM))

        # 2. Education extraction
        levels: set[str] = set()
        if re.search(r"\b(?:ординатур\w*|интернатур\w*)\b", nt):
            levels.add("POSTGRAD_MED")
            levels.add("HIGHER")
        if re.search(
            r"\b(?:высш\w*\s+(?:\w+\s+)?образован\w*|университет\w*|академи[яиюей]|"
            r"бакалавр\w*|магистр\w*|специалитет\w*|вуз\b|институт\w*)\b",
            nt,
        ):
            # Guard 'институт' against being just workplace unless in EDUCATION or paired with graduation year / specialty
            if "институт" not in nt or sp.section == "EDUCATION" or re.search(r"\b(?:19|20)\d{2}\s*(?:г\.?|год)", nt) or "окончил" in nt:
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
                EduEntry(
                    span=sp,
                    levels=frozenset(levels),
                    domains=_detect_domains(sp.stem_set),
                    stems=sp.stem_set,
                )
            )

        # 3. Language extraction
        for lang_id, pat in LANGUAGE_PATTERNS.items():
            if pat.search(nt):
                lang_entries.append(LangEntry(span=sp, lang=lang_id, level=parse_lang_level(nt)))

        # 4. Certifications / permits / clearances
        if re.search(r"\b(?:медицинск\w*\s+книжк\w*|санитарн\w*\s+книжк\w*|лмк|санитарн\w*\s+минимум|санминимум)\b", nt):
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
                CertEntry(
                    span=sp,
                    kind="electro",
                    stems=sp.stem_set,
                    electro_group=grp,
                    electro_above_1000=above,
                )
            )
        if re.search(r"\b(?:водительск\w*\s+(?:удостоверен\w*|прав\w*)|прав\w*\s+категори\w*|удостоверен\w*\s+тракторист\w*|тракторн\w*\s+прав\w*)\b", nt):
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

        # 5. Qualifications / worker ranks / categories
        rm = re.search(r"\b([1-8])\s*(?:-?[йгому]+\s*)?разряд\w*", nt)
        rank_val = int(rm.group(1)) if rm else None

        cat_val = None
        if not re.search(r"\b(?:водительск\w*|прав\w*|тракторист\w*)\b", nt):
            cm = re.search(r"\b(высш\w*|перв\w*|втор\w*|1|2)\s*(?:-?[яйая]+\s*)?(?:квалификационн\w*\s+)?категори\w*", nt)
            if cm:
                cw = cm.group(1)
                if cw.startswith("высш"):
                    cat_val = 3
                elif cw.startswith("перв") or cw == "1":
                    cat_val = 2
                elif cw.startswith("втор") or cw == "2":
                    cat_val = 1

        ql_val = None
        qm = re.search(r"\b([1-9]|перв\w*|втор\w*|трет\w*|четверт\w*|пят\w*)\s*(?:-?[йгому]+\s*)?квалификационн\w*\s+уров\w*", nt)
        if qm:
            qw = qm.group(1)
            ql_val = int(qw) if qw.isdigit() else int(WORD_NUM_TO_INT.get(qw, 0)) or None

        if rank_val is not None or cat_val is not None or ql_val is not None:
            qual_entries.append(
                QualEntry(
                    span=sp,
                    rank=rank_val,
                    category=cat_val,
                    qual_level=ql_val,
                    stems=sp.stem_set,
                )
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
    )
