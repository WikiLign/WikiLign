"""Precision-aware date exact match using Wikidata frame metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Literal, Optional, Tuple

from pipeline.matching.phrase_object_normalizer import (
    date_phrase_aliases,
    date_year_exact_match,
    is_date_phrase_object,
)

DatePrecision = Literal["MILLENNIUM", "CENTURY", "DECADE", "YEAR", "MONTH", "DAY"]

_PRECISION_ORDER: Tuple[DatePrecision, ...] = (
    "DAY",
    "MONTH",
    "YEAR",
    "DECADE",
    "CENTURY",
    "MILLENNIUM",
)
_PRECISION_RANK: Dict[DatePrecision, int] = {
    "MILLENNIUM": 0,
    "CENTURY": 1,
    "DECADE": 2,
    "YEAR": 3,
    "MONTH": 4,
    "DAY": 5,
}

_YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")


@dataclass(frozen=True)
class ParsedDate:
    year: int
    month: Optional[int] = None
    day: Optional[int] = None


@dataclass(frozen=True)
class DateAlignmentFields:
    """Recorded on alignment output (no WK precision)."""

    date_wd_precision: DatePrecision
    date_effective_precision: DatePrecision
    date_precision_relaxation: bool
    object_match_type: str


def normalize_wd_precision(raw: Optional[str]) -> Optional[DatePrecision]:
    if not raw:
        return None
    token = str(raw).strip().lower()
    if token == "day":
        return "DAY"
    if token == "month":
        return "MONTH"
    if token == "year":
        return "YEAR"
    return None


def slot_is_time(metadata: Optional[dict]) -> bool:
    return bool(metadata and metadata.get("precision"))


def predicate_for_match_role(wd_predicate: str, match_role: str) -> str:
    if match_role == "main":
        return wd_predicate
    if match_role.startswith("qualifier:"):
        return match_role.split(":", 1)[1]
    return match_role


def parse_iso_qid(qid: str) -> Optional[ParsedDate]:
    if not qid:
        return None
    text = str(qid).strip()
    if text.startswith("+"):
        text = text[1:]
    if "T" in text:
        text = text.split("T", 1)[0]
    parts = text.split("-")
    if len(parts) < 1:
        return None
    try:
        year = int(parts[0])
    except ValueError:
        return None
    month: Optional[int] = None
    day: Optional[int] = None
    if len(parts) >= 2 and parts[1] != "00":
        try:
            month = int(parts[1])
        except ValueError:
            month = None
    if len(parts) >= 3 and parts[2] != "00":
        try:
            day = int(parts[2])
        except ValueError:
            day = None
    # Wikidata sometimes emits non-calendar days (e.g. 1990-02-30); drop day.
    if month is not None and day is not None:
        try:
            date(year, month, day)
        except ValueError:
            day = None
    if month is not None and not (1 <= month <= 12):
        month = None
        day = None
    return ParsedDate(year=year, month=month, day=day)


def trunc_tuple(parsed: ParsedDate, precision: DatePrecision) -> Tuple[int, ...]:
    if precision == "YEAR":
        return (parsed.year,)
    if precision == "MONTH":
        if parsed.month is None:
            return (parsed.year,)
        return (parsed.year, parsed.month)
    if parsed.month is None or parsed.day is None:
        if parsed.month is not None:
            return (parsed.year, parsed.month)
        return (parsed.year,)
    return (parsed.year, parsed.month, parsed.day)


def _precision_coarser_or_equal(candidate: DatePrecision, limit: DatePrecision) -> bool:
    return _PRECISION_RANK[candidate] <= _PRECISION_RANK[limit]


def _object_match_type(wd_precision: DatePrecision, effective: DatePrecision, relaxed: bool) -> str:
    if not relaxed and effective == wd_precision:
        return "date_exact_match"
    if relaxed:
        return "date_precision_relaxed_match"
    return "date_exact_match"


@dataclass(frozen=True)
class WkDateSpan:
    parsed: ParsedDate
    precision: DatePrecision


def _month_token_to_int(token: str) -> Optional[int]:
    from datetime import datetime

    token = token.strip()
    for fmt in ("%B", "%b"):
        try:
            return datetime.strptime(token, fmt).month
        except ValueError:
            continue
    return None


def _normalize_wk_text(wk_text: str) -> str:
    return " ".join(str(wk_text).lower().split())


def _alias_boundary_pattern(alias_norm: str) -> str:
    """Word-boundary search; years use digit boundaries to avoid partial hits."""
    escaped = re.escape(alias_norm)
    if re.fullmatch(r"\d{4}", alias_norm):
        return rf"(?<!\d){escaped}(?!\d)"
    return rf"(?<!\w){escaped}(?!\w)"


def build_wd_date_surface_aliases(
    display_text: str,
    d_wd: ParsedDate,
) -> List[Tuple[str, DatePrecision, ParsedDate]]:
    """
    Surface forms shared with ``date_phrase_aliases``, plus coarser MONTH/YEAR
    variants for the same WD value (used by WK span extraction).
    """
    from datetime import datetime

    out: List[Tuple[str, DatePrecision, ParsedDate]] = []
    seen: set[str] = set()

    def add(text: str, precision: DatePrecision, parsed: ParsedDate) -> None:
        token = " ".join(str(text).split())
        key = token.lower()
        if not token or key in seen:
            return
        seen.add(key)
        out.append((token, precision, parsed))

    year = d_wd.year
    month = d_wd.month
    day = d_wd.day

    if month is not None and day is not None:
        for surface in date_phrase_aliases(display_text):
            add(surface, "DAY", d_wd)

    # Month-name formatting must not use ``day``: WD can carry illegal calendar
    # days (e.g. Feb 30). ``%B``/``%b`` only need a valid month.
    if month is not None and 1 <= month <= 12:
        dt = datetime(year, month, 1)
        add(f"{dt.strftime('%B')} {year}", "MONTH", ParsedDate(year, month, None))
        add(f"{dt.strftime('%b')} {year}", "MONTH", ParsedDate(year, month, None))
        add(f"{year}-{month:02d}", "MONTH", ParsedDate(year, month, None))

    add(str(year), "YEAR", ParsedDate(year, None, None))

    return out


def _extract_spans_from_wd_aliases(
    wk_text: str,
    display_text: str,
    d_wd: ParsedDate,
    *,
    seen: set[Tuple[int, ...]],
    add_span,
) -> None:
    wk_norm = _normalize_wk_text(wk_text)
    if not wk_norm:
        return

    for alias_text, precision, parsed in sorted(
        build_wd_date_surface_aliases(display_text, d_wd),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        alias_norm = _normalize_wk_text(alias_text)
        if not alias_norm:
            continue
        if re.search(_alias_boundary_pattern(alias_norm), wk_norm):
            add_span(parsed, precision)


def extract_wk_date_spans(
    wk_text: str,
    *,
    wd_display: Optional[str] = None,
    d_wd: Optional[ParsedDate] = None,
) -> List[WkDateSpan]:
    if not wk_text:
        return []
    text = str(wk_text)
    spans: List[WkDateSpan] = []
    seen: set[Tuple[int, ...]] = set()

    def add_span(parsed: ParsedDate, precision: DatePrecision) -> None:
        key = trunc_tuple(parsed, precision)
        if key in seen:
            return
        seen.add(key)
        spans.append(WkDateSpan(parsed=parsed, precision=precision))

    for m in re.finditer(r"\b(1[89]\d{2}|20\d{2})-(\d{2})-(\d{2})\b", text):
        add_span(ParsedDate(int(m.group(1)), int(m.group(2)), int(m.group(3))), "DAY")

    for m in re.finditer(
        r"\b(\d{1,2})\s+([A-Za-z]+)\s+(1[89]\d{2}|20\d{2})\b",
        text,
        re.IGNORECASE,
    ):
        mo = _month_token_to_int(m.group(2))
        if mo:
            add_span(ParsedDate(int(m.group(3)), mo, int(m.group(1))), "DAY")

    for m in re.finditer(
        r"\b([A-Za-z]+)\s+(\d{1,2}),?\s+(1[89]\d{2}|20\d{2})\b",
        text,
        re.IGNORECASE,
    ):
        mo = _month_token_to_int(m.group(1))
        if mo:
            add_span(ParsedDate(int(m.group(3)), mo, int(m.group(2))), "DAY")

    for m in re.finditer(r"\b(1[89]\d{2}|20\d{2})-(\d{2})\b", text):
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            add_span(ParsedDate(y, mo, None), "MONTH")

    for m in re.finditer(
        r"\b([A-Za-z]+)\s+(1[89]\d{2}|20\d{2})\b",
        text,
        re.IGNORECASE,
    ):
        mo = _month_token_to_int(m.group(1))
        if mo:
            add_span(ParsedDate(int(m.group(2)), mo, None), "MONTH")

    for m in _YEAR_RE.finditer(text):
        add_span(ParsedDate(int(m.group(1)), None, None), "YEAR")

    if d_wd is not None and wd_display is not None:
        _extract_spans_from_wd_aliases(
            wk_text,
            wd_display,
            d_wd,
            seen=seen,
            add_span=add_span,
        )

    return spans


def _match_at_precision(
    d_wd: ParsedDate,
    d_wk: ParsedDate,
    precision: DatePrecision,
) -> bool:
    return trunc_tuple(d_wd, precision) == trunc_tuple(d_wk, precision)


def date_precision_match(
    slot_metadata: Optional[dict],
    display_text: str,
    wk_linearized: str,
) -> Optional[DateAlignmentFields]:
    """
    Precision-aware date gate. Returns None if no match.

    Uses WD metadata when available; falls back to year-only match on display.
    """
    if not wk_linearized:
        return None

    wd_precision = normalize_wd_precision((slot_metadata or {}).get("precision"))
    d_wd = parse_iso_qid((slot_metadata or {}).get("qid", ""))

    if d_wd is None or wd_precision is None:
        if is_date_phrase_object(display_text) and date_year_exact_match(display_text, wk_linearized):
            return DateAlignmentFields(
                date_wd_precision="YEAR",
                date_effective_precision="YEAR",
                date_precision_relaxation=False,
                object_match_type="year_exact_match",
            )
        return None

    wk_spans = extract_wk_date_spans(
        wk_linearized,
        wd_display=display_text,
        d_wd=d_wd,
    )
    if not wk_spans:
        if date_year_exact_match(display_text, wk_linearized):
            effective: DatePrecision = "YEAR"
            relaxed = _PRECISION_RANK[effective] < _PRECISION_RANK[wd_precision]
            return DateAlignmentFields(
                date_wd_precision=wd_precision,
                date_effective_precision=effective,
                date_precision_relaxation=relaxed,
                object_match_type=_object_match_type(wd_precision, effective, relaxed),
            )
        return None

    best_effective: Optional[DatePrecision] = None
    best_relaxed = True

    for span in wk_spans:
        for pi in _PRECISION_ORDER:
            if not _precision_coarser_or_equal(pi, wd_precision):
                continue
            if not _precision_coarser_or_equal(pi, span.precision):
                continue
            if not _match_at_precision(d_wd, span.parsed, pi):
                continue
            relaxed = _PRECISION_RANK[pi] < _PRECISION_RANK[wd_precision]
            if best_effective is None or _PRECISION_RANK[pi] > _PRECISION_RANK[best_effective]:
                best_effective = pi
                best_relaxed = relaxed
            break

    if best_effective is None:
        return None

    return DateAlignmentFields(
        date_wd_precision=wd_precision,
        date_effective_precision=best_effective,
        date_precision_relaxation=best_relaxed,
        object_match_type=_object_match_type(wd_precision, best_effective, best_relaxed),
    )
