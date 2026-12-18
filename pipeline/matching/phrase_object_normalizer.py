"""Canonical aliases and typing for Wikidata object phrase matching."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import List, Literal, Optional, Set, Tuple

PhraseObjectKind = Literal["duration", "length", "date", "text"]
PhraseMatchTextKey = Tuple[str, str, str]

PHRASE_EXACT_PASS_MATCH_TYPES = frozenset({
    "exact_match",
    "alias_exact_match",
    "year_exact_match",
    "date_exact_match",
    "date_precision_relaxed_match",
    "numeric_exact_match",
    "quantity_exact_match",
    "quantity_normalized_match",
})

_YEAR_IN_TEXT_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")

_SECONDS_RE = re.compile(r"^\s*([+-]?[\d.,]+)\s*seconds?\s*$", re.IGNORECASE)
_METRE_RE = re.compile(
    r"^\s*([+-]?[\d.]+)\s*(?:metres?|meters?|m)\s*$",
    re.IGNORECASE,
)
_CENTIMETRE_RE = re.compile(
    r"^\s*([+-]?[\d.]+)\s*(?:cm|centimetres?|centimeters?)\s*$",
    re.IGNORECASE,
)
_HUMAN_DATE_RE = re.compile(
    r"^\s*(?:\d{1,2}\s+[A-Za-z]+\s+\d{4}|[A-Za-z]+\s+\d{1,2},?\s+\d{4}|\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)
_DMY_RE = re.compile(r"^\s*(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})\s*$")
_MDY_RE = re.compile(r"^\s*([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})\s*$", re.IGNORECASE)
#month YEAR 
_MY_RE = re.compile(r"^\s*([A-Za-z]+)\s+(\d{4})\s*$", re.IGNORECASE)


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def phrase_object_kind(object_text: str, match_role: str = "main") -> PhraseObjectKind:
    """Surface form only — not qualifier names (personal best may be seconds or metres)."""
    text = str(object_text).strip()
    if _SECONDS_RE.match(text):
        return "duration"
    if _METRE_RE.match(text) or _CENTIMETRE_RE.match(text):
        return "length"
    if is_date_phrase_object(text):
        return "date"
    return "text"


def phrase_match_text_key(
    object_text: str,
    wk_linearized: str,
    *,
    exact_only: bool,
) -> PhraseMatchTextKey:
    """
    Text-pair cache key with lane separation.

    Exact-only slots (time/quantity metadata or duration/length/date surface)
    must not share semantic or exact_only_miss entries with free-text slots that
    happen to use the same ``object_text`` against the same wiki linearization.
    """
    lane = "exact_only" if exact_only else "semantic"
    return (str(object_text), str(wk_linearized), lane)


def phrase_requires_exact_alias(object_text: str, match_role: str = "main") -> bool:
    """
    Surface-form exact-only heuristic (duration / length / date regex).

    Prefer metadata via ``PhraseMatchEngine.is_exact_only(..., wd_frame=...)``;
    this function is the fallback when slot metadata is missing.
    """
    return phrase_object_kind(object_text, match_role) in ("duration", "length", "date")


def phrase_exact_match_passes(object_match_type: str) -> bool:
    return str(object_match_type) in PHRASE_EXACT_PASS_MATCH_TYPES


def extract_year_from_date_object(object_text: str) -> Optional[int]:
    parsed = _parse_wd_date(object_text)
    if parsed is not None:
        return parsed.year
    m = _YEAR_IN_TEXT_RE.search(str(object_text))
    return int(m.group(1)) if m else None


def date_year_exact_match(object_text: str, wk_linearized: str) -> bool:
    year = extract_year_from_date_object(object_text)
    if year is None or wk_linearized is None:
        return False
    wk_norm = " ".join(str(wk_linearized).lower().split())
    return re.search(rf"\b{year}\b", wk_norm) is not None


def is_date_phrase_object(object_text: str, match_role: str = "main") -> bool:
    del match_role
    text = str(object_text).strip()
    if not text:
        return False
    if "T00:00:00Z" in text or text.startswith("+"):
        return True
    if _HUMAN_DATE_RE.match(text):
        return True
    return _parse_wd_date(text) is not None


def _parse_wd_date(object_text: str) -> Optional[date]:
    text = str(object_text).strip()
    if not text:
        return None
    if text.startswith("+"):
        text = text[1:]
    if "T" in text:
        text = text.split("T", 1)[0]
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    m = _DMY_RE.match(text)
    if m:
        day, month_token, year = int(m.group(1)), m.group(2), int(m.group(3))
        for fmt in ("%d %B %Y", "%d %b %Y"):
            try:
                return datetime.strptime(f"{day} {month_token} {year}", fmt).date()
            except ValueError:
                continue
    m = _MDY_RE.match(text)
    if m:
        month_token, day, year = m.group(1), int(m.group(2)), int(m.group(3))
        for fmt in ("%d %B %Y", "%d %b %Y"):
            try:
                return datetime.strptime(f"{day} {month_token} {year}", fmt).date()
            except ValueError:
                continue
    
    m = _MY_RE.match(text)
    if m:
        month_token, year = m.group(1), int(m.group(2))
        for fmt in ("%B %Y", "%b %Y"):
            try:
                return datetime.strptime(f"{month_token} {year}", fmt).date()
            except ValueError:
                continue
            
    return None


def _parse_seconds_number(number_token: str) -> float:
    return float(str(number_token).replace(",", ""))


def _format_fractional_tail(value: float) -> List[str]:
    forms: List[str] = []
    sec_two = f"{value:.2f}"
    if sec_two.endswith("0"):
        sec_compact = sec_two.rstrip("0").rstrip(".")
        if sec_compact:
            forms.append(sec_compact)
    return forms


def _format_duration_mss(total_seconds: float) -> List[str]:
    if total_seconds < 0:
        return []
    minutes = int(total_seconds // 60)
    seconds = total_seconds - minutes * 60
    forms = [f"{minutes}:{seconds:05.2f}"]
    if abs(seconds - round(seconds)) < 1e-9:
        forms.append(f"{minutes}:{int(round(seconds)):02d}")
    for sec_tail in _format_fractional_tail(seconds):
        forms.append(f"{minutes}:{sec_tail}")
    return forms


def _format_duration_hms(total_seconds: float) -> List[str]:
    """h:mm:ss(.xx) for marathon-length durations (e.g. 7377 s -> 2:02:57)."""
    if total_seconds < 0:
        return []
    hours = int(total_seconds // 3600)
    if hours == 0:
        return []
    rem = total_seconds - hours * 3600
    minutes = int(rem // 60)
    seconds = rem - minutes * 60
    forms = [f"{hours}:{minutes:02d}:{seconds:05.2f}"]
    if abs(seconds - round(seconds)) < 1e-9:
        forms.append(f"{hours}:{minutes:02d}:{int(round(seconds)):02d}")
    for sec_tail in _format_fractional_tail(seconds):
        forms.append(f"{hours}:{minutes:02d}:{sec_tail}")
    return forms


def seconds_quantity_aliases(object_text: str) -> List[str]:
    text = str(object_text).strip()
    m = _SECONDS_RE.match(text)
    if not m:
        return [text]
    number_token = m.group(1)
    total_seconds = _parse_seconds_number(number_token)
    aliases = [text, f"{number_token} second", f"{number_token} seconds", number_token]
    if total_seconds == int(total_seconds):
        int_secs = int(total_seconds)
        aliases.append(str(int_secs))
        if abs(int_secs) >= 1000:
            comma_secs = f"{int_secs:,}"
            aliases.extend(
                [comma_secs, f"{comma_secs} second", f"{comma_secs} seconds"]
            )
    aliases.extend(_format_duration_hms(total_seconds))
    aliases.extend(_format_duration_mss(total_seconds))
    return _dedupe_preserve_order(aliases)


def _metres_to_cm_int(metres: float) -> int:
    return int(round(metres * 100))


def _format_metre_decimal_token(metres: float) -> List[str]:
    forms = [f"{metres:.2f}", f"{metres:.1f}", f"{metres:g}"]
    out: List[str] = []
    for token in forms:
        token = token.rstrip("0").rstrip(".") if "." in token else token
        if token and token not in out:
            out.append(token)
    two = f"{metres:.2f}"
    if two not in out:
        out.insert(0, two)
    return out


def _height_compact_m_aliases(cm: int) -> List[str]:
    """
    Sport/wiki compact height: 180 cm -> ``1m80``, ``1m8``; 230 cm -> ``2m30``, ``2m3``.
    """
    if cm < 0:
        return []
    m_whole, cm_rem = divmod(cm, 100)
    forms = [f"{m_whole}m{cm_rem:02d}"]
    if cm_rem % 10 == 0:
        forms.append(f"{m_whole}m{cm_rem // 10}")
    return forms


def _length_aliases_from_metres(metres: float, number_token: str) -> List[str]:
    del number_token
    aliases: List[str] = []
    for dec in _format_metre_decimal_token(metres):
        aliases.extend(
            [
                f"{dec} metre",
                f"{dec} metres",
                f"{dec} meter",
                f"{dec} meters",
                f"{dec} m",
                f"{dec}m",
            ]
        )
    cm = _metres_to_cm_int(metres)
    aliases.append(f"{cm} cm")
    aliases.append(f"{cm}cm")
    aliases.extend(_height_compact_m_aliases(cm))
    return aliases


def metre_quantity_aliases(object_text: str) -> List[str]:
    text = str(object_text).strip()
    m = _METRE_RE.match(text)
    if not m:
        return [text]
    number_token = m.group(1)
    metres = float(number_token)
    aliases = [
        text,
        f"{number_token} metre",
        f"{number_token} metres",
        f"{number_token} meter",
        f"{number_token} meters",
        f"{number_token} m",
    ]
    aliases.extend(_length_aliases_from_metres(metres, number_token))
    return _dedupe_preserve_order(aliases)


def centimetre_quantity_aliases(object_text: str) -> List[str]:
    text = str(object_text).strip()
    m = _CENTIMETRE_RE.match(text)
    if not m:
        return [text]
    number_token = m.group(1)
    metres = float(number_token) / 100.0
    aliases = [
        text,
        f"{number_token} cm",
        f"{number_token} centimetre",
        f"{number_token} centimetres",
        f"{number_token} centimeter",
        f"{number_token} centimeters",
    ]
    aliases.extend(_length_aliases_from_metres(metres, number_token))
    return _dedupe_preserve_order(aliases)


def date_phrase_aliases(object_text: str) -> List[str]:
    text = str(object_text).strip()
    parsed = _parse_wd_date(text)
    if parsed is None:
        return [text]
    try:
        dt = datetime(parsed.year, parsed.month, parsed.day)
    except ValueError:
        # Non-calendar day/month (should be rare if ``_parse_wd_date`` uses date())
        return [text]
    month_full = dt.strftime("%B")
    month_abbr = dt.strftime("%b")
    d, y = parsed.day, parsed.year
    return _dedupe_preserve_order(
        [
            text,
            f"{d} {month_full} {y}",
            f"{d} {month_abbr} {y}",
            f"{month_full} {d}, {y}",
            f"{month_full} {d} {y}",
            f"{month_abbr} {d}, {y}",
            f"{month_abbr} {d} {y}",
            f"{y}-{parsed.month:02d}-{parsed.day:02d}",
            f"{parsed.day:02d} {month_full} {y}",
        ]
    )


def object_phrase_aliases(object_text: str, match_role: str = "main") -> List[str]:
    del match_role
    kind = phrase_object_kind(object_text)
    if kind == "duration":
        return seconds_quantity_aliases(object_text)
    if kind == "length":
        if _CENTIMETRE_RE.match(str(object_text).strip()):
            return centimetre_quantity_aliases(object_text)
        return metre_quantity_aliases(object_text)
    if kind == "date":
        return date_phrase_aliases(object_text)
    return [str(object_text).strip()]
