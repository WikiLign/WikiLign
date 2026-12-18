"""Precision-aware quantity exact match using Wikidata frame metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

from pipeline.matching.date_precision_match import (
    _alias_boundary_pattern,
    _normalize_wk_text,
)
from pipeline.matching.phrase_object_normalizer import (
    centimetre_quantity_aliases,
    metre_quantity_aliases,
    object_phrase_aliases,
    phrase_object_kind,
    seconds_quantity_aliases,
)

QuantityMatchTier = Literal["strict", "normalized"]
QuantitySurfaceVariant = Literal[
    "literal",
    "unit_spelling",
    "formatted",
    "clock_format",
    "ordinal",
    "unit_converted",
]

_ORDINAL_WORDS: Dict[int, List[str]] = {
    1: ["first", "1st"],
    2: ["second", "2nd"],
    3: ["third", "3rd"],
    4: ["fourth", "4th"],
    5: ["fifth", "5th"],
    6: ["sixth", "6th"],
    7: ["seventh", "7th"],
    8: ["eighth", "8th"],
    9: ["ninth", "9th"],
    10: ["tenth", "10th"],
}

_NUMBER_TOKEN_RE = re.compile(r"^[+-]?[\d.,]+$")
_WK_QUANTITY_RE = re.compile(
    r"\b([+-]?[\d,]+(?:\.\d+)?)\s*"
    r"(cm|centimetres?|centimeters?|m\b|metres?|meters?|"
    r"s\b|sec(?:ond)?s?|kg|kilograms?|percent|%)?\b",
    re.IGNORECASE,
)
_WK_CLOCK_RE = re.compile(
    r"\b(\d+):(\d{2})(?::(\d{2}(?:\.\d+)?))?\b",
)


@dataclass(frozen=True)
class QuantityAlignmentFields:
    """Recorded on slot_alignments for numeric slots."""

    quantity_unit_qid: str
    quantity_match_tier: QuantityMatchTier
    quantity_surface_variant: QuantitySurfaceVariant
    quantity_value_exact: bool
    quantity_unit_exact: bool
    object_match_type: str


def slot_is_quantity(metadata: Optional[dict]) -> bool:
    if not metadata:
        return False
    if metadata.get("precision"):
        return False
    return bool(metadata.get("unit_qid") or metadata.get("unit"))


def parse_wd_amount(qid: str) -> Optional[float]:
    if not qid:
        return None
    text = str(qid).strip()
    if text.startswith("+"):
        text = text[1:]
    text = text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def _parse_number_token(token: str) -> Optional[float]:
    cleaned = str(token).strip().replace(",", "")
    if not _NUMBER_TOKEN_RE.match(cleaned):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def build_wd_numeric_ordinal_aliases(amount: float) -> List[str]:
    if amount != int(amount):
        return []
    n = int(amount)
    if n < 1 or n > 10:
        return []
    aliases = [str(n)]
    aliases.extend(_ORDINAL_WORDS.get(n, []))
    return aliases


def build_wd_quantity_surface_aliases(
    display_text: str,
    wd_amount: float,
    unit_qid: str,
) -> List[Tuple[str, QuantitySurfaceVariant]]:
    """Return (alias_text, surface_variant) pairs, longest aliases first."""
    out: List[Tuple[str, QuantitySurfaceVariant]] = []
    seen: set[str] = set()

    def add(text: str, variant: QuantitySurfaceVariant) -> None:
        token = " ".join(str(text).split())
        key = token.lower()
        if not token or key in seen:
            return
        seen.add(key)
        out.append((token, variant))

    display = str(display_text).strip()
    add(display, "literal")

    if unit_qid == "1":
        for alias in build_wd_numeric_ordinal_aliases(wd_amount):
            variant: QuantitySurfaceVariant = "ordinal" if alias != str(int(wd_amount)) else "literal"
            add(alias, variant)
        if wd_amount == int(wd_amount):
            int_amt = int(wd_amount)
            add(f"{int_amt:,}", "formatted")
        return sorted(out, key=lambda item: len(item[0]), reverse=True)

    kind = phrase_object_kind(display)
    if unit_qid == "Q11574" or kind == "duration":
        for alias in seconds_quantity_aliases(display):
            variant = "clock_format" if ":" in alias else "literal"
            if "centimetre" in alias.lower() or "metre" in alias.lower():
                variant = "unit_spelling"
            add(alias, variant)
    elif unit_qid == "Q174728" or (
        kind == "length"
        and ("cm" in display.lower() or "centimetre" in display.lower())
    ):
        for alias in centimetre_quantity_aliases(display):
            add(alias, "unit_spelling" if alias != display else "literal")
    elif unit_qid == "Q11573" or kind == "length":
        for alias in metre_quantity_aliases(display):
            add(alias, "unit_spelling" if alias != display else "literal")
    else:
        for alias in object_phrase_aliases(display):
            add(alias, "literal")

    if wd_amount == int(wd_amount):
        int_amt = int(wd_amount)
        add(f"{int_amt:,}", "formatted")

    return sorted(out, key=lambda item: len(item[0]), reverse=True)


def _wk_unit_to_qid(unit_token: Optional[str]) -> Optional[str]:
    if not unit_token:
        return None
    token = unit_token.strip().lower()
    if token in ("cm", "centimetre", "centimetres", "centimeter", "centimeters"):
        return "Q174728"
    if token in ("m", "metre", "metres", "meter", "meters"):
        return "Q11573"
    if token in ("s", "sec", "second", "seconds"):
        return "Q11574"
    if token in ("kg", "kilogram", "kilograms"):
        return "Q11570"
    if token in ("percent", "%"):
        return "Q11229"
    return None


def _normalize_to_wd_unit(
    amount: float,
    wk_unit_qid: Optional[str],
    wd_unit_qid: str,
) -> Optional[float]:
    if wk_unit_qid is None:
        if wd_unit_qid == "1":
            return amount
        return None
    if wk_unit_qid == wd_unit_qid:
        return amount
    if wd_unit_qid == "Q174728" and wk_unit_qid == "Q11573":
        return amount * 100.0
    if wd_unit_qid == "Q11573" and wk_unit_qid == "Q174728":
        return amount / 100.0
    return None


def _amounts_equal(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9


def _object_match_type(unit_qid: str, tier: QuantityMatchTier) -> str:
    if tier == "normalized":
        return "quantity_normalized_match"
    if unit_qid == "1":
        return "numeric_exact_match"
    return "quantity_exact_match"


def _match_alias_in_wk(
    wk_linearized: str,
    aliases: List[Tuple[str, QuantitySurfaceVariant]],
) -> Optional[QuantitySurfaceVariant]:
    wk_norm = _normalize_wk_text(wk_linearized)
    if not wk_norm:
        return None
    for alias_text, variant in aliases:
        alias_norm = _normalize_wk_text(alias_text)
        if alias_norm and re.search(_alias_boundary_pattern(alias_norm), wk_norm):
            return variant
    return None


def _best_span_match(
    wk_linearized: str,
    wd_amount: float,
    wd_unit_qid: str,
) -> Optional[Tuple[QuantityMatchTier, QuantitySurfaceVariant]]:
    best: Optional[Tuple[QuantityMatchTier, QuantitySurfaceVariant]] = None

    for m in _WK_QUANTITY_RE.finditer(wk_linearized):
        amount = _parse_number_token(m.group(1))
        if amount is None:
            continue
        wk_unit_qid = _wk_unit_to_qid(m.group(2))
        normalized = _normalize_to_wd_unit(amount, wk_unit_qid, wd_unit_qid)
        if normalized is None or not _amounts_equal(normalized, wd_amount):
            continue
        if wk_unit_qid == wd_unit_qid or wk_unit_qid is None:
            variant: QuantitySurfaceVariant = "formatted" if "," in m.group(1) else "literal"
            if wk_unit_qid and wk_unit_qid == wd_unit_qid:
                variant = "unit_spelling"
            best = ("strict", variant)
            break
        best = ("normalized", "unit_converted")
        break

    if best is None and wd_unit_qid == "Q11574":
        for m in _WK_CLOCK_RE.finditer(wk_linearized):
            hours = int(m.group(1))
            minutes = int(m.group(2))
            seconds = float(m.group(3) or 0)
            total = hours * 3600 + minutes * 60 + seconds
            if _amounts_equal(total, wd_amount):
                return ("strict", "clock_format")
            if hours == 0:
                total = minutes * 60 + seconds
                if _amounts_equal(total, wd_amount):
                    return ("strict", "clock_format")

    return best


def quantity_precision_match(
    slot_metadata: Optional[dict],
    display_text: str,
    wk_linearized: str,
) -> Optional[QuantityAlignmentFields]:
    """
    Metadata-aware quantity gate. Returns None if no exact numeric match.
    """
    if not wk_linearized:
        return None

    meta = slot_metadata or {}
    wd_amount = parse_wd_amount(meta.get("qid", ""))
    unit_qid = str(meta.get("unit_qid") or meta.get("unit") or "").strip()
    if unit_qid == "1" or unit_qid.lower() == "1":
        unit_qid = "1"

    if wd_amount is None:
        return None

    if not unit_qid and slot_is_quantity(meta):
        unit_qid = "1"

    if not unit_qid:
        return None

    aliases = build_wd_quantity_surface_aliases(display_text, wd_amount, unit_qid)
    alias_variant = _match_alias_in_wk(wk_linearized, aliases)

    tier: Optional[QuantityMatchTier] = None
    variant: Optional[QuantitySurfaceVariant] = None

    if alias_variant is not None:
        tier = "strict"
        variant = alias_variant
    else:
        span_match = _best_span_match(wk_linearized, wd_amount, unit_qid)
        if span_match is not None:
            tier, variant = span_match

    if tier is None or variant is None:
        return None

    unit_exact = tier == "strict"
    return QuantityAlignmentFields(
        quantity_unit_qid=unit_qid,
        quantity_match_tier=tier,
        quantity_surface_variant=variant,
        quantity_value_exact=True,
        quantity_unit_exact=unit_exact,
        object_match_type=_object_match_type(unit_qid, tier),
    )
