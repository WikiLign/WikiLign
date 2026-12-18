"""Wikidata entity (object) surface aliases for phrase-match (main + qualifier slots)."""

from __future__ import annotations

from typing import List, Optional, Protocol

# Aliases shorter than this (after stripping) are ignored: single-letter
# surfaces such as "male" -> "m" easily match unrelated words in Wikipedia text,
# infoboxes, and tables, causing false-positive exact matches.
MIN_ALIAS_LENGTH = 2


class AliasLookup(Protocol):
    def get_alias(self, qid: str) -> List[str]:
        ...


def entity_qid_for_predicate(frame, predicate: str) -> Optional[str]:
    meta = (getattr(frame, "metadata", None) or {}).get(predicate, {})
    if not isinstance(meta, dict):
        return None
    qid = str(meta.get("qid", "")).strip()
    return qid if qid.startswith("Q") else None


def main_object_is_entity(frame) -> bool:
    """True when the main object slot is a Wikidata entity reference."""
    if getattr(frame, "object_type", "") == "wikibase-entityid":
        return True
    return entity_qid_for_predicate(frame, frame.predicate) is not None


def slot_is_entity(frame, predicate: str) -> bool:
    """True when ``predicate`` slot on ``frame`` is a Wikidata entity (Q-id)."""
    if predicate == getattr(frame, "predicate", None):
        if getattr(frame, "object_type", "") == "wikibase-entityid":
            return True
    return entity_qid_for_predicate(frame, predicate) is not None


def entity_aliases_for_slot(
    frame,
    predicate: str,
    alias_mapping: Optional[AliasLookup],
    *,
    max_aliases: int = 5,
    canonical_display: Optional[str] = None,
) -> List[str]:
    """
    Entity alias candidates for one slot (main or qualifier).

    Canonical label is excluded. Returns deduplicated aliases in source order,
    capped at ``max_aliases``. Skips non-entity slots (no Q-id).
    """
    if alias_mapping is None or max_aliases <= 0:
        return []
    if not slot_is_entity(frame, predicate):
        return []
    qid = entity_qid_for_predicate(frame, predicate)
    if not qid:
        return []

    if canonical_display is not None:
        canonical = str(canonical_display).strip().lower()
    elif predicate == getattr(frame, "predicate", None):
        canonical = str(frame.object).strip().lower()
    else:
        canonical = ""
        for q_pred, q_val in getattr(frame, "qualifiers", []) or []:
            if q_pred == predicate:
                canonical = str(q_val).strip().lower()
                break

    raw = alias_mapping.get_alias(qid) or []
    out: List[str] = []
    seen: set[str] = set()
    for item in raw:
        token = str(item).strip()
        key = token.lower()
        if not token or key in seen or key == canonical:
            continue
        if len(token) < MIN_ALIAS_LENGTH:
            continue
        seen.add(key)
        out.append(token)
        if len(out) >= max_aliases:
            break
    return out


def entity_aliases_for_main(
    frame,
    alias_mapping: Optional[AliasLookup],
    *,
    max_aliases: int = 5,
) -> List[str]:
    """Entity alias candidates for the main object (canonical label excluded)."""
    return entity_aliases_for_slot(
        frame,
        frame.predicate,
        alias_mapping,
        max_aliases=max_aliases,
        canonical_display=str(frame.object),
    )


def pick_first_alias_exact_match(
    exact_match_fn,
    aliases: List[str],
    wk_linearized: str,
    *,
    threshold: float = 0.0,
) -> Optional[str]:
    """Return the first alias that passes ``exact_match_fn(alias, wk) > threshold``."""
    for alias in aliases:
        if exact_match_fn(alias, wk_linearized) > threshold:
            return alias
    return None


__all__ = [
    "MIN_ALIAS_LENGTH",
    "AliasLookup",
    "main_object_is_entity",
    "slot_is_entity",
    "entity_qid_for_predicate",
    "entity_aliases_for_slot",
    "entity_aliases_for_main",
    "pick_first_alias_exact_match",
]
