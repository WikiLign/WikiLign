"""In-memory phrase-match result (gate score + optional date/quantity fields)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

from pipeline.matching.date_precision_match import DateAlignmentFields
from pipeline.matching.quantity_precision_match import QuantityAlignmentFields


@dataclass(frozen=True)
class PhraseMatchResult:
    """
    Phrase-gate result for one (object_text, wk) edge.

    Persist only ``semantic_match`` rows to pickle. Exact-family results (incl.
    date/quantity rich fields) stay in memory and are recomputed live.
    """

    object_match_type: str
    similarity: float
    date_fields: Optional[DateAlignmentFields] = None
    quantity_fields: Optional[QuantityAlignmentFields] = None

    def __iter__(self):
        yield self.object_match_type
        yield self.similarity

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> Union[str, float]:
        if index == 0:
            return self.object_match_type
        if index == 1:
            return self.similarity
        raise IndexError(index)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, PhraseMatchResult):
            return (
                self.object_match_type == other.object_match_type
                and self.similarity == other.similarity
            )
        if isinstance(other, tuple) and len(other) >= 2:
            return (
                self.object_match_type == other[0]
                and self.similarity == other[1]
            )
        return NotImplemented


def as_phrase_match_result(
    value: Union[PhraseMatchResult, Tuple[str, float], None],
) -> Optional[PhraseMatchResult]:
    """Normalize legacy ``(type, sim)`` tuples into ``PhraseMatchResult``."""
    if value is None:
        return None
    if isinstance(value, PhraseMatchResult):
        return value
    match_type, similarity = value[0], value[1]
    return PhraseMatchResult(str(match_type), float(similarity))


def phrase_match_from_exact(
    match_type: str,
    *,
    date_fields: Optional[DateAlignmentFields] = None,
    quantity_fields: Optional[QuantityAlignmentFields] = None,
) -> PhraseMatchResult:
    return PhraseMatchResult(
        object_match_type=match_type,
        similarity=1.0,
        date_fields=date_fields,
        quantity_fields=quantity_fields,
    )
