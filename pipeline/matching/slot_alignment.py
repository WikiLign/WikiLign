"""Per-slot phrase-match records for alignment JSONL output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pipeline.matching.date_precision_match import slot_is_time
from pipeline.matching.phrase_match_result import PhraseMatchResult, as_phrase_match_result
from pipeline.matching.quantity_precision_match import slot_is_quantity

PhraseMatchEdgeKey = Tuple[str, str, str, str]
PhraseMatchScore = PhraseMatchResult

ObjectType = str  # Wikidata datatype: "time" | "quantity" | "wikibase-entityid" | "string" | ...


def object_type_from_metadata(
    metadata: Optional[dict],
    frame: Optional[Any] = None,
) -> ObjectType:
    """Derive Wikidata datatype from slot metadata and optional frame."""
    if metadata:
        if slot_is_time(metadata):
            return "time"
        if slot_is_quantity(metadata):
            return "quantity"
        qid = str(metadata.get("qid", "")).strip()
        if qid.startswith("Q"):
            return "wikibase-entityid"
    if frame is not None:
        ot = getattr(frame, "object_type", "") or ""
        if ot:
            return ot
    return "string"


@dataclass(frozen=True)
class SlotAlignmentEntry:
    """Phrase gate result for one WD slot (main or included qualifier)."""

    match_role: str
    predicate: str
    object_text: str
    object_match_type: str
    similarity: float
    object_type: ObjectType
    matched_surface: Optional[str] = None
    surface_source: Optional[str] = None
    date_wd_precision: Optional[str] = None
    date_effective_precision: Optional[str] = None
    date_precision_relaxation: Optional[bool] = None
    unit: Optional[str] = None
    quantity_match_tier: Optional[str] = None
    quantity_surface_variant: Optional[str] = None
    quantity_value_exact: Optional[bool] = None
    quantity_unit_exact: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "match_role": self.match_role,
            "predicate": self.predicate,
            "object_text": self.object_text,
            "object_match_type": self.object_match_type,
            "similarity": self.similarity,
            "object_type": self.object_type,
        }
        if self.object_type == "wikibase-entityid":
            if self.matched_surface is not None:
                out["matched_surface"] = self.matched_surface
            if self.surface_source is not None:
                out["surface_source"] = self.surface_source

        if self.object_type == "time":
            if self.date_wd_precision is not None:
                out["date_wd_precision"] = self.date_wd_precision
            if self.date_effective_precision is not None:
                out["date_effective_precision"] = self.date_effective_precision
            if self.date_precision_relaxation is not None:
                out["date_precision_relaxation"] = self.date_precision_relaxation
        elif self.object_type == "quantity":
            if self.unit is not None:
                out["unit"] = self.unit
            if self.quantity_match_tier is not None:
                out["quantity_match_tier"] = self.quantity_match_tier
            if self.quantity_surface_variant is not None:
                out["quantity_surface_variant"] = self.quantity_surface_variant
            if self.quantity_value_exact is not None:
                out["quantity_value_exact"] = self.quantity_value_exact
            if self.quantity_unit_exact is not None:
                out["quantity_unit_exact"] = self.quantity_unit_exact

        return out


def _lookup_slot_score(
    wd_frame_id: str,
    wk_frame_id: str,
    match_role: str,
    object_text: str,
    object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    edge_key_fn: Callable[..., PhraseMatchEdgeKey],
) -> Optional[PhraseMatchScore]:
    key = edge_key_fn(wd_frame_id, wk_frame_id, match_role, object_text)
    return as_phrase_match_result(object_match_cache.get(key))


def _build_slot_entry(
    *,
    match_role: str,
    predicate: str,
    object_text: str,
    wd_frame_id: str,
    wk_frame_id: str,
    object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    edge_key_fn: Callable[..., PhraseMatchEdgeKey],
    wk_linearized: str,
    slot_metadata: Optional[dict],
    matched_surface: Optional[str] = None,
    wd_frame: Optional[Any] = None,
) -> Optional[SlotAlignmentEntry]:
    del wk_linearized  # serialization only; rich fields come from gate result
    score = _lookup_slot_score(
        wd_frame_id,
        wk_frame_id,
        match_role,
        object_text,
        object_match_cache,
        edge_key_fn,
    )
    if score is None:
        return None

    object_type = object_type_from_metadata(
        slot_metadata,
        wd_frame if match_role == "main" else None,
    )
    date_wd, date_eff, date_relax = (None, None, None)
    unit, qty_tier, qty_variant, qty_value_exact, qty_unit_exact = (
        None,
        None,
        None,
        None,
        None,
    )
    entity_surface = (
        matched_surface if object_type == "wikibase-entityid" else None
    )
    entity_source = None
    if entity_surface and entity_surface.strip().lower() != object_text.strip().lower():
        entity_source = "entity_alias"
    elif entity_surface is not None and object_type == "wikibase-entityid":
        entity_source = "canonical"

    match_type = score.object_match_type
    similarity = score.similarity

    if object_type == "time" and score.date_fields is not None:
        date_wd = score.date_fields.date_wd_precision
        date_eff = score.date_fields.date_effective_precision
        date_relax = score.date_fields.date_precision_relaxation
        match_type = score.date_fields.object_match_type
    elif object_type == "quantity" and score.quantity_fields is not None:
        meta = slot_metadata or {}
        unit = str(meta.get("unit") or "").strip() or None
        qty = score.quantity_fields
        match_type = qty.object_match_type
        qty_tier = qty.quantity_match_tier
        qty_variant = qty.quantity_surface_variant
        qty_value_exact = qty.quantity_value_exact
        qty_unit_exact = qty.quantity_unit_exact

    return SlotAlignmentEntry(
        match_role=match_role,
        predicate=predicate,
        object_text=object_text,
        object_match_type=match_type,
        similarity=float(similarity),
        object_type=object_type,
        matched_surface=entity_surface,
        surface_source=entity_source,
        date_wd_precision=date_wd,
        date_effective_precision=date_eff,
        date_precision_relaxation=date_relax,
        unit=unit,
        quantity_match_tier=qty_tier,
        quantity_surface_variant=qty_variant,
        quantity_value_exact=qty_value_exact,
        quantity_unit_exact=qty_unit_exact,
    )


def resolve_slot_alignments(
    wd_frame,
    wd_frame_id: str,
    wk_frame_id: str,
    qualifier_included: Sequence[str],
    object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    *,
    wk_linearized: str,
    edge_key_fn: Callable[..., PhraseMatchEdgeKey],
    entity_surface_cache: Optional[Dict[Tuple[str, ...], str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Build per-slot alignment map for one variant.

    Keys are predicate names (main predicate or qualifier predicate).
    Includes main object (always) plus each qualifier in ``qualifier_included``.

    Date/quantity rich fields are taken from the in-memory phrase-match result
    (populated by the gate); this function does not re-run precision matchers.

    ``entity_surface_cache`` keys are ``(wd_id, wk_id, match_role)`` (v6+);
    legacy ``(wd_id, wk_id)`` keys are still read for main only.
    """
    out: Dict[str, Dict[str, Any]] = {}

    def _surface_for(match_role: str) -> Optional[str]:
        if entity_surface_cache is None:
            return None
        key3 = (str(wd_frame_id), str(wk_frame_id), str(match_role))
        if key3 in entity_surface_cache:
            return entity_surface_cache[key3]
        if match_role == "main":
            return entity_surface_cache.get((str(wd_frame_id), str(wk_frame_id)))
        return None

    main_predicate = wd_frame.predicate
    main_object = str(wd_frame.object)
    main_meta = (wd_frame.metadata or {}).get(main_predicate)
    main_entry = _build_slot_entry(
        match_role="main",
        predicate=main_predicate,
        object_text=main_object,
        wd_frame_id=wd_frame_id,
        wk_frame_id=wk_frame_id,
        object_match_cache=object_match_cache,
        edge_key_fn=edge_key_fn,
        wk_linearized=wk_linearized,
        slot_metadata=main_meta,
        matched_surface=_surface_for("main"),
        wd_frame=wd_frame,
    )
    if main_entry is not None:
        out[main_predicate] = main_entry.to_dict()

    included_set = set(qualifier_included)
    for q_pred, q_val in wd_frame.qualifiers:
        if q_pred not in included_set:
            continue
        match_role = f"qualifier:{q_pred}"
        q_object = str(q_val)
        q_meta = (wd_frame.metadata or {}).get(q_pred)
        entry = _build_slot_entry(
            match_role=match_role,
            predicate=q_pred,
            object_text=q_object,
            wd_frame_id=wd_frame_id,
            wk_frame_id=wk_frame_id,
            object_match_cache=object_match_cache,
            edge_key_fn=edge_key_fn,
            wk_linearized=wk_linearized,
            slot_metadata=q_meta,
            matched_surface=_surface_for(match_role),
        )
        if entry is not None:
            out[q_pred] = entry.to_dict()

    return out
