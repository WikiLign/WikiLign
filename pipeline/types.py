"""Phrase-match cache keys, schema version, and small cache helpers."""

from __future__ import annotations

import os
from typing import Any, Optional, Tuple

from pipeline.matching.phrase_match_result import PhraseMatchResult

# (wd_frame_id, wk_frame_id, match_role, object_text)
PhraseMatchEdgeKey = Tuple[str, str, str, str]

# (object_text, wk_linearized, lane) — lane is "exact_only" | "semantic"
PhraseMatchTextKey = Tuple[str, str, str]

# In-memory gate result (exact may carry date/quantity rich fields)
PhraseMatchScore = PhraseMatchResult

# v7: qualifier edges computed only after main gate passes for the same (WD, WK).
PHRASE_MATCH_CACHE_VERSION = 7

# Stage 3 always uses HF for phrase + windows (reference HF window encoder). Stored in cache
# metadata so legacy ``st`` window caches are rejected.
PHRASE_MATCH_WINDOW_ENCODER = "hf"

# Only this match type is written to the persistent phrase-match pickle.
PERSISTED_PHRASE_MATCH_TYPES = frozenset({"semantic_match"})


def phrase_match_cache_model_tag(model_name: str) -> str:
    """Short id stored in phrase-match cache metadata (basename of a local path)."""
    s = str(model_name).strip().rstrip("/\\")
    if not s:
        return s
    base = os.path.basename(s)
    return base if base else s


def normalize_phrase_match_cache_payload_version(payload: Any) -> Optional[int]:
    """Schema version for a per-predicate phrase-match pickle.

    Returns ``None`` if the payload is not a single-relation cache (e.g. merged bundle).
    """
    if not isinstance(payload, dict):
        return None
    if payload.get("merge_format"):
        return None
    raw = payload.get("version")
    if raw is None:
        if isinstance(payload.get("entries"), list) and payload.get("predicate") is not None:
            return 1
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None
