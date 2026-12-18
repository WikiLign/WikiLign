"""Matching implementation stages 1–4 (import submodules explicitly)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "PhraseMatchEncoder",
    "PhraseMatchEngine",
    "VariantBuilder",
    "collect_frames",
    "run_bm25_retrieval",
    "search_wikipedia_candidates",
    "subsample_frames",
    "total_candidate_count",
]


def __getattr__(name: str) -> Any:
    if name in ("collect_frames", "subsample_frames"):
        from pipeline.matching.stages.stage_1_collect_frame import collect_frames, subsample_frames

        return collect_frames if name == "collect_frames" else subsample_frames
    if name in ("run_bm25_retrieval", "search_wikipedia_candidates", "total_candidate_count"):
        from pipeline.matching.stages import stage_2_retrieve_candidates as s2

        return getattr(s2, name)
    if name == "PhraseMatchEncoder":
        from pipeline.matching.stages.stage_3_encoder import PhraseMatchEncoder

        return PhraseMatchEncoder
    if name == "PhraseMatchEngine":
        from pipeline.matching.stages.stage_3_phrase_match import PhraseMatchEngine

        return PhraseMatchEngine
    if name == "VariantBuilder":
        from pipeline.matching.stages.stage_4_build_variants import VariantBuilder

        return VariantBuilder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
