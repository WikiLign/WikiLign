"""Scoring: dense cosine, top-1 per Wikidata frame."""

from __future__ import annotations

from typing import Any

__all__ = ["AlignmentScorer"]


def __getattr__(name: str) -> Any:
    if name == "AlignmentScorer":
        from pipeline.scoring.score_alignments import AlignmentScorer

        return AlignmentScorer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
