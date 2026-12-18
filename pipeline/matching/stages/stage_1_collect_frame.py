"""Stage 1: collect and subsample Wikidata frames."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional

from pipeline.models import WikidataFrame, frame_matches_subject_category

# Sensible cap for single-predicate / fast debug runs when config leaves sampling off.
DEFAULT_TEST_MAX_FRAMES = 50


@dataclass(frozen=True)
class SubsampleStats:
    """Result of random frame subsampling for one predicate."""

    total_before: int
    kept: int
    max_frames: int

    @property
    def subsampled(self) -> bool:
        return self.max_frames > 0 and self.total_before > self.kept


def collect_frames(
    wikidata_collection,
    predicate: str,
    subject_category: str,
) -> List[WikidataFrame]:
    """Collect Wikidata frames for a predicate and subject category."""
    return wikidata_collection.get_frames_by_relation(predicate, subject_category)


def subsample_frames(
    frames: List[WikidataFrame],
    max_frames: int,
    *,
    rng: random.Random | None = None,
) -> List[WikidataFrame]:
    """
    Randomly subsample when ``max_frames > 0`` and the list exceeds the cap.

    ``max_frames <= 0`` disables subsampling (all frames are kept).
    """
    if max_frames <= 0 or len(frames) <= max_frames:
        return frames
    if rng is None:
        return random.sample(frames, max_frames)
    return rng.sample(frames, max_frames)


def subsample_frames_with_stats(
    frames: List[WikidataFrame],
    max_frames: int,
    *,
    rng: random.Random | None = None,
) -> tuple[List[WikidataFrame], SubsampleStats]:
    """Subsample frames and return ``(kept_frames, stats)``."""
    total = len(frames)
    kept_frames = subsample_frames(frames, max_frames, rng=rng)
    stats = SubsampleStats(total_before=total, kept=len(kept_frames), max_frames=max_frames)
    return kept_frames, stats


def format_subsample_message(predicate: str, stats: SubsampleStats) -> str:
    """Human-readable subsampling summary for logs."""
    if not stats.subsampled:
        if stats.max_frames <= 0:
            return (
                f"{predicate!r}: using all {stats.total_before} frames "
                "(max_wikidata_frames_per_predicate=0, no subsampling)"
            )
        return (
            f"{predicate!r}: using all {stats.total_before} frames "
            f"(<= max {stats.max_frames})"
        )
    return (
        f"{predicate!r}: randomly sampled {stats.kept}/{stats.total_before} frames "
        f"for alignment (max_wikidata_frames_per_predicate={stats.max_frames})"
    )
