"""Qwen3-14B WD–WK pair-cache helpers (relative to WIKILIGN_ROOT)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from pipeline.paths import llm_pair_cache_dir, wikilign_root
from pipeline.thresholding.llm_prompt import load_pair_cache

CACHE_FILENAME = "wd_wk_pair_cache_datatype_qwen3-14b.jsonl"
_POISON_REASON_MARKERS = ("dry_run", "annotation_failed")

PathLike = Union[str, Path]
CacheKey = Tuple[str, str, str, str]


def default_shared_cache_root() -> str:
    return llm_pair_cache_dir(wikilign_root())


def pair_cache_path(cache_root: PathLike, category: str, data_type: str) -> Path:
    cat = (category or "").strip() or "player"
    dt = (data_type or "").strip()
    return Path(cache_root) / cat / dt / CACHE_FILENAME


def ensure_cache_file(path: PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        path.touch()
    return path


def ann_is_usable(ann: Optional[Dict[str, Any]]) -> bool:
    if not ann:
        return False
    label = str(ann.get("label") or "").strip()
    if label not in ("P", "N"):
        return False
    reason = str(ann.get("reason") or "").lower()
    if any(m in reason for m in _POISON_REASON_MARKERS):
        return False
    return True


def load_pair_cache_filtered(
    cache_path: PathLike,
    llm_model: str,
) -> Dict[CacheKey, Dict[str, Any]]:
    raw = load_pair_cache(str(cache_path), llm_model)
    return {k: v for k, v in raw.items() if ann_is_usable(v)}


def resolve_pair_cache_path(
    category: str,
    data_type: str,
    *,
    cache_root: Optional[PathLike] = None,
) -> str:
    root = str(cache_root) if cache_root is not None else default_shared_cache_root()
    path = ensure_cache_file(pair_cache_path(root, category, data_type))
    return str(path)
