#!/usr/bin/env python3
"""Shared I/O and path helpers for the high-confidence deepest pipeline."""

from __future__ import annotations

import csv
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

_DATA_TYPES = ("infobox", "table", "text")
_SUBJECT_CATEGORIES = ("player", "team", "event")

from pipeline.paths import (  # noqa: E402
    DEFAULT_RUN_ID,
    alignment_root,
    thresholding_work_dir,
    wikilign_root as _wikilign_root,
)

_WIKILIGN_ROOT = _wikilign_root()
_DEFAULT_RUN_DIR = DEFAULT_RUN_ID


def normalize_subject_categories(
    categories: Optional[Sequence[str]] = None,
) -> Tuple[str, ...]:
    """Validate and return subject categories (default: all three)."""
    if not categories:
        return tuple(_SUBJECT_CATEGORIES)
    out: List[str] = []
    for c in categories:
        cat = str(c or "").strip().lower()
        if not cat:
            continue
        if cat not in _SUBJECT_CATEGORIES:
            raise ValueError(
                f"unknown subject category {c!r}; expected one of {_SUBJECT_CATEGORIES}"
            )
        if cat not in out:
            out.append(cat)
    if not out:
        return tuple(_SUBJECT_CATEGORIES)
    return tuple(out)


def filter_rows_by_subject_category(
    rows: Sequence[Dict[str, Any]],
    categories: Sequence[str],
    *,
    default_category: str = "player",
) -> List[Dict[str, Any]]:
    """Keep rows whose ``subject_category`` is in ``categories``."""
    allowed = set(normalize_subject_categories(categories))
    kept: List[Dict[str, Any]] = []
    for row in rows:
        cat = str(row.get("subject_category") or "").strip() or default_category
        if cat in allowed:
            kept.append(row)
    return kept


def normalize_data_type(data_type: str) -> str:
    """Validate and return a single data_type."""
    dt = str(data_type or "").strip().lower()
    if dt not in _DATA_TYPES:
        raise ValueError(f"unknown data_type {data_type!r}; expected one of {_DATA_TYPES}")
    return dt


def normalize_subject_category(category: str) -> str:
    """Validate and return a single subject_category."""
    cats = normalize_subject_categories([category])
    if len(cats) != 1:
        raise ValueError(
            f"expected exactly one subject category, got {category!r} → {cats!r}"
        )
    return cats[0]


def default_annotator_for_category(category: str) -> str:
    """Locked policy: team → gpt; player/event → lmdeploy."""
    cat = normalize_subject_category(category)
    if cat == "team":
        return "gpt"
    return "lmdeploy"


def merged_wd2wk_path(
    run_dir: Optional[str] = None,
    modality: str = "text",
    *,
    merged_root: Optional[str] = None,
) -> str:
    """Merged ``wd2wk_{modality}.jsonl`` under ``intermediate-data/alignment/`` (not preview)."""
    rd = (run_dir or _DEFAULT_RUN_ID).strip() or _DEFAULT_RUN_DIR
    dt = normalize_data_type(modality)
    if merged_root:
        return os.path.join(merged_root.strip(), rd, f"wd2wk_{dt}.jsonl")
    # One file per cell is the pipeline default; callers should pass --input
    # or --category. Fallback keeps a stable path under intermediate-data/alignment/.
    return os.path.join(alignment_root(_WIKILIGN_ROOT), dt, "_merged", rd, f"wd2wk_{dt}.jsonl")


def pipeline_output_root(
    run_dir: Optional[str] = None,
    *,
    data_type: str,
    category: str,
) -> str:
    """Annotate work dir: ``intermediate-data/thresholding/{data_type}/{category}/{run_id}/``."""
    rd = (run_dir or _DEFAULT_RUN_DIR).strip() or _DEFAULT_RUN_DIR
    dt = normalize_data_type(data_type)
    cat = normalize_subject_category(category)
    return thresholding_work_dir(_WIKILIGN_ROOT, dt, cat, rd)


def resolve_single_category_for_defaults(
    *,
    category: Optional[str] = None,
    categories: Optional[Sequence[str]] = None,
) -> str:
    """
    Pick exactly one category for default cell paths.

    Prefer ``category``; else require ``categories`` to contain exactly one value.
    """
    if category is not None and str(category).strip():
        return normalize_subject_category(category)
    cats = normalize_subject_categories(categories)
    if len(cats) != 1:
        raise ValueError(
            "default cell paths require a single --category "
            f"(or one --categories value); got {cats!r}. "
            "Pass --output-dir explicitly, or run one category at a time."
        )
    return cats[0]


def load_jsonl(
    path: str,
    *,
    remove_relations: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Load JSONL rows; optionally drop listed ``relation`` values."""
    rows: List[Dict[str, Any]] = []
    if not os.path.isfile(path):
        return rows
    skip: Set[str] = set(remove_relations or ())
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            rel = str(obj.get("relation") or "").strip()
            if rel in skip:
                continue
            rows.append(obj)
    return rows


def write_jsonl(rows: Iterable[Dict[str, Any]], out_path: str) -> int:
    """Write rows as JSONL; return count written."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def write_csv(rows: Sequence[Dict[str, Any]], out_path: str, fieldnames: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(obj: Any, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def relation_name(row: Dict[str, Any]) -> str:
    return str(row.get("relation") or "").strip() or "(empty)"


def merge_thresholds(
    explicit: Sequence[float],
    sweep: Optional[tuple],
) -> List[float]:
    """Union of explicit thresholds and optional (min, max, step) sweep."""
    out: set = set(float(t) for t in explicit)
    if sweep is not None:
        lo, hi, step = sweep
        if step <= 0:
            raise ValueError("threshold sweep step must be > 0")
        t = float(lo)
        while t <= float(hi) + 1e-12:
            out.add(round(t, 6))
            t += float(step)
    return sorted(out)
