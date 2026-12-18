#!/usr/bin/env python3
"""
Prefix ``k*`` on a *labeled* score-sorted list (batch math).

Implements the deepest rule ``k* = max { k : A_k >= T }``. Used by online
certification (``avoid_early_stop`` on the labeled prefix) and by optional
post-hoc ``deepest_report``. This module is not the online annotate-until-certified
driver.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, DefaultDict, Dict, List, Literal, Tuple

from pipeline.thresholding.common import relation_name

_WD_FRAME_ID_KEYS = ("wikidata_frame_id", "wd_frame_id")


def _retrieval_score(row: Dict[str, Any]) -> float:
    for key in ("score", "alignment_score"):
        v = row.get(key)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return 0.0


def _llm_label(row: Dict[str, Any]) -> str:
    lab = row.get("llm_label")
    if lab is None:
        lab = row.get("annotation", "ERROR")
    if isinstance(lab, dict):
        lab = lab.get("label", "ERROR")
    s = str(lab).strip()
    return s if s in ("P", "N") else "ERROR"


def _wd_frame_id(row: Dict[str, Any]) -> Any:
    for k in _WD_FRAME_ID_KEYS:
        if k in row and row[k] is not None:
            return row[k]
    return None


def sort_rows_by_score(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    indexed = list(enumerate(rows))
    indexed.sort(
        key=lambda pair: (-_retrieval_score(pair[1]), _wd_frame_id(pair[1]), pair[0])
    )
    return [r for _, r in indexed]


def is_positive(row: Dict[str, Any], target_label: str) -> bool:
    return _llm_label(row) == target_label


def prefix_precision_curve(
    sorted_rows: List[Dict[str, Any]],
    *,
    target_label: str = "P",
) -> List[Dict[str, Any]]:
    """Return [{j, accuracy, score, n_positive}, ...] for j=1..n."""
    curve: List[Dict[str, Any]] = []
    n_pos = 0
    for j, row in enumerate(sorted_rows, start=1):
        if is_positive(row, target_label):
            n_pos += 1
        curve.append(
            {
                "j": j,
                "accuracy": n_pos / j,
                "score": _retrieval_score(row),
                "row_position": j,
                "n_positive": n_pos,
            }
        )
    return curve


def find_deepest_k(curve: List[Dict[str, Any]], threshold: float) -> int:
    """
    Largest prefix length k such that A_k >= threshold.

    Returns 0 when no prefix meets the threshold (including empty curve).
    """
    best_k = 0
    for point in curve:
        if float(point["accuracy"]) >= threshold:
            best_k = int(point["j"])
    return best_k


def subset_deepest(
    sorted_rows: List[Dict[str, Any]],
    k: int,
) -> List[Dict[str, Any]]:
    """Keep rows 1..k (empty when k <= 0)."""
    if k <= 0:
        return []
    return list(sorted_rows[:k])


def _precision(kept: List[Dict[str, Any]], target_label: str) -> float:
    if not kept:
        return 0.0
    return sum(1 for r in kept if is_positive(r, target_label)) / len(kept)


def run_deepest_global(
    rows: List[Dict[str, Any]],
    threshold: float,
    *,
    target_label: str = "P",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Score-sort globally; keep deepest prefix with A_k >= T."""
    sorted_rows = sort_rows_by_score(rows)
    curve = prefix_precision_curve(sorted_rows, target_label=target_label)
    k = find_deepest_k(curve, threshold)
    kept = subset_deepest(sorted_rows, k)
    prec = _precision(kept, target_label)
    meta: Dict[str, Any] = {
        "cutoff": "deepest",
        "scope": "global",
        "cutoff_k": k,
        "stop_j": k,
        "keep_all": bool(curve) and k == len(curve),
        "subset_size": len(kept),
        "n_total": len(sorted_rows),
        "threshold": threshold,
        "cutoff_score": _retrieval_score(kept[-1]) if kept else None,
        "precision_in_subset": prec,
        "accuracy_at_last_kept": (
            curve[k - 1]["accuracy"] if k >= 1 and k <= len(curve) else None
        ),
    }
    if kept:
        scores = [_retrieval_score(r) for r in kept]
        meta["min_score_kept"] = min(scores)
        meta["max_score_kept"] = max(scores)
    else:
        meta["min_score_kept"] = None
        meta["max_score_kept"] = None
    return kept, meta


def run_deepest_per_group(
    rows: List[Dict[str, Any]],
    threshold: float,
    *,
    key_fn,
    scope_name: str,
    groups_key: str,
    target_label: str = "P",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deepest cutoff independently per group key, then union."""
    by_g: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_g[str(key_fn(row))].append(row)

    kept_all: List[Dict[str, Any]] = []
    per_group: Dict[str, Dict[str, Any]] = {}

    for gname in sorted(by_g.keys()):
        kept, meta = run_deepest_global(by_g[gname], threshold, target_label=target_label)
        kept_all.extend(kept)
        per_group[gname] = {
            "n_total": meta["n_total"],
            "n_kept": meta["subset_size"],
            "cutoff_k": meta["cutoff_k"],
            "threshold": threshold,
            "cutoff_score": meta["cutoff_score"],
            "min_score_kept": meta["min_score_kept"],
            "max_score_kept": meta["max_score_kept"],
            "precision_in_subset": meta["precision_in_subset"],
            "accuracy_at_last_kept": meta["accuracy_at_last_kept"],
        }

    scores_kept = [_retrieval_score(r) for r in kept_all] if kept_all else []
    meta_out = {
        "cutoff": "deepest",
        "scope": scope_name,
        "n_groups": len(by_g),
        "n_groups_with_kept": sum(1 for st in per_group.values() if st["n_kept"] > 0),
        "n_groups_empty": sum(1 for st in per_group.values() if st["n_kept"] == 0),
        "subset_size": len(kept_all),
        "n_total": len(rows),
        groups_key: per_group,
        "per_group": per_group,
        "min_score_kept": min(scores_kept) if scores_kept else None,
        "max_score_kept": max(scores_kept) if scores_kept else None,
        "precision_in_subset": _precision(kept_all, target_label),
    }
    if groups_key == "per_relation":
        meta_out["n_relations"] = len(by_g)
        meta_out["n_relations_with_kept"] = meta_out["n_groups_with_kept"]
        meta_out["n_relations_empty"] = meta_out["n_groups_empty"]
    return kept_all, meta_out


def run_deepest_per_relation(
    rows: List[Dict[str, Any]],
    threshold: float,
    *,
    target_label: str = "P",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Apply deepest cutoff independently per ``relation``, then union."""
    return run_deepest_per_group(
        rows,
        threshold,
        key_fn=relation_name,
        scope_name="per_relation",
        groups_key="per_relation",
        target_label=target_label,
    )


def run_deepest_per_subject(
    rows: List[Dict[str, Any]],
    threshold: float,
    *,
    target_label: str = "P",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deepest cutoff independently per ``subject_category``, then union."""
    from pipeline.thresholding.cutoff_scope import subject_category

    return run_deepest_per_group(
        rows,
        threshold,
        key_fn=subject_category,
        scope_name="per_subject",
        groups_key="per_subject",
        target_label=target_label,
    )


def run_cutoff(
    rows: List[Dict[str, Any]],
    threshold: float,
    *,
    scope: Literal["global", "per_relation", "per_subject"] = "per_relation",
    target_label: str = "P",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if scope == "global":
        return run_deepest_global(rows, threshold, target_label=target_label)
    if scope == "per_relation":
        return run_deepest_per_relation(rows, threshold, target_label=target_label)
    if scope == "per_subject":
        return run_deepest_per_subject(rows, threshold, target_label=target_label)
    raise ValueError(f"unknown scope: {scope}")


def label_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {"P": 0, "N": 0, "ERROR": 0}
    for row in rows:
        lab = _llm_label(row)
        counts[lab] = counts.get(lab, 0) + 1
    return counts
