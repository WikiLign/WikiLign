#!/usr/bin/env python3
"""Look-ahead bound so deepest labeling does not stop before ``k*`` is certified.

Annotate score-descending. After a contiguous labeled prefix of length ``j``
with ``p`` positives and ``r`` unlabeled remaining rows, no deeper prefix can
meet threshold ``T`` when::

    (p + r) / (j + r) < T

Then ``k* = max { k <= j : A_k >= T }`` is certified for that ``T``. This is
not greedy early-stop (stop at the first dip); it only stops when the bound
proves no later prefix can reach ``T``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

from pipeline.thresholding.prefix_rules import find_deepest_k


def max_possible_precision(p: int, j: int, r: int) -> float:
    """Best achievable precision for any length ``j..j+r`` if all remaining are P."""
    denom = int(j) + int(r)
    if denom <= 0:
        return 0.0
    return float(int(p) + int(r)) / float(denom)


def should_stop_deepest(
    *,
    p: int,
    j: int,
    r: int,
    threshold: float,
) -> bool:
    """True when deepest ``k*`` for ``threshold`` is fully determined."""
    if int(r) <= 0:
        return True
    return max_possible_precision(p, j, r) < float(threshold)


def count_prefix_positives(
    labels: Sequence[str],
    *,
    target_label: str = "P",
) -> Tuple[int, int]:
    """Return ``(p, j)`` for a contiguous labeled prefix (labels are P/N/…)."""
    j = len(labels)
    p = sum(1 for lab in labels if str(lab).strip() == target_label)
    return p, j


def leading_labeled_count(
    sorted_rows: Sequence[Dict[str, Any]],
    *,
    target_labels: Sequence[str] = ("P", "N"),
) -> int:
    """Length of contiguous high-score prefix with usable LLM labels."""
    want = {str(x).strip() for x in target_labels}
    n = 0
    for row in sorted_rows:
        lab = str(row.get("llm_label") or "").strip()
        if lab not in want:
            break
        n += 1
    return n


def prefix_labels(
    sorted_rows: Sequence[Dict[str, Any]],
    j: int,
) -> List[str]:
    return [str(sorted_rows[i].get("llm_label") or "").strip() for i in range(max(0, int(j)))]


def prefix_accuracy_curve_from_labels(
    labels: Sequence[str],
    *,
    target_label: str = "P",
) -> List[Dict[str, Any]]:
    """Build ``[{j, accuracy, n_positive}, ...]`` from a label string sequence."""
    curve: List[Dict[str, Any]] = []
    n_pos = 0
    for i, lab in enumerate(labels, start=1):
        if str(lab).strip() == target_label:
            n_pos += 1
        curve.append({"j": i, "accuracy": n_pos / i, "n_positive": n_pos})
    return curve


def deepest_k_from_labels(
    labels: Sequence[str],
    threshold: float,
    *,
    target_label: str = "P",
) -> int:
    """Deepest ``k*`` on a fully-labeled prefix (labels only, no row objects)."""
    curve = prefix_accuracy_curve_from_labels(labels, target_label=target_label)
    return find_deepest_k(curve, float(threshold))


def certify_deepest_state(
    sorted_rows: Sequence[Dict[str, Any]],
    threshold: float,
    *,
    target_label: str = "P",
) -> Dict[str, Any]:
    """Certified-stop snapshot for one score-sorted relation list."""
    n = len(sorted_rows)
    j = leading_labeled_count(sorted_rows)
    labels = prefix_labels(sorted_rows, j)
    p, _ = count_prefix_positives(labels, target_label=target_label)
    r = n - j
    bound = max_possible_precision(p, j, r)
    certified = should_stop_deepest(p=p, j=j, r=r, threshold=threshold)
    k_star = deepest_k_from_labels(labels, threshold, target_label=target_label) if j else 0
    return {
        "n_total": n,
        "n_annotated": j,
        "n_remaining": r,
        "n_positive": p,
        "threshold": float(threshold),
        "max_possible_precision": bound,
        "bound_certified": bool(certified),
        "incomplete": not bool(certified),
        "k_star": int(k_star),
        "accuracy_at_k_star": (
            (sum(1 for lab in labels[:k_star] if lab == target_label) / k_star)
            if k_star > 0
            else None
        ),
    }
