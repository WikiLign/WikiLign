#!/usr/bin/env python3
"""Cutoff grouping scopes for deepest early-stop / Stage 4.

**Prerequisite**: always analyze one ``data_type`` at a time
(``wd2wk_{text|table|infobox}.jsonl``). Scopes never mix modalities.

Priority order (coarsest → finer), all within one data_type:

1. ``relation`` (default): group by relation → 1 cutoff per relation per data_type
2. ``modality``: whole file → 1 cutoff per data_type
3. ``subject`` / ``subject_modality``: group by subject_category
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, DefaultDict, Dict, List, Literal, Sequence, Tuple

from pipeline.thresholding.common import relation_name  # noqa: E402

CutoffScope = Literal["relation", "subject_modality", "modality"]
# Preferred CLI order: modality → relation → subject (subject aliases to subject_modality)
CUTOFF_SCOPES: Tuple[str, ...] = ("modality", "relation", "subject_modality")
CUTOFF_SCOPE_CLI_CHOICES: Tuple[str, ...] = (
    "modality",
    "relation",
    "subject_modality",
    "subject",  # preferred short alias for subject_modality
)

# Stage-4 / prefix_rules scope names
Stage4Scope = Literal["global", "per_relation", "per_subject"]


def subject_category(row: Dict[str, Any]) -> str:
    return str(row.get("subject_category") or "").strip() or "player"


def normalize_cutoff_scope(scope: str) -> CutoffScope:
    s = (scope or "").strip().lower().replace("-", "_")
    aliases = {
        "relation": "relation",
        "per_relation": "relation",
        "subject_modality": "subject_modality",
        "subject": "subject_modality",
        "per_subject": "subject_modality",
        "modality": "modality",
        "global": "modality",
        "data_type": "modality",
    }
    if s not in aliases:
        raise ValueError(
            f"unknown cutoff-scope {scope!r}; expected one of "
            f"{CUTOFF_SCOPE_CLI_CHOICES} (canonical: {CUTOFF_SCOPES})"
        )
    return aliases[s]  # type: ignore[return-value]


def cutoff_scope_to_stage4(scope: str) -> Stage4Scope:
    cs = normalize_cutoff_scope(scope)
    if cs == "relation":
        return "per_relation"
    if cs == "subject_modality":
        return "per_subject"
    return "global"


def group_key(row: Dict[str, Any], scope: str, *, data_type: str = "") -> str:
    cs = normalize_cutoff_scope(scope)
    if cs == "relation":
        return relation_name(row)
    if cs == "subject_modality":
        return subject_category(row)
    # modality: one bucket for the whole file
    return (data_type or str(row.get("data_type") or "").strip() or "modality")


def group_rows(
    rows: Sequence[Dict[str, Any]],
    scope: str,
    *,
    data_type: str = "",
) -> Dict[str, List[Dict[str, Any]]]:
    by: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by[group_key(row, scope, data_type=data_type)].append(row)
    return dict(by)
