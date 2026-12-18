"""Repo-relative paths for WikiLign (no cluster absolute paths)."""

from __future__ import annotations

import os
from typing import Optional

_SUBJECT_CATEGORIES = ("player", "team", "event")
_DATA_TYPES = ("text", "table", "infobox")


def alignment_run_id(
    model_name: str,
    wikipedia_search_top_k: int,
    random_seed: int,
    *,
    entity_alias_main_enabled: bool = False,
) -> str:
    """Folder segment so encoder / BM25 k / seed / alias do not share an outdir.

    Example: ``bge-small-en-v1.5-bm25-100-seed-42-alias-on``.
    ``model_name`` may be a path; only the basename is used.
    """
    s = str(model_name).strip().rstrip("/\\")
    tag = os.path.basename(s) if s else s
    tag = tag or str(model_name).strip().lower()
    alias_tag = "alias-on" if entity_alias_main_enabled else "alias-off"
    return (
        f"{tag}-bm25-{int(wikipedia_search_top_k)}"
        f"-seed-{int(random_seed)}-{alias_tag}"
    )


# Shipped YAML defaults: encoder bge-small-en-v1.5, BM25 100, seed 42, alias on.
DEFAULT_RUN_ID = alignment_run_id(
    "bge-small-en-v1.5",
    100,
    42,
    entity_alias_main_enabled=True,
)


def wikilign_root(*, start: Optional[str] = None) -> str:
    """WikiLign package root or ``WIKILIGN_ROOT``."""
    env = (os.environ.get("WIKILIGN_ROOT") or "").strip()
    if env:
        return os.path.abspath(env)
    here = os.path.abspath(start or os.path.dirname(__file__))
    return os.path.abspath(os.path.join(here, ".."))


def relation_predicates_path(root: str, subject_category: str) -> str:
    """``input/relation/{player,team,event}_predicates.json``."""
    cat = (subject_category or "").strip().lower()
    if cat not in _SUBJECT_CATEGORIES:
        raise ValueError(
            f"unknown subject category {subject_category!r}; "
            f"expected one of {_SUBJECT_CATEGORIES}"
        )
    return os.path.join(root, "input", "relation", f"{cat}_predicates.json")


def frame_wikidata_path(root: str) -> str:
    return os.path.join(root, "input", "frame", "wikidata", "wikidata_corpus.jsonl")


def frame_wikipedia_path(root: str, data_type: str) -> str:
    return os.path.join(
        root, "input", "frame", "wikipedia", f"wikipedia_{data_type}_corpus.jsonl"
    )


def entity_alias_path(root: str) -> str:
    """``input/alias/entity-alias-20250901.pkl``."""
    return os.path.join(root, "input", "alias", "entity-alias-20250901.pkl")


def encoder_path(root: str, model_name: str = "bge-small-en-v1.5") -> str:
    """Local SentenceTransformer / HF snapshot under ``models/``."""
    name = (model_name or "bge-small-en-v1.5").strip() or "bge-small-en-v1.5"
    return os.path.join(root, "models", name)


def alignment_root(root: str) -> str:
    """Matching / Scoring intermediates (not the published ``data/`` resource)."""
    return os.path.join(root, "intermediate-data", "alignment")


def phrase_match_cache_dir(root: str, category: str, data_type: str) -> str:
    return os.path.join(
        alignment_root(root), "phrase_match_cache", category, data_type
    )


def alignment_cell_dir(
    root: str,
    data_type: str,
    category: str,
    run_id: str = DEFAULT_RUN_ID,
    *,
    linearize: str = "po",
) -> str:
    """Matching cell: ``intermediate-data/alignment/{data_type}/{category}/{run_id}/{linearize}/``."""
    return os.path.join(
        alignment_root(root), data_type, category, run_id, linearize
    )


def thresholding_input_jsonl(
    root: str,
    data_type: str,
    category: str,
    run_id: str = DEFAULT_RUN_ID,
    *,
    linearize: str = "po",
) -> str:
    """Merged top_k_1 for one cell (Thresholding input; not preview)."""
    return os.path.join(
        alignment_cell_dir(root, data_type, category, run_id, linearize=linearize),
        f"wd2wk_{data_type}.jsonl",
    )


def thresholding_work_dir(
    root: str,
    data_type: str,
    category: str,
    run_id: str = DEFAULT_RUN_ID,
) -> str:
    """Annotate intermediates: ``intermediate-data/thresholding/{data_type}/{category}/{run_id}/``."""
    return os.path.join(
        root, "intermediate-data", "thresholding", data_type, category, run_id
    )


def preview_root(root: str) -> str:
    """Display-only merged cutoff JSONL (not a pipeline stage)."""
    return os.path.join(root, "data", "preview")


def preview_run_dir(root: str, run_id: str = DEFAULT_RUN_ID) -> str:
    return os.path.join(preview_root(root), run_id)


def preview_jsonl_path(
    root: str, modality: str, run_id: str = DEFAULT_RUN_ID
) -> str:
    return os.path.join(preview_run_dir(root, run_id), f"wd2wk_{modality}.jsonl")


def deepest_root(root: str) -> str:
    """Published cutoff reports + subsets (T=0.8 and T=0.9)."""
    return os.path.join(root, "data", "deepest-copy")


def deepest_cell(
    root: str,
    data_type: str,
    category: str,
    run_id: str = DEFAULT_RUN_ID,
) -> str:
    """Per-category (pre-merge) deepest results."""
    return os.path.join(deepest_root(root), data_type, category, run_id)


def deepest_merged_dir(root: str, threshold_tag: str = "T0.80") -> str:
    """Post-merge subsets: ``data/deepest-copy/merged/{T0.80|T0.90}/``."""
    tag = str(threshold_tag).strip() or "T0.80"
    if not tag.startswith("T"):
        tag = f"T{float(tag):.2f}"
    return os.path.join(deepest_root(root), "merged", tag)


def llm_annotation_root(root: str) -> str:
    return os.path.join(root, "intermediate-data", "llm_annotation")


def llm_pair_cache_dir(root: str) -> str:
    return os.path.join(llm_annotation_root(root), "cache")


def lmdeploy_log_dir(root: str) -> str:
    return os.path.join(root, "lmdeploy", "logs")
