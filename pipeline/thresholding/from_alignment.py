"""Glue Matching/Scoring ``top_k_1`` JSONL into Thresholding."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from pipeline.paths import thresholding_work_dir, wikilign_root
from pipeline.thresholding.common import write_jsonl


def run_id_from_alignment_outdir(outdir: str) -> str:
    """``intermediate-data/alignment/{dtype}/{cat}/{run_id}/{linearize}`` → ``run_id``."""
    return os.path.basename(os.path.dirname(os.path.abspath(outdir)))


def merge_top_k_jsonl(
    alignment_outdir: str,
    dest_path: str,
    *,
    subject_category: str,
    data_type: str,
) -> int:
    """Concat every ``top_k_1/*.jsonl`` (full lists, no sampling). Return rows written."""
    top_k_dir = os.path.join(alignment_outdir, "top_k_1")
    if not os.path.isdir(top_k_dir):
        raise FileNotFoundError(f"missing top_k_1 directory: {top_k_dir}")
    names = sorted(n for n in os.listdir(top_k_dir) if n.endswith(".jsonl"))
    if not names:
        raise FileNotFoundError(f"no JSONL files under {top_k_dir}")
    cat = str(subject_category or "").strip() or "player"
    dt = str(data_type or "").strip() or "text"
    rows: List[Dict[str, Any]] = []
    for name in names:
        path = os.path.join(top_k_dir, name)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                row.setdefault("subject_category", cat)
                row.setdefault("data_type", dt)
                rows.append(row)
    return write_jsonl(rows, dest_path)


def merged_alignment_jsonl_path(
    *,
    alignment_outdir: str,
    run_id: str,
    data_type: str,
    single_predicate: bool,
) -> str:
    """Thresholding input under ``intermediate-data/alignment/…`` (never ``data/preview``)."""
    del run_id, single_predicate
    return os.path.join(alignment_outdir, f"wd2wk_{data_type}.jsonl")


def run_thresholding_after_alignment(
    *,
    alignment_outdir: str,
    data_type: str,
    subject_category: str,
    config_path: str,
    threshold: float = 0.8,
    cutoff_scope: str = "relation",
    single_predicate: bool = False,
) -> int:
    """Merge ``top_k_1`` and annotate until deepest ``k*`` is certified."""
    from pipeline.thresholding.annotate_until_deepest import main as annotate_main

    run_id = run_id_from_alignment_outdir(alignment_outdir)
    merged_path = merged_alignment_jsonl_path(
        alignment_outdir=alignment_outdir,
        run_id=run_id,
        data_type=data_type,
        single_predicate=single_predicate,
    )
    n = merge_top_k_jsonl(
        alignment_outdir,
        merged_path,
        subject_category=subject_category,
        data_type=data_type,
    )
    print(
        f"Thresholding merge: {n} rows → {merged_path} "
        f"(predicate_only={single_predicate})",
        flush=True,
    )

    work = thresholding_work_dir(
        wikilign_root(), data_type, subject_category, run_id
    )
    annotate_dir = os.path.join(work, "lmdeploy")
    annotate_argv: List[str] = [
        "--input",
        merged_path,
        "--data-type",
        data_type,
        "--category",
        subject_category,
        "--run-dir",
        run_id,
        "--threshold",
        str(threshold),
        "--cutoff-scope",
        cutoff_scope,
        "--config",
        config_path,
        "--output-dir",
        annotate_dir,
    ]

    return int(annotate_main(annotate_argv) or 0)


def thresholding_from_yaml(
    yaml_cfg: Dict[str, Any],
    *,
    cli_threshold: Optional[float] = None,
) -> tuple:
    th = yaml_cfg.get("thresholding") or {}
    llm = yaml_cfg.get("llm_annotation") or {}
    if cli_threshold is not None:
        threshold = float(cli_threshold)
    else:
        threshold = float(th.get("threshold") or 0.8)
    scope = str(th.get("cutoff_scope") or "relation")
    model = str(llm.get("annotation_model") or "Qwen3-14B")
    return threshold, scope, model
