#!/usr/bin/env python3
"""Optional post-hoc T-sweep / CSV reports on labeled JSONL.

Rule used for reports: k* = max { k : A_k >= T } on the score-sorted list.
Default scope: per_relation. Also supports global (= modality) and per_subject.

Example::
    python -m pipeline.thresholding.deepest_report --input intermediate-data/thresholding/text/player/RUN/lmdeploy/text_llm_annotated_qwen3-14b.jsonl \\
        --output-dir data/deepest-copy/text/player/RUN --data-type text
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

from pipeline.paths import deepest_cell  # noqa: E402
from pipeline.thresholding.common import (
    _DATA_TYPES,
    _DEFAULT_RUN_DIR,
    _SUBJECT_CATEGORIES,
    _wikilign_root,
    default_annotator_for_category,
    load_jsonl,
    merge_thresholds,
    pipeline_output_root,
    relation_name,
    resolve_single_category_for_defaults,
    write_csv,
    write_json,
    write_jsonl,
)
from pipeline.thresholding.prefix_rules import label_counts, run_cutoff
from pipeline.thresholding.cutoff_scope import cutoff_scope_to_stage4

_CUTOFF = "deepest"


def resolve_input(root: str, modality: str, input_path: Optional[str]) -> Optional[str]:
    if input_path:
        candidates = [input_path]
        if not os.path.isabs(input_path):
            candidates.append(os.path.join(_wikilign_root(), input_path))
        for path in candidates:
            if os.path.isfile(path):
                return path
        return None
    if not os.path.isdir(root):
        return None
    preferred: List[str] = []
    fallback: List[str] = []
    for name in sorted(os.listdir(root)):
        low = name.lower()
        if not (name.startswith(f"{modality}_") and name.endswith(".jsonl")):
            continue
        if "annotated" not in low:
            continue
        path = os.path.join(root, name)
        if "llm_annotated" in low:
            preferred.append(path)
        else:
            fallback.append(path)
    if preferred:
        return preferred[0]
    if fallback:
        return fallback[0]
    return None


def summarize(
    kept: List[Dict[str, Any]],
    all_rows: List[Dict[str, Any]],
    *,
    modality: str,
    scope: str,
    cutoff: str,
    threshold: float,
    meta: Dict[str, Any],
    target_label: str,
) -> Dict[str, Any]:
    n_total = len(all_rows)
    n_kept = len(kept)
    by_rel_total: Dict[str, int] = {}
    by_rel_kept: Dict[str, int] = {}
    for row in all_rows:
        rel = relation_name(row)
        by_rel_total[rel] = by_rel_total.get(rel, 0) + 1
    for row in kept:
        rel = relation_name(row)
        by_rel_kept[rel] = by_rel_kept.get(rel, 0) + 1

    return {
        "modality": modality,
        "scope": scope,
        "cutoff": cutoff,
        "threshold": threshold,
        "target_label": target_label,
        "n_kept": n_kept,
        "n_total": n_total,
        "fraction_kept": (n_kept / n_total if n_total else 0.0),
        "precision_in_subset": meta.get("precision_in_subset"),
        "cutoff_k": meta.get("cutoff_k", n_kept),
        "n_relations": meta.get("n_relations"),
        "n_relations_with_kept": meta.get("n_relations_with_kept"),
        "n_relations_empty": meta.get("n_relations_empty"),
        "label_counts_kept": label_counts(kept),
        "per_relation_n_kept": dict(sorted(by_rel_kept.items())),
        "per_relation_n_total": dict(sorted(by_rel_total.items())),
        "run_meta": {
            k: v
            for k, v in meta.items()
            if k != "per_relation"
        },
    }


def build_aggregate_rows(
    rows: List[Dict[str, Any]],
    thresholds: Sequence[float],
    *,
    modality: str,
    cutoff: str,
    scope: str,
    target_label: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for t in thresholds:
        kept, meta = run_cutoff(
            rows,
            float(t),
            scope=scope,  # type: ignore[arg-type]
            target_label=target_label,
        )
        out.append(
            {
                "modality": modality,
                "scope": scope,
                "cutoff": cutoff,
                "threshold": float(t),
                "n_kept": len(kept),
                "n_total": len(rows),
                "fraction_kept": (len(kept) / len(rows) if rows else 0.0),
                "precision_in_subset": meta.get("precision_in_subset"),
                "cutoff_k": meta.get("cutoff_k", len(kept)),
                "n_relations_with_kept": meta.get("n_relations_with_kept"),
                "n_relations_empty": meta.get("n_relations_empty"),
                "min_score_kept": meta.get("min_score_kept"),
                "max_score_kept": meta.get("max_score_kept"),
            }
        )
    return out


def build_per_relation_rows(
    rows: List[Dict[str, Any]],
    thresholds: Sequence[float],
    *,
    modality: str,
    cutoff: str,
    scope: str,
    target_label: str,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for t in thresholds:
        kept, meta = run_cutoff(
            rows,
            float(t),
            scope=scope,  # type: ignore[arg-type]
            target_label=target_label,
        )
        if scope == "per_relation":
            per_rel = meta.get("per_relation") or meta.get("per_group") or {}
            for rel, st in sorted(per_rel.items()):
                records.append(
                    {
                        "modality": modality,
                        "scope": scope,
                        "cutoff": cutoff,
                        "relation": rel,
                        "group": rel,
                        "threshold": float(t),
                        "n_kept": st.get("n_kept", 0),
                        "n_total": st.get("n_total", 0),
                        "precision_in_subset": st.get("precision_in_subset"),
                        "cutoff_k": st.get("cutoff_k"),
                        "cutoff_score": st.get("cutoff_score"),
                    }
                )
        elif scope == "per_subject":
            per_subj = meta.get("per_subject") or meta.get("per_group") or {}
            for subj, st in sorted(per_subj.items()):
                records.append(
                    {
                        "modality": modality,
                        "scope": scope,
                        "cutoff": cutoff,
                        "relation": subj,  # column reused as group key in CSV
                        "group": subj,
                        "threshold": float(t),
                        "n_kept": st.get("n_kept", 0),
                        "n_total": st.get("n_total", 0),
                        "precision_in_subset": st.get("precision_in_subset"),
                        "cutoff_k": st.get("cutoff_k"),
                        "cutoff_score": st.get("cutoff_score"),
                    }
                )
        else:
            # global: breakdown of which relations appear in the kept prefix
            by_kept: Dict[str, int] = {}
            by_total: Dict[str, int] = {}
            for row in rows:
                rel = relation_name(row)
                by_total[rel] = by_total.get(rel, 0) + 1
            for row in kept:
                rel = relation_name(row)
                by_kept[rel] = by_kept.get(rel, 0) + 1
            for rel in sorted(by_total.keys()):
                records.append(
                    {
                        "modality": modality,
                        "scope": scope,
                        "cutoff": cutoff,
                        "relation": rel,
                        "group": rel,
                        "threshold": float(t),
                        "n_kept": by_kept.get(rel, 0),
                        "n_total": by_total[rel],
                        "precision_in_subset": meta.get("precision_in_subset"),
                        "cutoff_k": meta.get("cutoff_k"),
                        "cutoff_score": meta.get("cutoff_score"),
                    }
                )
    return records


def analyze_modality(
    rows: List[Dict[str, Any]],
    thresholds: Sequence[float],
    *,
    modality: str,
    cutoff: str,
    scope: str,
    target_label: str,
    highlight: Sequence[float],
    write_subsets_dir: Optional[str],
) -> Dict[str, Any]:
    aggregate = build_aggregate_rows(
        rows, thresholds, modality=modality, cutoff=cutoff, scope=scope, target_label=target_label
    )
    per_relation = build_per_relation_rows(
        rows, thresholds, modality=modality, cutoff=cutoff, scope=scope, target_label=target_label
    )

    highlights: List[Dict[str, Any]] = []
    for t in highlight:
        kept, meta = run_cutoff(
            rows,
            float(t),
            scope=scope,  # type: ignore[arg-type]
            target_label=target_label,
        )
        summary = summarize(
            kept,
            rows,
            modality=modality,
            scope=scope,
            cutoff=cutoff,
            threshold=float(t),
            meta=meta,
            target_label=target_label,
        )
        highlights.append(summary)
        print(
            f"[{modality}] T={t:.2f} cutoff={cutoff} scope={scope} "
            f"n_kept={summary['n_kept']}/{summary['n_total']} "
            f"({100 * summary['fraction_kept']:.1f}%) "
            f"precision={summary['precision_in_subset']}"
        )
        if write_subsets_dir:
            out_path = os.path.join(
                write_subsets_dir,
                f"{modality}_{scope}_{cutoff}_T{t:.2f}.jsonl",
            )
            write_jsonl(kept, out_path)
            print(f"  wrote subset: {out_path}")

    return {
        "modality": modality,
        "n_total": len(rows),
        "aggregate": aggregate,
        "per_relation": per_relation,
        "highlights": highlights,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--run-dir",
        default=_DEFAULT_RUN_DIR,
        help="Alias run_dir used when deriving default --root / --output-dir.",
    )
    p.add_argument(
        "--category",
        choices=list(_SUBJECT_CATEGORIES),
        default=None,
        help="Single subject category for default cell paths.",
    )
    p.add_argument(
        "--categories",
        nargs="+",
        choices=list(_SUBJECT_CATEGORIES),
        default=None,
        help="When using defaults, must be a single category.",
    )
    p.add_argument(
        "--annotator",
        choices=("gpt", "qwen", "lmdeploy"),
        default=None,
        help=(
            "Annotator leaf under the cell for default --root "
            "(default: from category — team→gpt, else lmdeploy)."
        ),
    )
    p.add_argument(
        "--root",
        default=None,
        help="Directory containing GPT/Qwen-annotated JSONL.",
    )
    p.add_argument("--input", default=None, help="Single annotated JSONL.")
    p.add_argument(
        "--data-type",
        choices=list(_DATA_TYPES),
        default="text",
        help="Modality when using --root (default: text).",
    )
    p.add_argument(
        "--data-types",
        nargs="+",
        choices=list(_DATA_TYPES),
        default=None,
        help="Multiple modalities from --root.",
    )
    p.add_argument(
        "--output-dir",
        default=None,
        help="Where to write CSV/JSON reports.",
    )
    p.add_argument(
        "--scope",
        choices=("per_relation", "global", "per_subject"),
        default="per_relation",
        help="Prefix scope: per_relation | per_subject | global(=modality). Default: per_relation.",
    )
    p.add_argument(
        "--cutoff-scope",
        choices=("modality", "relation", "subject_modality", "subject"),
        default="relation",
        help=(
            "Alias for --scope within one data_type: "
            "relation (default) | modality | subject/subject_modality."
        ),
    )
    p.add_argument(
        "--threshold",
        type=float,
        nargs="*",
        default=[],
        help="Explicit T values (combined with --threshold-sweep).",
    )
    p.add_argument(
        "--threshold-sweep",
        type=float,
        nargs=3,
        metavar=("MIN", "MAX", "STEP"),
        default=(0.5, 1.0, 0.05),
        help="Sweep grid (default: 0.5 1.0 0.05).",
    )
    p.add_argument(
        "--highlight",
        type=float,
        nargs="+",
        default=[0.8, 0.9],
        help="T values to print and optionally write subsets (default: 0.8 0.9).",
    )
    p.add_argument("--target-label", default="P")
    p.add_argument(
        "--remove-relations",
        nargs="*",
        default=[],
        help="Drop these relations before analysis.",
    )
    p.add_argument(
        "--write-subsets",
        action="store_true",
        help="Write kept JSONL for each --highlight T.",
    )
    args = p.parse_args(argv)

    if args.cutoff_scope:
        args.scope = cutoff_scope_to_stage4(args.cutoff_scope)

    modalities = list(args.data_types) if args.data_types else [args.data_type]
    # Explicit --input + --output-dir: skip category resolution for default cell paths.
    if args.input and args.output_dir:
        if not args.root:
            args.root = os.path.dirname(os.path.abspath(args.input)) or "."
    elif not args.root or not args.output_dir:
        if len(modalities) != 1:
            p.error(
                "default --root/--output-dir requires a single --data-type "
                "(or pass both explicitly)"
            )
        try:
            cat = resolve_single_category_for_defaults(
                category=args.category,
                categories=args.categories,
            )
        except ValueError as exc:
            p.error(str(exc))
        work = pipeline_output_root(
            args.run_dir, data_type=modalities[0], category=cat
        )
        cell = deepest_cell(_wikilign_root(), modalities[0], cat, args.run_dir)
        ann = args.annotator or default_annotator_for_category(cat)
        if not args.root:
            args.root = os.path.join(work, ann)
        if not args.output_dir:
            args.output_dir = cell

    if args.input and len(modalities) > 1:
        p.error("--input cannot be combined with multiple --data-types")

    thresholds = merge_thresholds(args.threshold or [], tuple(args.threshold_sweep))
    # ensure highlights are in the sweep for reporting consistency
    for h in args.highlight:
        if h not in thresholds:
            thresholds = sorted(set(thresholds) | {float(h)})

    os.makedirs(args.output_dir, exist_ok=True)
    subsets_dir = os.path.join(args.output_dir, "subsets") if args.write_subsets else None
    if subsets_dir:
        os.makedirs(subsets_dir, exist_ok=True)

    all_results: List[Dict[str, Any]] = []
    all_aggregate: List[Dict[str, Any]] = []
    all_per_rel: List[Dict[str, Any]] = []

    for modality in modalities:
        in_path = resolve_input(args.root, modality, args.input)
        if not in_path:
            print(f"[skip] no input for modality={modality} under {args.root}", file=sys.stderr)
            continue
        rows = load_jsonl(in_path, remove_relations=list(args.remove_relations or []))
        if not rows:
            print(f"[skip] empty: {in_path}", file=sys.stderr)
            continue
        print(f"=== {modality}: {len(rows)} rows from {in_path} ===")
        result = analyze_modality(
            rows,
            thresholds,
            modality=modality,
            cutoff=_CUTOFF,
            scope=args.scope,
            target_label=args.target_label,
            highlight=list(args.highlight),
            write_subsets_dir=subsets_dir,
        )
        all_results.append(result)
        all_aggregate.extend(result["aggregate"])
        all_per_rel.extend(result["per_relation"])

        write_csv(
            result["aggregate"],
            os.path.join(args.output_dir, f"{modality}_threshold_sweep_aggregate.csv"),
            fieldnames=[
                "modality",
                "scope",
                "cutoff",
                "threshold",
                "n_kept",
                "n_total",
                "fraction_kept",
                "precision_in_subset",
                "cutoff_k",
                "n_relations_with_kept",
                "n_relations_empty",
                "min_score_kept",
                "max_score_kept",
            ],
        )
        write_csv(
            result["per_relation"],
            os.path.join(args.output_dir, f"{modality}_per_relation_thresholds.csv"),
            fieldnames=[
                "modality",
                "scope",
                "cutoff",
                "relation",
                "threshold",
                "n_kept",
                "n_total",
                "precision_in_subset",
                "cutoff_k",
                "cutoff_score",
            ],
        )
        write_json(
            result,
            os.path.join(args.output_dir, f"{modality}_deepest_report.json"),
        )

    # Cross-modality summary only when multiple modalities share one output_dir.
    cross: List[Dict[str, Any]] = []
    if len(all_results) > 1:
        for result in all_results:
            for h in result.get("highlights") or []:
                cross.append(
                    {
                        "modality": h["modality"],
                        "threshold": h["threshold"],
                        "scope": h["scope"],
                        "cutoff": h["cutoff"],
                        "n_kept": h["n_kept"],
                        "n_total": h["n_total"],
                        "fraction_kept": h["fraction_kept"],
                        "precision_in_subset": h["precision_in_subset"],
                        "n_relations_with_kept": h.get("n_relations_with_kept"),
                    }
                )
        if cross:
            write_csv(
                cross,
                os.path.join(args.output_dir, "cross_modality_n_kept.csv"),
                fieldnames=[
                    "modality",
                    "threshold",
                    "scope",
                    "cutoff",
                    "n_kept",
                    "n_total",
                    "fraction_kept",
                    "precision_in_subset",
                    "n_relations_with_kept",
                ],
            )

    write_json(
        {
            "cutoff": _CUTOFF,
            "scope": args.scope,
            "thresholds": thresholds,
            "highlight": list(args.highlight),
            "modalities": all_results,
            "aggregate_all": all_aggregate,
        },
        os.path.join(args.output_dir, "output.json"),
    )
    print(f"Wrote reports under: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
