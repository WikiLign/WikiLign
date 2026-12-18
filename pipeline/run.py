#!/usr/bin/env python3
"""Public WikiLign CLI: ``python -m pipeline.run <command>``.

This module only routes. Matching + Scoring are implemented in
``pipeline.run_orchestrator``; Thresholding (online deepest) lives under
``pipeline.thresholding``.

``matching``, ``scoring``, and ``match-and-score`` are aliases for the same
orchestrator job (retrieve → phrase gate → dense score → ``top_k_1``).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from typing import List, Optional

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_ORCH_ALIASES = ("match-and-score", "matching", "scoring")
_ORCH_HELP = (
    "Matching + Scoring: write intermediate-data/alignment/.../top_k_1. "
    "Optional --thresholding annotates until deepest k* is certified."
)


def _run_module(module: str, extra: List[str]) -> int:
    """Spawn ``python -m module`` from the WikiLign root with ``WIKILIGN_ROOT`` set."""
    env = os.environ.copy()
    env.setdefault("WIKILIGN_ROOT", _ROOT)
    return subprocess.call([sys.executable, "-m", module, *extra], cwd=_ROOT, env=env)


def _passthrough(rest: List[str]) -> List[str]:
    """Drop a leading ``--`` so docs can write ``thresholding -- --input …``."""
    return rest[1:] if rest[:1] == ["--"] else rest


def _add_orchestrator_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--predicate",
        default=None,
        help="Single relation only (corpus is still indexed in full).",
    )
    parser.add_argument("--subject_category", default="player")
    parser.add_argument("--data_type", default="text", choices=["text", "table", "infobox"])
    parser.add_argument("--config", default=None, help="YAML path (default: configs/config.yml).")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Override pipeline.max_wikidata_frames_per_predicate (0 = no cap).",
    )
    parser.add_argument(
        "--bm25-k",
        type=int,
        default=None,
        help="Override retrieval.wikipedia_search_top_k.",
    )
    parser.add_argument("--smoke", action="store_true", help="Tiny frame cap for CI.")
    parser.add_argument(
        "--thresholding",
        action="store_true",
        help="After Matching+Scoring, annotate until deepest k* is certified.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Deepest T (default: configs/config.yml thresholding.threshold).",
    )


def _orchestrator_argv(args: argparse.Namespace) -> List[str]:
    """Rebuild argv for ``pipeline.run_orchestrator`` from parsed flags."""
    orch: List[str] = [
        "--subject_category",
        args.subject_category,
        "--data_type",
        args.data_type,
    ]
    if args.predicate:
        orch.extend(["--predicate", args.predicate])
    if args.config:
        orch.extend(["--config", args.config])
    if args.max_frames is not None:
        orch.extend(["--max-frames", str(args.max_frames)])
    if args.bm25_k is not None:
        orch.extend(["--bm25-k", str(args.bm25_k)])
    if args.smoke:
        orch.append("--smoke")
    if args.thresholding:
        orch.append("--thresholding")
    if args.threshold is not None:
        orch.extend(["--threshold", str(args.threshold)])
    return orch


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="WikiLign: Matching → Scoring → optional Thresholding",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, help_txt in (
        ("match-and-score", _ORCH_HELP),
        ("matching", _ORCH_HELP + " Alias of match-and-score."),
        ("scoring", _ORCH_HELP + " Alias of match-and-score."),
    ):
        _add_orchestrator_flags(sub.add_parser(name, help=help_txt))

    p_th = sub.add_parser(
        "thresholding",
        help="Standalone LLM-as-judge until deepest k* (no Matching).",
    )
    p_th.add_argument(
        "thresholding_args",
        nargs=argparse.REMAINDER,
        help="Args for annotate_until_deepest (optional leading --).",
    )

    args = parser.parse_args(argv)
    if args.cmd in _ORCH_ALIASES:
        return _run_module("pipeline.run_orchestrator", _orchestrator_argv(args))
    return _run_module(
        "pipeline.thresholding.annotate_until_deepest",
        _passthrough(list(args.thresholding_args)),
    )


if __name__ == "__main__":
    raise SystemExit(main())
