#!/usr/bin/env python3
"""
Run the modular ``AlignerOrchestrator``.

Single-predicate debug (recommended)::

    cd WikiLign/
    PYTHONUNBUFFERED=1 python -m pipeline.run_orchestrator \\
        --predicate "record held" \\
        --subject_category player \\
        --config configs/config.yml
"""

from __future__ import annotations

import argparse
import os
import time
import warnings

import yaml

warnings.filterwarnings("ignore", message="resource_tracker:")

from pipeline.orchestrator import (  # noqa: E402
    orchestrator_from_aligner,
    safe_predicate_filename,
    save_alignment_log,
    save_jsonl,
)
from pipeline.config import PipelineConfig  # noqa: E402
from pipeline.data.alias_loader import (  # noqa: E402
    entity_alias_main_enabled,
    load_alias_mapping,
)
from pipeline.data.collections import (  # noqa: E402
    RelationDatabase,
    WikidataFrameCollection,
    WikipediaFrameCollection,
)
from pipeline.paths import (  # noqa: E402
    alignment_root,
    encoder_path,
    entity_alias_path,
    frame_wikidata_path,
    frame_wikipedia_path,
    phrase_match_cache_dir,
    relation_predicates_path,
    wikilign_root,
)
from pipeline.resources import RelationBasedAligner, resolve_wd2wk_outdir  # noqa: E402
from pipeline.matching.stages.stage_1_collect_frame import DEFAULT_TEST_MAX_FRAMES  # noqa: E402


def _default_config_path() -> str:
    return os.path.join(wikilign_root(), "configs", "config.yml")


def _build_aligner(
    yaml_cfg: dict,
    args: argparse.Namespace,
) -> tuple:
    paths_cfg = yaml_cfg.get("paths") or {}
    run_cfg = yaml_cfg.get("run") or {}
    retrieval_cfg = yaml_cfg.get("retrieval") or {}
    pipeline_cfg = yaml_cfg.get("pipeline") or {}

    project_dir = paths_cfg.get("project_directory") or os.environ.get("WIKILIGN_ROOT", ".")
    if not os.path.isabs(project_dir):
        project_dir = os.path.abspath(os.path.join(wikilign_root(), project_dir))
    subject_category = args.subject_category
    data_type = args.data_type
    model_name = run_cfg.get("model_name", "bge-small-en-v1.5")
    linearize_type = run_cfg.get("linearize_type", "po")
    random_seed = int(pipeline_cfg.get("random_seed", 42))
    wikipedia_search_top_k = int(
        args.bm25_k if args.bm25_k is not None else retrieval_cfg.get("wikipedia_search_top_k", 100)
    )
    default_cap = PipelineConfig().max_wikidata_frames_per_predicate
    max_frames = int(
        args.max_frames
        if args.max_frames is not None
        else pipeline_cfg.get("max_wikidata_frames_per_predicate", default_cap)
    )
    if getattr(args, "smoke", False):
        max_frames = DEFAULT_TEST_MAX_FRAMES
        print(f"--smoke: max_wikidata_frames_per_predicate={max_frames}", flush=True)

    model_path = encoder_path(project_dir, model_name)
    relation_file = relation_predicates_path(project_dir, subject_category)
    wikidata_file = frame_wikidata_path(project_dir)
    wikipedia_file = frame_wikipedia_path(project_dir, data_type)
    alias_mapping_file = entity_alias_path(project_dir)
    align_root = alignment_root(project_dir)
    outdir = resolve_wd2wk_outdir(
        align_root,
        data_type,
        subject_category,
        model_path,
        linearize_type,
        wikipedia_search_top_k,
        random_seed,
        entity_alias_main_enabled=entity_alias_main_enabled(yaml_cfg),
    )
    cache_folder = phrase_match_cache_dir(project_dir, subject_category, data_type)

    alias_mapping = load_alias_mapping(yaml_cfg, alias_mapping_file)

    relation_db = RelationDatabase(relation_file)

    print("\n" + "=" * 80, flush=True)
    print("Loading corpora (full index)", flush=True)
    print(f"  predicate filter (run only)={args.predicate!r}", flush=True)
    print(f"  max_wikidata_frames_per_predicate={max_frames}", flush=True)
    print(f"  phrase_match_cache={cache_folder}", flush=True)
    print("=" * 80 + "\n", flush=True)

    t0 = time.time()
    wikidata_corpus = WikidataFrameCollection(wikidata_file, alias_mapping=alias_mapping)
    wikipedia_corpus = WikipediaFrameCollection(wikipedia_file, data_type)
    print(f"Corpus load finished in {time.time() - t0:.1f}s\n", flush=True)

    aligner = RelationBasedAligner(
        relation_db=relation_db,
        wikidata_frame_collection=wikidata_corpus,
        wikipedia_frame_collection=wikipedia_corpus,
        model_name=model_path,
        linearize_type=linearize_type,
        outdir=outdir,
        data_type=data_type,
        subject_category=subject_category,
        cache_folder=cache_folder,
        wd2wk_config=yaml_cfg,
    )
    aligner.max_wikidata_frames_per_predicate = max_frames
    aligner.wikipedia_search_top_k = wikipedia_search_top_k
    return aligner, outdir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run modular AlignerOrchestrator")
    parser.add_argument("--subject_category", default="player")
    parser.add_argument("--data_type", default="text", choices=["text", "table", "infobox"])
    parser.add_argument("--predicate", default=None, help="Run single predicate only (does not filter corpus indexing)")
    parser.add_argument(
        "--config",
        default=None,
        help=f"YAML config path (default: {_default_config_path()})",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help=(
            "Override pipeline.max_wikidata_frames_per_predicate; "
            "when exceeded, frames are randomly sampled (0 = align all)"
        ),
    )
    parser.add_argument(
        "--bm25-k",
        type=int,
        default=None,
        help="Override retrieval.wikipedia_search_top_k (pool threshold, per-query k, and final k)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=f"Cap frames at {DEFAULT_TEST_MAX_FRAMES} (smoke / CI).",
    )
    parser.add_argument(
        "--thresholding",
        action="store_true",
        help="After Matching+Scoring, annotate until deepest k* is certified.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Deepest T (default: configs/config.yml thresholding.threshold, else 0.8).",
    )
    args = parser.parse_args()

    config_path = os.path.abspath(args.config or _default_config_path())
    with open(config_path, encoding="utf-8") as f:
        yaml_cfg = yaml.safe_load(f) or {}

    print(f"Config: {config_path}", flush=True)
    aligner, outdir = _build_aligner(yaml_cfg, args)
    os.makedirs(outdir, exist_ok=True)
    print(f"Output directory: {outdir}", flush=True)

    orch = orchestrator_from_aligner(aligner)
    if args.predicate:
        orch.config.main_predicate = args.predicate
    if args.max_frames is not None and not getattr(args, "smoke", False):
        orch.config.max_wikidata_frames_per_predicate = args.max_frames
    if args.bm25_k is not None:
        orch.config.wikipedia_search_top_k = args.bm25_k

    start = time.time()
    if orch.config.main_predicate:
        topk, all_scored, log = orch.run_one_predicate_with_cache(orch.config.main_predicate)
        fname = safe_predicate_filename(orch.config.main_predicate)
        save_jsonl(topk, os.path.join(outdir, "top_k_1", f"{fname}.jsonl"))
        save_jsonl(
            all_scored,
            os.path.join(outdir, "all_scored_alignments_id_pairs", f"{fname}.jsonl"),
        )
        alignment_log = log
    else:
        alignment_log = orch.run_full_pipeline()

    save_alignment_log(alignment_log, os.path.join(outdir, "alignment_log.json"))
    print(f"Done in {time.time() - start:.1f}s; outdir={outdir}", flush=True)

    try:
        if args.thresholding:
            from pipeline.thresholding.from_alignment import (
                run_thresholding_after_alignment,
                thresholding_from_yaml,
            )

            thr, scope, _model = thresholding_from_yaml(
                yaml_cfg, cli_threshold=args.threshold
            )
            rc = run_thresholding_after_alignment(
                alignment_outdir=outdir,
                data_type=args.data_type,
                subject_category=args.subject_category,
                config_path=config_path,
                threshold=thr,
                cutoff_scope=scope,
                single_predicate=bool(args.predicate),
            )
            if rc:
                raise SystemExit(rc)
    finally:
        aligner.close()


if __name__ == "__main__":
    main()
