"""
Thin pipeline orchestrator: ``run_full_pipeline`` / ``one_predicate``.

Matching is ``pipeline/matching/stages/*``; scoring is
``pipeline.scoring.score_alignments.AlignmentScorer``.
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from pipeline.cache.phrase_match_cache import PhraseMatchCacheStore
from pipeline.config import (
    OrchestratorDeps,
    PhraseMatchConfig,
    PhraseMatchDependencies,
    PipelineConfig,
)
from pipeline.matching.stages.stage_3_phrase_match import PhraseMatchEngine
from pipeline.matching.stages.stage_4_build_variants import VariantBuilder
from pipeline.matching.stages.stage_1_collect_frame import (
    collect_frames,
    format_subsample_message,
    subsample_frames_with_stats,
)
from pipeline.matching.stages.stage_2_retrieve_candidates import (
    run_bm25_retrieval,
    search_wikipedia_candidates,
    total_candidate_count,
)
from pipeline.models import Relation
from pipeline.scoring.score_alignments import AlignmentScorer
from pipeline.types import PhraseMatchEdgeKey, PhraseMatchScore


def safe_predicate_filename(predicate: str) -> str:
    return predicate.replace("/", "_") if "/" in predicate else predicate


def save_jsonl(records: List[Any], file_path: str) -> None:
    """Write dataclass or dict records as JSONL."""
    print(f"\nSaving final results to: {file_path}")
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        for record in records:
            payload = asdict(record) if is_dataclass(record) else record
            json.dump(payload, f, ensure_ascii=False)
            f.write("\n")
    print(f"Saved {len(records)} records to {file_path}")


def save_alignment_log(alignment_log: dict, file_path: str) -> None:
    print(f"\nSaving alignment log to: {file_path}")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(alignment_log, f, indent=2, ensure_ascii=False)
    print(f"Alignment log saved to: {file_path}")


class AlignerOrchestrator:
    """
    Stage-based Wikidata–Wikipedia alignment orchestrator.

    Single source of truth for retrieve → phrase gate → variants → score.
    ``RelationBasedAligner`` loads corpora and encoders; this class runs the stages.
    """

    def __init__(self, config: PipelineConfig, deps: OrchestratorDeps) -> None:
        self.config = config
        self.deps = deps
        self._rng = random.Random(config.random_seed)
        self._variant_builder = VariantBuilder(deps.phrase_engine)
        self._scorer = AlignmentScorer(
            deps.phrase_engine,
            self._variant_builder,
            deps.encode_texts,
            alignments_top_k_per_wd_frame=config.alignments_top_k_per_wd_frame,
        )

    @property
    def phrase_engine(self):
        return self.deps.phrase_engine

    @property
    def cache_store(self):
        return self.deps.phrase_engine.cache

    # ------------------------------------------------------------------
    # one_predicate
    # ------------------------------------------------------------------

    def one_predicate(
        self,
        main_predicate: str,
        *,
        phrase_log: Optional[Dict[str, Any]] = None,
        frame_pair_cache: Optional[Dict[PhraseMatchEdgeKey, PhraseMatchScore]] = None,
    ) -> Tuple[List, List, Dict[str, Any]]:
        """
        Run alignment for a single relation predicate.

        Returns ``(topk_alignments, all_scored_id_pairs, alignment_log)``.
        """
        if phrase_log is None:
            phrase_log = {}
        if frame_pair_cache is None:
            frame_pair_cache = {}

        print(f"Running one relation pipeline for {main_predicate}...")
        print(f"Main predicate: {main_predicate}")

        alignment_log: Dict[str, Any] = {main_predicate: {}}
        start = time.time()

        # Stage 1: collect frames
        matched_frames = collect_frames(
            self.deps.wikidata_collection,
            main_predicate,
            self.config.subject_category,
        )
        if not matched_frames:
            print(f"No frames found for predicate: {main_predicate}")
            alignment_log[main_predicate].update(
                {
                    "wikidata_frames": 0,
                    "wikipedia_candidates": 0,
                    "topk_alignments_pairs": 0,
                    "all_scored_alignments_id_pairs": 0,
                    "time_taken": 0,
                }
            )
            return [], [], alignment_log

        pre_stats = getattr(self.deps.wikidata_collection, "predicate_subsample_stats", {}).get(
            main_predicate
        )
        if pre_stats is not None:
            alignment_log[main_predicate]["wikidata_frames"] = pre_stats.total_before
            alignment_log[main_predicate]["sampled_wikidata_frames"] = pre_stats.kept
            print(format_subsample_message(main_predicate, pre_stats), flush=True)
        else:
            alignment_log[main_predicate]["wikidata_frames"] = len(matched_frames)
            matched_frames, subsample_stats = subsample_frames_with_stats(
                matched_frames,
                self.config.max_wikidata_frames_per_predicate,
                rng=self._rng,
            )
            alignment_log[main_predicate]["sampled_wikidata_frames"] = subsample_stats.kept
            print(format_subsample_message(main_predicate, subsample_stats), flush=True)

        print(f"matched_frames for alignment: {len(matched_frames)}")

        # Stage 2: retrieve candidates
        qualifiers = self.deps.relation_db.get_relation_qualifiers(main_predicate)
        relation = Relation(predicate=main_predicate, qualifiers=qualifiers)
        wikipedia_candidates = search_wikipedia_candidates(
            matched_frames,
            relation,
            self.deps.wikipedia_collection,
        )
        if not wikipedia_candidates:
            raise ValueError(f"No wikipedia candidates found for predicate: {main_predicate}")

        before_bm25 = total_candidate_count(wikipedia_candidates)
        alignment_log[main_predicate]["total_wikipedia_candidates_before_bm25"] = before_bm25
        print(f"Total wikipedia candidates for {main_predicate}: {before_bm25}")

        # Stage 2b: BM25
        wikipedia_candidates = run_bm25_retrieval(
            wikipedia_candidates,
            top_k=self.config.wikipedia_search_top_k,
            alias_mapping=self.phrase_engine.encoder.deps.alias_mapping,
            entity_alias_main_enabled=self.phrase_engine.config.entity_alias_main_enabled,
            entity_alias_max=self.phrase_engine.config.entity_alias_max,
        )
        after_bm25 = total_candidate_count(wikipedia_candidates)
        alignment_log[main_predicate]["total_wikipedia_candidates_after_bm25"] = after_bm25
        print(f"Total wikipedia candidates after bm25 retrieval: {after_bm25}")

        # Stage 3: phrase-match cache
        cache_path = self.cache_store.semantic_cache_path()
        if cache_path and os.path.exists(cache_path):
            print(f"Phrase-match cache file found: {cache_path}")
        else:
            print(f"Phrase-match cache file not found: {cache_path}")
            print("Building phrase-match cache...")

        if self.phrase_engine.cache_is_incomplete(wikipedia_candidates, frame_pair_cache):
            self.phrase_engine.build_cache(wikipedia_candidates, frame_pair_cache)
            phrase_log["phrase_match_cache"] = "computed"
            phrase_log["object_match_pairs"] = len(frame_pair_cache)
            print("Phrase-match cache computed")
            print(f"Object match pairs: {len(frame_pair_cache)}")
        else:
            print(f"No missing phrase match cache for predicate: {main_predicate}")

        # Scoring (Matching stage 4 variants run inside AlignmentScorer)
        topk_alignments, all_scored_id_pairs, score_log = self._scorer.score(
            wikipedia_candidates,
            relation,
            frame_pair_cache,
        )
        score_log.update(phrase_log)
        alignment_log[main_predicate]["log"] = score_log

        alignment_log[main_predicate]["topk_alignments_pairs"] = len(topk_alignments)
        alignment_log[main_predicate]["all_scored_alignments_id_pairs"] = len(all_scored_id_pairs)

        if topk_alignments:
            print(f"Total topk alignments for {main_predicate}: {len(topk_alignments)}")
        else:
            print(f"No topk alignments found for predicate: {main_predicate}")
        if all_scored_id_pairs:
            print(f"Total scored alignments for {main_predicate}: {len(all_scored_id_pairs)}")
        else:
            print(f"No scored alignments found for predicate: {main_predicate}")

        elapsed = time.time() - start
        alignment_log[main_predicate]["time_taken"] = elapsed
        print(f"Time taken for {main_predicate}: {elapsed} seconds")
        return topk_alignments, all_scored_id_pairs, alignment_log

    def _load_phrase_cache_payload(self) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[str]]:
        """Load pickle payload; return ``(payload, base_phrase_log, cache_path)``."""
        if self.config.cache_folder:
            os.makedirs(self.config.cache_folder, exist_ok=True)
        cache_path = self.cache_store.semantic_cache_path()
        base_phrase_log: Dict[str, Any] = {}
        payload = self.cache_store.load_payload()
        if payload:
            base_phrase_log["phrase_match_cache"] = "loaded"
        else:
            print(f"Phrase-match cache file not found: {cache_path}", flush=True)
            print("Building phrase-match cache...", flush=True)
            payload = {}
        return payload, base_phrase_log, cache_path

    def _frame_cache_for_predicate(
        self,
        main_predicate: str,
        payload: Dict[str, Any],
        base_phrase_log: Dict[str, Any],
    ) -> Tuple[Dict[PhraseMatchEdgeKey, PhraseMatchScore], Dict[str, Any]]:
        frame_pair_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore] = {}
        pred_phrase_log: Dict[str, Any] = dict(base_phrase_log)
        if main_predicate not in payload:
            payload[main_predicate] = self.cache_store.new_predicate_block()
            print(
                f"No cache block for predicate {main_predicate!r}; "
                "will compute missing pairs.",
                flush=True,
            )
            return frame_pair_cache, pred_phrase_log
        relation_cache_pairs = payload.get(main_predicate, {})
        entries = relation_cache_pairs.get("entries", [])
        print(f"Relation cache pairs: {len(entries)}", flush=True)
        frame_pair_cache = self.phrase_engine.load_predicate_cache(
            relation_cache_pairs,
            predicate=main_predicate,
        )
        if frame_pair_cache:
            pred_phrase_log["phrase_match_cache"] = "loaded"
            pred_phrase_log["object_match_pairs"] = len(frame_pair_cache)
            print(f"Frame pair cache pairs: {len(frame_pair_cache)}", flush=True)
        else:
            payload[main_predicate] = self.cache_store.new_predicate_block()
        return frame_pair_cache, pred_phrase_log

    def _save_predicate_cache_if_computed(
        self,
        main_predicate: str,
        log: Dict[str, Any],
        payload: Dict[str, Any],
        frame_pair_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
        cache_path: Optional[str],
        *,
        verbose: bool = False,
    ) -> None:
        pred_inner_log = (log.get(main_predicate) or {}).get("log") or {}
        if pred_inner_log.get("phrase_match_cache") != "computed":
            return
        print("Updating phrase-match cache", flush=True)
        new_rows = self.cache_store.entries_list_from_edge_cache(frame_pair_cache)
        block = payload.setdefault(main_predicate, self.cache_store.new_predicate_block())
        block.update(self.cache_store.cache_metadata())
        block["entries"] = self.cache_store.merge_entry_rows(
            block.get("entries", []),
            new_rows,
        )
        if cache_path:
            self.cache_store.save_payload(cache_path, payload)
            if verbose:
                print(f"Saved updated phrase-match cache to: {cache_path}")

    def run_one_predicate_with_cache(
        self,
        main_predicate: str,
    ) -> Tuple[List, List, Dict[str, Any]]:
        """Run one predicate with phrase-match cache load/save."""
        payload, base_phrase_log, cache_path = self._load_phrase_cache_payload()
        frame_pair_cache, pred_phrase_log = self._frame_cache_for_predicate(
            main_predicate, payload, base_phrase_log
        )
        topk_alignments, all_scored_id_pairs, log = self.one_predicate(
            main_predicate,
            phrase_log=pred_phrase_log,
            frame_pair_cache=frame_pair_cache,
        )
        self._save_predicate_cache_if_computed(
            main_predicate, log, payload, frame_pair_cache, cache_path
        )
        return topk_alignments, all_scored_id_pairs, log

    # ------------------------------------------------------------------
    # run_full_pipeline
    # ------------------------------------------------------------------

    def run_full_pipeline(self) -> Dict[str, Any]:
        """Run alignment for every relation in ``relation_db``."""
        start = time.time()
        alignment_log: Dict[str, Any] = {}
        payload, base_phrase_log, cache_path = self._load_phrase_cache_payload()
        predicates = self.deps.relation_db.get_all_relations()
        desc = f"Running full pipeline for {self.config.subject_category}"

        for main_predicate in tqdm(predicates, desc=desc):
            if self.config.main_predicate and main_predicate != self.config.main_predicate:
                continue

            file_name = safe_predicate_filename(main_predicate)
            frame_pair_cache, pred_phrase_log = self._frame_cache_for_predicate(
                main_predicate, payload, base_phrase_log
            )
            topk_file = os.path.join(self.config.outdir or ".", "top_k_1", f"{file_name}.jsonl")
            all_scored_file = os.path.join(
                self.config.outdir or ".",
                "all_scored_alignments_id_pairs",
                f"{file_name}.jsonl",
            )

            topk_alignments, all_scored_id_pairs, log = self.one_predicate(
                main_predicate,
                phrase_log=pred_phrase_log,
                frame_pair_cache=frame_pair_cache,
            )
            self._save_predicate_cache_if_computed(
                main_predicate,
                log,
                payload,
                frame_pair_cache,
                cache_path,
                verbose=True,
            )

            alignment_log.update(log)
            save_jsonl(topk_alignments, topk_file)
            save_jsonl(all_scored_id_pairs, all_scored_file)

        alignment_log["time_taken"] = time.time() - start
        print(f"Time taken for full pipeline: {alignment_log['time_taken']} seconds")
        return alignment_log


def phrase_match_config_from_aligner(aligner: Any) -> PhraseMatchConfig:
    """Return the aligner's phrase-match config (shared object; sync identity fields)."""
    cfg: PhraseMatchConfig = aligner.phrase_match_config
    pipe: PipelineConfig = aligner.pipeline_config
    cfg.data_type = str(pipe.data_type)
    cfg.model_name = str(getattr(aligner, "model_name", pipe.model_name))
    cfg.cache_folder = pipe.cache_folder
    return cfg


def phrase_match_deps_from_aligner(aligner: Any) -> PhraseMatchDependencies:
    """Build PhraseMatchDependencies from RelationBasedAligner instance."""
    return PhraseMatchDependencies(
        hf_tokenizer=aligner.hf_tokenizer,
        hf_model=aligner.hf_model,
        alias_mapping=getattr(aligner.wikidata_frame_collection, "alias_mapping", None),
    )


def phrase_match_engine_from_aligner(aligner: Any) -> PhraseMatchEngine:
    """Create a PhraseMatchEngine wired to an existing RelationBasedAligner."""
    config = phrase_match_config_from_aligner(aligner)
    deps = phrase_match_deps_from_aligner(aligner)
    cache_store = PhraseMatchCacheStore(config)
    return PhraseMatchEngine(config, deps, cache_store)


def pipeline_config_from_aligner(aligner: Any) -> PipelineConfig:
    """Return the aligner's pipeline config (shared object)."""
    return aligner.pipeline_config


def orchestrator_deps_from_aligner(aligner: Any) -> OrchestratorDeps:
    """Build OrchestratorDeps from RelationBasedAligner instance."""
    encode_fn = aligner._batch_encode_deduplicated
    return OrchestratorDeps(
        relation_db=aligner.relation_db,
        wikidata_collection=aligner.wikidata_frame_collection,
        wikipedia_collection=aligner.wikipedia_frame_collection,
        phrase_engine=phrase_match_engine_from_aligner(aligner),
        encode_texts=encode_fn,
    )


def orchestrator_from_aligner(aligner: Any) -> AlignerOrchestrator:
    """Create AlignerOrchestrator wired to an existing RelationBasedAligner."""
    return AlignerOrchestrator(
        pipeline_config_from_aligner(aligner),
        orchestrator_deps_from_aligner(aligner),
    )
