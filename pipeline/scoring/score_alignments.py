"""Scoring: dense encoding and top-k alignment scoring."""

from __future__ import annotations

import gc
from typing import Callable, Dict, List, Tuple

import numpy as np

from pipeline.models import Alignment, AlignmentIDPair, AlignmentMetadata, Relation

from pipeline.matching.slot_alignment import resolve_slot_alignments
from pipeline.matching.stages.stage_3_phrase_match import PhraseMatchEngine
from pipeline.matching.stages.stage_4_build_variants import VariantBuilder
from pipeline.types import PhraseMatchEdgeKey, PhraseMatchScore


class AlignmentScorer:
    """Batch-encode WD/WK linearizations and produce top-k alignments per WD frame."""

    def __init__(
        self,
        phrase_engine: PhraseMatchEngine,
        variant_builder: VariantBuilder,
        encode_texts: Callable[[List[str]], np.ndarray],
        *,
        alignments_top_k_per_wd_frame: int = 1,
    ) -> None:
        self.phrase_engine = phrase_engine
        self.variant_builder = variant_builder
        self.encode_texts = encode_texts
        self.alignments_top_k_per_wd_frame = alignments_top_k_per_wd_frame

    def score(
        self,
        candidates: List[Dict],
        relation: Relation,
        object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    ) -> Tuple[List[Alignment], List[AlignmentIDPair], Dict]:
        print("\n" + "=" * 80)
        print("Calculating alignments (batched + multi-GPU)")
        print("=" * 80)

        pair_metadata: List[AlignmentMetadata] = []
        wd_texts: List[str] = []
        wiki_texts: List[str] = []
        all_scored_alignments_id_pairs: List[AlignmentIDPair] = []
        scored_alignments_pairs: List[Alignment] = []
        log: Dict = {"total_pairs": 0, "object_match_pairs": 0}
        main_predicate = relation.predicate

        print("Collecting all text pairs...")
        for item in candidates:
            wd_frame = item["wikidata_frame"]
            wd_frame_id = wd_frame.id
            qualifier_excluded = item["qualifier_excluded"]
            qualifier_included = item["qualifier_included"]

            for wiki_frame in item["wikipedia_candidates"]:
                wk_frame_id = str(wiki_frame.id)
                wk_linearized = wiki_frame.linearize()

                main_match = self.phrase_engine.main_object_passes_gate(
                    wd_frame,
                    str(wd_frame_id),
                    wk_frame_id,
                    wk_linearized,
                    object_match_cache,
                )
                if main_match is None:
                    continue

                wd_variants = self.variant_builder.build_variants(
                    wd_frame,
                    qualifier_excluded,
                    qualifier_included,
                    str(wd_frame_id),
                    wk_frame_id,
                    wk_linearized,
                    object_match_cache,
                    main_match,
                )
                if not wd_variants:
                    continue

                for (
                    included,
                    removed,
                    wd_linearized_spo,
                    wd_linearized_po,
                    _variant_match_type,
                ) in wd_variants:
                    slot_alignments = resolve_slot_alignments(
                        wd_frame,
                        str(wd_frame_id),
                        wk_frame_id,
                        included,
                        object_match_cache,
                        wk_linearized=wk_linearized,
                        edge_key_fn=self.phrase_engine.cache.edge_key,
                        entity_surface_cache=self.phrase_engine.entity_surface_cache,
                    )
                    pair_metadata.append(
                        AlignmentMetadata(
                            relation=main_predicate,
                            qualifier_included=included,
                            qualifier_excluded=qualifier_excluded,
                            qualifier_removed=removed,
                            wd_frame=wd_frame,
                            wk_frame=wiki_frame,
                            wd_linearized=wd_linearized_spo,
                            wk_linearized=wk_linearized,
                            wd_frame_id=wd_frame_id,
                            wk_frame_id=wiki_frame.id,
                            slot_alignments=slot_alignments or None,
                        )
                    )
                    wd_texts.append(wd_linearized_po)
                    wiki_texts.append(wk_linearized)
                    log["total_pairs"] += 1

        if not pair_metadata:
            return [], [], log

        print("Filtering and grouping results...", flush=True)
        wd_embeddings = self.encode_texts(wd_texts)
        wiki_embeddings = self.encode_texts(wiki_texts)
        print("Computing similarity scores...", flush=True)
        scores = np.sum(wd_embeddings * wiki_embeddings, axis=1)
        del wd_embeddings, wiki_embeddings
        gc.collect()

        print("Scoring alignments...", flush=True)
        for i, meta in enumerate(pair_metadata):
            score = float(scores[i])
            scored_alignments_pairs.append(
                Alignment(
                    relation=main_predicate,
                    wikidata_frame_id=meta.wd_frame_id,
                    wikidata_frame_qualifier_included=meta.qualifier_included,
                    wikidata_frame_qualifier_excluded=meta.qualifier_excluded,
                    wikidata_frame_qualifier_removed=meta.qualifier_removed,
                    wikidata_frame_linearized=meta.wd_linearized,
                    wikidata_frame_linearized_original_spo=meta.wd_frame.linearize_spo([]),
                    wikipedia_frame_id=meta.wk_frame_id,
                    wikipedia_frame_linearized=meta.wk_linearized,
                    score=score,
                    slot_alignments=meta.slot_alignments,
                )
            )
            all_scored_alignments_id_pairs.append(
                AlignmentIDPair(
                    relation=main_predicate,
                    qualifier_included=meta.qualifier_included,
                    qualifier_excluded=meta.qualifier_excluded,
                    qualifier_removed=meta.qualifier_removed,
                    wd_frame_id=meta.wd_frame_id,
                    wk_frame_id=meta.wk_frame_id,
                    score=score,
                    slot_alignments=meta.slot_alignments,
                )
            )

        print(
            f"Total scored alignments before filtering and sorting: "
            f"{len(scored_alignments_pairs)}"
        )

        scored_by_wd_id: Dict[str, List[Alignment]] = {}
        for item in scored_alignments_pairs:
            scored_by_wd_id.setdefault(item.wikidata_frame_id, []).append(item)

        k_wd = self.alignments_top_k_per_wd_frame
        topk_alignments_pairs: List[Alignment] = []
        for items in scored_by_wd_id.values():
            items.sort(key=lambda x: x.score, reverse=True)
            topk_alignments_pairs.extend(items[:k_wd])

        all_scored_alignments_id_pairs.sort(key=lambda x: x.score, reverse=True)
        topk_alignments_pairs.sort(key=lambda x: x.score, reverse=True)
        return topk_alignments_pairs, all_scored_alignments_id_pairs, log
