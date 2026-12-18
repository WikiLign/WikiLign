"""Stage 2: Wikipedia candidate retrieval and BM25 reranking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from tqdm import tqdm

from pipeline.models import Relation, WikidataFrame
from pipeline.matching.bm25_alias_retrieval import (
    bm25_queries_for_frame,
    bm25_rerank_pool,
)


def search_wikipedia_candidates(
    matched_frames: List[WikidataFrame],
    relation: Relation,
    wikipedia_collection,
) -> List[Dict]:
    """
    Search Wikipedia candidates for each Wikidata frame.

    Splits frame qualifiers into included (relation schema) vs excluded (extra on frame).
    """
    print("\n" + "=" * 80)
    print("Searching Wikipedia candidates")
    print("=" * 80)

    candidates_by_relation: List[Dict] = []
    for frame in matched_frames:
        frame_qualifier = [item[0] for item in frame.qualifiers]
        qualifier_excluded: List[str] = []
        qualifier_included: List[str] = []
        for qualifier in frame_qualifier:
            if qualifier not in relation.qualifiers:
                qualifier_excluded.append(qualifier)
            else:
                qualifier_included.append(qualifier)

        wiki_candidates = wikipedia_collection.search_candidates(frame)
        candidates_by_relation.append(
            {
                "wikidata_frame": frame,
                "wikipedia_candidates": wiki_candidates,
                "qualifier_excluded": qualifier_excluded,
                "qualifier_included": qualifier_included,
            }
        )
    return candidates_by_relation


def run_bm25_retrieval(
    candidates: List[Dict],
    *,
    top_k: int,
    alias_mapping: Optional[Any] = None,
    entity_alias_main_enabled: bool = False,
    entity_alias_max: int = 5,
) -> List[Dict]:
    """
    BM25 rerank Wikipedia candidates per Wikidata frame.

    Single knob ``top_k`` (``retrieval.wikipedia_search_top_k``):

    - ``top_k <= 0``: disable BM25; keep all title-matched chunks.
    - ``len(pool) <= top_k``: skip BM25 for that frame (pool already small).
    - ``len(pool) > top_k``: run BM25 with one or more PO queries (canonical only,
      or canonical + aliases when ``entity_alias_main_enabled`` is on);
      each query keeps top-``top_k``, merge by max score, final top-``top_k``.
    """
    if top_k <= 0:
        print(
            "BM25 disabled (top_k<=0): keeping all title-matched Wikipedia frames.",
            flush=True,
        )
        return candidates

    use_alias_queries = bool(entity_alias_main_enabled and entity_alias_max > 0)
    print(
        f"BM25 policy: top_k={top_k} — skip when pool<={top_k}; "
        f"else per-query top-{top_k}, merge, final top-{top_k}. "
        f"alias_queries={'on' if use_alias_queries else 'off'}.",
        flush=True,
    )

    skipped_small = 0
    reranked = 0

    for item in tqdm(candidates, desc="Running bm25 retrieval"):
        pool = item["wikipedia_candidates"]
        if not pool:
            continue

        wd_frame = item["wikidata_frame"]
        qualifier_excluded = item["qualifier_excluded"]

        if len(pool) <= top_k:
            skipped_small += 1
            continue

        if use_alias_queries:
            queries = bm25_queries_for_frame(
                wd_frame,
                qualifier_excluded,
                alias_mapping=alias_mapping,
                alias_enabled=True,
                max_aliases=entity_alias_max,
            )
        else:
            queries = [wd_frame.linearize_po(qualifier_excluded)]

        item["wikipedia_candidates"] = bm25_rerank_pool(pool, queries, top_k=top_k)
        reranked += 1

    print(
        f"BM25 frames: reranked={reranked}, skipped_small_pool(<={top_k})={skipped_small}",
        flush=True,
    )
    return candidates


def total_candidate_count(candidates: List[Dict]) -> int:
    return sum(len(item["wikipedia_candidates"]) for item in candidates)
