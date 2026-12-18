"""BM25 alias-union helpers."""

from __future__ import annotations

from typing import Any, List, Optional

from pipeline.data.collections import bm25_retrieval
from pipeline.models import WikidataFrame
from pipeline.matching.entity_alias import entity_aliases_for_main


def bm25_queries_for_frame(
    wd_frame: WikidataFrame,
    qualifier_excluded: List[str],
    *,
    alias_mapping: Optional[Any],
    alias_enabled: bool,
    max_aliases: int,
) -> List[str]:
    """PO queries for BM25: canonical + one per main-object alias surface."""
    queries = [wd_frame.linearize_po(qualifier_excluded)]
    if alias_enabled and alias_mapping is not None and max_aliases > 0:
        for alias in entity_aliases_for_main(
            wd_frame,
            alias_mapping,
            max_aliases=max_aliases,
        ):
            queries.append(
                wd_frame.linearize_po(qualifier_excluded, main_surface=alias)
            )
    return queries


def bm25_merge_queries_topk(
    retriever: bm25_retrieval,
    queries: List[str],
    *,
    top_k: int,
) -> List[Any]:
    """
    Per-query BM25 top-``top_k``, merge by max score, return final top-``top_k``.

    Caller must ensure ``len(retriever.wikipedia_frames) > top_k`` before calling.
    """
    best_score: dict[int, float] = {}
    for query in queries:
        scores = retriever.score_query(query)
        if not scores:
            continue
        top_ids = sorted(scores.keys(), key=lambda doc_id: scores[doc_id], reverse=True)[:top_k]
        for doc_id in top_ids:
            best_score[doc_id] = max(best_score.get(doc_id, 0.0), scores[doc_id])

    if not best_score:
        return []

    ranked_ids = sorted(best_score.keys(), key=lambda doc_id: best_score[doc_id], reverse=True)[:top_k]
    return [retriever.wikipedia_frames[doc_id] for doc_id in ranked_ids]


def bm25_rerank_pool(
    pool: List[Any],
    queries: List[str],
    *,
    top_k: int,
) -> List[Any]:
    """
    Unified BM25 policy controlled by a single ``top_k`` knob:

    - ``top_k <= 0``: return pool unchanged (BM25 disabled).
    - ``len(pool) <= top_k``: skip BM25 (pool already small enough).
    - ``len(pool) > top_k``: each query takes BM25 top-``top_k``, merge, final top-``top_k``.
    """
    if not pool or top_k <= 0:
        return list(pool)
    if len(pool) <= top_k:
        return list(pool)

    retriever = bm25_retrieval(pool)
    return bm25_merge_queries_topk(retriever, queries, top_k=top_k)


# Backward-compatible alias
bm25_union_topk = bm25_merge_queries_topk
