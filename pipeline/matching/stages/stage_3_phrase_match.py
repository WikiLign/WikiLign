"""Stage 3: phrase-match gate, semantic sliding-window match, cache build."""

from __future__ import annotations

import re
import time
import unicodedata
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from tqdm import tqdm

from pipeline.matching.entity_alias import (
    entity_aliases_for_main,
    entity_aliases_for_slot,
    main_object_is_entity,
    pick_first_alias_exact_match,
    slot_is_entity,
)
from pipeline.models import WikidataFrame
from pipeline.matching.date_precision_match import (
    date_precision_match,
    predicate_for_match_role,
    slot_is_time,
)
from pipeline.matching.phrase_match_result import (
    PhraseMatchResult,
    as_phrase_match_result,
    phrase_match_from_exact,
)
from pipeline.matching.phrase_object_normalizer import (
    date_year_exact_match,
    object_phrase_aliases,
    phrase_exact_match_passes,
    phrase_object_kind,
    phrase_requires_exact_alias,
)
from pipeline.matching.quantity_precision_match import (
    quantity_precision_match,
    slot_is_quantity,
)

from pipeline.cache.phrase_match_cache import PhraseMatchCacheStore
from pipeline.config import PhraseMatchConfig, PhraseMatchDependencies
from pipeline.matching.stages.stage_3_encoder import PhraseMatchEncoder
from pipeline.types import PhraseMatchEdgeKey, PhraseMatchScore, PhraseMatchTextKey


def _strip_accents(text: str) -> str:
    """Remove combining diacritics (e.g. 'Côte' -> 'Cote')."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalize_for_exact(text: str) -> str:
    """
    Normalize for word-bounded exact matching:
      - unicode NFKC + strip accents
      - lowercase
      - map any run of non-alphanumeric chars to a single space
      - collapse whitespace

    Punctuation becomes a separator so surfaces like "U.S." and "US" and
    "Saint-Etienne" / "Saint Etienne" align, while word boundaries are preserved.
    """
    if text is None:
        return ""
    norm = _strip_accents(unicodedata.normalize("NFKC", str(text))).lower()
    norm = re.sub(r"[^0-9a-z]+", " ", norm)
    return " ".join(norm.split())


def exact_match_wordbounded(obj_text: str, wk_linearized: str) -> float:
    """
    Word-boundary exact match (candidate replacement for ``exact_match``).

    Fixes vs the legacy substring version (see entity_alias_implementation.md §9):
      1. Requires word boundaries, so "art" no longer matches "Bart"/"Sparta".
      2. Single direction only (object appears in WK), dropping the reverse
         ``wk in obj`` check that produced false positives for short
         infobox/table cells.
      3. Punctuation/diacritic normalization reduces false negatives
         ("U.S." vs "US", "Cote d'Ivoire" vs "Cote d'Ivoire").
    """
    if obj_text is None or wk_linearized is None:
        return 0.0
    obj_norm = _normalize_for_exact(obj_text)
    wk_norm = _normalize_for_exact(wk_linearized)
    if not obj_norm or not wk_norm:
        return 0.0
    pattern = r"(?<![0-9a-z])" + re.escape(obj_norm) + r"(?![0-9a-z])"
    return 1.0 if re.search(pattern, wk_norm) else 0.0


# Canonical phrase exact-match (word-bounded). Replaces legacy bidirectional substring.
exact_match = exact_match_wordbounded

ALIAS_EXACT_MATCH = "alias_exact_match"


def _phrase_gate_passes_score(
    score: PhraseMatchScore,
    *,
    is_exact_only: bool,
    threshold: float,
) -> bool:
    match_type, similarity = score
    if match_type == "exact_only_miss":
        return False
    if phrase_exact_match_passes(match_type):
        return True
    if is_exact_only:
        return False
    return similarity > threshold


class PhraseMatchEngine:
    """
    Phrase matching for Wikidata object text vs Wikipedia linearized text.

    Responsibilities (pipeline stage 3):
      - enumerate phrase-match targets (main + qualifiers)
      - word-bounded exact match / year match
      - semantic sliding-window match (HF or ST windows)
      - build and resolve phrase-match cache
      - qualifier phrase gate for downstream variant building
    """

    def __init__(
        self,
        config: PhraseMatchConfig,
        deps: PhraseMatchDependencies,
        cache_store: PhraseMatchCacheStore | None = None,
    ) -> None:
        self.config = config
        self.encoder = PhraseMatchEncoder(config, deps)
        self.cache = cache_store or PhraseMatchCacheStore(config)
        # (wd_frame_id, wk_frame_id, match_role) -> matched entity surface
        self.entity_surface_cache: Dict[Tuple[str, str, str], str] = {}

    @staticmethod
    def _surface_cache_key(
        wd_frame_id: str,
        wk_frame_id: str,
        match_role: str,
    ) -> Tuple[str, str, str]:
        return (str(wd_frame_id), str(wk_frame_id), str(match_role))

    def get_matched_surface(
        self,
        wd_frame_id: str,
        wk_frame_id: str,
        match_role: str,
        *,
        canonical: str,
    ) -> str:
        return self.entity_surface_cache.get(
            self._surface_cache_key(wd_frame_id, wk_frame_id, match_role),
            canonical,
        )

    def get_main_matched_surface(
        self,
        wd_frame_id: str,
        wk_frame_id: str,
        *,
        canonical: str,
    ) -> str:
        return self.get_matched_surface(
            wd_frame_id,
            wk_frame_id,
            "main",
            canonical=canonical,
        )

    def _main_entity_alias_candidates(self, wd_frame: WikidataFrame) -> List[str]:
        if not self.config.entity_alias_main_enabled:
            return []
        if not main_object_is_entity(wd_frame):
            return []
        return entity_aliases_for_main(
            wd_frame,
            self.encoder.deps.alias_mapping,
            max_aliases=self.config.entity_alias_max,
        )

    def _qualifier_entity_alias_candidates(
        self,
        wd_frame: WikidataFrame,
        qualifier_predicate: str,
        object_text: str,
    ) -> List[str]:
        if not self.config.entity_alias_qualifier_enabled:
            return []
        slot_meta = (wd_frame.metadata or {}).get(qualifier_predicate)
        # Time/quantity slots are exact-only numeric/date paths — not entity alias.
        if slot_is_time(slot_meta) or slot_is_quantity(slot_meta):
            return []
        if not slot_is_entity(wd_frame, qualifier_predicate):
            return []
        return entity_aliases_for_slot(
            wd_frame,
            qualifier_predicate,
            self.encoder.deps.alias_mapping,
            max_aliases=self.config.entity_alias_max,
            canonical_display=object_text,
        )

    def _try_entity_alias_exact(
        self,
        wd_frame: WikidataFrame,
        wd_frame_id: str,
        wk_frame_id: str,
        wk_linearized: str,
        match_role: str,
        object_text: str,
        aliases: List[str],
        *,
        object_match_cache: Optional[Dict[PhraseMatchEdgeKey, PhraseMatchScore]] = None,
    ) -> Optional[str]:
        """
        Exact-match rescue using Wikidata entity aliases.

        Returns the winning alias surface and records it in ``entity_surface_cache``.
        Optionally updates ``object_match_cache`` for the edge key.
        """
        if not aliases:
            return None
        thr = self.threshold_for(match_role, object_text)
        alias = pick_first_alias_exact_match(
            self.exact_match,
            aliases,
            wk_linearized,
            threshold=thr,
        )
        if alias is None:
            return None
        self.entity_surface_cache[
            self._surface_cache_key(wd_frame_id, wk_frame_id, match_role)
        ] = alias
        if object_match_cache is not None:
            edge_key = self.cache.edge_key(
                wd_frame_id,
                wk_frame_id,
                match_role,
                object_text,
            )
            object_match_cache[edge_key] = PhraseMatchResult(ALIAS_EXACT_MATCH, 1.0)
        return alias

    def _try_main_entity_alias_exact(
        self,
        wd_frame: WikidataFrame,
        wd_frame_id: str,
        wk_frame_id: str,
        wk_linearized: str,
        *,
        object_match_cache: Optional[Dict[PhraseMatchEdgeKey, PhraseMatchScore]] = None,
    ) -> Optional[str]:
        """Exact-match rescue for main object using Wikidata entity aliases."""
        return self._try_entity_alias_exact(
            wd_frame,
            wd_frame_id,
            wk_frame_id,
            wk_linearized,
            "main",
            str(wd_frame.object),
            self._main_entity_alias_candidates(wd_frame),
            object_match_cache=object_match_cache,
        )

    def _try_qualifier_entity_alias_exact(
        self,
        wd_frame: WikidataFrame,
        wd_frame_id: str,
        wk_frame_id: str,
        wk_linearized: str,
        qualifier_predicate: str,
        object_text: str,
        *,
        object_match_cache: Optional[Dict[PhraseMatchEdgeKey, PhraseMatchScore]] = None,
    ) -> Optional[str]:
        """Exact-match rescue for a qualifier entity object."""
        match_role = f"qualifier:{qualifier_predicate}"
        return self._try_entity_alias_exact(
            wd_frame,
            wd_frame_id,
            wk_frame_id,
            wk_linearized,
            match_role,
            object_text,
            self._qualifier_entity_alias_candidates(
                wd_frame, qualifier_predicate, object_text
            ),
            object_match_cache=object_match_cache,
        )

    def _phrase_gate_passes(
        self,
        score: PhraseMatchScore,
        match_role: str,
        object_text: str,
        *,
        wd_frame: Optional[WikidataFrame] = None,
    ) -> bool:
        return _phrase_gate_passes_score(
            score,
            is_exact_only=self.is_exact_only(
                match_role, object_text, wd_frame=wd_frame
            ),
            threshold=self.threshold_for(match_role, object_text),
        )

    def _canonical_text_pair_gate_passes(
        self,
        text_pair_cache: Dict[PhraseMatchTextKey, PhraseMatchScore],
        obj_text: str,
        wk_linearized: str,
        match_role: str,
        *,
        wd_frame: Optional[WikidataFrame] = None,
    ) -> bool:
        """True when canonical exact or semantic passes the phrase gate."""
        exact_only = self.is_exact_only(
            match_role, obj_text, wd_frame=wd_frame
        )
        text_key = self.cache.text_key(
            obj_text, wk_linearized, exact_only=exact_only
        )
        score = text_pair_cache.get(text_key)
        if score is None:
            exact = self.exact_phrase_match_score(
                obj_text,
                wk_linearized,
                match_role,
                wd_frame=wd_frame,
            )
            return exact is not None
        return self._phrase_gate_passes(
            score, match_role, obj_text, wd_frame=wd_frame
        )

    @staticmethod
    def phrase_match_targets(
        wd_frame: WikidataFrame,
        qualifier_included: Optional[List[str]] = None,
    ) -> List[Tuple[str, str]]:
        targets: List[Tuple[str, str]] = [("main", str(wd_frame.object))]
        if qualifier_included:
            included_set = set(qualifier_included)
            for q_pred, q_val in wd_frame.qualifiers:
                if q_pred in included_set:
                    targets.append((f"qualifier:{q_pred}", str(q_val)))
        return targets

    def is_exact_only(
        self,
        match_role: str,
        object_text: str,
        *,
        wd_frame: Optional[WikidataFrame] = None,
    ) -> bool:
        """
        Exact-only slots skip semantic phrase match.

        Always on for time/quantity: prefer metadata
        ``slot_is_time(meta) or slot_is_quantity(meta)`` (includes ``unit_qid=1``);
        fall back to surface-form regex via ``phrase_requires_exact_alias`` when
        metadata is missing for the slot.
        """
        if wd_frame is not None:
            slot_predicate = predicate_for_match_role(wd_frame.predicate, match_role)
            slot_meta = (wd_frame.metadata or {}).get(slot_predicate)
            if slot_is_time(slot_meta) or slot_is_quantity(slot_meta):
                return True
        return phrase_requires_exact_alias(object_text, match_role)

    def threshold_for(self, match_role: str, object_text: str) -> float:
        del match_role, object_text
        return self.config.semantic_threshold

    @staticmethod
    def exact_match(obj_text: str, wk_linearized: str) -> float:
        """Word-boundary exact match (see ``exact_match_wordbounded``)."""
        return exact_match_wordbounded(obj_text, wk_linearized)

    def exact_phrase_match_score(
        self,
        obj_text: str,
        wk_linearized: str,
        match_role: str = "main",
        *,
        wd_frame: Optional[WikidataFrame] = None,
    ) -> Optional[PhraseMatchScore]:
        slot_meta = None
        if wd_frame is not None:
            slot_predicate = predicate_for_match_role(wd_frame.predicate, match_role)
            slot_meta = (wd_frame.metadata or {}).get(slot_predicate)

        if slot_is_time(slot_meta) or (
            slot_meta is None and phrase_object_kind(obj_text, match_role) == "date"
        ):
            date_result = date_precision_match(slot_meta, obj_text, wk_linearized)
            if date_result is not None:
                return phrase_match_from_exact(
                    date_result.object_match_type,
                    date_fields=date_result,
                )
            return None

        if slot_is_quantity(slot_meta):
            qty_result = quantity_precision_match(slot_meta, obj_text, wk_linearized)
            if qty_result is not None:
                return phrase_match_from_exact(
                    qty_result.object_match_type,
                    quantity_fields=qty_result,
                )
            return None

        kind = phrase_object_kind(obj_text, match_role)
        if kind == "date":
            if date_year_exact_match(obj_text, wk_linearized):
                return phrase_match_from_exact("year_exact_match")
            return None

        threshold = self.threshold_for(match_role, obj_text)
        for alias in object_phrase_aliases(obj_text, match_role):
            if self.exact_match(alias, wk_linearized) > threshold:
                return phrase_match_from_exact("exact_match")
        return None

    def resolve_score(
        self,
        object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
        wd_frame_id: str,
        wk_frame_id: str,
        match_role: str,
        object_text: str,
        wk_linearized: Optional[str] = None,
        *,
        wd_frame: Optional[WikidataFrame] = None,
    ) -> Optional[PhraseMatchScore]:
        key = self.cache.edge_key(wd_frame_id, wk_frame_id, match_role, object_text)
        # Canonical exact always wins over a cached failing semantic score.
        if wk_linearized is not None:
            exact = self.exact_phrase_match_score(
                object_text,
                wk_linearized,
                match_role,
                wd_frame=wd_frame,
            )
            if exact is not None:
                object_match_cache[key] = exact
                return exact
            if self.is_exact_only(match_role, object_text, wd_frame=wd_frame):
                return None
        cached = as_phrase_match_result(object_match_cache.get(key))
        if cached is not None:
            if self.is_exact_only(match_role, object_text, wd_frame=wd_frame):
                if not phrase_exact_match_passes(cached.object_match_type):
                    return None
            if cached.object_match_type == "exact_only_miss":
                return None
            return cached
        return None

    def fill_semantic_cache(
        self,
        text_pair_cache: Dict[PhraseMatchTextKey, PhraseMatchScore],
        semantic_pending: List[Tuple[PhraseMatchTextKey, str, str]],
    ) -> None:
        unique_pending = list({item[0]: item for item in semantic_pending}.values())
        unique_objs = list(dict.fromkeys(obj for _, obj, _ in unique_pending))
        unique_wikis = list(dict.fromkeys(wiki for _, _, wiki in unique_pending))

        print(
            f"Semantic phrase match: {len(unique_pending)} unique pairs, "
            f"{len(unique_objs)} objects, {len(unique_wikis)} wiki texts",
            flush=True,
        )

        phrase_cache: Dict[str, Tuple[torch.Tensor, int]] = {}
        for obj_text in tqdm(unique_objs, desc="Encoding object phrases"):
            phrase_cache[obj_text] = self.encoder.encode_phrase_embedding(obj_text)

        wiki_token_cache: Dict[str, torch.Tensor] = {}
        for wk_linearized in unique_wikis:
            wiki_token_cache[wk_linearized] = self.encoder.tokenize_string_content_ids(wk_linearized)

        if self.config.contextualized:
            for text_key, obj_text, wk_linearized in tqdm(unique_pending, desc="Semantic phrase match"):
                phrase_embedding, sliding_window_size = phrase_cache[obj_text]
                if sliding_window_size <= 0:
                    text_pair_cache[text_key] = PhraseMatchResult("semantic_match", 0.0)
                    continue
                similarity = self.encoder.phrase_is_matched_contextualized(
                    phrase_embedding,
                    wk_linearized,
                    sliding_window_size,
                )
                text_pair_cache[text_key] = PhraseMatchResult("semantic_match", similarity)
            return

        # Always HF (reference HF phrase_is_matched): decode windows → HF encode.
        window_text_to_index: Dict[str, int] = {}
        unique_window_texts: List[str] = []
        pair_window_indices: Dict[PhraseMatchTextKey, List[int]] = {}

        for text_key, obj_text, wk_linearized in unique_pending:
            _, sliding_window_size = phrase_cache[obj_text]
            str_token_ids = wiki_token_cache[wk_linearized]
            if sliding_window_size <= 0 or len(str_token_ids) < sliding_window_size:
                pair_window_indices[text_key] = []
                continue

            indices: List[int] = []
            for window_text in self.encoder.decode_sliding_windows(
                str_token_ids, sliding_window_size
            ):
                if window_text not in window_text_to_index:
                    window_text_to_index[window_text] = len(unique_window_texts)
                    unique_window_texts.append(window_text)
                indices.append(window_text_to_index[window_text])
            pair_window_indices[text_key] = indices

        print(f"Encoding {len(unique_window_texts)} unique windows (HF)...", flush=True)
        unique_window_embeddings = (
            self.encoder.encode_window_texts_hf(unique_window_texts)
            .detach()
            .cpu()
            .numpy()
        )

        for text_key, obj_text, _wk_linearized in tqdm(unique_pending, desc="Scoring phrase pairs"):
            phrase_embedding, sliding_window_size = phrase_cache[obj_text]
            window_indices = pair_window_indices.get(text_key, [])
            if sliding_window_size <= 0 or not window_indices:
                text_pair_cache[text_key] = PhraseMatchResult("semantic_match", 0.0)
                continue

            window_embeddings = unique_window_embeddings[window_indices]
            phrase_vec = phrase_embedding.squeeze(0).detach().cpu().numpy()
            similarity = float(np.max(window_embeddings @ phrase_vec))
            text_pair_cache[text_key] = PhraseMatchResult("semantic_match", similarity)

    def _enqueue_phrase_target(
        self,
        *,
        wd_frame: WikidataFrame,
        wd_frame_id: str,
        wk_frame_id: str,
        wk_linearized: str,
        match_role: str,
        obj_text: str,
        text_pair_cache: Dict[PhraseMatchTextKey, PhraseMatchScore],
        edge_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
        object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
        semantic_pending: List[Tuple[PhraseMatchTextKey, str, str]],
        seen_semantic: Set[PhraseMatchTextKey],
    ) -> None:
        """Canonical exact for one slot; queue semantic when needed."""
        exact_only = self.is_exact_only(match_role, obj_text, wd_frame=wd_frame)
        text_key = self.cache.text_key(
            obj_text, wk_linearized, exact_only=exact_only
        )
        edge_key = self.cache.edge_key(
            wd_frame_id, wk_frame_id, match_role, obj_text
        )

        if text_key not in text_pair_cache:
            exact = self.exact_phrase_match_score(
                obj_text,
                wk_linearized,
                match_role,
                wd_frame=wd_frame,
            )
            if exact is not None:
                text_pair_cache[text_key] = exact
            elif exact_only:
                text_pair_cache[text_key] = PhraseMatchResult(
                    "exact_only_miss", 0.0
                )
            else:
                loaded = as_phrase_match_result(object_match_cache.get(edge_key))
                if (
                    loaded is not None
                    and loaded.object_match_type == "semantic_match"
                ):
                    text_pair_cache[text_key] = loaded
                elif text_key not in seen_semantic:
                    seen_semantic.add(text_key)
                    semantic_pending.append((text_key, obj_text, wk_linearized))

        if text_key in text_pair_cache:
            edge_cache[edge_key] = text_pair_cache[text_key]

    def _sync_edges_from_text_cache(
        self,
        candidates: List[Dict],
        text_pair_cache: Dict[PhraseMatchTextKey, PhraseMatchScore],
        edge_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
        *,
        roles: str = "all",
        only_main_passing: bool = False,
    ) -> None:
        """Copy resolved text-pair scores onto edge keys."""
        for item in candidates:
            wd_frame = item["wikidata_frame"]
            wd_frame_id = str(wd_frame.id)
            qualifier_included = item.get("qualifier_included") or []
            for wiki_frame in item["wikipedia_candidates"]:
                wk_frame_id = str(wiki_frame.id)
                wk_linearized = wiki_frame.linearize()
                if only_main_passing and not self._main_passes_in_edge_cache(
                    wd_frame,
                    wd_frame_id,
                    wk_frame_id,
                    edge_cache,
                ):
                    continue
                for match_role, obj_text in self.phrase_match_targets(
                    wd_frame, qualifier_included
                ):
                    if roles == "main" and match_role != "main":
                        continue
                    if roles == "qualifier" and match_role == "main":
                        continue
                    exact_only = self.is_exact_only(
                        match_role, obj_text, wd_frame=wd_frame
                    )
                    text_key = self.cache.text_key(
                        obj_text, wk_linearized, exact_only=exact_only
                    )
                    if text_key in text_pair_cache:
                        edge_key = self.cache.edge_key(
                            wd_frame_id, wk_frame_id, match_role, obj_text
                        )
                        edge_cache[edge_key] = text_pair_cache[text_key]

    def _main_passes_in_edge_cache(
        self,
        wd_frame: WikidataFrame,
        wd_frame_id: str,
        wk_frame_id: str,
        edge_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    ) -> bool:
        """True if cached main edge already passes (canonical or alias)."""
        obj_text = str(wd_frame.object)
        edge_key = self.cache.edge_key(
            wd_frame_id, wk_frame_id, "main", obj_text
        )
        score = as_phrase_match_result(edge_cache.get(edge_key))
        if score is None:
            return False
        if score.object_match_type == ALIAS_EXACT_MATCH:
            return True
        return self._phrase_gate_passes(
            score, "main", obj_text, wd_frame=wd_frame
        )

    def build_cache(
        self,
        candidates: List[Dict],
        object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    ) -> None:
        """
        Build phrase-match edges with **main-gated qualifiers**.

        For each (WD, WK):
          1) main: canonical exact → semantic (if needed) → alias rescue
          2) only if main passes gate: qualifier exact → semantic → alias

        This matches the design intent that qualifier matching is not done
        independently of a successful main match (avoids large semantic cost).
        """
        text_pair_cache: Dict[PhraseMatchTextKey, PhraseMatchScore] = {}
        edge_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore] = {}
        semantic_pending: List[Tuple[PhraseMatchTextKey, str, str]] = []
        seen_semantic: Set[PhraseMatchTextKey] = set()
        start_time = time.time()
        self.entity_surface_cache.clear()

        # ---- Pass A: MAIN only ----
        for item in candidates:
            wd_frame = item["wikidata_frame"]
            wd_frame_id = str(wd_frame.id)
            for wiki_frame in item["wikipedia_candidates"]:
                wk_frame_id = str(wiki_frame.id)
                wk_linearized = wiki_frame.linearize()
                self._enqueue_phrase_target(
                    wd_frame=wd_frame,
                    wd_frame_id=wd_frame_id,
                    wk_frame_id=wk_frame_id,
                    wk_linearized=wk_linearized,
                    match_role="main",
                    obj_text=str(wd_frame.object),
                    text_pair_cache=text_pair_cache,
                    edge_cache=edge_cache,
                    object_match_cache=object_match_cache,
                    semantic_pending=semantic_pending,
                    seen_semantic=seen_semantic,
                )

        if semantic_pending:
            self.fill_semantic_cache(text_pair_cache, semantic_pending)
        self._sync_edges_from_text_cache(
            candidates, text_pair_cache, edge_cache, roles="main"
        )

        if self.config.entity_alias_main_enabled:
            for item in candidates:
                wd_frame = item["wikidata_frame"]
                wd_frame_id = str(wd_frame.id)
                for wiki_frame in item["wikipedia_candidates"]:
                    wk_frame_id = str(wiki_frame.id)
                    wk_linearized = wiki_frame.linearize()
                    obj_text = str(wd_frame.object)
                    edge_key = self.cache.edge_key(
                        wd_frame_id, wk_frame_id, "main", obj_text
                    )
                    if self._canonical_text_pair_gate_passes(
                        text_pair_cache,
                        obj_text,
                        wk_linearized,
                        "main",
                        wd_frame=wd_frame,
                    ):
                        continue
                    if self._try_main_entity_alias_exact(
                        wd_frame,
                        wd_frame_id,
                        wk_frame_id,
                        wk_linearized,
                    ) is not None:
                        edge_cache[edge_key] = PhraseMatchResult(
                            ALIAS_EXACT_MATCH, 1.0
                        )

        # ---- Pass B: QUALIFIERS only when main already passes ----
        semantic_pending = []
        for item in candidates:
            wd_frame = item["wikidata_frame"]
            wd_frame_id = str(wd_frame.id)
            qualifier_included = item.get("qualifier_included") or []
            if not qualifier_included:
                continue
            for wiki_frame in item["wikipedia_candidates"]:
                wk_frame_id = str(wiki_frame.id)
                wk_linearized = wiki_frame.linearize()
                if not self._main_passes_in_edge_cache(
                    wd_frame, wd_frame_id, wk_frame_id, edge_cache
                ):
                    continue
                for match_role, obj_text in self.phrase_match_targets(
                    wd_frame, qualifier_included
                ):
                    if match_role == "main":
                        continue
                    self._enqueue_phrase_target(
                        wd_frame=wd_frame,
                        wd_frame_id=wd_frame_id,
                        wk_frame_id=wk_frame_id,
                        wk_linearized=wk_linearized,
                        match_role=match_role,
                        obj_text=obj_text,
                        text_pair_cache=text_pair_cache,
                        edge_cache=edge_cache,
                        object_match_cache=object_match_cache,
                        semantic_pending=semantic_pending,
                        seen_semantic=seen_semantic,
                    )

        if semantic_pending:
            self.fill_semantic_cache(text_pair_cache, semantic_pending)
        self._sync_edges_from_text_cache(
            candidates,
            text_pair_cache,
            edge_cache,
            roles="qualifier",
            only_main_passing=True,
        )

        if self.config.entity_alias_qualifier_enabled:
            for item in candidates:
                wd_frame = item["wikidata_frame"]
                wd_frame_id = str(wd_frame.id)
                qualifier_included = item.get("qualifier_included") or []
                if not qualifier_included:
                    continue
                for wiki_frame in item["wikipedia_candidates"]:
                    wk_frame_id = str(wiki_frame.id)
                    wk_linearized = wiki_frame.linearize()
                    if not self._main_passes_in_edge_cache(
                        wd_frame, wd_frame_id, wk_frame_id, edge_cache
                    ):
                        continue
                    for q_pred in qualifier_included:
                        q_object = self.qualifier_object_on_frame(wd_frame, q_pred)
                        if q_object is None:
                            continue
                        match_role = f"qualifier:{q_pred}"
                        edge_key = self.cache.edge_key(
                            wd_frame_id, wk_frame_id, match_role, q_object
                        )
                        if self._canonical_text_pair_gate_passes(
                            text_pair_cache,
                            q_object,
                            wk_linearized,
                            match_role,
                            wd_frame=wd_frame,
                        ):
                            continue
                        if self._try_qualifier_entity_alias_exact(
                            wd_frame,
                            wd_frame_id,
                            wk_frame_id,
                            wk_linearized,
                            q_pred,
                            q_object,
                        ) is not None:
                            edge_cache[edge_key] = PhraseMatchResult(
                                ALIAS_EXACT_MATCH, 1.0
                            )

        elapsed = time.time() - start_time
        print(f"Time taken for building phrase-match cache: {elapsed} seconds")
        object_match_cache.update(edge_cache)

    def cache_is_incomplete(
        self,
        candidates: List[Dict],
        object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    ) -> bool:
        return self.cache.check_missing(
            candidates,
            object_match_cache,
            self.phrase_match_targets,
            main_passes_fn=self._main_passes_in_edge_cache_for_check,
        )

    def _main_passes_in_edge_cache_for_check(
        self,
        wd_frame: WikidataFrame,
        wd_frame_id: str,
        wk_frame_id: str,
        wk_linearized: str,
        object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    ) -> bool:
        """Adapter for ``check_missing`` (wk_linearized unused; cache-only)."""
        _ = wk_linearized
        return self._main_passes_in_edge_cache(
            wd_frame, wd_frame_id, wk_frame_id, object_match_cache
        )

    def load_predicate_cache(
        self,
        block: Optional[Dict],
        *,
        predicate: str,
    ) -> Dict[PhraseMatchEdgeKey, PhraseMatchScore]:
        return self.cache.frame_pair_cache_from_predicate_block(
            block,
            predicate=predicate,
            is_exact_only_fn=self.is_exact_only,
            exact_passes_fn=phrase_exact_match_passes,
        )

    @staticmethod
    def qualifier_object_on_frame(wd_frame: WikidataFrame, qualifier_predicate: str) -> Optional[str]:
        for q_pred, q_val in wd_frame.qualifiers:
            if q_pred == qualifier_predicate:
                return str(q_val)
        return None

    def qualifiers_passing_gate(
        self,
        wd_frame: WikidataFrame,
        qualifier_included: List[str],
        wd_frame_id: str,
        wk_frame_id: str,
        wk_linearized: str,
        object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    ) -> Tuple[List[str], Dict[str, str]]:
        passing: List[str] = []
        match_types: Dict[str, str] = {}
        for q_pred in qualifier_included:
            q_object = self.qualifier_object_on_frame(wd_frame, q_pred)
            if q_object is None:
                continue
            match_role = f"qualifier:{q_pred}"
            q_match = self.resolve_score(
                object_match_cache,
                wd_frame_id,
                wk_frame_id,
                match_role,
                q_object,
                wk_linearized,
                wd_frame=wd_frame,
            )
            # Cached alias_exact_match must not count as canonical pass; re-try live.
            if (
                q_match is not None
                and q_match.object_match_type != ALIAS_EXACT_MATCH
                and self._phrase_gate_passes(
                    q_match, match_role, q_object, wd_frame=wd_frame
                )
            ):
                # Canonical pass: drop stale alias surface for this qualifier edge.
                self.entity_surface_cache.pop(
                    self._surface_cache_key(wd_frame_id, wk_frame_id, match_role),
                    None,
                )
                passing.append(q_pred)
                match_types[q_pred] = q_match.object_match_type
                continue

            if not self.config.entity_alias_qualifier_enabled:
                continue
            if self._try_qualifier_entity_alias_exact(
                wd_frame,
                wd_frame_id,
                wk_frame_id,
                wk_linearized,
                q_pred,
                q_object,
                object_match_cache=object_match_cache,
            ) is not None:
                passing.append(q_pred)
                match_types[q_pred] = ALIAS_EXACT_MATCH
        return passing, match_types

    def _canonical_main_gate_score(
        self,
        wd_frame: WikidataFrame,
        wd_frame_id: str,
        wk_frame_id: str,
        wk_linearized: str,
        object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    ) -> Optional[PhraseMatchScore]:
        """Canonical main-object gate: exact first, then cached semantic."""
        obj_text = str(wd_frame.object)
        main_match = self.resolve_score(
            object_match_cache,
            wd_frame_id,
            wk_frame_id,
            "main",
            obj_text,
            wk_linearized,
            wd_frame=wd_frame,
        )
        if main_match is None:
            return None
        match_type, _ = main_match
        # Alias edges must not masquerade as canonical (v5 cache wrote exact_match).
        if match_type == ALIAS_EXACT_MATCH:
            return None
        if phrase_exact_match_passes(match_type):
            live_exact = self.exact_phrase_match_score(
                obj_text,
                wk_linearized,
                "main",
                wd_frame=wd_frame,
            )
            if live_exact is None:
                return None
        if self._phrase_gate_passes(
            main_match, "main", obj_text, wd_frame=wd_frame
        ):
            return main_match
        return None

    def main_object_passes_gate(
        self,
        wd_frame: WikidataFrame,
        wd_frame_id: str,
        wk_frame_id: str,
        wk_linearized: str,
        object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    ) -> Optional[PhraseMatchScore]:
        surface_key = self._surface_cache_key(wd_frame_id, wk_frame_id, "main")
        main_match = self._canonical_main_gate_score(
            wd_frame,
            wd_frame_id,
            wk_frame_id,
            wk_linearized,
            object_match_cache,
        )
        if main_match is not None:
            # Canonical pass must not keep a stale alias surface for this edge.
            self.entity_surface_cache.pop(surface_key, None)
            return main_match

        if not self.config.entity_alias_main_enabled:
            return None

        if self._try_main_entity_alias_exact(
            wd_frame,
            wd_frame_id,
            wk_frame_id,
            wk_linearized,
            object_match_cache=object_match_cache,
        ) is not None:
            return PhraseMatchResult(ALIAS_EXACT_MATCH, 1.0)
        return None
