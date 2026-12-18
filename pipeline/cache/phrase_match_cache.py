"""Phrase-match cache persistence and key management."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from pipeline.matching.phrase_match_result import PhraseMatchResult
from pipeline.matching.phrase_object_normalizer import phrase_match_text_key

from pipeline.config import PhraseMatchConfig
from pipeline.types import (
    PhraseMatchEdgeKey,
    PhraseMatchScore,
    PhraseMatchTextKey,
    PHRASE_MATCH_CACHE_VERSION,
    PHRASE_MATCH_WINDOW_ENCODER,
    PERSISTED_PHRASE_MATCH_TYPES,
    normalize_phrase_match_cache_payload_version,
    phrase_match_cache_model_tag,
)


class PhraseMatchCacheStore:
    """Load, save, merge, and validate phrase-match cache payloads."""

    def __init__(self, config: PhraseMatchConfig) -> None:
        self.config = config

    @staticmethod
    def edge_key(
        wd_frame_id: str,
        wk_frame_id: str,
        match_role: str,
        object_text: str,
    ) -> PhraseMatchEdgeKey:
        return (str(wd_frame_id), str(wk_frame_id), str(match_role), str(object_text))

    @staticmethod
    def text_key(
        object_text: str,
        wk_linearized: str,
        *,
        exact_only: bool = False,
    ) -> PhraseMatchTextKey:
        return phrase_match_text_key(
            object_text, wk_linearized, exact_only=exact_only
        )

    @staticmethod
    def entry_row_key(row: Dict[str, Any]) -> PhraseMatchEdgeKey:
        return PhraseMatchCacheStore.edge_key(
            row["wd_frame_id"],
            row["wk_frame_id"],
            row.get("match_role") or "main",
            row["object_text"],
        )

    @staticmethod
    def entries_list_from_edge_cache(
        edge_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
    ) -> List[Dict[str, Any]]:
        """Persist only semantic_match rows (exact is recomputed live)."""
        rows: List[Dict[str, Any]] = []
        for (wd_id, wk_id, match_role, object_text), score in edge_cache.items():
            match_type = score.object_match_type if isinstance(score, PhraseMatchResult) else score[0]
            similarity = score.similarity if isinstance(score, PhraseMatchResult) else score[1]
            if match_type not in PERSISTED_PHRASE_MATCH_TYPES:
                continue
            rows.append(
                {
                    "wd_frame_id": wd_id,
                    "wk_frame_id": wk_id,
                    "match_role": match_role,
                    "object_text": object_text,
                    "object_match_type": match_type,
                    "similarity": float(similarity),
                }
            )
        return rows

    @staticmethod
    def merge_entry_rows(
        existing_rows: List[Dict[str, Any]],
        new_rows: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        merged: Dict[PhraseMatchEdgeKey, Dict[str, Any]] = {}
        for row in existing_rows:
            if "object_text" not in row:
                continue
            if str(row.get("object_match_type") or "") not in PERSISTED_PHRASE_MATCH_TYPES:
                continue
            merged[PhraseMatchCacheStore.entry_row_key(row)] = row
        for row in new_rows:
            if str(row.get("object_match_type") or "") not in PERSISTED_PHRASE_MATCH_TYPES:
                continue
            merged[PhraseMatchCacheStore.entry_row_key(row)] = row
        return list(merged.values())

    def cache_metadata(self) -> Dict[str, Any]:
        return {
            "version": PHRASE_MATCH_CACHE_VERSION,
            "data_type": str(self.config.data_type),
            "model_name": phrase_match_cache_model_tag(self.config.model_name),
            "contextualized": bool(self.config.contextualized),
            "window_encoder": PHRASE_MATCH_WINDOW_ENCODER,
            "entity_alias_main_enabled": bool(self.config.entity_alias_main_enabled),
            "entity_alias_qualifier_enabled": bool(
                self.config.entity_alias_qualifier_enabled
            ),
            "entity_alias_max": int(self.config.entity_alias_max),
        }

    def predicate_cache_compatible(self, block: Optional[Dict[str, Any]]) -> bool:
        if not block or not isinstance(block, dict):
            return False
        file_ver = normalize_phrase_match_cache_payload_version(block)
        if file_ver != PHRASE_MATCH_CACHE_VERSION:
            return False
        meta = self.cache_metadata()
        if str(block.get("data_type") or "") != meta["data_type"]:
            return False
        if phrase_match_cache_model_tag(str(block.get("model_name") or "")) != meta["model_name"]:
            return False
        if bool(block.get("contextualized")) != meta["contextualized"]:
            return False
        cached_encoder = str(block.get("window_encoder") or "hf").strip().lower()
        if cached_encoder != meta["window_encoder"]:
            return False
        if bool(block.get("entity_alias_main_enabled")) != meta["entity_alias_main_enabled"]:
            return False
        if bool(block.get("entity_alias_qualifier_enabled")) != meta[
            "entity_alias_qualifier_enabled"
        ]:
            return False
        if block.get("entity_alias_max") is None:
            return False
        if int(block.get("entity_alias_max")) != meta["entity_alias_max"]:
            return False
        return True

    def semantic_cache_path(self, *, legacy: bool = False) -> str:
        if not self.config.cache_folder:
            return ""
        if legacy:
            return os.path.join(
                self.config.cache_folder,
                f"{self.config.data_type}_semantic_phrase_match_cache.pkl",
            )
        model_tag = phrase_match_cache_model_tag(self.config.model_name)
        return os.path.join(
            self.config.cache_folder,
            f"{self.config.data_type}_{model_tag}_semantic_phrase_match_cache.pkl",
        )

    def load_payload(self) -> Dict[str, Any]:
        if not self.config.cache_folder:
            return {}
        path = self.semantic_cache_path()
        if not os.path.isfile(path):
            legacy_path = self.semantic_cache_path(legacy=True)
            if os.path.isfile(legacy_path):
                print(
                    f"Using legacy phrase-match cache path: {legacy_path} "
                    f"(model-specific file not found: {path})",
                    flush=True,
                )
                path = legacy_path
            else:
                return {}
        try:
            with open(path, "rb") as f:
                payload = pickle.load(f)
        except (pickle.UnpicklingError, OSError) as e:
            print(f"Phrase-match cache unreadable ({path}): {e}; starting empty.", flush=True)
            return {}
        if not isinstance(payload, dict):
            return {}
        print(f"Loaded phrase-match cache from: {path}", flush=True)
        return payload

    def save_payload(self, path: str, payload: Dict[str, Any]) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        with open(path.replace(".pkl", ".json"), "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def new_predicate_block(self) -> Dict[str, Any]:
        block = self.cache_metadata()
        block["entries"] = []
        return block

    def frame_pair_cache_from_predicate_block(
        self,
        block: Optional[Dict[str, Any]],
        *,
        predicate: str,
        is_exact_only_fn: Callable[[str, str], bool],
        exact_passes_fn: Callable[[str], bool],
    ) -> Dict[PhraseMatchEdgeKey, PhraseMatchScore]:
        del is_exact_only_fn, exact_passes_fn  # exact never loaded from pickle
        if not self.predicate_cache_compatible(block):
            print(
                f"Phrase-match cache for {predicate!r} incompatible with current run "
                f"(model={phrase_match_cache_model_tag(self.config.model_name)!r}, "
                f"data_type={self.config.data_type!r}, "
                f"window_encoder={PHRASE_MATCH_WINDOW_ENCODER!r}); "
                "entries will be recomputed.",
                flush=True,
            )
            return {}
        cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore] = {}
        for row in block.get("entries", []):
            if "object_text" not in row:
                continue
            match_type = str(row.get("object_match_type") or "")
            if match_type not in PERSISTED_PHRASE_MATCH_TYPES:
                continue
            key = self.entry_row_key(row)
            cache[key] = PhraseMatchResult(match_type, float(row["similarity"]))
        return cache

    def required_keys(
        self,
        candidates: List[Dict],
        phrase_match_targets_fn: Callable,
        *,
        main_passes_fn: Optional[Callable] = None,
        object_match_cache: Optional[Dict[PhraseMatchEdgeKey, PhraseMatchScore]] = None,
    ) -> Set[PhraseMatchEdgeKey]:
        """
        Required cache edges.

        Always require ``main`` for every (WD, WK). Qualifier edges are required
        only when ``main_passes_fn`` reports that main already passes the gate
        for that pair (design: no qualifier work before main succeeds).
        """
        keys: Set[PhraseMatchEdgeKey] = set()
        for item in candidates:
            wd_frame = item["wikidata_frame"]
            wd_frame_id = str(wd_frame.id)
            qualifier_included = item.get("qualifier_included") or []
            targets = phrase_match_targets_fn(wd_frame, qualifier_included)
            for wiki_frame in item["wikipedia_candidates"]:
                wk_frame_id = str(wiki_frame.id)
                wk_linearized = wiki_frame.linearize()
                main_obj = str(wd_frame.object)
                keys.add(
                    self.edge_key(wd_frame_id, wk_frame_id, "main", main_obj)
                )
                main_ok = True
                if main_passes_fn is not None:
                    main_ok = bool(
                        main_passes_fn(
                            wd_frame,
                            wd_frame_id,
                            wk_frame_id,
                            wk_linearized,
                            object_match_cache or {},
                        )
                    )
                if not main_ok:
                    continue
                for match_role, object_text in targets:
                    if match_role == "main":
                        continue
                    keys.add(
                        self.edge_key(
                            wd_frame_id,
                            wk_frame_id,
                            match_role,
                            object_text,
                        )
                    )
        return keys

    def check_missing(
        self,
        candidates: List[Dict],
        object_match_cache: Dict[PhraseMatchEdgeKey, PhraseMatchScore],
        phrase_match_targets_fn: Callable,
        *,
        main_passes_fn: Optional[Callable] = None,
    ) -> bool:
        required_keys = self.required_keys(
            candidates,
            phrase_match_targets_fn,
            main_passes_fn=main_passes_fn,
            object_match_cache=object_match_cache,
        )
        missing = required_keys - object_match_cache.keys()
        print(f"Missing keys: {len(missing)}")
        print(f"Object match cache keys: {len(object_match_cache.keys())}")
        print(f"Required keys: {len(required_keys)}")
        return bool(missing)
