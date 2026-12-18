"""Configuration dataclasses for pipeline stages (single source of defaults).

YAML overlays these dataclasses; ``RelationBasedAligner`` does not redefine knobs.
Defaults match ``config/config.yml`` when a key is absent.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from pipeline.data.collections import (
        RelationDatabase,
        WikidataFrameCollection,
        WikipediaFrameCollection,
    )
    from pipeline.matching.stages.stage_3_phrase_match import PhraseMatchEngine


@dataclass
class EncodingConfig:
    """SentenceTransformer multi-process encode (YAML ``encoding``)."""

    encode_batch_size: int = 2048
    encode_chunk_size: int = 20000


@dataclass
class PipelineConfig:
    """Top-level pipeline settings (YAML ``pipeline`` + ``retrieval`` + run ids)."""

    subject_category: str = "player"
    data_type: str = "text"
    model_name: str = "bge-small-en-v1.5"
    outdir: Optional[str] = None
    cache_folder: Optional[str] = None
    main_predicate: Optional[str] = None
    wikipedia_search_top_k: int = 100
    max_wikidata_frames_per_predicate: int = 50000
    alignments_top_k_per_wd_frame: int = 1
    random_seed: int = 42


@dataclass
class OrchestratorDeps:
    """Injected services for ``AlignerOrchestrator``."""

    relation_db: "RelationDatabase"
    wikidata_collection: "WikidataFrameCollection"
    wikipedia_collection: "WikipediaFrameCollection"
    phrase_engine: "PhraseMatchEngine"
    encode_texts: Callable[[List[str]], np.ndarray]


@dataclass
class PhraseMatchConfig:
    """Phrase-match stage settings (YAML ``phrase_match``)."""

    data_type: str = "text"
    model_name: str = "bge-small-en-v1.5"
    contextualized: bool = False
    semantic_threshold: float = 0.8
    entity_alias_main_enabled: bool = False
    entity_alias_qualifier_enabled: bool = False
    entity_alias_max: int = 5
    window_encode_batch_size: int = 2048
    cache_folder: Optional[str] = None


@dataclass
class PhraseMatchDependencies:
    """
    Runtime dependencies injected into phrase-match stages.

    Stage 3 always encodes phrase + windows with HF.
    """

    hf_tokenizer: object
    hf_model: object
    alias_mapping: Optional[object] = None


def _section(cfg: Optional[Dict[str, Any]], name: str) -> Dict[str, Any]:
    if not cfg:
        return {}
    block = cfg.get(name) or {}
    return block if isinstance(block, dict) else {}


def encoding_config_from_yaml(wd2wk_config: Optional[Dict[str, Any]]) -> EncodingConfig:
    """Build ``EncodingConfig`` from YAML ``encoding`` (dataclass defaults if absent)."""
    enc = _section(wd2wk_config, "encoding")
    base = EncodingConfig()
    kwargs: Dict[str, Any] = {}
    if "encode_batch_size" in enc:
        kwargs["encode_batch_size"] = int(enc["encode_batch_size"])
    if "encode_chunk_size" in enc:
        kwargs["encode_chunk_size"] = int(enc["encode_chunk_size"])
    return replace(base, **kwargs) if kwargs else base


def pipeline_config_from_yaml(
    wd2wk_config: Optional[Dict[str, Any]],
    *,
    subject_category: str,
    data_type: str,
    model_name: str,
    outdir: Optional[str] = None,
    cache_folder: Optional[str] = None,
    main_predicate: Optional[str] = None,
) -> PipelineConfig:
    """Build ``PipelineConfig`` from YAML ``pipeline`` / ``retrieval`` + run identity."""
    retrieval = _section(wd2wk_config, "retrieval")
    pipeline = _section(wd2wk_config, "pipeline")
    base = PipelineConfig(
        subject_category=str(subject_category),
        data_type=str(data_type),
        model_name=str(model_name),
        outdir=outdir,
        cache_folder=cache_folder,
        main_predicate=main_predicate,
    )
    kwargs: Dict[str, Any] = {}
    if "wikipedia_search_top_k" in retrieval:
        kwargs["wikipedia_search_top_k"] = int(retrieval["wikipedia_search_top_k"])
    if "max_wikidata_frames_per_predicate" in pipeline:
        kwargs["max_wikidata_frames_per_predicate"] = int(
            pipeline["max_wikidata_frames_per_predicate"]
        )
    if "alignments_top_k_per_wd_frame" in pipeline:
        kwargs["alignments_top_k_per_wd_frame"] = max(
            1, int(pipeline["alignments_top_k_per_wd_frame"])
        )
    if "random_seed" in pipeline:
        kwargs["random_seed"] = int(pipeline["random_seed"])
    return replace(base, **kwargs) if kwargs else base


def phrase_match_config_from_yaml(
    wd2wk_config: Optional[Dict[str, Any]],
    *,
    data_type: str,
    model_name: str,
    cache_folder: Optional[str] = None,
) -> PhraseMatchConfig:
    """Build ``PhraseMatchConfig`` from YAML ``phrase_match``."""
    pm = _section(wd2wk_config, "phrase_match")
    base = PhraseMatchConfig(
        data_type=str(data_type),
        model_name=str(model_name),
        cache_folder=cache_folder,
    )
    kwargs: Dict[str, Any] = {}
    if "contextualized" in pm:
        kwargs["contextualized"] = bool(pm["contextualized"])
    if "semantic_threshold" in pm:
        kwargs["semantic_threshold"] = float(pm["semantic_threshold"])
    if "entity_alias_main_enabled" in pm:
        kwargs["entity_alias_main_enabled"] = bool(pm["entity_alias_main_enabled"])
    if "entity_alias_qualifier_enabled" in pm:
        kwargs["entity_alias_qualifier_enabled"] = bool(
            pm["entity_alias_qualifier_enabled"]
        )
    if "entity_alias_max" in pm:
        kwargs["entity_alias_max"] = max(0, int(pm["entity_alias_max"]))
    if "window_encode_batch_size" in pm:
        kwargs["window_encode_batch_size"] = int(pm["window_encode_batch_size"])
    # phrase_match.window_encoder is retired: Stage 3 always uses HF windows.
    return replace(base, **kwargs) if kwargs else base


def devices_from_yaml(
    wd2wk_config: Optional[Dict[str, Any]],
    *,
    resolve_device: Callable[..., str],
) -> Tuple[str, str, List[str]]:
    """
    Resolve ``(hf_device, st_primary_device, st_multiprocess_devices)`` from YAML.

    ``resolve_device`` is injected (from ``resources``) to avoid a circular import.
    """
    devices = _section(wd2wk_config, "devices")
    hf = resolve_device(devices.get("hf_device"), label="hf_device")
    st_primary = (
        resolve_device(devices["st_primary_device"], label="st_primary_device")
        if devices.get("st_primary_device")
        else hf
    )
    if devices.get("st_multiprocess_devices"):
        pool = [
            resolve_device(d, label="st_multiprocess_devices")
            for d in devices["st_multiprocess_devices"]
        ]
        pool = list(dict.fromkeys(pool))
    else:
        pool = [st_primary]
    return hf, st_primary, pool
