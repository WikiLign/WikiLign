"""
Resource shell: corpora, devices, models, dense encoding.

Pipeline/phrase knobs live only in ``PipelineConfig`` / ``PhraseMatchConfig``
(loaded from YAML). This module must not import orchestrator at
module top-level (avoids circular imports).
"""

from __future__ import annotations

import atexit
import gc
import os
import random
from typing import Any, Dict, Optional

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from pipeline.config import (
    EncodingConfig,
    PhraseMatchConfig,
    PipelineConfig,
    devices_from_yaml,
    encoding_config_from_yaml,
    phrase_match_config_from_yaml,
    pipeline_config_from_yaml,
)
from pipeline.data.collections import (
    RelationDatabase,
    WikidataFrameCollection,
    WikipediaFrameCollection,
)
from pipeline.paths import alignment_run_id


def _cuda_is_usable() -> bool:
    """True only when PyTorch is built with CUDA and a device is reachable."""
    if not torch.cuda.is_available():
        return False
    try:
        torch.zeros(1, device="cuda")
        return True
    except (AssertionError, RuntimeError):
        return False


def _resolve_torch_device(device: Optional[str], *, label: str = "device") -> str:
    """
    Map config device strings to a runtime device.
    Falls back to CPU when CUDA is requested but unavailable.
    """
    if device is None or not str(device).strip():
        return "cuda" if _cuda_is_usable() else "cpu"
    dev = str(device).strip()
    if dev.lower().startswith("cuda"):
        if _cuda_is_usable():
            return dev
        print(
            f"Warning: {label}={dev!r} requested but CUDA is not available; using CPU.",
            flush=True,
        )
        return "cpu"
    return dev


def resolve_wd2wk_outdir(
    alignment_root: str,
    data_type: str,
    subject_category: str,
    model_name: str,
    linearize_type: str,
    wikipedia_search_top_k: int,
    random_seed: int,
    *,
    entity_alias_main_enabled: bool = False,
) -> str:
    """``intermediate-data/alignment/{data_type}/{category}/{run_id}/{linearize}/``.

    ``run_id`` comes from ``alignment_run_id`` so encoder / BM25 k / seed / alias
    each get a separate directory.
    """
    return os.path.join(
        alignment_root,
        data_type,
        subject_category,
        alignment_run_id(
            model_name,
            wikipedia_search_top_k,
            random_seed,
            entity_alias_main_enabled=entity_alias_main_enabled,
        ),
        linearize_type,
    )


def apply_pipeline_random_seed(random_seed: int) -> None:
    """Set Python ``random`` seed for Wikidata frame subsampling (``random.sample``)."""
    random.seed(int(random_seed))


class RelationBasedAligner:
    """
    Resource shell: corpora, devices, HF/ST models, dense encode.

    Knobs: ``self.pipeline_config`` / ``self.phrase_match_config`` (from YAML).
    Stages run via ``AlignerOrchestrator``.
    """

    def __init__(
        self,
        relation_db: RelationDatabase,
        wikidata_frame_collection: WikidataFrameCollection,
        wikipedia_frame_collection: WikipediaFrameCollection,
        model_name: str = "bge-small-en-v1.5",
        linearize_type: str = "po",
        outdir: str = None,
        data_type: str = "text",
        subject_category: str = "player",
        main_predicate: str = None,
        cache_folder: str = None,
        wd2wk_config: Optional[Dict[str, Any]] = None,
        alias_mapping: Any = None,
        **_kwargs: Any,
    ):
        del alias_mapping  # aliases live on wikidata_frame_collection / PhraseMatchDependencies
        self.relation_db = relation_db
        self.wikidata_frame_collection = wikidata_frame_collection
        self.wikipedia_frame_collection = wikipedia_frame_collection
        self.linearize_type = linearize_type
        self.model_name = model_name

        self.pipeline_config: PipelineConfig = pipeline_config_from_yaml(
            wd2wk_config,
            subject_category=subject_category,
            data_type=data_type,
            model_name=model_name,
            outdir=outdir,
            cache_folder=cache_folder,
            main_predicate=main_predicate,
        )
        self.phrase_match_config: PhraseMatchConfig = phrase_match_config_from_yaml(
            wd2wk_config,
            data_type=data_type,
            model_name=model_name,
            cache_folder=cache_folder,
        )
        self.encoding_config: EncodingConfig = encoding_config_from_yaml(wd2wk_config)

        self.hf_device, self.st_primary_device, self.st_multiprocess_devices = (
            devices_from_yaml(wd2wk_config, resolve_device=_resolve_torch_device)
        )

        apply_pipeline_random_seed(self.pipeline_config.random_seed)
        print(
            f"Devices: hf={self.hf_device}, st_primary={self.st_primary_device}, "
            f"st_pool={self.st_multiprocess_devices}",
            flush=True,
        )
        print(f"Loading HuggingFace model: {self.model_name}")
        self.hf_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.hf_model = AutoModel.from_pretrained(self.model_name)
        self.hf_model.to(self.hf_device)
        self.hf_model.eval()

        self.st_model = SentenceTransformer(self.model_name)
        if self.st_primary_device.startswith("cuda"):
            self.st_model = self.st_model.half()
        self.st_model.to(self.st_primary_device)
        self.pool = self.st_model.start_multi_process_pool(self.st_multiprocess_devices)
        self._pool_closed = False
        atexit.register(self.close)

    # --- identity / path mirrors (CLI and orchestrator_from_aligner mutate PipelineConfig) ---

    @property
    def subject_category(self) -> str:
        return self.pipeline_config.subject_category

    @subject_category.setter
    def subject_category(self, value: str) -> None:
        self.pipeline_config.subject_category = str(value)

    @property
    def data_type(self) -> str:
        return self.pipeline_config.data_type

    @data_type.setter
    def data_type(self, value: str) -> None:
        self.pipeline_config.data_type = str(value)
        self.phrase_match_config.data_type = str(value)

    @property
    def outdir(self) -> Optional[str]:
        return self.pipeline_config.outdir

    @outdir.setter
    def outdir(self, value: Optional[str]) -> None:
        self.pipeline_config.outdir = value

    @property
    def cache_folder(self) -> Optional[str]:
        return self.pipeline_config.cache_folder

    @cache_folder.setter
    def cache_folder(self, value: Optional[str]) -> None:
        self.pipeline_config.cache_folder = value
        self.phrase_match_config.cache_folder = value

    @property
    def main_predicate(self) -> Optional[str]:
        return self.pipeline_config.main_predicate

    @main_predicate.setter
    def main_predicate(self, value: Optional[str]) -> None:
        self.pipeline_config.main_predicate = value

    @property
    def wikipedia_search_top_k(self) -> int:
        return self.pipeline_config.wikipedia_search_top_k

    @wikipedia_search_top_k.setter
    def wikipedia_search_top_k(self, value: int) -> None:
        self.pipeline_config.wikipedia_search_top_k = int(value)

    @property
    def max_wikidata_frames_per_predicate(self) -> int:
        return self.pipeline_config.max_wikidata_frames_per_predicate

    @max_wikidata_frames_per_predicate.setter
    def max_wikidata_frames_per_predicate(self, value: int) -> None:
        self.pipeline_config.max_wikidata_frames_per_predicate = int(value)

    @property
    def alignments_top_k_per_wd_frame(self) -> int:
        return self.pipeline_config.alignments_top_k_per_wd_frame

    @alignments_top_k_per_wd_frame.setter
    def alignments_top_k_per_wd_frame(self, value: int) -> None:
        self.pipeline_config.alignments_top_k_per_wd_frame = max(1, int(value))

    @property
    def random_seed(self) -> int:
        return self.pipeline_config.random_seed

    @random_seed.setter
    def random_seed(self, value: int) -> None:
        self.pipeline_config.random_seed = int(value)

    @property
    def encode_batch_size(self) -> int:
        return self.encoding_config.encode_batch_size

    @property
    def encode_chunk_size(self) -> int:
        return self.encoding_config.encode_chunk_size

    def close(self) -> None:
        """Release multiprocessing resources created by SentenceTransformer."""
        if self._pool_closed:
            return
        if hasattr(self, "pool") and self.pool is not None:
            try:
                self.st_model.stop_multi_process_pool(self.pool)
            except Exception as e:
                print(f"Warning: failed to stop multi-process pool cleanly: {e}")
            finally:
                self.pool = None
        self._pool_closed = True
        gc.collect()

    def _batch_encode_deduplicated(self, texts, chunk_size: Optional[int] = None):
        """Dense encode with ST multi-process pool (used by AlignmentScorer)."""
        if chunk_size is None:
            chunk_size = self.encode_chunk_size
        if not texts:
            return np.array([])

        seen = {}
        unique_texts = []
        indices = np.empty(len(texts), dtype=np.int32)

        for i, t in enumerate(texts):
            if t not in seen:
                seen[t] = len(unique_texts)
                unique_texts.append(t)
            indices[i] = seen[t]

        print(f"Unique texts: {len(unique_texts)} / {len(texts)}")

        all_chunks = []
        with torch.no_grad():
            for start in tqdm(range(0, len(unique_texts), chunk_size), desc="Encoding"):
                end = min(start + chunk_size, len(unique_texts))
                chunk = unique_texts[start:end]
                emb = self.st_model.encode_multi_process(
                    chunk,
                    pool=self.pool,
                    batch_size=self.encode_batch_size,
                    normalize_embeddings=True,
                )
                all_chunks.append(emb)

        unique_embeddings = np.vstack(all_chunks)
        return unique_embeddings[indices]
