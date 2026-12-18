#!/usr/bin/env python3
"""
Thresholding: LLM-as-judge while certifying deepest ``k*``.

Reads score-sorted pairs, annotates per group (``--cutoff-scope``) from high
score down, and stops when the look-ahead bound certifies
``k* = max { k : A_k >= T }``. Remaining rows may stay unlabeled.

Default ``--cutoff-scope relation`` (one cutoff per predicate × data type).
Coarser: ``modality``; finer: ``subject`` / ``subject_modality``.

Example::

    python -m pipeline.thresholding.annotate_until_deepest --data-type text --threshold 0.8
    python -m pipeline.run thresholding -- --data-type text --threshold 0.8 --cutoff-scope relation
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

_PKG_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from pipeline.thresholding.gpt_llm_client import (  # noqa: E402
    resolve_llm_api_key,
    resolve_llm_base_urls,
)

from pipeline.thresholding.common import (  # noqa: E402
    _DATA_TYPES,
    _DEFAULT_RUN_DIR,
    _SUBJECT_CATEGORIES,
    filter_rows_by_subject_category,
    load_jsonl,
    merged_wd2wk_path as _merged_wd2wk_from_common,
    pipeline_output_root,
    relation_name,
    resolve_single_category_for_defaults,
    write_json,
    write_jsonl,
)
from pipeline.thresholding.cutoff_scope import (  # noqa: E402
    CUTOFF_SCOPE_CLI_CHOICES,
    group_rows,
    normalize_cutoff_scope,
)
from pipeline.thresholding.avoid_early_stop import (  # noqa: E402
    certify_deepest_state,
    leading_labeled_count,
)
from pipeline.thresholding.prefix_rules import sort_rows_by_score  # noqa: E402
from pipeline.thresholding.progress_io import (  # noqa: E402
    append_jsonl_rows,
    append_log_line,
    build_progress_snapshot,
    truncate_file,
    write_progress_atomic,
)
from pipeline.thresholding.qwen3_14b_pair_cache import (  # noqa: E402
    ann_is_usable as _ann_is_usable,
    ensure_cache_file,
    load_pair_cache_filtered,
    pair_cache_path,
    resolve_pair_cache_path as _resolve_shared_pair_cache_path,
)
from pipeline.thresholding.parse_qwen_response import (  # noqa: E402
    label_is_pn,
    parse_qwen_label,
)
from pipeline.paths import (  # noqa: E402
    alignment_root,
    lmdeploy_log_dir,
    thresholding_input_jsonl,
    wikilign_root,
)

_MERGED_ROOT_DEFAULT = alignment_root(wikilign_root())
_DEFAULT_CONFIG = os.path.join(wikilign_root(), "configs", "config.yml")
_DEFAULT_MODEL = "Qwen3-14B"
_DEFAULT_SERVER_LOG_DIR = lmdeploy_log_dir(wikilign_root())
# Align with compare_gpt5mini_vs_qwen3_14b annotate_lmdeploy (think truncation).
_MIN_MAX_NEW_TOKENS = 1024
_PARSE_RETRIES = 3  # additional attempts after first non-P/N parse


def merged_wd2wk_path(merged_root: str, run_dir: str, modality: str) -> str:
    return _merged_wd2wk_from_common(run_dir, modality, merged_root=merged_root)


def resolve_pair_cache_path(category: str, dtype: str) -> str:
    """Shared Qwen3-14B pair-cache path (same tree as compare annotate)."""
    dt = (dtype or "").strip()
    if dt not in _DATA_TYPES:
        raise ValueError(f"unsupported dtype={dtype!r}")
    return _resolve_shared_pair_cache_path(category, dt)


def _load_yaml_llm_cfg(config_path: str) -> Dict[str, Any]:
    import yaml

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return dict(raw.get("llm_annotation") or {})


def resolve_openai_base_urls(llm_cfg: Optional[Dict[str, Any]] = None) -> List[str]:
    """Alias of ``resolve_llm_base_urls`` (``OPENAI_*`` env still accepted)."""
    return resolve_llm_base_urls(llm_cfg)


def call_llm_many_round_robin(
    clients: Sequence[Any],
    model: str,
    messages_list: List[List[Dict[str, str]]],
    *,
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    max_workers: int = 8,
) -> List[str]:
    """Concurrent chat completions with round-robin across OpenAI clients.

    GPT-family models use ``gpt_llm_client`` (strict proxy knobs); Qwen/LMDeploy
    keeps ``llm_prompt.call_llm``.
    """
    import pipeline.thresholding.llm_prompt as s5
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from gpt_llm_client import call_llm as gpt_call_llm
    from gpt_llm_client import call_llm_many as gpt_call_llm_many
    from gpt_llm_client import is_gpt_family_model

    if not messages_list:
        return []
    if not clients:
        raise ValueError("call_llm_many_round_robin: empty clients")

    use_gpt = is_gpt_family_model(model)
    if len(clients) == 1:
        if use_gpt:
            return gpt_call_llm_many(
                clients[0],
                model,
                messages_list,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                enable_thinking=enable_thinking,
                max_workers=max_workers,
            )
        return s5.call_llm_many(
            clients[0],
            model,
            messages_list,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            enable_thinking=enable_thinking,
            max_workers=max_workers,
        )

    workers = max(1, min(int(max_workers), len(messages_list)))
    results: List[Optional[str]] = [None] * len(messages_list)

    def _one(idx: int, messages: List[Dict[str, str]]) -> str:
        client = clients[idx % len(clients)]
        if use_gpt:
            return gpt_call_llm(
                client,
                model,
                messages,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                enable_thinking=enable_thinking,
            )
        return s5.call_llm(
            client,
            model,
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            enable_thinking=enable_thinking,
        )

    if workers == 1:
        return [_one(i, msgs) for i, msgs in enumerate(messages_list)]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(_one, idx, msgs): idx
            for idx, msgs in enumerate(messages_list)
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            try:
                results[idx] = fut.result()
            except Exception as exc:  # noqa: BLE001
                results[idx] = json.dumps(
                    {"label": "ERROR", "reason": str(exc), "include": [], "exclude": []}
                )
    return [r or "" for r in results]


def _probe_lmdeploy_health(base_url: str, timeout_sec: float = 3.0) -> Dict[str, Any]:
    """Best-effort HTTP probe of ``{base}/models`` for connection-error post-mortems."""
    root = (base_url or "").rstrip("/")
    if root.endswith("/v1"):
        models_url = f"{root}/models"
    else:
        models_url = f"{root}/v1/models"
    out: Dict[str, Any] = {"models_url": models_url, "ok": False}
    try:
        req = urllib.request.Request(models_url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read(2048).decode("utf-8", errors="replace")
            out["ok"] = True
            out["http_status"] = int(getattr(resp, "status", 200) or 200)
            out["body_prefix"] = body[:500]
    except Exception as exc:  # noqa: BLE001
        out["error_type"] = type(exc).__name__
        out["error"] = str(exc)
        if isinstance(exc, urllib.error.HTTPError):
            out["http_status"] = int(exc.code)
    return out


def _nvidia_smi_snapshot() -> str:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        gpus = (proc.stdout or "").strip()
        proc2 = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_gpu_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        apps = (proc2.stdout or "").strip()
        return f"gpus:\n{gpus}\napps:\n{apps or '(none / Not Found)'}"
    except Exception as exc:  # noqa: BLE001
        return f"nvidia-smi failed: {exc}"


def diagnose_lmdeploy_failure(
    exc: BaseException,
    *,
    base_url: str = "",
    base_urls: Optional[Sequence[str]] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Emit rich diagnostics when the OpenAI client loses the LMDeploy server.

    OpenAI often surfaces only ``Connection error.`` — this adds traceback,
    health probe, GPU snapshot, and pointers to server log/meta files.
    """
    _log = log_fn or (lambda msg: print(msg, flush=True))
    server_log = (
        os.environ.get("LMDEPLOY_SERVER_LOG")
        or os.path.join(_DEFAULT_SERVER_LOG_DIR, "lmdeploy_server_latest.log")
    )
    server_meta = (
        os.environ.get("LMDEPLOY_SERVER_META")
        or os.path.join(_DEFAULT_SERVER_LOG_DIR, "lmdeploy_server_latest.meta.json")
    )
    dual_meta = os.path.join(_DEFAULT_SERVER_LOG_DIR, "lmdeploy_dual_latest.meta.json")
    urls = [u for u in (list(base_urls or []) or ([base_url] if base_url else [])) if u]
    if not urls:
        urls = ["http://127.0.0.1:23333/v1"]
    health_by_url = {u: _probe_lmdeploy_health(u) for u in urls}
    health = health_by_url[urls[0]]
    gpu = _nvidia_smi_snapshot()
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    diag: Dict[str, Any] = {
        "exc_type": type(exc).__name__,
        "exc_str": str(exc),
        "exc_repr": repr(exc),
        "base_url": urls[0],
        "base_urls": urls,
        "health": health,
        "health_by_url": health_by_url,
        "server_log": server_log if os.path.isfile(server_log) else server_log,
        "server_log_exists": os.path.isfile(server_log),
        "server_meta": server_meta,
        "server_meta_exists": os.path.isfile(server_meta),
        "dual_meta": dual_meta,
        "dual_meta_exists": os.path.isfile(dual_meta),
        "gpu_snapshot": gpu,
    }
    cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
    if cause is not None:
        diag["cause_type"] = type(cause).__name__
        diag["cause_str"] = str(cause)
        diag["cause_repr"] = repr(cause)

    _log(f"ERROR diagnostics: type={diag['exc_type']} msg={diag['exc_str']!r}")
    if diag.get("cause_type"):
        _log(f"ERROR cause: type={diag['cause_type']} msg={diag['cause_str']!r}")
    _log(f"ERROR base_urls={urls}")
    for u, h in health_by_url.items():
        _log(
            f"ERROR health_probe url={u} ok={h.get('ok')} "
            f"detail={h.get('error') or h.get('http_status')}"
        )
    _log(f"ERROR server_log exists={diag['server_log_exists']} path={server_log}")
    _log(f"ERROR server_meta exists={diag['server_meta_exists']} path={server_meta}")
    _log(f"ERROR dual_meta exists={diag['dual_meta_exists']} path={dual_meta}")
    if diag["server_meta_exists"]:
        try:
            meta = json.loads(open(server_meta, encoding="utf-8").read())
            _log(
                f"ERROR server_meta pid={meta.get('pid')} exit_code={meta.get('exit_code')} "
                f"started={meta.get('started_at_utc')} exited={meta.get('exited_at_utc')}"
            )
        except Exception as meta_exc:  # noqa: BLE001
            _log(f"ERROR could not read server_meta: {meta_exc}")
    for line in gpu.splitlines() or ["(empty)"]:
        _log(f"ERROR gpu: {line}")
    _log("ERROR traceback:")
    for line in tb.rstrip().splitlines():
        _log(f"ERROR tb: {line}")
    hint = (
        "Likely LMDeploy api_server died or port unreachable. "
        f"Inspect server log: tail -n 200 {server_log} ; "
        f"meta: cat {server_meta} ; dual: cat {dual_meta}"
    )
    _log(f"ERROR hint: {hint}")
    diag["hint"] = hint
    diag["traceback"] = tb
    return diag


def _row_sig(row: Dict[str, Any]) -> Tuple[Any, ...]:
    from pipeline.thresholding.llm_annotation import _output_signature

    return _output_signature(row)


def _apply_ann(row: Dict[str, Any], ann: Dict[str, Any], wd_lin: str, wk_lin: str) -> Dict[str, Any]:
    out = dict(row)
    out.pop("wd_linearized", None)
    out.pop("wk_linearized", None)
    out["wikidata_frame_linearized"] = wd_lin
    out["wikipedia_frame_linearized"] = wk_lin
    out["llm_label"] = ann.get("label", "ERROR")
    out["llm_include"] = ann.get("include", [])
    out["llm_exclude"] = ann.get("exclude", [])
    out["llm_reason"] = ann.get("reason", "")
    return out


def _merge_existing_labels(
    rows: List[Dict[str, Any]],
    existing_path: Optional[str],
) -> List[Dict[str, Any]]:
    """Overlay llm_* fields from a previous annotated JSONL onto ``rows``."""
    if not existing_path or not os.path.isfile(existing_path):
        return rows
    by_sig: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for rec in load_jsonl(existing_path):
        lab = str(rec.get("llm_label") or "").strip()
        if lab not in ("P", "N"):
            continue
        by_sig[_row_sig(rec)] = rec
    if not by_sig:
        return rows
    out: List[Dict[str, Any]] = []
    for row in rows:
        prev = by_sig.get(_row_sig(row))
        if prev is None:
            out.append(row)
            continue
        merged = dict(row)
        for key in ("llm_label", "llm_include", "llm_exclude", "llm_reason"):
            if key in prev:
                merged[key] = prev[key]
        wd = prev.get("wikidata_frame_linearized")
        wk = prev.get("wikipedia_frame_linearized")
        if wd:
            merged["wikidata_frame_linearized"] = wd
        if wk:
            merged["wikipedia_frame_linearized"] = wk
        out.append(merged)
    return out


def _filter_min_score(rows: List[Dict[str, Any]], min_score: Optional[float]) -> List[Dict[str, Any]]:
    if min_score is None:
        return rows
    from pipeline.thresholding.prefix_rules import _retrieval_score

    thr = float(min_score)
    return [r for r in rows if _retrieval_score(r) >= thr]


class LmdeployAnnotator:
    """Thin OpenAI-compatible client + pair-cache for Qwen3-14B.

    Cache: load shared pair-cache once per category; skip API on usable P/N;
    on miss, call LLM once per unique key then ``append_pair_cache``.
    Never write annotation_failed into the shared cache.
    """

    def __init__(
        self,
        *,
        config_path: str,
        llm_model: str,
        data_type: str,
        batch_size: int,
        batch_concurrency: int,
        pair_cache_root: Optional[str] = None,
    ) -> None:
        self.data_type = data_type
        self.llm_model = llm_model
        self.batch_size = max(1, int(batch_size))
        self.batch_concurrency = max(1, int(batch_concurrency))
        self.pair_cache_root = pair_cache_root
        self.llm_cfg = _load_yaml_llm_cfg(config_path) if os.path.isfile(config_path) else {}
        raw_tokens = int(self.llm_cfg.get("max_new_tokens") or _MIN_MAX_NEW_TOKENS)
        self.max_new_tokens = max(raw_tokens, _MIN_MAX_NEW_TOKENS)
        self.enable_thinking = bool(self.llm_cfg.get("enable_thinking", False))
        self._caches: Dict[str, Dict[Tuple[str, str, str, str], Dict[str, Any]]] = {}
        self._cache_paths: Dict[str, str] = {}
        self.n_cache_hit = 0
        self.n_llm_calls = 0
        self.n_cache_writes = 0
        self.n_cache_skipped_poison = 0
        self.n_parse_retries = 0
        self.n_final_error = 0
        self.client = None
        self.clients: List[Any] = []
        self.base_urls = resolve_openai_base_urls(self.llm_cfg)
        self.base_url = self.base_urls[0]
        from openai import OpenAI

        api_key = resolve_llm_api_key(self.llm_cfg) or "EMPTY"
        self.clients = [
            OpenAI(api_key=api_key, base_url=url) for url in self.base_urls
        ]
        self.client = self.clients[0]

    def _cache_file_for(self, category: str) -> str:
        cat = (category or "").strip() or "player"
        if self.pair_cache_root:
            return str(
                ensure_cache_file(
                    pair_cache_path(self.pair_cache_root, cat, self.data_type)
                )
            )
        return resolve_pair_cache_path(cat, self.data_type)

    def _ensure_cache(self, category: str) -> Tuple[str, Dict[Tuple[str, str, str, str], Dict[str, Any]]]:
        cat = (category or "").strip() or "player"
        if cat not in self._caches:
            path = self._cache_file_for(cat)
            self._cache_paths[cat] = path
            self._caches[cat] = load_pair_cache_filtered(path, self.llm_model)
            print(
                f"Loaded {len(self._caches[cat])} usable cache keys from {path} "
                f"(category={cat}, llm_model={self.llm_model})",
                flush=True,
            )
        return self._cache_paths[cat], self._caches[cat]

    def _remember_and_persist(
        self,
        *,
        cat: str,
        cache_path: str,
        key: Tuple[str, str, str, str],
        wd_lin: str,
        wk_lin: str,
        prompt_suite: str,
        ann: Dict[str, Any],
    ) -> None:
        """Update in-memory map + append JSONL like llm_annotation (skip junk)."""
        import pipeline.thresholding.llm_prompt as s5

        label = str(ann.get("label") or "").strip()
        if label not in ("P", "N"):
            self.n_cache_skipped_poison += 1
            return

        payload = {
            "label": label,
            "reason": ann.get("reason", ""),
            "include": list(ann.get("include") or []),
            "exclude": list(ann.get("exclude") or []),
        }

        if not _ann_is_usable(ann):
            self.n_cache_skipped_poison += 1
            return

        pair_cache = self._caches[cat]
        pair_cache[key] = payload
        s5.append_pair_cache(
            cache_path,
            wd_lin,
            wk_lin,
            label,
            ann.get("reason", ""),
            prompt_suite=prompt_suite,
            llm_model=self.llm_model,
            include=list(ann.get("include") or []),
            exclude=list(ann.get("exclude") or []),
        )
        self.n_cache_writes += 1

    def annotate_rows(self, rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Annotate a batch; return rows with llm_* fields (skips ERROR)."""
        import pipeline.thresholding.llm_prompt as s5
        from pipeline.thresholding.llm_annotation import (
            build_messages_for_datatype,
            get_qualifier_included,
            get_template_from_qualifier_included,
            get_wd_linearized,
            get_wk_linearized,
            _subject_hint_from_row,
        )

        if not rows:
            return []

        prepared: List[Dict[str, Any]] = []
        for row in rows:
            cat = str(row.get("subject_category") or "").strip() or "player"
            cache_path, pair_cache = self._ensure_cache(cat)
            wd_lin = get_wd_linearized(row)
            wk_lin = get_wk_linearized(row)
            relation = str(row.get("relation") or "").strip()
            template = get_template_from_qualifier_included(
                relation, get_qualifier_included(row)
            )
            messages, prompt_suite = build_messages_for_datatype(
                data_type=self.data_type,
                relation=relation,
                wd_linearized=wd_lin,
                wk_linearized=wk_lin,
                subject=_subject_hint_from_row(row),
                template=template,
            )
            key = s5._pair_cache_key(wd_lin, wk_lin, prompt_suite, self.llm_model)
            hit = pair_cache.get(key)
            if hit is not None and not _ann_is_usable(hit):
                hit = None
            prepared.append(
                {
                    "row": row,
                    "cat": cat,
                    "cache_path": cache_path,
                    "wd_lin": wd_lin,
                    "wk_lin": wk_lin,
                    "messages": messages,
                    "prompt_suite": prompt_suite,
                    "key": key,
                    "hit": hit,
                }
            )

        # Deduplicate LLM work by cache key (llm_annotation updates cache between rows;
        # we batch, so unique-key map avoids N calls for the same pair).
        unique_miss: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
        for item in prepared:
            if item["hit"] is not None:
                continue
            if item["key"] not in unique_miss:
                unique_miss[item["key"]] = item

        raw_by_key: Dict[Tuple[str, str, str, str], str] = {}
        ann_by_key: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
        if unique_miss:
            keys_order = list(unique_miss.keys())
            assert self.clients
            pending_keys = list(keys_order)
            attempt = 0
            while pending_keys and attempt <= _PARSE_RETRIES:
                if attempt > 0:
                    self.n_parse_retries += len(pending_keys)
                msgs = [unique_miss[k]["messages"] for k in pending_keys]
                try:
                    raws = call_llm_many_round_robin(
                        self.clients,
                        self.llm_model,
                        msgs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        enable_thinking=self.enable_thinking,
                        max_workers=self.batch_concurrency,
                    )
                except Exception as exc:  # noqa: BLE001
                    diagnose_lmdeploy_failure(
                        exc,
                        base_url=self.base_url,
                        base_urls=self.base_urls,
                    )
                    raise
                still_bad: List[Tuple[str, str, str, str]] = []
                for i, key in enumerate(pending_keys):
                    raw = raws[i] if i < len(raws) else ""
                    raw_by_key[key] = raw or ""
                    ann = parse_qwen_label(raw_by_key[key])
                    ann_by_key[key] = ann
                    if not label_is_pn(ann):
                        still_bad.append(key)
                self.n_llm_calls += len(pending_keys)
                pending_keys = still_bad
                attempt += 1
            self.n_final_error += sum(
                1 for k in keys_order if not label_is_pn(ann_by_key.get(k, {}))
            )

            # Persist each unique miss once (like llm_annotation flush).
            for key in keys_order:
                item = unique_miss[key]
                ann = ann_by_key.get(key) or parse_qwen_label(raw_by_key.get(key, ""))
                if _ann_is_usable(ann):
                    self._remember_and_persist(
                        cat=item["cat"],
                        cache_path=item["cache_path"],
                        key=key,
                        wd_lin=item["wd_lin"],
                        wk_lin=item["wk_lin"],
                        prompt_suite=item["prompt_suite"],
                        ann=ann,
                    )
                # Stash parsed ann for apply below
                unique_miss[key]["parsed_ann"] = ann

        out: List[Dict[str, Any]] = []
        for item in prepared:
            if item["hit"] is not None:
                ann = dict(item["hit"])
                self.n_cache_hit += 1
            else:
                # Prefer freshly parsed unique-miss ann; fall back to in-memory cache
                miss_item = unique_miss.get(item["key"])
                if miss_item and "parsed_ann" in miss_item:
                    ann = dict(miss_item["parsed_ann"])
                else:
                    cached = self._caches.get(item["cat"], {}).get(item["key"])
                    if cached is None:
                        continue
                    ann = dict(cached)
                    self.n_cache_hit += 1

            if ann.get("label") not in ("P", "N"):
                continue
            out.append(_apply_ann(item["row"], ann, item["wd_lin"], item["wk_lin"]))
        return out


def annotate_relation_until_deepest(
    rows: List[Dict[str, Any]],
    *,
    annotator: LmdeployAnnotator,
    threshold: float,
    recompute_only: bool = False,
    on_batch: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Score-sort ``rows``, annotate until deepest bound for ``threshold``.

    ``on_batch(state, *, n_llm_batches, n_new_labels, batch_rows, wall_sec)`` is
    called after each LLM batch so callers can log / flush progress mid-relation.
    """
    sorted_rows = sort_rows_by_score(list(rows))
    n_llm_batches = 0
    n_new_labels = 0
    t0 = time.time()

    while True:
        state = certify_deepest_state(sorted_rows, threshold)
        if state["bound_certified"] or recompute_only:
            break
        j = int(state["n_annotated"])
        batch = sorted_rows[j : j + annotator.batch_size]
        if not batch:
            break
        labeled = annotator.annotate_rows(batch)
        by_sig = {_row_sig(r): r for r in labeled}
        batch_updated: List[Dict[str, Any]] = []
        for idx in range(j, j + len(batch)):
            sig = _row_sig(sorted_rows[idx])
            if sig in by_sig:
                sorted_rows[idx] = by_sig[sig]
                n_new_labels += 1
                batch_updated.append(sorted_rows[idx])
        # If a row failed (ERROR), leave unlabeled — avoid infinite loop
        if leading_labeled_count(sorted_rows) == j:
            # force-mark failures as N so progress continues
            for idx in range(j, j + len(batch)):
                if str(sorted_rows[idx].get("llm_label") or "").strip() not in ("P", "N"):
                    fail = dict(sorted_rows[idx])
                    fail["llm_label"] = "N"
                    fail["llm_reason"] = fail.get("llm_reason") or "annotation_failed"
                    fail["llm_include"] = []
                    fail["llm_exclude"] = []
                    sorted_rows[idx] = fail
                    n_new_labels += 1
                    batch_updated.append(sorted_rows[idx])
        n_llm_batches += 1
        state_after = certify_deepest_state(sorted_rows, threshold)
        if on_batch is not None:
            on_batch(
                state_after,
                n_llm_batches=n_llm_batches,
                n_new_labels=n_new_labels,
                batch_rows=batch_updated,
                wall_sec=round(time.time() - t0, 3),
            )

    final = certify_deepest_state(sorted_rows, threshold)
    final["n_llm_batches"] = n_llm_batches
    final["n_new_labels"] = n_new_labels
    final["wall_sec"] = round(time.time() - t0, 3)
    gname = relation_name(sorted_rows[0]) if sorted_rows else ""
    final["relation"] = gname  # compat
    final["group"] = gname
    final["T_ann"] = float(threshold)
    return sorted_rows, final


def _prev_group_meta(prev: Dict[str, Any]) -> Dict[str, Any]:
    """Prefer ``per_group``; fall back to ``per_relation`` for older reports."""
    pg = prev.get("per_group")
    if isinstance(pg, dict) and pg:
        return pg
    pr = prev.get("per_relation")
    return pr if isinstance(pr, dict) else {}


def run_modality(
    *,
    input_path: str,
    output_path: str,
    report_path: str,
    data_type: str,
    threshold: float,
    annotator: LmdeployAnnotator,
    min_score: Optional[float],
    limit_relations: int,
    resume: bool,
    recompute_only: bool,
    progress_path: Optional[str] = None,
    log_path: Optional[str] = None,
    run_dir: str = "",
    cutoff_scope: str = "relation",
    categories: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    def _log(msg: str) -> None:
        print(msg, flush=True)
        if log_path:
            try:
                append_log_line(log_path, msg)
            except Exception as exc:  # noqa: BLE001
                print(f"WARN: log write failed: {exc}", flush=True)

    scope = normalize_cutoff_scope(cutoff_scope)
    _log(
        f"START modality={data_type} cutoff_scope={scope} threshold={threshold} "
        f"resume={resume} recompute_only={recompute_only} input={input_path}"
    )
    rows = load_jsonl(input_path)
    if categories:
        before = len(rows)
        rows = filter_rows_by_subject_category(rows, categories)
        _log(f"FILTER categories={list(categories)} rows={before}->{len(rows)}")
    _log(f"LOADED rows={len(rows)} from input")
    rows = _filter_min_score(rows, min_score)
    if resume or recompute_only:
        rows = _merge_existing_labels(rows, output_path)
        _log(f"MERGED existing labels from {output_path}")

    by_group = group_rows(rows, scope, data_type=data_type)
    group_names = sorted(by_group.keys())
    if limit_relations and limit_relations > 0:
        group_names = group_names[: int(limit_relations)]
    _log(
        f"GROUPS scope={scope} to process={len(group_names)} "
        f"(of {len(by_group)} total)"
    )

    # Fresh run truncates output; resume keeps file and skips certified groups.
    already_done: set = set()
    if resume and os.path.isfile(report_path):
        try:
            prev = json.loads(open(report_path, encoding="utf-8").read())
            prev_scope = str(prev.get("cutoff_scope") or "").strip()
            if prev_scope and normalize_cutoff_scope(prev_scope) != scope:
                _log(
                    f"WARN: previous report cutoff_scope={prev_scope!r} != {scope!r}; "
                    "not skipping groups (labels still merged)"
                )
            else:
                for gname, meta in _prev_group_meta(prev).items():
                    if meta.get("bound_certified"):
                        already_done.add(gname)
                _log(f"RESUME skip certified groups={len(already_done)}")
        except Exception as exc:  # noqa: BLE001
            _log(f"WARN: could not load previous report: {exc}")
    if not resume:
        truncate_file(output_path)
        _log(f"TRUNCATED output {output_path}")
    elif not os.path.isfile(output_path):
        truncate_file(output_path)

    def _emit_progress(
        *,
        status: str,
        done: int,
        current: str = "",
        per_group: Optional[Dict[str, Any]] = None,
        error: str = "",
    ) -> None:
        if not progress_path:
            return
        pg = per_group or {}
        snap = build_progress_snapshot(
            status=status,
            threshold=threshold,
            data_type=data_type,
            run_dir=run_dir,
            n_relations_done=done,
            n_relations_total=len(group_names),
            current_relation=current,
            n_annotated_total=sum(int(m.get("n_annotated") or 0) for m in pg.values()),
            n_certified_relations=sum(1 for m in pg.values() if m.get("bound_certified")),
            per_relation=pg,
            error=error,
            log_path=log_path or "",
            output_path=output_path,
        )
        snap["cutoff_scope"] = scope
        snap["n_groups_done"] = done
        snap["n_groups_total"] = len(group_names)
        snap["per_group"] = pg
        try:
            write_progress_atomic(progress_path, snap)
        except Exception as exc:  # noqa: BLE001
            _log(f"WARN: progress.json write failed: {exc}")

    def _write_report(per_group: Dict[str, Any], *, status_note: str = "") -> Dict[str, Any]:
        n_cert = sum(1 for m in per_group.values() if m.get("bound_certified"))
        report: Dict[str, Any] = {
            "input": input_path,
            "output": output_path,
            "log": log_path,
            "data_type": data_type,
            "cutoff_scope": scope,
            "threshold": float(threshold),
            "n_groups": len(per_group),
            "n_relations": len(per_group),  # compat
            "n_rows_out": sum(int(m.get("n_total") or 0) for m in per_group.values()),
            "n_annotated_total": sum(int(m.get("n_annotated") or 0) for m in per_group.values()),
            "n_certified_groups": n_cert,
            "n_certified_relations": n_cert,  # compat
            "per_group": per_group,
            "recompute_only": bool(recompute_only),
            "resume": bool(resume),
            "status_note": status_note,
        }
        if scope == "relation":
            report["per_relation"] = per_group
        write_json(report, report_path)
        return report

    out_rows: List[Dict[str, Any]] = []
    per_group: Dict[str, Dict[str, Any]] = {}
    if already_done and os.path.isfile(report_path):
        try:
            prev = json.loads(open(report_path, encoding="utf-8").read())
            prev_meta = _prev_group_meta(prev)
            for gname in already_done:
                if gname in prev_meta:
                    per_group[gname] = prev_meta[gname]
        except Exception:
            pass

    _emit_progress(status="running", done=len(already_done), current="", per_group=per_group)
    _log(f"PROGRESS running 0/{len(group_names)} (already_done={len(already_done)})")
    try:
        for idx, gname in enumerate(group_names):
            if gname in already_done:
                _log(f"SKIP [{data_type}] {gname} (resume certified)")
                _emit_progress(
                    status="running",
                    done=idx + 1,
                    current=gname,
                    per_group=per_group,
                )
                continue
            _emit_progress(
                status="running",
                done=idx,
                current=gname,
                per_group=per_group,
            )
            _log(f"BEGIN [{data_type}] group={gname} n={len(by_group[gname])}")

            def _on_batch(
                state: Dict[str, Any],
                *,
                n_llm_batches: int,
                n_new_labels: int,
                batch_rows: List[Dict[str, Any]],
                wall_sec: float,
                _gname: str = gname,
            ) -> None:
                if batch_rows:
                    append_jsonl_rows(output_path, batch_rows)
                n_ann = int(state.get("n_annotated") or 0)
                n_tot = int(state.get("n_total") or len(by_group[_gname]))
                bound = state.get("max_possible_precision")
                bound_s = f"{float(bound):.4f}" if bound is not None else "n/a"
                _log(
                    f"BATCH [{data_type}] {_gname}: annotated={n_ann}/{n_tot} "
                    f"bound={bound_s} certified={bool(state.get('bound_certified'))} "
                    f"batches={n_llm_batches} new_labels={n_new_labels} "
                    f"batch_rows={len(batch_rows)} wall_sec={wall_sec}"
                )
                live_meta = dict(state)
                live_meta["n_llm_batches"] = n_llm_batches
                live_meta["n_new_labels"] = n_new_labels
                live_meta["wall_sec"] = wall_sec
                live_meta["group"] = _gname
                live_meta["relation"] = _gname
                live_meta["T_ann"] = float(threshold)
                live_meta["incomplete"] = True
                snap_pg = dict(per_group)
                snap_pg[_gname] = live_meta
                _emit_progress(
                    status="running",
                    done=idx,
                    current=_gname,
                    per_group=snap_pg,
                )

            annotated, meta = annotate_relation_until_deepest(
                by_group[gname],
                annotator=annotator,
                threshold=threshold,
                recompute_only=recompute_only,
                on_batch=None if recompute_only else _on_batch,
            )
            meta["group"] = gname
            meta["relation"] = gname
            unlabeled_tail = [
                r
                for r in annotated
                if str(r.get("llm_label") or "").strip() not in ("P", "N")
            ]
            n_appended_tail = append_jsonl_rows(output_path, unlabeled_tail) if not recompute_only else 0
            if recompute_only:
                n_appended = append_jsonl_rows(output_path, annotated)
            else:
                n_appended = int(meta.get("n_new_labels") or 0) + n_appended_tail
            out_rows.extend(annotated)
            per_group[gname] = meta
            msg = (
                f"DONE [{data_type}] {gname}: annotated={meta['n_annotated']}/{meta['n_total']} "
                f"k*={meta['k_star']} certified={meta['bound_certified']} "
                f"new={meta['n_new_labels']} appended≈{n_appended} unlabeled_tail={n_appended_tail} "
                f"cache_hits={annotator.n_cache_hit} llm_calls={annotator.n_llm_calls} "
                f"cache_writes={annotator.n_cache_writes}"
            )
            _log(msg)
            _write_report(per_group, status_note=f"after {gname}")
            _emit_progress(
                status="running",
                done=idx + 1,
                current=gname,
                per_group=per_group,
            )
    except Exception as exc:  # noqa: BLE001
        _log(f"ERROR [{data_type}] {exc}")
        try:
            diagnose_lmdeploy_failure(
                exc,
                base_url=getattr(annotator, "base_url", "") or "http://127.0.0.1:23333/v1",
                base_urls=list(getattr(annotator, "base_urls", None) or []),
                log_fn=_log,
            )
        except Exception as diag_exc:  # noqa: BLE001
            _log(f"ERROR diagnostics failed: {diag_exc}")
        _emit_progress(
            status="error",
            done=len(per_group),
            current="",
            per_group=per_group,
            error=str(exc),
        )
        _write_report(per_group, status_note=f"error: {exc}")
        raise

    # Keep remaining groups (beyond limit) unlabeled but present for resume continuity
    extra: List[Dict[str, Any]] = []
    for gname in sorted(by_group.keys()):
        if gname in per_group or gname in already_done:
            continue
        extra.extend(sort_rows_by_score(by_group[gname]))
    if extra and not resume:
        append_jsonl_rows(output_path, extra)
        out_rows.extend(extra)
        _log(f"APPENDED unlabeled leftover groups rows={len(extra)}")

    report = _write_report(per_group, status_note="done")
    report["n_rows_out"] = report.get("n_rows_out") or (len(out_rows) + len(extra))
    _emit_progress(
        status="done",
        done=len(group_names),
        current="",
        per_group=per_group,
    )
    _log(
        f"FINISHED modality={data_type} scope={scope} "
        f"annotated_total={report['n_annotated_total']} "
        f"certified={report['n_certified_groups']}/{report['n_groups']} "
        f"output={output_path} "
        f"cache_hits={annotator.n_cache_hit} llm_calls={annotator.n_llm_calls} "
        f"cache_writes={annotator.n_cache_writes} poison_skipped={annotator.n_cache_skipped_poison}"
    )
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--merged-root", default=_MERGED_ROOT_DEFAULT)
    p.add_argument("--run-dir", default=_DEFAULT_RUN_DIR)
    p.add_argument(
        "--output-dir",
        default="",
        help="Default: …/{dtype}/{cat}/{run_dir}/…/lmdeploy",
    )
    p.add_argument(
        "--category",
        choices=list(_SUBJECT_CATEGORIES),
        default=None,
        help="Single subject category for default cell output paths.",
    )
    p.add_argument(
        "--categories",
        nargs="+",
        choices=list(_SUBJECT_CATEGORIES),
        default=None,
        help="When using defaults, must be a single category.",
    )
    p.add_argument("--data-type", action="append", dest="data_types", default=None)
    p.add_argument("--data-types", nargs="+", dest="data_types_multi", default=None)
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--min-score", type=float, default=None)
    p.add_argument(
        "--cutoff-scope",
        choices=list(CUTOFF_SCOPE_CLI_CHOICES),
        default="relation",
        help=(
            "Within one data_type: relation (default, per predicate) | "
            "modality (1 cutoff/dtype) | subject / subject_modality."
        ),
    )
    p.add_argument(
        "--limit-relations",
        type=int,
        default=0,
        help="Smoke: only first N groups (sorted name). Name kept for compat.",
    )
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--batch-concurrency", type=int, default=0)
    p.add_argument("--config", default=_DEFAULT_CONFIG)
    p.add_argument("--llm-model", default=_DEFAULT_MODEL)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--recompute-only", action="store_true")
    p.add_argument("--inputs", default="", help="Comma-separated JSONL overrides")
    p.add_argument(
        "--input",
        default="",
        help="Single JSONL input (same as --inputs with one path).",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if (getattr(args, "input", "") or "").strip() and not (args.inputs or "").strip():
        args.inputs = args.input.strip()
    modalities: List[str] = []
    if args.data_types_multi:
        modalities.extend(args.data_types_multi)
    if args.data_types:
        modalities.extend(args.data_types)
    if not modalities:
        modalities = ["text"]
    for m in modalities:
        if m not in _DATA_TYPES:
            print(f"ERROR: bad data type {m!r}", file=sys.stderr)
            return 2

    out_dir = (args.output_dir or "").strip()
    if not out_dir:
        if len(modalities) != 1:
            print(
                "ERROR: default --output-dir requires a single --data-type "
                "(or pass --output-dir explicitly)",
                file=sys.stderr,
            )
            return 2
        try:
            cat = resolve_single_category_for_defaults(
                category=getattr(args, "category", None),
                categories=getattr(args, "categories", None),
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        out_dir = os.path.join(
            pipeline_output_root(
                args.run_dir, data_type=modalities[0], category=cat
            ),
            "lmdeploy",
        )
    os.makedirs(out_dir, exist_ok=True)

    llm_cfg = _load_yaml_llm_cfg(args.config) if os.path.isfile(args.config) else {}
    batch_size = int(args.batch_size or llm_cfg.get("batch_size") or 10)
    batch_concurrency = int(args.batch_concurrency or llm_cfg.get("batch_concurrency") or 8)

    input_overrides: Dict[str, str] = {}
    if args.inputs.strip():
        paths = [x.strip() for x in args.inputs.split(",") if x.strip()]
        if len(paths) == 1 and len(modalities) == 1:
            input_overrides[modalities[0]] = paths[0]
        else:
            for path in paths:
                base = os.path.basename(path).lower()
                for dt in _DATA_TYPES:
                    if f"wd2wk_{dt}" in base or base.startswith(f"{dt}_") or f"_{dt}_" in base:
                        input_overrides[dt] = path
                        break

    print(f"output-dir={out_dir} threshold={args.threshold} model={args.llm_model}")
    print(f"cutoff_scope={args.cutoff_scope}")
    print(f"llm_base_urls={resolve_llm_base_urls(llm_cfg)}")
    reports = []
    for dt in modalities:
        input_path = input_overrides.get(dt)
        if not input_path:
            cat = getattr(args, "category", None) or (
                (args.categories or [None])[0] if getattr(args, "categories", None) else None
            )
            if cat:
                input_path = thresholding_input_jsonl(
                    wikilign_root(), dt, str(cat), args.run_dir
                )
            else:
                input_path = merged_wd2wk_path(
                    args.merged_root, args.run_dir, dt
                )
        if not os.path.isfile(input_path):
            print(f"ERROR: missing input {input_path}", file=sys.stderr)
            return 1
        output_path = os.path.join(out_dir, f"{dt}_llm_annotated_qwen3-14b.jsonl")
        report_path = os.path.join(out_dir, f"{dt}_deepest_certify_report.json")
        progress_path = os.path.join(out_dir, "progress.json")
        log_path = os.path.join(out_dir, f"{dt}_annotate.log")
        annotator = LmdeployAnnotator(
            config_path=args.config,
            llm_model=args.llm_model,
            data_type=dt,
            batch_size=batch_size,
            batch_concurrency=batch_concurrency,
        )
        print(f"--- {dt}: {input_path}", flush=True)
        print(f"    log={log_path}", flush=True)
        print(f"    output={output_path} (incremental)", flush=True)
        try:
            cats = None
            if getattr(args, "category", None):
                cats = [args.category]
            elif getattr(args, "categories", None):
                cats = list(args.categories)
            report = run_modality(
                input_path=input_path,
                output_path=output_path,
                report_path=report_path,
                data_type=dt,
                threshold=float(args.threshold),
                annotator=annotator,
                min_score=args.min_score,
                limit_relations=int(args.limit_relations or 0),
                resume=bool(args.resume) or bool(args.recompute_only),
                recompute_only=bool(args.recompute_only),
                progress_path=progress_path,
                log_path=log_path,
                run_dir=str(args.run_dir),
                cutoff_scope=str(args.cutoff_scope),
                categories=cats,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR [{dt}]: {exc}", file=sys.stderr)
            write_json(
                {"modalities": reports, "error": str(exc)},
                os.path.join(out_dir, "deepest_certify_summary.json"),
            )
            return 1
        reports.append(report)
        print(
            f"  wrote {output_path} annotated_total={report['n_annotated_total']} "
            f"certified={report.get('n_certified_groups', report.get('n_certified_relations'))}/"
            f"{report.get('n_groups', report.get('n_relations'))}"
        )

    write_json({"modalities": reports}, os.path.join(out_dir, "deepest_certify_summary.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
