"""GPT-aware OpenAI chat completions for deepest annotate.

Mirrors nl2sql ``modules/llm_client.call_llm_like_annotation``: keep the
annotation-shaped defaults for Qwen/vLLM, but strip Qwen-only knobs for
GPT-family models on strict proxies (``chat_template_kwargs`` → HTTP 400).

``llm_prompt.call_llm`` is intentionally unused for GPT annotate; import helpers
(prompts, parse, pair-cache) from ``llm_prompt`` / ``llm_annotation`` instead.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Sequence

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[misc, assignment]

# Reasoning / GPT proxies often need headroom beyond annotation's default 128.
_DEFAULT_GPT_MAX_COMPLETION = int(
    os.environ.get("OPENAI_MAX_COMPLETION_TOKENS") or "2048"
)


def _first_nonempty(*vals: Optional[str]) -> str:
    for v in vals:
        s = str(v or "").strip()
        if s:
            return s
    return ""


def resolve_llm_api_key(cfg: Optional[Dict[str, Any]] = None) -> str:
    """WikiLign ``LLM_API_KEY`` first; ``OPENAI_API_KEY`` / YAML aliases still work."""
    cfg = cfg or {}
    return _first_nonempty(
        str(cfg.get("llm_api_key") or ""),
        str(cfg.get("openai_api_key") or ""),
        os.environ.get("LLM_API_KEY"),
        os.environ.get("OPENAI_API_KEY"),
    )


def resolve_llm_base_url(cfg: Optional[Dict[str, Any]] = None) -> str:
    """WikiLign ``LLM_BASE_URL`` first; OpenAI / LMDeploy env aliases still work."""
    cfg = cfg or {}
    return _first_nonempty(
        str(cfg.get("llm_base_url") or ""),
        str(cfg.get("openai_base_url") or ""),
        os.environ.get("LLM_BASE_URL"),
        os.environ.get("LMDEPLOY_BASE_URL"),
        os.environ.get("OPENAI_BASE_URL"),
    )


def resolve_llm_base_urls(cfg: Optional[Dict[str, Any]] = None) -> List[str]:
    """HTTP base URL(s) for the judge.

    Precedence: YAML ``llm_base_urls`` / ``openai_base_urls``, then
    ``LLM_BASE_URLS`` / ``LMDEPLOY_BASE_URLS`` / ``OPENAI_BASE_URLS``, then a
    single URL from ``resolve_llm_base_url``, then ``http://127.0.0.1:23333/v1``.
    """
    cfg = cfg or {}
    out: List[str] = []
    urls_raw = cfg.get("llm_base_urls") or cfg.get("openai_base_urls")
    if isinstance(urls_raw, (list, tuple)):
        out = [str(u).strip().rstrip("/") for u in urls_raw if str(u).strip()]
    if not out:
        env_multi = _first_nonempty(
            os.environ.get("LLM_BASE_URLS"),
            os.environ.get("LMDEPLOY_BASE_URLS"),
            os.environ.get("OPENAI_BASE_URLS"),
        )
        if env_multi:
            out = [u.strip().rstrip("/") for u in env_multi.split(",") if u.strip()]
    if not out:
        single = resolve_llm_base_url(cfg) or "http://127.0.0.1:23333/v1"
        out = [single.rstrip("/")]
    seen = set()
    uniq: List[str] = []
    for u in out:
        if u not in seen:
            seen.add(u)
            uniq.append(u)
    return uniq


def is_gpt_family_model(model: str) -> bool:
    """OpenAI GPT / o-series chat models (strict parameter set)."""
    m = (model or "").lower()
    if m.startswith(("o1", "o3", "o4")):
        return True
    if m.startswith("gpt-") or "gpt-" in m:
        return True
    return False


def resolve_openai_chat_model(model: str) -> str:
    """Canonical Chat Completions ``model`` id.

    Dated aliases like ``gpt-5-mini-2025-08-07`` share pair-cache with
    ``gpt-5-mini`` but must call the API as ``gpt-5-mini``.
    """
    m = (model or "").strip()
    sl = m.lower()
    if sl in ("gpt-5-mini-2025-08-07", "gpt-5-mini") or sl.startswith("gpt-5-mini-"):
        return "gpt-5-mini"
    return m or "gpt-5-mini"


def openai_api_profile(model: str) -> str:
    """Which Chat Completions knobs to send.

    - ``qwen_compat``: max_tokens + temperature + chat_template_kwargs
    - ``gpt_strict``: max_completion_tokens; omit temperature / Qwen extra_body
    - ``chat_compat``: max_tokens, no Qwen extra_body
    """
    m = (model or "").strip().lower()
    if not m:
        return "chat_compat"
    if m.startswith("qwen") or "qwen" in m:
        return "qwen_compat"
    if is_gpt_family_model(m):
        return "gpt_strict"
    return "chat_compat"


def _strip_thinking_blocks(text: str) -> str:
    patterns = (
        r"<think>.*?</think>",
        r"<thinking>.*?</thinking>",
    )
    cleaned = text
    for pat in patterns:
        cleaned = re.sub(pat, "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _message_text(message: Any) -> str:
    content = getattr(message, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
                continue
            if isinstance(part, dict):
                if part.get("type") in (None, "text") and part.get("text"):
                    parts.append(str(part["text"]))
                continue
            text = getattr(part, "text", None)
            if text:
                parts.append(str(text))
        joined = "".join(parts).strip()
        if joined:
            return joined
    refusal = getattr(message, "refusal", None)
    if isinstance(refusal, str) and refusal.strip():
        return refusal
    return ""


def call_llm(
    client: Any,
    model: str,
    messages: List[Dict[str, str]],
    *,
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    reasoning_effort: Optional[str] = None,
) -> str:
    """Chat Completions with profile-adapted kwargs (GPT-safe on strict proxies)."""
    if OpenAI is None:
        raise RuntimeError("Install openai: pip install openai")

    api_model = resolve_openai_chat_model(model)
    create_kwargs: Dict[str, Any] = {
        "model": api_model,
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": temperature if do_sample else 0.0,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        },
    }

    profile = openai_api_profile(api_model)
    if profile == "gpt_strict":
        create_kwargs.pop("extra_body", None)
        create_kwargs.pop("temperature", None)
        create_kwargs.pop("max_tokens", None)
        create_kwargs["max_completion_tokens"] = max(
            int(max_new_tokens), _DEFAULT_GPT_MAX_COMPLETION
        )
        effort = (reasoning_effort or os.environ.get("OPENAI_REASONING_EFFORT") or "").strip()
        if effort:
            create_kwargs["reasoning_effort"] = effort
    elif profile == "chat_compat":
        create_kwargs.pop("extra_body", None)
        if not do_sample:
            create_kwargs["temperature"] = 0.0
    # else qwen_compat: keep annotation shape

    response = client.chat.completions.create(**create_kwargs)
    choice = response.choices[0]
    raw = _message_text(choice.message)
    text = _strip_thinking_blocks((raw or "").strip())
    if text:
        return text

    finish = getattr(choice, "finish_reason", None)
    usage = getattr(response, "usage", None)
    usage_bits: List[str] = []
    if usage is not None:
        for key in (
            "completion_tokens",
            "completion_tokens_details",
            "prompt_tokens",
            "total_tokens",
        ):
            val = getattr(usage, key, None)
            if val is not None:
                usage_bits.append(f"{key}={val}")
    detail = ", ".join(
        x
        for x in (
            f"finish_reason={finish!r}" if finish is not None else "",
            "; ".join(usage_bits) if usage_bits else "",
        )
        if x
    )
    raise RuntimeError(
        "OpenAI returned empty message content"
        + (f" ({detail})" if detail else "")
        + ". For GPT/o-series, raise max_completion_tokens "
        "(reasoning tokens count against the same budget) "
        "or lower OPENAI_REASONING_EFFORT."
    )


def call_llm_many(
    client: Any,
    model: str,
    messages_list: Sequence[List[Dict[str, str]]],
    *,
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    reasoning_effort: Optional[str] = None,
    max_workers: int = 8,
) -> List[str]:
    """Concurrent ``call_llm``; per-item failures become ERROR JSON (like llm_prompt)."""
    if not messages_list:
        return []
    workers = max(1, min(int(max_workers), len(messages_list)))

    def _one(messages: List[Dict[str, str]]) -> str:
        return call_llm(
            client,
            model,
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )

    if workers == 1:
        out: List[str] = []
        for msgs in messages_list:
            try:
                out.append(_one(msgs))
            except Exception as exc:  # noqa: BLE001
                out.append(
                    json.dumps(
                        {
                            "label": "ERROR",
                            "reason": str(exc),
                            "include": [],
                            "exclude": [],
                        }
                    )
                )
        return out

    results: List[Optional[str]] = [None] * len(messages_list)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(_one, msgs): idx for idx, msgs in enumerate(messages_list)
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            try:
                results[idx] = fut.result()
            except Exception as exc:  # noqa: BLE001
                results[idx] = json.dumps(
                    {
                        "label": "ERROR",
                        "reason": str(exc),
                        "include": [],
                        "exclude": [],
                    }
                )
    return [r or "" for r in results]
