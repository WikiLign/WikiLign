#!/usr/bin/env python3
"""Field accessors and prompt builder for WD→WK LLM labels.

Thresholding CLI is ``annotate_until_deepest`` (online deepest).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import pipeline.thresholding.llm_prompt as s5

_DT_PROMPTS: Dict[str, Tuple[str, List[Dict[str, str]]]] = {
    "text": (s5.SYSTEM_PROMPT, s5.TEXT_ICL_EXAMPLES),
    "table": (s5.SYSTEM_PROMPT, s5.TABLE_ICL_EXAMPLES),
    "infobox": (s5.SYSTEM_PROMPT, s5.INFOBOX_ICL_EXAMPLES),
}

_WD_LINEARIZED_KEYS = ("wikidata_frame_linearized", "wd_linearized")
_WK_LINEARIZED_KEYS = ("wikipedia_frame_linearized", "wk_linearized")
_WD_FRAME_ID_KEYS = ("wikidata_frame_id", "wd_frame_id")
_WK_FRAME_ID_KEYS = ("wikipedia_frame_id", "wk_frame_id")
_QUALIFIER_INCLUDED_KEYS = (
    "wikidata_frame_qualifier_included",
    "qualifier_included",
)


def _first_present(row: Dict[str, Any], keys: Tuple[str, ...], default: Any = None) -> Any:
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
    return default


def get_wd_linearized(row: Dict[str, Any]) -> str:
    return str(_first_present(row, _WD_LINEARIZED_KEYS, "") or "")


def get_wk_linearized(row: Dict[str, Any]) -> str:
    return str(_first_present(row, _WK_LINEARIZED_KEYS, "") or "")


def get_wd_frame_id(row: Dict[str, Any]) -> Any:
    return _first_present(row, _WD_FRAME_ID_KEYS)


def get_wk_frame_id(row: Dict[str, Any]) -> Any:
    return _first_present(row, _WK_FRAME_ID_KEYS)


def get_qualifier_included(row: Dict[str, Any]) -> Any:
    return _first_present(row, _QUALIFIER_INCLUDED_KEYS, [])


def _output_signature(row: Dict[str, Any]) -> Tuple[Any, ...]:
    """Stable resume id: relation × wd × wk × qualifier-included variant."""
    qi = get_qualifier_included(row)
    if isinstance(qi, list):
        qi_key: Tuple[Any, ...] = tuple(qi)
    else:
        qi_key = (str(qi),) if qi is not None else ()
    return (
        row.get("relation"),
        get_wd_frame_id(row),
        get_wk_frame_id(row),
        qi_key,
    )


def _subject_hint_from_row(row: Dict[str, Any]) -> str:
    """Optional subject/title line for the prompt."""
    for key in ("wikipedia_title", "page_title", "wk_page_title"):
        v = row.get(key)
        if v is not None and str(v).strip():
            return str(v).strip()
    wd = get_wd_linearized(row).strip()
    if wd and "," in wd:
        return wd.split(",", 1)[0].strip()
    return ""


def get_template_from_qualifier_included(relation: str, qualifier_included: Any) -> str:
    """Build template from relation + qualifier list."""
    rel = str(relation or "").strip() or "relation"
    tokens: List[str] = ["{subject}", rel, "{object}"]

    q_list: List[str] = []
    if isinstance(qualifier_included, list):
        q_list = [str(x).strip() for x in qualifier_included if str(x).strip()]
    elif qualifier_included is not None:
        raw = str(qualifier_included).strip()
        if raw:
            parsed: Any = None
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = None
            if isinstance(parsed, list):
                q_list = [str(x).strip() for x in parsed if str(x).strip()]
            else:
                q_list = [p.strip() for p in raw.split(",") if p.strip()]

    for q in q_list:
        tokens.extend([q, "{" + s5._slot_name_from_qualifier(q) + "}"])
    return " ".join(tokens)


def build_messages_for_datatype(
    *,
    data_type: str,
    relation: str,
    wd_linearized: str,
    wk_linearized: str,
    subject: str = "",
    template: str = "",
) -> Tuple[List[Dict[str, str]], str]:
    """Return (messages, prompt_suite_tag) with ``prompt_suite_tag`` = ``datatype:<dt>``."""
    dt = str(data_type).strip().lower()
    if dt not in _DT_PROMPTS:
        dt = "text"
    system, icl = _DT_PROMPTS[dt]
    messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
    messages.extend(list(icl))
    tpl = str(template or "").strip() or s5._template_from_wd_linearized(
        wd_linearized, relation=relation
    )
    parts = [
        f"Template: {tpl}\n",
        f"WD: {wd_linearized}\n",
        f"WK: {wk_linearized}\n",
    ]
    if (subject or "").strip():
        parts.append(f"Subject: {subject.strip()}\n")
    parts.append("Respond with the JSON object only.")
    messages.append({"role": "user", "content": "".join(parts)})
    return messages, f"datatype:{dt}"
