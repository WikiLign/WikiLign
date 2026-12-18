"""Parse Qwen / LLM JSON labels without private wikiqa imports."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from pipeline.thresholding.llm_prompt import parse_llm_label_json

_T = "think"
_OPEN = f"<{_T}>"
_CLOSE = f"</{_T}>"
_OPEN_ALT = f"<redacted_{_T}>"
_CLOSE_ALT = f"</redacted_{_T}>"

_THINK_PAIR = re.compile(
    re.escape(_OPEN) + r".*?" + re.escape(_CLOSE),
    flags=re.DOTALL | re.IGNORECASE,
)
_THINK_PAIR_ALT = re.compile(
    re.escape(_OPEN_ALT) + r".*?" + re.escape(_CLOSE_ALT),
    flags=re.DOTALL | re.IGNORECASE,
)
_THINK_OPEN = re.compile(
    re.escape(_OPEN) + r"|" + re.escape(_OPEN_ALT),
    flags=re.IGNORECASE,
)


def strip_thinking_robust(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    s = _THINK_PAIR.sub("", s)
    s = _THINK_PAIR_ALT.sub("", s)
    m = _THINK_OPEN.search(s)
    if m:
        s = s[: m.start()]
    return s.strip()


def extract_first_json_object(text: str) -> Optional[str]:
    s = text or ""
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def parse_qwen_label(result_text: str) -> Dict[str, Any]:
    empty: Dict[str, Any] = {
        "label": "ERROR",
        "reason": "",
        "include": [],
        "exclude": [],
    }
    cleaned = strip_thinking_robust(result_text)
    if not cleaned:
        return dict(empty)

    obj_str = extract_first_json_object(cleaned)
    candidate = obj_str if obj_str else cleaned

    ann = parse_llm_label_json(candidate)
    if str(ann.get("label") or "").strip() in ("P", "N"):
        return ann

    if candidate != cleaned:
        ann2 = parse_llm_label_json(cleaned)
        if str(ann2.get("label") or "").strip() in ("P", "N"):
            return ann2

    reason = str(ann.get("reason") or "").strip()
    if not reason:
        reason = cleaned[:200] if cleaned else "parse_failed"
    return {
        "label": "ERROR",
        "reason": reason,
        "include": list(ann.get("include") or []),
        "exclude": list(ann.get("exclude") or []),
    }


def label_is_pn(ann: Dict[str, Any]) -> bool:
    return str(ann.get("label") or "").strip() in ("P", "N")
