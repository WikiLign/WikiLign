#!/usr/bin/env python3
"""
LLM-prompt helpers used by ``annotate_until_deepest.py`` (and accessors in
``llm_annotation.py``).

Provides the per-datatype P/N system prompts and ICL example sets
(``TEXT_*``, ``TABLE_*``, ``INFOBOX_*``), template / slot utilities,
``parse_llm_label_json``, Qwen/LMDeploy ``call_llm`` / ``call_llm_many``,
and append-only pair-cache I/O.

This module has no CLI: ``annotate_until_deepest.py`` is the Thresholding entry point.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[misc, assignment]

# Labels (used across the suites below):
#   P: WK fully supports WD for the relation (object + qualifiers).
#   N: WK does not support the alignment (at least one slot fails).
# Output schema: {"label": "P" | "N", "include": [...], "exclude": [...], "reason": "..."}


SYSTEM_PROMPT = """You are a fact-verification assistant. You are given:
1. A fact template containing predicates and slots (e.g. {object}, {point_in_time}, {award_received}).
2. A Wikidata fact (WD) that fills those slots with concrete values.
3. A Wikipedia passage, infobox entry, or table row (WK) about the same subject.

Your task is to determine whether WK supports the Wikidata fact.

Verification rules:

* Only verify the object and qualifiers. Do NOT verify the subject.
* A fact is "P" (supported) only if:
  * the main object is supported, AND
  * every qualifier in the Wikidata fact is supported by WK.
* A fact is "N" (not_supported) if:
  * the object is missing, contradicted, or unsupported, OR
  * at least one qualifier is missing, contradicted, or unsupported.
* Accept paraphrases, aliases, and equivalent expressions as support when the meaning is clearly the same.
* Do not assume missing information is true.
* Use only information explicitly stated or clearly implied by WK.

Output a JSON object with this exact schema:
{
  "label": "P" or "N",
  "include": [],
  "exclude": [],
  "reason": "Brief explanation of which object/qualifiers are supported or unsupported."
}

Definitions:

* "include" = list of predicates whose corresponding WD values are supported by WK.
* "exclude" = list of predicates whose corresponding WD values are missing, contradicted, or unsupported in WK.
"""

TEXT_ICL_EXAMPLES = [
    {
        "role": "user",
        "content": (
            "Template: {subject} home venue {object}\n"
            "WD: 1968 Winter Olympics, home venue, Olympic Stadium in Grenoble\n"
            "WK: 1968 Winter Olympics; Venues, Olympic Stadium (Grenoble) - opening ceremonies\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "P", '
            '"include": ["home venue"], '
            '"exclude": [], '
            '"reason": "{object}=Olympic Stadium in Grenoble confirmed."}'
        ),
    },

    {
        "role": "user",
        "content": (
            "Template: {subject} archives at {object}\n"
            "WD: Royal Leerdam Crystal, archives at, Cultural Heritage Agency of the Netherlands\n"
            "WK: Royal Leerdam Crystal Museum Boymans-van Beuningen in Rotterdam\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "N", '
            '"include": [], '
            '"exclude": ["archives at"], '
            '"reason": "{object}=Cultural Heritage Agency of the Netherlands not confirmed."}'
        ),
    },

    {
        "role": "user",
        "content": (
            "Template: {subject} award received {object} point in time {point_in_time}\n"
            "WD: Princess Catharina-Amalia, Princess of Orange, award received, Grand Cross of the Order of Isabella the Catholic, point in time, 2024\n"
            "WK: Catharina-Amalia, Princess of Orange; Titles, styles, honours and arms; Honours; Foreign, Dame Grand Cross of the Royal Order of Isabella the Catholic (GYC, 10 April 2024)\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "P", '
            '"include": ["award received", "point in time"], '
            '"exclude": [], '
            '"reason": "{object}=Grand Cross of the Order of Isabella the Catholic confirmed, {point_in_time}=2024 confirmed."}'
        ),
    },

    {
        "role": "user",
        "content": (
            "Template: {subject} record held {object} sports discipline competed in {sports_discipline_competed_in} race time {race_time} start time {start_time} location {location}\n"
            "WD: Marcell Jacobs, record held, list of European records in athletics, sports discipline competed in, 60 metres, race time, 6.407 second, start time, 19 March 2022, location, 2022 World Athletics Indoor Championships\n"
            "WK: On 6 March 2021, Jacobs won the 60 metres European title at the 2021 European Athletics Indoor Championships held in Toruń, Poland, setting a new national record and worldwide season-best with a time of 6.47 seconds.\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "N", '
            '"include": ["sports discipline competed in"], '
            '"exclude": ["record held", "race time", "start time", "location"], '
            '"reason": "{race_time}=6.407 second not confirmed, {start_time}=19 March 2022 not confirmed, {location}=2022 World Athletics Indoor Championships not confirmed."}'
        ),
    },
]

TABLE_ICL_EXAMPLES = [
    {
        "role": "user",
        "content": (
            "Template: {subject} chairperson {object}\n"
            "WD: German Handball Association, chairperson, Bernhard Bauer\n"
            "WK: German Handball Association; Presidents, Period: 2013-; Head President: Bernhard Bauer\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "P", '
            '"include": ["chairperson"], '
            '"exclude": [], '
            '"reason": "{object}=Bernhard Bauer confirmed."}'
        ),
    },
    
    {
        "role": "user",
        "content": (
            "Template: {subject} sport {object}\n"
            "WD: Michel Platini, sport, association football\n"
            "WK: Michel Platini; Career statistics; International, National team: France; Year: 1983; Apps: 4; Goals: 1\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "N", '
            '"include": [], '
            '"exclude": ["sport"], '
            '"reason": "{object}=association football not confirmed."}'
        ),
    },
    
    {
        "role": "user",
        "content": (
            "Template: {subject} head coach {object} start time {start_time} end time {end_time}\n"
            "WD: Chuck Daly, head coach, Cleveland Cavaliers, start time, 1981, end time, 1982\n"
            "WK: Chuck Daly; Head coaching record; NBA, Team: Cleveland; Year: 1981-82; G: 41; W: 9; L: 32; WL%: .220; Finish: (fired); PG: --; PW: --; PL: --; PW-L%: --; Result: --\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "P", '
            '"include": ["head coach", "start time", "end time"], '
            '"exclude": [], '
            '"reason": "{object}=Cleveland Cavaliers confirmed, {start_time}=1981 confirmed, {end_time}=1982 confirmed."}'
        ),
    },
    
    {
        "role": "user",
        "content": (
            "Template: {subject} record held {object} race time {race_time} start time {start_time} location {location} end time {end_time} follows {follows} followed by {followed_by}\n"
            "WD: Kenenisa Bekele, record held, 5000 metres short track world record progression, race time, 769.60, start time, 20 February 2004, location, Birmingham, end time, 14 February 2025, follows, Haile Gebrselassie, followed by, Grant Fisher\n"
            "WK: Kenenisa Bekele; Statistics; Personal bests, Type: Track; Distance: 5000 m indoors; Time (min): 12:49.60; Date: 20 February 2004; Location: Birmingham, United Kingdom; Notes: WR until 14 February 2025, broken by Grant Fisher.\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "N", '
            '"include": ["record held", "race time", "start time", "location", "followed by"], '
            '"exclude": ["end time", "follows"], '
            '"reason": "{end_time}=14 February 2025 not confirmed, {follows}=Haile Gebrselassie not confirmed."}'
        ),
    },
    
    {
        "role": "user",
        "content": (
            "Template: {subject} ranking {object} point in time {point_in_time} sport {sport}\n"
            "WD: Eugenia Maniokova, ranking, 18, point in time, November 1994, sport, tennis doubles\n"
            "WK: Eugenia Maniokova; Doubles, Career record: 187-92; Career titles: 4 WTA, 20 ITF; Highest ranking: No. 18 (November 21, 1994)\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "N", '
            '"include": ["ranking", "point in time"], '
            '"exclude": ["sport"], '
            '"reason": "{sport}=tennis doubles not confirmed."}'
        ),
    },
]

INFOBOX_ICL_EXAMPLES = [
    {
        "role": "user",
        "content": (
            "Template: {subject} country for sport {object}\n"
            "WD: Ashton Eaton, country for sport, United States\n"
            "WK: Ashton Eaton; Sport, Country: United States; Sport: Track and field; Event(s): Decathlon, heptathlon; Club: Oregon Track Club; Coached by: Harry Marra\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "P", '
            '"include": ["country for sport"], '
            '"exclude": [], '
            '"reason": "{object}=United States confirmed."}'
        ),
    },

    {
        "role": "user",
        "content": (
            "Template: {subject} winner {object}\n"
            "WD: Snowboarding at the 2022 Winter Olympics – men's big air, winner, Su Yiming\n"
            "WK: Snowboarding at the 2022 Winter Olympics - Men's big air; Medalists, Medalists medal_records: medal: Gold, athlete: Su Yiming, nation: China, medal: Silver, athlete: Mons Røisland, nation: Norway, medal: Bronze, athlete: Max Parrot, nation: Canada\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "P", '
            '"include": ["winner"], '
            '"exclude": [], '
            '"reason": "{object}=Su Yiming confirmed."}'
        ),
    },
    
    {
        "role": "user",
        "content": (
            "Template: {subject} member of sports team {object} start time {start_time}\n"
            "WD: Derek Horton, member of sports team, EuroCyclingTrips, start time, 2020\n"
            "WK: Derek Horton; Professional team, 2020-: EuroCyclingTrips-CMI\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "P", '
            '"include": ["member of sports team", "start time"], '
            '"exclude": [], '
            '"reason": "{object}=EuroCyclingTrips confirmed, {start_time}=2020 confirmed."}'
        ),
    },

    {
        "role": "user",
        "content": (
            "Template: {subject} participant in {object} ranking {ranking}\n"
            "WD: Caterine Ibargüen, participant in, athletics at the 2012 Summer Olympics – women\'s triple jump, ranking, 2\n"
            "WK: Caterine Ibargüen; Sport, Country: Colombia; Sport: Athletics; Events: High jump, Long jump, Triple jump, Heptathlon; Coached by: Ubaldo Duany; Retired: 2021\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "N", '
            '"include": [], '
            '"exclude": ["participant in", "ranking"], '
            '"reason": "{object}=athletics at the 2012 Summer Olympics – women\'s triple jump not confirmed, {ranking}=2 not confirmed."}'
        ),
    },
    
    {
        "role": "user",
        "content": (
            "Template: {subject} record held {object} sports discipline competed in {sports_discipline_competed_in} race time {race_time} start time {start_time} location {location}\n"
            "WD: Sha Mahmood Noor Zahi, record held, national record, sports discipline competed in, 100 metres, race time, 10.64 second, start time, 3 August 2024, location, 2024 Summer Olympics\n"
            "WK: Sha Mahmood Noor Zahi; Achievements and titles, Personal best: 100 m: 10.64\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "N", '
            '"include": ["sports discipline competed in", "race time"], '
            '"exclude": ["start time", "location"], '
            '"reason": "{start_time}=3 August 2024 not confirmed, {location}=2024 Summer Olympics not confirmed."}'
        ),
    },
    
    {
        "role": "user",
        "content": (
            "Template: {subject} award received {object} point in time {point_in_time}\n"
            "WD: Viktor Mamatov, award received, Merited Master of Sports of the USSR, point in time, 1967\n"
            "WK: Viktor Mamatov; World Championships, Teams: 4 (1967, 1969, 1970, 1971); Medals: 6 (4 gold)\n"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"label": "N", '
            '"include": ["point in time"], '
            '"exclude": ["award received"], '
            '"reason": "{object}=Merited Master of Sports of the USSR not confirmed."}'
        ),
    },
]


def _normalize_llm_model_for_pair_cache(llm_model: str) -> str:
    """Canonical model id for pair-cache keys and cache-file slugs (alias collapse)."""
    s = (llm_model or "").strip()
    if not s:
        return ""
    sl = s.lower()
    if sl in ("gpt-5-mini-2025-08-07", "gpt-5-mini"):
        return "gpt-5-mini"
    if sl in ("qwen3.6-27b", "qwen3-6-27b", "qwen3_6-27b"):
        return "Qwen3.6-27B"
    if sl in ("qwen3-14b", "qwen/qwen3-14b"):
        return "Qwen3-14B"
    return s


def _pair_cache_key(
    wd_linearized: str,
    wk_linearized: str,
    prompt_suite: str = "",
    llm_model: str = "",
) -> Tuple[str, str, str, str]:
    return (
        wd_linearized.strip(),
        wk_linearized.strip(),
        (prompt_suite or "").strip(),
        _normalize_llm_model_for_pair_cache((llm_model or "").strip()),
    )


def _pair_fingerprint(wd_linearized: str, wk_linearized: str) -> str:
    raw = f"{wd_linearized.strip()}\n{wk_linearized.strip()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _normalize_include_exclude(val: Any) -> List[str]:
    """Coerce ``include`` / ``exclude`` from LLM JSON to a list of non-empty strings."""
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str) and val.strip():
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            return [val.strip()]
    return []


def load_pair_cache(cache_path: str, llm_model: str) -> Dict[Tuple[str, str, str, str], Dict[str, Any]]:
    """Load saved LLM labels from JSONL so identical pairs can skip the API."""
    out: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    if not cache_path or not os.path.isfile(cache_path):
        return out
    want_lm = (llm_model or "").strip()
    want_norm = _normalize_llm_model_for_pair_cache(want_lm)
    with open(cache_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            row_lm = str(rec.get("llm_model") or "").strip()
            if _normalize_llm_model_for_pair_cache(row_lm) != want_norm:
                continue
            wd = rec.get("wd_linearized") or ""
            wk = rec.get("wk_linearized") or ""
            ps = str(rec.get("prompt_suite") or rec.get("llm_prompt_suite") or "").strip()
            key = _pair_cache_key(wd, wk, ps, want_lm)
            label = rec.get("annotation") or rec.get("label") or ""
            reason = rec.get("annotation_reason") or rec.get("reason") or ""
            inc = rec.get("annotation_include", rec.get("include"))
            exc = rec.get("annotation_exclude", rec.get("exclude"))
            if label:
                out[key] = {
                    "label": label,
                    "reason": reason,
                    "include": _normalize_include_exclude(inc),
                    "exclude": _normalize_include_exclude(exc),
                }
    return out


def append_pair_cache(
    cache_path: str,
    wd_linearized: str,
    wk_linearized: str,
    label: str,
    reason: str,
    prompt_suite: str = "",
    llm_model: str = "",
    *,
    include: Optional[List[str]] = None,
    exclude: Optional[List[str]] = None,
) -> None:
    cache_dir = os.path.dirname(os.path.abspath(cache_path))
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    payload = {
        "wd_linearized": wd_linearized,
        "wk_linearized": wk_linearized,
        "pair_fingerprint": _pair_fingerprint(wd_linearized, wk_linearized),
        "prompt_suite": prompt_suite,
        "llm_model": (llm_model or "").strip(),
        "annotation": label,
        "annotation_reason": reason,
        "annotation_include": list(include or []),
        "annotation_exclude": list(exclude or []),
    }
    with open(cache_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _slot_name_from_qualifier(name: str) -> str:
    """Normalize qualifier text into a stable template slot name."""
    slot = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return slot or "qualifier"


def _template_from_wd_linearized(wd_linearized: str, relation: str = "") -> str:
    """
    Build ``Template: ...`` from linearized WD facts.

    Expected WD shape:
      subject, relation, object, qualifier_1, value_1, qualifier_2, value_2, ...
    """
    parts = [p.strip() for p in str(wd_linearized).split(",")]
    parts = [p for p in parts if p]
    if len(parts) < 3:
        rel = str(relation).strip() or "relation"
        return f"{{subject}} {rel} {{object}}"

    rel = str(relation).strip() or parts[1]
    tokens: List[str] = ["{subject}", rel, "{object}"]

    # Qualifier names appear at odd indices from 3 onward.
    for i in range(3, len(parts), 2):
        q_name = parts[i]
        if not q_name:
            continue
        tokens.extend([q_name, "{" + _slot_name_from_qualifier(q_name) + "}"])
    return " ".join(tokens)


def _strip_thinking_blocks(text: str) -> str:
    """Remove Qwen3 chain-of-thought blocks when the server ignores enable_thinking."""
    patterns = (
        r"``",
        r"<think>.*?</think>",
    )
    cleaned = text
    for pat in patterns:
        cleaned = re.sub(pat, "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def parse_llm_label_json(result_text: str) -> Dict[str, Any]:
    """
    Parse LLM JSON into ``label`` (``P`` / ``N`` / ``ERROR``), ``reason``, ``include``, ``exclude``.

    Unknown labels (including legacy ``C``) map to ``ERROR``. ``include`` / ``exclude`` are
    lists of predicate strings matching ``SYSTEM_PROMPT``.
    """
    empty: Dict[str, Any] = {"label": "ERROR", "reason": "", "include": [], "exclude": []}
    text = _strip_thinking_blocks((result_text or "").strip())
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].lstrip()
    try:
        obj = json.loads(text)
        lab = str(obj.get("label", "ERROR")).strip()
        if lab not in ("P", "N"):
            lab = "ERROR"
        return {
            "label": lab,
            "reason": str(obj.get("reason", "")).strip(),
            "include": _normalize_include_exclude(obj.get("include")),
            "exclude": _normalize_include_exclude(obj.get("exclude")),
        }
    except json.JSONDecodeError:
        label_match = re.search(r'"label"\s*:\s*"([PN])"', text)
        lab = label_match.group(1) if label_match else "ERROR"
        if lab not in ("P", "N"):
            lab = "ERROR"
        reason_match = re.search(r'"reason"\s*:\s*"(.+?)"\s*}', text, re.DOTALL)
        inc_m = re.search(r'"include"\s*:\s*(\[[^\]]*\])', text)
        exc_m = re.search(r'"exclude"\s*:\s*(\[[^\]]*\])', text)
        inc: List[str] = []
        exc: List[str] = []
        if inc_m:
            try:
                inc = _normalize_include_exclude(json.loads(inc_m.group(1)))
            except json.JSONDecodeError:
                inc = []
        if exc_m:
            try:
                exc = _normalize_include_exclude(json.loads(exc_m.group(1)))
            except json.JSONDecodeError:
                exc = []
        return {
            "label": lab,
            "reason": (reason_match.group(1) if reason_match else text[:500]),
            "include": inc,
            "exclude": exc,
        }


def call_llm(
    client: "OpenAI",
    model: str,
    messages: List[Dict[str, str]],
    *,
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 0.0,
    enable_thinking: bool = False,
) -> str:
    if OpenAI is None:
        raise RuntimeError("Install openai: pip install openai")
    create_kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_new_tokens,
        "temperature": temperature if do_sample else 0.0,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        },
    }
    response = client.chat.completions.create(**create_kwargs)
    raw = response.choices[0].message.content
    return _strip_thinking_blocks((raw or "").strip())


def call_llm_many(
    client: "OpenAI",
    model: str,
    messages_list: List[List[Dict[str, str]]],
    *,
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    max_workers: int = 8,
) -> List[str]:
    """Run chat completions concurrently so LMDeploy can batch on the server."""
    if not messages_list:
        return []
    workers = max(1, min(max_workers, len(messages_list)))

    def _one(messages: List[Dict[str, str]]) -> str:
        return call_llm(
            client,
            model,
            messages,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            enable_thinking=enable_thinking,
        )

    if workers == 1:
        return [_one(msgs) for msgs in messages_list]

    results: List[Optional[str]] = [None] * len(messages_list)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(_one, msgs): idx for idx, msgs in enumerate(messages_list)
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            try:
                results[idx] = fut.result()
            except Exception as exc:
                results[idx] = json.dumps(
                    {"label": "ERROR", "reason": str(exc), "include": [], "exclude": []}
                )
    return [r or "" for r in results]
