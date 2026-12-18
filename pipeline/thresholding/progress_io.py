#!/usr/bin/env python3
"""Helpers for LMDeploy early-stop live progress."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(obj: Any) -> Any:
    """Best-effort JSON-serializable copy (drops / stringifies odd values)."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]
    return str(obj)


def write_progress_atomic(path: str, payload: Dict[str, Any]) -> None:
    """Atomically write ``progress.json`` (tmp + replace)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    data = json_safe(dict(payload))
    data.setdefault("updated_at", utc_now_iso())
    body = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".progress_", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(body)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def append_log_line(path: str, message: str) -> None:
    """Append one timestamped line to a log file and flush."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    line = f"{utc_now_iso()} {message.rstrip()}\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def append_jsonl_rows(path: str, rows: Sequence[Dict[str, Any]]) -> int:
    """Append rows as JSONL; flush to disk. Return count written."""
    if not rows:
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
        f.flush()
        os.fsync(f.fileno())
    return n


def truncate_file(path: str) -> None:
    """Create/truncate a file (for fresh annotate runs)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    open(path, "w", encoding="utf-8").close()


def build_progress_snapshot(
    *,
    status: str,
    threshold: float,
    data_type: str,
    run_dir: str = "",
    n_relations_done: int = 0,
    n_relations_total: int = 0,
    current_relation: str = "",
    n_annotated_total: int = 0,
    n_certified_relations: int = 0,
    per_relation: Optional[Dict[str, Any]] = None,
    error: str = "",
    log_path: str = "",
    output_path: str = "",
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "status": status,
        "threshold": float(threshold),
        "data_type": data_type,
        "run_dir": run_dir,
        "n_relations_done": int(n_relations_done),
        "n_relations_total": int(n_relations_total),
        "current_relation": current_relation,
        "n_annotated_total": int(n_annotated_total),
        "n_certified_relations": int(n_certified_relations),
        "per_relation": json_safe(dict(per_relation or {})),
        "updated_at": utc_now_iso(),
    }
    if log_path:
        out["log_path"] = log_path
    if output_path:
        out["output_path"] = output_path
    if error:
        out["error"] = error
    return out
