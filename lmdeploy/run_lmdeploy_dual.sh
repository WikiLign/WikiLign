#!/usr/bin/env bash
#
# Default WikiLign Qwen serve: two GPUs, one Qwen3-14B replica each (data parallel).
# Do not use TP=2 for 14B — two TP=1 replicas match the experiment setup.
#
#   bash lmdeploy/run_lmdeploy_dual.sh
#
# GPU0 → http://127.0.0.1:23333/v1
# GPU1 → http://127.0.0.1:23334/v1
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${LMDEPLOY_LOG_DIR:-$SCRIPT_DIR/logs}"
PORT0="${LMDEPLOY_PORT0:-23333}"
PORT1="${LMDEPLOY_PORT1:-23334}"
GPU0="${LMDEPLOY_GPU0:-0}"
GPU1="${LMDEPLOY_GPU1:-1}"
export LMDEPLOY_CUDA="${LMDEPLOY_CUDA:-cu118}"
export TP="${TP:-1}"
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-32}"
export CACHE_RATIO="${CACHE_RATIO:-0.7}"
export BACKGROUND=1
HEALTH_WAIT_SEC="${HEALTH_WAIT_SEC:-180}"

mkdir -p "$LOG_DIR"
DUAL_META="$LOG_DIR/lmdeploy_dual_latest.meta.json"
DUAL_PID="$LOG_DIR/lmdeploy_dual_latest.pid"

_health() {
  local port="$1"
  curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1
}

_wait_health() {
  local port="$1"
  local label="$2"
  local i=0
  echo "Waiting for $label on :${port} (up to ${HEALTH_WAIT_SEC}s)..."
  while (( i < HEALTH_WAIT_SEC )); do
    if _health "$port"; then
      echo "  OK $label http://127.0.0.1:${port}/v1"
      return 0
    fi
    sleep 2
    i=$((i + 2))
  done
  echo "ERROR: $label on :${port} did not become healthy" >&2
  return 1
}

echo "=== LMDeploy dual GPU (2× Qwen3-14B, TP=1) ==="
echo "  GPU${GPU0} → :${PORT0}   GPU${GPU1} → :${PORT1}"

CUDA_VISIBLE_DEVICES="${GPU0}" LMDEPLOY_PORT="${PORT0}" \
  bash "$SCRIPT_DIR/run_lmdeploy_server.sh"
PID0="$(cat "$LOG_DIR/lmdeploy_server_latest.pid")"
LOG0="$(readlink -f "$LOG_DIR/lmdeploy_server_latest.log" 2>/dev/null || true)"
META0="$(readlink -f "$LOG_DIR/lmdeploy_server_latest.meta.json" 2>/dev/null || true)"
_wait_health "$PORT0" "replica0/GPU${GPU0}"

CUDA_VISIBLE_DEVICES="${GPU1}" LMDEPLOY_PORT="${PORT1}" \
  bash "$SCRIPT_DIR/run_lmdeploy_server.sh"
PID1="$(cat "$LOG_DIR/lmdeploy_server_latest.pid")"
LOG1="$(readlink -f "$LOG_DIR/lmdeploy_server_latest.log" 2>/dev/null || true)"
META1="$(readlink -f "$LOG_DIR/lmdeploy_server_latest.meta.json" 2>/dev/null || true)"
_wait_health "$PORT1" "replica1/GPU${GPU1}"

python3 - <<PY
import json
from datetime import datetime, timezone
meta = {
    "started_at_utc": datetime.now(timezone.utc).isoformat(),
    "mode": "dual_gpu_dp",
    "replicas": [
        {"gpu": "${GPU0}", "port": int("${PORT0}"), "url": "http://127.0.0.1:${PORT0}/v1", "pid": int("${PID0}"), "log_file": """${LOG0}""", "meta_file": """${META0}"""},
        {"gpu": "${GPU1}", "port": int("${PORT1}"), "url": "http://127.0.0.1:${PORT1}/v1", "pid": int("${PID1}"), "log_file": """${LOG1}""", "meta_file": """${META1}"""},
    ],
    "openai_base_urls": [
        "http://127.0.0.1:${PORT0}/v1",
        "http://127.0.0.1:${PORT1}/v1",
    ],
}
open("${DUAL_META}", "w", encoding="utf-8").write(json.dumps(meta, indent=2) + "\n")
open("${DUAL_PID}", "w", encoding="utf-8").write("${PID0},${PID1}\n")
print(json.dumps(meta, indent=2))
PY

echo "Dual servers up. Stop: kill ${PID0} ${PID1}"
echo "  LLM_BASE_URLS=http://127.0.0.1:${PORT0}/v1,http://127.0.0.1:${PORT1}/v1"
