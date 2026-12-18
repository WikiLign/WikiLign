#!/usr/bin/env bash
# Start LMDeploy OpenAI-compatible server for WikiLign Thresholding (Qwen3-14B).
#
#   bash lmdeploy/run_lmdeploy_server.sh
#   BACKGROUND=1 CUDA_VISIBLE_DEVICES=1 bash lmdeploy/run_lmdeploy_server.sh
# Dual GPU (default experiment): bash lmdeploy/run_lmdeploy_dual.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIKILIGN_ROOT="${WIKILIGN_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
MODEL_PATH="${MODEL_PATH:-$WIKILIGN_ROOT/models/Qwen3-14B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3-14B}"
LMDEPLOY_CUDA="${LMDEPLOY_CUDA:-cu118}"
VENV_DIR="${VENV_DIR:-$WIKILIGN_ROOT/.venv-lmdeploy}"
TP="${TP:-1}"
HOST="${LMDEPLOY_HOST:-0.0.0.0}"
PORT="${LMDEPLOY_PORT:-23333}"
SESSION_LEN="${SESSION_LEN:-8192}"
BACKEND="${BACKEND:-turbomind}"
MODEL_FORMAT="${MODEL_FORMAT:-}"
CACHE_RATIO="${CACHE_RATIO:-0.5}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"
MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-8192}"
DTYPE="${DTYPE:-bfloat16}"
DISABLE_VISION="${DISABLE_VISION:-1}"
BACKGROUND="${BACKGROUND:-0}"
LOG_DIR="${LMDEPLOY_LOG_DIR:-$SCRIPT_DIR/logs}"

if [[ "$BACKEND" == "pytorch" ]]; then
  echo "WARN: BACKEND=pytorch can crash on some lmdeploy builds — use turbomind (default)." >&2
fi

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${LMDEPLOY_GPU:-1}"
fi

if [[ ! -f "$VENV_DIR/bin/activate" ]]; then
  echo "Missing venv: $VENV_DIR" >&2
  echo "Run: LMDEPLOY_CUDA=$LMDEPLOY_CUDA bash $SCRIPT_DIR/setup_lmdeploy_env.sh" >&2
  exit 1
fi

if [[ ! -d "$MODEL_PATH" ]] || [[ -z "$(ls -A "$MODEL_PATH" 2>/dev/null | grep -v README | grep -v '.gitkeep' || true)" ]]; then
  echo "Model not found (empty): $MODEL_PATH" >&2
  echo "Run: bash $SCRIPT_DIR/download_model.sh" >&2
  exit 1
fi

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1

ARGS=(
  serve api_server "$MODEL_PATH"
  --model-name "$SERVED_MODEL_NAME"
  --backend "$BACKEND"
  --dtype "$DTYPE"
  --server-name "$HOST"
  --server-port "$PORT"
  --session-len "$SESSION_LEN"
  --cache-max-entry-count "$CACHE_RATIO"
  --tp "$TP"
  --max-batch-size "$MAX_BATCH_SIZE"
  --max-prefill-token-num "$MAX_PREFILL_TOKENS"
)
if [[ -n "$MODEL_FORMAT" ]]; then
  ARGS+=(--model-format "$MODEL_FORMAT")
fi
if [[ "$DISABLE_VISION" == "1" ]]; then
  ARGS+=(--disable-vision-encoder)
fi

FMT_LABEL="${MODEL_FORMAT:-$DTYPE}"
STAMP="$(date -u +%Y%m%d_%H%M%S)"
SAFE_MODEL="$(echo "$SERVED_MODEL_NAME" | tr '/ ' '__')"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/lmdeploy_server_${SAFE_MODEL}_${STAMP}.log"
META_FILE="$LOG_DIR/lmdeploy_server_${SAFE_MODEL}_${STAMP}.meta.json"
PID_FILE="$LOG_DIR/lmdeploy_server_latest.pid"
LATEST_LOG="$LOG_DIR/lmdeploy_server_latest.log"
LATEST_META="$LOG_DIR/lmdeploy_server_latest.meta.json"

GPU_SNAP=""
GPU_APPS=""
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_SNAP="$(nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true)"
  GPU_APPS="$(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader 2>/dev/null || true)"
fi

CMDLINE_JSON="$(printf '%s\0' "${ARGS[@]}" | python3 -c 'import json,sys; print(json.dumps(["lmdeploy"]+[x.decode() for x in sys.stdin.buffer.read().split(b"\0") if x]))')"
python3 - <<PY
import json, os, socket
from datetime import datetime, timezone
meta = {
    "started_at_utc": datetime.now(timezone.utc).isoformat(),
    "hostname": socket.gethostname(),
    "pid": None,
    "served_model_name": "$SERVED_MODEL_NAME",
    "model_path": "$MODEL_PATH",
    "lmdeploy_cuda": "$LMDEPLOY_CUDA",
    "venv_dir": "$VENV_DIR",
    "host": "$HOST",
    "port": int("$PORT"),
    "url": "http://127.0.0.1:${PORT}/v1",
    "backend": "$BACKEND",
    "dtype": "$DTYPE",
    "tp": int("$TP"),
    "max_batch_size": int("$MAX_BATCH_SIZE"),
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    "background": "$BACKGROUND" == "1",
    "log_file": "$LOG_FILE",
    "cmdline": json.loads('''$CMDLINE_JSON'''),
}
open("$META_FILE", "w", encoding="utf-8").write(json.dumps(meta, indent=2) + "\n")
PY
ln -sfn "$(basename "$META_FILE")" "$LATEST_META"
ln -sfn "$(basename "$LOG_FILE")" "$LATEST_LOG"

{
  echo "======== LMDeploy server start $(date -u +%Y-%m-%dT%H:%M:%SZ) ========"
  echo "model=$MODEL_PATH served_name=$SERVED_MODEL_NAME"
  echo "url=http://127.0.0.1:${PORT}/v1"
  echo "backend=$BACKEND format=$FMT_LABEL tp=$TP max_batch_size=$MAX_BATCH_SIZE"
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
  echo "----- nvidia-smi -----"
  echo "$GPU_SNAP"
  echo "$GPU_APPS"
} | tee -a "$LOG_FILE"

echo "Starting LMDeploy api_server ($SERVED_MODEL_NAME)"
echo "  url=http://127.0.0.1:${PORT}/v1"
echo "  log=$LOG_FILE"
echo "  tail -f $LATEST_LOG"

_update_meta_pid() {
  local pid="$1"
  echo "$pid" >"$PID_FILE"
  python3 - <<PY
import json
from datetime import datetime, timezone
path = "$META_FILE"
meta = json.load(open(path, encoding="utf-8"))
meta["pid"] = int("$pid")
meta["pid_written_at_utc"] = datetime.now(timezone.utc).isoformat()
open(path, "w", encoding="utf-8").write(json.dumps(meta, indent=2) + "\n")
PY
}

_append_exit_footer() {
  local ec="$1"
  echo "======== LMDeploy server exit ec=$ec $(date -u +%Y-%m-%dT%H:%M:%SZ) ========" | tee -a "$LOG_FILE"
  python3 - <<PY
import json
from datetime import datetime, timezone
path = "$META_FILE"
meta = json.load(open(path, encoding="utf-8"))
meta["exited_at_utc"] = datetime.now(timezone.utc).isoformat()
meta["exit_code"] = int("$ec")
open(path, "w", encoding="utf-8").write(json.dumps(meta, indent=2) + "\n")
PY
}

if [[ "$BACKGROUND" == "1" ]]; then
  WRAP="$LOG_DIR/lmdeploy_server_wrap_${STAMP}.sh"
  cat >"$WRAP" <<WRAP
#!/usr/bin/env bash
set -uo pipefail
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
source "$VENV_DIR/bin/activate"
if command -v stdbuf >/dev/null 2>&1; then
  stdbuf -oL -eL lmdeploy $(printf '%q ' "${ARGS[@]}")
else
  lmdeploy $(printf '%q ' "${ARGS[@]}")
fi
ec=\$?
echo "======== LMDeploy server exit ec=\$ec \$(date -u +%Y-%m-%dT%H:%M:%SZ) ========" >>"$LOG_FILE"
exit \$ec
WRAP
  chmod +x "$WRAP"
  nohup "$WRAP" >>"$LOG_FILE" 2>&1 &
  SERVER_PID=$!
  _update_meta_pid "$SERVER_PID"
  echo "BACKGROUND=1: pid=$SERVER_PID  curl -sf http://127.0.0.1:${PORT}/v1/models"
  exit 0
fi

set +e
if command -v stdbuf >/dev/null 2>&1; then
  stdbuf -oL -eL lmdeploy "${ARGS[@]}" 2>&1 | tee -a "$LOG_FILE" &
else
  lmdeploy "${ARGS[@]}" 2>&1 | tee -a "$LOG_FILE" &
fi
TEE_PID=$!
sleep 1
SERVER_PID="$(pgrep -P $$ -f 'lmdeploy serve|api_server' 2>/dev/null | head -n 1 || true)"
if [[ -z "${SERVER_PID:-}" ]]; then
  SERVER_PID="$(pgrep -f "lmdeploy serve api_server.*${PORT}" 2>/dev/null | head -n 1 || echo "$TEE_PID")"
fi
_update_meta_pid "$SERVER_PID"

wait "$TEE_PID"
EC=$?
_append_exit_footer "$EC"
exit "$EC"
