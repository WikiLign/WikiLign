#!/usr/bin/env bash
# Create a WikiLign-local venv with LMDeploy TurboMind.
#
#   cu118  → lmdeploy 0.10.1  (driver 535 / CUDA 12.2 OK; Qwen3-14B)
#   cu128  → lmdeploy 0.12.3  (needs driver ≥550)
#
# Usage (from WikiLign root):
#   LMDEPLOY_CUDA=cu118 bash lmdeploy/setup_lmdeploy_env.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WIKILIGN_ROOT="${WIKILIGN_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
VENV_DIR="${VENV_DIR:-$WIKILIGN_ROOT/.venv-lmdeploy}"
PY="${PY:-python3}"
LMDEPLOY_CUDA="${LMDEPLOY_CUDA:-cu118}"

if ! command -v "$PY" >/dev/null 2>&1; then
  echo "Error: python3 not found (set PY=...)." >&2
  exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
  echo "Creating venv at $VENV_DIR ..."
  "$PY" -m venv "$VENV_DIR"
else
  echo "venv already exists: $VENV_DIR"
fi

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"
pip install --upgrade pip

case "$LMDEPLOY_CUDA" in
  cu118)
    LMDEPLOY_VERSION="${LMDEPLOY_VERSION:-0.10.1}"
    TORCH_VER="${TORCH_VER:-2.5.1}"
    TORCHVISION_VER="${TORCHVISION_VER:-0.20.1}"
    TORCHAUDIO_VER="${TORCHAUDIO_VER:-2.5.1}"
    TORCH_INDEX="https://download.pytorch.org/whl/cu118"
    WHEEL_URL="https://github.com/InternLM/lmdeploy/releases/download/v${LMDEPLOY_VERSION}/lmdeploy-${LMDEPLOY_VERSION}+cu118-cp310-cp310-manylinux2014_x86_64.whl"
    echo "Stack: torch ${TORCH_VER}+cu118 + lmdeploy ${LMDEPLOY_VERSION}+cu118 (Qwen3-14B; driver 535 OK)"
    ;;
  cu128)
    LMDEPLOY_VERSION="${LMDEPLOY_VERSION:-0.12.3}"
    TORCH_VER="${TORCH_VER:-2.6.0}"
    TORCHVISION_VER="${TORCHVISION_VER:-0.21.0}"
    TORCHAUDIO_VER="${TORCHAUDIO_VER:-2.6.0}"
    TORCH_INDEX="https://download.pytorch.org/whl/cu124"
    WHEEL_URL="https://github.com/InternLM/lmdeploy/releases/download/v${LMDEPLOY_VERSION}/lmdeploy-${LMDEPLOY_VERSION}+cu128-cp310-cp310-manylinux2014_x86_64.whl"
    echo "Stack: torch ${TORCH_VER}+cu124 + lmdeploy ${LMDEPLOY_VERSION}+cu128 (needs driver ≥550)"
    echo "WARN: driver 535 may hit cudaGetDriverEntryPoint — use LMDEPLOY_CUDA=cu118."
    ;;
  *)
    echo "Unknown LMDEPLOY_CUDA=$LMDEPLOY_CUDA (use cu118 or cu128)" >&2
    exit 1
    ;;
esac

pip install "torch==${TORCH_VER}" "torchaudio==${TORCHAUDIO_VER}" "torchvision==${TORCHVISION_VER}" --index-url "$TORCH_INDEX"
pip install "$WHEEL_URL" openai huggingface_hub
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'OK')"

echo ""
echo "Installed:"
lmdeploy --version 2>&1 | tail -1 || true
echo ""
echo "Download weights:  bash $SCRIPT_DIR/download_model.sh"
echo "Start server:      bash $SCRIPT_DIR/run_lmdeploy_server.sh"
