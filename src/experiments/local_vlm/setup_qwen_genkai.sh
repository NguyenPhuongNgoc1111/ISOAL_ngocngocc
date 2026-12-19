#!/bin/bash
# Prepare a separate environment and optionally stage weights; never submits jobs.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
QWEN_ENV="${QWEN_ENV:-$HOME/miniconda3/envs/icip4-qwen35}"
PHASE="${1:-check}"
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/result/VLM_label/hf_cache}"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60
export TOKENIZERS_PARALLELISM=false

case "$PHASE" in
  install)
    if [[ ! -x "$QWEN_ENV/bin/python" ]]; then
      "$HOME/miniconda3/bin/conda" create --yes --override-channels --channel conda-forge \
        --prefix "$QWEN_ENV" python=3.11 pip
    fi
    "$QWEN_ENV/bin/python" -m pip install torch==2.7.1 torchvision==0.22.1 \
      --index-url https://download.pytorch.org/whl/cu118
    "$QWEN_ENV/bin/python" -m pip install -r "$SCRIPT_DIR/requirements_qwen35_genkai.txt"
    ;;
  download)
    [[ -x "$QWEN_ENV/bin/python" ]] || { echo "Run setup_qwen_genkai.sh install first." >&2; exit 1; }
    for model in qwen3_8_27b qwen3_5_9b; do
      "$QWEN_ENV/bin/python" "$SCRIPT_DIR/qwen_cub_genkai.py" --model "$model" --samples 8 --prepare-weights
    done
    ;;
  check) ;;
  *) echo "Usage: $0 {install|download|check}" >&2; exit 2 ;;
esac

[[ -x "$QWEN_ENV/bin/python" ]] || { echo "Separate Qwen environment is not installed: $QWEN_ENV" >&2; exit 1; }
"$QWEN_ENV/bin/python" - <<'PY'
import sys
import torch
import transformers
import accelerate
from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration
print("ENVIRONMENT_IMPORT_PASS", sys.version.split()[0], torch.__version__, transformers.__version__, accelerate.__version__)
PY
