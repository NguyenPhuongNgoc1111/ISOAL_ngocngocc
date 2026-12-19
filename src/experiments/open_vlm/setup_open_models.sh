#!/bin/bash
# Separate inference environments; no scheduler submission and no local weights.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_ENV="$HOME/miniconda3/envs/icip4-qwen35"
for STACK in legacy gemma; do
  TARGET_ENV="$HOME/.venvs/icip4-open-vlm-$STACK"
  if [[ ! -x "$TARGET_ENV/bin/python" ]]; then
    "$BASE_ENV/bin/python" -m venv --system-site-packages "$TARGET_ENV"
  fi
  if [[ "$STACK" == legacy ]]; then
    TRANSFORMERS_VERSION=4.57.1
    HUB_VERSION=0.36.2
    TOKENIZERS_VERSION=0.22.2
    SAFETENSORS_VERSION=0.7.0
  else
    TRANSFORMERS_VERSION=5.23.0
    HUB_VERSION=1.31.0
    TOKENIZERS_VERSION=0.23.3
    SAFETENSORS_VERSION=0.8.0
  fi
  PYTHONNOUSERSITE=1 "$TARGET_ENV/bin/python" -m pip install \
    "transformers==$TRANSFORMERS_VERSION" "huggingface-hub==$HUB_VERSION" \
    "tokenizers==$TOKENIZERS_VERSION" "safetensors==$SAFETENSORS_VERSION" \
    "accelerate==1.12.0" "numpy==2.2.6" "Pillow==11.3.0" \
    "timm==1.0.31" "einops==0.8.1" "sentencepiece==0.2.1"
  PYTHONNOUSERSITE=1 "$TARGET_ENV/bin/python" -m pip check
  PYTHONNOUSERSITE=1 "$TARGET_ENV/bin/python" - <<'PY'
import torch, torchvision, transformers
from transformers import AutoConfig, AutoProcessor, AutoModelForCausalLM
print("ENVIRONMENT_READY", torch.__version__, torchvision.__version__, transformers.__version__, flush=True)
PY
done
