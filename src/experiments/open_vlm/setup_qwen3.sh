#!/bin/bash
# Install the CUB200 Qwen3-VL baseline stack in its own environment.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
QWEN3_ENV="${QWEN3_ENV:-$HOME/miniconda3/envs/icip4-qwen3-vl}"
if [[ ! -x "$QWEN3_ENV/bin/python" ]]; then
  "$HOME/miniconda3/bin/conda" create --yes --override-channels --channel conda-forge \
    --prefix "$QWEN3_ENV" python=3.12.9 pip
fi
"$QWEN3_ENV/bin/python" -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
"$QWEN3_ENV/bin/python" -m pip install -r "$SCRIPT_DIR/requirements_qwen3.txt"
"$QWEN3_ENV/bin/python" - <<'PY'
import sys, torch, transformers
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
print("QWEN3_ENVIRONMENT_PASS", sys.version.split()[0], torch.__version__, transformers.__version__)
PY
