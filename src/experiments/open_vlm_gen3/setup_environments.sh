#!/bin/bash
# Isolated Uchida inference environments, reusing the existing read-only torch.
set -euo pipefail
BASE_PYTHON=/home/pj25000145/ku50002315/miniconda3/envs/icip4-qwen35/bin/python
export PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
for STACK in common phi3; do
  TARGET_ENV="$HOME/.venvs/icip4-gen3-$STACK"
  if [[ ! -x "$TARGET_ENV/bin/python" ]]; then
    "$BASE_PYTHON" -m venv --system-site-packages "$TARGET_ENV"
  fi
  if [[ "$STACK" == common ]]; then
    TRANSFORMERS_VERSION=4.57.1
    TOKENIZERS_VERSION=0.22.2
  else
    TRANSFORMERS_VERSION=4.40.2
    TOKENIZERS_VERSION=0.19.1
  fi
  "$TARGET_ENV/bin/python" -m pip install \
    "transformers==$TRANSFORMERS_VERSION" "tokenizers==$TOKENIZERS_VERSION" \
    "huggingface-hub==0.36.2" "safetensors==0.7.0" "accelerate==1.12.0" \
    "numpy==2.2.6" "Pillow==11.3.0" "timm==1.0.31" \
    "einops==0.8.1" "sentencepiece==0.2.1" "protobuf==6.33.0"
  "$TARGET_ENV/bin/python" -m pip check
done
