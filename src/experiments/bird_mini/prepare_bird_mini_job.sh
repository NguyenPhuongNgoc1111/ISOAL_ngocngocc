#!/bin/bash
#PJM -N prep_bird
#PJM -L rscgrp=c-batch
#PJM -L gpu=1
#PJM -L elapse=24:00:00
#PJM -j

set -euo pipefail

PROJECT_ROOT="$HOME/ICIP_4/src"
SOURCE_ROOT="$PROJECT_ROOT/dataset/iNat21_mini"
OUTPUT_ROOT="$PROJECT_ROOT/dataset/inat21_extracted/bird_mini"

cd "$PROJECT_ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate genkai

python experiments/bird_mini/prepare_bird_mini.py \
  --source-root "$SOURCE_ROOT" \
  --output-root "$OUTPUT_ROOT"
