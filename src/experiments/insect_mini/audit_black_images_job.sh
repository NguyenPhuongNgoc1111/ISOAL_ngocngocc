#!/bin/bash
#PJM -N audit_insect
#PJM -L rscgrp=c-batch
#PJM -L gpu=1
#PJM -L elapse=12:00:00
#PJM -j

set -euo pipefail

PROJECT_ROOT="$HOME/ICIP_4/src"
DATA_ROOT="$PROJECT_ROOT/dataset/inat21_extracted/insect_mini"
OUTPUT_ROOT="$PROJECT_ROOT/result/insect_mini/image_audit"

cd "$PROJECT_ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate genkai

python experiments/insect_mini/audit_black_images.py \
  --data-root "$DATA_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --seed 17
