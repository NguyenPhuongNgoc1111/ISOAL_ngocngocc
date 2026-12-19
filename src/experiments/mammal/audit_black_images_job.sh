#!/bin/bash
#PJM -N audit_mam_c
#PJM -L rscgrp=c-batch
#PJM -L gpu=1
#PJM -L elapse=12:00:00
#PJM -j

set -euo pipefail

PROJECT_ROOT="$HOME/ICIP_4/src"
DATA_ROOT="$HOME/LN/dataset/inat21_extracted/mammal"
OUTPUT_ROOT="$PROJECT_ROOT/result/mammal/image_audit"

cd "$PROJECT_ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate genkai

python experiments/mammal/audit_black_images.py \
  --data-root "$DATA_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --seed 17
