#!/bin/bash
#PJM -N prep_mammal
#PJM -L rscgrp=b-batch
#PJM -L gpu=1
#PJM -L elapse=24:00:00
#PJM -j

set -euo pipefail

PROJECT_ROOT="$HOME/ICIP_4/src"
SOURCE_ROOT="$HOME/LN/dataset/iNAT21"
OUTPUT_ROOT="$HOME/LN/dataset/inat21_extracted/mammal"

cd "$PROJECT_ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate genkai

python experiments/mammal/prepare_mammal.py \
  --source-root "$SOURCE_ROOT" \
  --output-root "$OUTPUT_ROOT"
