#!/bin/bash
#PJM -N smoke_insect
#PJM -L rscgrp=c-batch
#PJM -L gpu=1
#PJM -L elapse=12:00:00
#PJM -j

set -euo pipefail

PROJECT_ROOT="$HOME/ICIP_4/src"
export INAT21_INSECT_MINI_ROOT="$PROJECT_ROOT/dataset/inat21_extracted/insect_mini"
export INSECT_MINI_LABEL_ROOT="$PROJECT_ROOT/result/Gemini_label/insect_mini"

cd "$PROJECT_ROOT"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate genkai

echo "Python: $(command -v python)"
python -c 'import numpy, torch, torchvision; print("NumPy:", numpy.__version__); print("PyTorch:", torch.__version__); print("TorchVision:", torchvision.__version__); print("CUDA available:", torch.cuda.is_available())'

python experiments/insect_mini/smoke_loader.py
