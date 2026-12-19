#!/bin/bash
# Run one CUB200 seed-0 Full2Weak experiment for the fixed B=10/B=50 sweep.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

BUDGET="${1:?Usage: bash experiments/ours_budget_sweep/run_one.sh <10|50>}"
DATASET="cub200"
SEED="0"
COST_VLM="0.02"
TRANSITION_ALPHA="0.0"
NUM_ROUNDS="6"
NUM_EPOCHS="50"
MODEL_BACKBONE="vit_b_16"
LR="3e-05"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

case "$BUDGET" in
  10|50) ;;
  *) echo "This sweep accepts only BUDGET=10 or BUDGET=50, got $BUDGET" >&2; exit 2 ;;
esac
if [[ "$PREFLIGHT_ONLY" != "0" && "$PREFLIGHT_ONLY" != "1" ]]; then
  echo "PREFLIGHT_ONLY must be 0 or 1: $PREFLIGHT_ONLY" >&2
  exit 2
fi

RESULT_ROOT="$SRC_DIR/result/Ours_B_${BUDGET}"
OUTPUT_DIR="$RESULT_ROOT/$DATASET/seed$SEED"
VLM_WEAK_PATH="$SRC_DIR/result/cub_predicted_weak_labels.npy"
VLM_FULL_PATH="$SRC_DIR/result/cub_predicted_full_labels.npy"
T_WEAK_PATH="$OUTPUT_DIR/transition_matrix_round0_cub.npy"
T_FULL_PATH="$OUTPUT_DIR/transition_matrix_full_round0_cub.npy"
T_FULL_TO_WEAK_PATH="$OUTPUT_DIR/transition_matrix_full_to_weak_round0_cub.npy"

for LABEL_PATH in "$VLM_WEAK_PATH" "$VLM_FULL_PATH"; do
  if [[ ! -s "$LABEL_PATH" ]]; then
    echo "Required VLM label file is missing or empty: $LABEL_PATH" >&2
    exit 1
  fi
done

if [[ "$PREFLIGHT_ONLY" != "1" ]] && [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty output directory: $OUTPUT_DIR" >&2
  exit 1
fi

# PJM jobs do not inherit the interactive shell's active conda environment.
set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
source ~/.bashrc
conda activate genkai
module load cuda
set +u

python - "$VLM_WEAK_PATH" "$VLM_FULL_PATH" <<'PY'
import hashlib
import sys

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


expected = 5994
for label_name, path in zip(("VLM-Weak", "VLM-Full"), sys.argv[1:]):
    labels = np.load(path, allow_pickle=True)
    if labels.ndim != 1 or len(labels) != expected:
        raise ValueError(
            f"Invalid {label_name} labels: shape={labels.shape}; expected ({expected},)"
        )
    print(f"{label_name} input: {path}")
    print(f"{label_name} count: {len(labels)}")
    print(f"{label_name} sha256: {sha256(path)}")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Preflight completed for Ours Full2Weak, CUB200 seed 0, B=$BUDGET."
  exit 0
fi

python - <<'PY'
import numpy as np
import torch

print(f"Python: {__import__('sys').executable}")
print(f"NumPy: {np.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("A CUDA GPU is required for this job.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

echo "Ours Full2Weak mapped-T experiment"
echo "  dataset: cub200"
echo "  seed: 0"
echo "  budget per acquisition round: $BUDGET"
echo "  VLM-Weak cost: $COST_VLM (1/50)"
echo "  VLM-Full cost: $COST_VLM (1/50)"
echo "  Human-Full cost: 1"
echo "  VLM-Full is mapped to weak and trains both heads"
echo "  weak losses: Human-Full CE + VLM-Weak T_weak + VLM-Full T_full_to_weak"
echo "  full losses: Human-Full CE + VLM-Full T_full"
echo "  transition-matrix smoothing alpha: $TRANSITION_ALPHA"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  output directory: $OUTPUT_DIR"
echo "  Round 0 and all matrices are created by run.py inside this seed output"

python run.py \
  --dataset "$DATASET" \
  --budget "$BUDGET" \
  --cost_weak "$COST_VLM" \
  --transition_matrix_smoothing_alpha "$TRANSITION_ALPHA" \
  --ai_full_to_weak_mode mapped_tweak \
  --model_backbone "$MODEL_BACKBONE" \
  --lr "$LR" \
  --seed "$SEED" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR"

python - \
  "$T_WEAK_PATH" 70 T_weak \
  "$T_FULL_PATH" 200 T_full \
  "$T_FULL_TO_WEAK_PATH" 70 T_full_to_weak <<'PY'
import os
import sys

import numpy as np


args = sys.argv[1:]
for offset in range(0, len(args), 3):
    path, size_text, name = args[offset:offset + 3]
    size = int(size_text)
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise FileNotFoundError(f"Required {name} was not created: {path}")
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != (size, size):
        raise ValueError(
            f"Invalid {name} shape {matrix.shape}; expected {(size, size)}: {path}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains non-finite values: {path}")
    print(f"Validated {name}: {path}, shape={matrix.shape}")
PY
