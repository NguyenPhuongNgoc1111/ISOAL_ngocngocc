#!/bin/bash
# Execute exactly one ISOAL experiment: one dataset and one seed.
# This file is called by one seed element of the PJM bulk job.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

DATASET="${1:?Usage: bash experiments/isoal/run_one.sh <cub200|aircraft> <seed>}"
SEED="${2:?Usage: bash experiments/isoal/run_one.sh <cub200|aircraft> <seed>}"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/ISOAL}"
BUDGET="${BUDGET:-100}"
COST_HUMAN_WEAK="${COST_HUMAN_WEAK:-0.1}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RESUME="${RESUME:-0}"

case "$DATASET" in
  cub200) ARTIFACT_SUFFIX="cub" ;;
  aircraft) ARTIFACT_SUFFIX="air" ;;
  *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi

OUTPUT_DIR="$RESULT_ROOT/$DATASET/seed$SEED"
ROUND0_FULL_PATH="$RESULT_ROOT/$DATASET/round0_full_${ARTIFACT_SUFFIX}.npy"

if [[ "$RESUME" != "1" ]] && [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty output directory: $OUTPUT_DIR" >&2
  echo "Inspect the completed result or set RESUME=1 only to resume its own checkpoint." >&2
  exit 1
fi

set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
source ~/.bashrc
conda activate genkai
module load cuda
set +u

python - <<'PY'
import numpy as np
import torch

print(f"Python: {__import__('sys').executable}")
print(f"NumPy: {np.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("A CUDA GPU is required for this ISOAL job.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

echo "ISOAL protocol"
echo "  dataset: $DATASET"
echo "  seed: $SEED"
echo "  Human-Full cost: 1"
echo "  Human-Weak cost: $COST_HUMAN_WEAK"
echo "  budget per acquisition round: $BUDGET"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  shared Round-0 file: $ROUND0_FULL_PATH"
echo "  output directory: $OUTPUT_DIR"

python run.py \
  --dataset "$DATASET" \
  --budget "$BUDGET" \
  --cost_weak 0.1 \
  --cost_human_weak "$COST_HUMAN_WEAK" \
  --model_backbone "$MODEL_BACKBONE" \
  --lr "$LR" \
  --seed "$SEED" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  --round0_full_path "$ROUND0_FULL_PATH" \
  --no_vlm_labels \
  --no_transition_matrix \
  "${RESUME_ARGS[@]}"
