#!/bin/bash
# Run one VLM-Weak-only experiment with weak-label transition correction.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

DATASET="${1:?Usage: bash experiments/vlm_weak_t/run_one.sh <cub200|aircraft> <seed>}"
SEED="${2:?Usage: bash experiments/vlm_weak_t/run_one.sh <cub200|aircraft> <seed>}"
BUDGET="${BUDGET:-100}"
COST_VLM_WEAK="${COST_VLM_WEAK:-0.02}"
TRANSITION_ALPHA="${TRANSITION_ALPHA:-0.1}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RESUME="${RESUME:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

case "$TRANSITION_ALPHA" in
  0.1)
    ALPHA_TAG="alpha0p1"
    ;;
  0.0)
    ALPHA_TAG="alpha0p0"
    ;;
  *)
    echo "TRANSITION_ALPHA must be exactly 0.1 or 0.0, got $TRANSITION_ALPHA" >&2
    exit 2
    ;;
esac
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/VLM_Weak_T_${ALPHA_TAG}}"

case "$DATASET" in
  cub200)
    ARTIFACT_SUFFIX="cub"
    EXPECTED_VLM_LABELS=5994
    ;;
  aircraft)
    ARTIFACT_SUFFIX="air"
    EXPECTED_VLM_LABELS=6667
    ;;
  *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac
if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer: $SEED" >&2
  exit 2
fi
if [[ "$COST_VLM_WEAK" != "0.02" ]]; then
  echo "This protocol requires COST_VLM_WEAK=0.02 (1/50), got $COST_VLM_WEAK" >&2
  exit 2
fi
if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
  echo "RESUME must be 0 or 1: $RESUME" >&2
  exit 2
fi
if [[ "$PREFLIGHT_ONLY" != "0" && "$PREFLIGHT_ONLY" != "1" ]]; then
  echo "PREFLIGHT_ONLY must be 0 or 1: $PREFLIGHT_ONLY" >&2
  exit 2
fi

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
OUTPUT_DIR="$RESULT_ROOT/$DATASET/seed$SEED"
VLM_WEAK_PATH="$SRC_DIR/result/${ARTIFACT_SUFFIX}_predicted_weak_labels.npy"

# VLM-Weak is mandatory. Round 0 and T are deliberately left to run.py after
# this seed job starts; both are written only inside this seed's output dir.
if [[ ! -s "$VLM_WEAK_PATH" ]]; then
  echo "Required VLM-Weak label file is missing or empty: $VLM_WEAK_PATH" >&2
  exit 1
fi
if [[ "$RESUME" != "1" ]] && [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty output directory: $OUTPUT_DIR" >&2
  echo "Use RESUME=1 only when retrying this exact dataset and seed." >&2
  exit 1
fi

# Activate the intended environment before every Python preflight. PJM compute
# jobs do not inherit the interactive login shell's active conda environment.
set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
source ~/.bashrc
conda activate genkai
module load cuda
set +u

python - "$VLM_WEAK_PATH" "$EXPECTED_VLM_LABELS" "$TRANSITION_ALPHA" <<'PY'
import hashlib
import sys

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


vlm_path = sys.argv[1]
expected_vlm = int(sys.argv[2])
alpha = float(sys.argv[3])
if not 0.0 <= alpha < 1.0:
    raise ValueError(f"TRANSITION_ALPHA must be in [0, 1), got {alpha}")

vlm_labels = np.load(vlm_path, allow_pickle=True)
if vlm_labels.ndim != 1 or len(vlm_labels) != expected_vlm:
    raise ValueError(
        f"Invalid VLM-Weak labels: shape={vlm_labels.shape}; "
        f"expected ({expected_vlm},)"
    )

print(f"VLM-Weak input: {vlm_path}")
print(f"VLM-Weak count: {len(vlm_labels)}")
print(f"VLM-Weak sha256: {sha256(vlm_path)}")
print(f"Weak transition-matrix smoothing alpha: {alpha}")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Preflight completed successfully for $DATASET seed $SEED."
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

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

echo "VLM-Weak with weak transition-matrix correction"
echo "  dataset: $DATASET"
echo "  seed: $SEED"
echo "  VLM-Weak cost: $COST_VLM_WEAK"
echo "  Human-Full cost: 1"
echo "  VLM-Full actions: disabled"
echo "  weak transition matrix: enabled"
echo "  transition-matrix smoothing alpha: $TRANSITION_ALPHA"
echo "  transition variant: $ALPHA_TAG"
echo "  budget per acquisition round: $BUDGET"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  output directory: $OUTPUT_DIR"
echo "  Round 0 and T: run.py will create them inside this output directory"

python run.py \
  --dataset "$DATASET" \
  --budget "$BUDGET" \
  --cost_weak "$COST_VLM_WEAK" \
  --transition_matrix_smoothing_alpha "$TRANSITION_ALPHA" \
  --model_backbone "$MODEL_BACKBONE" \
  --lr "$LR" \
  --seed "$SEED" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  --no_ai_full \
  "${RESUME_ARGS[@]}"
