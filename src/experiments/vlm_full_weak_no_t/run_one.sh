#!/bin/bash
# Run one three-action experiment: VLM-Weak, VLM-Full, and Human-Full; no T.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

DATASET="${1:?Usage: bash experiments/vlm_full_weak_no_t/run_one.sh <cub200|aircraft> <seed>}"
SEED="${2:?Usage: bash experiments/vlm_full_weak_no_t/run_one.sh <cub200|aircraft> <seed>}"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/VLM_Full_Weak_NoT}"
BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:-0.02}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RESUME="${RESUME:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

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
if [[ "$COST_VLM" != "0.02" ]]; then
  echo "This protocol requires COST_VLM=0.02 (1/50) for both VLM actions, got $COST_VLM" >&2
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
VLM_FULL_PATH="$SRC_DIR/result/${ARTIFACT_SUFFIX}_predicted_full_labels.npy"

# Both VLM label sources are mandatory. Round 0 is left to run.py after the
# seed job starts and is stored only inside this seed's output directory.
for LABEL_PATH in "$VLM_WEAK_PATH" "$VLM_FULL_PATH"; do
  if [[ ! -s "$LABEL_PATH" ]]; then
    echo "Required VLM label file is missing or empty: $LABEL_PATH" >&2
    exit 1
  fi
done
if [[ "$RESUME" != "1" ]] && [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty output directory: $OUTPUT_DIR" >&2
  echo "Use RESUME=1 only when retrying this exact dataset and seed." >&2
  exit 1
fi

# PJM compute jobs do not inherit the interactive shell's active conda env.
set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
source ~/.bashrc
conda activate genkai
module load cuda
set +u

python - "$VLM_WEAK_PATH" "$VLM_FULL_PATH" "$EXPECTED_VLM_LABELS" <<'PY'
import hashlib
import sys

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


weak_path, full_path = sys.argv[1:3]
expected = int(sys.argv[3])
for label_name, path in (("VLM-Weak", weak_path), ("VLM-Full", full_path)):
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

echo "VLM-Weak + VLM-Full + Human-Full without transition correction"
echo "  dataset: $DATASET"
echo "  seed: $SEED"
echo "  VLM-Weak cost: $COST_VLM"
echo "  VLM-Full cost: $COST_VLM"
echo "  Human-Full cost: 1"
echo "  VLM-Weak actions: enabled"
echo "  VLM-Full actions: enabled"
echo "  weak and full transition matrices: disabled"
echo "  budget per acquisition round: $BUDGET"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  output directory: $OUTPUT_DIR"
echo "  Round 0: run.py will create it inside this output directory"

python run.py \
  --dataset "$DATASET" \
  --budget "$BUDGET" \
  --cost_weak "$COST_VLM" \
  --model_backbone "$MODEL_BACKBONE" \
  --lr "$LR" \
  --seed "$SEED" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  --no_transition_matrix \
  "${RESUME_ARGS[@]}"
