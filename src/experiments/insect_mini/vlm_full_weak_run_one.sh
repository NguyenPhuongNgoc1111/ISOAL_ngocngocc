#!/bin/bash
# Run VLM-Full + VLM-Weak-only acquisition after fixed Human-Full Round 0.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

VARIANT="${1:?Usage: bash experiments/insect_mini/vlm_full_weak_run_one.sh <no_t|alpha0p0|alpha0p1> <seed>}"
SEED="${2:?Usage: bash experiments/insect_mini/vlm_full_weak_run_one.sh <no_t|alpha0p0|alpha0p1> <seed>}"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/B_100/insect_mini/VLM_full_VLM_weak}"
BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:-0.02}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
OPTIMIZER="${OPTIMIZER:-adam}"
LR="${LR:-3e-05}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
RESUME="${RESUME:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
CONDA_ENV="${CONDA_ENV:-genkai}"

case "$VARIANT" in
  no_t)
    VARIANT_PATH="w_o_T"
    USE_TRANSITION=0
    TRANSITION_ALPHA="disabled"
    ;;
  alpha0p0)
    VARIANT_PATH="w_T/alpha_0_0"
    USE_TRANSITION=1
    TRANSITION_ALPHA="0.0"
    ;;
  alpha0p1)
    VARIANT_PATH="w_T/alpha_0_1"
    USE_TRANSITION=1
    TRANSITION_ALPHA="0.1"
    ;;
  *)
    echo "VARIANT must be no_t, alpha0p0, or alpha0p1; got $VARIANT" >&2
    exit 2
    ;;
esac

if [[ ! "$SEED" =~ ^[012]$ ]]; then
  echo "Official Insect-mini seed must be 0, 1, or 2: $SEED" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" || "$COST_VLM" != "0.02" ]]; then
  echo "Required protocol: BUDGET=100 and COST_VLM=0.02 (1/50)." >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Required protocol: NUM_ROUNDS=6 and NUM_EPOCHS=50." >&2
  exit 2
fi
if [[ "$MODEL_BACKBONE" != "vit_b_16" || "$OPTIMIZER" != "adam" ]]; then
  echo "Required protocol: vit_b_16 with Adam." >&2
  exit 2
fi
if [[ "$LR" != "3e-05" || "$BATCH_SIZE" != "32" ]]; then
  echo "Required protocol: LR=3e-05 and BATCH_SIZE=32." >&2
  exit 2
fi
for flag in RESUME PREFLIGHT_ONLY; do
  value="${!flag}"
  if [[ "$value" != "0" && "$value" != "1" ]]; then
    echo "$flag must be 0 or 1, got $value" >&2
    exit 2
  fi
done

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
OUTPUT_DIR="$RESULT_ROOT/$VARIANT_PATH/cost_1_50/seed$SEED"
ROUND0_PATH="$OUTPUT_DIR/round0_full_insect_mini.npy"

export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT:-$SRC_DIR/dataset/inat21_extracted/insect_mini}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT:-$SRC_DIR/result/Gemini_label/insect_mini}"

if [[ ! -f "$INAT21_INSECT_MINI_ROOT/PREPARED.ok" ]]; then
  echo "Prepared Insect-mini marker is missing: $INAT21_INSECT_MINI_ROOT/PREPARED.ok" >&2
  exit 1
fi
if [[ "$PREFLIGHT_ONLY" != "1" && "$RESUME" != "1" ]] && \
   [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty output: $OUTPUT_DIR" >&2
  exit 1
fi
if [[ "$PREFLIGHT_ONLY" != "1" && "$RESUME" == "1" ]]; then
  if [[ ! -s "$OUTPUT_DIR/checkpoints/latest.pt" || ! -s "$ROUND0_PATH" ]]; then
    echo "Resume artifacts are missing: $OUTPUT_DIR" >&2
    exit 1
  fi
fi

set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
  source ~/.bashrc
fi
conda activate "$CONDA_ENV"
if type module >/dev/null 2>&1; then
  module load cuda
fi
set +u

python - <<'PY'
import hashlib
import os
from pathlib import Path

import numpy as np

from insect_mini import load_insect_mini_metadata
from loader import split_val_per_class


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


(
    _data_root,
    train_df,
    test_df,
    train_full,
    _train_weak_gt,
    train_weak_pred,
    train_full_pred,
    _test_full,
    _test_weak,
) = load_insect_mini_metadata(use_vlm_labels=True)
idx_train, idx_val = split_val_per_class(train_full, n_val_per_class=2, seed=42)
assert len(train_df) == 126_300 and len(test_df) == 25_260
assert len(idx_train) == 125_920 and len(idx_val) == 380
assert len(np.unique(train_full[idx_train])) == 190
assert int(np.sum(train_weak_pred[idx_train] != -1)) == 124_489
assert int(np.sum(train_full_pred[idx_train] != -1)) == 124_994

label_root = Path(os.environ["INSECT_MINI_LABEL_ROOT"])
expected = {
    "predict_weak_labels_order.npy": "8aaff27bcd3c16e7ad262faa05e228410bd61f7b4227f393f9d5f4e1fbc494ce",
    "predict_full_label_family.npy": "9fbaec3ee51d1b63be95d1cf28e32133cc139deaa602a6d5405c401780fce4c6",
}
for name, expected_hash in expected.items():
    actual = sha256(label_root / name)
    if actual != expected_hash:
        raise ValueError(f"Unexpected SHA-256 for {name}: {actual}")
    print(f"sha256 {name}: {actual}")

print("Insect-mini VLM-Full+VLM-Weak metadata preflight: PASS")
print("Round 0 plan: 570 fixed Human-Full, selection seed 17")
print("Acquisition after Round 0: VLM-Weak and VLM-Full only")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Preflight PASS: VLM-Full+VLM-Weak/$VARIANT/insect_mini/seed$SEED"
  echo "  transition matrices enabled: $USE_TRANSITION"
  echo "  transition alpha: $TRANSITION_ALPHA"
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
    raise SystemExit("A CUDA GPU is required.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

mkdir -p "$OUTPUT_DIR"
if [[ "$RESUME" == "1" && -s "$ROUND0_PATH" ]]; then
  echo "Resume: keeping existing Round 0: $ROUND0_PATH"
else
  python - "$ROUND0_PATH" <<'PY'
import sys
from pathlib import Path

from insect_mini import initial_insect_mini, load_insect_mini_metadata
from loader import split_val_per_class


round0_path = Path(sys.argv[1])
(
    _data_root,
    _train_df,
    _test_df,
    train_full,
    _train_weak_gt,
    _train_weak_pred,
    _train_full_pred,
    _test_full,
    _test_weak,
) = load_insect_mini_metadata(use_vlm_labels=True)
idx_train, _ = split_val_per_class(train_full, n_val_per_class=2, seed=42)
initial_insect_mini(
    labels_full=train_full[idx_train],
    k=3,
    seed=17,
    save_dir=str(round0_path.parent),
    index_filename=round0_path.name,
)
PY
fi

RESUME_ARGS=()
[[ "$RESUME" == "1" ]] && RESUME_ARGS+=(--resume)

echo "VLM-Full + VLM-Weak Insect-mini protocol"
echo "  variant: $VARIANT"
echo "  seed: $SEED"
echo "  Human-Full: fixed Round 0 only (570 samples)"
echo "  VLM-Weak cost: $COST_VLM; VLM-Full cost: $COST_VLM"
echo "  transition correction: $USE_TRANSITION"
echo "  transition alpha: $TRANSITION_ALPHA"
echo "  budget: $BUDGET per acquisition round"
echo "  output: $OUTPUT_DIR"

unset ROUND0_REFERENCE_PATH
python experiments/isoal_vlm/run_isoal_vlm_insect.py \
  --variant "$VARIANT" \
  --dataset insect_mini \
  --seed "$SEED" \
  --output_dir "$OUTPUT_DIR" \
  --round0_full_path "$ROUND0_PATH" \
  --budget "$BUDGET" \
  --cost_vlm "$COST_VLM" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --model_backbone "$MODEL_BACKBONE" \
  --optimizer "$OPTIMIZER" \
  --lr "$LR" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  "${RESUME_ARGS[@]}"

python experiments/isoal_vlm/audit_run_insect.py \
  --output_dir "$OUTPUT_DIR" \
  --dataset insect_mini \
  --variant "$VARIANT" \
  --num_rounds "$NUM_ROUNDS"
