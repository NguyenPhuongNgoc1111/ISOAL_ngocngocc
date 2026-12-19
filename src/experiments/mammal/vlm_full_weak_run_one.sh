#!/bin/bash
# Run VLM-Full + VLM-Weak-only acquisition on Mammal after fixed Human-Full R0.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

VARIANT="${1:?Usage: vlm_full_weak_run_one.sh <no_t|alpha0p0|alpha0p1> <seed>}"
SEED="${2:?Usage: vlm_full_weak_run_one.sh <no_t|alpha0p0|alpha0p1> <seed>}"
BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:-0.02}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RESUME="${RESUME:-0}"
REUSE_ROUND0_ONLY="${REUSE_ROUND0_ONLY:-0}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
CONDA_ENV="${CONDA_ENV:-genkai}"

case "$VARIANT" in
  no_t)
    RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/VLM_full_VLM_weak/w_o_T}"
    USE_TRANSITION=0
    TRANSITION_ALPHA="disabled"
    ;;
  alpha0p0)
    RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/VLM_full_VLM_weak/w_T}"
    USE_TRANSITION=1
    TRANSITION_ALPHA="0.0"
    ;;
  alpha0p1)
    RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/VLM_full_VLM_weak/w_T}"
    USE_TRANSITION=1
    TRANSITION_ALPHA="0.1"
    ;;
  *)
    echo "VARIANT must be no_t, alpha0p0, or alpha0p1, got $VARIANT" >&2
    exit 2
    ;;
esac

if [[ ! "$SEED" =~ ^[0-9]+$ ]]; then
  echo "Seed must be a non-negative integer: $SEED" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" && "$BUDGET" != "500" && "$BUDGET" != "1000" ]]; then
  echo "Mammal VLM-Full+VLM-Weak supports BUDGET=100, 500, or 1000." >&2
  exit 2
fi
if [[ "$COST_VLM" != "0.02" ]]; then
  echo "Required protocol: COST_VLM=0.02 (1/50)." >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Required protocol: NUM_ROUNDS=6 and NUM_EPOCHS=50." >&2
  exit 2
fi
for flag in RESUME PREFLIGHT_ONLY REUSE_ROUND0_ONLY; do
  value="${!flag}"
  if [[ "$value" != "0" && "$value" != "1" ]]; then
    echo "$flag must be 0 or 1, got $value" >&2
    exit 2
  fi
done
if [[ "$REUSE_ROUND0_ONLY" == "1" && "$RESUME" == "1" ]]; then
  echo "REUSE_ROUND0_ONLY requires RESUME=0; this restarts training from Round 0." >&2
  exit 2
fi

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
OUTPUT_DIR="$RESULT_ROOT/mammal/cost_1_50/seed$SEED"
ROUND0_PATH="$OUTPUT_DIR/round0_full_mammal.npy"

export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT:-$HOME/LN/dataset/inat21_extracted/mammal}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT:-$SRC_DIR/result/mammal}"

if [[ ! -f "$INAT21_MAMMAL_ROOT/PREPARED.ok" ]]; then
  echo "Prepared Mammal marker is missing: $INAT21_MAMMAL_ROOT/PREPARED.ok" >&2
  exit 1
fi
if [[ "$REUSE_ROUND0_ONLY" == "1" ]]; then
  if [[ ! -f "$ROUND0_PATH" || ! -s "$ROUND0_PATH" || -L "$ROUND0_PATH" || -L "$OUTPUT_DIR" ]] || \
     [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 ! -name 'round0_full_mammal.npy' -print -quit)" ]]; then
    echo "Round-0 retry requires an output containing only round0_full_mammal.npy: $OUTPUT_DIR" >&2
    exit 1
  fi
elif [[ "$RESUME" != "1" ]] && [[ -d "$OUTPUT_DIR" ]] && \
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
  echo "Refusing to overwrite non-empty output: $OUTPUT_DIR" >&2
  exit 1
fi

# Compute nodes do not inherit an interactive conda activation.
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

# Exercise the same Python argument validation that training uses.
python experiments/isoal_vlm/run_isoal_vlm.py \
  --variant "$VARIANT" --dataset mammal --seed "$SEED" \
  --output_dir "$OUTPUT_DIR" --round0_full_path "$ROUND0_PATH" \
  --budget "$BUDGET" --cost_vlm "$COST_VLM" \
  --num_rounds "$NUM_ROUNDS" --num_epochs "$NUM_EPOCHS" \
  --model_backbone "$MODEL_BACKBONE" --lr "$LR" --validate_only

# Read-only metadata/VLM/Round-0 preflight. No image tensor or output is made.
python - "$ROUND0_PATH" "$REUSE_ROUND0_ONLY" <<'PY'
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

from loader import split_val_per_class
from mammal import load_mammal_metadata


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
) = load_mammal_metadata(use_vlm_labels=True)
idx_train, idx_val = split_val_per_class(
    train_full, n_val_per_class=2, seed=42
)
al_labels = train_full[idx_train]

assert len(train_df) == 68_917
assert len(test_df) == 2_460
assert len(idx_train) == 68_425
assert len(idx_val) == 492
assert int(np.sum(train_weak_pred[idx_train] != -1)) == 68_130
assert int(np.sum(train_full_pred[idx_train] != -1)) == 68_261

rng = np.random.default_rng(17)
round0 = np.concatenate([
    rng.choice(np.flatnonzero(al_labels == class_id), 3, replace=False)
    for class_id in range(246)
])
counts = np.bincount(al_labels[round0], minlength=246)
assert len(round0) == 738
assert np.array_equal(counts, np.full(246, 3))
if sys.argv[2] == "1":
    existing_round0 = np.load(sys.argv[1], allow_pickle=False)
    if not np.array_equal(existing_round0, round0):
        raise ValueError("Existing Round-0 indices differ from the fixed seed-17 selection.")
    print("Existing Round-0 indices verified: 738 Human-Full, selection seed 17.")

label_root = Path(os.environ["MAMMAL_LABEL_ROOT"])
expected = {
    "predict_weak_labels_family.npy": (
        "fcfbae841b5d84a8c9b26daf7f048fbb7c9a2814ec74906c2d91fd8e17fa9c7d"
    ),
    "predict_full_label_species.npy": (
        "9fb0f300b1f317e48a264905a4ae14b4411948da4fc2930857c0729212b1e5a9"
    ),
}
for name, expected_hash in expected.items():
    path = label_root / name
    actual_hash = sha256(path)
    if actual_hash != expected_hash:
        raise ValueError(
            f"Unexpected SHA256 for {path}: {actual_hash}; expected {expected_hash}"
        )
    print(f"sha256 {name}: {actual_hash}")

print("Mammal VLM-Full+VLM-Weak metadata preflight: PASS")
print("Round 0 plan: 738 fixed Human-Full, selection seed 17")
print("Acquisition after Round 0: VLM-Weak and VLM-Full only")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Preflight PASS: VLM-Full+VLM-Weak/$VARIANT/mammal/seed$SEED"
  echo "  transition matrices enabled: $USE_TRANSITION"
  echo "  transition alpha: $TRANSITION_ALPHA"
  exit 0
fi

python - <<'PY'
import numpy as np
import torch
import sys

print(f"Python: {sys.executable}")
print(f"NumPy: {np.__version__}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("A CUDA GPU is required.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

mkdir -p "$OUTPUT_DIR"
if [[ "$REUSE_ROUND0_ONLY" == "1" ]] || [[ "$RESUME" == "1" && -s "$ROUND0_PATH" ]]; then
  echo "Keeping existing Round-0 indices: $ROUND0_PATH"
else
  python - "$ROUND0_PATH" <<'PY'
import sys
from pathlib import Path

from loader import split_val_per_class
from mammal import initial_mammal, load_mammal_metadata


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
) = load_mammal_metadata(use_vlm_labels=True)
idx_train, _ = split_val_per_class(train_full, n_val_per_class=2, seed=42)
initial_mammal(
    labels_full=train_full[idx_train],
    k=3,
    seed=17,
    save_dir=str(round0_path.parent),
    index_filename=round0_path.name,
)
PY
fi

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

echo "VLM-Full + VLM-Weak Mammal protocol"
echo "  variant: $VARIANT"
echo "  seed: $SEED"
echo "  Human-Full: fixed Round 0 only (738 samples, CE on both GT heads)"
echo "  acquisition after Round 0: VLM-Weak and VLM-Full only"
echo "  VLM-Weak cost: $COST_VLM (1/50)"
echo "  VLM-Full cost: $COST_VLM (1/50)"
echo "  transition correction: $USE_TRANSITION"
echo "  transition alpha: $TRANSITION_ALPHA"
echo "  budget: $BUDGET per acquisition round"
echo "  output: $OUTPUT_DIR"

unset ROUND0_REFERENCE_PATH
python experiments/isoal_vlm/run_isoal_vlm.py \
  --variant "$VARIANT" \
  --dataset mammal \
  --seed "$SEED" \
  --output_dir "$OUTPUT_DIR" \
  --round0_full_path "$ROUND0_PATH" \
  --budget "$BUDGET" \
  --cost_vlm "$COST_VLM" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --model_backbone "$MODEL_BACKBONE" \
  --lr "$LR" \
  "${RESUME_ARGS[@]}"

python experiments/isoal_vlm/audit_run.py \
  --output_dir "$OUTPUT_DIR" \
  --dataset mammal \
  --variant "$VARIANT" \
  --num_rounds "$NUM_ROUNDS"
