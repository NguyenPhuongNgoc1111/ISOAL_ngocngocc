#!/bin/bash
# Run one official Ours/w_o_T Insect-mini experiment.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"

SEED="${1:?Usage: bash experiments/insect_mini/ours_w_o_t_run_one.sh <seed>}"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Ours/w_o_T}"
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

if [[ ! "$SEED" =~ ^[012]$ ]]; then
  echo "Official Insect-mini seed must be 0, 1, or 2: $SEED" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" || "$COST_VLM" != "0.02" ]]; then
  echo "Official Ours/w_o_T requires BUDGET=100 and COST_VLM=0.02." >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Official Ours/w_o_T requires NUM_ROUNDS=6 and NUM_EPOCHS=50." >&2
  exit 2
fi
if [[ "$MODEL_BACKBONE" != "vit_b_16" || "$OPTIMIZER" != "adam" ]]; then
  echo "Official Ours/w_o_T requires vit_b_16 with Adam." >&2
  exit 2
fi
if [[ "$LR" != "3e-05" || "$BATCH_SIZE" != "32" ]]; then
  echo "Official Ours/w_o_T requires LR=3e-05 and BATCH_SIZE=32." >&2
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
OUTPUT_DIR="$RESULT_ROOT/insect_mini/cost_1_50/seed$SEED"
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
  echo "Refusing to overwrite non-empty output directory: $OUTPUT_DIR" >&2
  exit 1
fi
if [[ "$PREFLIGHT_ONLY" != "1" && "$RESUME" == "1" ]]; then
  if [[ ! -s "$OUTPUT_DIR/checkpoints/latest.pt" ]]; then
    echo "Resume requested but latest checkpoint is missing: $OUTPUT_DIR/checkpoints/latest.pt" >&2
    exit 1
  fi
  if [[ ! -s "$OUTPUT_DIR/round_metrics.csv" || ! -s "$ROUND0_PATH" ]]; then
    echo "Resume requested but metrics or Round-0 indices are missing: $OUTPUT_DIR" >&2
    exit 1
  fi
fi

# PJM jobs do not inherit the interactive conda activation.
set +u
export BASHRCSOURCED="${BASHRCSOURCED:-0}"
source ~/.bashrc
conda activate genkai
module load cuda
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
idx_train, idx_val = split_val_per_class(
    train_full,
    n_val_per_class=2,
    seed=42,
)
assert len(train_df) == 126_300
assert len(test_df) == 25_260
assert len(idx_train) == 125_920
assert len(idx_val) == 380
assert len(np.unique(train_full[idx_train])) == 190
assert int(np.sum(train_weak_pred[idx_train] != -1)) == 124_489
assert int(np.sum(train_full_pred[idx_train] != -1)) == 124_994

label_root = Path(os.environ["INSECT_MINI_LABEL_ROOT"])
expected = {
    "insect_family_names.npy": "2d081dfbe00ac80dc521deed8ea55503a62ac3df9d7379f6c4b26d75ea93e41c",
    "insect_order_names.npy": "30e01c860b6a1d54f76da2c4d22d40596d49aacf0afd06b763ffb5c1f4fb16ab",
    "predict_full_label_family.npy": "9fbaec3ee51d1b63be95d1cf28e32133cc139deaa602a6d5405c401780fce4c6",
    "predict_weak_labels_order.npy": "8aaff27bcd3c16e7ad262faa05e228410bd61f7b4227f393f9d5f4e1fbc494ce",
}
for name, expected_hash in expected.items():
    actual = sha256(label_root / name)
    if actual != expected_hash:
        raise ValueError(f"Unexpected SHA-256 for {name}: {actual}")
    print(f"sha256 {name}: {actual}")

print("Insect-mini Ours/w_o_T VLM metadata preflight: PASS")
print("Transition matrices required by this protocol: disabled")
print("AI-Full-to-weak mode required by this protocol: none")
PY

if [[ "$PREFLIGHT_ONLY" == "1" ]]; then
  echo "Ours/w_o_T Insect-mini/cost_1_50 preflight completed for seed $SEED."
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
    raise SystemExit("A CUDA GPU is required for this Insect-mini Ours job.")
torch.from_numpy(np.zeros(1, dtype=np.float32))
PY

RESUME_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

echo "Official Ours/w_o_T Insect-mini protocol"
echo "  seed: $SEED"
echo "  Human-Full cost: 1"
echo "  VLM-Weak cost: $COST_VLM (1/50)"
echo "  VLM-Full cost: $COST_VLM (1/50)"
echo "  weak head: VLM-Weak + Human-Full mapped to weak"
echo "  full head: VLM-Full + Human-Full"
echo "  VLM-Full-to-weak: disabled"
echo "  transition correction: disabled"
echo "  VLM-Weak loss: Cross-Entropy"
echo "  VLM-Full loss: Cross-Entropy"
echo "  budget per acquisition round: $BUDGET"
echo "  recorded rounds: $NUM_ROUNDS (Round 0 plus $((NUM_ROUNDS - 1)) acquisitions)"
echo "  Round 0: 570 Human-Full (3/family), selection seed 17"
echo "  model: $MODEL_BACKBONE, $OPTIMIZER, lr=$LR"
echo "  batch size: $BATCH_SIZE, epochs: $NUM_EPOCHS"
echo "  resume: $RESUME"
echo "  output directory: $OUTPUT_DIR"

python run.py \
  --dataset insect_mini \
  --budget "$BUDGET" \
  --cost_weak "$COST_VLM" \
  --model_backbone "$MODEL_BACKBONE" \
  --optimizer "$OPTIMIZER" \
  --lr "$LR" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --seed "$SEED" \
  --num_rounds "$NUM_ROUNDS" \
  --num_epochs "$NUM_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  --round0_full_path "$ROUND0_PATH" \
  --ai_full_to_weak_mode none \
  --no_transition_matrix \
  "${RESUME_ARGS[@]}"

python - "$OUTPUT_DIR" "$SEED" <<'PY'
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch


output = Path(sys.argv[1])
expected_seed = int(sys.argv[2])
with (output / "round_metrics.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))
if [int(row["round"]) for row in rows] != list(range(6)):
    raise ValueError("Incomplete Insect-mini Ours/w_o_T metrics.")
if int(rows[0]["weak_count"]) != 0 or int(rows[0]["vlm_full_count"]) != 0:
    raise ValueError(f"Round 0 unexpectedly contains VLM annotations: {rows[0]}")
if int(rows[0]["human_full_count"]) != 570:
    raise ValueError(f"Round 0 must contain 570 Human-Full labels: {rows[0]}")

round0 = np.load(output / "round0_full_insect_mini.npy", allow_pickle=False)
if len(round0) != 570 or len(np.unique(round0)) != 570:
    raise ValueError("Round-0 file must contain 570 unique indices.")

manifest = json.loads((output / "run_manifest.json").read_text())
args = manifest["args"]
required = {
    "dataset": "insect_mini",
    "seed": expected_seed,
    "num_rounds": 6,
    "num_epochs": 50,
    "budget": 100,
    "model_backbone": "vit_b_16",
    "optimizer": "adam",
    "batch_size": 32,
    "no_vlm_labels": False,
    "no_ai_full": False,
    "no_transition_matrix": True,
    "ai_full_to_weak_mode": "none",
}
for key, expected in required.items():
    if args.get(key) != expected:
        raise ValueError(
            f"Unexpected manifest value {key}={args.get(key)!r}; "
            f"expected {expected!r}."
        )
if float(args["lr"]) != 3e-5:
    raise ValueError(f"Unexpected learning rate: {args['lr']}")
if float(args["cost_weak"]) != 0.02:
    raise ValueError(f"Unexpected VLM cost: {args['cost_weak']}")

transition_files = list(output.glob("transition_matrix*.npy"))
if transition_files:
    raise ValueError(f"No-T run created transition matrices: {transition_files}")

checkpoint_dir = output / "checkpoints"
history_dir = output / "history"
for round_id in range(1, 7):
    checkpoint = checkpoint_dir / f"round_{round_id}_best.pt"
    history = history_dir / f"round_{round_id}_history.npz"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    if not history.is_file() or history.stat().st_size == 0:
        raise FileNotFoundError(f"Missing history: {history}")
for name in ("latest.pt", "best_overall.pt"):
    path = checkpoint_dir / name
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing final checkpoint record: {path}")

try:
    latest = torch.load(
        checkpoint_dir / "latest.pt",
        map_location="cpu",
        weights_only=False,
    )
except TypeError:
    latest = torch.load(checkpoint_dir / "latest.pt", map_location="cpu")
if int(latest["round"]) != 6:
    raise ValueError(f"Latest checkpoint is not Round 6: {latest['round']}")
annotation = np.asarray(latest["annotation_type"])
for annotation_type, column in (
    (1, "weak_count"),
    (2, "vlm_full_count"),
    (3, "human_full_count"),
):
    actual = int(np.sum(annotation == annotation_type))
    expected = int(rows[-1][column])
    if actual != expected:
        raise ValueError(
            f"Final annotation count mismatch for type {annotation_type}: "
            f"checkpoint={actual}, metrics={expected}."
        )

print("Ours/w_o_T Insect-mini completion audit: PASS")
print(f"Final test accuracy: {float(rows[-1]['test_accuracy']):.2f}%")
PY
