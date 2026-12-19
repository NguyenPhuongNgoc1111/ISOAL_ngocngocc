#!/bin/bash
# Prepare or submit the official three-seed ISOAL Insect-mini PJM bulk.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/ISOAL}"
SUBMIT="${SUBMIT:-0}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-80:00:00}"
BUDGET="${BUDGET:-100}"
COST_HUMAN_WEAK="${COST_HUMAN_WEAK:-0.1}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
OPTIMIZER="${OPTIMIZER:-adam}"
LR="${LR:-3e-05}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
RESUME="${RESUME:-0}"
SEED_VALUES=(0 1 2)
BULK_RANGE="0-2"

if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1: $SUBMIT" >&2
  exit 2
fi
if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
  echo "RESUME must be 0 or 1: $RESUME" >&2
  exit 2
fi
if [[ "$RSCGRP" != "b-batch" ]]; then
  echo "Official Insect-mini ISOAL must use b-batch, got $RSCGRP" >&2
  exit 2
fi
if [[ "$ELAPSE" != "80:00:00" ]]; then
  echo "Official Insect-mini ISOAL requires ELAPSE=80:00:00" >&2
  exit 2
fi
if [[ "$BUDGET" != "100" ]]; then
  echo "Official Insect-mini ISOAL requires BUDGET=100" >&2
  exit 2
fi
if [[ "$COST_HUMAN_WEAK" != "0.1" ]]; then
  echo "Official Insect-mini ISOAL requires COST_HUMAN_WEAK=0.1" >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Official Insect-mini ISOAL requires 6 rounds and 50 epochs" >&2
  exit 2
fi

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
CONTROL_DIR="$RESULT_ROOT/insect_mini/control"
MODE_TAG=""
if [[ "$RESUME" == "1" ]]; then
  MODE_TAG="_resume"
fi
JOB_PATH="$CONTROL_DIR/isoal_insect_mini_seeds_bulk${MODE_TAG}.sh"
LOG_PATH="$CONTROL_DIR/isoal_insect_mini_seeds_bulk${MODE_TAG}_%b.out"
TEMP_JOB="$JOB_PATH.tmp.$$"

export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT:-$SRC_DIR/dataset/inat21_extracted/insect_mini}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT:-$SRC_DIR/result/Gemini_label/insect_mini}"

# Read-only metadata preflight using seed 0. It creates no Round-0 file.
RESULT_ROOT="$RESULT_ROOT" \
BUDGET="$BUDGET" \
COST_HUMAN_WEAK="$COST_HUMAN_WEAK" \
NUM_ROUNDS="$NUM_ROUNDS" \
NUM_EPOCHS="$NUM_EPOCHS" \
MODEL_BACKBONE="$MODEL_BACKBONE" \
OPTIMIZER="$OPTIMIZER" \
LR="$LR" \
BATCH_SIZE="$BATCH_SIZE" \
NUM_WORKERS="$NUM_WORKERS" \
RESUME="$RESUME" \
PREFLIGHT_ONLY=1 \
bash "$EXPERIMENT_DIR/isoal_run_one.sh" "${SEED_VALUES[0]}"

for seed in "${SEED_VALUES[@]}"; do
  output_dir="$RESULT_ROOT/insect_mini/seed$seed"
  if [[ "$RESUME" == "0" ]]; then
    if [[ -d "$output_dir" ]] && \
       [[ -n "$(find "$output_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      echo "Refusing fresh submission because output exists: $output_dir" >&2
      exit 1
    fi
  elif [[ ! -s "$output_dir/checkpoints/latest.pt" ]]; then
    echo "Cannot resume seed $seed; latest checkpoint is missing: $output_dir" >&2
    exit 1
  fi
done

mkdir -p "$CONTROL_DIR"
cat > "$TEMP_JOB" <<EOF
#!/bin/bash
#PJM -N isoal_ins
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${LOG_PATH}

set -eo pipefail
SEEDS=(${SEED_VALUES[*]})
BULK_INDEX="\${PJM_BULKNUM:?PJM_BULKNUM is not set; submit with pjsub --bulk}"
if [[ ! "\$BULK_INDEX" =~ ^[0-9]+$ ]] || (( BULK_INDEX >= \${#SEEDS[@]} )); then
  echo "Invalid PJM_BULKNUM=\$BULK_INDEX for seeds: \${SEEDS[*]}" >&2
  exit 2
fi
SEED="\${SEEDS[\$BULK_INDEX]}"

echo "===== ISOAL Insect-mini: seed \$SEED, bulk index \$BULK_INDEX ====="
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export COST_HUMAN_WEAK="${COST_HUMAN_WEAK}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export OPTIMIZER="${OPTIMIZER}"
export LR="${LR}"
export BATCH_SIZE="${BATCH_SIZE}"
export NUM_WORKERS="${NUM_WORKERS}"
export RESUME="${RESUME}"
export PREFLIGHT_ONLY=0
bash experiments/insect_mini/isoal_run_one.sh "\$SEED"
EOF
chmod +x "$TEMP_JOB"

if [[ -e "$JOB_PATH" ]]; then
  if cmp -s "$TEMP_JOB" "$JOB_PATH"; then
    rm -f "$TEMP_JOB"
    echo "Reusing unchanged job: $JOB_PATH"
  else
    rm -f "$TEMP_JOB"
    echo "Refusing to replace changed job record: $JOB_PATH" >&2
    exit 1
  fi
else
  mv "$TEMP_JOB" "$JOB_PATH"
  echo "Created bulk job: $JOB_PATH"
fi

echo "Official ISOAL Insect-mini bulk plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  seeds: ${SEED_VALUES[*]}"
echo "  bulk range: $BULK_RANGE"
echo "  bulk mapping: [0]=seed0, [1]=seed1, [2]=seed2"
echo "  budget: $BUDGET"
echo "  Human-Full cost: 1"
echo "  Human-Weak cost: $COST_HUMAN_WEAK"
echo "  VLM labels: disabled"
echo "  transition matrices: disabled"
echo "  rounds: $NUM_ROUNDS, epochs/round: $NUM_EPOCHS"
echo "  Round 0: 570 Human-Full per seed, selection seed 17"
echo "  mode: $([[ "$RESUME" == "1" ]] && echo resume || echo fresh)"
echo "  result root: $RESULT_ROOT/insect_mini"
echo "  PJM logs: $LOG_PATH"

if [[ "$SUBMIT" == "1" ]]; then
  echo "Submitting PJM bulk $BULK_RANGE: $JOB_PATH"
  pjsub --bulk --sparam "$BULK_RANGE" "$JOB_PATH"
else
  echo "Dry run only. Review the generated bulk job; no job was submitted."
fi
