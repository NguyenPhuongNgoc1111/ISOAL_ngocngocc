#!/bin/bash
# Prepare or submit the official Ours/w_o_T Insect-mini PJM bulk.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Ours/w_o_T}"
SEEDS="${SEEDS:-0 1 2}"
SUBMIT="${SUBMIT:-0}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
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

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
for flag in SUBMIT RESUME; do
  value="${!flag}"
  if [[ "$value" != "0" && "$value" != "1" ]]; then
    echo "$flag must be 0 or 1, got $value" >&2
    exit 2
  fi
done
if [[ "$RSCGRP" != "b-batch" || "$ELAPSE" != "120:00:00" ]]; then
  echo "Official jobs require RSCGRP=b-batch and ELAPSE=120:00:00." >&2
  exit 2
fi
if [[ "$BUDGET" != "100" || "$COST_VLM" != "0.02" ]]; then
  echo "Official jobs require BUDGET=100 and COST_VLM=0.02." >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Official jobs require 6 rounds and 50 epochs per round." >&2
  exit 2
fi

read -r -a SEED_ARRAY <<< "$SEEDS"
if (( ${#SEED_ARRAY[@]} == 0 )); then
  echo "At least one seed is required." >&2
  exit 2
fi
declare -A SEED_SEEN=()
for seed in "${SEED_ARRAY[@]}"; do
  if [[ ! "$seed" =~ ^[012]$ ]]; then
    echo "Official seed must be 0, 1, or 2: $seed" >&2
    exit 2
  fi
  if [[ -n "${SEED_SEEN[$seed]+x}" ]]; then
    echo "Duplicate seed: $seed" >&2
    exit 2
  fi
  SEED_SEEN[$seed]=1
done
BULK_RANGE="0-$((${#SEED_ARRAY[@]} - 1))"

export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT:-$SRC_DIR/dataset/inat21_extracted/insect_mini}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT:-$SRC_DIR/result/Gemini_label/insect_mini}"

# Read-only metadata preflight. It does not create Round-0 files.
RESULT_ROOT="$RESULT_ROOT" \
BUDGET="$BUDGET" COST_VLM="$COST_VLM" \
NUM_ROUNDS="$NUM_ROUNDS" NUM_EPOCHS="$NUM_EPOCHS" \
MODEL_BACKBONE="$MODEL_BACKBONE" OPTIMIZER="$OPTIMIZER" \
LR="$LR" BATCH_SIZE="$BATCH_SIZE" NUM_WORKERS="$NUM_WORKERS" \
RESUME="$RESUME" PREFLIGHT_ONLY=1 \
bash "$EXPERIMENT_DIR/ours_w_o_t_run_one.sh" "${SEED_ARRAY[0]}"

for seed in "${SEED_ARRAY[@]}"; do
  output="$RESULT_ROOT/insect_mini/cost_1_50/seed$seed"
  if [[ "$RESUME" == "0" ]]; then
    if [[ -d "$output" ]] && \
       [[ -n "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      echo "Refusing fresh submission because output exists: $output" >&2
      exit 1
    fi
  elif [[ ! -s "$output/checkpoints/latest.pt" ]]; then
    echo "Cannot resume seed $seed; latest checkpoint is missing: $output" >&2
    exit 1
  fi
done

mode_tag=""
if [[ "$RESUME" == "1" ]]; then
  mode_tag="_resume"
fi
CONTROL_DIR="$RESULT_ROOT/insect_mini/cost_1_50/control"
JOB_STEM="ours_no_t_insect_mini_cost_1_50_seeds_bulk${mode_tag}"
JOB_PATH="$CONTROL_DIR/$JOB_STEM.sh"
LOG_PATH="$CONTROL_DIR/${JOB_STEM}_%b.out"
TEMP_JOB="$JOB_PATH.tmp.$$"
mkdir -p "$CONTROL_DIR"

cat > "$TEMP_JOB" <<EOF
#!/bin/bash
#PJM -N ownt_ins
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${LOG_PATH}

set -eo pipefail
SEED_VALUES=(${SEED_ARRAY[*]})
BULK_INDEX="\${PJM_BULKNUM:?PJM_BULKNUM is not set; submit with pjsub --bulk}"
if [[ ! "\$BULK_INDEX" =~ ^[0-9]+$ ]] || (( BULK_INDEX >= \${#SEED_VALUES[@]} )); then
  echo "Invalid PJM_BULKNUM=\$BULK_INDEX for seeds: \${SEED_VALUES[*]}" >&2
  exit 2
fi
SEED="\${SEED_VALUES[\$BULK_INDEX]}"

echo "===== Ours/w_o_T Insect-mini/cost_1_50: seed \$SEED, bulk index \$BULK_INDEX ====="
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export COST_VLM="${COST_VLM}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export OPTIMIZER="${OPTIMIZER}"
export LR="${LR}"
export BATCH_SIZE="${BATCH_SIZE}"
export NUM_WORKERS="${NUM_WORKERS}"
export RESUME="${RESUME}"
export PREFLIGHT_ONLY=0
bash experiments/insect_mini/ours_w_o_t_run_one.sh "\$SEED"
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

echo "Official Ours/w_o_T Insect-mini plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  VLM cost: $COST_VLM (1/50)"
echo "  seeds: ${SEED_ARRAY[*]}"
echo "  bulk range: $BULK_RANGE"
echo "  budget: $BUDGET"
echo "  Human-Full cost: 1"
echo "  transition matrices: disabled"
echo "  weak head: VLM-Weak + Human-Full mapped to weak"
echo "  full head: VLM-Full + Human-Full"
echo "  AI-Full-to-weak mode: none"
echo "  Round 0: 570 Human-Full per seed, selection seed 17"
echo "  mode: $([[ "$RESUME" == "1" ]] && echo resume || echo fresh)"
echo "  result root: $RESULT_ROOT/insect_mini/cost_1_50"
echo "  PJM logs: $LOG_PATH"

if [[ "$SUBMIT" == "1" ]]; then
  echo "Submitting PJM bulk $BULK_RANGE: $JOB_PATH"
  pjsub --bulk --sparam "$BULK_RANGE" "$JOB_PATH"
else
  echo "Dry run only. Review the generated job; no job was submitted."
fi
