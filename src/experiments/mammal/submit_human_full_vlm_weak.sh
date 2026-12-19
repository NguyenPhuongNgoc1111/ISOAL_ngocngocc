#!/bin/bash
# Prepare or submit one Human-Full + VLM-Weak/T Mammal bulk.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Human_full_VLM_weak}"
SEEDS="${SEEDS:-0 1 2}"
SUBMIT="${SUBMIT:-0}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
BUDGET="${BUDGET:-100}"
COST_VLM_WEAK="${COST_VLM_WEAK:-0.02}"
TRANSITION_ALPHA="${TRANSITION_ALPHA:-0.0}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"

if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi
if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1: $SUBMIT" >&2
  exit 2
fi
if [[ "$RSCGRP" != "b-batch" || "$ELAPSE" != "120:00:00" ]]; then
  echo "Official job requires RSCGRP=b-batch and ELAPSE=120:00:00." >&2
  exit 2
fi
if [[ "$BUDGET" != "100" || "$COST_VLM_WEAK" != "0.02" ]]; then
  echo "Official job requires BUDGET=100 and COST_VLM_WEAK=0.02." >&2
  exit 2
fi
if [[ "$TRANSITION_ALPHA" != "0.0" ]]; then
  echo "Official job requires TRANSITION_ALPHA=0.0." >&2
  exit 2
fi

read -r -a SEED_ARRAY <<< "$SEEDS"
if (( ${#SEED_ARRAY[@]} == 0 )); then
  echo "At least one seed is required." >&2
  exit 2
fi
declare -A SEED_SEEN=()
for seed in "${SEED_ARRAY[@]}"; do
  if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
    echo "Seed must be a non-negative integer: $seed" >&2
    exit 2
  fi
  if [[ -n "${SEED_SEEN[$seed]+x}" ]]; then
    echo "Duplicate seed: $seed" >&2
    exit 2
  fi
  SEED_SEEN[$seed]=1
done
BULK_RANGE="0-$((${#SEED_ARRAY[@]} - 1))"

export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT:-$HOME/LN/dataset/inat21_extracted/mammal}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT:-$SRC_DIR/result/mammal}"

RESULT_ROOT="$RESULT_ROOT" \
BUDGET="$BUDGET" COST_VLM_WEAK="$COST_VLM_WEAK" \
TRANSITION_ALPHA="$TRANSITION_ALPHA" \
NUM_ROUNDS="$NUM_ROUNDS" NUM_EPOCHS="$NUM_EPOCHS" \
MODEL_BACKBONE="$MODEL_BACKBONE" LR="$LR" \
RESUME=0 PREFLIGHT_ONLY=1 \
bash "$EXPERIMENT_DIR/human_full_vlm_weak_run_one.sh" "${SEED_ARRAY[0]}"

for seed in "${SEED_ARRAY[@]}"; do
  output="$RESULT_ROOT/mammal/cost_1_50/seed$seed"
  if [[ -d "$output" ]] && \
     [[ -n "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Refusing fresh submission because output exists: $output" >&2
    exit 1
  fi
done

CONTROL_DIR="$RESULT_ROOT/mammal/cost_1_50/control"
JOB_PATH="$CONTROL_DIR/human_full_vlm_weak_t_mammal_seeds_bulk.sh"
LOG_PATH="$CONTROL_DIR/human_full_vlm_weak_t_mammal_seeds_bulk_%b.out"
TEMP_JOB="$JOB_PATH.tmp.$$"
mkdir -p "$CONTROL_DIR"

cat > "$TEMP_JOB" <<EOF
#!/bin/bash
#PJM -N hfvwt_mam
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
echo "===== Human-Full+VLM-Weak/T Mammal: seed \$SEED, bulk index \$BULK_INDEX ====="
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export COST_VLM_WEAK="${COST_VLM_WEAK}"
export TRANSITION_ALPHA="${TRANSITION_ALPHA}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export RESUME=0
export PREFLIGHT_ONLY=0
bash experiments/mammal/human_full_vlm_weak_run_one.sh "\$SEED"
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

echo "Human-Full + VLM-Weak/T Mammal plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  seeds: ${SEED_ARRAY[*]}"
echo "  bulk range: $BULK_RANGE"
echo "  budget: $BUDGET"
echo "  Human-Full cost: 1"
echo "  VLM-Weak cost: $COST_VLM_WEAK"
echo "  VLM-Full: disabled"
echo "  T_weak: enabled, alpha=$TRANSITION_ALPHA"
echo "  T_full: disabled"
echo "  AI-Full-to-weak mode: none"
echo "  Round 0: 738 Human-Full per seed, selection seed 17, created at runtime"
echo "  result root: $RESULT_ROOT/mammal/cost_1_50"
echo "  PJM logs: $LOG_PATH"
echo "Prepared 1 Mammal Human-Full+VLM-Weak bulk job."

if [[ "$SUBMIT" == "1" ]]; then
  echo "Submitting PJM bulk $BULK_RANGE: $JOB_PATH"
  pjsub --bulk --sparam "$BULK_RANGE" "$JOB_PATH"
else
  echo "Dry run only. Review the generated job, then rerun with SUBMIT=1."
fi
