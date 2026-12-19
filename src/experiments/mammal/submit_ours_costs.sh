#!/bin/bash
# Prepare or submit original Ours Mammal bulks for VLM costs 1/20 and 1/100.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/Ours}"
COSTS="${COSTS:-0.05 0.01}"
SEEDS="${SEEDS:-0 1 2}"
SUBMIT="${SUBMIT:-0}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
BUDGET="${BUDGET:-100}"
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
  echo "Official jobs require RSCGRP=b-batch and ELAPSE=120:00:00." >&2
  exit 2
fi
if [[ "$BUDGET" != "100" || "$TRANSITION_ALPHA" != "0.0" ]]; then
  echo "Official jobs require BUDGET=100 and TRANSITION_ALPHA=0.0." >&2
  exit 2
fi

read -r -a COST_ARRAY <<< "$COSTS"
read -r -a SEED_ARRAY <<< "$SEEDS"
if (( ${#COST_ARRAY[@]} == 0 || ${#SEED_ARRAY[@]} == 0 )); then
  echo "At least one cost and one seed are required." >&2
  exit 2
fi

declare -A COST_SEEN=()
for cost in "${COST_ARRAY[@]}"; do
  case "$cost" in
    0.05|0.01) ;;
    *) echo "Unsupported VLM cost: $cost" >&2; exit 2 ;;
  esac
  if [[ -n "${COST_SEEN[$cost]+x}" ]]; then
    echo "Duplicate VLM cost: $cost" >&2
    exit 2
  fi
  COST_SEEN[$cost]=1
done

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

for cost in "${COST_ARRAY[@]}"; do
  RESULT_ROOT="$RESULT_ROOT" \
  BUDGET="$BUDGET" TRANSITION_ALPHA="$TRANSITION_ALPHA" \
  NUM_ROUNDS="$NUM_ROUNDS" NUM_EPOCHS="$NUM_EPOCHS" \
  MODEL_BACKBONE="$MODEL_BACKBONE" LR="$LR" \
  RESUME=0 PREFLIGHT_ONLY=1 \
  bash "$EXPERIMENT_DIR/ours_cost_run_one.sh" \
    "$cost" "${SEED_ARRAY[0]}"
done

for cost in "${COST_ARRAY[@]}"; do
  case "$cost" in
    0.05) cost_tag="cost_1_20" ;;
    0.01) cost_tag="cost_1_100" ;;
  esac
  for seed in "${SEED_ARRAY[@]}"; do
    output="$RESULT_ROOT/mammal/$cost_tag/seed$seed"
    if [[ -d "$output" ]] && \
       [[ -n "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      echo "Refusing fresh submission because output exists: $output" >&2
      exit 1
    fi
  done
done

JOB_PATHS=()
for cost in "${COST_ARRAY[@]}"; do
  case "$cost" in
    0.05) cost_tag="cost_1_20"; job_cost="20" ;;
    0.01) cost_tag="cost_1_100"; job_cost="100" ;;
  esac
  control_dir="$RESULT_ROOT/mammal/$cost_tag/control"
  job_stem="ours_t_alpha0p0_mammal_${cost_tag}_seeds_bulk"
  job_path="$control_dir/$job_stem.sh"
  log_path="$control_dir/${job_stem}_%b.out"
  temp_job="$job_path.tmp.$$"
  mkdir -p "$control_dir"

  cat > "$temp_job" <<EOF
#!/bin/bash
#PJM -N o${job_cost}_mam
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${log_path}

set -eo pipefail
SEED_VALUES=(${SEED_ARRAY[*]})
BULK_INDEX="\${PJM_BULKNUM:?PJM_BULKNUM is not set; submit with pjsub --bulk}"
if [[ ! "\$BULK_INDEX" =~ ^[0-9]+$ ]] || (( BULK_INDEX >= \${#SEED_VALUES[@]} )); then
  echo "Invalid PJM_BULKNUM=\$BULK_INDEX for seeds: \${SEED_VALUES[*]}" >&2
  exit 2
fi
SEED="\${SEED_VALUES[\$BULK_INDEX]}"
echo "===== Ours Mammal/T alpha0p0/${cost_tag}: seed \$SEED, bulk index \$BULK_INDEX ====="
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export TRANSITION_ALPHA="${TRANSITION_ALPHA}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export RESUME=0
export PREFLIGHT_ONLY=0
bash experiments/mammal/ours_cost_run_one.sh "${cost}" "\$SEED"
EOF
  chmod +x "$temp_job"

  if [[ -e "$job_path" ]]; then
    if cmp -s "$temp_job" "$job_path"; then
      rm -f "$temp_job"
      echo "Reusing unchanged job: $job_path"
    else
      rm -f "$temp_job"
      echo "Refusing to replace changed job record: $job_path" >&2
      exit 1
    fi
  else
    mv "$temp_job" "$job_path"
    echo "Created bulk job: $job_path"
  fi
  echo "PJM logs: $log_path"
  JOB_PATHS+=("$job_path")
done

echo "Original Ours Mammal VLM-cost sweep plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  VLM costs: ${COST_ARRAY[*]}"
echo "  seeds: ${SEED_ARRAY[*]}"
echo "  bulk range: $BULK_RANGE"
echo "  budget: $BUDGET"
echo "  Human-Full cost: 1"
echo "  T_weak and T_full: enabled, alpha=$TRANSITION_ALPHA"
echo "  AI-Full-to-weak mode: none"
echo "  Round 0: 738 Human-Full per seed, selection seed 17, created at runtime"
echo "  result roots:"
echo "    $RESULT_ROOT/mammal/cost_1_20"
echo "    $RESULT_ROOT/mammal/cost_1_100"
echo "Prepared ${#JOB_PATHS[@]} Mammal Ours cost bulk job(s)."

if [[ "$SUBMIT" == "1" ]]; then
  for job_path in "${JOB_PATHS[@]}"; do
    echo "Submitting PJM bulk $BULK_RANGE: $job_path"
    pjsub --bulk --sparam "$BULK_RANGE" "$job_path"
  done
else
  echo "Dry run only. Review both generated jobs, then rerun with SUBMIT=1."
fi
