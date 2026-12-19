#!/bin/bash
# Prepare or submit Ours/w_T Insect-mini PJM bulks for selected VLM costs.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/B_100/insect_mini/Ours/w_T}"
COSTS="${COSTS:-0.02}"
SEEDS="${SEEDS:-0 1 2}"
SUBMIT="${SUBMIT:-0}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
BUDGET="${BUDGET:-100}"
TRANSITION_ALPHA="${TRANSITION_ALPHA:-0.0}"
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
if [[ "$RSCGRP" != "b-batch" ]]; then
  echo "Official Insect-mini Ours jobs must use b-batch, got $RSCGRP" >&2
  exit 2
fi
if [[ "$ELAPSE" != "120:00:00" ]]; then
  echo "Official Insect-mini Ours jobs require ELAPSE=120:00:00." >&2
  exit 2
fi
if [[ "$BUDGET" != "100" ]]; then
  echo "Official jobs require BUDGET=100." >&2
  exit 2
fi
case "$TRANSITION_ALPHA" in
  0.0) alpha_tag="alpha_0_0"; alpha_short="a0"; alpha_job="alpha0p0" ;;
  0.1) alpha_tag="alpha_0_1"; alpha_short="a1"; alpha_job="alpha0p1" ;;
  *)
    echo "TRANSITION_ALPHA must be 0.0 or 0.1; got $TRANSITION_ALPHA" >&2
    exit 2
    ;;
esac
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Official jobs require 6 rounds and 50 epochs per round." >&2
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
    0.05|0.02|0.01) ;;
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
for cost in "${COST_ARRAY[@]}"; do
  RESULT_ROOT="$RESULT_ROOT" \
  BUDGET="$BUDGET" TRANSITION_ALPHA="$TRANSITION_ALPHA" \
  NUM_ROUNDS="$NUM_ROUNDS" NUM_EPOCHS="$NUM_EPOCHS" \
  MODEL_BACKBONE="$MODEL_BACKBONE" OPTIMIZER="$OPTIMIZER" \
  LR="$LR" BATCH_SIZE="$BATCH_SIZE" NUM_WORKERS="$NUM_WORKERS" \
  RESUME="$RESUME" PREFLIGHT_ONLY=1 \
  bash "$EXPERIMENT_DIR/ours_w_t_run_one.sh" \
    "$cost" "${SEED_ARRAY[0]}"
done

for cost in "${COST_ARRAY[@]}"; do
  case "$cost" in
    0.05) cost_tag="cost_1_20" ;;
    0.02) cost_tag="cost_1_50" ;;
    0.01) cost_tag="cost_1_100" ;;
  esac
  for seed in "${SEED_ARRAY[@]}"; do
    output="$RESULT_ROOT/$alpha_tag/$cost_tag/seed$seed"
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
done

JOB_PATHS=()
for cost in "${COST_ARRAY[@]}"; do
  case "$cost" in
    0.05) cost_tag="cost_1_20"; job_cost="20" ;;
    0.02) cost_tag="cost_1_50"; job_cost="50" ;;
    0.01) cost_tag="cost_1_100"; job_cost="100" ;;
  esac
  mode_tag=""
  if [[ "$RESUME" == "1" ]]; then
    mode_tag="_resume"
  fi
  control_dir="$RESULT_ROOT/$alpha_tag/$cost_tag/control"
  job_stem="ours_t_${alpha_job}_insect_mini_${cost_tag}_seeds_bulk${mode_tag}"
  job_path="$control_dir/$job_stem.sh"
  log_path="$control_dir/${job_stem}_%b.out"
  temp_job="$job_path.tmp.$$"
  mkdir -p "$control_dir"

  cat > "$temp_job" <<EOF
#!/bin/bash
#PJM -N i_o${job_cost}${alpha_short}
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

echo "===== Ours/w_T/${alpha_tag} Insect-mini/${cost_tag}: seed \$SEED, bulk index \$BULK_INDEX ====="
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export INAT21_INSECT_MINI_ROOT="${INAT21_INSECT_MINI_ROOT}"
export INSECT_MINI_LABEL_ROOT="${INSECT_MINI_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export TRANSITION_ALPHA="${TRANSITION_ALPHA}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export OPTIMIZER="${OPTIMIZER}"
export LR="${LR}"
export BATCH_SIZE="${BATCH_SIZE}"
export NUM_WORKERS="${NUM_WORKERS}"
export RESUME="${RESUME}"
export PREFLIGHT_ONLY=0
bash experiments/insect_mini/ours_w_t_run_one.sh "${cost}" "\$SEED"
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

echo "Official Ours/w_T Insect-mini plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  VLM costs: ${COST_ARRAY[*]}"
echo "  seeds: ${SEED_ARRAY[*]}"
echo "  bulk range: $BULK_RANGE"
echo "  budget: $BUDGET"
echo "  Human-Full cost: 1"
echo "  T_weak and T_full: enabled, alpha=$TRANSITION_ALPHA"
echo "  weak head: VLM-Weak + Human-Full mapped to weak"
echo "  full head: VLM-Full + Human-Full"
echo "  AI-Full-to-weak mode: none"
echo "  Round 0: 570 Human-Full per seed, selection seed 17"
echo "  mode: $([[ "$RESUME" == "1" ]] && echo resume || echo fresh)"
echo "  result root: $RESULT_ROOT/$alpha_tag"
echo "Prepared ${#JOB_PATHS[@]} Insect-mini Ours/w_T bulk job(s)."

if [[ "$SUBMIT" == "1" ]]; then
  for job_path in "${JOB_PATHS[@]}"; do
    echo "Submitting PJM bulk $BULK_RANGE: $job_path"
    pjsub --bulk --sparam "$BULK_RANGE" "$job_path"
  done
else
  echo "Dry run only. Review generated jobs; no job was submitted."
fi
