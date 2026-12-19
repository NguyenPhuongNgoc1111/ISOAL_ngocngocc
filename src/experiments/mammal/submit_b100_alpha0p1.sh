#!/bin/bash
# Prepare three Mammal B=100, alpha=0.1 seed bulks (9 seed runs total).
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"

SUBMIT="${SUBMIT:-0}"
CONFIRM_SUBMIT="${CONFIRM_SUBMIT:-NO}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
SEEDS="${SEEDS:-0 1 2}"
BUDGET="${BUDGET:-100}"
COST_VLM="${COST_VLM:-0.02}"
TRANSITION_ALPHA="${TRANSITION_ALPHA:-0.1}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
MODEL_BACKBONE="${MODEL_BACKBONE:-vit_b_16}"
LR="${LR:-3e-05}"
RESUME="${RESUME:-0}"
RUN_PREFLIGHT="${RUN_PREFLIGHT:-1}"
B100_ROOT="${B100_ROOT:-$SRC_DIR/result/B_100}"

if [[ "$B100_ROOT" != /* ]]; then
  B100_ROOT="$SRC_DIR/$B100_ROOT"
fi
if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1, got $SUBMIT" >&2
  exit 2
fi
if [[ "$SUBMIT" == "1" && "$CONFIRM_SUBMIT" != "YES" ]]; then
  echo "Submission requires both SUBMIT=1 and CONFIRM_SUBMIT=YES." >&2
  exit 2
fi
if [[ "$RSCGRP" != "b-batch" || "$ELAPSE" != "120:00:00" ]]; then
  echo "This protocol requires b-batch and ELAPSE=120:00:00." >&2
  exit 2
fi
if [[ "$BUDGET" != "100" || "$COST_VLM" != "0.02" ]]; then
  echo "This protocol requires BUDGET=100 and COST_VLM=0.02 (1/50)." >&2
  exit 2
fi
if [[ "$TRANSITION_ALPHA" != "0.1" ]]; then
  echo "This protocol requires TRANSITION_ALPHA=0.1." >&2
  exit 2
fi
if [[ "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "This protocol requires six rounds and 50 epochs per round." >&2
  exit 2
fi
if [[ "$RESUME" != "0" && "$RESUME" != "1" ]]; then
  echo "RESUME must be 0 or 1, got $RESUME" >&2
  exit 2
fi
if [[ "$RUN_PREFLIGHT" != "0" && "$RUN_PREFLIGHT" != "1" ]]; then
  echo "RUN_PREFLIGHT must be 0 or 1, got $RUN_PREFLIGHT" >&2
  exit 2
fi

read -r -a SEED_ARRAY <<< "$SEEDS"
if [[ "${SEED_ARRAY[*]}" != "0 1 2" ]]; then
  echo "This experiment requires exactly SEEDS=\"0 1 2\"." >&2
  exit 2
fi
BULK_RANGE="0-2"

export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT:-$HOME/LN/dataset/inat21_extracted/mammal}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT:-$SRC_DIR/result/mammal}"

CONFIG_IDS=(hfvw_alpha0p1 vfw_alpha0p1 ours_alpha0p1_c50)

configure() {
  local config_id="$1"
  RUNNER=""
  RUN_ARGS=()
  RESULT_ROOT=""
  DESCRIPTION=""
  JOB_NAME=""

  case "$config_id" in
    hfvw_alpha0p1)
      RUNNER="experiments/mammal/human_full_vlm_weak_run_one.sh"
      RUN_ARGS=("0")
      RESULT_ROOT="$B100_ROOT/Human_full_VLM_weak/w_T/alpha_0_1"
      DESCRIPTION="Human-Full + VLM-Weak, w T_weak, alpha=0.1"
      JOB_NAME="b1_hf01_m"
      ;;
    vfw_alpha0p1)
      RUNNER="experiments/mammal/vlm_full_weak_run_one.sh"
      RUN_ARGS=("alpha0p1" "0")
      RESULT_ROOT="$B100_ROOT/VLM_full_VLM_weak/w_T/alpha_0_1"
      DESCRIPTION="VLM-Full + VLM-Weak, w T, alpha=0.1"
      JOB_NAME="b1_vf01_m"
      ;;
    ours_alpha0p1_c50)
      RUNNER="experiments/mammal/ours_run_one.sh"
      RUN_ARGS=("alpha0p1" "0")
      RESULT_ROOT="$B100_ROOT/Ours/w_T/alpha_0_1"
      DESCRIPTION="Ours, w T, alpha=0.1, cost=1/50"
      JOB_NAME="b1_o50a1_m"
      ;;
    *)
      echo "Unknown B=100 alpha=0.1 configuration: $config_id" >&2
      exit 2
      ;;
  esac
}

for required in \
  "$EXPERIMENT_DIR/human_full_vlm_weak_run_one.sh" \
  "$EXPERIMENT_DIR/vlm_full_weak_run_one.sh" \
  "$EXPERIMENT_DIR/ours_run_one.sh"
do
  bash -n "$required"
done

for config_id in "${CONFIG_IDS[@]}"; do
  configure "$config_id"
  for seed in "${SEED_ARRAY[@]}"; do
    output="$RESULT_ROOT/mammal/cost_1_50/seed$seed"
    if [[ "$RESUME" != "1" ]] && [[ -d "$output" ]] && \
       [[ -n "$(find "$output" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      echo "Refusing fresh job because output exists: $output" >&2
      exit 1
    fi
  done

  if [[ "$RUN_PREFLIGHT" == "1" ]]; then
    echo "Preflight: $config_id — $DESCRIPTION"
    RESULT_ROOT="$RESULT_ROOT" \
    BUDGET="$BUDGET" \
    COST_VLM="$COST_VLM" \
    COST_VLM_WEAK="$COST_VLM" \
    TRANSITION_ALPHA="$TRANSITION_ALPHA" \
    NUM_ROUNDS="$NUM_ROUNDS" \
    NUM_EPOCHS="$NUM_EPOCHS" \
    MODEL_BACKBONE="$MODEL_BACKBONE" \
    LR="$LR" \
    RESUME="$RESUME" \
    PREFLIGHT_ONLY=1 \
    bash "$SRC_DIR/$RUNNER" "${RUN_ARGS[@]}"
  fi
done

CONTROL_DIR="$B100_ROOT/control/mammal"
mkdir -p "$CONTROL_DIR"
JOB_PATHS=()

for config_id in "${CONFIG_IDS[@]}"; do
  configure "$config_id"
  job_path="$CONTROL_DIR/${config_id}_seeds_bulk.sh"
  log_path="$CONTROL_DIR/${config_id}_seeds_bulk_%b.out"
  temp_job="$job_path.tmp.$$"

  case "$config_id" in
    hfvw_alpha0p1)
      runner_command='bash experiments/mammal/human_full_vlm_weak_run_one.sh "$SEED"'
      ;;
    vfw_alpha0p1)
      runner_command='bash experiments/mammal/vlm_full_weak_run_one.sh alpha0p1 "$SEED"'
      ;;
    ours_alpha0p1_c50)
      runner_command='bash experiments/mammal/ours_run_one.sh alpha0p1 "$SEED"'
      ;;
  esac

  cat > "$temp_job" <<EOF
#!/bin/bash
#PJM -N ${JOB_NAME}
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
echo "===== Mammal B=100 alpha=0.1: ${DESCRIPTION}; seed \$SEED ====="
cd "${SRC_DIR}"
export RESULT_ROOT="${RESULT_ROOT}"
export INAT21_MAMMAL_ROOT="${INAT21_MAMMAL_ROOT}"
export MAMMAL_LABEL_ROOT="${MAMMAL_LABEL_ROOT}"
export BUDGET="${BUDGET}"
export COST_VLM="${COST_VLM}"
export COST_VLM_WEAK="${COST_VLM}"
export TRANSITION_ALPHA="${TRANSITION_ALPHA}"
export NUM_ROUNDS="${NUM_ROUNDS}"
export NUM_EPOCHS="${NUM_EPOCHS}"
export MODEL_BACKBONE="${MODEL_BACKBONE}"
export LR="${LR}"
export RESUME="${RESUME}"
export PREFLIGHT_ONLY=0
${runner_command}
EOF
  chmod +x "$temp_job"

  if [[ -e "$job_path" ]]; then
    if cmp -s "$temp_job" "$job_path"; then
      rm -f "$temp_job"
      echo "Reusing unchanged bulk job: $job_path"
    else
      rm -f "$temp_job"
      echo "Refusing to replace changed job record: $job_path" >&2
      exit 1
    fi
  else
    mv "$temp_job" "$job_path"
    echo "Created bulk job: $job_path"
  fi
  echo "  PJM logs: $log_path"
  JOB_PATHS+=("$job_path")
done

echo "Mammal B=100, alpha=0.1 plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  bulk jobs: ${#JOB_PATHS[@]}"
echo "  seeds per bulk: ${SEED_ARRAY[*]} (9 seed runs total)"
echo "  budget per acquisition round: $BUDGET"
echo "  VLM cost: $COST_VLM (1/50 only)"
echo "  transition alpha: $TRANSITION_ALPHA"
echo "  cost 1/20 and 1/100: excluded"
echo "  AI-Full-to-weak mode: none"
echo "  result root: $B100_ROOT"

if [[ "$SUBMIT" == "1" ]]; then
  for job_path in "${JOB_PATHS[@]}"; do
    echo "Submitting PJM bulk $BULK_RANGE: $job_path"
    pjsub --bulk --sparam "$BULK_RANGE" "$job_path"
  done
else
  echo "Dry run only. No job was submitted."
  echo "Review all three jobs before using SUBMIT=1 CONFIRM_SUBMIT=YES."
fi
