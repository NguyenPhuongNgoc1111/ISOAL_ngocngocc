#!/bin/bash
# Prepare/submit all ten missing non-conventional Insect-mini B=100 configs.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
SUBMIT="${SUBMIT:-0}"
SEEDS="${SEEDS:-0 1 2}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
BUDGET="${BUDGET:-100}"
NUM_ROUNDS="${NUM_ROUNDS:-6}"
NUM_EPOCHS="${NUM_EPOCHS:-50}"
RESUME="${RESUME:-0}"

for flag in SUBMIT RESUME; do
  value="${!flag}"
  if [[ "$value" != "0" && "$value" != "1" ]]; then
    echo "$flag must be 0 or 1, got $value" >&2
    exit 2
  fi
done
if [[ "$RSCGRP" != "b-batch" || "$ELAPSE" != "120:00:00" ]]; then
  echo "Official jobs require b-batch and ELAPSE=120:00:00." >&2
  exit 2
fi
if [[ "$BUDGET" != "100" || "$NUM_ROUNDS" != "6" || "$NUM_EPOCHS" != "50" ]]; then
  echo "Required protocol: B=100, 6 rounds, 50 epochs/round." >&2
  exit 2
fi
if [[ "$SEEDS" != "0 1 2" ]]; then
  echo "Complete comparison requires SEEDS='0 1 2'; got: $SEEDS" >&2
  exit 2
fi

COMMON_ENV=(
  SEEDS="$SEEDS"
  RSCGRP="$RSCGRP"
  ELAPSE="$ELAPSE"
  BUDGET="$BUDGET"
  NUM_ROUNDS="$NUM_ROUNDS"
  NUM_EPOCHS="$NUM_EPOCHS"
  RESUME="$RESUME"
  SUBMIT=0
)

echo "===== 1/4 Human-Full + VLM-Weak: 2 missing variants ====="
env "${COMMON_ENV[@]}" \
  VARIANTS="no_t alpha0p1" \
  COST_VLM_WEAK=0.02 \
  bash "$EXPERIMENT_DIR/submit_human_full_vlm_weak_variants.sh"

echo "===== 2/4 VLM-Full + VLM-Weak: 3 missing variants ====="
env "${COMMON_ENV[@]}" \
  VARIANTS="no_t alpha0p0 alpha0p1" \
  COST_VLM=0.02 \
  bash "$EXPERIMENT_DIR/submit_vlm_full_weak.sh"

echo "===== 3/4 Ours alpha=0.0: cost 1/20 and 1/100 ====="
env "${COMMON_ENV[@]}" \
  COSTS="0.05 0.01" \
  TRANSITION_ALPHA=0.0 \
  bash "$EXPERIMENT_DIR/submit_ours_w_t.sh"

echo "===== 4/4 Ours alpha=0.1: cost 1/20, 1/50, and 1/100 ====="
env "${COMMON_ENV[@]}" \
  COSTS="0.05 0.02 0.01" \
  TRANSITION_ALPHA=0.1 \
  bash "$EXPERIMENT_DIR/submit_ours_w_t.sh"

JOB_PATHS=(
  "$SRC_DIR/result/B_100/insect_mini/Human_full_VLM_weak/w_o_T/cost_1_50/control/human_full_vlm_weak_no_t_insect_mini_seeds_bulk.sh"
  "$SRC_DIR/result/B_100/insect_mini/Human_full_VLM_weak/w_T/alpha_0_1/cost_1_50/control/human_full_vlm_weak_alpha0p1_insect_mini_seeds_bulk.sh"
  "$SRC_DIR/result/B_100/insect_mini/VLM_full_VLM_weak/w_o_T/cost_1_50/control/vlm_full_weak_no_t_insect_mini_seeds_bulk.sh"
  "$SRC_DIR/result/B_100/insect_mini/VLM_full_VLM_weak/w_T/alpha_0_0/cost_1_50/control/vlm_full_weak_alpha0p0_insect_mini_seeds_bulk.sh"
  "$SRC_DIR/result/B_100/insect_mini/VLM_full_VLM_weak/w_T/alpha_0_1/cost_1_50/control/vlm_full_weak_alpha0p1_insect_mini_seeds_bulk.sh"
  "$SRC_DIR/result/B_100/insect_mini/Ours/w_T/alpha_0_0/cost_1_20/control/ours_t_alpha0p0_insect_mini_cost_1_20_seeds_bulk.sh"
  "$SRC_DIR/result/B_100/insect_mini/Ours/w_T/alpha_0_0/cost_1_100/control/ours_t_alpha0p0_insect_mini_cost_1_100_seeds_bulk.sh"
  "$SRC_DIR/result/B_100/insect_mini/Ours/w_T/alpha_0_1/cost_1_20/control/ours_t_alpha0p1_insect_mini_cost_1_20_seeds_bulk.sh"
  "$SRC_DIR/result/B_100/insect_mini/Ours/w_T/alpha_0_1/cost_1_50/control/ours_t_alpha0p1_insect_mini_cost_1_50_seeds_bulk.sh"
  "$SRC_DIR/result/B_100/insect_mini/Ours/w_T/alpha_0_1/cost_1_100/control/ours_t_alpha0p1_insect_mini_cost_1_100_seeds_bulk.sh"
)

for job_path in "${JOB_PATHS[@]}"; do
  if [[ ! -s "$job_path" ]]; then
    echo "Missing generated job: $job_path" >&2
    exit 1
  fi
  bash -n "$job_path"
done

echo
echo "Insect-mini B=100 missing-experiment plan"
echo "  conventional methods: excluded"
echo "  APFWA: excluded"
echo "  configurations: ${#JOB_PATHS[@]}"
echo "  seeds/configuration: $SEEDS"
echo "  total seed-runs: $(( ${#JOB_PATHS[@]} * 3 ))"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  budget: $BUDGET"

if [[ "$SUBMIT" == "1" ]]; then
  for job_path in "${JOB_PATHS[@]}"; do
    echo "Submitting PJM bulk 0-2: $job_path"
    pjsub --bulk --sparam 0-2 "$job_path"
  done
else
  echo "Dry run only. Review all ten generated jobs; no job was submitted."
fi
