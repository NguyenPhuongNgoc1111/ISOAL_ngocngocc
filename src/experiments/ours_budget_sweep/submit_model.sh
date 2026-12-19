#!/bin/bash
# Submit two independent CUB200 seed-0 jobs: Ours Full2Weak with B=10 and B=50.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
SUBMIT="${SUBMIT:-0}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
BUDGETS=(10 50)

if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1: $SUBMIT" >&2
  exit 2
fi

for BUDGET in "${BUDGETS[@]}"; do
  PREFLIGHT_ONLY=1 bash "$EXPERIMENT_DIR/run_one.sh" "$BUDGET"
done

JOB_PATHS=()
for BUDGET in "${BUDGETS[@]}"; do
  RESULT_ROOT="$SRC_DIR/result/Ours_B_${BUDGET}"
  OUTPUT_DIR="$RESULT_ROOT/cub200/seed0"
  CONTROL_DIR="$RESULT_ROOT/cub200/control"
  JOB_STEM="ours_b${BUDGET}_cub200_seed0"
  JOB_PATH="$CONTROL_DIR/${JOB_STEM}.sh"
  LOG_PATH="$CONTROL_DIR/${JOB_STEM}.out"
  TEMP_JOB="$JOB_PATH.tmp.$$"

  if [[ -d "$OUTPUT_DIR" ]] && \
     [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Refusing fresh submission because output exists: $OUTPUT_DIR" >&2
    exit 1
  fi

  mkdir -p "$CONTROL_DIR"
  cat > "$TEMP_JOB" <<EOF
#!/bin/bash
#PJM -N ours_b${BUDGET}_cub
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${LOG_PATH}

set -eo pipefail
echo "===== Ours Full2Weak mapped-T: CUB200, seed 0, B=${BUDGET} ====="
cd "${SRC_DIR}"
bash experiments/ours_budget_sweep/run_one.sh "${BUDGET}"
EOF
  chmod +x "$TEMP_JOB"

  if [[ -e "$JOB_PATH" ]]; then
    if cmp -s "$TEMP_JOB" "$JOB_PATH"; then
      rm -f "$TEMP_JOB"
      echo "Reusing unchanged job: $JOB_PATH"
    else
      rm -f "$TEMP_JOB"
      echo "Refusing to replace a job whose settings changed: $JOB_PATH" >&2
      exit 1
    fi
  else
    mv "$TEMP_JOB" "$JOB_PATH"
    echo "Created job: $JOB_PATH"
  fi
  echo "PJM log: $LOG_PATH"
  JOB_PATHS+=("$JOB_PATH")
done

echo "Ours Full2Weak budget-sweep plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  dataset: cub200"
echo "  seed: 0"
echo "  budgets: 10 50"
echo "  VLM-Weak cost: 0.02 (1/50)"
echo "  VLM-Full cost: 0.02 (1/50)"
echo "  Human-Full cost: 1"
echo "  transition alpha: 0.0"
echo "  VLM-Full-to-weak mode: mapped_tweak (dedicated T_full_to_weak)"
echo "  result roots:"
echo "    $SRC_DIR/result/Ours_B_10"
echo "    $SRC_DIR/result/Ours_B_50"
echo "Prepared ${#JOB_PATHS[@]} independent seed-run jobs."

if [[ "$SUBMIT" == "1" ]]; then
  for JOB_PATH in "${JOB_PATHS[@]}"; do
    echo "Submitting PJM job: $JOB_PATH"
    pjsub "$JOB_PATH"
  done
else
  echo "Dry run only. Review both generated files, then rerun with SUBMIT=1."
fi
