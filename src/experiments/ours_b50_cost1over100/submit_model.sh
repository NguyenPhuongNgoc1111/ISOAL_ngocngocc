#!/bin/bash
# Submit one CUB200 seed-0 Full2Weak job with B=50 and VLM cost 1/100.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
SUBMIT="${SUBMIT:-0}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"

if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1: $SUBMIT" >&2
  exit 2
fi

PREFLIGHT_ONLY=1 bash "$EXPERIMENT_DIR/run_one.sh"

RESULT_ROOT="$SRC_DIR/result/Ours_B_50_cost1over100"
OUTPUT_DIR="$RESULT_ROOT/cub200/seed0"
CONTROL_DIR="$RESULT_ROOT/cub200/control"
JOB_STEM="ours_b50_cost1over100_cub200_seed0"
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
#PJM -N o50c100_cub
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${LOG_PATH}

set -eo pipefail
echo "===== Ours Full2Weak mapped-T: CUB200, seed 0, B=50, cost=1/100 ====="
cd "${SRC_DIR}"
bash experiments/ours_b50_cost1over100/run_one.sh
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

echo "Ours Full2Weak B=50/cost=1/100 plan"
echo "  queue: $RSCGRP"
echo "  elapse: $ELAPSE"
echo "  dataset: cub200"
echo "  seed: 0"
echo "  budget: 50"
echo "  VLM-Weak cost: 0.01 (1/100)"
echo "  VLM-Full cost: 0.01 (1/100)"
echo "  Human-Full cost: 1"
echo "  transition alpha: 0.0"
echo "  VLM-Full-to-weak mode: mapped_tweak (dedicated T_full_to_weak)"
echo "  result root: $RESULT_ROOT"
echo "  PJM log: $LOG_PATH"

if [[ "$SUBMIT" == "1" ]]; then
  echo "Submitting PJM job: $JOB_PATH"
  pjsub "$JOB_PATH"
else
  echo "Dry run only. Review the generated file, then rerun with SUBMIT=1."
fi
