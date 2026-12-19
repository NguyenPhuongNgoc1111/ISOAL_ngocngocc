#!/bin/bash
# Prepare two Oracle-T jobs matched to the existing seed-17 no-T baselines.
set -eo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"
cd "$SRC_DIR"
RSC_RESULT_ROOT="${RSC_RESULT_ROOT:-$SRC_DIR/result/B_100}"
RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
SUBMIT="${SUBMIT:-0}"
if [[ "$SUBMIT" != 0 && "$SUBMIT" != 1 ]]; then
  echo "SUBMIT must be 0 or 1." >&2
  exit 2
fi
if [[ "$RSCGRP" != b-batch || ! "$ELAPSE" =~ ^[0-9]{1,3}:[0-5][0-9]:[0-5][0-9]$ ]]; then
  echo "Use RSCGRP=b-batch and ELAPSE=HHH:MM:SS." >&2
  exit 2
fi
[[ "$RSC_RESULT_ROOT" == /* ]] || RSC_RESULT_ROOT="$SRC_DIR/$RSC_RESULT_ROOT"
export RSC_RESULT_ROOT
for dataset in mammal insect_mini; do
  bash experiments/transition_diagnostics/ours_oracle_seed17_run_one.sh "$dataset" preflight
done
printf -v project_q '%q' "$SRC_DIR"
printf -v result_q '%q' "$RSC_RESULT_ROOT"
JOB_PATHS=()
for dataset in mammal insect_mini; do
  [[ "$dataset" == mammal ]] && prefix=m || prefix=i
  job_name="${prefix}_o_or17"
  control="$RSC_RESULT_ROOT/$dataset/Ours/diagnostics/control"
  job_path="$control/${job_name}_seed0_r0_r5.sh"
  log_path="$control/${job_name}_seed0_r0_r5.out"
  mkdir -p "$control"
  temporary=$(mktemp "$control/.${job_name}.XXXXXX")
  cat > "$temporary" <<EOF
#!/bin/bash
#PJM -N ${job_name}
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${log_path}

set -eo pipefail
cd ${project_q}
export RSC_RESULT_ROOT=${result_q}
bash experiments/transition_diagnostics/ours_oracle_seed17_run_one.sh "${dataset}" run
EOF
  if [[ -e "$job_path" ]]; then
    if ! cmp -s "$temporary" "$job_path"; then
      rm -f "$temporary"
      echo "Existing job differs; review before replacing: $job_path" >&2
      exit 1
    fi
    rm -f "$temporary"
  else
    mv "$temporary" "$job_path"
    chmod 755 "$job_path"
  fi
  bash -n "$job_path"
  JOB_PATHS+=("$job_path")
  echo "Prepared: $job_path"
done
echo "Two Oracle-T jobs; reuse old Ours/no-T baselines."
echo "B=100, VLM cost=1/50, alpha=0.0, Round-0 seed 17, training seed 0."
echo "R0-R5 (6 recorded rounds), 50 epochs/phase; queue=$RSCGRP; elapse=$ELAPSE/job."
if [[ "$SUBMIT" == 1 ]]; then
  for job_path in "${JOB_PATHS[@]}"; do
    pjsub "$job_path"
  done
else
  echo "Dry run only. Review the Oracle seed-17 job scripts before SUBMIT=1."
fi
