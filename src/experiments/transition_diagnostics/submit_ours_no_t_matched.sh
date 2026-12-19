#!/bin/bash
# Prepare two paired no-T controls. Submission is disabled by default.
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
if [[ "$RSCGRP" != b-batch ]]; then
  echo "The matched Oracle-T pilots used b-batch; keep RSCGRP=b-batch." >&2
  exit 2
fi
if [[ ! "$ELAPSE" =~ ^[0-9]{1,3}:[0-5][0-9]:[0-5][0-9]$ ]]; then
  echo "ELAPSE must be HHH:MM:SS." >&2
  exit 2
fi
if [[ "$RSC_RESULT_ROOT" != /* ]]; then
  RSC_RESULT_ROOT="$SRC_DIR/$RSC_RESULT_ROOT"
fi
export RSC_RESULT_ROOT

# Validate both references/data/code before creating either job.
for dataset in mammal insect_mini; do
  bash experiments/transition_diagnostics/ours_no_t_matched_run_one.sh "$dataset" preflight
done

printf -v project_q '%q' "$SRC_DIR"
printf -v result_q '%q' "$RSC_RESULT_ROOT"
JOB_PATHS=()
for dataset in mammal insect_mini; do
  [[ "$dataset" == mammal ]] && prefix=m || prefix=i
  job_name="${prefix}_o_nt42"
  control="$RSC_RESULT_ROOT/$dataset/Ours/diagnostics/control"
  job_path="$control/${job_name}_seed0_r0_r4.sh"
  log_path="$control/${job_name}_seed0_r0_r4.out"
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
bash experiments/transition_diagnostics/ours_no_t_matched_run_one.sh "${dataset}" run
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

echo "Matched Ours no-T controls: Mammal and Insect-mini; 2 jobs."
echo "Reference: existing Ours Oracle-T pilots, B=100, cost=1/50, alpha=0.0."
echo "Round-0 seed 42 (identical saved indices), training seed 0, R0-R4."
echo "Queue: $RSCGRP; time limit: $ELAPSE per job."
if [[ "$SUBMIT" == 1 ]]; then
  for job_path in "${JOB_PATHS[@]}"; do
    pjsub "$job_path"
  done
else
  echo "Dry run only. Review both job scripts before rerunning with SUBMIT=1."
fi
