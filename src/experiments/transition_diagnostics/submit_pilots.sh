#!/bin/bash
# Prepare eight seed-0/R0-R4 transition diagnostic jobs. Default: dry run.
set -eo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC_DIR="$(cd "$EXPERIMENT_DIR/../.." && pwd)"

RSCGRP="${RSCGRP:-b-batch}"
ELAPSE="${ELAPSE:-120:00:00}"
SUBMIT="${SUBMIT:-0}"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result/B_100}"

if [[ "$SUBMIT" != "0" && "$SUBMIT" != "1" ]]; then
  echo "SUBMIT must be 0 or 1." >&2
  exit 2
fi
if [[ "$RESULT_ROOT" != /* ]]; then
  RESULT_ROOT="$SRC_DIR/$RESULT_ROOT"
fi

declare -A METHOD_DIR=(
  [vfvw]=VLM_full_VLM_weak
  [ours]=Ours
)
declare -A SOURCE_TAG=(
  [round0]=round0_T_seed42
  [oracle_train]=oracle_T_round0_seed42
)
declare -A JOB_NAME=(
  [mammal_vfvw_round0]=m_vf_t42
  [mammal_vfvw_oracle_train]=m_vf_orc
  [mammal_ours_round0]=m_o_t42
  [mammal_ours_oracle_train]=m_o_orc
  [insect_mini_vfvw_round0]=i_vf_t42
  [insect_mini_vfvw_oracle_train]=i_vf_orc
  [insect_mini_ours_round0]=i_o_t42
  [insect_mini_ours_oracle_train]=i_o_orc
)

JOB_PATHS=()
for dataset in mammal insect_mini; do
  for method in vfvw ours; do
    for source in round0 oracle_train; do
      method_dir="${METHOD_DIR[$method]}"
      source_tag="${SOURCE_TAG[$source]}"
      key="${dataset}_${method}_${source}"
      job_name="${JOB_NAME[$key]}"
      control_dir="$RESULT_ROOT/$dataset/$method_dir/diagnostics/control"
      output_dir="$RESULT_ROOT/$dataset/$method_dir/diagnostics/$source_tag/cost_1_50/seed0"
      job_stem="${job_name}_seed0_r0_r4"
      job_path="$control_dir/$job_stem.sh"
      log_path="$control_dir/$job_stem.out"
      temp_job="$job_path.tmp.$$"

      if [[ -d "$output_dir" ]] && \
         [[ -n "$(find "$output_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        echo "Refusing fresh pilot because output exists: $output_dir" >&2
        exit 1
      fi

      mkdir -p "$control_dir"
      cat > "$temp_job" <<EOF
#!/bin/bash
#PJM -N ${job_name}
#PJM -L rscgrp=${RSCGRP}
#PJM -L gpu=1
#PJM -L elapse=${ELAPSE}
#PJM -j
#PJM -o ${log_path}

set -eo pipefail
cd "${SRC_DIR}"
export RSC_RESULT_ROOT="${RESULT_ROOT}"
export TRAIN_SEED=0
export ROUND0_SEED=42
export BUDGET=100
export COST_VLM=0.02
export NUM_ROUNDS=5
export NUM_EPOCHS=50
export RESUME=0
bash experiments/transition_diagnostics/run_one.sh \
  "${dataset}" "${method}" "${source}"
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
        echo "Created job: $job_path"
      fi
      echo "  log: $log_path"
      JOB_PATHS+=("$job_path")
    done
  done
done

echo "Transition diagnostic pilot plan"
echo "  datasets: Mammal, Insect-mini"
echo "  methods: VLM-Full+VLM-Weak, Ours"
echo "  T sources: Round0 seed 42, Oracle train"
echo "  training seed: 0"
echo "  Round 0: 3 Human-Full/class, selection seed 42"
echo "  rounds: R0-R4 (NUM_ROUNDS=5)"
echo "  B=100, VLM cost=1/50, alpha=0.0"
echo "  queue: $RSCGRP; elapse: $ELAPSE"
echo "Prepared ${#JOB_PATHS[@]} jobs."

if [[ "$SUBMIT" == "1" ]]; then
  for job_path in "${JOB_PATHS[@]}"; do
    echo "Submitting: $job_path"
    pjsub "$job_path"
  done
else
  echo "Dry run only. Review all generated jobs; nothing was submitted."
fi
