#!/bin/bash
# Generate reviewable job scripts only. Job submission is deliberately manual.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
QWEN_ENV="${QWEN_ENV:-$HOME/miniconda3/envs/icip4-qwen35}"
PREFLIGHT_PYTHON="${PREFLIGHT_PYTHON:-$HOME/miniconda3/envs/genkai/bin/python}"
SAMPLES="${SAMPLES:-8}"
SEED="${SEED:-17}"
ELAPSE="${ELAPSE:-02:00:00}"
CONTROL="$PROJECT_ROOT/result/VLM_label/control/cub200/samples${SAMPLES}_seed${SEED}"
mkdir -p "$CONTROL"

for model in qwen3_8_27b qwen3_5_9b; do
  "$PREFLIGHT_PYTHON" "$SCRIPT_DIR/qwen_cub_genkai.py" --model "$model" --samples "$SAMPLES" \
    --seed "$SEED" --preflight > "$CONTROL/${model}_preflight.json.txt"
  if [[ "$model" == qwen3_8_27b ]]; then name=q38_cub; else name=q35_cub; fi
  JOB="$CONTROL/${model}.sh"
  # %q keeps paths and environment overrides safe when the job is interpreted by bash.
  {
    printf '#!/bin/bash\n#PJM -N %s\n#PJM -L rscgrp=c-batch\n#PJM -L gpu=1\n#PJM -L elapse=%s\n#PJM -j\n#PJM -o %s\n\n' \
      "$name" "$ELAPSE" "$CONTROL/${model}.out"
    printf 'set -euo pipefail\ncd %q\n' "$PROJECT_ROOT"
    printf 'export HF_HOME=%q\n' "$PROJECT_ROOT/result/VLM_label/hf_cache"
    printf 'export HF_HUB_OFFLINE=1\nexport TRANSFORMERS_OFFLINE=1\nexport TOKENIZERS_PARALLELISM=false\nexport OMP_NUM_THREADS=4\nexport MKL_NUM_THREADS=4\n'
    printf 'QWEN_PYTHON=%q\n' "$QWEN_ENV/bin/python"
    printf '[[ -x "$QWEN_PYTHON" ]] || { echo "Separate Qwen environment is missing." >&2; exit 1; }\n'
    printf 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n'
    printf 'exec "$QWEN_PYTHON" -u experiments/local_vlm/qwen_cub_genkai.py --model %q --samples %q --seed %q\n' \
      "$model" "$SAMPLES" "$SEED"
  } > "$JOB"
  chmod 755 "$JOB"
  bash -n "$JOB"
  printf 'PREPARED_JOB %s\n' "$JOB"
done
printf 'PLAN: 2 separate c-batch jobs, 1 GPU each, BF16, no quantization, seed=%s, samples=%s, elapse=%s.\n' \
  "$SEED" "$SAMPLES" "$ELAPSE"
printf 'Environment installation and weight staging must finish before submission. No job was submitted.\n'
