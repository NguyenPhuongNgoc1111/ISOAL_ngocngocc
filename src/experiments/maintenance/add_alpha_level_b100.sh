#!/usr/bin/env bash
set -Eeuo pipefail

# Move B=100 transition-enabled results from:
#   result/B_100/<dataset>/<method>/w_T/cost_*/...
# to:
#   result/B_100/<dataset>/<method>/w_T/alpha_0_0/cost_*/...
#
# Default: dry-run. Set APPLY=1 to perform the moves.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result}"
B100_ROOT="$RESULT_ROOT/B_100"
APPLY="${APPLY:-0}"

if [[ "$APPLY" != "0" && "$APPLY" != "1" ]]; then
  echo "ERROR: APPLY must be 0 or 1." >&2
  exit 2
fi

if [[ ! -d "$B100_ROOT" ]]; then
  echo "ERROR: B=100 result root does not exist: $B100_ROOT" >&2
  exit 2
fi

declare -a SOURCES=()
declare -a DESTINATIONS=()

while IFS= read -r -d '' transition_dir; do
  while IFS= read -r -d '' cost_dir; do
    SOURCES+=("$cost_dir")
    DESTINATIONS+=("$transition_dir/alpha_0_0/$(basename "$cost_dir")")
  done < <(
    find "$transition_dir" \
      -mindepth 1 -maxdepth 1 \
      -type d -name 'cost_*' -print0 | sort -z
  )
done < <(find "$B100_ROOT" -type d -name 'w_T' -print0 | sort -z)

if (( ${#SOURCES[@]} == 0 )); then
  echo "ERROR: no direct w_T/cost_* directories were found." >&2
  exit 3
fi

before_files="$(find "$B100_ROOT" -type f | wc -l)"
before_bytes="$(find "$B100_ROOT" -type f -printf '%s\n' | awk '{sum += $1} END {print sum + 0}')"

total_files=0
total_bytes=0

printf 'mode\t%s\n' "$([[ "$APPLY" == "1" ]] && echo APPLY || echo DRY_RUN)"
printf 'B100_root\t%s\n' "$B100_ROOT"
printf 'moves\t%s\n' "${#SOURCES[@]}"
printf '\n%-5s  %-78s  %s\n' "INDEX" "SOURCE" "DESTINATION"

for index in "${!SOURCES[@]}"; do
  source="${SOURCES[$index]}"
  destination="${DESTINATIONS[$index]}"

  if [[ -e "$destination" || -L "$destination" ]]; then
    echo "ERROR: destination already exists: $destination" >&2
    exit 4
  fi

  # Every recorded run in a directory being classified as alpha_0_0 must
  # explicitly confirm that value in its immutable run manifest.
  python - "$source" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
manifests = sorted(root.glob("seed*/run_manifest.json"))
if not manifests:
    raise SystemExit(f"ERROR: no seed run_manifest.json found under {root}")

for path in manifests:
    data = json.loads(path.read_text())
    args = data.get("args", {})
    if args.get("no_transition_matrix") is True:
        raise SystemExit(f"ERROR: no-T run found under w_T: {path}")
    alpha = args.get("transition_matrix_smoothing_alpha")
    if alpha is None:
        transition = data.get("transition_matrices", {})
        if transition.get("enabled") is False:
            raise SystemExit(f"ERROR: disabled transition matrix under w_T: {path}")
        alpha = transition.get("alpha")
    if alpha is None and data.get("variant") == "alpha0p0":
        alpha = 0.0
    if alpha is None or abs(float(alpha)) > 1e-12:
        raise SystemExit(
            f"ERROR: expected alpha=0.0, found {alpha!r}: {path}"
        )
PY

  files="$(find "$source" -type f | wc -l)"
  bytes="$(find "$source" -type f -printf '%s\n' | awk '{sum += $1} END {print sum + 0}')"
  total_files=$((total_files + files))
  total_bytes=$((total_bytes + bytes))

  printf '%-5d  %-78s  %s\n' \
    "$((index + 1))" \
    "${source#$SRC_DIR/}" \
    "${destination#$SRC_DIR/}"
done

printf '\nplanned_files\t%s\n' "$total_files"
printf 'planned_bytes\t%s\n' "$total_bytes"
printf 'B100_files_before\t%s\n' "$before_files"
printf 'B100_bytes_before\t%s\n' "$before_bytes"

if [[ "$APPLY" == "0" ]]; then
  echo
  echo "DRY RUN ONLY: no directory was changed."
  exit 0
fi

stamp="$(date +%Y%m%d_%H%M%S)"
audit_file="$RESULT_ROOT/B_100_alpha_migration_${stamp}.tsv"

{
  printf 'source\tdestination\tfiles\tbytes\n'
  for index in "${!SOURCES[@]}"; do
    source="${SOURCES[$index]}"
    destination="${DESTINATIONS[$index]}"
    files="$(find "$source" -type f | wc -l)"
    bytes="$(find "$source" -type f -printf '%s\n' | awk '{sum += $1} END {print sum + 0}')"
    printf '%s\t%s\t%s\t%s\n' "$source" "$destination" "$files" "$bytes"
  done
} > "$audit_file"

for index in "${!SOURCES[@]}"; do
  source="${SOURCES[$index]}"
  destination="${DESTINATIONS[$index]}"
  mkdir -p "$(dirname "$destination")"
  mv -- "$source" "$destination"
done

after_files="$(find "$B100_ROOT" -type f | wc -l)"
after_bytes="$(find "$B100_ROOT" -type f -printf '%s\n' | awk '{sum += $1} END {print sum + 0}')"
remaining="$(find "$B100_ROOT" -type d -name 'w_T' -exec find {} -mindepth 1 -maxdepth 1 -type d -name 'cost_*' -print \; | wc -l)"

if [[ "$after_files" -ne "$before_files" || "$after_bytes" -ne "$before_bytes" ]]; then
  echo "ERROR: B=100 file totals changed during the move." >&2
  echo "Audit manifest: $audit_file" >&2
  exit 5
fi

if [[ "$remaining" -ne 0 ]]; then
  echo "ERROR: direct w_T/cost_* directories remain after migration." >&2
  exit 5
fi

echo
echo "ALPHA-LAYOUT MIGRATION RESULT: PASS"
echo "moved directories: ${#SOURCES[@]}"
echo "moved files: $total_files"
echo "moved bytes: $total_bytes"
echo "B=100 total files preserved: $after_files"
echo "B=100 total bytes preserved: $after_bytes"
echo "audit manifest: $audit_file"
