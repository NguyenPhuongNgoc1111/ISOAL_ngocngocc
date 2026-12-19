#!/usr/bin/env bash
set -Eeuo pipefail

# Reorganize completed B=100 experiment outputs as:
#   result/B_100/<dataset>/<method>/<variant>/<cost>/<seed>
# Conventional and ISOAL do not have transition/cost levels.
#
# Default: dry-run only.
# Apply:   APPLY=1 bash experiments/maintenance/reorganize_b100_results.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-$SRC_DIR/result}"
APPLY="${APPLY:-0}"

if [[ "$APPLY" != "0" && "$APPLY" != "1" ]]; then
  echo "ERROR: APPLY must be 0 or 1." >&2
  exit 2
fi

if [[ ! -d "$RESULT_ROOT" ]]; then
  echo "ERROR: result root does not exist: $RESULT_ROOT" >&2
  exit 2
fi

B100_ROOT="$RESULT_ROOT/B_100"
STAMP="$(date +%Y%m%d_%H%M%S)"
AUDIT_FILE="$RESULT_ROOT/B_100_migration_${STAMP}.tsv"

declare -a SOURCES=()
declare -a DESTINATIONS=()

add_move() {
  local source="$1"
  local destination="$2"

  [[ -d "$source" ]] || return 0

  SOURCES+=("$source")
  DESTINATIONS+=("$destination")
}

# Conventional: result/Conventional/<strategy>/<dataset>
#            -> result/B_100/<dataset>/Conventional/<strategy>
if [[ -d "$RESULT_ROOT/Conventional" ]]; then
  while IFS= read -r -d '' strategy_dir; do
    strategy="$(basename "$strategy_dir")"
    while IFS= read -r -d '' dataset_dir; do
      dataset="$(basename "$dataset_dir")"
      add_move \
        "$dataset_dir" \
        "$B100_ROOT/$dataset/Conventional/$strategy"
    done < <(find "$strategy_dir" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)
  done < <(find "$RESULT_ROOT/Conventional" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)
fi

# ISOAL: result/ISOAL/<dataset> -> result/B_100/<dataset>/ISOAL
if [[ -d "$RESULT_ROOT/ISOAL" ]]; then
  while IFS= read -r -d '' dataset_dir; do
    dataset="$(basename "$dataset_dir")"
    add_move "$dataset_dir" "$B100_ROOT/$dataset/ISOAL"
  done < <(find "$RESULT_ROOT/ISOAL" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)
fi

add_cost_directories() {
  local source_dataset_root="$1"
  local destination_method_root="$2"

  [[ -d "$source_dataset_root" ]] || return 0

  while IFS= read -r -d '' cost_dir; do
    cost="$(basename "$cost_dir")"
    add_move "$cost_dir" "$destination_method_root/$cost"
  done < <(find "$source_dataset_root" -mindepth 1 -maxdepth 1 -type d -name 'cost_*' -print0 | sort -z)
}

add_variant_tree() {
  local source_variant_root="$1"
  local method="$2"
  local variant="$3"

  [[ -d "$source_variant_root" ]] || return 0

  while IFS= read -r -d '' dataset_dir; do
    dataset="$(basename "$dataset_dir")"
    add_cost_directories \
      "$dataset_dir" \
      "$B100_ROOT/$dataset/$method/$variant"
  done < <(find "$source_variant_root" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)
}

# Human-Full + VLM-Weak. Older Mammal w_T results omitted the w_T level.
if [[ -d "$RESULT_ROOT/Human_full_VLM_weak" ]]; then
  while IFS= read -r -d '' dataset_dir; do
    dataset="$(basename "$dataset_dir")"
    [[ "$dataset" == "w_T" || "$dataset" == "w_o_T" ]] && continue
    add_cost_directories \
      "$dataset_dir" \
      "$B100_ROOT/$dataset/Human_full_VLM_weak/w_T"
  done < <(find "$RESULT_ROOT/Human_full_VLM_weak" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)

  add_variant_tree \
    "$RESULT_ROOT/Human_full_VLM_weak/w_T" \
    "Human_full_VLM_weak" "w_T"
  add_variant_tree \
    "$RESULT_ROOT/Human_full_VLM_weak/w_o_T" \
    "Human_full_VLM_weak" "w_o_T"
fi

# Older Mammal no-T results used a separate top-level method directory.
add_variant_tree \
  "$RESULT_ROOT/Human_full_VLM_weak_w_o_T" \
  "Human_full_VLM_weak" "w_o_T"

# Ours. Older Mammal w_T results omitted the w_T level.
if [[ -d "$RESULT_ROOT/Ours" ]]; then
  while IFS= read -r -d '' dataset_dir; do
    dataset="$(basename "$dataset_dir")"
    [[ "$dataset" == "w_T" || "$dataset" == "w_o_T" ]] && continue
    add_cost_directories \
      "$dataset_dir" \
      "$B100_ROOT/$dataset/Ours/w_T"
  done < <(find "$RESULT_ROOT/Ours" -mindepth 1 -maxdepth 1 -type d -print0 | sort -z)

  add_variant_tree "$RESULT_ROOT/Ours/w_T" "Ours" "w_T"
  add_variant_tree "$RESULT_ROOT/Ours/w_o_T" "Ours" "w_o_T"
fi

add_variant_tree "$RESULT_ROOT/Ours_w_o_T" "Ours" "w_o_T"

# VLM-Full + VLM-Weak already has explicit w_T and w_o_T levels.
add_variant_tree \
  "$RESULT_ROOT/VLM_full_VLM_weak/w_T" \
  "VLM_full_VLM_weak" "w_T"
add_variant_tree \
  "$RESULT_ROOT/VLM_full_VLM_weak/w_o_T" \
  "VLM_full_VLM_weak" "w_o_T"

if (( ${#SOURCES[@]} == 0 )); then
  echo "ERROR: no B=100 source directories were found." >&2
  exit 3
fi

declare -A SEEN_DESTINATIONS=()
total_files=0
total_bytes=0

printf 'mode\t%s\n' "$([[ "$APPLY" == "1" ]] && echo APPLY || echo DRY_RUN)"
printf 'result_root\t%s\n' "$RESULT_ROOT"
printf 'moves\t%s\n' "${#SOURCES[@]}"
printf '\n%-5s  %-78s  %s\n' "INDEX" "SOURCE" "DESTINATION"

for index in "${!SOURCES[@]}"; do
  source="${SOURCES[$index]}"
  destination="${DESTINATIONS[$index]}"

  if [[ -n "${SEEN_DESTINATIONS[$destination]:-}" ]]; then
    echo "ERROR: duplicate destination in plan: $destination" >&2
    exit 4
  fi
  SEEN_DESTINATIONS["$destination"]=1

  if [[ -e "$destination" || -L "$destination" ]]; then
    echo "ERROR: destination already exists: $destination" >&2
    exit 4
  fi

  files="$(find "$source" -type f | wc -l)"
  bytes="$(find "$source" -type f -printf '%s\n' | awk '{sum += $1} END {print sum + 0}')"
  total_files=$((total_files + files))
  total_bytes=$((total_bytes + bytes))

  printf '%-5d  %-78s  %s\n' "$((index + 1))" "${source#$SRC_DIR/}" "${destination#$SRC_DIR/}"
done

printf '\nplanned_files\t%s\n' "$total_files"
printf 'planned_bytes\t%s\n' "$total_bytes"

if [[ "$APPLY" == "0" ]]; then
  echo
  echo "DRY RUN ONLY: no directory was changed."
  echo "After reviewing the plan, run with APPLY=1 to perform the moves."
  exit 0
fi

if [[ -e "$B100_ROOT" || -L "$B100_ROOT" ]]; then
  echo "ERROR: $B100_ROOT appeared after preflight; refusing to continue." >&2
  exit 5
fi

{
  printf 'source\tdestination\tfiles\tbytes\n'
  for index in "${!SOURCES[@]}"; do
    source="${SOURCES[$index]}"
    destination="${DESTINATIONS[$index]}"
    files="$(find "$source" -type f | wc -l)"
    bytes="$(find "$source" -type f -printf '%s\n' | awk '{sum += $1} END {print sum + 0}')"
    printf '%s\t%s\t%s\t%s\n' "$source" "$destination" "$files" "$bytes"
  done
} > "$AUDIT_FILE"

for index in "${!SOURCES[@]}"; do
  source="${SOURCES[$index]}"
  destination="${DESTINATIONS[$index]}"

  mkdir -p "$(dirname "$destination")"
  mv -- "$source" "$destination"
done

# Only remove directories that became empty. No result files are deleted.
for old_root in \
  "$RESULT_ROOT/Conventional" \
  "$RESULT_ROOT/ISOAL" \
  "$RESULT_ROOT/Human_full_VLM_weak" \
  "$RESULT_ROOT/Human_full_VLM_weak_w_o_T" \
  "$RESULT_ROOT/Ours" \
  "$RESULT_ROOT/Ours_w_o_T" \
  "$RESULT_ROOT/VLM_full_VLM_weak"; do
  [[ -d "$old_root" ]] || continue
  find "$old_root" -depth -type d -empty -delete
done

moved_files="$(find "$B100_ROOT" -type f | wc -l)"
moved_bytes="$(find "$B100_ROOT" -type f -printf '%s\n' | awk '{sum += $1} END {print sum + 0}')"

if [[ "$moved_files" -ne "$total_files" || "$moved_bytes" -ne "$total_bytes" ]]; then
  echo "ERROR: post-move totals do not match the preflight totals." >&2
  echo "Audit manifest: $AUDIT_FILE" >&2
  exit 6
fi

echo
echo "MIGRATION RESULT: PASS"
echo "B=100 root: $B100_ROOT"
echo "files: $moved_files"
echo "bytes: $moved_bytes"
echo "audit manifest: $AUDIT_FILE"
echo "B_500, B_1000, Gemini_label, and result/mammal were not touched."
