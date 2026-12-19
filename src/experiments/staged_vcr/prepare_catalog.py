"""Catalog incomplete Bise/Uchida VCR outputs and prepare staged scripts.

Default mode inventories only. --prepare writes scripts, never calls pjsub.
Completed outputs are listed but do not receive replacement job scripts.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from prepare_step_jobs import SOURCE, export_value, original_python, prepare


DEFAULT_ROOT = SOURCE / "result/B_100/control/validation_5pct_seed42"
DEFAULT_DESTINATION = SOURCE / "result/B_100/control/staged_vcr/catalog"


def completed_rounds(output):
    checkpoint = Path(output) / "checkpoints"
    count = 0
    for round_number in range(1, 7):
        if not (checkpoint / f"round_{round_number}_best.pt").is_file():
            break
        count += 1
    return count


def discover(root):
    candidates = defaultdict(list)
    for original in root.rglob("job.sh"):
        try:
            source = original.read_text()
            project = Path(export_value(source, "ICIP4_PROJECT_ROOT"))
            if project != SOURCE:
                continue
            plan_file = Path(export_value(source, "ROUND0_FRACTION_PLAN"))
            variant = export_value(source, "ROUND0_FRACTION_VARIANT")
            _, entry, _ = original_python(source)
            plan = json.loads(plan_file.read_text())
            output = plan["variants"][variant]["output_dir"]
            candidates[output].append((original, entry.parent.name, plan, variant))
        except (KeyError, ValueError, OSError, StopIteration):
            continue
    return candidates


def build_catalog(root, destination, write):
    entries = []
    for output, originals in sorted(discover(root).items()):
        originals.sort(key=lambda item: item[0].stat().st_mtime, reverse=True)
        _, family, plan, variant = originals[0]
        completed = completed_rounds(output)
        record = {"dataset": plan["dataset"], "percent": plan["percent"],
                  "seed": plan["training_seed"], "variant": variant,
                  "family": family, "output": output, "completed_rounds": completed,
                  "state": "complete" if completed == 6 else "incomplete",
                  "candidates": len(originals)}
        if write and completed < 6:
            slug = hashlib.sha256(output.encode()).hexdigest()[:16]
            errors = []
            for original, _, _, _ in originals:
                try:
                    manifest = prepare(original, destination / slug)
                except (KeyError, ValueError, OSError) as exc:
                    errors.append(f"{original}: {type(exc).__name__}: {exc}")
                else:
                    record["manifest"] = str(destination / slug / "stage_manifest.json")
                    record["original_job"] = str(original)
                    record["stage_count"] = len(manifest["jobs"])
                    break
            if "manifest" not in record:
                record["state"] = "needs_manual_review"
                record["errors"] = errors
        entries.append(record)
    summary = {"total": len(entries), "complete": sum(e["state"] == "complete" for e in entries),
               "prepared": sum("manifest" in e for e in entries),
               "needs_manual_review": sum(e["state"] == "needs_manual_review" for e in entries)}
    if write:
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "catalog.json").write_text(json.dumps({"summary": summary, "jobs": entries}, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    summary = build_catalog(args.root.resolve(), args.destination.resolve(), args.prepare)
    print(json.dumps(summary, sort_keys=True))
    print("NO_JOBS_SUBMITTED")


if __name__ == "__main__":
    main()
