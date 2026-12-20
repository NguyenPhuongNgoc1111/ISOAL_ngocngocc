"""Prepare reviewable Genkai VCR/main job scripts from one existing job.

No job is submitted or cancelled. Run on the local mirror, then copy this
directory and stage_runner.py to the matching Genkai project tree.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
from stage_runner import SUPPORTED_ENTRIES, scientific_cli


SOURCE = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("stage_runner.py")
IMAGE_CACHE = RUNNER.with_name("image_cache.py")
PARALLEL_FEATURES = RUNNER.with_name("parallel_features.py")
SELECTION_HANDOFF = RUNNER.with_name("selection_handoff.py")
FAMILY_CODES = {
    "validation_5pct": "ov", "mammal_insect_10pct": "mi",
    "mammal_isoal_icip_5pct": "mm", "insect_isoal_icip_5pct": "im",
    "icip_aircraft_10pct": "ia", "isoal_aircraft_10pct": "sa",
    "ours_aircraft_cost20": "a2", "ours_aircraft_cost20_uchida": "u2",
    "ours_aircraft_cost100_uchida": "u1",
    "ours_mammal_insect_costs_5pct": "oc",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_value(source, key):
    matches = re.findall(rf"^export {re.escape(key)}=(.+)$", source, flags=re.MULTILINE)
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {key} export in the original job")
    words = shlex.split(matches[0])
    if len(words) != 1:
        raise ValueError(f"Invalid {key} export")
    return words[0]


def original_python(source):
    matches = [line for line in source.splitlines() if line.startswith("exec ")]
    if len(matches) != 1:
        raise ValueError("Expected one original Python exec command")
    words = shlex.split(matches[0])
    entry_index = 3 if len(words) > 2 and words[2] == "-u" else 2
    if len(words) <= entry_index:
        raise ValueError("Original Python entry point is missing")
    entry = Path(words[entry_index])
    if (entry.parent.parent.name != "experiments" or
            SUPPORTED_ENTRIES.get(entry.parent.name, (None,))[0] != entry.name):
        raise ValueError("Original entry point is not a reviewed four-GPU VCR protocol")
    return words[1], entry, words[entry_index + 1:]


def job_hours(dataset, stage, original_hours):
    if stage == "vcr":
        return original_hours
    return {"aircraft": 6, "cub200": 6, "mammal": 12, "insect_mini": 12}[dataset]


def stage_sequence(rounds):
    sequence = [("round0", 0)]
    for round_index in rounds[1:]:
        sequence.extend((("vcr", round_index), ("train", round_index)))
    return sequence


def prepare(original_job, destination):
    original_job = original_job.resolve(strict=True)
    original = original_job.read_text()
    project = Path(export_value(original, "ICIP4_PROJECT_ROOT"))
    remote_plan = Path(export_value(original, "ROUND0_FRACTION_PLAN"))
    variant = export_value(original, "ROUND0_FRACTION_VARIANT")
    remote_control = Path(export_value(original, "ICIP4_VCR_CONTROL"))
    python, remote_entry, original_args = original_python(original)
    if not remote_plan.is_relative_to(project):
        raise ValueError("Original plan is outside the project root")
    local_plan = SOURCE / remote_plan.relative_to(project)
    plan = json.loads(local_plan.read_text())
    resources = (plan.get("queue"), plan.get("node"), plan.get("gpus"))
    expected = (("c-batch", None, 2) if remote_entry.parent.name == "isoal_aircraft_10pct"
                else ("b-batch", 1, 4))
    if (plan["plan_path"] != str(remote_plan) or plan["project_root"] != str(project)
            or variant not in plan["variants"] or resources != expected
            or remote_entry.parent.parent.parent != Path(plan["snapshot_root"])):
        raise ValueError("Original job and mirrored plan disagree")
    if original_args != scientific_cli(plan["variants"][variant]["args"]):
        raise ValueError("Original job scientific arguments differ from the frozen plan")
    if plan["recorded_rounds"] != list(range(len(plan["recorded_rounds"]))):
        raise ValueError("Recorded rounds must be consecutive from R0")
    elapse = re.findall(r"^#PJM -L elapse=(\d+):\d+:\d+$", original, flags=re.MULTILINE)
    if len(elapse) != 1:
        raise ValueError("Original job has no unambiguous elapsed-time limit")
    original_hours = int(elapse[0])
    if not 1 <= original_hours <= 168:
        raise ValueError("Unexpected original elapsed-time limit")
    variant_code = "t" if variant == "w_T" else "n"
    identifier = (f"{FAMILY_CODES[remote_entry.parent.name]}{plan['dataset'][0]}"
                  f"{plan['percent']}{variant_code}s{plan['training_seed']}")
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    remote_destination = project / destination.relative_to(SOURCE)
    remote_runner = project / "experiments/staged_vcr/stage_runner.py"
    remote_image_cache = remote_runner.with_name(IMAGE_CACHE.name)
    remote_parallel_features = remote_runner.with_name(PARALLEL_FEATURES.name)
    remote_selection_handoff = remote_runner.with_name(SELECTION_HANDOFF.name)
    runtime_prefixes = (
        "source ", "conda activate ", "unset PYTHONNOUSERSITE",
        "export BASHRCSOURCED=", "export HF_HUB_OFFLINE=",
        "export PYTHONUNBUFFERED=", "sha256sum --check --quiet ",
    )
    runtime_lines = [line for line in original.splitlines()
                     if line.startswith(runtime_prefixes)]
    if not runtime_lines:
        raise ValueError("Original job has no runtime or input verification lines")
    sequence = stage_sequence(plan["recorded_rounds"])
    jobs = []
    for ordinal, (mode, round_index) in enumerate(sequence, 1):
        stage_letter = {"round0": "r", "vcr": "q", "train": "t"}[mode]
        stem = f"sv{identifier}{round_index}{stage_letter}"
        script = destination / f"{ordinal:02d}_{mode}_r{round_index}.sh"
        remote_log = remote_destination / f"{stem}.out"
        resource = (("gpu=2" if expected[0] == "c-batch" else "node=1")
                    if mode == "vcr" else "gpu=1")
        hours = job_hours(plan["dataset"], mode, original_hours)
        command = [python, str(remote_runner), "--plan", str(remote_plan),
                   "--entry", str(remote_entry),
                   "--variant", variant, "--mode", mode, "--round", str(round_index),
                   "--control", str(remote_control)]
        checks = [(RUNNER, remote_runner), (IMAGE_CACHE, remote_image_cache),
                  (SELECTION_HANDOFF, remote_selection_handoff)]
        if mode == "vcr":
            checks.append((PARALLEL_FEATURES, remote_parallel_features))
        verified_inputs = [
            f"printf '%s  %s\\n' {shlex.quote(sha256(local))} {shlex.quote(str(remote))} | sha256sum --check --quiet"
            for local, remote in checks
        ]
        lines = ["#!/bin/bash", f"#PJM -N {stem}", f"#PJM -L rscgrp={plan['queue']}",
                 f"#PJM -L {resource}", f"#PJM -L elapse={hours:02d}:00:00",
                 "#PJM -j", f"#PJM -o {remote_log}", "", "set -eo pipefail",
                 f"cd {shlex.quote(str(project))}", *runtime_lines,
                 "if type module >/dev/null 2>&1; then module load cuda; fi",
                 *verified_inputs,
                 "exec " + shlex.join(command), ""]
        script.write_text("\n".join(lines))
        subprocess.run(["bash", "-n", str(script)], check=True)
        jobs.append({"step": ordinal, "mode": mode, "round": round_index,
                     "resources": resource, "hours_limit": hours, "script": str(script),
                     "remote_script": str(remote_destination / script.name),
                     "sha256": sha256(script)})
    manifest = {"protocol": "staged_vcr_4gpu_query_1gpu_main_v1",
                "original_job": str(original_job), "original_job_sha256": sha256(original_job),
                "plan": str(remote_plan), "mirrored_plan_sha256": sha256(local_plan),
                "entry": str(remote_entry),
                "variant": variant, "dataset": plan["dataset"],
                "entry_family": remote_entry.parent.name,
                "percent": plan["percent"], "training_seed": plan["training_seed"],
                "runner": str(remote_runner), "runner_sha256": sha256(RUNNER),
                "image_cache": str(remote_image_cache), "image_cache_sha256": sha256(IMAGE_CACHE),
                "parallel_features": str(remote_parallel_features),
                "parallel_features_sha256": sha256(PARALLEL_FEATURES),
                "selection_handoff": str(remote_selection_handoff),
                "selection_handoff_sha256": sha256(SELECTION_HANDOFF),
                "existing_vcr_cache": str(remote_control), "jobs": jobs,
                "submission": "Not submitted. Check current checkpoints and pending_query files before creating a step chain."}
    (destination / "stage_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-job", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.original_job, args.destination)
    print("STAGED_SCRIPTS_PREPARED", manifest["dataset"], manifest["percent"],
          manifest["training_seed"], manifest["variant"], len(manifest["jobs"]))
    print("NO_JOBS_SUBMITTED")


if __name__ == "__main__":
    main()
