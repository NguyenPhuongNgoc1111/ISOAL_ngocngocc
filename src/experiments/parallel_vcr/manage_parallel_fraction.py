"""Freeze and submit the eight authorized replacements, one four-GPU node each."""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys


SOURCE = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BACKEND_FILES = ("parallel_vcr.py", "test_parallel_vcr.py", "gpu_validation.py", "train_parallel_fraction.py",
                 "manage_parallel_fraction.py")
CONTROL_REL = Path("result/B_100/control/transition_diagnostics/round0_03_05pct_seed17_parallel_vcr")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def immutable_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Prepared file changed: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def scheduler_env():
    environment = os.environ.copy()
    environment.pop("PYTHONNOUSERSITE", None)
    return environment


def active_jobs():
    result = subprocess.run(["pjstat"], env=scheduler_env(), text=True, capture_output=True, check=True)
    jobs = {}
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[0].isdigit():
            jobs[fields[0]] = {"name": fields[1], "state": fields[3]}
    return jobs


def prepare(project, control, receipt, hours):
    sys.path.insert(0, str(SOURCE / "experiments/transition_diagnostics"))
    from ours_round0_fraction_sweep import PROTOCOL_FILES, verify_plan
    from ours_no_t_matched import command_for
    originals = receipt["original_jobs"]
    expected = {(dataset, percent, variant) for dataset in ("mammal", "insect_mini")
                for percent in (3, 5) for variant in ("w_T", "w_o_T")}
    if len(originals) != 8 or {(j["dataset"], j["percent"], j["variant"]) for j in originals} != expected:
        raise ValueError("Replacement scope is not exactly the eight approved configurations")
    cancelled = {str(item["job_id"]) for item in receipt["cancellations"] if item["returncode"] == 0}
    if cancelled != {str(item["job_id"]) for item in originals}:
        raise ValueError("Original queued jobs were not all cancelled")
    live = active_jobs()
    if any(str(job["job_id"]) in live for job in originals):
        raise ValueError("An original one-GPU job is still active")
    files, plans = {}, {}
    for original in originals:
        initial = Path(original["args"]["round0_full_path"])
        path = initial.parent / "paired_plan.json"
        plan = json.loads(path.read_text())
        verify_plan(plan)
        if plan["variants"][original["variant"]]["args"] != original["args"]:
            raise ValueError("Scientific arguments changed from the cancelled job")
        if plan["initial_count"] != original["initial_count"] or sha256(initial) != original["initial_sha256"]:
            raise ValueError("Original initial-label selection changed")
        plans[(original["dataset"], original["percent"])] = plan
        for name in plan["core_code_sha256"]:
            files[Path(name)] = (SOURCE / name).read_bytes()
        for name in PROTOCOL_FILES:
            relative = Path("experiments/transition_diagnostics") / name
            files[relative] = (SOURCE / relative).read_bytes()
    for name in ("cub200.py", "aircraft.py"):
        files[Path(name)] = (SOURCE / name).read_bytes()
    for name in BACKEND_FILES:
        relative = Path("experiments/parallel_vcr") / name
        files[relative] = (HERE / name).read_bytes()
    hashes = {str(name): hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}
    release_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    release = control / "code" / release_id / "src"
    for relative, data in files.items():
        immutable_write(release / relative, data)
    immutable_write(release.parent / "source_sha256.json", (json.dumps(hashes, indent=2) + "\n").encode())
    frozen_backend = release / "experiments/parallel_vcr"
    jobs = []
    for old in originals:
        dataset, percent, variant = old["dataset"], old["percent"], old["variant"]
        plan = plans[(dataset, percent)]
        identifier = f"{'m' if dataset == 'mammal' else 'i'}_r{percent}{'t' if variant == 'w_T' else 'n'}_4g"
        folder = control / "jobs" / release_id / identifier
        folder.mkdir(parents=True, exist_ok=True)
        output = Path(old["output_dir"])
        if output.exists() and any(output.iterdir()):
            prior = output / "run_manifest.json"
            if not prior.is_file() or json.loads(prior.read_text()).get("execution_backend", {}).get("name") != "parallel_vcr_4gpu_v1":
                raise ValueError(f"Unrelated output already exists: {output}")
        sources = {str(release / name): value for name, value in hashes.items()}
        sources.update(plan["input_sha256"])
        sources[plan["plan_path"]] = sha256(plan["plan_path"])
        checksums = folder / "inputs.sha256"
        immutable_write(checksums, "".join(f"{value}  {path}\n" for path, value in sorted(sources.items())).encode())
        command = command_for(old["args"])
        command[1] = str(frozen_backend / "train_parallel_fraction.py")
        path, log = folder / f"{identifier}.sh", folder / f"{identifier}.out"
        script = (
            f"#!/bin/bash\n#PJM -N {identifier}\n#PJM -L rscgrp=b-batch\n"
            f"#PJM -L node=1\n#PJM -L elapse={hours}:00:00\n"
            f"#PJM -j\n#PJM -o {log}\n\nset -eo pipefail\n"
            f"cd {shlex.quote(str(project))}\n"
            "export BASHRCSOURCED=\"${BASHRCSOURCED:-0}\"\n"
            'source "$HOME/miniconda3/etc/profile.d/conda.sh"\nconda activate genkai\n'
            "if type module >/dev/null 2>&1; then module load cuda; fi\n"
            "export PYTHONUNBUFFERED=1\nexport HF_HUB_OFFLINE=1\n"
            f"export ICIP4_PROJECT_ROOT={shlex.quote(str(project))}\n"
            f"export ROUND0_FRACTION_PLAN={shlex.quote(plan['plan_path'])}\n"
            f"export ROUND0_FRACTION_VARIANT={shlex.quote(variant)}\n"
            f"export ICIP4_VCR_CONTROL={shlex.quote(str(folder))}\n"
            f"sha256sum --check --quiet {shlex.quote(str(checksums))}\n"
            f"python -u {shlex.quote(str(frozen_backend / 'gpu_validation.py'))} "
            f"--output {shlex.quote(str(folder / 'gpu_validation.json'))}\n"
            f"exec {shlex.join(command)}\n")
        immutable_write(path, script.encode())
        path.chmod(0o755)
        subprocess.run(["bash", "-n", str(path)], check=True)
        jobs.append({"dataset": dataset, "percent": percent, "variant": variant,
                     "replaces": old["job_id"], "job_name": identifier,
                     "job_path": str(path), "job_sha256": sha256(path), "log_path": str(log),
                     "output_dir": str(output), "control": str(folder), "original_args": old["args"],
                     "queue": "b-batch", "node": 1, "gpus": 4, "elapse": f"{hours}:00:00",
                     "release": str(release), "release_id": release_id,
                     "main_training_gpus": 1, "parallel_stage": "VCR auxiliary fits of one configuration"})
    immutable_write(control / "plans" / f"{release_id}_{hours}h.json", (json.dumps(jobs, indent=2) + "\n").encode())
    print("PREPARATION_PASS", release_id, "8 configurations; 4 GPUs/configuration; immutable core and original arguments", flush=True)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=SOURCE)
    parser.add_argument("--hours", type=int, default=72, choices=(48, 72, 96, 120))
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    project = args.project_root.resolve()
    control = project / CONTROL_REL
    receipt_path = control / "replacement_receipt.json"
    with (control / "replacement.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = json.loads(receipt_path.read_text())
        jobs = prepare(project, control, receipt, args.hours)
        if not args.submit:
            for job in jobs:
                print("PREPARED", job["job_name"], job["job_path"], flush=True)
            return
        # Existing receipt entries make retries idempotent; never blindly
        # resubmit if a scheduler response or connection was ambiguous.
        for job in jobs:
            key = (job["dataset"], job["percent"], job["variant"])
            previous = [value for value in receipt["new_jobs"]
                        if (value["dataset"], value["percent"], value["variant"]) == key
                        and value.get("status") != "rejected_no_job_created"]
            if previous:
                if previous[-1].get("job_id"):
                    print("ALREADY_SUBMITTED", previous[-1]["job_id"], job["job_name"], flush=True)
                    continue
                raise ValueError("A prior submission needs scheduler reconciliation before retry")
            if sha256(job["job_path"]) != job["job_sha256"]:
                raise ValueError("Generated job changed before submission")
            attempt = dict(job, status="submitting", submitted_at=datetime.datetime.now().astimezone().isoformat())
            receipt["new_jobs"].append(attempt)
            save_json(receipt_path, receipt)
            result = subprocess.run(["pjsub", job["job_path"]], env=scheduler_env(),
                                    text=True, capture_output=True, timeout=90)
            attempt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
            match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout, re.I)
            if result.returncode != 0 or not match:
                attempt["status"] = "needs_reconciliation"
                save_json(receipt_path, receipt)
                raise RuntimeError(f"Scheduler submission failed: {result.stdout} {result.stderr}")
            attempt.update(status="submitted", job_id=match.group(1))
            save_json(receipt_path, receipt)
            print("SUBMITTED", attempt["job_id"], job["job_name"], "node=1 gpus=4", flush=True)
        receipt["status"] = "eight_four_gpu_replacements_submitted"
        save_json(receipt_path, receipt)


if __name__ == "__main__":
    main()
