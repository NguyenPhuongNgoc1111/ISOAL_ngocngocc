"""Prepare/run four unchanged fraction experiments on one exclusive B node.

This helper never submits or cancels scheduler jobs. Existing per-experiment
commands, initialization files, training settings and output paths are reused.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time


SRC = Path(__file__).resolve().parents[2]
RESULT = SRC / "result/B_100"
CONTROL = RESULT / "control/transition_diagnostics/round0_03_05pct_seed17_node4"
ORIGINAL = RESULT / "control/transition_diagnostics/round0_03_05pct_seed17_submission.json"


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def active_jobs():
    result = subprocess.run(["pjstat"], capture_output=True, text=True, check=True)
    return {parts[0]: parts for line in result.stdout.splitlines()
            if (parts := line.split()) and parts[0].isdigit()}


def validate_files(jobs, inputs):
    for path, digest in inputs.items():
        if sha256(path) != digest:
            raise ValueError(f"An original protocol/input changed: {path}")
    for job in jobs:
        output = Path(job["output_dir"])
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"A configuration has already started: {output}")
        log = Path(job["log_path"])
        if log.exists() and log.stat().st_size:
            raise FileExistsError(f"An original log already contains output: {log}")


def prepare():
    original = json.loads(ORIGINAL.read_text())
    jobs = original["jobs"]
    expected = {(dataset, percent, variant) for dataset in ("mammal", "insect_mini")
                for percent in (3, 5) for variant in ("w_T", "w_o_T")}
    if len(jobs) != 8 or {(j["dataset"], j["percent"], j["variant"]) for j in jobs} != expected:
        raise ValueError("The receipt does not contain precisely the eight reviewed configurations")
    queue = active_jobs()
    inputs = {str(ORIGINAL): sha256(ORIGINAL), str(Path(__file__)): sha256(__file__)}
    for job in jobs:
        current = queue.get(str(job["job_id"]))
        if not current or current[1] != job["job_name"] or current[3] != "QUE":
            raise RuntimeError(f"The original job is no longer queued: {job['job_id']}")
        args = job["args"]
        for key, value in {"budget": 100, "cost_weak": .02, "seed": 0, "round0_selection_seed": 17,
                           "batch_size": 32, "num_epochs": 50, "num_rounds": 6, "device": "cuda:0"}.items():
            if args[key] != value:
                raise ValueError(f"Unexpected {key} in original configuration")
        if args["no_transition_matrix"] != (job["variant"] == "w_o_T"):
            raise ValueError("Original T setting is inconsistent")
        plan_path = Path(job["job_path"]).parent / "paired_plan.json"
        plan = json.loads(plan_path.read_text())
        if plan["variants"][job["variant"]]["args"] != args:
            raise ValueError("Receipt arguments differ from the immutable paired plan")
        inputs[str(plan_path)] = sha256(plan_path)
        inputs[str(job["job_path"])] = sha256(job["job_path"])
        for relative, digest in plan["core_code_sha256"].items():
            inputs[str(SRC / relative)] = digest
        for name, digest in plan["protocol_code_sha256"].items():
            inputs[str(Path(__file__).parent / name)] = digest
        inputs.update(plan["input_sha256"])
    validate_files(jobs, inputs)
    CONTROL.mkdir(parents=True, exist_ok=True)
    plan = {"queue": "b-batch", "nodes_per_job": 1, "gpus_per_node": 4, "elapse": "120:00:00",
            "original_jobs": jobs, "input_sha256": inputs, "training_changes": [],
            "gpu_mapping": "One unchanged experiment per visible GPU; each process sees cuda:0",
            "cpu_mapping": "Divide the allocated CPU affinity into four disjoint sets"}
    path = CONTROL / "bundle_plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise FileExistsError("A different bundle plan was already prepared")
    atomic_json(path, plan)
    checks = CONTROL / "bundle_inputs.sha256"
    checks.write_text(f"{sha256(path)}  {path}\n{sha256(__file__)}  {Path(__file__)}\n")
    for dataset, name in (("mammal", "r035_m4"), ("insect_mini", "r035_i4")):
        script = (f"#!/bin/bash\n#PJM -N {name}\n#PJM -L rscgrp=b-batch\n#PJM -L node=1\n"
                  f"#PJM -L elapse=120:00:00\n#PJM -j\n#PJM -o {CONTROL / (dataset + '_node4.out')}\n\n"
                  f"set -euo pipefail\ncd {shlex.quote(str(SRC))}\n"
                  f"sha256sum -c {shlex.quote(str(checks))}\n"
                  f"exec python3 -u {shlex.quote(str(Path(__file__)))} run --dataset {dataset}\n")
        job = CONTROL / (dataset + "_node4.sh")
        job.write_text(script)
        job.chmod(0o755)
        subprocess.run(["bash", "-n", str(job)], check=True)
        configs = [j for j in jobs if j["dataset"] == dataset]
        print("PREPARED_NODE_JOB", dataset, job, [(j["percent"], j["variant"], j["job_id"]) for j in configs], flush=True)
    print("PREPARATION_PASS: no scheduler jobs submitted or cancelled", flush=True)


def gpu_selectors(visible, discovered):
    selectors = [x.strip() for x in (visible.split(",") if visible else discovered) if x.strip()]
    if len(selectors) != 4 or len(set(selectors)) != 4:
        raise RuntimeError("An exclusive node allocation exposing exactly four distinct GPUs is required")
    return selectors


def run(dataset):
    if not (os.environ.get("PJM_JOBID") or os.environ.get("PJM_JOB_ID")):
        raise RuntimeError("Run this through the prepared exclusive-node scheduler job")
    plan = json.loads((CONTROL / "bundle_plan.json").read_text())
    jobs = [j for j in plan["original_jobs"] if j["dataset"] == dataset]
    if len(jobs) != 4:
        raise ValueError("Exactly four independent experiments must share this allocation")
    lock = (CONTROL / (dataset + ".run.lock")).open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    validate_files(jobs, plan["input_sha256"])
    queue = active_jobs()
    if any(str(job["job_id"]) in queue for job in jobs):
        raise RuntimeError("Original single-GPU jobs are still active; refusing duplicate training")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    discovered = [] if visible else subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).splitlines()
    devices = gpu_selectors(visible, discovered)
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 4:
        raise RuntimeError("The allocated CPU affinity cannot support four workers")
    statuses, children = [], []
    status_path = CONTROL / (dataset + "_worker_status.json")

    def stop_children(signum, frame):
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        raise SystemExit(128 + signum)

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, stop_children)
    try:
        for slot, job in enumerate(jobs):
            affinity = set(cpus[len(cpus) * slot // 4:len(cpus) * (slot + 1) // 4])
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = devices[slot]
            with Path(job["log_path"]).open("ab", buffering=0) as stream:
                child = subprocess.Popen(
                    ["bash", job["job_path"]], cwd=SRC, env=environment, stdin=subprocess.DEVNULL,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
                    preexec_fn=lambda affinity=affinity: os.sched_setaffinity(0, affinity))
            children.append(child)
            statuses.append({"dataset": dataset, "percent": job["percent"], "variant": job["variant"],
                             "pid": child.pid, "visible_gpu": devices[slot], "cpu_affinity": sorted(affinity),
                             "log": job["log_path"], "output": job["output_dir"], "returncode": None})
            print("STARTED_INDEPENDENT_EXPERIMENT", json.dumps(statuses[-1]), flush=True)
        while any(child.poll() is None for child in children):
            for status, child in zip(statuses, children):
                status["returncode"] = child.poll()
            atomic_json(status_path, {"updated_at": datetime.datetime.now().astimezone().isoformat(), "jobs": statuses})
            time.sleep(10)
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for status, child in zip(statuses, children):
            try:
                status["returncode"] = child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                status["returncode"] = child.wait()
        atomic_json(status_path, {"updated_at": datetime.datetime.now().astimezone().isoformat(), "jobs": statuses})
    if any(status["returncode"] != 0 for status in statuses):
        raise RuntimeError("One or more experiments failed; inspect the separate per-experiment logs")
    print("ALL_FOUR_EXPERIMENTS_COMPLETED", dataset, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    parser.add_argument("--dataset", choices=("mammal", "insect_mini"))
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare()
    elif args.dataset:
        run(args.dataset)
    else:
        parser.error("run requires --dataset")
