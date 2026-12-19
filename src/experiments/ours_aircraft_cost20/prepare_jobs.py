"""Prepare/verify three cost-1/20 jobs from the completed cost-1/50 frozen release."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
CONTROL_REL = Path("result/B_100/control/validation_5pct_seed42/ours_aircraft_10pct_cost_1_20_seed012_60h")
REF_REL = Path("result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr")
OWN = ("cost_protocol.py", "train.py", "prepare_jobs.py", "audit_prepared.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):
        value = value.encode()
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError("Refusing to overwrite prepared artifact: " + str(path))
    else:
        path.write_bytes(value)


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def load_protocol(snapshot):
    sys.path.insert(0, str(Path(snapshot) / "experiments/ours_aircraft_cost20"))
    import cost_protocol
    return cost_protocol


def prepare():
    control = PROJECT / CONTROL_REL
    references = [json.loads((PROJECT / REF_REL / ("plans/aircraft/r10/seed%d/paired_plan.json" % s)).read_text()) for s in (0, 1, 2)]
    first = references[0]
    contents = {}
    for name, digest in first["snapshot_sha256"].items():
        path = Path(first["snapshot_root"]) / name
        if sha(path) != digest:
            raise ValueError("Completed reference source changed: " + name)
        contents[name] = path.read_bytes()
    for name in OWN:
        contents["experiments/ours_aircraft_cost20/" + name] = (HERE / name).read_bytes()
    hashes = {name: hashlib.sha256(value).hexdigest() for name, value in contents.items()}
    identifier = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    snapshot = control / "code" / identifier / "src"
    for name, value in contents.items():
        immutable(snapshot / name, value)
    cp = load_protocol(snapshot)
    from ours_no_t_matched import command_for
    jobs = []
    for seed, reference in enumerate(references):
        if reference["initial_sha256"] != first["initial_sha256"] or reference["matrices"] != first["matrices"]:
            raise ValueError("Seeds must share the same R0 and T matrices")
        plan = cp.build_plan(reference, PROJECT, snapshot, hashes)
        cp.verify_plan(plan)
        out = Path(plan["variants"]["w_T"]["output_dir"])
        if out.exists() and any(out.iterdir()):
            raise ValueError("Existing experiment output requires explicit resume: " + str(out))
        plan_path = Path(plan["plan_path"])
        immutable(plan_path, json.dumps(plan, indent=2, sort_keys=True) + "\n")
        name = "o20a%d_4g" % seed
        folder = control / "jobs" / identifier / name
        job_path, log = folder / "job.sh", folder / "job.out"
        checks = {str(snapshot / n): digest for n, digest in hashes.items()}
        checks.update(plan["input_sha256"])
        checks[str(plan_path)] = sha(plan_path)
        checksum = folder / "inputs.sha256"
        immutable(checksum, "".join("%s  %s\n" % (digest, p) for p, digest in sorted(checks.items())))
        command = command_for(plan["variants"]["w_T"]["args"])
        python = PROJECT.parents[1] / "miniconda3/envs/genkai/bin/python"
        command[0] = str(python)
        command[1] = str(snapshot / "experiments/ours_aircraft_cost20/train.py")
        script = "\n".join([
            "#!/bin/bash", "#PJM -N " + name, "#PJM -L rscgrp=b-batch", "#PJM -L node=1",
            "#PJM -L elapse=60:00:00", "#PJM -j", "#PJM -o " + str(log), "", "set -eo pipefail",
            "unset PYTHONNOUSERSITE PYTHONHOME PYTHONPATH",
            "export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1",
            "cd " + shlex.quote(str(PROJECT)),
            "export ICIP4_PROJECT_ROOT=" + shlex.quote(str(PROJECT)),
            "export ROUND0_FRACTION_PLAN=" + shlex.quote(str(plan_path)),
            "export ROUND0_FRACTION_VARIANT=w_T",
            "export ICIP4_VCR_CONTROL=" + shlex.quote(str(folder)),
            "sha256sum --check --quiet " + shlex.quote(str(checksum)),
            shlex.join([str(python), "-u", str(snapshot / "experiments/parallel_vcr/gpu_validation.py"), "--output", str(folder / "gpu_validation.json")]),
            "exec " + shlex.join(command), ""])
        immutable(job_path, script)
        job_path.chmod(0o755)
        subprocess.run(["bash", "-n", str(job_path)], check=True)
        jobs.append(dict(key="aircraft/10/cost1over20/seed%d/w_T" % seed,
            dataset="aircraft", percent=10, training_seed=seed, variant="w_T", cost_VLM=.05,
            args=plan["variants"]["w_T"]["args"], output_dir=str(out), job_name=name,
            job_path=str(job_path), job_sha256=sha(job_path), log_path=str(log), control=str(folder),
            plan_path=str(plan_path), plan_sha256=sha(plan_path), checksums=str(checksum),
            queue="b-batch", node=1, gpus=4, main_training_gpus=1, elapse="60:00:00",
            resume_policy=plan["resume_policy"]))
    record = dict(status="PREPARED_NOT_SUBMITTED", jobs=jobs, submitted_jobs={},
        source_snapshot=str(snapshot), source_reference_control=str(PROJECT / REF_REL),
        prepared_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    immutable(control / "submission_receipt.json", json.dumps(record, indent=2, sort_keys=True) + "\n")
    verify()
    print("PREPARED_3_AIRCRAFT_COST20_JOBS_NO_SUBMISSION", flush=True)


def verify():
    control = PROJECT / CONTROL_REL
    receipt = json.loads((control / "submission_receipt.json").read_text())
    if len(receipt["jobs"]) != 3 or {j["training_seed"] for j in receipt["jobs"]} != {0, 1, 2}:
        raise ValueError("Expected exactly three cost-1/20 Ours + T jobs")
    cp = load_protocol(receipt["source_snapshot"])
    for j in receipt["jobs"]:
        if sha(j["job_path"]) != j["job_sha256"] or sha(j["plan_path"]) != j["plan_sha256"]:
            raise ValueError("Reviewed script or plan changed")
        plan = json.loads(Path(j["plan_path"]).read_text())
        cp.verify_plan(plan)
        if j["args"] != plan["variants"]["w_T"]["args"]:
            raise ValueError("Receipt differs from runtime arguments")
        subprocess.run(["bash", "-n", j["job_path"]], check=True)
        subprocess.run(["sha256sum", "--check", "--quiet", j["checksums"]], check=True)
    print("VERIFIED_3_AIRCRAFT_COST20_JOBS", flush=True)
    return receipt


def submit():
    receipt = verify()
    control = PROJECT / CONTROL_REL
    audit = json.loads((control / "cpu_integration_audit.json").read_text())
    if audit["status"] != "PASS" or audit["source_snapshot"] != receipt["source_snapshot"]:
        raise ValueError("The prepared release has not passed its CPU integration audit")
    env = {k:v for k,v in os.environ.items() if k not in ("PYTHONNOUSERSITE", "PYTHONPATH", "PYTHONHOME")}
    for j in receipt["jobs"]:
        prior = receipt["submitted_jobs"].get(j["key"])
        if prior:
            if prior.get("status") == "submitted" and prior.get("job_id"):
                print("ALREADY_SUBMITTED", j["key"], prior["job_id"], flush=True)
                continue
            raise ValueError("Reconcile the previous scheduler response before retrying")
        listing = subprocess.run(["pjstat"], env=env, capture_output=True, text=True, check=True).stdout
        if any(len(x.split()) > 1 and x.split()[1] == j["job_name"] for x in listing.splitlines()):
            raise ValueError("This configuration is already queued or running")
        out = Path(j["output_dir"])
        if out.exists() and any(out.iterdir()):
            raise ValueError("Unrecorded output already exists")
        attempt = dict(status="submitting", attempted_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        receipt["submitted_jobs"][j["key"]] = attempt
        atomic(control / "submission_receipt.json", receipt)
        result = subprocess.run(["pjsub", j["job_path"]], capture_output=True, text=True, env=env, timeout=60)
        attempt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout + result.stderr, re.I)
        if result.returncode or not match:
            attempt["status"] = "needs_reconciliation"
            atomic(control / "submission_receipt.json", receipt)
            raise RuntimeError("Submission needs reconciliation: " + result.stdout + result.stderr)
        attempt.update(status="submitted", job_id=match.group(1))
        atomic(control / "submission_receipt.json", receipt)
        print("SUBMITTED", j["key"], attempt["job_id"], flush=True)
    receipt["status"] = "SUBMITTED"
    atomic(control / "submission_receipt.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--verify", action="store_true")
    choice.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    control = PROJECT / CONTROL_REL
    control.mkdir(parents=True, exist_ok=True)
    with (control / "prepare_submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        submit() if args.submit else verify() if args.verify else prepare()
