"""Prepare a stopped validation job's continuation; submit only with --submit."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(SOURCE), str(SOURCE / "experiments/parallel_vcr"),
               str(SOURCE / "experiments/transition_diagnostics")]
from protocol import CONTROL_REL, ELAPSE, verify_plan, verify_scope
from prepare_aircraft_fraction import atomic_json, immutable_write, sha256
from resume_support import recover_completed_rounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", required=True, help="e.g. mammal/10/seed0/w_T")
    parser.add_argument("--submit", action="store_true")
    options = parser.parse_args()
    control = SOURCE / CONTROL_REL
    initial = json.loads((control / "submission_receipt.json").read_text())
    verify_scope(initial["jobs"])
    found = [job for job in initial["jobs"] if job["key"] == options.key]
    if len(found) != 1:
        raise ValueError("Job key is not one of the 54 reviewed configurations")
    job = found[0]
    if (sha256(job["job_path"]) != job["job_sha256"]
            or sha256(job["plan_path"]) != job["plan_sha256"]):
        raise ValueError("Prepared script or plan changed")
    plan = json.loads(Path(job["plan_path"]).read_text())
    verify_plan(plan)
    record_path = control / "continuation_receipt.json"
    with (control / "continue_submit.lock").open("a") as global_lock:
        fcntl.flock(global_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = json.loads(record_path.read_text()) if record_path.exists() else {"jobs": []}
        attempts = [j for j in record["jobs"] if j["original_key"] == options.key]
        env = os.environ.copy()
        env.pop("PYTHONNOUSERSITE", None)
        queue = subprocess.run(["pjstat"], capture_output=True, text=True, env=env, check=True).stdout
        names = {job["job_name"], *(j["job_name"] for j in attempts)}
        if any(len(line.split()) > 1 and line.split()[1] in names for line in queue.splitlines()):
            raise ValueError("A matching experiment is still running or queued")
        output = Path(job["output_dir"])
        if not output.exists() or not any(output.iterdir()):
            raise ValueError("This configuration has not started; submit its original job instead")
        original_control = Path(job["control"])
        with (original_control / "training.lock").open("a") as training_lock:
            fcntl.flock(training_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            recovered = recover_completed_rounds(plan, job["variant"], original_control)
            if recovered["completed_rounds"] == 6:
                print("ALREADY_COMPLETE_R0_R5", options.key)
                return
            if attempts and attempts[-1]["status"] == "prepared_not_submitted":
                attempt = attempts[-1]
                if attempt["completed_rounds"] != recovered["completed_rounds"]:
                    raise ValueError("Progress changed since the continuation was prepared")
            else:
                if attempts and attempts[-1]["status"] not in ("submitted", "finished"):
                    raise ValueError("Reconcile the previous scheduler response before retrying")
                number = len(attempts) + 1
                short = f"r5{job['dataset'][0]}{job['percent']}{'t' if job['variant'] == 'w_T' else 'n'}{job['training_seed']}a{number}"
                folder = control / "continuations" / job["key"] / f"attempt{number}"
                path, log = folder / "job.sh", folder / "job.out"
                script = Path(job["job_path"]).read_text()
                if f"#PJM -L elapse={ELAPSE}\n" not in script:
                    raise ValueError("Original job does not use the reviewed 60-hour allocation")
                script, a = re.subn(r"^#PJM -N .+$", f"#PJM -N {short}", script, flags=re.M)
                script, b = re.subn(r"^#PJM -o .+$", f"#PJM -o {log}", script, flags=re.M)
                if (a, b) != (1, 1):
                    raise ValueError("Unexpected scheduler script header")
                immutable_write(path, script.encode())
                path.chmod(0o755)
                subprocess.run(["bash", "-n", str(path)], check=True)
                attempt = dict(original_key=job["key"], status="prepared_not_submitted", attempt=number,
                               completed_rounds=recovered["completed_rounds"], next_R=recovered["next_R"],
                               job_name=short, job_path=str(path), job_sha256=sha256(path), log_path=str(log),
                               output_dir=job["output_dir"], cache_control=job["control"],
                               elapse=ELAPSE, node=1, gpus=4, main_training_gpus=1,
                               plan_path=job["plan_path"], plan_sha256=job["plan_sha256"])
                record["jobs"].append(attempt)
                atomic_json(record_path, record)
            if sha256(attempt["job_path"]) != attempt["job_sha256"]:
                raise ValueError("Continuation script changed")
            subprocess.run(["sha256sum", "--check", "--quiet", job["checksums"]], check=True)
            print("CONTINUATION_READY", json.dumps(attempt), flush=True)
            if not options.submit:
                print("DRY_RUN_ONLY_NO_JOB_SUBMITTED", flush=True)
                return
            attempt.update(status="submitting", submitted_at=datetime.datetime.now().astimezone().isoformat())
            atomic_json(record_path, record)
            result = subprocess.run(["pjsub", attempt["job_path"]], env=env, capture_output=True, text=True, timeout=60)
            match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout + result.stderr, re.I)
            attempt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
            if result.returncode or not match:
                attempt["status"] = "needs_reconciliation"
                atomic_json(record_path, record)
                raise RuntimeError("PJM did not return an unambiguous continuation job ID")
            attempt.update(status="submitted", job_id=match.group(1))
            atomic_json(record_path, record)
            print("CONTINUATION_SUBMITTED", options.key, attempt["job_id"], flush=True)


if __name__ == "__main__":
    main()
