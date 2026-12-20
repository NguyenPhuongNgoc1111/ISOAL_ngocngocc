"""Print or explicitly submit one verified Genkai VCR/train step chain.

The default is read-only. --execute is required to call pjsub. A nonzero
preceding step prevents every dependent later step from starting.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validated_jobs(manifest_path, execute, first_step):
    manifest = json.loads(Path(manifest_path).read_text())
    jobs = manifest["jobs"]
    if (manifest["protocol"] != "staged_vcr_4gpu_query_1gpu_main_v1"
            or [job["step"] for job in jobs] != list(range(1, len(jobs) + 1))
            or len(jobs) != 11 or not 1 <= first_step <= len(jobs)):
        raise ValueError("Invalid staged job sequence or first step")
    for job in jobs:
        path = Path(job["remote_script"] if execute else job["script"])
        if sha256(path) != job["sha256"]:
            raise ValueError(f"Job script changed: {path}")
        expected = "gpu=1" if job["mode"] != "vcr" else (
            "gpu=2" if manifest["entry_family"] == "isoal_aircraft_10pct" else "node=1")
        if job["resources"] != expected:
            raise ValueError(f"Wrong resource request in step {job['step']}")
    if execute:
        if sha256(manifest["runner"]) != manifest["runner_sha256"]:
            raise ValueError("Remote stage runner differs from the reviewed script")
        if "image_cache" in manifest and sha256(manifest["image_cache"]) != manifest["image_cache_sha256"]:
            raise ValueError("Remote image cache differs from the reviewed script")
        if "parallel_features" in manifest and sha256(manifest["parallel_features"]) != manifest["parallel_features_sha256"]:
            raise ValueError("Remote feature extractor differs from the reviewed script")
        if "selection_handoff" in manifest and sha256(manifest["selection_handoff"]) != manifest["selection_handoff_sha256"]:
            raise ValueError("Remote selection handoff differs from the reviewed script")
        if sha256(manifest["plan"]) != manifest["mirrored_plan_sha256"]:
            raise ValueError("Remote scientific plan differs from the reviewed plan")
    return manifest, jobs[first_step - 1:]


def submit(jobs):
    job_id = None
    for number, job in enumerate(jobs, 1):
        if number == 1:
            parameter = "sn=1"
        else:
            parameter = f"jid={job_id},sn={number},sd=ec!=0:after:{number - 1}"
        command = ["pjsub", "--step", "--sparam", parameter, job["remote_script"]]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        print(result.stdout.strip(), flush=True)
        if number == 1:
            match = re.search(r"\bJob\s+(\d+)_1\s+submitted\b", result.stdout)
            if not match:
                raise RuntimeError("First step was submitted but its parent ID could not be parsed")
            job_id = match.group(1)
    return job_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--from-step", type=int, default=1)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest, jobs = validated_jobs(args.manifest, args.execute, args.from_step)
    if not args.execute:
        for number, job in enumerate(jobs, 1):
            parameter = ("sn=1" if number == 1 else
                         f"jid=<PARENT_ID>,sn={number},sd=ec!=0:after:{number - 1}")
            print("pjsub --step --sparam", parameter, job["remote_script"])
        print("DRY_RUN_ONLY", manifest["dataset"], manifest["percent"],
              manifest["training_seed"], manifest["variant"])
        return
    parent = submit(jobs)
    print("STAGED_CHAIN_SUBMITTED", parent, len(jobs))


if __name__ == "__main__":
    main()
