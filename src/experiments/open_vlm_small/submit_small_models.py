"""Prepare the three approved smaller-model CUB200 jobs on c-batch."""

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

# Manager only: frozen jobs contain these unchanged dependencies beside the runner.
sys.path.append(str(Path(__file__).resolve().parents[1] / "open_vlm"))

from annotation_metadata import SRC
from label_small_models import atomic_json
from multi_model_metadata import DATASETS, load_metadata
from small_model_adapters import REGISTRY


HERE = Path(__file__).resolve().parent
CONTROL = SRC / "result/open_vlm/control/small_models_cub200_seed17"
PREFIX = {"internvl3_5_4b": "iv4_cub", "gemma4_e4b": "g4e4_cub", "phi4_multimodal_5p6b": "p4mm_cub"}


def elapsed_limit(queue, dataset):
    if queue != "c-batch" or dataset != "cub200":
        raise ValueError("Only the approved CUB200 c-batch scope is supported")
    return "06:00:00"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--queue", choices=("c-batch",), default="c-batch")
    parser.add_argument("--model", choices=["all", *REGISTRY], default="all")
    args = parser.parse_args()
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "submission.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = CONTROL / "submission_receipt.json"
    state = json.loads(receipt.read_text()) if receipt.is_file() else {"jobs": {}}
    old = HERE.parent / "open_vlm"
    source_paths = [old / name for name in (
        "annotation_metadata.py", "multi_model_metadata.py", "open_model_adapters.py", "open_models.json")]
    source_paths += [HERE / name for name in (
        "small_model_adapters.py", "small_models.json", "label_small_models.py")]
    signature = hashlib.sha256()
    for path in source_paths:
        signature.update(path.name.encode() + b"\0" + path.read_bytes())
    release = CONTROL / "code" / signature.hexdigest()[:20]
    release.mkdir(parents=True, exist_ok=True)
    for path in source_paths:
        frozen = release / path.name
        if frozen.exists():
            if frozen.read_bytes() != path.read_bytes():
                raise ValueError("An existing job code snapshot was modified")
        else:
            frozen.write_bytes(path.read_bytes())
            frozen.chmod(0o444)
    source_hashes = {str(release / path.name): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    metadata = {dataset: load_metadata(dataset) for dataset in ("cub200",)}
    plans = []
    for model in REGISTRY if args.model == "all" else [args.model]:
        spec = REGISTRY[model]
        python = Path.home() / (".venvs/icip4-small-phi4mm/bin/python" if spec["environment"] == "phimm"
                                else f".venvs/icip4-open-vlm-{spec['environment']}/bin/python")
        if not python.is_file():
            raise FileNotFoundError(f"Isolated environment has not been prepared: {python}")
        for dataset, (rows, names, evidence) in metadata.items():
            key = f"{model}/{dataset}"
            if key in state["jobs"]:
                previous = state["jobs"][key]
                if previous.get("state") == "submitted":
                    print("ALREADY_SUBMITTED", key, previous["job_id"], flush=True)
                    continue
                raise RuntimeError(f"Inspect the earlier submission before retrying: {key}")
            command = [str(python), "-u", str(release / "label_small_models.py"),
                       "--model", model, "--dataset", dataset, "--seed", "17",
                       "--data-root", evidence["data_root"]]
            class_files = [Path(path) for path in evidence["metadata_sha256"] if path.endswith(".npy")]
            if class_files:
                command += ["--label-root", str(class_files[0].parent)]
            environment = os.environ.copy()
            environment.update(PYTHONNOUSERSITE="1", HF_HOME=str(SRC / "result/VLM_label/hf_cache"),
                               ICIP4_SOURCE_ROOT=str(SRC),
                               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
            preflight = subprocess.run(command + ["--preflight"], capture_output=True, text=True, env=environment)
            if preflight.returncode:
                raise RuntimeError(f"CPU preflight failed for {key}:\n{preflight.stdout[-1500:]}\n{preflight.stderr[-6000:]}")
            line = next((line for line in preflight.stdout.splitlines() if line.startswith("PREFLIGHT_PASS ")), None)
            if not line:
                raise RuntimeError(f"CPU preflight returned no success record: {key}")
            check = json.loads(line.removeprefix("PREFLIGHT_PASS "))
            if (len(rows) != 5994 or len(names["full"]) != 200 or len(names["weak"]) != 70
                    or check["protocol"]["samples"] != len(rows)
                    or check["protocol"]["revision"] != spec["revision"]):
                raise ValueError(f"Preflight source count or checkpoint mismatch: {key}")
            job_control = CONTROL / model / dataset / "seed17"
            job_control.mkdir(parents=True, exist_ok=True)
            atomic_json(job_control / "preflight.json", check)
            inputs = job_control / "inputs.sha256"
            inputs.write_text("".join(f"{sha}  {path}\n" for path, sha in
                                      {**source_hashes, **evidence["metadata_sha256"]}.items()))
            job = job_control / "job.sh"
            name = PREFIX[model]
            elapse = elapsed_limit(args.queue, dataset)
            script = (f"#!/bin/bash\n#PJM -N {name}\n#PJM -L rscgrp={args.queue}\n#PJM -L gpu=1\n"
                      f"#PJM -L elapse={elapse}\n#PJM -j\n#PJM -o {job_control / 'job.out'}\n\n"
                      f"set -euo pipefail\ncd {shlex.quote(str(SRC))}\n"
                      "export PYTHONNOUSERSITE=1\nexport TOKENIZERS_PARALLELISM=false\n"
                      "export OMP_NUM_THREADS=4\nexport MKL_NUM_THREADS=4\n"
                      f"export HF_HOME={shlex.quote(str(SRC / 'result/VLM_label/hf_cache'))}\n"
                      f"export ICIP4_SOURCE_ROOT={shlex.quote(str(SRC))}\n"
                      "export HF_HUB_OFFLINE=1\nexport TRANSFORMERS_OFFLINE=1\n"
                      f"sha256sum -c {shlex.quote(str(inputs))}\n"
                      "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n"
                      f"exec {shlex.join(command)}\n")
            job.write_text(script)
            job.chmod(0o755)
            subprocess.run(["bash", "-n", str(job)], check=True)
            plan = {"key": key, "model": spec["repo"], "revision": spec["revision"], "dataset": dataset,
                    "images": len(rows), "requests": 2 * len(rows), "full_classes": len(names["full"]),
                    "weak_classes": len(names["weak"]), "seed": 17, "queue": args.queue, "gpu": 1,
                    "dtype": "bfloat16", "elapse": elapse, "job_name": name,
                    "script": str(job), "script_sha256": hashlib.sha256(job.read_bytes()).hexdigest(),
                    "source_sha256": source_hashes, "code_snapshot": str(release), "output": check["output"]}
            plans.append(plan)
            print("JOB_PLAN " + json.dumps(plan), flush=True)
    atomic_json(CONTROL / "prepared_plan.json", {"jobs": plans,
                "prepared_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()})
    if not args.submit:
        print(f"DRY_RUN_ONLY: {len(plans)} verified job scripts; no jobs submitted", flush=True)
        return
    scheduler_env = os.environ.copy()
    scheduler_env.pop("PYTHONNOUSERSITE", None)
    for plan in plans:
        queue = subprocess.run(["pjstat"], capture_output=True, text=True, check=True, env=scheduler_env).stdout
        if any(plan["job_name"] in line for line in queue.splitlines()):
            raise RuntimeError(f"A matching scheduler job exists; inspect before retrying: {plan['key']}")
        record = dict(plan, state="submitting", attempted_at=datetime.datetime.now().astimezone().isoformat())
        state["jobs"][plan["key"]] = record
        atomic_json(receipt, state)
        try:
            result = subprocess.run(["pjsub", plan["script"]], capture_output=True, text=True,
                                    env=scheduler_env, timeout=30)
        except subprocess.TimeoutExpired:
            record["state"] = "ambiguous_timeout"
            atomic_json(receipt, state)
            raise
        record.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout + "\n" + result.stderr, re.I)
        if result.returncode or not match:
            record["state"] = "rejected" if result.returncode else "ambiguous_response"
            atomic_json(receipt, state)
            raise RuntimeError(f"Submission returned no unambiguous job ID: {record}")
        record.update(state="submitted", job_id=int(match.group(1)),
                      submitted_at=datetime.datetime.now().astimezone().isoformat())
        atomic_json(receipt, state)
        print("SUBMITTED", plan["key"], record["job_id"], flush=True)


if __name__ == "__main__":
    main()
