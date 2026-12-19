"""Prepare 16 complete-dataset jobs; submission requires an explicit --submit."""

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

from annotation_metadata import SRC
from label_open_models import atomic_json
from multi_model_metadata import DATASETS, load_metadata
from open_model_adapters import REGISTRY


HERE = Path(__file__).resolve().parent
CONTROL = SRC / "result/open_vlm/control/open_models_seed17"
PREFIX = {"internvl3_5_8b": "iv35", "gemma4_12b": "gm4", "phi4_vision_15b": "p4v", "llava_ov1_5_8b": "lov15"}
SUFFIX = {"cub200": "cub", "aircraft": "air", "mammal": "mam", "insect_mini": "ins"}
LIMIT = {"cub200": "06:00:00", "aircraft": "06:00:00", "mammal": "96:00:00", "insect_mini": "120:00:00"}


def elapsed_limit(queue, dataset):
    if queue == "c-batch" and dataset in ("mammal", "insect_mini"):
        return "24:00:00"
    return LIMIT[dataset]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--queue", choices=("b-batch", "c-batch"), default="b-batch")
    parser.add_argument("--model", choices=["all", *REGISTRY], default="all")
    args = parser.parse_args()
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (CONTROL / "submission.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = CONTROL / "submission_receipt.json"
    state = json.loads(receipt.read_text()) if receipt.is_file() else {"jobs": {}}
    source_paths = [HERE / name for name in (
        "annotation_metadata.py", "multi_model_metadata.py", "open_model_adapters.py",
        "label_open_models.py", "open_models.json")]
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
    metadata = {dataset: load_metadata(dataset) for dataset in DATASETS}
    plans = []
    for model in REGISTRY if args.model == "all" else [args.model]:
        spec = REGISTRY[model]
        python = Path.home() / f".venvs/icip4-open-vlm-{spec['environment']}/bin/python"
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
            command = [str(python), "-u", str(release / "label_open_models.py"),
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
            if check["protocol"]["samples"] != len(rows) or check["protocol"]["revision"] != spec["revision"]:
                raise ValueError(f"Preflight source count or checkpoint mismatch: {key}")
            job_control = CONTROL / model / dataset / "seed17"
            job_control.mkdir(parents=True, exist_ok=True)
            atomic_json(job_control / "preflight.json", check)
            inputs = job_control / "inputs.sha256"
            inputs.write_text("".join(f"{sha}  {path}\n" for path, sha in
                                      {**source_hashes, **evidence["metadata_sha256"]}.items()))
            job = job_control / "job.sh"
            name = PREFIX[model] + "_" + SUFFIX[dataset]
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
                "prepared_at": datetime.datetime.now().astimezone().isoformat()})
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
