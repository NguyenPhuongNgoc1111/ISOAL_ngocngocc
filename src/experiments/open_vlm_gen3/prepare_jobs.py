"""Prepare and optionally submit generation-3 annotation jobs on Uchida c-batch."""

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
from label_models import atomic_json
from model_adapters import REGISTRY
from multi_model_metadata import DATASETS, load_metadata


HERE = Path(__file__).resolve().parent
CONTROL = SRC / "result/vlm_label/control/gen3_seed17"
BISE_ROOT = Path("/home/pj25000145/ku50002315/ICIP_4/src")
DATA_ROOTS = {
    "cub200": SRC / "dataset/cub/CUB_200_2011",
    "aircraft": BISE_ROOT / "dataset/fgvc-aircraft/fgvc-aircraft-2013b",
    "mammal": Path("/home/pj25000145/ku50002315/LN/dataset/inat21_extracted/mammal"),
    "insect_mini": BISE_ROOT / "dataset/inat21_extracted/insect_mini",
}
PREFIX = {"internvl3_8b": "g3iv", "gemma3_12b": "g3gm", "phi3_vision": "g3pv"}
SUFFIX = {"cub200": "cub", "aircraft": "air", "mammal": "mam", "insect_mini": "ins"}
LIMIT = {"cub200": "06:00:00", "aircraft": "06:00:00", "mammal": "24:00:00", "insect_mini": "24:00:00"}


def scheduler_environment():
    environment = os.environ.copy()
    for variable in ("PYTHONNOUSERSITE", "PYTHONPATH", "PYTHONUSERBASE"):
        environment.pop(variable, None)
    return environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=REGISTRY, default=list(REGISTRY))
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    if Path.home() != Path("/home/pj25001010/ku50002098"):
        raise RuntimeError("These jobs must be prepared/submitted from the Uchida account")
    CONTROL.mkdir(parents=True, exist_ok=True)
    with (CONTROL / "submission.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return prepare_and_submit(args)


def prepare_and_submit(args):
    receipt = CONTROL / "submission_receipt.json"
    state = json.loads(receipt.read_text()) if receipt.exists() else {"jobs": {}}
    paths = [HERE / name for name in (
        "annotation_metadata.py", "multi_model_metadata.py", "model_adapters.py",
        "label_models.py", "models.json",
    )]
    signature = hashlib.sha256()
    for path in paths:
        signature.update(path.name.encode() + b"\0" + path.read_bytes())
    release = CONTROL / "code" / signature.hexdigest()[:20]
    release.mkdir(parents=True, exist_ok=True)
    source_hashes = {}
    for path in paths:
        target = release / path.name
        if target.exists() and target.read_bytes() != path.read_bytes():
            raise RuntimeError("The immutable inference source snapshot was modified")
        if not target.exists():
            target.write_bytes(path.read_bytes())
            target.chmod(0o444)
        source_hashes[str(target)] = hashlib.sha256(target.read_bytes()).hexdigest()

    datasets = {}
    for dataset in DATASETS:
        label_root = BISE_ROOT / "result/Gemini_label" / dataset
        rows, names, evidence = load_metadata(
            dataset, DATA_ROOTS[dataset], label_root if dataset in ("mammal", "insect_mini") else None
        )
        for row in rows:
            if not os.access(row["image_path"], os.R_OK):
                raise PermissionError(row["image_path"])
        datasets[dataset] = (rows, names, evidence)

    plans = []
    for model in dict.fromkeys(args.models):
        spec = REGISTRY[model]
        python = Path.home() / f".venvs/icip4-gen3-{spec['environment']}/bin/python"
        if not python.is_file():
            raise FileNotFoundError(f"Inference environment is missing: {python}")
        for dataset, (rows, names, evidence) in datasets.items():
            key = f"{model}/{dataset}"
            if key in state["jobs"]:
                previous = state["jobs"][key]
                if previous.get("state") == "submitted":
                    print("ALREADY_SUBMITTED", key, previous["job_id"], flush=True)
                    continue
                raise RuntimeError(f"An earlier submission needs inspection: {key}")
            command = [str(python), "-u", str(release / "label_models.py"),
                       "--model", model, "--dataset", dataset, "--seed", "17",
                       "--data-root", evidence["data_root"]]
            class_files = [Path(path) for path in evidence["metadata_sha256"] if path.endswith(".npy")]
            if class_files:
                command += ["--label-root", str(class_files[0].parent)]
            environment = os.environ.copy()
            environment.update(
                PYTHONNOUSERSITE="1", ICIP4_SOURCE_ROOT=str(SRC),
                HF_HOME=str(SRC / "result/vlm_label/hf_cache"),
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
            )
            print("PREFLIGHT_START", key, flush=True)
            preflight = subprocess.run(
                command + ["--preflight"], capture_output=True, text=True, env=environment, timeout=240
            )
            if preflight.returncode:
                raise RuntimeError(f"CPU preflight failed for {key}:\n{preflight.stdout[-2000:]}\n{preflight.stderr[-6000:]}")
            line = next((line for line in preflight.stdout.splitlines() if line.startswith("PREFLIGHT_PASS ")), None)
            if not line:
                raise RuntimeError(f"CPU preflight produced no success record: {key}")
            check = json.loads(line.removeprefix("PREFLIGHT_PASS "))
            if (check["protocol"]["samples"] != len(rows)
                    or check["protocol"]["revision"] != spec["revision"]
                    or any("pixel_values" not in value["input_shapes"] for value in check["inputs"].values())):
                raise ValueError(f"Preflight checkpoint, sample count or image input mismatch: {key}")

            job_control = CONTROL / model / dataset / "seed17"
            job_control.mkdir(parents=True, exist_ok=True)
            atomic_json(job_control / "preflight.json", check)
            inputs = job_control / "inputs.sha256"
            inputs.write_text("".join(
                f"{sha}  {path}\n" for path, sha in
                {**source_hashes, **evidence["metadata_sha256"]}.items()
            ))
            name = PREFIX[model] + "_" + SUFFIX[dataset]
            job = job_control / "job.sh"
            script = (
                f"#!/bin/bash\n#PJM -N {name}\n#PJM -L rscgrp=c-batch\n#PJM -L gpu=1\n"
                f"#PJM -L elapse={LIMIT[dataset]}\n#PJM -j\n#PJM -o {job_control / 'job.out'}\n\n"
                f"set -euo pipefail\ncd {shlex.quote(str(SRC))}\n"
                "export PYTHONNOUSERSITE=1\nexport TOKENIZERS_PARALLELISM=false\n"
                "export OMP_NUM_THREADS=4\nexport MKL_NUM_THREADS=4\n"
                f"export HF_HOME={shlex.quote(str(SRC / 'result/vlm_label/hf_cache'))}\n"
                f"export ICIP4_SOURCE_ROOT={shlex.quote(str(SRC))}\n"
                "export HF_HUB_OFFLINE=1\nexport TRANSFORMERS_OFFLINE=1\n"
                f"sha256sum -c {shlex.quote(str(inputs))}\n"
                "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n"
                f"exec {shlex.join(command)}\n"
            )
            job.write_text(script)
            job.chmod(0o755)
            subprocess.run(["bash", "-n", str(job)], check=True)
            plan = {
                "key": key, "model": spec["repo"], "revision": spec["revision"],
                "dataset": dataset, "images": len(rows), "requests": 2 * len(rows),
                "full_classes": len(names["full"]), "weak_classes": len(names["weak"]),
                "seed": 17, "queue": "c-batch", "gpu": 1, "dtype": "bfloat16",
                "elapse": LIMIT[dataset], "job_name": name, "script": str(job),
                "script_sha256": hashlib.sha256(job.read_bytes()).hexdigest(),
                "source_sha256": source_hashes, "code_snapshot": str(release),
                "output": check["output"], "ssh_alias": "genkai-uchida",
            }
            plans.append(plan)
            atomic_json(job_control / "prepared_plan.json", plan)
            print("PREFLIGHT_PASS", key, flush=True)

    # Persist plans for all models prepared across separate invocations.
    prepared_path = CONTROL / "prepared_plan.json"
    previous = json.loads(prepared_path.read_text()).get("jobs", []) if prepared_path.exists() else []
    combined = {plan["key"]: plan for plan in previous}
    combined.update({plan["key"]: plan for plan in plans})
    atomic_json(prepared_path, {"jobs": list(combined.values())})
    if not args.submit:
        print(f"DRY_RUN_ONLY: {len(plans)} verified scripts; no jobs submitted", flush=True)
        return
    scheduler_env = scheduler_environment()
    for plan in plans:
        listing = subprocess.run(["pjstat"], env=scheduler_env, capture_output=True, text=True, check=True).stdout
        if any(plan["job_name"] in line for line in listing.splitlines()):
            raise RuntimeError(f"A matching scheduler job already exists: {plan['key']}")
        record = dict(plan, state="submitting", attempted_at=datetime.datetime.now().astimezone().isoformat())
        state["jobs"][plan["key"]] = record
        atomic_json(receipt, state)
        try:
            result = subprocess.run(["pjsub", plan["script"]], env=scheduler_env,
                                    capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            record["state"] = "ambiguous_timeout"
            atomic_json(receipt, state)
            raise
        record.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout + "\n" + result.stderr, re.I)
        if result.returncode or not match:
            record["state"] = "rejected" if result.returncode else "ambiguous_response"
            atomic_json(receipt, state)
            raise RuntimeError(f"Submission did not return an unambiguous job ID: {record}")
        record.update(state="submitted", job_id=int(match.group(1)),
                      submitted_at=datetime.datetime.now().astimezone().isoformat())
        atomic_json(receipt, state)
        print("SUBMITTED", plan["key"], record["job_id"], flush=True)


if __name__ == "__main__":
    main()
