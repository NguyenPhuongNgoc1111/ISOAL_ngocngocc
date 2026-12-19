"""Prepare three full-pool annotation jobs; submit only with --submit."""

import argparse
import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from annotation_metadata import MODEL, REVISION, SRC, load_metadata
from qwen3_label_datasets import atomic_json

PLAN = {"aircraft": ("q3v_air", "06:00:00"), "mammal": ("q3v_mam", "24:00:00"),
        "insect_mini": ("q3v_ins", "48:00:00")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--queue", choices=("b-batch", "c-batch"), default="b-batch")
    args = parser.parse_args()
    control = SRC / "result/open_vlm/control/qwen3_vl_8b_seed17"
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / "submission.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = control / "submission_receipt.json"
    state = json.loads(receipt.read_text()) if receipt.exists() else {
        "authorization": "User requested Qwen3 on the complete Aircraft, Mammal and Insect train pools; Genkai permitted.",
        "model": MODEL, "revision": REVISION, "queue": args.queue, "seed": 17, "jobs": {}}
    if state["queue"] != args.queue:
        raise ValueError("Existing submission receipt uses a different queue.")
    # The site's scheduler wrapper needs its normal user-site dependencies.
    # The model process and GPU jobs still run with PYTHONNOUSERSITE=1.
    scheduler_env = os.environ.copy()
    scheduler_env.pop("PYTHONNOUSERSITE", None)
    if args.submit:
        expected = {"torch": "2.5.1+cu121", "torchvision": "0.20.1+cu121", "transformers": "4.57.1",
                    "tokenizers": "0.22.2", "huggingface-hub": "0.36.2", "numpy": "1.26.4", "Pillow": "11.1.0",
                    "accelerate": "1.7.0", "safetensors": "0.5.3"}
        for package, version in expected.items():
            if importlib.metadata.version(package) != version:
                raise ValueError("The isolated environment does not match the CUB baseline: " + package)
        staged = SRC / "result/open_vlm/control/qwen3_weights_ready.json"
        record = json.loads(staged.read_text())
        if not record["complete"] or record["model"] != MODEL or record["revision"] != REVISION:
            raise ValueError("The pinned checkpoint has not finished staging.")
        snapshot = Path(record["snapshot"])
        if not all((snapshot / row["filename"]).is_file() and (snapshot / row["filename"]).stat().st_size == row["size"]
                   for row in record["shards"]):
            raise ValueError("Checkpoint shard integrity/preparation check failed.")
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        AutoProcessor.from_pretrained(str(snapshot), local_files_only=True)
    source_files = [Path(__file__).with_name(name) for name in ("annotation_metadata.py", "qwen3_label_datasets.py")]
    source_hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
    for dataset, (job_name, elapse) in PLAN.items():
        if dataset in state["jobs"]:
            old = state["jobs"][dataset]
            if old["state"] == "submitted":
                print("ALREADY_SUBMITTED", dataset, old["job_id"], flush=True)
                continue
            raise ValueError("Unresolved earlier submission; inspect receipt before retrying: " + dataset)
        rows, names, evidence = load_metadata(dataset)
        metadata_check = json.loads((control / f"{dataset}_metadata_check.json").read_text())
        if metadata_check["evidence"] != evidence or not metadata_check["loader_equivalence"].startswith("PASS"):
            raise ValueError("Dataset-loader equivalence evidence is absent or stale.")
        output = SRC / "result/open_vlm/qwen3_vl_8b" / dataset / "seed17"
        if (output / "manifest.json").exists() or (output / "predictions.jsonl").exists():
            raise ValueError("Fresh annotation output is already present: " + str(output))
        command = [str(Path(__file__).with_name("qwen3_label_datasets.py")), "--dataset", dataset,
                   "--data-root", evidence["data_root"], "--seed", "17", "--output", str(output)]
        class_files = [Path(path) for path in evidence["metadata_sha256"] if path.endswith(".npy")]
        if class_files:
            command += ["--label-root", str(class_files[0].parent)]
        preflight = subprocess.run([sys.executable, *command, "--preflight"], capture_output=True, text=True, check=True)
        info = json.loads(preflight.stdout.removeprefix("PREFLIGHT_PASS "))
        if info["protocol"]["samples"] != len(rows) or info["protocol"]["revision"] != REVISION:
            raise ValueError("Unexpected annotation scope or checkpoint.")
        (control / f"{dataset}_preflight.json").write_text(json.dumps(info, indent=2) + "\n")
        inputs = control / f"{dataset}_inputs.sha256"
        inputs.write_text("".join(f"{digest}  {path}\n" for path, digest in
                                  {**source_hashes, **evidence["metadata_sha256"]}.items()))
        job = control / f"{dataset}.sh"
        script = (f"#!/bin/bash\n#PJM -N {job_name}\n#PJM -L rscgrp={args.queue}\n#PJM -L gpu=1\n"
                  f"#PJM -L elapse={elapse}\n#PJM -j\n#PJM -o {control / (dataset + '.out')}\n\n"
                  f"set -euo pipefail\ncd {shlex.quote(str(SRC))}\n"
                  "export PYTHONNOUSERSITE=1\nexport TOKENIZERS_PARALLELISM=false\n"
                  "export OMP_NUM_THREADS=4\nexport MKL_NUM_THREADS=4\n"
                  f"export HF_HOME={shlex.quote(str(SRC / 'result/VLM_label/hf_cache'))}\n"
                  "export HF_HUB_OFFLINE=1\nexport TRANSFORMERS_OFFLINE=1\n"
                  f"sha256sum -c {shlex.quote(str(inputs))}\n"
                  "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader\n"
                  f"exec {shlex.quote(sys.executable)} -u {shlex.join(command)}\n")
        job.write_text(script)
        job.chmod(0o755)
        subprocess.run(["bash", "-n", str(job)], check=True)
        print("JOB_PLAN", json.dumps({"dataset": dataset, "images": len(rows), "full_classes": len(names["full"]),
                                      "weak_classes": len(names["weak"]), "queue": args.queue, "gpu": 1,
                                      "elapse": elapse, "dtype": "bfloat16", "seed": 17,
                                      "model": MODEL, "output": str(output), "script": str(job)}), flush=True)
        if not args.submit:
            continue
        queue = subprocess.run(["pjstat"], capture_output=True, text=True, check=True, env=scheduler_env).stdout
        if any(job_name in line for line in queue.splitlines()):
            raise ValueError("A matching job is already queued; inspect it before submitting: " + job_name)
        record = {"state": "submitting", "job_name": job_name, "script": str(job), "output": str(output),
                  "script_sha256": hashlib.sha256(job.read_bytes()).hexdigest(),
                  "images": len(rows), "requests": 2 * len(rows), "elapse": elapse,
                  "started_at": datetime.datetime.now().astimezone().isoformat()}
        state["jobs"][dataset] = record
        atomic_json(receipt, state)
        try:
            result = subprocess.run(["pjsub", str(job)], capture_output=True, text=True, timeout=30, env=scheduler_env)
        except subprocess.TimeoutExpired:
            record["state"] = "ambiguous_timeout"
            atomic_json(receipt, state)
            raise
        record.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout + "\n" + result.stderr, re.I)
        if result.returncode or not match:
            record["state"] = "rejected" if result.returncode else "ambiguous_response"
            atomic_json(receipt, state)
            raise RuntimeError("Submission returned no unambiguous job ID; do not blindly retry: " + json.dumps(record))
        record.update(state="submitted", job_id=int(match.group(1)),
                      submitted_at=datetime.datetime.now().astimezone().isoformat())
        atomic_json(receipt, state)
        print("SUBMITTED", dataset, record["job_id"], flush=True)


if __name__ == "__main__":
    main()
