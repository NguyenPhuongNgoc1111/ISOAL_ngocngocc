"""Prepare immutable Aircraft conventional plans. This program never submits jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import conventional_protocol as p
import numpy as np


def put(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Refusing to overwrite a different prepared artifact: " + str(path))
    else:
        path.write_bytes(data)


def shell(plan, pilot=False):
    root, snap = Path(plan["project_root"]), Path(plan["snapshot_root"])
    python = root.parents[1] / "miniconda3/envs/genkai/bin/python"
    control = Path(plan["job_control"])
    log = control / ("mig_memory_pilot.out" if pilot else "job.out")
    short = dict(entropy="ent", albl="albl", coreset="core", least_confidence="lc",
                 margin="mar", badge="bdg", random="rnd")[plan["strategy"]]
    name = "cv_mig_mem" if pilot else "cv_%s%d" % (short, plan["training_seed"])
    lines = ["#!/bin/bash", "#PJM -N " + name, "#PJM -L rscgrp=b-batch-mig",
        "#PJM -L gpu=1", "#PJM -L elapse=" + ("00:30:00" if pilot else p.ELAPSE),
        "#PJM -j", "#PJM -o " + str(log), "", "set -euo pipefail",
        "unset PYTHONNOUSERSITE PYTHONHOME PYTHONPATH",
        "export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
        "cd " + shlex.quote(str(root))]
    for script in (["gpu_preflight.py"] if pilot else ["gpu_preflight.py", "train.py"]):
        lines.append(" ".join(shlex.quote(str(x)) for x in
            [python, snap / "experiments/conventional_aircraft_10pct" / script,
             "--plan", plan["plan_path"]]))
    return "\n".join(lines) + "\n"


def prepare(project):
    control = project / p.CONTROL_REL
    reference_path = project / p.REFERENCE_REL
    ref = json.loads(reference_path.read_text())
    for name, digest in ref["input_sha256"].items():
        if p.sha(name) != digest:
            raise ValueError("An input of the completed Ours reference changed: " + name)
    split_path = Path(ref["split_plan_path"])
    split = json.loads(split_path.read_text())
    files = {}
    for name, digest in ref["core_code_sha256"].items():
        original = Path(ref["snapshot_root"]) / name
        if p.sha(original) != digest:
            raise ValueError("Ours frozen core changed: " + name)
        files[name] = original.read_bytes()
    for name, digest in p.BASELINE_SHA.items():
        if p.sha(project / name) != digest:
            raise ValueError("Original baseline changed: " + name)
        files[name] = (project / name).read_bytes()
    for name in ("experiments/__init__.py", "experiments/conventional/__init__.py",
                 "experiments/validation_5pct/split_protocol.py"):
        files[name] = (project / name).read_bytes() if (project / name).exists() else b""
    for path in sorted(HERE.glob("*.py")):
        files["experiments/conventional_aircraft_10pct/" + path.name] = path.read_bytes()
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    identifier = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:16]
    snapshot = control / "code" / identifier / "src"
    for name, data in files.items():
        put(snapshot / name, data)
    sys.path.insert(0, str(snapshot))
    from aircraft import read_metadata_df
    data_root = Path(split["data_evidence"]["data_root"])
    train_df = read_metadata_df(str(data_root), "trainval")
    test_df = read_metadata_df(str(data_root), "test")
    full_map = {name: i for i, name in enumerate(split["full_class_names"])}
    weak_map = {name: i for i, name in enumerate(split["weak_class_names"])}
    full = np.asarray([full_map[x] for x in train_df.full_label_str], dtype=np.int64)
    weak = np.asarray([weak_map[x] for x in train_df.weak_label_str], dtype=np.int64)
    np.testing.assert_array_equal(full, np.load(ref["source_labels"]["full"]))
    np.testing.assert_array_equal(weak, np.load(ref["source_labels"]["weak_gt"]))
    if len(test_df) != 3333 or set(train_df.img_id) & set(test_df.img_id):
        raise ValueError("Official train/test metadata overlap or size changed")
    for path in list(train_df.filepath) + list(test_df.filepath):
        if not Path(path).is_file() or not Path(path).stat().st_size:
            raise ValueError("Missing or empty image: " + str(path))
    test_full_path = control / "inputs/test_full.npy"
    import io
    buffer = io.BytesIO()
    np.save(buffer, np.asarray([full_map[x] for x in test_df.full_label_str], dtype=np.int64))
    put(test_full_path, buffer.getvalue())
    evidence = dict(split["artifact_sha256"])
    evidence.update(split["data_evidence"]["metadata_sha256"])
    evidence.update(split["official_test_audit"]["metadata_sha256"])
    # The weak taxonomy and row order of the official test split are also pinned.
    manufacturer_test = data_root / "data/images_manufacturer_test.txt"
    evidence[str(manufacturer_test)] = p.sha(manufacturer_test)
    for path in (reference_path, split_path, Path(ref["initial_path"]), test_full_path,
                 Path(ref["source_labels"]["full"]), Path(ref["source_labels"]["weak_gt"])):
        evidence[str(path)] = p.sha(path)
    if evidence[ref["initial_path"]] != ref["initial_sha256"]:
        raise ValueError("Ours shared R0 changed")
    jobs, checked = [], {}
    for strategy in p.STRATEGIES:
        for seed in p.SEEDS:
            job_control = control / "jobs" / strategy / ("seed%d" % seed)
            plan_path = job_control / "plan.json"
            job_path = job_control / "job.sh"
            plan = dict(dataset="aircraft", strategy=strategy, training_seed=seed,
                validation_percent=5, validation_seed=42, initial_percent=10,
                selection_seed=17, source_count=6667, pool_count=6267,
                validation_count=400, test_count=3333, initial_count=700, full_classes=100,
                queue="b-batch-mig", gpus=1, elapse=p.ELAPSE,
                annotation_sources=["human_full"], human_full_cost=1, precision="float32",
                automatic_resubmission=False, project_root=str(project),
                snapshot_root=str(snapshot), snapshot_sha256=digests,
                source_reference_plan=str(reference_path), split_plan_path=str(split_path),
                source_full=ref["source_labels"]["full"], source_weak=ref["source_labels"]["weak_gt"],
                test_full=str(test_full_path), initial_path=ref["initial_path"],
                initial_sha256=ref["initial_sha256"], core_code_sha256=ref["core_code_sha256"],
                baseline_code_sha256=p.BASELINE_SHA, input_sha256=evidence,
                job_control=str(job_control), plan_path=str(plan_path),
                output_dir=str(p.output_path(project, strategy, seed)),
                resume_policy="Last committed round; repeat interrupted round with its original seeds")
            plan["args"] = p.expected_args(plan)
            p.verify_plan(plan, checked)
            put(plan_path, json.dumps(plan, indent=2, sort_keys=True) + "\n")
            put(job_path, shell(plan))
            job_path.chmod(0o755)
            subprocess.run(["bash", "-n", str(job_path)], check=True)
            jobs.append(dict(strategy=strategy, seed=seed, plan_path=str(plan_path),
                plan_sha256=p.sha(plan_path), job_path=str(job_path), job_sha256=p.sha(job_path),
                output_dir=plan["output_dir"]))
    pilot = control / "mig_memory_pilot.sh"
    put(pilot, shell(json.loads(Path(jobs[0]["plan_path"]).read_text()), pilot=True))
    pilot.chmod(0o755)
    subprocess.run(["bash", "-n", str(pilot)], check=True)
    receipt = dict(status="PREPARED_NOT_SUBMITTED", dataset="aircraft", job_count=len(jobs),
        strategies=list(p.STRATEGIES), seeds=list(p.SEEDS), queue="b-batch-mig", gpus_per_job=1,
        elapse=p.ELAPSE, snapshot_root=str(snapshot), jobs=jobs, submitted_jobs={},
        mig_memory_pilot=str(pilot), mig_memory_pilot_sha256=p.sha(pilot),
        image_files_checked=10000, automatic_resubmission=False)
    put(control / "prepared_jobs.json", json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print("PREPARED_AND_VERIFIED_21_JOBS_NO_SUBMISSION", control / "prepared_jobs.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=HERE.parents[1])
    args = parser.parse_args()
    prepare(args.project_root.resolve())
