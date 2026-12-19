"""Prepare and explicitly submit 12 isolated Insect-mini seed-1/2 fraction jobs."""

import argparse
import copy
import csv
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
SOURCE = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SOURCE), str(SOURCE / "experiments/transition_diagnostics")]
import prepare_fraction_seeds12 as reviewed
from round0_fraction_sweep_protocol import estimate_selected_matrix, select_percent

CONTROL_REL = Path("result/B_100/control/transition_diagnostics/insect_fraction_seeds12_parallel_vcr")
DATASET = "insect_mini"
SPEC = dict(pool=125920, val=380, full=190, weak=17, quotas={3: 3850, 5: 6376, 10: 12630})
PERCENTS, SEEDS, VARIANTS = (3, 5, 10), (1, 2), ("w_T", "w_o_T")
LABEL_HASHES = {
    "insect_family_names.npy": "2d081dfbe00ac80dc521deed8ea55503a62ac3df9d7379f6c4b26d75ea93e41c",
    "insect_order_names.npy": "30e01c860b6a1d54f76da2c4d22d40596d49aacf0afd06b763ffb5c1f4fb16ab",
    "predict_full_label_family.npy": "9fbaec3ee51d1b63be95d1cf28e32133cc139deaa602a6d5405c401780fce4c6",
    "predict_weak_labels_order.npy": "8aaff27bcd3c16e7ad262faa05e228410bd61f7b4227f393f9d5f4e1fbc494ce",
}


def verify_plan(plan):
    """Reuse the seed-1/2 verifier with Insect's class counts, in this process only."""
    previous = reviewed.DATASETS, reviewed.DATA
    try:
        reviewed.DATASETS, reviewed.DATA = (DATASET,), {DATASET: SPEC}
        reviewed.verify_plan(plan)
    finally:
        reviewed.DATASETS, reviewed.DATA = previous


def freeze(control):
    core = dict(reviewed.PINNED_CODE, **reviewed.EXTRA_CORE)
    for name, expected in core.items():
        if reviewed.sha256(SOURCE / name) != expected:
            raise ValueError(f"Shared training code changed: {name}")
    legacy = ("round0_fraction_sweep_protocol.py", "train_round0_fraction_sweep.py",
              "ours_round0_fraction_sweep.py", "ours_round0_fraction_sweep_run_one.sh",
              "submit_ours_round0_fraction_sweep.sh", "ours_no_t_matched.py", "ours_oracle_seed17.py")
    backend = ("parallel_vcr.py", "test_parallel_vcr.py", "gpu_validation.py", "train_parallel_fraction.py",
               "prepare_aircraft_fraction.py", "prepare_cub_fraction.py", "train_cub_fraction.py",
               "prepare_fraction_seeds12.py", "train_fraction_seeds12.py", "test_fraction_seeds12.py",
               "prepare_insect_fraction_seeds12.py", "train_insect_fraction_seeds12.py", "test_insect_fraction_seeds12.py")
    paths = [Path(name) for name in core]
    paths += [Path("experiments/transition_diagnostics") / name for name in legacy]
    paths += [Path("experiments/parallel_vcr") / name for name in backend]
    hashes = {str(path): reviewed.sha256(SOURCE / path) for path in sorted(paths)}
    release_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    release = control / "code" / release_id / "src"
    for name in hashes:
        reviewed.immutable_write(release / name, (SOURCE / name).read_bytes())
    return release, hashes, core, {name: hashes["experiments/transition_diagnostics/" + name] for name in legacy}


def prepare(project, control):
    import numpy as np
    receipt_path = control / "submission_receipt.json"
    if receipt_path.exists() and json.loads(receipt_path.read_text()).get("submitted_jobs"):
        raise ValueError("Preserve submitted experiments; do not prepare over their plans")
    os.chdir(project)
    source_plan = reviewed.experiment_root(project, DATASET, 3) / "control/paired_plan.json"
    reference3 = json.loads(source_plan.read_text())
    os.environ.update(reference3["environment"])
    label_root = Path(reference3["environment"]["INSECT_MINI_LABEL_ROOT"])
    label_inputs = {}
    for name, expected in LABEL_HASHES.items():
        path = label_root / name
        if reviewed.sha256(path) != expected:
            raise ValueError(f"Original Gemini label vocabulary/predictions changed: {name}")
        label_inputs[str(path)] = expected
    from insect_mini import load_insect_mini_metadata
    from loader import split_val_per_class
    metadata = load_insect_mini_metadata(use_vlm_labels=True)
    full, weak, weak_pred, full_pred = metadata[3:7]
    train, validation = split_val_per_class(full, n_val_per_class=2, seed=42)
    if (len(train), len(validation)) != (SPEC["pool"], SPEC["val"]):
        raise ValueError("Insect train/validation split changed")
    labels = dict(full=full[train], weak_gt=weak[train], weak_pred=weak_pred[train], full_pred=full_pred[train])
    release, hashes, core, legacy = freeze(control)
    jobs, protected = [], {}
    for percent in PERCENTS:
        root = reviewed.experiment_root(project, DATASET, percent)
        original = root / "control/paired_plan.json"
        reference = json.loads(original.read_text())
        inputs = dict(reference["input_sha256"], **label_inputs)
        inputs[str(original)] = reviewed.sha256(original)
        for path, expected in inputs.items():
            if reviewed.sha256(path) != expected:
                raise ValueError(f"A seed-0 reference input changed: {path}")
        protected.update(inputs)
        selected, counts = select_percent(labels["full"], percent, seed=17)
        initial = Path(reference["initial_path"])
        np.testing.assert_array_equal(np.load(initial, allow_pickle=False), selected)
        if len(selected) != SPEC["quotas"][percent] or reference["per_class_counts"] != counts:
            raise ValueError("The R0 selection differs from the corresponding seed-0 experiment")
        for kind, gt, pred, classes in (("full", labels["full"], labels["full_pred"], SPEC["full"]),
                                       ("weak", labels["weak_gt"], labels["weak_pred"], SPEC["weak"])):
            matrix, _ = estimate_selected_matrix(gt, pred, selected, classes)
            np.testing.assert_allclose(np.load(reference["matrices"][kind]["path"], allow_pickle=False), matrix,
                                       rtol=0, atol=1e-15)
        for seed in SEEDS:
            pair = reviewed.paired_args(reference["variants"]["w_o_T"]["args"], root, initial, seed)
            for variant, config in pair.items():
                output = Path(config["output_dir"])
                if output.exists() and any(output.iterdir()):
                    raise ValueError(f"Refusing to overwrite existing seed output: {output}")
                old_args = reference["variants"][variant]["args"]
                difference = {key for key in old_args if old_args[key] != config["args"][key]}
                if difference != {"seed", "output_dir"}:
                    raise ValueError(f"Unexpected scientific differences from seed 0: {difference}")
            plan_path = control / "plans" / f"r{percent}" / f"seed{seed}" / "paired_plan.json"
            plan = copy.deepcopy(reference)
            plan.update(percent=percent, fraction=percent / 100, training_seed=seed, project_root=str(project),
                        protocol_name=f"round0_fraction_0p{percent:02d}_seed17", plan_path=str(plan_path),
                        variants=pair, input_sha256=inputs, source_reference=str(original),
                        core_code_sha256=core, protocol_code_sha256=legacy,
                        snapshot_root=str(release), snapshot_sha256=hashes,
                        queue="b-batch", node=1, gpus=4, main_training_gpus=1, elapse="72:00:00")
            reviewed.immutable_write(plan_path, (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode())
            verify_plan(plan)
            for variant in VARIANTS:
                identifier = f"i{percent}{'t' if variant == 'w_T' else 'n'}s{seed}_4g"
                folder = control / "jobs" / release.parent.name / identifier
                folder.mkdir(parents=True, exist_ok=True)
                checks = dict(inputs, **{str(release / name): expected for name, expected in hashes.items()})
                checks[str(plan_path)] = reviewed.sha256(plan_path)
                checksum = folder / "inputs.sha256"
                reviewed.immutable_write(checksum, "".join(f"{value}  {path}\n" for path, value in sorted(checks.items())).encode())
                job_path, log_path = folder / "job.sh", folder / "job.out"
                command = reviewed.command_for(pair[variant]["args"])
                command[1] = str(release / "experiments/parallel_vcr/train_insect_fraction_seeds12.py")
                script = (
                    f"#!/bin/bash\n#PJM -N {identifier}\n#PJM -L rscgrp=b-batch\n#PJM -L node=1\n"
                    f"#PJM -L elapse=72:00:00\n#PJM -j\n#PJM -o {log_path}\n\nset -eo pipefail\n"
                    f"cd {shlex.quote(str(project))}\n"
                    'export BASHRCSOURCED="${BASHRCSOURCED:-0}"\nsource "$HOME/miniconda3/etc/profile.d/conda.sh"\n'
                    'conda activate genkai\nif type module >/dev/null 2>&1; then module load cuda; fi\n'
                    'export HF_HUB_OFFLINE=1\nexport PYTHONUNBUFFERED=1\n'
                    f"export ICIP4_PROJECT_ROOT={shlex.quote(str(project))}\n"
                    f"export ROUND0_FRACTION_PLAN={shlex.quote(str(plan_path))}\n"
                    f"export ROUND0_FRACTION_VARIANT={variant}\n"
                    f"export ICIP4_VCR_CONTROL={shlex.quote(str(folder))}\n"
                    f"sha256sum --check --quiet {shlex.quote(str(checksum))}\n"
                    f"python -u {shlex.quote(str(release / 'experiments/parallel_vcr/gpu_validation.py'))} "
                    f"--output {shlex.quote(str(folder / 'gpu_validation.json'))}\n"
                    f"exec {shlex.join(command)}\n")
                reviewed.immutable_write(job_path, script.encode())
                job_path.chmod(0o755)
                subprocess.run(["bash", "-n", str(job_path)], check=True)
                jobs.append(dict(key=f"{percent}/seed{seed}/{variant}", dataset=DATASET, percent=percent,
                                 variant=variant, training_seed=seed, selection_seed=17, initial_count=len(selected),
                                 args=pair[variant]["args"], output_dir=pair[variant]["output_dir"],
                                 job_name=identifier, job_path=str(job_path), job_sha256=reviewed.sha256(job_path),
                                 log_path=str(log_path), control=str(folder), plan_path=str(plan_path),
                                 plan_sha256=reviewed.sha256(plan_path), checksums=str(checksum),
                                 queue="b-batch", node=1, gpus=4, main_training_gpus=1, elapse="72:00:00"))
        print("INSECT_SEEDS12_PREFLIGHT_PASS", percent, "percent", len(selected), "Human-Full; seeds 1,2", flush=True)
    if len(jobs) != 12 or len({job["output_dir"] for job in jobs}) != 12:
        raise ValueError("Expected exactly 12 distinct new outputs")
    reviewed.atomic_json(receipt_path, dict(status="prepared_not_submitted", jobs=jobs, submitted_jobs={},
                                          protected_sha256=protected, source_snapshot=str(release),
                                          prepared_at=datetime.datetime.now().astimezone().isoformat()))
    print("PREPARED_12_INSECT_JOBS_NO_SUBMISSION", receipt_path, flush=True)


def submit(control):
    path = control / "submission_receipt.json"
    record = json.loads(path.read_text())
    expected = {(p, seed, variant) for p in PERCENTS for seed in SEEDS for variant in VARIANTS}
    jobs = record["jobs"]
    if (len(jobs) != 12 or {(j["percent"], j["training_seed"], j["variant"]) for j in jobs} != expected
            or any(j["dataset"] != DATASET for j in jobs)):
        raise ValueError("Only the authorized 12 Insect configurations may be submitted")
    for original, expected_hash in record["protected_sha256"].items():
        if reviewed.sha256(original) != expected_hash:
            raise ValueError(f"Seed-0 input changed: {original}")
    for job in jobs:
        if (reviewed.sha256(job["job_path"]) != job["job_sha256"]
                or reviewed.sha256(job["plan_path"]) != job["plan_sha256"]):
            raise ValueError("A reviewed plan or job script changed")
        verify_plan(json.loads(Path(job["plan_path"]).read_text()))
        subprocess.run(["sha256sum", "--check", "--quiet", job["checksums"]], check=True)
    env = os.environ.copy()
    env.pop("PYTHONNOUSERSITE", None)
    for job in jobs:
        key = job["key"]
        prior = record["submitted_jobs"].get(key)
        if prior:
            if prior.get("status") == "submitted" and prior.get("job_id"):
                print("ALREADY_SUBMITTED", key, prior["job_id"], flush=True)
                continue
            raise ValueError("Reconcile the previous scheduler response before retrying")
        queue = subprocess.run(["pjstat"], env=env, capture_output=True, text=True, check=True).stdout
        if any(len(line.split()) > 1 and line.split()[1] == job["job_name"] for line in queue.splitlines()):
            raise ValueError("This Insect configuration is already queued/running")
        output = Path(job["output_dir"])
        if output.exists() and any(output.iterdir()):
            raise ValueError("An unrecorded run already wrote this output")
        attempt = dict(status="submitting", attempted_at=datetime.datetime.now().astimezone().isoformat())
        record["submitted_jobs"][key] = attempt
        reviewed.atomic_json(path, record)
        result = subprocess.run(["pjsub", job["job_path"]], env=env, capture_output=True, text=True, timeout=60)
        attempt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout + result.stderr, re.I)
        if result.returncode != 0 or not match:
            attempt["status"] = "needs_reconciliation"
            reviewed.atomic_json(path, record)
            raise RuntimeError(f"PJM did not return an unambiguous job ID: {result.stdout} {result.stderr}")
        attempt.update(status="submitted", job_id=match.group(1))
        reviewed.atomic_json(path, record)
        print("SUBMITTED", key, attempt["job_id"], flush=True)
    record["status"] = "12_insect_jobs_submitted"
    reviewed.atomic_json(path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    control = SOURCE / CONTROL_REL
    control.mkdir(parents=True, exist_ok=True)
    with (control / "prepare_submit.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.submit:
            submit(control)
        else:
            prepare(SOURCE, control)


if __name__ == "__main__":
    main()
