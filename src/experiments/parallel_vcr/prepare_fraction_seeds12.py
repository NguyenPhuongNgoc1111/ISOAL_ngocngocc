"""Prepare/submit 36 isolated fraction experiments for training seeds 1 and 2."""

import argparse
import copy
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
from prepare_aircraft_fraction import (
    EXPECTED_SETTINGS, EXTRA_CORE, PINNED_CODE, VARIANTS, atomic_json,
    immutable_write, load_aircraft, npy_bytes, sha256,
)
from prepare_cub_fraction import load_cub
from ours_no_t_matched import BOOLEAN_ARGS, DERIVED_ARGS, VALUE_ARGS, command_for
from round0_fraction_sweep_protocol import estimate_selected_matrix, select_percent

CONTROL_REL = Path("result/B_100/control/transition_diagnostics/fraction_seeds12_parallel_vcr")
DATASETS = ("aircraft", "cub200", "mammal")
PERCENTS = (3, 5, 10)
SEEDS = (1, 2)
DATA = {
    "cub200": dict(pool=5594, val=400, full=200, weak=70, quotas={3: 200, 5: 400, 10: 600}),
    "aircraft": dict(pool=6467, val=200, full=100, weak=30, quotas={3: 200, 5: 400, 10: 700}),
    "mammal": dict(pool=68425, val=492, full=246, weak=64, quotas={3: 2097, 5: 3472, 10: 6911}),
}


def experiment_root(project, dataset, percent):
    return project / "result/B_100" / dataset / "Ours/diagnostics" / f"round0_fraction_0p{percent:02d}_seed17"


def paired_args(reference, root, initial, seed):
    if seed not in SEEDS:
        raise ValueError("Only the newly authorized training seeds 1 and 2 are allowed")
    if set(reference) != VALUE_ARGS | BOOLEAN_ARGS | DERIVED_ARGS:
        raise ValueError("Reference argument schema changed")
    for key, value in EXPECTED_SETTINGS.items():
        if reference[key] != value:
            raise ValueError(f"Seed-0 reference changed: {key}")
    result = {}
    for variant in VARIANTS:
        output = root / variant
        if variant == "w_T":
            output /= "alpha_0_0"
        output /= f"cost_1_50/seed{seed}"
        args = copy.deepcopy(reference)
        args.update(seed=seed, output_dir=str(output), round0_full_path=str(initial),
                    no_transition_matrix=variant == "w_o_T")
        result[variant] = dict(args=args, output_dir=str(output))
    return result


def verify_plan(plan):
    import numpy as np
    ds, percent, seed = plan["dataset"], plan["percent"], plan["training_seed"]
    if ds not in DATASETS or percent not in PERCENTS or seed not in SEEDS:
        raise ValueError("Configuration is outside the authorized 36-job scope")
    spec = DATA[ds]
    expected = dict(selection_seed=17, rounding="ceil", fraction=percent / 100,
                    pool_count=spec["pool"], validation_count=spec["val"],
                    initial_count=spec["quotas"][percent], recorded_rounds=list(range(6)),
                    queue="b-batch", node=1, gpus=4, main_training_gpus=1, elapse="72:00:00")
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("Fraction, split, round count, resource or initialization settings changed")
    if plan["core_code_sha256"] != dict(PINNED_CODE, **EXTRA_CORE):
        raise ValueError("Core code does not match the reviewed seed-0 implementation")
    release = Path(plan["snapshot_root"])
    for name, expected_hash in plan["snapshot_sha256"].items():
        if sha256(release / name) != expected_hash:
            raise ValueError(f"Frozen source changed: {name}")
    for path, expected_hash in plan["input_sha256"].items():
        if sha256(path) != expected_hash:
            raise ValueError(f"Prepared input changed: {path}")
    initial = np.load(plan["initial_path"], allow_pickle=False)
    counts = plan["per_class_counts"]
    if (initial.ndim != 1 or not np.issubdtype(initial.dtype, np.integer)
            or len(initial) != expected["initial_count"] or len(np.unique(initial)) != len(initial)
            or np.any(initial < 0) or np.any(initial >= spec["pool"])
            or sha256(plan["initial_path"]) != plan["initial_sha256"]
            or len(counts) != spec["full"]
            or [row["full_class"] for row in counts] != list(range(spec["full"]))
            or sum(row["pool_count"] for row in counts) != spec["pool"]
            or sum(row["round0_count"] for row in counts) != len(initial)
            or any(row["round0_count"] != (row["pool_count"] * percent + 99) // 100 for row in counts)):
        raise ValueError("Invalid per-class R0 selection")
    for kind, classes in (("full", spec["full"]), ("weak", spec["weak"])):
        matrix = np.load(plan["matrices"][kind]["path"], allow_pickle=False)
        if matrix.shape != (classes, classes) or not np.isfinite(matrix).all() or np.any(matrix < 0):
            raise ValueError("Invalid prepared transition matrix")
    for variant in VARIANTS:
        args = plan["variants"][variant]["args"]
        required = dict(EXPECTED_SETTINGS, seed=seed, dataset=ds, num_classes=spec["full"],
                        num_super_classes=spec["weak"], image_size=224,
                        no_transition_matrix=variant == "w_o_T")
        if set(args) != VALUE_ARGS | BOOLEAN_ARGS | DERIVED_ARGS:
            raise ValueError("Unexpected CLI argument schema")
        if any(args.get(key) != value for key, value in required.items()):
            raise ValueError("Scientific training settings changed")
        config = plan["variants"][variant]
        output = Path(config["output_dir"])
        wanted = experiment_root(Path(plan["project_root"]), ds, percent) / variant
        if variant == "w_T":
            wanted /= "alpha_0_0"
        wanted /= f"cost_1_50/seed{seed}"
        if (output != wanted or args["output_dir"] != str(wanted)
                or args["round0_full_path"] != plan["initial_path"]):
            raise ValueError("A seed output or R0 input path is inconsistent")
    pair = plan["variants"]
    difference = {key for key in pair["w_T"]["args"]
                  if pair["w_T"]["args"][key] != pair["w_o_T"]["args"][key]}
    if difference != {"output_dir", "no_transition_matrix"}:
        raise ValueError("The T/no-T pair differs in more than the T flag and output")
    for key, value in plan["environment"].items():
        os.environ[key] = value


def freeze(control):
    core = dict(PINNED_CODE, **EXTRA_CORE)
    for name, expected in core.items():
        if sha256(SOURCE / name) != expected:
            raise ValueError(f"Shared code changed: {name}")
    legacy = ("round0_fraction_sweep_protocol.py", "train_round0_fraction_sweep.py",
              "ours_round0_fraction_sweep.py", "ours_round0_fraction_sweep_run_one.sh",
              "submit_ours_round0_fraction_sweep.sh", "ours_no_t_matched.py", "ours_oracle_seed17.py")
    backend = ("parallel_vcr.py", "test_parallel_vcr.py", "gpu_validation.py", "train_parallel_fraction.py",
               "prepare_aircraft_fraction.py", "prepare_cub_fraction.py", "train_cub_fraction.py",
               "prepare_fraction_seeds12.py", "train_fraction_seeds12.py", "test_fraction_seeds12.py")
    paths = [Path(name) for name in core]
    paths += [Path("experiments/transition_diagnostics") / name for name in legacy]
    paths += [Path("experiments/parallel_vcr") / name for name in backend]
    hashes = {str(path): sha256(SOURCE / path) for path in sorted(paths)}
    release_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    release = control / "code" / release_id / "src"
    for name in hashes:
        immutable_write(release / name, (SOURCE / name).read_bytes())
    return release, hashes, core, {name: hashes["experiments/transition_diagnostics/" + name] for name in legacy}


def metadata(project, dataset):
    if dataset == "cub200":
        labels, _, inputs, _, _ = load_cub(project)
        return labels, inputs
    if dataset == "aircraft":
        labels, _, inputs, _, _ = load_aircraft(project)
        return labels, inputs
    reference_path = experiment_root(project, dataset, 3) / "control/paired_plan.json"
    reference = json.loads(reference_path.read_text())
    os.environ.update(reference["environment"])
    from mammal import load_mammal_metadata
    from loader import split_val_per_class
    values = load_mammal_metadata(use_vlm_labels=True)
    full, weak, weak_pred, full_pred = values[3:7]
    indices, validation = split_val_per_class(full, n_val_per_class=2, seed=42)
    if (len(indices), len(validation)) != (68425, 492):
        raise ValueError("Mammal training/validation split changed")
    labels = {"full": full[indices], "weak_gt": weak[indices],
              "weak_pred": weak_pred[indices], "full_pred": full_pred[indices]}
    inputs = {path: value for path, value in reference["input_sha256"].items()
              if path != reference["initial_path"]}
    for kind in ("full", "weak"):
        inputs.pop(reference["matrices"][kind]["path"], None)
    return labels, inputs


def prepare(project, control):
    import numpy as np
    receipt = control / "submission_receipt.json"
    if receipt.exists() and json.loads(receipt.read_text()).get("submitted_jobs"):
        raise ValueError("Preserve previously submitted plans; use --submit to reconcile/continue")
    os.chdir(project)
    release, hashes, core, legacy = freeze(control)
    jobs, protected = [], {}
    for dataset in DATASETS:
        labels, common_inputs = metadata(project, dataset)
        for percent in PERCENTS:
            root = experiment_root(project, dataset, percent)
            original = root / "control/paired_plan.json"
            # A dedicated seed-17 10% plan did not exist for CUB200. Build the
            # exact percentage input in the new control area, without touching
            # either historical three-per-class runs or submitted seed-0 plans.
            source_plan = original if original.exists() else experiment_root(project, dataset, 5) / "control/paired_plan.json"
            reference = json.loads(source_plan.read_text())
            inputs = dict(common_inputs)
            inputs[str(source_plan)] = sha256(source_plan)
            protected[str(source_plan)] = sha256(source_plan)
            selected, counts = select_percent(labels["full"], percent, seed=17)
            if len(selected) != DATA[dataset]["quotas"][percent]:
                raise ValueError("R0 quota differs from the reviewed dataset counts")
            assets = control / "inputs" / dataset / f"r{percent}"
            if original.exists():
                initial = Path(reference["initial_path"])
                np.testing.assert_array_equal(np.load(initial, allow_pickle=False), selected)
                if reference["per_class_counts"] != counts:
                    # Older plans may include class-name metadata; compare the
                    # sampling fields, which are the scientifically relevant ones.
                    for actual, expected in zip(reference["per_class_counts"], counts):
                        if any(actual[key] != value for key, value in expected.items()):
                            raise ValueError("Original per-class quotas changed")
            else:
                if dataset != "cub200" or percent != 10:
                    raise FileNotFoundError(original)
                initial = assets / "round0_full_cub200_10pct_seed17.npy"
                immutable_write(initial, npy_bytes(selected))
            inputs[str(initial)] = sha256(initial)
            protected[str(initial)] = sha256(initial)
            matrices = {}
            for kind, gt, pred, classes in (("full", labels["full"], labels["full_pred"], DATA[dataset]["full"]),
                                           ("weak", labels["weak_gt"], labels["weak_pred"], DATA[dataset]["weak"])):
                matrix, available = estimate_selected_matrix(gt, pred, selected, classes)
                path = Path(reference["matrices"][kind]["path"]) if original.exists() else assets / f"expected_T_{kind}.npy"
                if original.exists():
                    np.testing.assert_allclose(np.load(path, allow_pickle=False), matrix, rtol=0, atol=1e-15)
                else:
                    immutable_write(path, npy_bytes(matrix))
                inputs[str(path)] = sha256(path)
                protected[str(path)] = sha256(path)
                matrices[kind] = dict(path=str(path), shape=list(matrix.shape), available_calibration_labels=available)
            for seed in SEEDS:
                pair = paired_args(reference["variants"]["w_o_T"]["args"], root, initial, seed)
                for config in pair.values():
                    output = Path(config["output_dir"])
                    if output.exists() and any(output.iterdir()):
                        raise ValueError(f"Refusing to overwrite an existing seed: {output}")
                plan_path = control / "plans" / dataset / f"r{percent}" / f"seed{seed}" / "paired_plan.json"
                plan = dict(dataset=dataset, percent=percent, fraction=percent / 100, rounding="ceil",
                            selection_seed=17, training_seed=seed, pool_count=DATA[dataset]["pool"],
                            validation_count=DATA[dataset]["val"], initial_count=len(selected),
                            initial_path=str(initial), initial_sha256=sha256(initial), per_class_counts=counts,
                            protocol_name=f"round0_fraction_0p{percent:02d}_seed17", plan_path=str(plan_path),
                            project_root=str(project), variants=pair, matrices=matrices, input_sha256=inputs,
                            core_code_sha256=core, protocol_code_sha256=legacy,
                            snapshot_root=str(release), snapshot_sha256=hashes,
                            environment=reference.get("environment", {}), source_reference=str(source_plan),
                            annotation_source="Original Gemini labels, same as seed 0", recorded_rounds=list(range(6)),
                            initial_human_full_cost=len(selected), queue="b-batch", node=1, gpus=4,
                            main_training_gpus=1, elapse="72:00:00")
                immutable_write(plan_path, (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode())
                verify_plan(plan)
                for variant in VARIANTS:
                    identifier = f"{dataset[0]}{percent}{'t' if variant == 'w_T' else 'n'}s{seed}_4g"
                    folder = control / "jobs" / release.parent.name / identifier
                    folder.mkdir(parents=True, exist_ok=True)
                    checksum = folder / "inputs.sha256"
                    checks = dict(inputs, **{str(release / name): value for name, value in hashes.items()})
                    checks[str(plan_path)] = sha256(plan_path)
                    immutable_write(checksum, "".join(f"{value}  {path}\n" for path, value in sorted(checks.items())).encode())
                    path, log = folder / "job.sh", folder / "job.out"
                    command = command_for(pair[variant]["args"])
                    command[1] = str(release / "experiments/parallel_vcr/train_fraction_seeds12.py")
                    script = (
                        f"#!/bin/bash\n#PJM -N {identifier}\n#PJM -L rscgrp=b-batch\n#PJM -L node=1\n"
                        f"#PJM -L elapse=72:00:00\n#PJM -j\n#PJM -o {log}\n\nset -eo pipefail\n"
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
                    immutable_write(path, script.encode())
                    path.chmod(0o755)
                    subprocess.run(["bash", "-n", str(path)], check=True)
                    jobs.append(dict(key=f"{dataset}/{percent}/seed{seed}/{variant}", dataset=dataset,
                                     percent=percent, variant=variant, training_seed=seed, selection_seed=17,
                                     initial_count=len(selected), args=pair[variant]["args"],
                                     output_dir=pair[variant]["output_dir"], job_name=identifier,
                                     job_path=str(path), job_sha256=sha256(path), log_path=str(log), control=str(folder),
                                     plan_path=str(plan_path), plan_sha256=sha256(plan_path), checksums=str(checksum),
                                     queue="b-batch", node=1, gpus=4, main_training_gpus=1, elapse="72:00:00"))
            print("FRACTION_SEEDS12_PREFLIGHT_PASS", dataset, percent, len(selected), "seeds=1,2", flush=True)
    if len(jobs) != 36 or len({j["output_dir"] for j in jobs}) != 36:
        raise ValueError("Expected 36 distinct new outputs")
    atomic_json(receipt, dict(status="prepared_not_submitted", jobs=jobs, submitted_jobs={},
                             protected_sha256=protected, source_snapshot=str(release),
                             prepared_at=datetime.datetime.now().astimezone().isoformat()))
    print("PREPARED_36_JOBS_NO_SUBMISSION", str(receipt), flush=True)


def submit(control):
    path = control / "submission_receipt.json"
    record = json.loads(path.read_text())
    jobs = record["jobs"]
    expected = {(ds, percent, seed, variant) for ds in DATASETS for percent in PERCENTS
                for seed in SEEDS for variant in VARIANTS}
    if len(jobs) != 36 or {(j["dataset"], j["percent"], j["training_seed"], j["variant"]) for j in jobs} != expected:
        raise ValueError("Submission scope must be exactly the authorized 36 jobs")
    for original, expected_hash in record["protected_sha256"].items():
        if sha256(original) != expected_hash:
            raise ValueError("A seed-0 artifact changed; do not submit")
    for job in jobs:
        if sha256(job["job_path"]) != job["job_sha256"] or sha256(job["plan_path"]) != job["plan_sha256"]:
            raise ValueError("Prepared script or plan changed")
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
            raise ValueError("This configuration is already in the queue")
        output = Path(job["output_dir"])
        if output.exists() and any(output.iterdir()):
            raise ValueError("An unrecorded run already wrote this output; reconcile before submitting")
        attempt = dict(status="submitting", attempted_at=datetime.datetime.now().astimezone().isoformat())
        record["submitted_jobs"][key] = attempt
        atomic_json(path, record)
        result = subprocess.run(["pjsub", job["job_path"]], env=env, capture_output=True, text=True, timeout=60)
        attempt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout + result.stderr, re.I)
        if result.returncode != 0 or not match:
            attempt["status"] = "needs_reconciliation"
            atomic_json(path, record)
            raise RuntimeError(f"PJM did not return a successful job ID: {result.stdout} {result.stderr}")
        attempt.update(status="submitted", job_id=match.group(1))
        atomic_json(path, record)
        print("SUBMITTED", key, attempt["job_id"], flush=True)
    record["status"] = "36_jobs_submitted"
    atomic_json(path, record)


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
