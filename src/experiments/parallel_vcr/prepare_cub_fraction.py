"""Prepare four isolated CUB200 fraction jobs; submit only after reviewing them."""

import argparse
import csv
import datetime
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
sys.path.insert(0, str(SOURCE / "experiments/transition_diagnostics"))
from prepare_aircraft_fraction import (
    EXPECTED_SETTINGS, EXTRA_CORE, PINNED_CODE, VARIANTS, atomic_json,
    immutable_write, npy_bytes, paired_args as reviewed_pair, sha256,
)
from ours_no_t_matched import command_for
from round0_fraction_sweep_protocol import estimate_selected_matrix, select_percent

CONTROL_REL = Path("result/B_100/control/transition_diagnostics/cub200_fraction_seed17_parallel_vcr")
PERCENTS = (3, 5)
LABEL_HASHES = {"cub_predicted_full_labels.npy": "493d51eb72ef819e41f4a87d028a2a373f26fe90b54a837f4a62a7c831ae3a68",
                "cub_predicted_weak_labels.npy": "c703d41c0e5e0a4323994a5ea8df1fcee3e6af90e2afa37ad6134f476486bd5f"}


def paired_args(reference, root, initial):
    pair = reviewed_pair(reference, root, initial)
    for config in pair.values():
        config["args"].update(dataset="cub200", num_classes=200, num_super_classes=70)
    return pair


def verify_plan(plan):
    import numpy as np
    if (plan["dataset"], plan["percent"], plan["selection_seed"], plan["rounding"]) not in {
            ("cub200", p, 17, "ceil") for p in PERCENTS}:
        raise ValueError("Unexpected CUB200 initialization protocol")
    if (plan["fraction"] != plan["percent"] / 100 or plan["pool_count"] != 5594
            or plan["validation_count"] != 400 or plan["initial_count"] != {3: 200, 5: 400}[plan["percent"]]):
        raise ValueError("CUB200 fraction, split or initial Human-Full quota changed")
    for name, expected in plan["snapshot_sha256"].items():
        if sha256(Path(plan["snapshot_root"]) / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    for name, expected in plan["input_sha256"].items():
        if sha256(name) != expected:
            raise ValueError(f"Prepared input changed: {name}")
    initial = np.load(plan["initial_path"], allow_pickle=False)
    if (initial.ndim != 1 or not np.issubdtype(initial.dtype, np.integer)
            or len(initial) != plan["initial_count"] or len(np.unique(initial)) != len(initial)
            or np.any(initial < 0) or np.any(initial >= 5594)):
        raise ValueError("Invalid CUB200 R0 pool indices")
    for variant in VARIANTS:
        args = plan["variants"][variant]["args"]
        expected = dict(EXPECTED_SETTINGS, dataset="cub200", num_classes=200, num_super_classes=70,
                        image_size=224, no_transition_matrix=variant == "w_o_T")
        bad = {key: (args.get(key), value) for key, value in expected.items()
               if key != "resume" and args.get(key) != value}
        if bad or args["round0_full_path"] != plan["initial_path"]:
            raise ValueError(f"CUB200 training settings changed: {bad}")


def load_cub(project):
    """Reproduce the shared loader's metadata merge/factorization, without images."""
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(project))
    import cub200
    from loader import split_val_per_class
    data_root = (project / cub200.root / "CUB_200_2011").resolve()
    inputs = {str(data_root / name): sha256(data_root / name)
              for name in ("images.txt", "image_class_labels.txt", "train_test_split.txt", "classes.txt")}
    images = pd.read_csv(data_root / "images.txt", sep=" ", names=["img_id", "filepath"])
    labels = pd.read_csv(data_root / "image_class_labels.txt", sep=" ", names=["img_id", "target"])
    split = pd.read_csv(data_root / "train_test_split.txt", sep=" ", names=["img_id", "is_train"])
    if any(not frame.img_id.is_unique for frame in (images, labels, split)):
        raise ValueError("Duplicate CUB200 source metadata image IDs")
    if not (set(images.img_id) == set(labels.img_id) == set(split.img_id)):
        raise ValueError("CUB200 image, class and split metadata IDs disagree")
    # These operations and their order match cub200.load_cub_2011_train_test_as_numpy.
    images["class"] = images.filepath.apply(lambda x: x.split("/")[0].split(".")[-1])
    images["suffix"] = images["class"].apply(lambda x: x.split("_")[-1])
    images["suffix_id"] = pd.factorize(images["suffix"])[0]
    data = images.merge(labels, on="img_id").merge(split, on="img_id")
    data["target"] = data["target"] - 1
    train, test = data[data.is_train == 1], data[data.is_train == 0]
    full_names = cub200.name_to_class_names_cub_2011()
    weak_map = dict(zip(data["suffix"], data["suffix_id"]))
    if (len(train), len(test), len(full_names), len(weak_map)) != (5994, 5794, 200, 70):
        raise ValueError("Unexpected CUB200 source split or class vocabulary")
    if set(train.img_id) & set(test.img_id) or set(train.target.unique()) != set(range(200)):
        raise ValueError("CUB200 train/test overlap or full-class IDs changed")
    folders = set(path.split("/")[0] for path in data.filepath)
    present = {folder: set(os.listdir(data_root / "images" / folder)) for folder in folders}
    if any(path.split("/", 1)[1] not in present[path.split("/", 1)[0]] for path in data.filepath):
        raise FileNotFoundError("A CUB200 image referenced by the original metadata is missing")
    full, weak = train.target.to_numpy(), train.suffix_id.to_numpy()
    predictions, coverage = {}, {}
    for kind, mapping, gt in (("full", {name: i for i, name in enumerate(full_names)}, full),
                              ("weak", weak_map, weak)):
        path = project / "result" / f"cub_predicted_{kind}_labels.npy"
        if sha256(path) != LABEL_HASHES[path.name]:
            raise ValueError(f"The original Gemini annotation file changed: {path}")
        inputs[str(path)] = LABEL_HASHES[path.name]
        raw = np.load(path, allow_pickle=True)
        if raw.shape != (5994,):
            raise ValueError("CUB200 Gemini prediction count does not match source train")
        mapped = cub200.map_predicted_labels(raw, mapping)
        predictions[kind] = mapped
        coverage[kind] = dict(available=int((mapped >= 0).sum()), correct=int((mapped == gt).sum()),
                              total=5994, accuracy_percent=100 * float((mapped == gt).mean()))
    indices, val_indices = split_val_per_class(full, n_val_per_class=2, seed=42)
    if (len(indices), len(val_indices)) != (5594, 400):
        raise ValueError("Unexpected CUB200 AL train/validation split")
    result = {"full": full[indices], "weak_gt": weak[indices],
              "full_pred": predictions["full"][indices], "weak_pred": predictions["weak"][indices]}
    if set(np.unique(np.bincount(result["full"]))) != {27, 28}:
        raise ValueError("Unexpected CUB200 per-class pool counts")
    return result, full_names, inputs, coverage, data_root


def freeze(control):
    core = dict(PINNED_CODE, **EXTRA_CORE)
    for name, expected in core.items():
        if sha256(SOURCE / name) != expected:
            raise ValueError(f"Shared training code differs from the reviewed snapshot: {name}")
    legacy = ("round0_fraction_sweep_protocol.py", "train_round0_fraction_sweep.py",
              "ours_round0_fraction_sweep.py", "ours_round0_fraction_sweep_run_one.sh",
              "submit_ours_round0_fraction_sweep.sh", "ours_no_t_matched.py", "ours_oracle_seed17.py")
    backend = ("parallel_vcr.py", "test_parallel_vcr.py", "gpu_validation.py", "train_parallel_fraction.py",
               "prepare_aircraft_fraction.py", "prepare_cub_fraction.py", "train_cub_fraction.py")
    paths = [Path(name) for name in core]
    paths += [Path("experiments/transition_diagnostics") / name for name in legacy]
    paths += [Path("experiments/parallel_vcr") / name for name in backend]
    hashes = {str(path): sha256(SOURCE / path) for path in sorted(paths)}
    release_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    release = control / "code" / release_id / "src"
    for name in hashes:
        immutable_write(release / name, (SOURCE / name).read_bytes())
    return release, hashes, core, {name: hashes["experiments/transition_diagnostics/" + name] for name in legacy}


def prepare(project, control, hours):
    receipt = control / "submission_receipt.json"
    if receipt.is_file() and json.loads(receipt.read_text()).get("submitted_jobs"):
        raise ValueError("Preserve already submitted CUB200 experiments")
    os.chdir(project)
    reference_path = project / "result/B_100/mammal/Ours/diagnostics/round0_fraction_0p03_seed17/control/paired_plan.json"
    reference = json.loads(reference_path.read_text())["variants"]["w_o_T"]["args"]
    labels, names, inputs, coverage, data_root = load_cub(project)
    inputs[str(reference_path)] = sha256(reference_path)
    release, hashes, core, legacy = freeze(control)
    jobs = []
    for percent in PERCENTS:
        root = project / "result/B_100/cub200/Ours/diagnostics" / f"round0_fraction_0p{percent:02d}_seed17"
        folder = root / "control"
        initial = folder / f"round0_full_cub200_{percent}pct_seed17.npy"
        selected, counts = select_percent(labels["full"], percent, seed=17)
        pair = paired_args(reference, root, initial)
        for config in pair.values():
            out = Path(config["output_dir"])
            if out.exists() and any(out.iterdir()):
                raise ValueError(f"Refusing to overwrite an existing CUB200 experiment: {out}")
        immutable_write(initial, npy_bytes(selected))
        per_input = dict(inputs, **{str(initial): sha256(initial)})
        matrices = {}
        for kind, gt, pred, classes in (("full", labels["full"], labels["full_pred"], 200),
                                       ("weak", labels["weak_gt"], labels["weak_pred"], 70)):
            matrix, available = estimate_selected_matrix(gt, pred, selected, classes)
            path = folder / f"expected_T_{kind}.npy"
            immutable_write(path, npy_bytes(matrix))
            per_input[str(path)] = sha256(path)
            matrices[kind] = dict(path=str(path), shape=list(matrix.shape), available_calibration_labels=available)
        plan_path = folder / "paired_plan.json"
        plan = dict(dataset="cub200", percent=percent, fraction=percent / 100, rounding="ceil",
                    selection_seed=17, pool_count=5594, validation_count=400, initial_count=len(selected),
                    initial_path=str(initial), initial_sha256=sha256(initial), per_class_counts=counts,
                    protocol_name=f"round0_fraction_0p{percent:02d}_seed17", plan_path=str(plan_path),
                    variants=pair, matrices=matrices, input_sha256=per_input,
                    core_code_sha256=core, protocol_code_sha256=legacy,
                    snapshot_root=str(release), snapshot_sha256=hashes, environment={},
                    source_reference=str(reference_path), data_root=str(data_root), label_coverage=coverage,
                    annotation_source="Original Gemini annotation arrays", recorded_rounds=list(range(6)),
                    initial_human_full_cost=len(selected), queue="b-batch", elapse=f"{hours}:00:00")
        atomic_json(plan_path, plan)
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=("full_class", "class_name", "pool_count", "round0_count"))
        writer.writeheader()
        writer.writerows(dict(row, class_name=names[row["full_class"]]) for row in counts)
        immutable_write(folder / "round0_per_class.csv", buffer.getvalue().encode())
        verify_plan(plan)
        for variant in VARIANTS:
            identifier = f"c_r{percent}{'t' if variant == 'w_T' else 'n'}_4g"
            job_control = control / "jobs" / release.parent.name / identifier
            job_control.mkdir(parents=True, exist_ok=True)
            checks = dict(per_input, **{str(release / name): value for name, value in hashes.items()})
            checks[str(plan_path)] = sha256(plan_path)
            checksum = job_control / "inputs.sha256"
            checksum.write_text("".join(f"{value}  {path}\n" for path, value in sorted(checks.items())))
            path, log = job_control / "job.sh", job_control / "job.out"
            command = command_for(pair[variant]["args"])
            command[1] = str(release / "experiments/parallel_vcr/train_cub_fraction.py")
            path.write_text(
                f"#!/bin/bash\n#PJM -N {identifier}\n#PJM -L rscgrp=b-batch\n#PJM -L node=1\n"
                f"#PJM -L elapse={hours}:00:00\n#PJM -j\n#PJM -o {log}\n\nset -eo pipefail\n"
                f"cd {shlex.quote(str(project))}\n"
                'export BASHRCSOURCED="${BASHRCSOURCED:-0}"\nsource "$HOME/miniconda3/etc/profile.d/conda.sh"\n'
                "conda activate genkai\nif type module >/dev/null 2>&1; then module load cuda; fi\n"
                "export HF_HUB_OFFLINE=1\nexport PYTHONUNBUFFERED=1\n"
                f"export ICIP4_PROJECT_ROOT={shlex.quote(str(project))}\n"
                f"export ROUND0_FRACTION_PLAN={shlex.quote(str(plan_path))}\n"
                f"export ROUND0_FRACTION_VARIANT={variant}\n"
                f"export ICIP4_VCR_CONTROL={shlex.quote(str(job_control))}\n"
                f"sha256sum --check --quiet {shlex.quote(str(checksum))}\n"
                f"python -u {shlex.quote(str(release / 'experiments/parallel_vcr/gpu_validation.py'))} "
                f"--output {shlex.quote(str(job_control / 'gpu_validation.json'))}\n"
                f"exec {shlex.join(command)}\n")
            path.chmod(0o755)
            subprocess.run(["bash", "-n", str(path)], check=True)
            jobs.append(dict(key=f"{percent}/{variant}", dataset="cub200", percent=percent, variant=variant,
                             training_seed=0, selection_seed=17, initial_count=len(selected),
                             samples_per_class={3: 1, 5: 2}[percent], args=pair[variant]["args"],
                             job_name=identifier, job_path=str(path), job_sha256=sha256(path), log_path=str(log),
                             control=str(job_control), output_dir=pair[variant]["output_dir"],
                             plan_path=str(plan_path), plan_sha256=sha256(plan_path), checksums=str(checksum),
                             queue="b-batch", node=1, gpus=4, main_training_gpus=1, elapse=f"{hours}:00:00"))
        print("CUB_FRACTION_PREFLIGHT_PASS", percent, "percent", len(selected), "Human-Full; paired R0 and T verified", flush=True)
    atomic_json(receipt, dict(status="prepared_not_submitted", prepared_at=datetime.datetime.now().astimezone().isoformat(),
                             source_snapshot=str(release), jobs=jobs, submitted_jobs={}))
    print("PREPARED_FOUR_JOBS_NO_SUBMISSION", str(receipt), flush=True)


def submit(control):
    path = control / "submission_receipt.json"
    record = json.loads(path.read_text())
    if len(record["jobs"]) != 4:
        raise ValueError("Expected exactly four reviewed CUB200 jobs")
    env = os.environ.copy()
    env.pop("PYTHONNOUSERSITE", None)
    for job in record["jobs"]:
        if sha256(job["job_path"]) != job["job_sha256"] or sha256(job["plan_path"]) != job["plan_sha256"]:
            raise ValueError("A reviewed plan or script changed")
        verify_plan(json.loads(Path(job["plan_path"]).read_text()))
        subprocess.run(["sha256sum", "--check", "--quiet", job["checksums"]], check=True)
    for job in record["jobs"]:
        prior = record["submitted_jobs"].get(job["key"])
        if prior:
            if prior.get("job_id"):
                print("ALREADY_SUBMITTED", job["key"], prior["job_id"], flush=True)
                continue
            raise ValueError("Reconcile the earlier submission response before retrying")
        queue = subprocess.run(["pjstat"], env=env, capture_output=True, text=True, check=True).stdout
        if any(job["job_name"] in line for line in queue.splitlines()):
            raise ValueError("This CUB200 configuration is already active")
        attempt = dict(status="submitting", attempted_at=datetime.datetime.now().astimezone().isoformat())
        record["submitted_jobs"][job["key"]] = attempt
        atomic_json(path, record)
        result = subprocess.run(["pjsub", job["job_path"]], env=env, capture_output=True, text=True, timeout=60)
        attempt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout + result.stderr, re.I)
        if result.returncode != 0 or not match:
            attempt["status"] = "needs_reconciliation"
            atomic_json(path, record)
            raise RuntimeError("PJM returned no unambiguous successful job ID")
        attempt.update(status="submitted", job_id=match.group(1))
        atomic_json(path, record)
        print("SUBMITTED", job["key"], attempt["job_id"], flush=True)
    record["status"] = "four_jobs_submitted"
    atomic_json(path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, choices=(48, 72, 96, 120), default=72)
    parser.add_argument("--submit", action="store_true", help="Submit the four previously prepared and reviewed jobs")
    args = parser.parse_args()
    control = SOURCE / CONTROL_REL
    control.mkdir(parents=True, exist_ok=True)
    with (control / "prepare_submit.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.submit:
            submit(control)
        else:
            prepare(SOURCE, control, args.hours)


if __name__ == "__main__":
    main()
