"""Prepare six isolated Aircraft fraction jobs; --submit is an explicit next step."""

import argparse
import copy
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
from ours_no_t_matched import BOOLEAN_ARGS, DERIVED_ARGS, PINNED_CODE, VALUE_ARGS, command_for
from round0_fraction_sweep_protocol import estimate_selected_matrix, select_percent

CONTROL_REL = Path("result/B_100/control/transition_diagnostics/aircraft_fraction_seed17_parallel_vcr")
PERCENTS = (3, 5, 10)
VARIANTS = ("w_T", "w_o_T")
EXTRA_CORE = {"aircraft.py": "2d0b539a63b97d967f1171f81a30ded7da01106ff57e25f368c4392e8513e5ec",
              "cub200.py": "b47190facf1d086fbd6cfbce849c0270febea0c3420bca5de101c4c1cc7dda1a"}
LABEL_HASHES = {"air_predicted_full_labels.npy": "656f003ff459b7907e1814855d88bd797447232824c8992bf1770d6a795ddaaf",
                "air_predicted_weak_labels.npy": "5b72b293f265c1faba55b40c2b6c14d30d03581aa8c2528c6830df10c5142a45"}
EXPECTED_SETTINGS = dict(budget=100, cost_weak=.02, cost_human_weak=.1, seed=0,
                         round0_selection_seed=17, num_rounds=6, num_epochs=50,
                         model_backbone="vit_b_16", optimizer="adam", lr=3e-5,
                         batch_size=32, num_workers=4, uncertainty="margin", device="cuda:0",
                         no_ai_full=False, no_vlm_labels=False, ai_full_to_weak_mode="none",
                         transition_matrix_source="round0", transition_matrix_smoothing_alpha=0.0,
                         resume=False)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def immutable_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError(f"A frozen input changed: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(value)


def npy_bytes(array):
    import numpy as np
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def paired_args(reference, root, initial):
    expected_keys = VALUE_ARGS | BOOLEAN_ARGS | DERIVED_ARGS
    if set(reference) != expected_keys:
        raise ValueError("The reviewed reference argument schema changed")
    for key, value in EXPECTED_SETTINGS.items():
        if reference[key] != value:
            raise ValueError(f"Reference setting changed: {key}: {reference[key]} != {value}")
    result = {}
    for variant in VARIANTS:
        output = root / variant
        if variant == "w_T":
            output /= "alpha_0_0"
        output /= "cost_1_50/seed0"
        args = copy.deepcopy(reference)
        args.update(dataset="aircraft", num_classes=100, num_super_classes=30, image_size=224,
                    output_dir=str(output), round0_full_path=str(initial),
                    no_transition_matrix=variant == "w_o_T")
        result[variant] = dict(args=args, output_dir=str(output))
    difference = {key for key in expected_keys if result["w_T"]["args"][key] != result["w_o_T"]["args"][key]}
    if difference != {"output_dir", "no_transition_matrix"}:
        raise ValueError(f"Unexpected differences in the paired experiment: {difference}")
    return result


def verify_plan(plan):
    import numpy as np
    if (plan["dataset"], plan["percent"], plan["selection_seed"], plan["rounding"]) not in {
            ("aircraft", p, 17, "ceil") for p in PERCENTS}:
        raise ValueError("Unexpected Aircraft initialization protocol")
    if plan["fraction"] != plan["percent"] / 100 or plan["pool_count"] != 6467 or plan["validation_count"] != 200:
        raise ValueError("Aircraft fraction or train/validation split changed")
    if plan["initial_count"] != {3: 200, 5: 400, 10: 700}[plan["percent"]]:
        raise ValueError("Incorrect initial Human-Full sample count")
    release = Path(plan["snapshot_root"])
    for name, expected in plan["snapshot_sha256"].items():
        if sha256(release / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    for name, expected in plan["input_sha256"].items():
        if sha256(name) != expected:
            raise ValueError(f"Prepared input changed: {name}")
    initial = np.load(plan["initial_path"], allow_pickle=False)
    if (initial.ndim != 1 or not np.issubdtype(initial.dtype, np.integer)
            or len(initial) != plan["initial_count"] or len(np.unique(initial)) != len(initial)
            or np.any(initial < 0) or np.any(initial >= plan["pool_count"])):
        raise ValueError("Invalid Aircraft R0 pool indices")
    for variant in VARIANTS:
        args = plan["variants"][variant]["args"]
        required = dict(EXPECTED_SETTINGS, dataset="aircraft", num_classes=100, num_super_classes=30,
                        image_size=224, no_transition_matrix=variant == "w_o_T")
        bad = {key: (args.get(key), value) for key, value in required.items()
               if key != "resume" and args.get(key) != value}
        if bad or args["round0_full_path"] != plan["initial_path"]:
            raise ValueError(f"Training configuration differs from the reviewed settings: {bad}")


def load_aircraft(project):
    """Use the original metadata mapping and validation split, without loading images."""
    import numpy as np
    sys.path.insert(0, str(project))
    import aircraft
    from loader import split_val_per_class
    data_root = (project / aircraft.DATA_DIR / "fgvc-aircraft-2013b").resolve()
    inputs = {}
    for split in ("trainval", "test"):
        for kind in ("variant", "manufacturer"):
            path = data_root / "data" / f"images_{kind}_{split}.txt"
            inputs[str(path)] = sha256(path)
    train = aircraft.read_metadata_df(str(data_root), "trainval")
    test = aircraft.read_metadata_df(str(data_root), "test")
    full_names = sorted(train["full_label_str"].unique())
    weak_names = sorted(train["weak_label_str"].unique())
    if (len(train), len(test), len(full_names), len(weak_names)) != (6667, 3333, 100, 30):
        raise ValueError("Unexpected Aircraft source split or class counts")
    if set(train.img_id) & set(test.img_id) or not train.img_id.is_unique or not test.img_id.is_unique:
        raise ValueError("Train/test Aircraft IDs overlap or contain duplicates")
    full_map = {name: i for i, name in enumerate(full_names)}
    weak_map = {name: i for i, name in enumerate(weak_names)}
    full = train.full_label_str.map(full_map).to_numpy(dtype=int)
    weak = train.weak_label_str.map(weak_map).to_numpy(dtype=int)
    if test.full_label_str.map(full_map).isna().any() or test.weak_label_str.map(weak_map).isna().any():
        raise ValueError("Test class names differ from the training vocabulary")
    available = {entry.name for entry in (data_root / "data/images").iterdir() if entry.is_file()}
    if any(f"{key}.jpg" not in available for key in list(train.img_id) + list(test.img_id)):
        raise FileNotFoundError("An Aircraft image referenced by train/test metadata is missing")
    predictions, coverage = {}, {}
    for kind, mapping, gt in (("full", full_map, full), ("weak", weak_map, weak)):
        path = project / "result" / f"air_predicted_{kind}_labels.npy"
        expected = LABEL_HASHES[path.name]
        if sha256(path) != expected:
            raise ValueError(f"The original Gemini annotation file changed: {path}")
        inputs[str(path)] = expected
        labels = np.load(path, allow_pickle=True)
        if labels.shape != (6667,):
            raise ValueError("Aircraft prediction count/order does not match source train")
        mapped = aircraft.map_predicted_labels(labels, mapping)
        predictions[kind] = mapped
        coverage[kind] = dict(available=int((mapped >= 0).sum()), correct=int((mapped == gt).sum()),
                              total=6667, accuracy_percent=100 * float((mapped == gt).mean()))
    indices, validation = split_val_per_class(full, n_val_per_class=2, seed=42)
    if (len(indices), len(validation)) != (6467, 200):
        raise ValueError("Unexpected Aircraft AL pool size")
    labels = {"full": full[indices], "weak_gt": weak[indices],
              "full_pred": predictions["full"][indices], "weak_pred": predictions["weak"][indices]}
    if set(np.unique(np.bincount(labels["full"]))) != {64, 65}:
        raise ValueError("Unexpected Aircraft per-class pool counts")
    return labels, full_names, inputs, coverage, data_root


def freeze(control):
    core = dict(PINNED_CODE, **EXTRA_CORE)
    for name, expected in core.items():
        if sha256(SOURCE / name) != expected:
            raise ValueError(f"Shared training code differs from the running experiments: {name}")
    legacy = ("round0_fraction_sweep_protocol.py", "train_round0_fraction_sweep.py",
              "ours_round0_fraction_sweep.py", "ours_round0_fraction_sweep_run_one.sh",
              "submit_ours_round0_fraction_sweep.sh", "ours_no_t_matched.py", "ours_oracle_seed17.py")
    backend = ("parallel_vcr.py", "test_parallel_vcr.py", "gpu_validation.py", "train_parallel_fraction.py")
    paths = [Path(name) for name in core]
    paths += [Path("experiments/transition_diagnostics") / name for name in legacy]
    paths += [Path("experiments/parallel_vcr") / name for name in
              (*backend, "prepare_aircraft_fraction.py", "train_aircraft_fraction.py")]
    hashes = {str(path): sha256(SOURCE / path) for path in sorted(paths)}
    release_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    release = control / "code" / release_id / "src"
    for name in hashes:
        immutable_write(release / name, (SOURCE / name).read_bytes())
    return release, hashes, core, {name: hashes["experiments/transition_diagnostics/" + name] for name in legacy}


def prepare(project, control, hours):
    import numpy as np
    receipt = control / "submission_receipt.json"
    if receipt.is_file() and json.loads(receipt.read_text()).get("submitted_jobs"):
        raise ValueError("Jobs have already been submitted; preserve their prepared inputs")
    os.chdir(project)
    reference_path = project / "result/B_100/mammal/Ours/diagnostics/round0_fraction_0p03_seed17/control/paired_plan.json"
    reference = json.loads(reference_path.read_text())["variants"]["w_o_T"]["args"]
    labels, class_names, inputs, coverage, data_root = load_aircraft(project)
    inputs[str(reference_path)] = sha256(reference_path)
    release, hashes, core, legacy = freeze(control)
    jobs = []
    for percent in PERCENTS:
        root = project / "result/B_100/aircraft/Ours/diagnostics" / f"round0_fraction_0p{percent:02d}_seed17"
        folder = root / "control"
        initial = folder / f"round0_full_aircraft_{percent}pct_seed17.npy"
        indices, counts = select_percent(labels["full"], percent, seed=17)
        variants = paired_args(reference, root, initial)
        for value in variants.values():
            out = Path(value["output_dir"])
            if out.exists() and any(out.iterdir()):
                raise ValueError(f"Refusing to prepare over an existing experiment: {out}")
        immutable_write(initial, npy_bytes(indices))
        per_input = dict(inputs, **{str(initial): sha256(initial)})
        matrices = {}
        for kind, gt, pred, n in (("full", labels["full"], labels["full_pred"], 100),
                                  ("weak", labels["weak_gt"], labels["weak_pred"], 30)):
            matrix, available = estimate_selected_matrix(gt, pred, indices, n)
            path = folder / f"expected_T_{kind}.npy"
            immutable_write(path, npy_bytes(matrix))
            per_input[str(path)] = sha256(path)
            matrices[kind] = dict(path=str(path), shape=list(matrix.shape), available_calibration_labels=available)
        plan_path = folder / "paired_plan.json"
        plan = dict(dataset="aircraft", percent=percent, fraction=percent / 100, rounding="ceil",
                    selection_seed=17, pool_count=6467, validation_count=200, initial_count=len(indices),
                    initial_path=str(initial), initial_sha256=sha256(initial), per_class_counts=counts,
                    protocol_name=f"round0_fraction_0p{percent:02d}_seed17", plan_path=str(plan_path),
                    variants=variants, matrices=matrices, input_sha256=per_input,
                    core_code_sha256=core, protocol_code_sha256=legacy,
                    snapshot_root=str(release), snapshot_sha256=hashes, environment={},
                    source_reference=str(reference_path), data_root=str(data_root),
                    annotation_source="Original Gemini files, not the new open-VLM predictions",
                    label_coverage=coverage, recorded_rounds=list(range(6)),
                    initial_human_full_cost=len(indices), queue="b-batch", elapse=f"{hours}:00:00")
        atomic_json(plan_path, plan)
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=("full_class", "class_name", "pool_count", "round0_count"))
        writer.writeheader()
        writer.writerows(dict(value, class_name=class_names[value["full_class"]]) for value in counts)
        immutable_write(folder / "round0_per_class.csv", buffer.getvalue().encode())
        verify_plan(plan)
        for variant in VARIANTS:
            identifier = f"a_r{percent}{'t' if variant == 'w_T' else 'n'}_4g"
            job_control = control / "jobs" / release.parent.name / identifier
            job_control.mkdir(parents=True, exist_ok=True)
            checksum = job_control / "inputs.sha256"
            checks = dict(per_input, **{str(release / name): value for name, value in hashes.items()})
            checks[str(plan_path)] = sha256(plan_path)
            checksum.write_text("".join(f"{value}  {path}\n" for path, value in sorted(checks.items())))
            path, log = job_control / "job.sh", job_control / "job.out"
            command = command_for(variants[variant]["args"])
            command[1] = str(release / "experiments/parallel_vcr/train_aircraft_fraction.py")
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
            jobs.append(dict(key=f"{percent}/{variant}", dataset="aircraft", percent=percent, variant=variant,
                             training_seed=0, selection_seed=17, initial_count=len(indices),
                             samples_per_class={3: 2, 5: 4, 10: 7}[percent], args=variants[variant]["args"],
                             job_name=identifier, job_path=str(path), job_sha256=sha256(path), log_path=str(log),
                             control=str(job_control), output_dir=variants[variant]["output_dir"],
                             plan_path=str(plan_path), plan_sha256=sha256(plan_path),
                             checksums=str(checksum), queue="b-batch", node=1, gpus=4,
                             main_training_gpus=1, elapse=f"{hours}:00:00"))
        print("AIRCRAFT_FRACTION_PREFLIGHT_PASS", percent, "percent", len(indices), "Human-Full; paired R0 and T verified", flush=True)
    record = dict(status="prepared_not_submitted", prepared_at=datetime.datetime.now().astimezone().isoformat(),
                  source_snapshot=str(release), jobs=jobs, submitted_jobs={})
    atomic_json(receipt, record)
    print("PREPARED_SIX_JOBS_NO_SUBMISSION", str(receipt), flush=True)


def submit(control):
    path = control / "submission_receipt.json"
    record = json.loads(path.read_text())
    if len(record["jobs"]) != 6:
        raise ValueError("Expected exactly six reviewed Aircraft jobs")
    env = os.environ.copy()
    env.pop("PYTHONNOUSERSITE", None)
    # Check all six artifacts before sending the first job to PJM.
    for job in record["jobs"]:
        if sha256(job["job_path"]) != job["job_sha256"] or sha256(job["plan_path"]) != job["plan_sha256"]:
            raise ValueError("A reviewed plan or job script changed")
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
            raise ValueError("A job with this Aircraft configuration is already active")
        attempt = dict(status="submitting", attempted_at=datetime.datetime.now().astimezone().isoformat())
        record["submitted_jobs"][job["key"]] = attempt
        atomic_json(path, record)
        result = subprocess.run(["pjsub", job["job_path"]], env=env, capture_output=True, text=True, timeout=60)
        attempt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout + result.stderr, re.I)
        if result.returncode != 0 or not match:
            attempt["status"] = "needs_reconciliation"
            atomic_json(path, record)
            raise RuntimeError("PJM did not return an unambiguous successful job ID")
        attempt.update(status="submitted", job_id=match.group(1))
        atomic_json(path, record)
        print("SUBMITTED", job["key"], attempt["job_id"], flush=True)
    record["status"] = "six_jobs_submitted"
    atomic_json(path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, choices=(48, 72, 96, 120), default=72)
    parser.add_argument("--submit", action="store_true", help="Submit the six previously prepared and reviewed jobs")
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
