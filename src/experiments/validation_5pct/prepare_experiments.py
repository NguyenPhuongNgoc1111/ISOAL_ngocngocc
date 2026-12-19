"""Prepare 54 isolated experiments. Submission requires the explicit --submit flag."""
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

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SOURCE), str(SOURCE / "experiments/parallel_vcr"),
               str(SOURCE / "experiments/transition_diagnostics")]
from protocol import (CONTROL_REL, DATA, ELAPSE, PERCENTS, PROTOCOL, RESUME_POLICY, SEEDS, SPLIT_REL, VARIANTS,
                      experiment_root, paired_args, vector_sha, verify_plan, verify_scope)
from prepare_aircraft_fraction import (EXTRA_CORE, PINNED_CODE, atomic_json, immutable_write,
                                       npy_bytes, sha256)
from ours_no_t_matched import command_for
from round0_fraction_sweep_protocol import estimate_selected_matrix, select_percent


def freeze(control):
    core = dict(PINNED_CODE, **EXTRA_CORE)
    for name, expected in core.items():
        if sha256(SOURCE / name) != expected:
            raise ValueError(f"Shared training source changed: {name}")
    legacy = ("round0_fraction_sweep_protocol.py", "train_round0_fraction_sweep.py",
              "ours_round0_fraction_sweep.py", "ours_round0_fraction_sweep_run_one.sh",
              "submit_ours_round0_fraction_sweep.sh", "ours_no_t_matched.py", "ours_oracle_seed17.py")
    backend = ("parallel_vcr.py", "test_parallel_vcr.py", "gpu_validation.py", "train_parallel_fraction.py",
               "prepare_aircraft_fraction.py", "prepare_cub_fraction.py", "train_cub_fraction.py")
    own = ("protocol.py", "split_protocol.py", "train_validation.py", "prepare_experiments.py",
           "test_experiments.py", "resume_support.py", "continue_job.py", "test_resume_support.py")
    paths = [Path(name) for name in core]
    paths += [Path("experiments/transition_diagnostics") / name for name in legacy]
    paths += [Path("experiments/parallel_vcr") / name for name in backend]
    paths += [Path("experiments/validation_5pct") / name for name in own]
    hashes = {str(p): sha256(SOURCE / p) for p in sorted(paths)}
    release_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    release = control / "code" / release_id / "src"
    for name in hashes:
        immutable_write(release / name, (SOURCE / name).read_bytes())
    return release, hashes, core, {name: hashes["experiments/transition_diagnostics/" + name] for name in legacy}


def source_metadata(project, dataset, reference, split):
    """Use the native loader's label mapping, before any validation filtering."""
    import numpy as np
    os.environ.update(reference.get("environment", {}))
    inputs = dict(split["data_evidence"]["metadata_sha256"],
                  **split["official_test_audit"]["metadata_sha256"])
    if dataset == "aircraft":
        import aircraft
        from prepare_aircraft_fraction import LABEL_HASHES
        root = project / aircraft.DATA_DIR / "fgvc-aircraft-2013b"
        train = aircraft.read_metadata_df(str(root), "trainval")
        full_names = sorted(train.full_label_str.unique())
        weak_names = sorted(train.weak_label_str.unique())
        if full_names != split["full_class_names"] or weak_names != split["weak_class_names"]:
            raise ValueError("Aircraft class IDs differ between native loader and split metadata")
        full_map = {v: i for i, v in enumerate(full_names)}
        weak_map = {v: i for i, v in enumerate(weak_names)}
        labels = dict(full=train.full_label_str.map(full_map).to_numpy(dtype=int),
                      weak_gt=train.weak_label_str.map(weak_map).to_numpy(dtype=int))
        for kind, mapping in (("full", full_map), ("weak", weak_map)):
            path = project / "result" / f"air_predicted_{kind}_labels.npy"
            if sha256(path) != LABEL_HASHES[path.name]:
                raise ValueError("Original Aircraft Gemini labels changed")
            inputs[str(path)] = sha256(path)
            labels[kind + "_pred"] = aircraft.map_predicted_labels(np.load(path, allow_pickle=True), mapping)
        # The native test loader also reads the manufacturer hierarchy.
        test_weak = root / "data/images_manufacturer_test.txt"
        inputs[str(test_weak)] = sha256(test_weak)
    else:
        if dataset == "mammal":
            from mammal import get_mammal_label_root, load_mammal_metadata
            values = load_mammal_metadata(use_vlm_labels=True)
            label_root = get_mammal_label_root()
        else:
            from insect_mini import get_insect_mini_label_root, load_insect_mini_metadata
            values = load_insect_mini_metadata(use_vlm_labels=True)
            label_root = get_insect_mini_label_root()
        full, weak, weak_pred, full_pred = values[3:7]
        labels = dict(full=full, weak_gt=weak, weak_pred=weak_pred, full_pred=full_pred)
        for path in label_root.glob("*.npy"):
            inputs[str(path)] = sha256(path)
    if vector_sha(labels["full"]) != split["source_full_labels_sha256"]:
        raise ValueError("Native source ordering differs from the audited validation manifests")
    # Match the original experiment's pinned input files, where available.
    for path, digest in inputs.items():
        if path in reference["input_sha256"] and reference["input_sha256"][path] != digest:
            raise ValueError(f"An original Gemini/metadata input changed: {path}")
    return labels, inputs


def prepare(project, control):
    import numpy as np
    receipt_path = control / "submission_receipt.json"
    if receipt_path.exists() and json.loads(receipt_path.read_text()).get("submitted_jobs"):
        raise ValueError("Do not prepare over submitted experiments")
    os.chdir(project)
    release, hashes, core, legacy = freeze(control)
    jobs, protected = [], {}
    for dataset, spec in DATA.items():
        split_path = project / SPLIT_REL / dataset / "split_plan.json"
        split = json.loads(split_path.read_text())
        original = (project / "result/B_100" / dataset / "Ours/diagnostics" /
                    "round0_fraction_0p03_seed17/control/paired_plan.json")
        reference = json.loads(original.read_text())
        source_labels, inputs = source_metadata(project, dataset, reference, split)
        inputs.update(split["artifact_sha256"])
        inputs.update({str(original): sha256(original), str(split_path): sha256(split_path)})
        for path, expected in inputs.items():
            if sha256(path) != expected:
                raise ValueError(f"Reviewed split/input changed: {path}")
        source_paths = {}
        for kind, values in source_labels.items():
            path = control / "inputs" / dataset / f"source_{kind}.npy"
            immutable_write(path, npy_bytes(np.asarray(values, dtype=np.int64)))
            source_paths[kind] = str(path)
            inputs[str(path)] = sha256(path)
        train = np.load(split["train_indices"], allow_pickle=False)
        labels = {key: values[train] for key, values in source_labels.items()}
        for percent in PERCENTS:
            selected, counts = select_percent(labels["full"], percent, seed=17)
            if len(selected) != spec["quotas"][percent]:
                raise ValueError("New per-class R0 count differs from the reviewed split")
            assets = control / "inputs" / dataset / f"r{percent}"
            initial = assets / f"round0_full_{dataset}_{percent}pct_seed17.npy"
            immutable_write(initial, npy_bytes(selected))
            current = dict(inputs, **{str(initial): sha256(initial)})
            matrices = {}
            for kind, gt, pred, classes in (("full", "full", "full_pred", spec["full"]),
                                           ("weak", "weak_gt", "weak_pred", spec["weak"])):
                matrix, available = estimate_selected_matrix(labels[gt], labels[pred], selected, classes)
                path = assets / f"expected_T_{kind}.npy"
                immutable_write(path, npy_bytes(matrix))
                current[str(path)] = sha256(path)
                matrices[kind] = dict(path=str(path), shape=list(matrix.shape),
                                      available_calibration_labels=available)
            protected.update(current)
            for seed in SEEDS:
                pair = paired_args(reference["variants"]["w_o_T"]["args"], project, dataset, percent, seed, initial)
                for config in pair.values():
                    output = Path(config["output_dir"])
                    if output.exists() and any(output.iterdir()):
                        raise ValueError(f"Refusing to overwrite an existing output: {output}")
                plan_path = control / "plans" / dataset / f"r{percent}/seed{seed}/paired_plan.json"
                plan = dict(dataset=dataset, percent=percent, fraction=percent / 100, rounding="ceil",
                            selection_seed=17, training_seed=seed, pool_count=spec["pool"],
                            validation_count=spec["val"], validation_protocol=PROTOCOL,
                            validation_percent=5, validation_seed=42, split_plan_path=str(split_path),
                            source_labels=source_paths, initial_count=len(selected), initial_path=str(initial),
                            initial_sha256=sha256(initial), per_class_counts=counts,
                            protocol_name=f"validation_5pct_seed42_round0_{percent}pct_seed17",
                            plan_path=str(plan_path), project_root=str(project), variants=pair, matrices=matrices,
                            input_sha256=current, core_code_sha256=core, protocol_code_sha256=legacy,
                            snapshot_root=str(release), snapshot_sha256=hashes,
                            environment=reference.get("environment", {}), source_reference=str(original),
                            annotation_source="Original Gemini predictions, unchanged source order",
                            recorded_rounds=list(range(6)), initial_human_full_cost=len(selected),
                            queue="b-batch", node=1, gpus=4, main_training_gpus=1,
                            elapse=ELAPSE, resume_policy=RESUME_POLICY)
                immutable_write(plan_path, (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode())
                verify_plan(plan)
                for variant in VARIANTS:
                    identifier = f"v5{dataset[0]}{percent}{'t' if variant == 'w_T' else 'n'}{seed}_4g"
                    folder = control / "jobs" / release.parent.name / identifier
                    folder.mkdir(parents=True, exist_ok=True)
                    checksum = folder / "inputs.sha256"
                    checks = dict(current, **{str(release / name): digest for name, digest in hashes.items()})
                    checks[str(plan_path)] = sha256(plan_path)
                    immutable_write(checksum, "".join(f"{digest}  {path}\n" for path, digest in sorted(checks.items())).encode())
                    path, log = folder / "job.sh", folder / "job.out"
                    command = command_for(pair[variant]["args"])
                    command[1] = str(release / "experiments/validation_5pct/train_validation.py")
                    script = (
                        f"#!/bin/bash\n#PJM -N {identifier}\n#PJM -L rscgrp=b-batch\n#PJM -L node=1\n"
                        f"#PJM -L elapse={ELAPSE}\n#PJM -j\n#PJM -o {log}\n\nset -eo pipefail\n"
                        f"cd {shlex.quote(str(project))}\n"
                        'export BASHRCSOURCED="${BASHRCSOURCED:-0}"\nsource "$HOME/miniconda3/etc/profile.d/conda.sh"\n'
                        'conda activate genkai\nunset PYTHONNOUSERSITE\n'
                        'if type module >/dev/null 2>&1; then module load cuda; fi\n'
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
                                     validation_protocol=PROTOCOL, validation_count=spec["val"],
                                     initial_count=len(selected), args=pair[variant]["args"],
                                     output_dir=pair[variant]["output_dir"], job_name=identifier,
                                     job_path=str(path), job_sha256=sha256(path), log_path=str(log), control=str(folder),
                                     plan_path=str(plan_path), plan_sha256=sha256(plan_path), checksums=str(checksum),
                                     queue="b-batch", node=1, gpus=4, main_training_gpus=1,
                                     elapse=ELAPSE, resume_policy=RESUME_POLICY))
            print("VALIDATION_R0_PAIR_PREFLIGHT_PASS", dataset, percent, len(selected), "seeds=0,1,2", flush=True)
    verify_scope(jobs)
    atomic_json(receipt_path, dict(status="prepared_not_submitted", jobs=jobs, submitted_jobs={},
                                  protected_sha256=protected, source_snapshot=str(release),
                                  prepared_at=datetime.datetime.now().astimezone().isoformat()))
    print("PREPARED_54_JOBS_NO_SUBMISSION", receipt_path, flush=True)


def verify_receipt(control):
    path = control / "submission_receipt.json"
    record = json.loads(path.read_text())
    verify_scope(record["jobs"])
    plans = {}
    for job in record["jobs"]:
        if (sha256(job["job_path"]) != job["job_sha256"]
                or sha256(job["plan_path"]) != job["plan_sha256"]):
            raise ValueError("Prepared job/plan changed")
        if job["plan_path"] not in plans:
            plan = json.loads(Path(job["plan_path"]).read_text())
            verify_plan(plan)
            plans[job["plan_path"]] = plan
        plan = plans[job["plan_path"]]
        if (job["args"] != plan["variants"][job["variant"]]["args"]
                or job["output_dir"] != job["args"]["output_dir"]):
            raise ValueError("Receipt differs from its paired plan")
        subprocess.run(["bash", "-n", job["job_path"]], check=True)
        subprocess.run(["sha256sum", "--check", "--quiet", job["checksums"]], check=True)
    for ds in DATA:
        for percent in PERCENTS:
            seeds = [p for p in plans.values() if p["dataset"] == ds and p["percent"] == percent]
            if len(seeds) != 3 or len({p["initial_sha256"] for p in seeds}) != 1:
                raise ValueError("Training seeds use different R0 samples")
            for variant in VARIANTS:
                normalized = [{k: v for k, v in p["variants"][variant]["args"].items()
                               if k not in ("seed", "output_dir")} for p in seeds]
                if any(a != normalized[0] for a in normalized):
                    raise ValueError("Training seeds differ in more than seed/output")
    return record


def submit(control):
    record = verify_receipt(control)
    path = control / "submission_receipt.json"
    env = os.environ.copy()
    env.pop("PYTHONNOUSERSITE", None)
    for job in record["jobs"]:
        key = job["key"]
        prior = record["submitted_jobs"].get(key)
        if prior:
            if prior.get("status") == "submitted" and prior.get("job_id"):
                print("ALREADY_SUBMITTED", key, prior["job_id"], flush=True)
                continue
            raise ValueError("Reconcile the prior scheduler response before retrying")
        queue = subprocess.run(["pjstat"], env=env, capture_output=True, text=True, check=True).stdout
        if any(len(line.split()) > 1 and line.split()[1] == job["job_name"] for line in queue.splitlines()):
            raise ValueError("Configuration already queued/running")
        output = Path(job["output_dir"])
        if output.exists() and any(output.iterdir()):
            raise ValueError("An unrecorded experiment already wrote this output")
        attempt = dict(status="submitting", attempted_at=datetime.datetime.now().astimezone().isoformat())
        record["submitted_jobs"][key] = attempt
        atomic_json(path, record)
        result = subprocess.run(["pjsub", job["job_path"]], env=env, capture_output=True, text=True, timeout=60)
        attempt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout + result.stderr, re.I)
        if result.returncode or not match:
            attempt["status"] = "needs_reconciliation"
            atomic_json(path, record)
            raise RuntimeError(f"PJM submission needs reconciliation: {result.stdout} {result.stderr}")
        attempt.update(status="submitted", job_id=match.group(1))
        atomic_json(path, record)
        print("SUBMITTED", key, attempt["job_id"], flush=True)
    record["status"] = "54_validation_5pct_jobs_submitted"
    atomic_json(path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--submit", action="store_true")
    action.add_argument("--verify-only", action="store_true")
    options = parser.parse_args()
    control = SOURCE / CONTROL_REL
    control.mkdir(parents=True, exist_ok=True)
    with (control / "prepare_submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if options.submit:
            submit(control)
        elif options.verify_only:
            record = verify_receipt(control)
            print("ALL_54_VALIDATION_JOBS_VERIFIED", "submitted=" + str(len(record["submitted_jobs"])))
        else:
            prepare(SOURCE, control)


if __name__ == "__main__":
    main()
