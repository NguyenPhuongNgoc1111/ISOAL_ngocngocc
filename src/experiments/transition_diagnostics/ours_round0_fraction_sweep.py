"""Prepare and run paired R0=3%/5%-per-class experiments without changing active jobs."""

import argparse
import copy
import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import numpy as np

from ours_no_t_matched import DATA, PINNED_CODE, SRC, command_for, ensure_fresh_output, sha256
from ours_oracle_seed17 import normalize_reference
from round0_fraction_sweep_protocol import estimate_selected_matrix, select_percent


HERE = Path(__file__).resolve().parent
PROTOCOL_FILES = (
    "round0_fraction_sweep_protocol.py", "train_round0_fraction_sweep.py",
    "ours_round0_fraction_sweep.py", "ours_round0_fraction_sweep_run_one.sh",
    "submit_ours_round0_fraction_sweep.sh", "ours_no_t_matched.py", "ours_oracle_seed17.py",
)
VARIANTS = ("w_T", "w_o_T")


def experiment_root(result_root, dataset, percent):
    return result_root / dataset / f"Ours/diagnostics/round0_fraction_0p{percent:02d}_seed17"


def immutable_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Existing prepared artifact differs: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def npy_bytes(values):
    buffer = io.BytesIO()
    np.save(buffer, values, allow_pickle=False)
    return buffer.getvalue()


def paired_arguments(reference, root, initial_path):
    configurations = {}
    for variant in VARIANTS:
        output = root / variant
        if variant == "w_T":
            output = output / "alpha_0_0"
        output = output / "cost_1_50/seed0"
        args = copy.deepcopy(reference)
        args.update(output_dir=str(output), round0_full_path=str(initial_path),
                    no_transition_matrix=variant == "w_o_T",
                    transition_matrix_source="round0", transition_matrix_smoothing_alpha=0.0)
        configurations[variant] = {"args": args, "output_dir": str(output)}
    different = {key for key in reference
                 if configurations["w_T"]["args"][key] != configurations["w_o_T"]["args"][key]}
    if different != {"output_dir", "no_transition_matrix"}:
        raise ValueError(f"Unexpected paired differences: {different}")
    return configurations


def verify_plan(plan):
    for name, expected in plan["core_code_sha256"].items():
        if sha256(SRC / name) != expected:
            raise ValueError(f"Shared core changed since preparation: {name}")
    for name, expected in plan["protocol_code_sha256"].items():
        if sha256(HERE / name) != expected:
            raise ValueError(f"Experiment code changed since preparation: {name}")
    for name, expected in plan["input_sha256"].items():
        if sha256(Path(name)) != expected:
            raise ValueError(f"Prepared experiment input changed: {name}")
    if (plan["selection_seed"] != 17 or plan["percent"] not in (3, 5)
            or plan["fraction"] != plan["percent"] / 100 or plan["rounding"] != "ceil"):
        raise ValueError("Unexpected fraction selection protocol.")
    for key, value in plan["environment"].items():
        os.environ[key] = value


def prepare_dataset(dataset, result_root, elapse, percent):
    if percent not in (3, 5):
        raise ValueError("This sweep supports only R0=3% and R0=5%.")
    print(f"Preparing shared {percent}%-per-class initialization: {dataset}...", flush=True)
    core_hashes = {name: sha256(SRC / name) for name in PINNED_CODE}
    if core_hashes != PINNED_CODE:
        raise ValueError("Shared core differs from the previously reviewed training code.")
    baseline = result_root / dataset / "Ours/w_o_T/cost_1_50/seed0"
    manifest_path = baseline / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    reference = normalize_reference(manifest, dataset)
    label_root = (SRC / manifest["label_files"]["weak"]["path"]).parent.resolve()
    data_root = (Path.home() / "LN/dataset/inat21_extracted/mammal" if dataset == "mammal"
                 else SRC / "dataset/inat21_extracted/insect_mini").resolve()
    environment = {
        "MAMMAL_LABEL_ROOT" if dataset == "mammal" else "INSECT_MINI_LABEL_ROOT": str(label_root),
        "INAT21_MAMMAL_ROOT" if dataset == "mammal" else "INAT21_INSECT_MINI_ROOT": str(data_root),
    }
    os.environ.update(environment)
    inputs = {str(manifest_path): sha256(manifest_path)}
    for info in manifest["label_files"].values():
        path = SRC / info["path"]
        if sha256(path) != info["sha256"]:
            raise ValueError("VLM labels changed from the reference.")
        inputs[str(path)] = info["sha256"]
    for name, expected in DATA[dataset]["manifests"].items():
        path = data_root / name
        if sha256(path) != expected:
            raise ValueError("Dataset manifest changed from the reference.")
        inputs[str(path)] = expected

    sys.path.insert(0, str(SRC))
    from loader import split_val_per_class
    if dataset == "mammal":
        from mammal import load_mammal_metadata as metadata_loader
    else:
        from insect_mini import load_insect_mini_metadata as metadata_loader
    metadata = metadata_loader(use_vlm_labels=True)
    full, weak, weak_pred, full_pred = metadata[3:7]
    train_indices, val_indices = split_val_per_class(full, n_val_per_class=2, seed=42)
    if (len(train_indices), len(val_indices)) != (DATA[dataset]["pool"], DATA[dataset]["val"]):
        raise ValueError("Training/validation split changed.")
    full, weak, weak_pred, full_pred = (values[train_indices] for values in (full, weak, weak_pred, full_pred))
    selected, class_counts = select_percent(full, percent, seed=17)
    if len(class_counts) != DATA[dataset]["full_classes"]:
        raise ValueError("Unexpected full-class count.")
    root = experiment_root(result_root, dataset, percent)
    control = root / "control"
    initial_path = control / f"round0_full_{dataset}_{percent}pct_seed17.npy"
    variants = paired_arguments(reference, root, initial_path)
    for config in variants.values():
        ensure_fresh_output(Path(config["output_dir"]))
    initial_bytes = npy_bytes(selected)
    artifacts = {initial_path: initial_bytes}
    inputs[str(initial_path)] = hashlib.sha256(initial_bytes).hexdigest()
    matrices = {}
    for kind, gt, pred, classes in (
        ("weak", weak, weak_pred, DATA[dataset]["weak_classes"]),
        ("full", full, full_pred, DATA[dataset]["full_classes"]),
    ):
        matrix, available = estimate_selected_matrix(gt, pred, selected, classes)
        path = control / f"expected_T_{kind}.npy"
        data = npy_bytes(matrix)
        artifacts[path] = data
        inputs[str(path)] = hashlib.sha256(data).hexdigest()
        matrices[kind] = {"path": str(path), "available_calibration_labels": available,
                          "shape": list(matrix.shape)}
    plan_path = control / "paired_plan.json"
    plan = {
        "dataset": dataset, "percent": percent, "fraction": percent / 100, "rounding": "ceil", "selection_seed": 17,
        "protocol_name": f"round0_fraction_0p{percent:02d}_seed17",
        "pool_count": len(full), "validation_count": len(val_indices),
        "initial_count": len(selected), "initial_path": str(initial_path),
        "initial_sha256": inputs[str(initial_path)], "per_class_counts": class_counts,
        "baseline_manifest": str(manifest_path), "plan_path": str(plan_path),
        "environment": environment, "input_sha256": inputs, "matrices": matrices,
        "variants": variants, "core_code_sha256": core_hashes,
        "protocol_code_sha256": {name: sha256(HERE / name) for name in PROTOCOL_FILES},
        "queue": "b-batch", "elapse": elapse, "recorded_rounds": list(range(6)),
        "initial_human_full_cost": len(selected),
        "initial_cost_note": "Round-0 cost is reported separately; B=100 is spent in each R1-R5 acquisition.",
    }
    for variant, config in variants.items():
        prefix = "m" if dataset == "mammal" else "i"
        job_name = f"{prefix}_o_{percent:02d}{'t' if variant == 'w_T' else 'n'}17"
        job_path = control / f"{job_name}_seed0_r0_r5.sh"
        log_path = control / f"{job_name}_seed0_r0_r5.out"
        script = (f"#!/bin/bash\n#PJM -N {job_name}\n#PJM -L rscgrp=b-batch\n"
                  f"#PJM -L gpu=1\n#PJM -L elapse={elapse}\n#PJM -j\n#PJM -o {log_path}\n\n"
                  f"set -eo pipefail\ncd {shlex.quote(str(SRC))}\n"
                  f"export ROUND0_FRACTION_PLAN={shlex.quote(str(plan_path))}\n"
                  f"bash experiments/transition_diagnostics/ours_round0_fraction_sweep_run_one.sh "
                  f"{shlex.quote(dataset)} {percent} {shlex.quote(variant)}\n")
        config.update(job_name=job_name, job_path=str(job_path), log_path=str(log_path))
        artifacts[job_path] = script.encode()
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=("full_class", "pool_count", "round0_count"))
    writer.writeheader()
    writer.writerows(class_counts)
    artifacts[control / "round0_per_class.csv"] = csv_buffer.getvalue().encode()
    artifacts[plan_path] = (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()
    for path, content in artifacts.items():
        immutable_write(path, content)
    for config in variants.values():
        Path(config["job_path"]).chmod(0o755)
        subprocess.run(["bash", "-n", config["job_path"]], check=True)
    verify_plan(plan)
    print(f"PREFLIGHT PASS: {dataset}, R0={len(selected)}/{len(full)} "
          f"({100 * len(selected) / len(full):.4f}%), {len(class_counts)} full classes.", flush=True)
    print("PLAN " + str(plan_path), flush=True)
    return plan


def load_plan(result_root, dataset, percent):
    path = experiment_root(result_root, dataset, percent) / "control/paired_plan.json"
    plan = json.loads(path.read_text())
    verify_plan(plan)
    return plan


def completion_audit(plan, variant):
    import torch

    config = plan["variants"][variant]
    output = Path(config["output_dir"])
    manifest = json.loads((output / "run_manifest.json").read_text())
    if manifest["args"] != config["args"]:
        raise ValueError("Actual arguments differ from the paired experiment plan.")
    if (manifest["round0_selection"]["human_full_count"] != plan["initial_count"]
            or manifest["round0_selection"]["fraction"] != plan["fraction"]
            or manifest["round0_selection"]["percent"] != plan["percent"]):
        raise ValueError("Incorrect Round-0 sample count in the manifest.")
    with (output / "round_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["round"]) for row in rows] != list(range(6)):
        raise ValueError("The R0-R5 run is incomplete.")
    if int(rows[0]["human_full_count"]) != plan["initial_count"] or any(
            int(rows[0][key]) != 0 for key in ("weak_count", "vlm_full_count")):
        raise ValueError("Round 0 must contain precisely the shared Human-Full set.")
    matrices = {}
    for kind in ("weak", "full"):
        suffix = "" if kind == "weak" else "full_"
        path = output / f"transition_matrix_{suffix}round0_{plan['dataset']}.npy"
        if variant == "w_T":
            matrices[kind] = np.load(plan["matrices"][kind]["path"], allow_pickle=False)
            np.testing.assert_allclose(np.load(path, allow_pickle=False), matrices[kind], rtol=0, atol=1e-15)
        elif path.exists():
            raise ValueError("Transition matrix found in a no-T run.")
    initial = np.load(plan["initial_path"], allow_pickle=False)
    for round_id in range(6):
        checkpoint = torch.load(output / "checkpoints" / f"round_{round_id+1}_best.pt",
                                map_location="cpu", weights_only=False, mmap=True)
        if checkpoint["args"] != config["args"]:
            raise ValueError("Checkpoint configuration mismatch.")
        for kind in ("weak", "full"):
            value = checkpoint[f"transition_matrix_{kind}"]
            if variant == "w_T":
                np.testing.assert_allclose(value, matrices[kind], rtol=0, atol=1e-15)
            elif value is not None:
                raise ValueError("A no-T checkpoint contains a transition matrix.")
        if round_id == 0:
            expected = np.zeros(plan["pool_count"], dtype=int)
            expected[initial] = 3
            np.testing.assert_array_equal(checkpoint["annotation_type"], expected)
    report = {"complete_R0_R5": True, "shared_initial_indices_verified": True,
              "transition_setting_verified": True, "initial_count": plan["initial_count"]}
    partner = "w_o_T" if variant == "w_T" else "w_T"
    partner_output = Path(plan["variants"][partner]["output_dir"])
    partner_r0 = partner_output / "checkpoints/round_1_best.pt"
    if partner_r0.is_file():
        own = torch.load(output / "checkpoints/round_1_best.pt", map_location="cpu", weights_only=False, mmap=True)
        other = torch.load(partner_r0, map_location="cpu", weights_only=False, mmap=True)
        np.testing.assert_array_equal(own["annotation_type"], other["annotation_type"])
        report["paired_R0_model_bitwise_equal"] = (
            own["model_state_dict"].keys() == other["model_state_dict"].keys()
            and all(torch.equal(value, other["model_state_dict"][key])
                    for key, value in own["model_state_dict"].items()))
    (output / "completion_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("FRACTION-SWEEP INITIALIZATION COMPLETION AUDIT: PASS " + json.dumps(report), flush=True)


def run_variant(plan, variant):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a GPU compute job.")
    config = plan["variants"][variant]
    output = Path(config["output_dir"])
    ensure_fresh_output(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "paired_plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    command = command_for(config["args"])
    command[1] = str(HERE / "train_round0_fraction_sweep.py")
    environment = os.environ.copy()
    environment.update(ROUND0_FRACTION_PLAN=plan["plan_path"], ROUND0_FRACTION_VARIANT=variant,
                       PYTHONUNBUFFERED="1")
    print("TRAIN " + shlex.join(command), flush=True)
    subprocess.run(command, cwd=SRC, env=environment, check=True)
    completion_audit(plan, variant)


def submit(plans, result_root):
    configurations = [(plan, variant, plan["variants"][variant])
                      for plan in plans for variant in VARIANTS]
    state = subprocess.run(["pjstat"], capture_output=True, text=True, check=True, timeout=30)
    for plan, variant, config in configurations:
        ensure_fresh_output(Path(config["output_dir"]))
        if re.search(r"\b" + re.escape(config["job_name"]) + r"\b", state.stdout):
            raise RuntimeError("A matching job is already active: " + config["job_name"])
    receipt_path = result_root / "control/transition_diagnostics/round0_03_05pct_seed17_submission.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    if receipt_path.exists():
        raise FileExistsError("Inspect the existing submission receipt before retrying: " + str(receipt_path))
    receipt = {"submitted_at_jst": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(),
               "status": "submitting", "jobs": []}
    with receipt_path.open("x") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")
    for plan, variant, config in configurations:
        result = subprocess.run(["pjsub", config["job_path"]], capture_output=True, text=True)
        print(result.stdout + result.stderr, end="", flush=True)
        match = re.search(r"Job\s+(\d+)\s+submitted", result.stdout, re.I)
        if result.returncode or not match:
            raise RuntimeError("Submission not confirmed; inspect receipt and pjstat before retrying.")
        receipt["jobs"].append({"dataset": plan["dataset"], "percent": plan["percent"], "variant": variant,
                                 "job_id": match.group(1), **config,
                                 "initial_count": plan["initial_count"], "initial_sha256": plan["initial_sha256"]})
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    receipt["status"] = "submitted"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print("SUBMISSION_RECEIPT " + str(receipt_path), flush=True)
    print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "submit", "run", "audit"))
    parser.add_argument("--dataset", choices=tuple(DATA))
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--percent", type=int, choices=(3, 5))
    parser.add_argument("--result-root", type=Path, default=SRC / "result/B_100")
    parser.add_argument("--elapse", default="120:00:00")
    options = parser.parse_args()
    os.chdir(SRC)
    result_root = options.result_root.resolve()
    if not re.fullmatch(r"[0-9]{1,3}:[0-5][0-9]:[0-5][0-9]", options.elapse):
        raise ValueError("Invalid elapsed time.")
    if options.phase == "prepare":
        for dataset in ((options.dataset,) if options.dataset else tuple(DATA)):
            for percent in ((options.percent,) if options.percent is not None else (3, 5)):
                prepare_dataset(dataset, result_root, options.elapse, percent)
    elif options.phase == "submit":
        if options.dataset is not None or options.percent is not None or options.variant is not None:
            parser.error("submit uses all eight prepared configurations; omit selection filters")
        submit([load_plan(result_root, dataset, percent) for dataset in DATA for percent in (3, 5)], result_root)
    else:
        if options.dataset is None or options.variant is None or options.percent is None:
            parser.error("run/audit require --dataset, --percent and --variant")
        plan = load_plan(result_root, options.dataset, options.percent)
        if options.phase == "run":
            run_variant(plan, options.variant)
        else:
            completion_audit(plan, options.variant)


if __name__ == "__main__":
    main()
