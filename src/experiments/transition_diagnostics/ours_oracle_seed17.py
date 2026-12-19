"""Pair Ours Oracle-T with the existing B=100/seed-17 no-T baselines.

Preflight reads metadata only. A fresh Oracle run reuses the exact saved
Round-0 indices, copies the old training settings, and records R0--R5.
"""

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from ours_no_t_matched import (
    BOOLEAN_ARGS, DATA, DERIVED_ARGS, PINNED_CODE, SRC, VALUE_ARGS,
    command_for, ensure_fresh_output, sha256,
)


INITIAL_HASHES = {
    "mammal": "33586a0a8766b27f511fda48945116b9ad5f75d9b3ef2ca7aeddb28b0c465283",
    "insect_mini": "bab1f867b59eaa5e4136086d4383f9f8d2016e0065ad523f9dc2f010021fa668",
}
ALLOWED_DIFFERENCES = {
    "no_transition_matrix", "transition_matrix_source", "transition_matrix_smoothing_alpha",
    "output_dir", "round0_full_path",
}


def normalize_reference(manifest, dataset):
    args = copy.deepcopy(manifest["args"])
    # The older manifests predate these two CLI options. The saved index file
    # and round0_selection metadata provide the actual initialization seed.
    args.setdefault("round0_selection_seed", manifest["round0_selection"]["selection_seed"])
    args.setdefault("transition_matrix_source", "round0")
    expected = {
        "dataset": dataset, "budget": 100, "cost_weak": .02, "cost_human_weak": .1,
        "seed": 0, "round0_selection_seed": 17, "num_rounds": 6, "num_epochs": 50,
        "model_backbone": "vit_b_16", "optimizer": "adam", "lr": 3e-5,
        "batch_size": 32, "num_workers": 4, "uncertainty": "margin",
        "transition_matrix_source": "round0", "ai_full_to_weak_mode": "none",
        "no_ai_full": False, "no_vlm_labels": False, "no_transition_matrix": True,
        "resume": False, "image_size": 224,
        "num_classes": DATA[dataset]["full_classes"],
        "num_super_classes": DATA[dataset]["weak_classes"],
    }
    if set(args) != VALUE_ARGS | BOOLEAN_ARGS | DERIVED_ARGS:
        raise ValueError("Unexpected baseline argument schema.")
    bad = {key: (args.get(key), value) for key, value in expected.items() if args.get(key) != value}
    if bad:
        raise ValueError(f"Without-T baseline is not the requested seed-17 protocol: {bad}")
    return args


def oracle_args(reference, output):
    candidate = copy.deepcopy(reference)
    candidate.update(
        output_dir=str(output),
        round0_full_path=str(output / f"round0_full_{reference['dataset']}.npy"),
        no_transition_matrix=False, transition_matrix_source="oracle_train",
        transition_matrix_smoothing_alpha=0.0,
    )
    differences = {key for key in reference if reference[key] != candidate[key]}
    if not differences <= ALLOWED_DIFFERENCES:
        raise ValueError(f"Unexpected paired-setting changes: {differences}")
    return candidate


def preflight(dataset, result_root):
    print(f"Checking seed-17 Oracle pair: {dataset}...", flush=True)
    code = {name: sha256(SRC / name) for name in PINNED_CODE}
    if code != PINNED_CODE:
        raise ValueError("Training code changed from the reviewed snapshot.")
    baseline = result_root / dataset / "Ours/w_o_T/cost_1_50/seed0"
    output = result_root / dataset / "Ours/diagnostics/oracle_T_round0_seed17/cost_1_50/seed0"
    ensure_fresh_output(output)
    manifest = json.loads((baseline / "run_manifest.json").read_text())
    args = normalize_reference(manifest, dataset)
    with (baseline / "round_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["round"]) for row in rows][:5] != list(range(5)):
        raise ValueError("Without-T baseline lacks results through R4.")
    if not all((baseline / "checkpoints" / f"round_{r+1}_best.pt").is_file() for r in range(5)):
        raise FileNotFoundError("Without-T reference checkpoints are missing.")
    # The result layout was reorganized; paths recorded in old manifests can
    # be obsolete. Read the saved indices from the verified current run folder.
    initial_path = baseline / f"round0_full_{dataset}.npy"
    initial_sha = sha256(initial_path)
    if initial_sha != INITIAL_HASHES[dataset] or initial_sha != manifest["round0_selection"]["sha256"]:
        raise ValueError("Saved initialization is not the original seed-17 set.")
    for info in manifest["label_files"].values():
        if sha256(SRC / info["path"]) != info["sha256"]:
            raise ValueError("VLM labels changed since the baseline run.")
    label_root = (SRC / manifest["label_files"]["weak"]["path"]).parent.resolve()
    data_root = (Path.home() / "LN/dataset/inat21_extracted/mammal" if dataset == "mammal" else SRC / "dataset/inat21_extracted/insect_mini").resolve()
    os.environ["MAMMAL_LABEL_ROOT" if dataset == "mammal" else "INSECT_MINI_LABEL_ROOT"] = str(label_root)
    os.environ["INAT21_MAMMAL_ROOT" if dataset == "mammal" else "INAT21_INSECT_MINI_ROOT"] = str(data_root)
    for name, expected in DATA[dataset]["manifests"].items():
        if sha256(data_root / name) != expected:
            raise ValueError("Dataset manifest/split input changed.")

    import numpy as np
    sys.path.insert(0, str(SRC))
    from loader import split_val_per_class
    if dataset == "mammal":
        from mammal import load_mammal_metadata as load_metadata
    else:
        from insect_mini import load_insect_mini_metadata as load_metadata
    metadata = load_metadata(use_vlm_labels=True)
    full, weak, weak_pred, full_pred = metadata[3:7]
    train_idx, val_idx = split_val_per_class(full, n_val_per_class=2, seed=42)
    if (len(train_idx), len(val_idx)) != (DATA[dataset]["pool"], DATA[dataset]["val"]):
        raise ValueError("Unexpected training/validation split.")
    full, weak, weak_pred, full_pred = (values[train_idx] for values in (full, weak, weak_pred, full_pred))
    rng = np.random.default_rng(17)
    expected = np.concatenate([rng.choice(np.flatnonzero(full == c), 3, replace=False) for c in np.unique(full)])
    if not np.array_equal(np.load(initial_path, allow_pickle=False), expected):
        raise ValueError("Seed-17 indices differ in the current dataset ordering.")
    matrix_hashes = {}
    for kind, gt, pred, classes in (
        ("weak", weak, weak_pred, DATA[dataset]["weak_classes"]),
        ("full", full, full_pred, DATA[dataset]["full_classes"]),
    ):
        valid = (gt >= 0) & (pred >= 0)
        counts = np.bincount(gt[valid] * classes + pred[valid], minlength=classes**2).reshape(classes, classes)
        denominator = counts.sum(axis=1, keepdims=True)
        matrix = np.divide(counts, denominator, out=np.zeros_like(counts, dtype=float), where=denominator != 0)
        matrix_hashes[kind] = hashlib.sha256(matrix.tobytes()).hexdigest()
    candidate = oracle_args(args, output)
    return {
        "dataset": dataset, "baseline_output": str(baseline), "output_dir": str(output),
        "baseline_args_normalized": args, "candidate_args": candidate,
        "initial_source_path": str(initial_path), "round0_sha256": initial_sha,
        "code_sha256": code, "expected_oracle_matrix_data_sha256": matrix_hashes,
        "baseline_manifest_sha256": sha256(baseline / "run_manifest.json"),
        "baseline_metrics_sha256": sha256(baseline / "round_metrics.csv"),
        "data_root": str(data_root), "label_root": str(label_root),
        "comparison_rounds": list(range(candidate["num_rounds"])), "all_preflight_checks_passed": True,
        "baseline_available_rounds": [int(row["round"]) for row in rows],
        "horizon_note": "Record R0-R5, preserving the baseline's six-recorded-round horizon. Compare only rounds available in both runs.",
        "smoothing_note": "Old alpha is inactive with no T; Oracle-T uses the unsmoothed full-training-pool estimate, alpha=0.0.",
    }


def completion_audit(dataset, result_root):
    import numpy as np
    import torch
    output = result_root / dataset / "Ours/diagnostics/oracle_T_round0_seed17/cost_1_50/seed0"
    plan = json.loads((output / "matched_no_t_reference.json").read_text())
    baseline = Path(plan["baseline_output"])
    if json.loads((output / "run_manifest.json").read_text())["args"] != plan["candidate_args"]:
        raise ValueError("Actual Oracle arguments do not match the approved pair.")
    if sha256(output / f"round0_full_{dataset}.npy") != plan["round0_sha256"]:
        raise ValueError("Oracle initialization differs from the old without-T run.")
    for kind, name in (("weak", f"transition_matrix_round0_{dataset}.npy"), ("full", f"transition_matrix_full_round0_{dataset}.npy")):
        matrix = np.load(output / name, allow_pickle=False)
        if hashlib.sha256(matrix.tobytes()).hexdigest() != plan["expected_oracle_matrix_data_sha256"][kind]:
            raise ValueError("T is not the verified estimate over the whole AL training pool.")
    with (output / "round_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    requested_rounds = list(range(plan["candidate_args"]["num_rounds"]))
    if [int(row["round"]) for row in rows] != requested_rounds:
        raise ValueError("Oracle run is incomplete through R5.")
    def load(path):
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    for round_id in requested_rounds:
        checkpoint = load(output / "checkpoints" / f"round_{round_id+1}_best.pt")
        if checkpoint["args"] != plan["candidate_args"] or any(checkpoint[key] is None for key in ("transition_matrix_weak", "transition_matrix_full")):
            raise ValueError("Oracle correction/checkpoint settings mismatch.")
    original = load(baseline / "checkpoints/round_1_best.pt")
    initial = load(output / "checkpoints/round_1_best.pt")
    if not np.array_equal(initial["annotation_type"], original["annotation_type"]):
        raise ValueError("Initial annotation allocation differs from the old baseline.")
    equal = initial["model_state_dict"].keys() == original["model_state_dict"].keys() and all(
        torch.equal(initial["model_state_dict"][key], value) for key, value in original["model_state_dict"].items()
    )
    report = {"settings_and_initial_indices_match": True, "round0_model_bitwise_equal": equal,
              "whole_train_pool_T_verified": True, "comparison_rounds": requested_rounds,
              "baseline_no_T": str(baseline)}
    (output / "matched_pair_completion_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    if not equal:
        raise ValueError("R0 model differs from the old baseline; review environment/hardware before final comparison.")
    print("OURS ORACLE-T / OLD NO-T SEED-17 COMPLETION AUDIT: PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(DATA))
    parser.add_argument("phase", choices=("preflight", "run", "audit"))
    parser.add_argument("--result-root", type=Path, default=SRC / "result/B_100")
    options = parser.parse_args()
    os.chdir(SRC)
    if options.phase == "audit":
        completion_audit(options.dataset, options.result_root)
        return
    plan = preflight(options.dataset, options.result_root)
    command = command_for(plan["candidate_args"])
    print(f"OURS ORACLE-T / OLD NO-T SEED-17 PREFLIGHT: PASS ({options.dataset})")
    print("Without-T reference:", plan["baseline_output"])
    print("Oracle output:", plan["output_dir"])
    print("Round-0 sha256:", plan["round0_sha256"])
    print("Command:", shlex.join(command))
    if options.phase == "preflight":
        print("Read-only preflight: no training or job submission.")
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Run phase requires a GPU compute job.")
    output = Path(plan["output_dir"])
    ensure_fresh_output(output)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(plan["initial_source_path"], plan["candidate_args"]["round0_full_path"])
    (output / "matched_no_t_reference.json").write_text(json.dumps(plan, indent=2) + "\n")
    subprocess.run(command, check=True, cwd=SRC)
    completion_audit(options.dataset, options.result_root)


if __name__ == "__main__":
    main()
