"""Run Ours without T against an existing, matched Oracle-T reference.

Preflight is read-only. The run phase writes only a new no-T output directory;
all optimization/acquisition arguments are copied from the Oracle manifest.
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


SRC = Path(__file__).resolve().parents[2]
PINNED_CODE = {
    "run.py": "ce4763fd77dba7a078eb2d2f7989dd5e7800de8f915ed0ad82891302843176d1",
    "arguments.py": "5bfe6f8acde853182e892b133995b90271aa46d12e8cf75add1fd0e6e02b109c",
    "ISO.py": "29bd33bb813cebedc92aed5d6b6c880bad57e139b769d4dd416d12617cbc0347",
    "train_nn.py": "5d48db7e2fa88f553b2f9f4cc23993b977a6db8bebe89b6ea63d72be19f476e8",
    "loader.py": "19398222f624cc09a4ae73922ad0c9574bbeea8e37b64418068db39a1199a805",
    "model.py": "cf2e24375b0dfd2b78e6181f879af9253097759780f7dd0a169a61716a4709aa",
    "utils.py": "b8a64b91260cd865fb73c62b216deb23561a83608ed78fd3b8d3aedc1d9e4064",
    "mammal.py": "539b572df6118609dae3f922cde5e106de42eddeb64bb9e6b1afb876a164c0c3",
    "insect_mini.py": "4f089cf2e43d199f40156282102d5442ed6ff83859bb9eadabe4292cd1efb4de",
}
DATA = {
    "mammal": {
        "pool": 68425, "val": 492, "full_classes": 246, "weak_classes": 64,
        "round0_sha256": "afce4a6f91fab8b39035e93cb4a8b8f230b70cdd6a90c36e151e5c7550cf0007",
        "manifests": {
            "train_manifest.csv": "ca6dfb00a7696fc5c19ee3a88f09f84eb826f51c1c7590fe1c2c949495dbc6c2",
            "val_manifest.csv": "d2e46431aa26e8f13ff68e95c007db8d3aa883dad2e611c98b12ff66fd58d83f",
        },
    },
    "insect_mini": {
        "pool": 125920, "val": 380, "full_classes": 190, "weak_classes": 17,
        "round0_sha256": "54d79f061300bcb83861baf7a6f4243916908e46a9f2b4ea0a2b1de53e0a3c28",
        "manifests": {
            "train_manifest.csv": "14e8b11fd7e5763ec9a7cd7b656a009cdb9fbf4b4d620b3a996fd5338723a377",
            "test_manifest.csv": "b24a6df14c41a5d720bd657fa1659bb57f78f859d001a4e84ada564a2a153c15",
        },
    },
}
BOOLEAN_ARGS = {"no_transition_matrix", "no_vlm_labels", "no_ai_full", "resume"}
DERIVED_ARGS = {"num_classes", "num_super_classes", "image_size"}
VALUE_ARGS = {
    "seed", "device", "batch_size", "num_workers", "model_backbone", "optimizer",
    "lr", "num_epochs", "output_dir", "dataset", "uncertainty", "num_rounds",
    "budget", "cost_weak", "cost_human_weak", "transition_matrix_smoothing_alpha",
    "transition_matrix_source", "round0_selection_seed", "ai_full_to_weak_mode",
    "round0_full_path",
}
ALLOWED_DIFFERENCES = {"no_transition_matrix", "transition_matrix_source", "output_dir", "round0_full_path"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_reference_args(args, dataset):
    expected = {
        "dataset": dataset, "budget": 100, "cost_weak": .02, "cost_human_weak": .1,
        "seed": 0, "round0_selection_seed": 42, "num_rounds": 5, "num_epochs": 50,
        "model_backbone": "vit_b_16", "optimizer": "adam", "lr": 3e-5,
        "batch_size": 32, "num_workers": 4, "uncertainty": "margin",
        "transition_matrix_source": "oracle_train", "transition_matrix_smoothing_alpha": 0.0,
        "ai_full_to_weak_mode": "none", "no_ai_full": False, "no_vlm_labels": False,
        "no_transition_matrix": False, "resume": False,
        "num_classes": DATA[dataset]["full_classes"],
        "num_super_classes": DATA[dataset]["weak_classes"], "image_size": 224,
    }
    if set(args) != VALUE_ARGS | BOOLEAN_ARGS | DERIVED_ARGS:
        raise ValueError("Reference argument schema changed; review before running.")
    mismatches = {key: (args.get(key), value) for key, value in expected.items() if args.get(key) != value}
    if mismatches:
        raise ValueError(f"Unexpected Oracle reference settings: {mismatches}")


def matched_args(reference, output):
    candidate = copy.deepcopy(reference)
    candidate["output_dir"] = str(output)
    candidate["round0_full_path"] = str(output / f"round0_full_{reference['dataset']}.npy")
    candidate["no_transition_matrix"] = True
    # The shared parser requires source=round0 when correction is disabled.
    # This selector has no effect: neither matrix is estimated or used.
    candidate["transition_matrix_source"] = "round0"
    differences = {key for key in reference if reference[key] != candidate[key]}
    if differences != ALLOWED_DIFFERENCES:
        raise ValueError(f"Unexpected argument differences: {differences}")
    return candidate


def command_for(args):
    command = [sys.executable, str(SRC / "run.py")]
    for key in sorted(VALUE_ARGS):
        command.extend((f"--{key}", str(args[key])))
    command.extend(f"--{key}" for key in sorted(BOOLEAN_ARGS) if args[key])
    return command


def ensure_fresh_output(output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing no-T output: {output}")


def preflight(dataset, result_root):
    print(f"Matched preflight: checking {dataset} reference/code/data hashes...", flush=True)
    code = {name: sha256(SRC / name) for name in PINNED_CODE}
    if code != PINNED_CODE:
        raise ValueError("Training code differs from the reviewed paired experiment snapshot.")
    reference = result_root / dataset / "Ours/diagnostics/oracle_T_round0_seed42/cost_1_50/seed0"
    output = result_root / dataset / "Ours/diagnostics/no_T_round0_seed42/cost_1_50/seed0"
    manifest = json.loads((reference / "run_manifest.json").read_text())
    args = manifest["args"]
    validate_reference_args(args, dataset)
    ensure_fresh_output(output)
    with (reference / "round_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["round"]) for row in rows] != list(range(5)):
        raise ValueError("Oracle reference must have completed R0--R4.")
    if not all((reference / "checkpoints" / f"round_{r+1}_best.pt").is_file() for r in range(5)):
        raise FileNotFoundError("Oracle reference checkpoints are incomplete.")
    initial_path = Path(args["round0_full_path"])
    initial_sha = sha256(initial_path)
    if initial_sha != DATA[dataset]["round0_sha256"] or initial_sha != manifest["round0_selection"]["sha256"]:
        raise ValueError("Oracle initial set differs from the reviewed Round-0 seed 42 file.")
    if args["num_classes"] * 3 != int(rows[0]["human_full_count"]):
        raise ValueError("Unexpected Oracle Round-0 sample count.")

    # Check the historical common-code hashes recorded by the same diagnostic batch.
    vf_manifest = result_root / dataset / "VLM_full_VLM_weak/diagnostics/oracle_T_round0_seed42/cost_1_50/seed0/run_manifest.json"
    historical = json.loads(vf_manifest.read_text())["code_sha256"]
    for name in ("ISO.py", "train_nn.py", "loader.py", "model.py"):
        if historical[name] != code[name]:
            raise ValueError(f"Common code differs from the original Oracle diagnostic batch: {name}")

    label_root = (SRC / manifest["label_files"]["weak"]["path"]).parent.resolve()
    os.environ["MAMMAL_LABEL_ROOT" if dataset == "mammal" else "INSECT_MINI_LABEL_ROOT"] = str(label_root)
    for info in manifest["label_files"].values():
        if sha256(SRC / info["path"]) != info["sha256"]:
            raise ValueError(f"VLM label file changed: {info['path']}")
    data_root = (Path.home() / "LN/dataset/inat21_extracted/mammal" if dataset == "mammal" else SRC / "dataset/inat21_extracted/insect_mini").resolve()
    os.environ["INAT21_MAMMAL_ROOT" if dataset == "mammal" else "INAT21_INSECT_MINI_ROOT"] = str(data_root)
    if not (data_root / "PREPARED.ok").is_file():
        raise FileNotFoundError("Prepared dataset marker is missing.")
    for name, expected_hash in DATA[dataset]["manifests"].items():
        if sha256(data_root / name) != expected_hash:
            raise ValueError(f"Dataset manifest changed: {name}")

    print("Reference settings, Round-0 file and input hashes verified; loading label metadata...", flush=True)
    import numpy as np
    sys.path.insert(0, str(SRC))
    from loader import split_val_per_class
    if dataset == "mammal":
        from mammal import load_mammal_metadata as metadata_loader
    else:
        from insect_mini import load_insect_mini_metadata as metadata_loader
    metadata = metadata_loader(use_vlm_labels=True)
    print("Metadata loaded; checking split, initial indices and Oracle matrices...", flush=True)
    full, weak, weak_pred, full_pred = metadata[3:7]
    train_idx, val_idx = split_val_per_class(full, n_val_per_class=2, seed=42)
    if (len(train_idx), len(val_idx)) != (DATA[dataset]["pool"], DATA[dataset]["val"]):
        raise ValueError("Unexpected train/validation split.")
    full, weak, weak_pred, full_pred = (values[train_idx] for values in (full, weak, weak_pred, full_pred))
    initial = np.load(initial_path, allow_pickle=False)
    rng = np.random.default_rng(42)
    expected = np.concatenate([rng.choice(np.flatnonzero(full == c), 3, replace=False) for c in np.unique(full)])
    if not np.array_equal(initial, expected):
        raise ValueError("Round-0 indices do not match seed 42 in the current pool ordering.")
    matrices = {}
    for kind, gt, pred, classes, name in (
        ("weak", weak, weak_pred, DATA[dataset]["weak_classes"], f"transition_matrix_round0_{dataset}.npy"),
        ("full", full, full_pred, DATA[dataset]["full_classes"], f"transition_matrix_full_round0_{dataset}.npy"),
    ):
        valid = (gt >= 0) & (pred >= 0)
        count = np.bincount(gt[valid] * classes + pred[valid], minlength=classes**2).reshape(classes, classes)
        denominator = count.sum(axis=1, keepdims=True)
        normalized = np.divide(count, denominator, out=np.zeros_like(count, dtype=float), where=denominator != 0)
        matrix = np.load(reference / name, allow_pickle=False)
        np.testing.assert_allclose(matrix, normalized, rtol=1e-12, atol=1e-12)
        matrices[kind] = sha256(reference / name)
    candidate = matched_args(args, output)
    return {
        "dataset": dataset, "reference_output": str(reference), "output_dir": str(output),
        "reference_args": args, "candidate_args": candidate, "round0_sha256": initial_sha,
        "code_sha256": code, "reference_matrix_sha256": matrices,
        "reference_manifest_sha256": sha256(reference / "run_manifest.json"),
        "reference_metrics_sha256": sha256(reference / "round_metrics.csv"),
        "data_root": str(data_root), "label_root": str(label_root),
        "allowed_argument_differences": sorted(ALLOWED_DIFFERENCES),
        "inactive_T_source_note": "source=round0 is required by the no-T parser; T is disabled in both query/VCR and main training.",
        "all_preflight_checks_passed": True,
    }


def completion_audit(dataset, result_root):
    import numpy as np
    import torch
    output = result_root / dataset / "Ours/diagnostics/no_T_round0_seed42/cost_1_50/seed0"
    plan = json.loads((output / "matched_oracle_reference.json").read_text())
    reference = Path(plan["reference_output"])
    actual = json.loads((output / "run_manifest.json").read_text())
    if actual["args"] != plan["candidate_args"]:
        raise ValueError("Actual no-T training arguments do not match the reviewed Oracle pair.")
    if sha256(output / f"round0_full_{dataset}.npy") != plan["round0_sha256"]:
        raise ValueError("No-T initial set changed.")
    if list(output.glob("transition_matrix*.npy")):
        raise ValueError("No-T output unexpectedly contains transition matrices.")
    with (output / "round_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (reference / "round_metrics.csv").open(newline="") as stream:
        oracle_rows = list(csv.DictReader(stream))
    if [int(row["round"]) for row in rows] != list(range(5)):
        raise ValueError("No-T experiment has not completed R0--R4.")
    def load(path):
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    for round_id in range(5):
        checkpoint = load(output / "checkpoints" / f"round_{round_id+1}_best.pt")
        if checkpoint["args"] != plan["candidate_args"]:
            raise ValueError("Checkpoint arguments mismatch.")
        if any(checkpoint[key] is not None for key in ("transition_matrix_weak", "transition_matrix_full", "transition_matrix_ai_full_weak")):
            raise ValueError("No-T checkpoint contains an active transition matrix.")
    original = load(reference / "checkpoints/round_1_best.pt")
    initial = load(output / "checkpoints/round_1_best.pt")
    if not np.array_equal(initial["annotation_type"], original["annotation_type"]):
        raise ValueError("Initial annotation state differs between the paired runs.")
    model_equal = original["model_state_dict"].keys() == initial["model_state_dict"].keys() and all(
        torch.equal(initial["model_state_dict"][key], value)
        for key, value in original["model_state_dict"].items()
    )
    report = {
        "settings_and_round0_indices_match": True, "T_disabled_in_all_checkpoints": True,
        "round0_model_bitwise_equal": model_equal,
        "round0_test_accuracy_no_T": float(rows[0]["test_accuracy"]),
        "round0_test_accuracy_oracle_T": float(oracle_rows[0]["test_accuracy"]),
        "rounds": list(range(5)), "oracle_reference": str(reference),
    }
    (output / "matched_pair_completion_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    if not model_equal:
        raise ValueError("R0 model weights differ; inspect environment/hardware before claiming an identical initialization.")
    print("OURS NO-T / ORACLE-T MATCHED COMPLETION AUDIT: PASS")
    print(json.dumps(report, indent=2))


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
    print(f"OURS NO-T / ORACLE-T MATCHED PREFLIGHT: PASS ({options.dataset})")
    print("Oracle reference:", plan["reference_output"])
    print("New no-T output:", plan["output_dir"])
    print("Round-0 sha256:", plan["round0_sha256"])
    print("Command:", shlex.join(command))
    if options.phase == "preflight":
        print("Read-only preflight; no output directory, training, or job submission.")
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Run phase requires a GPU compute job.")
    output = Path(plan["output_dir"])
    ensure_fresh_output(output)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(plan["reference_args"]["round0_full_path"], plan["candidate_args"]["round0_full_path"])
    (output / "matched_oracle_reference.json").write_text(json.dumps(plan, indent=2) + "\n")
    subprocess.run(command, check=True, cwd=SRC)
    completion_audit(options.dataset, options.result_root)


if __name__ == "__main__":
    main()
