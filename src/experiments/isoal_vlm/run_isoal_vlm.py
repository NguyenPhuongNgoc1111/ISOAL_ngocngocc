"""Train ISOAL with VLM-only acquisition after a fixed Human-Full Round 0."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


EXPERIMENT_DIR = Path(__file__).resolve().parent
SRC_DIR = EXPERIMENT_DIR.parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from loader import (  # noqa: E402
    ANNOTATION_AI_FULL,
    ANNOTATION_AI_WEAK,
    ANNOTATION_HUMAN_FULL,
    download_dataset,
    set_test_loader,
)
from model import set_model  # noqa: E402
from train_nn import test, train  # noqa: E402
from utils import Logger, set_device, set_reproductibility  # noqa: E402
from query_isoal_vlm import query_isoal_vlm  # noqa: E402


ROUND0_SAMPLES_PER_CLASS = 3
METHOD_NAME = "ISOAL_VLM"

DATASET_CONFIG = {
    "cub200": {
        "num_classes": 200,
        "num_super_classes": 70,
        "artifact_suffix": "cub",
        "vlm_weak_path": SRC_DIR / "result/cub_predicted_weak_labels.npy",
        "vlm_full_path": SRC_DIR / "result/cub_predicted_full_labels.npy",
    },
    "aircraft": {
        "num_classes": 100,
        "num_super_classes": 30,
        "artifact_suffix": "air",
        "vlm_weak_path": SRC_DIR / "result/air_predicted_weak_labels.npy",
        "vlm_full_path": SRC_DIR / "result/air_predicted_full_labels.npy",
    },
    "mammal": {
        "num_classes": 246,
        "num_super_classes": 64,
        "artifact_suffix": "mammal",
        "vlm_weak_path": (
            SRC_DIR / "result/mammal/predict_weak_labels_family.npy"
        ),
        "vlm_full_path": (
            SRC_DIR / "result/mammal/predict_full_label_species.npy"
        ),
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        "ISOAL with VLM-Weak/VLM-Full acquisition only"
    )
    parser.add_argument("--variant", required=True, choices=[
        "no_t", "alpha0p0", "alpha0p1"
    ])
    parser.add_argument(
        "--dataset", required=True, choices=sorted(DATASET_CONFIG)
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--round0_full_path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--num_workers", default=4, type=int)
    parser.add_argument("--model_backbone", default="vit_b_16", choices=[
        "resnet18", "resnet34", "resnet50", "efficientnetv2",
        "vit_b_16", "convnext_b",
    ])
    parser.add_argument("--optimizer", default="adam", choices=["sgd", "adam"])
    parser.add_argument("--lr", default=3e-5, type=float)
    parser.add_argument("--num_epochs", default=50, type=int)
    parser.add_argument("--num_rounds", default=6, type=int)
    parser.add_argument("--budget", default=100, type=int)
    parser.add_argument("--cost_vlm", default=0.02, type=float)
    parser.add_argument(
        "--transition_matrix_source",
        default="round0",
        choices=["round0", "oracle_train"],
        help=(
            "round0 estimates T from the fixed Human-Full initialization; "
            "oracle_train is a diagnostic upper bound using all train labels."
        ),
    )
    parser.add_argument("--round0_selection_seed", default=17, type=int)
    parser.add_argument(
        "--uncertainty", default="margin", choices=["ent", "max_conf", "margin"]
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--validate_only", action="store_true",
        help="Validate CLI configuration and exit before creating outputs or using CUDA.",
    )
    args = parser.parse_args()

    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if not 1 <= args.num_rounds <= 6:
        parser.error("--num_rounds must be between 1 and 6")
    if args.round0_selection_seed < 0:
        parser.error("--round0_selection_seed must be non-negative")
    if args.budget not in {100, 500, 1000}:
        parser.error("this protocol supports --budget 100, 500, or 1000")
    if not np.isclose(args.cost_vlm, 0.02, rtol=0.0, atol=1e-12):
        parser.error("this protocol requires --cost_vlm 0.02 (1/50)")

    args.use_transition_matrix = args.variant != "no_t"
    args.transition_alpha = {
        "no_t": None,
        "alpha0p0": 0.0,
        "alpha0p1": 0.1,
    }[args.variant]
    if not args.use_transition_matrix and args.transition_matrix_source != "round0":
        parser.error(
            "--transition_matrix_source is only meaningful for a T variant"
        )
    dataset_config = DATASET_CONFIG[args.dataset]
    args.num_classes = dataset_config["num_classes"]
    args.num_super_classes = dataset_config["num_super_classes"]
    args.image_size = 224

    if args.validate_only:
        print(
            f"CLI validation PASS: {args.dataset}/{args.variant}, "
            f"B={args.budget}, seed={args.seed}, rounds={args.num_rounds}"
        )
        parser.exit()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    args.output_dir = str(Path(args.output_dir).resolve())
    args.round0_full_path = str(Path(args.round0_full_path).resolve())
    args.device = set_device(args)
    return args


def artifact_suffix(dataset):
    return DATASET_CONFIG[dataset]["artifact_suffix"]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_round0(indices, labels_full):
    indices = np.asarray(indices)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Round-0 indices must be a one-dimensional integer array.")
    if len(indices) != len(np.unique(indices)):
        raise ValueError("Round-0 indices contain duplicates.")
    if np.any(indices < 0) or np.any(indices >= len(labels_full)):
        raise ValueError("Round-0 indices are outside the training pool.")

    selected_labels = labels_full[indices]
    for class_id in np.unique(labels_full):
        expected = min(
            ROUND0_SAMPLES_PER_CLASS,
            int(np.sum(labels_full == class_id)),
        )
        actual = int(np.sum(selected_labels == class_id))
        if actual != expected:
            raise ValueError(
                f"Round-0 class {class_id}: selected {actual}, expected {expected}."
            )
    return indices.astype(int, copy=False)


def assert_annotation_protocol(annotation_type, round0_indices, y_train, round_idx):
    valid_types = np.isin(
        annotation_type,
        [0, ANNOTATION_AI_WEAK, ANNOTATION_AI_FULL, ANNOTATION_HUMAN_FULL],
    )
    if not np.all(valid_types):
        raise AssertionError("annotation_type contains an unsupported value.")

    human_indices = np.where(annotation_type == ANNOTATION_HUMAN_FULL)[0]
    if not np.array_equal(np.sort(human_indices), np.sort(round0_indices)):
        raise AssertionError(
            "Human-Full changed after Round 0; ISOAL_VLM forbids Human-Full acquisition."
        )
    if round_idx == 0 and (
        np.any(annotation_type == ANNOTATION_AI_WEAK)
        or np.any(annotation_type == ANNOTATION_AI_FULL)
    ):
        raise AssertionError("Round 0 must contain no VLM supervision.")

    weak_indices = np.where(annotation_type == ANNOTATION_AI_WEAK)[0]
    full_indices = np.where(annotation_type == ANNOTATION_AI_FULL)[0]
    if np.any(y_train["weak_pred"][weak_indices] == -1):
        raise AssertionError("A selected VLM-Weak annotation has label -1.")
    if np.any(y_train["full_pred"][full_indices] == -1):
        raise AssertionError("A selected VLM-Full annotation has label -1.")


def transition_paths(args):
    suffix = artifact_suffix(args.dataset)
    return (
        os.path.join(args.output_dir, f"transition_matrix_round0_{suffix}.npy"),
        os.path.join(
            args.output_dir, f"transition_matrix_full_round0_{suffix}.npy"
        ),
    )


def load_and_validate_transition(path, size, name, alpha):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise FileNotFoundError(f"Required {name} is missing: {path}")
    matrix = np.load(path, allow_pickle=False)
    if matrix.shape != (size, size):
        raise ValueError(
            f"Invalid {name} shape {matrix.shape}; expected {(size, size)}."
        )
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError(f"{name} must be finite and non-negative.")
    if alpha > 0 and not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError(f"Every row of smoothed {name} must sum to one.")
    return matrix


def code_hashes():
    paths = [
        EXPERIMENT_DIR / "run_isoal_vlm.py",
        EXPERIMENT_DIR / "query_isoal_vlm.py",
        SRC_DIR / "train_nn.py",
        SRC_DIR / "loader.py",
        SRC_DIR / "model.py",
        SRC_DIR / "ISO.py",
    ]
    return {
        str(path.relative_to(SRC_DIR)): sha256_file(path)
        for path in paths
    }


def build_manifest(args, y_train, round0_indices):
    dataset_config = DATASET_CONFIG[args.dataset]
    label_paths = {
        "vlm_weak": dataset_config["vlm_weak_path"],
        "vlm_full": dataset_config["vlm_full_path"],
    }
    return {
        "schema_version": 1,
        "method": METHOD_NAME,
        "variant": args.variant,
        "dataset": args.dataset,
        "seed": args.seed,
        "budget_per_acquisition_round": args.budget,
        "recorded_rounds": args.num_rounds,
        "annotation_costs": {
            "vlm_weak": args.cost_vlm,
            "vlm_full": args.cost_vlm,
            "human_full_after_round0": None,
        },
        "action_space": {
            "round_0": ["fixed_human_full"],
            "round_1_to_5": ["vlm_weak", "vlm_full"],
            "human_full_acquisition_after_round0": False,
        },
        "loss_protocol": {
            "round0_human_full_on_weak_head": "cross_entropy_ground_truth_weak",
            "round0_human_full_on_full_head": "cross_entropy_ground_truth_full",
            "vlm_weak": (
                "forward_correction_T_weak"
                if args.use_transition_matrix
                else "cross_entropy"
            ),
            "vlm_full": (
                "forward_correction_T_full"
                if args.use_transition_matrix
                else "cross_entropy"
            ),
        },
        "transition_matrices": {
            "enabled": args.use_transition_matrix,
            "alpha": args.transition_alpha,
            "source": args.transition_matrix_source,
            "estimated_from_fixed_round0": (
                args.use_transition_matrix
                and args.transition_matrix_source == "round0"
            ),
            "diagnostic_oracle": (
                args.use_transition_matrix
                and args.transition_matrix_source == "oracle_train"
            ),
        },
        "round0": {
            "path": args.round0_full_path,
            "reference_path": os.environ.get("ROUND0_REFERENCE_PATH"),
            "sha256": sha256_file(args.round0_full_path),
            "count": len(round0_indices),
            "samples_per_full_class": ROUND0_SAMPLES_PER_CLASS,
            "selection_seed": args.round0_selection_seed,
        },
        "vlm_label_files": {
            name: {
                "path": str(path),
                "sha256": sha256_file(path),
            }
            for name, path in label_paths.items()
        },
        "mapped_train_coverage": {
            "vlm_weak_available": int(np.sum(y_train["weak_pred"] != -1)),
            "vlm_weak_total": len(y_train["weak_pred"]),
            "vlm_full_available": int(np.sum(y_train["full_pred"] != -1)),
            "vlm_full_total": len(y_train["full_pred"]),
        },
        "args": {
            key: value
            for key, value in vars(args).items()
            if key not in {"use_transition_matrix", "transition_alpha", "resume"}
        },
        "code_sha256": code_hashes(),
    }


def write_or_validate_manifest(path, manifest, resume):
    if resume and os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing != manifest:
            raise ValueError(
                "Resume manifest differs from the current ISOAL_VLM protocol/code."
            )
        print(f"Validated unchanged resume manifest: {path}")
        return
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Saved ISOAL_VLM manifest: {path}")


def append_round_metrics(path, round_idx, val_acc, test_acc, annotation_type):
    rows = {}
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                rows[int(row["round"])] = row
    rows[round_idx] = {
        "round": round_idx,
        "val_accuracy": f"{val_acc:.10f}",
        "test_accuracy": f"{test_acc:.10f}",
        "weak_count": int(np.sum(annotation_type == ANNOTATION_AI_WEAK)),
        "vlm_full_count": int(np.sum(annotation_type == ANNOTATION_AI_FULL)),
        "human_full_count": int(np.sum(annotation_type == ANNOTATION_HUMAN_FULL)),
    }
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "round", "val_accuracy", "test_accuracy", "weak_count",
            "vlm_full_count", "human_full_count",
        ])
        writer.writeheader()
        for completed_round in sorted(rows):
            writer.writerow(rows[completed_round])


def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def checkpoint_payload(
    args,
    round_idx,
    model,
    annotation_type,
    history,
    val_acc,
    test_acc,
    transition_matrix_weak,
    transition_matrix_full,
    round0_hash,
):
    return {
        "method": METHOD_NAME,
        "variant": args.variant,
        "round": round_idx,
        "model_state_dict": model.state_dict(),
        "annotation_type": annotation_type.copy(),
        "history": history,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "transition_matrix_weak": transition_matrix_weak,
        "transition_matrix_full": transition_matrix_full,
        "round0_sha256": round0_hash,
        "args": vars(args).copy(),
    }


def main():
    args = parse_args()
    sys.stdout = Logger(file_path=os.path.join(args.output_dir, "log.txt"))
    sys.stderr = sys.stdout
    print(f"ISOAL_VLM arguments: {args}")

    set_reproductibility(args.seed)
    print(f"dataset: {args.dataset}")
    X_train, y_train, X_val, y_val, X_test, y_test = download_dataset(
        dataset=args.dataset,
        use_vlm_labels=True,
    )

    round0_indices = validate_round0(
        np.load(args.round0_full_path, allow_pickle=False), y_train["full"]
    )
    expected_round0_count = args.num_classes * ROUND0_SAMPLES_PER_CLASS
    if len(round0_indices) != expected_round0_count:
        raise ValueError(
            f"Round-0 count is {len(round0_indices)}; expected {expected_round0_count}."
        )
    round0_hash = sha256_file(args.round0_full_path)
    print(
        f"Validated fixed Round 0: count={len(round0_indices)}, "
        f"sha256={round0_hash}"
    )

    manifest_path = os.path.join(args.output_dir, "run_manifest.json")
    manifest = build_manifest(args, y_train, round0_indices)
    write_or_validate_manifest(manifest_path, manifest, args.resume)

    history_dir = os.path.join(args.output_dir, "history")
    checkpoint_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(history_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    val_loader = set_test_loader(
        X=X_val,
        y=y_val,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    test_loader = set_test_loader(
        X=X_test,
        y=y_test,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    model = set_model(
        model_backbone=args.model_backbone,
        num_classes=args.num_classes,
        num_super_classes=args.num_super_classes,
    ).to(args.device)

    annotation_type = np.zeros(len(X_train), dtype=int)
    start_round = 0
    best_overall_val_acc = -1.0
    latest_path = os.path.join(checkpoint_dir, "latest.pt")
    best_path = os.path.join(checkpoint_dir, "best_overall.pt")
    metrics_path = os.path.join(args.output_dir, "round_metrics.csv")
    transition_weak_path, transition_full_path = transition_paths(args)
    if not args.use_transition_matrix and (
        os.path.exists(transition_weak_path) or os.path.exists(transition_full_path)
    ):
        raise ValueError("No-T output must not contain either transition matrix.")

    if args.resume and os.path.exists(latest_path):
        checkpoint = load_checkpoint(latest_path, args.device)
        if checkpoint.get("method") != METHOD_NAME or checkpoint.get("variant") != args.variant:
            raise ValueError("Checkpoint is not from this exact ISOAL_VLM variant.")
        if checkpoint.get("round0_sha256") != round0_hash:
            raise ValueError("Checkpoint Round-0 hash differs from the current file.")
        start_round = int(checkpoint["round"])
        annotation_type = checkpoint["annotation_type"].copy()
        model.load_state_dict(checkpoint["model_state_dict"])
        best_overall_val_acc = float(checkpoint.get("val_acc", -1.0))
        if os.path.exists(best_path):
            best_checkpoint = load_checkpoint(best_path, args.device)
            best_overall_val_acc = float(best_checkpoint.get("val_acc", -1.0))
        assert_annotation_protocol(
            annotation_type, round0_indices, y_train, max(start_round - 1, 0)
        )
        print(
            f"Resuming ISOAL_VLM from {latest_path}: "
            f"completed {start_round}/{args.num_rounds} rounds."
        )
        if start_round >= args.num_rounds:
            print("All requested rounds are already complete.")
            return
    elif args.resume:
        print("Resume requested but no checkpoint exists; starting from Round 0.")

    for round_idx in range(start_round, args.num_rounds):
        print("----------------------------------------------")
        print(f"Recorded Round {round_idx}/{args.num_rounds - 1}")
        if round_idx == 0:
            print("Initializing the fixed Human-Full Round 0 (no budget charged).")
        else:
            print(
                f"Acquiring only VLM-Weak/VLM-Full labels with B={args.budget}, "
                f"cost={args.cost_vlm}."
            )

        annotation_type = query_isoal_vlm(
            round_idx=round_idx,
            budget=args.budget,
            cost_vlm=args.cost_vlm,
            X_train=X_train,
            y_train=y_train,
            annotation_type=annotation_type,
            val_loader=val_loader,
            model=model,
            num_classes=args.num_classes,
            num_super_classes=args.num_super_classes,
            optimizer=args.optimizer,
            lr=args.lr,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            num_epochs=args.num_epochs,
            uncertainty=args.uncertainty,
            device=args.device,
            round0_full_path=args.round0_full_path,
            transition_matrix_weak_path=transition_weak_path,
            transition_matrix_full_path=transition_full_path,
            use_transition_matrix=args.use_transition_matrix,
            transition_matrix_smoothing_alpha=(args.transition_alpha or 0.0),
            seed=args.seed,
            transition_matrix_source=args.transition_matrix_source,
        )
        assert_annotation_protocol(
            annotation_type, round0_indices, y_train, round_idx
        )

        weak_count = int(np.sum(annotation_type == ANNOTATION_AI_WEAK))
        full_count = int(np.sum(annotation_type == ANNOTATION_AI_FULL))
        human_count = int(np.sum(annotation_type == ANNOTATION_HUMAN_FULL))
        print(f"number of VLM-Weak supervision: {weak_count}/{len(X_train)}")
        print(f"number of VLM-Full supervision: {full_count}/{len(X_train)}")
        print(f"number of fixed Human-Full supervision: {human_count}/{len(X_train)}")
        print("Human-Full acquisition after Round 0: disabled")

        transition_weak = None
        transition_full = None
        if round_idx == 0:
            print(
                "Round 0 loss: CE on ground-truth weak head and CE on "
                "ground-truth full head."
            )
            if args.use_transition_matrix:
                # Validate matrices now, but deliberately do not pass them to
                # train(): Round 0 must be unambiguously CE on both GT heads.
                load_and_validate_transition(
                    transition_weak_path,
                    args.num_super_classes,
                    "T_weak",
                    args.transition_alpha,
                )
                load_and_validate_transition(
                    transition_full_path,
                    args.num_classes,
                    "T_full",
                    args.transition_alpha,
                )
                print("Both T matrices validated but not applied during Round 0.")
        elif args.use_transition_matrix:
            transition_weak = load_and_validate_transition(
                transition_weak_path,
                args.num_super_classes,
                "T_weak",
                args.transition_alpha,
            )
            transition_full = load_and_validate_transition(
                transition_full_path,
                args.num_classes,
                "T_full",
                args.transition_alpha,
            )
            print(
                "VLM loss: Forward Correction on both VLM-Weak and VLM-Full."
            )
        else:
            print("VLM loss: Cross-Entropy on both VLM-Weak and VLM-Full.")

        model = model.init().to(args.device)
        model, val_acc, history = train(
            X_train=X_train,
            y_train=y_train,
            annotation_type=annotation_type,
            val_loader=val_loader,
            model=model,
            num_classes=args.num_classes,
            num_super_classes=args.num_super_classes,
            optimizer=args.optimizer,
            lr=args.lr,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            num_epochs=args.num_epochs,
            device=args.device,
            transition_matrix_weak=transition_weak,
            transition_matrix_full=transition_full,
            seed=args.seed,
        )

        np.savez(
            os.path.join(history_dir, f"round_{round_idx + 1}_history.npz"),
            train_weak_acc=history["train_weak_acc"],
            val_weak_acc=history["val_weak_acc"],
            train_full_acc=history["train_full_acc"],
            val_full_acc=history["val_full_acc"],
        )
        test_acc = test(test_loader=test_loader, model=model, device=args.device)
        print(f"test accuracy: {test_acc:.2f} %")
        append_round_metrics(
            metrics_path,
            round_idx,
            val_acc,
            test_acc,
            annotation_type,
        )

        checkpoint = checkpoint_payload(
            args=args,
            round_idx=round_idx + 1,
            model=model,
            annotation_type=annotation_type,
            history=history,
            val_acc=val_acc,
            test_acc=test_acc,
            transition_matrix_weak=transition_weak,
            transition_matrix_full=transition_full,
            round0_hash=round0_hash,
        )
        round_checkpoint = os.path.join(
            checkpoint_dir, f"round_{round_idx + 1}_best.pt"
        )
        torch.save(checkpoint, round_checkpoint)
        torch.save(checkpoint, latest_path)
        print(f"Saved round checkpoint: {round_checkpoint}")
        if val_acc >= best_overall_val_acc:
            best_overall_val_acc = val_acc
            torch.save(checkpoint, best_path)
            print(f"Saved best-overall checkpoint: {best_path}")

    print("ISOAL_VLM completed all requested rounds.")


if __name__ == "__main__":
    main()
