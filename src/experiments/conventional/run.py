#!/usr/bin/env python3
"""Run one controlled conventional active-learning experiment.

Every strategy uses the same single full-label classifier and training
protocol.  Only the acquisition function is allowed to change.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import timm
import torch
import torchvision

from loader import download_dataset, set_test_loader, set_train_loader
from utils import set_reproductibility

from .model import build_full_classifier
from .query_strategies import (
    ALBLState,
    CANONICAL_STRATEGIES,
    canonical_strategy_name,
    initialize_albl_state,
    query_batch,
)


DATASET_CONFIG = {
    "cub200": {"num_classes": 200, "artifact_suffix": "cub"},
    "aircraft": {"num_classes": 100, "artifact_suffix": "air"},
    "mammal": {"num_classes": 246, "artifact_suffix": "mammal"},
}


class Tee:
    def __init__(self, path: Path):
        self.path = path
        self.console = sys.__stdout__

    def write(self, message):
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(message)
        self.console.write(message)

    def flush(self):
        self.console.flush()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified single-head conventional active-learning runner."
    )
    parser.add_argument("--strategy", required=True)
    parser.add_argument(
        "--dataset", required=True, choices=sorted(DATASET_CONFIG)
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_backbone", default="vit_b_16")
    parser.add_argument("--optimizer", default="adam", choices=("adam",))
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--num_rounds", type=int, default=6)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--round0_samples_per_class", type=int, default=3)
    parser.add_argument("--round0_selection_seed", type=int, default=17)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.strategy = canonical_strategy_name(args.strategy)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    for name in (
        "batch_size",
        "num_epochs",
        "num_rounds",
        "budget",
        "image_size",
        "round0_samples_per_class",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    if args.lr <= 0 or args.weight_decay < 0:
        parser.error("--lr must be positive and --weight_decay non-negative")
    if args.num_rounds < 1:
        parser.error("--num_rounds must include at least Round 0")
    return args


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def seed_for_round(experiment_seed: int, round_id: int) -> int:
    """Use a paired initialization across strategies for each seed and round."""
    return 10_000 * experiment_seed + round_id


def query_seed_for_round(experiment_seed: int, round_id: int) -> int:
    return 1_000_000 + 10_000 * experiment_seed + round_id


def select_round0_indices(labels, samples_per_class: int, seed: int):
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    selected = []
    for class_id in np.unique(labels):
        candidates = np.flatnonzero(labels == class_id)
        if len(candidates) < samples_per_class:
            raise ValueError(
                f"Class {class_id} has {len(candidates)} samples; "
                f"Round 0 requires {samples_per_class}."
            )
        selected.append(
            rng.choice(candidates, samples_per_class, replace=False)
        )
    return np.concatenate(selected).astype(np.int64)


def validate_round0(indices, labels, samples_per_class, num_classes):
    indices = np.asarray(indices)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Round-0 indices must be a one-dimensional integer array.")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Round-0 indices contain duplicates.")
    if np.any(indices < 0) or np.any(indices >= len(labels)):
        raise ValueError("Round-0 indices are outside the AL training pool.")
    counts = np.bincount(np.asarray(labels)[indices], minlength=num_classes)
    expected = np.full(num_classes, samples_per_class)
    if not np.array_equal(counts, expected):
        raise ValueError(
            "Round-0 class counts are invalid: "
            f"expected {samples_per_class}/class, got min={counts.min()}, "
            f"max={counts.max()}."
        )


def atomic_numpy_save(path: Path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.save(handle, values)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_dict_sha256(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def atomic_json_dump(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_torch_save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_torch_checkpoint(path: Path, device: str):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


@torch.no_grad()
def evaluate(model, loader, device: str):
    model.eval()
    correct = 0
    total = 0
    for batch in loader:
        images = batch["X"].to(device, dtype=torch.float32)
        labels = batch["y_full"].to(device, dtype=torch.long)
        _, logits = model(images)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += len(labels)
    if total == 0:
        raise RuntimeError("Cannot evaluate an empty loader.")
    return 100.0 * correct / total


def train_full_classifier(
    model,
    X_train,
    y_train,
    labeled_indices,
    val_loader,
    args,
    round_seed,
):
    train_loader = set_train_loader(
        X=X_train,
        y=y_train,
        load_index=labeled_indices,
        annotation_type=None,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=round_seed,
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    criterion = torch.nn.CrossEntropyLoss()
    best_val_accuracy = -1.0
    best_state = None
    history = {"train_accuracy": [], "val_accuracy": [], "train_loss": []}

    for epoch in range(args.num_epochs):
        model.train()
        correct = 0
        total = 0
        loss_sum = 0.0
        for batch in train_loader:
            images = batch["X"].to(args.device, dtype=torch.float32)
            labels = batch["y_full"].to(args.device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            _, logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch_size = len(labels)
            loss_sum += float(loss.item()) * batch_size
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += batch_size

        train_accuracy = 100.0 * correct / total
        train_loss = loss_sum / total
        val_accuracy = evaluate(model, val_loader, args.device)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        history["train_loss"].append(train_loss)

        if val_accuracy >= best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        print(
            f"[MAIN] epoch {epoch + 1}/{args.num_epochs} "
            f"loss={train_loss:.6f} train_acc={train_accuracy:.2f}% "
            f"val_acc={val_accuracy:.2f}%"
        )

    if best_state is None:
        raise RuntimeError("Training did not produce a best validation checkpoint.")
    model.load_state_dict(best_state)
    return model, best_val_accuracy, history


def append_round_metrics(path: Path, row):
    fieldnames = [
        "round",
        "val_accuracy",
        "test_accuracy",
        "human_full_count",
        "queried_this_round",
        "acquisition_cost",
        "total_annotation_cost",
        "train_seed",
        "query_seed",
        "initialization_sha256",
    ]
    rows = {}
    if path.exists() and path.stat().st_size:
        with path.open(newline="", encoding="utf-8") as handle:
            for existing in csv.DictReader(handle):
                rows[int(existing["round"])] = existing
    rows[int(row["round"])] = row

    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for round_id in sorted(rows):
                writer.writerow(rows[round_id])
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_history(path: Path, history):
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        with open(temporary, "wb") as handle:
            np.savez(
                handle,
                train_accuracy=np.asarray(history["train_accuracy"]),
                val_accuracy=np.asarray(history["val_accuracy"]),
                train_loss=np.asarray(history["train_loss"]),
            )
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def build_manifest(args, dataset_sizes, round0_path, expected_round0_count):
    return {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "method_family": "conventional_active_learning",
        "strategy": args.strategy,
        "classifier": "single_full_head",
        "label_source": "Human-Full ground truth only",
        "loss": "CrossEntropy(full head)",
        "transition_matrices": False,
        "vlm_labels": False,
        "human_full_cost": 1.0,
        "dataset": args.dataset,
        "dataset_sizes": dataset_sizes,
        "num_classes": DATASET_CONFIG[args.dataset]["num_classes"],
        "model_backbone": args.model_backbone,
        "pretrained": True,
        "reset_from_pretrained_each_round": True,
        "optimizer": args.optimizer,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "num_epochs": args.num_epochs,
        "num_rounds": args.num_rounds,
        "budget_per_acquisition_round": args.budget,
        "experiment_seed": args.seed,
        "round0_samples_per_class": args.round0_samples_per_class,
        "round0_selection_seed": args.round0_selection_seed,
        "round0_count": expected_round0_count,
        "round0_path": str(round0_path.resolve()),
        "round0_sha256": sha256_file(round0_path),
        "image_size": args.image_size,
        "train_augmentation": [
            f"Resize({args.image_size})",
            f"RandomCrop({args.image_size},padding={args.image_size // 8})",
            "RandomHorizontalFlip",
            "RandAugment(num_ops=2,magnitude=9)",
            "ImageNet normalization",
        ],
        "evaluation_preprocessing": ["Resize(224)", "ImageNet normalization"],
        "validation_selection": "best validation accuracy over fixed epochs",
        "checkpoint_policy": {
            "while_running": "checkpoints/latest.pt",
            "after_completion": "checkpoints/final_best.pt",
            "intermediate_round_checkpoints": False,
            "best_across_rounds_checkpoint": False,
        },
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pytorch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm.__version__,
        "cuda": torch.version.cuda,
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "log.txt"
    if not args.resume and (output_dir / "round_metrics.csv").exists():
        raise FileExistsError(
            f"Fresh run refuses existing metrics: {output_dir / 'round_metrics.csv'}"
        )

    sys.stdout = Tee(log_path)
    sys.stderr = sys.stdout
    print(f"Arguments: {vars(args)}")
    print("Protocol: one full head, Human-Full CE, no weak/VLM/T supervision")

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("A CUDA device was requested but CUDA is unavailable.")
    if args.device.startswith("cuda"):
        args.device = "cuda:0"

    set_reproductibility(args.seed)
    X_train, y_train, X_val, y_val, X_test, y_test = download_dataset(
        dataset=args.dataset, use_vlm_labels=False
    )
    num_classes = DATASET_CONFIG[args.dataset]["num_classes"]
    observed_classes = np.unique(y_train["full"])
    if not np.array_equal(observed_classes, np.arange(num_classes)):
        raise ValueError(
            f"Unexpected training classes: expected 0..{num_classes - 1}, "
            f"got {observed_classes}."
        )

    val_loader = set_test_loader(
        X_val,
        y_val,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    test_loader = set_test_loader(
        X_test,
        y_test,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    round0_path = output_dir / (
        f"round0_full_{DATASET_CONFIG[args.dataset]['artifact_suffix']}.npy"
    )
    if round0_path.exists():
        round0_indices = np.load(round0_path, allow_pickle=False)
    else:
        round0_indices = select_round0_indices(
            y_train["full"],
            samples_per_class=args.round0_samples_per_class,
            seed=args.round0_selection_seed,
        )
        atomic_numpy_save(round0_path, round0_indices)
        print(f"Created Round-0 indices: {round0_path}")
    validate_round0(
        round0_indices,
        y_train["full"],
        samples_per_class=args.round0_samples_per_class,
        num_classes=num_classes,
    )
    expected_round0_count = num_classes * args.round0_samples_per_class
    print(
        f"Validated Round 0: {len(round0_indices)} Human-Full, "
        f"sha256={sha256_file(round0_path)}"
    )

    manifest_path = output_dir / "run_manifest.json"
    manifest = build_manifest(
        args,
        dataset_sizes={
            "al_train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
        },
        round0_path=round0_path,
        expected_round0_count=expected_round0_count,
    )
    if args.resume and manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        invariant_keys = (
            "strategy",
            "dataset",
            "num_classes",
            "model_backbone",
            "optimizer",
            "learning_rate",
            "weight_decay",
            "batch_size",
            "num_epochs",
            "num_rounds",
            "budget_per_acquisition_round",
            "experiment_seed",
            "round0_sha256",
        )
        mismatches = [
            key for key in invariant_keys if previous.get(key) != manifest.get(key)
        ]
        if mismatches:
            raise ValueError(
                "Resume protocol differs from the saved manifest: "
                + ", ".join(mismatches)
            )
        manifest = previous
    else:
        atomic_json_dump(manifest_path, manifest)

    checkpoint_dir = output_dir / "checkpoints"
    history_dir = output_dir / "history"
    query_dir = output_dir / "queries"
    checkpoint_dir.mkdir(exist_ok=True)
    history_dir.mkdir(exist_ok=True)
    query_dir.mkdir(exist_ok=True)
    latest_path = checkpoint_dir / "latest.pt"
    final_path = checkpoint_dir / "final_best.pt"
    metrics_path = output_dir / "round_metrics.csv"

    labeled_mask = np.zeros(len(X_train), dtype=bool)
    labeled_mask[round0_indices] = True
    albl_state = (
        initialize_albl_state(len(X_train), labeled_mask)
        if args.strategy == "albl"
        else None
    )
    previous_model = None
    start_round = 0

    if args.resume:
        resume_path = latest_path if latest_path.exists() else final_path
        if not resume_path.exists():
            raise FileNotFoundError(
                "Resume requested but neither the in-progress nor final "
                f"checkpoint exists: {latest_path}, {final_path}"
            )
        checkpoint = load_torch_checkpoint(resume_path, args.device)
        labeled_mask = np.asarray(checkpoint["labeled_mask"], dtype=bool)
        completed_round = int(checkpoint["round"])
        start_round = completed_round + 1
        if checkpoint.get("albl_state") is not None:
            albl_state = ALBLState.from_dict(checkpoint["albl_state"])
        if start_round < args.num_rounds:
            previous_model = build_full_classifier(
                args.model_backbone, num_classes
            )
            previous_model.load_state_dict(checkpoint["model_state_dict"])
            previous_model = previous_model.to(args.device)
        print(
            f"Resuming after completed Round {completed_round}; "
            f"next Round is {start_round}."
        )

    if start_round >= args.num_rounds:
        if latest_path.exists() and not final_path.exists():
            os.replace(latest_path, final_path)
            print(f"Promoted completed checkpoint to: {final_path}")
        print("All requested rounds are already complete.")
        return

    for round_id in range(start_round, args.num_rounds):
        print("=" * 78)
        print(f"Round: {round_id}/{args.num_rounds - 1}")
        queried = np.empty(0, dtype=np.int64)
        query_seed = query_seed_for_round(args.seed, round_id)

        if round_id > 0:
            if previous_model is None:
                raise RuntimeError("A trained previous-round model is required for query.")
            print(
                f"Querying {args.budget} Human-Full samples with "
                f"strategy={args.strategy}, query_seed={query_seed}"
            )
            queried, albl_state = query_batch(
                strategy=args.strategy,
                model=previous_model,
                X_train=X_train,
                y_train=y_train,
                labeled_mask=labeled_mask,
                count=args.budget,
                image_size=args.image_size,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                device=args.device,
                query_seed=query_seed,
                albl_state=albl_state,
            )
            labeled_mask[queried] = True
            atomic_numpy_save(query_dir / f"round_{round_id}.npy", queried)
            print(
                f"Selected {len(queried)} new Human-Full samples; "
                f"cumulative labeled={int(labeled_mask.sum())}/{len(labeled_mask)}"
            )
            del previous_model
            previous_model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        train_seed = seed_for_round(args.seed, round_id)
        set_reproductibility(train_seed)
        model = build_full_classifier(args.model_backbone, num_classes)
        initialization_sha256 = state_dict_sha256(model)
        print(
            f"Reset model from pretrained initialization: train_seed={train_seed}, "
            f"sha256={initialization_sha256}"
        )
        model = model.to(args.device)
        labeled_indices = np.flatnonzero(labeled_mask)
        model, val_accuracy, history = train_full_classifier(
            model=model,
            X_train=X_train,
            y_train=y_train,
            labeled_indices=labeled_indices,
            val_loader=val_loader,
            args=args,
            round_seed=train_seed,
        )
        test_accuracy = evaluate(model, test_loader, args.device)
        print(f"test accuracy: {test_accuracy:.2f} %")

        save_history(history_dir / f"round_{round_id}_history.npz", history)
        append_round_metrics(
            metrics_path,
            {
                "round": round_id,
                "val_accuracy": f"{val_accuracy:.10f}",
                "test_accuracy": f"{test_accuracy:.10f}",
                "human_full_count": int(labeled_mask.sum()),
                "queried_this_round": len(queried),
                "acquisition_cost": round_id * args.budget,
                "total_annotation_cost": int(labeled_mask.sum()),
                "train_seed": train_seed,
                "query_seed": query_seed if round_id > 0 else "",
                "initialization_sha256": initialization_sha256,
            },
        )

        checkpoint = {
            "schema_version": 2,
            "strategy": args.strategy,
            "dataset": args.dataset,
            "seed": args.seed,
            "round": round_id,
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "labeled_mask": labeled_mask,
            "queried_indices": queried,
            "albl_state": albl_state.to_dict() if albl_state is not None else None,
            "val_accuracy": val_accuracy,
            "test_accuracy": test_accuracy,
            "initialization_sha256": initialization_sha256,
            "completed_at_utc": utc_now(),
        }
        atomic_torch_save(latest_path, checkpoint)
        if round_id == args.num_rounds - 1:
            os.replace(latest_path, final_path)
            print(f"Saved final-round best checkpoint: {final_path}")
        else:
            print(f"Updated resume checkpoint: {latest_path}")
        previous_model = model

    print("CONVENTIONAL ACTIVE-LEARNING RUN COMPLETE")


if __name__ == "__main__":
    main()
