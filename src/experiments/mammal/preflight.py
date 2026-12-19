#!/usr/bin/env python3
"""Fast Mammal preflight that does not load image pixels or start training."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from loader import add_full_pred_weak_labels, split_val_per_class
from mammal import (
    NUM_CLASSES,
    NUM_SUPER_CLASSES,
    get_mammal_data_root,
    get_mammal_label_root,
    load_mammal_metadata,
)


ROUND0_SAMPLES_PER_CLASS = 3
ROUND0_SELECTION_SEED = 17


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_round0(labels_full: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(ROUND0_SELECTION_SEED)
    selected = []
    for class_id in np.unique(labels_full):
        class_indices = np.where(labels_full == class_id)[0]
        selected.append(
            rng.choice(
                class_indices,
                min(ROUND0_SAMPLES_PER_CLASS, len(class_indices)),
                replace=False,
            )
        )
    return np.concatenate(selected)


def main() -> None:
    (
        data_root,
        _train_df,
        _test_df,
        train_full,
        train_weak_gt,
        train_weak_pred,
        train_full_pred,
        test_full,
        test_weak,
    ) = load_mammal_metadata(use_vlm_labels=True)

    idx_train, idx_val = split_val_per_class(
        train_full, n_val_per_class=2, seed=42
    )
    y_train = {
        "full": train_full[idx_train],
        "weak_gt": train_weak_gt[idx_train],
        "weak_pred": train_weak_pred[idx_train],
        "full_pred": train_full_pred[idx_train],
    }
    y_val = {
        "full": train_full[idx_val],
        "weak_gt": train_weak_gt[idx_val],
        "weak_pred": train_weak_pred[idx_val],
        "full_pred": train_full_pred[idx_val],
    }
    full_to_weak = add_full_pred_weak_labels(
        y_train=y_train,
        y_val=y_val,
        num_classes=NUM_CLASSES,
    )
    round0 = select_round0(y_train["full"])
    round0_counts = np.bincount(
        y_train["full"][round0], minlength=NUM_CLASSES
    )

    label_root = get_mammal_label_root()
    print("\n===== MAMMAL PREFLIGHT SUMMARY =====")
    print(f"data root: {get_mammal_data_root()}")
    print(f"label root: {label_root}")
    print(f"AL train pool: {len(idx_train)}")
    print(f"internal validation: {len(idx_val)} (2/species, split seed 42)")
    print(f"official validation used as test: {len(test_full)}")
    print(f"fine classes: {len(np.unique(train_full))}/{NUM_CLASSES}")
    print(f"weak classes: {len(np.unique(train_weak_gt))}/{NUM_SUPER_CLASSES}")
    print(f"test fine classes: {len(np.unique(test_full))}/{NUM_CLASSES}")
    print(f"test weak classes: {len(np.unique(test_weak))}/{NUM_SUPER_CLASSES}")
    print(f"VLM-Weak available in AL pool: {int(np.sum(y_train['weak_pred'] != -1))}/{len(idx_train)}")
    print(f"VLM-Full available in AL pool: {int(np.sum(y_train['full_pred'] != -1))}/{len(idx_train)}")
    print(f"mapped VLM-Full weak available: {int(np.sum(y_train['full_pred_weak'] != -1))}/{len(idx_train)}")
    print(f"fine-to-weak hierarchy entries: {int(np.sum(full_to_weak != -1))}/{NUM_CLASSES}")
    print(
        f"planned Round 0: {len(round0)} "
        f"({round0_counts.min()}-{round0_counts.max()} images/species, "
        f"selection seed {ROUND0_SELECTION_SEED})"
    )
    for name in (
        "mammal_family_names.npy",
        "mammal_species_names.npy",
        "predict_full_label_species.npy",
        "predict_weak_labels_family.npy",
    ):
        path = label_root / name
        print(f"sha256 {name}: {sha256_file(path)}")
    print("PREFLIGHT RESULT: PASS")


if __name__ == "__main__":
    main()
