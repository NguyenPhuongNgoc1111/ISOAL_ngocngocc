#!/usr/bin/env python3
"""Validate Insect-mini metadata, Gemini labels, and deterministic splits."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from insect_mini import (  # noqa: E402
    EXPECTED_TEST_IMAGES,
    EXPECTED_TRAIN_IMAGES,
    NUM_CLASSES,
    NUM_SUPER_CLASSES,
    get_insect_mini_data_root,
    get_insect_mini_label_root,
    load_insect_mini_metadata,
)
from loader import split_val_per_class  # noqa: E402


VALIDATION_PER_CLASS = 2
VALIDATION_SEED = 42
ROUND0_PER_CLASS = 3
ROUND0_SEED = 17


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    (
        data_root,
        train_df,
        test_df,
        train_full,
        train_weak_gt,
        train_weak_pred,
        train_full_pred,
        test_full,
        test_weak,
    ) = load_insect_mini_metadata(use_vlm_labels=True)

    idx_train, idx_val = split_val_per_class(
        train_full,
        n_val_per_class=VALIDATION_PER_CLASS,
        seed=VALIDATION_SEED,
    )
    if len(idx_train) != 125_920 or len(idx_val) != 380:
        raise ValueError(
            "Unexpected Insect-mini split sizes: "
            f"train={len(idx_train)}, val={len(idx_val)}."
        )
    if len(np.intersect1d(idx_train, idx_val)):
        raise ValueError("Insect-mini train and validation indices overlap.")

    train_pool_full = train_full[idx_train]
    classes, counts = np.unique(train_pool_full, return_counts=True)
    if len(classes) != NUM_CLASSES:
        raise ValueError(
            f"AL pool contains {len(classes)}/{NUM_CLASSES} full classes."
        )
    if int(np.min(counts)) < ROUND0_PER_CLASS:
        raise ValueError(
            "At least one full class cannot provide three Round-0 samples."
        )

    for name, labels, expected_classes in (
        ("train full", train_full, NUM_CLASSES),
        ("train weak", train_weak_gt, NUM_SUPER_CLASSES),
        ("test full", test_full, NUM_CLASSES),
        ("test weak", test_weak, NUM_SUPER_CLASSES),
    ):
        observed = len(np.unique(labels))
        if observed != expected_classes:
            raise ValueError(
                f"{name}: expected {expected_classes} classes, got {observed}."
            )

    label_root = get_insect_mini_label_root()
    label_files = (
        "insect_family_names.npy",
        "insect_order_names.npy",
        "predict_full_label_family.npy",
        "predict_weak_labels_order.npy",
    )

    print("\n===== INSECT-MINI PREFLIGHT SUMMARY =====")
    print(f"data root: {data_root}")
    print(f"label root: {label_root}")
    print(f"source train: {len(train_df)}/{EXPECTED_TRAIN_IMAGES}")
    print(f"AL train pool: {len(idx_train)}")
    print(
        f"internal validation: {len(idx_val)} "
        f"({VALIDATION_PER_CLASS}/family, split seed {VALIDATION_SEED})"
    )
    print(
        "official validation used as test: "
        f"{len(test_df)}/{EXPECTED_TEST_IMAGES}"
    )
    print(f"full classes: {len(np.unique(train_full))}/{NUM_CLASSES}")
    print(
        "weak classes: "
        f"{len(np.unique(train_weak_gt))}/{NUM_SUPER_CLASSES}"
    )
    print(
        "VLM-Weak available in source train: "
        f"{int(np.sum(train_weak_pred != -1))}/{len(train_weak_pred)}"
    )
    print(
        "VLM-Full available in source train: "
        f"{int(np.sum(train_full_pred != -1))}/{len(train_full_pred)}"
    )
    print(
        f"planned Round 0: {ROUND0_PER_CLASS * NUM_CLASSES} "
        f"({ROUND0_PER_CLASS} images/family, selection seed {ROUND0_SEED})"
    )
    for filename in label_files:
        path = label_root / filename
        print(f"sha256 {filename}: {sha256_file(path)}")
    print("PREFLIGHT RESULT: PASS")


if __name__ == "__main__":
    main()
