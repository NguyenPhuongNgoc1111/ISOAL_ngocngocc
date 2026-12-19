#!/usr/bin/env python3
"""Fast, read-only checks for a conventional baseline submission."""

import argparse
from pathlib import Path

import numpy as np
import torch

from model import model_dict

from .query_strategies import (
    badge_positions,
    canonical_strategy_name,
    coreset_positions,
    entropy_indices,
    initialize_albl_state,
    least_confidence_indices,
    margin_indices,
)


EXPECTED_CLASSES = {"cub200": 200, "aircraft": 100, "mammal": 246}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", required=True)
    parser.add_argument(
        "--dataset", required=True, choices=sorted(EXPECTED_CLASSES)
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model_backbone", default="vit_b_16")
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--num_rounds", type=int, default=6)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    return parser.parse_args()


def validate_local_dataset(dataset: str):
    if dataset == "cub200":
        required = [
            Path("dataset/cub/CUB_200_2011/images.txt"),
            Path("dataset/cub/CUB_200_2011/image_class_labels.txt"),
            Path("dataset/cub/CUB_200_2011/train_test_split.txt"),
            Path("dataset/cub/CUB_200_2011/images"),
        ]
    elif dataset == "aircraft":
        base = Path("dataset/fgvc-aircraft/fgvc-aircraft-2013b/data")
        required = [
            base / "images",
            base / "images_variant_trainval.txt",
            base / "images_variant_test.txt",
            base / "images_manufacturer_trainval.txt",
            base / "images_manufacturer_test.txt",
        ]
    else:
        from mammal import get_mammal_data_root, get_mammal_label_root

        data_root = get_mammal_data_root()
        label_root = get_mammal_label_root()
        required = [
            data_root / "PREPARED.ok",
            data_root / "train_manifest.csv",
            data_root / "val_manifest.csv",
            data_root / "train",
            data_root / "val",
            label_root / "mammal_species_names.npy",
            label_root / "mammal_family_names.npy",
        ]

    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required {dataset} inputs:\n  " + "\n  ".join(missing)
        )
    print(f"Dataset inputs found for {dataset}.")


def test_query_primitives():
    indices = np.arange(4, dtype=np.int64)
    probabilities = np.asarray(
        [
            [0.90, 0.10],
            [0.51, 0.49],
            [0.60, 0.40],
            [0.50, 0.50],
        ],
        dtype=np.float32,
    )
    assert least_confidence_indices(probabilities, indices, 2).tolist() == [3, 1]
    assert margin_indices(probabilities, indices, 2).tolist() == [3, 1]
    assert entropy_indices(probabilities, indices, 2).tolist() == [3, 1]

    unlabeled_embeddings = np.asarray(
        [[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]], dtype=np.float32
    )
    labeled_embeddings = np.asarray([[0.0, 0.0]], dtype=np.float32)
    coreset = coreset_positions(
        unlabeled_embeddings, labeled_embeddings, count=2, device="cpu"
    )
    assert coreset.tolist() == [2, 1]

    badge_a = badge_positions(
        embeddings=np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]],
            dtype=np.float32,
        ),
        probabilities=probabilities,
        count=3,
        seed=17,
        device="cpu",
    )
    badge_b = badge_positions(
        embeddings=np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0]],
            dtype=np.float32,
        ),
        probabilities=probabilities,
        count=3,
        seed=17,
        device="cpu",
    )
    assert np.array_equal(badge_a, badge_b)
    assert len(np.unique(badge_a)) == 3

    labeled_mask = np.asarray([True, False, False, True])
    albl = initialize_albl_state(len(labeled_mask), labeled_mask)
    assert np.array_equal(albl.weights, np.ones(2))
    assert np.array_equal(albl.annotation_weights, labeled_mask.astype(float))
    print("Synthetic query-strategy checks: PASS")


def main():
    args = parse_args()
    strategy = canonical_strategy_name(args.strategy)
    if args.model_backbone not in model_dict:
        raise ValueError(f"Unsupported backbone: {args.model_backbone}")
    if args.seed < 0 or args.budget <= 0:
        raise ValueError("Seed must be non-negative and budget must be positive.")
    if args.num_rounds != 6:
        raise ValueError("Controlled comparison is locked to 6 recorded rounds.")
    if args.num_epochs != 50:
        raise ValueError("Controlled comparison is locked to 50 epochs.")
    if args.batch_size != 32:
        raise ValueError("Controlled comparison is locked to batch size 32.")
    if not np.isclose(args.lr, 3e-5):
        raise ValueError("Controlled comparison is locked to learning rate 3e-5.")

    validate_local_dataset(args.dataset)
    test_query_primitives()
    print("Conventional active-learning protocol")
    print(f"  strategy: {strategy}")
    print(f"  dataset: {args.dataset}")
    print(f"  full classes: {EXPECTED_CLASSES[args.dataset]}")
    print(f"  seed: {args.seed}")
    print(f"  backbone: {args.model_backbone}, pretrained=True")
    print("  classifier: single full head")
    print("  annotation: Human-Full only, cost=1")
    print(f"  budget: {args.budget} per acquisition round")
    print("  optimizer: Adam, lr=3e-5, weight_decay=0")
    print("  batch size: 32")
    print("  epochs: 50")
    print("  recorded rounds: 6 (Round 0 plus 5 acquisitions)")
    print("  Round 0: 3 images/class, selection seed 17")
    print("  checkpoints: latest.pt while running; final_best.pt after completion")
    print("  intermediate/best-across-round checkpoints: disabled")
    print("  weak head/VLM/transition matrices: disabled/not present")
    print("PREFLIGHT RESULT: PASS")


if __name__ == "__main__":
    main()
