"""Post-run audit for one completed ISOAL_VLM seed."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch


DATASET_CONFIG = {
    "cub200": {
        "suffix": "cub",
        "round0_count": 600,
        "weak_classes": 70,
        "full_classes": 200,
    },
    "aircraft": {
        "suffix": "air",
        "round0_count": 300,
        "weak_classes": 30,
        "full_classes": 100,
    },
    "mammal": {
        "suffix": "mammal",
        "round0_count": 738,
        "weak_classes": 64,
        "full_classes": 246,
    },
}


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--dataset", required=True, choices=sorted(DATASET_CONFIG)
    )
    parser.add_argument("--variant", required=True, choices=[
        "no_t", "alpha0p0", "alpha0p1"
    ])
    parser.add_argument("--num_rounds", default=6, type=int)
    args = parser.parse_args()

    output = Path(args.output_dir)
    dataset_config = DATASET_CONFIG[args.dataset]
    suffix = dataset_config["suffix"]
    expected_human = dataset_config["round0_count"]
    round0_path = output / f"round0_full_{suffix}.npy"
    manifest_path = output / "run_manifest.json"
    metrics_path = output / "round_metrics.csv"
    log_path = output / "log.txt"
    for path in (round0_path, manifest_path, metrics_path, log_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing or empty required output: {path}")

    round0 = np.load(round0_path, allow_pickle=False)
    if len(round0) != expected_human or len(np.unique(round0)) != expected_human:
        raise ValueError(f"Invalid Round-0 indices: {round0_path}")

    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("method") != "ISOAL_VLM":
        raise ValueError("Manifest method is not ISOAL_VLM.")
    if manifest.get("variant") != args.variant:
        raise ValueError("Manifest variant mismatch.")
    action_space = manifest.get("action_space", {})
    if action_space.get("human_full_acquisition_after_round0") is not False:
        raise ValueError("Manifest does not disable Human-Full after Round 0.")

    with metrics_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if [int(row["round"]) for row in rows] != list(range(args.num_rounds)):
        raise ValueError("round_metrics.csv does not contain exactly Round 0..5.")
    for row in rows:
        if int(row["human_full_count"]) != expected_human:
            raise ValueError("Human-Full count changed after Round 0.")
    if int(rows[0]["weak_count"]) != 0 or int(rows[0]["vlm_full_count"]) != 0:
        raise ValueError("Round 0 contains VLM supervision.")

    checkpoints = output / "checkpoints"
    required_checkpoints = [
        checkpoints / f"round_{idx}_best.pt"
        for idx in range(1, args.num_rounds + 1)
    ] + [checkpoints / "latest.pt", checkpoints / "best_overall.pt"]
    for path in required_checkpoints:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing checkpoint: {path}")

    latest = load_checkpoint(checkpoints / "latest.pt")
    if latest.get("method") != "ISOAL_VLM" or latest.get("variant") != args.variant:
        raise ValueError("Latest checkpoint protocol mismatch.")
    if int(latest.get("round", -1)) != args.num_rounds:
        raise ValueError("Latest checkpoint does not represent the final round.")
    annotation_type = np.asarray(latest["annotation_type"])
    human_indices = np.where(annotation_type == 3)[0]
    if not np.array_equal(np.sort(human_indices), np.sort(round0)):
        raise ValueError("Latest checkpoint acquired Human-Full outside Round 0.")

    t_weak = output / f"transition_matrix_round0_{suffix}.npy"
    t_full = output / f"transition_matrix_full_round0_{suffix}.npy"
    if args.variant == "no_t":
        if t_weak.exists() or t_full.exists():
            raise ValueError("No-T output unexpectedly contains a transition matrix.")
    else:
        weak_size = dataset_config["weak_classes"]
        full_size = dataset_config["full_classes"]
        for path, shape in (
            (t_weak, (weak_size, weak_size)),
            (t_full, (full_size, full_size)),
        ):
            matrix = np.load(path, allow_pickle=False)
            if matrix.shape != shape or not np.all(np.isfinite(matrix)):
                raise ValueError(f"Invalid transition matrix: {path}")

    print(
        f"AUDIT PASS: ISOAL_VLM/{args.variant}/{args.dataset} at {output}; "
        f"rounds={args.num_rounds}, fixed Human-Full={expected_human}."
    )


if __name__ == "__main__":
    main()
