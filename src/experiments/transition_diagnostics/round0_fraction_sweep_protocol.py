"""Initialization adapter for paired per-full-class fraction experiments.

Only initialization, its provenance, and verification are adapted. The shared
training/acquisition implementation is left on disk unchanged.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def select_percent(labels_full, percent, seed=17):
    if isinstance(percent, bool) or not isinstance(percent, (int, np.integer)) or not 1 <= percent <= 100:
        raise ValueError("percent must be an integer in [1, 100].")
    labels = np.asarray(labels_full)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Full labels must be a one-dimensional integer array.")
    if len(labels) == 0 or np.any(labels < 0):
        raise ValueError("Full ground-truth labels must be present for every pool image.")
    rng = np.random.default_rng(seed)
    selected, counts = [], []
    for class_id in np.unique(labels):
        available = np.flatnonzero(labels == class_id)
        # Integer arithmetic avoids floating-point rounding at exact multiples.
        quota = (len(available) * int(percent) + 99) // 100
        selected.append(rng.choice(available, quota, replace=False))
        counts.append({"full_class": int(class_id), "pool_count": len(available),
                       "round0_count": quota})
    return np.concatenate(selected).astype(np.int64), counts


def validate_percent(indices, labels_full, percent, seed=17):
    indices = np.asarray(indices)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Round-0 indices must be a one-dimensional integer array.")
    if np.any(indices < 0) or np.any(indices >= len(labels_full)):
        raise ValueError("Round-0 indices are outside the AL training pool.")
    if len(indices) != len(np.unique(indices)):
        raise ValueError("Round-0 indices contain duplicates.")
    expected, _ = select_percent(labels_full, percent, seed)
    if not np.array_equal(indices, expected):
        raise ValueError("Round-0 indices differ from the seeded per-class percentage selection.")
    return indices


def estimate_selected_matrix(gt, pred, indices, classes):
    gt, pred = np.asarray(gt)[indices], np.asarray(pred)[indices]
    valid = (gt >= 0) & (pred >= 0)
    if np.any(gt[valid] >= classes) or np.any(pred[valid] >= classes):
        raise ValueError("Calibration label outside the class vocabulary.")
    counts = np.bincount(gt[valid] * classes + pred[valid],
                         minlength=classes * classes).reshape(classes, classes)
    denominator = counts.sum(axis=1, keepdims=True)
    matrix = np.divide(counts, denominator, out=np.zeros_like(counts, dtype=float),
                       where=denominator != 0)
    return matrix, int(valid.sum())


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def install_fraction_initialization(engine, plan, variant):
    """Adapt the verified shared runner in this process only."""
    expected_args = plan["variants"][variant]["args"]
    original_parse = engine.parse_option
    original_manifest = engine.write_run_manifest
    original_query = engine.query
    if engine.ROUND0_SAMPLES_PER_CLASS != 3:
        raise ValueError("The shared initialization API changed; review the adapter.")

    def parse_checked():
        args = original_parse()
        if vars(args) != expected_args:
            raise ValueError("Actual training arguments differ from the paired plan.")
        return args

    def initial_fraction(labels_full, k, seed, save_dir, index_filename):
        path = Path(save_dir) / index_filename
        if k is not None or seed != 17 or path.resolve() != Path(plan["initial_path"]).resolve():
            raise ValueError("Unexpected initialization request.")
        if file_sha256(path) != plan["initial_sha256"]:
            raise ValueError("Shared initial index file changed.")
        indices = validate_percent(np.load(path, allow_pickle=False), labels_full, plan["percent"], seed)
        print(f"Verified {plan['percent']}% per full class: {len(indices)}/{len(labels_full)} Human-Full; seed={seed}.")
        return indices

    def validate_fraction(indices, labels_full, samples_per_class):
        if samples_per_class is not None:
            raise ValueError("A fixed per-class quota must not be used in this protocol.")
        return validate_percent(indices, labels_full, plan["percent"], 17)

    def write_fraction_manifest(args, y_train, weak_name, weak_cost, initial_path):
        original_manifest(args, y_train, weak_name, weak_cost, initial_path)
        path = Path(args.output_dir) / "run_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["round0_selection"].update({
            "strategy": "fraction_per_full_class", "fraction": plan["fraction"],
            "percent": plan["percent"],
            "rounding": "ceil", "samples_per_class": None,
            "human_full_count": plan["initial_count"], "pool_count": plan["pool_count"],
            "per_class_counts": plan["per_class_counts"],
            "validation_excluded": True, "test_excluded": True,
        })
        manifest["transition_matrix_calibration"].update({
            "enabled": not args.no_transition_matrix,
            "calibration_samples": 0 if args.no_transition_matrix else plan["initial_count"],
        })
        manifest["initial_human_full_cost"] = plan["initial_count"]
        manifest["experiment_protocol"] = {
            "name": plan["protocol_name"], "plan_path": plan["plan_path"],
            "core_code_sha256": plan["core_code_sha256"],
            "protocol_code_sha256": plan["protocol_code_sha256"],
        }
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    def checked_query(*args, **kwargs):
        allocation = original_query(*args, **kwargs)
        if kwargs["round"] == 0:
            initial = np.load(plan["initial_path"], allow_pickle=False)
            expected = np.zeros(len(kwargs["y_train"]["full"]), dtype=int)
            expected[initial] = engine.ANNOTATION_HUMAN_FULL
            np.testing.assert_array_equal(allocation, expected)
            for kind in ("weak", "full"):
                matrix_path = Path(kwargs[f"transition_matrix_{kind}_path"])
                if kwargs["use_transition_matrix"]:
                    actual = np.load(matrix_path, allow_pickle=False)
                    reference = np.load(plan["matrices"][kind]["path"], allow_pickle=False)
                    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-15)
                elif matrix_path.exists():
                    raise ValueError("The no-T run unexpectedly created a transition matrix.")
            print("ROUND-0 ALLOCATION AND CALIBRATION AUDIT: PASS")
        return allocation

    engine.ROUND0_SAMPLES_PER_CLASS = None
    engine.parse_option = parse_checked
    setattr(engine, f"initial_{plan['dataset']}", initial_fraction)
    engine.validate_round0_indices = validate_fraction
    engine.write_run_manifest = write_fraction_manifest
    engine.query = checked_query
