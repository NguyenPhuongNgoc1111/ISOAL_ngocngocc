"""Audit selected Mammal labels from existing VF+VW or Ours checkpoints.

Runs without loading images, allocating a GPU, or modifying experiment files.
With --archive-stdout it streams a gzip tar archive; diagnostics go to stderr.
Snapshots describe labels used at the end of each round, not the exact order
of acquisitions within a round.
"""

import argparse
import contextlib
import csv
import gc
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def csv_bytes(rows, fields):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue().encode("utf-8-sig")


def archive_entry(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    archive.addfile(info, io.BytesIO(data))


def load_annotation_snapshot(path):
    import torch

    try:
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=False, mmap=True
        )
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    annotation = np.asarray(checkpoint["annotation_type"], dtype=np.int8).copy()
    info = {
        "completed_rounds": int(checkpoint["round"]),
        "method": checkpoint.get("method"),
        "variant": checkpoint.get("variant"),
        "round0_sha256": checkpoint.get("round0_sha256"),
        "test_acc": float(checkpoint["test_acc"]),
        "args": checkpoint.get("args", {}),
        "has_weak_T": checkpoint.get("transition_matrix_weak") is not None,
        "has_full_T": checkpoint.get("transition_matrix_full") is not None,
    }
    del checkpoint
    gc.collect()
    return annotation, info


FIELDS = [
    "seed", "round", "annotation_type", "pool_index", "source_row_index",
    "image_id", "file_name", "image_path_on_bise",
    "ground_truth_label", "vlm_label", "correctness", "is_correct",
    "ground_truth_species", "vlm_species", "vlm_species_id",
    "vlm_full_correct", "ground_truth_family", "vlm_family", "vlm_family_id",
    "vlm_weak_correct", "vlm_full_mapped_family", "vlm_full_mapped_family_correct",
    "first_vlm_selected_round", "first_selected_as_this_type_round",
    "change_since_previous_round", "acquired_label", "previous_annotation_type",
    "previous_vlm_label", "previous_vlm_correct",
]

SUMMARY_FIELDS = [
    "seed", "round", "annotation_type", "selected_count", "correct_count",
    "incorrect_count", "accuracy_percent", "pool_accuracy_percent",
    "newly_selected_images", "upgraded_from_weak", "test_accuracy_percent",
    "upgraded_from_full", "round0_human_full_count", "human_full_total_count",
]


def export(args, archive):
    def write_entry(name, data):
        archive_entry(archive, args.archive_prefix + name, data)

    # Use the training implementation's exact label mapping and split order.
    src_dir = Path.cwd() if (Path.cwd() / "mammal.py").is_file() else Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(src_dir))
    from mammal import get_mammal_label_root, load_mammal_metadata
    from loader import split_val_per_class

    metadata = load_mammal_metadata(use_vlm_labels=True)
    data_root, train_df, _, full, weak_gt, weak_pred, full_pred, _, _ = metadata
    train_indices, val_indices = split_val_per_class(full, n_val_per_class=2, seed=42)
    source_rows = train_indices
    frame = train_df.iloc[train_indices].reset_index(drop=True)
    image_ids = frame["image_id"].astype(str).to_numpy()
    file_names = frame["file_name"].astype(str).to_numpy()
    full, weak_gt = full[train_indices], weak_gt[train_indices]
    weak_pred, full_pred = weak_pred[train_indices], full_pred[train_indices]
    assert len(full) == 68425 and len(val_indices) == 492
    label_root = get_mammal_label_root()
    species_names = np.load(label_root / "mammal_species_names.npy")
    family_names = np.load(label_root / "mammal_family_names.npy")
    raw_weak = np.load(label_root / "predict_weak_labels_family.npy", allow_pickle=True)[source_rows]
    raw_full = np.load(label_root / "predict_full_label_species.npy", allow_pickle=True)[source_rows]

    full_to_weak = np.full(len(species_names), -1, dtype=int)
    for fine, coarse in zip(full, weak_gt):
        if full_to_weak[fine] not in (-1, coarse):
            raise ValueError("A species maps to inconsistent family labels.")
        full_to_weak[fine] = coarse
    mapped_full = np.full(len(full), -1, dtype=int)
    valid_full = full_pred != -1
    mapped_full[valid_full] = full_to_weak[full_pred[valid_full]]

    label_hashes = {
        "vlm_weak": sha256_file(label_root / "predict_weak_labels_family.npy"),
        "vlm_full": sha256_file(label_root / "predict_full_label_species.npy"),
    }
    pool_acc = {
        1: 100.0 * np.mean(weak_pred[weak_pred != -1] == weak_gt[weak_pred != -1]),
        2: 100.0 * np.mean(full_pred[valid_full] == full[valid_full]),
        3: 100.0,
    }
    summaries = []
    audit = {
        "dataset": "mammal",
        "method": "VLM_full_VLM_weak" if args.method == "vfvw" else "Ours",
        "variant": args.variant,
        "budget_per_round": 100, "vlm_cost": 0.02,
        "pool_size": len(full), "validation_size": len(val_indices),
        "split_seed": 42, "data_root": str(data_root),
        "label_hashes": label_hashes, "seeds": {},
        "interpretation": (
            "Each CSV is a cumulative end-of-round snapshot. Human-Full Round 0 "
            "is excluded; additional Human-Full acquisitions are included for Ours. "
            "Human labels equal ground truth by simulation, so their 100% correctness "
            "is not a measured human annotation accuracy. "
            "Correctness compares the acquired label with ground "
            "truth at its granularity. The extra full/weak correctness columns "
            "are for inspection and do not mean both labels were acquired. "
            "Within-round acquisition order and superseded within-round weak "
            "actions cannot be reconstructed from checkpoints."
        ),
    }

    for seed in args.seeds:
        output = args.run_root / f"seed{seed}"
        manifest = json.loads((output / "run_manifest.json").read_text())
        config = manifest["args"]
        if args.method == "vfvw":
            assert args.variant == "no_t"
            assert manifest["variant"] == "no_t" and manifest["dataset"] == "mammal"
            assert manifest["seed"] == seed
            assert manifest["budget_per_acquisition_round"] == 100
            assert not manifest["transition_matrices"]["enabled"]
            stored_hashes = {key: manifest["vlm_label_files"][key]["sha256"] for key in label_hashes}
            round0_info = manifest["round0"]
        else:
            assert config["dataset"] == "mammal" and config["seed"] == seed
            assert config["budget"] == 100
            assert not config["no_vlm_labels"] and not config["no_ai_full"]
            assert config["ai_full_to_weak_mode"] == "none"
            assert config["no_transition_matrix"] == (args.variant == "no_t")
            if args.variant == "alpha0p0":
                assert np.isclose(config["transition_matrix_smoothing_alpha"], 0.0)
            stored_hashes = {
                "vlm_weak": manifest["label_files"]["weak"]["sha256"],
                "vlm_full": manifest["label_files"]["full"]["sha256"],
            }
            round0_info = manifest["round0_selection"]
        for key, digest in label_hashes.items():
            if stored_hashes[key] != digest:
                raise ValueError(f"{seed}: current label file differs from the run: {key}")
        for key in ("vlm_weak", "vlm_full"):
            assert np.isclose(manifest["annotation_costs"][key], 0.02)

        round0_path = output / "round0_full_mammal.npy"
        round0 = np.load(round0_path, allow_pickle=False)
        round0_hash = sha256_file(round0_path)
        assert round0_hash == round0_info["sha256"]
        assert len(round0) == 738 and len(np.unique(round0)) == 738
        assert np.array_equal(np.bincount(full[round0], minlength=246), np.full(246, 3))
        rng = np.random.default_rng(17)
        expected_initial = np.concatenate([
            rng.choice(np.flatnonzero(full == class_id), 3, replace=False)
            for class_id in np.unique(full)
        ])
        assert np.array_equal(round0, expected_initial), "Unexpected Round-0 selection"
        with (output / "round_metrics.csv").open(newline="") as handle:
            metrics = {int(row["round"]): row for row in csv.DictReader(handle)}

        previous = np.zeros(len(full), dtype=np.int8)
        initial_mask = np.zeros(len(full), dtype=bool)
        initial_mask[round0] = True
        first_vlm = np.full(len(full), -1, dtype=int)
        first_type = {kind: np.full(len(full), -1, dtype=int) for kind in (1, 2, 3)}
        saved_snapshots = {}
        round_audits = []
        for round_id in sorted(metrics):
            checkpoint_path = output / "checkpoints" / f"round_{round_id + 1}_best.pt"
            annotation, info = load_annotation_snapshot(checkpoint_path)
            assert annotation.shape == (len(full),)
            assert np.all(np.isin(annotation, [0, 1, 2, 3]))
            assert info["completed_rounds"] == round_id + 1
            if args.method == "vfvw":
                assert info["variant"] == "no_t" and info["method"] == "ISOAL_VLM"
                assert info["round0_sha256"] == round0_hash
            assert info["args"]["seed"] == seed
            assert info["args"]["dataset"] == "mammal" and info["args"]["budget"] == 100
            if args.variant == "no_t":
                assert not info["has_weak_T"] and not info["has_full_T"]
            else:
                assert info["has_weak_T"] and info["has_full_T"]
            assert np.isclose(info["test_acc"], float(metrics[round_id]["test_accuracy"]))
            assert np.all(annotation[round0] == 3)
            if args.method == "vfvw" or round_id == 0:
                assert np.array_equal(np.flatnonzero(annotation == 3), np.sort(round0))
            for kind, column in ((1, "weak_count"), (2, "vlm_full_count"), (3, "human_full_count")):
                assert int(np.sum(annotation == kind)) == int(metrics[round_id][column])
            if round_id == 0:
                assert not np.any(np.isin(annotation, [1, 2]))
            else:
                assert not np.any((previous == 1) & ~np.isin(annotation, [1, 2, 3]))
                assert not np.any((previous == 2) & ~np.isin(annotation, [2, 3]))
                assert not np.any((previous == 3) & (annotation != 3))

            selected = np.isin(annotation, [1, 2, 3]) & ~initial_mask
            first_vlm[np.isin(annotation, [1, 2]) & (first_vlm == -1)] = round_id
            for kind in (1, 2, 3):
                first_type[kind][(annotation == kind) & (first_type[kind] == -1)] = round_id
            rows = []
            for index in np.flatnonzero(selected):
                kind = int(annotation[index])
                predicted = {1: weak_pred, 2: full_pred, 3: full}[kind][index]
                ground_truth = weak_gt[index] if kind == 1 else full[index]
                assert predicted != -1, "Selected VLM label is unavailable"
                correct = bool(predicted == ground_truth)
                predicted_name = family_names[predicted] if kind == 1 else species_names[predicted]
                gt_name = family_names[ground_truth] if kind == 1 else species_names[ground_truth]
                weak_correct = bool(weak_pred[index] == weak_gt[index]) if weak_pred[index] != -1 else ""
                full_correct = bool(full_pred[index] == full[index]) if full_pred[index] != -1 else ""
                mapped_correct = bool(mapped_full[index] == weak_gt[index]) if mapped_full[index] != -1 else ""
                change = "unchanged"
                if previous[index] == 0:
                    change = "newly_observed"
                elif previous[index] == 1 and kind == 2:
                    change = "upgraded_weak_to_full"
                elif previous[index] == 1 and kind == 3:
                    change = "upgraded_weak_to_human"
                elif previous[index] == 2 and kind == 3:
                    change = "upgraded_full_to_human"
                previous_kind = int(previous[index])
                previous_label = ""
                previous_correct = ""
                if previous_kind == 1:
                    previous_label = str(raw_weak[index])
                    previous_correct = weak_correct
                elif previous_kind == 2:
                    previous_label = str(raw_full[index])
                    previous_correct = full_correct
                rows.append({
                    "seed": seed, "round": round_id,
                    "annotation_type": {1: "VLM-Weak", 2: "VLM-Full", 3: "Human-Full"}[kind],
                    "pool_index": int(index), "source_row_index": int(source_rows[index]),
                    "image_id": str(image_ids[index]),
                    "file_name": str(file_names[index]),
                    "image_path_on_bise": str(data_root / str(file_names[index])),
                    "ground_truth_label": str(gt_name),
                    "vlm_label": str(predicted_name) if kind in (1, 2) else "",
                    "correctness": "correct" if correct else "incorrect", "is_correct": correct,
                    "ground_truth_species": str(species_names[full[index]]),
                    "vlm_species": str(raw_full[index]), "vlm_species_id": int(full_pred[index]),
                    "vlm_full_correct": full_correct,
                    "ground_truth_family": str(family_names[weak_gt[index]]),
                    "vlm_family": str(raw_weak[index]), "vlm_family_id": int(weak_pred[index]),
                    "vlm_weak_correct": weak_correct,
                    "vlm_full_mapped_family": str(family_names[mapped_full[index]]) if mapped_full[index] != -1 else "",
                    "vlm_full_mapped_family_correct": mapped_correct,
                    "first_vlm_selected_round": int(first_vlm[index]),
                    "first_selected_as_this_type_round": int(first_type[kind][index]),
                    "change_since_previous_round": change,
                    "acquired_label": str(predicted_name),
                    "previous_annotation_type": {0: "Unlabeled", 1: "VLM-Weak", 2: "VLM-Full", 3: "Human-Full"}[previous_kind],
                    "previous_vlm_label": previous_label,
                    "previous_vlm_correct": previous_correct,
                })
            if round_id > 0:
                write_entry(f"seed{seed}/round{round_id}_selected_labels.csv", csv_bytes(rows, FIELDS))

            for kind, kind_name, predictions, truths in (
                (1, "VLM-Weak", weak_pred, weak_gt),
                (2, "VLM-Full", full_pred, full),
                *(([(3, "Human-Full", full, full)]) if args.method == "ours" else []),
            ):
                mask = (annotation == kind) & ~initial_mask
                count = int(mask.sum())
                correct_count = int(np.sum(predictions[mask] == truths[mask]))
                entry = {
                    "seed": seed, "round": round_id, "annotation_type": kind_name,
                    "selected_count": count, "correct_count": correct_count,
                    "incorrect_count": count - correct_count,
                    "accuracy_percent": round(100.0 * correct_count / count, 6) if count else "",
                    "pool_accuracy_percent": round(float(pool_acc[kind]), 6),
                    "newly_selected_images": int(np.sum(mask & (previous == 0))),
                    "upgraded_from_weak": int(np.sum(mask & (previous == 1))) if kind == 2 else 0,
                    "test_accuracy_percent": float(metrics[round_id]["test_accuracy"]),
                    "upgraded_from_full": int(np.sum(mask & (previous == 2))) if kind == 3 else 0,
                    "round0_human_full_count": len(round0),
                    "human_full_total_count": int(np.sum(annotation == 3)),
                }
                if kind == 3:
                    entry["upgraded_from_weak"] = int(np.sum(mask & (previous == 1)))
                summaries.append(entry)
                print(json.dumps(entry), file=sys.stderr, flush=True)
            round_audits.append({"round": round_id, "checkpoint": str(checkpoint_path), "counts_match_metrics": True})
            saved_snapshots[f"round{round_id}"] = annotation
            previous = annotation
        buffer = io.BytesIO()
        np.savez_compressed(buffer, pool_to_source_row=source_rows, **saved_snapshots)
        write_entry(f"seed{seed}/annotation_snapshots.npz", buffer.getvalue())
        write_entry(f"seed{seed}/run_manifest.json", (output / "run_manifest.json").read_bytes())
        write_entry(f"seed{seed}/round_metrics.csv", (output / "round_metrics.csv").read_bytes())
        audit["seeds"][str(seed)] = {"round0_seed": 17, "round0_sha256": round0_hash, "rounds": round_audits}

    write_entry("summary_by_seed_round.csv", csv_bytes(summaries, SUMMARY_FIELDS))
    write_entry("audit.json", json.dumps(audit, indent=2).encode())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--method", choices=["vfvw", "ours"], default="vfvw")
    parser.add_argument("--variant", choices=["no_t", "alpha0p0", "both"], default="no_t")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--archive-stdout", action="store_true", required=True)
    args = parser.parse_args()
    if args.method == "vfvw" and args.variant != "no_t":
        parser.error("VF+VW export currently supports the no_t variant only")
    if args.variant == "both" and args.run_root is not None:
        parser.error("Do not supply --run-root when exporting both Ours variants")
    variant_list = ["no_t", "alpha0p0"] if args.variant == "both" else [args.variant]
    explicit_root = args.run_root
    binary_output = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        with tarfile.open(fileobj=binary_output, mode="w|gz") as archive:
            for variant in variant_list:
                args.variant = variant
                branch = "w_o_T" if variant == "no_t" else "w_T/alpha_0_0"
                args.archive_prefix = branch + "/" if len(variant_list) > 1 else ""
                method_dir = "Ours" if args.method == "ours" else "VLM_full_VLM_weak"
                args.run_root = explicit_root or Path("result/B_100/mammal") / method_dir / branch / "cost_1_50"
                export(args, archive)


if __name__ == "__main__":
    main()
