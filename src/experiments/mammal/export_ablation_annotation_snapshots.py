"""Stream audited annotation states for the seven Mammal B=100 ablations.

Read-only on the experiment host. Pipe stdout through tar to download the
small annotation arrays, manifests and metrics, without model weights/images.
"""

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


CONFIGS = (
    ("isoal", "ISOAL", "Human-Weak", False, False, False, True),
    ("vfvw_no_t", "VLM_full_VLM_weak/w_o_T/cost_1_50", "VLM-Weak", True, False, False, False),
    ("vfvw_t", "VLM_full_VLM_weak/w_T/alpha_0_0/cost_1_50", "VLM-Weak", True, True, True, False),
    ("hfvw_no_t", "Human_full_VLM_weak/w_o_T/cost_1_50", "VLM-Weak", False, False, False, True),
    ("hfvw_t", "Human_full_VLM_weak/w_T/alpha_0_0/cost_1_50", "VLM-Weak", False, True, False, True),
    ("ours_no_t", "Ours/w_o_T/cost_1_50", "VLM-Weak", True, False, False, True),
    ("ours_t", "Ours/w_T/alpha_0_0/cost_1_50", "VLM-Weak", True, True, True, True),
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_entry(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o644
    archive.addfile(info, io.BytesIO(data))


def array_bytes(**arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def snapshot(path):
    import torch

    try:
        saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        saved = torch.load(path, map_location="cpu", weights_only=False)
    annotations = np.asarray(saved["annotation_type"], dtype=np.int8).copy()
    info = {
        "round": int(saved["round"]), "args": saved["args"],
        "test_acc": float(saved["test_acc"]),
        "has_weak_t": saved.get("transition_matrix_weak") is not None,
        "has_full_t": saved.get("transition_matrix_full") is not None,
        "round0_sha256": saved.get("round0_sha256"),
    }
    del saved
    gc.collect()
    return annotations, info


def export(archive):
    src_dir = Path.cwd()
    if not (src_dir / "mammal.py").is_file():
        raise ValueError("Run from the ICIP_4/src directory.")
    sys.path.insert(0, str(src_dir))
    from loader import split_val_per_class
    from mammal import get_mammal_label_root, load_mammal_metadata

    data_root, train_df, _, full, weak_gt, weak_pred, full_pred, _, _ = load_mammal_metadata(True)
    train_idx, val_idx = split_val_per_class(full, n_val_per_class=2, seed=42)
    assert len(train_idx) == 68425 and len(val_idx) == 492
    full, weak_gt = full[train_idx], weak_gt[train_idx]
    weak_pred, full_pred = weak_pred[train_idx], full_pred[train_idx]
    label_root = get_mammal_label_root()
    hashes = {
        "weak": sha256(label_root / "predict_weak_labels_family.npy"),
        "full": sha256(label_root / "predict_full_label_species.npy"),
    }
    add_entry(archive, "pool_labels.npz", array_bytes(
        full_gt=full, weak_gt=weak_gt, weak_pred=weak_pred, full_pred=full_pred,
        pool_to_source_row=train_idx,
        species_names=np.load(label_root / "mammal_species_names.npy"),
        family_names=np.load(label_root / "mammal_family_names.npy"),
    ))
    rng = np.random.default_rng(17)
    expected_round0 = np.concatenate([
        rng.choice(np.flatnonzero(full == class_id), 3, replace=False)
        for class_id in np.unique(full)
    ])
    audit = {
        "dataset": "mammal", "budget": 100, "vlm_cost": 0.02,
        "human_weak_cost": 0.1, "human_full_cost": 1,
        "pool_size": 68425, "validation_size": 492,
        "round0_count": 738, "round0_selection_seed": 17, "split_seed": 42,
        "data_root": str(data_root), "label_sha256": hashes,
        "train_manifest_sha256": sha256(data_root / "train_manifest.csv"),
        "human_correctness": "Ground-truth simulation, not measured annotator accuracy.",
        "snapshot_definition": "Cumulative states at end of each completed round; not action history.",
        "configs": {},
    }
    for key, relative, weak_source, allow_full, use_tw, use_tf, allow_human in CONFIGS:
        audit["configs"][key] = {"weak_source": weak_source, "seeds": {}}
        for seed in range(3):
            output = src_dir / "result/B_100/mammal" / relative / f"seed{seed}"
            manifest_path = output / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            args = manifest["args"]
            assert args["dataset"] == "mammal" and args["budget"] == 100 and args["seed"] == seed
            vfvw = key.startswith("vfvw")
            if vfvw:
                assert manifest["variant"] == ("alpha0p0" if use_tw else "no_t")
                assert manifest["transition_matrices"]["enabled"] == use_tw
                if use_tw:
                    assert manifest["transition_matrices"]["alpha"] == 0.0
                assert np.isclose(args["cost_vlm"], 0.02)
                recorded_hashes = {
                    "weak": manifest["vlm_label_files"]["vlm_weak"]["sha256"],
                    "full": manifest["vlm_label_files"]["vlm_full"]["sha256"],
                }
                round0_info = manifest["round0"]
            else:
                assert args["no_vlm_labels"] == (key == "isoal")
                assert args["no_ai_full"] == (not allow_full)
                assert args["no_transition_matrix"] == (not use_tw)
                assert args.get("ai_full_to_weak_mode", "none") == "none"
                if use_tw:
                    assert args["transition_matrix_smoothing_alpha"] == 0.0
                weak_cost = args["cost_human_weak"] if key == "isoal" else args["cost_weak"]
                assert np.isclose(weak_cost, 0.1 if key == "isoal" else 0.02)
                recorded_hashes = {kind: manifest["label_files"][kind]["sha256"] for kind in hashes} if key != "isoal" else hashes
                round0_info = manifest["round0_selection"]
            assert recorded_hashes == hashes
            round0_path = output / "round0_full_mammal.npy"
            round0 = np.load(round0_path, allow_pickle=False)
            assert np.array_equal(round0, expected_round0)
            assert round0_info["sha256"] == sha256(round0_path)
            with (output / "round_metrics.csv").open(newline="") as handle:
                metrics = {int(row["round"]): row for row in csv.DictReader(handle)}
            assert sorted(metrics) == list(range(max(metrics) + 1))
            states = {}
            previous = None
            for round_id, row in sorted(metrics.items()):
                path = output / "checkpoints" / f"round_{round_id + 1}_best.pt"
                annotation, info = snapshot(path)
                assert annotation.shape == (68425,) and np.all(np.isin(annotation, [0, 1, 2, 3]))
                assert info["round"] == round_id + 1
                assert info["args"]["seed"] == seed and info["args"]["budget"] == 100
                assert np.isclose(info["test_acc"], float(row["test_accuracy"]))
                expected_tw = use_tw and not (vfvw and round_id == 0)
                expected_tf = use_tf and not (vfvw and round_id == 0)
                assert info["has_weak_t"] == expected_tw, (key, seed, round_id, "weak T")
                assert info["has_full_t"] == expected_tf, (key, seed, round_id, "full T")
                for kind, column in ((1, "weak_count"), (2, "vlm_full_count"), (3, "human_full_count")):
                    assert int(np.sum(annotation == kind)) == int(row[column])
                assert np.all(annotation[round0] == 3)
                if round_id == 0 or not allow_human:
                    assert np.array_equal(np.flatnonzero(annotation == 3), np.sort(round0))
                if not allow_full:
                    assert not np.any(annotation == 2)
                if weak_source == "VLM-Weak":
                    assert np.all(weak_pred[annotation == 1] != -1)
                assert np.all(full_pred[annotation == 2] != -1)
                if previous is not None:
                    assert np.all(annotation[previous == 3] == 3)
                    assert np.all(np.isin(annotation[previous == 2], [2, 3]))
                    assert np.all(np.isin(annotation[previous == 1], [1, 2, 3]))
                states[f"round{round_id}"] = annotation
                previous = annotation
            prefix = f"raw/{key}/seed{seed}"
            add_entry(archive, f"{prefix}/annotation_snapshots.npz", array_bytes(**states))
            add_entry(archive, f"{prefix}/run_manifest.json", manifest_path.read_bytes())
            add_entry(archive, f"{prefix}/round_metrics.csv", (output / "round_metrics.csv").read_bytes())
            audit["configs"][key]["seeds"][str(seed)] = {"completed_rounds": sorted(metrics), "all_checks_passed": True}
            print(f"PASS {key}/seed{seed}: rounds={sorted(metrics)}", file=sys.stderr, flush=True)
    add_entry(archive, "audit.json", json.dumps(audit, indent=2).encode())


if __name__ == "__main__":
    output_stream = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        with tarfile.open(fileobj=output_stream, mode="w|gz") as report_archive:
            export(report_archive)
