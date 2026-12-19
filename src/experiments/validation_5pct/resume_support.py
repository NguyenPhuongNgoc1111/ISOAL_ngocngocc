"""Recover completed rounds and atomically store metrics without changing training."""
import csv
import io
import json
import os
from pathlib import Path
import shutil

import numpy as np

FIELDS = ("round", "val_accuracy", "test_accuracy", "weak_count", "vlm_full_count", "human_full_count")


def atomic_bytes(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".recovery_tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def atomic_copy(source, target):
    target = Path(target)
    temporary = target.with_name(target.name + ".recovery_tmp")
    with Path(source).open("rb") as src, temporary.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=8 * 1024**2)
        dst.flush()
        os.fsync(dst.fileno())
    temporary.replace(target)


def normalized(args):
    return {key: value for key, value in args.items() if key != "resume"}


def read_checkpoint(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False, mmap=True)


def checkpoint_row(checkpoint, plan, variant, boundary):
    expected = plan["variants"][variant]["args"]
    if normalized(checkpoint["args"]) != normalized(expected) or checkpoint["round"] != boundary:
        raise ValueError("A saved checkpoint has different settings or round numbering")
    rng = checkpoint.get("parallel_vcr_rng_state", {})
    if not {"python", "numpy", "torch_cpu", "torch_cuda"} <= set(rng):
        raise ValueError("Checkpoint lacks resumable Python/NumPy/PyTorch RNG state")
    allocation = np.asarray(checkpoint["annotation_type"])
    if (allocation.shape != (plan["pool_count"],) or not np.issubdtype(allocation.dtype, np.integer)
            or np.any(allocation < 0) or np.any(allocation > 3)):
        raise ValueError("Checkpoint annotation allocation is invalid")
    if boundary == 1:
        initial = np.load(plan["initial_path"], allow_pickle=False)
        expected_allocation = np.zeros(plan["pool_count"], dtype=int)
        expected_allocation[initial] = 3
        np.testing.assert_array_equal(allocation, expected_allocation)
    for kind in ("weak", "full"):
        actual = checkpoint[f"transition_matrix_{kind}"]
        if variant == "w_T":
            np.testing.assert_allclose(actual, np.load(plan["matrices"][kind]["path"], allow_pickle=False),
                                       rtol=0, atol=1e-15)
        elif actual is not None:
            raise ValueError("A no-T checkpoint contains a noise matrix")
    return dict(round=boundary - 1, val_accuracy=f"{float(checkpoint['val_acc']):.10f}",
                test_accuracy=f"{float(checkpoint['test_acc']):.10f}",
                weak_count=int((allocation == 1).sum()), vlm_full_count=int((allocation == 2).sum()),
                human_full_count=int((allocation == 3).sum()))


def recover_completed_rounds(plan, variant, control):
    """A round file is the committed boundary; interrupted temporary files are ignored."""
    output = Path(plan["variants"][variant]["output_dir"])
    if not output.exists() or not any(output.iterdir()):
        return dict(mode="fresh", completed_rounds=0, next_R=0)
    manifest_path = output / "run_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get("execution_backend", {}).get("name") != "parallel_vcr_4gpu_v1"
                or normalized(manifest["args"]) != normalized(plan["variants"][variant]["args"])
                or manifest.get("validation_split", {}).get("protocol") != plan["validation_protocol"]):
            raise ValueError("Existing output belongs to another backend or validation protocol")
    else:
        # A timeout during dataset loading can precede the first manifest/R0.
        reference = output / "parallel_reference_plan.json"
        if not reference.is_file() or list((output / "checkpoints").glob("*.pt")):
            raise ValueError("Unrecognized incomplete startup output")
        old = json.loads(reference.read_text())
        if (old["snapshot_root"] != plan["snapshot_root"]
                or normalized(old["variants"][variant]["args"]) != normalized(plan["variants"][variant]["args"])):
            raise ValueError("Interrupted startup used a different source or configuration")
        minimal = dict(args=plan["variants"][variant]["args"],
                       execution_backend={"name": "parallel_vcr_4gpu_v1"},
                       validation_split={"protocol": plan["validation_protocol"]})
        atomic_bytes(manifest_path, (json.dumps(minimal, indent=2) + "\n").encode())
    checkpoint_dir = output / "checkpoints"
    paths = sorted(checkpoint_dir.glob("round_*_best.pt"), key=lambda p: int(p.name.split("_")[1]))
    if [int(p.name.split("_")[1]) for p in paths] != list(range(1, len(paths) + 1)) or len(paths) > 6:
        raise ValueError("Saved round checkpoints are not a consecutive R0-R5 prefix")
    rows, best = [], None
    for boundary, path in enumerate(paths, 1):
        checkpoint = read_checkpoint(path)
        rows.append(checkpoint_row(checkpoint, plan, variant, boundary))
        if best is None or float(checkpoint["val_acc"]) >= best[0]:
            best = (float(checkpoint["val_acc"]), boundary, path)
        del checkpoint
    if paths:
        for target, source, boundary in ((checkpoint_dir / "latest.pt", paths[-1], len(paths)),
                                         (checkpoint_dir / "best_overall.pt", best[2], best[1])):
            existing = None
            if target.is_file():
                try:
                    value = read_checkpoint(target)
                    checkpoint_row(value, plan, variant, int(value["round"]))
                    existing = int(value["round"])
                    del value
                except Exception:
                    existing = None
            if existing != boundary:
                atomic_copy(source, target)
    elif (checkpoint_dir / "latest.pt").exists():
        raise ValueError("latest.pt exists without any committed round checkpoint")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    expected = buffer.getvalue().encode()
    metrics = output / "round_metrics.csv"
    if rows or metrics.exists():
        if not metrics.is_file() or metrics.read_bytes() != expected:
            if metrics.is_file():
                backups = Path(control) / "recovery_backups"
                backups.mkdir(parents=True, exist_ok=True)
                backup = backups / f"metrics_before_boundary_{len(rows)}_{len(list(backups.iterdir()))}.csv"
                atomic_copy(metrics, backup)
            atomic_bytes(metrics, expected)
    report = dict(mode="resume" if rows else "restart_unfinished_R0", completed_rounds=len(rows),
                  next_R=len(rows), resume_from="latest committed round", RNG_restored_by_backend=True,
                  cached_VCR_control=str(control), main_training_restarts_current_round=True)
    atomic_bytes(Path(control) / "resume_state.json", (json.dumps(report, indent=2) + "\n").encode())
    return report


def install_atomic_metrics(engine):
    original = engine.append_round_metrics

    def append(path, *args, **kwargs):
        path = Path(path)
        temporary = path.with_name(path.name + ".metrics_tmp")
        if path.exists():
            shutil.copyfile(path, temporary)
        elif temporary.exists():
            temporary.unlink()
        original(str(temporary), *args, **kwargs)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.replace(path)

    engine.append_round_metrics = append
