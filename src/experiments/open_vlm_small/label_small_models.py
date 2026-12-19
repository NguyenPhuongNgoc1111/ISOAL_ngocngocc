"""Isolated smaller-model CUB200 run; same labeling/scoring loop as the reviewed study."""

import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

import annotation_metadata
if os.environ.get("ICIP4_SOURCE_ROOT"):
    annotation_metadata.SRC = Path(os.environ["ICIP4_SOURCE_ROOT"]).expanduser().resolve()
from annotation_metadata import SRC, class_map, normalize
from multi_model_metadata import CLASS_FILES, DATASETS, LABEL_FILES, load_metadata, make_prompts
from small_model_adapters import Adapter, REGISTRY, prepare_image


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def atomic_npy(path, values):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, values)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def restore_arrays(output, dataset, size, names):
    arrays = {}
    for kind, filename in LABEL_FILES[dataset].items():
        path = output / filename
        values = np.load(path, allow_pickle=True) if path.exists() else np.full(size, None, dtype=object)
        if values.shape != (size,) or values.dtype != object:
            raise ValueError(f"Unexpected annotation array shape/dtype: {path}")
        vocabulary = set(names[kind])
        if any(value is not None and value != -1 and value not in vocabulary for value in values):
            raise ValueError(f"Noncanonical labels in annotation array: {path}")
        arrays[kind] = values
    return arrays


def summarize(arrays, rows, names):
    results = {}
    for kind, values in arrays.items():
        mapping = class_map(names[kind])
        total = available = correct = 0
        for index, value in enumerate(values):
            if value is None:
                continue
            predicted = mapping.get(normalize(value), -1)
            total += 1
            available += int(predicted >= 0)
            correct += int(predicted == rows[index][f"{kind}_gt_id"])
        results[kind] = {"total": total, "available": available, "correct": correct,
                         "accuracy_overall_percent": 100 * correct / total if total else None,
                         "accuracy_available_percent": 100 * correct / available if available else None}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=REGISTRY, required=True)
    parser.add_argument("--dataset", choices=("cub200",), default="cub200")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--label-root", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    spec = REGISTRY[args.model]
    rows, names, evidence = load_metadata(args.dataset, args.data_root, args.label_root)
    prompts = make_prompts(args.dataset, names, args.seed)
    control_root = SRC / "result/open_vlm/control/small_models_cub200_seed17"
    control = control_root / args.model / args.dataset / f"seed{args.seed}"
    output = SRC / "result/open_vlm" / args.model / args.dataset / f"seed{args.seed}"
    staged = json.loads((control_root / f"{args.model}_weights_ready.json").read_text())
    if (not staged.get("complete") or staged["repo"] != spec["repo"]
            or staged["revision"] != spec["revision"] or staged["shards"] != spec["shards"]):
        raise ValueError("Pinned checkpoint staging has not passed verification")
    snapshot = Path(staged["snapshot"])
    for shard in spec["shards"]:
        path = snapshot / shard["filename"]
        if not path.is_file() or path.stat().st_size != shard["size"]:
            raise ValueError("Pinned checkpoint shard is missing or incomplete")
    protocol = {"model": spec["repo"], "revision": spec["revision"], "dataset": args.dataset,
                "samples": len(rows), "seed": args.seed, "dtype": "bfloat16", "quantization": None,
                "max_new_tokens": 32, "do_sample": False, "batch_size": 1, "thinking": False,
                "separate_full_weak_requests": True, "data_evidence": evidence,
                "image_preprocessing": "224x224 BILINEAR JPEG, then the model's native image processor",
                "class_names": names, "prompts": prompts,
                "label_files": LABEL_FILES[args.dataset], "pending_label": None, "invalid_label": -1}
    if args.preflight:
        adapter = Adapter(args.model, snapshot, load_model=False)
        image = prepare_image(rows[0]["image_path"])
        print("PREFLIGHT_PASS " + json.dumps({"protocol": protocol, "output": str(output),
              "architecture_check": adapter.check_architecture(snapshot) if args.dataset == "cub200" else None,
              "inputs": {kind: adapter.inspect(image, prompt) for kind, prompt in prompts.items()}}), flush=True)
        return
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / "run.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = control / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != protocol:
            raise ValueError("Existing annotations use a different checkpoint, source ordering or protocol")
    else:
        if output.is_dir() and any(output.iterdir()):
            raise ValueError("Annotation arrays exist without their matching control protocol")
        atomic_json(manifest, protocol)
    output.mkdir(parents=True, exist_ok=True)
    arrays = restore_arrays(output, args.dataset, len(rows), names)
    for kind, filename in CLASS_FILES.get(args.dataset, {}).items():
        atomic_npy(output / filename, np.asarray(names[kind]))
    for kind, filename in LABEL_FILES[args.dataset].items():
        atomic_npy(output / filename, arrays[kind])
    started = time.monotonic()
    initial = sum(value is not None for values in arrays.values() for value in values)
    stats = summarize(arrays, rows, names)
    completed = sum(all(arrays[kind][index] is not None for kind in names) for index in range(len(rows)))

    def progress(status):
        results = {}
        for kind, counts in stats.items():
            total, available, correct = counts["total"], counts["available"], counts["correct"]
            results[kind] = {"total": total, "available": available, "correct": correct,
                             "accuracy_overall_percent": 100 * correct / total if total else None,
                             "accuracy_available_percent": 100 * correct / available if available else None}
        requests = sum(result["total"] for result in results.values())
        elapsed = time.monotonic() - started
        added = requests - initial
        record = {"status": status, "model": spec["repo"], "dataset": args.dataset,
                  "total_images": len(rows), "completed_images": completed,
                  "completed_requests": requests, "total_requests": 2 * len(rows), "results": results,
                  "session_elapsed_seconds": elapsed,
                  "eta_seconds": (2 * len(rows) - requests) * elapsed / added if added else None,
                  "updated_at": datetime.datetime.now().astimezone().isoformat()}
        atomic_json(control / "progress.json", record)
        print("PROGRESS " + json.dumps(record), flush=True)
        return record

    if initial == 2 * len(rows):
        result = progress("complete")
        result["completion_audit"] = "PASS: every source image has full and weak predictions"
        atomic_json(control / "summary.json", result)
        print("ALREADY_COMPLETE", args.model, args.dataset, flush=True)
        return
    import torch
    import transformers
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("An allocated CUDA GPU supporting BF16 is required")
    if torch.cuda.get_device_properties(0).total_memory < 72 * 2**30:
        raise RuntimeError("This protocol requires a full GPU with at least 72 GiB VRAM")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    progress("loading_model")
    adapter = Adapter(args.model, snapshot)
    runtime = {"torch": torch.__version__, "transformers": transformers.__version__,
               "gpu": torch.cuda.get_device_name(), "hostname": os.uname().nodename,
               "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in Path(__file__).parent.glob("*.py")}}
    atomic_json(control / "runtime.json", runtime)
    maps = {kind: class_map(values) for kind, values in names.items()}
    progress("predicting")
    try:
        for row in rows:
            index = row["train_index"]
            if all(arrays[kind][index] is not None for kind in names):
                continue
            image = prepare_image(row["image_path"])
            for kind in ("full", "weak"):
                if arrays[kind][index] is not None:
                    continue
                raw = adapter.predict(image, prompts[kind])
                predicted = maps[kind].get(normalize(raw), -1)
                arrays[kind][index] = names[kind][predicted] if predicted >= 0 else -1
                stats[kind]["total"] += 1
                stats[kind]["available"] += int(predicted >= 0)
                stats[kind]["correct"] += int(predicted == row[f"{kind}_gt_id"])
                if index == 0:
                    print("FIRST_PREDICTION", kind, repr(raw), "mapped_id", predicted, flush=True)
            completed += 1
            if (index + 1) % 100 == 0:
                for kind, filename in LABEL_FILES[args.dataset].items():
                    atomic_npy(output / filename, arrays[kind])
                progress("predicting")
    finally:
        for kind, filename in LABEL_FILES[args.dataset].items():
            atomic_npy(output / filename, arrays[kind])
    restored = restore_arrays(output, args.dataset, len(rows), names)
    if any(any(value is None for value in values) for values in restored.values()):
        raise RuntimeError("Completion audit failed: unprocessed labels remain")
    checked = summarize(restored, rows, names)
    for kind in names:
        if any(checked[kind][field] != stats[kind][field] for field in ("total", "available", "correct")):
            raise RuntimeError("Saved annotations disagree with the recorded accuracy counters")
    if any(path.suffix != ".npy" for path in output.iterdir()):
        raise RuntimeError("Unexpected non-NumPy file in the result folder")
    result = progress("complete")
    result.update(runtime, completion_audit="PASS: every source image has full and weak predictions",
                  peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
    atomic_json(control / "summary.json", result)
    print("ANNOTATION_COMPLETE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
