"""Independent full/weak Qwen3-VL annotations for complete source-train pools."""

import argparse
import csv
import datetime
import fcntl
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import time

import numpy as np

from annotation_metadata import MODEL, REVISION, SRC, EXPECTED, class_map, load_metadata, make_prompts, normalize


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def encode_image(path):
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        output = BytesIO()
        image.save(output, format="JPEG")
    return output.getvalue()


def read_records(path, rows, names, repair_tail=False):
    if not path.exists():
        return [], set()
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        if not repair_tail:
            raise ValueError("An incomplete final prediction record is present.")
        prefix, _, tail = data.rpartition(b"\n")
        try:
            json.loads(tail)
        except (ValueError, UnicodeDecodeError):
            data = prefix + b"\n" if prefix else b""
        else:
            data += b"\n"
        with path.open("r+b") as stream:
            stream.write(data)
            stream.truncate()
    maps = {kind: class_map(values) for kind, values in names.items()}
    records, seen = [], set()
    for line in data.splitlines():
        record = json.loads(line)
        index, kind = record["train_index"], record["label_type"]
        if kind not in names or not 0 <= index < len(rows):
            raise ValueError("Invalid prediction index or granularity.")
        row = rows[index]
        predicted = maps[kind].get(normalize(record["prediction"]), -1)
        key = (index, kind)
        if (key in seen or record["image_id"] != row["image_id"] or record["file_name"] != row["file_name"]
                or record["ground_truth_id"] != row[f"{kind}_gt_id"] or record["ground_truth"] != row[f"{kind}_gt"]
                or record["predicted_id"] != predicted or record["correct"] != (predicted == row[f"{kind}_gt_id"])):
            raise ValueError("Duplicated or inconsistent stored prediction.")
        seen.add(key)
        records.append(record)
    return records, seen


def export_labels(output, dataset, records, rows, names):
    legacy_names = {"aircraft": ("air_predicted_full_labels.npy", "air_predicted_weak_labels.npy"),
                    "mammal": ("predict_full_label_species.npy", "predict_weak_labels_family.npy"),
                    "insect_mini": ("predict_full_label_family.npy", "predict_weak_labels_order.npy")}
    for kind, legacy in zip(("full", "weak"), legacy_names[dataset]):
        ids = np.full(len(rows), -1, dtype=np.int64)
        labels = np.full(len(rows), -1, dtype=object)
        for record in records:
            if record["label_type"] == kind:
                index, predicted = record["train_index"], record["predicted_id"]
                ids[index] = predicted
                if predicted >= 0:
                    labels[index] = names[kind][predicted]
        np.save(output / f"{kind}_pred_ids.npy", ids)
        np.save(output / legacy, labels)
        np.save(output / f"{kind}_class_names.npy", np.asarray(names[kind]))
        np.save(output / f"{kind}_gt_ids.npy", np.asarray([row[f"{kind}_gt_id"] for row in rows]))
        if dataset in ("mammal", "insect_mini"):
            aliases = {"mammal": {"full": "mammal_species_names.npy", "weak": "mammal_family_names.npy"},
                       "insect_mini": {"full": "insect_family_names.npy", "weak": "insect_order_names.npy"}}
            np.save(output / aliases[dataset][kind], np.asarray(names[kind]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=EXPECTED, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--label-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    rows, names, evidence = load_metadata(args.dataset, args.data_root, args.label_root)
    prompts = make_prompts(args.dataset, names, args.seed)
    output = (args.output or SRC / "result/open_vlm/qwen3_vl_8b" / args.dataset / f"seed{args.seed}").resolve()
    protocol = {"model": MODEL, "revision": REVISION, "dataset": args.dataset,
                "split": "official_trainval" if args.dataset == "aircraft" else "official_train",
                "samples": len(rows), "full_classes": len(names["full"]), "weak_classes": len(names["weak"]),
                "seed": args.seed, "dtype": "bfloat16", "quantization": None, "batch_size": 1,
                "do_sample": False, "max_new_tokens": 32, "attention": "sdpa", "separate_full_weak_requests": True,
                "image_preprocessing": "224x224 BILINEAR JPEG; native processor",
                "prompt_sha256": {kind: hashlib.sha256(prompt.encode()).hexdigest() for kind, prompt in prompts.items()},
                "data_evidence": evidence}
    if args.preflight:
        print("PREFLIGHT_PASS " + json.dumps({"protocol": protocol, "output": str(output)}), flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = output / "manifest.json"
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text())["protocol"] != protocol:
            raise ValueError("Existing run requires --resume and an identical protocol.")
    elif (output / "predictions.jsonl").exists():
        raise ValueError("Prediction file exists without a manifest.")
    else:
        atomic_json(manifest, {"protocol": protocol, "prompts": prompts, "class_names": names,
                              "created_at": datetime.datetime.now().astimezone().isoformat(),
                              "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                                for path in (Path(__file__), Path(__file__).with_name("annotation_metadata.py"))}})
        with (output / "image_manifest.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    records, seen = read_records(output / "predictions.jsonl", rows, names, args.resume)
    initial = len(records)
    stats = {kind: {"total": 0, "available": 0, "correct": 0} for kind in names}

    def count(record):
        state = stats[record["label_type"]]
        state["total"] += 1
        state["available"] += int(record["predicted_id"] >= 0)
        state["correct"] += int(record["correct"])

    for record in records:
        count(record)
    completed = sum(all((index, kind) in seen for kind in names) for index in range(len(rows)))
    started = time.monotonic()

    def progress(status):
        elapsed = time.monotonic() - started
        added = len(records) - initial
        results = {}
        for kind, values in stats.items():
            total, available, correct = values["total"], values["available"], values["correct"]
            results[kind] = dict(values, accuracy_overall_percent=100 * correct / total if total else None,
                                 coverage_percent=100 * available / total if total else None,
                                 accuracy_available_percent=100 * correct / available if available else None)
        value = {"status": status, "model": MODEL, "dataset": args.dataset, "total_images": len(rows),
                 "completed_images": completed, "completed_requests": len(records), "total_requests": 2 * len(rows),
                 "results": results, "session_elapsed_seconds": elapsed,
                 "eta_seconds": (2 * len(rows) - len(records)) * elapsed / added if added else None,
                 "updated_at": datetime.datetime.now().astimezone().isoformat()}
        atomic_json(output / "progress.json", value)
        print("PROGRESS " + json.dumps(value), flush=True)
        return value

    progress("loading_model")
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("An allocated CUDA GPU supporting BF16 is required.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", use_safetensors=True, local_files_only=True).eval()
    torch.cuda.reset_peak_memory_stats()
    runtime = {"torch": torch.__version__, "torchvision": __import__("torchvision").__version__,
               "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
               "hostname": os.uname().nodename}
    atomic_json(output / "runtime.json", runtime)
    rendered = {kind: processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
        tokenize=False, add_generation_prompt=True) for kind, prompt in prompts.items()}
    maps = {kind: class_map(values) for kind, values in names.items()}
    progress("predicting")
    csv_path = output / "predictions.csv"
    fields = ["image_id", "train_index", "file_name", "label_type", "ground_truth", "ground_truth_id",
              "prediction", "predicted_id", "correct", "seconds"]
    with csv_path.open("w", newline="") as csv_stream, (output / "predictions.jsonl").open("a") as json_stream:
        writer = csv.DictWriter(csv_stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
        csv_stream.flush()
        for row in rows:
            if all((row["train_index"], kind) in seen for kind in names):
                continue
            image = Image.open(BytesIO(encode_image(row["image_path"]))).convert("RGB")
            for kind in ("full", "weak"):
                key = (row["train_index"], kind)
                if key in seen:
                    continue
                inputs = processor(text=[rendered[kind]], images=[image], return_tensors="pt").to(model.device)
                begin = time.monotonic()
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=32, do_sample=False)
                raw = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
                predicted = maps[kind].get(normalize(raw), -1)
                record = {"image_id": row["image_id"], "train_index": row["train_index"], "file_name": row["file_name"],
                          "label_type": kind, "ground_truth": row[f"{kind}_gt"], "ground_truth_id": row[f"{kind}_gt_id"],
                          "prediction": raw, "predicted_id": predicted, "correct": predicted == row[f"{kind}_gt_id"],
                          "seconds": time.monotonic() - begin}
                json_stream.write(json.dumps(record) + "\n")
                json_stream.flush()
                writer.writerow(record)
                csv_stream.flush()
                records.append(record)
                seen.add(key)
                count(record)
            completed += 1
            if completed % 100 == 0:
                os.fsync(json_stream.fileno())
                progress("predicting")
        os.fsync(json_stream.fileno())
    audited, keys = read_records(output / "predictions.jsonl", rows, names)
    if len(keys) != 2 * len(rows):
        raise RuntimeError("Completion audit failed: missing full/weak predictions.")
    export_labels(output, args.dataset, audited, rows, names)
    result = progress("complete")
    result.update(runtime)
    result.update({"completion_audit": "PASS: one full and one weak prediction for every source-train image",
                   "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30})
    atomic_json(output / "summary.json", result)
    print("QWEN3_DATASET_COMPLETE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
