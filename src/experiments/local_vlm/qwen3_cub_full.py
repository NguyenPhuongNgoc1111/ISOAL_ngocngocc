"""Label all 5,994 CUB200 source-train images, with durable resumable predictions."""

import argparse
import csv
import datetime
import fcntl
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from qwen3_cub_smoke import MODEL, REVISION, SRC, normalize, summarize


def load_metadata():
    root = SRC / "dataset/cub/CUB_200_2011"

    def pairs(name):
        return [(int(line.split(" ", 1)[0]), line.strip().split(" ", 1)[1])
                for line in (root / name).read_text().splitlines() if line.strip()]

    images = pairs("images.txt")
    labels = {key: int(value) - 1 for key, value in pairs("image_class_labels.txt")}
    splits = {key: int(value) for key, value in pairs("train_test_split.txt")}
    classes = dict(pairs("classes.txt"))
    names = {
        "full": [classes[key].split(".", 1)[1].replace("_", " ") for key in sorted(classes)],
        "weak": list(dict.fromkeys(path.split("/")[0].split(".", 1)[1].split("_")[-1]
                                   for _, path in images)),
    }
    weak_ids = {name: index for index, name in enumerate(names["weak"])}
    rows = []
    for image_id, relative in images:
        if splits[image_id] != 1:
            continue
        folder = relative.split("/")[0]
        full = labels[image_id]
        weak = weak_ids[folder.split(".", 1)[1].split("_")[-1]]
        path = root / "images" / relative
        if int(folder.split(".", 1)[0]) - 1 != full or not path.is_file():
            raise ValueError(f"Invalid CUB200 metadata/image: {image_id}")
        rows.append({"train_index": len(rows), "image_id": image_id, "image_path": str(path),
                     "full_gt_id": full, "weak_gt_id": weak,
                     "full_gt": names["full"][full], "weak_gt": names["weak"][weak]})
    if (len(rows), len(names["full"]), len(names["weak"])) != (5994, 200, 70):
        raise ValueError("Unexpected CUB200 source-train counts.")
    for values in names.values():
        if len(set(map(normalize, values))) != len(values):
            raise ValueError("Class-name normalization is ambiguous.")
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in ("images.txt", "image_class_labels.txt", "train_test_split.txt", "classes.txt")}
    return rows, names, hashes


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_predictions(path, rows, names, repair_tail=False):
    if not path.exists():
        return [], set()
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        if not repair_tail:
            raise ValueError("Prediction file has an incomplete final record.")
        prefix, _, tail = raw.rpartition(b"\n")
        try:
            json.loads(tail)
        except (ValueError, UnicodeDecodeError):
            raw = prefix + b"\n" if prefix else b""
        else:
            raw += b"\n"
        with path.open("r+b") as stream:
            stream.write(raw)
            stream.truncate()
    records, seen = [], set()
    canonical = {kind: {normalize(name): index for index, name in enumerate(values)}
                 for kind, values in names.items()}
    for line in raw.splitlines():
        record = json.loads(line)
        kind, index = record["label_type"], record["train_index"]
        if kind not in names or not 0 <= index < len(rows):
            raise ValueError("Prediction references an invalid image or label type.")
        row = rows[index]
        predicted = canonical[kind].get(normalize(record["prediction"]), -1)
        key = (index, kind)
        if (key in seen or record["image_id"] != row["image_id"]
                or record["ground_truth_id"] != row[f"{kind}_gt_id"]
                or record["ground_truth"] != row[f"{kind}_gt"]
                or record["predicted_id"] != predicted
                or record["correct"] != (predicted == row[f"{kind}_gt_id"])):
            raise ValueError("Existing prediction is duplicated or disagrees with the protocol.")
        records.append(record)
        seen.add(key)
    return records, seen


def export_results(output, records, names, rows):
    with (output / "predictions.csv.tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda row: (row["train_index"], row["label_type"])))
    (output / "predictions.csv.tmp").replace(output / "predictions.csv")
    for kind in ("full", "weak"):
        ids = np.full(len(rows), -1, dtype=np.int64)
        labels = np.full(len(rows), -1, dtype=object)
        for row in records:
            if row["label_type"] == kind:
                ids[row["train_index"]] = row["predicted_id"]
                if row["predicted_id"] >= 0:
                    labels[row["train_index"]] = names[kind][row["predicted_id"]]
        np.save(output / f"{kind}_pred_ids.npy", ids)
        np.save(output / f"cub_predicted_{kind}_labels.npy", labels)
        np.save(output / f"{kind}_class_names.npy", np.asarray(names[kind]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path,
                        default=SRC / "result/local_vlm/qwen3_vl_8b/cub200/seed17")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    rows, names, metadata_hashes = load_metadata()
    sys.path.insert(0, str(SRC))
    from vlm_labeler import build_prompt, encode_image
    prompts = {kind: build_prompt("cub200", kind, values) + f"\n[Seed: {args.seed}]"
               for kind, values in names.items()}
    protocol = {
        "model": MODEL, "revision": REVISION, "dataset": "cub200", "split": "official_train",
        "samples": len(rows), "full_classes": 200, "weak_classes": 70, "seed": args.seed,
        "dtype": "bfloat16", "quantization": None, "do_sample": False, "batch_size": 1,
        "max_new_tokens": 32, "attention": "sdpa", "separate_full_weak_requests": True,
        "image_preprocessing": "224x224 BILINEAR JPEG via vlm_labeler.encode_image; native processor",
        "metadata_sha256": metadata_hashes,
        "prompt_sha256": {kind: hashlib.sha256(prompt.encode()).hexdigest()
                          for kind, prompt in prompts.items()},
        "row_order_sha256": hashlib.sha256(json.dumps(
            [(row["train_index"], row["image_id"]) for row in rows]).encode()).hexdigest(),
    }
    if args.validate_only:
        print("METADATA_VALIDATION_PASS " + json.dumps(protocol), flush=True)
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if not args.resume or json.loads(manifest_path.read_text())["protocol"] != protocol:
            raise ValueError("Existing run requires --resume and an identical protocol.")
    else:
        if (output / "predictions.jsonl").exists():
            raise ValueError("Predictions exist without a protocol manifest.")
        atomic_json(manifest_path, {"protocol": protocol, "prompts": prompts, "class_names": names,
                                   "created_at": datetime.datetime.now().astimezone().isoformat()})
        with (output / "image_manifest.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    records, seen = read_predictions(output / "predictions.jsonl", rows, names, args.resume)
    initial_count = len(records)
    started = time.monotonic()

    def progress(status):
        new_count = len(records) - initial_count
        elapsed = time.monotonic() - started
        remaining = 2 * len(rows) - len(records)
        result = {"status": status, "model": MODEL, "dataset": "cub200", "split": "official_train",
                  "total_images": len(rows), "completed_requests": len(records),
                  "total_requests": 2 * len(rows),
                  "completed_images": sum((index, "full") in seen and (index, "weak") in seen
                                          for index in range(len(rows))),
                  "results": summarize(records), "session_elapsed_seconds": elapsed,
                  "eta_seconds": remaining * elapsed / new_count if new_count else None,
                  "updated_at": datetime.datetime.now().astimezone().isoformat()}
        atomic_json(output / "progress.json", result)
        print("PROGRESS " + json.dumps(result), flush=True)
        return result

    progress("loading_model")
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", use_safetensors=True, local_files_only=True).eval()
    torch.cuda.reset_peak_memory_stats()
    canonical = {kind: {normalize(name): index for index, name in enumerate(values)}
                 for kind, values in names.items()}
    rendered = {kind: processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
        tokenize=False, add_generation_prompt=True) for kind, prompt in prompts.items()}
    progress("predicting")
    with (output / "predictions.jsonl").open("a") as stream:
        for row in rows:
            if all((row["train_index"], kind) in seen for kind in names):
                continue
            image = Image.open(BytesIO(encode_image(row["image_path"], 224))).convert("RGB")
            for kind in ("full", "weak"):
                key = (row["train_index"], kind)
                if key in seen:
                    continue
                inputs = processor(text=[rendered[kind]], images=[image], return_tensors="pt").to(model.device)
                begin = time.monotonic()
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=32, do_sample=False)
                raw = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                             skip_special_tokens=True)[0].strip()
                predicted = canonical[kind].get(normalize(raw), -1)
                record = {"image_id": row["image_id"], "train_index": row["train_index"],
                          "label_type": kind, "ground_truth": row[f"{kind}_gt"],
                          "ground_truth_id": row[f"{kind}_gt_id"], "prediction": raw,
                          "predicted_id": predicted, "correct": predicted == row[f"{kind}_gt_id"],
                          "seconds": time.monotonic() - begin}
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                records.append(record)
                seen.add(key)
            if (row["train_index"] + 1) % 25 == 0:
                os.fsync(stream.fileno())
                progress("predicting")
        os.fsync(stream.fileno())
    audited, audited_keys = read_predictions(output / "predictions.jsonl", rows, names)
    if len(audited_keys) != 2 * len(rows):
        raise RuntimeError("Completion audit failed: missing predictions.")
    export_results(output, audited, names, rows)
    result = progress("complete")
    result.update({"torch": torch.__version__, "transformers": transformers.__version__,
                   "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                   "peak_gpu_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                   "completion_audit": "PASS: every source-train image has one full and one weak prediction"})
    atomic_json(output / "summary.json", result)
    print("CUB200_FULL_LABELING_COMPLETE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
