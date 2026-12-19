"""Pinned Qwen3.5/3.8 CUB200 annotation pilot for Genkai H100 GPUs."""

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

from qwen3_cub_full import SRC, atomic_json, load_metadata, read_predictions
from qwen3_cub_smoke import load_cub_sample, normalize, summarize


MODELS = {
    "qwen3_8_27b": {
        "repo": "Qwen/Qwen3.8-27B",
        "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "weights_gib": 51.75,
    },
    "qwen3_5_9b": {
        "repo": "Qwen/Qwen3.5-9B",
        "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "weights_gib": 17.98,
    },
}


def make_prompts(names, seed):
    tasks = {"full": "Classify the bird species in this image.",
             "weak": "Identify the coarse bird group in this image."}
    return {kind: f"{tasks[kind]} Classify the image into one of the following {len(values)} classes:\n"
                  f"({' / '.join(values)})\nOutput only the class name.\n[Seed: {seed}]"
            for kind, values in names.items()}


def encode_image(path):
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        buffer = BytesIO()
        image.save(buffer, format="JPEG")
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--samples", type=int, default=8,
                        help="1..200: one image from each sampled class; 0: all 5994 train images")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--prepare-weights", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    spec = MODELS[args.model]
    all_rows, names, hashes = load_metadata()
    if args.samples:
        rows, selected_names = load_cub_sample(SRC / "dataset/cub/CUB_200_2011", args.samples, args.seed)
        if selected_names != names:
            raise ValueError("Pilot and source-train class order disagree.")
    else:
        rows = all_rows
    prompts = make_prompts(names, args.seed)
    run_name = f"pilot{args.samples}_seed{args.seed}" if args.samples else f"full_train_seed{args.seed}"
    output = (args.output or SRC / "result/VLM_label" / args.model / "cub200" / run_name).resolve()
    protocol = {
        "model": spec["repo"], "revision": spec["revision"], "dataset": "cub200",
        "source_split": "official_train", "source_train_images": len(all_rows),
        "selected_images": len(rows), "samples_argument": args.samples, "sampling_seed": args.seed,
        "selected_image_ids": [row["image_id"] for row in rows],
        "full_classes": len(names["full"]), "weak_classes": len(names["weak"]),
        "dtype": "bfloat16", "quantization": None, "batch_size": 1,
        "attention": "sdpa", "enable_thinking": False, "do_sample": False, "max_new_tokens": 32,
        "independent_full_weak_requests": True, "image_preprocessing": "224x224 BILINEAR JPEG; native processor",
        "metadata_sha256": hashes,
        "prompt_sha256": {kind: hashlib.sha256(prompt.encode()).hexdigest() for kind, prompt in prompts.items()},
    }
    if args.preflight:
        print("QWEN_PREFLIGHT_PASS " + json.dumps({"protocol": protocol, "output": str(output)}), flush=True)
        return
    if args.prepare_weights:
        from huggingface_hub import snapshot_download
        print("DOWNLOAD_MODEL " + json.dumps(spec), flush=True)
        snapshot = snapshot_download(spec["repo"], revision=spec["revision"],
                                     allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
                                     max_workers=2)
        print("WEIGHTS_PREPARED " + str(snapshot), flush=True)
        return
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU supporting BF16 is required; use an allocated compute node.")
    props = torch.cuda.get_device_properties(0)
    if args.model == "qwen3_8_27b" and props.total_memory < 72 * 2**30:
        raise RuntimeError("The unquantized 27B plan requires an allocated GPU with at least 72 GiB.")
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = output / "manifest.json"
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text())["protocol"] != protocol:
            raise ValueError("Existing run requires --resume and an identical protocol.")
    elif (output / "predictions.jsonl").exists():
        raise ValueError("Predictions exist without a protocol manifest.")
    else:
        atomic_json(manifest, {"protocol": protocol, "class_names": names, "prompts": prompts,
                              "created_at": datetime.datetime.now().astimezone().isoformat(),
                              "torch": torch.__version__, "transformers": transformers.__version__,
                              "gpu": props.name, "gpu_total_gib": props.total_memory / 2**30,
                              "hostname": os.uname().nodename,
                              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                for p in (Path(__file__), Path(__file__).with_name("qwen3_cub_full.py"),
                                                          Path(__file__).with_name("qwen3_cub_smoke.py"))}})
        with (output / "image_manifest.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    records, seen = read_predictions(output / "predictions.jsonl", all_rows, names, args.resume)
    expected = {(row["train_index"], kind) for row in rows for kind in names}
    if not seen <= expected:
        raise ValueError("Existing predictions include an image outside this selection.")
    initial = len(records)
    started = time.monotonic()

    def progress(status):
        elapsed = time.monotonic() - started
        added = len(records) - initial
        result = {"status": status, "model": spec["repo"], "images": len(rows),
                  "completed_requests": len(records), "total_requests": len(expected),
                  "completed_images": sum(all((row["train_index"], kind) in seen for kind in names) for row in rows),
                  "results": summarize(records), "session_elapsed_seconds": elapsed,
                  "eta_seconds": (len(expected) - len(records)) * elapsed / added if added else None,
                  "updated_at": datetime.datetime.now().astimezone().isoformat()}
        atomic_json(output / "progress.json", result)
        print("PROGRESS " + json.dumps(result), flush=True)
        return result

    progress("loading_model")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = AutoConfig.from_pretrained(spec["repo"], revision=spec["revision"], local_files_only=True)
    if config.model_type != "qwen3_5":
        raise ValueError("Unexpected model architecture.")
    processor = AutoProcessor.from_pretrained(spec["repo"], revision=spec["revision"], local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        spec["repo"], revision=spec["revision"], dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa", local_files_only=True).eval()
    torch.cuda.reset_peak_memory_stats()
    rendered = {kind: processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for kind, prompt in prompts.items()}
    canonical = {kind: {normalize(name): index for index, name in enumerate(values)}
                 for kind, values in names.items()}
    progress("predicting")
    with (output / "predictions.jsonl").open("a") as stream:
        for position, row in enumerate(rows):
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
                if args.samples:
                    print("PREDICTION " + json.dumps(record), flush=True)
            if (position + 1) % 25 == 0:
                os.fsync(stream.fileno())
                progress("predicting")
        os.fsync(stream.fileno())
    audited, audited_keys = read_predictions(output / "predictions.jsonl", all_rows, names)
    if audited_keys != expected:
        raise RuntimeError("Completion audit failed: missing or unexpected requests.")
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audited[0]))
        writer.writeheader()
        writer.writerows(sorted(audited, key=lambda record: (record["train_index"], record["label_type"])))
    result = progress("complete")
    result.update({"completion_audit": "PASS", "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                   "interpretation": "Pipeline pilot; not dataset-level accuracy." if args.samples else "All official source-train images."})
    atomic_json(output / "summary.json", result)
    print("QWEN_LABELING_COMPLETE " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
