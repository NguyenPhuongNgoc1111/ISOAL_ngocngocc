"""Small local Qwen3-VL check of CUB200 full/weak label prediction.

This is a pipeline smoke test, not an estimate of dataset-level accuracy.
It reuses the project's candidate-list prompts and 224px JPEG preprocessing.
"""

import argparse
import csv
import datetime
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import time

import numpy as np


SRC = Path(__file__).resolve().parents[2]
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"


def normalize(label):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(label).strip().lower()).split())


def load_cub_sample(root, samples=8, seed=17):
    def pairs(name):
        with (root / name).open() as stream:
            return [(int(line.split(" ", 1)[0]), line.strip().split(" ", 1)[1])
                    for line in stream if line.strip()]

    images = pairs("images.txt")
    full_labels = {key: int(value) - 1 for key, value in pairs("image_class_labels.txt")}
    splits = {key: int(value) for key, value in pairs("train_test_split.txt")}
    raw_classes = dict(pairs("classes.txt"))
    full_names = [raw_classes[key].split(".", 1)[1].replace("_", " ")
                  for key in sorted(raw_classes)]
    weak_names = list(dict.fromkeys(relative.split("/")[0].split(".", 1)[1].split("_")[-1]
                                    for _, relative in images))
    weak_to_id = {name: index for index, name in enumerate(weak_names)}
    rows = []
    for image_id, relative in images:
        if splits[image_id] != 1:
            continue
        path = root / "images" / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        fine = full_labels[image_id]
        folder = relative.split("/")[0]
        if int(folder.split(".", 1)[0]) - 1 != fine:
            raise ValueError("CUB metadata/image ordering mismatch.")
        coarse = weak_to_id[folder.split(".", 1)[1].split("_")[-1]]
        rows.append({"train_index": len(rows), "image_id": image_id, "image_path": str(path),
                     "full_gt_id": fine, "weak_gt_id": coarse,
                     "full_gt": full_names[fine], "weak_gt": weak_names[coarse]})
    if (len(rows), len(full_names), len(weak_names)) != (5994, 200, 70):
        raise ValueError("Unexpected CUB200 source-train protocol.")
    if not 1 <= samples <= len(full_names):
        raise ValueError("Choose between 1 and 200 distinct full classes for this smoke test.")
    rng = np.random.default_rng(seed)
    selected = []
    for fine in sorted(rng.choice(len(full_names), size=samples, replace=False)):
        candidates = [row for row in rows if row["full_gt_id"] == fine]
        selected.append(candidates[int(rng.integers(len(candidates)))])
    return selected, {"full": full_names, "weak": weak_names}


def summarize(predictions):
    result = {}
    for kind in ("full", "weak"):
        rows = [row for row in predictions if row["label_type"] == kind]
        correct = sum(row["correct"] for row in rows)
        available = sum(row["predicted_id"] >= 0 for row in rows)
        result[kind] = {"total": len(rows), "available": available, "correct": correct,
                        "accuracy_overall_percent": 100 * correct / len(rows) if rows else None,
                        "coverage_percent": 100 * available / len(rows) if rows else None,
                        "accuracy_available_percent": 100 * correct / available if available else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--output", type=Path, default=SRC / "result/local_vlm_smoke/qwen3_vl_8b/cub200/seed17")
    options = parser.parse_args()
    rows, names = load_cub_sample(SRC / "dataset/cub/CUB_200_2011", options.samples, options.seed)
    sys.path.insert(0, str(SRC))
    from vlm_labeler import build_prompt, encode_image
    prompts = {kind: build_prompt("cub200", kind, values) + f"\n[Seed: {options.seed}]"
               for kind, values in names.items()}
    print(json.dumps({"samples": len(rows), "full_classes": len(names["full"]),
                      "weak_classes": len(names["weak"]), "selected_image_ids": [row["image_id"] for row in rows]}), flush=True)
    if options.metadata_only:
        return
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if not torch.cuda.is_available():
        raise RuntimeError("This smoke test requires the local CUDA GPU.")
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "predictions.jsonl").exists():
        raise FileExistsError("Existing predictions found; choose a fresh output directory.")
    torch.manual_seed(options.seed)
    np.random.seed(options.seed)
    started = time.monotonic()
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", use_safetensors=True).eval()
    torch.cuda.reset_peak_memory_stats()
    manifest = {"model": MODEL, "revision": REVISION, "dataset": "cub200",
                "seed": options.seed, "samples": len(rows), "dtype": "bfloat16",
                "quantization": None, "do_sample": False, "max_new_tokens": 32,
                "image_preprocessing": "same 224x224 BILINEAR JPEG as vlm_labeler.encode_image; then native processor",
                "torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(), "purposes": "pipeline smoke test only",
                "created_at_jst": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat(),
                "prompt_sha256": {kind: hashlib.sha256(prompt.encode()).hexdigest() for kind, prompt in prompts.items()}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "sample_and_prompts.json").write_text(json.dumps({"samples": rows, "class_names": names, "prompts": prompts}, indent=2) + "\n")
    predictions = []
    with (output / "predictions.jsonl").open("x") as stream:
        for row in rows:
            image = Image.open(BytesIO(encode_image(row["image_path"], 224))).convert("RGB")
            for kind in ("full", "weak"):
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompts[kind]}]}]
                rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[rendered], images=[image], return_tensors="pt").to(model.device)
                begin = time.monotonic()
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=32, do_sample=False)
                raw = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
                canonical = {normalize(name): index for index, name in enumerate(names[kind])}
                predicted_id = canonical.get(normalize(raw), -1)
                record = {"image_id": row["image_id"], "train_index": row["train_index"],
                          "label_type": kind, "ground_truth": row[f"{kind}_gt"],
                          "ground_truth_id": row[f"{kind}_gt_id"], "prediction": raw,
                          "predicted_id": predicted_id, "correct": predicted_id == row[f"{kind}_gt_id"],
                          "seconds": time.monotonic() - begin}
                predictions.append(record)
                stream.write(json.dumps(record) + "\n"); stream.flush()
                print(json.dumps(record), flush=True)
    summary = {"results": summarize(predictions), "elapsed_seconds": time.monotonic() - started,
               "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
               "peak_gpu_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
               "interpretation": "Small pipeline check; not a dataset-level accuracy estimate."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "predictions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader(); writer.writerows(predictions)
    print("SMOKE_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
