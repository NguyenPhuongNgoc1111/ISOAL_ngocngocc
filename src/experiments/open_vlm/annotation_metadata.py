"""Read source-train metadata without loading images or existing predictions."""

import csv
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

SRC = Path(__file__).resolve().parents[2]
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
EXPECTED = {"aircraft": (6667, 100, 30), "mammal": (68917, 246, 64), "insect_mini": (126300, 190, 17)}
TASKS = {
    "aircraft": {"full": "Classify the aircraft variant in this image.",
                 "weak": "Identify the manufacturer of the aircraft in this image."},
    "mammal": {"full": "Classify the mammal species in this image.",
               "weak": "Identify the mammal family in this image."},
    "insect_mini": {"full": "Classify the insect family in this image.",
                    "weak": "Identify the insect order in this image."},
}


def normalize(value):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value).strip().lower()).split())


def class_map(values):
    result = {normalize(value): index for index, value in enumerate(values)}
    if "" in result or len(result) != len(values):
        raise ValueError("Empty or ambiguous normalized class name.")
    return result


def make_prompts(dataset, names, seed):
    return {kind: f"{TASKS[dataset][kind]} Classify the image into one of the following {len(values)} classes:\n"
                  f"({' / '.join(values)})\nOutput only the class name.\n[Seed: {seed}]"
            for kind, values in names.items()}


def load_metadata(dataset, data_root=None, label_root=None):
    files = []
    if dataset == "aircraft":
        root = Path(data_root or SRC / "dataset/fgvc-aircraft/fgvc-aircraft-2013b").expanduser().resolve()

        def pairs(name):
            path = root / "data" / name
            files.append(path)
            values = [line.strip().split(" ", 1) for line in path.read_text().splitlines() if line.strip()]
            if len({row[0] for row in values}) != len(values):
                raise ValueError("Duplicate Aircraft image ID.")
            return values

        variants = pairs("images_variant_trainval.txt")
        manufacturers = dict(pairs("images_manufacturer_trainval.txt"))
        if set(manufacturers) != {key for key, _ in variants}:
            raise ValueError("Aircraft variant/manufacturer image IDs disagree.")
        raw = []
        for image_id, variant in variants:
            manufacturer = manufacturers[image_id]
            full = variant if manufacturer in variant else f"{manufacturer} {variant}"
            raw.append((image_id, f"data/images/{image_id}.jpg", full, manufacturer))
        names = {"full": sorted({row[2] for row in raw}), "weak": sorted({row[3] for row in raw})}
    else:
        if data_root:
            root = Path(data_root).expanduser().resolve()
        elif dataset == "mammal":
            candidates = [SRC / "dataset/inat21_extracted/mammal", Path.home() / "LN/dataset/inat21_extracted/mammal"]
            root = next((path for path in candidates if (path / "PREPARED.ok").is_file()), candidates[0]).resolve()
        else:
            root = (SRC / "dataset/inat21_extracted/insect_mini").resolve()
        if not (root / "PREPARED.ok").is_file():
            raise FileNotFoundError("The dataset extraction audit marker is missing.")
        if label_root:
            labels = Path(label_root).expanduser().resolve()
        else:
            candidates = [SRC / "result/Gemini_label" / dataset, SRC / "result" / dataset]
            labels = next((path for path in candidates if path.is_dir()), candidates[0])
        class_files = (("mammal_species_names.npy", "mammal_family_names.npy") if dataset == "mammal"
                       else ("insect_family_names.npy", "insect_order_names.npy"))
        names = {}
        for kind, filename in zip(("full", "weak"), class_files):
            path = labels / filename
            files.append(path)
            names[kind] = np.load(path, allow_pickle=False).astype(str).tolist()
        manifest = root / "train_manifest.csv"
        files.append(manifest)
        full_field, weak_field = (("species_name", "family_name") if dataset == "mammal"
                                  else ("family_name", "order_name"))
        raw = []
        with manifest.open(newline="") as stream:
            for index, row in enumerate(csv.DictReader(stream)):
                if int(row["row_index"]) != index:
                    raise ValueError("Source manifest row_index is not contiguous.")
                path = Path(row["file_name"])
                if path.is_absolute() or ".." in path.parts or len(path.parts) != 3:
                    raise ValueError("Unsafe or unexpected source image path.")
                taxonomy = path.parts[1].split("_")
                expected_full = " ".join(taxonomy[6:]) if dataset == "mammal" else taxonomy[5]
                expected_weak = taxonomy[5] if dataset == "mammal" else taxonomy[4]
                if normalize(expected_full) != normalize(row[full_field]) or normalize(expected_weak) != normalize(row[weak_field]):
                    raise ValueError(f"Manifest taxonomy/path mismatch at row {index}.")
                raw.append((int(row["image_id"]), row["file_name"], row[full_field], row[weak_field]))
    expected = EXPECTED[dataset]
    if (len(raw), len(names["full"]), len(names["weak"])) != expected:
        raise ValueError(f"Unexpected source-train/class counts for {dataset}.")
    if len({row[0] for row in raw}) != len(raw) or len({row[1] for row in raw}) != len(raw):
        raise ValueError("Duplicate source image IDs or filenames.")
    maps = {kind: class_map(values) for kind, values in names.items()}
    rows, hierarchy, probes = [], {}, {}
    for index, (image_id, filename, full, weak) in enumerate(raw):
        fine = maps["full"].get(normalize(full), -1)
        coarse = maps["weak"].get(normalize(weak), -1)
        if fine < 0 or coarse < 0:
            raise ValueError(f"Unmapped ground truth at source row {index}.")
        if fine in hierarchy and hierarchy[fine] != coarse:
            raise ValueError("A full class maps to more than one weak class.")
        hierarchy[fine] = coarse
        path = root / filename
        probes.setdefault(fine, path)
        rows.append({"train_index": index, "image_id": image_id, "file_name": filename,
                     "image_path": str(path), "full_gt_id": fine, "weak_gt_id": coarse,
                     "full_gt": names["full"][fine], "weak_gt": names["weak"][coarse]})
    if set(hierarchy) != set(range(expected[1])):
        raise ValueError("Source train does not cover the complete full-class vocabulary.")
    for path in probes.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    evidence = {"data_root": str(root), "metadata_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
                "row_order_sha256": hashlib.sha256(json.dumps([(row["image_id"], row["file_name"]) for row in rows]).encode()).hexdigest(),
                "checked_image_files": len(probes), "full_to_weak": {str(key): value for key, value in hierarchy.items()}}
    return rows, names, evidence
