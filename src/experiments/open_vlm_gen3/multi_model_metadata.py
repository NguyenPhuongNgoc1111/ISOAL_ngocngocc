"""Shared source-train ordering and prompts for the four-model annotation study."""

import hashlib
import json
from pathlib import Path

from annotation_metadata import SRC, class_map, load_metadata as load_existing, make_prompts as existing_prompts


DATASETS = {"cub200": (5994, 200, 70), "aircraft": (6667, 100, 30),
            "mammal": (68917, 246, 64), "insect_mini": (126300, 190, 17)}
LABEL_FILES = {
    "cub200": {"full": "cub_predicted_full_labels.npy", "weak": "cub_predicted_weak_labels.npy"},
    "aircraft": {"full": "air_predicted_full_labels.npy", "weak": "air_predicted_weak_labels.npy"},
    "mammal": {"full": "predict_full_label_species.npy", "weak": "predict_weak_labels_family.npy"},
    "insect_mini": {"full": "predict_full_label_family.npy", "weak": "predict_weak_labels_order.npy"},
}
CLASS_FILES = {
    "mammal": {"full": "mammal_species_names.npy", "weak": "mammal_family_names.npy"},
    "insect_mini": {"full": "insect_family_names.npy", "weak": "insect_order_names.npy"},
}


def load_metadata(dataset, data_root=None, label_root=None):
    if dataset != "cub200":
        return load_existing(dataset, data_root, label_root)
    root = Path(data_root or SRC / "dataset/cub/CUB_200_2011").expanduser().resolve()
    files = []

    def pairs(name):
        path = root / name
        files.append(path)
        values = [(int(line.split(" ", 1)[0]), line.strip().split(" ", 1)[1])
                  for line in path.read_text().splitlines() if line.strip()]
        if len({key for key, _ in values}) != len(values):
            raise ValueError(f"Duplicate CUB200 metadata ID: {name}")
        return values

    images = pairs("images.txt")
    labels = {key: int(value) - 1 for key, value in pairs("image_class_labels.txt")}
    splits = {key: int(value) for key, value in pairs("train_test_split.txt")}
    classes = dict(pairs("classes.txt"))
    if set(labels) != set(splits) or set(labels) != {key for key, _ in images}:
        raise ValueError("CUB200 metadata image IDs disagree")
    names = {"full": [classes[key].split(".", 1)[1].replace("_", " ") for key in sorted(classes)],
             "weak": list(dict.fromkeys(path.split("/")[0].split(".", 1)[1].split("_")[-1]
                                        for _, path in images))}
    weak_ids = class_map(names["weak"])
    from annotation_metadata import normalize
    rows, probes = [], {}
    for image_id, relative in images:
        if splits[image_id] != 1:
            continue
        folder = relative.split("/")[0]
        full = labels[image_id]
        weak = weak_ids[normalize(folder.split(".", 1)[1].split("_")[-1])]
        if int(folder.split(".", 1)[0]) - 1 != full:
            raise ValueError("CUB200 folder/class mismatch")
        path = root / "images" / relative
        probes.setdefault(full, path)
        rows.append({"train_index": len(rows), "image_id": image_id, "file_name": relative,
                     "image_path": str(path), "full_gt_id": full, "weak_gt_id": weak,
                     "full_gt": names["full"][full], "weak_gt": names["weak"][weak]})
    if (len(rows), len(names["full"]), len(names["weak"])) != DATASETS[dataset]:
        raise ValueError("Unexpected CUB200 train/class counts")
    for values in names.values():
        class_map(values)
    for path in probes.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    evidence = {"data_root": str(root),
                "metadata_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
                "row_order_sha256": hashlib.sha256(json.dumps([(r["image_id"], r["file_name"]) for r in rows]).encode()).hexdigest()}
    return rows, names, evidence


def make_prompts(dataset, names, seed):
    if dataset != "cub200":
        return existing_prompts(dataset, names, seed)
    tasks = {"full": "Classify the bird species in this image.",
             "weak": "Identify the coarse bird group in this image."}
    return {kind: f"{tasks[kind]} Classify the image into one of the following {len(values)} classes:\n"
                  f"({' / '.join(values)})\nOutput only the class name.\n[Seed: {seed}]"
            for kind, values in names.items()}
