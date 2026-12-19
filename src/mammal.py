import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torchvision import transforms


NUM_CLASSES = 246
NUM_SUPER_CLASSES = 64
EXPECTED_TRAIN_IMAGES = 68_917
EXPECTED_TEST_IMAGES = 2_460


def get_mammal_data_root() -> Path:
    configured = os.environ.get("INAT21_MAMMAL_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()

    genkai_default = Path.home() / "LN/dataset/inat21_extracted/mammal"
    if genkai_default.exists():
        return genkai_default.resolve()

    return Path("dataset/inat21_extracted/mammal").resolve()


def get_mammal_label_root() -> Path:
    configured = os.environ.get("MAMMAL_LABEL_ROOT", "result/mammal")
    return Path(configured).expanduser().resolve()


def normalize_label_name(label) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", str(label).strip().lower())
    return " ".join(normalized.split())


def build_normalized_label_map(class_names) -> dict:
    normalized_to_idx = {}
    for idx, name in enumerate(class_names):
        normalized = normalize_label_name(name)
        previous = normalized_to_idx.get(normalized)
        if previous is not None and previous != idx:
            raise ValueError(
                f"Normalized Mammal class-name collision for {name!r}: "
                f"ids {previous} and {idx}."
            )
        normalized_to_idx[normalized] = idx
    return normalized_to_idx


def map_label_names(labels, class_names) -> np.ndarray:
    normalized_to_idx = build_normalized_label_map(class_names)
    return np.asarray(
        [normalized_to_idx.get(normalize_label_name(label), -1) for label in labels],
        dtype=int,
    )


def report_vlm_labels(name, predicted, ground_truth) -> None:
    predicted = np.asarray(predicted)
    ground_truth = np.asarray(ground_truth)
    available = predicted != -1
    available_count = int(np.sum(available))
    correct_count = int(np.sum(predicted == ground_truth))
    total = len(predicted)
    valid_accuracy = (
        100.0 * correct_count / available_count if available_count else float("nan")
    )
    print(
        f"{name} coverage: {available_count}/{total} "
        f"({100.0 * available_count / total:.2f}%), unavailable: "
        f"{total - available_count}"
    )
    print(
        f"{name} accuracy: {correct_count}/{total} "
        f"({100.0 * correct_count / total:.2f}% overall, "
        f"{valid_accuracy:.2f}% among available labels)"
    )


def load_and_validate_manifest(path: Path, split: str, expected_count: int) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing Mammal {split} manifest: {path}")

    manifest = pd.read_csv(path)
    required = {
        "row_index",
        "image_id",
        "category_id",
        "file_name",
        "species_name",
        "family_name",
    }
    missing_columns = required.difference(manifest.columns)
    if missing_columns:
        raise ValueError(
            f"Mammal {split} manifest is missing columns: {sorted(missing_columns)}"
        )
    if len(manifest) != expected_count:
        raise ValueError(
            f"Mammal {split} manifest length mismatch: expected {expected_count}, "
            f"got {len(manifest)}."
        )
    if not np.array_equal(manifest["row_index"].to_numpy(), np.arange(expected_count)):
        raise ValueError(f"Mammal {split} manifest row_index is not contiguous.")
    if manifest["file_name"].duplicated().any():
        raise ValueError(f"Mammal {split} manifest contains duplicate file names.")
    return manifest


def load_mammal_metadata(use_vlm_labels=True):
    data_root = get_mammal_data_root()
    label_root = get_mammal_label_root()
    marker = data_root / "PREPARED.ok"
    if not marker.is_file():
        raise FileNotFoundError(
            f"Mammal extraction has not passed its audit; missing marker: {marker}"
        )

    train_df = load_and_validate_manifest(
        data_root / "train_manifest.csv", "train", EXPECTED_TRAIN_IMAGES
    )
    test_df = load_and_validate_manifest(
        data_root / "val_manifest.csv", "test", EXPECTED_TEST_IMAGES
    )

    species_names = np.load(label_root / "mammal_species_names.npy")
    family_names = np.load(label_root / "mammal_family_names.npy")
    if len(species_names) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} Mammal species names, got {len(species_names)}."
        )
    if len(family_names) != NUM_SUPER_CLASSES:
        raise ValueError(
            f"Expected {NUM_SUPER_CLASSES} Mammal family names, got {len(family_names)}."
        )

    train_full = map_label_names(train_df["species_name"], species_names)
    train_weak_gt = map_label_names(train_df["family_name"], family_names)
    test_full = map_label_names(test_df["species_name"], species_names)
    test_weak = map_label_names(test_df["family_name"], family_names)
    for split_name, labels in (
        ("train full", train_full),
        ("train weak", train_weak_gt),
        ("test full", test_full),
        ("test weak", test_weak),
    ):
        unavailable = int(np.sum(labels == -1))
        if unavailable:
            raise ValueError(
                f"Ground-truth mapping failed for {unavailable} {split_name} labels."
            )

    if use_vlm_labels:
        weak_path = label_root / "predict_weak_labels_family.npy"
        full_path = label_root / "predict_full_label_species.npy"
        if not weak_path.is_file():
            raise FileNotFoundError(f"Missing Mammal VLM-Weak labels: {weak_path}")
        if not full_path.is_file():
            raise FileNotFoundError(f"Missing Mammal VLM-Full labels: {full_path}")

        weak_names = np.load(weak_path, allow_pickle=True)
        full_names = np.load(full_path, allow_pickle=True)
        if len(weak_names) != EXPECTED_TRAIN_IMAGES:
            raise ValueError(
                "Mammal VLM-Weak length mismatch: "
                f"expected {EXPECTED_TRAIN_IMAGES}, got {len(weak_names)}."
            )
        if len(full_names) != EXPECTED_TRAIN_IMAGES:
            raise ValueError(
                "Mammal VLM-Full length mismatch: "
                f"expected {EXPECTED_TRAIN_IMAGES}, got {len(full_names)}."
            )

        train_weak_pred = map_label_names(weak_names, family_names)
        train_full_pred = map_label_names(full_names, species_names)
        report_vlm_labels("VLM-Weak", train_weak_pred, train_weak_gt)
        report_vlm_labels("VLM-Full", train_full_pred, train_full)
    else:
        print("VLM weak labels disabled. Using ground-truth weak labels.")
        print("VLM full labels disabled. AI-Full labels unavailable.")
        train_weak_pred = train_weak_gt.copy()
        train_full_pred = np.full(EXPECTED_TRAIN_IMAGES, -1, dtype=int)

    print(
        "Mammal metadata validated: "
        f"train={len(train_df)}, test={len(test_df)}, "
        f"species={NUM_CLASSES}, families={NUM_SUPER_CLASSES}"
    )
    return (
        data_root,
        train_df,
        test_df,
        train_full,
        train_weak_gt,
        train_weak_pred,
        train_full_pred,
        test_full,
        test_weak,
    )


def load_images(data_root: Path, manifest: pd.DataFrame, image_size: int, split: str):
    resize = transforms.Resize((image_size, image_size))
    images = np.empty((len(manifest), image_size, image_size, 3), dtype=np.uint8)
    for index, file_name in enumerate(
        tqdm(manifest["file_name"], desc=f"Loading Mammal {split}", ncols=80)
    ):
        path = data_root / str(file_name)
        try:
            with Image.open(path) as image:
                image = resize(image.convert("RGB"))
                images[index] = np.asarray(image, dtype=np.uint8)
        except Exception as error:
            raise OSError(f"Could not load Mammal image: {path}") from error
    return images


def load_inat21_mammal_as_numpy(image_size=224, use_vlm_labels=True):
    (
        data_root,
        train_df,
        test_df,
        train_full,
        train_weak_gt,
        train_weak_pred,
        train_full_pred,
        test_full,
        test_weak,
    ) = load_mammal_metadata(use_vlm_labels=use_vlm_labels)

    train_images = load_images(data_root, train_df, image_size, "train")
    test_images = load_images(data_root, test_df, image_size, "test")
    return (
        train_images,
        train_full,
        train_weak_gt,
        train_weak_pred,
        train_full_pred,
        test_images,
        test_full,
        test_weak,
    )


def initial_mammal(
    labels_full,
    k=3,
    seed=42,
    save_dir="result",
    index_filename="round0_full_mammal.npy",
):
    os.makedirs(save_dir, exist_ok=True)
    index_file_path = os.path.join(save_dir, index_filename)
    if os.path.exists(index_file_path):
        print(f"Found Mammal Round-0 index: '{index_file_path}'")
        return np.load(index_file_path)

    print(f"Creating Mammal Round-0 indices ({k} images/class)...")
    rng = np.random.default_rng(seed)
    selected_by_class = []
    for class_id in np.unique(labels_full):
        class_indices = np.where(labels_full == class_id)[0]
        selected_by_class.append(
            rng.choice(class_indices, min(k, len(class_indices)), replace=False)
        )
    indices = np.concatenate(selected_by_class)

    temp_fd, temp_path = tempfile.mkstemp(
        prefix=f".{index_filename}.", suffix=".tmp", dir=save_dir
    )
    try:
        with os.fdopen(temp_fd, "wb") as handle:
            np.save(handle, indices)
        os.replace(temp_path, index_file_path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
    print(f"Saved Mammal Round-0 indices to: {index_file_path}")
    return indices


if __name__ == "__main__":
    load_mammal_metadata(use_vlm_labels=True)
