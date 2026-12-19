#!/usr/bin/env python3
"""Load the prepared Insect-mini dataset and validate the image pipeline."""

from __future__ import annotations

from pathlib import Path
import resource
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from loader import download_dataset, set_test_loader, set_train_loader  # noqa: E402


EXPECTED_LENGTHS = {
    "train": 125_920,
    "val": 380,
    "test": 25_260,
}
EXPECTED_IMAGE_SHAPE = (224, 224, 3)


def validate_images(name: str, images: np.ndarray) -> None:
    expected_length = EXPECTED_LENGTHS[name]
    expected_shape = (expected_length, *EXPECTED_IMAGE_SHAPE)
    if images.shape != expected_shape:
        raise ValueError(
            f"{name} image shape mismatch: expected {expected_shape}, "
            f"got {images.shape}."
        )
    if images.dtype != np.uint8:
        raise TypeError(
            f"{name} image dtype mismatch: expected uint8, got {images.dtype}."
        )
    print(
        f"{name} images: shape={images.shape}, dtype={images.dtype}, "
        f"memory={images.nbytes / 1024**3:.3f} GiB"
    )


def validate_labels(name: str, labels: dict[str, np.ndarray]) -> None:
    expected_length = EXPECTED_LENGTHS[name]
    expected_keys = (
        ("full", "weak_gt", "weak_pred", "full_pred")
        if name != "test"
        else ("full", "weak")
    )
    for key in expected_keys:
        values = np.asarray(labels[key])
        if values.shape != (expected_length,):
            raise ValueError(
                f"{name}/{key} shape mismatch: expected "
                f"{(expected_length,)}, got {values.shape}."
            )
        print(
            f"{name}/{key}: range=[{values.min()}, {values.max()}], "
            f"available={int(np.sum(values != -1))}/{expected_length}"
        )


def validate_batch(name: str, batch: dict, expected_batch_size: int) -> None:
    image_shape = tuple(batch["X"].shape)
    expected_shape = (expected_batch_size, 3, 224, 224)
    if image_shape != expected_shape:
        raise ValueError(
            f"{name} batch shape mismatch: expected {expected_shape}, "
            f"got {image_shape}."
        )
    print(
        f"{name} batch: X={image_shape}, "
        f"y_full={tuple(batch['y_full'].shape)}, "
        f"y_weak={tuple(batch['y_weak'].shape)}"
    )


def main() -> None:
    print("===== INSECT-MINI IMAGE-LOADER SMOKE TEST =====", flush=True)
    X_train, y_train, X_val, y_val, X_test, y_test = download_dataset(
        dataset="insect_mini",
        use_vlm_labels=True,
    )

    for name, images in (
        ("train", X_train),
        ("val", X_val),
        ("test", X_test),
    ):
        validate_images(name, images)

    for name, labels in (
        ("train", y_train),
        ("val", y_val),
        ("test", y_test),
    ):
        validate_labels(name, labels)

    batch_size = 8
    sample_indices = np.arange(batch_size)
    human_full_types = np.full(len(X_train), 3, dtype=np.int8)
    train_loader = set_train_loader(
        X_train,
        y_train,
        sample_indices,
        annotation_type=human_full_types,
        image_size=224,
        batch_size=batch_size,
        num_workers=0,
        seed=0,
    )
    val_loader = set_test_loader(
        X_val,
        y_val,
        image_size=224,
        batch_size=batch_size,
        num_workers=0,
    )
    test_loader = set_test_loader(
        X_test,
        y_test,
        image_size=224,
        batch_size=batch_size,
        num_workers=0,
    )

    validate_batch("train", next(iter(train_loader)), batch_size)
    validate_batch("val", next(iter(val_loader)), batch_size)
    validate_batch("test", next(iter(test_loader)), batch_size)

    max_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(f"maximum resident memory: {max_rss_gib:.3f} GiB")
    print("SMOKE TEST RESULT: PASS")


if __name__ == "__main__":
    main()
