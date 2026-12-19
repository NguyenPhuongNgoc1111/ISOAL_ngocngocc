"""Insect-mini adapter for the shared ISOAL_VLM training implementation."""

from pathlib import Path

import run_isoal_vlm as implementation


implementation.DATASET_CONFIG["insect_mini"] = {
    "num_classes": 190,
    "num_super_classes": 17,
    "artifact_suffix": "insect_mini",
    "vlm_weak_path": (
        implementation.SRC_DIR
        / "result/Gemini_label/insect_mini/predict_weak_labels_order.npy"
    ),
    "vlm_full_path": (
        implementation.SRC_DIR
        / "result/Gemini_label/insect_mini/predict_full_label_family.npy"
    ),
}

_shared_code_hashes = implementation.code_hashes


def code_hashes_with_adapter():
    hashes = _shared_code_hashes()
    adapter = Path(__file__).resolve()
    hashes[str(adapter.relative_to(implementation.SRC_DIR))] = (
        implementation.sha256_file(adapter)
    )
    return hashes


implementation.code_hashes = code_hashes_with_adapter


if __name__ == "__main__":
    implementation.main()
