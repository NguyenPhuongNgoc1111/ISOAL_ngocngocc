"""Insect-mini adapter for the shared ISOAL_VLM completion audit."""

import audit_run as implementation


implementation.DATASET_CONFIG["insect_mini"] = {
    "suffix": "insect_mini",
    "round0_count": 570,
    "weak_classes": 17,
    "full_classes": 190,
}


if __name__ == "__main__":
    implementation.main()
