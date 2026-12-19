#!/usr/bin/env python3
"""Build deterministic Insect-mini manifests and extract only Insect images.

The source directory must contain the iNat21-mini archives::

    train_mini.json.tar.gz
    train_mini.tar.gz
    val.json.tar.gz
    val.tar.gz

The official validation split is retained as the final test set.  The internal
validation split (two images per full/family class, seed 42) is created later
by the dataset loader; this script deliberately extracts all 126,300 source
training images and all 25,260 official-validation test images.

Rows are sorted by ``file_name``.  This is the ImageFolder ordering used by
the 126,300-element Gemini prediction arrays.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from typing import Any, Iterable


TARGET_SUPERCATEGORY = "Insects"
EXPECTED = {
    "train": {"images": 126_300, "json_archive": "train_mini.json.tar.gz",
              "json_member": "train_mini.json", "image_archive": "train_mini.tar.gz"},
    "test": {"images": 25_260, "json_archive": "val.json.tar.gz",
             "json_member": "val.json", "image_archive": "val.tar.gz"},
}
EXPECTED_SPECIES = 2_526
EXPECTED_FAMILIES = 190
EXPECTED_ORDERS = 17
MANIFEST_FIELDS = (
    "row_index",
    "image_id",
    "category_id",
    "file_name",
    "species_name",
    "family_name",
    "order_name",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Directory containing the four compressed iNat21-mini archives.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Destination for Insect-mini manifests and extracted images.",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Build and validate manifests without scanning image archives.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_json_archive(archive_path: Path, member_name: str) -> dict[str, Any]:
    print(f"Loading metadata: {archive_path}:{member_name}", flush=True)
    with tarfile.open(archive_path, mode="r:gz") as archive:
        member = archive.getmember(member_name)
        source = archive.extractfile(member)
        if source is None:
            raise OSError(f"Could not read {member_name} from {archive_path}")
        with source, io.TextIOWrapper(source, encoding="utf-8") as text_handle:
            return json.load(text_handle)


def load_split(source_root: Path, split: str) -> list[dict[str, Any]]:
    specification = EXPECTED[split]
    data = load_json_archive(
        source_root / str(specification["json_archive"]),
        str(specification["json_member"]),
    )

    categories = {
        int(category["id"]): {
            "species_name": str(category["name"]),
            "family_name": str(category["family"]),
            "order_name": str(category["order"]),
        }
        for category in data["categories"]
        if category.get("supercategory") == TARGET_SUPERCATEGORY
    }
    category_ids = set(categories)
    images = {int(image["id"]): str(image["file_name"]) for image in data["images"]}

    rows: list[dict[str, Any]] = []
    seen_image_ids: set[int] = set()
    for annotation in data["annotations"]:
        category_id = int(annotation["category_id"])
        if category_id not in category_ids:
            continue

        image_id = int(annotation["image_id"])
        if image_id in seen_image_ids:
            raise ValueError(f"Duplicate Insect annotation for image_id={image_id}")
        seen_image_ids.add(image_id)
        rows.append(
            {
                "image_id": image_id,
                "category_id": category_id,
                "file_name": images[image_id],
                **categories[category_id],
            }
        )

    # Match torchvision.datasets.ImageFolder: sorted class directories and,
    # within each directory, sorted filenames.  Full relative paths have the
    # same lexicographic ordering and directly index the Gemini arrays.
    rows.sort(key=lambda row: str(row["file_name"]))
    for row_index, row in enumerate(rows):
        row["row_index"] = row_index

    species = {row["species_name"] for row in rows}
    families = {row["family_name"] for row in rows}
    orders = {row["order_name"] for row in rows}
    if len(rows) != int(specification["images"]):
        raise ValueError(
            f"{split}: expected {specification['images']} images, got {len(rows)}"
        )
    if len(species) != EXPECTED_SPECIES:
        raise ValueError(
            f"{split}: expected {EXPECTED_SPECIES} species, got {len(species)}"
        )
    if len(families) != EXPECTED_FAMILIES:
        raise ValueError(
            f"{split}: expected {EXPECTED_FAMILIES} families, got {len(families)}"
        )
    if len(orders) != EXPECTED_ORDERS:
        raise ValueError(
            f"{split}: expected {EXPECTED_ORDERS} orders, got {len(orders)}"
        )

    print(
        f"Validated {split}: images={len(rows)}, species={len(species)}, "
        f"families={len(families)}, orders={len(orders)}",
        flush=True,
    )
    return rows


def normalized_member_name(name: str) -> str:
    while name.startswith("./"):
        name = name[2:]
    return name


def safe_destination(output_root: Path, member_name: str) -> Path:
    relative = PurePosixPath(member_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe tar member path: {member_name!r}")
    return output_root.joinpath(*relative.parts)


def extract_split(
    archive_path: Path,
    output_root: Path,
    rows: list[dict[str, Any]],
    split: str,
) -> None:
    wanted = {str(row["file_name"]) for row in rows}
    if len(wanted) != len(rows):
        raise ValueError(f"{split}: duplicate file_name values in manifest")

    missing = {
        name
        for name in wanted
        if not (
            (destination := safe_destination(output_root, name)).is_file()
            and destination.stat().st_size > 0
        )
    }
    print(
        f"{split}: expected={len(wanted)}, reused={len(wanted) - len(missing)}, "
        f"to_extract={len(missing)}",
        flush=True,
    )
    if not missing:
        return

    extracted = 0
    print(f"Scanning archive once: {archive_path}", flush=True)
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            member_name = normalized_member_name(member.name)
            if member_name not in missing or not member.isfile():
                continue

            destination = safe_destination(output_root, member_name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f"{destination.name}.tmp.{os.getpid()}")
            source = archive.extractfile(member)
            if source is None:
                raise OSError(f"Could not read tar member: {member.name}")
            try:
                with source, temporary.open("wb") as target:
                    shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
                    target.flush()
                    os.fsync(target.fileno())
                os.replace(temporary, destination)
            finally:
                if temporary.exists():
                    temporary.unlink()

            missing.remove(member_name)
            extracted += 1
            if extracted % 2_000 == 0 or not missing:
                print(
                    f"{split}: extracted={extracted}, remaining={len(missing)}",
                    flush=True,
                )

    if missing:
        raise FileNotFoundError(
            f"{split}: archive ended with {len(missing)} missing files; "
            f"examples={sorted(missing)[:10]}"
        )


def audit_files(output_root: Path, rows: list[dict[str, Any]], split: str) -> None:
    missing: list[str] = []
    empty: list[str] = []
    for row in rows:
        file_name = str(row["file_name"])
        path = safe_destination(output_root, file_name)
        if not path.is_file():
            missing.append(file_name)
        elif path.stat().st_size == 0:
            empty.append(file_name)
    if missing or empty:
        raise FileNotFoundError(
            f"{split}: missing={len(missing)}, empty={len(empty)}; "
            f"missing_examples={missing[:5]}, empty_examples={empty[:5]}"
        )
    print(f"Audit passed for {split}: {len(rows)} non-empty files", flush=True)


def main() -> None:
    args = parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    split_rows: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "test"):
        specification = EXPECTED[split]
        for key in ("json_archive", "image_archive"):
            path = source_root / str(specification[key])
            if not path.is_file():
                raise FileNotFoundError(path)

        rows = load_split(source_root, split)
        manifest_path = output_root / f"{split}_manifest.csv"
        atomic_write_csv(manifest_path, rows)
        print(
            f"Manifest: {manifest_path} sha256={sha256_file(manifest_path)}",
            flush=True,
        )
        split_rows[split] = rows

    if args.manifest_only:
        print("Manifest-only preparation completed successfully.", flush=True)
        return

    for split in ("train", "test"):
        image_archive = source_root / str(EXPECTED[split]["image_archive"])
        extract_split(image_archive, output_root, split_rows[split], split)
        audit_files(output_root, split_rows[split], split)

    marker = output_root / "PREPARED.ok"
    temporary = marker.with_name(f"{marker.name}.tmp.{os.getpid()}")
    temporary.write_text(
        "Insect-mini train/test extraction and audit completed successfully.\n",
        encoding="utf-8",
    )
    os.replace(temporary, marker)
    print(f"Preparation completed successfully: {marker}", flush=True)


if __name__ == "__main__":
    main()
