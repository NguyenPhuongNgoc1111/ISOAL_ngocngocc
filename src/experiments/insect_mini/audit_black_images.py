#!/usr/bin/env python3
"""Audit extracted Insect-mini images for unreadable or black files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm


THUMBNAIL_SIZE = (64, 64)
GRID_CELL_SIZE = (128, 128)
GRID_COLUMNS = 8
GRID_LIMIT = 64


def inspect_image(path: Path) -> dict[str, float]:
    with Image.open(path) as source:
        image = source.convert("RGB")
        image.thumbnail(THUMBNAIL_SIZE)
        pixels = np.asarray(image, dtype=np.uint8)

    return {
        "minimum": int(pixels.min()),
        "maximum": int(pixels.max()),
        "mean": float(pixels.mean()),
        "std": float(pixels.std()),
        "p99": float(np.percentile(pixels, 99)),
    }


def make_grid(items: list[tuple[str, Path]], output_path: Path) -> None:
    if not items:
        return

    rows = (len(items) + GRID_COLUMNS - 1) // GRID_COLUMNS
    label_height = 18
    canvas = Image.new(
        "RGB",
        (
            GRID_COLUMNS * GRID_CELL_SIZE[0],
            rows * (GRID_CELL_SIZE[1] + label_height),
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)

    for index, (label, path) in enumerate(items):
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail(GRID_CELL_SIZE)

        column = index % GRID_COLUMNS
        row = index // GRID_COLUMNS
        x = column * GRID_CELL_SIZE[0]
        y = row * (GRID_CELL_SIZE[1] + label_height)
        paste_x = x + (GRID_CELL_SIZE[0] - image.width) // 2
        paste_y = y + (GRID_CELL_SIZE[1] - image.height) // 2
        canvas.paste(image, (paste_x, paste_y))
        draw.text((x + 3, y + GRID_CELL_SIZE[1] + 2), label, fill="black")

    canvas.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    data_root = args.data_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    marker = data_root / "PREPARED.ok"
    if not marker.is_file():
        raise FileNotFoundError(f"Missing preparation marker: {marker}")

    rng = np.random.default_rng(args.seed)
    records: list[dict] = []
    unreadable: list[dict] = []
    random_pool: list[tuple[str, Path]] = []

    for split, manifest_name in (
        ("train", "train_manifest.csv"),
        ("test", "test_manifest.csv"),
    ):
        manifest_path = data_root / manifest_name
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")

        manifest = pd.read_csv(manifest_path)
        sample_count = min(GRID_LIMIT // 2, len(manifest))
        sample_rows = set(
            rng.choice(len(manifest), sample_count, replace=False).tolist()
        )

        for position, row in enumerate(
            tqdm(
                manifest.itertuples(index=False),
                total=len(manifest),
                desc=f"Auditing Insect-mini {split}",
                ncols=80,
            )
        ):
            path = data_root / str(row.file_name)
            try:
                stats = inspect_image(path)
            except Exception as error:
                unreadable.append(
                    {
                        "split": split,
                        "row_index": int(row.row_index),
                        "file_name": str(row.file_name),
                        "error": repr(error),
                    }
                )
                continue

            fully_black = stats["maximum"] <= 1
            near_black = (
                not fully_black
                and stats["mean"] < 5.0
                and stats["p99"] < 15.0
            )
            if fully_black or near_black:
                records.append(
                    {
                        "split": split,
                        "row_index": int(row.row_index),
                        "file_name": str(row.file_name),
                        "status": "fully_black" if fully_black else "near_black",
                        **stats,
                    }
                )

            if position in sample_rows:
                random_pool.append((f"{split}:{row.row_index}", path))

    candidates_path = output_root / "black_candidates.csv"
    candidate_fields = [
        "split",
        "row_index",
        "file_name",
        "status",
        "minimum",
        "maximum",
        "mean",
        "std",
        "p99",
    ]
    with candidates_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=candidate_fields)
        writer.writeheader()
        writer.writerows(records)

    unreadable_path = output_root / "unreadable_images.csv"
    with unreadable_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("split", "row_index", "file_name", "error"),
        )
        writer.writeheader()
        writer.writerows(unreadable)

    candidate_grid_items = [
        (f"{record['status']}:{record['row_index']}", data_root / record["file_name"])
        for record in records[:GRID_LIMIT]
    ]
    make_grid(random_pool[:GRID_LIMIT], output_root / "random_samples.png")
    make_grid(candidate_grid_items, output_root / "black_candidates.png")

    fully_black_count = sum(record["status"] == "fully_black" for record in records)
    near_black_count = sum(record["status"] == "near_black" for record in records)
    summary = {
        "fully_black": fully_black_count,
        "near_black": near_black_count,
        "unreadable": len(unreadable),
        "random_sample_seed": args.seed,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== INSECT-MINI BLACK-IMAGE AUDIT =====")
    print(f"fully black images: {fully_black_count}")
    print(f"near-black candidates: {near_black_count}")
    print(f"unreadable images: {len(unreadable)}")
    print(f"output root: {output_root}")
    if fully_black_count == 0 and not unreadable:
        print("AUDIT RESULT: PASS")
    else:
        print("AUDIT RESULT: FAIL")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
