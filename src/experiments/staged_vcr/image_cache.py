"""Cache the frozen loaders' resized RGB arrays in their original row order."""

import argparse
import ast
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types

import numpy as np


# Directory and path expressions are evaluated in the original loader's scope.
DATASETS = {
    "cub200": ("load_cub_2011_train_test_as_numpy", "load_images",
               "images_folder", "{frame}['filepath']"),
    "aircraft": ("load_aircraft_train_test_as_numpy", "load_images_from_df",
                 "os.path.join(root_path, 'data', 'images')",
                 "{frame}['filepath']"),
    "mammal": ("load_inat21_mammal_as_numpy", "load_images",
               "data_root", "{frame}['file_name']"),
    "insect_mini": ("load_inat21_insect_mini_as_numpy", "load_images",
                    "data_root", "{frame}['file_name']"),
}


def dataset_hook(path, dataset):
    """Replace only the two bulk image reads, retaining labels and split logic."""
    entry, decode, root, paths = DATASETS[dataset]
    tree = ast.parse(path.read_text(), filename=str(path))
    loader, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == entry]
    decoder, = [node for node in (*tree.body, *loader.body)
                if isinstance(node, ast.FunctionDef) and node.name == decode]
    decoder_signature = hashlib.sha256(ast.dump(decoder).encode()).hexdigest()
    for split in ("train", "test"):
        frame = f"{split}_df"
        assignment, = [node for node in loader.body if isinstance(node, ast.Assign)
                       and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                       and node.targets[0].id == f"{split}_images"]
        call = assignment.value
        expected = (paths.format(frame=frame) if dataset == "cub200"
                    else frame if dataset == "aircraft"
                    else f"data_root, {frame}, image_size, {split!r}")
        reference = ast.parse(f"{decode}({expected})", mode="eval").body
        if ast.dump(call) != ast.dump(reference):
            raise ValueError(f"Frozen {dataset} {split} decoder call changed")
        expression = (
            f"_icip_cached_images({dataset!r}, {split!r}, {root}, {paths.format(frame=frame)}, "
            f"image_size, {decoder_signature!r}, lambda: {ast.unparse(call)})"
        )
        assignment.value = ast.copy_location(ast.parse(expression, mode="eval").body, call)
    return compile(ast.fix_missing_locations(tree), str(path), "exec")


class DeferredTestImages:
    """The VCR step creates a test loader but exits before consuming it."""

    def __init__(self, count):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        raise RuntimeError("A VCR-only stage attempted to read a test image")


def ordered_paths(dataset, root, paths):
    # CUB/iNat supply root-relative paths. Aircraft supplies paths relative to
    # the project (or absolute paths), so get names relative to its image root.
    paths = list(map(os.fspath, paths))
    if dataset == "aircraft":
        return [os.path.join("data", "images", os.path.relpath(path, root)) for path in paths]
    return [os.path.relpath(path, root) if os.path.isabs(path) else os.path.normpath(path)
            for path in paths]


def verify_split_order(names, split_plan):
    """Compare every train source index with the frozen train/val manifests."""
    plan = json.loads(Path(split_plan).read_text())
    for field, filename in (("train_indices", "train_manifest.csv"),
                            ("validation_indices", "validation_manifest.csv")):
        indices_path = Path(plan[field])
        indices = np.load(indices_path, allow_pickle=False)
        with indices_path.with_name(filename).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(indices) != len(rows):
            raise ValueError(f"Split manifest length changed: {filename}")
        for index, (source, row) in enumerate(zip(indices, rows)):
            if (not 0 <= source < len(names) or int(row["row_index"]) != index
                    or int(row["source_train_index"]) != source
                    or names[source] != row["file_name"]):
                raise ValueError(f"Image order differs from {filename} at row {index}")


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


class ImageCache:
    def __init__(self, directory, split_plan=None, skip_test=False, verify_only=False):
        self.directory = Path(directory)
        self.split_plan = split_plan
        self.skip_test = skip_test
        self.verify_only = verify_only

    def __call__(self, dataset, split, root, paths, size, decoder_signature, decode):
        started = time.monotonic()
        raw_paths = list(paths)
        if split == "test" and self.skip_test:
            return DeferredTestImages(len(raw_paths))
        names = ordered_paths(dataset, root, raw_paths)
        if split == "train" and self.split_plan:
            verify_split_order(names, self.split_plan)
        if self.verify_only:
            print(f"IMAGE_ORDER_VERIFIED {dataset} {split} count={len(names)}", flush=True)
            return DeferredTestImages(len(names))
        info = {
            "schema": 1, "dataset": dataset, "split": split,
            "root": str(Path(root).resolve()),
            "shape": [len(names), size, size, 3], "dtype": "uint8",
            "order_sha256": hashlib.sha256(canonical_json(names)).hexdigest(),
            "decoder_sha256": decoder_signature,
            "dataset_revision": os.environ.get("ICIP4_IMAGE_CACHE_REVISION", "original"),
            "pillow": importlib.metadata.version("Pillow"),
            "torchvision": importlib.metadata.version("torchvision"),
        }
        key = hashlib.sha256(canonical_json(info)).hexdigest()
        folder = self.directory / dataset / split
        folder.mkdir(parents=True, exist_ok=True)
        cache = folder / key
        with (folder / f"{key}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            hit = cache.is_dir()
            if not hit:
                with tempfile.TemporaryDirectory(dir=folder, prefix=f".{key}.") as staging:
                    staging = Path(staging)
                    # Publish pixels and manifest together after a complete write.
                    complete = staging / "complete"
                    complete.mkdir()
                    with (complete / "images.npy").open("wb") as stream:
                        images = decode()
                        if list(images.shape) != info["shape"] or images.dtype != np.uint8:
                            raise ValueError(f"Unexpected image array from {dataset} {split}")
                        np.save(stream, images, allow_pickle=False)
                        stream.flush()
                        os.fsync(stream.fileno())
                    (complete / "manifest.json").write_bytes(canonical_json(info) + b"\n")
                    complete.rename(cache)
            if json.loads((cache / "manifest.json").read_text()) != info:
                raise ValueError(f"Invalid image cache metadata: {cache}")
            images = np.load(cache / "images.npy", mmap_mode="r", allow_pickle=False)
            if list(images.shape) != info["shape"] or images.dtype != np.uint8:
                raise ValueError(f"Invalid image array in cache: {cache}")
        print(f"IMAGE_CACHE {'HIT' if hit else 'BUILT'} {dataset} {split} "
              f"count={len(names)} seconds={time.monotonic() - started:.2f}", flush=True)
        return images


def install_dataset_hook(path, dataset, cache):
    if dataset in sys.modules:
        raise RuntimeError(f"Image cache must be installed before importing {dataset}")
    module = types.ModuleType(dataset)
    module.__file__ = str(path)
    module._icip_cached_images = cache
    exec(dataset_hook(path, dataset), vars(module))
    sys.modules[dataset] = module
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--split-plan", type=Path)
    parser.add_argument("--verify-order", action="store_true")
    args = parser.parse_args()
    source, project = args.source.resolve(), args.project.resolve()
    cache_path = args.cache.resolve() if args.cache else project / "dataset/resized_image_cache"
    split_plan = args.split_plan.resolve() if args.split_plan else None
    sys.path.insert(0, str(source))
    os.chdir(project)
    hook = ImageCache(cache_path, split_plan, verify_only=args.verify_order)
    module = install_dataset_hook(source / f"{args.dataset}.py", args.dataset, hook)
    getattr(module, DATASETS[args.dataset][0])(use_vlm_labels=False)


if __name__ == "__main__":
    main()
