"""Regression checks for image/label alignment across the four frozen loaders."""

from contextlib import contextmanager, redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from image_cache import DATASETS, ImageCache, dataset_hook, verify_split_order


SOURCE = Path(__file__).resolve().parents[2]


@contextmanager
def chdir(path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def fixture(module, dataset, project):
    if dataset == "cub200":
        root = project / "dataset/cub/CUB_200_2011"
        root.mkdir(parents=True)
        names = ["001.Example_species/z.jpg", "001.Example_species/a.jpg",
                 "001.Example_species/test.jpg"]
        (root / "images.txt").write_text("".join(f"{i} {name}\n" for i, name in enumerate(names, 1)))
        (root / "image_class_labels.txt").write_text("1 1\n2 1\n3 1\n")
        (root / "train_test_split.txt").write_text("1 1\n2 1\n3 0\n")
        module.download_cub_2011 = lambda: None
        root /= "images"
    elif dataset == "aircraft":
        root = project / "dataset/fgvc-aircraft/fgvc-aircraft-2013b/data/images"
        names = ["z.jpg", "a.jpg", "test.jpg"]
        frame = pd.DataFrame({"filepath": [str(root / name) for name in names],
                              "full_label_str": ["Example"] * 3, "weak_label_str": ["Maker"] * 3})
        module.download_and_extract = lambda: None
        module.read_metadata_df = lambda _, split: frame.iloc[:2] if split == "trainval" else frame.iloc[2:]
    else:
        root = project / "images"
        names = ["z.jpg", "a.jpg", "test.jpg"]
        frame = pd.DataFrame({"file_name": names})

        def metadata(use_vlm_labels):
            return (root, frame.iloc[:2], frame.iloc[2:], np.array([1, 1]), np.array([3, 3]),
                    np.array([7, 8]), np.array([9, 4]), np.array([1]), np.array([3]))

        setattr(module, f"load_{dataset}_metadata", metadata)
    for index, name in enumerate(names):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.random.default_rng(index).integers(0, 256, size=(25, 41, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(path)


class ImageCacheTest(unittest.TestCase):
    def test_exact_pixels_labels_and_warm_cache_for_each_dataset(self):
        for dataset, (entry, *_) in DATASETS.items():
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as work:
                project = Path(work)
                path = SOURCE / f"{dataset}.py"
                baseline = types.ModuleType(dataset)
                cached = types.ModuleType(dataset)
                exec(compile(path.read_text(), str(path), "exec"), vars(baseline))
                exec(dataset_hook(path, dataset), vars(cached))
                fixture(baseline, dataset, project)
                for name in ("download_cub_2011", "download_and_extract",
                             "read_metadata_df", f"load_{dataset}_metadata"):
                    if hasattr(baseline, name):
                        setattr(cached, name, getattr(baseline, name))
                cached._icip_cached_images = ImageCache(project / "cache")
                with chdir(project), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    old = getattr(baseline, entry)(image_size=16)
                    first = getattr(cached, entry)(image_size=16)
                    with patch.object(Image, "open", side_effect=AssertionError("cache reopened a JPEG")) as jpeg:
                        second = getattr(cached, entry)(image_size=16)
                        jpeg.assert_not_called()
                    cached._icip_cached_images = ImageCache(project / "cache", skip_test=True)
                    vcr = getattr(cached, entry)(image_size=16)
                for actual in (first, second):
                    for expected, observed in zip(old, actual):
                        np.testing.assert_array_equal(expected, observed)
                self.assertEqual(len(vcr[5]), len(old[5]))
                with self.assertRaisesRegex(RuntimeError, "VCR-only"):
                    vcr[5][0]
                self.assertFalse(np.array_equal(first[0][0], first[0][1]))

    def test_reject_same_class_rows_in_a_different_order(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            files = {}
            for split, source, name in (("train", 1, "second.jpg"), ("validation", 0, "first.jpg")):
                indices = root / f"{split}_indices.npy"
                np.save(indices, np.array([source]))
                files[f"{split}_indices"] = str(indices)
                (root / f"{split}_manifest.csv").write_text(
                    f"row_index,source_train_index,file_name\n0,{source},{name}\n")
            plan = root / "plan.json"
            plan.write_text(json.dumps(files))
            verify_split_order(["first.jpg", "second.jpg"], plan)
            with self.assertRaisesRegex(ValueError, "Image order differs"):
                verify_split_order(["second.jpg", "first.jpg"], plan)
