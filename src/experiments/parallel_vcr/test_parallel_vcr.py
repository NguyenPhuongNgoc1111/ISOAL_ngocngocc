"""Meaningful serial/parallel equivalence tests using the unchanged trainer."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).parent))

import ISO
from loader import set_test_loader
from utils import set_reproductibility
from parallel_vcr import ParallelVCR, capture_rng, digest, restore_rng, weights_digest


class TinyModel(nn.Module):
    def __init__(self, num_classes=3, num_super_classes=2, image_size=16):
        super().__init__()
        self.model_backbone = "test_tiny"
        self.num_classes, self.num_super_classes, self.image_size = num_classes, num_super_classes, image_size
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(3 * image_size * image_size, 8), nn.ReLU())
        self.head_weak = nn.Linear(8, num_super_classes)
        self.head_full = nn.Linear(8, num_classes)

    def forward(self, images):
        features = self.encoder(images)
        return features, self.head_weak(features), self.head_full(features)

    def init(self):
        return TinyModel(self.num_classes, self.num_super_classes, self.image_size)


def toy_inputs(device="cpu", with_t=False, image_size=16):
    rng = np.random.default_rng(123)
    X = rng.integers(0, 256, (24, image_size, image_size, 3), dtype=np.uint8)
    full = np.arange(24) % 3
    weak = full % 2
    labels = {"full": full, "weak_gt": weak, "weak_pred": (weak + (np.arange(24) % 5 == 0)) % 2,
              "full_pred": (full + (np.arange(24) % 4 == 0)) % 3}
    validation = {key: value[:6].copy() for key, value in labels.items()}
    loader = set_test_loader(X[:6], validation, image_size=image_size, batch_size=8, num_workers=1)
    return dict(X_train=X, y_train=labels, annotation_type=np.repeat([1, 2, 3], 8),
                val_loader=loader, model=TinyModel(image_size=image_size), num_classes=3, num_super_classes=2,
                optimizer="adam", lr=3e-5, image_size=image_size, batch_size=8, num_workers=1,
                num_epochs=1, device=device, seed=0,
                transition_matrix_weak=np.array([[.8, .2], [.1, .9]]) if with_t else None,
                transition_matrix_full=np.array([[.8, .1, .1], [.1, .8, .1], [.1, .1, .8]]) if with_t else None)


class SerialParallelEquivalence(unittest.TestCase):
    def check_case(self, with_t):
        torch.set_num_threads(1)
        set_reproductibility(0)
        inputs = toy_inputs(with_t=with_t)
        initial = capture_rng("cpu")
        original_train = ISO.train
        serial = []

        def record_fit(*args, **kwargs):
            model, score, history = original_train(*args, **kwargs)
            serial.append({"val_accuracy": score, "weights_digest": weights_digest(model)})
            return model, score, history

        ISO.train = record_fit
        try:
            expected = ISO.get_expected_improvement(**inputs)
        finally:
            ISO.train = original_train
        expected_rng = capture_rng("cpu")
        restore_rng(initial, "cpu")
        with tempfile.TemporaryDirectory() as directory:
            backend = ParallelVCR(directory, ["cpu0", "cpu1", "cpu2", "cpu3"], cpu_test=True, check_weights=True)
            try:
                actual = backend(**inputs)
                self.assertEqual(actual, expected)
                self.assertEqual(digest(capture_rng("cpu")), digest(expected_rng))
                self.assertEqual(len(backend.last_results), 45)
                for index, reference in enumerate(serial):
                    observed = backend.last_results[str(index)]
                    self.assertEqual(observed["val_accuracy"], reference["val_accuracy"])
                    self.assertEqual(observed["weights_digest"], reference["weights_digest"])
                    self.assertEqual(observed["rng_audit"], "PASS")
                # A resumed VCR call must use the same already-computed scores
                # and leave the parent RNG at precisely the original endpoint.
                restore_rng(initial, "cpu")
                self.assertEqual(backend(**inputs), expected)
                self.assertEqual(digest(capture_rng("cpu")), digest(expected_rng))
            finally:
                backend.close()

    def test_no_t_all_45_fits_and_cached_resume_match_serial(self):
        self.check_case(False)

    def test_with_t_all_45_fits_and_cached_resume_match_serial(self):
        self.check_case(True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
