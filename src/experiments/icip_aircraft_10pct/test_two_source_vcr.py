"""Prove two-source ICIP VCR scores/weights/RNG and cached resume match serial."""
from pathlib import Path
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE), str(SOURCE / "experiments/parallel_vcr")]
import numpy as np
import torch
import ISO
from test_parallel_vcr import toy_inputs
from parallel_vcr import ParallelVCR, capture_rng, digest, restore_rng, weights_digest
from utils import set_reproductibility


class TwoSourceEquivalence(unittest.TestCase):
    def check_case(self, with_t):
        torch.set_num_threads(1)
        set_reproductibility(0)
        inputs = toy_inputs(with_t=with_t)
        inputs["annotation_type"][inputs["annotation_type"] == 2] = 0
        inputs["y_train"]["full_pred"][:] = -1
        inputs["transition_matrix_full"] = None
        initial = capture_rng("cpu")
        original_train, serial = ISO.train, []

        def record(*args, **kwargs):
            model, score, history = original_train(*args, **kwargs)
            serial.append((float(score), weights_digest(model)))
            return model, score, history

        ISO.train = record
        try:
            expected = ISO.get_expected_improvement(**inputs)
        finally:
            ISO.train = original_train
        expected_rng = capture_rng("cpu")
        restore_rng(initial, "cpu")
        with tempfile.TemporaryDirectory() as directory:
            backend = ParallelVCR(directory, ["cpu0", "cpu1", "cpu2", "cpu3"], cpu_test=True, check_weights=True)
            try:
                self.assertEqual(backend(**inputs), expected)
                self.assertEqual(digest(capture_rng("cpu")), digest(expected_rng))
                self.assertEqual(len(backend.last_results), 30)
                for index, (score, weights) in enumerate(serial):
                    observed = backend.last_results[str(index)]
                    self.assertEqual(observed["val_accuracy"], score)
                    self.assertEqual(observed["weights_digest"], weights)
                    self.assertNotEqual(observed["kind"], "ai_full")
                restore_rng(initial, "cpu")
                self.assertEqual(backend(**inputs), expected)
                self.assertEqual(digest(capture_rng("cpu")), digest(expected_rng))
            finally:
                backend.close()

    def test_weak_correction_matches_serial_and_cached_resume(self):
        self.check_case(True)

    def test_no_correction_matches_serial_and_cached_resume(self):
        self.check_case(False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
