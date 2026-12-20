"""Check pool ordering, RNG, and acquisition with four local worker slots."""

from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ISO
from loader import set_unlabeled_loader
from parallel_features import collect_features, encode_batch


class ParallelFeaturesTest(unittest.TestCase):
    def test_serial_features_and_acquisition_match_with_uneven_last_batch(self):
        n, size, batch_size = 23, 16, 5
        images = np.random.default_rng(123).integers(0, 256, (n, size, size, 3), dtype=np.uint8)
        full = np.arange(n) % 3
        labels = {"full": full, "weak_gt": full % 2, "weak_pred": full % 2, "full_pred": full}
        model = nn.Module()
        model.encoder = nn.Sequential(nn.Flatten(), nn.Linear(3 * size * size, 8), nn.ReLU())
        model.head_weak, model.head_full = nn.Linear(8, 2), nn.Linear(8, 3)
        model.eval()
        feature_args = (model, images, labels, size, batch_size, 1, "cpu")
        initial_torch = torch.get_rng_state()
        initial_numpy = np.random.get_state()
        serial_features = ISO.get_norm_feat_and_prob(*feature_args)
        serial_feature_rng = torch.get_rng_state()

        def parallel(*args):
            loader = set_unlabeled_loader(images, labels, np.arange(n), size, batch_size, 1)
            tail_started = threading.Event()
            first = [True] * 4

            def on_slot(slot):
                def forward(batch):
                    if slot == 0 and first[slot]:
                        # Delay batch zero until a later slot receives the tail.
                        # This ensures results are not gathered in dispatch order.
                        if not tail_started.wait(10):
                            raise RuntimeError("The tail never reached another slot")
                    if not first[slot]:
                        tail_started.set()
                    first[slot] = False
                    return encode_batch(model, batch, torch.device("cpu"))
                return forward

            values, counts = collect_features(loader, n, [on_slot(slot) for slot in range(4)])
            self.assertTrue(all(count >= batch_size for count in counts))
            self.assertEqual(sum(counts), n)
            return values

        torch.set_rng_state(initial_torch)
        for original, updated in zip(serial_features, parallel(*feature_args)):
            np.testing.assert_array_equal(original, updated)
        self.assertTrue(torch.equal(torch.get_rng_state(), serial_feature_rng))

        initial_labels = np.zeros(n, dtype=int)
        initial_labels[[0, 5, 10]] = [1, 2, 3]
        query_args = dict(round=1, budget=1, cost_weak=0.1, X_train=images, y_train=labels,
                          val_loader=None, model=model, num_classes=3, num_super_classes=2,
                          optimizer="adam", lr=3e-5, image_size=size, batch_size=batch_size,
                          num_workers=1, num_epochs=1, uncertainty="margin", device="cpu",
                          round0_full_path=None, transition_matrix_weak_path=None,
                          transition_matrix_full_path=None, use_transition_matrix=False)
        scores = {"ai_weak": 1.0, "ai_full": 0.7, "human_full": 0.2}
        with patch.object(ISO, "get_expected_improvement", return_value=scores):
            torch.set_rng_state(initial_torch)
            np.random.set_state(initial_numpy)
            with patch.object(np.random, "choice", wraps=np.random.choice) as serial_choices:
                expected = ISO.query(annotation_type=initial_labels.copy(), **query_args)
            final_torch = torch.get_rng_state()
            final_numpy = np.random.get_state()
            torch.set_rng_state(initial_torch)
            np.random.set_state(initial_numpy)
            with patch.object(ISO, "get_norm_feat_and_prob", parallel):
                with patch.object(np.random, "choice", wraps=np.random.choice) as parallel_choices:
                    actual = ISO.query(annotation_type=initial_labels.copy(), **query_args)
        np.testing.assert_array_equal(actual, expected)
        self.assertGreater(serial_choices.call_count, 0)
        self.assertEqual(parallel_choices.call_count, serial_choices.call_count)
        for original, updated in zip(serial_choices.call_args_list, parallel_choices.call_args_list):
            np.testing.assert_array_equal(original.kwargs["p"], updated.kwargs["p"])
        self.assertTrue(torch.equal(torch.get_rng_state(), final_torch))
        np.testing.assert_equal(np.random.get_state(), final_numpy)

    def test_reject_reordered_pool_indices(self):
        batch = {"idx": np.array([1, 0]), "X": torch.zeros((2, 3, 16, 16))}
        with self.assertRaisesRegex(ValueError, "train-pool order"):
            collect_features([batch], 2, [lambda batch: self.fail("invalid batch was dispatched")])
