"""CPU checks of sampling, paired settings and the actual R0 query path."""

import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ours_round0_ten_percent import paired_arguments
from round0_fraction_protocol import (
    estimate_selected_matrix, file_sha256, install_fraction_initialization,
    select_ten_percent, validate_ten_percent,
)
from test_ours_no_t_matched import oracle_args


class SamplingAndPairTest(unittest.TestCase):
    def test_quota_is_per_class_and_rounds_up_without_replacement(self):
        labels = np.repeat([0, 2, 7], [1, 21, 50])
        indices, counts = select_ten_percent(labels)
        self.assertEqual([row["round0_count"] for row in counts], [1, 3, 5])
        self.assertEqual(len(indices), 9)
        self.assertEqual(len(np.unique(indices)), 9)
        self.assertEqual(np.bincount(labels[indices], minlength=8).tolist(), [1, 0, 3, 0, 0, 0, 0, 5])

    def test_seeded_selection_is_repeatable_without_changing_global_rng(self):
        labels = np.repeat(np.arange(3), [20, 30, 50])
        np.random.seed(123)
        expected = np.random.random(5)
        np.random.seed(123)
        first, _ = select_ten_percent(labels, seed=17)
        np.testing.assert_array_equal(np.random.random(5), expected)
        np.testing.assert_array_equal(first, select_ten_percent(labels, seed=17)[0])
        self.assertFalse(np.array_equal(first, select_ten_percent(labels, seed=42)[0]))

    def test_invalid_or_wrong_seeded_indices_are_rejected(self):
        labels = np.repeat(np.arange(3), [20, 30, 50])
        indices, _ = select_ten_percent(labels)
        validate_ten_percent(indices, labels)
        for wrong in (np.append(indices, indices[0]), indices[::-1],
                      select_ten_percent(labels, 42)[0], np.array([-1]), np.array([100])):
            with self.assertRaises(ValueError):
                validate_ten_percent(wrong, labels)

    def test_calibration_uses_only_selected_available_predictions(self):
        matrix, available = estimate_selected_matrix(
            np.array([0, 0, 1, 1, 2]), np.array([0, 1, 1, -1, 0]),
            np.array([0, 2, 3]), 3)
        np.testing.assert_array_equal(matrix, np.diag([1.0, 1.0, 0.0]))
        self.assertEqual(available, 2)

    def test_pair_changes_only_T_switch_and_output(self):
        reference = oracle_args()
        reference.update(seed=0, round0_selection_seed=17, num_rounds=6)
        original = copy.deepcopy(reference)
        pair = paired_arguments(reference, Path("/experiment"), Path("/shared/round0.npy"))
        with_t, no_t = (pair[key]["args"] for key in ("w_T", "w_o_T"))
        changed = {key for key in with_t if with_t[key] != no_t[key]}
        self.assertEqual(changed, {"output_dir", "no_transition_matrix"})
        self.assertFalse(with_t["no_transition_matrix"])
        self.assertTrue(no_t["no_transition_matrix"])
        self.assertEqual(with_t["round0_full_path"], "/shared/round0.npy")
        self.assertEqual(with_t["transition_matrix_source"], "round0")
        self.assertEqual(with_t["transition_matrix_smoothing_alpha"], 0.0)
        self.assertEqual(with_t["num_rounds"], 6)
        self.assertEqual(reference, original)


class InitializationAdapterTest(unittest.TestCase):
    def test_existing_core_gets_variable_class_counts_and_correct_manifest(self):
        labels = np.repeat(np.arange(3), [20, 30, 50])
        indices, counts = select_ten_percent(labels)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "round0.npy"
            np.save(initial, indices)
            args = {"output_dir": str(root), "no_transition_matrix": True}
            plan = {"dataset": "mammal", "initial_path": str(initial),
                    "initial_sha256": file_sha256(initial), "initial_count": 10,
                    "pool_count": 100, "per_class_counts": counts, "plan_path": "/plan.json",
                    "core_code_sha256": {}, "protocol_code_sha256": {},
                    "variants": {"w_o_T": {"args": args}}}

            def original_manifest(*unused):
                (root / "run_manifest.json").write_text(json.dumps({
                    "round0_selection": {"samples_per_class": 3},
                    "transition_matrix_calibration": {"source": "round0"}}))

            train = object()
            engine = SimpleNamespace(ROUND0_SAMPLES_PER_CLASS=3,
                                     parse_option=lambda: argparse.Namespace(**args),
                                     write_run_manifest=original_manifest, query=lambda: None,
                                     train=train)
            install_fraction_initialization(engine, plan, "w_o_T")
            self.assertIs(engine.train, train)
            self.assertIsNone(engine.ROUND0_SAMPLES_PER_CLASS)
            np.testing.assert_array_equal(engine.initial_mammal(
                labels_full=labels, k=None, seed=17, save_dir=root, index_filename="round0.npy"), indices)
            np.testing.assert_array_equal(engine.validate_round0_indices(indices, labels, None), indices)
            engine.write_run_manifest(engine.parse_option(), {}, "VLM-Weak", 0.02, initial)
            manifest = json.loads((root / "run_manifest.json").read_text())
            self.assertIsNone(manifest["round0_selection"]["samples_per_class"])
            self.assertEqual(manifest["round0_selection"]["human_full_count"], 10)
            self.assertEqual(manifest["round0_selection"]["fraction"], 0.1)
            self.assertFalse(manifest["transition_matrix_calibration"]["enabled"])
            self.assertEqual(manifest["transition_matrix_calibration"]["calibration_samples"], 0)


class ActualQueryIntegrationTest(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from ISO import query
        self.query = query
        self.full = np.repeat(np.arange(3), [20, 30, 50])
        self.weak = (self.full == 2).astype(int)
        self.indices, _ = select_ten_percent(self.full)
        full_pred = (self.full + 1) % 3
        weak_pred = 1 - self.weak
        full_pred[self.indices] = self.full[self.indices]
        weak_pred[self.indices] = self.weak[self.indices]
        full_pred[self.indices[0]] = -1
        weak_pred[self.indices[-1]] = -1
        self.labels = {"full": self.full, "weak_gt": self.weak,
                       "full_pred": full_pred, "weak_pred": weak_pred}

    def invoke(self, root, with_t):
        initial = root / "round0.npy"
        np.save(initial, self.indices)
        return self.query(round=0, budget=100, cost_weak=0.02, X_train=np.zeros((100, 1)),
                          y_train=self.labels, annotation_type=np.zeros(100, dtype=int),
                          val_loader=None, model=None, num_classes=3, num_super_classes=2,
                          optimizer="adam", lr=3e-5, image_size=224, batch_size=32,
                          num_workers=0, num_epochs=50, uncertainty="margin", device="cpu",
                          round0_full_path=str(initial),
                          transition_matrix_weak_path=str(root / "weak.npy"),
                          transition_matrix_full_path=str(root / "full.npy"),
                          use_transition_matrix=with_t, transition_matrix_smoothing_alpha=0.0,
                          seed=0, ai_full_to_weak_mode="none", transition_matrix_source="round0")

    def test_both_actual_matrices_use_R0_subset_instead_of_whole_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            allocation = self.invoke(root, True)
            np.testing.assert_array_equal(np.flatnonzero(allocation == 3), np.sort(self.indices))
            for kind, gt, pred, classes in (
                ("full", self.full, self.labels["full_pred"], 3),
                ("weak", self.weak, self.labels["weak_pred"], 2)):
                actual = np.load(root / f"{kind}.npy")
                selected, _ = estimate_selected_matrix(gt, pred, self.indices, classes)
                oracle, _ = estimate_selected_matrix(gt, pred, np.arange(100), classes)
                np.testing.assert_array_equal(actual, selected)
                self.assertFalse(np.allclose(actual, oracle))

    def test_actual_no_T_query_uses_same_Human_Full_set_and_creates_no_matrix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            allocation = self.invoke(root, False)
            np.testing.assert_array_equal(np.flatnonzero(allocation == 3), np.sort(self.indices))
            self.assertEqual(int(np.sum(allocation != 0)), len(self.indices))
            self.assertFalse((root / "weak.npy").exists())
            self.assertFalse((root / "full.npy").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
