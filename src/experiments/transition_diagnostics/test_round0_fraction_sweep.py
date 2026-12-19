"""Sampling/provenance tests and real-query checks for the 3%/5% sweep."""

import argparse
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ours_round0_fraction_sweep import experiment_root, paired_arguments
from round0_fraction_protocol import select_ten_percent
from round0_fraction_sweep_protocol import (
    file_sha256, install_fraction_initialization, select_percent, validate_percent,
)
from test_ours_no_t_matched import oracle_args
import test_round0_ten_percent as ten_percent_tests


class FractionSweepSamplingTest(unittest.TestCase):
    def test_round_up_quotas_for_both_percentages_in_each_class(self):
        labels = np.repeat([0, 4, 9], [30, 61, 99])
        for percent, expected in ((3, [1, 2, 3]), (5, [2, 4, 5])):
            with self.subTest(percent=percent):
                indices, counts = select_percent(labels, percent)
                self.assertEqual([row["round0_count"] for row in counts], expected)
                self.assertEqual([int(np.sum(labels[indices] == c)) for c in (0, 4, 9)], expected)
                self.assertEqual(len(indices), len(np.unique(indices)))

    def test_same_sampling_algorithm_reproduces_existing_ten_percent_indices(self):
        labels = np.repeat(np.arange(4), [30, 61, 99, 303])
        old, old_counts = select_ten_percent(labels, seed=17)
        new, counts = select_percent(labels, 10, seed=17)
        np.testing.assert_array_equal(new, old)
        self.assertEqual(counts, old_counts)

    def test_repeatable_seed_without_mutating_training_rng(self):
        labels = np.repeat(np.arange(3), [100, 300, 1000])
        for percent in (3, 5):
            np.random.seed(123)
            expected = np.random.random(4)
            np.random.seed(123)
            indices, _ = select_percent(labels, percent, seed=17)
            np.testing.assert_array_equal(np.random.random(4), expected)
            np.testing.assert_array_equal(indices, select_percent(labels, percent, seed=17)[0])
            self.assertFalse(np.array_equal(indices, select_percent(labels, percent, seed=42)[0]))

    def test_invalid_percentages_and_wrong_initial_sets_are_rejected(self):
        labels = np.repeat(np.arange(3), [30, 61, 99])
        for percent in (0, -1, 101, True, 3.0):
            with self.assertRaises(ValueError):
                select_percent(labels, percent)
        for percent in (3, 5):
            indices, _ = select_percent(labels, percent)
            validate_percent(indices, labels, percent)
            for wrong in (np.append(indices, indices[0]), indices[::-1], np.array([-1]),
                          select_percent(labels, percent, seed=42)[0]):
                with self.assertRaises(ValueError):
                    validate_percent(wrong, labels, percent)

    def test_matched_pair_and_distinct_result_roots(self):
        reference = oracle_args()
        reference.update(seed=0, round0_selection_seed=17, num_rounds=6)
        original = copy.deepcopy(reference)
        roots = set()
        for dataset in ("mammal", "insect_mini"):
            for percent in (3, 5):
                root = experiment_root(Path("/result/B_100"), dataset, percent)
                roots.add(str(root))
                self.assertIn(f"0p{percent:02d}_seed17", str(root))
                pair = paired_arguments(reference, root, root / "control/round0.npy")
                with_t, no_t = (pair[key]["args"] for key in ("w_T", "w_o_T"))
                self.assertEqual({key for key in with_t if with_t[key] != no_t[key]},
                                 {"output_dir", "no_transition_matrix"})
                self.assertFalse(with_t["no_transition_matrix"])
                self.assertTrue(no_t["no_transition_matrix"])
                self.assertEqual(with_t["transition_matrix_source"], "round0")
                self.assertEqual(with_t["transition_matrix_smoothing_alpha"], 0.0)
                self.assertEqual(with_t["num_rounds"], 6)
        self.assertEqual(len(roots), 4)
        self.assertEqual(reference, original)


class FractionSweepAdapterTest(unittest.TestCase):
    def test_fraction_initializer_and_manifest_use_the_requested_percent(self):
        labels = np.repeat(np.arange(3), [30, 61, 99])
        for percent in (3, 5):
            with self.subTest(percent=percent), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                initial = root / "initial.npy"
                indices, counts = select_percent(labels, percent)
                np.save(initial, indices)
                args = {"output_dir": str(root), "no_transition_matrix": True}
                plan = {"dataset": "insect_mini", "percent": percent, "fraction": percent / 100,
                        "protocol_name": f"round0_fraction_0p{percent:02d}_seed17",
                        "initial_path": str(initial), "initial_sha256": file_sha256(initial),
                        "initial_count": len(indices), "pool_count": len(labels),
                        "per_class_counts": counts, "plan_path": "/plan.json",
                        "core_code_sha256": {}, "protocol_code_sha256": {},
                        "variants": {"w_o_T": {"args": args}}}

                def original_manifest(*unused):
                    (root / "run_manifest.json").write_text(json.dumps({
                        "round0_selection": {"samples_per_class": 3},
                        "transition_matrix_calibration": {"source": "round0"}}))

                train = object()
                engine = SimpleNamespace(ROUND0_SAMPLES_PER_CLASS=3, train=train,
                                         parse_option=lambda: argparse.Namespace(**args),
                                         write_run_manifest=original_manifest, query=lambda: None)
                install_fraction_initialization(engine, plan, "w_o_T")
                self.assertIs(engine.train, train)
                np.testing.assert_array_equal(engine.initial_insect_mini(
                    labels, k=None, seed=17, save_dir=root, index_filename="initial.npy"), indices)
                engine.write_run_manifest(engine.parse_option(), {}, "VLM-Weak", 0.02, initial)
                manifest = json.loads((root / "run_manifest.json").read_text())
                self.assertEqual(manifest["round0_selection"]["percent"], percent)
                self.assertEqual(manifest["round0_selection"]["fraction"], percent / 100)
                self.assertEqual(manifest["round0_selection"]["human_full_count"], len(indices))
                self.assertIsNone(manifest["round0_selection"]["samples_per_class"])
                self.assertEqual(manifest["experiment_protocol"]["name"], plan["protocol_name"])
                self.assertFalse(manifest["transition_matrix_calibration"]["enabled"])


class CoreQuery3PercentTest(ten_percent_tests.ActualQueryIntegrationTest):
    percent = 3

    def setUp(self):
        super().setUp()
        self.indices, _ = select_percent(self.full, self.percent, seed=17)
        full_pred, weak_pred = (self.full + 1) % 3, 1 - self.weak
        full_pred[self.indices] = self.full[self.indices]
        weak_pred[self.indices] = self.weak[self.indices]
        full_pred[self.indices[0]] = -1
        weak_pred[self.indices[-1]] = -1
        self.labels.update(full_pred=full_pred, weak_pred=weak_pred)


class CoreQuery5PercentTest(CoreQuery3PercentTest):
    percent = 5


if __name__ == "__main__":
    unittest.main(verbosity=2)
