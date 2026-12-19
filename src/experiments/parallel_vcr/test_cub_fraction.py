"""Check all four CUB200 CLI profiles and its dataset-specific initialization API."""

import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SOURCE), str(SOURCE / "experiments/transition_diagnostics")]
from prepare_cub_fraction import EXPECTED_SETTINGS, paired_args
from ours_no_t_matched import command_for
from round0_fraction_sweep_protocol import select_percent
from train_cub_fraction import install_cub_fraction_initialization
import arguments


def reference():
    return dict(EXPECTED_SETTINGS, dataset="mammal", num_classes=246, num_super_classes=64,
                image_size=224, no_transition_matrix=True, output_dir="/reference",
                round0_full_path="/reference/initial.npy")


class CubFractionTest(unittest.TestCase):
    def setUp(self):
        self.labels = np.concatenate([np.full(27 if i < 6 else 28, i) for i in range(200)])

    def test_per_class_quotas_and_all_four_real_CLI_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            for percent, quota in ((3, 1), (5, 2)):
                selected, counts = select_percent(self.labels, percent, seed=17)
                self.assertEqual(len(selected), 200 * quota)
                self.assertEqual(len(np.unique(selected)), len(selected))
                self.assertEqual({row["round0_count"] for row in counts}, {quota})
                root = Path(directory) / str(percent)
                pair = paired_args(reference(), root, root / "initial.npy")
                self.assertEqual({key for key in pair["w_T"]["args"] if pair["w_T"]["args"][key] != pair["w_o_T"]["args"][key]},
                                 {"no_transition_matrix", "output_dir"})
                for variant, config in pair.items():
                    with self.subTest(percent=percent, variant=variant):
                        command = command_for(config["args"])
                        with patch.object(sys, "argv", command[1:]), patch.object(arguments, "set_device", lambda args: args.device):
                            self.assertEqual(vars(arguments.parse_option()), config["args"])

    def test_percentage_initializer_binds_to_initial_cub_and_rejects_changed_indices(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for percent in (3, 5):
                selected, _ = select_percent(self.labels, percent, seed=17)
                initial = root / f"initial{percent}.npy"
                np.save(initial, selected, allow_pickle=False)
                pair = paired_args(reference(), root / str(percent), initial)
                plan = dict(dataset="cub200", percent=percent, initial_path=str(initial),
                            initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(), variants=pair)
                for variant in ("w_T", "w_o_T"):
                    engine = SimpleNamespace(ROUND0_SAMPLES_PER_CLASS=3, parse_option=lambda: None,
                                             write_run_manifest=lambda *args: None, query=lambda *args: None,
                                             initial_cub=lambda *args: self.fail("Original fixed-quota initialization was used"))
                    install_cub_fraction_initialization(engine, plan, variant)
                    actual = engine.initial_cub(self.labels, k=None, seed=17, save_dir=str(root), index_filename=initial.name)
                    np.testing.assert_array_equal(actual, selected)
                    self.assertIsNone(engine.ROUND0_SAMPLES_PER_CLASS)
                    with self.assertRaises(ValueError):
                        engine.initial_cub(self.labels, k=3, seed=17, save_dir=str(root), index_filename=initial.name)
                    changed = selected.copy()
                    changed[0] = len(self.labels)
                    with self.assertRaises(ValueError):
                        engine.validate_round0_indices(changed, self.labels, None)

    def test_changed_budget_seed_or_annotation_protocol_is_rejected(self):
        for key, value in (("budget", 500), ("seed", 1), ("round0_selection_seed", 42),
                           ("batch_size", 128), ("cost_weak", .05), ("no_ai_full", True)):
            with self.subTest(key=key):
                args = reference()
                args[key] = value
                with self.assertRaises(ValueError):
                    paired_args(args, Path("/new"), Path("/new/initial.npy"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
