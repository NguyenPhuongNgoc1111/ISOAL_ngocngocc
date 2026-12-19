"""Validate Aircraft quotas, paired settings and the real shared CLI parser."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SOURCE), str(SOURCE / "experiments/transition_diagnostics")]
from prepare_aircraft_fraction import EXPECTED_SETTINGS, paired_args
from ours_no_t_matched import command_for
from round0_fraction_sweep_protocol import select_percent, validate_percent
import arguments


def reference_args():
    return dict(EXPECTED_SETTINGS, dataset="mammal", num_classes=246, num_super_classes=64,
                image_size=224, no_transition_matrix=True, output_dir="/reference",
                round0_full_path="/reference/initial.npy")


class AircraftFractionTest(unittest.TestCase):
    def test_quotas_and_seeded_indices_match_all_three_reviewed_profiles(self):
        labels = np.concatenate([np.full(64 if i < 33 else 65, i) for i in range(100)])
        for percent, quota in ((3, 2), (5, 4), (10, 7)):
            with self.subTest(percent=percent):
                actual, counts = select_percent(labels, percent, seed=17)
                np.testing.assert_array_equal(validate_percent(actual, labels, percent, 17), actual)
                self.assertEqual(len(actual), 100 * quota)
                self.assertEqual({row["round0_count"] for row in counts}, {quota})
                self.assertEqual(len(np.unique(actual)), len(actual))
                wrong = actual.copy()
                wrong[0], wrong[1] = wrong[1], wrong[0]
                with self.assertRaises(ValueError):
                    validate_percent(wrong, labels, percent, 17)

    def test_only_T_flag_and_output_differ_and_actual_CLI_accepts_all_six(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for percent in (3, 5, 10):
                root = base / str(percent)
                initial = root / "control/initial.npy"
                pair = paired_args(reference_args(), root, initial)
                different = {key for key in pair["w_T"]["args"]
                             if pair["w_T"]["args"][key] != pair["w_o_T"]["args"][key]}
                self.assertEqual(different, {"no_transition_matrix", "output_dir"})
                for variant, config in pair.items():
                    with self.subTest(percent=percent, variant=variant):
                        command = command_for(config["args"])
                        with patch.object(sys, "argv", command[1:]), patch.object(arguments, "set_device", lambda args: args.device):
                            parsed = vars(arguments.parse_option())
                        self.assertEqual(parsed, config["args"])
                        self.assertEqual(parsed["round0_full_path"], str(initial))
                        self.assertEqual(parsed["no_transition_matrix"], variant == "w_o_T")
                        self.assertEqual(parsed["ai_full_to_weak_mode"], "none")

    def test_changed_training_protocol_is_rejected(self):
        for key, value in (("budget", 500), ("cost_weak", .05), ("batch_size", 128),
                           ("seed", 1), ("round0_selection_seed", 42), ("no_ai_full", True),
                           ("transition_matrix_smoothing_alpha", .1)):
            with self.subTest(key=key):
                reference = reference_args()
                reference[key] = value
                with self.assertRaises(ValueError):
                    paired_args(reference, Path("/new"), Path("/new/initial.npy"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
