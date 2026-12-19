"""Check that the no-T control preserves the Oracle pilot protocol."""

import copy
from pathlib import Path
import tempfile
import unittest

from ours_no_t_matched import (
    ALLOWED_DIFFERENCES, command_for, ensure_fresh_output,
    matched_args, validate_reference_args,
)


def oracle_args():
    return {
        "dataset": "mammal", "budget": 100, "cost_weak": .02,
        "cost_human_weak": .1, "seed": 0, "round0_selection_seed": 42,
        "num_rounds": 5, "num_epochs": 50, "model_backbone": "vit_b_16",
        "optimizer": "adam", "lr": 3e-5, "batch_size": 32, "num_workers": 4,
        "uncertainty": "margin", "transition_matrix_source": "oracle_train",
        "transition_matrix_smoothing_alpha": 0.0, "ai_full_to_weak_mode": "none",
        "no_ai_full": False, "no_vlm_labels": False, "no_transition_matrix": False,
        "resume": False, "num_classes": 246, "num_super_classes": 64,
        "image_size": 224, "device": "cuda:0", "output_dir": "/reference",
        "round0_full_path": "/reference/round0_full_mammal.npy",
    }


class MatchedNoTTest(unittest.TestCase):
    def test_training_and_acquisition_settings_preserved(self):
        reference = oracle_args()
        validate_reference_args(reference, "mammal")
        unchanged = copy.deepcopy(reference)
        candidate = matched_args(reference, Path("/new_no_T"))
        self.assertEqual(reference, unchanged)
        self.assertEqual({k for k in reference if reference[k] != candidate[k]}, ALLOWED_DIFFERENCES)
        for key in ("seed", "round0_selection_seed", "budget", "cost_weak", "num_epochs",
                    "num_rounds", "model_backbone", "optimizer", "lr", "uncertainty",
                    "batch_size", "num_workers", "ai_full_to_weak_mode"):
            self.assertEqual(reference[key], candidate[key])

    def test_command_keeps_both_vlm_actions_and_disables_only_correction(self):
        candidate = matched_args(oracle_args(), Path("/new_no_T"))
        command = command_for(candidate)
        self.assertIn("--no_transition_matrix", command)
        for forbidden in ("--no_ai_full", "--no_vlm_labels", "--resume"):
            self.assertNotIn(forbidden, command)
        for key in ("num_epochs", "num_rounds", "cost_weak", "round0_selection_seed", "seed"):
            self.assertEqual(command[command.index("--" + key) + 1], str(candidate[key]))

    def test_seed17_reference_rejected(self):
        reference = oracle_args()
        reference["round0_selection_seed"] = 17
        with self.assertRaisesRegex(ValueError, "round0_selection_seed"):
            validate_reference_args(reference, "mammal")

    def test_wrong_budget_or_action_space_rejected(self):
        for key, value in (("budget", 500), ("no_ai_full", True), ("cost_weak", .05), ("num_rounds", 6)):
            reference = oracle_args()
            reference[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_reference_args(reference, "mammal")

    def test_insect_uses_its_own_class_counts(self):
        reference = oracle_args()
        reference.update(dataset="insect_mini", num_classes=190, num_super_classes=17,
                         round0_full_path="/reference/round0_full_insect_mini.npy")
        validate_reference_args(reference, "insect_mini")
        candidate = matched_args(reference, Path("/insect_no_T"))
        self.assertEqual(candidate["round0_full_path"], "/insect_no_T/round0_full_insect_mini.npy")

    def test_nonempty_output_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "seed0"
            ensure_fresh_output(output)
            output.mkdir()
            ensure_fresh_output(output)
            (output / "round_metrics.csv").write_text("existing experiment")
            with self.assertRaises(FileExistsError):
                ensure_fresh_output(output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
