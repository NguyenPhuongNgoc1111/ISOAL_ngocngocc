import copy
from pathlib import Path
import unittest

from ours_no_t_matched import command_for
from ours_oracle_seed17 import ALLOWED_DIFFERENCES, normalize_reference, oracle_args
from test_ours_no_t_matched import oracle_args as old_fixture


def baseline_manifest():
    args = old_fixture()
    args.update(no_transition_matrix=True, num_rounds=6, transition_matrix_smoothing_alpha=.1)
    del args["round0_selection_seed"]
    del args["transition_matrix_source"]
    return {"args": args, "round0_selection": {"selection_seed": 17}}


class OracleSeed17Test(unittest.TestCase):
    def test_legacy_seed_and_inactive_source_are_recovered(self):
        manifest = baseline_manifest()
        original = copy.deepcopy(manifest)
        args = normalize_reference(manifest, "mammal")
        self.assertEqual(args["round0_selection_seed"], 17)
        self.assertEqual(args["transition_matrix_source"], "round0")
        self.assertEqual(manifest, original)

    def test_oracle_preserves_training_and_acquisition_settings(self):
        reference = normalize_reference(baseline_manifest(), "mammal")
        candidate = oracle_args(reference, Path("/new_oracle"))
        changed = {key for key in reference if reference[key] != candidate[key]}
        self.assertEqual(changed, ALLOWED_DIFFERENCES)
        self.assertFalse(candidate["no_transition_matrix"])
        self.assertEqual(candidate["transition_matrix_source"], "oracle_train")
        self.assertEqual(candidate["transition_matrix_smoothing_alpha"], 0)
        self.assertEqual(candidate["num_rounds"], 6)
        for key in ("seed", "round0_selection_seed", "budget", "cost_weak", "num_rounds", "num_epochs", "optimizer", "lr", "model_backbone", "uncertainty", "ai_full_to_weak_mode"):
            self.assertEqual(reference[key], candidate[key])
        command = command_for(candidate)
        for flag in ("--no_transition_matrix", "--no_vlm_labels", "--no_ai_full", "--resume"):
            self.assertNotIn(flag, command)

    def test_seed42_baseline_is_rejected(self):
        manifest = baseline_manifest()
        manifest["round0_selection"]["selection_seed"] = 42
        with self.assertRaisesRegex(ValueError, "round0_selection_seed"):
            normalize_reference(manifest, "mammal")

    def test_wrong_budget_is_rejected(self):
        manifest = baseline_manifest()
        manifest["args"]["budget"] = 500
        with self.assertRaisesRegex(ValueError, "budget"):
            normalize_reference(manifest, "mammal")

    def test_insect_is_matched_to_insect_classes(self):
        manifest = baseline_manifest()
        manifest["args"].update(dataset="insect_mini", num_classes=190, num_super_classes=17)
        reference = normalize_reference(manifest, "insect_mini")
        candidate = oracle_args(reference, Path("/insect_oracle"))
        self.assertEqual(candidate["round0_full_path"], "/insect_oracle/round0_full_insect_mini.npy")


if __name__ == "__main__":
    unittest.main(verbosity=2)
