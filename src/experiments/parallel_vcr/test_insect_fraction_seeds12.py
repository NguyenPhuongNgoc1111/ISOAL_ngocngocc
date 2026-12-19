"""Verify Insect seed isolation, real CLI profiles, R0 hooks and submission scope."""

import copy
import hashlib
import json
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
import arguments
import prepare_insect_fraction_seeds12 as insect
from round0_fraction_sweep_protocol import install_fraction_initialization, select_percent


def reference():
    return dict(insect.reviewed.EXPECTED_SETTINGS, dataset="insect_mini", num_classes=190,
                num_super_classes=17, image_size=224, no_transition_matrix=True,
                output_dir="/reference/seed0", round0_full_path="/reference/initial.npy")


class InsectSeedsTest(unittest.TestCase):
    def test_all_12_real_CLI_profiles_are_seed1_seed2_with_same_R0_and_pair_settings(self):
        outputs = set()
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            for percent in insect.PERCENTS:
                root = insect.reviewed.experiment_root(project, "insect_mini", percent)
                initial = root / "control/initial.npy"
                for seed in insect.SEEDS:
                    original = reference()
                    pair = insect.reviewed.paired_args(original, root, initial, seed)
                    self.assertEqual(original, reference())
                    self.assertEqual({key for key in pair["w_T"]["args"]
                                      if pair["w_T"]["args"][key] != pair["w_o_T"]["args"][key]},
                                     {"no_transition_matrix", "output_dir"})
                    for variant, config in pair.items():
                        with self.subTest(percent=percent, seed=seed, variant=variant):
                            command = insect.reviewed.command_for(config["args"])
                            with patch.object(sys, "argv", command[1:]), patch.object(arguments, "set_device", lambda args: args.device):
                                self.assertEqual(vars(arguments.parse_option()), config["args"])
                            self.assertEqual(config["args"]["seed"], seed)
                            self.assertEqual(config["args"]["round0_selection_seed"], 17)
                            self.assertEqual(config["args"]["round0_full_path"], str(initial))
                            outputs.add(config["output_dir"])
        self.assertEqual(len(outputs), 12)

    def test_actual_insect_initializer_is_identical_across_training_seeds(self):
        labels = np.repeat(np.arange(3), [48, 300, 1000])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for percent in insect.PERCENTS:
                selected, _ = select_percent(labels, percent, seed=17)
                initial = root / f"initial{percent}.npy"
                np.save(initial, selected, allow_pickle=False)
                for seed in insect.SEEDS:
                    pair = insect.reviewed.paired_args(reference(), root, initial, seed)
                    plan = dict(dataset="insect_mini", percent=percent, initial_path=str(initial),
                                initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(), variants=pair)
                    for variant in insect.VARIANTS:
                        args = SimpleNamespace(**pair[variant]["args"])
                        engine = SimpleNamespace(ROUND0_SAMPLES_PER_CLASS=3, parse_option=lambda: args,
                                                 write_run_manifest=lambda *args: None, query=lambda *args: None,
                                                 initial_insect_mini=lambda *args: self.fail("Fixed-quota initializer was used"))
                        install_fraction_initialization(engine, plan, variant)
                        np.testing.assert_array_equal(engine.initial_insect_mini(labels, None, 17, str(root), initial.name), selected)
                        self.assertEqual(vars(engine.parse_option()), vars(args))
                        with self.assertRaises(ValueError):
                            engine.initial_insect_mini(labels, None, seed, str(root), initial.name)

    def test_verifier_is_scoped_and_rejects_wrong_seed_T_and_batch(self):
        labels = np.repeat(np.arange(3), [48, 300, 1000])
        selected, counts = select_percent(labels, 10, 17)
        spec = dict(pool=len(labels), val=6, full=3, weak=2,
                    quotas={p: len(select_percent(labels, p, 17)[0]) for p in insect.PERCENTS})
        original_scope = insect.reviewed.DATASETS, insect.reviewed.DATA
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            initial = project / "initial.npy"
            np.save(initial, selected, allow_pickle=False)
            matrices = {}
            for kind, classes in (("full", 3), ("weak", 2)):
                p = project / f"{kind}.npy"
                np.save(p, np.eye(classes), allow_pickle=False)
                matrices[kind] = dict(path=str(p))
            inputs = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in [initial] + [Path(x["path"]) for x in matrices.values()]}
            root = insect.reviewed.experiment_root(project, "insect_mini", 10)
            pair = insect.reviewed.paired_args(reference(), root, initial, 1)
            for value in pair.values():
                value["args"].update(num_classes=3, num_super_classes=2)
            plan = dict(dataset="insect_mini", percent=10, training_seed=1, selection_seed=17,
                        fraction=.1, rounding="ceil", pool_count=len(labels), validation_count=6,
                        initial_count=len(selected), initial_path=str(initial), initial_sha256=inputs[str(initial)],
                        per_class_counts=counts, matrices=matrices, variants=pair, input_sha256=inputs,
                        snapshot_root=str(project), snapshot_sha256={}, project_root=str(project),
                        core_code_sha256=dict(insect.reviewed.PINNED_CODE, **insect.reviewed.EXTRA_CORE),
                        environment={}, recorded_rounds=list(range(6)), queue="b-batch", node=1, gpus=4,
                        main_training_gpus=1, elapse="72:00:00")
            with patch.object(insect, "SPEC", spec):
                insect.verify_plan(plan)
                for key, value in (("seed", 0), ("seed", 2), ("round0_selection_seed", 42),
                                   ("budget", 500), ("batch_size", 128), ("no_ai_full", True),
                                   ("transition_matrix_smoothing_alpha", .1), ("transition_matrix_source", "oracle_train")):
                    with self.subTest(key=key, value=value):
                        wrong = copy.deepcopy(plan)
                        wrong["variants"]["w_T"]["args"][key] = value
                        with self.assertRaises(ValueError):
                            insect.verify_plan(wrong)
                wrong = copy.deepcopy(plan)
                wrong["dataset"] = "cub200"
                with self.assertRaises(ValueError):
                    insect.verify_plan(wrong)
        self.assertEqual(insect.reviewed.DATASETS, original_scope[0])
        self.assertIs(insect.reviewed.DATA, original_scope[1])

    def test_submission_rejects_other_datasets_before_any_scheduler_call(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = [dict(dataset="cub200", percent=p, training_seed=s, variant=v)
                    for p in insect.PERCENTS for s in insect.SEEDS for v in insect.VARIANTS]
            (root / "submission_receipt.json").write_text(json.dumps(dict(jobs=jobs)))
            with patch.object(insect.subprocess, "run") as scheduler:
                with self.assertRaises(ValueError):
                    insect.submit(root)
                scheduler.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
