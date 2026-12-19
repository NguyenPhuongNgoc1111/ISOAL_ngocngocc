"""Validate new seed isolation, all 36 CLI profiles and seeded VCR replay."""

import copy
import hashlib
import json
import os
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
from ours_no_t_matched import command_for
from prepare_fraction_seeds12 import (
    DATA, DATASETS, EXPECTED_SETTINGS, EXTRA_CORE, PERCENTS, PINNED_CODE,
    SEEDS, VARIANTS, experiment_root, paired_args, verify_plan,
)
from round0_fraction_sweep_protocol import estimate_selected_matrix, install_fraction_initialization, select_percent
from train_cub_fraction import install_cub_fraction_initialization


def reference(dataset):
    spec = DATA[dataset]
    return dict(EXPECTED_SETTINGS, dataset=dataset, num_classes=spec["full"], num_super_classes=spec["weak"],
                image_size=224, no_transition_matrix=True, output_dir="/reference/seed0",
                round0_full_path="/reference/initial.npy")


class FractionSeedsTest(unittest.TestCase):
    def test_all_36_real_CLI_profiles_have_distinct_outputs_and_only_training_seed_changes(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        project = Path(temporary.name)
        outputs = set()
        for dataset in DATASETS:
            base = reference(dataset)
            for percent in PERCENTS:
                root = experiment_root(project, dataset, percent)
                initial = root / "control/initial.npy"
                for seed in SEEDS:
                    pair = paired_args(base, root, initial, seed)
                    difference = {key for key in pair["w_T"]["args"]
                                  if pair["w_T"]["args"][key] != pair["w_o_T"]["args"][key]}
                    self.assertEqual(difference, {"output_dir", "no_transition_matrix"})
                    for variant, config in pair.items():
                        with self.subTest(dataset=dataset, percent=percent, seed=seed, variant=variant):
                            command = command_for(config["args"])
                            with patch.object(sys, "argv", command[1:]), patch.object(arguments, "set_device", lambda args: args.device):
                                self.assertEqual(vars(arguments.parse_option()), config["args"])
                            self.assertEqual(config["args"]["seed"], seed)
                            self.assertEqual(config["args"]["round0_selection_seed"], 17)
                            self.assertEqual(Path(config["output_dir"]).name, f"seed{seed}")
                            outputs.add(config["output_dir"])
                    self.assertEqual(base, reference(dataset))
        self.assertEqual(len(outputs), 36)

    def test_initializer_uses_seed17_for_all_training_seeds_including_cub10(self):
        labels = np.concatenate([np.full(27 if i < 6 else 28, i) for i in range(200)])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dataset in DATASETS:
                for percent in PERCENTS:
                    selected, counts = select_percent(labels, percent, seed=17)
                    if dataset == "cub200":
                        self.assertEqual(len(selected), {3: 200, 5: 400, 10: 600}[percent])
                    initial = root / f"{dataset}_{percent}.npy"
                    np.save(initial, selected, allow_pickle=False)
                    for seed in SEEDS:
                        pair = paired_args(reference(dataset), root, initial, seed)
                        plan = dict(dataset=dataset, percent=percent, initial_path=str(initial),
                                    initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(), variants=pair)
                        for variant in VARIANTS:
                            args = SimpleNamespace(**pair[variant]["args"])
                            engine = SimpleNamespace(ROUND0_SAMPLES_PER_CLASS=3, parse_option=lambda: args,
                                                     write_run_manifest=lambda *args: None, query=lambda *args: None,
                                                     initial_cub=lambda *args, **kwargs: self.fail("Fixed-quota CUB API was used"))
                            install = install_cub_fraction_initialization if dataset == "cub200" else install_fraction_initialization
                            install(engine, plan, variant)
                            function = engine.initial_cub if dataset == "cub200" else getattr(engine, f"initial_{dataset}")
                            np.testing.assert_array_equal(function(labels, None, 17, str(root), initial.name), selected)
                            self.assertEqual(vars(engine.parse_option()), vars(args))
                            with self.assertRaises(ValueError):
                                function(labels, None, seed, str(root), initial.name)

    def test_verifier_rejects_wrong_seed_batch_T_protocol_and_shared_output(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            labels = np.concatenate([np.full(27 if i < 6 else 28, i) for i in range(200)])
            selected, counts = select_percent(labels, 10, 17)
            initial = project / "initial.npy"
            np.save(initial, selected, allow_pickle=False)
            matrices = {}
            for kind, classes in (("full", 200), ("weak", 70)):
                gt = labels if kind == "full" else labels % 70
                matrix, _ = estimate_selected_matrix(gt, gt, selected, classes)
                path = project / f"{kind}.npy"
                np.save(path, matrix, allow_pickle=False)
                matrices[kind] = dict(path=str(path))
            inputs = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in [initial] + [Path(value["path"]) for value in matrices.values()]}
            plan = dict(dataset="cub200", percent=10, training_seed=1, selection_seed=17, rounding="ceil",
                        fraction=.1, pool_count=5594, validation_count=400, initial_count=600,
                        recorded_rounds=list(range(6)), queue="b-batch", node=1, gpus=4,
                        main_training_gpus=1, elapse="72:00:00", project_root=str(project),
                        core_code_sha256=dict(PINNED_CODE, **EXTRA_CORE), snapshot_root=str(project),
                        snapshot_sha256={}, input_sha256=inputs, initial_path=str(initial),
                        initial_sha256=inputs[str(initial)], per_class_counts=counts, matrices=matrices,
                        variants=paired_args(reference("cub200"), experiment_root(project, "cub200", 10), initial, 1),
                        environment={})
            verify_plan(plan)
            for key, value in (("seed", 0), ("seed", 2), ("round0_selection_seed", 42),
                               ("batch_size", 128), ("transition_matrix_source", "oracle_train"),
                               ("transition_matrix_smoothing_alpha", .1), ("no_ai_full", True),
                               ("output_dir", "/reference/seed0")):
                with self.subTest(key=key, value=value):
                    wrong = copy.deepcopy(plan)
                    wrong["variants"]["w_T"]["args"][key] = value
                    with self.assertRaises(ValueError):
                        verify_plan(wrong)


@unittest.skipUnless(os.environ.get("ICIP4_TEST_SEEDED_REPLAY") == "1", "Opt-in original-trainer replay on CPU")
class SeededVCRReplay(unittest.TestCase):
    def test_seed1_seed2_T_and_noT_match_serial_weights_scores_and_RNG(self):
        import torch
        from parallel_vcr import ParallelVCR, capture_rng, combine_scores, digest, plan_tasks, restore_rng, weights_digest
        from test_parallel_vcr import toy_inputs
        from train_nn import train
        from utils import set_reproductibility
        torch.set_num_threads(1)
        for seed in SEEDS:
            for with_t in (False, True):
                with self.subTest(seed=seed, with_t=with_t):
                    set_reproductibility(seed)
                    inputs = toy_inputs(with_t=with_t)
                    inputs["seed"] = seed
                    initial = capture_rng("cpu")
                    plan = plan_tasks(inputs["model"], inputs["annotation_type"], 1, "cpu", trials=1, folds=2, check_weights=True)
                    results = {}
                    for task in plan["tasks"]:
                        restore_rng(task["rng_before"], "cpu")
                        model = inputs["model"].init()
                        options = {key: value for key, value in inputs.items() if key not in ("model", "annotation_type")}
                        fitted, score, _ = train(model=model, annotation_type=task["annotation_type"], **options)
                        self.assertEqual(digest(capture_rng("cpu")), digest(task["rng_after"]))
                        results[str(task["task_id"])] = dict(val_accuracy=float(score), weights_digest=weights_digest(fitted))
                    expected = combine_scores(plan, results)
                    restore_rng(initial, "cpu")
                    with tempfile.TemporaryDirectory() as directory:
                        backend = ParallelVCR(directory, ["cpu0", "cpu1", "cpu2", "cpu3"],
                                              cpu_test=True, trials=1, folds=2, check_weights=True)
                        try:
                            self.assertEqual(backend(**inputs), expected)
                            self.assertEqual(digest(capture_rng("cpu")), digest(plan["rng_after"]))
                            for key, value in results.items():
                                self.assertEqual(backend.last_results[key]["val_accuracy"], value["val_accuracy"])
                                self.assertEqual(backend.last_results[key]["weights_digest"], value["weights_digest"])
                        finally:
                            backend.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
