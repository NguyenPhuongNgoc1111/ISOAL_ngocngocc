"""Protocol tests: paired settings, exact scope, split hooks and leakage guards."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from protocol import (DATA, PERCENTS, SEEDS, VARIANTS, make_loader_split,
                      paired_args, scope, vector_sha, verify_scope)
from round0_fraction_sweep_protocol import estimate_selected_matrix, select_percent
from split_protocol import split_five_percent


class ValidationExperimentTest(unittest.TestCase):
    def test_exact_scope_excludes_cub(self):
        jobs = [dict(dataset=ds, percent=p, training_seed=s, variant=v, output_dir=f"{ds}/{p}/{s}/{v}")
                for ds, p, s, v in sorted(scope())]
        verify_scope(jobs)
        self.assertEqual(len(scope()), 54)
        self.assertNotIn("cub200", {x[0] for x in scope()})
        for altered in (jobs[:-1], jobs + [jobs[0]], [dict(j, dataset="cub200") for j in jobs]):
            with self.assertRaises(ValueError):
                verify_scope(altered)

    def test_T_pair_only_differs_in_T_and_output(self):
        reference = dict(seed=0, no_transition_matrix=True, output_dir="old", round0_full_path="old",
                         budget=100, cost_weak=.02, transition_matrix_smoothing_alpha=0.)
        for dataset in DATA:
            for percent in PERCENTS:
                seed_pairs = []
                for seed in SEEDS:
                    pair = paired_args(reference, Path("/project"), dataset, percent, seed, Path("/new/R0.npy"))
                    changed = {k for k in pair["w_T"]["args"]
                               if pair["w_T"]["args"][k] != pair["w_o_T"]["args"][k]}
                    self.assertEqual(changed, {"output_dir", "no_transition_matrix"})
                    self.assertIn("validation_5pct_seed42", pair["w_T"]["output_dir"])
                    seed_pairs.append(pair)
                for variant in VARIANTS:
                    normalized = [{k: v for k, v in pair[variant]["args"].items()
                                   if k not in ("output_dir", "seed")} for pair in seed_pairs]
                    self.assertTrue(all(v == normalized[0] for v in normalized))
        self.assertEqual(reference["round0_full_path"], "old")
        with self.assertRaises(ValueError):
            paired_args(reference, Path("/project"), "cub200", 3, 0, Path("/new/R0.npy"))

    def test_runtime_loader_uses_saved_split_rejects_wrong_source_and_seed(self):
        full = np.repeat(np.arange(3), [66, 67, 101])
        train, validation, _ = split_five_percent(full)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            np.save(root / "train.npy", train)
            np.save(root / "val.npy", validation)
            split = dict(train_indices=str(root / "train.npy"), validation_indices=str(root / "val.npy"),
                         source_train_count=len(full), source_full_labels_sha256=vector_sha(full))
            (root / "split.json").write_text(json.dumps(split))
            hook = make_loader_split(dict(split_plan_path=str(root / "split.json"), dataset="synthetic"))
            actual_train, actual_val = hook(full, n_val_per_class=2, seed=42)
            np.testing.assert_array_equal(train, actual_train)
            np.testing.assert_array_equal(validation, actual_val)
            self.assertEqual(len(hook.calls), 1)
            for bad, kwargs in ((full[::-1], {}), (full, {"seed": 17}), (full, {"n_val_per_class": 4})):
                with self.assertRaises(ValueError):
                    hook(bad, **kwargs)
            actual_train[0] = -1
            self.assertTrue(np.all(hook(full)[0] >= 0))

    def test_R0_and_T_exclude_validation_and_use_new_pool(self):
        full = np.repeat(np.arange(3), [66, 67, 101])
        train, validation, _ = split_five_percent(full)
        pred = full.copy()
        pred[::4] = (pred[::4] + 1) % 3
        pred[::7] = -1
        for percent in PERCENTS:
            initial, counts = select_percent(full[train], percent, seed=17)
            self.assertFalse(np.intersect1d(train[initial], validation).size)
            self.assertEqual(len(initial), sum((r["pool_count"] * percent + 99) // 100 for r in counts))
            first, valid = estimate_selected_matrix(full[train], pred[train], initial, 3)
            changed = pred.copy()
            changed[validation] = (full[validation] + 2) % 3
            second, valid2 = estimate_selected_matrix(full[train], changed[train], initial, 3)
            np.testing.assert_array_equal(first, second)
            self.assertEqual(valid, valid2)
            manual = np.zeros((3, 3))
            for source_idx in train[initial]:
                if pred[source_idx] >= 0:
                    manual[full[source_idx], pred[source_idx]] += 1
            row_sum = manual.sum(axis=1, keepdims=True)
            manual = np.divide(manual, row_sum, out=np.zeros_like(manual), where=row_sum != 0)
            np.testing.assert_array_equal(first, manual)


if __name__ == "__main__":
    unittest.main(verbosity=2)
