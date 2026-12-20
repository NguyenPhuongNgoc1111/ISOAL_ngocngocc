"""Check the VCR-to-training handoff without launching a model fit."""

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE), str(SOURCE / "experiments/parallel_vcr")]
import ISO
from parallel_vcr import capture_rng, digest, restore_rng
from selection_handoff import install_selection_query
from stage_runner import (StageComplete, handoff_identity, install_main_boundary, install_stage,
                          selection_path, stage_path)


class StageHandoffTest(unittest.TestCase):
    def test_boundary_wraps_method_specific_query_installed_later(self):
        calls = []
        engine = types.SimpleNamespace(
            query=lambda **kwargs: self.fail("old query was called"))

        def main():
            engine.query(round=0)
            engine.query(round=1)

        engine.main = main
        install_main_boundary(engine, {"variants": {"w_T": {"output_dir": "/tmp"}}},
                              "w_T", "round0", 0, Path("/tmp"))
        engine.query = lambda **kwargs: calls.append(kwargs["round"])
        with patch.dict(sys.modules, {"parallel_vcr": types.SimpleNamespace(
                capture_rng=lambda device: None, restore_rng=lambda state, device: None)}):
            with self.assertRaises(StageComplete):
                engine.main()
        self.assertEqual(calls, [0])

    def test_query_checkpoint_is_reused_once_with_original_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "output"
            checkpoint_dir = output / "checkpoints"
            checkpoint_dir.mkdir(parents=True)
            latest = checkpoint_dir / "latest.pt"
            latest.write_bytes(b"previous trained round")
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps({"test": True}))
            plan = {"plan_path": str(plan_path), "pool_count": 4,
                    "variants": {"w_T": {"output_dir": str(output)}}}
            selected = np.array([3, 1, 2, 0], dtype=np.int64)
            rng = {"python": "p", "numpy": "n", "torch_cpu": b"c", "torch_cuda": b"g"}
            calls = []
            fake_parallel = types.SimpleNamespace(
                capture_rng=lambda device: rng.copy(),
                restore_rng=lambda value, device: calls.append((value, device)))
            pending = stage_path(output, 2)
            torch.save(dict(handoff_identity(plan, "w_T", 2, latest),
                            schema_version=1, annotation_type=selected, rng_state=rng), pending)
            with patch.dict(sys.modules, {"parallel_vcr": fake_parallel}):
                engine = types.SimpleNamespace(query=lambda **kwargs: self.fail("VCR repeated"))
                install_stage(engine, plan, "w_T", "train", 2, root)
                np.testing.assert_array_equal(engine.query(round=2), selected)
                self.assertEqual(calls, [(rng, "cuda:0")])
                with self.assertRaises(StageComplete):
                    engine.query(round=3)

                latest.write_bytes(b"wrong parent checkpoint")
                with self.assertRaisesRegex(ValueError, "different parent round"):
                    engine.query(round=2)

    def test_split_query_matches_original_and_reuses_committed_selection(self):
        size = 31
        indices = np.arange(size)
        rng = np.random.default_rng(71)
        features = rng.random((size, 8), dtype=np.float32)
        weak_probs = rng.random((size, 2), dtype=np.float32)
        full_probs = rng.random((size, 3), dtype=np.float32)
        for array in (weak_probs, full_probs):
            array /= array.sum(axis=1, keepdims=True)
        labels = {"full": indices % 3, "weak_gt": indices % 2, "weak_pred": indices % 2,
                  "full_pred": indices % 3}
        scores = {"ai_weak": np.float64(.4), "ai_full": np.float64(.8), "human_full": np.float64(.3)}
        initial_types = np.zeros(size, dtype=np.int64)
        initial_types[:4] = 3
        options = dict(round=1, budget=.4, cost_weak=.02, X_train=indices, y_train=labels,
                       val_loader=None, model=torch.nn.Identity(), num_classes=3, num_super_classes=2,
                       optimizer="adam", lr=3e-5, image_size=16, batch_size=5, num_workers=1,
                       num_epochs=1, uncertainty="margin", device="cpu", round0_full_path=None,
                       transition_matrix_weak_path=None, transition_matrix_full_path=None, use_transition_matrix=False)

        def extract(*args, **kwargs):
            torch.rand(1)
            return features, weak_probs, full_probs

        def fit(**kwargs):
            np.random.rand(3)
            return scores

        initial_rng = capture_rng("cpu")
        original_query = ISO.query
        with tempfile.TemporaryDirectory() as folder, patch.object(ISO, "query", original_query), \
                patch.object(ISO, "_icip_selection", None, create=True):
            root = Path(folder)
            output = root / "output"
            pending = stage_path(output, 1)
            inputs = selection_path(output, 1)
            pending.parent.mkdir(parents=True)
            (pending.parent / "latest.pt").write_bytes(b"previous round")
            plan_file = root / "plan.json"
            plan_file.write_text("{}")
            plan = {"plan_path": str(plan_file), "pool_count": size, "variants": {"w_T": {"output_dir": str(output)}}}
            with patch.object(ISO, "get_norm_feat_and_prob", extract), patch.object(ISO, "get_expected_improvement", fit):
                expected = original_query(**options, annotation_type=initial_types.copy())
                final_rng = digest(capture_rng("cpu"))
                restore_rng(initial_rng, "cpu")
                install_selection_query(ISO)

                def postcheck(**kwargs):
                    result = ISO.query(**kwargs)
                    self.assertGreater(np.count_nonzero(result), np.count_nonzero(initial_types))
                    return result

                engine = types.SimpleNamespace(query=postcheck)
                install_stage(engine, plan, "w_T", "vcr", 1, root, ISO)
                with patch.object(ISO, "update_min_distances_incremental",
                                  side_effect=AssertionError("The VCR stage started selecting images")):
                    with self.assertRaises(StageComplete):
                        engine.query(**options, annotation_type=initial_types.copy())
            self.assertTrue(inputs.is_file())
            self.assertFalse(pending.exists())

            np.random.rand(100)
            torch.rand(100)
            engine = types.SimpleNamespace(query=postcheck)
            install_stage(engine, plan, "w_T", "train", 1, root, ISO)
            with patch.object(ISO, "get_norm_feat_and_prob", side_effect=AssertionError("feature extraction repeated")), \
                    patch.object(ISO, "get_expected_improvement", side_effect=AssertionError("VCR repeated")):
                with self.assertRaisesRegex(ValueError, "different labels, annotation types or budget"):
                    engine.query(**dict(options, budget=.6), annotation_type=initial_types.copy())
                actual = engine.query(**options, annotation_type=initial_types.copy())
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(digest(capture_rng("cpu")), final_rng)
            self.assertTrue(pending.is_file())
            self.assertFalse(inputs.exists())
            engine = types.SimpleNamespace(query=lambda **kwargs: self.fail("selection repeated"))
            install_stage(engine, plan, "w_T", "train", 1, root, ISO)
            np.testing.assert_array_equal(engine.query(round=1, device="cpu"), expected)
            self.assertEqual(digest(capture_rng("cpu")), final_rng)


if __name__ == "__main__":
    unittest.main()
