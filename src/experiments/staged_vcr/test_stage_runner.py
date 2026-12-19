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

from stage_runner import StageComplete, install_main_boundary, install_stage, stage_path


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
            engine = types.SimpleNamespace(query=lambda **kwargs: selected.copy())
            with patch.dict(sys.modules, {"parallel_vcr": fake_parallel}):
                install_stage(engine, plan, "w_T", "vcr", 2, root)
                with self.assertRaises(StageComplete):
                    engine.query(round=2)
                pending = stage_path(output, 2)
                self.assertTrue(pending.is_file())

                engine = types.SimpleNamespace(query=lambda **kwargs: self.fail("VCR repeated"))
                install_stage(engine, plan, "w_T", "train", 2, root)
                np.testing.assert_array_equal(engine.query(round=2), selected)
                self.assertEqual(calls, [(rng, "cuda:0")])
                with self.assertRaises(StageComplete):
                    engine.query(round=3)

                latest.write_bytes(b"wrong parent checkpoint")
                with self.assertRaisesRegex(ValueError, "different parent round"):
                    engine.query(round=2)


if __name__ == "__main__":
    unittest.main()
