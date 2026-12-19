"""Regression tests for VF+VW CLI preflight and a retry with only R0 indices."""

import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC / "experiments/isoal_vlm"))
import run_isoal_vlm as runner


class BudgetPreflightTests(unittest.TestCase):
    def test_supported_budgets_and_variants_without_runtime_side_effects(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "must_not_be_created"
            for budget in (100, 500, 1000):
                for variant in ("no_t", "alpha0p0", "alpha0p1"):
                    with self.subTest(budget=budget, variant=variant):
                        argv = ["run_isoal_vlm.py", "--dataset", "mammal",
                                "--variant", variant, "--seed", "0",
                                "--budget", str(budget), "--output_dir", str(output),
                                "--round0_full_path", str(output / "round0.npy"),
                                "--validate_only"]
                        with patch.object(sys, "argv", argv), patch.object(runner, "set_device") as device:
                            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as exc:
                                runner.parse_args()
                            self.assertEqual(exc.exception.code, 0)
                            device.assert_not_called()
                        self.assertFalse(output.exists())

    def test_unsupported_budget_is_rejected(self):
        argv = ["run_isoal_vlm.py", "--dataset", "mammal", "--variant", "no_t",
                "--seed", "0", "--budget", "999", "--output_dir", "/unused",
                "--round0_full_path", "/unused/round0.npy", "--validate_only"]
        with patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                runner.parse_args()
            self.assertEqual(exc.exception.code, 2)

    def test_training_parse_accepts_1000_and_preserves_transition_variants(self):
        with tempfile.TemporaryDirectory() as directory:
            for variant, alpha in (("no_t", None), ("alpha0p0", 0.0), ("alpha0p1", 0.1)):
                output = Path(directory) / variant
                argv = ["run_isoal_vlm.py", "--dataset", "mammal", "--variant", variant,
                        "--seed", "0", "--budget", "1000", "--output_dir", str(output),
                        "--round0_full_path", str(output / "round0.npy")]
                with self.subTest(variant=variant), patch.object(sys, "argv", argv):
                    with patch.object(runner, "set_device", return_value="cpu"):
                        args = runner.parse_args()
                    self.assertEqual(args.budget, 1000)
                    self.assertEqual(args.use_transition_matrix, variant != "no_t")
                    self.assertEqual(args.transition_alpha, alpha)
                    self.assertFalse(args.resume)
                    self.assertTrue(output.is_dir())

    def test_round0_retry_cannot_overwrite_existing_training_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "PREPARED.ok").touch()
            result = root / "output"
            seed = result / "mammal/cost_1_50/seed0"
            seed.mkdir(parents=True)
            (seed / "round0_full_mammal.npy").write_bytes(b"placeholder")
            metrics = seed / "round_metrics.csv"
            metrics.write_text("round,test_accuracy\n0,21.26\n")
            env = dict(os.environ, RESULT_ROOT=str(result), INAT21_MAMMAL_ROOT=str(root),
                       BUDGET="1000", RESUME="0", REUSE_ROUND0_ONLY="1", PREFLIGHT_ONLY="1")
            result = subprocess.run(["bash", str(SRC / "experiments/mammal/vlm_full_weak_run_one.sh"),
                                     "no_t", "0"], env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("containing only round0_full_mammal.npy", result.stderr)
            self.assertEqual(metrics.read_text(), "round,test_accuracy\n0,21.26\n")


if __name__ == "__main__":
    unittest.main(verbosity=2)
