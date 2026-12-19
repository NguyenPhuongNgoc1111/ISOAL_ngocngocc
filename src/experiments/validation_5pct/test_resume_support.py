"""Interruption tests for committed rounds, RNG, metric recovery and atomic writes."""
import argparse
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from protocol import ELAPSE, RESUME_POLICY
from resume_support import install_atomic_metrics, read_checkpoint, recover_completed_rounds
from parallel_vcr import capture_rng, restore_rng


class ResumeSupportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.output = self.root / "output"
        self.control = self.root / "control"
        self.control.mkdir()
        self.checkpoints = self.output / "checkpoints"
        self.checkpoints.mkdir(parents=True)
        self.args = dict(seed=0, budget=100, batch_size=32, output_dir=str(self.output), resume=False,
                         no_transition_matrix=True, cost_weak=.02)
        self.initial = self.root / "initial.npy"
        np.save(self.initial, np.array([0, 2]))
        self.plan = dict(pool_count=5, initial_path=str(self.initial), matrices={},
                         validation_protocol="validation_5pct_per_full_class_seed42", snapshot_root="frozen",
                         variants={"w_o_T": dict(args=self.args, output_dir=str(self.output))})
        manifest = dict(args=self.args, execution_backend={"name": "parallel_vcr_4gpu_v1"},
                        validation_split={"protocol": self.plan["validation_protocol"]})
        (self.output / "run_manifest.json").write_text(json.dumps(manifest))

    def payload(self, boundary, val=20.):
        allocation = np.array([3, 0, 3, 0, 0]) if boundary == 1 else np.array([3, 2, 3, 1, 0])
        return dict(round=boundary, args=copy.deepcopy(self.args), annotation_type=allocation,
                    val_acc=val, test_acc=val + 1, model_state_dict={"weight": torch.tensor([float(boundary)])},
                    parallel_vcr_rng_state=capture_rng("cpu"),
                    transition_matrix_weak=None, transition_matrix_full=None)

    def save(self, boundary, val=20.):
        value = self.payload(boundary, val)
        torch.save(value, self.checkpoints / f"round_{boundary}_best.pt")
        return value

    def test_60_hours_policy_retains_round_and_VCR_recovery(self):
        self.assertEqual(ELAPSE, "60:00:00")
        self.assertEqual(RESUME_POLICY["checkpoint_boundary"], "completed_round")
        self.assertTrue(RESUME_POLICY["reuse_completed_VCR_fits"])
        self.assertFalse(RESUME_POLICY["automatic_resubmission"])

    def test_timeout_after_round_save_recovers_latest_best_and_metrics(self):
        first = self.save(1)
        self.save(2)  # Interrupted before updating latest/best; tied validation uses the later round.
        torch.save(first, self.checkpoints / "latest.pt")
        torch.save(first, self.checkpoints / "best_overall.pt")
        (self.output / "round_metrics.csv").write_text("truncated CSV from interruption")
        (self.checkpoints / "round_3_best.atomic_tmp").write_bytes(b"partial checkpoint")
        (self.control / "vcr_round2").mkdir()
        cached = self.control / "vcr_round2/results.json"
        cached.write_text('{"tasks":{"0":{"val_accuracy":35.}}}')
        original_cache = cached.read_bytes()
        report = recover_completed_rounds(self.plan, "w_o_T", self.control)
        self.assertEqual(report["completed_rounds"], 2)
        self.assertEqual(report["next_R"], 2)
        for name in ("latest.pt", "best_overall.pt"):
            self.assertEqual(read_checkpoint(self.checkpoints / name)["round"], 2)
        with (self.output / "round_metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["round"] for r in rows], ["0", "1"])
        self.assertEqual(rows[1]["test_accuracy"], "21.0000000000")
        self.assertEqual(cached.read_bytes(), original_cache)
        before = (self.output / "round_metrics.csv").read_bytes()
        recover_completed_rounds(self.plan, "w_o_T", self.control)
        self.assertEqual((self.output / "round_metrics.csv").read_bytes(), before)

    def test_saved_rng_reproduces_the_next_torch_numpy_and_python_draws(self):
        import random
        checkpoint = self.save(1)
        expected = (random.random(), np.random.random(), torch.rand(5))
        for _ in range(9):
            random.random(); np.random.random(); torch.rand(7)
        recover_completed_rounds(self.plan, "w_o_T", self.control)
        restored = read_checkpoint(self.checkpoints / "latest.pt")
        restore_rng(restored["parallel_vcr_rng_state"], "cpu")
        self.assertEqual(random.random(), expected[0])
        self.assertEqual(np.random.random(), expected[1])
        torch.testing.assert_close(torch.rand(5), expected[2], rtol=0, atol=0)

    def test_no_checkpoint_restarts_only_unfinished_R0(self):
        (self.output / "run_manifest.json").unlink()
        (self.output / "parallel_reference_plan.json").write_text(json.dumps(self.plan))
        report = recover_completed_rounds(self.plan, "w_o_T", self.control)
        self.assertEqual(report["mode"], "restart_unfinished_R0")
        self.assertEqual(report["completed_rounds"], 0)

    def test_wrong_protocol_or_missing_rng_is_rejected(self):
        value = self.save(1)
        value.pop("parallel_vcr_rng_state")
        torch.save(value, self.checkpoints / "round_1_best.pt")
        with self.assertRaises(ValueError):
            recover_completed_rounds(self.plan, "w_o_T", self.control)
        self.assertFalse((self.checkpoints / "latest.pt").exists())

    def test_interrupted_metrics_write_preserves_committed_file(self):
        path = self.output / "round_metrics.csv"
        path.write_text("previous committed metrics")
        def fails(target, *args, **kwargs):
            Path(target).write_text("partial new metrics")
            raise InterruptedError("scheduler timeout")
        engine = argparse.Namespace(append_round_metrics=fails)
        install_atomic_metrics(engine)
        with self.assertRaises(InterruptedError):
            engine.append_round_metrics(path, 1, 20., 21., np.zeros(5))
        self.assertEqual(path.read_text(), "previous committed metrics")

    def test_partial_VCR_cache_recomputes_only_the_missing_fit(self):
        from test_parallel_vcr import toy_inputs
        from parallel_vcr import ParallelVCR, digest
        from utils import set_reproductibility
        torch.set_num_threads(1)
        set_reproductibility(0)
        inputs = toy_inputs(with_t=True)
        initial_rng = capture_rng("cpu")
        folder = self.control / "partial_cache_test"
        backend = ParallelVCR(folder, ["cpu0", "cpu1", "cpu2", "cpu3"],
                              cpu_test=True, trials=1, folds=2, check_weights=True)
        try:
            expected = backend(**inputs)
            expected_rng = capture_rng("cpu")
        finally:
            backend.close()
        path = folder / "vcr_round1/results.json"
        stored = json.loads(path.read_text())
        count = len(stored["tasks"])
        removed = stored["tasks"].pop(str(count - 1))
        preserved = copy.deepcopy(stored["tasks"])
        path.write_text(json.dumps(stored))
        restore_rng(initial_rng, "cpu")
        resumed = ParallelVCR(folder, ["cpu0", "cpu1", "cpu2", "cpu3"],
                              cpu_test=True, trials=1, folds=2, check_weights=True)
        try:
            actual = resumed(**inputs)
            self.assertEqual(actual, expected)
            self.assertEqual(digest(capture_rng("cpu")), digest(expected_rng))
            recovered = json.loads(path.read_text())["tasks"]
            self.assertEqual(len(recovered), count)
            for task_id, value in preserved.items():
                self.assertEqual(recovered[task_id], value)
            self.assertEqual(recovered[str(count - 1)]["weights_digest"], removed["weights_digest"])
        finally:
            resumed.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
