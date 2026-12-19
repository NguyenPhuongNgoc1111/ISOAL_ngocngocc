"""Check topology-only edits and reuse of partial four-worker VCR caches."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from single_gpu_resume import transformed_source


class AdapterTests(unittest.TestCase):
    def test_changes_are_reversible_and_fail_closed(self):
        snapshot = Path(os.environ["ICIP4_TEST_SNAPSHOT"])
        for relative, gpu in (("experiments/parallel_vcr/train_parallel_fraction.py", False),
                              ("experiments/parallel_vcr/gpu_validation.py", True)):
            source = (snapshot / relative).read_text()
            changed, edits = transformed_source(source, gpu)
            compile(changed, relative, "exec")
            self.assertEqual(len(edits), 6)
            restored = changed
            for before, after in reversed(edits):
                self.assertEqual(restored.count(after), 1)
                restored = restored.replace(after, before, 1)
            self.assertEqual(ast.dump(ast.parse(restored)), ast.dump(ast.parse(source)))
            with self.assertRaises(ValueError):
                transformed_source(source.replace(edits[0][0], "unexpected_affinity"), gpu)

    def test_partial_four_worker_cache_resumes_with_one_worker(self):
        snapshot = Path(os.environ["ICIP4_TEST_SNAPSHOT"])
        sys.path[:0] = [str(snapshot / "experiments/parallel_vcr"), str(snapshot)]
        import torch
        from parallel_vcr import ParallelVCR, capture_rng, digest, restore_rng
        from test_parallel_vcr import toy_inputs
        from utils import set_reproductibility
        torch.set_num_threads(1)
        for with_t in (False, True):
            with self.subTest(with_t=with_t), tempfile.TemporaryDirectory() as folder:
                set_reproductibility(0)
                inputs = toy_inputs(with_t=with_t)
                initial = capture_rng("cpu")
                original = ParallelVCR(folder, ["cpu0", "cpu1", "cpu2", "cpu3"],
                                       cpu_test=True, trials=1, folds=2, check_weights=True)
                try:
                    expected = original(**inputs)
                    expected_rng = capture_rng("cpu")
                    full_results = copy.deepcopy(original.last_results)
                finally:
                    original.close()
                cache = Path(folder) / "vcr_round1/results.json"
                stored = json.loads(cache.read_text())
                pending = ("2", "5")
                for key in pending:
                    del stored["tasks"][key]
                preserved = copy.deepcopy(stored["tasks"])
                cache.write_text(json.dumps(stored))
                restore_rng(initial, "cpu")
                resumed = ParallelVCR(folder, ["cpu0"], cpu_test=True,
                                      trials=1, folds=2, check_weights=True)
                try:
                    self.assertEqual(resumed(**inputs), expected)
                    self.assertEqual(digest(capture_rng("cpu")), digest(expected_rng))
                    for key, value in preserved.items():
                        self.assertEqual(resumed.last_results[key], value)
                    for key in pending:
                        for field in ("val_accuracy", "weights_digest", "rng_audit"):
                            self.assertEqual(resumed.last_results[key][field], full_results[key][field])
                    self.assertEqual(len(resumed.last_results), 6)
                finally:
                    resumed.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
