"""Serial/two-worker scores, weights, RNG and cached resume with human labels."""
from pathlib import Path
import sys
import unittest

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE / "experiments/icip_aircraft_10pct"), str(SOURCE),
               str(SOURCE / "experiments/parallel_vcr")]
import test_two_source_vcr as common


class HumanOnlyTwoGpu(unittest.TestCase):
    def test_serial_two_worker_human_labels_and_cached_resume(self):
        original_inputs, original_backend = common.toy_inputs, common.ParallelVCR

        def human_inputs(*args, **kwargs):
            values = original_inputs(*args, **kwargs)
            values["y_train"]["weak_pred"] = values["y_train"]["weak_gt"].copy()
            return values

        def two_workers(control, selectors, **kwargs):
            return original_backend(control, selectors[:2], **kwargs)

        common.toy_inputs, common.ParallelVCR = human_inputs, two_workers
        try:
            common.TwoSourceEquivalence().check_case(False)
        finally:
            common.toy_inputs, common.ParallelVCR = original_inputs, original_backend


if __name__ == "__main__":
    unittest.main(verbosity=2)
