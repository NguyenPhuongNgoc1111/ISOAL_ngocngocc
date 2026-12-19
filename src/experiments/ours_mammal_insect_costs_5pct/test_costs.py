"""Exercise real query spending for both VLM prices and the fixed Human-Full price."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOURCE))
import numpy as np
import ISO


class CostAllocationTest(unittest.TestCase):
    def acquire(self, price, kind, budget):
        count = 12
        features = np.eye(count, dtype=np.float32)
        probabilities = np.tile(np.array([.6, .4]), (count, 1))
        labels = dict(full=np.zeros(count, dtype=int), weak_gt=np.zeros(count, dtype=int),
                      weak_pred=np.zeros(count, dtype=int), full_pred=np.zeros(count, dtype=int))
        improvements = dict(ai_weak=0., ai_full=0., human_full=0.)
        improvements[kind] = 1.
        uncertainty = np.zeros(count)
        uncertainty[0] = 1.
        with tempfile.TemporaryDirectory() as directory:
            weak, full = Path(directory) / 'weak.npy', Path(directory) / 'full.npy'
            np.save(weak, np.eye(2)); np.save(full, np.eye(2))
            with patch.object(ISO, 'get_norm_feat_and_prob', return_value=(features, probabilities, probabilities)), \
                 patch.object(ISO, 'get_expected_improvement', return_value=improvements) as estimate, \
                 patch.object(ISO, 'to_percentile', return_value=uncertainty):
                allocation = ISO.query(round=1, budget=budget, cost_weak=price, X_train=np.arange(count),
                    y_train=labels, annotation_type=np.zeros(count, dtype=int), val_loader=None, model=None,
                    num_classes=2, num_super_classes=2, optimizer='adam', lr=3e-5, image_size=16,
                    batch_size=32, num_workers=1, num_epochs=1, uncertainty='margin', device='cpu',
                    round0_full_path=None, transition_matrix_weak_path=str(weak),
                    transition_matrix_full_path=str(full), use_transition_matrix=True, ai_full_to_weak_mode='none')
            np.testing.assert_array_equal(estimate.call_args.kwargs['transition_matrix_weak'], np.eye(2))
            np.testing.assert_array_equal(estimate.call_args.kwargs['transition_matrix_full'], np.eye(2))
            self.assertFalse(estimate.call_args.kwargs['include_ai_full_in_weak'])
        return allocation

    def test_both_VLM_actions_use_the_selected_price(self):
        for price in (.05, .01):
            for kind, annotation in (('ai_weak', 1), ('ai_full', 2)):
                with self.subTest(price=price, kind=kind):
                    allocation = self.acquire(price, kind, price)
                    self.assertEqual(int((allocation == annotation).sum()), 1)
                    self.assertEqual(int((allocation != 0).sum()), 1)

    def test_Human_Full_keeps_cost_one_at_both_VLM_prices(self):
        for price in (.05, .01):
            with self.subTest(price=price):
                allocation = self.acquire(price, 'human_full', 1.)
                self.assertEqual(int((allocation == 3).sum()), 1)
                self.assertEqual(int((allocation != 0).sum()), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
