import unittest

import numpy as np

from ISO import cal_transition_matrix, transition_calibration_indices


class TransitionSourceTest(unittest.TestCase):
    def setUp(self):
        self.y_train = {
            "full": np.array([0, 0, 1, 1, 2, 2]),
            "full_pred": np.array([0, 1, 1, 1, 2, -1]),
            "weak_gt": np.array([0, 0, 0, 0, 1, 1]),
            "weak_pred": np.array([0, 0, 1, 0, 1, -1]),
        }
        self.round0 = np.array([0, 2, 4])

    def test_round0_source_preserves_fixed_indices(self):
        actual = transition_calibration_indices(
            self.y_train, self.round0, "round0"
        )
        np.testing.assert_array_equal(actual, self.round0)

    def test_oracle_source_uses_entire_training_pool(self):
        actual = transition_calibration_indices(
            self.y_train, self.round0, "oracle_train"
        )
        np.testing.assert_array_equal(actual, np.arange(6))

    def test_oracle_full_matrix_matches_all_available_predictions(self):
        indices = transition_calibration_indices(
            self.y_train, self.round0, "oracle_train"
        )
        matrix = cal_transition_matrix(
            self.y_train,
            indices,
            true_key="full",
            pred_key="full_pred",
            num_classes=3,
            label_name="test-full",
            smoothing_alpha=0.0,
        )
        expected = np.array([
            [0.5, 0.5, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        np.testing.assert_allclose(matrix, expected)

    def test_unknown_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "transition matrix source"):
            transition_calibration_indices(
                self.y_train, self.round0, "not-a-source"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
