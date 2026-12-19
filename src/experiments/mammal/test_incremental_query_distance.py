"""Equivalence tests for the memory-safe incremental k-center distances."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ISO import (  # noqa: E402
    action_indices_for_sample,
    mask_invalid_actions,
    update_min_distances_incremental,
)
from loader import (  # noqa: E402
    ANNOTATION_AI_FULL,
    ANNOTATION_AI_WEAK,
    ANNOTATION_HUMAN_FULL,
)


def legacy_min_distances(features, selected_indices):
    return torch.cdist(features[selected_indices], features, p=2).min(dim=0).values


class IncrementalDistanceEquivalenceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(314159)
        raw_features = torch.randn(113, 37, dtype=torch.float32)
        self.features = F.normalize(raw_features, dim=1)

    @staticmethod
    def _devices():
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        return devices

    def test_grouped_updates_match_full_recomputation(self):
        for device in self._devices():
            with self.subTest(device=str(device)):
                features = self.features.to(device)
                selected = []
                incremental = None
                groups = ([2], [80, 3], [17, 5, 9], [2], [111, 42])

                for group in groups:
                    selected.extend(group)
                    incremental = update_min_distances_incremental(
                        features,
                        group,
                        incremental,
                    )
                    legacy = legacy_min_distances(features, selected)
                    # The query masks all selected actions before sampling.
                    # cdist can otherwise report a tiny non-zero self-distance
                    # depending on the matrix shape and its internal GEMM path.
                    incremental_effective = incremental.clone()
                    legacy_effective = legacy.clone()
                    incremental_effective[selected] = 0
                    legacy_effective[selected] = 0
                    torch.testing.assert_close(
                        incremental_effective,
                        legacy_effective,
                        rtol=0.0,
                        atol=1e-6,
                    )

    def _select_sequence(self, features, incremental_mode, seed=17, count=30):
        rng = np.random.RandomState(seed)
        values = torch.linspace(0.01, 1.0, len(features))
        selected = [int(values.argmax().item())]
        min_distances = None
        processed = 0

        while len(selected) < count:
            if incremental_mode:
                new_indices = selected[processed:]
                min_distances = update_min_distances_incremental(
                    features,
                    new_indices,
                    min_distances,
                )
                processed = len(selected)
                distances = min_distances.cpu().clone()
            else:
                distances = legacy_min_distances(features, selected).cpu()

            distances[selected] = 0
            squared = distances.square()
            probabilities = (squared / squared.sum()).numpy()
            selected.append(
                int(rng.choice(np.arange(len(features)), p=probabilities))
            )

        return selected

    def test_seeded_selection_sequence_is_identical(self):
        for feature_seed in (1, 7, 19, 314159):
            generator = torch.Generator().manual_seed(feature_seed)
            features = F.normalize(
                torch.randn(113, 37, generator=generator),
                dim=1,
            )
            for selection_seed in (0, 1, 2, 17, 42):
                for device in self._devices():
                    with self.subTest(
                        feature_seed=feature_seed,
                        selection_seed=selection_seed,
                        device=str(device),
                    ):
                        device_features = features.to(device)
                        legacy = self._select_sequence(
                            device_features,
                            incremental_mode=False,
                            seed=selection_seed,
                            count=40,
                        )
                        incremental = self._select_sequence(
                            device_features,
                            incremental_mode=True,
                            seed=selection_seed,
                            count=40,
                        )
                        self.assertEqual(incremental, legacy)

    def _select_action_sequence(
        self,
        features,
        values,
        incremental_mode,
        seed,
        num_data=31,
        budget=3.0,
        cost_ai=0.2,
    ):
        rng = np.random.RandomState(seed)
        annotation_type = np.zeros(num_data, dtype=int)
        y_train = {
            "weak_pred": np.arange(num_data) % 5,
            "full_pred": np.arange(num_data) % 11,
        }
        batch_idx = []
        action_sequence = []
        min_distances = None
        processed = 0

        while budget > 0:
            if len(batch_idx) == 0:
                scores = values.clone()
                mask_invalid_actions(
                    scores,
                    annotation_type,
                    y_train,
                    budget,
                    cost_ai,
                    num_data,
                    fill_value=-1,
                )
                if scores.max().item() < 0:
                    break
                annotated_action = int(scores.argmax().item())
            else:
                if incremental_mode:
                    new_indices = batch_idx[processed:]
                    min_distances = update_min_distances_incremental(
                        features,
                        new_indices,
                        min_distances,
                    )
                    processed = len(batch_idx)
                    distances = min_distances.cpu().clone()
                else:
                    distances = legacy_min_distances(features, batch_idx).cpu()

                distances[batch_idx] = 0
                mask_invalid_actions(
                    distances,
                    annotation_type,
                    y_train,
                    budget,
                    cost_ai,
                    num_data,
                    fill_value=0,
                )
                squared = distances.square()
                if squared.sum().item() == 0:
                    break
                probabilities = (squared / squared.sum()).numpy()
                annotated_action = int(
                    rng.choice(np.arange(num_data * 3), p=probabilities)
                )

            action_id = annotated_action // num_data
            sample_idx = annotated_action % num_data
            batch_idx.extend(
                action_indices_for_sample(sample_idx, action_id, num_data)
            )
            action_sequence.append((action_id, sample_idx))

            if action_id == 0:
                annotation_type[sample_idx] = ANNOTATION_AI_WEAK
                budget -= cost_ai
            elif action_id == 1:
                annotation_type[sample_idx] = ANNOTATION_AI_FULL
                budget -= cost_ai
            else:
                annotation_type[sample_idx] = ANNOTATION_HUMAN_FULL
                budget -= 1

        return action_sequence, annotation_type

    def test_three_action_budgeted_query_sequence_is_identical(self):
        num_data = 31
        for feature_seed in (3, 11, 29):
            generator = torch.Generator().manual_seed(feature_seed)
            features = F.normalize(
                torch.randn(num_data * 3, 29, generator=generator),
                dim=1,
            )
            values = torch.rand(num_data * 3, generator=generator)
            for selection_seed in (0, 1, 2, 17, 42):
                for device in self._devices():
                    with self.subTest(
                        feature_seed=feature_seed,
                        selection_seed=selection_seed,
                        device=str(device),
                    ):
                        device_features = features.to(device)
                        legacy_actions, legacy_annotations = (
                            self._select_action_sequence(
                                device_features,
                                values,
                                incremental_mode=False,
                                seed=selection_seed,
                                num_data=num_data,
                            )
                        )
                        incremental_actions, incremental_annotations = (
                            self._select_action_sequence(
                                device_features,
                                values,
                                incremental_mode=True,
                                seed=selection_seed,
                                num_data=num_data,
                            )
                        )
                        self.assertEqual(incremental_actions, legacy_actions)
                        np.testing.assert_array_equal(
                            incremental_annotations,
                            legacy_annotations,
                        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
