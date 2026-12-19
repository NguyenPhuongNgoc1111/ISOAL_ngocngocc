"""Compare fresh, checkpointed and interrupted runs with all seven real queries."""
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), os.environ['ICIP4_BASELINE_SOURCE']]
from epoch_resume import EpochResume, discard_committed_epoch
from experiments.conventional import run as original_engine


class StopAtEpoch(Exception):
    pass


class TinyFull(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 8), nn.ReLU())
        self.classifier = nn.Linear(8, 3)

    def forward(self, images):
        features = self.encoder(images)
        return features, self.classifier(features)


class ResumeTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(123)
        images = rng.integers(0, 256, size=(24, 16, 16, 3), dtype=np.uint8)
        full = np.arange(24) % 3
        labels = dict(full=full, weak_gt=full % 2, weak_pred=full % 2, full_pred=np.full(24, -1))
        validation = {k: v[:6] for k, v in labels.items()}
        return images, labels, images[:6], validation, images[:6], dict(full=full[:6], weak=full[:6] % 2)

    def run_case(self, directory, strategy, extension=False, resume=False, stop=None):
        engine = importlib.reload(original_engine)
        engine.DATASET_CONFIG = dict(cub200=dict(num_classes=3, artifact_suffix='cub'))
        args = SimpleNamespace(strategy=strategy, dataset='cub200', seed=0, device='cpu',
            output_dir=str(directory), model_backbone='test_tiny', optimizer='adam', lr=3e-5,
            weight_decay=0., batch_size=4, num_workers=1, num_epochs=3, num_rounds=3,
            budget=2, image_size=16, round0_samples_per_class=2,
            round0_selection_seed=17, resume=resume)
        stdout, stderr = sys.stdout, sys.stderr
        try:
            with patch.object(engine, 'parse_args', return_value=args), \
                 patch.object(engine, 'download_dataset', return_value=self.fixture()), \
                 patch.object(engine, 'build_full_classifier', TinyFull), \
                 patch.object(engine, 'Tee', side_effect=lambda path: io.StringIO()):
                if extension:
                    discard_committed_epoch(engine, directory)
                    adapter = EpochResume(engine, 'test-fixed-plan').install(directory)
                    if stop:
                        original_save = adapter.save
                        def stop_after_save(*values, **kwargs):
                            original_save(*values, **kwargs)
                            round_id = values[4] - 10000 * values[3].seed
                            if (round_id, values[6]) == stop:
                                raise StopAtEpoch()
                        adapter.save = stop_after_save
                engine.main()
        finally:
            sys.stdout, sys.stderr = stdout, stderr

    def assert_same(self, left, right):
        # Output paths/timestamps are provenance, not scientific outcomes.
        self.assertEqual((left / 'round_metrics.csv').read_text(), (right / 'round_metrics.csv').read_text())
        a = torch.load(left / 'checkpoints/final_best.pt', map_location='cpu', weights_only=False)
        b = torch.load(right / 'checkpoints/final_best.pt', map_location='cpu', weights_only=False)
        for key in ('model_state_dict',):
            for name, value in a[key].items():
                self.assertTrue(torch.equal(value, b[key][name]), name)
        np.testing.assert_array_equal(a['labeled_mask'], b['labeled_mask'])
        np.testing.assert_equal(a['albl_state'], b['albl_state'])
        for r in (1, 2):
            np.testing.assert_array_equal(np.load(left / f'queries/round_{r}.npy'), np.load(right / f'queries/round_{r}.npy'))
        for r in range(3):
            with np.load(left / f'history/round_{r}_history.npz') as x, np.load(right / f'history/round_{r}_history.npz') as y:
                for key in x.files:
                    np.testing.assert_array_equal(x[key], y[key])
        self.assertFalse((right / 'checkpoints/epoch_resume.pt').exists())

    def test_all_seven_queries_and_epoch_resume_match_original(self):
        torch.set_num_threads(1)
        for strategy in ('entropy', 'albl', 'coreset', 'least_confidence', 'margin', 'badge', 'random'):
            with self.subTest(strategy=strategy), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                self.run_case(root / 'reference', strategy)
                self.run_case(root / 'checkpointed', strategy, extension=True)
                self.assert_same(root / 'reference', root / 'checkpointed')
                with self.assertRaises(StopAtEpoch):
                    self.run_case(root / 'interrupted', strategy, extension=True, stop=(1, 2))
                self.run_case(root / 'interrupted', strategy, extension=True, resume=True)
                self.assert_same(root / 'reference', root / 'interrupted')

    def test_round0_resume_without_a_committed_round(self):
        torch.set_num_threads(1)
        for stop in ((0, 1), (0, 3)):
            with self.subTest(stop=stop), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                self.run_case(root / 'reference', 'random')
                with self.assertRaises(StopAtEpoch):
                    self.run_case(root / 'interrupted', 'random', extension=True, stop=stop)
                self.run_case(root / 'interrupted', 'random', extension=True, resume=False)
                self.assert_same(root / 'reference', root / 'interrupted')


if __name__ == '__main__':
    unittest.main(verbosity=2)
