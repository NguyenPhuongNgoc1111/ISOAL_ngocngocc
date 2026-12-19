"""Protect completed rounds, calibration and checkpoints during timeout recovery."""
import argparse
import copy
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1]/'experiments/transition_diagnostics')]
from resume_protocol import (atomic_checkpoint_save, capture_rng, checkpoint_audit,
                             install_resume, load_checked, normalized_args,
                             restore_rng, resumed_legacy_plan)


class ResumeRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        initial=self.root/'initial.npy';np.save(initial,np.array([0,3]))
        matrix=self.root/'T.npy';np.save(matrix,np.eye(2))
        args=dict(dataset='mammal',output_dir=str(self.root),num_rounds=6,resume=False,
                  budget=100,no_transition_matrix=False)
        self.legacy=dict(dataset='mammal',pool_count=6,initial_path=str(initial),
                         initial_sha256='',initial_count=2,per_class_counts=[],plan_path='original.json',
                         core_code_sha256={},protocol_code_sha256={},
                         variants={'w_T':dict(args=args,output_dir=str(self.root))},
                         matrices={kind:{'path':str(matrix)} for kind in ('full','weak')})
        self.rows=[dict(round='0',test_accuracy='11'),dict(round='1',test_accuracy='12')]
        self.checkpoint=dict(args=copy.deepcopy(args),round=2,test_acc=12,
                             annotation_type=np.array([3,0,1,3,2,0]),
                             model_state_dict={'weight':torch.zeros(1)},
                             transition_matrix_full=np.eye(2),transition_matrix_weak=np.eye(2),
                             transition_matrix_ai_full_weak=None)

    def test_only_completed_round_boundary_can_resume(self):
        result=checkpoint_audit(self.legacy,'w_T',self.checkpoint,self.rows)
        self.assertEqual(result['remaining_rounds'],[2,3,4,5])
        self.assertTrue(result['legacy_rng_unavailable'])
        for wrong in (self.rows[:-1], self.rows[::-1]):
            with self.assertRaises(ValueError):checkpoint_audit(self.legacy,'w_T',self.checkpoint,wrong)

    def test_changed_budget_or_T_or_initial_labels_are_rejected(self):
        for change in ('budget','T','labels'):
            checkpoint=copy.deepcopy(self.checkpoint)
            if change=='budget':checkpoint['args']['budget']=500
            elif change=='T':checkpoint['transition_matrix_full'][0,0]=.5
            else:checkpoint['annotation_type'][0]=0
            with self.assertRaises((ValueError,AssertionError)):
                checkpoint_audit(self.legacy,'w_T',checkpoint,self.rows)

    def test_missing_latest_is_an_error_not_fresh_training(self):
        with self.assertRaises(FileNotFoundError):
            load_checked(dict(original_plan=self.legacy,variant='w_T',preserved_files={}))

    def test_initializer_is_preserved_and_old_rounds_cannot_repeat(self):
        resumed=resumed_legacy_plan(self.legacy,'w_T')
        self.assertFalse(self.legacy['variants']['w_T']['args']['resume'])
        self.assertEqual(normalized_args(resumed['variants']['w_T']['args']),normalized_args(self.checkpoint['args']))
        manifest=self.root/'run_manifest.json';manifest.write_text(json.dumps({'args':self.checkpoint['args']}))
        before=manifest.read_bytes()
        engine=SimpleNamespace(ROUND0_SAMPLES_PER_CLASS=3,
            parse_option=lambda:argparse.Namespace(**resumed['variants']['w_T']['args']),
            write_run_manifest=lambda *a: self.fail('Original manifest must be retained'),
            query=lambda *a,**kw:'original_query',load_checkpoint=lambda *a:self.checkpoint,
            checkpoint_payload=lambda *a,**kw:copy.deepcopy(self.checkpoint))
        plan=dict(original_plan=self.legacy,variant='w_T',next_R=2,checkpoint_sha256='pinned',control=str(self.root))
        install_resume(engine,plan)
        self.assertIsNone(engine.ROUND0_SAMPLES_PER_CLASS)
        engine.write_run_manifest(engine.parse_option())
        self.assertEqual(manifest.read_bytes(),before)
        with self.assertRaises(ValueError):engine.query(round=0)
        self.assertEqual(engine.query(round=2),'original_query')
        with self.assertRaises(ValueError):engine.query(round=1)

    def test_failed_checkpoint_write_keeps_previous_checkpoint(self):
        directory=self.root/'checkpoints';directory.mkdir()
        latest=directory/'latest.pt';latest.write_bytes(b'previous completed round')
        def fail(value,stream,*a,**kw):
            stream.write(b'incomplete checkpoint');raise RuntimeError('interrupted save')
        with self.assertRaises(RuntimeError):atomic_checkpoint_save(fail,{},latest)
        self.assertEqual(latest.read_bytes(),b'previous completed round')
        self.assertEqual(list(directory.iterdir()),[latest])
        atomic_checkpoint_save(torch.save,{'round':3},latest)
        self.assertEqual(torch.load(latest,weights_only=False)['round'],3)

    def test_future_resume_restores_python_numpy_and_torch_rng(self):
        random.seed(7);np.random.seed(7);torch.manual_seed(7)
        with patch.object(torch.cuda,'is_available',return_value=False):state=capture_rng()
        expected=(random.random(),np.random.rand(),torch.rand(4))
        random.seed(19);np.random.seed(19);torch.manual_seed(19)
        restore_rng(state)
        self.assertEqual(random.random(),expected[0]);self.assertEqual(np.random.rand(),expected[1])
        torch.testing.assert_close(torch.rand(4),expected[2],rtol=0,atol=0)

    def test_rng_tensors_are_moved_back_to_cpu_after_gpu_checkpoint_loading(self):
        with patch.object(torch.cuda,'is_available',return_value=False):state=capture_rng()
        tensor=state['torch']
        class MappedState:
            def cpu(self):return tensor
        state['torch']=MappedState()
        restore_rng(state)
        torch.testing.assert_close(torch.get_rng_state(),tensor,rtol=0,atol=0)


if __name__=='__main__':unittest.main(verbosity=2)
