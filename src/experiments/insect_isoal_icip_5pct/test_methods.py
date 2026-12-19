"""Verify two-source VCR equivalence and actual acquisition price/masking semantics."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SOURCE=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(SOURCE),str(SOURCE/'experiments/parallel_vcr')]
import numpy as np
import torch
import ISO
from parallel_vcr import ParallelVCR,capture_rng,digest,restore_rng,weights_digest
from test_parallel_vcr import toy_inputs
from utils import set_reproductibility


class MatchedMethodsTest(unittest.TestCase):
    def check_two_source(self,human=False,with_t=False):
        torch.set_num_threads(1)
        set_reproductibility(0)
        inputs=toy_inputs(with_t=with_t)
        inputs['annotation_type'][inputs['annotation_type']==2]=0
        inputs['y_train']['full_pred'][:]=-1
        inputs['transition_matrix_full']=None
        if human:
            inputs['y_train']['weak_pred']=inputs['y_train']['weak_gt'].copy()
        initial=capture_rng('cpu');serial=[];original=ISO.train
        def record(*args,**kwargs):
            model,score,history=original(*args,**kwargs)
            serial.append((float(score),weights_digest(model)))
            return model,score,history
        with patch.object(ISO,'train',record):
            expected=ISO.get_expected_improvement(**inputs)
        after=capture_rng('cpu');restore_rng(initial,'cpu')
        with tempfile.TemporaryDirectory() as directory:
            backend=ParallelVCR(directory,['cpu0','cpu1','cpu2','cpu3'],cpu_test=True,check_weights=True)
            try:
                self.assertEqual(backend(**inputs),expected)
                self.assertEqual(digest(capture_rng('cpu')),digest(after))
                self.assertEqual(len(backend.last_results),30)
                for index,(score,weights) in enumerate(serial):
                    result=backend.last_results[str(index)]
                    self.assertEqual(result['val_accuracy'],score)
                    self.assertEqual(result['weights_digest'],weights)
                    self.assertNotEqual(result['kind'],'ai_full')
                restore_rng(initial,'cpu')
                self.assertEqual(backend(**inputs),expected)
                self.assertEqual(digest(capture_rng('cpu')),digest(after))
            finally:
                backend.close()

    def test_ISOAL_Human_Weak_matches_serial_and_cached_resume(self):
        self.check_two_source(human=True)

    def test_ICIP_without_T_matches_serial_and_cached_resume(self):
        self.check_two_source()

    def test_ICIP_with_only_Tweak_matches_serial_and_cached_resume(self):
        self.check_two_source(with_t=True)



if __name__=='__main__':
    unittest.main(verbosity=2)
