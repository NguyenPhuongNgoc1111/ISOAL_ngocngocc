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

    def test_actual_query_charges_weak_and_full_at_both_sweep_prices(self):
        n=12
        features=np.eye(n,dtype=np.float32)
        probs=np.tile(np.array([.6,.4]),(n,1))
        labels=dict(full=np.zeros(n,dtype=int),weak_gt=np.zeros(n,dtype=int),
                    weak_pred=np.zeros(n,dtype=int),full_pred=np.zeros(n,dtype=int))
        for price in (.05,.01):
            for kind,annotation in (('ai_weak',1),('ai_full',2)):
                with self.subTest(price=price,kind=kind):
                    improvements=dict(ai_weak=0.,ai_full=0.,human_full=0.)
                    improvements[kind]=1.
                    # One active percentile prevents diversity selection from adding another action.
                    uncertainty=np.zeros(n);uncertainty[0]=1.
                    with patch.object(ISO,'get_norm_feat_and_prob',return_value=(features,probs,probs)), \
                         patch.object(ISO,'get_expected_improvement',return_value=improvements), \
                         patch.object(ISO,'to_percentile',return_value=uncertainty):
                        result=ISO.query(round=1,budget=price,cost_weak=price,X_train=np.arange(n),
                            y_train=labels,annotation_type=np.zeros(n,dtype=int),val_loader=None,model=None,
                            num_classes=2,num_super_classes=2,optimizer='adam',lr=3e-5,image_size=16,
                            batch_size=32,num_workers=1,num_epochs=1,uncertainty='margin',device='cpu',
                            round0_full_path=None,transition_matrix_weak_path=None,
                            transition_matrix_full_path=None,use_transition_matrix=False)
                    self.assertEqual(int((result==annotation).sum()),1)
                    self.assertEqual(int((result!=0).sum()),1)


if __name__=='__main__':
    unittest.main(verbosity=2)
