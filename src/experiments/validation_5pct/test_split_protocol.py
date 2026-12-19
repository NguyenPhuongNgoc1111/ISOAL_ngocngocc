"""Partition, quota, provenance and compatibility checks for validation 5%."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from split_protocol import split_five_percent


class ValidationSplitTest(unittest.TestCase):
    def test_ceil_is_applied_per_class_and_all_rows_are_preserved(self):
        labels=np.repeat(np.arange(4),[29,30,66,11700])
        train,val,counts=split_five_percent(labels)
        self.assertEqual([r['validation_count'] for r in counts],[2,2,4,585])
        self.assertEqual(len(np.intersect1d(train,val)),0)
        np.testing.assert_array_equal(np.sort(np.r_[train,val]),np.arange(len(labels)))

    def test_seed_is_fixed_without_mutating_global_rng(self):
        labels=np.repeat(np.arange(3),[30,100,200])
        np.random.seed(7);expected=np.random.random(4);np.random.seed(7)
        first=split_five_percent(labels)
        np.testing.assert_array_equal(np.random.random(4),expected)
        for a,b in zip(first[:2],split_five_percent(labels)[:2]):np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(first[1],split_five_percent(labels,43)[1]))

    def test_cub_sized_classes_preserve_the_previous_two_per_class_split(self):
        labels=np.repeat(np.arange(3),[29,30,29])
        rng=np.random.default_rng(42);old_train=[];old_val=[]
        for c in np.unique(labels):
            indices=np.flatnonzero(labels==c);rng.shuffle(indices);old_val.extend(indices[:2]);old_train.extend(indices[2:])
        train,val,_=split_five_percent(labels)
        np.testing.assert_array_equal(train,old_train);np.testing.assert_array_equal(val,old_val)

    def test_invalid_labels_or_empty_training_classes_are_rejected(self):
        for values in (np.array([]),np.array([0.0,1.0]),np.array([-1,0]),np.zeros((2,2),dtype=int),np.array([0,1])):
            with self.assertRaises(ValueError):split_five_percent(values)


if __name__=='__main__':unittest.main(verbosity=2)
