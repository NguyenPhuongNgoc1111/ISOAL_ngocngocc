"""Read the same deterministic RGB/resize pixels without storing the image pool."""
from contextlib import redirect_stderr, redirect_stdout
import importlib
import io
import os
from pathlib import Path
import pickle
import resource

import numpy as np
from PIL import Image
from torchvision import transforms


class LazyImages:
    """An indexable image array; vector indexing returns another lightweight view."""
    def __init__(self,root,file_names,image_size=224,indices=None):
        self.root=Path(root)
        self.file_names=np.asarray(file_names,dtype=object)
        self.indices=np.arange(len(self.file_names),dtype=np.int64) if indices is None else np.asarray(indices,dtype=np.int64)
        if self.indices.ndim!=1:raise ValueError('Image row indices must be one-dimensional')
        self.image_size=int(image_size)
        self.resize=transforms.Resize((self.image_size,self.image_size))

    def __len__(self):return len(self.indices)

    @property
    def shape(self):return (len(self),self.image_size,self.image_size,3)

    @property
    def dtype(self):return np.dtype(np.uint8)

    @property
    def ndim(self):return 4

    def __array__(self,*args,**kwargs):
        raise TypeError('Bulk materialization is disabled; read image rows through the DataLoader')

    def __getitem__(self,index):
        mapped=self.indices[index]
        if np.ndim(mapped)!=0:
            return LazyImages(self.root,self.file_names,self.image_size,mapped)
        path=self.root/str(self.file_names[int(mapped)])
        try:
            with Image.open(path) as image:
                pixels=self.resize(image.convert('RGB'))
                return np.asarray(pixels,dtype=np.uint8)
        except Exception as error:
            raise OSError('Could not load image: '+str(path)) from error


def native_module(dataset):
    if dataset not in ('mammal','insect_mini'):raise ValueError('Unsupported lazy dataset')
    return importlib.import_module(dataset)


def source_arrays(dataset,image_size=224,use_vlm_labels=False):
    if use_vlm_labels is not False:raise ValueError('Conventional methods must disable VLM labels')
    module=native_module(dataset)
    metadata=module.load_mammal_metadata if dataset=='mammal' else module.load_insect_mini_metadata
    root,train,test,full,weak,weak_pred,full_pred,test_full,test_weak=metadata(use_vlm_labels=False)
    train_images=LazyImages(root,train['file_name'].to_numpy(copy=True),image_size)
    test_images=LazyImages(root,test['file_name'].to_numpy(copy=True),image_size)
    return train_images,full,weak,weak_pred,full_pred,test_images,test_full,test_weak


def install_source(plan):
    import loader
    os.environ.update(plan['environment'])
    ds=plan['dataset']
    function='load_inat21_mammal_as_numpy' if ds=='mammal' else 'load_inat21_insect_mini_as_numpy'
    def lazy(image_size=224,use_vlm_labels=False):
        return source_arrays(ds,image_size,use_vlm_labels)
    setattr(loader,function,lazy)


def audit_inputs(plan):
    """Compare native pixels and actual worker-based augmentations, including RNG."""
    from unittest.mock import patch
    import torch
    import loader
    import conventional_protocol as p
    from experiments.conventional import run as engine_module
    from parallel_vcr import capture_rng,digest
    from utils import set_reproductibility
    ds=plan['dataset'];os.environ.update(plan['environment'])
    module=native_module(ds)
    metadata=module.load_mammal_metadata if ds=='mammal' else module.load_insect_mini_metadata
    root,train_df,test_df,full,weak,_,_,test_full,test_weak=metadata(use_vlm_labels=False)
    engine=importlib.reload(engine_module)
    original_split=loader.split_val_per_class
    function='load_inat21_mammal_as_numpy' if ds=='mammal' else 'load_inat21_insect_mini_as_numpy'
    def lazy(**kwargs):return source_arrays(ds,**kwargs)
    try:
        with patch.object(loader,function,lazy):
            p.install(engine,plan)
            X,y,Xv,yv,Xt,yt=engine.download_dataset(ds,False)
        assert all(isinstance(a,LazyImages) for a in (X,Xv,Xt))
        assert tuple(len(a) for a in (X,Xv,Xt))==(plan['pool_count'],plan['validation_count'],plan['test_count'])
        assert X.shape==(len(X),224,224,3) and X.dtype==np.uint8
        positions=sorted({0,len(X)-1}|{int(np.flatnonzero(y['full']==c)[0]) for c in np.unique(y['full'])})
        source_positions=X.indices[np.asarray(positions)]
        test_positions=sorted({0,len(Xt)-1}|{int(np.flatnonzero(yt['full']==c)[0]) for c in np.unique(yt['full'])})
        with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            gold=module.load_images(root,train_df.iloc[source_positions].reset_index(drop=True),224,'MIG audit train')
            gold_test=module.load_images(root,test_df.iloc[test_positions].reset_index(drop=True),224,'MIG audit test')
        for n,i in enumerate(positions):np.testing.assert_array_equal(X[i],gold[n])
        for n,i in enumerate(test_positions):np.testing.assert_array_equal(Xt[i],gold_test[n])
        # Nested/boolean/slice views must preserve original source-row identities.
        subset=X[np.array(positions[:8])]
        nested=subset[np.array([True,False,True,False,True,False,True,False])][::-1]
        for n,i in enumerate(positions[:8][::2][::-1]):np.testing.assert_array_equal(nested[n],X[i])
        restored=pickle.loads(pickle.dumps(subset))
        np.testing.assert_array_equal(restored[0],subset[0])
        try:np.asarray(X)
        except TypeError:pass
        else:raise AssertionError('A full image-pool allocation was permitted')
        n=min(64,len(positions));selected=np.asarray(positions[:n])
        eager=gold[:n];lazy_view=X[selected]
        sample_labels={k:v[selected] for k,v in y.items()}
        modes=[]
        for mode in ('train','evaluation','inference'):
            results=[]
            for array in (eager,lazy_view):
                set_reproductibility(12345)
                if mode=='train':
                    batches=loader.set_train_loader(X=array,y=sample_labels,load_index=np.arange(n),annotation_type=None,
                        image_size=224,batch_size=32,num_workers=4,seed=17)
                elif mode=='evaluation':
                    batches=loader.set_test_loader(X=array,y=sample_labels,image_size=224,batch_size=32,num_workers=4)
                else:
                    batches=loader.set_unlabeled_loader(X=array,y=sample_labels,load_index=np.arange(n),
                        image_size=224,batch_size=32,num_workers=4)
                output=list(batches)
                results.append((output,digest(capture_rng('cpu'))))
            assert results[0][1]==results[1][1]
            for left,right in zip(results[0][0],results[1][0]):
                assert left.keys()==right.keys()
                for key in left:assert torch.equal(left[key],right[key]),(mode,key)
            modes.append(mode)
        return dict(dataset=ds,status='PASS',native_pixels_checked=len(positions)+len(test_positions),
            native_resize_pixel_exact=True,train_augmentation_batches_exact=True,evaluation_batches_exact=True,
            acquisition_inference_batches_exact=True,
            parent_RNG_exact=True,num_workers=4,batch_size=32,row_order_and_nested_indexing=True,pickle_safe=True,
            bulk_image_allocation_blocked=True,source_pixel_pool_not_preloaded=True,
            parent_peak_RSS_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2))
    finally:
        loader.split_val_per_class=original_split
