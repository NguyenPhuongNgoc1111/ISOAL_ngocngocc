"""Prepare reviewed split manifests only. This command never submits GPU jobs."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(PROJECT/'experiments/open_vlm')]
from split_protocol import split_five_percent
from multi_model_metadata import DATASETS, load_metadata

EXPECTED = {'cub200':(5994,5594,400), 'aircraft':(6667,6267,400),
            'mammal':(68917,65442,3475), 'insect_mini':(126300,119924,6376)}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable_write(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=data:raise ValueError(f'An existing split artifact changed: {path}')
    else:
        with path.open('xb') as f:f.write(data)


def npy_bytes(values):
    buffer=io.BytesIO();np.save(buffer,values,allow_pickle=False);return buffer.getvalue()


def old_split(labels):
    # Same seeded class order and shuffle as the pinned two-per-class loader.
    rng=np.random.default_rng(42);train=[];validation=[]
    for c in np.unique(labels):
        indices=np.flatnonzero(labels==c);rng.shuffle(indices)
        validation.extend(indices[:2]);train.extend(indices[2:])
    return np.asarray(train),np.asarray(validation)


def official_test_audit(dataset, rows, evidence):
    root=Path(evidence['data_root']);test_files=[]
    # Metadata already supplies a resolved dataset root and safe relative names.
    # Compare normalized metadata paths without stat-ing every image over NFS.
    normal=lambda path:os.path.normpath(str(path))
    if dataset=='cub200':
        split_file=root/'train_test_split.txt';images_file=root/'images.txt'
        split={int(line.split()[0]):int(line.split()[1]) for line in split_file.read_text().splitlines() if line.strip()}
        test={normal(root/'images'/line.split(' ',1)[1].strip()) for line in images_file.read_text().splitlines()
              if line.strip() and split[int(line.split()[0])]==0}
        test_files=[split_file,images_file];expected=5794
    elif dataset=='aircraft':
        path=root/'data/images_variant_test.txt';test_files=[path];expected=3333
        test={normal(root/'data/images'/(line.split(' ',1)[0]+'.jpg')) for line in path.read_text().splitlines() if line.strip()}
    else:
        path=root/('val_manifest.csv' if dataset=='mammal' else 'test_manifest.csv')
        test_files=[path];expected=2460 if dataset=='mammal' else 25260
        with path.open(newline='') as stream:test={normal(root/r['file_name']) for r in csv.DictReader(stream)}
    train={normal(r['image_path']) for r in rows}
    if len(test)!=expected or train.intersection(test):
        raise ValueError('Official test count changed or source train overlaps official test')
    return dict(test_count=expected,source_train_test_overlap=0,
                metadata_sha256={str(p):sha(p) for p in test_files})


def prepare(dataset, control):
    rows,names,evidence=load_metadata(dataset)
    test_audit=official_test_audit(dataset,rows,evidence)
    labels=np.asarray([row['full_gt_id'] for row in rows],dtype=np.int64)
    train,validation,counts=split_five_percent(labels,seed=42)
    if (len(rows),len(train),len(validation))!=EXPECTED[dataset]:
        raise ValueError('Source, training or validation size changed')
    old_train,old_validation=old_split(labels)
    same=np.array_equal(train,old_train) and np.array_equal(validation,old_validation)
    if same!=(dataset=='cub200'):raise ValueError('Unexpected equivalence with the old validation split')
    if not set(old_validation).issubset(set(validation)):
        raise ValueError('The new split unexpectedly lost old validation samples')
    folder=control/dataset
    artifacts={folder/'train_indices.npy':npy_bytes(train), folder/'validation_indices.npy':npy_bytes(validation)}
    for split,indices in (('train',train),('validation',validation)):
        buffer=io.StringIO(newline='')
        fields=('row_index','source_train_index','image_id','file_name','full_class_id','full_class_name','weak_class_id','weak_class_name')
        writer=csv.DictWriter(buffer,fieldnames=fields);writer.writeheader()
        for i,source_index in enumerate(indices):
            r=rows[int(source_index)]
            writer.writerow(dict(row_index=i,source_train_index=int(source_index),image_id=r['image_id'],file_name=r['file_name'],
                                 full_class_id=r['full_gt_id'],full_class_name=r['full_gt'],weak_class_id=r['weak_gt_id'],weak_class_name=r['weak_gt']))
        artifacts[folder/f'{split}_manifest.csv']=buffer.getvalue().encode()
    buffer=io.StringIO(newline='');writer=csv.DictWriter(buffer,fieldnames=('full_class','full_class_name','source_count','validation_count','train_count'));writer.writeheader()
    for row in counts:writer.writerow(dict(row,full_class_name=names['full'][row['full_class']]))
    artifacts[folder/'per_class_counts.csv']=buffer.getvalue().encode()
    for path,data in artifacts.items():immutable_write(path,data)
    plan=dict(protocol='validation_5pct_per_full_class_seed42',dataset=dataset,validation_percent=5,rounding='ceil',split_seed=42,
              source_train_count=len(rows),train_count=len(train),validation_count=len(validation),full_classes=len(names['full']),weak_classes=len(names['weak']),
              source_full_labels_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
              train_indices=str(folder/'train_indices.npy'),validation_indices=str(folder/'validation_indices.npy'),
              artifact_sha256={str(p):hashlib.sha256(data).hexdigest() for p,data in artifacts.items()},
              data_evidence=evidence,per_class_counts=counts,full_class_names=names['full'],weak_class_names=names['weak'],
              old_validation_count=len(old_validation),identical_to_old_two_per_class=same,old_validation_is_subset=True,
              official_test_unchanged=True,official_test_audit=test_audit,training_validation_overlap=0,
              prospective_R0_counts={str(percent):sum((row['train_count']*percent+99)//100 for row in counts) for percent in (3,5,10)})
    immutable_write(folder/'split_plan.json',(json.dumps(plan,indent=2,sort_keys=True)+'\n').encode())
    summary={k:plan[k] for k in ('dataset','source_train_count','train_count','validation_count','old_validation_count','identical_to_old_two_per_class','prospective_R0_counts')}
    summary['validation_per_class_min']=min(r['validation_count'] for r in counts)
    summary['validation_per_class_max']=max(r['validation_count'] for r in counts)
    print('SPLIT_PREFLIGHT_PASS '+json.dumps(summary),flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['all',*DATASETS],default='all')
    parser.add_argument('--control',type=Path,default=PROJECT/'result/B_100/control/validation_5pct_seed42')
    options=parser.parse_args();control=options.control.resolve()
    summaries=[prepare(dataset,control) for dataset in DATASETS if options.dataset in ('all',dataset)]
    immutable_write(control/f'summary_{options.dataset}.json',(json.dumps({'status':'PASS','jobs_submitted':0,'datasets':summaries},indent=2,sort_keys=True)+'\n').encode())
    print('SPLITS_ONLY_NO_JOBS_SUBMITTED',flush=True)


if __name__=='__main__':main()
