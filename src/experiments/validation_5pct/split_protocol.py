"""Deterministic validation = ceil(5% of every source-train full class)."""
import numpy as np


def split_five_percent(labels, seed=42):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer) or not len(labels) or np.any(labels < 0):
        raise ValueError('Source full labels must be a nonempty nonnegative integer vector')
    rng = np.random.default_rng(seed)
    train, validation, counts = [], [], []
    for class_id in np.unique(labels):
        indices = np.flatnonzero(labels == class_id)
        rng.shuffle(indices)
        quota = (len(indices) + 19) // 20
        if quota >= len(indices):
            raise ValueError(f'Class {class_id} would have no training samples')
        validation.extend(indices[:quota]); train.extend(indices[quota:])
        counts.append(dict(full_class=int(class_id), source_count=len(indices),
                           validation_count=quota, train_count=len(indices)-quota))
    train, validation = np.asarray(train, dtype=np.int64), np.asarray(validation, dtype=np.int64)
    if (len(np.intersect1d(train, validation)) or len(train)+len(validation)!=len(labels)
            or len(np.unique(np.r_[train, validation]))!=len(labels)):
        raise RuntimeError('Validation partition lost, duplicated or overlapped source samples')
    return train, validation, counts
