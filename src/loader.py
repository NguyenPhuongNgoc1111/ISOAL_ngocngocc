import torch
import numpy as np
from torchvision import transforms
from utils import seed_worker
from cub200 import load_cub_2011_train_test_as_numpy
from aircraft import load_aircraft_train_test_as_numpy
from mammal import load_inat21_mammal_as_numpy
from insect_mini import load_inat21_insect_mini_as_numpy

ANNOTATION_UNLABELED = 0
ANNOTATION_AI_WEAK = 1
ANNOTATION_AI_FULL = 2
ANNOTATION_HUMAN_FULL = 3


def add_full_pred_weak_labels(y_train, y_val, num_classes):
    """Attach VLM-Full predictions mapped to the dataset's weak taxonomy.

    The fine-to-weak lookup is inferred only from the deterministic class
    hierarchy represented by the ground-truth class ids.  It does not inspect
    whether an individual VLM prediction is correct.
    """
    full_to_weak = np.full(num_classes, -1, dtype=int)

    for split_name, labels in (("train", y_train), ("val", y_val)):
        full_gt = np.asarray(labels['full'])
        weak_gt = np.asarray(labels['weak_gt'])
        if full_gt.shape != weak_gt.shape:
            raise ValueError(
                f"{split_name}: full and weak ground-truth shapes differ: "
                f"{full_gt.shape} vs {weak_gt.shape}."
            )

        for full_label, weak_label in zip(full_gt, weak_gt):
            full_label = int(full_label)
            weak_label = int(weak_label)
            if not 0 <= full_label < num_classes or weak_label < 0:
                raise ValueError(
                    f"{split_name}: invalid hierarchy pair "
                    f"full={full_label}, weak={weak_label}."
                )
            previous = full_to_weak[full_label]
            if previous != -1 and previous != weak_label:
                raise ValueError(
                    f"Fine class {full_label} maps to multiple weak classes: "
                    f"{previous} and {weak_label}."
                )
            full_to_weak[full_label] = weak_label

    missing = np.where(full_to_weak == -1)[0]
    if len(missing) > 0:
        raise ValueError(
            "Cannot build a complete fine-to-weak mapping; missing fine classes: "
            f"{missing.tolist()}"
        )

    for split_name, labels in (("train", y_train), ("val", y_val)):
        full_pred = np.asarray(labels['full_pred'])
        mapped = np.full(full_pred.shape, -1, dtype=int)
        valid = (full_pred >= 0) & (full_pred < num_classes)
        mapped[valid] = full_to_weak[full_pred[valid].astype(int)]
        labels['full_pred_weak'] = mapped
        print(
            f"Mapped VLM-Full to weak labels for {split_name}: "
            f"{int(np.sum(mapped != -1))}/{len(mapped)} available."
        )

    return full_to_weak


def split_val_per_class(y, n_val_per_class=2, seed=42):
    rng = np.random.default_rng(seed)
    idx_val = []
    idx_train = []

    for c in np.unique(y):
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)

        if len(idx_c) < n_val_per_class:
            raise ValueError(
                f"Class {c} has only {len(idx_c)} samples, "
                f"but {n_val_per_class} are required for validation."
            )

        idx_val.extend(idx_c[:n_val_per_class])
        idx_train.extend(idx_c[n_val_per_class:])
    
    assert len(set(idx_train) & set(idx_val)) == 0
    return np.array(idx_train), np.array(idx_val)


def download_dataset(dataset='cub200', use_vlm_labels=True):
    # Initialize variables to avoid UnboundLocalError if branching logic changes.
    y_train_full, y_val_full = None, None
    y_train_weak_gt, y_val_weak_gt = None, None
    y_train_weak_pred, y_val_weak_pred = None, None
    y_train_full_pred, y_val_full_pred = None, None

    if dataset == 'cub200':
        X_train, y_train, y_train_weak_gt, y_train_weak_pred, y_train_full_pred, X_test, y_test, y_test_weak = load_cub_2011_train_test_as_numpy(
            use_vlm_labels=use_vlm_labels)
        
        idx_train, idx_val = split_val_per_class(y_train, n_val_per_class=2, seed=42)

        X_train, X_val = X_train[idx_train], X_train[idx_val]
        y_train_full, y_val_full = y_train[idx_train], y_train[idx_val]
        y_train_weak_gt, y_val_weak_gt = y_train_weak_gt[idx_train], y_train_weak_gt[idx_val]
        y_train_weak_pred, y_val_weak_pred = y_train_weak_pred[idx_train], y_train_weak_pred[idx_val]
        y_train_full_pred, y_val_full_pred = y_train_full_pred[idx_train], y_train_full_pred[idx_val]

    elif dataset == 'aircraft':
        X_train, y_train, y_train_weak_gt, y_train_weak_pred, y_train_full_pred, X_test, y_test, y_test_weak = load_aircraft_train_test_as_numpy(
            use_vlm_labels=use_vlm_labels)
        
        idx_train, idx_val = split_val_per_class(y_train, n_val_per_class=2, seed=42)
    
        X_train, X_val = X_train[idx_train], X_train[idx_val]
        y_train_full, y_val_full = y_train[idx_train], y_train[idx_val]
        y_train_weak_gt, y_val_weak_gt = y_train_weak_gt[idx_train], y_train_weak_gt[idx_val]
        y_train_weak_pred, y_val_weak_pred = y_train_weak_pred[idx_train], y_train_weak_pred[idx_val]
        y_train_full_pred, y_val_full_pred = y_train_full_pred[idx_train], y_train_full_pred[idx_val]

    elif dataset == 'mammal':
        (
            X_train,
            y_train,
            y_train_weak_gt,
            y_train_weak_pred,
            y_train_full_pred,
            X_test,
            y_test,
            y_test_weak,
        ) = load_inat21_mammal_as_numpy(
            image_size=224,
            use_vlm_labels=use_vlm_labels,
        )

        # Fixed across experiment seeds, matching CUB200 and Aircraft.
        idx_train, idx_val = split_val_per_class(
            y_train, n_val_per_class=2, seed=42
        )

        X_train, X_val = X_train[idx_train], X_train[idx_val]
        y_train_full, y_val_full = y_train[idx_train], y_train[idx_val]
        y_train_weak_gt, y_val_weak_gt = (
            y_train_weak_gt[idx_train],
            y_train_weak_gt[idx_val],
        )
        y_train_weak_pred, y_val_weak_pred = (
            y_train_weak_pred[idx_train],
            y_train_weak_pred[idx_val],
        )
        y_train_full_pred, y_val_full_pred = (
            y_train_full_pred[idx_train],
            y_train_full_pred[idx_val],
        )

    elif dataset == 'insect_mini':
        (
            X_train,
            y_train,
            y_train_weak_gt,
            y_train_weak_pred,
            y_train_full_pred,
            X_test,
            y_test,
            y_test_weak,
        ) = load_inat21_insect_mini_as_numpy(
            image_size=224,
            use_vlm_labels=use_vlm_labels,
        )

        # Fixed across experiment seeds, matching the other datasets.
        idx_train, idx_val = split_val_per_class(
            y_train,
            n_val_per_class=2,
            seed=42,
        )

        X_train, X_val = X_train[idx_train], X_train[idx_val]
        y_train_full, y_val_full = y_train[idx_train], y_train[idx_val]
        y_train_weak_gt, y_val_weak_gt = (
            y_train_weak_gt[idx_train],
            y_train_weak_gt[idx_val],
        )
        y_train_weak_pred, y_val_weak_pred = (
            y_train_weak_pred[idx_train],
            y_train_weak_pred[idx_val],
        )
        y_train_full_pred, y_val_full_pred = (
            y_train_full_pred[idx_train],
            y_train_full_pred[idx_val],
        )
        
    else:
        raise NameError("dataset {} is not supported".format(dataset))

    y_train = {
        'full': y_train_full,
        'weak_gt': y_train_weak_gt,
        'weak_pred': y_train_weak_pred,
        'full_pred': y_train_full_pred,
    }
    y_val = {
        'full': y_val_full,
        'weak_gt': y_val_weak_gt,
        'weak_pred': y_val_weak_pred,
        'full_pred': y_val_full_pred,
    }
    y_test = {'full': y_test, 'weak': y_test_weak}

    return X_train, y_train, X_val, y_val, X_test, y_test

class Dataset(torch.utils.data.Dataset):
    def __init__(self, X, y, load_index, transform, annotation_type=None):
        self.X = X
        self.y = y
        self.load_index = load_index
        self.transform = transform
        self.annotation_type = annotation_type

    def __len__(self):
        return len(self.load_index)

    def __getitem__(self, idx):
            original_idx = self.load_index[idx]

            X = self.X[original_idx]
            X = self.transform(X)
            
            y_full_gt = self.y['full'][original_idx]
            selected_y_full = y_full_gt
            
            if 'weak_gt' in self.y:
                y_weak_gt = self.y['weak_gt'][original_idx]

                current_type = -1
                
                if self.annotation_type is not None:
                    y_weak_pred = self.y['weak_pred'][original_idx]
                    y_full_pred = self.y.get('full_pred', np.full(len(self.y['full']), -1, dtype=int))[original_idx]
                    current_type = self.annotation_type[original_idx]
                    
                    if current_type == ANNOTATION_AI_WEAK:
                        selected_y_weak = y_weak_pred
                        selected_y_full = -1
                            
                    elif current_type == ANNOTATION_AI_FULL:
                        mapped_full_weak = self.y.get('full_pred_weak')
                        selected_y_weak = (
                            -1
                            if mapped_full_weak is None
                            else mapped_full_weak[original_idx]
                        )
                        selected_y_full = y_full_pred

                    elif current_type == ANNOTATION_HUMAN_FULL:
                        selected_y_weak = y_weak_gt
                        selected_y_full = y_full_gt
                        
                    else:
                        selected_y_weak = -1
                        selected_y_full = -1
                        raise ValueError(f"Unexpected annotation_type: {current_type}. Only 1, 2, or 3 are expected")
                
                # VALIDATION
                else:
                    selected_y_weak = y_weak_gt
                    selected_y_full = y_full_gt
                
                return {
                    'X': X,
                    'y_full': selected_y_full,
                    'y_full_gt': y_full_gt,
                    'y_weak': selected_y_weak,
                    'idx': original_idx,
                    'annotation_type': current_type,
                }

            else:
                # TEST LOADER
                y_weak = self.y['weak'][original_idx]
                return {'X': X, 'y_full': y_full_gt, 'y_weak': y_weak, 'idx': original_idx, 'annotation_type': -1}
    
def set_train_loader(X, y, load_index, annotation_type, image_size, batch_size=128, num_workers=4,seed=42):
    train_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(image_size),
        transforms.RandomCrop(image_size, padding=image_size//8),
        transforms.RandomHorizontalFlip(),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    train_dataset = Dataset(X=X, y=y, load_index=load_index, 
                            transform=train_transforms, 
                            annotation_type=annotation_type,
                            )
    
    g = torch.Generator()
    g.manual_seed(seed)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=False, worker_init_fn=seed_worker,generator=g)
    return train_loader

def set_test_loader(X, y, image_size, batch_size=128, num_workers=4):
    test_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    test_dataset = Dataset(X=X, y=y, load_index=np.arange(len(X)), transform=test_transforms)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,  num_workers=num_workers, pin_memory=False)
    return test_loader

def set_unlabeled_loader(X, y, load_index, image_size, batch_size=128, num_workers=4):
    test_transforms = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        
    ])
    unlabeled_dataset = Dataset(X=X, y=y, load_index=load_index, transform=test_transforms)
    unlabeled_loader = torch.utils.data.DataLoader(
        unlabeled_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)
    return unlabeled_loader
        
if __name__ == '__main__':    
    X_train, y_train, X_val, y_val, X_test, y_test = download_dataset(dataset='aircraft')
