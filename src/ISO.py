import numpy as np
import torch
import torch.nn.functional as F
import copy
import os
import sys
from loader import (
    ANNOTATION_AI_FULL,
    ANNOTATION_AI_WEAK,
    ANNOTATION_HUMAN_FULL,
    set_unlabeled_loader,
)
from train_nn import train

def smooth_transition_matrix(transition_matrix, alpha):
    if alpha <= 0:
        return transition_matrix
    if alpha >= 1:
        raise ValueError("transition matrix smoothing alpha must be in [0, 1).")

    transition_matrix = transition_matrix.astype(float, copy=True)
    num_classes = transition_matrix.shape[1]
    uniform = np.full_like(transition_matrix, 1.0 / num_classes)

    row_sums = transition_matrix.sum(axis=1, keepdims=True)
    zero_rows = np.isclose(row_sums.squeeze(axis=1), 0.0)
    if np.any(zero_rows):
        transition_matrix[zero_rows] = uniform[zero_rows]

    smoothed = (1.0 - alpha) * transition_matrix + alpha * uniform
    smoothed_row_sums = smoothed.sum(axis=1, keepdims=True)
    return smoothed / smoothed_row_sums

def cal_transition_matrix(
    y_train,
    selected_indices,
    true_key,
    pred_key,
    num_classes,
    label_name,
    smoothing_alpha=0.0,
):
    
    print(f"Calculating {label_name} transition matrix from {len(selected_indices)} samples...")
    
    pred_labels = y_train[pred_key][selected_indices]
    gt_labels = y_train[true_key][selected_indices]
    
    T_count = np.zeros((num_classes, num_classes), dtype=float)
    
    for pred, gt in zip(pred_labels, gt_labels):
        if pred == -1 or gt == -1: 
            continue
        T_count[gt, pred] += 1
        
    row_sums = T_count.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
        
    T_normalized = T_count / row_sums

    if smoothing_alpha > 0:
        T_normalized = smooth_transition_matrix(T_normalized, smoothing_alpha)
        print(f"Applied matrix smoothing to {label_name} transition matrix with alpha={smoothing_alpha}.")
    
    return T_normalized

def create_round0_transition_matrices(
    y_train,
    selected_indices,
    num_classes,
    num_super_classes,
    transition_matrix_weak_path,
    transition_matrix_full_path,
    smoothing_alpha=0.0,
    transition_matrix_full_to_weak_path=None,
):
    transition_matrix_weak = cal_transition_matrix(
        y_train,
        selected_indices,
        true_key='weak_gt',
        pred_key='weak_pred',
        num_classes=num_super_classes,
        label_name='AI-Weak',
        smoothing_alpha=smoothing_alpha,
    )
    save_transition_matrix(transition_matrix_weak_path, transition_matrix_weak)

    transition_matrix_full = None
    if np.any(y_train['full_pred'][selected_indices] != -1):
        transition_matrix_full = cal_transition_matrix(
            y_train,
            selected_indices,
            true_key='full',
            pred_key='full_pred',
            num_classes=num_classes,
            label_name='AI-Full',
            smoothing_alpha=smoothing_alpha,
        )
        save_transition_matrix(transition_matrix_full_path, transition_matrix_full)
    else:
        print("AI-Full labels unavailable. Skipping the full transition matrix.")

    if transition_matrix_full_to_weak_path is not None:
        if 'full_pred_weak' not in y_train:
            raise KeyError(
                "full_pred_weak is required to estimate T_full_to_weak."
            )
        transition_matrix_full_to_weak = cal_transition_matrix(
            y_train,
            selected_indices,
            true_key='weak_gt',
            pred_key='full_pred_weak',
            num_classes=num_super_classes,
            label_name='AI-Full-to-Weak',
            smoothing_alpha=smoothing_alpha,
        )
        save_transition_matrix(
            transition_matrix_full_to_weak_path,
            transition_matrix_full_to_weak,
        )

    return transition_matrix_weak, transition_matrix_full


def transition_calibration_indices(y_train, round0_indices, source):
    """Return the ground-truth indices used only to estimate transition matrices.

    ``round0`` preserves the published protocol: the matrices are estimated from
    the fixed Human-Full initialization. ``oracle_train`` is a diagnostic upper
    bound that uses every example in the active-learning training pool. It must
    never be reported as a budget-fair active-learning result.
    """
    round0_indices = np.asarray(round0_indices, dtype=int)
    if source == "round0":
        return round0_indices
    if source == "oracle_train":
        return np.arange(len(y_train["full"]), dtype=int)
    raise ValueError(
        "transition matrix source must be 'round0' or 'oracle_train'; "
        f"got {source!r}."
    )

def save_transition_matrix(path, transition_matrix):
    path_dir = os.path.dirname(path)
    if path_dir:
        os.makedirs(path_dir, exist_ok=True)
    np.save(path, transition_matrix)

def mask_invalid_actions(scores, annotation_type, y_train, budget, cost_ai, num_data, fill_value):
    data_indices = np.arange(num_data)
    ai_weak_actions = data_indices
    ai_full_actions = data_indices + num_data
    human_full_actions = data_indices + (2 * num_data)

    if budget < cost_ai:
        scores[ai_weak_actions] = fill_value
        scores[ai_full_actions] = fill_value
    if budget < 1:
        scores[human_full_actions] = fill_value

    weak_pred = y_train.get('weak_pred')
    if weak_pred is not None:
        scores[ai_weak_actions[weak_pred == -1]] = fill_value

    full_pred = y_train.get('full_pred')
    if full_pred is None:
        scores[ai_full_actions] = fill_value
    else:
        scores[ai_full_actions[full_pred == -1]] = fill_value

    ai_weak_indices = np.where(annotation_type == ANNOTATION_AI_WEAK)[0]
    scores[ai_weak_indices] = fill_value

    ai_full_indices = np.where(annotation_type == ANNOTATION_AI_FULL)[0]
    scores[ai_full_indices] = fill_value
    scores[ai_full_indices + num_data] = fill_value

    human_full_indices = np.where(annotation_type == ANNOTATION_HUMAN_FULL)[0]
    scores[human_full_indices] = fill_value
    scores[human_full_indices + num_data] = fill_value
    scores[human_full_indices + (2 * num_data)] = fill_value


def action_indices_for_sample(sample_idx, action_id, num_data):
    if action_id == 0:
        return [sample_idx]
    if action_id == 1:
        return [sample_idx + num_data, sample_idx]
    return [sample_idx + (2 * num_data), sample_idx + num_data, sample_idx]


@torch.no_grad()
def update_min_distances_incremental(features, new_indices, min_distances=None):
    """Update each candidate's distance to its nearest selected action.

    This is mathematically equivalent to recomputing
    ``torch.cdist(features[all_selected], features).min(dim=0)``.  Only the
    newly selected action rows are evaluated, so the temporary distance
    matrix has ``len(new_indices)`` rows instead of one row per action
    selected so far.
    """
    if len(new_indices) == 0:
        return min_distances

    index = torch.as_tensor(
        new_indices,
        dtype=torch.long,
        device=features.device,
    )
    new_distance_matrix = torch.cdist(
        features.index_select(0, index),
        features,
        p=2,
    )
    new_min_distances = new_distance_matrix.min(dim=0).values

    if min_distances is None:
        return new_min_distances
    if min_distances.shape != new_min_distances.shape:
        raise ValueError(
            "min_distances shape mismatch: "
            f"{tuple(min_distances.shape)} != {tuple(new_min_distances.shape)}"
        )
    return torch.minimum(min_distances, new_min_distances)


def query(
    round,
    budget,
    cost_weak,
    X_train,
    y_train,
    annotation_type,
    val_loader,
    model,
    num_classes,
    num_super_classes,
    optimizer,
    lr,
    image_size, 
    batch_size, 
    num_workers,
    num_epochs,
    uncertainty,
    device,
    round0_full_path,
    transition_matrix_weak_path,
    transition_matrix_full_path,
    use_transition_matrix=True,
    transition_matrix_smoothing_alpha=0.0,
    seed=42,
    ai_full_to_weak_mode='none',
    transition_matrix_full_to_weak_path=None,
    transition_matrix_source='round0',
):
    num_data = len(X_train)

    # ------------------------------
    if round==0:

        try:
            seed_indices_full = np.load(round0_full_path)
            annotation_type[seed_indices_full] = ANNOTATION_HUMAN_FULL
            print(f'Loaded {len(seed_indices_full)} Human-Full Label samples from {round0_full_path}.')
        except FileNotFoundError as e:
            print(f"Error: {e}")
            sys.exit(1)
            
        if use_transition_matrix:
            calibration_indices = transition_calibration_indices(
                y_train=y_train,
                round0_indices=seed_indices_full,
                source=transition_matrix_source,
            )
            print(
                "Transition-matrix calibration source: "
                f"{transition_matrix_source} ({len(calibration_indices)} samples)."
            )
            create_round0_transition_matrices(
                y_train,
                calibration_indices,
                num_classes,
                num_super_classes,
                transition_matrix_weak_path,
                transition_matrix_full_path,
                smoothing_alpha=transition_matrix_smoothing_alpha,
                transition_matrix_full_to_weak_path=(
                    transition_matrix_full_to_weak_path
                    if ai_full_to_weak_mode == 'mapped_tweak'
                    else None
                ),
            )
        else:
            print("Transition matrix disabled. Skipping round-0 transition matrix creation.")

    # ------------------------------
    else:
        
        transition_matrix_weak = None
        transition_matrix_full = None
        transition_matrix_ai_full_weak = None
        if use_transition_matrix and os.path.exists(transition_matrix_weak_path):
            transition_matrix_weak = np.load(transition_matrix_weak_path)
        if use_transition_matrix and os.path.exists(transition_matrix_full_path):
            transition_matrix_full = np.load(transition_matrix_full_path)
        if ai_full_to_weak_mode == 'shared_tweak':
            transition_matrix_ai_full_weak = transition_matrix_weak
        elif ai_full_to_weak_mode == 'mapped_tweak':
            if (
                transition_matrix_full_to_weak_path is None
                or not os.path.exists(transition_matrix_full_to_weak_path)
            ):
                raise FileNotFoundError(
                    "Mapped AI-Full-to-weak mode requires the Round-0 "
                    f"T_full_to_weak file: {transition_matrix_full_to_weak_path}"
                )
            transition_matrix_ai_full_weak = np.load(
                transition_matrix_full_to_weak_path
            )
        
        # ---- Step1. cal value-to-cosrt ratio (VCR) ----
        norm_features, probs_weak, probs_full = get_norm_feat_and_prob(model, 
                                                                X_train, 
                                                                y_train, 
                                                                image_size, 
                                                                batch_size, 
                                                                num_workers, 
                                                                device)

        uncetainties_full = get_uncerties(probs_full, uncertainty=uncertainty)
        uncetainties_weak = get_uncerties(probs_weak, uncertainty=uncertainty)
        uncetainties_full = to_percentile(uncetainties_full)
        uncetainties_weak = to_percentile(uncetainties_weak)
        
        # ----------split
        annotation_for_calc = annotation_type.copy()
        current_weak_indices = np.where(annotation_type == ANNOTATION_AI_WEAK)[0]
        current_ai_full_indices = np.where(annotation_type == ANNOTATION_AI_FULL)[0]
        current_human_full_indices = np.where(annotation_type == ANNOTATION_HUMAN_FULL)[0]
        has_ai_full_labels = 'full_pred' in y_train and np.any(y_train['full_pred'] != -1)
        
        missing_types = []
        if len(current_weak_indices) < 1:
            missing_types.append(ANNOTATION_AI_WEAK)
        if has_ai_full_labels and len(current_ai_full_indices) < 1:
            missing_types.append(ANNOTATION_AI_FULL)

        if len(missing_types) > 0 and len(current_human_full_indices) > 0:
            full_indices = current_human_full_indices.copy()
            np.random.shuffle(full_indices)
            virtual_splits = np.array_split(full_indices, len(missing_types) + 1)
            for missing_type, virtual_indices in zip(missing_types, virtual_splits):
                annotation_for_calc[virtual_indices] = missing_type
                label = 'AI-Weak' if missing_type == ANNOTATION_AI_WEAK else 'AI-Full'
                print(f"Simulated: {len(virtual_indices)} {label} samples for VCR")
            
            
        # ---------------------------------------------------
        expected_improvement = get_expected_improvement(X_train=X_train,
                                                        y_train=y_train,
                                                        annotation_type=annotation_for_calc,
                                                        val_loader=val_loader,
                                                        model=model,
                                                        num_classes=num_classes,
                                                        num_super_classes=num_super_classes,
                                                        optimizer=optimizer,
                                                        lr=lr,
                                                        image_size=image_size,
                                                        batch_size=batch_size,
                                                        num_workers=num_workers,
                                                        num_epochs=num_epochs,
                                                        device=device,
                                                        transition_matrix_weak=transition_matrix_weak,
                                                        transition_matrix_full=transition_matrix_full,
                                                        include_ai_full_in_weak=(
                                                            ai_full_to_weak_mode != 'none'
                                                        ),
                                                        transition_matrix_ai_full_weak=(
                                                            transition_matrix_ai_full_weak
                                                        ),
                                                        seed=seed)

        norm_features_tensor = torch.tensor(norm_features, dtype=torch.float32)
        v_human_full = torch.tensor(uncetainties_full * expected_improvement['human_full'] / 1).unsqueeze(-1)
        features_human_full = v_human_full * norm_features_tensor

        v_ai_full = torch.tensor(uncetainties_full * expected_improvement['ai_full'] / cost_weak).unsqueeze(-1)
        features_ai_full = v_ai_full * norm_features_tensor

        v_ai_weak = torch.tensor(uncetainties_weak * expected_improvement['ai_weak'] / cost_weak).unsqueeze(-1)
        features_ai_weak = v_ai_weak * norm_features_tensor

        values = torch.cat([v_ai_weak, v_ai_full, v_human_full]).squeeze()
        features = torch.cat([features_ai_weak, features_ai_full, features_human_full]).to(device).detach()

        # ---- Step2. batch selection ----
        batch_idx = []
        processed_batch_idx = 0
        min_distances = None
        while budget > 0:

            if len(batch_idx)==0: # initial sample
                masked_values = values.clone()
                mask_invalid_actions(masked_values, annotation_type, y_train, budget, cost_weak, num_data, fill_value=-1)
                if masked_values.max().item() < 0:
                    print("No valid annotation actions remain under the current budget.")
                    break
                annotated_data_index = int(masked_values.argmax().item())
                action_id = annotated_data_index // num_data
                sample_idx = annotated_data_index % num_data
                batch_idx.extend(action_indices_for_sample(sample_idx, action_id, num_data))

            else:
                new_batch_idx = batch_idx[processed_batch_idx:]
                if len(new_batch_idx) == 0:
                    raise RuntimeError(
                        "Incremental distance update received no new actions."
                    )
                min_distances = update_min_distances_incremental(
                    features,
                    new_batch_idx,
                    min_distances,
                )
                processed_batch_idx = len(batch_idx)
                d = min_distances.cpu().clone()
                d[batch_idx] = 0

                mask_invalid_actions(d, annotation_type, y_train, budget, cost_weak, num_data, fill_value=0)
                
                if (d**2).sum().item() == 0:
                    print("No diverse valid annotation actions remain under the current budget.")
                    break
                p = ((d**2) / (d**2).sum()).numpy()
                annotated_data_index = int(np.random.choice(np.arange(num_data*3), size=1, p=p).item())
                action_id = annotated_data_index // num_data
                sample_idx = annotated_data_index % num_data
                batch_idx.extend(action_indices_for_sample(sample_idx, action_id, num_data))

            # ---- AI-Weak annotation ----
            if action_id == 0:
                annotation_type[sample_idx] = ANNOTATION_AI_WEAK
                budget = budget - cost_weak
            # ---- AI-Full annotation ----
            elif action_id == 1:
                annotation_type[sample_idx] = ANNOTATION_AI_FULL
                budget = budget - cost_weak
            # ---- Human-Full annotation ----
            else:
                annotation_type[sample_idx] = ANNOTATION_HUMAN_FULL
                budget = budget - 1

        del features, min_distances
        torch.cuda.empty_cache()
        # print('')

    return annotation_type

# ------------------------------------
def get_norm_feat_and_prob(
    model, 
    X_train, 
    y_train, 
    image_size, 
    batch_size, 
    num_workers, 
    device
):
    unlabeled_loader = set_unlabeled_loader(X=X_train, 
                                            y=y_train, 
                                            load_index=np.arange(len(X_train)),
                                            image_size=image_size,
                                            batch_size=batch_size,
                                            num_workers=num_workers,
                                            )
    model.eval()
    features, probs_weak, probs_full = [], [], []
    with torch.no_grad():
        for batch in unlabeled_loader:
            X = batch['X'].to(device, dtype=torch.float32)

            feat = model.encoder(X)
            norm_feat = F.normalize(feat, dim=1)
            features.extend(norm_feat.cpu().detach().numpy())

            logits_weak, logits_full = model.head_weak(feat), model.head_full(feat)
            probs_weak.extend(F.softmax(logits_weak, dim=-1).cpu().detach().numpy())
            probs_full.extend(F.softmax(logits_full, dim=-1).cpu().detach().numpy())
    

    return np.array(features), np.array(probs_weak), np.array(probs_full)

# ------------------------------------
def get_expected_improvement(
    X_train,
    y_train,
    annotation_type,
    val_loader,
    model,
    num_classes,
    num_super_classes,
    optimizer,
    lr,
    image_size, 
    batch_size, 
    num_workers,
    num_epochs,
    device,
    transition_matrix_weak=None,
    transition_matrix_full=None,
    include_ai_full_in_weak=False,
    transition_matrix_ai_full_weak=None,
    seed=42
):
    num_data = len(X_train)
    num_trial, num_round = 3, 5
    specs = {
        'ai_weak': ANNOTATION_AI_WEAK,
        'ai_full': ANNOTATION_AI_FULL,
        'human_full': ANNOTATION_HUMAN_FULL,
    }
    expected_improvement = {}

    for name, annotation_value in specs.items():
        indices = np.arange(num_data)[annotation_type == annotation_value]
        if len(indices) < 1:
            expected_improvement[name] = 0.0
            continue

        acc = np.zeros([num_trial, num_round])
        for trial in range(num_trial):
            shuffled_indices = indices.copy()
            np.random.shuffle(shuffled_indices)
            for round_idx in range(num_round):
                annotation_type_copy = annotation_type.copy()
                drop_start = (round_idx + 1) * len(shuffled_indices) // num_round
                annotation_type_copy[shuffled_indices[drop_start:]] = 0

                model_copy = copy.deepcopy(model)
                model_copy = model_copy.init().to(device)
                _, val_acc, _ = train(X_train=X_train,
                                y_train=y_train,
                                annotation_type=annotation_type_copy,
                                val_loader=val_loader,
                                model=model_copy,
                                num_classes=num_classes,
                                num_super_classes=num_super_classes,
                                optimizer=optimizer,
                                lr=lr,
                                image_size=image_size,
                                batch_size=batch_size,
                                num_workers=num_workers,
                                num_epochs=num_epochs,
                                device=device,
                                transition_matrix_weak=transition_matrix_weak,
                                transition_matrix_full=transition_matrix_full,
                                include_ai_full_in_weak=include_ai_full_in_weak,
                                transition_matrix_ai_full_weak=(
                                    transition_matrix_ai_full_weak
                                ),
                                seed=seed)
                acc[trial][round_idx] = val_acc

        improvement_list = cal_improvement(acc.mean(axis=0))
        expected_improvement[name] = WMA(improvement_list) / (len(indices) / num_round)

    positive_values = [value for value in expected_improvement.values() if value > 0]
    if len(positive_values) == 0:
        for name in expected_improvement:
            expected_improvement[name] = 1.0
    else:
        max_positive = max(positive_values)
        for name, value in expected_improvement.items():
            expected_improvement[name] = max(value, 0.0) / max_positive

    return expected_improvement
        
# ------------------------------------
def to_percentile(x):
    rank = np.argsort(np.argsort(x))
    percentile = rank / len(x)
    return percentile

def cal_improvement(x):
    return np.array([x[i+1]-x[i] for i in range(len(x)-1)])

def WMA(seq):
    weight = np.arange(len(seq)) + 1
    wma = np.sum(weight * seq) / weight.sum()
    return wma

# ------------------------------------
def get_uncerties(probs, uncertainty='margin'):
    if uncertainty == 'ent':
        return entropy(probs)
    elif uncertainty == 'max_conf':
        return max_conf(probs)
    elif uncertainty == 'margin':
        return margin(probs)
    else:
        raise NameError("uncertainty {} is not supported".format(uncertainty))
        
def entropy(probs):
    probs = torch.tensor(probs)
    log_probs = torch.log(probs)
    U = -(probs*log_probs).sum(1)
    return np.array(U)

def max_conf(probs):
    probs = torch.tensor(probs)
    U = probs.max(1)[0]
    return -np.array(U) # inverse

def margin(probs):
    probs = torch.tensor(probs)
    probs_sorted, _ = probs.clone().detach().sort(descending=True)
    U = probs_sorted[:, 0] - probs_sorted[:,1]
    return -np.array(U) # inverse
