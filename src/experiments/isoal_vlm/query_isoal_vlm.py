"""ISOAL acquisition restricted to VLM-Weak and VLM-Full actions.

Human-Full is used only for the fixed Round-0 initialization.  This module is
kept separate from ``src/ISO.py`` so queued/running experiments that use the
three-action acquisition code are not affected.
"""

from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch


SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ISO import (  # noqa: E402
    WMA,
    cal_improvement,
    create_round0_transition_matrices,
    get_norm_feat_and_prob,
    get_uncerties,
    to_percentile,
    transition_calibration_indices,
)
from loader import (  # noqa: E402
    ANNOTATION_AI_FULL,
    ANNOTATION_AI_WEAK,
    ANNOTATION_HUMAN_FULL,
)
from train_nn import train  # noqa: E402


def mask_invalid_vlm_actions(
    scores,
    annotation_type,
    y_train,
    remaining_budget,
    cost_vlm,
    num_data,
    fill_value,
):
    """Mask invalid actions in the two-block [VLM-Weak, VLM-Full] space."""

    data_indices = np.arange(num_data)
    weak_actions = data_indices
    full_actions = data_indices + num_data

    if remaining_budget + 1e-12 < cost_vlm:
        scores[weak_actions] = fill_value
        scores[full_actions] = fill_value

    weak_pred = y_train.get("weak_pred")
    if weak_pred is None:
        scores[weak_actions] = fill_value
    else:
        scores[weak_actions[weak_pred == -1]] = fill_value

    full_pred = y_train.get("full_pred")
    if full_pred is None:
        scores[full_actions] = fill_value
    else:
        scores[full_actions[full_pred == -1]] = fill_value

    # A VLM-Weak sample may later be upgraded to VLM-Full, matching the
    # original ISOAL annotation-state semantics.  VLM-Full is terminal.
    weak_indices = np.where(annotation_type == ANNOTATION_AI_WEAK)[0]
    scores[weak_indices] = fill_value

    full_indices = np.where(annotation_type == ANNOTATION_AI_FULL)[0]
    scores[full_indices] = fill_value
    scores[full_indices + num_data] = fill_value

    # Round-0 Human-Full examples are fixed and can never be queried again.
    human_indices = np.where(annotation_type == ANNOTATION_HUMAN_FULL)[0]
    scores[human_indices] = fill_value
    scores[human_indices + num_data] = fill_value


def action_indices_for_sample(sample_idx, action_id, num_data):
    if action_id == 0:
        return [sample_idx]
    if action_id == 1:
        # Selecting VLM-Full also blocks the VLM-Weak representation of the
        # same image from the diversity sampler in this acquisition batch.
        return [sample_idx + num_data, sample_idx]
    raise ValueError(f"ISOAL_VLM supports only action IDs 0 and 1, got {action_id}")


def get_expected_improvement_vlm(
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
    seed=42,
):
    """Estimate improvement only for the two actions allowed by ISOAL_VLM."""

    num_data = len(X_train)
    num_trial, num_subsets = 3, 5
    specs = {
        "vlm_weak": ANNOTATION_AI_WEAK,
        "vlm_full": ANNOTATION_AI_FULL,
    }
    expected_improvement = {}

    for name, annotation_value in specs.items():
        indices = np.arange(num_data)[annotation_type == annotation_value]
        if len(indices) < 1:
            expected_improvement[name] = 0.0
            continue

        acc = np.zeros((num_trial, num_subsets), dtype=float)
        for trial in range(num_trial):
            shuffled_indices = indices.copy()
            np.random.shuffle(shuffled_indices)
            for subset_idx in range(num_subsets):
                annotation_copy = annotation_type.copy()
                drop_start = (
                    (subset_idx + 1) * len(shuffled_indices) // num_subsets
                )
                annotation_copy[shuffled_indices[drop_start:]] = 0

                model_copy = copy.deepcopy(model).init().to(device)
                _, val_acc, _ = train(
                    X_train=X_train,
                    y_train=y_train,
                    annotation_type=annotation_copy,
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
                    seed=seed,
                )
                acc[trial, subset_idx] = val_acc

        improvement = cal_improvement(acc.mean(axis=0))
        expected_improvement[name] = WMA(improvement) / (
            len(indices) / num_subsets
        )

    positive = [value for value in expected_improvement.values() if value > 0]
    if not positive:
        expected_improvement = {name: 1.0 for name in expected_improvement}
    else:
        scale = max(positive)
        expected_improvement = {
            name: max(value, 0.0) / scale
            for name, value in expected_improvement.items()
        }

    print(
        "ISOAL_VLM expected improvement: "
        f"VLM-Weak={expected_improvement['vlm_weak']:.6f}, "
        f"VLM-Full={expected_improvement['vlm_full']:.6f}"
    )
    return expected_improvement


def query_isoal_vlm(
    round_idx,
    budget,
    cost_vlm,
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
    use_transition_matrix,
    transition_matrix_smoothing_alpha,
    seed,
    transition_matrix_source="round0",
):
    """Run one Round-0 initialization or one VLM-only acquisition round."""

    num_data = len(X_train)
    if cost_vlm <= 0:
        raise ValueError(f"cost_vlm must be positive, got {cost_vlm}")

    if round_idx == 0:
        indices = np.load(round0_full_path, allow_pickle=False)
        annotation_type[indices] = ANNOTATION_HUMAN_FULL
        print(
            f"Loaded {len(indices)} fixed Round-0 Human-Full samples from "
            f"{round0_full_path}."
        )
        if use_transition_matrix:
            calibration_indices = transition_calibration_indices(
                y_train=y_train,
                round0_indices=indices,
                source=transition_matrix_source,
            )
            print(
                "Transition-matrix calibration source: "
                f"{transition_matrix_source} ({len(calibration_indices)} samples)."
            )
            create_round0_transition_matrices(
                y_train=y_train,
                selected_indices=calibration_indices,
                num_classes=num_classes,
                num_super_classes=num_super_classes,
                transition_matrix_weak_path=transition_matrix_weak_path,
                transition_matrix_full_path=transition_matrix_full_path,
                smoothing_alpha=transition_matrix_smoothing_alpha,
            )
        else:
            print("No-T variant: skipping both Round-0 transition matrices.")
        return annotation_type

    transition_matrix_weak = None
    transition_matrix_full = None
    if use_transition_matrix:
        transition_matrix_weak = np.load(
            transition_matrix_weak_path, allow_pickle=False
        )
        transition_matrix_full = np.load(
            transition_matrix_full_path, allow_pickle=False
        )

    norm_features, probs_weak, probs_full = get_norm_feat_and_prob(
        model=model,
        X_train=X_train,
        y_train=y_train,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
    )
    uncertainty_weak = to_percentile(
        get_uncerties(probs_weak, uncertainty=uncertainty)
    )
    uncertainty_full = to_percentile(
        get_uncerties(probs_full, uncertainty=uncertainty)
    )

    # At the first acquisition round there are no VLM annotations yet.  Split
    # the fixed Human-Full initialization virtually so VCR can estimate both
    # VLM action types using their actual VLM labels.  This does not acquire or
    # expose any additional Human-Full label.
    annotation_for_calc = annotation_type.copy()
    current_weak = np.where(annotation_type == ANNOTATION_AI_WEAK)[0]
    current_full = np.where(annotation_type == ANNOTATION_AI_FULL)[0]
    current_human = np.where(annotation_type == ANNOTATION_HUMAN_FULL)[0]
    missing_types = []
    if len(current_weak) < 1:
        missing_types.append(ANNOTATION_AI_WEAK)
    if len(current_full) < 1:
        missing_types.append(ANNOTATION_AI_FULL)

    if missing_types and len(current_human) > 0:
        shuffled_human = current_human.copy()
        np.random.shuffle(shuffled_human)
        virtual_splits = np.array_split(shuffled_human, len(missing_types) + 1)
        for missing_type, virtual_indices in zip(missing_types, virtual_splits):
            annotation_for_calc[virtual_indices] = missing_type
            name = (
                "VLM-Weak"
                if missing_type == ANNOTATION_AI_WEAK
                else "VLM-Full"
            )
            print(f"Simulated {len(virtual_indices)} {name} samples for VCR.")

    expected = get_expected_improvement_vlm(
        X_train=X_train,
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
        seed=seed,
    )

    norm_features_tensor = torch.tensor(norm_features, dtype=torch.float32)
    value_weak = torch.tensor(
        uncertainty_weak * expected["vlm_weak"] / cost_vlm
    ).unsqueeze(-1)
    value_full = torch.tensor(
        uncertainty_full * expected["vlm_full"] / cost_vlm
    ).unsqueeze(-1)
    feature_weak = value_weak * norm_features_tensor
    feature_full = value_full * norm_features_tensor

    values = torch.cat([value_weak, value_full]).squeeze()
    features = torch.cat([feature_weak, feature_full]).to(device).detach()

    max_actions = int(math.floor((float(budget) + 1e-12) / cost_vlm))
    batch_indices = []
    pending_centers = []
    min_distance = None
    selected_weak = 0
    selected_full = 0

    for _ in range(max_actions):
        selected_total = selected_weak + selected_full
        remaining_budget = float(budget) - selected_total * cost_vlm

        if not batch_indices:
            masked_values = values.clone()
            mask_invalid_vlm_actions(
                masked_values,
                annotation_type,
                y_train,
                remaining_budget,
                cost_vlm,
                num_data,
                fill_value=-1,
            )
            if masked_values.max().item() < 0:
                print("No valid VLM annotation actions remain under the budget.")
                break
            annotated_action = int(masked_values.argmax().item())
        else:
            # Incrementally update the minimum distance to the selected set.
            # This is exactly equivalent to recomputing cdist against every
            # previously selected center, but avoids quadratic repeated work
            # on large pools such as iNat21 Mammal.
            new_distance = torch.cdist(
                features[pending_centers], features, p=2
            ).min(dim=0)[0].cpu()
            if min_distance is None:
                min_distance = new_distance
            else:
                min_distance = torch.minimum(min_distance, new_distance)
            masked_distance = min_distance.clone()
            masked_distance[batch_indices] = 0
            mask_invalid_vlm_actions(
                masked_distance,
                annotation_type,
                y_train,
                remaining_budget,
                cost_vlm,
                num_data,
                fill_value=0,
            )
            squared = masked_distance**2
            if squared.sum().item() == 0:
                print(
                    "No diverse valid VLM annotation actions remain under "
                    "the current budget."
                )
                break
            probability = (squared / squared.sum()).numpy()
            annotated_action = int(
                np.random.choice(np.arange(num_data * 2), size=1, p=probability).item()
            )

        action_id = annotated_action // num_data
        sample_idx = annotated_action % num_data
        pending_centers = action_indices_for_sample(
            sample_idx, action_id, num_data
        )
        batch_indices.extend(pending_centers)

        if action_id == 0:
            annotation_type[sample_idx] = ANNOTATION_AI_WEAK
            selected_weak += 1
        elif action_id == 1:
            annotation_type[sample_idx] = ANNOTATION_AI_FULL
            selected_full += 1
        else:  # Defensive: values contains exactly two action blocks.
            raise AssertionError(f"Unexpected ISOAL_VLM action ID: {action_id}")

    selected_total = selected_weak + selected_full
    spent = selected_total * cost_vlm
    print(
        "ISOAL_VLM acquisition summary: "
        f"VLM-Weak actions={selected_weak}, "
        f"VLM-Full actions={selected_full}, total={selected_total}, "
        f"spent={spent:.8f}/{float(budget):.8f}."
    )

    del features
    torch.cuda.empty_cache()
    return annotation_type
