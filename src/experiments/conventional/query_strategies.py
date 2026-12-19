"""Acquisition functions adapted from the original BADGE repository.

Only the acquisition rule changes between strategies.  Model training, data
preprocessing, Round 0, and evaluation are owned by the common runner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from loader import set_unlabeled_loader


CANONICAL_STRATEGIES = (
    "random",
    "least_confidence",
    "margin",
    "entropy",
    "coreset",
    "badge",
    "albl",
)

STRATEGY_ALIASES = {
    "maxconf": "least_confidence",
    "max_conf": "least_confidence",
    "leastconfidence": "least_confidence",
    "lc": "least_confidence",
}


def canonical_strategy_name(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    normalized = STRATEGY_ALIASES.get(normalized, normalized)
    if normalized not in CANONICAL_STRATEGIES:
        raise ValueError(
            f"Unsupported strategy {name!r}; expected one of "
            f"{', '.join(CANONICAL_STRATEGIES)}."
        )
    return normalized


def _stable_smallest(values: np.ndarray, indices: np.ndarray, count: int) -> np.ndarray:
    order = np.lexsort((indices, values))
    return indices[order[:count]]


def least_confidence_indices(
    probabilities: np.ndarray, indices: np.ndarray, count: int
) -> np.ndarray:
    return _stable_smallest(probabilities.max(axis=1), indices, count)


def margin_indices(
    probabilities: np.ndarray, indices: np.ndarray, count: int
) -> np.ndarray:
    two_largest = np.partition(probabilities, -2, axis=1)[:, -2:]
    margins = two_largest.max(axis=1) - two_largest.min(axis=1)
    return _stable_smallest(margins, indices, count)


def entropy_indices(
    probabilities: np.ndarray, indices: np.ndarray, count: int
) -> np.ndarray:
    safe_probabilities = np.clip(probabilities, 1e-12, 1.0)
    entropy = -(safe_probabilities * np.log(safe_probabilities)).sum(axis=1)
    return _stable_smallest(-entropy, indices, count)


@torch.no_grad()
def infer_indices(
    model,
    X_train,
    y_train,
    indices: np.ndarray,
    image_size: int,
    batch_size: int,
    num_workers: int,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return original indices, encoder embeddings, and class probabilities."""
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0:
        num_classes = model.num_classes
        return (
            indices,
            np.empty((0, model.embedding_dim), dtype=np.float32),
            np.empty((0, num_classes), dtype=np.float32),
        )

    loader = set_unlabeled_loader(
        X=X_train,
        y=y_train,
        load_index=indices,
        image_size=image_size,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    model.eval()
    output_indices = []
    output_embeddings = []
    output_probabilities = []

    for batch in loader:
        images = batch["X"].to(device, dtype=torch.float32)
        embeddings, logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        output_indices.append(batch["idx"].cpu().numpy())
        output_embeddings.append(embeddings.cpu().numpy().astype(np.float32))
        output_probabilities.append(probabilities.cpu().numpy().astype(np.float32))

    return (
        np.concatenate(output_indices),
        np.concatenate(output_embeddings),
        np.concatenate(output_probabilities),
    )


def _pairwise_squared_distance(x: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    distances = (
        (x * x).sum(dim=1, keepdim=True)
        + (centers * centers).sum(dim=1).unsqueeze(0)
        - 2.0 * x.matmul(centers.transpose(0, 1))
    )
    return distances.clamp_min_(0.0)


def coreset_positions(
    unlabeled_embeddings: np.ndarray,
    labeled_embeddings: np.ndarray,
    count: int,
    device: str,
    candidate_chunk_size: int = 4096,
    center_chunk_size: int = 256,
) -> np.ndarray:
    """Original CoreSet furthest-first rule with chunked exact distances."""
    unlabeled = torch.from_numpy(unlabeled_embeddings).to(device=device)
    labeled = torch.from_numpy(labeled_embeddings).to(device=device)
    num_unlabeled = len(unlabeled)
    count = min(count, num_unlabeled)
    min_distances = torch.full(
        (num_unlabeled,), float("inf"), dtype=torch.float32, device=device
    )

    if len(labeled) > 0:
        for start in range(0, num_unlabeled, candidate_chunk_size):
            stop = min(start + candidate_chunk_size, num_unlabeled)
            candidate_batch = unlabeled[start:stop]
            local_min = torch.full(
                (stop - start,), float("inf"), dtype=torch.float32, device=device
            )
            for center_start in range(0, len(labeled), center_chunk_size):
                center_stop = min(center_start + center_chunk_size, len(labeled))
                distances = _pairwise_squared_distance(
                    candidate_batch, labeled[center_start:center_stop]
                )
                local_min = torch.minimum(local_min, distances.min(dim=1).values)
            min_distances[start:stop] = local_min

    selected = []
    for selection_id in range(count):
        position = int(torch.argmax(min_distances).item())
        selected.append(position)
        distances = _pairwise_squared_distance(
            unlabeled, unlabeled[position : position + 1]
        ).squeeze(1)
        min_distances = torch.minimum(min_distances, distances)
        min_distances[position] = -1.0
        if selection_id == 0 or (selection_id + 1) % 10 == 0:
            print(f"CoreSet selected {selection_id + 1}/{count}")

    return np.asarray(selected, dtype=np.int64)


def badge_positions(
    embeddings: np.ndarray,
    probabilities: np.ndarray,
    count: int,
    seed: int,
    device: str,
) -> np.ndarray:
    """BADGE k-means++ seeding using factorized gradient embeddings.

    A full N x (embedding_dim * num_classes) matrix is never materialized.
    Distances are exactly those of the original BADGE gradient embedding.
    """
    features = torch.from_numpy(embeddings).to(device=device)
    probs = torch.from_numpy(probabilities).to(device=device)
    num_samples = len(features)
    count = min(count, num_samples)
    if count == 0:
        return np.empty(0, dtype=np.int64)

    pseudo_labels = probs.argmax(dim=1)
    residuals = -probs
    residuals[torch.arange(num_samples, device=device), pseudo_labels] += 1.0
    feature_norm_sq = (features * features).sum(dim=1)
    residual_norm_sq = (residuals * residuals).sum(dim=1)
    gradient_norm_sq = feature_norm_sq * residual_norm_sq

    first = int(torch.argmax(gradient_norm_sq).item())
    selected = [first]
    selected_mask = torch.zeros(num_samples, dtype=torch.bool, device=device)
    selected_mask[first] = True
    min_distance_sq = torch.full_like(gradient_norm_sq, float("inf"))
    rng = np.random.default_rng(seed)

    while len(selected) < count:
        center = selected[-1]
        inner_residual = residuals.matmul(residuals[center])
        inner_feature = features.matmul(features[center])
        distance_sq = (
            gradient_norm_sq
            + gradient_norm_sq[center]
            - 2.0 * inner_residual * inner_feature
        ).clamp_min_(0.0)
        min_distance_sq = torch.minimum(min_distance_sq, distance_sq)
        min_distance_sq[selected_mask] = 0.0

        weights = min_distance_sq.double().cpu().numpy()
        weight_sum = float(weights.sum())
        if not math.isfinite(weight_sum) or weight_sum <= 0:
            available = np.flatnonzero(~selected_mask.cpu().numpy())
            next_position = int(rng.choice(available))
        else:
            next_position = int(rng.choice(num_samples, p=weights / weight_sum))
        if selected_mask[next_position]:
            continue
        selected.append(next_position)
        selected_mask[next_position] = True
        if len(selected) == 1 or len(selected) % 10 == 0:
            print(f"BADGE selected {len(selected)}/{count}")

    return np.asarray(selected, dtype=np.int64)


@dataclass
class ALBLState:
    weights: np.ndarray
    annotation_weights: np.ndarray
    start: bool = True
    selected_strategy: Optional[int] = None
    last_probability: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "weights": self.weights,
            "annotation_weights": self.annotation_weights,
            "start": self.start,
            "selected_strategy": self.selected_strategy,
            "last_probability": self.last_probability,
        }

    @classmethod
    def from_dict(cls, state: Dict[str, object]) -> "ALBLState":
        return cls(
            weights=np.asarray(state["weights"], dtype=np.float64),
            annotation_weights=np.asarray(
                state["annotation_weights"], dtype=np.float64
            ),
            start=bool(state["start"]),
            selected_strategy=state.get("selected_strategy"),
            last_probability=state.get("last_probability"),
        )


def initialize_albl_state(num_samples: int, labeled_mask: np.ndarray) -> ALBLState:
    annotation_weights = np.zeros(num_samples, dtype=np.float64)
    annotation_weights[labeled_mask] = 1.0
    return ALBLState(
        weights=np.ones(2, dtype=np.float64),
        annotation_weights=annotation_weights,
    )


def query_batch(
    strategy: str,
    model,
    X_train,
    y_train,
    labeled_mask: np.ndarray,
    count: int,
    image_size: int,
    batch_size: int,
    num_workers: int,
    device: str,
    query_seed: int,
    albl_state: Optional[ALBLState] = None,
) -> Tuple[np.ndarray, Optional[ALBLState]]:
    strategy = canonical_strategy_name(strategy)
    unlabeled_indices = np.flatnonzero(~labeled_mask)
    labeled_indices = np.flatnonzero(labeled_mask)
    count = min(int(count), len(unlabeled_indices))
    if count <= 0:
        return np.empty(0, dtype=np.int64), albl_state

    rng = np.random.default_rng(query_seed)
    if strategy == "random":
        selected = rng.choice(unlabeled_indices, size=count, replace=False)
        return np.asarray(selected, dtype=np.int64), albl_state

    effective_strategy = strategy
    if strategy == "albl":
        if albl_state is None:
            albl_state = initialize_albl_state(len(labeled_mask), labeled_mask)
        if not albl_state.start:
            labeled_order, _, labeled_probabilities = infer_indices(
                model,
                X_train,
                y_train,
                labeled_indices,
                image_size,
                batch_size,
                num_workers,
                device,
            )
            predictions = labeled_probabilities.argmax(axis=1)
            correct = (
                predictions == np.asarray(y_train["full"])[labeled_order]
            ).astype(np.float64)
            annotation_probability = albl_state.annotation_weights[labeled_order]
            if np.any(annotation_probability <= 0):
                raise RuntimeError("ALBL encountered a non-positive annotation weight.")
            reward = float(np.mean(correct / annotation_probability))
            n_strategy = len(albl_state.weights)
            p_min = 1.0 / (n_strategy * 10.0)
            selected_strategy = int(albl_state.selected_strategy)
            last_probability = float(albl_state.last_probability)
            delta = 0.1
            exponent = p_min / 2.0 * (
                reward
                + 1.0
                / last_probability
                * math.sqrt(math.log(n_strategy / delta) / n_strategy)
            )
            albl_state.weights[selected_strategy] *= math.exp(exponent)

        albl_state.start = False
        n_strategy = len(albl_state.weights)
        p_min = 1.0 / (n_strategy * 10.0)
        probabilities = (
            (1.0 - n_strategy * p_min)
            * albl_state.weights
            / albl_state.weights.sum()
            + p_min
        )
        selected_strategy = int(rng.choice(n_strategy, p=probabilities))
        strategy_names = ("least_confidence", "coreset")
        effective_strategy = strategy_names[selected_strategy]
        albl_state.selected_strategy = selected_strategy
        albl_state.last_probability = float(probabilities[selected_strategy])
        print(
            "ALBL probabilities: "
            f"least_confidence={probabilities[0]:.6f}, "
            f"coreset={probabilities[1]:.6f}; selected={effective_strategy}"
        )

    if effective_strategy in {"least_confidence", "margin", "entropy", "badge"}:
        inference_indices, embeddings, probabilities = infer_indices(
            model,
            X_train,
            y_train,
            unlabeled_indices,
            image_size,
            batch_size,
            num_workers,
            device,
        )
        if not np.array_equal(inference_indices, unlabeled_indices):
            raise RuntimeError("Inference changed the unlabeled index order.")

        if effective_strategy == "least_confidence":
            selected = least_confidence_indices(
                probabilities, unlabeled_indices, count
            )
        elif effective_strategy == "margin":
            selected = margin_indices(probabilities, unlabeled_indices, count)
        elif effective_strategy == "entropy":
            selected = entropy_indices(probabilities, unlabeled_indices, count)
        else:
            positions = badge_positions(
                embeddings=embeddings,
                probabilities=probabilities,
                count=count,
                seed=query_seed,
                device=device,
            )
            selected = unlabeled_indices[positions]

    elif effective_strategy == "coreset":
        all_indices = np.arange(len(labeled_mask), dtype=np.int64)
        inference_indices, embeddings, _ = infer_indices(
            model,
            X_train,
            y_train,
            all_indices,
            image_size,
            batch_size,
            num_workers,
            device,
        )
        if not np.array_equal(inference_indices, all_indices):
            raise RuntimeError("Inference changed the full pool index order.")
        positions = coreset_positions(
            unlabeled_embeddings=embeddings[unlabeled_indices],
            labeled_embeddings=embeddings[labeled_indices],
            count=count,
            device=device,
        )
        selected = unlabeled_indices[positions]
    else:
        raise AssertionError(f"Unhandled strategy: {effective_strategy}")

    selected = np.asarray(selected, dtype=np.int64)
    if len(selected) != count or len(np.unique(selected)) != count:
        raise RuntimeError(
            f"{strategy} returned an invalid batch: requested={count}, "
            f"returned={len(selected)}, unique={len(np.unique(selected))}."
        )
    if np.any(labeled_mask[selected]):
        raise RuntimeError(f"{strategy} selected an already labeled sample.")

    if strategy == "albl":
        albl_state.annotation_weights[selected] = albl_state.last_probability
    return selected, albl_state

