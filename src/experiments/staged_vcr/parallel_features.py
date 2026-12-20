"""Run original inference batches on the GPUs already allocated to VCR."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import time

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def encode_batch(model, images, device):
    images = images.to(device, dtype=torch.float32)
    features = model.encoder(images)
    normalized = F.normalize(features, dim=1)
    weak = F.softmax(model.head_weak(features), dim=1)
    full = F.softmax(model.head_full(features), dim=1)
    return tuple(value.cpu().numpy() for value in (normalized, weak, full))


def collect_features(loader, sample_count, workers):
    """Keep one batch per device in flight and assemble outputs in pool order."""
    # Iterate the original loader once so batch boundaries and its RNG draw
    # remain the same as the serial extractor.
    batches = iter(loader)
    pending = {}
    counts = [0] * len(workers)
    next_index = 0
    result = None

    with ThreadPoolExecutor(max_workers=len(workers)) as executor:
        def submit(slot):
            nonlocal next_index
            batch = next(batches, None)
            if batch is None:
                return
            start = next_index
            stop = start + len(batch["X"])
            if stop > sample_count or not np.array_equal(batch["idx"], np.arange(start, stop)):
                raise ValueError("Feature extraction loader changed train-pool order")
            pending[executor.submit(workers[slot], batch["X"])] = (slot, start, stop)
            next_index = stop

        for slot in range(len(workers)):
            submit(slot)
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                slot, start, stop = pending.pop(future)
                values = future.result()
                if any(value.shape[0] != stop - start for value in values):
                    raise ValueError("Feature worker returned the wrong number of rows")
                if result is None:
                    result = tuple(np.empty((sample_count, *value.shape[1:]), dtype=value.dtype)
                                   for value in values)
                for target, value in zip(result, values):
                    target[start:stop] = value
                counts[slot] += stop - start
                submit(slot)

    if next_index != sample_count or result is None:
        raise ValueError(f"Extracted features for {next_index} of {sample_count} samples")
    return result, counts


def get_norm_feat_and_prob(model, X_train, y_train, image_size, batch_size, num_workers, device):
    """Drop-in extractor for a staged CUDA VCR job."""
    from loader import set_unlabeled_loader

    started = time.monotonic()
    primary = torch.device(device)
    if primary.type != "cuda":
        raise ValueError("Staged multi-GPU feature extraction requires CUDA")
    primary_index = torch.cuda.current_device() if primary.index is None else primary.index
    devices = [primary_index, *(index for index in range(torch.cuda.device_count()) if index != primary_index)]
    loader = set_unlabeled_loader(X_train, y_train, np.arange(len(X_train)),
                                  image_size, batch_size, num_workers)
    model.eval()
    with torch.no_grad():
        replicas = torch.nn.parallel.replicate(model, devices, detach=True)

    def on_device(replica, index):
        def forward(images):
            with torch.cuda.device(index):
                return encode_batch(replica, images, torch.device("cuda", index))
        return forward

    try:
        features, counts = collect_features(loader, len(X_train),
                                           [on_device(replica, index) for replica, index in zip(replicas, devices)])
    finally:
        # The frozen auxiliary-fit workers use these GPUs after inference.
        del replicas
        torch.cuda.empty_cache()
    print("VCR_FEATURE_EXTRACTION", f"seconds={time.monotonic() - started:.2f}",
          f"samples_per_gpu={dict(zip(devices, counts))}", flush=True)
    return features
