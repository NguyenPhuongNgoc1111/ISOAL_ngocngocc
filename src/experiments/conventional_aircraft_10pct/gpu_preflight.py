"""Check the actual allocated MIG with the unchanged full FP32 batch before training."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import conventional_protocol as p
import numpy as np
import torch
from experiments.conventional.model import build_full_classifier
from experiments.conventional.query_strategies import coreset_positions, badge_positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    plan = json.loads(parser.parse_args().plan.read_text())
    p.verify_plan(plan)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one allocated CUDA MIG device is required")
    properties = torch.cuda.get_device_properties(0)
    if properties.total_memory < 8 * 1024 ** 3:
        raise RuntimeError("Less than 8 GiB usable device memory; do not change batch size automatically")
    torch.manual_seed(17)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    model = build_full_classifier("vit_b_16", 100).cuda().float()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-5, weight_decay=0)
    images = torch.randn(32, 3, 224, 224, device="cuda")
    labels = torch.arange(32, device="cuda") % 100
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        _, logits = model(images)
        torch.nn.functional.cross_entropy(logits, labels).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        assert model(images)[1].shape == (32, 100)
    torch.cuda.synchronize()
    steps_seconds = time.monotonic() - start
    # Test acquisition with the actual largest Aircraft pool and feature dimension.
    del optimizer, images, labels, logits
    gc.collect()
    torch.cuda.empty_cache()
    rng = np.random.default_rng(17)
    embeddings = rng.normal(size=(6267, 768)).astype(np.float32)
    probs = rng.random((6267, 100), dtype=np.float32)
    probs /= probs.sum(axis=1, keepdims=True)
    core = coreset_positions(embeddings[700:], embeddings[:700], 100, "cuda:0")
    badge = badge_positions(embeddings[700:], probs[700:], 100, 17, "cuda:0")
    if len(set(core.tolist())) != 100 or len(set(badge.tolist())) != 100:
        raise ValueError("Acquisition smoke test returned duplicate indices")
    torch.cuda.synchronize()
    report = dict(status="PASS", gpu=properties.name,
        total_memory_gib=properties.total_memory / 1024 ** 3,
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024 ** 3,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024 ** 3,
        pretrained=True, precision="float32", batch_size=32, optimizer="adam",
        full_forward_backward_steps=3, training_probe_seconds=steps_seconds,
        coreset_and_badge_full_pool=True, torch_version=torch.__version__,
        plan_sha256=p.sha(plan["plan_path"]), elapsed_seconds=time.monotonic() - start)
    p.atomic_json(Path(plan["job_control"]) / "gpu_preflight.json", report)
    print("ALLOCATED_MIG_PREFLIGHT_PASS", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
