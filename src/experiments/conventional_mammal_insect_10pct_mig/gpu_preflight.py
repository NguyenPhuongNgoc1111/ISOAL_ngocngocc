"""Verify the allocated MIG with the unchanged FP32 model and acquisition."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1])]
import conventional_protocol as p
import numpy as np
import torch
from experiments.conventional.model import build_full_classifier
from experiments.conventional.query_strategies import badge_positions,coreset_positions


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True)
    plan=json.loads(parser.parse_args().plan.read_text());p.verify_plan(plan)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Exactly one allocated GPU is required')
    properties=torch.cuda.get_device_properties(0)
    if properties.total_memory<8*1024**3:raise RuntimeError('At least 8 GiB usable MIG memory is required; batch size stays 32')
    torch.manual_seed(17);torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    model=build_full_classifier('vit_b_16',plan['full_classes']).cuda().float()
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-5,weight_decay=0)
    images=torch.randn(32,3,224,224,device='cuda');labels=torch.arange(32,device='cuda')%plan['full_classes']
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True);_,logits=model(images)
        torch.nn.functional.cross_entropy(logits,labels).backward();optimizer.step()
    model.eval()
    with torch.no_grad():assert model(images)[1].shape==(32,plan['full_classes'])
    del optimizer,images,labels,logits;gc.collect();torch.cuda.empty_cache()
    acquisition_checked=False
    if plan['strategy'] in ('coreset','badge'):
        rng=np.random.default_rng(17);n=plan['pool_count'];r0=plan['initial_count']
        embeddings=rng.normal(size=(n,768)).astype(np.float32)
        if plan['strategy']=='coreset':
            selected=coreset_positions(embeddings[r0:],embeddings[:r0],100,'cuda:0')
        else:
            probs=rng.random((n-r0,plan['full_classes']),dtype=np.float32)
            probs/=probs.sum(axis=1,keepdims=True)
            selected=badge_positions(embeddings[r0:],probs,100,17,'cuda:0')
        if len(set(selected.tolist()))!=100:raise ValueError('Acquisition probe returned duplicate indices')
        acquisition_checked=True
    torch.cuda.synchronize()
    report=dict(status='PASS',gpu=properties.name,total_memory_gib=properties.total_memory/1024**3,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,precision='float32',batch_size=32,
        full_classes=plan['full_classes'],optimizer='adam',full_forward_backward_steps=3,MIG_requested=True,
        full_pool_acquisition_checked=acquisition_checked,plan_sha256=p.sha(plan['plan_path']),
        seconds=time.monotonic()-started)
    p.atomic_json(Path(plan['job_control'])/'gpu_preflight.json',report)
    print('ALLOCATED_GPU_PREFLIGHT_PASS',json.dumps(report),flush=True)


if __name__=='__main__':main()
