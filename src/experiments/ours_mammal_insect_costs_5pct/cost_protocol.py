"""Ours R0=5% cost sweeps: change only the VLM price and output from cost 1/50."""
import copy
import hashlib
import json
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
PROJECT = Path('/home/pj25000145/ku50002315/ICIP_4/src')
REFERENCE_REL = Path('result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr')
CONTROL_REL = Path('result/B_100/control/validation_5pct_seed42/ours_mammal_insect_5pct_cost20_100_seed012_bbatch4gpu60h_20261204')
PACKAGE = 'experiments/ours_mammal_insect_costs_5pct/'
OWN = ('cost_protocol.py', 'prepare_jobs.py', 'train.py', 'audit_prepared.py', 'test_costs.py')
DATASETS, DENOMINATORS, SEEDS = ('mammal', 'insect_mini'), (20, 100), (0, 1, 2)
RESOURCES = dict(queue='b-batch', node=1, gpus=4, main_training_gpus=1, elapse='60:00:00')
sys.path[:0] = [str(SOURCE / 'experiments/validation_5pct'),
               str(SOURCE / 'experiments/parallel_vcr'),
               str(SOURCE / 'experiments/transition_diagnostics'), str(SOURCE)]
import protocol as validation

VERIFY_REFERENCE = validation.verify_plan


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_path(dataset, seed):
    return PROJECT / REFERENCE_REL / 'plans' / dataset / 'r5' / ('seed%d' % seed) / 'paired_plan.json'


def output_path(dataset, denominator, seed):
    return (PROJECT / 'result/B_100' / dataset / 'Ours/diagnostics/validation_5pct_seed42'
            / 'round0_fraction_0p05_seed17/w_T/alpha_0_0' / ('cost_1_%d' % denominator) / ('seed%d' % seed))


def job_key(dataset, denominator, seed):
    return '%s/5/ours_cost%d/seed%d' % (dataset, denominator, seed)


def scope():
    return {(dataset, denominator, seed) for dataset in DATASETS for denominator in DENOMINATORS for seed in SEEDS}


def build_plan(reference, denominator, snapshot, hashes):
    dataset, seed = reference['dataset'], reference['training_seed']
    if (dataset, denominator, seed) not in scope():
        raise ValueError('Outside the twelve Mammal/Insect R0=5% cost-sweep jobs')
    plan = copy.deepcopy(reference)
    args = copy.deepcopy(reference['variants']['w_T']['args'])
    args.update(cost_weak=1. / denominator, output_dir=str(output_path(dataset, denominator, seed)))
    ref = reference_path(dataset, seed)
    plan.update(variants={'w_T': dict(args=args, output_dir=args['output_dir'])},
        source_reference_plan=str(ref), source_reference_sha256=sha(ref),
        snapshot_root=str(snapshot), snapshot_sha256=hashes,
        plan_path=str(PROJECT / CONTROL_REL / 'plans' / dataset / ('cost_1_%d' % denominator) / ('seed%d.json' % seed)),
        protocol_name='ours_%s_validation5pct_R0_5pct_alpha0_cost1over%d_seed17_bise' % (dataset, denominator),
        method='Ours + T', configuration='ours_cost%d' % denominator, cost_denominator=denominator,
        cost_VLM_weak=1. / denominator, cost_VLM_full=1. / denominator,
        enabled_annotation_sources=['vlm_weak', 'vlm_full', 'human_full'],
        enabled_transition_matrices=['weak', 'full'],
        changed_scientific_arguments=['cost_weak', 'output_dir'])
    plan['input_sha256'][str(ref)] = sha(ref)
    return plan


def verify_plan(plan):
    dataset, denominator, seed = plan['dataset'], plan['cost_denominator'], plan['training_seed']
    if plan['project_root'] != str(PROJECT) or (dataset, denominator, seed) not in scope():
        raise ValueError('Unexpected dataset, cost, seed or execution project')
    reference = json.loads(reference_path(dataset, seed).read_text())
    expected = build_plan(reference, denominator, plan['snapshot_root'], plan['snapshot_sha256'])
    if plan != expected:
        raise ValueError('Only VLM annotation cost and output may differ from Ours cost 1/50')
    before, after = reference['variants']['w_T']['args'], plan['variants']['w_T']['args']
    if (reference['percent'], before['cost_weak'], reference['elapse']) != (5, .02, '60:00:00'):
        raise ValueError('Use the existing Ours R0=5%, validation=5%, cost-1/50 reference')
    if {k for k in before if before[k] != after[k]} != {'cost_weak', 'output_dir'}:
        raise ValueError('An additional training argument changed')
    if {k: plan[k] for k in RESOURCES} != RESOURCES:
        raise ValueError('Expected one four-GPU Bise b-batch node and 60 hours')
    VERIFY_REFERENCE(reference)
    additions = {PACKAGE + name for name in OWN}
    hashes = plan['snapshot_sha256']
    if set(hashes) != set(reference['snapshot_sha256']) | additions:
        raise ValueError('Unexpected frozen source files')
    for name, digest in reference['snapshot_sha256'].items():
        if hashes[name] != digest:
            raise ValueError('Shared training, query or resume source changed: ' + name)
    identifier = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    if plan['snapshot_root'] != str(PROJECT / CONTROL_REL / 'code' / identifier / 'src'):
        raise ValueError('Incorrect frozen release location')
    for name, digest in hashes.items():
        if sha(Path(plan['snapshot_root']) / name) != digest:
            raise ValueError('Frozen source changed: ' + name)
    for path, digest in plan['input_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Reviewed input changed: ' + path)
    return reference
