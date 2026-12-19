"""Aircraft cost 1/100: only annotation price and output differ from cost 1/20."""
import copy
import hashlib
import json
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
PROJECT = Path('/home/pj25001010/ku50002098/ICIP_4/src')
REFERENCE_REL = Path('result/B_100/control/validation_5pct_seed42/ours_aircraft_10pct_cost_1_20_seed012_60h_uchida')
CONTROL_REL = Path(str(REFERENCE_REL).replace('cost_1_20_', 'cost_1_100_'))
OWN = ('cost100_protocol.py', 'train.py', 'prepare_jobs.py', 'audit_prepared.py')
sys.path[:0] = [str(SOURCE / 'experiments/ours_aircraft_cost20_uchida'), str(SOURCE)]
import uchida_protocol as reference_protocol
validation = reference_protocol.validation
sys.path.insert(0, str(Path(__file__).resolve().parent))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_plan(seed):
    return PROJECT / REFERENCE_REL / 'plans' / ('seed%d' % seed) / 'plan.json'


def output_path(seed):
    return (PROJECT / 'result/B_100/aircraft/Ours/diagnostics/validation_5pct_seed42'
        / 'round0_fraction_0p10_seed17/w_T/alpha_0_0/cost_1_100' / ('seed%d' % seed))


def build_plan(base, snapshot, hashes):
    seed = base['training_seed']
    plan = copy.deepcopy(base)
    plan.update(snapshot_root=str(snapshot), snapshot_sha256=hashes,
        plan_path=str(PROJECT / CONTROL_REL / 'plans' / ('seed%d' % seed) / 'plan.json'),
        protocol_name='ours_aircraft_validation5pct_R0_10pct_alpha0_cost1over100_seed17_uchida',
        cost_VLM_weak=0.01, cost_VLM_full=0.01,
        source_uchida_cost20_plan=str(source_plan(seed)),
        source_uchida_cost20_plan_sha256=sha(source_plan(seed)),
        changed_arguments_vs_cost20=['cost_weak', 'output_dir'])
    config = plan['variants']['w_T']
    config['args'].update(cost_weak=0.01, output_dir=str(output_path(seed)))
    config['output_dir'] = str(output_path(seed))
    plan['input_sha256'][str(source_plan(seed))] = sha(source_plan(seed))
    return plan


def verify_plan(plan):
    seed = plan['training_seed']
    if seed not in (0, 1, 2) or plan['project_root'] != str(PROJECT):
        raise ValueError('Only Aircraft cost-1/100 seeds 0, 1 and 2 on Uchida are in scope')
    base = json.loads(source_plan(seed).read_text())
    if plan != build_plan(base, plan['snapshot_root'], plan['snapshot_sha256']):
        raise ValueError('Only annotation price and output may differ from cost 1/20')
    before, after = base['variants']['w_T']['args'], plan['variants']['w_T']['args']
    if before['cost_weak'] != 0.05 or after['cost_weak'] != 0.01:
        raise ValueError('Incorrect reference/new annotation price')
    if {k for k in before if before[k] != after[k]} != {'cost_weak', 'output_dir'}:
        raise ValueError('An additional scientific training argument changed')
    reference_protocol.verify_plan(base)
    expected = {'experiments/ours_aircraft_cost100_uchida/' + name for name in OWN}
    hashes = plan['snapshot_sha256']
    if set(hashes) != set(base['snapshot_sha256']) | expected:
        raise ValueError('Unexpected files in the cost-1/100 frozen release')
    for name, digest in base['snapshot_sha256'].items():
        if hashes[name] != digest:
            raise ValueError('Training, query or resume implementation changed: ' + name)
    identifier = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    if plan['snapshot_root'] != str(PROJECT / CONTROL_REL / 'code' / identifier / 'src'):
        raise ValueError('Unexpected cost-1/100 frozen source path')
    for name, digest in hashes.items():
        if sha(Path(plan['snapshot_root']) / name) != digest:
            raise ValueError('Frozen source changed: ' + name)
    return base
