"""Relocate the three verified cost-1/20 plans without changing their science."""
import copy
import hashlib
import json
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
BISE = Path('/home/pj25000145/ku50002315/ICIP_4/src')
PROJECT = Path('/home/pj25001010/ku50002098/ICIP_4/src')
BASE_REL = Path('result/B_100/control/validation_5pct_seed42/ours_aircraft_10pct_cost_1_20_seed012_60h')
CONTROL_REL = Path(str(BASE_REL) + '_uchida')
RUNTIME = PROJECT / 'result/B_100/control/validation_5pct_seed42/uchida_mammal_insect_4gpu/runtime.sh'
OWN = ('uchida_protocol.py', 'train.py', 'prepare_jobs.py', 'audit_prepared.py')
sys.path[:0] = [str(SOURCE / 'experiments/ours_aircraft_cost20'), str(SOURCE)]
import cost_protocol as original
validation = original.validation
sys.path.insert(0, str(Path(__file__).resolve().parent))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def output_path(seed):
    return original.output_path(PROJECT, seed)


def source_plan(seed):
    return BISE / BASE_REL / 'plans' / ('seed%d' % seed) / 'plan.json'


def build_plan(base, snapshot, hashes):
    seed = base['training_seed']
    plan = copy.deepcopy(base)
    plan.update(project_root=str(PROJECT), snapshot_root=str(snapshot), snapshot_sha256=hashes,
        plan_path=str(PROJECT / CONTROL_REL / 'plans' / ('seed%d' % seed) / 'plan.json'),
        protocol_name=base['protocol_name'] + '_uchida',
        source_bise_plan=str(source_plan(seed)), source_bise_plan_sha256=sha(source_plan(seed)),
        execution_account='ku50002098', source_account='ku50002315',
        transport_changes=['project_root', 'output_dir', 'plan_path', 'snapshot_root'])
    config = plan['variants']['w_T']
    config['args']['output_dir'] = config['output_dir'] = str(output_path(seed))
    plan['input_sha256'][str(source_plan(seed))] = sha(source_plan(seed))
    return plan


def verify_plan(plan):
    if plan['training_seed'] not in (0, 1, 2) or plan['project_root'] != str(PROJECT):
        raise ValueError('Only three Aircraft seeds in the Uchida project are authorized')
    base = json.loads(source_plan(plan['training_seed']).read_text())
    expected = build_plan(base, plan['snapshot_root'], plan['snapshot_sha256'])
    if expected != plan:
        raise ValueError('Uchida plan differs from its reviewed relocation')
    original.verify_plan(base)
    required = {'experiments/ours_aircraft_cost20_uchida/' + n for n in OWN}
    hashes = plan['snapshot_sha256']
    if set(hashes) != set(base['snapshot_sha256']) | required:
        raise ValueError('Unexpected source files in the Uchida release')
    for name, digest in base['snapshot_sha256'].items():
        if hashes[name] != digest:
            raise ValueError('Training, acquisition or resume code changed: ' + name)
    identifier = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    if plan['snapshot_root'] != str(PROJECT / CONTROL_REL / 'code' / identifier / 'src'):
        raise ValueError('Unexpected frozen Uchida source location')
    for name, digest in hashes.items():
        if sha(Path(plan['snapshot_root']) / name) != digest:
            raise ValueError('Frozen Uchida source changed: ' + name)
    before, after = base['variants']['w_T']['args'], plan['variants']['w_T']['args']
    if {k for k in before if before[k] != after[k]} != {'output_dir'}:
        raise ValueError('Scientific arguments must be identical across accounts')
    return base
