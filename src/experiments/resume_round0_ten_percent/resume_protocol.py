"""Fail-closed continuation of the four original one-GPU R0=10% experiments."""
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
VARIANTS = ('w_T', 'w_o_T')
EXPECTED = {
    'mammal': dict(pool=68425, validation=492, full=246, weak=64, initial=6911),
    'insect_mini': dict(pool=125920, validation=380, full=190, weak=17, initial=12630),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''): h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def normalized_args(args):
    return {k: v for k, v in args.items() if k != 'resume'}


def resumed_legacy_plan(legacy, variant):
    result = copy.deepcopy(legacy)
    result['variants'][variant]['args']['resume'] = True
    return result


def read_metrics(path):
    with Path(path).open(newline='') as f: return list(csv.DictReader(f))


def checkpoint_audit(legacy, variant, checkpoint, rows):
    """Validate a completed-round boundary before the core runner can write anything."""
    args = legacy['variants'][variant]['args']
    if normalized_args(checkpoint['args']) != normalized_args(args):
        raise ValueError('Checkpoint scientific settings differ from the original plan')
    counter = int(checkpoint['round'])
    if not 0 < counter < args['num_rounds'] or args['num_rounds'] != 6:
        raise ValueError('No incomplete R0-R5 continuation is available')
    rounds = [int(row['round']) for row in rows]
    if rounds != list(range(counter)):
        raise ValueError('Metrics and the latest checkpoint are not at the same round boundary')
    if abs(float(rows[-1]['test_accuracy']) - float(checkpoint['test_acc'])) > 1e-7:
        raise ValueError('Latest checkpoint accuracy disagrees with saved metrics')
    allocation = np.asarray(checkpoint['annotation_type'])
    if (allocation.shape != (legacy['pool_count'],) or not np.issubdtype(allocation.dtype, np.integer)
            or np.any((allocation < 0) | (allocation > 3))):
        raise ValueError('Checkpoint annotation allocation is invalid')
    initial = np.load(legacy['initial_path'], allow_pickle=False)
    if not np.all(allocation[initial] == 3):
        raise ValueError('Some initial Human-Full labels were lost')
    for kind in ('full', 'weak'):
        actual = checkpoint[f'transition_matrix_{kind}']
        if variant == 'w_T':
            expected = np.load(legacy['matrices'][kind]['path'], allow_pickle=False)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
        elif actual is not None:
            raise ValueError('A no-T checkpoint contains a transition matrix')
    if checkpoint.get('transition_matrix_ai_full_weak') is not None:
        raise ValueError('AI-Full-to-weak was not part of these experiments')
    if not checkpoint['model_state_dict']:
        raise ValueError('Checkpoint lacks model weights')
    for column, code in (('weak_count', 1), ('vlm_full_count', 2), ('human_full_count', 3)):
        if column in rows[-1] and int(rows[-1][column]) != int(np.sum(allocation == code)):
            raise ValueError(f'Annotation counts disagree: {column}')
    return dict(completed_R=counter-1, next_R=counter, remaining_rounds=list(range(counter, 6)),
                legacy_rng_unavailable='resume_rng_state' not in checkpoint)


def load_checked(plan):
    import torch
    legacy, variant = plan['original_plan'], plan['variant']
    output = Path(legacy['variants'][variant]['output_dir'])
    checkpoint_path = output / 'checkpoints/latest.pt'
    if not checkpoint_path.is_file():
        raise FileNotFoundError('Resume requires latest.pt; fresh training is forbidden')
    for filename, expected in plan['preserved_files'].items():
        if digest(filename) != expected:
            raise ValueError(f'Previous result changed before resume: {filename}')
    if digest(checkpoint_path) != plan['checkpoint_sha256']:
        raise ValueError('The checkpoint differs from the reviewed resume boundary')
    rows = read_metrics(output / 'round_metrics.csv')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False, mmap=True)
    audit = checkpoint_audit(legacy, variant, checkpoint, rows)
    if audit['next_R'] != plan['next_R']:
        raise ValueError('Resume round differs from the reviewed continuation plan')
    if normalized_args(json.loads((output / 'run_manifest.json').read_text())['args']) != normalized_args(legacy['variants'][variant]['args']):
        raise ValueError('Existing manifest settings differ from the original experiment')
    return checkpoint, rows, audit


def verify_plan(plan):
    import sys
    sys.path.insert(0, str(SOURCE / 'experiments/transition_diagnostics'))
    from ours_round0_ten_percent import verify_plan as verify_original
    legacy = plan['original_plan']; ds, variant = legacy['dataset'], plan['variant']
    if ds not in EXPECTED or variant not in VARIANTS:
        raise ValueError('Only the four authorized 10% configurations may be resumed')
    if (plan['queue'], plan['gpus'], plan['elapse']) != ('b-batch', 1, '120:00:00'):
        raise ValueError('Resume resource allocation changed')
    if (legacy['initial_count'], legacy['pool_count'], legacy['validation_count']) != (
            EXPECTED[ds]['initial'], EXPECTED[ds]['pool'], EXPECTED[ds]['validation']):
        raise ValueError('Dataset split or R0 size changed')
    args = legacy['variants'][variant]['args']
    expected_args = dict(dataset=ds, seed=0, round0_selection_seed=17, budget=100,
                         cost_weak=.02, cost_human_weak=.1, num_rounds=6, num_epochs=50,
                         batch_size=32, num_workers=4, model_backbone='vit_b_16', optimizer='adam',
                         lr=3e-5, uncertainty='margin', image_size=224, device='cuda:0',
                         transition_matrix_source='round0', transition_matrix_smoothing_alpha=0.0,
                         ai_full_to_weak_mode='none', no_vlm_labels=False, no_ai_full=False,
                         no_transition_matrix=variant == 'w_o_T', resume=False,
                         num_classes=EXPECTED[ds]['full'], num_super_classes=EXPECTED[ds]['weak'])
    if any(args.get(k) != v for k, v in expected_args.items()):
        raise ValueError('Original scientific settings changed')
    expected_output = Path(plan['project_root']) / f'result/B_100/{ds}/Ours/diagnostics/round0_fraction_0p10_seed17' / variant
    if variant == 'w_T': expected_output /= 'alpha_0_0'
    expected_output /= 'cost_1_50/seed0'
    if Path(args['output_dir']) != expected_output or args['round0_full_path'] != legacy['initial_path']:
        raise ValueError('Resume output or shared R0 path changed')
    if Path(plan['source_root']) != SOURCE:
        raise ValueError('Execution must use the frozen source tree')
    for name, sha in plan['source_sha256'].items():
        if digest(SOURCE / name) != sha: raise ValueError(f'Frozen source changed: {name}')
    if digest(plan['original_plan_path']) != plan['original_plan_sha256']:
        raise ValueError('Original paired plan changed')
    verify_original(legacy)


def metadata_audit(plan):
    import sys
    sys.path.insert(0, str(SOURCE))
    from loader import split_val_per_class
    from round0_fraction_protocol import estimate_selected_matrix, validate_ten_percent
    legacy = plan['original_plan']; ds = legacy['dataset']
    if ds == 'mammal':
        from mammal import load_mammal_metadata as load
    else:
        from insect_mini import load_insect_mini_metadata as load
    metadata = load(use_vlm_labels=True)
    labels = metadata[3:7]
    selected, validation = split_val_per_class(labels[0], n_val_per_class=2, seed=42)
    if (len(selected), len(validation)) != (legacy['pool_count'], legacy['validation_count']):
        raise ValueError('Training/validation split changed')
    full, weak, weak_pred, full_pred = [a[selected] for a in labels]
    initial = validate_ten_percent(np.load(legacy['initial_path'], allow_pickle=False), full, seed=17)
    for kind, gt, pred, classes in (('full', full, full_pred, EXPECTED[ds]['full']),
                                    ('weak', weak, weak_pred, EXPECTED[ds]['weak'])):
        matrix, available = estimate_selected_matrix(gt, pred, initial, classes)
        np.testing.assert_allclose(matrix, np.load(legacy['matrices'][kind]['path']), rtol=0, atol=1e-15)
    return dict(pool=len(full), validation=len(validation), R0_human_full=len(initial),
                R0_selection_seed=17, split_seed=42, calibration='PASS')


def capture_rng():
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    import torch
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    # The shared loader maps checkpoint tensors to the GPU, including RNG bytes.
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']: torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def atomic_checkpoint_save(save, value, destination, *args, **kwargs):
    if not isinstance(destination, (str, os.PathLike)) or Path(destination).parent.name != 'checkpoints':
        return save(value, destination, *args, **kwargs)
    destination = Path(destination); temporary = destination.with_suffix('.resume_tmp')
    try:
        with temporary.open('wb') as f:
            save(value, f, *args, **kwargs); f.flush(); os.fsync(f.fileno())
        temporary.replace(destination)
    finally:
        if temporary.exists(): temporary.unlink()


def install_resume(engine, plan):
    """Keep the scientific initializer; only enable reviewed boundary continuation."""
    import sys
    from round0_fraction_protocol import install_fraction_initialization
    original = plan['original_plan']; variant = plan['variant']
    resumed = resumed_legacy_plan(original, variant)
    install_fraction_initialization(engine, resumed, variant)
    manifest_path = Path(original['variants'][variant]['output_dir']) / 'run_manifest.json'
    def preserve_manifest(args, *unused):
        actual = json.loads(manifest_path.read_text())
        if normalized_args(actual['args']) != normalized_args(vars(args)):
            raise ValueError('Refusing to replace an incompatible run manifest')
    engine.write_run_manifest = preserve_manifest
    query, load, payload = engine.query, engine.load_checkpoint, engine.checkpoint_payload
    first = True
    def checked_query(*args, **kwargs):
        nonlocal first
        if first and kwargs['round'] != plan['next_R']:
            raise ValueError('The core runner attempted a different resume round')
        if kwargs['round'] < plan['next_R']:
            raise ValueError('Previously completed rounds must not run again')
        first = False
        return query(*args, **kwargs)
    def checked_load(path, device):
        value = load(path, device)
        if Path(path).name == 'latest.pt':
            if int(value['round']) != plan['next_R']:
                raise ValueError('The loaded checkpoint round changed')
            if value.get('resume_rng_state') is not None: restore_rng(value['resume_rng_state'])
            else: print('LEGACY_RESUME: RNG state unavailable; retaining the original configured seed.')
        return value
    def payload_with_rng(*args, **kwargs):
        value = payload(*args, **kwargs); value['resume_rng_state'] = capture_rng()
        value['resume_provenance'] = dict(source_checkpoint_sha256=plan['checkpoint_sha256'],
                                        previous_completed_R=plan['next_R']-1, control=plan['control'])
        return value
    engine.query, engine.load_checkpoint, engine.checkpoint_payload = checked_query, checked_load, payload_with_rng


def completion_audit(plan, previous_rows):
    import torch
    legacy, variant = plan['original_plan'], plan['variant']; output = Path(legacy['variants'][variant]['output_dir'])
    rows = read_metrics(output / 'round_metrics.csv')
    if [int(r['round']) for r in rows] != list(range(6)): raise ValueError('R0-R5 are incomplete')
    if rows[:len(previous_rows)] != previous_rows: raise ValueError('Previously recorded rounds changed')
    for i in range(6):
        checkpoint = torch.load(output / f'checkpoints/round_{i+1}_best.pt', map_location='cpu', weights_only=False, mmap=True)
        if normalized_args(checkpoint['args']) != normalized_args(legacy['variants'][variant]['args']):
            raise ValueError('Completed checkpoint settings changed')
        for kind in ('full', 'weak'):
            matrix = checkpoint[f'transition_matrix_{kind}']
            if variant == 'w_T': np.testing.assert_allclose(matrix, np.load(legacy['matrices'][kind]['path']), rtol=0, atol=1e-15)
            elif matrix is not None: raise ValueError('A no-T checkpoint acquired T')
    final = torch.load(output/'checkpoints/latest.pt', map_location='cpu', weights_only=False, mmap=True)
    if int(final['round']) != 6: raise ValueError('Latest checkpoint is not final')
    report = dict(status='PASS', completed_R=list(range(6)), previous_rounds_unchanged=True,
                  scientific_settings_unchanged=True, legacy_rng_unavailable=True)
    atomic_json(Path(plan['control'])/'completion_audit.json', report)
    print('RESUME_COMPLETION_AUDIT '+json.dumps(report), flush=True)
