"""Insect ISOAL and ICIP R0=5%, matched to the existing Ours protocol on Bise."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[2]
PROJECT = Path('/home/pj25000145/ku50002315/ICIP_4/src')
REFERENCE_REL = Path('result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr')
CONTROL_REL = Path('result/B_100/control/validation_5pct_seed42/insect_isoal_icip_5pct_seed012_bbatch4gpu_20261203')
OWN = ('matched_protocol.py', 'prepare_jobs.py', 'train.py', 'audit_prepared.py', 'test_methods.py')
sys.path[:0] = [str(SOURCE / 'experiments/validation_5pct'),
               str(SOURCE / 'experiments/parallel_vcr'),
               str(SOURCE / 'experiments/transition_diagnostics'), str(SOURCE)]
import protocol as validation
from round0_fraction_sweep_protocol import validate_percent

CONFIGS = {
    'isoal': dict(method='ISOAL', variant='w_o_T', cost=.02, no_vlm=True, no_full=True,
                  sources=['human_weak', 'human_full'], matrices=[], short='iso'),
    'icip_t': dict(method='Human_full_VLM_weak', variant='w_T', cost=.02, no_vlm=False, no_full=True,
                   sources=['vlm_weak', 'human_full'], matrices=['weak'], short='hft'),
    'icip_no_t': dict(method='Human_full_VLM_weak', variant='w_o_T', cost=.02, no_vlm=False, no_full=True,
                      sources=['vlm_weak', 'human_full'], matrices=[], short='hfn'),

}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_path(dataset, seed):
    return PROJECT / REFERENCE_REL / 'plans' / dataset / 'r5' / ('seed%d' % seed) / 'paired_plan.json'


def output_path(dataset, seed, configuration):
    spec = CONFIGS[configuration]
    root = PROJECT / 'result/B_100' / dataset / spec['method'] / 'diagnostics/validation_5pct_seed42/round0_fraction_0p05_seed17'
    if configuration == 'isoal':
        return root / 'cost_human_weak_1_10' / ('seed%d' % seed)
    root /= spec['variant']
    if spec['variant'] == 'w_T':
        root /= 'alpha_0_0'
    cost = 'cost_1_50'
    return root / cost / ('seed%d' % seed)


def job_key(dataset, seed, configuration):
    return '%s/5/%s/seed%d' % (dataset, configuration, seed)


def scope():
    return {(ds, c, s) for ds in ('insect_mini',) for c in CONFIGS for s in (0, 1, 2)}


def resource_plan():
    resources = json.loads((PROJECT / CONTROL_REL / 'resources.json').read_text())
    expected = dict(queue='b-batch', node=1, gpus=4, main_training_gpus=1,
                    elapse=resources.get('elapse'))
    if resources != expected:
        raise ValueError('Expected one Bise b-batch node with four GPUs')
    hours, minutes, seconds = map(int, resources['elapse'].split(':'))
    if not 1 <= hours <= 120 or minutes != 0 or seconds != 0:
        raise ValueError('Expected an explicitly reviewed whole-hour wall-time limit')
    return resources


def build_plan(reference, configuration, snapshot, hashes):
    spec = CONFIGS[configuration]
    dataset, seed = reference['dataset'], reference['training_seed']
    variant = spec['variant']
    plan = copy.deepcopy(reference)
    args = copy.deepcopy(reference['variants'][variant]['args'])
    args.update(no_ai_full=spec['no_full'], no_vlm_labels=spec['no_vlm'],
                cost_weak=spec['cost'], output_dir=str(output_path(dataset, seed, configuration)))
    ref = reference_path(dataset, seed)
    plan.update(configuration=configuration, method=spec['method'],
        snapshot_root=str(snapshot), snapshot_sha256=hashes,
        plan_path=str(PROJECT / CONTROL_REL / 'plans' / dataset / configuration / ('seed%d.json' % seed)),
        protocol_name='matched_%s_R0_5pct_validation5pct_%s_seed17_bise' % (dataset, configuration),
        source_reference_plan=str(ref), source_reference_sha256=sha(ref),
        **resource_plan(), execution_account='ku50002315', enabled_annotation_sources=spec['sources'],
        enabled_transition_matrices=spec['matrices'],
        annotation_source='Human ground truth only' if spec['no_vlm'] else 'Original Gemini predictions, unchanged source order',
        cost_VLM_weak=None if spec['no_vlm'] else spec['cost'],
        cost_VLM_full=None if spec['no_full'] else spec['cost'], cost_Human_full=1.,
        cost_Human_weak=.1 if spec['no_vlm'] else None,
        matrices={k:copy.deepcopy(reference['matrices'][k]) for k in spec['matrices']},
        variants={variant:dict(args=args, output_dir=args['output_dir'])})
    plan['input_sha256'][str(ref)] = sha(ref)
    resource_file = PROJECT / CONTROL_REL / 'resources.json'
    plan['input_sha256'][str(resource_file)] = sha(resource_file)
    return plan


def verify_plan(plan):
    ds, seed, conf = plan['dataset'], plan['training_seed'], plan['configuration']
    if (ds, conf, seed) not in scope() or plan['project_root'] != str(PROJECT):
        raise ValueError('Outside the nine authorized Insect R0=5% configurations')
    reference = json.loads(reference_path(ds, seed).read_text())
    expected = build_plan(reference, conf, plan['snapshot_root'], plan['snapshot_sha256'])
    if plan != expected:
        raise ValueError('Only method-specific annotation switches, prices and output may change')
    validation.verify_plan(reference)
    if reference['percent'] != 5 or reference['elapse'] != '60:00:00':
        raise ValueError('Use the original Bise Ours R0=5%, validation=5% reference')
    additions = {'experiments/insect_isoal_icip_5pct/' + name for name in OWN}
    hashes = plan['snapshot_sha256']
    if set(hashes) != set(reference['snapshot_sha256']) | additions:
        raise ValueError('Unexpected files in the new frozen release')
    for name, digest in reference['snapshot_sha256'].items():
        if hashes[name] != digest:
            raise ValueError('Shared scientific or resume implementation changed: ' + name)
    identifier = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    if plan['snapshot_root'] != str(PROJECT / CONTROL_REL / 'code' / identifier / 'src'):
        raise ValueError('Incorrect source snapshot location')
    for name, digest in hashes.items():
        if sha(Path(plan['snapshot_root']) / name) != digest:
            raise ValueError('Frozen source changed: ' + name)
    for path, digest in plan['input_sha256'].items():
        if sha(path) != digest:
            raise ValueError('Prepared input changed: ' + path)
    return reference


def install_initialization(engine, plan, variant):
    spec = CONFIGS[plan['configuration']]
    original_parse, original_manifest, original_query = engine.parse_option, engine.write_run_manifest, engine.query
    if engine.ROUND0_SAMPLES_PER_CLASS != 3 or variant != spec['variant']:
        raise ValueError('Unexpected initialization API or variant')
    if spec['no_vlm']:
        original_loader = engine.download_dataset

        def human_loader(*args, **kwargs):
            if kwargs.get('use_vlm_labels') is not False:
                raise ValueError('ISOAL must disable VLM labels')
            values = original_loader(*args, **kwargs)
            for labels in (values[1], values[3]):
                np.testing.assert_array_equal(labels['weak_pred'], labels['weak_gt'])
                if np.any(labels['full_pred'] != -1):
                    raise ValueError('ISOAL unexpectedly loaded VLM-Full labels')
            return values
        engine.download_dataset = human_loader

    def parse_checked():
        args = original_parse()
        if vars(args) != plan['variants'][variant]['args']:
            raise ValueError('Runtime CLI differs from the reviewed plan')
        return args

    def initial(labels_full, k, seed, save_dir, index_filename):
        path = Path(save_dir) / index_filename
        if k is not None or seed != 17 or path.resolve() != Path(plan['initial_path']).resolve():
            raise ValueError('Unexpected initialization request')
        if sha(path) != plan['initial_sha256']:
            raise ValueError('Shared R0 indices changed')
        return validate_percent(np.load(path, allow_pickle=False), labels_full, 5, 17)

    def validate(indices, labels_full, samples_per_class):
        if samples_per_class is not None:
            raise ValueError('R0 must use the reviewed per-class fraction')
        return validate_percent(indices, labels_full, 5, 17)

    def manifest(args, labels, weak_name, weak_cost, initial_path):
        original_manifest(args, labels, weak_name, weak_cost, initial_path)
        path = Path(args.output_dir) / 'run_manifest.json'
        value = json.loads(path.read_text())
        value['annotation_costs']['vlm_full'] = plan['cost_VLM_full']
        value['round0_selection'].update(strategy='fraction_per_full_class', fraction=.05,
            percent=5, rounding='ceil', samples_per_class=None, human_full_count=plan['initial_count'],
            pool_count=plan['pool_count'], per_class_counts=plan['per_class_counts'],
            validation_excluded=True, test_excluded=True)
        value['transition_matrix_calibration'].update(enabled=bool(spec['matrices']),
            enabled_matrices=spec['matrices'], calibration_samples=plan['initial_count'] if spec['matrices'] else 0)
        value['initial_human_full_cost'] = plan['initial_count']
        value['experiment_protocol'] = dict(name=plan['protocol_name'], plan_path=plan['plan_path'],
            method=plan['method'], configuration=plan['configuration'], source_reference=plan['source_reference_plan'],
            core_code_sha256=plan['core_code_sha256'], snapshot_sha256=plan['snapshot_sha256'])
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')

    def query(*args, **kwargs):
        if spec['no_full'] and np.any(kwargs['y_train']['full_pred'] != -1):
            raise ValueError('Forbidden VLM-Full labels were not masked')
        if kwargs['use_transition_matrix'] != bool(spec['matrices']):
            raise ValueError('Unexpected correction switch')
        effective_cost = .1 if spec['no_vlm'] else spec['cost']
        if kwargs['budget'] != 100 or kwargs['cost_weak'] != effective_cost:
            raise ValueError('Acquisition budget or effective annotation price changed')
        allocation = original_query(*args, **kwargs)
        if spec['no_full'] and np.any(allocation == 2):
            raise ValueError('A two-source method acquired a forbidden VLM-Full label')
        if kwargs['round'] == 0:
            expected = np.zeros(plan['pool_count'], dtype=int)
            expected[np.load(plan['initial_path'], allow_pickle=False)] = 3
            np.testing.assert_array_equal(allocation, expected)
        for kind in ('weak', 'full'):
            path = Path(kwargs['transition_matrix_%s_path' % kind])
            if kind in spec['matrices']:
                np.testing.assert_allclose(np.load(path, allow_pickle=False),
                    np.load(plan['matrices'][kind]['path'], allow_pickle=False), rtol=0, atol=1e-15)
            elif path.exists():
                raise ValueError('The method created a forbidden %s matrix' % kind)
        return allocation

    engine.ROUND0_SAMPLES_PER_CLASS = None
    engine.parse_option, engine.write_run_manifest, engine.query = parse_checked, manifest, query
    setattr(engine, 'initial_' + plan['dataset'], initial)
    engine.validate_round0_indices = validate


def checkpoint_row(checkpoint, plan, variant, boundary):
    from resume_support import normalized
    spec = CONFIGS[plan['configuration']]
    if (normalized(checkpoint['args']) != normalized(plan['variants'][variant]['args'])
            or checkpoint['round'] != boundary):
        raise ValueError('Checkpoint settings or round numbering differ')
    if not {'python', 'numpy', 'torch_cpu', 'torch_cuda'} <= set(checkpoint.get('parallel_vcr_rng_state', {})):
        raise ValueError('Checkpoint lacks resumable RNG state')
    allocation = np.asarray(checkpoint['annotation_type'])
    allowed = [0, 1, 3] if spec['no_full'] else [0, 1, 2, 3]
    if (allocation.shape != (plan['pool_count'],) or not np.issubdtype(allocation.dtype, np.integer)
            or not np.isin(allocation, allowed).all()):
        raise ValueError('Invalid or forbidden annotation allocation')
    if boundary == 1:
        expected = np.zeros(plan['pool_count'], dtype=int)
        expected[np.load(plan['initial_path'], allow_pickle=False)] = 3
        np.testing.assert_array_equal(allocation, expected)
    for kind in ('weak', 'full'):
        value = checkpoint['transition_matrix_' + kind]
        if kind in spec['matrices']:
            np.testing.assert_allclose(value, np.load(plan['matrices'][kind]['path'], allow_pickle=False), rtol=0, atol=1e-15)
        elif value is not None:
            raise ValueError('Checkpoint contains a forbidden %s matrix' % kind)
    if checkpoint.get('transition_matrix_ai_full_weak') is not None:
        raise ValueError('AI-Full-to-Weak correction must remain disabled')
    return dict(round=boundary-1, val_accuracy='%.10f' % checkpoint['val_acc'],
        test_accuracy='%.10f' % checkpoint['test_acc'], weak_count=int((allocation == 1).sum()),
        vlm_full_count=int((allocation == 2).sum()), human_full_count=int((allocation == 3).sum()))


def completion_audit(plan, variant):
    import torch
    from resume_support import normalized
    spec = CONFIGS[plan['configuration']]
    output = Path(plan['variants'][variant]['output_dir'])
    manifest = json.loads((output / 'run_manifest.json').read_text())
    if normalized(manifest['args']) != normalized(plan['variants'][variant]['args']):
        raise ValueError('Final arguments differ from plan')
    if (manifest['validation_split']['protocol'] != plan['validation_protocol']
            or manifest['transition_matrix_calibration']['enabled_matrices'] != spec['matrices']):
        raise ValueError('Final validation or correction protocol differs')
    costs = manifest['annotation_costs']
    expected_source = 'Human-Weak' if spec['no_vlm'] else 'VLM-Weak'
    expected_cost = .1 if spec['no_vlm'] else spec['cost']
    if ((costs['effective_weak_source'], costs['effective_weak_cost'], costs['vlm_full'])
            != (expected_source, expected_cost, plan['cost_VLM_full'])):
        raise ValueError('Final annotation source or cost differs')
    with (output / 'round_metrics.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if [int(r['round']) for r in rows] != list(range(6)):
        raise ValueError('Expected R0-R5')
    for boundary in range(1, 7):
        checkpoint = torch.load(output / 'checkpoints' / ('round_%d_best.pt' % boundary),
                                map_location='cpu', weights_only=False, mmap=True)
        row = checkpoint_row(checkpoint, plan, variant, boundary)
        for key in ('weak_count', 'vlm_full_count', 'human_full_count'):
            if int(rows[boundary-1][key]) != row[key]:
                raise ValueError('Metrics label counts disagree with committed checkpoint')
        del checkpoint
    report = dict(R0_R5_complete=True, original_scientific_arguments_match=True,
        initial_labels_and_T_verified=True, validation_5pct_verified=True,
        validation_excluded_from_R0_and_T=True, configuration=plan['configuration'],
        enabled_annotation_sources=spec['sources'], enabled_transition_matrices=spec['matrices'],
        gpus=4, main_training_gpus=1, partial_VCR_scores_cached=True, checkpoint_RNG_saved=True)
    for name in ('parallel_completion_audit.json', 'validation_completion_audit.json', 'matched_completion_audit.json'):
        (output / name).write_text(json.dumps(report, indent=2) + '\n')
    print('INSECT_ISOAL_ICIP_5PCT_COMPLETION_AUDIT_PASS', json.dumps(report), flush=True)
