"""Execute a reviewed baseline on one full b-batch GPU, with epoch recovery."""
import argparse
import copy
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
from contextlib import ExitStack

LIMITS = {'cub200': '03:00:00', 'aircraft': '02:00:00',
          'mammal': '05:00:00', 'insect_mini': '05:00:00'}


def validate_resources(profile):
    dataset = profile.get('dataset')
    if dataset not in LIMITS:
        raise ValueError('Unknown dataset')
    if profile['resources'] != dict(queue='b-batch', gpus=1, elapse=LIMITS[dataset]):
        raise ValueError('Expected one full b-batch GPU and the reviewed dataset-specific limit')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def relocate_execution_plan(protocol, plan, profile):
    """Keep the immutable scientific reference; relocate only output/lock paths."""
    target_root = Path('/home/pj25000145/ku50002315/ICIP_4/src')
    source_root = target_root / 'result/B_100/control/conventional_bbatch_3h_20261201/reference_mirror/uchida_src'
    if (profile['dataset'] not in ('mammal', 'insect_mini')
            or Path(plan['project_root']) != source_root
            or Path(profile['project_root']) != target_root
            or profile['execution_relocation'].get('mode') != 'copied_reference'
            or Path(profile['execution_relocation']['reference_project_root']) != source_root):
        raise ValueError('Unexpected execution relocation')
    expected_output = target_root / Path(plan['output_dir']).relative_to(source_root)
    if Path(profile['output_dir']) != expected_output:
        raise ValueError('Relocated output must retain its exact dataset/method/seed suffix')
    expected_args = copy.deepcopy(plan['args'])
    expected_args['output_dir'] = str(expected_output)
    if profile['args'] != expected_args:
        raise ValueError('Execution relocation changed scientific arguments')
    original = copy.deepcopy(plan)
    execution = copy.deepcopy(plan)
    execution.update(project_root=str(target_root), output_dir=str(expected_output),
                     job_control=str(Path(profile['job_control']) / 'reference_execution'),
                     args=expected_args)
    reviewed_execution = copy.deepcopy(execution)
    verify_original = protocol.verify_plan
    def verify_relocated(candidate, checked=None):
        if candidate != reviewed_execution:
            raise ValueError('The relocated plan differs from its reviewed execution paths')
        return verify_original(original, checked)
    protocol.verify_plan = verify_relocated
    return execution


def load_profile(path):
    profile = json.loads(path.read_text())
    validate_resources(profile)
    if profile['dataset'] not in ('cub200', 'aircraft', 'mammal', 'insect_mini'):
        raise ValueError('Unknown dataset')
    if profile['strategy'] not in ('entropy', 'albl', 'coreset', 'least_confidence', 'margin', 'badge', 'random'):
        raise ValueError('Outside the seven conventional methods')
    if profile['seed'] not in (0, 1, 2):
        raise ValueError('Outside the three training seeds')
    for filename, expected in profile['sha256'].items():
        if sha(filename) != expected:
            raise ValueError('Reviewed source/input changed: ' + filename)
    os.environ.update(profile['environment'])
    os.chdir(profile['project_root'])
    snapshot = Path(profile['reference_source'])
    sys.path[:0] = [str(snapshot), str(Path(__file__).parent)]
    from experiments.conventional import run as engine
    if Path(engine.__file__).resolve() != (snapshot / 'experiments/conventional/run.py').resolve():
        raise ValueError('The frozen conventional implementation was not loaded')
    protocol, plan = None, None
    if profile['reference_plan']:
        plan = json.loads(Path(profile['reference_plan']).read_text())
        protocol = load_module('frozen_conventional_protocol', snapshot / profile['protocol_module'])
        if profile.get('execution_relocation'):
            expected = Path(profile['project_root']) / 'result/B_100/control/conventional_bbatch_3h_20261201/reference_mirror/uchida_src'
            if (profile['execution_relocation'].get('mode') != 'copied_reference'
                    or Path(profile['execution_relocation']['reference_project_root']) != expected):
                raise ValueError('Unexpected copied-reference root')
            protocol.PROJECT = expected
        protocol.verify_plan(plan)
        if profile.get('execution_relocation'):
            plan = relocate_execution_plan(protocol, plan, profile)
        args = protocol.expected_args(plan)
        if args != profile['args']:
            raise ValueError('Scientific arguments differ from the original matched baseline')
    else:
        args = profile['args']
        if args['dataset'] != 'cub200' or args['round0_samples_per_class'] != 3:
            raise ValueError('CUB must keep its existing 3/full-class R0 protocol')
    return profile, engine, protocol, plan


def cub_resume(engine, profile, profile_hash):
    import numpy as np
    output = Path(profile['output_dir'])
    manifest = output / 'run_manifest.json'
    if not manifest.exists():
        return False
    if json.loads(manifest.read_text()).get('rerun_profile_sha256') != profile_hash:
        raise ValueError('Existing output belongs to a different experiment')
    latest, final = output / 'checkpoints/latest.pt', output / 'checkpoints/final_best.pt'
    checkpoint = latest if latest.exists() else final
    metrics = output / 'round_metrics.csv'
    if not checkpoint.exists():
        if metrics.exists():
            with metrics.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            if [int(r['round']) for r in rows] not in ([], [0]):
                raise ValueError('Missing committed checkpoint')
            metrics.replace(output / 'uncommitted_round0_metrics.csv')
        return False
    state = engine.load_torch_checkpoint(checkpoint, 'cpu')
    boundary = int(state['round'])
    initial = np.load(profile['initial_path'], allow_pickle=False)
    mask = np.asarray(state['labeled_mask'])
    if (state.get('strategy') != profile['strategy'] or state.get('seed') != profile['seed']
            or state.get('dataset') != 'cub200' or mask.dtype != bool or mask.shape != (5594,)
            or not mask[initial].all() or mask.sum() != 600 + 100 * boundary):
        raise ValueError('CUB checkpoint allocation or settings changed')
    if profile['strategy'] == 'albl' and state.get('albl_state') is None:
        raise ValueError('Missing ALBL acquisition state')
    with metrics.open(newline='') as stream:
        reader = csv.DictReader(stream); fields, rows = reader.fieldnames, list(reader)
    committed = [r for r in rows if int(r['round']) <= boundary]
    if [int(r['round']) for r in committed] != list(range(boundary + 1)):
        raise ValueError('Invalid committed metrics')
    if not np.isclose(float(committed[-1]['test_accuracy']), state['test_accuracy'], atol=1e-8):
        raise ValueError('Checkpoint and metrics disagree')
    if len(rows) != len(committed):
        temp = metrics.with_suffix('.tmp')
        with temp.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(committed)
        temp.replace(metrics)
    return True


def install_cub_checks(engine, profile):
    import numpy as np
    download = engine.download_dataset
    select = engine.select_round0_indices
    def checked_download(dataset, use_vlm_labels):
        if dataset != 'cub200' or use_vlm_labels is not False:
            raise ValueError('Only CUB Human-Full ground truth is allowed')
        values = download(dataset, use_vlm_labels)
        if [len(values[i]) for i in (0, 2, 4)] != [5594, 400, 5794]:
            raise ValueError('CUB split changed')
        return values
    def checked_select(labels, samples_per_class, seed):
        selected = select(labels, samples_per_class, seed)
        np.testing.assert_array_equal(selected, np.load(profile['initial_path'], allow_pickle=False))
        return selected
    engine.download_dataset, engine.select_round0_indices = checked_download, checked_select


def cli_args(args):
    result = []
    for key, value in args.items():
        if key == 'resume':
            if value: result.append('--resume')
        elif value is not None:
            result.extend(('--' + key, str(value)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight', 'gpu-check', 'train'), default='train')
    options = parser.parse_args()
    profile, engine, protocol, plan = load_profile(options.profile)
    if options.phase == 'preflight':
        if protocol:
            protocol.install(engine, plan, resume=False)
            sys.argv = ['conventional', *protocol.cli_args(profile['args'])]
        else:
            sys.argv = ['conventional', *cli_args(profile['args'])]
        if vars(engine.parse_args()) != profile['args']:
            raise ValueError('Production CLI differs from the reviewed profile')
        print('CONVENTIONAL_BBATCH_3H_PREFLIGHT_PASS', profile['dataset'], profile['strategy'], profile['seed'], flush=True)
        return
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('Exactly one allocated full GPU is required')
    if torch.cuda.get_device_properties(0).total_memory < 60 * 1024 ** 3:
        raise ValueError('This job requires a full b-batch GPU, not a MIG partition')
    if options.phase == 'gpu-check':
        model = engine.build_full_classifier('vit_b_16', profile['full_classes']).cuda().float()
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-5, weight_decay=0.)
        images = torch.randn(32, 3, 224, 224, device='cuda')
        labels = torch.arange(32, device='cuda') % profile['full_classes']
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            _, logits = model(images)
            torch.nn.functional.cross_entropy(logits, labels).backward(); optimizer.step()
        torch.cuda.synchronize()
        engine.atomic_json_dump(Path(profile['job_control']) / 'gpu_preflight.json',
            dict(status='PASS', gpu=torch.cuda.get_device_name(0), allocated_gpus=1,
                 queue='b-batch', batch_size=32, precision='float32', backward_steps=3))
        print('FULL_GPU_PREFLIGHT_PASS', profile['dataset'], profile['strategy'], profile['seed'], flush=True)
        return
    reset = json.loads(Path(profile['reset_receipt']).read_text())
    if reset['status'] != 'ARCHIVED' or profile['dataset'] not in reset['datasets']:
        raise ValueError('Old results must be archived before starting a fresh rerun')
    profile_hash = sha(options.profile)
    output = Path(profile['output_dir'])
    control = Path(profile['job_control'])
    with ExitStack() as stack:
        for lock_path in [control / 'run.lock'] + ([Path(plan['job_control']) / 'run.lock'] if plan else []):
            lock = stack.enter_context(lock_path.open('a'))
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / 'run_manifest.json'
        if manifest.exists() and json.loads(manifest.read_text()).get('rerun_profile_sha256') != profile_hash:
            raise ValueError('Refusing to mix old and rerun results')
        if output.exists() and any(output.iterdir()) and not manifest.exists():
            startup = output / 'launch_plan.json'
            if not startup.exists() or json.loads(startup.read_text()).get('rerun_profile_sha256') != profile_hash:
                raise ValueError('Existing output is not this reviewed startup')
        if protocol:
            resume = protocol.choose_resume(engine, plan) if manifest.exists() else False
            if profile['dataset'] in ('mammal', 'insect_mini'):
                lazy = load_module('lazy_loader', Path(profile['reference_source']) / profile['protocol_module'].replace('conventional_protocol.py', 'lazy_loader.py'))
                lazy.install_source(plan)
            protocol.install(engine, plan, resume=resume)
        else:
            resume = cub_resume(engine, profile, profile_hash)
            install_cub_checks(engine, profile)
        output.mkdir(parents=True, exist_ok=True)
        engine.atomic_json_dump(output / 'launch_plan.json',
            dict(plan_sha256=sha(profile['reference_plan']) if plan else None, rerun_profile_sha256=profile_hash))
        original_manifest = engine.build_manifest
        def manifest_with_resume(*args, **kwargs):
            value = original_manifest(*args, **kwargs)
            value.update(rerun_profile_sha256=profile_hash, rerun_profile=str(options.profile),
                         execution_resources=profile['resources'],
                         epoch_resume=dict(enabled=True, checkpoint='checkpoints/epoch_resume.pt',
                                           optimizer_and_best_weights=True, RNG_and_loader_generator=True,
                                           acquisition_cache=True, automatic_resubmission=False))
            return value
        engine.build_manifest = manifest_with_resume
        from epoch_resume import EpochResume, discard_committed_epoch
        discard_committed_epoch(engine, output)
        EpochResume(engine, profile_hash).install(output)
        def interrupted(signum, frame):
            raise InterruptedError('Scheduler interrupted this allocation; the last complete epoch is retained')
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        args = dict(profile['args'], resume=resume)
        sys.argv = ['conventional', *(protocol.cli_args(args) if protocol else cli_args(args))]
        engine.main()
        if protocol:
            protocol.completion_audit(plan)
        else:
            with (output / 'round_metrics.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            if [int(r['round']) for r in rows] != list(range(6)) or [int(r['human_full_count']) for r in rows] != [600 + 100 * r for r in range(6)]:
                raise ValueError('CUB completion audit failed')
            if not (output / 'checkpoints/final_best.pt').is_file():
                raise ValueError('Missing final CUB checkpoint')
            engine.atomic_json_dump(output / 'conventional_completion_audit.json', dict(status='PASS', R0_R5_complete=True, shared_initial_human_full=600))
        engine.atomic_json_dump(control / 'completion_audit.json', dict(status='PASS', R0_R5_complete=True,
            dataset=profile['dataset'], strategy=profile['strategy'], seed=profile['seed'],
            resources=profile['resources'], epoch_resume_verified=True))


if __name__ == '__main__':
    main()
