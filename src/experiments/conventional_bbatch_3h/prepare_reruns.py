"""Prepare Aircraft/Mammal/Insect single-GPU reruns; keep completed CUB results."""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys

STRATEGIES = ('entropy', 'albl', 'coreset', 'least_confidence', 'margin', 'badge', 'random')
LIMITS = {'cub200': '03:00:00', 'aircraft': '02:00:00',
          'mammal': '05:00:00', 'insect_mini': '05:00:00'}
REL = Path('result/B_100/control/conventional_bbatch_3h_20261201')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = data.encode() if isinstance(data, str) else data
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Prepared file already exists with different contents: ' + str(path))
    else:
        path.write_bytes(data)


def prepare(root, upload):
    import numpy as np
    control = root / REL
    control.mkdir(parents=True, exist_ok=True)
    uchida = str(Path.home()) == '/home/pj25001010/ku50002098'
    bise = str(Path.home()) == '/home/pj25000145/ku50002315'
    if not (uchida or bise) or root != Path.home() / 'ICIP_4/src':
        raise ValueError('Unexpected project/account')
    datasets = ('mammal', 'insect_mini') if uchida else ('aircraft',)
    code = {p.name: p.read_bytes() for p in upload.glob('*.py') if p.name in ('train.py', 'epoch_resume.py', 'test_epoch_resume.py')}
    if len(code) != 3:
        raise ValueError('Missing execution/verification source')
    identifier = hashlib.sha256(json.dumps({k: hashlib.sha256(v).hexdigest() for k, v in code.items()}, sort_keys=True).encode()).hexdigest()[:16]
    extension = control / 'code' / identifier
    for name, data in code.items():
        put(extension / name, data)
    ext_hashes = {str(extension / name): hashlib.sha256(data).hexdigest() for name, data in code.items()}
    source_records = {}
    if uchida:
        old = json.loads((root / 'result/B_100/control/validation_5pct_seed42/conventional_mammal_insect_10pct_seed012_mig72h/submission_receipt.json').read_text())
        python, runtime = old['runtime_python'], old['runtime_script']
        for j in old['jobs']:
            source_records[j['dataset'], j['strategy'], j['training_seed']] = j
    else:
        old = json.loads((root / 'result/B_100/control/validation_5pct_seed42/conventional_aircraft_10pct_seed012_mig48h/prepared_jobs.json').read_text())
        python = str(Path.home() / 'miniconda3/envs/genkai/bin/python')
        runtime = None
        for j in old['jobs']:
            source_records['aircraft', j['strategy'], j['seed']] = j
    checked = {}
    jobs = []
    cub_initial, cub_evidence = None, {}
    if 'cub200' in datasets:
        source = Path(old['snapshot_root'])
        sys.path[:0] = [str(source)]
        from experiments.conventional import run as engine
        import pandas as pd
        data = root / 'dataset/cub/CUB_200_2011'
        image = pd.read_csv(data / 'images.txt', sep=' ', names=['id', 'path'])
        labels = pd.read_csv(data / 'image_class_labels.txt', sep=' ', names=['id', 'full'])
        split = pd.read_csv(data / 'train_test_split.txt', sep=' ', names=['id', 'train'])
        df = image.merge(labels, on='id').merge(split, on='id')
        full = df[df.train == 1].full.to_numpy() - 1
        from loader import split_val_per_class
        train, val = split_val_per_class(full, 2, 42)
        selected = engine.select_round0_indices(full[train], 3, 17)
        if (len(full), len(train), len(val), len(selected), int((df.train == 0).sum())) != (5994, 5594, 400, 600, 5794):
            raise ValueError('CUB metadata or initialization changed')
        manifests = list((root / 'result/B_100/cub200/Conventional').rglob('run_manifest.json'))
        if len(manifests) != 21:
            raise ValueError('Expected 21 existing CUB baseline manifests before reset')
        buffer = io.BytesIO(); np.save(buffer, selected, allow_pickle=False)
        cub_initial = control / 'inputs/cub200/round0_full_cub.npy'
        put(cub_initial, buffer.getvalue())
        for p in manifests:
            m = json.loads(p.read_text())
            if m['round0_sha256'] != sha(cub_initial) or m['round0_count'] != 600:
                raise ValueError('CUB R0 is not identical to existing experiments')
        cub_evidence = {str(data / name): sha(data / name) for name in ('images.txt', 'classes.txt', 'image_class_labels.txt', 'train_test_split.txt')}
        cub_evidence[str(cub_initial)] = sha(cub_initial)
    for dataset in datasets:
        protocol = None
        for strategy in STRATEGIES:
            for seed in (0, 1, 2):
                reference = source_records.get((dataset, strategy, seed))
                if reference:
                    plan_path = reference['plan_path']
                    plan = json.loads(Path(plan_path).read_text())
                    source = Path(plan['snapshot_root'])
                    module = ('experiments/conventional_mammal_insect_10pct_mig/conventional_protocol.py'
                              if uchida else 'experiments/conventional_aircraft_10pct/conventional_protocol.py')
                    if protocol is None:
                        sys.path[:0] = [str(source), str((source / module).parent)]
                        spec = importlib.util.spec_from_file_location('prepared_frozen_protocol', source / module)
                        protocol = importlib.util.module_from_spec(spec); spec.loader.exec_module(protocol)
                    protocol.verify_plan(plan, checked)
                    args = protocol.expected_args(plan)
                    evidence = dict(plan['input_sha256'])
                    evidence.update({str(source / name): digest for name, digest in plan['snapshot_sha256'].items()})
                    evidence[plan_path] = sha(plan_path)
                    environment, full_classes, initial_path = plan.get('environment', {}), plan['full_classes'], plan['initial_path']
                    output = plan['output_dir']
                else:
                    assert dataset == 'cub200'
                    template = json.loads(Path(source_records['aircraft', strategy, seed]['plan_path']).read_text())
                    source = Path(template['snapshot_root'])
                    evidence = {str(source / name): digest for name, digest in template['snapshot_sha256'].items()}
                    evidence.update(cub_evidence)
                    plan_path, module = None, None
                    output = str(root / f'result/B_100/cub200/Conventional/{strategy}/seed{seed}')
                    args = dict(strategy=strategy, dataset='cub200', seed=seed, device='cuda:0', output_dir=output,
                        model_backbone='vit_b_16', optimizer='adam', lr=3e-5, weight_decay=0., batch_size=32,
                        num_workers=4, num_epochs=50, num_rounds=6, budget=100, image_size=224,
                        round0_samples_per_class=3, round0_selection_seed=17, resume=False)
                    environment, full_classes, initial_path = {}, 200, str(cub_initial)
                evidence.update(ext_hashes)
                if runtime:
                    evidence[runtime] = sha(runtime)
                folder = control / 'jobs' / dataset / strategy / f'seed{seed}'
                profile_path, script, checksum = folder / 'profile.json', folder / 'job.sh', folder / 'inputs.sha256'
                profile = dict(dataset=dataset, strategy=strategy, seed=seed, project_root=str(root),
                    resources=dict(queue='b-batch', gpus=1, elapse=LIMITS[dataset]), reference_source=str(source),
                    reference_plan=plan_path, protocol_module=module, full_classes=full_classes,
                    initial_path=initial_path, environment=environment, args=args, sha256=evidence,
                    output_dir=output, job_control=str(folder), reset_receipt=str(control / 'reset_receipt.json'),
                    scientific_settings_unchanged=True, resume_boundary='epoch', automatic_resubmission=False)
                put(profile_path, json.dumps(profile, indent=2, sort_keys=True) + '\n')
                tag = dict(entropy='en', albl='ab', coreset='co', least_confidence='lc', margin='ma', badge='bd', random='rn')[strategy]
                name = f'b3{dataset[0]}_{tag}{seed}'
                lines = ['#!/bin/bash', '#PJM -N ' + name, '#PJM -L rscgrp=b-batch', '#PJM -L gpu=1',
                    '#PJM -L elapse=' + LIMITS[dataset], '#PJM -j', '#PJM -o ' + str(folder / 'job.out'), '',
                    'set -eo pipefail', 'cd ' + shlex.quote(str(root)),
                    'export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1']
                if runtime:
                    lines.append('source ' + shlex.quote(runtime))
                else:
                    lines.extend(['unset PYTHONNOUSERSITE PYTHONHOME PYTHONPATH', 'export HF_HUB_OFFLINE=1'])
                lines.extend(['if type module >/dev/null 2>&1; then module load cuda; fi',
                              'sha256sum --check --quiet ' + shlex.quote(str(checksum))])
                for phase in ('gpu-check', 'train'):
                    lines.append(('exec ' if phase == 'train' else '') + shlex.join([python, '-u', str(extension / 'train.py'), '--profile', str(profile_path), '--phase', phase]))
                put(script, '\n'.join(lines) + '\n'); script.chmod(0o755)
                all_hashes = dict(evidence); all_hashes.update({str(profile_path): sha(profile_path), str(script): sha(script)})
                put(checksum, ''.join(digest + '  ' + name + '\n' for name, digest in sorted(all_hashes.items())))
                subprocess.run(['bash', '-n', str(script)], check=True)
                jobs.append(dict(key=f'{dataset}/10/conventional/{strategy}/seed{seed}', dataset=dataset,
                    strategy=strategy, training_seed=seed, percent=10, variant='human_full_only',
                    output_dir=output, job_name=name, job_path=str(script), job_sha256=sha(script),
                    profile_path=str(profile_path), profile_sha256=sha(profile_path), control=str(folder),
                    source_job_id=None, queue='b-batch', gpus=1, elapse=LIMITS[dataset], account='genkai-uchida' if uchida else 'genkai-bise'))
    expected_count = 21 * len(datasets)
    if len(jobs) != expected_count or len({j['output_dir'] for j in jobs}) != expected_count:
        raise ValueError('Unexpected number of distinct experiments')
    samples = []
    for dataset in datasets:
        job = next(j for j in jobs if j['dataset'] == dataset)
        result = subprocess.run([python, str(extension / 'train.py'), '--profile', job['profile_path'], '--phase', 'preflight'],
                                capture_output=True, text=True, timeout=120)
        (Path(job['control']) / 'preflight.log').write_text(result.stdout + result.stderr)
        if result.returncode or 'CONVENTIONAL_BBATCH_3H_PREFLIGHT_PASS' not in result.stdout:
            raise RuntimeError(result.stdout + result.stderr)
        samples.append(dict(dataset=dataset, status='PASS', stdout=result.stdout))
    receipt = dict(status='PREPARED_NOT_SUBMITTED', project_root=str(root), account='genkai-uchida' if uchida else 'genkai-bise',
        datasets=list(datasets), expected_job_count=expected_count, jobs=jobs, submitted_jobs={}, submitted_count=0,
        resources=dict(queue='b-batch', gpus_per_job=1, elapse_by_dataset={d: LIMITS[d] for d in datasets}), runtime_python=python,
        runtime_script=runtime, extension_source=str(extension), extension_sha256=ext_hashes,
        preflight_samples=samples, all_reference_plans_checked=True,
        automatic_resubmission=False, resume_policy='Last completed epoch, including optimizer, best weights, RNG and DataLoader generator; cached acquisition and ALBL state')
    put(control / 'preparation_receipt.json', json.dumps(receipt, indent=2) + '\n')
    print('PREPARED_CONVENTIONAL_RERUNS', expected_count, receipt['account'], receipt['resources'], flush=True)
    for sample in samples:
        print(sample['stdout'].strip(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--source-upload', type=Path, required=True)
    options = parser.parse_args()
    prepare(options.project_root.resolve(), options.source_upload.resolve())
