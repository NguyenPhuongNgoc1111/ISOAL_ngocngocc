"""Prepare and audit twelve matched Mammal/Insect Ours R0=5% cost-sweep jobs."""
import argparse
import csv
import fcntl
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = Path('/home/pj25000145/ku50002315/ICIP_4/src')
REFERENCE_REL = Path('result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr')
CONTROL_REL = Path('result/B_100/control/validation_5pct_seed42/ours_mammal_insect_5pct_cost20_100_seed012_bbatch4gpu60h_20261204')
PACKAGE = 'experiments/ours_mammal_insect_costs_5pct/'
OWN = ('cost_protocol.py', 'prepare_jobs.py', 'train.py', 'audit_prepared.py', 'test_costs.py')
PYTHON = PROJECT.parents[1] / 'miniconda3/envs/genkai/bin/python'
EXPECTED_PACKAGES = {
    'torch': '2.7.1+cu118', 'torchvision': '0.22.1+cu118', 'timm': '1.0.22',
    'numpy': '2.0.2', 'Pillow': '11.3.0', 'scipy': '1.13.1',
    'scikit-learn': '1.6.1', 'pandas': '2.3.3', 'huggingface-hub': '1.1.5',
    'safetensors': '0.7.0', 'requests': '2.32.5',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return json.dumps(value, indent=2, sort_keys=True) + '\n'


def immutable(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode()
    if path.exists():
        assert path.read_bytes() == data, 'Different prepared artifact: ' + str(path)
    else:
        with path.open('xb') as stream:
            stream.write(data)


def load_protocol(source):
    sys.path[:0] = [str(Path(source) / PACKAGE), str(source)]
    import cost_protocol
    return cost_protocol


def clean_env():
    env = {k: v for k, v in os.environ.items()
           if k not in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONNOUSERSITE')}
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1')
    return env


def prepare(elapse):
    assert Path.home() == PROJECT.parents[1], 'Prepare only under Bise'
    control = PROJECT / CONTROL_REL
    assert not (control / 'submission_receipt.json').exists(), 'Preparation already exists; verify it instead'
    hours = int(elapse.split(':')[0])
    assert elapse == '%02d:00:00' % hours == '60:00:00'
    resources = dict(queue='b-batch', node=1, gpus=4, main_training_gpus=1, elapse=elapse)
    immutable(control / 'resources.json', encoded(resources))
    original = json.loads((PROJECT / REFERENCE_REL / 'submission_receipt.json').read_text())
    references = {}
    for dataset, seed in itertools.product(('mammal', 'insect_mini'), (0, 1, 2)):
        job = next(j for j in original['jobs'] if j['dataset'] == dataset
                   and j['percent'] == 5 and j['training_seed'] == seed and j['variant'] == 'w_T')
        assert sha(job['plan_path']) == job['plan_sha256']
        references[dataset, seed] = json.loads(Path(job['plan_path']).read_text())
    first = references['mammal', 0]
    assert first['initial_count'] == 3436 and first['validation_count'] == 3475
    contents = {}
    for name, digest in first['snapshot_sha256'].items():
        path = Path(first['snapshot_root']) / name
        assert sha(path) == digest, name
        contents[name] = path.read_bytes()
    for reference in references.values():
        assert reference['snapshot_sha256'] == first['snapshot_sha256']
        assert reference['initial_sha256'] == references[reference['dataset'], 0]['initial_sha256']
    for name in OWN:
        contents[PACKAGE + name] = (HERE / name).read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    identifier = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    source = control / 'code' / identifier / 'src'
    for name, data in contents.items():
        immutable(source / name, data)
    protocol = load_protocol(source)
    from ours_no_t_matched import command_for
    runtime = control / 'runtime.sh'
    immutable(runtime, '#!/bin/bash\n'
              'unset PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONNOUSERSITE\n'
              'export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1\n')
    jobs = []
    for dataset, denominator in itertools.product(protocol.DATASETS, protocol.DENOMINATORS):
        for seed in (0, 1, 2):
            plan = protocol.build_plan(references[dataset, seed], denominator, source, hashes)
            protocol.verify_plan(plan)
            variant = 'w_T'
            args = plan['variants'][variant]['args']
            output = Path(args['output_dir'])
            assert not output.exists() or not any(output.iterdir()), 'Existing output: ' + str(output)
            plan_path = Path(plan['plan_path'])
            immutable(plan_path, encoded(plan))
            name = '%s5c%d_%d' % (dataset[0], denominator, seed)
            folder = control / 'jobs' / name
            path, checksum, log = folder / 'job.sh', folder / 'inputs.sha256', folder / 'job.out'
            checks = dict(plan['input_sha256'])
            checks.update({str(source / n): digest for n, digest in hashes.items()})
            checks.update({str(runtime): sha(runtime), str(plan_path): sha(plan_path)})
            command = command_for(args)
            command[0] = str(PYTHON)
            command[1] = str(source / PACKAGE / 'train.py')
            script = '\n'.join([
                '#!/bin/bash', '#PJM -N ' + name, '#PJM -L rscgrp=b-batch', '#PJM -L node=1',
                '#PJM -L elapse=' + elapse, '#PJM -j', '#PJM -o ' + str(log), '',
                'set -eo pipefail', 'cd ' + shlex.quote(str(PROJECT)),
                'source ' + shlex.quote(str(runtime)),
                'if type module >/dev/null 2>&1; then module load cuda; fi',
                'sha256sum --check --quiet ' + shlex.quote(str(checksum)),
                'export ICIP4_PROJECT_ROOT=' + shlex.quote(str(PROJECT)),
                'export ROUND0_FRACTION_PLAN=' + shlex.quote(str(plan_path)),
                'export ROUND0_FRACTION_VARIANT=' + variant,
                'export ICIP4_VCR_CONTROL=' + shlex.quote(str(folder)),
                shlex.join([str(PYTHON), '-u', str(source / 'experiments/parallel_vcr/gpu_validation.py'),
                            '--output', str(folder / 'gpu_validation.json')]),
                'exec ' + shlex.join(command), ''])
            immutable(path, script)
            path.chmod(0o755)
            checks[str(path)] = sha(path)
            immutable(checksum, ''.join('%s  %s\n' % (digest, n) for n, digest in sorted(checks.items())))
            subprocess.run(['bash', '-n', str(path)], check=True)
            jobs.append(dict(key=protocol.job_key(dataset, denominator, seed), dataset=dataset,
                configuration='ours_cost%d' % denominator, cost_denominator=denominator, percent=5, training_seed=seed, variant=variant,
                account='genkai-bise', source_job_id=None, args=args, output_dir=str(output),
                job_name=name, job_path=str(path), job_sha256=sha(path), control=str(folder),
                log_path=str(log), plan_path=str(plan_path), plan_sha256=sha(plan_path),
                checksums=str(checksum), **resources, resume_policy=plan['resume_policy']))
    assert len(jobs) == len({j['output_dir'] for j in jobs}) == 12
    assert {(j['dataset'], j['cost_denominator'], j['training_seed']) for j in jobs} == protocol.scope()
    record = dict(status='PREPARED_NOT_SUBMITTED', account='genkai-bise', project=str(PROJECT),
        source_snapshot=str(source), runtime_script=str(runtime), runtime_python=str(PYTHON),
        expected_packages=EXPECTED_PACKAGES, resources=resources,
        jobs=jobs, submitted_jobs={}, submitted_count=0, automatic_resubmission=False,
        authorization='User requested the analogous Ours + T cost-1/20 and cost-1/100 jobs for Mammal and Insect R0=5%, seeds 0/1/2, Bise, 60h/job, one node/four GPUs and resume. Validate all settings against the corresponding cost-1/50 reference.',
        unchanged_scientific_core=True)
    immutable(control / 'submission_receipt.json', encoded(record))
    table = io.StringIO(newline='')
    fields = ['dataset', 'configuration', 'training_seed', 'variant', 'job_name', 'job_path', 'output_dir', 'elapse']
    writer = csv.DictWriter(table, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(jobs)
    immutable(control / 'job_summary.csv', table.getvalue())
    verify()
    print('PREPARED_EXACTLY_TWELVE_OURS_COST_SWEEP_JOBS_NOT_SUBMITTED', flush=True)


def verify():
    record = json.loads((PROJECT / CONTROL_REL / 'submission_receipt.json').read_text())
    protocol = load_protocol(record['source_snapshot'])
    jobs = record['jobs']
    assert len(jobs) == len({j['output_dir'] for j in jobs}) == 12
    assert {(j['dataset'], j['cost_denominator'], j['training_seed']) for j in jobs} == protocol.scope()
    assert record['status'] == 'PREPARED_NOT_SUBMITTED' and record['submitted_count'] == 0
    for job in jobs:
        assert sha(job['job_path']) == job['job_sha256'] and sha(job['plan_path']) == job['plan_sha256']
        plan = json.loads(Path(job['plan_path']).read_text())
        protocol.verify_plan(plan)
        assert job['args'] == plan['variants'][job['variant']]['args']
        subprocess.run(['bash', '-n', job['job_path']], check=True)
        subprocess.run(['sha256sum', '--check', '--quiet', job['checksums']], check=True)
    print('VERIFIED_ALL_TWELVE_OURS_COST_SWEEP_JOBS', flush=True)
    return record


def audit():
    record = verify()
    env = clean_env()
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    control = PROJECT / CONTROL_REL
    source = Path(record['source_snapshot']) / PACKAGE
    for name, log in [('audit_prepared.py', 'cpu_integration_audit.log'), ('test_costs.py', 'cost_tests.log')]:
        result = subprocess.run([str(PYTHON), '-u', str(source / name)], cwd=PROJECT,
                                env=env, capture_output=True, text=True, timeout=600)
        (control / log).write_text(result.stdout + result.stderr)
        for line in result.stdout.splitlines():
            if 'PASS' in line:
                print(line, flush=True)
        assert result.returncode == 0, result.stdout + result.stderr
        if name == 'test_costs.py':
            assert 'Ran 2 tests' in result.stderr and '\nOK' in result.stderr
    integration = json.loads((control / 'cpu_integration_audit.json').read_text())
    assert integration['status'] == 'PASS' and integration['cli_checks'] == 12
    report = dict(status='PASS', source_snapshot=record['source_snapshot'],
        methods=['Ours + T, cost 1/20', 'Ours + T, cost 1/100'], training_seeds=[0, 1, 2],
        job_count=12, submitted_job_count=0, resources=record['resources'],
        datasets=dict(mammal=dict(R0_count=3436, validation_count=3475, AL_pool=65442, test_count=2460,
                                  full_classes=246, weak_classes=64),
                      insect_mini=dict(R0_count=6101, validation_count=6376, AL_pool=119924, test_count=25260,
                                       full_classes=190, weak_classes=17)),
        B=100, R0_percent=5, selection_seed=17, validation_percent=5, validation_seed=42,
        cost_denominators=[20, 100], VLM_weak_and_full_prices=[.05, .01], Human_full_cost=1.,
        alpha=0., transition_source='round0', enabled_matrices=['weak', 'full'],
        enabled_annotation_sources=['vlm_weak', 'vlm_full', 'human_full'], AI_full_to_weak='none',
        model='vit_b_16 pretrained', optimizer='adam', lr=3e-5, batch_size=32,
        epochs_per_round=50, recorded_rounds=list(range(6)), precision='float32',
        changed_arguments_vs_cost50=['cost_weak', 'output_dir'], scientific_core_unchanged=True,
        original_validation_initialization_training_and_resume_runner_reused=True,
        actual_query_cost_tests=2, round_checkpoint_and_RNG_resume_tested=True,
        unfinished_main_training='repeat_current_round', automatic_resubmission=False,
        integration=integration)
    (control / 'review_summary.json').write_text(encoded(report))
    print('ALL_TWELVE_OURS_COST_SWEEP_JOBS_AUDITED_PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'verify', 'audit'))
    parser.add_argument('--elapse')
    options = parser.parse_args()
    assert Path.home() == PROJECT.parents[1], 'Use the Bise account'
    control = PROJECT / CONTROL_REL
    control.mkdir(parents=True, exist_ok=True)
    with (control / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if options.phase == 'prepare':
            assert options.elapse, 'Choose the wall-time limit before preparing'
            prepare(options.elapse)
        elif options.phase == 'audit':
            audit()
        else:
            verify()
