"""Prepare and audit nine Mammal ISOAL/ICIP jobs without submitting them."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = Path('/home/pj25000145/ku50002315/ICIP_4/src')
REFERENCE_REL = Path('result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr')
CONTROL_REL = Path('result/B_100/control/validation_5pct_seed42/mammal_isoal_icip_5pct_seed012_bbatch4gpu_20261203')
PACKAGE = 'experiments/mammal_isoal_icip_5pct/'
OWN = ('matched_protocol.py', 'prepare_jobs.py', 'train.py', 'audit_prepared.py', 'test_methods.py')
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
    import matched_protocol
    return matched_protocol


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
    assert elapse == '%02d:00:00' % hours and 1 <= hours <= 120
    resources = dict(queue='b-batch', node=1, gpus=4, main_training_gpus=1, elapse=elapse)
    immutable(control / 'resources.json', encoded(resources))
    original = json.loads((PROJECT / REFERENCE_REL / 'submission_receipt.json').read_text())
    references = {}
    for seed in (0, 1, 2):
        job = next(j for j in original['jobs'] if j['dataset'] == 'mammal'
                   and j['percent'] == 5 and j['training_seed'] == seed and j['variant'] == 'w_T')
        assert sha(job['plan_path']) == job['plan_sha256']
        references[seed] = json.loads(Path(job['plan_path']).read_text())
    first = references[0]
    assert first['initial_count'] == 3436 and first['validation_count'] == 3475
    contents = {}
    for name, digest in first['snapshot_sha256'].items():
        path = Path(first['snapshot_root']) / name
        assert sha(path) == digest, name
        contents[name] = path.read_bytes()
    for reference in references.values():
        assert reference['snapshot_sha256'] == first['snapshot_sha256']
        assert reference['initial_sha256'] == first['initial_sha256']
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
    for configuration, spec in protocol.CONFIGS.items():
        for seed in (0, 1, 2):
            plan = protocol.build_plan(references[seed], configuration, source, hashes)
            protocol.verify_plan(plan)
            variant = spec['variant']
            args = plan['variants'][variant]['args']
            output = Path(args['output_dir'])
            assert not output.exists() or not any(output.iterdir()), 'Existing output: ' + str(output)
            plan_path = Path(plan['plan_path'])
            immutable(plan_path, encoded(plan))
            name = 'm5_%s%d' % (spec['short'], seed)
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
            jobs.append(dict(key=protocol.job_key('mammal', seed, configuration), dataset='mammal',
                configuration=configuration, percent=5, training_seed=seed, variant=variant,
                account='genkai-bise', source_job_id=None, args=args, output_dir=str(output),
                job_name=name, job_path=str(path), job_sha256=sha(path), control=str(folder),
                log_path=str(log), plan_path=str(plan_path), plan_sha256=sha(plan_path),
                checksums=str(checksum), **resources, resume_policy=plan['resume_policy']))
    assert len(jobs) == len({j['output_dir'] for j in jobs}) == 9
    assert {(j['dataset'], j['configuration'], j['training_seed']) for j in jobs} == protocol.scope()
    record = dict(status='PREPARED_NOT_SUBMITTED', account='genkai-bise', project=str(PROJECT),
        source_snapshot=str(source), runtime_script=str(runtime), runtime_python=str(PYTHON),
        expected_packages=EXPECTED_PACKAGES, resources=resources,
        jobs=jobs, submitted_jobs={}, submitted_count=0, automatic_resubmission=False,
        authorization='User explicitly requested submitting the analogous nine Mammal R0=5% ISOAL/ICIP jobs on Bise, seeds 0/1/2, 60h/job and one node/four GPUs, after validating the settings against Ours.',
        unchanged_scientific_core=True)
    immutable(control / 'submission_receipt.json', encoded(record))
    table = io.StringIO(newline='')
    fields = ['configuration', 'training_seed', 'variant', 'job_name', 'job_path', 'output_dir', 'elapse']
    writer = csv.DictWriter(table, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(jobs)
    immutable(control / 'job_summary.csv', table.getvalue())
    verify()
    print('PREPARED_EXACTLY_NINE_MAMMAL_ISOAL_ICIP_5PCT_JOBS_NOT_SUBMITTED', flush=True)


def verify():
    record = json.loads((PROJECT / CONTROL_REL / 'submission_receipt.json').read_text())
    protocol = load_protocol(record['source_snapshot'])
    jobs = record['jobs']
    assert len(jobs) == len({j['output_dir'] for j in jobs}) == 9
    assert {(j['dataset'], j['configuration'], j['training_seed']) for j in jobs} == protocol.scope()
    assert record['status'] == 'PREPARED_NOT_SUBMITTED' and record['submitted_count'] == 0
    for job in jobs:
        assert sha(job['job_path']) == job['job_sha256'] and sha(job['plan_path']) == job['plan_sha256']
        plan = json.loads(Path(job['plan_path']).read_text())
        protocol.verify_plan(plan)
        assert job['args'] == plan['variants'][job['variant']]['args']
        subprocess.run(['bash', '-n', job['job_path']], check=True)
        subprocess.run(['sha256sum', '--check', '--quiet', job['checksums']], check=True)
    print('VERIFIED_ALL_NINE_MAMMAL_ISOAL_ICIP_5PCT_JOBS', flush=True)
    return record


def audit():
    record = verify()
    env = clean_env()
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    control = PROJECT / CONTROL_REL
    source = Path(record['source_snapshot']) / PACKAGE
    for name, log in [('audit_prepared.py', 'cpu_integration_audit.log'), ('test_methods.py', 'method_tests.log')]:
        result = subprocess.run([str(PYTHON), '-u', str(source / name)], cwd=PROJECT,
                                env=env, capture_output=True, text=True, timeout=600)
        (control / log).write_text(result.stdout + result.stderr)
        print(result.stdout[-6000:], flush=True)
        assert result.returncode == 0, result.stdout + result.stderr
        if name == 'test_methods.py':
            assert 'Ran 3 tests' in result.stderr and '\nOK' in result.stderr
    integration = json.loads((control / 'cpu_integration_audit.json').read_text())
    assert integration['status'] == 'PASS' and integration['cli_checks'] == 9
    report = dict(status='PASS', source_snapshot=record['source_snapshot'],
        methods=['ISOAL', 'ICIP + T_weak', 'ICIP w/o T_weak'], training_seeds=[0, 1, 2],
        job_count=9, submitted_job_count=0, resources=record['resources'],
        dataset='mammal', B=100, R0_percent=5, R0_count=3436, selection_seed=17,
        validation_percent=5, validation_seed=42, validation_count=3475, AL_pool=65442, test_count=2460,
        full_classes=246, weak_classes=64, model='vit_b_16 pretrained', optimizer='adam', lr=3e-5,
        batch_size=32, epochs_per_round=50, recorded_rounds=list(range(6)), precision='float32',
        ICIP_cost_VLM_weak=.02, ISOAL_cost_Human_weak=.1, cost_Human_full=1.,
        transition_alpha=0., AI_full_disabled=True, T_full_disabled=True, AI_full_to_weak='none',
        same_initial_indices_and_validation_as_Ours=True, scientific_core_unchanged=True,
        method_equivalence_tests=3, exact_scores_weights_and_RNG_match_serial=True,
        VCR_cache_resume_tested=True, round_checkpoint_and_RNG_resume_tested=True,
        unfinished_main_training='repeat_current_round', automatic_resubmission=False,
        integration=integration)
    (control / 'review_summary.json').write_text(encoded(report))
    print('ALL_NINE_JOBS_AUDITED_AND_READY_FOR_REVIEW_NOT_SUBMITTED', flush=True)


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
