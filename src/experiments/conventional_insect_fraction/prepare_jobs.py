"""Prepare and audit 42 Insect R0=3%/5% conventional jobs; never submit jobs."""
import argparse
import concurrent.futures
import copy
import csv
import datetime
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
PROJECT = Path('/home/pj25000145/ku50002315/ICIP_4/src')
CONTROL = PROJECT / 'result/B_100/control/validation_5pct_seed42/conventional_insect_3_5pct_seed012_bbatch5h_20261203'
OLD = PROJECT / 'result/B_100/control/conventional_bbatch_3h_20261201'
REFERENCES = PROJECT / 'result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr'
STRATEGIES = ('entropy', 'albl', 'coreset', 'least_confidence', 'margin', 'badge', 'random')
SEEDS = (0, 1, 2)
PERCENTS = (3, 5)
QUOTAS = {3: 3694, 5: 6101}
PACKAGE = 'experiments/conventional_insect_fraction/'


def now():
    return datetime.datetime.now(ZoneInfo('Asia/Tokyo')).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return json.dumps(value, indent=2, sort_keys=True) + '\n'


def put(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode()
    if path.exists():
        assert path.read_bytes() == data, 'Different prepared artifact: ' + str(path)
    else:
        path.write_bytes(data)


def atomic(path, value):
    path = Path(path)
    temp = path.with_suffix('.atomic_tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def clean_env():
    env = {k: v for k, v in os.environ.items()
           if k not in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONNOUSERSITE', 'PYTHONUSERBASE')}
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1',
               CUDA_VISIBLE_DEVICES='')
    return env


def load_protocol(source):
    sys.path[:0] = [str(Path(source) / PACKAGE), str(source)]
    import conventional_protocol
    return conventional_protocol


def prepare():
    assert not (CONTROL / 'submission_receipt.json').exists(), 'Inspect an earlier submission before preparing again'
    old = json.loads((OLD / 'preparation_receipt.json').read_text())
    templates = [j for j in old['jobs'] if j['dataset'] == 'insect_mini']
    assert len(templates) == 21
    sample = json.loads(Path(templates[0]['profile_path']).read_text())
    previous_source = Path(sample['reference_source'])
    reference = json.loads((REFERENCES / 'plans/insect_mini/r3/seed0/paired_plan.json').read_text())
    assert reference['initial_count'] == 3694 and reference['pool_count'] == 119924
    contents = {}
    for name, digest in reference['snapshot_sha256'].items():
        p = Path(reference['snapshot_root']) / name
        assert sha(p) == digest
        contents[name] = p.read_bytes()
    original_protocol = json.loads(Path(sample['reference_plan']).read_text())
    for name, digest in original_protocol['baseline_code_sha256'].items():
        p = previous_source / name
        assert sha(p) == digest
        contents[name] = p.read_bytes()
    for name in ('experiments/__init__.py', 'experiments/conventional/__init__.py'):
        contents[name] = (previous_source / name).read_bytes()
    contents[PACKAGE + '__init__.py'] = b''
    contents[PACKAGE + 'conventional_protocol.py'] = (HERE / 'conventional_protocol.py').read_bytes()
    lazy_path = previous_source / sample['protocol_module'].replace('conventional_protocol.py', 'lazy_loader.py')
    assert sha(lazy_path) == 'de5ff216deb06352e12751cd9f79bdeb6b667c6371df8192f12730519e7272e8'
    contents[PACKAGE + 'lazy_loader.py'] = lazy_path.read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    identifier = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    source = CONTROL / 'code' / identifier / 'src'
    for name, data in contents.items():
        put(source / name, data)
    protocol = load_protocol(source)
    assert protocol.DATA['insect_mini']['quotas'] == QUOTAS and len(protocol.scope()) == 42
    extension = Path(old['extension_source'])
    extension_hashes = old['extension_sha256']
    for path, digest in extension_hashes.items():
        assert sha(path) == digest
    # The full-GPU trainer, optimizer/epoch recovery and query implementation
    # are exactly the same files used by the completed R0=10% campaign.
    jobs, checked = [], {}
    for percent, strategy in itertools.product(PERCENTS, STRATEGIES):
        for seed in SEEDS:
            prior = next(j for j in templates if j['strategy'] == strategy and j['training_seed'] == seed)
            assert sha(prior['profile_path']) == prior['profile_sha256']
            profile = json.loads(Path(prior['profile_path']).read_text())
            old_plan = json.loads(Path(profile['reference_plan']).read_text())
            reference_path = REFERENCES / f'plans/insect_mini/r{percent}/seed{seed}/paired_plan.json'
            ref = json.loads(reference_path.read_text())
            assert ref['snapshot_sha256'] == reference['snapshot_sha256']
            assert ref['environment'] == profile['environment']
            assert ref['core_code_sha256'] == old_plan['core_code_sha256']
            assert ref['split_plan_path'] != '' and ref['initial_count'] == QUOTAS[percent]
            folder = CONTROL / 'jobs' / f'r{percent}' / strategy / f'seed{seed}'
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'reference_execution').mkdir(exist_ok=True)
            plan_path = folder / 'plan.json'
            plan = copy.deepcopy(old_plan)
            evidence = dict(ref['input_sha256'])
            for p in (reference_path, Path(ref['split_plan_path']), Path(old_plan['test_full']), Path(old_plan['test_weak'])):
                evidence[str(p)] = sha(p)
            plan.update(project_root=str(PROJECT), snapshot_root=str(source), snapshot_sha256=hashes,
                        source_reference_plan=str(reference_path), split_plan_path=ref['split_plan_path'],
                        source_full=ref['source_labels']['full'], source_weak=ref['source_labels']['weak_gt'],
                        initial_path=ref['initial_path'], initial_sha256=ref['initial_sha256'],
                        initial_percent=percent, initial_count=QUOTAS[percent], per_class_counts=ref['per_class_counts'],
                        environment=ref['environment'], core_code_sha256=ref['core_code_sha256'],
                        queue='b-batch', gpus=1, elapse='05:00:00', input_sha256=evidence,
                        job_control=str(folder / 'reference_execution'), plan_path=str(plan_path),
                        output_dir=str(protocol.output_path('insect_mini', percent, strategy, seed)),
                        resume_policy=dict(checkpoint_boundary='epoch', round_checkpoint=True,
                                           optimizer_and_best_weights=True, RNG_and_loader_generator=True,
                                           acquisition_cache=True, automatic_resubmission=False))
            plan['args'] = protocol.expected_args(plan)
            assert {k: v for k, v in plan['args'].items() if k != 'output_dir'} == {k: v for k, v in profile['args'].items() if k != 'output_dir'}
            protocol.verify_plan(plan, checked)
            output = Path(plan['output_dir'])
            assert not output.exists() or not any(output.iterdir()), 'Existing fraction output: ' + str(output)
            put(plan_path, encoded(plan))
            profile.pop('execution_relocation', None)
            profile.update(project_root=str(PROJECT), reference_source=str(source), reference_plan=str(plan_path),
                           protocol_module=PACKAGE + 'conventional_protocol.py',
                           args=plan['args'], initial_path=ref['initial_path'], output_dir=str(output),
                           job_control=str(folder), initial_fraction_percent=percent,
                           reference_R0_10pct_profile=prior['profile_path'],
                           changed_from_R0_10pct=['initial_fraction', 'initial_indices', 'initial_count', 'output_paths'],
                           scientific_settings_unchanged=False)
            checks = {str(source / name): digest for name, digest in hashes.items()}
            checks.update(extension_hashes)
            checks.update(evidence)
            checks[str(plan_path)] = sha(plan_path)
            profile['sha256'] = checks
            profile_path = folder / 'profile.json'
            put(profile_path, encoded(profile))
            short = dict(entropy='en', albl='ab', coreset='co', least_confidence='lc', margin='ma', badge='bd', random='ra')[strategy]
            name = f'c{percent}i_{short}{seed}'
            script = folder / 'job.sh'
            lines = ['#!/bin/bash', '#PJM -N ' + name, '#PJM -L rscgrp=b-batch', '#PJM -L gpu=1',
                     '#PJM -L elapse=05:00:00', '#PJM -j', '#PJM -o ' + str(folder / 'job.out'), '',
                     'set -eo pipefail', 'cd ' + shlex.quote(str(PROJECT)),
                     'export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1',
                     'unset PYTHONNOUSERSITE PYTHONHOME PYTHONPATH PYTHONUSERBASE', 'export HF_HUB_OFFLINE=1',
                     'if type module >/dev/null 2>&1; then module load cuda; fi',
                     'sha256sum --check --quiet ' + shlex.quote(str(folder / 'inputs.sha256'))]
            for phase in ('gpu-check', 'train'):
                lines.append(('exec ' if phase == 'train' else '') + shlex.join([
                    old['runtime_python'], '-u', str(extension / 'train.py'),
                    '--profile', str(profile_path), '--phase', phase]))
            put(script, '\n'.join(lines) + '\n')
            script.chmod(0o755)
            all_checks = dict(checks, **{str(profile_path): sha(profile_path), str(script): sha(script)})
            put(folder / 'inputs.sha256', ''.join(digest + '  ' + p + '\n' for p, digest in sorted(all_checks.items())))
            subprocess.run(['bash', '-n', str(script)], check=True)
            jobs.append(dict(key=f'insect_mini/{percent}/conventional/{strategy}/seed{seed}', dataset='insect_mini',
                             strategy=strategy, training_seed=seed, percent=percent, variant='human_full_only',
                             account='genkai-bise', args=plan['args'], output_dir=str(output), control=str(folder),
                             job_name=name, job_path=str(script), job_sha256=sha(script), profile_path=str(profile_path),
                             profile_sha256=sha(profile_path), plan_path=str(plan_path), plan_sha256=sha(plan_path),
                             checksums=str(folder / 'inputs.sha256'), queue='b-batch', gpus=1, elapse='05:00:00',
                             initial_count=QUOTAS[percent], initial_sha256=ref['initial_sha256'], runtime_python=old['runtime_python'],
                             source_job_id=None, source_reference_plan=str(reference_path), resume_boundary='epoch'))
    assert len(jobs) == len({j['output_dir'] for j in jobs}) == 42
    assert len({j['initial_sha256'] for j in jobs}) == 2
    result = dict(status='PREPARED_NOT_SUBMITTED', account='genkai-bise', project=str(PROJECT),
                  authorization='User requested creating conventional jobs for Insect-mini R0=3%/5%, matched to Ours, 5h/job. Seven methods, seeds 0/1/2, Bise one GPU/job, epoch resume. Preparation only; submission requires a separate instruction.',
                  prepared_at=now(), jobs=jobs, submitted_jobs={}, submitted_count=0,
                  source_snapshot=str(source), extension_source=str(extension), extension_sha256=extension_hashes,
                  runtime_python=old['runtime_python'], expected_job_count=42,
                  resources=dict(queue='b-batch', gpus_per_job=1, elapse='05:00:00'),
                  R0_full_samples=QUOTAS, validation_samples=6376, AL_pool=119924, test_samples=25260,
                  original_R0_10pct_outputs_untouched=True, old_reference_retained=True,
                  epoch_resume=True, automatic_resubmission=False)
    atomic(CONTROL / 'preparation_receipt.json', result)
    print('PREPARED_42_INSECT_FRACTION_JOBS', QUOTAS, flush=True)
    def preflight(job):
        p = subprocess.run([result['runtime_python'], str(extension / 'train.py'), '--profile', job['profile_path'], '--phase', 'preflight'],
                           cwd=PROJECT, env=clean_env(), capture_output=True, text=True, timeout=150)
        (Path(job['control']) / 'preflight.log').write_text(p.stdout + p.stderr)
        assert p.returncode == 0 and 'CONVENTIONAL_BBATCH_3H_PREFLIGHT_PASS' in p.stdout, (job['key'], p.stdout, p.stderr)
        return dict(key=job['key'], status='PASS')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        checks = []
        for future in concurrent.futures.as_completed([pool.submit(preflight, j) for j in jobs]):
            checks.append(future.result())
            if len(checks) % 3 == 0:
                print('PREFLIGHT_PROGRESS', len(checks), '/42', flush=True)
    atomic(CONTROL / 'preflight_receipt.json', dict(status='PASS', count=42, checks=checks, checked_at=now()))
    print('ALL_42_INSECT_FRACTION_PREFLIGHT_PASS', flush=True)


def audit():
    r = json.loads((CONTROL / 'preparation_receipt.json').read_text())
    assert json.loads((CONTROL / 'preflight_receipt.json').read_text())['count'] == 42
    protocol = load_protocol(r['source_snapshot'])
    import ast
    import inspect
    import numpy as np
    rejected = 0
    initial_hashes = {p: set() for p in PERCENTS}
    for j in r['jobs']:
        plan = json.loads(Path(j['plan_path']).read_text())
        protocol.verify_plan(plan)
        assert len(np.load(plan['initial_path'], allow_pickle=False)) == QUOTAS[j['percent']]
        initial_hashes[j['percent']].add(plan['initial_sha256'])
        for wrong in ((5 if j['percent'] == 3 else 3), 10):
            changed = copy.deepcopy(plan)
            changed['initial_percent'] = wrong
            try:
                protocol.verify_plan(changed)
            except ValueError:
                rejected += 1
            else:
                raise AssertionError('A mismatched R0 percentage was accepted')
        subprocess.run(['bash', '-n', j['job_path']], check=True)
        subprocess.run(['sha256sum', '--check', '--quiet', j['checksums']], check=True)
    assert rejected == 84 and all(len(v) == 1 for v in initial_hashes.values())
    from lazy_loader import audit_inputs
    native = {}
    for percent in PERCENTS:
        first = next(j for j in r['jobs'] if j['percent'] == percent)
        native[percent] = audit_inputs(json.loads(Path(first['plan_path']).read_text()))
        assert native[percent]['status'] == 'PASS'
        print('NATIVE_LOADER_AUDIT_PASS', percent, flush=True)
    env = clean_env()
    env['ICIP4_BASELINE_SOURCE'] = r['source_snapshot']
    p = subprocess.run([r['runtime_python'], str(Path(r['extension_source']) / 'test_epoch_resume.py')],
                       cwd=PROJECT, env=env, capture_output=True, text=True, timeout=180)
    log = p.stdout + p.stderr
    (CONTROL / 'epoch_resume_tests.log').write_text(log)
    assert p.returncode == 0 and 'Ran 2 tests' in log and '\nOK' in log, log
    # These functions must remain exactly the audited single-GPU baseline operations.
    previous = ast.parse((PROJECT / 'experiments/conventional_mammal_3pct/conventional_protocol.py').read_text())
    unchanged = ('expected_args', 'cli_args', 'adapt_fraction_count', 'choose_resume')
    for name in unchanged:
        prior = next(node for node in previous.body if isinstance(node, ast.FunctionDef) and node.name == name)
        current = ast.parse(inspect.getsource(getattr(protocol, name))).body[0]
        assert ast.dump(prior) == ast.dump(current), name
    report = dict(status='PASS', checked_at=now(), production_preflights=42,
                  mismatched_R0_rejected=rejected, actual_native_loader_and_augmentation=native,
                  shared_Ours_initial_counts=QUOTAS, shared_Ours_initial_hashes={k: list(v)[0] for k,v in initial_hashes.items()},
                  unchanged_training_functions=list(unchanged),
                  all_seven_queries_epoch_and_round0_resume_match_original=True,
                  epoch_resume_tests=2, baseline_acquisition_and_training_bytes_unchanged=True,
                  single_GPU_trainer_and_epoch_resume_bytes_unchanged=True,
                  resumed_optimizer_RNG_and_query_state=True, jobs_submitted=0)
    atomic(CONTROL / 'audit_receipt.json', report)
    review = dict(status='PREPARED_AND_AUDITED_NOT_SUBMITTED', dataset='insect_mini',
        methods=dict(entropy='Entropy', albl='ALBL', coreset='Coreset', least_confidence='MaxConf',
                     margin='Margin', badge='BADGE', random='Random'), training_seeds=list(SEEDS),
        initial_percent=list(PERCENTS), initial_human_full=QUOTAS,
        initial_selection_seed=17, validation_percent_per_full_class=5, validation_seed=42,
        AL_pool=119924, validation_count=6376, test_count=25260, full_classes=190, weak_classes=17,
        budget_per_round=100, human_full_cost=1,
        human_full_counts_by_round={p: [n+100*i for i in range(6)] for p,n in QUOTAS.items()},
        label_sources=['Human-Full ground truth'], model='vit_b_16 pretrained', optimizer='adam',
        lr=3e-5, batch_size=32, epochs_per_round=50, precision='float32',
        reset_pretrained_each_round=True, resources=r['resources'], epoch_resume=True,
        automatic_resubmission=False, planned_job_count=42, submitted_job_count=0,
        same_as_Ours=['initial_indices', 'validation_split', 'test_split', 'backbone', 'optimizer',
                      'learning_rate', 'batch_size', 'epochs', 'training_seeds', 'B_per_round'],
        comparison_note='Conventional methods retain their Human-Full-only objective; Ours uses weak/full supervision. Ours reserves four GPUs for parallel auxiliary VCR fits while its main training remains one GPU and batch size 32.',
        audit=report)
    atomic(CONTROL / 'review.json', review)
    with (CONTROL / 'prepared_jobs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('R0_percent', 'strategy', 'seed', 'initial_human_full', 'elapse', 'job_script', 'output_dir'))
        for j in r['jobs']:
            writer.writerow((j['percent'], j['strategy'], j['training_seed'], j['initial_count'],
                             j['elapse'], j['job_path'], j['output_dir']))
    print('ALL_42_INSECT_INPUTS_AND_QUERY_RESUME_AUDIT_PASS_NOT_SUBMITTED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'audit'))
    args = parser.parse_args()
    assert Path.home() == PROJECT.parents[1], 'Run under the Bise account'
    CONTROL.mkdir(parents=True, exist_ok=True)
    with (CONTROL / 'management.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'prepare': prepare, 'audit': audit}[args.phase]()
