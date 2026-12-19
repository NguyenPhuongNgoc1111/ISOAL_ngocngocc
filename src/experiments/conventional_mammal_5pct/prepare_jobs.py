"""Prepare and audit Mammal R0=5% conventional jobs for review; submit only as an explicit phase."""
import argparse
import collections
import concurrent.futures
import copy
import csv
import datetime
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
PROJECT = Path('/home/pj25000145/ku50002315/ICIP_4/src')
CONTROL = PROJECT / 'result/B_100/control/validation_5pct_seed42/conventional_mammal_5pct_seed012_bbatch3h_20261203'
OLD = PROJECT / 'result/B_100/control/conventional_bbatch_3h_20261201'
REFERENCES = PROJECT / 'result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr'
STRATEGIES = ('entropy', 'albl', 'coreset', 'least_confidence', 'margin', 'badge', 'random')
SEEDS = (0, 1, 2)
PACKAGE = 'experiments/conventional_mammal_5pct/'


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
           if k not in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONNOUSERSITE')}
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', HF_HUB_OFFLINE='1')
    return env


def native_env():
    return {k: v for k, v in os.environ.items()
            if k not in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONNOUSERSITE', 'PYTHONUSERBASE')}


def queue():
    p = subprocess.run(['pjstat', '-v'], env=native_env(), capture_output=True,
                       text=True, check=True, timeout=35)
    return {w[0]: dict(name=w[1], state=w[3], line=line)
            for line in p.stdout.splitlines() if len(w := line.split()) > 3 and w[0].isdigit()}


def load_protocol(source):
    sys.path[:0] = [str(Path(source) / PACKAGE), str(source)]
    import conventional_protocol
    return conventional_protocol


def prepare():
    assert not (CONTROL / 'submission_receipt.json').exists(), 'Inspect an earlier submission before preparing again'
    old = json.loads((OLD / 'preparation_receipt.json').read_text())
    templates = [j for j in old['jobs'] if j['dataset'] == 'mammal']
    assert len(templates) == 21
    sample = json.loads(Path(templates[0]['profile_path']).read_text())
    previous_source = Path(sample['reference_source'])
    reference = json.loads((REFERENCES / 'plans/mammal/r5/seed0/paired_plan.json').read_text())
    assert reference['initial_count'] == 3436 and reference['pool_count'] == 65442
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
    assert protocol.DATA['mammal']['initial'] == 3436 and len(protocol.scope()) == 21
    original_extension = Path(old['extension_source'])
    for path, digest in old['extension_sha256'].items():
        assert sha(path) == digest
    extension_contents = {name: (original_extension / name).read_bytes()
                          for name in ('train.py', 'epoch_resume.py', 'test_epoch_resume.py')}
    original_trainer = extension_contents['train.py'].decode()
    before, after = "'mammal': '05:00:00'", "'mammal': '03:00:00'"
    assert original_trainer.count(before) == 1, 'Review the full-GPU resource validator'
    limited_trainer = original_trainer.replace(before, after, 1)
    assert limited_trainer.replace(after, before, 1) == original_trainer
    extension_contents['train.py'] = limited_trainer.encode()
    extension_id = hashlib.sha256(json.dumps(
        {name: hashlib.sha256(data).hexdigest() for name, data in extension_contents.items()},
        sort_keys=True).encode()).hexdigest()[:16]
    extension = CONTROL / 'trainer' / extension_id
    for name, data in extension_contents.items():
        put(extension / name, data)
    extension_hashes = {str(extension / name): sha(extension / name) for name in extension_contents}
    # The private wrapper changes only Mammal's accepted wall-time limit.
    # Acquisition, training and epoch recovery retain their original bytes.
    jobs, checked = [], {}
    for strategy in STRATEGIES:
        for seed in SEEDS:
            prior = next(j for j in templates if j['strategy'] == strategy and j['training_seed'] == seed)
            assert sha(prior['profile_path']) == prior['profile_sha256']
            profile = json.loads(Path(prior['profile_path']).read_text())
            old_plan = json.loads(Path(profile['reference_plan']).read_text())
            reference_path = REFERENCES / f'plans/mammal/r5/seed{seed}/paired_plan.json'
            ref = json.loads(reference_path.read_text())
            assert ref['snapshot_sha256'] == reference['snapshot_sha256']
            assert ref['environment'] == profile['environment']
            assert ref['core_code_sha256'] == old_plan['core_code_sha256']
            assert ref['split_plan_path'] != '' and ref['initial_count'] == 3436
            folder = CONTROL / 'jobs' / strategy / f'seed{seed}'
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
                        initial_percent=5, initial_count=3436, per_class_counts=ref['per_class_counts'],
                        environment=ref['environment'], core_code_sha256=ref['core_code_sha256'],
                        queue='b-batch', gpus=1, elapse='03:00:00', input_sha256=evidence,
                        job_control=str(folder / 'reference_execution'), plan_path=str(plan_path),
                        output_dir=str(protocol.output_path('mammal', strategy, seed)),
                        resume_policy=dict(checkpoint_boundary='epoch', round_checkpoint=True,
                                           optimizer_and_best_weights=True, RNG_and_loader_generator=True,
                                           acquisition_cache=True, automatic_resubmission=False))
            plan['args'] = protocol.expected_args(plan)
            assert {k: v for k, v in plan['args'].items() if k != 'output_dir'} == {k: v for k, v in profile['args'].items() if k != 'output_dir'}
            protocol.verify_plan(plan, checked)
            output = Path(plan['output_dir'])
            assert not output.exists() or not any(output.iterdir()), 'Existing R0=5% output: ' + str(output)
            put(plan_path, encoded(plan))
            profile.pop('execution_relocation', None)
            profile.update(project_root=str(PROJECT), reference_source=str(source), reference_plan=str(plan_path),
                           protocol_module=PACKAGE + 'conventional_protocol.py',
                           args=plan['args'], initial_path=ref['initial_path'], output_dir=str(output),
                           resources=dict(queue='b-batch', gpus=1, elapse='03:00:00'),
                           job_control=str(folder), initial_fraction_percent=5,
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
            name = f'c5m_{short}{seed}'
            script = folder / 'job.sh'
            lines = ['#!/bin/bash', '#PJM -N ' + name, '#PJM -L rscgrp=b-batch', '#PJM -L gpu=1',
                     '#PJM -L elapse=03:00:00', '#PJM -j', '#PJM -o ' + str(folder / 'job.out'), '',
                     'set -eo pipefail', 'cd ' + shlex.quote(str(PROJECT)),
                     'export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1',
                     'unset PYTHONNOUSERSITE PYTHONHOME PYTHONPATH', 'export HF_HUB_OFFLINE=1',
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
            jobs.append(dict(key=f'mammal/5/conventional/{strategy}/seed{seed}', dataset='mammal',
                             strategy=strategy, training_seed=seed, percent=5, variant='human_full_only',
                             account='genkai-bise', args=plan['args'], output_dir=str(output), control=str(folder),
                             job_name=name, job_path=str(script), job_sha256=sha(script), profile_path=str(profile_path),
                             profile_sha256=sha(profile_path), plan_path=str(plan_path), plan_sha256=sha(plan_path),
                             checksums=str(folder / 'inputs.sha256'), queue='b-batch', gpus=1, elapse='03:00:00',
                             initial_count=3436, initial_sha256=ref['initial_sha256'], runtime_python=old['runtime_python'],
                             source_job_id=None, source_reference_plan=str(reference_path), resume_boundary='epoch'))
    assert len(jobs) == len({j['output_dir'] for j in jobs}) == 21
    assert len({j['initial_sha256'] for j in jobs}) == 1
    result = dict(status='PREPARED_NOT_SUBMITTED', account='genkai-bise', project=str(PROJECT),
                  authorization='User requested preparation for review: seven Mammal conventional methods, R0=5%, seeds 0/1/2, and explicitly changed the limit to 3h/job. Bise one GPU/job, with resume. Submission requires a subsequent explicit instruction.',
                  prepared_at=now(), jobs=jobs, submitted_jobs={}, submitted_count=0,
                  source_snapshot=str(source), extension_source=str(extension), extension_sha256=extension_hashes,
                  extension_origin=str(original_extension),
                  private_trainer_changes={'LIMITS.mammal': ['05:00:00', '03:00:00'],
                                           'training_and_resume_code_unchanged': True},
                  runtime_python=old['runtime_python'], expected_job_count=21,
                  resources=dict(queue='b-batch', gpus_per_job=1, elapse='03:00:00'),
                  R0_full_samples=3436, validation_samples=3475, AL_pool=65442, test_samples=2460,
                  original_R0_3pct_outputs_untouched=True,
                  original_R0_10pct_outputs_untouched=True, old_reference_retained=True,
                  epoch_resume=True, automatic_resubmission=False)
    atomic(CONTROL / 'preparation_receipt.json', result)
    print('PREPARED_21_MAMMAL_R05_JOBS', 'initial=3436', flush=True)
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
                print('PREFLIGHT_PROGRESS', len(checks), '/21', flush=True)
    atomic(CONTROL / 'preflight_receipt.json', dict(status='PASS', count=21, checks=checks, checked_at=now()))
    print('ALL_21_MAMMAL_R05_PREFLIGHT_PASS', flush=True)


def audit():
    r = json.loads((CONTROL / 'preparation_receipt.json').read_text())
    assert json.loads((CONTROL / 'preflight_receipt.json').read_text())['count'] == 21
    protocol = load_protocol(r['source_snapshot'])
    import numpy as np
    for j in r['jobs']:
        plan = json.loads(Path(j['plan_path']).read_text())
        protocol.verify_plan(plan)
        assert len(np.load(plan['initial_path'], allow_pickle=False)) == 3436
        for wrong_percent in (3, 10):
            changed = copy.deepcopy(plan)
            changed['initial_percent'] = wrong_percent
            try:
                protocol.verify_plan(changed)
            except ValueError:
                pass
            else:
                raise AssertionError(f'R0={wrong_percent}% was accepted by the new protocol')
    from lazy_loader import audit_inputs
    first = json.loads(Path(r['jobs'][0]['plan_path']).read_text())
    native = audit_inputs(first)
    assert native['status'] == 'PASS'
    env = clean_env()
    env['ICIP4_BASELINE_SOURCE'] = r['source_snapshot']
    p = subprocess.run([r['runtime_python'], str(Path(r['extension_source']) / 'test_epoch_resume.py')],
                       cwd=PROJECT, env=env, capture_output=True, text=True, timeout=180)
    log = p.stdout + p.stderr
    (CONTROL / 'epoch_resume_tests.log').write_text(log)
    assert p.returncode == 0 and 'Ran 2 tests' in log and '\nOK' in log, log
    report = dict(status='PASS', checked_at=now(), production_preflights=21,
                  wrong_R0_3pct_rejected=21, wrong_R0_10pct_rejected=21,
                  actual_native_loader_and_augmentation=native,
                  shared_Ours_5pct_initial_count=3436, same_initial_indices_all_21=True,
                  all_seven_queries_epoch_and_round0_resume_match_original=True,
                  epoch_resume_tests=2, baseline_acquisition_and_training_bytes_unchanged=True,
                  private_trainer_resource_limit_only_changed=True, epoch_resume_bytes_unchanged=True,
                  resumed_optimizer_RNG_and_query_state=True)
    atomic(CONTROL / 'audit_receipt.json', report)
    print('R05_NATIVE_INPUTS_AND_ALL_SEVEN_QUERY_RESUME_AUDIT_PASS', flush=True)


def submit():
    prep = json.loads((CONTROL / 'preparation_receipt.json').read_text())
    audit_result = json.loads((CONTROL / 'audit_receipt.json').read_text())
    assert audit_result['status'] == 'PASS' and audit_result['production_preflights'] == 21
    path = CONTROL / 'submission_receipt.json'
    r = json.loads(path.read_text()) if path.exists() else dict(prep, status='SUBMITTING', started_at=now())
    active = queue()
    for j in prep['jobs']:
        previous = r['submitted_jobs'].get(j['key'])
        if previous:
            assert previous['status'] == 'submitted', 'Reconcile previous uncertain submission'
            continue
        assert not any(x['name'] == j['job_name'] for x in active.values())
        assert sha(j['job_path']) == j['job_sha256'] and sha(j['profile_path']) == j['profile_sha256']
        assert sha(j['plan_path']) == j['plan_sha256']
        out = Path(j['output_dir'])
        assert not out.exists() or not any(out.iterdir()), 'A new R0=5% output is already populated'
    for j in prep['jobs']:
        key = j['key']
        if key in r['submitted_jobs']:
            continue
        entry = dict(status='submitting', attempted_at=now())
        r['submitted_jobs'][key] = entry
        atomic(path, r)
        try:
            p = subprocess.run(['pjsub', j['job_path']], env=native_env(), capture_output=True, text=True, timeout=45)
        except subprocess.TimeoutExpired:
            entry['status'] = 'ambiguous_timeout'
            atomic(path, r)
            raise
        entry.update(returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
        match = re.search(r'Job\s+(\d+)\s+submitted', p.stdout + '\n' + p.stderr, re.I)
        if p.returncode or not match:
            entry['status'] = 'rejected' if p.returncode else 'ambiguous_response'
            atomic(path, r)
            raise RuntimeError(entry)
        entry.update(status='submitted', job_id=match.group(1), submitted_at=now())
        r['submitted_count'] = len(r['submitted_jobs'])
        atomic(path, r)
        print('SUBMITTED', r['submitted_count'], '/21', key, entry['job_id'], flush=True)
    active = queue()
    for j in prep['jobs']:
        entry = r['submitted_jobs'][j['key']]
        state = active.get(entry['job_id'])
        assert state and state['state'] in ('QUE', 'RUN')
        assert '0003:00:00' in state['line'] and 'b-batch' in state['line']
        entry['scheduler_at_verification'] = state
    assert r['submitted_count'] == 21
    r.update(status='ALL_21_SUBMITTED_AND_NATIVE_VERIFIED', checked_at=now())
    atomic(path, r)
    with (CONTROL / 'submitted_jobs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('strategy', 'seed', 'job_id', 'elapse', 'job_script', 'output_dir'))
        for j in prep['jobs']:
            writer.writerow((j['strategy'], j['training_seed'], r['submitted_jobs'][j['key']]['job_id'],
                             j['elapse'], j['job_path'], j['output_dir']))
    print('ALL_21_MAMMAL_R05_JOBS_NATIVE_VERIFIED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'audit', 'submit'))
    args = parser.parse_args()
    assert Path.home() == PROJECT.parents[1], 'Run under the Bise account'
    CONTROL.mkdir(parents=True, exist_ok=True)
    with (CONTROL / 'management.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'prepare': prepare, 'audit': audit, 'submit': submit}[args.phase]()
