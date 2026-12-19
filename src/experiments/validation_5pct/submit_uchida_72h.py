"""Verify and submit only the 36 reviewed 72-hour Uchida configurations."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temporary = path.with_suffix('.atomic_tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def verify(control):
    bundle = json.loads((control / 'prepared_jobs.json').read_text())
    if Path.home() != Path('/home/pj25001010/ku50002098'):
        raise ValueError('Wrong account')
    scope = {(d, p, s, v) for d in ('mammal', 'insect_mini') for p in (3, 5, 10)
             for s in (0, 1, 2) for v in ('w_T', 'w_o_T')}
    if (len(bundle['jobs']) != 36 or
            {(j['dataset'], j['percent'], j['training_seed'], j['variant']) for j in bundle['jobs']} != scope):
        raise ValueError('Incorrect job scope')
    cpu = json.loads((control / 'cpu_audit.json').read_text())
    if cpu['status'] != 'PASS' or cpu['cli_configurations'] != 36 or len(cpu['integration_checks']) != 12:
        raise ValueError('The revised CPU audit has not passed')
    for name in ('cpu_audit_status.json', 'resume_tests_status.json'):
        if json.loads((control / name).read_text())['returncode']:
            raise ValueError(f'Required check failed: {name}')
    gpu = json.loads(Path(bundle['gpu_preflight']['result_path']).read_text())
    if (gpu['status'] != 'PASS' or len(gpu['gpus']) != 4 or
            not all(c['scores_exact'] and c['weights_exact'] and c['RNG_exact'] for c in gpu['checks'])):
        raise ValueError('GPU validation did not pass')
    for entry in bundle['plans']:
        if sha256(entry['path']) != entry['sha256'] or sha256(entry['source_path']) != entry['source_sha256']:
            raise ValueError('A reviewed plan changed')
        plan = json.loads(Path(entry['path']).read_text())
        original = json.loads(Path(entry['source_path']).read_text())
        if plan['elapse'] != '72:00:00':
            raise ValueError('Plan does not record the authorized 72-hour limit')
        for variant in plan['variants']:
            a, b = plan['variants'][variant]['args'], original['variants'][variant]['args']
            if {k for k in a if a[k] != b[k]} != {'output_dir'}:
                raise ValueError('Scientific settings differ from Bise')
        for relative, expected in plan['core_code_sha256'].items():
            if sha256(Path(plan['snapshot_root']) / relative) != expected:
                raise ValueError('Frozen scientific training code changed')
    for job in bundle['jobs']:
        if job['elapse'] != '72:00:00' or sha256(job['job_path']) != job['job_sha256']:
            raise ValueError('The job resource limit or script changed')
        text = Path(job['job_path']).read_text()
        for directive in ('#PJM -L rscgrp=b-batch\n', '#PJM -L node=1\n', '#PJM -L elapse=72:00:00\n'):
            if text.count(directive) != 1:
                raise ValueError('Incorrect scheduler resource directives')
        subprocess.run(['bash', '-n', job['job_path']], check=True)
        subprocess.run(['sha256sum', '--check', '--quiet', job['checksums']], check=True)
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit', action='store_true')
    options = parser.parse_args()
    control = Path.home() / 'ICIP_4/src/result/B_100/control/validation_5pct_seed42/uchida_mammal_insect_4gpu/revisions/72h'
    with (control / 'submit.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        bundle = verify(control)
        print('ALL_36_UCHIDA_72H_JOBS_VERIFIED', flush=True)
        if not options.submit:
            return
        path = control / 'submission_receipt.json'
        if path.is_file():
            record = json.loads(path.read_text())
        else:
            record = dict(status='submitting', account='ku50002098', project='pj25001010',
                          authorized_request='Submit Mammal and Insect jobs on Uchida; 72 hours each',
                          created_at=now(), jobs=bundle['jobs'], submitted_jobs={},
                          source_snapshot=bundle['source_snapshot'], control=str(control))
            save(path, record)
        env = os.environ.copy()
        for name in ('PYTHONNOUSERSITE', 'PYTHONPATH', 'PYTHONUSERBASE'):
            env.pop(name, None)
        for job in bundle['jobs']:
            key = job['key']
            previous = record['submitted_jobs'].get(key)
            if previous:
                if previous.get('status') == 'submitted' and previous.get('job_id'):
                    print('ALREADY_SUBMITTED', key, previous['job_id'], flush=True)
                    continue
                raise RuntimeError('Reconcile the earlier scheduler response before retrying')
            queue = subprocess.run(['pjstat'], capture_output=True, text=True, check=True, env=env).stdout
            prefix = job['job_name'][:10]
            if any(len(parts := line.split()) > 1 and parts[1] == prefix for line in queue.splitlines()):
                raise RuntimeError(f'An unrecorded matching job is already in the scheduler: {key}')
            output = Path(job['output_dir'])
            if output.exists() and any(output.iterdir()):
                raise ValueError(f'Refusing a fresh run over existing results: {output}')
            attempt = dict(status='submitting', attempted_at=now(), job_name=job['job_name'])
            record['submitted_jobs'][key] = attempt
            save(path, record)
            try:
                p = subprocess.run(['pjsub', job['job_path']], capture_output=True, text=True, env=env, timeout=60)
            except Exception as error:
                attempt.update(status='needs_reconciliation', error=str(error))
                save(path, record)
                raise
            attempt.update(returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
            match = re.search(r'Job\s+(\d+)\s+submitted', p.stdout + p.stderr, re.I)
            if p.returncode or not match:
                attempt['status'] = 'needs_reconciliation'
                save(path, record)
                raise RuntimeError(f'PJM rejected or did not confirm {key}: {p.stdout} {p.stderr}')
            attempt.update(status='submitted', job_id=match.group(1))
            save(path, record)
            print('SUBMITTED', key, attempt['job_id'], flush=True)
        record.update(status='all_36_submitted', submitted_count=len(record['submitted_jobs']), finished_at=now())
        save(path, record)
        print('ALL_36_UCHIDA_72H_JOBS_SUBMITTED', flush=True)


if __name__ == '__main__':
    main()
