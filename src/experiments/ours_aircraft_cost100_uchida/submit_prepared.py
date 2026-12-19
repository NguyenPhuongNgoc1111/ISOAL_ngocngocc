"""Submit only the three previously audited, unchanged Aircraft cost-1/100 jobs."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


PROJECT = Path('/home/pj25001010/ku50002098/ICIP_4/src')
CONTROL = PROJECT / 'result/B_100/control/validation_5pct_seed42/ours_aircraft_10pct_cost_1_100_seed012_60h_uchida'
RECEIPT = CONTROL / 'submission_receipt.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(record):
    temporary = RECEIPT.with_suffix('.submission_tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(record, indent=2, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(RECEIPT)


def verify(record):
    if Path.home() != PROJECT.parents[1] or Path(__file__).resolve().parents[2] != PROJECT:
        raise ValueError('This submission is authorized only on the Uchida account')
    if record['status'] not in ('PREPARED_NOT_SUBMITTED', 'SUBMITTING', 'SUBMITTED'):
        raise ValueError('Reconcile the previous submission before proceeding')
    jobs = record['jobs']
    if len(jobs) != 3 or {j['training_seed'] for j in jobs} != {0, 1, 2}:
        raise ValueError('Expected exactly the three reviewed training seeds')
    for filename in ('cpu_integration_audit.json', 'independent_review_20261129.json'):
        audit = json.loads((CONTROL / filename).read_text())
        if audit['status'] != 'PASS' or audit['source_snapshot'] != record['source_snapshot']:
            raise ValueError('The exact prepared source has not passed both audits')
    sys.path.insert(0, str(Path(record['source_snapshot']) / 'experiments/ours_aircraft_cost100_uchida'))
    import cost100_protocol
    expected_keys = set()
    for job in jobs:
        seed = job['training_seed']
        key = 'aircraft/10/cost1over100/seed%d/w_T' % seed
        expected_keys.add(key)
        if (job['key'] != key or job['job_name'] != 'uc100a%d_4g' % seed
                or job['account'] != 'genkai-uchida'
                or (job['queue'], job['node'], job['gpus'], job['elapse']) != ('b-batch', 1, 4, '60:00:00')):
            raise ValueError('A prepared job is outside the authorized scope')
        if sha(job['job_path']) != job['job_sha256'] or sha(job['plan_path']) != job['plan_sha256']:
            raise ValueError('An approved job or plan changed')
        plan = json.loads(Path(job['plan_path']).read_text())
        cost100_protocol.verify_plan(plan)
        if job['args'] != plan['variants']['w_T']['args'] or job['output_dir'] != plan['variants']['w_T']['output_dir']:
            raise ValueError('Receipt arguments or output differ from the reviewed plan')
        subprocess.run(['bash', '-n', job['job_path']], check=True)
        subprocess.run(['sha256sum', '--check', '--quiet', job['checksums']], check=True)
        previous = record['submitted_jobs'].get(key)
        if previous and (previous.get('status') != 'submitted' or not re.fullmatch(r'\d+', str(previous.get('job_id', '')))):
            raise ValueError('An earlier attempt requires reconciliation; refusing to retry')
    if not set(record['submitted_jobs']) <= expected_keys:
        raise ValueError('Unexpected submission entries')
    print('VERIFIED_EXACT_THREE_REVIEWED_COST100_JOBS', flush=True)


def submit(record):
    environment = {k:v for k,v in os.environ.items()
                   if k not in ('PYTHONPATH', 'PYTHONNOUSERSITE', 'PYTHONUSERBASE', 'PYTHONHOME')}
    for job in sorted(record['jobs'], key=lambda j:j['training_seed']):
        old = record['submitted_jobs'].get(job['key'])
        if old:
            print('ALREADY_SUBMITTED', job['key'], old['job_id'], flush=True)
            continue
        listing = subprocess.run(['pjstat', '-E'], env=environment, capture_output=True, text=True, check=True).stdout
        if any(len(parts := line.split()) > 1 and parts[1] == job['job_name'] for line in listing.splitlines()):
            raise ValueError('The same job is already queued or running; reconcile it before submitting')
        output = Path(job['output_dir'])
        if output.exists() and any(output.iterdir()):
            raise ValueError('Unrecorded output exists; refusing to launch a duplicate run')
        attempt = dict(status='submitting', attempted_at=now(), job_sha256=job['job_sha256'])
        record['submitted_jobs'][job['key']] = attempt
        record.update(status='SUBMITTING', submission_authorization='User explicitly requested submitting these three reviewed jobs',
                      submission_driver=str(Path(__file__).resolve()), submission_driver_sha256=sha(__file__))
        save(record)
        try:
            result = subprocess.run(['pjsub', job['job_path']], env=environment,
                                    capture_output=True, text=True, timeout=45)
        except BaseException as exc:
            attempt.update(status='needs_reconciliation', error=repr(exc))
            save(record)
            raise
        attempt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r'Job\s+(\d+)\s+submitted', result.stdout + result.stderr, re.I)
        if result.returncode or not match:
            attempt['status'] = 'needs_reconciliation'
            save(record)
            raise RuntimeError('Submission was not confirmed: ' + result.stdout + result.stderr)
        attempt.update(status='submitted', job_id=match.group(1))
        record['submitted_count'] = sum(v.get('status') == 'submitted' for v in record['submitted_jobs'].values())
        save(record)
        print('SUBMITTED', job['key'], attempt['job_id'], flush=True)
    record.update(status='SUBMITTED', submitted_count=3, submission_completed_at=now())
    save(record)
    print('THREE_COST100_JOBS_SUBMITTED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit', action='store_true', help='Submit the user-authorized jobs after verification')
    args = parser.parse_args()
    with (CONTROL / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = json.loads(RECEIPT.read_text())
        verify(record)
        if args.submit:
            submit(record)
