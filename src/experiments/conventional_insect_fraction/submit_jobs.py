"""Submit only the 42 reviewed Insect jobs after explicit user authorization."""

import collections
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo

PROJECT = Path('/home/pj25000145/ku50002315/ICIP_4/src')
CONTROL = PROJECT / 'result/B_100/control/validation_5pct_seed42/conventional_insect_3_5pct_seed012_bbatch5h_20261203'
STRATEGIES = ('entropy', 'albl', 'coreset', 'least_confidence', 'margin', 'badge', 'random')


def now():
    return datetime.datetime.now(ZoneInfo('Asia/Tokyo')).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    temporary = path.with_suffix('.atomic_tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def native_env():
    return {key: value for key, value in os.environ.items()
            if key not in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONNOUSERSITE')}


def queue():
    result = subprocess.run(['pjstat', '-v'], env=native_env(), capture_output=True,
                            text=True, check=True, timeout=40)
    jobs = {}
    for line in result.stdout.splitlines():
        words = line.split()
        if len(words) > 3 and words[0].isdigit():
            jobs[words[0]] = dict(name=words[1], state=words[3], line=line)
    return jobs


def submit():
    authorization = json.loads((CONTROL / 'submission_authorization.json').read_text())
    assert authorization['action'] == 'submit' and authorization['account'] == 'genkai-bise'
    assert authorization['approved_preparation_sha256'] == sha(CONTROL / 'preparation_receipt.json')
    assert authorization['approved_audit_sha256'] == sha(CONTROL / 'audit_receipt.json')
    prep = json.loads((CONTROL / 'preparation_receipt.json').read_text())
    audit = json.loads((CONTROL / 'audit_receipt.json').read_text())
    assert audit['status'] == 'PASS' and audit['production_preflights'] == 42
    assert audit['epoch_resume_tests'] == 2
    assert json.loads((CONTROL / 'preflight_receipt.json').read_text())['count'] == 42
    expected = {(percent, strategy, seed) for percent in (3, 5)
                for strategy in STRATEGIES for seed in (0, 1, 2)}
    jobs = prep['jobs']
    assert len(jobs) == 42 and {(j['percent'], j['strategy'], j['training_seed']) for j in jobs} == expected
    assert len({j['output_dir'] for j in jobs}) == len({j['job_name'] for j in jobs}) == 42
    receipt_path = CONTROL / 'submission_receipt.json'
    receipt = (json.loads(receipt_path.read_text()) if receipt_path.exists()
               else dict(prep, status='SUBMITTING', started_at=now(),
                         submission_authorization=authorization))
    active = queue()
    # Validate every job before issuing any scheduler mutation.
    for job in jobs:
        assert job['dataset'] == 'insect_mini' and job['queue'] == 'b-batch'
        assert job['gpus'] == 1 and job['elapse'] == '05:00:00'
        assert job['initial_count'] == {3: 3694, 5: 6101}[job['percent']]
        for name in ('job', 'profile', 'plan'):
            assert sha(job[name + '_path']) == job[name + '_sha256']
        subprocess.run(['sha256sum', '--check', '--quiet', job['checksums']], check=True)
        subprocess.run(['bash', '-n', job['job_path']], check=True)
        profile = json.loads(Path(job['profile_path']).read_text())
        assert profile['resources'] == dict(queue='b-batch', gpus=1, elapse='05:00:00')
        reset = json.loads(Path(profile['reset_receipt']).read_text())
        assert reset['status'] == 'ARCHIVED' and 'insect_mini' in reset['datasets']
        previous = receipt['submitted_jobs'].get(job['key'])
        if previous:
            assert previous['status'] == 'submitted', 'Reconcile uncertain earlier submission before retrying'
            continue
        assert not any(j['name'] == job['job_name'] for j in active.values()), 'Matching active job already exists'
        output = Path(job['output_dir'])
        assert not output.exists() or not any(output.iterdir()), 'New output is already populated'
    atomic(CONTROL / 'presubmission_verification.json',
           dict(status='PASS', checked_at=now(), jobs=42,
                all_reviewed_checksums_valid=True, duplicate_active_jobs=0,
                same_resources_and_scientific_settings=True))
    print('ALL_42_PRESUBMISSION_CHECKS_PASS', flush=True)
    for job in jobs:
        key = job['key']
        if key in receipt['submitted_jobs']:
            continue
        entry = dict(status='submitting', attempted_at=now())
        receipt['submitted_jobs'][key] = entry
        atomic(receipt_path, receipt)
        try:
            result = subprocess.run(['pjsub', job['job_path']], env=native_env(),
                                    capture_output=True, text=True, timeout=45)
        except subprocess.TimeoutExpired:
            entry['status'] = 'ambiguous_timeout'
            atomic(receipt_path, receipt)
            raise
        entry.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        match = re.search(r'Job\s+(\d+)\s+submitted', result.stdout + '\n' + result.stderr, re.I)
        if result.returncode or not match:
            entry['status'] = 'rejected' if result.returncode else 'ambiguous_response'
            atomic(receipt_path, receipt)
            raise RuntimeError(entry)
        entry.update(status='submitted', job_id=match.group(1), submitted_at=now())
        receipt['submitted_count'] = sum(v['status'] == 'submitted' for v in receipt['submitted_jobs'].values())
        atomic(receipt_path, receipt)
        print('SUBMITTED', receipt['submitted_count'], '/42', key, entry['job_id'], flush=True)
    active = queue()
    for job in jobs:
        entry = receipt['submitted_jobs'][job['key']]
        state = active.get(entry['job_id'])
        assert state and state['name'] == job['job_name'] and state['state'] in ('QUE', 'RUN')
        assert '0005:00:00' in state['line'] and 'b-batch' in state['line']
        entry['scheduler_at_verification'] = state
    assert receipt['submitted_count'] == 42
    receipt.update(status='ALL_42_SUBMITTED_AND_NATIVE_VERIFIED', checked_at=now())
    atomic(receipt_path, receipt)
    with (CONTROL / 'submitted_jobs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('R0_percent', 'strategy', 'seed', 'job_id', 'elapse', 'job_script', 'output_dir'))
        for job in jobs:
            writer.writerow((job['percent'], job['strategy'], job['training_seed'],
                             receipt['submitted_jobs'][job['key']]['job_id'], job['elapse'],
                             job['job_path'], job['output_dir']))
    review = json.loads((CONTROL / 'review.json').read_text())
    review.update(status=receipt['status'], submitted_job_count=42, submitted_at=receipt['checked_at'],
                  native_state=dict(collections.Counter(v['scheduler_at_verification']['state']
                                                        for v in receipt['submitted_jobs'].values())))
    atomic(CONTROL / 'review.json', review)
    print('ALL_42_SUBMITTED_AND_NATIVE_VERIFIED', review['native_state'], receipt['checked_at'], flush=True)


if __name__ == '__main__':
    assert Path.home() == PROJECT.parents[1], 'Run only under the Bise account'
    with (CONTROL / 'management.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        submit()
