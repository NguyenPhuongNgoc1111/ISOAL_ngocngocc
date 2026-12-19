"""Archive only conventional results after validating the replacement preparation.

This never submits a job. It can stop only native job IDs recorded in the old
conventional receipts, and acquires their output locks before moving results.
"""
from contextlib import ExitStack
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

ROOT = Path.home() / 'ICIP_4/src'
CONTROL = ROOT / 'result/B_100/control/conventional_bbatch_3h_20261201'
DATASETS = ('cub200', 'aircraft', 'mammal', 'insect_mini')
BACKUP = ROOT / 'result/_archive/conventional_before_bbatch3h_20261201'


def now():
    return datetime.datetime.now(ZoneInfo('Asia/Tokyo')).isoformat()


def atomic(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_env():
    return {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONNOUSERSITE')}


def queue():
    result = subprocess.run(['pjstat'], env=clean_env(), capture_output=True, text=True, check=True, timeout=30)
    return {w[0]: dict(name=w[1], state=w[3], line=line) for line in result.stdout.splitlines()
            if len(w := line.split()) > 3 and w[0].isdigit()}


def inventory(root):
    records = []
    for path in sorted(root.rglob('*')):
        if not path.is_file() and not path.is_symlink():
            continue
        stat = path.lstat()
        record = dict(path=str(path.relative_to(root)), size=stat.st_size, inode=stat.st_ino,
                      mtime_ns=stat.st_mtime_ns, symlink=os.readlink(path) if path.is_symlink() else None)
        if not path.is_symlink() and stat.st_size <= 1024 ** 2:
            record['sha256'] = sha(path)
        records.append(record)
    return records


def main():
    prepared = json.loads((CONTROL / 'preparation_receipt.json').read_text())
    if prepared['status'] != 'PREPARED_NOT_SUBMITTED' or prepared['submitted_count'] or prepared['submitted_jobs']:
        raise ValueError('Expected 42 verified, unsubmitted replacement jobs')
    if len(prepared['jobs']) != 42 or not prepared['all_reference_plans_checked']:
        raise ValueError('Replacement preparation is incomplete')
    test = json.loads((CONTROL / 'resume_test_receipt.json').read_text())
    if test['status'] != 'PASS' or test['tested_source_sha256'] != prepared['extension_sha256']:
        raise ValueError('The exact production resume extension has not passed its integration tests')
    path = CONTROL / 'reset_receipt.json'
    receipt = json.loads(path.read_text()) if path.exists() else dict(
        status='CHECKING', started_at=now(), datasets=list(DATASETS),
        assigned_datasets=prepared['datasets'], archived_roots=[], cancellation_attempts=[],
        archive_root=str(BACKUP), user_requested_fresh_conventional_reruns=True)
    if receipt['status'] == 'ARCHIVED':
        print('ALREADY_ARCHIVED', str(BACKUP), flush=True)
        return
    old_ids, lock_paths = {}, []
    old_mi = ROOT / 'result/B_100/control/validation_5pct_seed42/conventional_mammal_insect_10pct_seed012_mig72h/submission_receipt.json'
    if old_mi.exists():
        old = json.loads(old_mi.read_text())
        for job in old['jobs']:
            if job['dataset'] not in DATASETS or job['strategy'] not in ('entropy', 'albl', 'coreset', 'least_confidence', 'margin', 'badge', 'random'):
                raise ValueError('Unexpected job in old conventional receipt')
            entry = old['submitted_jobs'].get(job['key'], {})
            if entry.get('job_id'):
                old_ids[entry['job_id']] = job['job_name']
            lock_paths.append(Path(job['control']) / 'run.lock')
    old_air = ROOT / 'result/B_100/control/validation_5pct_seed42/conventional_aircraft_10pct_seed012_mig48h'
    if (old_air / 'submitted_jobs.json').exists():
        submitted = json.loads((old_air / 'submitted_jobs.json').read_text())
        entries = submitted['jobs'].values() if isinstance(submitted['jobs'], dict) else submitted['jobs']
        for job in entries:
            if job.get('job_id'):
                old_ids[str(job['job_id'])] = None
        original = json.loads((old_air / 'prepared_jobs.json').read_text())
        lock_paths += [Path(j['plan_path']).parent / 'run.lock' for j in original['jobs']]
    # Check every replacement script and input manifest before touching old data.
    for job in prepared['jobs']:
        if sha(Path(job['job_path'])) != job['job_sha256'] or sha(Path(job['profile_path'])) != job['profile_sha256']:
            raise ValueError('Prepared replacement changed')
        subprocess.run(['bash', '-n', job['job_path']], check=True)
    active = queue()
    for job_id, expected_name in old_ids.items():
        if job_id not in active:
            continue
        if expected_name and active[job_id]['name'] != expected_name[:10]:
            raise ValueError('Native job name differs from the conventional receipt')
        attempt = dict(job_id=job_id, native=active[job_id], requested_at=now())
        receipt['cancellation_attempts'].append(attempt); atomic(path, receipt)
        result = subprocess.run(['pjdel', job_id], env=clean_env(), capture_output=True, text=True, timeout=30)
        attempt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        atomic(path, receipt)
        if result.returncode:
            raise RuntimeError('Could not stop old conventional job: ' + job_id)
        print('STOPPED_OLD_CONVENTIONAL_JOB', job_id, flush=True)
    for _ in range(20):
        active = queue()
        if not set(active).intersection(old_ids):
            break
        time.sleep(1)
    else:
        raise RuntimeError('Old conventional jobs are still listed; results have not been moved')
    receipt['status'] = 'ARCHIVING'; atomic(path, receipt)
    with ExitStack() as stack:
        for lock_path in sorted(set(lock_paths)):
            lock = stack.enter_context(lock_path.open('a'))
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for dataset in DATASETS:
            source = ROOT / 'result/B_100' / dataset / 'Conventional'
            destination = BACKUP / 'B_100' / dataset / 'Conventional'
            previous = next((r for r in receipt['archived_roots'] if r['dataset'] == dataset), None)
            if previous:
                if not source.exists() and destination.exists():
                    if inventory(destination) != previous['files']:
                        raise ValueError('An archived output unexpectedly changed')
                    previous.update(status='VERIFIED', archived_at=previous.get('archived_at', now()))
                    atomic(path, receipt)
                    continue
                if source.exists() and not destination.exists() and previous['status'] == 'MOVING':
                    if inventory(source) != previous['files']:
                        raise ValueError('A pending archive unexpectedly changed')
                    receipt['archived_roots'].remove(previous)
                else:
                    raise ValueError('An archived output unexpectedly changed')
            if not source.exists():
                continue
            if source.is_symlink() or destination.exists():
                raise ValueError('Unexpected result symlink or existing archive: ' + str(source))
            records = inventory(source)
            info = dict(dataset=dataset, original=str(source), archived=str(destination),
                        files=records, file_count=len(records), total_bytes=sum(r['size'] for r in records),
                        status='MOVING')
            receipt['archived_roots'].append(info); atomic(path, receipt)
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.rename(destination)
            if inventory(destination) != records:
                raise ValueError('Archive inode/size/hash verification failed')
            info.update(status='VERIFIED', archived_at=now()); atomic(path, receipt)
            print('ARCHIVED_VERIFIED', dataset, len(records), 'files', str(destination), flush=True)
    receipt.update(status='ARCHIVED', completed_at=now(),
                   unrelated_jobs_untouched=True, replacement_jobs_submitted=0)
    atomic(path, receipt)
    print('CONVENTIONAL_RESET_COMPLETE_NO_SUBMISSION', str(BACKUP), flush=True)


if __name__ == '__main__':
    CONTROL.mkdir(parents=True, exist_ok=True)
    with (CONTROL / 'archive.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
