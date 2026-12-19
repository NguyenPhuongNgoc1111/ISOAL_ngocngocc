"""Submit exactly the 30 audited Mammal/Insect jobs without changing their settings."""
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
CONTROL = PROJECT / 'result/B_100/control/validation_5pct_seed42/mammal_insect_10pct_seed012_72h'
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
        raise ValueError('Submit this scope only from the authorized Uchida project')
    if record['status'] not in ('PREPARED_NOT_SUBMITTED', 'SUBMITTING', 'SUBMITTED'):
        raise ValueError('Reconcile the earlier submission before proceeding')
    sys.path.insert(0, str(Path(record['source_snapshot']) / 'experiments/mammal_insect_10pct'))
    import matched_protocol as matched
    jobs = record['jobs']
    if (len(jobs) != 30 or {(j['dataset'],j['configuration'],j['training_seed']) for j in jobs} != matched.scope()
            or len({j['output_dir'] for j in jobs}) != 30):
        raise ValueError('The approved 30-job scope changed')
    for name in ('cpu_integration_audit.json','method_equivalence_audit.json',
                 'script_and_scope_audit.json','review_summary.json'):
        audit = json.loads((CONTROL / name).read_text())
        if audit['status'] != 'PASS' or audit['source_snapshot'] != record['source_snapshot']:
            raise ValueError('The exact frozen source must pass all four recorded audits')
    expected_keys = set()
    for job in jobs:
        seed,dataset,configuration = job['training_seed'],job['dataset'],job['configuration']
        spec = matched.CONFIGS[configuration]
        key = matched.job_key(dataset,seed,configuration)
        expected_keys.add(key)
        name = 'u%s%s%d_4g' % (dataset[0],spec['short'],seed)
        if (job['key'] != key or job['job_name'] != name or job['account'] != 'genkai-uchida'
                or (job['queue'],job['node'],job['gpus'],job['elapse']) != ('b-batch',1,4,'72:00:00')):
            raise ValueError('A job differs from the authorized method or resources')
        if sha(job['job_path']) != job['job_sha256'] or sha(job['plan_path']) != job['plan_sha256']:
            raise ValueError('An approved job script or plan changed')
        plan = json.loads(Path(job['plan_path']).read_text())
        matched.verify_plan(plan)
        if (job['args'] != plan['variants'][job['variant']]['args']
                or job['output_dir'] != plan['variants'][job['variant']]['output_dir']):
            raise ValueError('Receipt arguments differ from the reviewed plan')
        subprocess.run(['bash','-n',job['job_path']],check=True)
        subprocess.run(['sha256sum','--check','--quiet',job['checksums']],check=True)
        previous = record['submitted_jobs'].get(key)
        if previous and (previous.get('status') != 'submitted'
                         or not re.fullmatch(r'\d+',str(previous.get('job_id','')))):
            raise ValueError('An earlier attempt needs reconciliation; refusing to retry')
    if not set(record['submitted_jobs']) <= expected_keys:
        raise ValueError('Unexpected submission entries')
    print('VERIFIED_EXACT_30_REVIEWED_MATCHED_JOBS',flush=True)


def submit(record):
    environment = {k:v for k,v in os.environ.items()
                   if k not in ('PYTHONPATH','PYTHONNOUSERSITE','PYTHONUSERBASE','PYTHONHOME')}
    # Keep the reviewed order: each dataset, ISOAL/ICIP/cost sweep, seeds 0/1/2.
    for job in record['jobs']:
        previous = record['submitted_jobs'].get(job['key'])
        if previous:
            print('ALREADY_SUBMITTED',job['key'],previous['job_id'],flush=True)
            continue
        listing = subprocess.run(['pjstat','-E'],env=environment,capture_output=True,text=True,check=True).stdout
        if any(len(parts:=line.split())>1 and parts[1]==job['job_name'] for line in listing.splitlines()):
            raise ValueError('The same job is already queued or running; reconcile it before submitting')
        output = Path(job['output_dir'])
        if output.exists() and any(output.iterdir()):
            raise ValueError('Unrecorded output exists; refusing to launch a duplicate run')
        attempt = dict(status='submitting',attempted_at=now(),job_sha256=job['job_sha256'])
        record['submitted_jobs'][job['key']] = attempt
        record.update(status='SUBMITTING',
            submission_authorization='User explicitly requested submitting all 30 reviewed Mammal/Insect jobs on Uchida',
            submission_driver=str(Path(__file__).resolve()),submission_driver_sha256=sha(__file__))
        save(record)
        try:
            result = subprocess.run(['pjsub',job['job_path']],env=environment,
                                    capture_output=True,text=True,timeout=45)
        except BaseException as exc:
            attempt.update(status='needs_reconciliation',error=repr(exc))
            save(record)
            raise
        attempt.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
        match = re.search(r'Job\s+(\d+)\s+submitted',result.stdout+result.stderr,re.I)
        if result.returncode or not match:
            attempt['status'] = 'needs_reconciliation'
            save(record)
            raise RuntimeError('PJM submission was not confirmed: '+result.stdout+result.stderr)
        attempt.update(status='submitted',job_id=match.group(1))
        record['submitted_count'] = sum(v.get('status')=='submitted' for v in record['submitted_jobs'].values())
        save(record)
        print('SUBMITTED',job['key'],attempt['job_id'],flush=True)
    record.update(status='SUBMITTED',submitted_count=30,submission_completed_at=now())
    save(record)
    print('ALL_30_MATCHED_JOBS_SUBMITTED',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submit',action='store_true')
    options = parser.parse_args()
    with (CONTROL/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        record = json.loads(RECEIPT.read_text())
        verify(record)
        if options.submit:
            submit(record)
