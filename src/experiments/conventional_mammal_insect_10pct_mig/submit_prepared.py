"""Submit only the 42 approved MIG conventional jobs, preserving the frozen release."""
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

PROJECT=Path('/home/pj25001010/ku50002098/ICIP_4/src')
CONTROL=PROJECT/'result/B_100/control/validation_5pct_seed42/conventional_mammal_insect_10pct_seed012_mig72h'
RECEIPT=CONTROL/'submission_receipt.json'
SHORT=dict(entropy='ent',albl='alb',coreset='cor',least_confidence='lc',margin='mar',badge='bdg',random='rnd')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(record):
    temporary=RECEIPT.with_suffix('.submission_tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(record,indent=2,sort_keys=True)+'\n')
        stream.flush();os.fsync(stream.fileno())
    temporary.replace(RECEIPT)


def verify(record):
    if Path.home()!=PROJECT.parents[1] or Path(__file__).resolve().parents[2]!=PROJECT:
        raise ValueError('Use the authorized Uchida account and project')
    if record['status'] not in ('PREPARED_NOT_SUBMITTED','SUBMITTING','SUBMITTED'):
        raise ValueError('Reconcile the previous submission before proceeding')
    sys.path.insert(0,str(Path(record['source_snapshot'])/'experiments/conventional_mammal_insect_10pct_mig'))
    import conventional_protocol as protocol
    jobs=record['jobs']
    if (len(jobs)!=42 or {(j['dataset'],j['strategy'],j['training_seed']) for j in jobs}!=protocol.scope()
            or len({j['output_dir'] for j in jobs})!=42):
        raise ValueError('The reviewed 42-job scope changed')
    for name in ('cpu_integration_audit.json','script_and_scope_audit.json',
                 'cold_input_equivalence_audit.json','review_summary.json'):
        audit=json.loads((CONTROL/name).read_text())
        if audit['status']!='PASS' or audit['source_snapshot']!=record['source_snapshot']:
            raise ValueError('All audits must pass for this exact source snapshot')
    old=json.loads((Path(record['source_full_GPU_control'])/'submission_receipt.json').read_text())
    if old['status']!='SUPERSEDED_NOT_SUBMITTED' or old['submitted_count'] or old['submitted_jobs']:
        raise ValueError('Reconcile the superseded full-GPU preparation before submitting MIG jobs')
    expected=set();checked={}
    for job in jobs:
        ds,strategy,seed=job['dataset'],job['strategy'],job['training_seed']
        key='%s/10/conventional/%s/seed%d'%(ds,strategy,seed);expected.add(key)
        name='cm_%s_%s%d'%(ds[0],SHORT[strategy],seed)
        if (job['key']!=key or job['job_name']!=name or job['account']!='genkai-uchida'
                or (job['queue'],job['gpus'],job['elapse'])!=('b-batch-mig',1,'72:00:00')):
            raise ValueError('A method or resource request differs from the approved MIG scope')
        if sha(job['job_path'])!=job['job_sha256'] or sha(job['plan_path'])!=job['plan_sha256']:
            raise ValueError('An approved job or plan changed')
        plan=json.loads(Path(job['plan_path']).read_text());protocol.verify_plan(plan,checked)
        if job['args']!=plan['args'] or job['output_dir']!=plan['output_dir']:
            raise ValueError('Receipt arguments differ from the reviewed plan')
        subprocess.run(['bash','-n',job['job_path']],check=True)
        subprocess.run(['sha256sum','--check','--quiet',job['checksums']],check=True)
        previous=record['submitted_jobs'].get(key)
        if previous and (previous.get('status')!='submitted'
                         or not re.fullmatch(r'\d+',str(previous.get('job_id','')))):
            raise ValueError('An earlier attempt requires reconciliation; refusing to retry')
    if not set(record['submitted_jobs'])<=expected:raise ValueError('Unexpected submission entries')
    print('VERIFIED_EXACT_42_REVIEWED_MIG_JOBS',flush=True)


def submit(record):
    environment={k:v for k,v in os.environ.items()
                 if k not in ('PYTHONPATH','PYTHONNOUSERSITE','PYTHONUSERBASE','PYTHONHOME')}
    for job in record['jobs']:
        previous=record['submitted_jobs'].get(job['key'])
        if previous:
            print('ALREADY_SUBMITTED',job['key'],previous['job_id'],flush=True);continue
        listing=subprocess.run(['pjstat','-E'],env=environment,capture_output=True,text=True,check=True).stdout
        old_name='cv_%s_%s%d'%(job['dataset'][0],SHORT[job['strategy']],job['training_seed'])
        if any(len(parts:=line.split())>1 and parts[1] in (job['job_name'],old_name) for line in listing.splitlines()):
            raise ValueError('This configuration is already queued or running; refusing a duplicate')
        output=Path(job['output_dir'])
        if output.exists() and any(output.iterdir()):raise ValueError('Unrecorded experiment output already exists')
        attempt=dict(status='submitting',attempted_at=now(),job_sha256=job['job_sha256'])
        record['submitted_jobs'][job['key']]=attempt
        record.update(status='SUBMITTING',
            submission_authorization='User explicitly requested submitting all 42 reviewed MIG conventional jobs on Uchida',
            submission_driver=str(Path(__file__).resolve()),submission_driver_sha256=sha(__file__))
        save(record)
        try:
            result=subprocess.run(['pjsub',job['job_path']],env=environment,
                                  capture_output=True,text=True,timeout=45)
        except BaseException as exc:
            attempt.update(status='needs_reconciliation',error=repr(exc));save(record);raise
        attempt.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
        match=re.search(r'Job\s+(\d+)\s+submitted',result.stdout+result.stderr,re.I)
        if result.returncode or not match:
            attempt['status']='needs_reconciliation';save(record)
            raise RuntimeError('PJM submission was not confirmed: '+result.stdout+result.stderr)
        attempt.update(status='submitted',job_id=match.group(1))
        record['submitted_count']=sum(v.get('status')=='submitted' for v in record['submitted_jobs'].values())
        save(record);print('SUBMITTED',job['key'],attempt['job_id'],flush=True)
    record.update(status='SUBMITTED',submitted_count=42,submission_completed_at=now());save(record)
    print('ALL_42_MIG_CONVENTIONAL_JOBS_SUBMITTED',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--submit',action='store_true')
    options=parser.parse_args()
    with (CONTROL/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        record=json.loads(RECEIPT.read_text());verify(record)
        if options.submit:submit(record)
