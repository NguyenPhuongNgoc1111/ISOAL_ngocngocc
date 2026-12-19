"""Submit the explicitly approved 63 conventional jobs to Genkai Bise only."""
from pathlib import Path
from collections import Counter
import csv
import datetime
import fcntl
import hashlib
import json
import os
import re
import subprocess
from zoneinfo import ZoneInfo

ROOT = Path('/home/pj25000145/ku50002315/ICIP_4/src')
CONTROL = ROOT / 'result/B_100/control/conventional_bbatch_3h_20261201'
LIMITS = {'aircraft': '02:00:00', 'mammal': '05:00:00', 'insect_mini': '05:00:00'}
METHODS = ('entropy', 'albl', 'coreset', 'least_confidence', 'margin', 'badge', 'random')


def now():
    return datetime.datetime.now(ZoneInfo('Asia/Tokyo')).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    temp = path.with_suffix('.atomic_tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)


def env():
    return {k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','PYTHONUSERBASE','PYTHONNOUSERSITE')}


def queue():
    result = subprocess.run(['pjstat'], env=env(), capture_output=True, text=True, check=True, timeout=30)
    return {w[0]:dict(name=w[1],state=w[3],line=line) for line in result.stdout.splitlines()
            if len(w:=line.split())>3 and w[0].isdigit()}


def main():
    assert Path.home() == ROOT.parents[1], 'Submission must use the Bise account'
    prepared = json.loads((CONTROL/'preparation_receipt.json').read_text())
    expected = {(d,m,s) for d in LIMITS for m in METHODS for s in (0,1,2)}
    assert len(prepared['jobs'])==63 and {(j['dataset'],j['strategy'],j['training_seed']) for j in prepared['jobs']}==expected
    assert prepared['account']=='genkai-bise'
    assert json.loads((CONTROL/'migration_review.json').read_text())['production_preflights_passed']==63
    tests = json.loads((CONTROL/'bise_resume_test_receipt.json').read_text())
    assert tests['status']=='PASS' and tests['source_sha256']==prepared['extension_sha256']
    assert json.loads((CONTROL/'dataset_access_review.json').read_text())['status']=='PASS'
    path = CONTROL/'submission_receipt.json'
    receipt = json.loads(path.read_text()) if path.exists() else dict(
        status='PREPARED',account='genkai-bise',project=str(ROOT),jobs=prepared['jobs'],
        authorized_request='User explicitly requested submitting all 63 conventional jobs on Genkai Bise; CUB200 excluded',
        resources=prepared['resources'],submitted_jobs={},submitted_count=0,
        automatic_resubmission=False,epoch_resume=True,prepared_receipt_sha256=sha(CONTROL/'preparation_receipt.json'))
    assert receipt['prepared_receipt_sha256']==sha(CONTROL/'preparation_receipt.json')
    checked = {}
    active = queue()
    for job in prepared['jobs']:
        prior = receipt['submitted_jobs'].get(job['key'])
        if prior:
            if prior.get('status')=='submitted': continue
            raise ValueError('Reconcile the previous uncertain/rejected attempt before retrying')
        assert job['account']=='genkai-bise' and job['dataset'] in LIMITS and job['gpus']==1 and job['queue']=='b-batch'
        assert job['elapse']==LIMITS[job['dataset']]
        assert not Path(job['output_dir']).exists(), 'Unsubmitted output is not fresh'
        assert not any(v['name']==job['job_name'] for v in active.values()), 'Untracked duplicate job name'
        assert sha(job['job_path'])==job['job_sha256'] and sha(job['profile_path'])==job['profile_sha256']
        profile=json.loads(Path(job['profile_path']).read_text())
        assert profile['project_root']==str(ROOT) and profile['resources']==dict(queue='b-batch',gpus=1,elapse=LIMITS[job['dataset']])
        assert profile['args']['output_dir']==job['output_dir'] and job['output_dir'].startswith(str(ROOT)+'/result/B_100/')
        for name,digest in profile['sha256'].items():
            assert not name.startswith('/home/pj25001010/'), 'Private Uchida input was not copied'
            if name not in checked: checked[name]=sha(name)
            assert checked[name]==digest,name
        text=Path(job['job_path']).read_text()
        assert '#PJM -L rscgrp=b-batch' in text.splitlines() and '#PJM -L gpu=1' in text.splitlines()
        assert '#PJM -L elapse='+LIMITS[job['dataset']] in text.splitlines() and '#PJM -L node=' not in text
        subprocess.run(['bash','-n',job['job_path']],check=True)
    atomic(path,receipt)
    print('ALL_63_REVIEWED_INPUTS_AND_RESOURCES_PASS',flush=True)
    for job in prepared['jobs']:
        key=job['key']
        if receipt['submitted_jobs'].get(key,{}).get('status')=='submitted':
            print('ALREADY_SUBMITTED',key,receipt['submitted_jobs'][key]['job_id'],flush=True)
            continue
        entry={'status':'submitting','attempted_at':now()}
        receipt['submitted_jobs'][key]=entry;receipt['status']='SUBMITTING';atomic(path,receipt)
        try:
            result=subprocess.run(['pjsub',job['job_path']],env=env(),capture_output=True,text=True,timeout=30)
        except subprocess.TimeoutExpired:
            entry['status']='ambiguous_timeout';atomic(path,receipt);raise
        entry.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
        match=re.search(r'Job\s+(\d+)\s+submitted',result.stdout+'\n'+result.stderr,re.I)
        if result.returncode or not match:
            entry['status']='rejected' if result.returncode else 'ambiguous_response';atomic(path,receipt);raise RuntimeError(entry)
        entry.update(status='submitted',job_id=match.group(1),submitted_at=now())
        receipt['submitted_count']=sum(v.get('status')=='submitted' for v in receipt['submitted_jobs'].values());atomic(path,receipt)
        print('SUBMITTED',key,entry['job_id'],flush=True)
    assert receipt['submitted_count']==63 and len({v['job_id'] for v in receipt['submitted_jobs'].values()})==63
    native=queue()
    for entry in receipt['submitted_jobs'].values():entry['scheduler_at_verification']=native.get(entry['job_id'],dict(state='NOT_LISTED'))
    receipt.update(status='SUBMITTED',submission_completed_at=now());atomic(path,receipt)
    with (CONTROL/'submitted_jobs.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['dataset','method','seed','job_id','state','queue','gpus','elapse'])
        for j in receipt['jobs']:
            v=receipt['submitted_jobs'][j['key']]
            writer.writerow([j['dataset'],j['strategy'],j['training_seed'],v['job_id'],v['scheduler_at_verification']['state'],'b-batch',1,j['elapse']])
    print('SUBMITTED_ALL_63_TO_BISE',json.dumps(dict(Counter(v['scheduler_at_verification']['state'] for v in receipt['submitted_jobs'].values()))),flush=True)


if __name__=='__main__':
    with (CONTROL/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
