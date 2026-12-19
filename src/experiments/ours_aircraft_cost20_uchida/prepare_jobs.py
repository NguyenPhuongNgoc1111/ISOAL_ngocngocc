"""Prepare, verify and explicitly submit the three authorized Uchida jobs."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BISE = Path('/home/pj25000145/ku50002315/ICIP_4/src')
BASE_REL = Path('result/B_100/control/validation_5pct_seed42/ours_aircraft_10pct_cost_1_20_seed012_60h')
CONTROL_REL = Path(str(BASE_REL) + '_uchida')
RUNTIME_CONTROL = PROJECT / 'result/B_100/control/validation_5pct_seed42/uchida_mammal_insect_4gpu'
RUNTIME = RUNTIME_CONTROL / 'runtime.sh'
PYTHON = BISE.parents[1] / 'miniconda3/envs/genkai/bin/python'
OWN = ('uchida_protocol.py', 'train.py', 'prepare_jobs.py', 'audit_prepared.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):data = data.encode()
    if path.exists():
        if path.read_bytes() != data:raise ValueError('Refusing to overwrite artifact: ' + str(path))
    else:path.write_bytes(data)


def atomic(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def load_protocol(snapshot):
    sys.path.insert(0, str(Path(snapshot) / 'experiments/ours_aircraft_cost20_uchida'))
    import uchida_protocol
    return uchida_protocol


def verify_existing_aircraft(source, target, control):
    from concurrent.futures import ThreadPoolExecutor
    names = ('images_variant_trainval.txt', 'images_manufacturer_trainval.txt',
             'images_variant_test.txt', 'images_manufacturer_test.txt')
    left, right = source/'fgvc-aircraft-2013b/data', target/'fgvc-aircraft-2013b/data'
    metadata = {}
    for name in names:
        digest = sha(left/name)
        if sha(right/name) != digest:raise ValueError('Aircraft metadata differs: ' + name)
        metadata[str(right/name)] = digest
    image_ids = []
    for split in ('trainval','test'):
        image_ids.extend(line.split(' ',1)[0] for line in (left/('images_variant_'+split+'.txt')).read_text().splitlines())
    if len(image_ids)!=10000 or len(set(image_ids))!=10000:
        raise ValueError('Expected exactly 10000 distinct Aircraft train/test images')
    def compare(image_id):
        a,b=left/'images'/(image_id+'.jpg'),right/'images'/(image_id+'.jpg')
        digest=sha(a)
        if sha(b)!=digest:raise ValueError('Aircraft image bytes differ: '+image_id)
        return (image_id,digest)
    with ThreadPoolExecutor(max_workers=8) as executor:
        fingerprints=list(executor.map(compare,image_ids))
    report=dict(status='PASS',image_count=10000,all_image_bytes_identical=True,
        source=str(source),target=str(target),metadata_sha256=metadata,
        image_manifest_sha256=hashlib.sha256(json.dumps(fingerprints).encode()).hexdigest())
    atomic(control/'data_identity_audit.json',report)
    print('AIRCRAFT_10000_IMAGE_BYTES_IDENTICAL',flush=True)


def prepare():
    if PROJECT != Path('/home/pj25001010/ku50002098/ICIP_4/src') or Path.home() != PROJECT.parents[1]:
        raise ValueError('Prepare only under the authorized Uchida account')
    control = PROJECT / CONTROL_REL
    source_receipt = json.loads((BISE / BASE_REL / 'submission_receipt.json').read_text())
    if source_receipt.get('submitted_count') != 0:
        raise ValueError('Reconcile the Bise jobs before relocating')
    # Symlinks share the exact read-only Aircraft data and Gemini arrays.
    for rel in ('dataset/fgvc-aircraft', 'result/air_predicted_full_labels.npy', 'result/air_predicted_weak_labels.npy'):
        target, link = BISE / rel, PROJECT / rel
        if not target.exists():raise FileNotFoundError(target)
        if link.exists() or link.is_symlink():
            if link.resolve() != target.resolve():
                if link.is_file() and target.is_file() and sha(link) == sha(target):continue
                if rel=='dataset/fgvc-aircraft' and link.is_dir():
                    verify_existing_aircraft(target,link,control)
                    continue
                raise ValueError('An existing Uchida input differs: ' + str(link))
        else:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target, target_is_directory=target.is_dir())
    first = json.loads(Path(source_receipt['jobs'][0]['plan_path']).read_text())
    content = {}
    for name, digest in first['snapshot_sha256'].items():
        path = Path(first['snapshot_root']) / name
        if sha(path) != digest:raise ValueError('The reviewed Bise release changed: ' + name)
        content[name] = path.read_bytes()
    for name in OWN:content['experiments/ours_aircraft_cost20_uchida/' + name] = (HERE / name).read_bytes()
    hashes = {name:hashlib.sha256(data).hexdigest() for name,data in content.items()}
    identifier = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16]
    snapshot = control / 'code' / identifier / 'src'
    for name,data in content.items():immutable(snapshot / name, data)
    protocol = load_protocol(snapshot)
    from ours_no_t_matched import command_for
    runtime_record = json.loads((RUNTIME_CONTROL / 'prepared_jobs.json').read_text())
    jobs = []
    for old in source_receipt['jobs']:
        base = json.loads(Path(old['plan_path']).read_text())
        plan = protocol.build_plan(base, snapshot, hashes)
        protocol.verify_plan(plan)
        seed = plan['training_seed']
        out = Path(plan['variants']['w_T']['output_dir'])
        if out.exists() and any(out.iterdir()):raise ValueError('Existing output: ' + str(out))
        plan_path = Path(plan['plan_path'])
        immutable(plan_path, json.dumps(plan,indent=2,sort_keys=True)+'\n')
        name = 'uc20a%d_4g' % seed
        folder = control / 'jobs' / identifier / name
        path, log, checksum = folder/'job.sh',folder/'job.out',folder/'inputs.sha256'
        checks = {str(snapshot/n):digest for n,digest in hashes.items()}
        checks.update(plan['input_sha256'])
        checks.update({str(plan_path):sha(plan_path),str(RUNTIME):sha(RUNTIME)})
        if (control/'data_identity_audit.json').is_file():
            checks.update(json.loads((control/'data_identity_audit.json').read_text())['metadata_sha256'])
        overlay_manifest = Path(runtime_record['runtime_overlay']) / 'bise_user_runtime_manifest.json'
        checks[str(overlay_manifest)] = sha(overlay_manifest)
        immutable(checksum,''.join('%s  %s\n' % (digest,p) for p,digest in sorted(checks.items())))
        command = command_for(plan['variants']['w_T']['args'])
        command[0],command[1] = str(PYTHON),str(snapshot/'experiments/ours_aircraft_cost20_uchida/train.py')
        script='\n'.join([
            '#!/bin/bash','#PJM -N '+name,'#PJM -L rscgrp=b-batch','#PJM -L node=1',
            '#PJM -L elapse=60:00:00','#PJM -j','#PJM -o '+str(log),'','set -eo pipefail',
            'cd '+shlex.quote(str(PROJECT)), 'source '+shlex.quote(str(RUNTIME)),
            'if type module >/dev/null 2>&1; then module load cuda; fi',
            'sha256sum --check --quiet '+shlex.quote(str(checksum)),
            'export ICIP4_PROJECT_ROOT='+shlex.quote(str(PROJECT)),
            'export ROUND0_FRACTION_PLAN='+shlex.quote(str(plan_path)),
            'export ROUND0_FRACTION_VARIANT=w_T',
            'export ICIP4_VCR_CONTROL='+shlex.quote(str(folder)),
            shlex.join([str(PYTHON),'-u',str(snapshot/'experiments/parallel_vcr/gpu_validation.py'),'--output',str(folder/'gpu_validation.json')]),
            'exec '+shlex.join(command),''])
        immutable(path,script);path.chmod(0o755)
        subprocess.run(['bash','-n',str(path)],check=True)
        jobs.append(dict(key=old['key'],dataset='aircraft',percent=10,training_seed=seed,variant='w_T',
            source_job_id=None,account='genkai-uchida',args=plan['variants']['w_T']['args'],
            output_dir=str(out),job_name=name,job_path=str(path),job_sha256=sha(path),
            control=str(folder),log_path=str(log),plan_path=str(plan_path),plan_sha256=sha(plan_path),
            checksums=str(checksum),queue='b-batch',node=1,gpus=4,main_training_gpus=1,
            elapse='60:00:00',resume_policy=plan['resume_policy']))
    receipt=dict(status='PREPARED_NOT_SUBMITTED',account='genkai-uchida',jobs=jobs,submitted_jobs={},
        source_snapshot=str(snapshot),runtime_script=str(RUNTIME),runtime_python=str(PYTHON),
        runtime_overlay=runtime_record['runtime_overlay'],expected_packages=runtime_record['expected_packages'],
        authorized_request='Run all three Aircraft cost-1/20 jobs on Uchida, unchanged settings',
        source_bise_receipt=str(BISE/BASE_REL/'submission_receipt.json'))
    immutable(control/'submission_receipt.json',json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    verify()
    print('PREPARED_3_UCHIDA_COST20_JOBS_NO_SUBMISSION',flush=True)


def verify():
    record=json.loads((PROJECT/CONTROL_REL/'submission_receipt.json').read_text())
    if len(record['jobs'])!=3 or {j['training_seed'] for j in record['jobs']}!={0,1,2}:
        raise ValueError('Expected precisely three Uchida seeds')
    protocol=load_protocol(record['source_snapshot'])
    for job in record['jobs']:
        if sha(job['job_path'])!=job['job_sha256'] or sha(job['plan_path'])!=job['plan_sha256']:
            raise ValueError('Reviewed job or plan changed')
        plan=json.loads(Path(job['plan_path']).read_text());protocol.verify_plan(plan)
        if job['args']!=plan['variants']['w_T']['args']:raise ValueError('Receipt arguments differ')
        subprocess.run(['bash','-n',job['job_path']],check=True)
        subprocess.run(['sha256sum','--check','--quiet',job['checksums']],check=True)
    print('VERIFIED_THREE_UCHIDA_COST20_JOBS',flush=True)
    return record


def submit():
    record=verify();control=PROJECT/CONTROL_REL
    audit=json.loads((control/'cpu_integration_audit.json').read_text())
    if audit['status']!='PASS' or audit['source_snapshot']!=record['source_snapshot']:
        raise ValueError('The prepared release must pass its Uchida audit first')
    env={k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONNOUSERSITE','PYTHONUSERBASE','PYTHONHOME')}
    for job in record['jobs']:
        old=record['submitted_jobs'].get(job['key'])
        if old:
            if old.get('status')=='submitted' and old.get('job_id'):
                print('ALREADY_SUBMITTED',job['key'],old['job_id'],flush=True);continue
            raise ValueError('Reconcile the previous submission before retrying')
        listing=subprocess.run(['pjstat'],env=env,capture_output=True,text=True,check=True).stdout
        if any(len(s:=line.split())>1 and s[1]==job['job_name'] for line in listing.splitlines()):
            raise ValueError('This job name is already queued or running')
        out=Path(job['output_dir'])
        if out.exists() and any(out.iterdir()):raise ValueError('Unrecorded output exists')
        attempt=dict(status='submitting',attempted_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
        record['submitted_jobs'][job['key']]=attempt;atomic(control/'submission_receipt.json',record)
        p=subprocess.run(['pjsub',job['job_path']],env=env,capture_output=True,text=True,timeout=60)
        attempt.update(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
        match=re.search(r'Job\s+(\d+)\s+submitted',p.stdout+p.stderr,re.I)
        if p.returncode or not match:
            attempt['status']='needs_reconciliation';atomic(control/'submission_receipt.json',record)
            raise RuntimeError('PJM submission needs reconciliation: '+p.stdout+p.stderr)
        attempt.update(status='submitted',job_id=match.group(1));atomic(control/'submission_receipt.json',record)
        print('SUBMITTED',job['key'],attempt['job_id'],flush=True)
    record['status']='SUBMITTED';record['submitted_count']=3;atomic(control/'submission_receipt.json',record)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);group=p.add_mutually_exclusive_group()
    group.add_argument('--verify',action='store_true');group.add_argument('--submit',action='store_true')
    args=p.parse_args();control=PROJECT/CONTROL_REL;control.mkdir(parents=True,exist_ok=True)
    with (control/'prepare_submit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        submit() if args.submit else verify() if args.verify else prepare()
