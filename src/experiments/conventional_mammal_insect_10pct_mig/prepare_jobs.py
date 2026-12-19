"""Prepare exactly 42 immutable Human-Full baselines on Uchida; never submit."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PROJECT=Path('/home/pj25001010/ku50002098/ICIP_4/src')
REFERENCE_REL=Path('result/B_100/control/validation_5pct_seed42/uchida_mammal_insect_4gpu/revisions/72h')
CONTROL_REL=Path('result/B_100/control/validation_5pct_seed42/conventional_mammal_insect_10pct_seed012_mig72h')
AIRCRAFT_REFERENCE=Path('/home/pj25000145/ku50002315/ICIP_4/src/result/B_100/control/validation_5pct_seed42/conventional_aircraft_10pct_seed012_mig48h/prepared_jobs.json')
OWN=('conventional_protocol.py','prepare_jobs.py','train.py','gpu_preflight.py','audit_prepared.py','lazy_loader.py')
BASELINE_SHA={
 'experiments/conventional/run.py':'a8dd9d07c7013314cc6b4d88afbf5c4bd627a246cf2dd7d7177496b958d606c5',
 'experiments/conventional/model.py':'a170cf1b3840e5de4167170dfac90980217d8276d29e26fd2722047c9fa3c0c4',
 'experiments/conventional/query_strategies.py':'ca65e88916977959e3d59df7e05f88107eb63a324f03776189bf653c260f2b3c'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def put(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(data,str):data=data.encode()
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('Refusing to replace a different artifact: '+str(path))
    else:
        with path.open('xb') as stream:stream.write(data)


def encoded(data):return json.dumps(data,indent=2,sort_keys=True)+'\n'


def load_protocol(source):
    sys.path[:0]=[str(Path(source)/'experiments/conventional_mammal_insect_10pct_mig'),str(source)]
    import conventional_protocol
    return conventional_protocol


def prepare():
    if Path.home()!=PROJECT.parents[1]:raise ValueError('Prepare on the authorized Uchida account')
    control,ref_control=PROJECT/CONTROL_REL,PROJECT/REFERENCE_REL
    old_control=PROJECT/'result/B_100/control/validation_5pct_seed42/conventional_mammal_insect_10pct_seed012_bbatch72h'
    old_receipt=json.loads((old_control/'submission_receipt.json').read_text())
    if old_receipt['submitted_count']!=0 or old_receipt['submitted_jobs']:
        raise ValueError('Reconcile the old full-GPU jobs before preparing the MIG revision')
    original=json.loads((ref_control/'prepared_jobs.json').read_text())
    submitted=json.loads((ref_control/'submission_receipt.json').read_text())
    if submitted['submitted_count']!=36:raise ValueError('Expected the existing submitted Ours reference')
    references={}
    for entry in original['plans']:
        plan=json.loads(Path(entry['path']).read_text())
        if plan['percent']!=10:continue
        if sha(entry['path'])!=entry['sha256']:raise ValueError('Reference plan changed')
        references[plan['dataset'],plan['training_seed']]=plan
    if set(references)!={(d,s) for d in ('mammal','insect_mini') for s in (0,1,2)}:
        raise ValueError('Expected six R0=10% Ours paired plans')
    first=next(iter(references.values()));contents={}
    for name,digest in first['snapshot_sha256'].items():
        source=Path(first['snapshot_root'])/name
        if sha(source)!=digest:raise ValueError('Frozen Ours source changed: '+name)
        contents[name]=source.read_bytes()
    for plan in references.values():
        if plan['snapshot_sha256']!=first['snapshot_sha256']:raise ValueError('Ours references use different code')
    aircraft=json.loads(AIRCRAFT_REFERENCE.read_text())
    baseline_source=Path(aircraft['snapshot_root'])
    for name,digest in BASELINE_SHA.items():
        source=baseline_source/name
        if sha(source)!=digest:raise ValueError('Audited Aircraft baseline source changed: '+name)
        contents[name]=source.read_bytes()
    for name in ('experiments/__init__.py','experiments/conventional/__init__.py'):
        contents[name]=(baseline_source/name).read_bytes()
    for name in OWN:contents['experiments/conventional_mammal_insect_10pct_mig/'+name]=(HERE/name).read_bytes()
    hashes={name:hashlib.sha256(data).hexdigest() for name,data in contents.items()}
    identifier=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16]
    source=control/'code'/identifier/'src'
    for name,data in contents.items():put(source/name,data)
    p=load_protocol(source)
    import numpy as np
    native_checks={};test_files={}
    for ds in ('mammal','insect_mini'):
        ref=references[ds,0]
        p.validation.verify_plan(ref)
        if ds=='mammal':
            from mammal import load_mammal_metadata as native
        else:
            from insect_mini import load_insect_mini_metadata as native
        values=native(use_vlm_labels=False)
        for observed,kind in ((values[3],'full'),(values[4],'weak_gt')):
            np.testing.assert_array_equal(observed,np.load(ref['source_labels'][kind],allow_pickle=False))
        np.testing.assert_array_equal(values[5],values[4])
        if np.any(values[6]!=-1):raise ValueError('Human-only native loader exposed VLM-Full predictions')
        paths={}
        for kind,array in (('full',values[7]),('weak',values[8])):
            path=control/'inputs'/ds/('test_'+kind+'.npy');buffer=io.BytesIO()
            np.save(buffer,np.asarray(array,dtype=np.int64));put(path,buffer.getvalue());paths[kind]=str(path)
        test_files[ds]=paths
        native_checks[ds]=dict(status='PASS',source=len(values[3]),test=len(values[7]),
            data_root=str(values[0]),source_order_matches_Ours=True,Human_only_labels=True,
            metadata_checked=True,image_decoding_performed=False)
    runtime,python,overlay=Path(original['runtime_script']),Path(original['runtime_python']),Path(original['runtime_overlay'])
    overlay_manifest=overlay/'bise_user_runtime_manifest.json'
    runtime_files=json.loads(overlay_manifest.read_text())['files']
    jobs=[];checked={}
    for ds in ('mammal','insect_mini'):
        data=p.DATA[ds]
        for strategy in p.STRATEGIES:
            for seed in p.SEEDS:
                ref=references[ds,seed]
                folder=control/'jobs'/identifier/ds/strategy/('seed%d'%seed)
                plan_path=folder/'plan.json';job_path=folder/'job.sh';checksum=folder/'inputs.sha256'
                evidence=dict(ref['input_sha256'])
                for path in (p.reference_path(ds,seed),Path(ref['split_plan_path']),Path(test_files[ds]['full']),Path(test_files[ds]['weak'])):
                    evidence[str(path)]=sha(path)
                plan=dict(dataset=ds,strategy=strategy,training_seed=seed,validation_percent=5,validation_seed=42,
                    initial_percent=10,selection_seed=17,source_count=data['source'],pool_count=data['pool'],
                    validation_count=data['val'],test_count=data['test'],initial_count=data['initial'],
                    full_classes=data['full'],weak_classes=data['weak'],queue='b-batch-mig',gpus=1,elapse=p.ELAPSE,
                    image_loading='lazy_uint8_native_resize',
                    annotation_sources=['human_full'],human_full_cost=1,precision='float32',automatic_resubmission=False,
                    project_root=str(PROJECT),snapshot_root=str(source),snapshot_sha256=hashes,
                    source_reference_plan=str(p.reference_path(ds,seed)),split_plan_path=ref['split_plan_path'],
                    source_full=ref['source_labels']['full'],source_weak=ref['source_labels']['weak_gt'],
                    test_full=test_files[ds]['full'],test_weak=test_files[ds]['weak'],initial_path=ref['initial_path'],
                    initial_sha256=ref['initial_sha256'],per_class_counts=ref['per_class_counts'],environment=ref['environment'],
                    core_code_sha256=ref['core_code_sha256'],baseline_code_sha256=BASELINE_SHA,input_sha256=evidence,
                    job_control=str(folder),plan_path=str(plan_path),output_dir=str(p.output_path(ds,strategy,seed)),
                    resume_policy='Last committed round with ALBL state; repeat the interrupted round using its original seeds',
                    baseline_adaptations=['register Insect dataset metadata','shared fraction R0 and validation indices',
                                          'expected_R0_count=len(round0_indices), provenance expression only',
                                          'lazy image input with native resize pixels and augmentation preserved'])
                plan['args']=p.expected_args(plan)
                p.verify_plan(plan,checked)
                output=Path(plan['output_dir'])
                if output.exists() and any(output.iterdir()):raise ValueError('Output already contains data: '+str(output))
                put(plan_path,encoded(plan))
                short=dict(entropy='ent',albl='alb',coreset='cor',least_confidence='lc',margin='mar',badge='bdg',random='rnd')[strategy]
                log=folder/'job.out'
                name='cm_%s_%s%d'%(ds[0],short,seed)
                lines=['#!/bin/bash','#PJM -N '+name,'#PJM -L rscgrp=b-batch-mig','#PJM -L gpu=1',
                    '#PJM -L elapse='+p.ELAPSE,'#PJM -j','#PJM -o '+str(log),'','set -eo pipefail',
                    'cd '+shlex.quote(str(PROJECT)),'source '+shlex.quote(str(runtime)),
                    'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1',
                    'if type module >/dev/null 2>&1; then module load cuda; fi',
                    'sha256sum --check --quiet '+shlex.quote(str(checksum))]
                for script in ('gpu_preflight.py','train.py'):
                    lines.append(('exec ' if script=='train.py' else '')+shlex.join([str(python),'-u',
                        str(source/'experiments/conventional_mammal_insect_10pct_mig'/script),'--plan',str(plan_path)]))
                put(job_path,'\n'.join(lines)+'\n');job_path.chmod(0o755)
                checks=dict(evidence)
                checks.update({str(source/n):d for n,d in hashes.items()})
                checks.update({str(runtime):sha(runtime),str(plan_path):sha(plan_path),str(job_path):sha(job_path),str(overlay_manifest):sha(overlay_manifest)})
                checks.update({str(overlay/n):d for n,d in runtime_files.items()})
                put(checksum,''.join('%s  %s\n'%(d,n) for n,d in sorted(checks.items())))
                subprocess.run(['bash','-n',str(job_path)],check=True)
                jobs.append(dict(key='%s/10/conventional/%s/seed%d'%(ds,strategy,seed),dataset=ds,strategy=strategy,
                    percent=10,training_seed=seed,variant='human_full_only',account='genkai-uchida',source_job_id=None,
                    args=plan['args'],output_dir=plan['output_dir'],job_name=name,job_path=str(job_path),job_sha256=sha(job_path),
                    plan_path=str(plan_path),plan_sha256=sha(plan_path),checksums=str(checksum),control=str(folder),
                    log_path=str(log),queue='b-batch-mig',gpus=1,elapse=p.ELAPSE))
    if len(jobs)!=42 or {(j['dataset'],j['strategy'],j['training_seed']) for j in jobs}!=p.scope():
        raise ValueError('Expected exactly 42 conventional jobs')
    record=dict(status='PREPARED_NOT_SUBMITTED',account='genkai-uchida',project=str(PROJECT),jobs=jobs,
        submitted_jobs={},submitted_count=0,source_snapshot=str(source),runtime_script=str(runtime),
        runtime_python=str(python),runtime_overlay=str(overlay),expected_packages=original['expected_packages'],
        source_Ours_control=str(ref_control),source_Aircraft_baseline=str(AIRCRAFT_REFERENCE),native_checks=native_checks,
        source_full_GPU_control=str(old_control),image_loading='lazy_uint8_native_resize',
        automatic_resubmission=False,authorization='Revise the 42 unsubmitted jobs to b-batch-mig; submission not requested')
    put(control/'submission_receipt.json',encoded(record))
    table=io.StringIO(newline='');fields=['dataset','strategy','training_seed','job_name','job_path','output_dir','queue','gpus','elapse']
    writer=csv.DictWriter(table,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(jobs)
    put(control/'job_summary.csv',table.getvalue())
    verify()
    print('PREPARED_EXACTLY_42_CONVENTIONAL_JOBS_NO_SUBMISSION',str(control),flush=True)


def verify():
    record=json.loads((PROJECT/CONTROL_REL/'submission_receipt.json').read_text());p=load_protocol(record['source_snapshot'])
    jobs=record['jobs']
    if (len(jobs)!=42 or {(j['dataset'],j['strategy'],j['training_seed']) for j in jobs}!=p.scope()
            or len({j['output_dir'] for j in jobs})!=42):raise ValueError('The reviewed 42-job scope changed')
    if record['status']!='PREPARED_NOT_SUBMITTED' or record['submitted_jobs'] or record['submitted_count']:
        raise ValueError('This preparation verifier expects unsubmitted jobs')
    checked={}
    for job in jobs:
        if sha(job['job_path'])!=job['job_sha256'] or sha(job['plan_path'])!=job['plan_sha256']:
            raise ValueError('A prepared script or plan changed')
        plan=json.loads(Path(job['plan_path']).read_text());p.verify_plan(plan,checked)
        if job['args']!=plan['args']:raise ValueError('Receipt arguments differ')
        subprocess.run(['bash','-n',job['job_path']],check=True)
        subprocess.run(['sha256sum','--check','--quiet',job['checksums']],check=True)
    print('VERIFIED_ALL_42_CONVENTIONAL_JOBS',flush=True)
    return record


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify',action='store_true')
    options=parser.parse_args();control=PROJECT/CONTROL_REL;control.mkdir(parents=True,exist_ok=True)
    with (control/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        verify() if options.verify else prepare()
