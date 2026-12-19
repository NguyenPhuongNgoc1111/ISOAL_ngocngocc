"""Prepare immutable resume jobs, then submit the reviewed four-job bundle once."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(PROJECT/'experiments/transition_diagnostics')]
from ours_no_t_matched import PINNED_CODE, command_for
from ours_round0_ten_percent import PROTOCOL_FILES, verify_plan as verify_original
from resume_protocol import atomic_json, checkpoint_audit, digest, read_metrics

CONTROL = PROJECT/'result/B_100/control/transition_diagnostics/round0_10pct_seed17_resume_20261121'
EXTRA = {'aircraft.py':'2d0b539a63b97d967f1171f81a30ded7da01106ff57e25f368c4392e8513e5ec',
         'cub200.py':'b47190facf1d086fbd6cfbce849c0270febea0c3420bca5de101c4c1cc7dda1a'}
SCOPE = [('mammal','w_T','rm10t_s0'),('mammal','w_o_T','rm10n_s0'),
         ('insect_mini','w_T','ri10t_s0'),('insect_mini','w_o_T','ri10n_s0')]


def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()


def scheduler():
    environment = os.environ.copy(); environment.pop('PYTHONNOUSERSITE',None)
    result = subprocess.run(['pjstat'], env=environment, capture_output=True, text=True, check=True)
    return result.stdout, environment


def freeze():
    core = dict(PINNED_CODE, **EXTRA)
    for name, sha in core.items():
        if digest(PROJECT/name) != sha: raise ValueError(f'Training core changed: {name}')
    paths = [Path(name) for name in core]
    paths += [Path('experiments/transition_diagnostics')/name for name in PROTOCOL_FILES]
    paths += [Path('experiments/resume_round0_ten_percent')/name for name in
              ('resume_protocol.py','train_resume.py','submit_resume.py','test_resume.py')]
    hashes = {str(p):digest(PROJECT/p) for p in paths}
    identifier = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:16]
    release = CONTROL/'code'/identifier/'src'
    for name, sha in hashes.items():
        target = release/name; target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if digest(target) != sha: raise ValueError('An immutable source snapshot changed')
        else:
            target.write_bytes((PROJECT/name).read_bytes()); target.chmod(0o444)
    return release, hashes


def prepare():
    import torch
    receipt = CONTROL/'submission_receipt.json'
    if receipt.is_file() and json.loads(receipt.read_text()).get('jobs'):
        raise ValueError('Existing submission receipt must be preserved')
    release, hashes = freeze()
    original_receipt = json.loads((PROJECT/'result/B_100/control/transition_diagnostics/round0_10pct_seed17_submission.json').read_text())
    old_ids = {(j['dataset'],j['variant']):str(j['job_id']) for j in original_receipt['jobs']}
    queue, environment = scheduler()
    profiles = []
    for dataset, variant, name in SCOPE:
        original_path = PROJECT/f'result/B_100/{dataset}/Ours/diagnostics/round0_fraction_0p10_seed17/control/paired_plan.json'
        legacy = json.loads(original_path.read_text()); verify_original(legacy)
        configuration = legacy['variants'][variant]
        if any(line.split() and (line.split()[0] == old_ids[dataset,variant] or line.split()[1] in (name,configuration['job_name'])) for line in queue.splitlines() if line.split() and line.split()[0].isdigit()):
            raise ValueError('An original or resumed configuration is already active')
        output = Path(configuration['output_dir']); checkpoint_path = output/'checkpoints/latest.pt'
        if not checkpoint_path.is_file(): raise FileNotFoundError('Missing latest.pt; fresh fallback is forbidden')
        checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=False,mmap=True)
        rows = read_metrics(output/'round_metrics.csv'); audit = checkpoint_audit(legacy,variant,checkpoint,rows)
        del checkpoint
        if audit['next_R'] != (4 if dataset=='mammal' else 3):
            raise ValueError('A result advanced from the reviewed resume boundary; inspect before preparing')
        job_control = CONTROL/dataset/variant; job_control.mkdir(parents=True,exist_ok=True)
        preserved = {str(output/name):digest(output/name) for name in ('round_metrics.csv','run_manifest.json','paired_plan.json')}
        best = output/'checkpoints/best_overall.pt'
        if not best.is_file(): raise FileNotFoundError('Missing best-overall checkpoint')
        best_state = torch.load(best,map_location='cpu',weights_only=False,mmap=True)
        if not 1 <= int(best_state['round']) <= audit['next_R']: raise ValueError('Best checkpoint is inconsistent')
        del best_state
        preserved[str(best)] = digest(best)
        checkpoint_sha = digest(checkpoint_path)
        backup = job_control/'before_resume'; backup.mkdir(exist_ok=True)
        for source in [checkpoint_path,*[Path(p) for p in preserved if not p.endswith('.pt')]]:
            target = backup/source.name; expected = checkpoint_sha if source==checkpoint_path else preserved[str(source)]
            if not target.exists(): shutil.copy2(source,target)
            if digest(target)!=expected: raise ValueError('The preserved backup differs from the source result')
        plan = dict(dataset=dataset, variant=variant, original_plan=legacy,
                    original_plan_path=str(original_path),original_plan_sha256=digest(original_path),
                    project_root=str(PROJECT),source_root=str(release),source_sha256=hashes,
                    original_job_id=old_ids[dataset,variant], checkpoint_path=str(checkpoint_path),
                    checkpoint_sha256=checkpoint_sha,preserved_files=preserved,next_R=audit['next_R'],
                    control=str(job_control),queue='b-batch',gpus=1,elapse='120:00:00',
                    prepared_at=now(),backup=str(backup),legacy_rng_unavailable=True)
        plan_path = job_control/'resume_plan.json'; atomic_json(plan_path,plan)
        python = Path.home()/'miniconda3/envs/genkai/bin/python'
        runner = release/'experiments/resume_round0_ten_percent/train_resume.py'
        command = [str(python),'-u',str(runner),'--resume-plan',str(plan_path)]
        env = os.environ.copy(); env.pop('PYTHONNOUSERSITE', None); env['PYTHONUNBUFFERED']='1'
        test = subprocess.run(command+['--preflight'],cwd=PROJECT,env=env,capture_output=True,text=True)
        (job_control/'preflight.log').write_text(test.stdout+test.stderr)
        if test.returncode: raise RuntimeError(f'Resume preflight failed: {dataset}/{variant}\n{test.stdout[-1000:]}\n{test.stderr[-6000:]}')
        record = next((line for line in test.stdout.splitlines() if line.startswith('RESUME_PREFLIGHT ')),None)
        if not record: raise ValueError('Preflight returned no success record')
        check = json.loads(record.split(' ',1)[1]); atomic_json(job_control/'preflight.json',check)
        inputs = job_control/'inputs.sha256'
        checks = {str(release/name):sha for name,sha in hashes.items()}
        checks.update(legacy['input_sha256']); checks.update(preserved)
        checks.update({str(checkpoint_path):checkpoint_sha,str(plan_path):digest(plan_path),str(original_path):digest(original_path)})
        inputs.write_text(''.join(f'{sha}  {path}\n' for path,sha in checks.items()))
        script = job_control/'job.sh'
        script.write_text(f'#!/bin/bash\n#PJM -N {name}\n#PJM -L rscgrp=b-batch\n#PJM -L gpu=1\n#PJM -L elapse=120:00:00\n#PJM -j\n#PJM -o {job_control / "job.out"}\n\nset -euo pipefail\ncd {shlex.quote(str(PROJECT))}\nunset PYTHONNOUSERSITE\nexport PYTHONUNBUFFERED=1\nsha256sum -c {shlex.quote(str(inputs))}\nnvidia-smi --query-gpu=name,memory.total --format=csv,noheader\nexec {shlex.join(command)}\n')
        script.chmod(0o755);subprocess.run(['bash','-n',str(script)],check=True)
        profile = dict(key=dataset+'/'+variant,dataset=dataset,variant=variant,job_name=name,
                       script=str(script),script_sha256=digest(script),plan=str(plan_path),
                       queue='b-batch',gpus=1,elapse='120:00:00',output_dir=str(output),
                       original_job_id=plan['original_job_id'],completed_R=audit['completed_R'],
                       next_R=audit['next_R'],remaining_rounds=audit['remaining_rounds'],
                       unchanged_scientific_settings=True,checkpoint_sha256=checkpoint_sha)
        profiles.append(profile); print('PREPARED '+json.dumps(profile),flush=True)
    atomic_json(CONTROL/'prepared_bundle.json',dict(jobs=profiles,prepared_at=now(),status='reviewed',source_root=str(release)))
    print('FOUR_RESUME_PREFLIGHTS_PASS',flush=True)


def submit():
    bundle = json.loads((CONTROL/'prepared_bundle.json').read_text())
    if len(bundle['jobs'])!=4 or {(p['dataset'],p['variant']) for p in bundle['jobs']}!={(d,v) for d,v,n in SCOPE}:
        raise ValueError('Submission scope differs from the four authorized resume jobs')
    path = CONTROL/'submission_receipt.json'
    receipt = json.loads(path.read_text()) if path.exists() else dict(jobs={})
    for profile in bundle['jobs']:
        key = profile['key']
        if key in receipt['jobs']:
            old = receipt['jobs'][key]
            if old.get('state')=='submitted': print('ALREADY_SUBMITTED',key,old['job_id'],flush=True); continue
            raise RuntimeError('Reconcile the previous submission attempt before retrying')
        plan = json.loads(Path(profile['plan']).read_text())
        if digest(profile['script'])!=profile['script_sha256']: raise ValueError('Reviewed job script changed')
        subprocess.run(['sha256sum','--status','-c',str(Path(profile['script']).parent/'inputs.sha256')],check=True)
        queue,env=scheduler()
        blocked={profile['job_name'],plan['original_plan']['variants'][profile['variant']]['job_name']}
        if any(line.split() and line.split()[0].isdigit() and line.split()[1] in blocked for line in queue.splitlines()):
            raise ValueError('A matching original or resumed job already exists')
        entry=dict(profile,state='submitting',attempted_at=now());receipt['jobs'][key]=entry;atomic_json(path,receipt)
        try: result=subprocess.run(['pjsub',profile['script']],env=env,capture_output=True,text=True,timeout=30)
        except subprocess.TimeoutExpired:
            entry['state']='ambiguous_timeout';atomic_json(path,receipt);raise
        entry.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
        match=re.search(r'Job\s+(\d+)\s+submitted',result.stdout+'\n'+result.stderr,re.I)
        if result.returncode or not match:
            entry['state']='rejected' if result.returncode else 'ambiguous_response';atomic_json(path,receipt);raise RuntimeError(entry)
        entry.update(state='submitted',job_id=match.group(1),submitted_at=now());atomic_json(path,receipt)
        print('SUBMITTED',key,entry['job_id'],flush=True)
    receipt.update(status='all_four_submitted',checked_at=now());atomic_json(path,receipt)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('prepare','submit'))
    args=parser.parse_args();CONTROL.mkdir(parents=True,exist_ok=True)
    lock=(CONTROL/'submission.lock').open('a');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.chdir(PROJECT)
    if args.phase=='prepare':prepare()
    else:submit()


if __name__=='__main__':main()
