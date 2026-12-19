"""Prepare three reviewable cost-1/100 jobs on Uchida; never submit jobs."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
REFERENCE_REL = Path('result/B_100/control/validation_5pct_seed42/ours_aircraft_10pct_cost_1_20_seed012_60h_uchida')
CONTROL_REL = Path(str(REFERENCE_REL).replace('cost_1_20_', 'cost_1_100_'))
OWN = ('cost100_protocol.py', 'train.py', 'prepare_jobs.py', 'audit_prepared.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, str):value = value.encode()
    if path.exists():
        if path.read_bytes() != value:raise ValueError('Refusing to replace a different artifact: ' + str(path))
    else:path.write_bytes(value)


def load_protocol(snapshot):
    sys.path.insert(0, str(Path(snapshot) / 'experiments/ours_aircraft_cost100_uchida'))
    import cost100_protocol
    return cost100_protocol


def prepare():
    if PROJECT != Path('/home/pj25001010/ku50002098/ICIP_4/src') or Path.home() != PROJECT.parents[1]:
        raise ValueError('Prepare this scope only on the Uchida account')
    control, source_control = PROJECT / CONTROL_REL, PROJECT / REFERENCE_REL
    receipt = json.loads((source_control / 'submission_receipt.json').read_text())
    if {j['training_seed'] for j in receipt['jobs']} != {0, 1, 2} or len(receipt['jobs']) != 3:
        raise ValueError('Expected the exact three reviewed cost-1/20 references')
    source_audit = json.loads((source_control / 'cpu_integration_audit.json').read_text())
    if source_audit['status'] != 'PASS' or source_audit['source_snapshot'] != receipt['source_snapshot']:
        raise ValueError('The cost-1/20 reference has not passed its integration audit')
    for job in receipt['jobs']:
        if sha(job['plan_path']) != job['plan_sha256']:
            raise ValueError('The cost-1/20 reference plan changed')
        subprocess.run(['sha256sum', '--check', '--quiet', job['checksums']], check=True)
    first = json.loads(Path(receipt['jobs'][0]['plan_path']).read_text())
    contents = {}
    for name, digest in first['snapshot_sha256'].items():
        path = Path(first['snapshot_root']) / name
        if sha(path) != digest:raise ValueError('The reference source changed: ' + name)
        contents[name] = path.read_bytes()
    for name in OWN:contents['experiments/ours_aircraft_cost100_uchida/' + name] = (HERE / name).read_bytes()
    hashes = {name:hashlib.sha256(value).hexdigest() for name,value in contents.items()}
    identifier = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    snapshot = control / 'code' / identifier / 'src'
    for name,value in contents.items():immutable(snapshot / name, value)
    protocol = load_protocol(snapshot)
    from ours_no_t_matched import command_for
    runtime, python = Path(receipt['runtime_script']), Path(receipt['runtime_python'])
    jobs = []
    for original in receipt['jobs']:
        base = json.loads(Path(original['plan_path']).read_text())
        plan = protocol.build_plan(base, snapshot, hashes)
        protocol.verify_plan(plan)
        seed = plan['training_seed']
        output = Path(plan['variants']['w_T']['output_dir'])
        if output.exists() and any(output.iterdir()):raise ValueError('Existing cost-1/100 output: ' + str(output))
        plan_path = Path(plan['plan_path'])
        immutable(plan_path, json.dumps(plan, indent=2, sort_keys=True) + '\n')
        folder = control / 'jobs' / identifier / ('uc100a%d_4g' % seed)
        path, log, checksum = folder / 'job.sh', folder / 'job.out', folder / 'inputs.sha256'
        checks = dict(plan['input_sha256'])
        checks.update({str(snapshot/name):digest for name,digest in hashes.items()})
        checks.update({str(runtime):sha(runtime), str(plan_path):sha(plan_path)})
        # Preserve the input/runtime checks from cost 1/20, including the local Aircraft metadata.
        for line in Path(original['checksums']).read_text().splitlines():
            digest, name = line.split(None, 1)
            checks.setdefault(name.strip(), digest)
        immutable(checksum, ''.join('%s  %s\n' % (digest,name) for name,digest in sorted(checks.items())))
        command = command_for(plan['variants']['w_T']['args'])
        command[0] = str(python)
        command[1] = str(snapshot / 'experiments/ours_aircraft_cost100_uchida/train.py')
        name = 'uc100a%d_4g' % seed
        script = '\n'.join([
            '#!/bin/bash', '#PJM -N ' + name, '#PJM -L rscgrp=b-batch', '#PJM -L node=1',
            '#PJM -L elapse=60:00:00', '#PJM -j', '#PJM -o ' + str(log), '', 'set -eo pipefail',
            'cd ' + shlex.quote(str(PROJECT)), 'source ' + shlex.quote(str(runtime)),
            'if type module >/dev/null 2>&1; then module load cuda; fi',
            'sha256sum --check --quiet ' + shlex.quote(str(checksum)),
            'export ICIP4_PROJECT_ROOT=' + shlex.quote(str(PROJECT)),
            'export ROUND0_FRACTION_PLAN=' + shlex.quote(str(plan_path)),
            'export ROUND0_FRACTION_VARIANT=w_T',
            'export ICIP4_VCR_CONTROL=' + shlex.quote(str(folder)),
            shlex.join([str(python), '-u', str(snapshot / 'experiments/parallel_vcr/gpu_validation.py'), '--output', str(folder / 'gpu_validation.json')]),
            'exec ' + shlex.join(command), ''])
        immutable(path, script);path.chmod(0o755)
        subprocess.run(['bash', '-n', str(path)], check=True)
        jobs.append(dict(key='aircraft/10/cost1over100/seed%d/w_T' % seed, dataset='aircraft', percent=10,
            training_seed=seed, variant='w_T', source_job_id=None, account='genkai-uchida',
            args=plan['variants']['w_T']['args'], output_dir=str(output), job_name=name,
            job_path=str(path), job_sha256=sha(path), control=str(folder), log_path=str(log),
            plan_path=str(plan_path), plan_sha256=sha(plan_path), checksums=str(checksum),
            queue='b-batch', node=1, gpus=4, main_training_gpus=1, elapse='60:00:00',
            resume_policy=plan['resume_policy']))
    record = dict(status='PREPARED_NOT_SUBMITTED', account='genkai-uchida', jobs=jobs, submitted_jobs={},
        source_snapshot=str(snapshot), runtime_script=str(runtime), runtime_python=str(python),
        runtime_overlay=receipt['runtime_overlay'], expected_packages=receipt['expected_packages'],
        authorization='Prepare and thoroughly verify three cost-1/100 jobs; submission not requested',
        source_cost20_receipt=str(source_control / 'submission_receipt.json'), automatic_resubmission=False)
    immutable(control / 'submission_receipt.json', json.dumps(record, indent=2, sort_keys=True) + '\n')
    verify()
    print('PREPARED_3_AIRCRAFT_COST100_JOBS_NO_SUBMISSION', flush=True)


def verify():
    record = json.loads((PROJECT / CONTROL_REL / 'submission_receipt.json').read_text())
    if len(record['jobs']) != 3 or {j['training_seed'] for j in record['jobs']} != {0, 1, 2}:
        raise ValueError('Expected exactly three cost-1/100 seeds')
    if record['submitted_jobs'] or record['status'] != 'PREPARED_NOT_SUBMITTED':
        raise ValueError('This preparation verifier expects unsubmitted jobs')
    protocol = load_protocol(record['source_snapshot'])
    for job in record['jobs']:
        if sha(job['job_path']) != job['job_sha256'] or sha(job['plan_path']) != job['plan_sha256']:
            raise ValueError('A prepared job or plan changed')
        plan = json.loads(Path(job['plan_path']).read_text());protocol.verify_plan(plan)
        if job['args'] != plan['variants']['w_T']['args']:raise ValueError('Receipt arguments differ from the plan')
        subprocess.run(['bash', '-n', job['job_path']], check=True)
        subprocess.run(['sha256sum', '--check', '--quiet', job['checksums']], check=True)
    print('VERIFIED_THREE_AIRCRAFT_COST100_JOBS', flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    control = PROJECT / CONTROL_REL;control.mkdir(parents=True, exist_ok=True)
    with (control / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify() if args.verify else prepare()
