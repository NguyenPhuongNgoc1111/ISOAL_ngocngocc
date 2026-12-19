"""Prepare and verify exactly 30 matched jobs; this script never submits jobs."""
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

HERE = Path(__file__).resolve().parent
PROJECT = Path('/home/pj25001010/ku50002098/ICIP_4/src')
REFERENCE_REL = Path('result/B_100/control/validation_5pct_seed42/uchida_mammal_insect_4gpu/revisions/72h')
CONTROL_REL = Path('result/B_100/control/validation_5pct_seed42/mammal_insect_10pct_seed012_72h')
OWN = ('matched_protocol.py', 'prepare_jobs.py', 'train.py', 'audit_prepared.py', 'test_methods.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Refusing to replace different prepared data: ' + str(path))
    else:
        with path.open('xb') as stream:
            stream.write(data)


def encoded(value):
    return json.dumps(value, indent=2, sort_keys=True) + '\n'


def load_protocol(source):
    sys.path.insert(0, str(Path(source) / 'experiments/mammal_insect_10pct'))
    import matched_protocol
    return matched_protocol


def prepare():
    if PROJECT != Path('/home/pj25001010/ku50002098/ICIP_4/src') or Path.home() != PROJECT.parents[1]:
        raise ValueError('Prepare only on the authorized Uchida account')
    control, ref_control = PROJECT / CONTROL_REL, PROJECT / REFERENCE_REL
    original = json.loads((ref_control / 'prepared_jobs.json').read_text())
    submitted = json.loads((ref_control / 'submission_receipt.json').read_text())
    audit = json.loads((ref_control / 'cpu_audit.json').read_text())
    if audit['status'] != 'PASS' or submitted.get('submitted_count') != 36:
        raise ValueError('Expected the audited, submitted 36-job Uchida reference')
    references = {}
    plan_entries = {entry['path']: entry for entry in original['plans']}
    for job in original['jobs']:
        if job['percent'] != 10 or job['variant'] != 'w_T':
            continue
        key = job['dataset'], job['training_seed']
        entry = plan_entries[job['plan_path']]
        if sha(entry['path']) != entry['sha256']:
            raise ValueError('An existing Ours reference plan changed')
        references[key] = json.loads(Path(entry['path']).read_text())
    if set(references) != {(ds,s) for ds in ('mammal','insect_mini') for s in (0,1,2)}:
        raise ValueError('Expected exactly six R0=10% paired Ours references')
    first = next(iter(references.values()))
    contents = {}
    for name, digest in first['snapshot_sha256'].items():
        path = Path(first['snapshot_root']) / name
        if sha(path) != digest:
            raise ValueError('Reference frozen code changed: ' + name)
        contents[name] = path.read_bytes()
    for reference in references.values():
        if reference['snapshot_sha256'] != first['snapshot_sha256']:
            raise ValueError('References use different scientific source snapshots')
    for name in OWN:
        contents['experiments/mammal_insect_10pct/' + name] = (HERE / name).read_bytes()
    hashes = {name:hashlib.sha256(data).hexdigest() for name,data in contents.items()}
    identifier = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    source = control / 'code' / identifier / 'src'
    for name, data in contents.items():
        immutable(source / name, data)
    protocol = load_protocol(source)
    from ours_no_t_matched import command_for
    runtime, python = Path(original['runtime_script']), Path(original['runtime_python'])
    overlay = Path(original['runtime_overlay'])
    overlay_manifest = overlay / 'bise_user_runtime_manifest.json'
    runtime_files = json.loads(overlay_manifest.read_text())['files']
    jobs = []
    for dataset in ('mammal', 'insect_mini'):
        for configuration, spec in protocol.CONFIGS.items():
            for seed in (0,1,2):
                reference = references[dataset,seed]
                plan = protocol.build_plan(reference, configuration, source, hashes)
                protocol.verify_plan(plan)
                variant = spec['variant']
                args = plan['variants'][variant]['args']
                output = Path(args['output_dir'])
                if output.exists() and any(output.iterdir()):
                    raise ValueError('New output already contains data: ' + str(output))
                plan_path = Path(plan['plan_path'])
                immutable(plan_path, encoded(plan))
                name = 'u%s%s%d_4g' % (dataset[0], spec['short'], seed)
                folder = control / 'jobs' / identifier / name
                path, checksum = folder / 'job.sh', folder / 'inputs.sha256'
                log = folder / 'job.out'
                checks = dict(plan['input_sha256'])
                checks.update({str(source/n):digest for n,digest in hashes.items()})
                checks.update({str(runtime):sha(runtime), str(plan_path):sha(plan_path), str(overlay_manifest):sha(overlay_manifest)})
                checks.update({str(overlay/n):digest for n,digest in runtime_files.items()})
                immutable(checksum, ''.join('%s  %s\n' % (digest,n) for n,digest in sorted(checks.items())))
                command = command_for(args)
                command[0] = str(python)
                command[1] = str(source / 'experiments/mammal_insect_10pct/train.py')
                script = '\n'.join([
                    '#!/bin/bash', '#PJM -N ' + name, '#PJM -L rscgrp=b-batch', '#PJM -L node=1',
                    '#PJM -L elapse=72:00:00', '#PJM -j', '#PJM -o ' + str(log), '', 'set -eo pipefail',
                    'cd ' + shlex.quote(str(PROJECT)), 'source ' + shlex.quote(str(runtime)),
                    'if type module >/dev/null 2>&1; then module load cuda; fi',
                    'sha256sum --check --quiet ' + shlex.quote(str(checksum)),
                    'export ICIP4_PROJECT_ROOT=' + shlex.quote(str(PROJECT)),
                    'export ROUND0_FRACTION_PLAN=' + shlex.quote(str(plan_path)),
                    'export ROUND0_FRACTION_VARIANT=' + variant,
                    'export ICIP4_VCR_CONTROL=' + shlex.quote(str(folder)),
                    shlex.join([str(python), '-u', str(source/'experiments/parallel_vcr/gpu_validation.py'),
                                '--output', str(folder/'gpu_validation.json')]),
                    'exec ' + shlex.join(command), ''])
                immutable(path, script)
                path.chmod(0o755)
                subprocess.run(['bash','-n',str(path)], check=True)
                jobs.append(dict(key=protocol.job_key(dataset,seed,configuration), dataset=dataset,
                    configuration=configuration, percent=10, training_seed=seed, variant=variant,
                    account='genkai-uchida', source_job_id=None, args=args, output_dir=str(output),
                    job_name=name, job_path=str(path), job_sha256=sha(path), control=str(folder),
                    log_path=str(log), plan_path=str(plan_path), plan_sha256=sha(plan_path),
                    checksums=str(checksum), queue='b-batch', node=1, gpus=4, main_training_gpus=1,
                    elapse='72:00:00', resume_policy=plan['resume_policy']))
    if ({(j['dataset'],j['configuration'],j['training_seed']) for j in jobs} != protocol.scope()
            or len(jobs) != 30 or len({j['output_dir'] for j in jobs}) != 30):
        raise ValueError('Expected exactly 30 distinct, matched configurations')
    record = dict(status='PREPARED_NOT_SUBMITTED', account='genkai-uchida', project=str(PROJECT),
        source_snapshot=str(source), reference_prepared_jobs=str(ref_control/'prepared_jobs.json'),
        runtime_script=str(runtime), runtime_python=str(python), runtime_overlay=str(overlay),
        expected_packages=original['expected_packages'], jobs=jobs, submitted_jobs={}, submitted_count=0,
        authorization='Create and verify matched Mammal/Insect ISOAL, ICIP +/- T and Ours cost sweeps; submission not requested',
        automatic_resubmission=False, unchanged_scientific_core=True)
    immutable(control / 'submission_receipt.json', encoded(record))
    table = io.StringIO(newline='')
    fields = ['dataset','configuration','training_seed','variant','job_name','job_path','output_dir','elapse']
    writer = csv.DictWriter(table, fieldnames=fields, extrasaction='ignore')
    writer.writeheader(); writer.writerows(jobs)
    immutable(control / 'job_summary.csv', table.getvalue())
    verify()
    print('PREPARED_EXACTLY_30_MATCHED_JOBS_NO_SUBMISSION', str(control), flush=True)


def verify():
    record = json.loads((PROJECT / CONTROL_REL / 'submission_receipt.json').read_text())
    protocol = load_protocol(record['source_snapshot'])
    jobs = record['jobs']
    if (len(jobs) != 30 or {(j['dataset'],j['configuration'],j['training_seed']) for j in jobs} != protocol.scope()
            or len({j['output_dir'] for j in jobs}) != 30):
        raise ValueError('The reviewed 30-job scope changed')
    if record['status'] != 'PREPARED_NOT_SUBMITTED' or record['submitted_jobs'] or record['submitted_count'] != 0:
        raise ValueError('This preparation verifier expects unsubmitted jobs')
    for job in jobs:
        if sha(job['job_path']) != job['job_sha256'] or sha(job['plan_path']) != job['plan_sha256']:
            raise ValueError('A prepared job or plan changed')
        plan = json.loads(Path(job['plan_path']).read_text())
        protocol.verify_plan(plan)
        if job['args'] != plan['variants'][job['variant']]['args']:
            raise ValueError('Receipt arguments differ from the reviewed plan')
        subprocess.run(['bash','-n',job['job_path']], check=True)
        subprocess.run(['sha256sum','--check','--quiet',job['checksums']], check=True)
    print('VERIFIED_ALL_30_MATCHED_JOBS', flush=True)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    control = PROJECT / CONTROL_REL
    control.mkdir(parents=True, exist_ok=True)
    with (control/'prepare.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify() if args.verify else prepare()
