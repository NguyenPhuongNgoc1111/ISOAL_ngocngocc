"""Prepare a separate 72-hour resource revision of the audited Uchida jobs."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def immutable(path, data, executable=False):
    path = Path(path)
    if isinstance(data, str):
        data = data.encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Refusing to replace different revision data: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(data)
    if executable:
        path.chmod(0o755)


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True) + '\n').encode()


def main():
    if Path.home() != Path('/home/pj25001010/ku50002098'):
        raise ValueError('Use the inspected Uchida account')
    original_control = Path.home() / 'ICIP_4/src/result/B_100/control/validation_5pct_seed42/uchida_mammal_insect_4gpu'
    old = json.loads((original_control / 'prepared_jobs.json').read_text())
    if len(old['jobs']) != 36:
        raise ValueError('Expected exactly 36 original configurations')
    gpu = json.loads(Path(old['gpu_preflight']['result_path']).read_text())
    if gpu['status'] != 'PASS' or len(gpu['gpus']) != 4:
        raise ValueError('The previously approved four-GPU validation did not pass')
    control = original_control / 'revisions/72h'
    old_source = Path(old['source_snapshot'])
    reference_plan = json.loads(Path(old['plans'][0]['path']).read_text())
    contents = {}
    for relative, digest in reference_plan['snapshot_sha256'].items():
        source = old_source / relative
        if sha256(source) != digest:
            raise ValueError(f'Frozen Bise source changed: {relative}')
        data = source.read_bytes()
        if relative == 'experiments/validation_5pct/protocol.py':
            if data.count(b'ELAPSE = "60:00:00"') != 1:
                raise ValueError('Unexpected walltime policy source')
            data = data.replace(b'ELAPSE = "60:00:00"', b'ELAPSE = "72:00:00"')
        elif relative == 'experiments/validation_5pct/test_resume_support.py':
            if data.count(b'self.assertEqual(ELAPSE, "60:00:00")') != 1:
                raise ValueError('Unexpected walltime policy test')
            data = data.replace(b'test_60_hours_policy_', b'test_72_hours_policy_')
            data = data.replace(b'self.assertEqual(ELAPSE, "60:00:00")',
                                b'self.assertEqual(ELAPSE, "72:00:00")')
        contents[relative] = data
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    release_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    source = control / 'code' / release_id / 'src'
    for name, data in contents.items():
        immutable(source / name, data)
    changed = [name for name, digest in hashes.items()
               if digest != reference_plan['snapshot_sha256'][name]]
    if set(changed) != {'experiments/validation_5pct/protocol.py',
                        'experiments/validation_5pct/test_resume_support.py'}:
        raise ValueError('This revision may change only walltime policy and its assertion')
    for name, digest in reference_plan['core_code_sha256'].items():
        if hashes[name] != digest:
            raise ValueError(f'Scientific training implementation changed: {name}')

    overlay = Path(old['runtime_overlay'])
    overlay_files = json.loads((overlay / 'bise_user_runtime_manifest.json').read_text())['files']
    revised_plans, plan_map = [], {}
    for entry in old['plans']:
        if sha256(entry['path']) != entry['sha256']:
            raise ValueError('Original Uchida plan changed')
        plan = json.loads(Path(entry['path']).read_text())
        plan_path = control / 'plans' / plan['dataset'] / f"r{plan['percent']}/seed{plan['training_seed']}/paired_plan.json"
        plan.update(plan_path=str(plan_path), snapshot_root=str(source), snapshot_sha256=hashes,
                    elapse='72:00:00', resource_revision='72-hour scheduler limit; scientific arguments unchanged')
        immutable(plan_path, encoded(plan))
        plan_map[entry['path']] = plan
        revised_plans.append(dict(path=str(plan_path), sha256=sha256(plan_path),
                                  source_path=entry['source_path'], source_sha256=entry['source_sha256']))

    jobs = []
    for job in old['jobs']:
        if sha256(job['job_path']) != job['job_sha256']:
            raise ValueError('Original Uchida job changed')
        plan = plan_map[job['plan_path']]
        if job['args'] != plan['variants'][job['variant']]['args']:
            raise ValueError('A scientific argument changed')
        output = Path(job['output_dir'])
        if output.exists() and any(output.iterdir()):
            raise ValueError(f'Refusing a new run over existing output: {output}')
        name = job['job_name'].replace('u5', 'u72', 1)
        folder = control / 'jobs' / name
        path = folder / 'job.sh'
        script = Path(job['job_path']).read_text()
        if script.count('#PJM -L elapse=60:00:00\n') != 1:
            raise ValueError('Unexpected source job walltime')
        script = script.replace('#PJM -L elapse=60:00:00\n', '#PJM -L elapse=72:00:00\n')
        script = script.replace(f"#PJM -N {job['job_name']}\n", f'#PJM -N {name}\n')
        script = script.replace(job['control'], str(folder))
        script = script.replace(job['plan_path'], plan['plan_path'])
        script = script.replace(str(old_source), str(source))
        immutable(path, script, executable=True)
        checksum = folder / 'inputs.sha256'
        checks = dict(plan['input_sha256'])
        checks.update({str(source / relative): digest for relative, digest in hashes.items()})
        checks.update({plan['plan_path']: sha256(plan['plan_path']),
                       old['runtime_script']: sha256(old['runtime_script']), str(path): sha256(path)})
        checks.update({str(overlay / relative): digest for relative, digest in overlay_files.items()})
        immutable(checksum, ''.join(f'{digest}  {relative}\n' for relative, digest in sorted(checks.items())))
        subprocess.run(['bash', '-n', str(path)], check=True)
        revised = copy.deepcopy(job)
        revised.update(job_name=name, job_path=str(path), job_sha256=sha256(path),
                       plan_path=plan['plan_path'], control=str(folder), checksums=str(checksum),
                       elapse='72:00:00')
        jobs.append(revised)
    record = copy.deepcopy(old)
    record.update(status='prepared_72h_not_submitted', control=str(control), source_snapshot=str(source),
                  jobs=jobs, plans=revised_plans, elapse='72:00:00',
                  resource_revision=dict(source_bundle=str(original_control / 'prepared_jobs.json'),
                                         source_bundle_sha256=sha256(original_control / 'prepared_jobs.json'),
                                         changed_code_files=changed, scientific_core_identical=True),
                  inherited_gpu_validation=dict(job_id='7665671', result_path=old['gpu_preflight']['result_path'],
                                                 GPU_algorithm_code_identical=True))
    immutable(control / 'prepared_jobs.json', encoded(record))
    print('UCHIDA_36_JOBS_72H_PREPARED_NOT_SUBMITTED', str(control), flush=True)


if __name__ == '__main__':
    main()
