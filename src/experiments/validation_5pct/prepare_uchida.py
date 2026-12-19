"""Prepare 36 Uchida jobs from reviewed Bise plans; never submit or delete jobs."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

BISE_HOME = Path('/home/pj25000145/ku50002315')
UCHIDA_HOME = Path('/home/pj25001010/ku50002098')
RELATIVE_CONTROL = Path('result/B_100/control/validation_5pct_seed42')
EXPECTED_PACKAGES = {
    'torch': '2.7.1+cu118', 'torchvision': '0.22.1+cu118',
    'timm': '1.0.22', 'numpy': '2.0.2', 'Pillow': '11.3.0',
    'scipy': '1.13.1', 'scikit-learn': '1.6.1', 'pandas': '2.3.3',
    'huggingface-hub': '1.1.5', 'safetensors': '0.7.0', 'requests': '2.32.5',
}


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
            raise ValueError(f'Refusing to replace a different prepared artifact: {path}')
    else:
        with path.open('xb') as stream:
            stream.write(data)
    if executable:
        path.chmod(0o755)


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + '\n').encode()


def prepare(project, source_control, control):
    if Path.home() != UCHIDA_HOME or project != UCHIDA_HOME / 'ICIP_4/src':
        raise ValueError('This preparer is restricted to the inspected Uchida account/project')
    overlay = control / 'runtime/site-packages'
    overlay_manifest = json.loads((overlay / 'bise_user_runtime_manifest.json').read_text())
    for name, digest in overlay_manifest['files'].items():
        if sha256(overlay / name) != digest:
            raise ValueError(f'Runtime overlay differs from Bise: {name}')
    source_receipt = json.loads((source_control / 'submission_receipt.json').read_text())
    source = Path(source_receipt['source_snapshot'])
    sys.path[:0] = [str(source), str(source / 'experiments/validation_5pct'),
                   str(source / 'experiments/parallel_vcr'),
                   str(source / 'experiments/transition_diagnostics')]
    from protocol import output_path, verify_plan
    from ours_no_t_matched import command_for

    # The original manifest writer also records relative label paths.
    for relative in ('result/mammal', 'result/Gemini_label/mammal',
                     'result/Gemini_label/insect_mini'):
        link, target = project / relative, BISE_HOME / 'ICIP_4/src' / relative
        if not target.is_dir():
            raise FileNotFoundError(target)
        if link.is_symlink() or link.exists():
            if link.resolve() != target.resolve():
                raise ValueError(f'Existing Uchida labels point elsewhere: {link}')
        else:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target, target_is_directory=True)

    python = BISE_HOME / 'miniconda3/envs/genkai/bin/python'
    runtime = control / 'runtime.sh'
    runtime_text = (
        '#!/bin/bash\n'
        '[[ "$(id -un)" == "ku50002098" ]] || { echo "Use the Uchida account." >&2; return 1; }\n'
        'unset PYTHONUSERBASE\n'
        'export PYTHONNOUSERSITE=1\n'
        f'export PYTHONPATH={shlex.quote(str(overlay))}\n'
        'export PYTHONDONTWRITEBYTECODE=1\nexport PYTHONUNBUFFERED=1\n'
        'export HF_HUB_OFFLINE=1\nexport HF_HUB_DISABLE_TELEMETRY=1\n'
        f'export ICIP4_SHARED_PYTHON={shlex.quote(str(python))}\n')
    immutable(runtime, runtime_text, executable=True)
    gpu_dir = control / 'gpu_preflight'
    gpu_dir.mkdir(parents=True, exist_ok=True)
    gpu_report = gpu_dir / 'result.json'
    gpu_job = gpu_dir / 'job.sh'
    gpu_script = (
        '#!/bin/bash\n#PJM -N u4v_check\n#PJM -L rscgrp=b-batch\n'
        '#PJM -L node=1\n#PJM -L elapse=00:30:00\n#PJM -j\n'
        f'#PJM -o {gpu_dir / "job.out"}\n\nset -eo pipefail\n'
        f'cd {shlex.quote(str(project))}\nsource {shlex.quote(str(runtime))}\n'
        'if type module >/dev/null 2>&1; then module load cuda; fi\n'
        f'exec "$ICIP4_SHARED_PYTHON" {shlex.quote(str(source / "experiments/parallel_vcr/gpu_validation.py"))}'
        f' --output {shlex.quote(str(gpu_report))}\n')
    immutable(gpu_job, gpu_script, executable=True)
    subprocess.run(['bash', '-n', str(gpu_job)], check=True)

    jobs, plans = [], []
    for dataset in ('mammal', 'insect_mini'):
        for percent in (3, 5, 10):
            for seed in (0, 1, 2):
                original_path = source_control / 'plans' / dataset / f'r{percent}/seed{seed}/paired_plan.json'
                original = json.loads(original_path.read_text())
                verify_plan(original)
                plan = copy.deepcopy(original)
                plan_path = control / 'plans' / dataset / f'r{percent}/seed{seed}/paired_plan.json'
                plan['project_root'], plan['plan_path'] = str(project), str(plan_path)
                for variant, config in plan['variants'].items():
                    output = output_path(project, dataset, percent, seed, variant)
                    config['output_dir'] = config['args']['output_dir'] = str(output)
                    difference = {k for k in config['args']
                                  if config['args'][k] != original['variants'][variant]['args'][k]}
                    if difference != {'output_dir'}:
                        raise ValueError('Scientific training arguments changed')
                immutable(plan_path, json_bytes(plan))
                verify_plan(plan)
                plans.append(dict(path=str(plan_path), sha256=sha256(plan_path),
                                  source_path=str(original_path), source_sha256=sha256(original_path)))
                for variant, config in plan['variants'].items():
                    key = f'{dataset}/{percent}/seed{seed}/{variant}'
                    name = f'u5{dataset[0]}{percent}{"t" if variant == "w_T" else "n"}{seed}_4g'
                    folder = control / 'jobs' / name
                    folder.mkdir(parents=True, exist_ok=True)
                    job_path, checksum = folder / 'job.sh', folder / 'inputs.sha256'
                    command = command_for(config['args'])
                    command[0] = str(python)
                    command[1] = str(source / 'experiments/validation_5pct/train_validation.py')
                    script = (
                        f'#!/bin/bash\n#PJM -N {name}\n#PJM -L rscgrp=b-batch\n'
                        '#PJM -L node=1\n#PJM -L elapse=60:00:00\n#PJM -j\n'
                        f'#PJM -o {folder / "job.out"}\n\nset -eo pipefail\n'
                        f'cd {shlex.quote(str(project))}\nsource {shlex.quote(str(runtime))}\n'
                        'if type module >/dev/null 2>&1; then module load cuda; fi\n'
                        f'sha256sum --check --quiet {shlex.quote(str(checksum))}\n'
                        f'"$ICIP4_SHARED_PYTHON" -c '
                        + shlex.quote('import json; from pathlib import Path; '
                                      f'r=json.loads(Path({str(gpu_report)!r}).read_text()); '
                                      'assert r["status"]=="PASS" and len(r["gpus"])==4, "GPU preflight must pass first"')
                        + '\n'
                        f'export ICIP4_PROJECT_ROOT={shlex.quote(str(project))}\n'
                        f'export ROUND0_FRACTION_PLAN={shlex.quote(str(plan_path))}\n'
                        f'export ROUND0_FRACTION_VARIANT={variant}\n'
                        f'export ICIP4_VCR_CONTROL={shlex.quote(str(folder))}\n'
                        f'"$ICIP4_SHARED_PYTHON" {shlex.quote(str(source / "experiments/parallel_vcr/gpu_validation.py"))}'
                        f' --output {shlex.quote(str(folder / "gpu_validation.json"))}\n'
                        f'exec {shlex.join(command)}\n')
                    immutable(job_path, script, executable=True)
                    checks = dict(plan['input_sha256'])
                    checks.update({str(source / name): digest for name, digest in plan['snapshot_sha256'].items()})
                    checks.update({str(plan_path): sha256(plan_path), str(runtime): sha256(runtime),
                                   str(job_path): sha256(job_path)})
                    checks.update({str(overlay / name): digest for name, digest in overlay_manifest['files'].items()})
                    immutable(checksum, ''.join(f'{digest}  {name}\n' for name, digest in sorted(checks.items())))
                    subprocess.run(['bash', '-n', str(job_path)], check=True)
                    jobs.append(dict(key=key, dataset=dataset, percent=percent, training_seed=seed,
                                     variant=variant, args=config['args'], output_dir=config['output_dir'],
                                     plan_path=str(plan_path), job_name=name, job_path=str(job_path),
                                     job_sha256=sha256(job_path), checksums=str(checksum), control=str(folder),
                                     source_job_id=(source_receipt.get('submitted_jobs', {}).get(key) or {}).get('job_id'),
                                     queue='b-batch', node=1, gpus=4, elapse='60:00:00'))
    expected_scope = {(d, p, s, v) for d in ('mammal', 'insect_mini') for p in (3, 5, 10)
                      for s in (0, 1, 2) for v in ('w_T', 'w_o_T')}
    if len(jobs) != 36 or {(j['dataset'], j['percent'], j['training_seed'], j['variant']) for j in jobs} != expected_scope:
        raise ValueError('Expected precisely the 36 Mammal/Insect configurations')
    record = dict(status='prepared_not_submitted', account='ku50002098', project=str(project),
                  control=str(control), source_control=str(source_control), source_snapshot=str(source),
                  runtime_script=str(runtime), runtime_python=str(python), runtime_overlay=str(overlay),
                  expected_packages=EXPECTED_PACKAGES, jobs=jobs, plans=plans,
                  gpu_preflight=dict(job_path=str(gpu_job), result_path=str(gpu_report),
                                     job_sha256=sha256(gpu_job), elapse='00:30:00', node=1, gpus=4),
                  automatic_resubmission=False, resume='Rerun the same reviewed job after it stops; committed rounds and VCR cache are reused.')
    immutable(control / 'prepared_jobs.json', json_bytes(record))
    print('UCHIDA_36_JOBS_PREPARED_NOT_SUBMITTED', str(control), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=UCHIDA_HOME / 'ICIP_4/src')
    parser.add_argument('--source-control', type=Path,
                        default=BISE_HOME / 'ICIP_4/src' / RELATIVE_CONTROL / 'experiments_seed012_parallel_vcr')
    parser.add_argument('--control', type=Path)
    options = parser.parse_args()
    control = options.control or options.project / RELATIVE_CONTROL / 'uchida_mammal_insect_4gpu'
    prepare(options.project.resolve(), options.source_control.resolve(), control.resolve())


if __name__ == '__main__':
    main()
