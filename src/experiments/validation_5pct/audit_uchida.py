"""Audit the prepared Uchida jobs on CPU without submitting or training jobs."""
import argparse
import copy
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    options = parser.parse_args()
    control = options.control.resolve()
    bundle = json.loads((control / 'prepared_jobs.json').read_text())
    source = Path(bundle['source_snapshot'])
    sys.path[:0] = [str(source), str(source / 'experiments/validation_5pct'),
                   str(source / 'experiments/parallel_vcr'),
                   str(source / 'experiments/transition_diagnostics')]
    import numpy as np
    import torch
    import torchvision
    import timm
    from protocol import DATA, PROTOCOL, install_validation, verify_plan
    from round0_fraction_sweep_protocol import install_fraction_initialization
    from ours_no_t_matched import command_for, sha256
    import arguments
    import loader
    import run as engine

    versions = {name: importlib.metadata.version(name) for name in bundle['expected_packages']}
    if versions != bundle['expected_packages']:
        raise ValueError(f'Runtime versions differ from Bise: {versions}')
    if str(Path(sys.executable)) != bundle['runtime_python']:
        raise ValueError('The matching shared Python interpreter was not selected')
    overlay = Path(bundle['runtime_overlay'])
    overlay_manifest = json.loads((overlay / 'bise_user_runtime_manifest.json').read_text())
    for name, digest in overlay_manifest['files'].items():
        if sha256(overlay / name) != digest:
            raise ValueError(f'Copied runtime file changed: {name}')
    print('UCHIDA_MATCHING_RUNTIME_PASS', json.dumps(versions), flush=True)
    os.chdir(bundle['project'])
    plans = {}
    for entry in bundle['plans']:
        if sha256(entry['path']) != entry['sha256'] or sha256(entry['source_path']) != entry['source_sha256']:
            raise ValueError('A reviewed source or target plan changed')
        plan = json.loads(Path(entry['path']).read_text())
        original = json.loads(Path(entry['source_path']).read_text())
        verify_plan(plan)
        for variant, config in plan['variants'].items():
            differences = {k for k in config['args']
                           if config['args'][k] != original['variants'][variant]['args'][k]}
            if differences != {'output_dir'}:
                raise ValueError('Arguments differ from Bise beyond the output path')
        plans[entry['path']] = plan
    arguments.set_device = lambda args: args.device
    originals = {name: getattr(engine, name) for name in
                 ('parse_option', 'write_run_manifest', 'query', 'ROUND0_SAMPLES_PER_CLASS',
                  'validate_round0_indices', 'initial_aircraft', 'initial_mammal', 'initial_insect_mini')}
    original_split = loader.split_val_per_class
    cli_count = 0
    for job in bundle['jobs']:
        subprocess.run(['bash', '-n', job['job_path']], check=True)
        if sha256(job['job_path']) != job['job_sha256']:
            raise ValueError('A generated job script changed')
        subprocess.run(['sha256sum', '--check', '--quiet', job['checksums']], check=True)
        sys.argv = command_for(job['args'])[1:]
        if vars(originals['parse_option']()) != job['args']:
            raise ValueError('The actual frozen CLI parser disagrees with the reviewed settings')
        cli_count += 1
    if cli_count != 36:
        raise ValueError('Expected 36 CLI configurations')
    print('UCHIDA_ALL_36_FROZEN_CLI_PASS', flush=True)

    native_checks = []
    for dataset in ('mammal', 'insect_mini'):
        plan = next(p for p in plans.values() if p['dataset'] == dataset)
        os.environ.update(plan['environment'])
        if dataset == 'mammal':
            from mammal import load_mammal_metadata
            values = load_mammal_metadata(use_vlm_labels=True)
        else:
            from insect_mini import load_insect_mini_metadata
            values = load_insect_mini_metadata(use_vlm_labels=True)
        for kind, observed in zip(('full', 'weak_gt', 'weak_pred', 'full_pred'), values[3:7]):
            np.testing.assert_array_equal(observed, np.load(plan['source_labels'][kind], allow_pickle=False))
        native_checks.append(dataset)
        print('UCHIDA_NATIVE_GEMINI_ORDER_PASS', dataset, flush=True)

    integration = []
    for job in bundle['jobs']:
        if job['training_seed'] != 0:
            continue
        for name, value in originals.items():
            setattr(engine, name, value)
        loader.split_val_per_class = original_split
        plan = copy.deepcopy(plans[job['plan_path']])
        dataset, variant = job['dataset'], job['variant']
        os.environ.update(plan['environment'])
        labels = {kind: np.load(path, allow_pickle=False) for kind, path in plan['source_labels'].items()}
        split = json.loads(Path(plan['split_plan_path']).read_text())
        train_indices = np.load(split['train_indices'], allow_pickle=False)
        validation_indices = np.load(split['validation_indices'], allow_pickle=False)
        image_ids = np.arange(DATA[dataset]['source'], dtype=np.int64)
        test_ids = np.arange(split['official_test_audit']['test_count'], dtype=np.int64)

        def source_arrays(**kwargs):
            if not kwargs['use_vlm_labels']:
                raise ValueError('VLM labels were unexpectedly disabled')
            return (image_ids, labels['full'], labels['weak_gt'], labels['weak_pred'],
                    labels['full_pred'], test_ids, test_ids % DATA[dataset]['full'],
                    test_ids % DATA[dataset]['weak'])

        function = ('load_inat21_mammal_as_numpy' if dataset == 'mammal'
                    else 'load_inat21_insect_mini_as_numpy')
        previous_source = getattr(loader, function)
        setattr(loader, function, source_arrays)
        try:
            with tempfile.TemporaryDirectory(prefix='cpu_audit_', dir=control) as directory:
                temporary = Path(directory)
                plan['variants'][variant]['output_dir'] = str(temporary)
                plan['variants'][variant]['args']['output_dir'] = str(temporary)
                hook = install_validation(engine, plan, variant, install_fraction_initialization)
                sys.argv = command_for(plan['variants'][variant]['args'])[1:]
                args = engine.parse_option()
                X, y, X_val, y_val, X_test, _ = engine.download_dataset(dataset, use_vlm_labels=True)
                np.testing.assert_array_equal(X, train_indices)
                np.testing.assert_array_equal(X_val, validation_indices)
                np.testing.assert_array_equal(X_test, test_ids)
                for kind in labels:
                    np.testing.assert_array_equal(y[kind], labels[kind][train_indices])
                    np.testing.assert_array_equal(y_val[kind], labels[kind][validation_indices])
                initial_path = Path(plan['initial_path'])
                initial = getattr(engine, f'initial_{dataset}')(
                    labels_full=y['full'], k=None, seed=17,
                    save_dir=str(initial_path.parent), index_filename=initial_path.name)
                allocation = engine.query(
                    round=0, budget=100, cost_weak=.02, X_train=X, y_train=y,
                    annotation_type=np.zeros(len(X), dtype=int), val_loader=None, model=None,
                    num_classes=DATA[dataset]['full'], num_super_classes=DATA[dataset]['weak'],
                    optimizer='adam', lr=3e-5, image_size=224, batch_size=32, num_workers=4,
                    num_epochs=50, uncertainty='margin', device='cpu',
                    round0_full_path=str(initial_path),
                    transition_matrix_weak_path=str(temporary / 'weak.npy'),
                    transition_matrix_full_path=str(temporary / 'full.npy'),
                    use_transition_matrix=variant == 'w_T', transition_matrix_smoothing_alpha=0.,
                    seed=0, ai_full_to_weak_mode='none', transition_matrix_source='round0')
                np.testing.assert_array_equal(np.flatnonzero(allocation == 3), np.sort(initial))
                if len(hook.calls) != 1:
                    raise ValueError('The actual loader did not apply the reviewed split exactly once')
                engine.write_run_manifest(args, y, 'VLM-Weak', .02, str(initial_path))
                actual = json.loads((temporary / 'run_manifest.json').read_text())
                if (actual['validation_split']['protocol'] != PROTOCOL
                        or actual['round0_selection']['human_full_count'] != len(initial)):
                    raise ValueError('Runtime provenance differs from the reviewed split/R0')
        finally:
            setattr(loader, function, previous_source)
        integration.append(dict(dataset=dataset, percent=job['percent'], variant=variant,
                                train=len(X), validation=len(X_val), initial=len(initial), status='PASS'))
        print('UCHIDA_LOADER_R0_T_MANIFEST_PASS', job['key'], flush=True)
    if len(integration) != 12:
        raise ValueError('Expected twelve T/no-T data integration cases')
    for name, value in originals.items():
        setattr(engine, name, value)
    loader.split_val_per_class = original_split
    report = dict(status='PASS', checked_at=datetime.datetime.now().astimezone().isoformat(),
                  versions=versions, cli_configurations=cli_count, paired_plans=len(plans),
                  runtime_files_verified=len(overlay_manifest['files']), native_label_order_checks=native_checks,
                  integration_checks=integration, gpu_execution_tested=False, jobs_submitted=0,
                  image_loading='Image identifiers substituted on login node; full file inventory audited separately')
    (control / 'cpu_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print('UCHIDA_CPU_AUDIT_PASS', json.dumps({k: v for k, v in report.items() if k != 'integration_checks'}), flush=True)


if __name__ == '__main__':
    main()
