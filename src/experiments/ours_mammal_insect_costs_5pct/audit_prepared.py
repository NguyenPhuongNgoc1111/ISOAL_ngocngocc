"""Check real labels, original initialization, both T matrices, costs and recovery."""
import copy
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile


def main():
    source = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(Path(__file__).parent), str(source)]
    import cost_protocol as cost
    from prepare_jobs import verify
    from ours_no_t_matched import command_for
    from parallel_vcr import capture_rng, restore_rng
    from round0_fraction_sweep_protocol import install_fraction_initialization
    import arguments
    import loader
    import numpy as np
    import resume_support
    import run as engine
    import torch
    from model import set_model

    record = verify()
    control = cost.PROJECT / cost.CONTROL_REL
    assert source == Path(record['source_snapshot'])
    versions = {name: importlib.metadata.version(name) for name in record['expected_packages']}
    assert versions == record['expected_packages'] and str(Path(sys.executable)) == record['runtime_python']
    assert not any(os.environ.get(k) for k in ('PYTHONPATH', 'PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONNOUSERSITE'))
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    os.chdir(cost.PROJECT)
    arguments.set_device = lambda args: args.device
    originals = {key: getattr(engine, key) for key in ('parse_option', 'write_run_manifest', 'query',
        'ROUND0_SAMPLES_PER_CLASS', 'validate_round0_indices', 'initial_mammal', 'initial_insect_mini', 'download_dataset')}
    original_split = loader.split_val_per_class
    plans = {j['key']: json.loads(Path(j['plan_path']).read_text()) for j in record['jobs']}
    labels_by_dataset, native_checks = {}, []
    torch.set_num_threads(1)
    for dataset in cost.DATASETS:
        plan = next(p for p in plans.values() if p['dataset'] == dataset)
        os.environ.update(plan['environment'])
        if dataset == 'mammal':
            from mammal import load_mammal_metadata as native
        else:
            from insect_mini import load_insect_mini_metadata as native
        observed = native(use_vlm_labels=True)
        labels = {kind: np.load(path, allow_pickle=False) for kind, path in plan['source_labels'].items()}
        for kind, values in zip(('full', 'weak_gt', 'weak_pred', 'full_pred'), observed[3:7]):
            np.testing.assert_array_equal(values, labels[kind])
        labels_by_dataset[dataset] = labels
        spec = cost.validation.DATA[dataset]
        model = set_model('vit_b_16', spec['full'], spec['weak'])
        assert model.head_full.out_features == spec['full'] and model.head_weak.out_features == spec['weak']
        assert all(p.dtype == torch.float32 for p in model.parameters())
        del model
        native_checks.append(dict(dataset=dataset, source_train=len(labels['full']), status='PASS',
                                 original_Gemini_order=True, offline_ViT_heads_and_FP32=True))
        print('NATIVE_LABELS_OFFLINE_VIT_PASS', dataset, flush=True)

    checked, preflights, rejections = [], 0, 0
    for job in record['jobs']:
        for name, value in originals.items():
            setattr(engine, name, value)
        loader.split_val_per_class = original_split
        plan = plans[job['key']]
        reference = cost.verify_plan(plan)
        dataset, price = job['dataset'], 1. / job['cost_denominator']
        os.environ.update(plan['environment'])
        assert {k for k in job['args'] if job['args'][k] != reference['variants']['w_T']['args'][k]} == {'cost_weak', 'output_dir'}
        sys.argv = command_for(job['args'])[1:]
        assert vars(originals['parse_option']()) == job['args']
        if job['training_seed'] == 0:
            env = dict(os.environ, ROUND0_FRACTION_PLAN=job['plan_path'], ROUND0_FRACTION_VARIANT='w_T')
            subprocess.run([sys.executable, str(Path(__file__).parent / 'train.py'), '--preflight'], env=env, check=True)
            preflights += 1
        for field, value in [('cost_weak', .01 if price == .05 else .05), ('budget', 500),
                             ('batch_size', 64), ('num_rounds', 5), ('num_epochs', 10),
                             ('round0_selection_seed', 42), ('no_transition_matrix', True),
                             ('no_ai_full', True), ('no_vlm_labels', True),
                             ('transition_matrix_smoothing_alpha', .1)]:
            wrong = copy.deepcopy(plan)
            wrong['variants']['w_T']['args'][field] = value
            try:
                cost.verify_plan(wrong)
            except ValueError:
                rejections += 1
            else:
                raise AssertionError('An altered scientific setting was accepted: ' + field)
        data = cost.validation.DATA[dataset]
        labels = labels_by_dataset[dataset]
        split = json.loads(Path(plan['split_plan_path']).read_text())
        train, val = np.load(split['train_indices']), np.load(split['validation_indices'])
        source_ids, test_ids = np.arange(data['source']), np.arange(split['official_test_audit']['test_count'])

        def source_arrays(**kwargs):
            assert kwargs['use_vlm_labels'] is True
            return (source_ids, labels['full'], labels['weak_gt'], labels['weak_pred'], labels['full_pred'],
                    test_ids, test_ids % data['full'], test_ids % data['weak'])

        function = 'load_inat21_mammal_as_numpy' if dataset == 'mammal' else 'load_inat21_insect_mini_as_numpy'
        native_loader = getattr(loader, function)
        setattr(loader, function, source_arrays)
        try:
            with tempfile.TemporaryDirectory(prefix='ours_cost_R05_audit_') as directory:
                output = Path(directory)
                synthetic = copy.deepcopy(plan)
                config = synthetic['variants']['w_T']
                config['args']['output_dir'] = config['output_dir'] = str(output)
                hook = cost.validation.install_validation(engine, synthetic, 'w_T', install_fraction_initialization)
                sys.argv = command_for(config['args'])[1:]
                args = engine.parse_option()
                X, y, Xv, yv, Xt, yt = engine.download_dataset(dataset, use_vlm_labels=True)
                np.testing.assert_array_equal(X, train)
                np.testing.assert_array_equal(Xv, val)
                np.testing.assert_array_equal(Xt, test_ids)
                for kind in labels:
                    np.testing.assert_array_equal(y[kind], labels[kind][train])
                    np.testing.assert_array_equal(yv[kind], labels[kind][val])
                initial_path = Path(plan['initial_path'])
                initial = getattr(engine, 'initial_' + dataset)(y['full'], None, 17, str(initial_path.parent), initial_path.name)
                assert len(initial) == plan['initial_count'] and not np.intersect1d(train[initial], val).size
                weak_source, weak_price = engine.weak_annotation_configuration(args)
                assert (weak_source, weak_price) == ('VLM-Weak', price)
                paths = {kind: output / (kind + '.npy') for kind in ('weak', 'full')}
                allocation = engine.query(round=0, budget=100, cost_weak=price, X_train=X, y_train=y,
                    annotation_type=np.zeros(data['pool'], dtype=int), val_loader=None, model=None,
                    num_classes=data['full'], num_super_classes=data['weak'], optimizer='adam', lr=3e-5,
                    image_size=224, batch_size=32, num_workers=4, num_epochs=50, uncertainty='margin', device='cpu',
                    round0_full_path=str(initial_path), transition_matrix_weak_path=str(paths['weak']),
                    transition_matrix_full_path=str(paths['full']), use_transition_matrix=True,
                    transition_matrix_smoothing_alpha=0., seed=job['training_seed'], ai_full_to_weak_mode='none',
                    transition_matrix_source='round0')
                assert len(hook.calls) == 1
                np.testing.assert_array_equal(np.flatnonzero(allocation == 3), np.sort(initial))
                for kind in paths:
                    np.testing.assert_allclose(np.load(paths[kind]), np.load(reference['matrices'][kind]['path']), rtol=0, atol=1e-15)
                engine.write_run_manifest(args, y, weak_source, price, str(initial_path))
                manifest_path = output / 'run_manifest.json'
                manifest = json.loads(manifest_path.read_text())
                assert manifest['annotation_costs']['vlm_weak'] == manifest['annotation_costs']['vlm_full'] == price
                assert manifest['annotation_costs']['human_full'] == 1
                assert manifest['validation_split']['validation_count'] == data['val']
                assert manifest['round0_selection']['human_full_count'] == plan['initial_count']
                manifest['execution_backend'] = {'name': 'parallel_vcr_4gpu_v1'}
                manifest_path.write_text(json.dumps(manifest))
                checkpoints = output / 'checkpoints'; checkpoints.mkdir()
                checkpoint = dict(args=vars(args), round=1, annotation_type=allocation.copy(),
                    parallel_vcr_rng_state=capture_rng('cpu'), val_acc=20., test_acc=21.,
                    transition_matrix_weak=np.load(paths['weak']), transition_matrix_full=np.load(paths['full']))
                resume_support.checkpoint_row(checkpoint, synthetic, 'w_T', 1)
                torch.save(checkpoint, checkpoints / 'round_1_best.pt')
                changed = copy.deepcopy(checkpoint); changed['round'] = 2
                candidates = np.flatnonzero((allocation == 0) & (y['full_pred'] != -1))
                changed['annotation_type'][candidates[0]] = 2
                changed['parallel_vcr_rng_state'] = capture_rng('cpu')
                torch.save(changed, checkpoints / 'round_2_best.pt')
                (checkpoints / 'round_3_best.atomic_tmp').write_bytes(b'interrupted checkpoint')
                (output / 'round_metrics.csv').write_text('interrupted metrics')
                recovery = output / 'recovery'; recovery.mkdir()
                recovered = resume_support.recover_completed_rounds(synthetic, 'w_T', recovery)
                assert recovered['completed_rounds'] == 2 and recovered['next_R'] == 2
                restored = torch.load(checkpoints / 'latest.pt', map_location='cpu', weights_only=False)
                assert restored['args']['cost_weak'] == price
                restore_rng(changed['parallel_vcr_rng_state'], 'cpu')
                expected_rng = random.random(), np.random.random(), torch.rand(3)
                restore_rng(restored['parallel_vcr_rng_state'], 'cpu')
                observed_rng = random.random(), np.random.random(), torch.rand(3)
                assert expected_rng[:2] == observed_rng[:2]
                torch.testing.assert_close(expected_rng[2], observed_rng[2], rtol=0, atol=0)
                bad = copy.deepcopy(restored); bad['args']['cost_weak'] = .02
                try:
                    resume_support.checkpoint_row(bad, synthetic, 'w_T', 2)
                except ValueError:
                    pass
                else:
                    raise AssertionError('A checkpoint from another cost was accepted')
        finally:
            setattr(loader, function, native_loader)
            loader.split_val_per_class = original_split
        checked.append(dict(key=job['key'], dataset=dataset, denominator=job['cost_denominator'], seed=job['training_seed'],
            status='PASS', changed_arguments=['cost_weak', 'output_dir'], R0=plan['initial_count'],
            validation=data['val'], both_T_matrices_identical_to_cost50=True, original_initialization_reused=True,
            VLM_weak_and_full_cost=price, Human_full_cost=1., resume_preserves_cost_allocation_and_RNG=True))
        print('OURS_COST_SWEEP_INTEGRATION_PASS', job['key'], flush=True)
    for name, value in originals.items():
        setattr(engine, name, value)
    loader.split_val_per_class = original_split
    assert len(checked) == 12 and preflights == 4 and rejections == 120
    report = dict(status='PASS', source_snapshot=record['source_snapshot'],
        checked_at=datetime.datetime.now().astimezone().isoformat(), versions=versions,
        cli_checks=12, entrypoint_preflight_checks=preflights, negative_setting_changes_rejected=rejections,
        native_checks=native_checks, integration_checks=checked, scientific_training_performed=False,
        GPU_execution_tested=False, jobs_submitted=0, unchanged_scientific_core=True,
        original_initialization_and_query_reused=True, original_resume_support_reused=True,
        image_decoding='Synthetic row IDs for integration; actual native metadata and labels verified')
    (control / 'cpu_integration_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print('ALL_TWELVE_OURS_COST_SWEEP_INTEGRATION_CHECKS_PASS', flush=True)


if __name__ == '__main__':
    main()
