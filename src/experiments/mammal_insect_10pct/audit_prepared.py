"""Audit all 30 frozen CLIs, native labels, split/R0/T and interruption recovery."""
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
    import matched_protocol as matched
    from prepare_jobs import verify
    from ours_no_t_matched import command_for
    from parallel_vcr import capture_rng, restore_rng
    import arguments
    import loader
    import numpy as np
    import resume_support
    import run as engine
    import torch
    from model import set_model

    control = matched.PROJECT / matched.CONTROL_REL
    receipt = verify()
    if source != Path(receipt['source_snapshot']):
        raise ValueError('Run the audit from the frozen production snapshot')
    versions = {name:importlib.metadata.version(name) for name in receipt['expected_packages']}
    if versions != receipt['expected_packages'] or str(Path(sys.executable)) != receipt['runtime_python']:
        raise ValueError('Runtime differs from the currently running Ours jobs')
    if os.environ.get('PYTHONPATH') != receipt['runtime_overlay'] or os.environ.get('HF_HUB_OFFLINE') != '1':
        raise ValueError('Use the pinned offline runtime')
    os.chdir(matched.PROJECT)
    arguments.set_device = lambda args: args.device
    originals = {key:getattr(engine,key) for key in ('parse_option','write_run_manifest','query',
        'ROUND0_SAMPLES_PER_CLASS','validate_round0_indices','initial_mammal','initial_insect_mini','download_dataset')}
    original_split = loader.split_val_per_class
    original_checkpoint_row = resume_support.checkpoint_row
    plans = {j['key']:json.loads(Path(j['plan_path']).read_text()) for j in receipt['jobs']}
    labels_by_dataset = {}
    native_checks = []
    torch.set_num_threads(1)
    for dataset in ('mammal','insect_mini'):
        plan = next(p for p in plans.values() if p['dataset']==dataset)
        os.environ.update(plan['environment'])
        if dataset == 'mammal':
            from mammal import load_mammal_metadata as native
        else:
            from insect_mini import load_insect_mini_metadata as native
        values = native(use_vlm_labels=True)
        labels = {k:np.load(p,allow_pickle=False) for k,p in plan['source_labels'].items()}
        for kind, observed in zip(('full','weak_gt','weak_pred','full_pred'),values[3:7]):
            np.testing.assert_array_equal(observed,labels[kind])
        human_values = native(use_vlm_labels=False)
        np.testing.assert_array_equal(human_values[5],labels['weak_gt'])
        assert np.all(human_values[6] == -1)
        labels_by_dataset[dataset] = labels
        spec = matched.validation.DATA[dataset]
        model = set_model('vit_b_16',spec['full'],spec['weak'])
        assert model.head_full.out_features==spec['full'] and model.head_weak.out_features==spec['weak']
        assert all(p.dtype==torch.float32 for p in model.parameters())
        del model
        native_checks.append(dict(dataset=dataset,source_train=len(labels['full']),status='PASS',
                                 native_Gemini_order=True,native_Human_Weak=True,offline_ViT_initialized=True))
        print('NATIVE_LABELS_HUMAN_MODE_OFFLINE_VIT_PASS',dataset,flush=True)

    checked = []
    preflight_count = rejected_count = 0
    for job in receipt['jobs']:
        for key,value in originals.items():
            setattr(engine,key,value)
        loader.split_val_per_class = original_split
        plan = plans[job['key']]
        spec = matched.CONFIGS[plan['configuration']]
        dataset,variant = job['dataset'],job['variant']
        os.environ.update(plan['environment'])
        sys.argv = command_for(job['args'])[1:]
        assert vars(originals['parse_option']()) == job['args']
        if job['training_seed']==0:
            env = dict(os.environ,ROUND0_FRACTION_PLAN=job['plan_path'],ROUND0_FRACTION_VARIANT=variant)
            subprocess.run([sys.executable,str(source/'experiments/mammal_insect_10pct/train.py'),'--preflight'],
                           env=env,check=True)
            preflight_count += 1
            for field,value in [('budget',500),('batch_size',64),('num_epochs',10),('num_rounds',5),
                                ('round0_selection_seed',42),('seed',1),
                                ('cost_weak',.03),('transition_matrix_smoothing_alpha',.1),
                                ('transition_matrix_source','oracle_train'),
                                ('no_ai_full',not spec['no_full']),('no_vlm_labels',not spec['no_vlm']),
                                ('no_transition_matrix',variant=='w_T')]:
                wrong = copy.deepcopy(plan)
                wrong['variants'][variant]['args'][field] = value
                try:
                    matched.verify_plan(wrong)
                except ValueError:
                    rejected_count += 1
                else:
                    raise AssertionError('An altered setting was accepted: '+field)
        labels = labels_by_dataset[dataset]
        data = matched.validation.DATA[dataset]
        split = json.loads(Path(plan['split_plan_path']).read_text())
        tr,va = np.load(split['train_indices']),np.load(split['validation_indices'])
        source_ids,test_ids = np.arange(data['source']),np.arange(split['official_test_audit']['test_count'])

        def source_arrays(**kwargs):
            assert kwargs['use_vlm_labels'] == (not spec['no_vlm'])
            weak = labels['weak_gt'].copy() if spec['no_vlm'] else labels['weak_pred']
            full = np.full(data['source'],-1,dtype=int) if spec['no_vlm'] else labels['full_pred']
            return (source_ids,labels['full'],labels['weak_gt'],weak,full,
                    test_ids,test_ids % data['full'],test_ids % data['weak'])

        function = 'load_inat21_mammal_as_numpy' if dataset=='mammal' else 'load_inat21_insect_mini_as_numpy'
        previous_loader = getattr(loader,function)
        setattr(loader,function,source_arrays)
        try:
            with tempfile.TemporaryDirectory(prefix='matched30_audit_') as directory:
                output = Path(directory)
                synthetic = copy.deepcopy(plan)
                config = synthetic['variants'][variant]
                config['args']['output_dir'] = config['output_dir'] = str(output)
                hook = matched.validation.install_validation(engine,synthetic,variant,matched.install_initialization)
                sys.argv = command_for(config['args'])[1:]
                args = engine.parse_option()
                X,y,Xv,yv,Xt,yt = engine.download_dataset(dataset,use_vlm_labels=not spec['no_vlm'])
                np.testing.assert_array_equal(X,tr)
                np.testing.assert_array_equal(Xv,va)
                np.testing.assert_array_equal(Xt,test_ids)
                for kind in labels:
                    expected = labels[kind]
                    if spec['no_vlm'] and kind=='weak_pred': expected=labels['weak_gt']
                    if spec['no_vlm'] and kind=='full_pred': expected=np.full(data['source'],-1,dtype=int)
                    np.testing.assert_array_equal(y[kind],expected[tr])
                    np.testing.assert_array_equal(yv[kind],expected[va])
                if args.no_ai_full:
                    y['full_pred'] = np.full_like(y['full_pred'],-1)
                    yv['full_pred'] = np.full_like(yv['full_pred'],-1)
                initial_path = Path(plan['initial_path'])
                initial = getattr(engine,'initial_'+dataset)(y['full'],None,17,str(initial_path.parent),initial_path.name)
                assert len(initial)==plan['initial_count'] and not np.intersect1d(tr[initial],va).size
                weak_source,cost = engine.weak_annotation_configuration(args)
                expected_weak=('Human-Weak',.1) if spec['no_vlm'] else ('VLM-Weak',spec['cost'])
                assert (weak_source,cost)==expected_weak
                paths = {kind:output/(kind+'.npy') for kind in ('weak','full')}
                allocation = engine.query(round=0,budget=100,cost_weak=cost,X_train=X,y_train=y,
                    annotation_type=np.zeros(data['pool'],dtype=int),val_loader=None,model=None,
                    num_classes=data['full'],num_super_classes=data['weak'],optimizer='adam',lr=3e-5,
                    image_size=224,batch_size=32,num_workers=4,num_epochs=50,uncertainty='margin',device='cpu',
                    round0_full_path=str(initial_path),transition_matrix_weak_path=str(paths['weak']),
                    transition_matrix_full_path=str(paths['full']),use_transition_matrix=bool(spec['matrices']),
                    transition_matrix_smoothing_alpha=0.,seed=job['training_seed'],
                    ai_full_to_weak_mode='none',transition_matrix_source='round0')
                assert len(hook.calls)==1
                engine.write_run_manifest(args,y,weak_source,cost,str(initial_path))
                manifest_path=output/'run_manifest.json'
                manifest=json.loads(manifest_path.read_text())
                assert manifest['annotation_costs']['vlm_weak']==plan['cost_VLM_weak']
                assert manifest['annotation_costs']['vlm_full']==plan['cost_VLM_full']
                assert manifest['annotation_costs']['human_full']==1
                assert manifest['validation_split']['validation_count']==data['val']
                assert manifest['round0_selection']['human_full_count']==plan['initial_count']
                assert manifest['transition_matrix_calibration']['enabled_matrices']==spec['matrices']
                manifest['execution_backend']={'name':'parallel_vcr_4gpu_v1'}
                manifest_path.write_text(json.dumps(manifest))
                checkpoints=output/'checkpoints';checkpoints.mkdir()
                checkpoint=dict(args=vars(args),round=1,annotation_type=allocation.copy(),val_acc=20.,test_acc=21.,
                    parallel_vcr_rng_state=capture_rng('cpu'),transition_matrix_ai_full_weak=None,
                    transition_matrix_weak=np.load(paths['weak']) if paths['weak'].exists() else None,
                    transition_matrix_full=np.load(paths['full']) if paths['full'].exists() else None)
                row=matched.checkpoint_row(checkpoint,synthetic,variant,1)
                assert row['human_full_count']==plan['initial_count'] and row['vlm_full_count']==0
                torch.save(checkpoint,checkpoints/'round_1_best.pt')
                changed=copy.deepcopy(checkpoint);changed['round']=2
                candidates=np.flatnonzero((allocation==0)&(y['weak_pred']!=-1))
                changed['annotation_type'][candidates[0]]=1
                changed['parallel_vcr_rng_state']=capture_rng('cpu')
                torch.save(changed,checkpoints/'round_2_best.pt')
                (checkpoints/'round_3_best.atomic_tmp').write_bytes(b'interrupted write')
                (output/'round_metrics.csv').write_text('interrupted metrics')
                recovery_control=output/'recovery';recovery_control.mkdir()
                resume_support.checkpoint_row=matched.checkpoint_row
                recovered=resume_support.recover_completed_rounds(synthetic,variant,recovery_control)
                assert recovered['completed_rounds']==2 and recovered['next_R']==2
                restored=torch.load(checkpoints/'latest.pt',map_location='cpu',weights_only=False)
                assert restored['args']['cost_weak']==args.cost_weak
                restore_rng(changed['parallel_vcr_rng_state'],'cpu')
                expected_draws=(random.random(),np.random.random(),torch.rand(3))
                restore_rng(restored['parallel_vcr_rng_state'],'cpu')
                observed=(random.random(),np.random.random(),torch.rand(3))
                assert expected_draws[:2]==observed[:2]
                torch.testing.assert_close(expected_draws[2],observed[2],rtol=0,atol=0)
                bad=copy.deepcopy(changed);bad['args']['budget']=500
                try: matched.checkpoint_row(bad,synthetic,variant,2)
                except ValueError: pass
                else: raise AssertionError('Wrong-budget checkpoint accepted')
                if spec['no_full']:
                    bad=copy.deepcopy(changed);bad['annotation_type'][candidates[0]]=2
                    try: matched.checkpoint_row(bad,synthetic,variant,2)
                    except ValueError: pass
                    else: raise AssertionError('Forbidden VLM-Full checkpoint accepted')
        finally:
            setattr(loader,function,previous_loader)
            resume_support.checkpoint_row=original_checkpoint_row
        checked.append(dict(dataset=dataset,configuration=job['configuration'],seed=job['training_seed'],
            status='PASS',R0=plan['initial_count'],pool=data['pool'],validation=data['val'],
            enabled_matrices=spec['matrices'],effective_weak_source=weak_source,effective_weak_cost=cost,
            interrupted_checkpoint_and_metrics_recovered=True,RNG_preserved=True))
        print('MATCHED_CLI_LOADER_R0_T_COST_RESUME_PASS',job['key'],flush=True)
    for key,value in originals.items():
        setattr(engine,key,value)
    loader.split_val_per_class=original_split
    assert len(checked)==30 and preflight_count==10 and rejected_count==120
    report=dict(status='PASS',source_snapshot=str(source),
        checked_at=datetime.datetime.now().astimezone().isoformat(),versions=versions,
        cli_checks=30,entrypoint_preflight_checks=preflight_count,negative_setting_changes_rejected=rejected_count,
        native_checks=native_checks,integration_checks=checked,scientific_training_performed=False,
        GPU_execution_tested=False,jobs_submitted=0,
        image_decoding='Synthetic row identifiers in integration tests; native metadata and actual labels checked separately',
        unchanged_scientific_core=True,automatic_resubmission=False)
    (control/'cpu_integration_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('ALL_30_MATCHED_CPU_INTEGRATION_CHECKS_PASS',flush=True)


if __name__=='__main__':
    main()
