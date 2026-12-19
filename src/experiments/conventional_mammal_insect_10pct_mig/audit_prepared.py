"""Audit real data alignment plus all baseline/resume paths using CPU fixtures."""
import argparse
import copy
import csv
import importlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1])]
import conventional_protocol as p
import numpy as np
import torch


class Tiny(torch.nn.Module):
    def __init__(self,classes):
        super().__init__();self.num_classes,self.embedding_dim=classes,4
        self.encoder=torch.nn.Linear(4,4);self.classifier=torch.nn.Linear(4,classes)

    def forward(self,x):
        features=torch.tanh(self.encoder(x));return features,self.classifier(features)


def batches(X=None,y=None,load_index=None,**kwargs):
    indices=np.arange(len(X)) if load_index is None else np.asarray(load_index)
    return [dict(X=torch.as_tensor(X[rows],dtype=torch.float32),
                 y_full=torch.as_tensor(y['full'][rows],dtype=torch.long),idx=torch.as_tensor(rows))
            for rows in [indices[start:start+32] for start in range(0,len(indices),32)]]


def audit():
    from prepare_jobs import verify
    import loader
    from experiments.conventional import run as engine_module
    from experiments.conventional import query_strategies as query
    from experiments.conventional.model import build_full_classifier
    from split_protocol import split_five_percent
    control=p.PROJECT/p.CONTROL_REL
    receipt=verify()
    if Path(receipt['source_snapshot'])!=HERE.parents[1]:raise ValueError('Audit the frozen production source')
    versions={n:importlib.metadata.version(n) for n in receipt['expected_packages']}
    if versions!=receipt['expected_packages'] or str(Path(sys.executable))!=receipt['runtime_python']:
        raise ValueError('Runtime differs from running Ours jobs')
    if os.environ.get('HF_HUB_OFFLINE')!='1':raise ValueError('Use the pinned offline runtime')
    os.chdir(p.PROJECT);torch.set_num_threads(1)
    plans=[json.loads(Path(j['plan_path']).read_text()) for j in receipt['jobs']]
    native={};full_alignment=[];lazy_checks=[];negative_count=preflights=0;checked={}
    for ds in p.DATA:
        plan=next(x for x in plans if x['dataset']==ds)
        p.verify_plan(plan,checked)
        if ds=='mammal':
            from mammal import load_mammal_metadata as metadata
        else:
            from insect_mini import load_insect_mini_metadata as metadata
        values=metadata(use_vlm_labels=False)
        full=np.load(plan['source_full']);weak=np.load(plan['source_weak'])
        np.testing.assert_array_equal(values[3],full);np.testing.assert_array_equal(values[4],weak)
        np.testing.assert_array_equal(values[5],weak)
        assert np.all(values[6]==-1)
        np.testing.assert_array_equal(values[7],np.load(plan['test_full']))
        native[ds]=dict(full=full,weak=weak,test=np.load(plan['test_full']),test_weak=np.load(plan['test_weak']))
        model=build_full_classifier('vit_b_16',plan['full_classes'])
        assert model.classifier.out_features==plan['full_classes']
        assert all(v.dtype==torch.float32 for v in model.parameters())
        del model
        engine=importlib.reload(engine_module);split=p.verify_plan(plan,checked)
        tr,va=np.load(split['train_indices']),np.load(split['validation_indices'])
        original_split=loader.split_val_per_class
        function='load_inat21_mammal_as_numpy' if ds=='mammal' else 'load_inat21_insect_mini_as_numpy'
        source_ids,test_ids=np.arange(plan['source_count']),np.arange(plan['test_count'])

        def source_arrays(**kwargs):
            assert kwargs['use_vlm_labels'] is False
            return (source_ids,full,weak,weak.copy(),np.full(len(full),-1,dtype=int),
                    test_ids,native[ds]['test'],native[ds]['test_weak'])

        try:
            core_functions=(engine.train_full_classifier,engine.query_batch,engine.seed_for_round,engine.query_seed_for_round)
            p.install(engine,plan)
            with patch.object(loader,function,source_arrays):
                loaded=engine.download_dataset(ds,False)
            np.testing.assert_array_equal(loaded[0],tr);np.testing.assert_array_equal(loaded[2],va)
            np.testing.assert_array_equal(loaded[4],test_ids)
            indices=engine.select_round0_indices(loaded[1]['full'],None,17)
            engine.validate_round0(indices,loaded[1]['full'],None,plan['full_classes'])
            assert len(indices)==plan['initial_count'] and not np.intersect1d(tr[indices],va).size
            assert engine._fraction_count_expression_changes==1
            assert core_functions==(engine.train_full_classifier,engine.query_batch,engine.seed_for_round,engine.query_seed_for_round)
            full_alignment.append(dict(dataset=ds,status='PASS',R0=len(indices),pool=len(tr),validation=len(va),
                native_full_labels=True,variable_per_class_R0=True,offline_pretrained_model_initialized=True))
        finally:loader.split_val_per_class=original_split
        print('NATIVE_FULL_DATA_ALIGNMENT_AND_FRACTION_R0_PASS',ds,flush=True)
        from lazy_loader import audit_inputs
        lazy_checks.append(audit_inputs(plan))
        print('LAZY_PIXELS_AUGMENTATION_RNG_PARITY_PASS',ds,flush=True)

    for job,plan in zip(receipt['jobs'],plans):
        p.verify_plan(plan,checked)
        engine=importlib.reload(engine_module);original_split=loader.split_val_per_class
        try:
            p.install(engine,plan)
            with patch.object(sys,'argv',['conventional',*p.cli_args(plan['args'])]):
                assert vars(engine.parse_args())==plan['args']
        finally:loader.split_val_per_class=original_split
        if job['training_seed']==0:
            subprocess.run([sys.executable,str(HERE/'train.py'),'--plan',job['plan_path'],'--preflight'],check=True)
            preflights+=1
            mutations=[('budget',500),('batch_size',64),('num_epochs',10),('num_rounds',5),
                       ('seed',1),('lr',1e-3),('round0_selection_seed',42),('round0_samples_per_class',3)]
            for field,value in mutations:
                bad=copy.deepcopy(plan);bad['args'][field]=value
                try:p.verify_plan(bad,checked)
                except ValueError:negative_count+=1
                else:raise AssertionError('An altered argument was accepted: '+field)
    simulated=[];resumes=[];real_trainers=0
    with tempfile.TemporaryDirectory(prefix='conventional42_cpu_') as directory:
        tmp=Path(directory)
        for ds in p.DATA:
            classes=p.DATA[ds]['full'];weak_classes=p.DATA[ds]['weak']
            fixture=tmp/ds/'inputs';fixture.mkdir(parents=True)
            full=np.repeat(np.arange(classes,dtype=np.int64),5)
            weak=full%weak_classes
            test_full=np.arange(classes,dtype=np.int64);test_weak=test_full%weak_classes
            tr,va,_=split_five_percent(full,42)
            initial,counts=p.select_percent(full[tr],10,17)
            arrays=dict(source_full=full,source_weak=weak,test_full=test_full,test_weak=test_weak,
                        train_indices=tr,validation_indices=va,initial_path=initial)
            paths={}
            for name,array in arrays.items():
                path=fixture/(name+'.npy');np.save(path,array);paths[name]=str(path)
            mini_split=dict(protocol='validation_5pct_per_full_class_seed42',
                            train_indices=paths['train_indices'],validation_indices=paths['validation_indices'])
            split_path=fixture/'split_plan.json';p.atomic_json(split_path,mini_split)
            rng=np.random.default_rng(123)
            images=rng.normal(size=(len(full),4)).astype(np.float32)
            test_images=rng.normal(size=(len(test_full),4)).astype(np.float32)

            def native_arrays(**kwargs):
                assert kwargs['use_vlm_labels'] is False
                return (images.copy(),full.copy(),weak.copy(),weak.copy(),np.full(len(full),-1,dtype=int),
                        test_images.copy(),test_full.copy(),test_weak.copy())

            # Exercise the actual full-precision, fifty-epoch trainer, not just mocks.
            engine=importlib.reload(engine_module)
            args=argparse.Namespace(lr=3e-5,weight_decay=0.,num_epochs=50,device='cpu',
                                    image_size=224,batch_size=32,num_workers=4)
            with patch.object(engine,'set_train_loader',batches),patch.object(sys,'stdout',io.StringIO()):
                fitted,best,history=engine.train_full_classifier(Tiny(classes),images,{'full':full},
                    np.arange(32),batches(test_images[:32],{'full':test_full[:32]}),args,0)
                assert len(history['train_loss'])==50 and best==max(history['val_accuracy'])
                assert all(v.dtype==torch.float32 for v in fitted.parameters())
            real_trainers+=1
            function='load_inat21_mammal_as_numpy' if ds=='mammal' else 'load_inat21_insect_mini_as_numpy'

            def run(original,output,interrupt=False):
                engine=importlib.reload(engine_module)
                plan=copy.deepcopy(original)
                plan.update(output_dir=str(output),plan_path=str(output.parent/(output.name+'_simulation_plan.json')),
                    source_count=len(full),pool_count=len(tr),validation_count=len(va),test_count=len(test_full),
                    initial_count=len(initial),source_full=paths['source_full'],source_weak=paths['source_weak'],
                    test_full=paths['test_full'],test_weak=paths['test_weak'],initial_path=paths['initial_path'],
                    initial_sha256=p.sha(paths['initial_path']),per_class_counts=counts,split_plan_path=str(split_path))
                plan['args']=p.expected_args(plan);p.atomic_json(plan['plan_path'],plan)
                resume=p.choose_resume(engine,plan)
                p.atomic_json(output/'launch_plan.json',dict(plan_sha256=p.sha(plan['plan_path'])))
                original_split=loader.split_val_per_class
                old_stdout,old_stderr,old_argv=sys.stdout,sys.stderr,sys.argv
                try:
                    with patch.object(p,'verify_plan',return_value=mini_split),patch.object(loader,function,native_arrays):
                        train_function,query_function=engine.train_full_classifier,engine.query_batch
                        p.install(engine,plan,resume)
                        assert engine.train_full_classifier is train_function and engine.query_batch is query_function
                        parsed=engine.parse_args

                        def cpu_parse():
                            args=parsed();args.device='cpu';return args

                        def short_fit(model,X_train,y_train,labeled_indices,val_loader,args,round_seed):
                            assert args.num_epochs==50 and args.batch_size==32 and args.lr==3e-5
                            optimizer=torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
                            selected=labeled_indices[:32]
                            _,logits=model(torch.from_numpy(X_train[selected]))
                            loss=torch.nn.functional.cross_entropy(logits,torch.from_numpy(y_train['full'][selected]))
                            loss.backward();optimizer.step();score=engine.evaluate(model,val_loader,'cpu')
                            return model,score,dict(train_loss=[float(loss.detach())],train_accuracy=[0.],val_accuracy=[score])

                        save=engine.atomic_torch_save

                        def interrupted_save(path,state):
                            save(path,state)
                            if interrupt and state['round']==2:raise InterruptedError('Simulated timeout after committed R2')

                        with patch.object(engine,'parse_args',cpu_parse),\
                             patch.object(engine,'build_full_classifier',side_effect=lambda *a:Tiny(classes)),\
                             patch.object(engine,'set_test_loader',batches),patch.object(query,'set_unlabeled_loader',batches),\
                             patch.object(engine,'train_full_classifier',short_fit),\
                             patch.object(engine,'atomic_torch_save',interrupted_save),\
                             patch.object(engine,'Tee',side_effect=lambda *a:io.StringIO()):
                            sys.argv=['conventional',*p.cli_args(p.expected_args(plan,resume))]
                            engine.main();p.completion_audit(plan)
                finally:
                    loader.split_val_per_class=original_split
                    sys.stdout,sys.stderr,sys.argv=old_stdout,old_stderr,old_argv
                return plan

            completed={};fingerprints={}
            for original in (x for x in plans if x['dataset']==ds):
                key=original['strategy'],original['training_seed']
                output=tmp/ds/('complete_%s_%d'%key)
                run(original,output);completed[key]=output
                with (output/'round_metrics.csv').open() as stream:rows=list(csv.DictReader(stream))
                observed=[r['initialization_sha256'] for r in rows]
                if key[1] in fingerprints:assert fingerprints[key[1]]==observed
                fingerprints[key[1]]=observed
                simulated.append(dict(dataset=ds,strategy=key[0],seed=key[1],status='PASS',
                                      mini_pool=len(tr),mini_initial=len(initial),rounds=6))
                print('SIX_ROUND_ORIGINAL_ALGORITHM_INTEGRATION_PASS',ds,key,flush=True)
            for strategy in p.STRATEGIES:
                original=next(x for x in plans if x['dataset']==ds and x['strategy']==strategy and x['training_seed']==0)
                output=tmp/ds/('resume_'+strategy)
                try:run(original,output,interrupt=True)
                except InterruptedError:pass
                else:raise AssertionError('The interruption was not exercised')
                metrics=output/'round_metrics.csv'
                with metrics.open() as stream:reader=csv.DictReader(stream);fields,rows=reader.fieldnames,list(reader)
                with metrics.open('a',newline='') as stream:csv.DictWriter(stream,fieldnames=fields).writerow(dict(rows[-1],round='3'))
                simulation=run(original,output);reference=completed[strategy,0]
                assert metrics.read_bytes()==(reference/'round_metrics.csv').read_bytes()
                for n in range(1,6):np.testing.assert_array_equal(np.load(output/'queries'/('round_%d.npy'%n)),
                                                               np.load(reference/'queries'/('round_%d.npy'%n)))
                actual=torch.load(output/'checkpoints/final_best.pt',map_location='cpu',weights_only=False)
                expected=torch.load(reference/'checkpoints/final_best.pt',map_location='cpu',weights_only=False)
                for name in actual['model_state_dict']:assert torch.equal(actual['model_state_dict'][name],expected['model_state_dict'][name])
                np.testing.assert_array_equal(actual['labeled_mask'],expected['labeled_mask'])
                if strategy=='albl':
                    for name in actual['albl_state']:np.testing.assert_array_equal(actual['albl_state'][name],expected['albl_state'][name])
                changed=dict(simulation,plan_path=str(tmp/'wrong_plan.json'));p.atomic_json(changed['plan_path'],{'different':True})
                try:p.choose_resume(engine_module,changed)
                except ValueError:pass
                else:raise AssertionError('Wrong plan was accepted for resume')
                resumes.append(dict(dataset=ds,strategy=strategy,status='PASS',queries_metrics_weights_ALBL_identical=True))
                print('INTERRUPTED_RESUME_IDENTICAL_PASS',ds,strategy,flush=True)
    assert len(simulated)==42 and len(resumes)==14 and preflights==14 and negative_count==112
    report=dict(status='PASS',source_snapshot=receipt['source_snapshot'],runtime_versions=versions,
        actual_parser_checks=42,entrypoint_preflight_checks=preflights,negative_setting_changes_rejected=negative_count,
        full_data_alignment_checks=full_alignment,lazy_input_checks=lazy_checks,simulated_six_round_integrations=simulated,
        interrupted_resume_checks=resumes,actual_fifty_epoch_CPU_trainers=real_trainers,
        unchanged_acquisition_algorithms=7,original_training_and_acquisition_files_byte_identical=True,
        paired_initialization_all_strategies=True,variable_per_class_R0_supported=True,
        scientific_training_performed=False,GPU_execution_tested=False,jobs_submitted=0,
        note='Native labels and full-size split/R0 checked; synthetic pixels and miniature model only for control-flow tests')
    p.atomic_json(control/'cpu_integration_audit.json',report)
    print('ALL_42_CONVENTIONAL_CPU_INTEGRATION_CHECKS_PASS',flush=True)


if __name__=='__main__':audit()
