"""Conventional methods with the exact validation/R0 inputs used by Ours."""
import ast
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[2]
PROJECT = Path('/home/pj25000145/ku50002315/ICIP_4/src')
REFERENCE_REL = Path('result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr')
CONTROL_REL = Path('result/B_100/control/validation_5pct_seed42/conventional_insect_3_5pct_seed012_bbatch5h_20261203')
STRATEGIES = ('entropy','albl','coreset','least_confidence','margin','badge','random')
SEEDS = (0,1,2)
PERCENTS = (3,5)
ELAPSE = '05:00:00'
OWN = ('conventional_protocol.py','lazy_loader.py','__init__.py')
BASELINE_SHA = {
    'experiments/conventional/run.py':'a8dd9d07c7013314cc6b4d88afbf5c4bd627a246cf2dd7d7177496b958d606c5',
    'experiments/conventional/model.py':'a170cf1b3840e5de4167170dfac90980217d8276d29e26fd2722047c9fa3c0c4',
    'experiments/conventional/query_strategies.py':'ca65e88916977959e3d59df7e05f88107eb63a324f03776189bf653c260f2b3c',
}
DATA = {
    'insect_mini':dict(source=126300,pool=119924,val=6376,test=25260,quotas={3:3694,5:6101},full=190,weak=17),
}
sys.path[:0] = [str(SOURCE/'experiments/validation_5pct'),str(SOURCE/'experiments/parallel_vcr'),
               str(SOURCE/'experiments/transition_diagnostics'),str(SOURCE)]
import protocol as validation
from round0_fraction_sweep_protocol import select_percent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n');tmp.replace(path)


def scope():
    return {(ds,percent,st,seed) for ds in DATA for percent in PERCENTS for st in STRATEGIES for seed in SEEDS}


def reference_path(ds,percent,seed):
    return PROJECT/REFERENCE_REL/'plans'/ds/('r%d'%percent)/('seed%d'%seed)/'paired_plan.json'


def output_path(ds,percent,strategy,seed):
    return (PROJECT/'result/B_100'/ds/'Conventional'/strategy/
            ('diagnostics/validation_5pct_seed42/round0_fraction_0p%02d_seed17'%percent)/('seed%d'%seed))


def expected_args(plan,resume=False):
    return dict(strategy=plan['strategy'],dataset=plan['dataset'],seed=plan['training_seed'],
        device='cuda:0',output_dir=plan['output_dir'],model_backbone='vit_b_16',optimizer='adam',
        lr=3e-5,weight_decay=0.,batch_size=32,num_workers=4,num_epochs=50,num_rounds=6,
        budget=100,image_size=224,round0_samples_per_class=None,round0_selection_seed=17,resume=resume)


def cli_args(args):
    values=[]
    for key,value in args.items():
        if key=='round0_samples_per_class':
            if value is not None:raise ValueError('A fixed R0 quota is forbidden')
        elif key=='resume':
            if value:values.append('--resume')
        else:values.extend(('--'+key,str(value)))
    return values


def verify_plan(plan,checked=None):
    ds,percent,strategy,seed=plan['dataset'],plan['initial_percent'],plan['strategy'],plan['training_seed']
    if (ds,percent,strategy,seed) not in scope():raise ValueError('Outside the 42-job Insect R0=3%/5% scope')
    spec=DATA[ds]
    required=dict(project_root=str(PROJECT),validation_percent=5,validation_seed=42,
        initial_percent=percent,selection_seed=17,source_count=spec['source'],pool_count=spec['pool'],
        validation_count=spec['val'],test_count=spec['test'],initial_count=spec['quotas'][percent],
        full_classes=spec['full'],weak_classes=spec['weak'],queue='b-batch',gpus=1,elapse=ELAPSE,
        image_loading='lazy_uint8_native_resize',
        annotation_sources=['human_full'],human_full_cost=1,precision='float32',automatic_resubmission=False,
        source_reference_plan=str(reference_path(ds,percent,seed)),baseline_code_sha256=BASELINE_SHA)
    if any(plan.get(k)!=v for k,v in required.items()) or plan['args']!=expected_args(plan):
        raise ValueError('Scientific or resource configuration changed')
    if plan['output_dir']!=str(output_path(ds,percent,strategy,seed)):raise ValueError('Output path changed')
    checked={} if checked is None else checked
    checks=dict(plan['input_sha256'])
    checks.update({str(Path(plan['snapshot_root'])/n):d for n,d in plan['snapshot_sha256'].items()})
    for name,digest in checks.items():
        if name not in checked:checked[name]=sha(name)
        if checked[name]!=digest:raise ValueError('Prepared input or source changed: '+name)
    reference=json.loads(Path(plan['source_reference_plan']).read_text())
    validation.verify_plan(reference)
    expected_sources=(set(reference['snapshot_sha256'])|set(BASELINE_SHA)
        |{'experiments/conventional_insect_fraction/'+name for name in OWN}
        |{'experiments/__init__.py','experiments/conventional/__init__.py'})
    if set(plan['snapshot_sha256'])!=expected_sources:raise ValueError('Unexpected frozen source files')
    for name in ('split_plan_path','initial_path','initial_sha256','core_code_sha256','environment'):
        if plan[name]!=reference[name]:raise ValueError('Shared Ours input differs: '+name)
    if (plan['source_full'],plan['source_weak'])!=(reference['source_labels']['full'],reference['source_labels']['weak_gt']):
        raise ValueError('Ground-truth source order differs from Ours')
    args=reference['variants']['w_o_T']['args']
    for name in ('dataset','seed','device','model_backbone','optimizer','lr','batch_size','num_workers',
                 'num_epochs','num_rounds','budget','image_size'):
        if plan['args'][name]!=args[name]:raise ValueError('Shared training argument differs: '+name)
    for name,digest in reference['snapshot_sha256'].items():
        if plan['snapshot_sha256'].get(name)!=digest:raise ValueError('Ours shared core changed: '+name)
    for name,digest in BASELINE_SHA.items():
        if plan['snapshot_sha256'].get(name)!=digest:raise ValueError('A conventional algorithm changed: '+name)
    identifier=hashlib.sha256(json.dumps(plan['snapshot_sha256'],sort_keys=True).encode()).hexdigest()[:16]
    if plan['snapshot_root']!=str(PROJECT/CONTROL_REL/'code'/identifier/'src'):
        raise ValueError('Unexpected frozen source path')
    split=json.loads(Path(plan['split_plan_path']).read_text())
    full=np.load(plan['source_full'],allow_pickle=False)
    train=np.load(split['train_indices'],allow_pickle=False)
    val=np.load(split['validation_indices'],allow_pickle=False)
    selected,counts=select_percent(full[train],percent,17)
    np.testing.assert_array_equal(selected,np.load(plan['initial_path'],allow_pickle=False))
    if len(selected)!=spec['quotas'][percent] or counts!=plan['per_class_counts'] or np.intersect1d(train[selected],val).size:
        raise ValueError('Incorrect R0 quotas or validation leakage')
    test_full=np.load(plan['test_full'],allow_pickle=False)
    if test_full.shape!=(spec['test'],) or not np.isin(test_full,np.arange(spec['full'])).all():
        raise ValueError('Official test labels changed')
    os.environ.update(plan['environment'])
    return split


def adapt_fraction_count(engine):
    """Change one provenance expression; training and acquisition source stay intact."""
    tree=ast.parse(inspect.getsource(engine.main))
    changed=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expected_round0_count' for t in node.targets):
            expected=ast.parse('num_classes * args.round0_samples_per_class',mode='eval').body
            if ast.dump(node.value)!=ast.dump(expected):raise ValueError('The reviewed R0 count expression changed')
            node.value=ast.parse('len(round0_indices)',mode='eval').body
            changed+=1
    if changed!=1:raise ValueError('Expected exactly one R0 provenance expression')
    ast.fix_missing_locations(tree)
    exec(compile(tree,str(Path(engine.__file__).resolve())+':fraction_R0', 'exec'),engine.__dict__)
    engine._fraction_count_expression_changes=changed


def install(engine,plan,resume=False):
    import loader
    split=verify_plan(plan)
    full=np.load(plan['source_full'],allow_pickle=False);weak=np.load(plan['source_weak'],allow_pickle=False)
    train=np.load(split['train_indices'],allow_pickle=False);val=np.load(split['validation_indices'],allow_pickle=False)
    initial=np.load(plan['initial_path'],allow_pickle=False)
    test_full=np.load(plan['test_full'],allow_pickle=False)
    original_download,original_manifest,original_parse=engine.download_dataset,engine.build_manifest,engine.parse_args
    calls=[]
    engine.DATASET_CONFIG=dict(engine.DATASET_CONFIG,insect_mini=dict(num_classes=190,artifact_suffix='insect_mini'))
    adapt_fraction_count(engine)

    def checked_split(labels,n_val_per_class=2,seed=42):
        if n_val_per_class!=2 or seed!=42:raise ValueError('Native split API changed')
        np.testing.assert_array_equal(labels,full);calls.append(True)
        return train.copy(),val.copy()

    def download(dataset,use_vlm_labels):
        if dataset!=plan['dataset'] or use_vlm_labels is not False:raise ValueError('Human-Full only is required')
        values=original_download(dataset=dataset,use_vlm_labels=False)
        if len(calls)!=1 or tuple(len(values[i]) for i in (0,2,4))!=(plan['pool_count'],plan['validation_count'],plan['test_count']):
            raise ValueError('Actual loader split differs')
        for labels,indices in ((values[1],train),(values[3],val)):
            np.testing.assert_array_equal(labels['full'],full[indices])
            np.testing.assert_array_equal(labels['weak_gt'],weak[indices])
            np.testing.assert_array_equal(labels['weak_pred'],labels['weak_gt'])
            if np.any(labels['full_pred']!=-1):raise ValueError('Conventional loader exposed VLM-Full predictions')
        np.testing.assert_array_equal(values[5]['full'],test_full)
        return values

    def select(labels,samples_per_class,seed):
        if samples_per_class is not None or seed!=17:raise ValueError('Fixed R0 quota is forbidden')
        np.testing.assert_array_equal(labels,full[train])
        return initial.copy()

    def validate(indices,labels,samples_per_class,num_classes):
        if samples_per_class is not None or num_classes!=plan['full_classes']:raise ValueError('R0 metadata changed')
        np.testing.assert_array_equal(labels,full[train])
        selected,counts=select_percent(labels,plan['initial_percent'],17)
        np.testing.assert_array_equal(indices,initial)
        np.testing.assert_array_equal(indices,selected)
        if counts!=plan['per_class_counts']:raise ValueError('Per-class R0 counts differ')

    def manifest(args,dataset_sizes,round0_path,expected_round0_count):
        if (dataset_sizes!=dict(al_train=plan['pool_count'],validation=plan['validation_count'],test=plan['test_count'])
                or expected_round0_count!=plan['initial_count']):raise ValueError('Runtime data counts differ')
        value=original_manifest(args,dataset_sizes,round0_path,expected_round0_count)
        value.update(validation_split=dict(protocol=split['protocol'],percent=5,seed=42,
            train_indices_sha256=sha(split['train_indices']),validation_indices_sha256=sha(split['validation_indices'])),
            round0_fraction=plan['initial_percent']/100.,round0_per_class_counts=plan['per_class_counts'],
            shared_round0_sha256=plan['initial_sha256'],experiment_plan=plan['plan_path'],
            experiment_plan_sha256=sha(plan['plan_path']),source_reference=plan['source_reference_plan'],
            precision='float32',baseline_code_sha256=BASELINE_SHA,
            R0_count_adapter='len(actual shared R0 indices); one provenance expression only')
        return value

    def parse():
        args=original_parse()
        if '--round0_samples_per_class' in sys.argv or args.round0_samples_per_class!=3:
            raise ValueError('Use the plan-controlled R0 fraction, not a fixed quota')
        args.round0_samples_per_class=None
        if vars(args)!=expected_args(plan,resume):raise ValueError('Parsed arguments differ from plan')
        return args

    loader.split_val_per_class=checked_split
    engine.download_dataset,engine.select_round0_indices=download,select
    engine.validate_round0,engine.build_manifest,engine.parse_args=validate,manifest,parse


def choose_resume(engine,plan):
    output=Path(plan['output_dir'])
    if not output.exists() or not any(output.iterdir()):return False
    manifest=output/'run_manifest.json'
    if not manifest.is_file():
        stamp=output/'launch_plan.json'
        if (not stamp.is_file() or json.loads(stamp.read_text()).get('plan_sha256')!=sha(plan['plan_path'])
                or list((output/'checkpoints').glob('*.pt')) or (output/'round_metrics.csv').exists()):
            raise ValueError('Existing output does not belong to this reviewed startup')
        return False
    if json.loads(manifest.read_text()).get('experiment_plan_sha256')!=sha(plan['plan_path']):
        raise ValueError('Existing manifest belongs to a different plan')
    latest,final=output/'checkpoints/latest.pt',output/'checkpoints/final_best.pt'
    checkpoint=latest if latest.is_file() else final
    metrics=output/'round_metrics.csv'
    if not checkpoint.is_file():
        if metrics.exists():
            with metrics.open(newline='') as stream:rows=list(csv.DictReader(stream))
            if [int(r['round']) for r in rows] not in ([],[0]):raise ValueError('Metrics have no committed checkpoint')
            metrics.replace(output/'uncommitted_round0_metrics.csv')
        return False
    state=engine.load_torch_checkpoint(checkpoint,'cpu');boundary=int(state['round'])
    mask=np.asarray(state['labeled_mask']);initial=np.load(plan['initial_path'],allow_pickle=False)
    if (state.get('strategy')!=plan['strategy'] or state.get('dataset')!=plan['dataset']
            or state.get('seed')!=plan['training_seed'] or not 0<=boundary<=5 or mask.dtype!=bool
            or mask.shape!=(plan['pool_count'],) or not mask[initial].all()
            or int(mask.sum())!=plan['initial_count']+100*boundary):raise ValueError('Checkpoint protocol or allocation differs')
    if plan['strategy']=='albl' and state.get('albl_state') is None:raise ValueError('ALBL state is missing')
    if not metrics.is_file():raise ValueError('Committed checkpoint has no metrics')
    with metrics.open(newline='') as stream:
        reader=csv.DictReader(stream);fields,rows=reader.fieldnames,list(reader)
    committed=[r for r in rows if int(r['round'])<=boundary]
    if [int(r['round']) for r in committed]!=list(range(boundary+1)):raise ValueError('Committed metrics are missing or duplicated')
    if not np.isclose(float(committed[-1]['test_accuracy']),state['test_accuracy'],atol=1e-8):raise ValueError('Metrics disagree with checkpoint')
    if len(committed)!=len(rows):
        tmp=metrics.with_suffix('.tmp')
        with tmp.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(committed)
        tmp.replace(metrics)
    return True


def completion_audit(plan):
    import torch
    output=Path(plan['output_dir'])
    with (output/'round_metrics.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
    if [int(r['round']) for r in rows]!=list(range(6)):raise ValueError('Expected R0-R5')
    selected=set(np.load(plan['initial_path'],allow_pickle=False).tolist())
    for n,row in enumerate(rows):
        if n:
            query=np.load(output/'queries'/('round_%d.npy'%n),allow_pickle=False)
            if query.shape!=(100,) or len(set(query.tolist()))!=100 or any(int(i) in selected or not 0<=i<plan['pool_count'] for i in query):
                raise ValueError('Acquisition indices are invalid or duplicated')
            selected.update(query.tolist())
        if int(row['human_full_count'])!=plan['initial_count']+100*n or int(row['acquisition_cost'])!=100*n:
            raise ValueError('Human-Full count or annotation budget differs')
    state=torch.load(output/'checkpoints/final_best.pt',map_location='cpu',weights_only=False)
    if state['round']!=5 or set(np.flatnonzero(state['labeled_mask']).tolist())!=selected:
        raise ValueError('Final checkpoint differs from saved queries')
    if (output/'checkpoints/latest.pt').exists():raise ValueError('A complete run retained an in-progress checkpoint')
    manifest=json.loads((output/'run_manifest.json').read_text())
    if (manifest['round0_count']!=plan['initial_count'] or manifest['round0_samples_per_class'] is not None
            or manifest['round0_fraction']!=plan['initial_percent']/100. or manifest['vlm_labels'] or manifest['transition_matrices']):
        raise ValueError('Final supervision or initialization provenance differs')
    report=dict(status='PASS',R0_R5_complete=True,dataset=plan['dataset'],strategy=plan['strategy'],
        train=plan['pool_count'],validation=plan['validation_count'],test=plan['test_count'],
        shared_initial_human_full=plan['initial_count'],human_full_counts=[plan['initial_count']+100*r for r in range(6)],
        budget_per_round=100,annotation_sources=['human_full'],pretrained_reset_each_round=True,
        precision='float32',batch_size=32,original_acquisition_and_training_source_unchanged=True,
        R0_count_metadata_expression_adapted=True,automatic_resubmission=False)
    atomic_json(output/'conventional_completion_audit.json',report)
    print('CONVENTIONAL_INSECT_FRACTION_COMPLETION_AUDIT_PASS',json.dumps(report),flush=True)
