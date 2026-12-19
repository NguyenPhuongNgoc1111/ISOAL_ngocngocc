"""Add atomic epoch checkpoints to the frozen conventional training algorithm.

The original epoch body, optimizer, best-validation selection and acquisition
functions remain unchanged. Resume restores both global RNG and the training
DataLoader generator, so an interrupted epoch can be repeated faithfully.
"""
import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path
import pickle
import random

import numpy as np
import torch


def fingerprint(value):
    return hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(value):
    random.setstate(value['python'])
    np.random.set_state(value['numpy'])
    torch.set_rng_state(value['cpu'])
    if value['cuda']:
        if len(value['cuda']) != torch.cuda.device_count():
            raise ValueError('GPU count differs from the saved epoch checkpoint')
        torch.cuda.set_rng_state_all(value['cuda'])


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


class EpochResume:
    def __init__(self, engine, protocol_id):
        self.engine, self.protocol_id = engine, protocol_id
        self.original_train = engine.train_full_classifier
        self.original_query = engine.query_batch
        self.original_save = engine.atomic_torch_save
        self.training_source_sha256 = hashlib.sha256(inspect.getsource(self.original_train).encode()).hexdigest()

    def identity(self, args, round_seed, labeled_indices):
        settings = {k: v for k, v in vars(args).items() if k != 'resume'}
        return dict(protocol=self.protocol_id, settings=settings, round_seed=round_seed,
                    labeled_indices=np.asarray(labeled_indices, dtype=np.int64).tobytes(),
                    training_source_sha256=self.training_source_sha256)

    def path(self, args):
        return Path(args.output_dir) / 'checkpoints/epoch_resume.pt'

    def restore(self, model, optimizer, train_loader, args, round_seed, labeled_indices, history):
        path = self.path(args)
        if not path.exists():
            return 0, -1.0, None, history
        state = self.engine.load_torch_checkpoint(path, 'cpu')
        expected = fingerprint(self.identity(args, round_seed, labeled_indices))
        if state.get('schema') != 'conventional_epoch_resume_v1' or state['identity'] != expected:
            raise ValueError('Epoch checkpoint does not match the reviewed training inputs')
        if not 1 <= state['next_epoch'] <= args.num_epochs:
            raise ValueError('Invalid saved epoch boundary')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        train_loader.generator.set_state(state['train_loader_generator'])
        restore_rng(state['rng'])
        print('EPOCH_RESUME_RESTORED', 'round', state['round'], 'next_epoch', state['next_epoch'] + 1,
              'of', args.num_epochs, flush=True)
        return state['next_epoch'], state['best_val_accuracy'], state['best_state'], state['history']

    def save(self, model, optimizer, train_loader, args, round_seed, labeled_indices,
             next_epoch, best_val_accuracy, best_state, history):
        round_id = round_seed - 10000 * args.seed
        if not 0 <= round_id < args.num_rounds:
            raise ValueError('Unexpected conventional round seed')
        path = self.path(args)
        state = dict(schema='conventional_epoch_resume_v1',
                     identity=fingerprint(self.identity(args, round_seed, labeled_indices)),
                     round=round_id, next_epoch=next_epoch,
                     model=cpu_copy(model.state_dict()), optimizer=cpu_copy(optimizer.state_dict()),
                     best_val_accuracy=best_val_accuracy, best_state=best_state,
                     history=history, rng=capture_rng(),
                     train_loader_generator=train_loader.generator.get_state())
        self.original_save(path, state)
        self.engine.atomic_json_dump(path.with_suffix('.json'),
            dict(round=round_id, completed_epochs=next_epoch, total_epochs=args.num_epochs,
                 strategy=args.strategy, dataset=args.dataset, seed=args.seed,
                 saved_at_utc=self.engine.utc_now()))

    def query(self, **kwargs):
        round_id = (kwargs['query_seed'] - 1000000) % 10000
        output = self.output
        identity = dict(protocol=self.protocol_id, strategy=kwargs['strategy'],
                        query_seed=kwargs['query_seed'], count=kwargs['count'],
                        labeled_mask=np.asarray(kwargs['labeled_mask']).tobytes(),
                        model=self.engine.state_dict_sha256(kwargs['model']),
                        albl=kwargs['albl_state'].to_dict() if kwargs['albl_state'] is not None else None)
        signature = fingerprint(identity)
        path = output / 'checkpoints' / f'acquisition_round_{round_id}.pt'
        if path.exists():
            state = self.engine.load_torch_checkpoint(path, 'cpu')
            if state['identity'] != signature:
                raise ValueError('Cached acquisition belongs to different inputs')
            albl = self.engine.ALBLState.from_dict(state['albl']) if state['albl'] is not None else None
            print('ACQUISITION_CACHE_RESTORED', round_id, flush=True)
            return np.asarray(state['selected'], dtype=np.int64), albl
        selected, albl = self.original_query(**kwargs)
        self.original_save(path, dict(identity=signature, selected=selected,
                                     albl=albl.to_dict() if albl is not None else None))
        return selected, albl

    def install(self, output):
        self.output = Path(output)
        self.output.joinpath('checkpoints').mkdir(parents=True, exist_ok=True)
        tree = ast.parse(inspect.getsource(self.original_train))
        function = tree.body[0]
        loops = [n for n in function.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == 'epoch']
        if len(loops) != 1 or ast.unparse(loops[0].iter) != 'range(args.num_epochs)':
            raise ValueError('Frozen epoch loop no longer matches the reviewed adapter')
        loop = loops[0]
        restore = ast.parse('start_epoch, best_val_accuracy, best_state, history = _epoch_resume.restore(model, optimizer, train_loader, args, round_seed, labeled_indices, history)').body[0]
        function.body.insert(function.body.index(loop), restore)
        loop.iter = ast.parse('range(start_epoch, args.num_epochs)', mode='eval').body
        loop.body.append(ast.parse('_epoch_resume.save(model, optimizer, train_loader, args, round_seed, labeled_indices, epoch + 1, best_val_accuracy, best_state, history)').body[0])
        ast.fix_missing_locations(tree)
        self.engine.__dict__['_epoch_resume'] = self
        exec(compile(tree, self.engine.__file__ + ':epoch_resume', 'exec'), self.engine.__dict__)
        self.engine.query_batch = self.query
        def save_round(path, value):
            self.original_save(path, value)
            if Path(path).name == 'latest.pt' and 'round' in value:
                epoch_path = self.output / 'checkpoints/epoch_resume.pt'
                if epoch_path.exists():
                    state = self.engine.load_torch_checkpoint(epoch_path, 'cpu')
                    if state['round'] == int(value['round']):
                        epoch_path.unlink()
                        epoch_path.with_suffix('.json').unlink(missing_ok=True)
                acquisition = self.output / 'checkpoints' / f"acquisition_round_{int(value['round'])}.pt"
                acquisition.unlink(missing_ok=True)
        self.engine.atomic_torch_save = save_round
        return self


def discard_committed_epoch(engine, output):
    output = Path(output)
    progress = output / 'checkpoints/epoch_resume.pt'
    boundary = output / 'checkpoints/latest.pt'
    if not boundary.exists():
        boundary = output / 'checkpoints/final_best.pt'
    if progress.exists() and boundary.exists():
        saved = engine.load_torch_checkpoint(progress, 'cpu')
        committed = engine.load_torch_checkpoint(boundary, 'cpu')
        if int(saved['round']) <= int(committed['round']):
            progress.unlink()
            progress.with_suffix('.json').unlink(missing_ok=True)
