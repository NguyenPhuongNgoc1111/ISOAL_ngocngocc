"""Resume a reviewed completed-round checkpoint with the original one-GPU loop."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(SOURCE/'experiments/transition_diagnostics'), str(SOURCE)]
from resume_protocol import (atomic_checkpoint_save, atomic_json, completion_audit,
                             install_resume, load_checked, metadata_audit,
                             resumed_legacy_plan, verify_plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-plan', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    options = parser.parse_args()
    plan = json.loads(options.resume_plan.read_text())
    verify_plan(plan)
    os.chdir(plan['project_root'])
    legacy, variant = plan['original_plan'], plan['variant']
    output = Path(legacy['variants'][variant]['output_dir'])
    lock = None
    if not options.preflight:
        lock = (output/'resume.lock').open('a')
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    checkpoint, previous_rows, audit = load_checked(plan)
    del checkpoint
    from ours_no_t_matched import command_for
    resumed = resumed_legacy_plan(legacy, variant)
    command = command_for(resumed['variants'][variant]['args'])
    sys.argv = [str(Path(__file__)), *command[2:]]
    import run as engine
    install_resume(engine, plan)
    if options.preflight:
        import arguments
        old_device = arguments.set_device
        arguments.set_device = lambda args: 'cuda:0'
        try:
            parsed = engine.parse_option()
        finally:
            arguments.set_device = old_device
        assert vars(parsed) == resumed['variants'][variant]['args']
        metadata = metadata_audit(plan)
        report = dict(status='PASS', **audit, metadata=metadata,
                      dataset=legacy['dataset'], variant=variant,
                      changed_CLI_fields=['resume'], main_training_gpus=1)
        print('RESUME_PREFLIGHT '+json.dumps(report), flush=True)
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Resume training must run in an allocated GPU job')
    original_save = torch.save
    torch.save = lambda value, target, *a, **kw: atomic_checkpoint_save(original_save, value, target, *a, **kw)
    atomic_json(Path(plan['control'])/'runtime_resume.json', dict(
        checkpoint=plan['checkpoint_path'], source_checkpoint_sha256=plan['checkpoint_sha256'],
        next_R=plan['next_R'], remaining_rounds=list(range(plan['next_R'], 6)),
        legacy_rng_unavailable=audit['legacy_rng_unavailable'],
        hostname=os.uname().nodename, gpu=torch.cuda.get_device_name(0), main_training_gpus=1))
    print('RESUME_START '+json.dumps(audit), flush=True)
    try:
        engine.main()
    finally:
        torch.save = original_save
    completion_audit(plan, previous_rows)


if __name__ == '__main__': main()
