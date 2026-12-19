"""Execute one matched method with the original four-GPU VCR/resume backend."""
import fcntl
import json
import os
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(SOURCE)]


def main():
    import matched_protocol as matched
    plan = json.loads(Path(os.environ['ROUND0_FRACTION_PLAN']).read_text())
    variant = os.environ['ROUND0_FRACTION_VARIANT']
    if SOURCE != Path(plan['snapshot_root']) or variant != matched.CONFIGS[plan['configuration']]['variant']:
        raise ValueError('Use only the matching frozen source and reviewed variant')
    matched.verify_plan(plan)
    if sys.argv[1:] == ['--preflight']:
        print('MATCHED_ENTRYPOINT_PREFLIGHT_PASS', plan['dataset'], plan['configuration'], plan['training_seed'], flush=True)
        return
    import ours_round0_fraction_sweep
    import round0_fraction_sweep_protocol
    import resume_support
    import train_parallel_fraction
    import run as engine
    control = Path(os.environ['ICIP4_VCR_CONTROL'])
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / 'training.lock').open('a')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    resume_support.checkpoint_row = matched.checkpoint_row
    print('MATCHED_RECOVERY_STATE', json.dumps(resume_support.recover_completed_rounds(plan, variant, control)), flush=True)
    resume_support.install_atomic_metrics(engine)
    ours_round0_fraction_sweep.verify_plan = matched.verify_plan
    installed = []

    def install(engine, actual, actual_variant):
        installed.append(matched.validation.install_validation(engine, actual, actual_variant, matched.install_initialization))

    round0_fraction_sweep_protocol.install_fraction_initialization = install
    train_parallel_fraction.audit = matched.completion_audit
    train_parallel_fraction.main()
    if len(installed) != 1 or len(installed[0].calls) != 1:
        raise ValueError('The loader did not apply the reviewed validation split exactly once')


if __name__ == '__main__':
    main()
