"""Run one immutable Human-Full baseline with fraction R0 and safe round resume."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parents[1])]
import conventional_protocol as protocol
from experiments.conventional import run as engine


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true')
    options=parser.parse_args()
    plan=json.loads(options.plan.read_text())
    if Path(plan['snapshot_root'])!=HERE.parents[1]:raise ValueError('Use the frozen production source')
    protocol.verify_plan(plan)
    if options.preflight:
        protocol.install(engine,plan)
        sys.argv=['conventional',*protocol.cli_args(protocol.expected_args(plan))]
        engine.parse_args()
        print('CONVENTIONAL_FRACTION_ENTRYPOINT_PREFLIGHT_PASS',plan['dataset'],plan['strategy'],plan['training_seed'],flush=True)
        return
    with (Path(plan['job_control'])/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        resume=protocol.choose_resume(engine,plan)
        from lazy_loader import install_source
        install_source(plan)
        output=Path(plan['output_dir']);output.mkdir(parents=True,exist_ok=True)
        protocol.atomic_json(output/'launch_plan.json',dict(plan_sha256=protocol.sha(plan['plan_path'])))
        protocol.install(engine,plan,resume)
        sys.argv=['conventional',*protocol.cli_args(protocol.expected_args(plan,resume))]
        engine.main()
        protocol.completion_audit(plan)


if __name__=='__main__':main()
