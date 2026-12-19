"""Run one immutable conventional Aircraft plan; resume only its own checkpoints."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import conventional_protocol as protocol
from experiments.conventional import run as engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    protocol.verify_plan(plan)
    lock_path = Path(plan["job_control"]) / "run.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume = protocol.choose_resume(engine, plan)
        protocol.install(engine, plan, resume)
        sys.argv = ["conventional", *protocol.cli_args(protocol.expected_args(plan, resume))]
        engine.main()
        protocol.completion_audit(plan)


if __name__ == "__main__":
    main()
