"""Run one frozen CUB200 percentage configuration using the validated VCR backend."""

import json
import os
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(SOURCE / "experiments/transition_diagnostics"), str(SOURCE)]
from round0_fraction_sweep_protocol import install_fraction_initialization as original_install


def install_cub_fraction_initialization(engine, plan, variant):
    original_install(engine, plan, variant)
    # Dataset is named cub200, but the pinned run.py calls initial_cub.
    # Bind the percentage initializer to that actual API, in this process only.
    engine.initial_cub = engine.initial_cub200


def main():
    from prepare_cub_fraction import verify_plan
    plan = json.loads(Path(os.environ["ROUND0_FRACTION_PLAN"]).read_text())
    if SOURCE != Path(plan["snapshot_root"]) or plan["dataset"] != "cub200":
        raise ValueError("CUB200 must execute from its isolated frozen source")
    verify_plan(plan)
    import ours_round0_fraction_sweep
    import round0_fraction_sweep_protocol
    ours_round0_fraction_sweep.verify_plan = verify_plan
    round0_fraction_sweep_protocol.install_fraction_initialization = install_cub_fraction_initialization
    from train_parallel_fraction import main as run
    run()


if __name__ == "__main__":
    main()
