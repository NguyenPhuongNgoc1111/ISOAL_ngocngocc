"""Use the unchanged four-GPU backend with a frozen training-seed-1/2 plan."""

import json
import os
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(SOURCE / "experiments/transition_diagnostics"), str(SOURCE)]


def main():
    from prepare_fraction_seeds12 import verify_plan
    plan = json.loads(Path(os.environ["ROUND0_FRACTION_PLAN"]).read_text())
    if SOURCE != Path(plan["snapshot_root"]):
        raise ValueError("Training must execute from the isolated frozen source snapshot")
    verify_plan(plan)
    import ours_round0_fraction_sweep
    ours_round0_fraction_sweep.verify_plan = verify_plan
    if plan["dataset"] == "cub200":
        import round0_fraction_sweep_protocol
        from train_cub_fraction import install_cub_fraction_initialization
        round0_fraction_sweep_protocol.install_fraction_initialization = install_cub_fraction_initialization
    from train_parallel_fraction import main as run
    run()


if __name__ == "__main__":
    main()
