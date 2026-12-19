"""Reuse the validated four-GPU runner with an Aircraft 3%/5%/10% plan."""

import json
import os
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(SOURCE / "experiments/transition_diagnostics"), str(SOURCE)]


def main():
    from prepare_aircraft_fraction import verify_plan
    plan = json.loads(Path(os.environ["ROUND0_FRACTION_PLAN"]).read_text())
    if SOURCE != Path(plan["snapshot_root"]) or plan["dataset"] != "aircraft":
        raise ValueError("Aircraft must execute exclusively from its frozen source snapshot")
    verify_plan(plan)
    # Override the metadata verifier in this process only. The existing runner,
    # percentage initializer, original trainer and VCR implementation stay intact.
    import ours_round0_fraction_sweep
    ours_round0_fraction_sweep.verify_plan = verify_plan
    from train_parallel_fraction import main as run
    run()


if __name__ == "__main__":
    main()
