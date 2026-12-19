"""Execute an isolated Insect-mini training-seed-1/2 plan with four-GPU VCR."""

import json
import os
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(SOURCE / "experiments/transition_diagnostics"), str(SOURCE)]


def main():
    from prepare_insect_fraction_seeds12 import verify_plan
    plan = json.loads(Path(os.environ["ROUND0_FRACTION_PLAN"]).read_text())
    if SOURCE != Path(plan["snapshot_root"]):
        raise ValueError("Insect training must execute from its frozen source snapshot")
    verify_plan(plan)
    import ours_round0_fraction_sweep
    ours_round0_fraction_sweep.verify_plan = verify_plan
    from train_parallel_fraction import main as run
    run()


if __name__ == "__main__":
    main()
