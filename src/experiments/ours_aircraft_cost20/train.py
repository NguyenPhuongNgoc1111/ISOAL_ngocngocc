"""Reuse the validated four-GPU and resumable validation runner without source edits."""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cost_protocol as cost


def main():
    plan = json.loads(Path(os.environ["ROUND0_FRACTION_PLAN"]).read_text())
    if str(HERE.parents[1]) != plan["snapshot_root"] or os.environ["ROUND0_FRACTION_VARIANT"] != "w_T":
        raise ValueError("Execute only the frozen Ours + T cost-1/20 configuration")
    cost.verify_plan(plan)
    cost.validation.verify_plan = cost.verify_plan
    from train_validation import main as run
    run()


if __name__ == "__main__":
    main()
