"""Execute the unchanged training loop with the paired fraction initializer."""

import json
import os
from pathlib import Path
import sys

from round0_fraction_sweep_protocol import install_fraction_initialization


def main():
    from ours_round0_fraction_sweep import verify_plan

    plan_path = Path(os.environ["ROUND0_FRACTION_PLAN"])
    plan = json.loads(plan_path.read_text())
    variant = os.environ["ROUND0_FRACTION_VARIANT"]
    verify_plan(plan)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import run as engine

    install_fraction_initialization(engine, plan, variant)
    engine.main()


if __name__ == "__main__":
    main()
