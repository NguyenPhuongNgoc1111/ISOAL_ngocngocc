"""Execute cost 1/100 with the unchanged validation, four-GPU and resume backend."""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cost100_protocol as protocol


def main():
    plan = json.loads(Path(os.environ['ROUND0_FRACTION_PLAN']).read_text())
    if str(HERE.parents[1]) != plan['snapshot_root'] or os.environ['ROUND0_FRACTION_VARIANT'] != 'w_T':
        raise ValueError('Use only the frozen Uchida Ours + T cost-1/100 entrypoint')
    protocol.verify_plan(plan)
    protocol.validation.verify_plan = protocol.verify_plan
    from train_validation import main as run
    run()


if __name__ == '__main__':
    main()
