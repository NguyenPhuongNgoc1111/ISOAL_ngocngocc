"""Run one isolated human-only ISOAL configuration on two c-batch GPUs."""
import fcntl
import json
import os
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(SOURCE),
    str(SOURCE / "experiments/validation_5pct"), str(SOURCE / "experiments/parallel_vcr"),
    str(SOURCE / "experiments/transition_diagnostics")]


def main():
    import isoal_protocol as iso
    plan = json.loads(Path(os.environ["ROUND0_FRACTION_PLAN"]).read_text())
    if SOURCE != Path(plan["snapshot_root"]):
        raise ValueError("ISOAL must execute from its frozen two-GPU snapshot")
    iso.verify_plan(plan)
    if sys.argv[1:] == ["--preflight"]:
        print("ISOAL_2GPU_ENTRYPOINT_PREFLIGHT_PASS", plan["training_seed"], flush=True)
        return
    import protocol as validation
    import ours_round0_fraction_sweep
    import round0_fraction_sweep_protocol
    import resume_support
    import train_parallel_fraction
    import run as engine
    variant = os.environ["ROUND0_FRACTION_VARIANT"]
    control = Path(os.environ["ICIP4_VCR_CONTROL"])
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / "training.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    resume_support.checkpoint_row = iso.checkpoint_row
    print("ISOAL_RECOVERY_STATE", json.dumps(resume_support.recover_completed_rounds(plan, variant, control)), flush=True)
    resume_support.install_atomic_metrics(engine)
    ours_round0_fraction_sweep.verify_plan = iso.verify_plan
    installed = []

    def install(engine, actual, actual_variant):
        installed.append(validation.install_validation(engine, actual, actual_variant, iso.install_initialization))

    round0_fraction_sweep_protocol.install_fraction_initialization = install
    train_parallel_fraction.audit = iso.completion_audit
    train_parallel_fraction.main()
    if len(installed) != 1 or len(installed[0].calls) != 1:
        raise ValueError("The actual ISOAL loader did not use the reviewed split exactly once")


if __name__ == "__main__":
    main()
