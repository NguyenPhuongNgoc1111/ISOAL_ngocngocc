"""Run one new validation experiment using the frozen four-GPU VCR backend."""
import json
import fcntl
import os
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(SOURCE / "experiments/parallel_vcr"),
               str(SOURCE / "experiments/transition_diagnostics"), str(SOURCE)]


def main():
    from protocol import PROTOCOL, install_validation, verify_plan
    plan = json.loads(Path(os.environ["ROUND0_FRACTION_PLAN"]).read_text())
    if SOURCE != Path(plan["snapshot_root"]):
        raise ValueError("Training must execute from its frozen source snapshot")
    verify_plan(plan)
    if sys.argv[1:] == ["--preflight"]:
        print("VALIDATION_TRAIN_ENTRYPOINT_PREFLIGHT_PASS", plan["dataset"],
              plan["percent"], plan["training_seed"], flush=True)
        return
    import ours_round0_fraction_sweep
    import round0_fraction_sweep_protocol
    import train_parallel_fraction
    import run as engine
    from resume_support import install_atomic_metrics, recover_completed_rounds
    variant = os.environ["ROUND0_FRACTION_VARIANT"]
    control = Path(os.environ["ICIP4_VCR_CONTROL"])
    control.mkdir(parents=True, exist_ok=True)
    lock = (control / "training.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    print("VALIDATION_RECOVERY_STATE", json.dumps(recover_completed_rounds(plan, variant, control)), flush=True)
    install_atomic_metrics(engine)
    ours_round0_fraction_sweep.verify_plan = verify_plan
    original = round0_fraction_sweep_protocol.install_fraction_initialization
    installed = []

    def install(engine, actual_plan, variant):
        installed.append(install_validation(engine, actual_plan, variant, original))

    round0_fraction_sweep_protocol.install_fraction_initialization = install
    train_parallel_fraction.main()
    if len(installed) != 1 or len(installed[0].calls) != 1:
        raise ValueError("The actual loader did not use the reviewed validation split exactly once")
    variant = os.environ["ROUND0_FRACTION_VARIANT"]
    output = Path(plan["variants"][variant]["output_dir"])
    manifest = json.loads((output / "run_manifest.json").read_text())
    if manifest["validation_split"]["protocol"] != PROTOCOL:
        raise ValueError("Validation protocol missing from completed run manifest")
    report = json.loads((output / "parallel_completion_audit.json").read_text())
    report.update(validation_5pct_verified=True, validation_excluded_from_R0_and_T=True,
                  validation_protocol=PROTOCOL)
    (output / "validation_completion_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("VALIDATION_5PCT_COMPLETION_AUDIT_PASS", flush=True)


if __name__ == "__main__":
    main()
