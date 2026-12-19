"""Isolated entrypoint: one R0=3%/5% configuration, four-GPU VCR, original trainer."""

import copy
import json
import os
from pathlib import Path
import signal
import sys


def main():
    allocated = sorted(os.sched_getaffinity(0))
    os.environ["ICIP4_ALLOCATED_CPUS"] = json.dumps(allocated)
    os.sched_setaffinity(0, set(allocated[:max(1, len(allocated) // 4)]))
    source = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(Path(__file__).parent), str(source / "experiments/transition_diagnostics"), str(source)]
    project = Path(os.environ["ICIP4_PROJECT_ROOT"])
    os.chdir(project)
    import numpy as np
    import torch
    from ours_round0_fraction_sweep import verify_plan
    from round0_fraction_sweep_protocol import install_fraction_initialization
    from parallel_vcr import ParallelVCR, capture_rng, restore_rng
    import ISO
    import run as engine

    plan = json.loads(Path(os.environ["ROUND0_FRACTION_PLAN"]).read_text())
    variant = os.environ["ROUND0_FRACTION_VARIANT"]
    verify_plan(plan)
    config = plan["variants"][variant]
    output = Path(config["output_dir"])
    manifest = output / "run_manifest.json"
    resumed = output.exists() and any(output.iterdir())
    if resumed:
        if not manifest.is_file() or json.loads(manifest.read_text()).get("execution_backend", {}).get("name") != "parallel_vcr_4gpu_v1":
            raise ValueError("Existing output was not created by this isolated parallel backend")
        plan = copy.deepcopy(plan)
        plan["variants"][variant]["args"]["resume"] = True
        if "--resume" not in sys.argv:
            sys.argv.append("--resume")
    output.mkdir(parents=True, exist_ok=True)
    (output / "parallel_reference_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    install_fraction_initialization(engine, plan, variant)
    selectors = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",") if v.strip()]
    if len(selectors) != 4 or len(set(selectors)) != 4 or torch.cuda.device_count() != 4:
        raise RuntimeError("This job requires exactly four allocated GPUs for one configuration")
    backend = ParallelVCR(os.environ["ICIP4_VCR_CONTROL"], selectors)
    ISO.get_expected_improvement = backend
    original_query = engine.query
    original_manifest = engine.write_run_manifest
    original_payload = engine.checkpoint_payload
    original_load = engine.load_checkpoint
    original_save = torch.save

    def query_with_round(*args, **kwargs):
        backend.round = kwargs["round"]
        return original_query(*args, **kwargs)

    def manifest_with_backend(*args, **kwargs):
        original_manifest(*args, **kwargs)
        value = json.loads(manifest.read_text())
        value["execution_backend"] = {"name": "parallel_vcr_4gpu_v1", "gpus": 4,
                                      "parallel_stage": "VCR auxiliary fits of this one configuration",
                                      "main_training_gpus": 1, "per_fit_batch_size": 32,
                                      "original_core_unchanged": True, "source_root": str(source),
                                      "control": os.environ["ICIP4_VCR_CONTROL"]}
        manifest.write_text(json.dumps(value, indent=2) + "\n")

    def payload_with_rng(*args, **kwargs):
        value = original_payload(*args, **kwargs)
        value["parallel_vcr_rng_state"] = capture_rng("cuda:0")
        return value

    def load_with_rng(path, device):
        value = original_load(path, device)
        if Path(path).name == "latest.pt":
            if "parallel_vcr_rng_state" not in value:
                raise ValueError("A resumed checkpoint lacks the matching RNG state")
            restore_rng(value["parallel_vcr_rng_state"], device)
        return value

    def atomic_checkpoint_save(value, path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and Path(path).parent.name == "checkpoints":
            destination = Path(path)
            temporary = destination.with_suffix(".atomic_tmp")
            with temporary.open("wb") as stream:
                original_save(value, stream, *args, **kwargs)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(destination)
        else:
            original_save(value, path, *args, **kwargs)

    def terminate(signum, frame):
        raise InterruptedError(f"Scheduler signal {signum}; completed rounds and VCR task scores are retained")

    engine.query = query_with_round
    engine.write_run_manifest = manifest_with_backend
    engine.checkpoint_payload = payload_with_rng
    engine.load_checkpoint = load_with_rng
    torch.save = atomic_checkpoint_save
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    try:
        engine.main()
    except BaseException:
        backend.close(abort=True)
        raise
    else:
        backend.close()
    finally:
        torch.save = original_save
    audit(plan, variant)


def audit(plan, variant):
    import csv
    import numpy as np
    import torch
    config = plan["variants"][variant]
    output = Path(config["output_dir"])

    def normalized(args):
        return {key: value for key, value in args.items() if key != "resume"}

    expected_args = normalized(config["args"])
    actual = json.loads((output / "run_manifest.json").read_text())
    if normalized(actual["args"]) != expected_args:
        raise ValueError("Actual scientific arguments differ from the original one-GPU protocol")
    with (output / "round_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["round"]) for row in rows] != list(range(6)):
        raise ValueError("R0-R5 have not all completed")
    initial = np.load(plan["initial_path"], allow_pickle=False)
    if int(rows[0]["human_full_count"]) != plan["initial_count"]:
        raise ValueError("Initial Human-Full count changed")
    for round_id in range(6):
        checkpoint = torch.load(output / "checkpoints" / f"round_{round_id+1}_best.pt",
                                map_location="cpu", weights_only=False, mmap=True)
        if normalized(checkpoint["args"]) != expected_args or "parallel_vcr_rng_state" not in checkpoint:
            raise ValueError("A checkpoint contains inconsistent settings or lacks resumable RNG state")
        for kind in ("weak", "full"):
            matrix = checkpoint[f"transition_matrix_{kind}"]
            if variant == "w_T":
                np.testing.assert_allclose(matrix, np.load(plan["matrices"][kind]["path"], allow_pickle=False), rtol=0, atol=1e-15)
            elif matrix is not None:
                raise ValueError("A no-T checkpoint unexpectedly contains T")
        if round_id == 0:
            expected = np.zeros(plan["pool_count"], dtype=int)
            expected[initial] = 3
            np.testing.assert_array_equal(checkpoint["annotation_type"], expected)
    report = {"R0_R5_complete": True, "original_scientific_arguments_match": True,
              "initial_labels_and_T_verified": True, "gpus": 4, "parallel_stage": "VCR auxiliary fits",
              "main_training_gpus": 1, "partial_VCR_scores_cached": True, "checkpoint_RNG_saved": True}
    (output / "parallel_completion_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PARALLEL_FRACTION_COMPLETION_AUDIT_PASS", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
