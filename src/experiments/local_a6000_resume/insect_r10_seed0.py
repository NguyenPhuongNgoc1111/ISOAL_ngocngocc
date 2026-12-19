"""Prepare and resume the isolated Insect-mini R0=10%, Ours+T seed-0 pilot.

The original Uchida output, frozen source, and VCR cache are read-only inputs.
Only absolute paths are rebased for this machine; scientific arguments stay fixed.
"""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


SRC = Path(__file__).resolve().parents[2]
PILOT = SRC / "result/local_a6000_pilot/insect_r10_t_seed0"
BISE = Path("/home/pj25000145/ku50002315/ICIP_4/src")
UCHIDA = Path("/home/pj25001010/ku50002098/ICIP_4/src")
ORIGINAL = PILOT / "original_plan/paired_plan.json"
SNAPSHOT = PILOT / "source/src"
PROJECT = PILOT / "project"
CONTROL = PILOT / "working_control"
PLAN = PILOT / "working_plan/paired_plan.json"
SPLIT = PILOT / "working_plan/split_plan.json"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def relocalize(value):
    if isinstance(value, str):
        if value.startswith(str(BISE) + "/"):
            return str(SRC / Path(value).relative_to(BISE))
        if value.startswith(str(UCHIDA) + "/"):
            return str(PROJECT / Path(value).relative_to(UCHIDA))
        return value
    if isinstance(value, list):
        return [relocalize(x) for x in value]
    if isinstance(value, dict):
        return {relocalize(k): relocalize(v) for k, v in value.items()}
    return value


def output_path(variant):
    path = (PROJECT / "result/B_100/insect_mini/Ours/diagnostics"
            / "validation_5pct_seed42/round0_fraction_0p10_seed17" / variant)
    if variant == "w_T":
        path /= "alpha_0_0"
    return path / "cost_1_50/seed0"


def prepare_plan():
    if not ORIGINAL.is_file():
        raise FileNotFoundError(ORIGINAL)
    original = json.loads(ORIGINAL.read_text())
    if (original["dataset"], original["percent"], original["training_seed"],
            original["variants"]["w_T"]["args"]["budget"]) != ("insect_mini", 10, 0, 100):
        raise ValueError("Wrong original experiment")
    missing, changed = [], []
    for original_path, expected in original["input_sha256"].items():
        local = Path(relocalize(original_path))
        if not local.is_file():
            missing.append(str(local))
        elif sha(local) != expected:
            changed.append(str(local))
    if missing or changed:
        raise ValueError("Missing inputs: " + repr(missing) + "; SHA mismatch: " + repr(changed))
    for relative, digest in original["snapshot_sha256"].items():
        if sha(SNAPSHOT / relative) != digest:
            raise ValueError("Frozen source mismatch: " + relative)
    split_original = Path(relocalize(original["split_plan_path"]))
    split = relocalize(json.loads(split_original.read_text()))
    SPLIT.parent.mkdir(parents=True, exist_ok=True)
    SPLIT.write_text(json.dumps(split, indent=2, sort_keys=True) + "\n")

    plan = relocalize(copy.deepcopy(original))
    plan["project_root"] = str(PROJECT)
    plan["snapshot_root"] = str(SNAPSHOT)
    plan["plan_path"] = str(PLAN)
    plan["split_plan_path"] = str(SPLIT)
    old_split = relocalize(original["split_plan_path"])
    plan["input_sha256"][str(SPLIT)] = sha(SPLIT)
    del plan["input_sha256"][old_split]
    for variant in ("w_T", "w_o_T"):
        target = str(output_path(variant))
        plan["variants"][variant]["output_dir"] = target
        plan["variants"][variant]["args"]["output_dir"] = target
    PLAN.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    print("LOCAL_PLAN_PREPARED", PLAN, flush=True)
    return plan


def prepare_output(plan):
    import torch

    original_dir = PILOT / "original_output"
    target = output_path("w_T")
    if target.exists():
        raise FileExistsError("Working output already exists; refusing to overwrite: " + str(target))
    if not (original_dir / "checkpoints/round_5_best.pt").is_file():
        raise FileNotFoundError("Original R4 checkpoint has not finished copying")
    shutil.copytree(original_dir, target, ignore=shutil.ignore_patterns("latest.pt", "best_overall.pt"))
    expected_args = plan["variants"]["w_T"]["args"]
    for path in sorted((target / "checkpoints").glob("round_*_best.pt")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        old_args = checkpoint["args"]
        differences = {k for k in expected_args if old_args.get(k) != expected_args[k]}
        if differences != {"output_dir", "round0_full_path"}:
            raise ValueError(f"Checkpoint scientific settings changed at {path}: {differences}")
        checkpoint["args"] = dict(expected_args)
        temporary = path.with_suffix(".local_tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)
        del checkpoint
    manifest_path = target / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["args"] = dict(expected_args)
    manifest["validation_split"]["split_plan_path"] = str(SPLIT)
    manifest["validation_split"]["split_plan_sha256"] = sha(SPLIT)
    manifest["execution_backend"]["control"] = str(CONTROL)
    manifest["execution_backend"]["source_root"] = str(SNAPSHOT)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (target / "parallel_reference_plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    shutil.copytree(PILOT / "original_control", CONTROL,
                    ignore=shutil.ignore_patterns("training.lock", "job.out", "job.err"))
    print("LOCAL_OUTPUT_PREPARED", target, flush=True)


def setup_environment(plan):
    os.environ["ICIP4_PROJECT_ROOT"] = str(PROJECT)
    os.environ["ROUND0_FRACTION_PLAN"] = str(PLAN)
    os.environ["ROUND0_FRACTION_VARIANT"] = "w_T"
    os.environ["ICIP4_VCR_CONTROL"] = str(CONTROL)
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path[:0] = [str(SNAPSHOT / "experiments/validation_5pct"),
                   str(SNAPSHOT / "experiments/parallel_vcr"),
                   str(SNAPSHOT / "experiments/transition_diagnostics"), str(SNAPSHOT),
                   str(SRC / "experiments/validation_5pct")]


def run_preflight(plan):
    setup_environment(plan)
    from single_gpu_resume import load_module, transformed_source
    entry = SNAPSHOT / "experiments/validation_5pct/train_validation.py"
    sys.argv = [str(entry), "--preflight"]
    load_module("local_validation_preflight", entry).main()
    for relative, gpu in (("experiments/parallel_vcr/train_parallel_fraction.py", False),
                          ("experiments/parallel_vcr/gpu_validation.py", True)):
        path = SNAPSHOT / relative
        modified, _ = transformed_source(path.read_text(), gpu_validation=gpu)
        compile(modified, str(path), "exec")
    print("LOCAL_PREFLIGHT_PASS", flush=True)


def check_rng(plan):
    setup_environment(plan)
    import torch
    import torchvision
    import timm
    import numpy as np
    import PIL
    from parallel_vcr import restore_rng, make_model, heads_digest

    versions = (sys.version_info[:2], torch.__version__, torchvision.__version__,
                timm.__version__, np.__version__, PIL.__version__)
    expected = ((3, 9), "2.7.1+cu118", "0.22.1+cu118", "1.0.22", "2.0.2", "11.3.0")
    if versions != expected:
        raise ValueError(f"Runtime differs from Genkai: {versions} != {expected}")
    task_path = CONTROL / "vcr_round5/task_plan.pt"
    results = json.loads((CONTROL / "vcr_round5/results.json").read_text())["tasks"]
    task_plan = torch.load(task_path, map_location="cpu", weights_only=False)
    task = next(t for t in task_plan["tasks"] if str(t["task_id"]) not in results)
    restore_rng(task["rng_before"], "cuda:0")
    model = make_model(dict(model_backbone="vit_b_16", num_classes=190,
                            num_super_classes=17, image_size=224))
    actual = heads_digest(model)
    if actual != task["initial_heads_digest"]:
        raise ValueError(f"Saved VCR head RNG cannot be replayed: {actual} != {task['initial_heads_digest']}")
    print("LOCAL_RNG_REPLAY_PASS", task["task_id"], versions, flush=True)


def check_gpu(plan):
    setup_environment(plan)
    from single_gpu_resume import load_module, transformed_source

    path = SNAPSHOT / "experiments/parallel_vcr/gpu_validation.py"
    modified, _ = transformed_source(path.read_text(), gpu_validation=True)
    sys.argv = [str(path), "--output", str(CONTROL / "local_gpu_validation.json")]
    load_module("local_gpu_validation", path, modified).main()


def run_train(plan):
    setup_environment(plan)
    import csv
    import torch
    from single_gpu_resume import load_module, transformed_source
    from ours_no_t_matched import command_for

    if torch.cuda.device_count() != 1:
        raise ValueError("Exactly one local A6000 must be visible")
    gpu_report = json.loads((CONTROL / "local_gpu_validation.json").read_text())
    if gpu_report.get("status") != "PASS" or len(gpu_report.get("gpus", [])) != 1:
        raise ValueError("The local single-GPU VCR validation must pass first")
    data_root = Path(plan["environment"]["INAT21_INSECT_MINI_ROOT"])
    for manifest_name, expected in (("train_manifest.csv", 126300), ("test_manifest.csv", 25260)):
        with (data_root / manifest_name).open(newline="") as stream:
            names = [row["file_name"] for row in csv.DictReader(stream)]
        missing = [name for name in names if not (data_root / name).is_file()]
        if len(names) != expected or missing:
            raise ValueError(f"Dataset incomplete: {manifest_name}, {len(names)} rows, {len(missing)} missing")
    check_rng(plan)
    path = SNAPSHOT / "experiments/parallel_vcr/train_parallel_fraction.py"
    modified, changes = transformed_source(path.read_text())
    load_module("train_parallel_fraction", path, modified)
    audit = {"original_snapshot": plan["snapshot_sha256"],
             "topology": "single_gpu_serial_cached_vcr_v1",
             "execution_only_replacements": changes,
             "runtime": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}}
    (CONTROL / "local_execution_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    entry = SNAPSHOT / "experiments/validation_5pct/train_validation.py"
    sys.argv = [str(entry)] + command_for(plan["variants"]["w_T"]["args"])[2:]
    load_module("local_validation_train", entry).main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "output", "preflight", "rng", "gpu", "train"))
    args = parser.parse_args()
    plan = prepare_plan() if args.phase == "plan" else json.loads(PLAN.read_text())
    if args.phase == "output":
        prepare_output(plan)
    elif args.phase == "preflight":
        run_preflight(plan)
    elif args.phase == "rng":
        check_rng(plan)
    elif args.phase == "gpu":
        check_gpu(plan)
    elif args.phase == "train":
        run_train(plan)


if __name__ == "__main__":
    main()
