"""Run one validated ICIP round stage with only the GPUs that stage needs.

This adapter leaves the frozen scientific source unchanged. VCR uses its
four-worker backend; the training stage uses the reviewed one-GPU allocation
adapter and never recomputes VCR. It does not submit or cancel PJM jobs.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types


class StageComplete(Exception):
    """The requested stage committed its output and may end successfully."""


SUPPORTED_ENTRIES = {
    "validation_5pct": ("train_validation.py", None),
    "mammal_insect_10pct": ("train.py", "matched_protocol"),
    "mammal_isoal_icip_5pct": ("train.py", "matched_protocol"),
    "insect_isoal_icip_5pct": ("train.py", "matched_protocol"),
    "icip_aircraft_10pct": ("train.py", "icip_protocol"),
    "isoal_aircraft_10pct": ("train.py", "isoal_protocol"),
    "ours_aircraft_cost20": ("train.py", None),
    "ours_aircraft_cost20_uchida": ("train.py", None),
    "ours_aircraft_cost100_uchida": ("train.py", None),
    "ours_mammal_insect_costs_5pct": ("train.py", None),
}

VALUE_ARGS = {
    "seed", "device", "batch_size", "num_workers", "model_backbone", "optimizer",
    "lr", "num_epochs", "output_dir", "dataset", "uncertainty", "num_rounds",
    "budget", "cost_weak", "cost_human_weak", "transition_matrix_smoothing_alpha",
    "transition_matrix_source", "round0_selection_seed", "ai_full_to_weak_mode",
    "round0_full_path",
}
BOOLEAN_ARGS = {"no_transition_matrix", "no_vlm_labels", "no_ai_full", "resume"}


def scientific_cli(args):
    command = []
    for key in sorted(VALUE_ARGS):
        command.extend((f"--{key}", str(args[key])))
    command.extend(f"--{key}" for key in sorted(BOOLEAN_ARGS) if args[key])
    return command


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError("Frozen allocation adapter no longer matches: " + before)
    return source.replace(before, after, 1)


def load_module(name, path, source=None):
    if source is None:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    else:
        module = types.ModuleType(name)
        module.__file__ = str(path)
        module.__package__ = ""
        sys.modules[name] = module
        exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def stage_path(output, round_index):
    return Path(output) / "checkpoints" / f"query_round_{round_index}.pt"


def verify_pending(pending, plan, variant, round_index, latest):
    import numpy as np

    if pending.get("schema_version") != 1 or pending.get("round_index") != round_index:
        raise ValueError("Staged query checkpoint has the wrong version or round")
    if pending.get("plan_sha256") != sha256(plan["plan_path"]):
        raise ValueError("Staged query checkpoint belongs to a different plan")
    if pending.get("variant") != variant or pending.get("parent_latest_sha256") != sha256(latest):
        raise ValueError("Staged query checkpoint belongs to a different parent round")
    allocation = np.asarray(pending["annotation_type"])
    if (allocation.shape != (plan["pool_count"],)
            or not np.issubdtype(allocation.dtype, np.integer)
            or np.any((allocation < 0) | (allocation > 3))):
        raise ValueError("Staged query annotation allocation is invalid")
    if set(pending.get("rng_state", {})) != {"python", "numpy", "torch_cpu", "torch_cuda"}:
        raise ValueError("Staged query checkpoint lacks the complete RNG state")
    return allocation


def install_stage(engine, plan, variant, mode, round_index, control):
    import torch
    from parallel_vcr import capture_rng, restore_rng

    output = Path(plan["variants"][variant]["output_dir"])
    pending_path = stage_path(output, round_index)
    latest = output / "checkpoints" / "latest.pt"
    original_query = engine.query

    if mode == "vcr":
        if round_index == 0:
            raise ValueError("Round 0 has no VCR; use the round0 stage on one GPU")

        def query_stage(*args, **kwargs):
            actual_round = kwargs["round"]
            if actual_round != round_index:
                raise ValueError(f"VCR stage expected R{round_index}, got R{actual_round}")
            if not latest.is_file():
                raise FileNotFoundError("The preceding trained round has no latest.pt")
            selected = original_query(*args, **kwargs)
            payload = {
                "schema_version": 1,
                "round_index": round_index,
                "variant": variant,
                "plan_sha256": sha256(plan["plan_path"]),
                "parent_latest_sha256": sha256(latest),
                "annotation_type": selected.copy(),
                "rng_state": capture_rng("cuda:0"),
            }
            pending_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = pending_path.with_suffix(".partial")
            torch.save(payload, temporary)
            temporary.replace(pending_path)
            verify_pending(payload, plan, variant, round_index, latest)
            print("STAGED_VCR_READY", round_index, pending_path, flush=True)
            raise StageComplete("VCR and selection committed")

        engine.query = query_stage

    elif mode == "train":
        if round_index == 0:
            raise ValueError("Use the round0 stage for the initial training round")

        def train_stage_query(*args, **kwargs):
            actual_round = kwargs["round"]
            if actual_round == round_index + 1:
                raise StageComplete("Requested main-training round committed")
            if actual_round != round_index:
                raise ValueError(f"Training stage expected R{round_index}, got R{actual_round}")
            if not pending_path.is_file() or not latest.is_file():
                raise FileNotFoundError("VCR selection or preceding round checkpoint is missing")
            pending = torch.load(pending_path, map_location="cpu", weights_only=False)
            selected = verify_pending(pending, plan, variant, round_index, latest)
            restore_rng(pending["rng_state"], "cuda:0")
            print("STAGED_QUERY_RESTORED", round_index, flush=True)
            return selected.copy()

        engine.query = train_stage_query

    elif mode == "round0":
        if round_index != 0:
            raise ValueError("Initial training must use round index 0")

        def round0_stage_query(*args, **kwargs):
            actual_round = kwargs["round"]
            if actual_round == 1:
                raise StageComplete("Round 0 committed")
            if actual_round != 0:
                raise ValueError(f"Round-0 stage got R{actual_round}")
            return original_query(*args, **kwargs)

        engine.query = round0_stage_query
    else:
        raise ValueError(f"Unknown stage mode: {mode}")
    return pending_path


def install_main_boundary(engine, plan, variant, mode, round_index, control):
    original_main = engine.main

    def staged_main():
        # Method entry points can replace engine.query before calling main.
        install_stage(engine, plan, variant, mode, round_index, control)
        return original_main()

    engine.main = staged_main


def single_gpu_trainer_source(snapshot, entry_family):
    adapter = snapshot / "experiments/parallel_vcr/train_parallel_fraction.py"
    source = adapter.read_text()
    original_gpus = 2 if entry_family == "isoal_aircraft_10pct" else 4
    backend_name = f"parallel_vcr_{original_gpus}gpu_v1"
    original_selectors = "0,1" if original_gpus == 2 else "0,1,2,3"
    original_word = "two" if original_gpus == 2 else "four"
    replacements = (
        (f"set(allocated[:max(1, len(allocated) // {original_gpus})])", "set(allocated)"),
        (f'os.environ.get("CUDA_VISIBLE_DEVICES", "{original_selectors}")',
         'os.environ.get("CUDA_VISIBLE_DEVICES", "0")'),
        (f"len(selectors) != {original_gpus} or len(set(selectors)) != {original_gpus} "
         f"or torch.cuda.device_count() != {original_gpus}",
         "len(selectors) != 1 or len(set(selectors)) != 1 or torch.cuda.device_count() != 1"),
        (f"This job requires exactly {original_word} allocated GPUs for one configuration",
         "This resume requires exactly one allocated GPU for one configuration"),
        (f'"name": "{backend_name}", "gpus": {original_gpus},',
         f'"name": "{backend_name}", "gpus": 1, "topology_override": "single_gpu_staged_vcr_v1",'),
        (f'"initial_labels_and_T_verified": True, "gpus": {original_gpus},',
         '"initial_labels_and_T_verified": True, "gpus": 1, "topology_override": "single_gpu_staged_vcr_v1",'),
    )
    for before, after in replacements:
        source = replace_once(source, before, after)
    return adapter, source


def main():
    from image_cache import ImageCache, dataset_hook, install_dataset_hook

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--entry", type=Path, required=True)
    parser.add_argument("--variant", choices=("w_T", "w_o_T"), required=True)
    parser.add_argument("--mode", choices=("round0", "vcr", "train"), required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()

    plan_file = options.plan.resolve(strict=True)
    plan = json.loads(plan_file.read_text())
    if Path(plan["plan_path"]).resolve() != plan_file:
        raise ValueError("Plan path differs from the path recorded inside the plan")
    if options.round not in plan["recorded_rounds"]:
        raise ValueError("Stage round is outside the configured experiment")
    if options.mode == "round0" and options.round != 0:
        raise ValueError("round0 stage must use --round 0")
    if options.mode != "round0" and options.round == 0:
        raise ValueError("R0 has no VCR stage")
    snapshot = Path(plan["snapshot_root"]).resolve(strict=True)
    entry = options.entry.resolve(strict=True)
    if (entry.parent.parent.name != "experiments" or
            entry.parent.parent.parent != snapshot or
            SUPPORTED_ENTRIES.get(entry.parent.name, (None,))[0] != entry.name):
        raise ValueError("Entry point is outside the supported frozen source")
    source_paths = [entry.parent, snapshot / "experiments/validation_5pct",
                    snapshot / "experiments/parallel_vcr",
                    snapshot / "experiments/transition_diagnostics", snapshot]
    dataset_source = snapshot / f"{plan['dataset']}.py"
    sys.path[:0] = [str(path) for path in source_paths]
    os.environ.update(plan["environment"])
    os.environ.update({"ROUND0_FRACTION_PLAN": str(plan_file),
                       "ROUND0_FRACTION_VARIANT": options.variant,
                       "ICIP4_PROJECT_ROOT": plan["project_root"],
                       "ICIP4_VCR_CONTROL": str(options.control.resolve())})
    if options.dry_run:
        dataset_hook(dataset_source, plan["dataset"])
    else:
        cache_dir = Path(plan["project_root"]) / "dataset/resized_image_cache"
        install_dataset_hook(
            dataset_source, plan["dataset"],
            ImageCache(cache_dir, plan.get("split_plan_path"), skip_test=options.mode == "vcr"),
        )
    sys.argv = [str(entry), "--preflight"]
    load_module("staged_preflight_entry", entry).main()
    print("STAGED_PLAN_VERIFIED", plan["dataset"], plan["percent"],
          plan["training_seed"], options.variant, options.mode, options.round,
          flush=True)
    if options.dry_run:
        return

    import torch
    import resume_support

    protocol_module = SUPPORTED_ENTRIES[entry.parent.name][1]
    if protocol_module:
        protocol = __import__(protocol_module)
        resume_support.checkpoint_row = protocol.checkpoint_row

    options.control.mkdir(parents=True, exist_ok=True)
    recovery = resume_support.recover_completed_rounds(plan, options.variant, options.control)
    completed = recovery["completed_rounds"]
    if options.mode == "round0" and completed >= 1:
        print("STAGED_ALREADY_COMPLETE", options.mode, options.round, flush=True)
        return
    if options.mode != "round0" and completed >= options.round + 1:
        print("STAGED_ALREADY_COMPLETE", options.mode, options.round, flush=True)
        return
    if completed != options.round:
        raise ValueError(f"R{options.round} stage requires {options.round} completed rounds; found {completed}")
    if options.mode == "vcr":
        pending_path = stage_path(plan["variants"][options.variant]["output_dir"], options.round)
        if pending_path.is_file():
            pending = torch.load(pending_path, map_location="cpu", weights_only=False)
            latest = Path(plan["variants"][options.variant]["output_dir"]) / "checkpoints/latest.pt"
            verify_pending(pending, plan, options.variant, options.round, latest)
            print("STAGED_VCR_ALREADY_COMPLETE", options.round, flush=True)
            return

    expected_gpus = (plan["gpus"] if options.mode == "vcr" else 1)
    if torch.cuda.device_count() != expected_gpus:
        raise RuntimeError(f"{options.mode} needs exactly {expected_gpus} allocated GPU(s)")

    os.chdir(plan["project_root"])

    import run as engine
    from parallel_vcr import capture_rng

    if options.mode != "vcr":
        adapter, modified = single_gpu_trainer_source(snapshot, entry.parent.name)
        load_module("train_parallel_fraction", adapter, modified)

    install_main_boundary(engine, plan, options.variant, options.mode,
                          options.round, options.control)
    sys.argv = [str(entry)] + scientific_cli(plan["variants"][options.variant]["args"])
    try:
        load_module("staged_live_entry", entry).main()
    except StageComplete as done:
        print("STAGED_PHASE_COMPLETE", options.mode, options.round, done, flush=True)
    else:
        if options.mode != "train" or options.round != max(plan["recorded_rounds"]):
            raise RuntimeError("Stage ended without reaching its explicit boundary")
        print("STAGED_FINAL_ROUND_COMPLETE", options.round, flush=True)


if __name__ == "__main__":
    main()
