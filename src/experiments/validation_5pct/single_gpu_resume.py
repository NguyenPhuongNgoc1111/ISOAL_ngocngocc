"""Resume a frozen four-worker run with one VCR worker, without editing its source.

Only allocation checks, CPU affinity and execution metadata are adapted. The
legacy backend identifier is retained for checkpoint compatibility; actual GPU
count and the topology override are recorded separately. This tool never submits
or cancels a scheduler job.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
import types


PINNED = {
    "experiments/parallel_vcr/train_parallel_fraction.py": "75fce47768c3e180ecfb7843c51c265bc78b5f12e370c564a40db3bab62be942",
    "experiments/parallel_vcr/gpu_validation.py": "1de27d4d2316553f4ad3252eb6fac5dd1f980f3f6ec73dd3f9f72cb38aa78ea9",
    "experiments/parallel_vcr/parallel_vcr.py": "651cccf8aa31b5e2965b300e66000c9de0a95399cd7bc6262fea296332b830ee",
    "experiments/validation_5pct/train_validation.py": "30d4c8c20c0b6cb14ec6470601cc54c3ec93aa5bd9e582fd99d3f14bc3e1fe37",
}
TOPOLOGY = "single_gpu_serial_cached_vcr_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("Frozen allocation adapter no longer matches source: " + before)
    return text.replace(before, after, 1)


def transformed_source(source, gpu_validation=False):
    """Strict, reviewable replacements; no training or acquisition code changes."""
    affinity = "cpus" if gpu_validation else "allocated"
    replacements = [
        (f"set({affinity}[:max(1, len({affinity}) // 4)])", f"set({affinity})"),
        ('os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3")', 'os.environ.get("CUDA_VISIBLE_DEVICES", "0")'),
    ]
    if gpu_validation:
        replacements.extend([
            ('torch.cuda.device_count() != 4 or len(selectors) != 4',
             'torch.cuda.device_count() != 1 or len(selectors) != 1'),
            ('GPU validation needs four allocated GPUs', 'GPU validation needs exactly one allocated GPU'),
            ('range(4)', 'range(1)'),
            ('FOUR_GPU_VALIDATION_PASS', 'SINGLE_GPU_VALIDATION_PASS'),
        ])
    else:
        replacements.extend([
            ('len(selectors) != 4 or len(set(selectors)) != 4 or torch.cuda.device_count() != 4',
             'len(selectors) != 1 or len(set(selectors)) != 1 or torch.cuda.device_count() != 1'),
            ('This job requires exactly four allocated GPUs for one configuration',
             'This resume requires exactly one allocated GPU for one configuration'),
            ('"name": "parallel_vcr_4gpu_v1", "gpus": 4,',
             '"name": "parallel_vcr_4gpu_v1", "gpus": 1, "topology_override": "' + TOPOLOGY + '",'),
            ('"initial_labels_and_T_verified": True, "gpus": 4,',
             '"initial_labels_and_T_verified": True, "gpus": 1, "topology_override": "' + TOPOLOGY + '",'),
        ])
    for before, after in replacements:
        source = replace_once(source, before, after)
    return source, replacements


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


def validate_profile(path):
    profile = json.loads(Path(path).read_text())
    if profile["resources"] != {"queue": "c-batch", "gpus": 1, "elapse": "24:00:00"}:
        raise ValueError("This adapter only supports the reviewed single-GPU c-batch allocation")
    snapshot = Path(profile["snapshot"])
    for relative, expected in PINNED.items():
        if sha(snapshot / relative) != expected:
            raise ValueError("Frozen source changed: " + relative)
    guard = load_module("reviewed_original_resume_guard", Path(profile["original_guard"]))
    original = guard.check(profile["seed"])
    if original["original"]["control"] != profile["cache_control"]:
        raise ValueError("Original VCR cache must be retained")
    expected_env = {
        "ICIP4_PROJECT_ROOT": profile["project_root"],
        "ROUND0_FRACTION_PLAN": profile["plan_path"],
        "ROUND0_FRACTION_VARIANT": "w_T",
        "ICIP4_VCR_CONTROL": profile["cache_control"],
    }
    for key, value in expected_env.items():
        if os.environ.get(key) != value:
            raise ValueError("Resume environment differs from the reviewed plan: " + key)
    clean_env = {k: v for k, v in os.environ.items()
                 if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PYTHONNOUSERSITE")}
    listing = subprocess.run(["pjstat"], env=clean_env, capture_output=True,
                             text=True, check=True, timeout=30).stdout
    active = {words[0] for line in listing.splitlines()
              if (words := line.split()) and words[0].isdigit()}
    if active.intersection(profile["inactive_previous_job_ids"]):
        raise ValueError("A previous allocation for this same output is still active")
    sys.path[:0] = [str(snapshot / "experiments/validation_5pct"),
                   str(snapshot / "experiments/parallel_vcr"),
                   str(snapshot / "experiments/transition_diagnostics"), str(snapshot)]
    return profile, snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "gpu-check", "train"))
    parser.add_argument("--profile", type=Path, required=True)
    args, training_args = parser.parse_known_args()
    profile, snapshot = validate_profile(args.profile)
    entry = snapshot / "experiments/validation_5pct/train_validation.py"
    if args.phase == "preflight":
        if training_args:
            parser.error("preflight accepts no scientific CLI overrides")
        sys.argv = [str(entry), "--preflight"]
        load_module("frozen_validation_entry", entry).main()
        for relative, gpu in (("experiments/parallel_vcr/train_parallel_fraction.py", False),
                              ("experiments/parallel_vcr/gpu_validation.py", True)):
            modified, changes = transformed_source((snapshot / relative).read_text(), gpu)
            compile(modified, str(snapshot / relative), "exec")
            print("ALLOCATION_ADAPTER_VERIFIED", relative, len(changes), flush=True)
        print("SINGLE_GPU_RESUME_PREFLIGHT_PASS", profile["seed"], flush=True)
        return
    if args.phase == "gpu-check":
        if training_args:
            parser.error("gpu-check accepts no scientific CLI overrides")
        path = snapshot / "experiments/parallel_vcr/gpu_validation.py"
        modified, _ = transformed_source(path.read_text(), gpu_validation=True)
        sys.argv = [str(path), "--output", profile["gpu_check_path"]]
        load_module("single_gpu_validation", path, modified).main()
        return
    if training_args != profile["training_argv"]:
        raise ValueError("Training CLI must exactly match the original command plus --resume")
    report = json.loads(Path(profile["gpu_check_path"]).read_text())
    if report.get("status") != "PASS" or len(report.get("gpus", [])) != 1:
        raise ValueError("Serial/single-worker GPU validation must pass before resuming")
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError("Exactly one GPU must be visible")
    path = snapshot / "experiments/parallel_vcr/train_parallel_fraction.py"
    modified, changes = transformed_source(path.read_text())
    load_module("train_parallel_fraction", path, modified)
    metadata = {
        "topology_override": TOPOLOGY, "actual_gpus": 1,
        "legacy_backend_identifier": "parallel_vcr_4gpu_v1",
        "legacy_identifier_reason": "Checkpoint-format compatibility; not the allocation size",
        "snapshot": str(snapshot), "source_sha256": PINNED,
        "execution_only_replacements": changes,
        "training_args": training_args, "cache_control": profile["cache_control"],
        "gpu_validation": report,
    }
    Path(profile["execution_audit_path"]).write_text(json.dumps(metadata, indent=2) + "\n")
    sys.argv = [str(entry)] + training_args
    load_module("frozen_validation_entry", entry).main()


if __name__ == "__main__":
    main()
