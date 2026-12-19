"""Prepare three reviewed human-only ISOAL jobs; never submit automatically."""
import argparse
import copy
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]
sys.path.insert(0, str(HERE))
import isoal_protocol as iso
from prepare_aircraft_fraction import atomic_json, immutable_write
from ours_no_t_matched import command_for

BASE = Path("result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr")
ICIP = Path("result/B_100/control/validation_5pct_seed42/icip_aircraft_10pct_seed012_48h")


def backend_two_gpu(name, data):
    """Only adapt resource checks, CPU allocation and backend provenance."""
    replacements = {
        "experiments/parallel_vcr/train_parallel_fraction.py": (
            ("len(allocated) // 4", "len(allocated) // 2"),
            ("parallel_vcr_4gpu_v1", "parallel_vcr_2gpu_v1"),
            ('"0,1,2,3"', '"0,1"'), ("len(selectors) != 4", "len(selectors) != 2"),
            ("len(set(selectors)) != 4", "len(set(selectors)) != 2"),
            ("torch.cuda.device_count() != 4", "torch.cuda.device_count() != 2"),
            ("exactly four allocated GPUs", "exactly two allocated GPUs"),
            ('"gpus": 4', '"gpus": 2')),
        "experiments/parallel_vcr/gpu_validation.py": (
            ("len(cpus) // 4", "len(cpus) // 2"), ('"0,1,2,3"', '"0,1"'),
            ("torch.cuda.device_count() != 4", "torch.cuda.device_count() != 2"),
            ("len(selectors) != 4", "len(selectors) != 2"),
            ("needs four allocated GPUs", "needs two allocated GPUs"), ("range(4)", "range(2)")),
        "experiments/validation_5pct/resume_support.py": (
            ("parallel_vcr_4gpu_v1", "parallel_vcr_2gpu_v1"),),
    }
    if name not in replacements:
        return data
    text = data.decode()
    for old, new in replacements[name]:
        if old not in text:
            raise ValueError("Original backend changed; review transformation: " + old)
        text = text.replace(old, new)
    compile(text, name, "exec")
    return text.encode()


def prepare(project, control):
    if (control / "submission_receipt.json").exists():
        raise ValueError("Existing prepared receipt; use --verify")
    receipt = json.loads((project / BASE / "submission_receipt.json").read_text())
    refs = {}
    for seed in iso.SEEDS:
        job = next(j for j in receipt["jobs"] if
            (j["dataset"], j["percent"], j["training_seed"], j["variant"]) == ("aircraft", 10, seed, "w_o_T"))
        reference = json.loads(Path(job["plan_path"]).read_text())
        iso.validation.verify_plan(reference)
        refs[seed] = (job["plan_path"], reference)
    first = refs[0][1]
    base_source = Path(first["snapshot_root"])
    contents = {}
    for name, expected in first["snapshot_sha256"].items():
        data = (base_source / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Original Ours source changed: " + name)
        contents[name] = backend_two_gpu(name, data)
    icip = json.loads((project / ICIP / "submission_receipt.json").read_text())
    for name in ("icip_protocol.py", "test_two_source_vcr.py"):
        relative = "experiments/icip_aircraft_10pct/" + name
        source = Path(icip["source_snapshot"]) / relative
        if iso.sha(source) != json.loads(Path(icip["jobs"][0]["plan_path"]).read_text())["snapshot_sha256"][relative]:
            raise ValueError("Reviewed common helper changed")
        contents[relative] = source.read_bytes()
    for path in HERE.glob("*.py"):
        contents[str(path.relative_to(SOURCE))] = path.read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    release_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    release = control / "code" / release_id / "src"
    for name, data in contents.items():
        immutable_write(release / name, data)
    jobs = []
    for seed, (reference_path, reference) in refs.items():
        if (reference["initial_sha256"], reference["split_plan_path"]) != (first["initial_sha256"], first["split_plan_path"]):
            raise ValueError("Training seeds use different splits or R0 indices")
        plan = copy.deepcopy(reference)
        plan_path = control / "plans" / ("seed%d" % seed) / "plan.json"
        plan.update(method="ISOAL (Human-Full + Human-Weak)",
            enabled_annotation_sources=["human_weak", "human_full"], transition_matrices=[], matrices={},
            variants=iso.matched_pair(reference, project), snapshot_root=str(release), snapshot_sha256=hashes,
            source_reference_plan=str(reference_path), source_reference_sha256=iso.sha(reference_path),
            protocol_name="ISOAL_aircraft_10pct_validation5pct_seed17_2gpu", plan_path=str(plan_path),
            queue="c-batch", node=None, gpus=2, main_training_gpus=1, elapse=iso.ELAPSE)
        output = Path(plan["variants"]["w_o_T"]["output_dir"])
        if output.exists() and any(output.iterdir()):
            raise ValueError("Refusing to overwrite ISOAL output: " + str(output))
        immutable_write(plan_path, (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode())
        iso.verify_plan(plan)
        name = "iso10a%d_2g" % seed
        folder = control / "jobs" / release_id / name
        checks = dict(reference["input_sha256"])
        checks.update({str(release / key): value for key, value in hashes.items()})
        checks[str(plan_path)] = iso.sha(plan_path)
        checks[str(reference_path)] = iso.sha(reference_path)
        checksum = folder / "inputs.sha256"
        immutable_write(checksum, "".join("%s  %s\n" % (value, key) for key, value in sorted(checks.items())).encode())
        path, log = folder / "job.sh", folder / "job.out"
        args = plan["variants"]["w_o_T"]["args"]
        command = command_for(args)
        command[1] = str(release / "experiments/isoal_aircraft_10pct/train.py")
        script = ("#!/bin/bash\n#PJM -N %s\n#PJM -L rscgrp=c-batch\n#PJM -L gpu=2\n"
                  "#PJM -L elapse=24:00:00\n#PJM -j\n#PJM -o %s\n\nset -eo pipefail\n" % (name, log)
            + "cd %s\n" % shlex.quote(str(project))
            + 'export BASHRCSOURCED="${BASHRCSOURCED:-0}"\nsource "$HOME/miniconda3/etc/profile.d/conda.sh"\n'
            + 'conda activate genkai\nunset PYTHONNOUSERSITE\n'
            + 'if type module >/dev/null 2>&1; then module load cuda; fi\n'
            + 'export HF_HUB_OFFLINE=1\nexport PYTHONUNBUFFERED=1\n'
            + "export ICIP4_PROJECT_ROOT=%s\n" % shlex.quote(str(project))
            + "export ROUND0_FRACTION_PLAN=%s\n" % shlex.quote(str(plan_path))
            + "export ROUND0_FRACTION_VARIANT=w_o_T\nexport ICIP4_VCR_CONTROL=%s\n" % shlex.quote(str(folder))
            + "sha256sum --check --quiet %s\n" % shlex.quote(str(checksum))
            + "python -u %s --output %s\n" % (shlex.quote(str(release / "experiments/parallel_vcr/gpu_validation.py")), shlex.quote(str(folder / "gpu_validation.json")))
            + "exec %s\n" % shlex.join(command))
        immutable_write(path, script.encode()); path.chmod(0o755)
        jobs.append(dict(key="aircraft/ISOAL/10/seed%d" % seed, dataset="aircraft", percent=10,
            training_seed=seed, variant="w_o_T", args=args, output_dir=str(output),
            job_name=name, job_path=str(path), job_sha256=iso.sha(path), log_path=str(log), control=str(folder),
            plan_path=str(plan_path), plan_sha256=iso.sha(plan_path), checksums=str(checksum),
            queue="c-batch", gpus=2, main_training_gpus=1, elapse=iso.ELAPSE))
    atomic_json(control / "submission_receipt.json", dict(status="prepared_not_submitted", jobs=jobs,
        submitted_jobs={}, source_snapshot=str(release), prepared_at=datetime.datetime.now().astimezone().isoformat()))
    verify(control)
    print("PREPARED_3_ISOAL_2GPU_JOBS_NO_SUBMISSION", control, flush=True)


def verify(control):
    receipt = json.loads((control / "submission_receipt.json").read_text())
    if len(receipt["jobs"]) != 3 or {j["training_seed"] for j in receipt["jobs"]} != {0, 1, 2}:
        raise ValueError("Expected exactly three ISOAL seeds")
    for j in receipt["jobs"]:
        if iso.sha(j["job_path"]) != j["job_sha256"] or iso.sha(j["plan_path"]) != j["plan_sha256"]:
            raise ValueError("Reviewed ISOAL job/plan changed")
        p = json.loads(Path(j["plan_path"]).read_text()); iso.verify_plan(p)
        if j["args"] != p["variants"]["w_o_T"]["args"] or (j["queue"], j["gpus"], j["elapse"]) != ("c-batch", 2, "24:00:00"):
            raise ValueError("Resource/argument mismatch")
        subprocess.run(["bash", "-n", j["job_path"]], check=True)
        subprocess.run(["sha256sum", "--check", "--quiet", j["checksums"]], check=True)
    print("ALL_3_ISOAL_JOBS_VERIFIED", flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    control = SOURCE / iso.CONTROL_REL
    verify(control) if args.verify else prepare(SOURCE, control)
