"""Prepare six reviewable ICIP jobs; preparation never submits a job."""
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
import icip_protocol as ic
from prepare_aircraft_fraction import atomic_json, immutable_write
from ours_no_t_matched import command_for

BASE_CONTROL = Path("result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr")


def prepare(project, control):
    if (control / "submission_receipt.json").exists():
        raise ValueError("Prepared receipt already exists; use --verify to review it")
    source_receipt = json.loads((project / BASE_CONTROL / "submission_receipt.json").read_text())
    references = {}
    for seed in ic.SEEDS:
        job = next(j for j in source_receipt["jobs"] if
            (j["dataset"], j["percent"], j["training_seed"], j["variant"]) == ("aircraft", 10, seed, "w_T"))
        plan = json.loads(Path(job["plan_path"]).read_text())
        ic.validation.verify_plan(plan)
        references[seed] = (job["plan_path"], plan)
    first = references[0][1]
    base_source = Path(first["snapshot_root"])
    contents = {name: (base_source / name).read_bytes() for name in first["snapshot_sha256"]}
    for name, data in contents.items():
        if hashlib.sha256(data).hexdigest() != first["snapshot_sha256"][name]:
            raise ValueError("Original frozen source differs: " + name)
    for path in sorted(HERE.glob("*.py")):
        contents[str(path.relative_to(SOURCE))] = path.read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    release_id = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    release = control / "code" / release_id / "src"
    for name, data in contents.items():
        immutable_write(release / name, data)
    jobs = []
    for seed in ic.SEEDS:
        reference_path, reference = references[seed]
        if (reference["initial_sha256"], reference["split_plan_path"]) != (first["initial_sha256"], first["split_plan_path"]):
            raise ValueError("Seeds do not share the exact same R0 and validation split")
        plan = copy.deepcopy(reference)
        plan_path = control / "plans" / ("seed%d" % seed) / "paired_plan.json"
        plan.update(method="Human-Full + VLM-Weak (original ICIP)",
            enabled_annotation_sources=["vlm_weak", "human_full"], transition_matrices=["weak"],
            variants=ic.matched_pair(reference, project), matrices={"weak": reference["matrices"]["weak"]},
            snapshot_root=str(release), snapshot_sha256=hashes, elapse=ic.ELAPSE,
            source_reference_plan=str(reference_path), source_reference_sha256=ic.sha(reference_path),
            protocol_name="original_icip_aircraft_R0_10pct_validation_5pct_seed17",
            plan_path=str(plan_path))
        for variant in ic.VARIANTS:
            output = Path(plan["variants"][variant]["output_dir"])
            if output.exists() and any(output.iterdir()):
                raise ValueError("Refusing to overwrite results: " + str(output))
        immutable_write(plan_path, (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode())
        ic.verify_plan(plan)
        for variant in ic.VARIANTS:
            identifier = "ic10a%d%s_4g" % (seed, "t" if variant == "w_T" else "n")
            folder = control / "jobs" / release_id / identifier
            path, log = folder / "job.sh", folder / "job.out"
            checks = {str(release / name): value for name, value in hashes.items()}
            checks.update(reference["input_sha256"])
            checks.update({str(plan_path): ic.sha(plan_path), str(reference_path): ic.sha(reference_path)})
            checksum = folder / "inputs.sha256"
            immutable_write(checksum, "".join("%s  %s\n" % (value, name) for name, value in sorted(checks.items())).encode())
            command = command_for(plan["variants"][variant]["args"])
            command[1] = str(release / "experiments/icip_aircraft_10pct/train.py")
            script = (
                "#!/bin/bash\n#PJM -N %s\n#PJM -L rscgrp=b-batch\n#PJM -L node=1\n"
                "#PJM -L elapse=48:00:00\n#PJM -j\n#PJM -o %s\n\nset -eo pipefail\n" % (identifier, log)
                + "cd %s\n" % shlex.quote(str(project))
                + 'export BASHRCSOURCED="${BASHRCSOURCED:-0}"\nsource "$HOME/miniconda3/etc/profile.d/conda.sh"\n'
                + 'conda activate genkai\nunset PYTHONNOUSERSITE\n'
                + 'if type module >/dev/null 2>&1; then module load cuda; fi\n'
                + 'export HF_HUB_OFFLINE=1\nexport PYTHONUNBUFFERED=1\n'
                + "export ICIP4_PROJECT_ROOT=%s\n" % shlex.quote(str(project))
                + "export ROUND0_FRACTION_PLAN=%s\n" % shlex.quote(str(plan_path))
                + "export ROUND0_FRACTION_VARIANT=%s\n" % variant
                + "export ICIP4_VCR_CONTROL=%s\n" % shlex.quote(str(folder))
                + "sha256sum --check --quiet %s\n" % shlex.quote(str(checksum))
                + "python -u %s --output %s\n" % (
                    shlex.quote(str(release / "experiments/parallel_vcr/gpu_validation.py")),
                    shlex.quote(str(folder / "gpu_validation.json")))
                + "exec %s\n" % shlex.join(command))
            immutable_write(path, script.encode())
            path.chmod(0o755)
            subprocess.run(["bash", "-n", str(path)], check=True)
            jobs.append(dict(key="aircraft/10/seed%d/%s" % (seed, variant), dataset="aircraft",
                percent=10, training_seed=seed, selection_seed=17, variant=variant,
                validation_percent=5, validation_seed=42, validation_count=400, initial_count=700,
                args=plan["variants"][variant]["args"], output_dir=plan["variants"][variant]["output_dir"],
                job_name=identifier, job_path=str(path), job_sha256=ic.sha(path), control=str(folder),
                log_path=str(log), plan_path=str(plan_path), plan_sha256=ic.sha(plan_path),
                checksums=str(checksum), queue="b-batch", node=1, gpus=4,
                main_training_gpus=1, elapse=ic.ELAPSE, resume_policy=plan["resume_policy"]))
    atomic_json(control / "submission_receipt.json", dict(status="prepared_not_submitted",
        prepared_at=datetime.datetime.now().astimezone().isoformat(), jobs=jobs, submitted_jobs={},
        source_snapshot=str(release), source_reference_control=str(project / BASE_CONTROL)))
    verify(control)
    print("PREPARED_6_ICIP_JOBS_NO_SUBMISSION", control, flush=True)


def verify(control):
    receipt = json.loads((control / "submission_receipt.json").read_text())
    expected = {(s, v) for s in ic.SEEDS for v in ic.VARIANTS}
    if len(receipt["jobs"]) != 6 or {(j["training_seed"], j["variant"]) for j in receipt["jobs"]} != expected:
        raise ValueError("Expected exactly six distinct ICIP jobs")
    if len({j["output_dir"] for j in receipt["jobs"]}) != 6:
        raise ValueError("Duplicate output directory")
    for job in receipt["jobs"]:
        if ic.sha(job["job_path"]) != job["job_sha256"] or ic.sha(job["plan_path"]) != job["plan_sha256"]:
            raise ValueError("A reviewed job or plan changed")
        plan = json.loads(Path(job["plan_path"]).read_text())
        ic.verify_plan(plan)
        if job["args"] != plan["variants"][job["variant"]]["args"] or job["elapse"] != ic.ELAPSE:
            raise ValueError("Receipt differs from actual plan")
        subprocess.run(["bash", "-n", job["job_path"]], check=True)
        subprocess.run(["sha256sum", "--check", "--quiet", job["checksums"]], check=True)
    print("ALL_6_ICIP_JOBS_VERIFIED", flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=SOURCE)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    project = args.project_root.resolve()
    control = project / ic.CONTROL_REL
    if args.verify:
        verify(control)
    else:
        prepare(project, control)


if __name__ == "__main__":
    main()
