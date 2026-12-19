"""Prepare three B=1000 VF+VW retries; submit only with explicit --submit.

Run with the genkai conda environment active. Original job scripts and logs are
retained. Retry training uses the verified existing seed-17 Round-0 indices.
"""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

SRC = Path(__file__).resolve().parents[2]
CONTROL = SRC / "result/B_1000/control/mammal"
RETRY = CONTROL / "retry_budget_fix"
CONFIGS = (("vfw_no_t", "no_t", "r10_vfnt"),
           ("vfw_alpha0p0", "alpha0p0", "r10_vfa0"),
           ("vfw_alpha0p1", "alpha0p1", "r10_vfa1"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    record = RETRY / "submitted_jobs.txt"
    if record.exists():
        raise RuntimeError(f"A submission record already exists; check it before retrying: {record}")

    subprocess.run([sys.executable, str(SRC / "experiments/mammal/test_vfvw_budget.py")], check=True)
    jobs = []
    for config, variant, job_name in CONFIGS:
        original = CONTROL / f"{config}_seed0.sh"
        old_log = CONTROL / f"{config}_seed0.out"
        text = original.read_text()
        if "this protocol supports --budget 100 or 500" not in old_log.read_text(errors="replace"):
            raise RuntimeError(f"Expected original budget-rejection evidence missing: {old_log}")
        exports = {}
        for line in text.splitlines():
            if line.startswith("export "):
                items = shlex.split(line)
                if len(items) != 2 or "=" not in items[1]:
                    raise ValueError(f"Unexpected export in {original}: {line}")
                key, value = items[1].split("=", 1)
                exports[key] = value
        expected = {"BUDGET": "1000", "COST_VLM": "0.02", "NUM_ROUNDS": "6",
                    "NUM_EPOCHS": "50", "RESUME": "0", "PREFLIGHT_ONLY": "0"}
        if any(exports.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Original job has unexpected protocol values: {original}")
        variant_path = {"no_t": "w_o_T", "alpha0p0": "w_T/alpha_0_0",
                        "alpha0p1": "w_T/alpha_0_1"}[variant]
        expected_root = SRC / "result/B_1000/VLM_full_VLM_weak" / variant_path
        if Path(exports["RESULT_ROOT"]) != expected_root:
            raise ValueError(f"Unexpected result destination: {exports['RESULT_ROOT']}")
        if variant != "no_t" and exports.get("TRANSITION_ALPHA") != {"alpha0p0": "0.0", "alpha0p1": "0.1"}[variant]:
            raise ValueError(f"Unexpected transition alpha: {original}")
        if "#PJM -L rscgrp=b-batch" not in text or "#PJM -L elapse=120:00:00" not in text:
            raise ValueError(f"Unexpected queue or time limit: {original}")
        expected_command = f'bash "experiments/mammal/vlm_full_weak_run_one.sh" {variant} 0'
        if expected_command not in text.splitlines():
            raise ValueError(f"Unexpected runner or seed: {original}")
        job = RETRY / f"{config}_retry_seed0.sh"
        log = RETRY / f"{config}_retry_seed0.out"
        if log.exists():
            raise RuntimeError(f"Retry log already exists; refusing to overwrite it: {log}")
        env = dict(os.environ, **exports)
        env.update(REUSE_ROUND0_ONLY="1", PREFLIGHT_ONLY="1")
        subprocess.run(["bash", str(SRC / "experiments/mammal/vlm_full_weak_run_one.sh"), variant, "0"],
                       cwd=SRC, env=env, check=True)
        lines = []
        for line in text.splitlines():
            if line.startswith("#PJM -N "):
                line = f"#PJM -N {job_name}"
            elif line.startswith("#PJM -o "):
                line = f"#PJM -o {log}"
            lines.append(line)
            if line == "export PREFLIGHT_ONLY=0":
                lines.append("export REUSE_ROUND0_ONLY=1")
        generated = "\n".join(lines) + "\n"
        if generated.count("export REUSE_ROUND0_ONLY=1") != 1:
            raise ValueError(f"Failed to enable Round-0 retry: {original}")
        subprocess.run(["bash", "-n"], input=generated, text=True, check=True)
        if job.exists() and job.read_text() != generated:
            raise RuntimeError(f"Refusing to replace changed job: {job}")
        jobs.append((job, generated))

    RETRY.mkdir(parents=True, exist_ok=True)
    for job, generated in jobs:
        if not job.exists():
            with job.open("x") as f:
                f.write(generated)
            job.chmod(0o755)
        print(f"Prepared: {job}")
    print("VF+VW retry plan: 3 independent jobs; seed 0; B=1000; cost=1/50; b-batch; 120 hours.")
    print("Variants: w/o T, T alpha=0.0, T alpha=0.1. Restart at Round 0 using existing verified indices.")
    if not args.submit:
        print("DRY RUN PASS. No job was submitted. Review these three job scripts before using --submit.")
        return
    with record.open("x") as f:
        for job, _ in jobs:
            result = subprocess.run(["pjsub", str(job)], capture_output=True, text=True)
            f.write(f"{job}\nexit={result.returncode}\n{result.stdout}{result.stderr}\n")
            f.flush()
            print(result.stdout, end="")
            print(result.stderr, end="", file=sys.stderr)
            result.check_returncode()


if __name__ == "__main__":
    main()
