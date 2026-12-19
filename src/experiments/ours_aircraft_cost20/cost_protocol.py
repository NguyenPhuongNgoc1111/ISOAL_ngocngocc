"""Only cost and output differ from the completed Aircraft cost-1/50 reference."""
import copy
import hashlib
import json
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE / "experiments/validation_5pct"),
               str(SOURCE / "experiments/parallel_vcr"),
               str(SOURCE / "experiments/transition_diagnostics"), str(SOURCE)]
import protocol as validation

VERIFY_REFERENCE = validation.verify_plan
CONTROL_REL = Path("result/B_100/control/validation_5pct_seed42/ours_aircraft_10pct_cost_1_20_seed012_60h")
REFERENCE_CONTROL = Path("result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr")
OWN_FILES = ("cost_protocol.py", "train.py", "prepare_jobs.py", "audit_prepared.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def output_path(project, seed):
    return (Path(project) / "result/B_100/aircraft/Ours/diagnostics/validation_5pct_seed42"
            / "round0_fraction_0p10_seed17/w_T/alpha_0_0/cost_1_20" / ("seed%d" % seed))


def reference_path(project, seed):
    return Path(project) / REFERENCE_CONTROL / ("plans/aircraft/r10/seed%d/paired_plan.json" % seed)


def build_plan(reference, project, snapshot, hashes):
    seed = reference["training_seed"]
    control = Path(project) / CONTROL_REL
    plan = copy.deepcopy(reference)
    args = copy.deepcopy(reference["variants"]["w_T"]["args"])
    args.update(cost_weak=0.05, output_dir=str(output_path(project, seed)))
    ref = reference_path(project, seed)
    plan.update(variants={"w_T": dict(args=args, output_dir=args["output_dir"])},
        source_reference_plan=str(ref), source_reference_sha256=sha(ref),
        snapshot_root=str(snapshot), snapshot_sha256=hashes,
        plan_path=str(control / "plans" / ("seed%d" % seed) / "plan.json"),
        protocol_name="ours_aircraft_validation5pct_R0_10pct_alpha0_cost1over20_seed17",
        method="Ours + T", cost_VLM_weak=0.05, cost_VLM_full=0.05,
        enabled_annotation_sources=["vlm_weak", "vlm_full", "human_full"],
        enabled_transition_matrices=["weak", "full"],
        changed_scientific_arguments=["cost_weak", "output_dir"])
    plan["input_sha256"][str(ref)] = sha(ref)
    return plan


def verify_plan(plan):
    project = Path(plan["project_root"])
    seed = plan["training_seed"]
    if seed not in (0, 1, 2) or plan["source_reference_plan"] != str(reference_path(project, seed)):
        raise ValueError("Only the three Aircraft training seeds are authorized")
    reference = json.loads(Path(plan["source_reference_plan"]).read_text())
    expected = build_plan(reference, project, Path(plan["snapshot_root"]), plan["snapshot_sha256"])
    if plan != expected:
        raise ValueError("Only the annotation cost and output may differ from the reference")
    original = reference["variants"]["w_T"]["args"]
    if (reference["dataset"], reference["percent"], original["cost_weak"], reference["elapse"]) != ("aircraft", 10, 0.02, "60:00:00"):
        raise ValueError("The completed cost-1/50 reference changed")
    changed = {k for k in original if original[k] != plan["variants"]["w_T"]["args"][k]}
    if changed != {"cost_weak", "output_dir"}:
        raise ValueError("Unexpected change to training arguments")
    hashes = plan["snapshot_sha256"]
    additions = {"experiments/ours_aircraft_cost20/" + n for n in OWN_FILES}
    if set(hashes) != set(reference["snapshot_sha256"]) | additions:
        raise ValueError("Unexpected files in the frozen source snapshot")
    for name, digest in reference["snapshot_sha256"].items():
        if hashes[name] != digest:
            raise ValueError("The validated training or query implementation changed: " + name)
    identifier = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    snapshot = project / CONTROL_REL / "code" / identifier / "src"
    if str(snapshot) != plan["snapshot_root"]:
        raise ValueError("Unexpected frozen source location")
    for name, digest in hashes.items():
        if sha(snapshot / name) != digest:
            raise ValueError("Frozen source changed: " + name)
    VERIFY_REFERENCE(reference)
    return reference
