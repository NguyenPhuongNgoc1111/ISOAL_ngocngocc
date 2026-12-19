"""Human-only ISOAL matched to Aircraft Ours 10%, using two c-batch GPUs."""
import copy
import csv
import json
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE / "experiments/icip_aircraft_10pct"),
               str(SOURCE / "experiments/validation_5pct"),
               str(SOURCE / "experiments/parallel_vcr"),
               str(SOURCE / "experiments/transition_diagnostics")]
import icip_protocol as common
import protocol as validation
from prepare_aircraft_fraction import sha256 as sha

CONTROL_REL = Path("result/B_100/control/validation_5pct_seed42/isoal_aircraft_10pct_seed012_2gpu_cbatch")
SEEDS, VARIANTS, ELAPSE = (0, 1, 2), ("w_o_T",), "24:00:00"
BACKEND = "parallel_vcr_2gpu_v1"


def output_path(project, seed):
    return (Path(project) / "result/B_100/aircraft/ISOAL/diagnostics/validation_5pct_seed42"
            / "round0_fraction_0p10_seed17/cost_human_weak_1_10" / ("seed%d" % seed))


def matched_pair(reference, project):
    args = copy.deepcopy(reference["variants"]["w_o_T"]["args"])
    args.update(no_ai_full=True, no_vlm_labels=True,
                output_dir=str(output_path(project, reference["training_seed"])))
    return {"w_o_T": dict(args=args, output_dir=args["output_dir"])}


def verify_plan(plan):
    reference = json.loads(Path(plan["source_reference_plan"]).read_text())
    validation.verify_plan(reference)
    required = dict(dataset="aircraft", percent=10, fraction=.1, selection_seed=17,
        validation_seed=42, validation_percent=5, initial_count=700, pool_count=6267,
        validation_count=400, queue="c-batch", gpus=2, main_training_gpus=1,
        elapse=ELAPSE, method="ISOAL (Human-Full + Human-Weak)",
        enabled_annotation_sources=["human_weak", "human_full"], transition_matrices=[],
        recorded_rounds=list(range(6)))
    if any(plan.get(k) != v for k, v in required.items()) or plan["training_seed"] not in SEEDS:
        raise ValueError("ISOAL scientific scope or resource settings changed")
    for key in ("dataset", "percent", "training_seed", "validation_protocol", "split_plan_path",
                "source_labels", "initial_path", "initial_sha256", "per_class_counts", "core_code_sha256"):
        if plan[key] != reference[key]:
            raise ValueError("ISOAL differs from Ours in shared data/core: " + key)
    if plan["variants"] != matched_pair(reference, plan["project_root"]) or plan["matrices"]:
        raise ValueError("Only Human-Full/Human-Weak with no noise matrices is allowed")
    if sha(plan["source_reference_plan"]) != plan["source_reference_sha256"]:
        raise ValueError("Reviewed Ours reference changed")
    for name, expected in plan["snapshot_sha256"].items():
        if sha(Path(plan["snapshot_root"]) / name) != expected:
            raise ValueError("Frozen ISOAL source changed: " + name)


def install_initialization(engine, plan, variant):
    original_loader = engine.download_dataset

    def human_loader(*args, **kwargs):
        if kwargs.get("use_vlm_labels") is not False:
            raise ValueError("ISOAL must disable VLM labels")
        values = original_loader(*args, **kwargs)
        for labels in (values[1], values[3]):
            np.testing.assert_array_equal(labels["weak_pred"], labels["weak_gt"])
            if np.any(labels["full_pred"] != -1):
                raise ValueError("ISOAL unexpectedly loaded VLM-Full labels")
        return values

    engine.download_dataset = human_loader
    # Reuse the reviewed 700-image initialization and no-T allocation guards.
    common.install_initialization(engine, plan, variant)


checkpoint_row = common.checkpoint_row


def completion_audit(plan, variant):
    import torch
    from resume_support import normalized
    output = Path(plan["variants"][variant]["output_dir"])
    manifest = json.loads((output / "run_manifest.json").read_text())
    if normalized(manifest["args"]) != normalized(plan["variants"][variant]["args"]):
        raise ValueError("Actual ISOAL arguments differ from plan")
    costs = manifest["annotation_costs"]
    if (costs["effective_weak_source"], costs["effective_weak_cost"], costs["vlm_weak"], costs["vlm_full"]) != ("Human-Weak", .1, None, None):
        raise ValueError("Actual ISOAL annotation source or cost changed")
    if manifest["validation_split"]["protocol"] != plan["validation_protocol"]:
        raise ValueError("ISOAL validation protocol changed")
    with (output / "round_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["round"]) for r in rows] != list(range(6)) or any(int(r["vlm_full_count"]) for r in rows):
        raise ValueError("Expected R0-R5 with zero VLM-Full acquisition")
    for boundary in range(1, 7):
        checkpoint = torch.load(output / "checkpoints" / ("round_%d_best.pt" % boundary),
                                map_location="cpu", weights_only=False, mmap=True)
        checkpoint_row(checkpoint, plan, variant, boundary)
        del checkpoint
    report = dict(R0_R5_complete=True, original_scientific_arguments_match=True,
        initial_labels_and_T_verified=True, validation_5pct_verified=True,
        validation_excluded_from_R0_and_T=True, annotation_sources=["human_weak", "human_full"],
        enabled_transition_matrices=[], gpus=2, main_training_gpus=1,
        partial_VCR_scores_cached=True, checkpoint_RNG_saved=True)
    for name in ("parallel_completion_audit.json", "validation_completion_audit.json", "isoal_completion_audit.json"):
        (output / name).write_text(json.dumps(report, indent=2) + "\n")
    print("ISOAL_2GPU_COMPLETION_AUDIT_PASS", json.dumps(report), flush=True)
