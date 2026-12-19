"""Matched original ICIP: Human-Full + VLM-Weak, with/without weak correction."""

import copy
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE / "experiments/validation_5pct"),
               str(SOURCE / "experiments/parallel_vcr"),
               str(SOURCE / "experiments/transition_diagnostics")]
import protocol as validation
from round0_fraction_sweep_protocol import select_percent, validate_percent

CONTROL_REL = Path("result/B_100/control/validation_5pct_seed42/icip_aircraft_10pct_seed012_48h")
VARIANTS = ("w_T", "w_o_T")
SEEDS = (0, 1, 2)
ELAPSE = "48:00:00"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def output_path(project, seed, variant):
    root = (Path(project) / "result/B_100/aircraft/Human_full_VLM_weak/diagnostics"
            / "validation_5pct_seed42/round0_fraction_0p10_seed17" / variant)
    if variant == "w_T":
        root /= "alpha_0_0"
    return root / "cost_1_50" / ("seed" + str(seed))


def matched_pair(reference, project):
    pair = {}
    for variant in VARIANTS:
        args = copy.deepcopy(reference["variants"][variant]["args"])
        args.update(no_ai_full=True, output_dir=str(output_path(project, reference["training_seed"], variant)))
        pair[variant] = dict(args=args, output_dir=args["output_dir"])
    return pair


def verify_plan(plan):
    reference = json.loads(Path(plan["source_reference_plan"]).read_text())
    validation.verify_plan(reference)
    required = dict(dataset="aircraft", percent=10, fraction=.1, selection_seed=17,
                    validation_seed=42, validation_percent=5, initial_count=700,
                    pool_count=6267, validation_count=400, queue="b-batch", node=1,
                    gpus=4, main_training_gpus=1, elapse=ELAPSE,
                    method="Human-Full + VLM-Weak (original ICIP)",
                    enabled_annotation_sources=["vlm_weak", "human_full"],
                    transition_matrices=["weak"], recorded_rounds=list(range(6)))
    if any(plan.get(k) != v for k, v in required.items()) or plan["training_seed"] not in SEEDS:
        raise ValueError("ICIP scope, resources or scientific settings changed")
    for key in ("dataset", "percent", "training_seed", "validation_protocol", "split_plan_path",
                "source_labels", "initial_path", "initial_sha256", "per_class_counts",
                "core_code_sha256", "resume_policy"):
        if plan[key] != reference[key]:
            raise ValueError("ICIP differs from its running Ours reference: " + key)
    if plan["matrices"] != {"weak": reference["matrices"]["weak"]}:
        raise ValueError("Only the original R0 weak matrix may be used")
    if plan["variants"] != matched_pair(reference, plan["project_root"]):
        raise ValueError("Arguments must match Ours except disabling AI-Full and output")
    difference = {k for k in plan["variants"]["w_T"]["args"]
                  if plan["variants"]["w_T"]["args"][k] != plan["variants"]["w_o_T"]["args"][k]}
    if difference != {"output_dir", "no_transition_matrix"}:
        raise ValueError("The two ICIP variants must differ only in T and output")
    if sha(plan["source_reference_plan"]) != plan["source_reference_sha256"]:
        raise ValueError("Reviewed reference plan changed")
    for name, expected in plan["snapshot_sha256"].items():
        if sha(Path(plan["snapshot_root"]) / name) != expected:
            raise ValueError("Frozen source changed: " + name)


def install_initialization(engine, plan, variant):
    """Adapt initialization/provenance only; keep the original query and trainer."""
    original_parse, original_manifest, original_query = engine.parse_option, engine.write_run_manifest, engine.query
    if engine.ROUND0_SAMPLES_PER_CLASS != 3:
        raise ValueError("Unexpected shared initialization API")

    def parse_checked():
        args = original_parse()
        if vars(args) != plan["variants"][variant]["args"]:
            raise ValueError("Runtime CLI differs from the reviewed ICIP plan")
        return args

    def initial(labels_full, k, seed, save_dir, index_filename):
        path = Path(save_dir) / index_filename
        if k is not None or seed != 17 or path.resolve() != Path(plan["initial_path"]).resolve():
            raise ValueError("Unexpected ICIP initialization request")
        if sha(path) != plan["initial_sha256"]:
            raise ValueError("Shared R0 indices changed")
        return validate_percent(np.load(path, allow_pickle=False), labels_full, 10, 17)

    def validate(indices, labels_full, samples_per_class):
        if samples_per_class is not None:
            raise ValueError("ICIP R0 must use the reviewed per-class fraction")
        return validate_percent(indices, labels_full, 10, 17)

    def manifest(args, labels, weak_name, weak_cost, initial_path):
        original_manifest(args, labels, weak_name, weak_cost, initial_path)
        path = Path(args.output_dir) / "run_manifest.json"
        value = json.loads(path.read_text())
        value["annotation_costs"]["vlm_full"] = None
        value["round0_selection"].update(strategy="fraction_per_full_class", fraction=.1,
            percent=10, rounding="ceil", samples_per_class=None, human_full_count=700,
            pool_count=6267, per_class_counts=plan["per_class_counts"],
            validation_excluded=True, test_excluded=True)
        value["transition_matrix_calibration"].update(enabled=not args.no_transition_matrix,
            enabled_matrices=[] if args.no_transition_matrix else ["weak"],
            calibration_samples=0 if args.no_transition_matrix else 700)
        value["initial_human_full_cost"] = 700
        value["experiment_protocol"] = dict(name=plan["protocol_name"], plan_path=plan["plan_path"],
            method=plan["method"], source_reference=plan["source_reference_plan"],
            core_code_sha256=plan["core_code_sha256"], snapshot_sha256=plan["snapshot_sha256"])
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

    def query(*args, **kwargs):
        if np.any(kwargs["y_train"]["full_pred"] != -1):
            raise ValueError("VLM-Full labels were not masked by --no_ai_full")
        if kwargs["use_transition_matrix"] != (variant == "w_T"):
            raise ValueError("Unexpected correction switch")
        allocation = original_query(*args, **kwargs)
        if np.any(allocation == 2):
            raise ValueError("An ICIP run acquired a forbidden VLM-Full label")
        weak = Path(kwargs["transition_matrix_weak_path"])
        full = Path(kwargs["transition_matrix_full_path"])
        if full.exists():
            raise ValueError("ICIP must never create T_full")
        if kwargs["round"] == 0:
            expected = np.zeros(plan["pool_count"], dtype=int)
            expected[np.load(plan["initial_path"], allow_pickle=False)] = 3
            np.testing.assert_array_equal(allocation, expected)
        if variant == "w_T":
            np.testing.assert_allclose(np.load(weak, allow_pickle=False),
                np.load(plan["matrices"]["weak"]["path"], allow_pickle=False), rtol=0, atol=1e-15)
        elif weak.exists():
            raise ValueError("The no-T ICIP run created a weak matrix")
        return allocation

    engine.ROUND0_SAMPLES_PER_CLASS = None
    engine.parse_option, engine.write_run_manifest, engine.query = parse_checked, manifest, query
    engine.initial_aircraft, engine.validate_round0_indices = initial, validate


def checkpoint_row(checkpoint, plan, variant, boundary):
    from resume_support import normalized
    expected = plan["variants"][variant]["args"]
    if normalized(checkpoint["args"]) != normalized(expected) or checkpoint["round"] != boundary:
        raise ValueError("Checkpoint has different settings or round numbering")
    if not {"python", "numpy", "torch_cpu", "torch_cuda"} <= set(checkpoint.get("parallel_vcr_rng_state", {})):
        raise ValueError("Checkpoint lacks resumable RNG state")
    allocation = np.asarray(checkpoint["annotation_type"])
    if allocation.shape != (6267,) or not np.issubdtype(allocation.dtype, np.integer) or not np.isin(allocation, [0, 1, 3]).all():
        raise ValueError("Invalid allocation or forbidden VLM-Full acquisition")
    if boundary == 1:
        expected_allocation = np.zeros(6267, dtype=int)
        expected_allocation[np.load(plan["initial_path"], allow_pickle=False)] = 3
        np.testing.assert_array_equal(allocation, expected_allocation)
    weak = checkpoint["transition_matrix_weak"]
    if variant == "w_T":
        np.testing.assert_allclose(weak, np.load(plan["matrices"]["weak"]["path"], allow_pickle=False), rtol=0, atol=1e-15)
    elif weak is not None:
        raise ValueError("A no-T checkpoint contains T_weak")
    if checkpoint["transition_matrix_full"] is not None or checkpoint.get("transition_matrix_ai_full_weak") is not None:
        raise ValueError("ICIP checkpoint contains a forbidden full-label noise matrix")
    return dict(round=boundary - 1, val_accuracy="%.10f" % checkpoint["val_acc"],
        test_accuracy="%.10f" % checkpoint["test_acc"], weak_count=int((allocation == 1).sum()),
        vlm_full_count=0, human_full_count=int((allocation == 3).sum()))


def completion_audit(plan, variant):
    import torch
    from resume_support import normalized
    output = Path(plan["variants"][variant]["output_dir"])
    manifest = json.loads((output / "run_manifest.json").read_text())
    if normalized(manifest["args"]) != normalized(plan["variants"][variant]["args"]):
        raise ValueError("Final manifest arguments differ from plan")
    if manifest["validation_split"]["protocol"] != plan["validation_protocol"]:
        raise ValueError("Final validation split differs")
    with (output / "round_metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["round"]) for r in rows] != list(range(6)) or any(int(r["vlm_full_count"]) for r in rows):
        raise ValueError("Expected six rounds and zero VLM-Full labels")
    for boundary in range(1, 7):
        value = torch.load(output / "checkpoints" / ("round_%d_best.pt" % boundary),
                           map_location="cpu", weights_only=False, mmap=True)
        checkpoint_row(value, plan, variant, boundary)
        del value
    report = dict(R0_R5_complete=True, original_scientific_arguments_match=True,
        initial_labels_and_T_verified=True, validation_5pct_verified=True,
        validation_excluded_from_R0_and_T=True, vlm_full_acquisitions=0,
        enabled_transition_matrices=["weak"] if variant == "w_T" else [],
        gpus=4, main_training_gpus=1, partial_VCR_scores_cached=True, checkpoint_RNG_saved=True)
    for name in ("parallel_completion_audit.json", "validation_completion_audit.json", "icip_completion_audit.json"):
        (output / name).write_text(json.dumps(report, indent=2) + "\n")
    print("ICIP_AIRCRAFT_COMPLETION_AUDIT_PASS", json.dumps(report), flush=True)
