"""Isolated 5%-per-class validation protocol; shared training files stay unchanged."""

import copy
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(SOURCE / "experiments/parallel_vcr"),
               str(SOURCE / "experiments/transition_diagnostics")]
from prepare_aircraft_fraction import EXPECTED_SETTINGS, EXTRA_CORE, PINNED_CODE, sha256
from ours_no_t_matched import BOOLEAN_ARGS, DERIVED_ARGS, VALUE_ARGS
from round0_fraction_sweep_protocol import estimate_selected_matrix, select_percent
from split_protocol import split_five_percent

DATA = {
    "aircraft": dict(source=6667, pool=6267, val=400, full=100, weak=30,
                     quotas={3: 200, 5: 400, 10: 700}),
    "mammal": dict(source=68917, pool=65442, val=3475, full=246, weak=64,
                   quotas={3: 2077, 5: 3436, 10: 6661}),
    "insect_mini": dict(source=126300, pool=119924, val=6376, full=190, weak=17,
                        quotas={3: 3694, 5: 6101, 10: 12071}),
}
PERCENTS, SEEDS, VARIANTS = (3, 5, 10), (0, 1, 2), ("w_T", "w_o_T")
PROTOCOL = "validation_5pct_per_full_class_seed42"
ELAPSE = "60:00:00"
RESUME_POLICY = {"checkpoint_boundary": "completed_round", "checkpoint_rng": True,
                 "atomic_checkpoints_and_metrics": True, "reuse_completed_VCR_fits": True,
                 "interrupted_main_training": "repeat_current_round", "automatic_resubmission": False}
SPLIT_REL = Path("result/B_100/control/validation_5pct_seed42")
CONTROL_REL = SPLIT_REL / "experiments_seed012_parallel_vcr"


def vector_sha(values):
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def experiment_root(project, dataset, percent):
    return (Path(project) / "result/B_100" / dataset / "Ours/diagnostics" /
            "validation_5pct_seed42" / f"round0_fraction_0p{percent:02d}_seed17")


def output_path(project, dataset, percent, seed, variant):
    output = experiment_root(project, dataset, percent) / variant
    if variant == "w_T":
        output /= "alpha_0_0"
    return output / f"cost_1_50/seed{seed}"


def paired_args(reference, project, dataset, percent, seed, initial):
    if dataset not in DATA or percent not in PERCENTS or seed not in SEEDS:
        raise ValueError("Outside the 54 authorized configurations; CUB200 is excluded")
    result = {}
    for variant in VARIANTS:
        args = copy.deepcopy(reference)
        args.update(seed=seed, output_dir=str(output_path(project, dataset, percent, seed, variant)),
                    round0_full_path=str(initial), no_transition_matrix=variant == "w_o_T")
        result[variant] = dict(args=args, output_dir=args["output_dir"])
    return result


def scope():
    return {(ds, p, seed, variant) for ds in DATA for p in PERCENTS
            for seed in SEEDS for variant in VARIANTS}


def verify_scope(jobs):
    actual = {(j["dataset"], j["percent"], j["training_seed"], j["variant"]) for j in jobs}
    if len(jobs) != 54 or actual != scope() or len({j["output_dir"] for j in jobs}) != 54:
        raise ValueError("Expected exactly 54 distinct configurations, excluding CUB200")


def verify_plan(plan):
    ds, percent, seed = plan["dataset"], plan["percent"], plan["training_seed"]
    if ds not in DATA or percent not in PERCENTS or seed not in SEEDS:
        raise ValueError("Outside the authorized scope")
    spec = DATA[ds]
    required = dict(validation_protocol=PROTOCOL, validation_percent=5, validation_seed=42,
                    selection_seed=17, rounding="ceil", fraction=percent / 100,
                    pool_count=spec["pool"], validation_count=spec["val"],
                    initial_count=spec["quotas"][percent], recorded_rounds=list(range(6)),
                    queue="b-batch", node=1, gpus=4, main_training_gpus=1, elapse=ELAPSE,
                    resume_policy=RESUME_POLICY)
    if any(plan.get(key) != value for key, value in required.items()):
        raise ValueError("Split, initialization, resources or round settings changed")
    if plan["core_code_sha256"] != dict(PINNED_CODE, **EXTRA_CORE):
        raise ValueError("Shared training implementation differs from the reviewed version")
    for name, digest in plan["snapshot_sha256"].items():
        if sha256(Path(plan["snapshot_root"]) / name) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    for path, digest in plan["input_sha256"].items():
        if sha256(path) != digest:
            raise ValueError(f"Prepared input changed: {path}")
    split = json.loads(Path(plan["split_plan_path"]).read_text())
    if split["protocol"] != PROTOCOL or split["dataset"] != ds:
        raise ValueError("Incorrect split plan")
    source = {kind: np.load(path, allow_pickle=False)
              for kind, path in plan["source_labels"].items()}
    full = source["full"]
    if len(full) != spec["source"] or vector_sha(full) != split["source_full_labels_sha256"]:
        raise ValueError("Full-label source ordering changed")
    if any(v.shape != full.shape for v in source.values()):
        raise ValueError("Source prediction/ground-truth alignment changed")
    train, validation, _ = split_five_percent(full, seed=42)
    np.testing.assert_array_equal(np.load(split["train_indices"], allow_pickle=False), train)
    np.testing.assert_array_equal(np.load(split["validation_indices"], allow_pickle=False), validation)
    if (len(train), len(validation)) != (spec["pool"], spec["val"]):
        raise ValueError("Invalid split counts")
    expected_initial, counts = select_percent(full[train], percent, seed=17)
    initial = np.load(plan["initial_path"], allow_pickle=False)
    np.testing.assert_array_equal(initial, expected_initial)
    if (len(initial) != spec["quotas"][percent] or plan["per_class_counts"] != counts
            or sha256(plan["initial_path"]) != plan["initial_sha256"]):
        raise ValueError("R0 per-class quotas or initial indices changed")
    if np.intersect1d(train[initial], validation).size:
        raise ValueError("R0 contains held-out validation images")
    for kind, gt, pred, classes in (("full", "full", "full_pred", spec["full"]),
                                    ("weak", "weak_gt", "weak_pred", spec["weak"])):
        expected, available = estimate_selected_matrix(source[gt][train], source[pred][train], initial, classes)
        actual = np.load(plan["matrices"][kind]["path"], allow_pickle=False)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
        if (actual.shape != (classes, classes) or not np.isfinite(actual).all()
                or np.any(actual < 0) or available != plan["matrices"][kind]["available_calibration_labels"]):
            raise ValueError("R0-only calibration differs")
    for variant in VARIANTS:
        config = plan["variants"][variant]
        args = config["args"]
        required = dict(EXPECTED_SETTINGS, seed=seed, dataset=ds, num_classes=spec["full"],
                        num_super_classes=spec["weak"], image_size=224,
                        no_transition_matrix=variant == "w_o_T")
        if (set(args) != VALUE_ARGS | BOOLEAN_ARGS | DERIVED_ARGS
                or any(args.get(k) != value for k, value in required.items())):
            raise ValueError("Training settings changed")
        output = str(output_path(plan["project_root"], ds, percent, seed, variant))
        if (args["output_dir"] != output or config["output_dir"] != output
                or args["round0_full_path"] != plan["initial_path"]):
            raise ValueError("Output or R0 path changed")
    pair = plan["variants"]
    difference = {key for key in pair["w_T"]["args"]
                  if pair["w_T"]["args"][key] != pair["w_o_T"]["args"][key]}
    if difference != {"output_dir", "no_transition_matrix"}:
        raise ValueError("Paired runs differ in more than T and output")
    os.environ.update(plan["environment"])


def make_loader_split(plan):
    """Supply audited source indices to the unmodified loader at runtime."""
    split = json.loads(Path(plan["split_plan_path"]).read_text())
    train = np.load(split["train_indices"], allow_pickle=False)
    validation = np.load(split["validation_indices"], allow_pickle=False)
    calls = []

    def checked(labels, n_val_per_class=2, seed=42):
        if n_val_per_class != 2 or seed != 42:
            raise ValueError("The pinned loader split API changed")
        if len(labels) != split["source_train_count"] or vector_sha(labels) != split["source_full_labels_sha256"]:
            raise ValueError("Actual dataset loading order differs from the reviewed source order")
        expected_train, expected_val, _ = split_five_percent(labels, seed=42)
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(validation, expected_val)
        calls.append(True)
        print(f"VALIDATION SPLIT VERIFIED: {plan['dataset']}, train={len(train)}, "
              f"val={len(validation)}, ceil(5%/full class), seed=42", flush=True)
        return train.copy(), validation.copy()

    checked.calls = calls
    return checked


def install_validation(engine, plan, variant, original_initialization):
    import loader
    checked = make_loader_split(plan)
    loader.split_val_per_class = checked
    original_initialization(engine, plan, variant)
    original_manifest = engine.write_run_manifest

    def write_manifest(*args, **kwargs):
        original_manifest(*args, **kwargs)
        output = Path(plan["variants"][variant]["output_dir"])
        path = output / "run_manifest.json"
        value = json.loads(path.read_text())
        value["validation_split"] = {
            "protocol": PROTOCOL, "percent": 5, "rounding": "ceil", "seed": 42,
            "source_train_count": DATA[plan["dataset"]]["source"],
            "train_count": plan["pool_count"], "validation_count": plan["validation_count"],
            "split_plan_path": plan["split_plan_path"], "split_plan_sha256": sha256(plan["split_plan_path"]),
            "official_test_unchanged": True, "validation_excluded_from_R0_and_T": True,
        }
        path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

    engine.write_run_manifest = write_manifest
    return checked
