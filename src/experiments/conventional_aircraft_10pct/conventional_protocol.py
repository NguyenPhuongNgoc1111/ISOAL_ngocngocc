"""Adapt only the split, initialization and provenance of the original baselines."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[2]
CONTROL_REL = Path("result/B_100/control/validation_5pct_seed42/conventional_aircraft_10pct_seed012_mig48h")
REFERENCE_REL = Path("result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr/plans/aircraft/r10/seed0/paired_plan.json")
STRATEGIES = ("entropy", "albl", "coreset", "least_confidence", "margin", "badge", "random")
SEEDS = (0, 1, 2)
ELAPSE = "48:00:00"
BASELINE_SHA = {
    "experiments/conventional/run.py": "a8dd9d07c7013314cc6b4d88afbf5c4bd627a246cf2dd7d7177496b958d606c5",
    "experiments/conventional/model.py": "a170cf1b3840e5de4167170dfac90980217d8276d29e26fd2722047c9fa3c0c4",
    "experiments/conventional/query_strategies.py": "ca65e88916977959e3d59df7e05f88107eb63a324f03776189bf653c260f2b3c",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def vector_sha(values):
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def output_path(project, strategy, seed):
    return (Path(project) / "result/B_100/aircraft/Conventional" / strategy
            / "diagnostics/validation_5pct_seed42/round0_fraction_0p10_seed17"
            / ("seed%d" % seed))


def expected_args(plan, resume=False):
    return dict(strategy=plan["strategy"], dataset="aircraft", seed=plan["training_seed"],
        device="cuda:0", output_dir=plan["output_dir"], model_backbone="vit_b_16",
        optimizer="adam", lr=3e-5, weight_decay=0.0, batch_size=32, num_workers=4,
        num_epochs=50, num_rounds=6, budget=100, image_size=224,
        round0_samples_per_class=7, round0_selection_seed=17, resume=resume)


def verify_plan(plan, checked=None):
    checked = checked if checked is not None else {}
    wanted = dict(dataset="aircraft", validation_percent=5, validation_seed=42,
        initial_percent=10, selection_seed=17, source_count=6667, pool_count=6267,
        validation_count=400, test_count=3333, initial_count=700, full_classes=100,
        queue="b-batch-mig", gpus=1, elapse=ELAPSE,
        annotation_sources=["human_full"], human_full_cost=1,
        precision="float32", automatic_resubmission=False)
    if any(plan.get(k) != v for k, v in wanted.items()):
        raise ValueError("Reviewed data, resource or annotation settings changed")
    if plan["strategy"] not in STRATEGIES or plan["training_seed"] not in SEEDS:
        raise ValueError("Outside the seven-method, three-seed scope")
    if plan["args"] != expected_args(plan):
        raise ValueError("Baseline arguments differ from the reviewed configuration")
    if plan["output_dir"] != str(output_path(plan["project_root"], plan["strategy"], plan["training_seed"])):
        raise ValueError("Output path differs from the isolated experiment")
    for name, digest in dict(plan["input_sha256"], **{
            str(Path(plan["snapshot_root"]) / name): digest
            for name, digest in plan["snapshot_sha256"].items()}).items():
        if name not in checked:
            checked[name] = sha(name)
        if checked[name] != digest:
            raise ValueError("Reviewed input/source changed: " + name)
    reference = json.loads(Path(plan["source_reference_plan"]).read_text())
    for name in ("split_plan_path", "initial_path", "initial_sha256", "core_code_sha256"):
        if plan[name] != reference[name]:
            raise ValueError("Baseline differs from Ours in " + name)
    ours = reference["variants"]["w_o_T"]["args"]
    for name in ("dataset", "seed", "device", "model_backbone", "optimizer", "lr",
                 "batch_size", "num_workers", "num_epochs", "num_rounds", "budget", "image_size"):
        expected = plan["training_seed"] if name == "seed" else ours[name]
        if plan["args"][name] != expected:
            raise ValueError("Shared training setting differs from Ours: " + name)
    split = json.loads(Path(plan["split_plan_path"]).read_text())
    full = np.load(plan["source_full"], allow_pickle=False)
    if vector_sha(full) != split["source_full_labels_sha256"]:
        raise ValueError("Source image/class ordering changed")
    sys.path.insert(0, str(Path(plan["snapshot_root"]) / "experiments/validation_5pct"))
    from split_protocol import split_five_percent
    train, validation, _ = split_five_percent(full, seed=42)
    np.testing.assert_array_equal(train, np.load(split["train_indices"], allow_pickle=False))
    np.testing.assert_array_equal(validation, np.load(split["validation_indices"], allow_pickle=False))
    if (len(train), len(validation)) != (6267, 400):
        raise ValueError("Incorrect training/validation sizes")
    rng, selected = np.random.default_rng(17), []
    for class_id in np.unique(full[train]):
        candidates = np.flatnonzero(full[train] == class_id)
        quota = (len(candidates) * 10 + 99) // 100
        if quota != 7:
            raise ValueError("Aircraft R0 must contain seven images per class")
        selected.extend(rng.choice(candidates, quota, replace=False))
    np.testing.assert_array_equal(np.asarray(selected), np.load(plan["initial_path"], allow_pickle=False))
    for name, digest in plan["baseline_code_sha256"].items():
        if digest != BASELINE_SHA.get(name) or plan["snapshot_sha256"][name] != digest:
            raise ValueError("The original conventional method implementation changed")
    return split


def install(engine, plan, resume=False):
    import loader
    split = verify_plan(plan)
    train = np.load(split["train_indices"], allow_pickle=False)
    validation = np.load(split["validation_indices"], allow_pickle=False)
    initial = np.load(plan["initial_path"], allow_pickle=False)
    full = np.load(plan["source_full"], allow_pickle=False)
    weak = np.load(plan["source_weak"], allow_pickle=False)
    original_download, original_manifest = engine.download_dataset, engine.build_manifest
    original_validate, original_parse = engine.validate_round0, engine.parse_args
    calls = []

    def checked_split(labels, n_val_per_class=2, seed=42):
        if n_val_per_class != 2 or seed != 42:
            raise ValueError("Native loader split API changed")
        np.testing.assert_array_equal(labels, full)
        calls.append(True)
        return train.copy(), validation.copy()

    def download(dataset, use_vlm_labels):
        if dataset != "aircraft" or use_vlm_labels is not False:
            raise ValueError("Conventional methods require Human-Full only")
        values = original_download(dataset=dataset, use_vlm_labels=False)
        if not calls or tuple(len(values[i]) for i in (0, 2, 4)) != (6267, 400, 3333):
            raise ValueError("Actual loader did not use the reviewed split")
        for labels, indices in ((values[1], train), (values[3], validation)):
            np.testing.assert_array_equal(labels["full"], full[indices])
            np.testing.assert_array_equal(labels["weak_gt"], weak[indices])
            if np.any(labels["full_pred"] != -1):
                raise ValueError("Conventional loader exposed VLM-Full predictions")
        np.testing.assert_array_equal(values[5]["full"], np.load(plan["test_full"], allow_pickle=False))
        return values

    def select(labels, samples_per_class, seed):
        if samples_per_class != 7 or seed != 17:
            raise ValueError("R0 arguments changed")
        np.testing.assert_array_equal(labels, full[train])
        return initial.copy()

    def validate(indices, labels, samples_per_class, num_classes):
        original_validate(indices, labels, samples_per_class, num_classes)
        np.testing.assert_array_equal(indices, initial)

    def manifest(args, dataset_sizes, round0_path, expected_round0_count):
        if dataset_sizes != dict(al_train=6267, validation=400, test=3333) or expected_round0_count != 700:
            raise ValueError("Runtime image counts changed")
        data = original_manifest(args, dataset_sizes, round0_path, expected_round0_count)
        data.update(validation_split=dict(protocol=split["protocol"], percent=5, seed=42,
            train_indices_sha256=sha(split["train_indices"]), validation_indices_sha256=sha(split["validation_indices"])),
            round0_fraction=0.10, shared_round0_sha256=plan["initial_sha256"],
            experiment_plan=plan["plan_path"], experiment_plan_sha256=sha(plan["plan_path"]),
            source_reference=plan["source_reference_plan"], precision="float32",
            baseline_code_sha256=plan["baseline_code_sha256"])
        return data

    def parse():
        args = original_parse()
        if vars(args) != expected_args(plan, resume):
            raise ValueError("Actual parsed CLI differs from reviewed plan")
        return args

    loader.split_val_per_class = checked_split
    engine.download_dataset, engine.select_round0_indices = download, select
    engine.validate_round0, engine.build_manifest, engine.parse_args = validate, manifest, parse


def choose_resume(engine, plan):
    output = Path(plan["output_dir"])
    if not output.exists() or not any(output.iterdir()):
        return False
    manifest_path = output / "run_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Existing output has no reviewed manifest")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("experiment_plan_sha256") != sha(plan["plan_path"]):
        raise ValueError("Existing output belongs to a different plan")
    latest, final = output / "checkpoints/latest.pt", output / "checkpoints/final_best.pt"
    checkpoint_path = latest if latest.is_file() else final
    metrics = output / "round_metrics.csv"
    if not checkpoint_path.is_file():
        if metrics.exists():
            with metrics.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            if [int(r["round"]) for r in rows] not in ([], [0]):
                raise ValueError("Metrics have multiple rounds but no checkpoint")
            metrics.replace(output / "uncommitted_round0_metrics.csv")
        return False
    state = engine.load_torch_checkpoint(checkpoint_path, "cpu")
    boundary = int(state["round"])
    mask = np.asarray(state["labeled_mask"])
    initial = np.load(plan["initial_path"], allow_pickle=False)
    if (state.get("strategy") != plan["strategy"] or state.get("dataset") != "aircraft"
            or state.get("seed") != plan["training_seed"] or not 0 <= boundary <= 5
            or mask.shape != (6267,) or mask.dtype != bool or not mask[initial].all()
            or int(mask.sum()) != 700 + 100 * boundary):
        raise ValueError("Checkpoint protocol, round or label allocation differs")
    if plan["strategy"] == "albl" and state.get("albl_state") is None:
        raise ValueError("ALBL checkpoint lacks its acquisition state")
    if not metrics.is_file():
        raise ValueError("Committed checkpoint has no metrics")
    with metrics.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    committed = [r for r in rows if int(r["round"]) <= boundary]
    if [int(r["round"]) for r in committed] != list(range(boundary + 1)):
        raise ValueError("Committed metrics are missing or duplicated")
    if not np.isclose(float(committed[-1]["test_accuracy"]), state["test_accuracy"], atol=1e-8):
        raise ValueError("Checkpoint and metrics disagree")
    if len(committed) != len(rows):
        temporary = metrics.with_suffix(".tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(committed)
        temporary.replace(metrics)
    return True


def cli_args(args):
    result = []
    for key, value in args.items():
        if key == "resume":
            if value:
                result.append("--resume")
        else:
            result.extend(("--" + key, str(value)))
    return result


def completion_audit(plan):
    import torch
    output = Path(plan["output_dir"])
    with (output / "round_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["round"]) for r in rows] != list(range(6)):
        raise ValueError("Expected complete R0--R5")
    selected = set(np.load(plan["initial_path"], allow_pickle=False).tolist())
    for n, row in enumerate(rows):
        if n:
            query = np.load(output / "queries" / ("round_%d.npy" % n), allow_pickle=False)
            if query.shape != (100,) or len(set(query.tolist())) != 100 or any(int(i) in selected or not 0 <= i < 6267 for i in query):
                raise ValueError("Acquisitions are duplicated, labeled, or outside the AL pool")
            selected.update(query.tolist())
        if int(row["human_full_count"]) != 700 + n * 100 or int(row["acquisition_cost"]) != n * 100:
            raise ValueError("Incorrect Human-Full counts or annotation budget")
    final = output / "checkpoints/final_best.pt"
    state = torch.load(final, map_location="cpu", weights_only=False)
    if state["round"] != 5 or set(np.flatnonzero(state["labeled_mask"]).tolist()) != selected:
        raise ValueError("Final checkpoint differs from saved acquisitions")
    if (output / "checkpoints/latest.pt").exists():
        raise ValueError("Finished run retained an in-progress checkpoint")
    report = dict(status="PASS", R0_R5_complete=True, train=6267, validation=400,
        test=3333, shared_initial_human_full=700, budget_per_round=100,
        human_full_counts=[700, 800, 900, 1000, 1100, 1200], annotation_sources=["human_full"],
        pretrained_reset_each_round=True, precision="float32", batch_size=32,
        original_baseline_implementation_unchanged=True, automatic_resubmission=False)
    atomic_json(output / "conventional_completion_audit.json", report)
    print("CONVENTIONAL_AIRCRAFT_COMPLETION_AUDIT_PASS", json.dumps(report), flush=True)

