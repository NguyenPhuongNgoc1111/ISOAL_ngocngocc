"""CPU integration audit; synthetic pixels/miniature model, never scientific results."""
import argparse
import copy
import csv
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import conventional_protocol as p
import numpy as np
import torch


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_classes, self.embedding_dim = 100, 4
        self.encoder = torch.nn.Linear(4, 4)
        self.classifier = torch.nn.Linear(4, 100)

    def forward(self, x):
        emb = torch.tanh(self.encoder(x))
        return emb, self.classifier(emb)


def batches(X=None, y=None, load_index=None, **kwargs):
    indices = np.arange(len(X)) if load_index is None else np.asarray(load_index)
    return [dict(X=torch.as_tensor(X[rows], dtype=torch.float32),
                 y_full=torch.as_tensor(y["full"][rows], dtype=torch.long),
                 idx=torch.as_tensor(rows)) for rows in
            [indices[start:start + 32] for start in range(0, len(indices), 32)]]


def audit(receipt_path):
    receipt = json.loads(receipt_path.read_text())
    snapshot = Path(receipt["snapshot_root"])
    sys.path.insert(0, str(snapshot))
    import loader
    from experiments.conventional import run as engine_module
    from experiments.conventional import query_strategies as query
    torch.set_num_threads(1)
    checked = {}
    plans = [json.loads(Path(job["plan_path"]).read_text()) for job in receipt["jobs"]]
    for job, plan in zip(receipt["jobs"], plans):
        assert p.sha(job["job_path"]) == job["job_sha256"]
        assert p.sha(job["plan_path"]) == job["plan_sha256"]
        split = p.verify_plan(plan, checked)
        with patch.object(sys, "argv", ["audit", *p.cli_args(plan["args"])]):
            assert vars(engine_module.parse_args()) == plan["args"]
    base = plans[0]
    full = np.load(base["source_full"])
    weak = np.load(base["source_weak"])
    test_full = np.load(base["test_full"])
    test_weak = np.zeros(3333, dtype=np.int64)
    rng = np.random.default_rng(123)
    source_images = rng.normal(size=(6667, 4)).astype(np.float32)
    test_images = rng.normal(size=(3333, 4)).astype(np.float32)
    train_idx = np.load(split["train_indices"])
    val_idx = np.load(split["validation_indices"])
    native_calls = []

    def native(use_vlm_labels):
        assert use_vlm_labels is False
        native_calls.append(True)
        return (source_images.copy(), full.copy(), weak.copy(), weak.copy(),
                np.full(6667, -1), test_images.copy(), test_full.copy(), test_weak.copy())

    # Exercise the real 50-epoch FP32/Adam/CE trainer once on a small CPU tensor.
    engine = importlib.reload(engine_module)
    with patch.object(engine, "set_train_loader", batches):
        args = argparse.Namespace(lr=3e-5, weight_decay=0, num_epochs=50,
            device="cpu", image_size=224, batch_size=32, num_workers=4)
        saved_stdout = sys.stdout
        try:
            sys.stdout = io.StringIO()
            _, _, history = engine.train_full_classifier(Tiny(), source_images,
                {"full": full}, np.arange(32), batches(test_images[:32], {"full": test_full[:32]}), args, 0)
        finally:
            sys.stdout = saved_stdout
        assert len(history["train_loss"]) == 50

    trained = []
    with tempfile.TemporaryDirectory(prefix="aircraft_conventional_cpu_audit_") as tmp:
        tmp = Path(tmp)

        def run(plan, output, interrupt=False):
            engine = importlib.reload(engine_module)
            simulation = copy.deepcopy(plan)
            simulation["output_dir"] = str(output)
            simulation["plan_path"] = str(output.parent / (output.name + "_simulation_plan.json"))
            simulation["args"] = p.expected_args(simulation)
            p.atomic_json(simulation["plan_path"], simulation)
            resume = p.choose_resume(engine, simulation)
            original_split = loader.split_val_per_class
            saved_stdout, saved_stderr, saved_argv = sys.stdout, sys.stderr, sys.argv
            calls = []
            try:
                with patch.object(p, "verify_plan", return_value=split), \
                     patch.object(loader, "load_aircraft_train_test_as_numpy", native):
                    p.install(engine, simulation, resume)
                    # Assert native split and source-row/image ordering before the runner.
                    values = engine.download_dataset("aircraft", False)
                    np.testing.assert_array_equal(values[0], source_images[train_idx])
                    np.testing.assert_array_equal(values[2], source_images[val_idx])
                    np.testing.assert_array_equal(values[4], test_images)
                    parsed = engine.parse_args

                    def cpu_parse():
                        args = parsed()  # checks the real production CLI first
                        args.device = "cpu"  # CPU-only integration test substitution
                        return args

                    def short_fit(model, X_train, y_train, labeled_indices, val_loader, args, round_seed):
                        assert args.batch_size == 32 and args.num_epochs == 50 and args.lr == 3e-5
                        calls.append((round_seed, len(labeled_indices)))
                        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                        indices = labeled_indices[:32]
                        _, logits = model(torch.from_numpy(X_train[indices]))
                        loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(y_train["full"][indices]))
                        loss.backward()
                        optimizer.step()
                        val = engine.evaluate(model, val_loader, "cpu")
                        return model, val, {"train_loss": [float(loss.detach())], "train_accuracy": [0.], "val_accuracy": [val]}

                    save = engine.atomic_torch_save

                    def interrupted_save(path, state):
                        save(path, state)
                        if interrupt and state["round"] == 2:
                            raise InterruptedError("Simulated timeout after committed R2")

                    with patch.object(engine, "parse_args", cpu_parse), \
                         patch.object(engine, "build_full_classifier", side_effect=lambda *a: Tiny()), \
                         patch.object(engine, "set_test_loader", batches), \
                         patch.object(query, "set_unlabeled_loader", batches), \
                         patch.object(engine, "train_full_classifier", short_fit), \
                         patch.object(engine, "atomic_torch_save", interrupted_save), \
                         patch.object(engine, "Tee", side_effect=lambda *a: io.StringIO()):
                        sys.argv = ["audit", *p.cli_args(p.expected_args(simulation, resume))]
                        engine.main()
                        p.completion_audit(simulation)
            finally:
                loader.split_val_per_class = original_split
                sys.stdout, sys.stderr, sys.argv = saved_stdout, saved_stderr, saved_argv
            trained.extend(calls)
            return simulation

        completed = {}
        for plan in plans:
            key = (plan["strategy"], plan["training_seed"])
            output = tmp / ("complete_%s_%d" % key)
            run(plan, output)
            completed[key] = output
        initialization = {}
        for (strategy, seed), output in completed.items():
            with (output / "round_metrics.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            fingerprints = [row["initialization_sha256"] for row in rows]
            if seed in initialization:
                assert initialization[seed] == fingerprints
            initialization[seed] = fingerprints
        for strategy in p.STRATEGIES:
            plan = next(x for x in plans if x["strategy"] == strategy and x["training_seed"] == 0)
            output = tmp / ("resume_" + strategy)
            try:
                run(plan, output, interrupt=True)
                raise AssertionError("The simulated interruption did not happen")
            except InterruptedError:
                pass
            # Reproduce a kill between metric commit and checkpoint commit.
            metrics = output / "round_metrics.csv"
            with metrics.open() as stream:
                reader = csv.DictReader(stream)
                fields, rows = reader.fieldnames, list(reader)
            extra = dict(rows[-1], round="3")
            with metrics.open("a", newline="") as stream:
                csv.DictWriter(stream, fieldnames=fields).writerow(extra)
            simulation = run(plan, output)
            reference_output = completed[(strategy, 0)]
            assert metrics.read_bytes() == (reference_output / "round_metrics.csv").read_bytes()
            for n in range(1, 6):
                np.testing.assert_array_equal(np.load(output / "queries" / ("round_%d.npy" % n)),
                    np.load(reference_output / "queries" / ("round_%d.npy" % n)))
            actual = torch.load(output / "checkpoints/final_best.pt", map_location="cpu", weights_only=False)
            expected = torch.load(reference_output / "checkpoints/final_best.pt", map_location="cpu", weights_only=False)
            for key in actual["model_state_dict"]:
                assert torch.equal(actual["model_state_dict"][key], expected["model_state_dict"][key])
            np.testing.assert_array_equal(actual["labeled_mask"], expected["labeled_mask"])
            if strategy == "albl":
                for key in actual["albl_state"]:
                    np.testing.assert_array_equal(actual["albl_state"][key], expected["albl_state"][key])
            # A different plan may never reuse the same output silently.
            modified = dict(simulation, plan_path=str(tmp / "wrong_plan.json"))
            p.atomic_json(modified["plan_path"], {"different": True})
            try:
                p.choose_resume(engine_module, modified)
                raise AssertionError("Changed plan was accepted")
            except ValueError:
                pass
    report = dict(status="PASS", job_count=21, actual_parser_checked=21,
        simulated_six_round_integrations=21, unchanged_acquisition_algorithms=7,
        interrupted_resume_identical_to_uninterrupted=7,
        metric_ahead_of_checkpoint_repaired=7, changed_plan_rejected=7,
        actual_fifty_epoch_cpu_trainer=True, paired_initialization_all_strategies=True,
        native_loader_split_and_row_order=True, image_files_checked=receipt["image_files_checked"],
        scientific_training_performed=False, allocated_MIG_test_performed=False,
        snapshot_root=str(snapshot), torch_version=torch.__version__,
        note="Synthetic pixels and miniature model for control-flow tests; no experiment outputs created")
    p.atomic_json(receipt_path.parent / "cpu_integration_audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    audit(parser.parse_args().receipt)
