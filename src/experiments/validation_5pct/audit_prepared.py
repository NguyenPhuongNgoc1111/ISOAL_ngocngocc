"""CPU-only audit of frozen CLI, loader, R0 allocation, matrices and manifests."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[2]
CONTROL = PROJECT / "result/B_100/control/validation_5pct_seed42/experiments_seed012_parallel_vcr"


def main():
    import numpy as np
    record = json.loads((CONTROL / "submission_receipt.json").read_text())
    source = Path(record["source_snapshot"])
    sys.path[:0] = [str(source), str(source / "experiments/validation_5pct"),
                   str(source / "experiments/parallel_vcr"), str(source / "experiments/transition_diagnostics")]
    from prepare_experiments import verify_receipt
    from protocol import DATA, PROTOCOL, install_validation
    from round0_fraction_sweep_protocol import install_fraction_initialization
    from ours_no_t_matched import command_for
    import loader
    import run as engine
    import arguments
    # The login node has no CUDA. Exercise parser semantics while retaining the
    # reviewed device string; availability is checked by each compute job.
    arguments.set_device = lambda args: args.device
    verify_receipt(CONTROL)
    originals = {key: getattr(engine, key) for key in
                 ("parse_option", "write_run_manifest", "query", "ROUND0_SAMPLES_PER_CLASS",
                  "validate_round0_indices", "initial_aircraft", "initial_mammal", "initial_insect_mini")}
    original_split = loader.split_val_per_class
    reports = []
    seen = set()
    os.chdir(PROJECT)
    for job in record["jobs"]:
        original_plan = json.loads(Path(job["plan_path"]).read_text())
        # Exercise the actual parser for all 54 configurations without CUDA/training.
        sys.argv = command_for(job["args"])[1:]
        parsed = originals["parse_option"]()
        if vars(parsed) != job["args"]:
            raise ValueError("Actual frozen parser differs from the reviewed job arguments")
        if job["training_seed"] != 0:
            continue
        key = (job["dataset"], job["percent"], job["variant"])
        if key in seen:
            continue
        seen.add(key)
        for name, value in originals.items():
            setattr(engine, name, value)
        loader.split_val_per_class = original_split
        os.environ.update(original_plan["environment"])
        ds, variant = job["dataset"], job["variant"]
        spec = DATA[ds]
        labels = {kind: np.load(path, allow_pickle=False) for kind, path in original_plan["source_labels"].items()}
        split = json.loads(Path(original_plan["split_plan_path"]).read_text())
        train = np.load(split["train_indices"], allow_pickle=False)
        validation = np.load(split["validation_indices"], allow_pickle=False)
        image_ids = np.arange(spec["source"], dtype=np.int64)
        test_ids = np.arange(split["official_test_audit"]["test_count"], dtype=np.int64)
        # Avoid decoding images or allocating full image tensors on the login node.
        def source_arrays(**kwargs):
            if not kwargs["use_vlm_labels"]:
                raise ValueError("VLM labels were disabled")
            return (image_ids, labels["full"], labels["weak_gt"], labels["weak_pred"],
                    labels["full_pred"], test_ids, test_ids % spec["full"], test_ids % spec["weak"])
        function = {"aircraft": "load_aircraft_train_test_as_numpy", "mammal": "load_inat21_mammal_as_numpy",
                    "insect_mini": "load_inat21_insect_mini_as_numpy"}[ds]
        previous_source = getattr(loader, function)
        setattr(loader, function, source_arrays)
        with tempfile.TemporaryDirectory(prefix="icip4_validation_cpu_") as directory:
            temporary = Path(directory)
            plan = copy.deepcopy(original_plan)
            plan["variants"][variant]["output_dir"] = str(temporary)
            plan["variants"][variant]["args"]["output_dir"] = str(temporary)
            hook = install_validation(engine, plan, variant, install_fraction_initialization)
            args_dict = plan["variants"][variant]["args"]
            sys.argv = command_for(args_dict)[1:]
            args = engine.parse_option()
            X, y, X_val, y_val, X_test, y_test = engine.download_dataset(ds, use_vlm_labels=True)
            np.testing.assert_array_equal(X, train)
            np.testing.assert_array_equal(X_val, validation)
            np.testing.assert_array_equal(X_test, test_ids)
            for kind in labels:
                np.testing.assert_array_equal(y[kind], labels[kind][train])
                np.testing.assert_array_equal(y_val[kind], labels[kind][validation])
            initial_fn = getattr(engine, f"initial_{ds}")
            initial_path = Path(plan["initial_path"])
            initial = initial_fn(labels_full=y["full"], k=None, seed=17,
                                 save_dir=str(initial_path.parent), index_filename=initial_path.name)
            weak_path, full_path = temporary / "weak.npy", temporary / "full.npy"
            allocation = engine.query(round=0, budget=100, cost_weak=.02, X_train=X, y_train=y,
                                      annotation_type=np.zeros(len(X), dtype=int), val_loader=None, model=None,
                                      num_classes=spec["full"], num_super_classes=spec["weak"],
                                      optimizer="adam", lr=3e-5, image_size=224, batch_size=32, num_workers=4,
                                      num_epochs=50, uncertainty="margin", device="cpu",
                                      round0_full_path=str(initial_path), transition_matrix_weak_path=str(weak_path),
                                      transition_matrix_full_path=str(full_path), use_transition_matrix=variant == "w_T",
                                      transition_matrix_smoothing_alpha=0., seed=17, ai_full_to_weak_mode="none",
                                      transition_matrix_source="round0")
            np.testing.assert_array_equal(np.flatnonzero(allocation == 3), np.sort(initial))
            if len(hook.calls) != 1:
                raise ValueError("Actual loader did not use the new split exactly once")
            engine.write_run_manifest(args, y, "VLM-Weak", .02, str(initial_path))
            manifest = json.loads((temporary / "run_manifest.json").read_text())
            if (manifest["validation_split"]["protocol"] != PROTOCOL
                    or manifest["round0_selection"]["human_full_count"] != len(initial)
                    or manifest["validation_split"]["validation_count"] != spec["val"]):
                raise ValueError("Runtime manifest contains incorrect split/R0 provenance")
        setattr(loader, function, previous_source)
        reports.append(dict(dataset=ds, percent=job["percent"], variant=variant,
                            pool_count=len(X), validation_count=len(X_val), initial_count=len(initial), status="PASS"))
        print("ACTUAL_LOADER_R0_T_MANIFEST_PASS", key, flush=True)
    if len(reports) != 18:
        raise ValueError("Expected 18 CPU integration checks")
    report = dict(status="PASS", cli_configurations=54, loader_R0_T_manifest_checks=18,
                  image_decoding="not exercised; source arrays replaced by source-row identifiers",
                  main_training="not exercised on login node", gpu_jobs_submitted=0, checks=reports)
    (CONTROL / "cpu_integration_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("ALL_54_CLI_AND_18_LOADER_R0_T_MANIFEST_CHECKS_PASS", flush=True)


if __name__ == "__main__":
    main()
