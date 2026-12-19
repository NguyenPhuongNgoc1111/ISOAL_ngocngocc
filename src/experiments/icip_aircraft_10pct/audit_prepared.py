"""CPU audit of the actual frozen parser, loader, R0, weak matrix and resume checks."""
import copy
import json
from pathlib import Path
import sys
import tempfile

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(SOURCE),
    str(SOURCE / "experiments/validation_5pct"), str(SOURCE / "experiments/parallel_vcr"),
    str(SOURCE / "experiments/transition_diagnostics")]


def main():
    import numpy as np
    import icip_protocol as ic
    from prepare_jobs import verify
    from ours_no_t_matched import command_for
    import arguments
    import loader
    import protocol as validation
    import run as engine
    control = Path.home() / "ICIP_4/src" / ic.CONTROL_REL
    receipt = verify(control)
    if Path(receipt["source_snapshot"]) != SOURCE:
        raise ValueError("Audit must use the frozen production source")
    arguments.set_device = lambda args: args.device
    originals = {key: getattr(engine, key) for key in ("parse_option", "write_run_manifest", "query",
        "ROUND0_SAMPLES_PER_CLASS", "validate_round0_indices", "initial_aircraft")}
    original_split = loader.split_val_per_class
    original_loader = loader.load_aircraft_train_test_as_numpy
    reports = []
    for job in receipt["jobs"]:
        for key, value in originals.items():
            setattr(engine, key, value)
        loader.split_val_per_class = original_split
        original_plan = json.loads(Path(job["plan_path"]).read_text())
        labels = {k: np.load(p, allow_pickle=False) for k, p in original_plan["source_labels"].items()}
        split = json.loads(Path(original_plan["split_plan_path"]).read_text())
        train = np.load(split["train_indices"], allow_pickle=False)
        val = np.load(split["validation_indices"], allow_pickle=False)
        source_ids = np.arange(6667)
        test_ids = np.arange(3333)

        def arrays(**kwargs):
            if not kwargs["use_vlm_labels"]:
                raise ValueError("VLM-Weak was unexpectedly disabled")
            return (source_ids, labels["full"], labels["weak_gt"], labels["weak_pred"],
                    labels["full_pred"], test_ids, test_ids % 100, test_ids % 30)

        loader.load_aircraft_train_test_as_numpy = arrays
        with tempfile.TemporaryDirectory(prefix="icip_aircraft_cpu_") as directory:
            output = Path(directory)
            plan = copy.deepcopy(original_plan)
            variant = job["variant"]
            plan["variants"][variant]["args"]["output_dir"] = str(output)
            plan["variants"][variant]["output_dir"] = str(output)
            hook = validation.install_validation(engine, plan, variant, ic.install_initialization)
            sys.argv = command_for(plan["variants"][variant]["args"])[1:]
            args = engine.parse_option()
            if not args.no_ai_full or args.no_vlm_labels:
                raise ValueError("Incorrect annotation sources")
            X, y, Xv, yv, Xt, yt = engine.download_dataset("aircraft", use_vlm_labels=True)
            np.testing.assert_array_equal(X, train)
            np.testing.assert_array_equal(Xv, val)
            np.testing.assert_array_equal(Xt, test_ids)
            # Apply the exact masking performed by the pinned run.main after loading.
            y["full_pred"] = np.full_like(y["full_pred"], -1)
            yv["full_pred"] = np.full_like(yv["full_pred"], -1)
            initial_path = Path(plan["initial_path"])
            indices = engine.initial_aircraft(y["full"], None, 17, str(initial_path.parent), initial_path.name)
            if len(indices) != 700 or np.intersect1d(train[indices], val).size:
                raise ValueError("R0 differs or overlaps validation")
            weak_path, full_path = output / "weak.npy", output / "full.npy"
            allocation = engine.query(round=0, budget=100, cost_weak=.02, X_train=X, y_train=y,
                annotation_type=np.zeros(6267, dtype=int), val_loader=None, model=None,
                num_classes=100, num_super_classes=30, optimizer="adam", lr=3e-5,
                image_size=224, batch_size=32, num_workers=4, num_epochs=50, uncertainty="margin",
                device="cpu", round0_full_path=str(initial_path),
                transition_matrix_weak_path=str(weak_path), transition_matrix_full_path=str(full_path),
                use_transition_matrix=variant == "w_T", transition_matrix_smoothing_alpha=0.,
                seed=17, ai_full_to_weak_mode="none", transition_matrix_source="round0")
            engine.write_run_manifest(args, y, "VLM-Weak", .02, str(initial_path))
            manifest = json.loads((output / "run_manifest.json").read_text())
            if len(hook.calls) != 1 or manifest["annotation_costs"]["vlm_full"] is not None:
                raise ValueError("Manifest or loader verification failed")
            checkpoint = dict(args=vars(args), round=1, annotation_type=allocation,
                parallel_vcr_rng_state=dict.fromkeys(("python", "numpy", "torch_cpu", "torch_cuda")),
                transition_matrix_weak=np.load(weak_path) if weak_path.exists() else None,
                transition_matrix_full=None, transition_matrix_ai_full_weak=None, val_acc=1., test_acc=2.)
            row = ic.checkpoint_row(checkpoint, plan, variant, 1)
            if row["human_full_count"] != 700 or row["vlm_full_count"]:
                raise ValueError("Resume checkpoint audit failed")
            bad = copy.deepcopy(checkpoint)
            bad["annotation_type"][0] = 2
            try:
                ic.checkpoint_row(bad, plan, variant, 1)
            except ValueError:
                pass
            else:
                raise AssertionError("Forbidden VLM-Full checkpoint was accepted")
        reports.append(dict(seed=job["training_seed"], variant=variant, initial=700,
            pool=6267, validation=400, T_weak=variant == "w_T", T_full=False, status="PASS"))
        print("ICIP_ACTUAL_CLI_LOADER_R0_T_RESUME_PASS", reports[-1], flush=True)
    loader.load_aircraft_train_test_as_numpy = original_loader
    report = dict(status="PASS", checks=reports, GPU_jobs_submitted=0,
        image_decoding="not exercised; source arrays replaced with row identifiers",
        main_training="not exercised on login node")
    (control / "cpu_integration_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("ALL_6_ICIP_CPU_INTEGRATION_CHECKS_PASS", flush=True)


if __name__ == "__main__":
    main()
