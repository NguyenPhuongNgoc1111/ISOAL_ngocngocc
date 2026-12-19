"""CPU preflight of actual ISOAL parser/loader/R0/source/cost/checkpoint semantics."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile

SOURCE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).parent), str(SOURCE)]


def main():
    import numpy as np
    import torch
    import isoal_protocol as iso
    sys.path.insert(0, str(Path(__file__).parent))
    from prepare_jobs import verify
    from ours_no_t_matched import command_for
    import protocol as validation
    import arguments
    import loader
    import run as engine
    import resume_support
    from parallel_vcr import capture_rng
    project = Path.home() / "ICIP_4/src"
    os.chdir(project)
    control = project / iso.CONTROL_REL
    receipt = verify(control)
    if SOURCE != Path(receipt["source_snapshot"]):
        raise ValueError("Audit must execute from the production frozen snapshot")
    arguments.set_device = lambda args: args.device
    originals = {k: getattr(engine, k) for k in ("parse_option", "write_run_manifest", "query",
        "ROUND0_SAMPLES_PER_CLASS", "validate_round0_indices", "initial_aircraft", "download_dataset")}
    split_original = loader.split_val_per_class
    reports = []
    for job in receipt["jobs"]:
        for k, v in originals.items():
            setattr(engine, k, v)
        loader.split_val_per_class = split_original
        plan = json.loads(Path(job["plan_path"]).read_text())
        labels = {k: np.load(p, allow_pickle=False) for k, p in plan["source_labels"].items()}
        split = json.loads(Path(plan["split_plan_path"]).read_text())
        train, val = [np.load(split[k], allow_pickle=False) for k in ("train_indices", "validation_indices")]
        source_ids, test_ids = np.arange(6667), np.arange(3333)

        def human_arrays(**kwargs):
            if kwargs["use_vlm_labels"]:
                raise ValueError("VLM labels must be disabled")
            return (source_ids, labels["full"], labels["weak_gt"], labels["weak_gt"].copy(),
                    np.full(6667, -1, dtype=int), test_ids, test_ids % 100, test_ids % 30)

        loader.load_aircraft_train_test_as_numpy = human_arrays
        with tempfile.TemporaryDirectory(prefix="isoal2gpu_cpu_") as directory:
            plan = copy.deepcopy(plan)
            output = Path(directory)
            config = plan["variants"]["w_o_T"]
            config["output_dir"] = config["args"]["output_dir"] = str(output)
            hook = validation.install_validation(engine, plan, "w_o_T", iso.install_initialization)
            sys.argv = command_for(config["args"])[1:]
            args = engine.parse_option()
            if not (args.no_vlm_labels and args.no_ai_full and args.no_transition_matrix):
                raise ValueError("Incorrect ISOAL source/T switches")
            X, y, Xv, yv, Xt, yt = engine.download_dataset("aircraft", use_vlm_labels=False)
            np.testing.assert_array_equal(X, train)
            np.testing.assert_array_equal(Xv, val)
            np.testing.assert_array_equal(Xt, test_ids)
            for target in (y, yv):
                np.testing.assert_array_equal(target["weak_pred"], target["weak_gt"])
                assert np.all(target["full_pred"] == -1)
            initial = Path(plan["initial_path"])
            selected = engine.initial_aircraft(y["full"], None, 17, str(initial.parent), initial.name)
            if len(selected) != 700 or np.intersect1d(train[selected], val).size:
                raise ValueError("ISOAL R0 changed or leaked validation")
            weak_name, cost = engine.weak_annotation_configuration(args)
            if (weak_name, cost) != ("Human-Weak", .1):
                raise ValueError("Incorrect effective human annotation cost")
            allocation = engine.query(round=0, budget=100, cost_weak=cost, X_train=X, y_train=y,
                annotation_type=np.zeros(6267, dtype=int), val_loader=None, model=None,
                num_classes=100, num_super_classes=30, optimizer="adam", lr=3e-5,
                image_size=224, batch_size=32, num_workers=4, num_epochs=50, uncertainty="margin",
                device="cpu", round0_full_path=str(initial), transition_matrix_weak_path=str(output / "weak.npy"),
                transition_matrix_full_path=str(output / "full.npy"), use_transition_matrix=False,
                transition_matrix_smoothing_alpha=0., seed=17, ai_full_to_weak_mode="none", transition_matrix_source="round0")
            engine.write_run_manifest(args, y, weak_name, cost, str(initial))
            manifest = json.loads((output / "run_manifest.json").read_text())
            costs = manifest["annotation_costs"]
            assert len(hook.calls) == 1
            assert (costs["effective_weak_cost"], costs["vlm_weak"], costs["vlm_full"]) == (.1, None, None)
            checkpoint = dict(args=vars(args), round=1, annotation_type=allocation,
                parallel_vcr_rng_state=capture_rng("cpu"),
                transition_matrix_weak=None, transition_matrix_full=None, transition_matrix_ai_full_weak=None,
                val_acc=1., test_acc=2.)
            assert iso.checkpoint_row(checkpoint, plan, "w_o_T", 1)["human_full_count"] == 700
            # Exercise the real recovery helper with the new two-GPU backend ID.
            manifest["execution_backend"] = {"name": iso.BACKEND}
            (output / "run_manifest.json").write_text(json.dumps(manifest))
            checkpoints = output / "checkpoints"
            checkpoints.mkdir()
            torch.save(checkpoint, checkpoints / "round_1_best.pt")
            recovery_control = output / "recovery_control"
            recovery_control.mkdir()
            resume_support.checkpoint_row = iso.checkpoint_row
            recovery = resume_support.recover_completed_rounds(plan, "w_o_T", recovery_control)
            if recovery["completed_rounds"] != 1 or recovery["next_R"] != 1:
                raise ValueError("Two-GPU completed-round recovery failed")
            if not (checkpoints / "latest.pt").is_file() or not (output / "round_metrics.csv").is_file():
                raise ValueError("Recovery did not restore checkpoint/metrics")
        reports.append(dict(seed=job["training_seed"], pool=6267, validation=400, R0=700,
            weak_source="Human-Weak/ground truth", cost_human_weak=.1, gpus=2, status="PASS"))
        print("ISOAL_ACTUAL_CLI_LOADER_R0_COST_RESUME_PASS", reports[-1], flush=True)
    report = dict(status="PASS", checks=reports, GPU_jobs_submitted=0,
        image_decoding="not exercised; source arrays replaced by row identifiers")
    (control / "cpu_integration_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("ALL_3_ISOAL_CPU_INTEGRATION_CHECKS_PASS", flush=True)


if __name__ == "__main__":
    main()
