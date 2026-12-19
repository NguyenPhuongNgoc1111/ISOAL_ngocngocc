"""Audit real parser, source-row alignment, R0, both matrices, cost manifest and resume."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    project = Path(__file__).resolve().parents[2]
    control = project / "result/B_100/control/validation_5pct_seed42/ours_aircraft_10pct_cost_1_100_seed012_60h_uchida"
    receipt = json.loads((control / "submission_receipt.json").read_text())
    source = Path(receipt["source_snapshot"])
    sys.path[:0] = [str(source / "experiments/ours_aircraft_cost100_uchida"), str(source)]
    import cost100_protocol as cp
    from prepare_jobs import verify
    # The prepare module must use the live project only to locate its receipt.
    import prepare_jobs
    prepare_jobs.PROJECT = project
    verify()
    import arguments
    import loader
    import run as engine
    import numpy as np
    import torch
    from round0_fraction_sweep_protocol import install_fraction_initialization
    from ours_no_t_matched import command_for
    from parallel_vcr import capture_rng
    from resume_support import recover_completed_rounds
    arguments.set_device = lambda args: args.device
    original = {key:getattr(engine, key) for key in
        ("parse_option", "write_run_manifest", "query", "ROUND0_SAMPLES_PER_CLASS",
         "validate_round0_indices", "initial_aircraft")}
    native_loader, split_function = loader.load_aircraft_train_test_as_numpy, loader.split_val_per_class
    checked = []
    os.chdir(project)
    for job in receipt["jobs"]:
        plan = json.loads(Path(job["plan_path"]).read_text())
        reference = cp.verify_plan(plan)
        sys.argv = command_for(job["args"])[1:]
        assert vars(original["parse_option"]()) == job["args"]
        # Exercise the production entrypoint's cost-specific verifier as well.
        env = dict(os.environ, ROUND0_FRACTION_PLAN=job["plan_path"], ROUND0_FRACTION_VARIANT="w_T")
        subprocess.run([sys.executable, str(source / "experiments/ours_aircraft_cost100_uchida/train.py"), "--preflight"], env=env, check=True)
        rejected = 0
        for field, value in [("cost_weak", .05), ("batch_size", 64), ("num_rounds", 5),
                             ("seed", (job["training_seed"] + 1) % 3), ("no_transition_matrix", True),
                             ("no_ai_full", True), ("transition_matrix_smoothing_alpha", .1)]:
            wrong = copy.deepcopy(plan)
            wrong["variants"]["w_T"]["args"][field] = value
            try:
                cp.verify_plan(wrong)
            except ValueError:
                rejected += 1
            else:
                raise AssertionError("An altered setting was accepted: " + field)
        labels = {k:np.load(path, allow_pickle=False) for k,path in plan["source_labels"].items()}
        split = json.loads(Path(plan["split_plan_path"]).read_text())
        train, val = np.load(split["train_indices"]), np.load(split["validation_indices"])
        source_ids, test_ids = np.arange(6667), np.arange(3333)

        def source_arrays(**kwargs):
            assert kwargs["use_vlm_labels"] is True
            return (source_ids, labels["full"], labels["weak_gt"], labels["weak_pred"],
                    labels["full_pred"], test_ids, test_ids % 100, test_ids % 30)

        try:
            for name,value in original.items():
                setattr(engine, name, value)
            loader.load_aircraft_train_test_as_numpy = source_arrays
            with tempfile.TemporaryDirectory(prefix="aircraft_cost100_cpu_") as tmp:
                output = Path(tmp)
                synthetic = copy.deepcopy(plan)
                args_dict = synthetic["variants"]["w_T"]["args"]
                args_dict["output_dir"] = str(output)
                synthetic["variants"]["w_T"]["output_dir"] = str(output)
                hook = cp.validation.install_validation(engine, synthetic, "w_T", install_fraction_initialization)
                sys.argv = command_for(args_dict)[1:]
                args = engine.parse_option()
                X,y,Xv,yv,Xt,yt = engine.download_dataset("aircraft", use_vlm_labels=True)
                np.testing.assert_array_equal(X, train)
                np.testing.assert_array_equal(Xv, val)
                np.testing.assert_array_equal(Xt, test_ids)
                for kind in labels:
                    np.testing.assert_array_equal(y[kind], labels[kind][train])
                    np.testing.assert_array_equal(yv[kind], labels[kind][val])
                initial_path = Path(plan["initial_path"])
                initial = engine.initial_aircraft(y["full"], None, 17, str(initial_path.parent), initial_path.name)
                assert len(initial) == 700 and len(hook.calls) == 1
                allocation = engine.query(round=0, budget=100, cost_weak=.01, X_train=X, y_train=y,
                    annotation_type=np.zeros(6267,dtype=int), val_loader=None, model=None,
                    num_classes=100,num_super_classes=30, optimizer="adam",lr=3e-5,image_size=224,
                    batch_size=32,num_workers=4,num_epochs=50,uncertainty="margin",device="cpu",
                    round0_full_path=str(initial_path), transition_matrix_weak_path=str(output/"weak.npy"),
                    transition_matrix_full_path=str(output/"full.npy"), use_transition_matrix=True,
                    transition_matrix_smoothing_alpha=0.,seed=17, ai_full_to_weak_mode="none",
                    transition_matrix_source="round0")
                np.testing.assert_array_equal(np.flatnonzero(allocation==3),np.sort(initial))
                engine.write_run_manifest(args,y,"VLM-Weak",.01,str(initial_path))
                manifest_path=output/"run_manifest.json"
                manifest=json.loads(manifest_path.read_text())
                for kind in ("vlm_weak","vlm_full"):
                    assert manifest["annotation_costs"][kind] == .01
                assert manifest["annotation_costs"]["human_full"] == 1
                assert manifest["validation_split"]["validation_count"] == 400
                manifest["execution_backend"]={"name":"parallel_vcr_4gpu_v1"}
                manifest_path.write_text(json.dumps(manifest))
                checkpoints=output/"checkpoints"
                checkpoints.mkdir()
                checkpoint=dict(round=1,args=copy.deepcopy(args_dict),annotation_type=allocation,
                    parallel_vcr_rng_state=capture_rng("cpu"),val_acc=20.,test_acc=21.,
                    transition_matrix_weak=np.load(plan["matrices"]["weak"]["path"]),
                    transition_matrix_full=np.load(plan["matrices"]["full"]["path"]))
                torch.save(checkpoint,checkpoints/"round_1_best.pt")
                (output/"round_metrics.csv").write_text("interrupted metrics")
                recovered=recover_completed_rounds(synthetic,"w_T",output/"recovery_control")
                assert recovered["completed_rounds"]==1 and recovered["next_R"]==1
                restored=torch.load(checkpoints/"latest.pt",map_location="cpu",weights_only=False)
                assert restored["args"]["cost_weak"]==.01
                assert "parallel_vcr_rng_state" in restored
        finally:
            loader.load_aircraft_train_test_as_numpy=native_loader
            loader.split_val_per_class=split_function
            for name,value in original.items():setattr(engine,name,value)
        checked.append(dict(seed=job["training_seed"],status="PASS",rejected_setting_changes=rejected,
            argument_changes_vs_cost20=["cost_weak","output_dir"],R0=700,validation=400,
            VLM_weak_cost=.01,VLM_full_cost=.01,T_full_and_T_weak_unchanged=True,
            resume_preserves_cost_and_RNG=True))
        print("UCHIDA_COST100_AIRCRAFT_CPU_INTEGRATION_PASS",job["training_seed"],flush=True)
    report=dict(status="PASS",source_snapshot=receipt["source_snapshot"],cli_checks=3,
        entrypoint_preflight_checks=3,loader_R0_T_manifest_resume_checks=3,
        rejected_setting_changes=sum(x["rejected_setting_changes"] for x in checked),checks=checked,
        scientific_training_performed=False,image_decoding="synthetic row identifiers; actual metadata and labels",
        unchanged_core_and_parallel_backend=True,automatic_resubmission=False)
    (control/"cpu_integration_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
