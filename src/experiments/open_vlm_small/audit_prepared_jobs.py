"""Independently validate all three prepared CUB200 jobs before submission."""
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


def main():
    source = Path(__file__).resolve().parents[2]
    control = source / "result/open_vlm/control/small_models_cub200_seed17"
    registry = json.loads(Path(__file__).with_name("small_models.json").read_text())
    plans = json.loads((control / "prepared_plan.json").read_text())["jobs"]
    assert len(plans) == 3
    assert {p["key"] for p in plans} == {f"{model}/cub200" for model in registry}
    reference = json.loads((source / "result/open_vlm/control/open_models_seed17/internvl3_5_8b/cub200/seed17/preflight.json").read_text())["protocol"]
    reports = []
    for plan in plans:
        key = plan["key"].split("/")[0]
        spec = registry[key]
        script = Path(plan["script"])
        text = script.read_text()
        assert hashlib.sha256(script.read_bytes()).hexdigest() == plan["script_sha256"]
        assert "#PJM -L rscgrp=c-batch\n" in text
        assert "#PJM -L gpu=1\n" in text
        assert "#PJM -L elapse=06:00:00\n" in text
        assert plan["images"] == 5994 and plan["requests"] == 11988
        assert plan["full_classes"] == 200 and plan["weak_classes"] == 70
        assert plan["seed"] == 17 and plan["dtype"] == "bfloat16"
        command = shlex.split(next(line[5:] for line in text.splitlines() if line.startswith("exec ")))
        assert command[command.index("--model") + 1] == key
        assert command[command.index("--dataset") + 1] == "cub200"
        assert command[command.index("--seed") + 1] == "17"
        assert Path(command[2]).parent == Path(plan["code_snapshot"])
        preflight = json.loads((script.parent / "preflight.json").read_text())
        protocol = preflight["protocol"]
        for field in ("dataset", "samples", "seed", "dtype", "quantization", "max_new_tokens",
                      "do_sample", "batch_size", "separate_full_weak_requests", "data_evidence",
                      "image_preprocessing", "class_names", "prompts", "label_files", "pending_label", "invalid_label"):
            assert protocol[field] == reference[field], (key, field)
        assert protocol["model"] == spec["repo"] and protocol["revision"] == spec["revision"]
        assert preflight["architecture_check"]["actual_checkpoint"] == spec["repo"]
        for kind in ("full", "weak"):
            inputs = preflight["inputs"][kind]
            assert inputs["actual_checkpoint"] == spec["repo"]
            assert any("pixel" in name or "image" in name for name in inputs["input_shapes"])
            assert inputs["input_tokens"] > 0
        staged = json.loads((control / f"{key}_weights_ready.json").read_text())
        assert staged["complete"] and staged["shards"] == spec["shards"]
        for filename, digest in plan["source_sha256"].items():
            assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == digest
        subprocess.run(["sha256sum", "--status", "-c", str(script.parent / "inputs.sha256")], check=True)
        subprocess.run(["bash", "-n", str(script)], check=True)
        output = Path(plan["output"])
        assert output == source / "result/open_vlm" / key / "cub200/seed17"
        assert not output.exists() or not any(output.iterdir())
        reports.append({"model": spec["repo"], "script": str(script), "images": 5994,
                        "architecture": preflight["architecture_check"], "status": "PASS"})
    audit = {"status": "PASS", "compared_to_original_cub200_protocol": True, "jobs": reports,
             "checked_at": datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()}
    (control / "independent_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
