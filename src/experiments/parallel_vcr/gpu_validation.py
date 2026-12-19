"""Gate production on serial/four-GPU agreement using the original trainer."""

import argparse
import contextlib
import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cpus = sorted(os.sched_getaffinity(0))
    os.environ["ICIP4_ALLOCATED_CPUS"] = json.dumps(cpus)
    os.sched_setaffinity(0, set(cpus[:max(1, len(cpus) // 4)]))
    source = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(Path(__file__).parent), str(source)]
    import torch
    import ISO
    from parallel_vcr import ParallelVCR, capture_rng, combine_scores, digest, plan_tasks, restore_rng, weights_digest
    from test_parallel_vcr import toy_inputs
    from utils import set_reproductibility
    from model import set_model
    selectors = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",") if x]
    if torch.cuda.device_count() != 4 or len(selectors) != 4:
        raise RuntimeError("GPU validation needs four allocated GPUs")
    started = time.monotonic()
    report = {"torch": torch.__version__, "cuda": torch.version.cuda,
              "gpus": [torch.cuda.get_device_name(i) for i in range(4)], "checks": []}
    original_train = ISO.train
    trace = args.output.with_suffix(".log")

    with trace.open("a", buffering=1) as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        for with_t in (False, True):
            set_reproductibility(0)
            inputs = toy_inputs(device="cuda:0", with_t=with_t)
            inputs["model"] = inputs["model"].to("cuda:0")
            initial = capture_rng("cuda:0")
            recorded = []

            def record(*values, **kwargs):
                model, score, history = original_train(*values, **kwargs)
                recorded.append((float(score), weights_digest(model)))
                return model, score, history

            ISO.train = record
            try:
                expected = ISO.get_expected_improvement(**inputs)
            finally:
                ISO.train = original_train
            expected_rng = capture_rng("cuda:0")
            restore_rng(initial, "cuda:0")
            with tempfile.TemporaryDirectory(prefix="tiny_vcr_", dir=args.output.parent) as directory:
                backend = ParallelVCR(directory, selectors, check_weights=True)
                try:
                    actual = backend(**inputs)
                    assert actual == expected
                    assert digest(capture_rng("cuda:0")) == digest(expected_rng)
                    for index, (score, weights) in enumerate(recorded):
                        observed = backend.last_results[str(index)]
                        assert observed["val_accuracy"] == score
                        assert observed["weights_digest"] == weights
                finally:
                    backend.close()
            report["checks"].append({"case": "forward_correction" if with_t else "cross_entropy",
                                      "fits": 45, "scores_exact": True, "weights_exact": True, "RNG_exact": True})

        # Validate the actual ViT-B/16 initialization, dropout assumptions and
        # CUDA kernels on a short six-fit workload before touching real data.
        set_reproductibility(0)
        inputs = toy_inputs(device="cuda:0", with_t=True, image_size=224)
        inputs["model"] = set_model("vit_b_16", 3, 2).to("cuda:0")
        initial = capture_rng("cuda:0")
        planned = plan_tasks(inputs["model"], inputs["annotation_type"], 1, "cuda:0", trials=1, folds=2, check_weights=True)
        reference = {}
        for task in planned["tasks"]:
            restore_rng(task["rng_before"], "cuda:0")
            model = inputs["model"].init().to("cuda:0")
            options = {key: value for key, value in inputs.items() if key not in ("model", "annotation_type")}
            fitted, score, _ = original_train(model=model, annotation_type=task["annotation_type"], **options)
            assert digest(capture_rng("cuda:0")) == digest(task["rng_after"])
            reference[str(task["task_id"])] = {"val_accuracy": float(score), "weights_digest": weights_digest(fitted)}
            del fitted, model
        expected_scores = combine_scores(planned, reference)
        restore_rng(initial, "cuda:0")
        with tempfile.TemporaryDirectory(prefix="vit_vcr_", dir=args.output.parent) as directory:
            backend = ParallelVCR(directory, selectors, trials=1, folds=2, check_weights=True)
            try:
                assert backend(**inputs) == expected_scores
                assert digest(capture_rng("cuda:0")) == digest(planned["rng_after"])
                for key, value in reference.items():
                    assert backend.last_results[key]["val_accuracy"] == value["val_accuracy"]
                    assert backend.last_results[key]["weights_digest"] == value["weights_digest"]
            finally:
                backend.close()
        report["checks"].append({"case": "actual_vit_b_16", "fits": 6, "scores_exact": True,
                                  "weights_exact": True, "RNG_exact": True})
    report.update(status="PASS", seconds=time.monotonic() - started,
                  checked_at=datetime.datetime.now().astimezone().isoformat())
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.output)
    print("FOUR_GPU_VALIDATION_PASS " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
