"""Run one configuration's independent VCR fits on four GPUs.

The original training function and batch size are reused unchanged. The parent
replays model initialization and the validation-iterator RNG draws to preserve
the original sequential stream. Every worker checks the predicted terminal RNG
state. A mismatch fails before any acquisition decision is committed.
"""

import concurrent.futures
import copy
import ctypes
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import random
import struct
import sys
import time


def digest(value):
    import numpy as np
    output = hashlib.sha256()

    def visit(item):
        if isinstance(item, dict):
            output.update(b"dict" + struct.pack("!Q", len(item)))
            for key in sorted(item, key=repr):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            output.update(type(item).__name__.encode() + struct.pack("!Q", len(item)))
            for child in item:
                visit(child)
        elif isinstance(item, np.ndarray):
            output.update(b"array")
            visit(item.dtype.str)
            visit(item.shape)
            visit(item.tobytes())
        elif isinstance(item, np.generic):
            visit(item.item())
        elif isinstance(item, bytes):
            output.update(b"bytes" + struct.pack("!Q", len(item)) + item)
        elif isinstance(item, str):
            output.update(b"string")
            visit(item.encode())
        elif item is None:
            output.update(b"none")
        elif isinstance(item, bool):
            output.update(b"true" if item else b"false")
        elif isinstance(item, int):
            output.update(b"integer")
            visit(str(item))
        elif isinstance(item, float):
            output.update(b"float" + struct.pack("!d", item))
        else:
            raise TypeError(f"Unsupported reproducibility fingerprint type: {type(item)}")

    visit(value)
    return output.hexdigest()


def capture_rng(device):
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().numpy().tobytes(),
            "torch_cuda": torch.cuda.get_rng_state(device).cpu().numpy().tobytes() if str(device).startswith("cuda") else None}


def restore_rng(state, device):
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(torch.from_numpy(np.frombuffer(state["torch_cpu"], dtype=np.uint8).copy()))
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state(torch.from_numpy(np.frombuffer(state["torch_cuda"], dtype=np.uint8).copy()), device)


def heads_digest(model):
    return digest({name: value.detach().cpu().numpy().tobytes() for name, value in model.state_dict().items()
                   if name.startswith(("head_weak.", "head_full."))})


def weights_digest(model):
    return digest({name: value.detach().cpu().contiguous().numpy().tobytes()
                   for name, value in model.state_dict().items()})


def assert_no_stochastic_layers(model):
    for module in model.modules():
        if getattr(module, "p", 0) or getattr(module, "drop_prob", 0):
            raise ValueError("This faithful RNG replay requires zero model dropout/stochastic depth")


class SharedArray:
    """Read-only anonymous RAM file; no persistent dataset copies or /dev/shm quota."""
    def __init__(self, array, name):
        import numpy as np
        if hasattr(os, "memfd_create"):
            self.fd = os.memfd_create(name, os.MFD_CLOEXEC)
        else:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.memfd_create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
            libc.memfd_create.restype = ctypes.c_int
            self.fd = libc.memfd_create(name.encode(), 1)
            if self.fd < 0:
                raise OSError(ctypes.get_errno(), "Anonymous shared RAM allocation failed")
        os.ftruncate(self.fd, array.nbytes)
        self.spec = {"path": f"/proc/{os.getpid()}/fd/{self.fd}", "shape": array.shape, "dtype": array.dtype.str}
        mapped = np.memmap(self.spec["path"], mode="r+", dtype=array.dtype, shape=array.shape)
        mapped[:] = array
        mapped.flush()
        mapped._mmap.close()

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


_WORKER = {}


def worker_initialize(slot, selector, affinity, shared, labels, options, model_spec, control, cpu_test):
    os.sched_setaffinity(0, set(affinity))
    # ProcessPool uses spawn to isolate CUDA contexts. The original Linux
    # trainer's DataLoader workers use fork: retain that behavior so image RAM
    # stays shared and worker startup does not copy the complete dataset.
    multiprocessing.set_start_method("fork", force=True)
    if not cpu_test:
        os.environ["CUDA_VISIBLE_DEVICES"] = selector
    log = Path(control) / f"vcr_gpu{slot}.log"
    stream = log.open("a", buffering=1)
    os.dup2(stream.fileno(), 1)
    os.dup2(stream.fileno(), 2)
    import numpy as np
    import torch
    from loader import set_test_loader
    from utils import set_reproductibility
    torch.set_num_threads(options["torch_num_threads"])
    set_reproductibility(options["seed"])
    device = "cpu" if cpu_test else "cuda:0"
    if not cpu_test:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("A VCR worker must see exactly its assigned GPU")
        torch.cuda.set_device(0)
    arrays = {name: np.memmap(spec["path"], mode="r", dtype=spec["dtype"], shape=tuple(spec["shape"]))
              for name, spec in shared.items()}
    val_loader = set_test_loader(arrays["val"], labels["val"], image_size=options["image_size"],
                                 batch_size=options["batch_size"], num_workers=options["num_workers"])
    _WORKER.update(X_train=arrays["train"], y_train=labels["train"], val_loader=val_loader,
                   options=options, model_spec=model_spec, device=device, stream=stream)
    print("VCR_WORKER_READY", slot, device, torch.__version__, flush=True)


def make_model(spec):
    if spec["model_backbone"] == "test_tiny":
        from test_parallel_vcr import TinyModel
        return TinyModel(spec["num_classes"], spec["num_super_classes"], spec["image_size"])
    from model import set_model
    return set_model(spec["model_backbone"], spec["num_classes"], spec["num_super_classes"])


def worker_fit(task):
    import torch
    from train_nn import train
    state = _WORKER
    options = {key: value for key, value in state["options"].items() if key != "torch_num_threads"}
    restore_rng(task["rng_before"], state["device"])
    started = time.monotonic()
    model = make_model(state["model_spec"])
    if heads_digest(model) != task["initial_heads_digest"]:
        raise RuntimeError("Parallel initialization differs from the original serial initialization")
    assert_no_stochastic_layers(model)
    model = model.to(state["device"])
    fitted, accuracy, _ = train(X_train=state["X_train"], y_train=state["y_train"],
                                annotation_type=task["annotation_type"], val_loader=state["val_loader"],
                                model=model, device=state["device"], **options)
    observed = capture_rng(state["device"])
    if digest(observed) != digest(task["rng_after"]):
        mismatched = [key for key in observed if digest(observed[key]) != digest(task["rng_after"][key])]
        raise RuntimeError(f"Unaccounted RNG consumption in VCR training: {mismatched}")
    result = {"task_id": task["task_id"], "kind": task["kind"], "trial": task["trial"],
              "fold": task["fold"], "val_accuracy": float(accuracy), "rng_audit": "PASS",
              "seconds": time.monotonic() - started}
    if task.get("check_weights"):
        result["weights_digest"] = weights_digest(fitted)
    del fitted, model
    print("VCR_TASK_COMPLETE", json.dumps(result), flush=True)
    return result


def plan_tasks(model, annotation_type, num_epochs, device, trials=3, folds=5, check_weights=False):
    import numpy as np
    import torch
    from loader import ANNOTATION_AI_WEAK, ANNOTATION_AI_FULL, ANNOTATION_HUMAN_FULL
    specs = {"ai_weak": ANNOTATION_AI_WEAK, "ai_full": ANNOTATION_AI_FULL, "human_full": ANNOTATION_HUMAN_FULL}
    tasks, counts = [], {}
    for kind, annotation_value in specs.items():
        indices = np.arange(len(annotation_type))[annotation_type == annotation_value]
        counts[kind] = len(indices)
        if not len(indices):
            continue
        for trial in range(trials):
            shuffled = indices.copy()
            np.random.shuffle(shuffled)
            for fold in range(folds):
                selected = annotation_type.copy()
                drop_start = (fold + 1) * len(shuffled) // folds
                selected[shuffled[drop_start:]] = 0
                before = capture_rng(device)
                initialized = model.init()
                assert_no_stochastic_layers(initialized)
                initial_heads = heads_digest(initialized)
                del initialized
                # Each of the two training phases iterates an unseeded validation
                # loader once per epoch. Training loaders use their own Generator.
                for _ in range(2 * num_epochs):
                    torch.empty((), dtype=torch.int64).random_()
                tasks.append({"task_id": len(tasks), "kind": kind, "trial": trial, "fold": fold,
                              "annotation_type": selected, "rng_before": before, "rng_after": capture_rng(device),
                              "initial_heads_digest": initial_heads, "check_weights": check_weights})
    return {"tasks": tasks, "counts": counts, "rng_after": capture_rng(device), "trials": trials, "folds": folds}


def combine_scores(plan, results):
    import numpy as np
    from ISO import cal_improvement, WMA
    scores = {}
    for kind, count in plan["counts"].items():
        if not count:
            scores[kind] = 0.0
            continue
        accuracy = np.zeros((plan["trials"], plan["folds"]))
        for task in plan["tasks"]:
            if task["kind"] == kind:
                accuracy[task["trial"], task["fold"]] = results[str(task["task_id"])]["val_accuracy"]
        scores[kind] = WMA(cal_improvement(accuracy.mean(axis=0))) / (count / plan["folds"])
    positives = [value for value in scores.values() if value > 0]
    if not positives:
        return {kind: 1.0 for kind in scores}
    maximum = max(positives)
    return {kind: max(value, 0.0) / maximum for kind, value in scores.items()}


class ParallelVCR:
    def __init__(self, control, selectors, cpu_test=False, trials=3, folds=5, check_weights=False):
        self.control = Path(control)
        self.control.mkdir(parents=True, exist_ok=True)
        self.selectors, self.cpu_test = selectors, cpu_test
        self.trials, self.folds, self.check_weights = trials, folds, check_weights
        self.pools, self.shared, self.round = [], [], 1
        self.last_results = None

    def initialize(self, X_train, y_train, val_loader, options, model):
        import torch
        if self.pools:
            if digest(options) != self.options_digest:
                raise ValueError("VCR training options or correction matrices changed between rounds")
            return
        if options["num_workers"] < 1 or val_loader.generator is not None or val_loader.persistent_workers:
            raise ValueError("RNG equivalence requires the original worker-based training and ordinary validation loader")
        self.options_digest = digest(options)
        self.shared = [SharedArray(X_train, "icip4_vcr_train"), SharedArray(val_loader.dataset.X, "icip4_vcr_val")]
        shared = dict(zip(("train", "val"), (value.spec for value in self.shared)))
        labels = {"train": y_train, "val": val_loader.dataset.y}
        model_spec = {"model_backbone": model.model_backbone, "num_classes": model.num_classes,
                      "num_super_classes": model.num_super_classes, "image_size": options["image_size"]}
        worker_options = dict(options, torch_num_threads=torch.get_num_threads())
        cpus = sorted(os.sched_getaffinity(0))
        # Parent is bound to one original-size CPU share, workers use the full
        # allocation recorded by the entrypoint before that binding.
        allocated = json.loads(os.environ.get("ICIP4_ALLOCATED_CPUS", json.dumps(cpus)))
        context = multiprocessing.get_context("spawn")
        for slot, selector in enumerate(self.selectors):
            affinity = allocated[len(allocated) * slot // len(self.selectors):len(allocated) * (slot + 1) // len(self.selectors)]
            if not affinity:
                raise ValueError("Insufficient CPU affinity for the requested VCR worker count")
            pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=1, mp_context=context, initializer=worker_initialize,
                initargs=(slot, selector, affinity, shared, labels, worker_options, model_spec, str(self.control), self.cpu_test))
            self.pools.append(pool)

    def __call__(self, X_train, y_train, annotation_type, val_loader, model, num_classes, num_super_classes,
                 optimizer, lr, image_size, batch_size, num_workers, num_epochs, device,
                 transition_matrix_weak=None, transition_matrix_full=None, include_ai_full_in_weak=False,
                 transition_matrix_ai_full_weak=None, seed=42):
        import torch
        options = dict(num_classes=num_classes, num_super_classes=num_super_classes, optimizer=optimizer,
                       lr=lr, image_size=image_size, batch_size=batch_size, num_workers=num_workers,
                       num_epochs=num_epochs, transition_matrix_weak=transition_matrix_weak,
                       transition_matrix_full=transition_matrix_full, include_ai_full_in_weak=include_ai_full_in_weak,
                       transition_matrix_ai_full_weak=transition_matrix_ai_full_weak, seed=seed)
        self.initialize(X_train, y_train, val_loader, options, model)
        started = time.monotonic()
        before = capture_rng(device)
        fingerprint = digest((annotation_type, options, before, self.trials, self.folds))
        folder = self.control / f"vcr_round{self.round}"
        folder.mkdir(exist_ok=True)
        task_path, results_path = folder / "task_plan.pt", folder / "results.json"
        if task_path.is_file():
            plan = torch.load(task_path, map_location="cpu", weights_only=False)
            if plan["fingerprint"] != fingerprint:
                raise ValueError("Cached VCR inputs or RNG stream differ from this resumed round")
        else:
            plan = plan_tasks(model, annotation_type, num_epochs, device, self.trials, self.folds, self.check_weights)
            plan["fingerprint"] = fingerprint
            temporary = task_path.with_suffix(".tmp")
            torch.save(plan, temporary)
            temporary.replace(task_path)
        restore_rng(plan["rng_after"], device)
        stored = json.loads(results_path.read_text()) if results_path.is_file() else {"fingerprint": fingerprint, "tasks": {}}
        if stored["fingerprint"] != fingerprint:
            raise ValueError("Cached VCR scores belong to a different task plan")
        results = stored["tasks"]
        pending = iter(task for task in plan["tasks"] if str(task["task_id"]) not in results)
        active = {}
        for slot, pool in enumerate(self.pools):
            task = next(pending, None)
            if task is not None:
                active[pool.submit(worker_fit, task)] = slot
        try:
            while active:
                ready, _ = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in ready:
                    slot = active.pop(future)
                    result = future.result()
                    results[str(result["task_id"])] = result
                    temporary = results_path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(stored, indent=2) + "\n")
                    temporary.replace(results_path)
                    print("PARALLEL_VCR_PROGRESS", self.round, len(results), "/", len(plan["tasks"]),
                          "gpu", slot, "val_acc", result["val_accuracy"], flush=True)
                    task = next(pending, None)
                    if task is not None:
                        active[self.pools[slot].submit(worker_fit, task)] = slot
        except BaseException:
            self.close(abort=True)
            raise
        finally:
            restore_rng(plan["rng_after"], device)
        self.last_results = results
        score = combine_scores(plan, results)
        print("PARALLEL_VCR_COMPLETE", self.round, "seconds", time.monotonic() - started, score, flush=True)
        return score

    def close(self, abort=False):
        for pool in self.pools:
            if abort:
                for process in (getattr(pool, "_processes", None) or {}).values():
                    process.terminate()
            pool.shutdown(wait=True, cancel_futures=True)
        self.pools = []
        for array in self.shared:
            array.close()
        self.shared = []
