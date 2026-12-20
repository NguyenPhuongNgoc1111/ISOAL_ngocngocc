"""Split the frozen ISO query just before candidate selection."""

import ast
from contextlib import contextmanager
from pathlib import Path

ARRAYS = ("norm_features", "uncetainties_full", "uncetainties_weak")
VALUES = (*ARRAYS, "expected_improvement")


def selection_query_source(path):
    path = Path(path)
    tree = ast.parse(path.read_text(), filename=str(path))
    query, = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "query"]
    round_check, = [node for node in query.body if isinstance(node, ast.If)
                    and ast.unparse(node.test) == "round == 0"]
    body = round_check.orelse
    boundary, = [index for index, node in enumerate(body) if isinstance(node, ast.Assign)
                 and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id == "norm_features_tensor"]
    previous = body[boundary - 1] if boundary else None
    if (not isinstance(previous, ast.Assign) or len(previous.targets) != 1
            or ast.unparse(previous.targets[0]) != "expected_improvement"
            or not isinstance(previous.value, ast.Call)
            or ast.unparse(previous.value.func) != "get_expected_improvement"):
        raise ValueError("Frozen query no longer places selection immediately after VCR")

    fields = ", ".join(VALUES)
    restore, split = ast.parse(
        "saved_selection = (_icip_selection.load(round, budget, cost_weak, annotation_type, y_train, device)"
        " if _icip_selection is not None else None)\n"
        "if saved_selection is None:\n"
        "    if _icip_selection is not None:\n"
        f"        _icip_selection.save(round, budget, cost_weak, annotation_type, y_train, device, {fields})\n"
        "else:\n"
        "    model.eval()\n"
        f"    {fields} = saved_selection\n"
    ).body
    split.body[:0] = body[:boundary]
    round_check.orelse = [restore, split, *body[boundary:]]
    return compile(ast.fix_missing_locations(ast.Module(body=[query], type_ignores=[])),
                   str(path), "exec")


def install_selection_query(iso):
    iso._icip_selection = None
    exec(selection_query_source(iso.__file__), vars(iso))


@contextmanager
def use_selection_handoff(iso, handoff):
    previous = iso._icip_selection
    iso._icip_selection = handoff
    try:
        yield
    finally:
        iso._icip_selection = previous


def write_checkpoint(payload, path):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def read_selection(path, identity, count):
    import torch

    value = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if value["identity"] != identity or value["version"] != 1:
        raise ValueError("Saved VCR inputs belong to a different round, experiment or parent checkpoint")
    features = value[ARRAYS[0]]
    if features.ndim != 2 or features.shape[0] != count or features.dtype != torch.float32:
        raise ValueError("Saved VCR feature array does not match the train pool")
    if any(value[name].shape != (count,) or not value[name].is_floating_point() for name in ARRAYS[1:]):
        raise ValueError("Saved VCR uncertainty arrays do not match the train pool")
    if set(value["expected_improvement"]) != {"ai_weak", "ai_full", "human_full"}:
        raise ValueError("Saved VCR scores lack an annotation action")
    return value


class SelectionHandoff:
    def __init__(self, mode, path, identity, count, capture_rng, restore_rng, fingerprint, stop):
        self.mode = mode
        self.path = path
        self.identity = identity
        self.count = count
        self.capture_rng = capture_rng
        self.restore_rng = restore_rng
        self.fingerprint = fingerprint
        self.stop = stop

    def load(self, round_index, budget, cost, annotation_type, labels, device):
        if self.mode == "vcr":
            return None
        value = read_selection(self.path, self.identity, self.count)
        if value["query_sha256"] != self.fingerprint((round_index, budget, cost, annotation_type, labels)):
            raise ValueError("Saved VCR inputs use different labels, annotation types or budget")
        self.restore_rng(value["rng_state"], device)
        return (*(value[name].numpy() for name in ARRAYS), value["expected_improvement"])

    def save(self, round_index, budget, cost, annotation_type, labels, device, *data):
        import torch

        if self.mode != "vcr":
            raise RuntimeError("Only the VCR stage can prepare selection inputs")
        # Store tensors rather than NumPy pickle data so the training job can
        # memory-map the large feature array and retain its exact dtype.
        payload = {name: torch.from_numpy(array) for name, array in zip(ARRAYS, data)}
        payload.update(version=1, identity=self.identity, expected_improvement=data[-1],
                       query_sha256=self.fingerprint((round_index, budget, cost, annotation_type, labels)),
                       rng_state=self.capture_rng(device))
        write_checkpoint(payload, self.path)
        print("STAGED_VCR_INPUTS_READY", round_index, self.path, flush=True)
        raise self.stop("VCR scores and feature inputs are ready for one-GPU selection")
