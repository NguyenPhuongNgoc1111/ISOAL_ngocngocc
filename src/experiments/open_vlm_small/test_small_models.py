"""Regression checks for the approved scope, scoring and resumable NumPy outputs."""
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "open_vlm")]
import numpy as np
import label_small_models as runner
import submit_small_models as manager


class SmallModelProtocolTest(unittest.TestCase):
    def test_checkpoint_scope_and_queue(self):
        expected = {"internvl3_5_4b": "OpenGVLab/InternVL3_5-4B",
                    "gemma4_e4b": "google/gemma-4-E4B-it",
                    "phi4_multimodal_5p6b": "microsoft/Phi-4-multimodal-instruct"}
        self.assertEqual({k: v["repo"] for k, v in runner.REGISTRY.items()}, expected)
        self.assertEqual(manager.elapsed_limit("c-batch", "cub200"), "06:00:00")
        for queue, dataset in (("b-batch", "cub200"), ("c-batch", "mammal")):
            with self.assertRaises(ValueError):
                manager.elapsed_limit(queue, dataset)

    def test_original_scoring_and_resume_are_preserved(self):
        def functions(path):
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)}
        original = functions(HERE.parent / "open_vlm/label_open_models.py")
        current = functions(HERE / "label_small_models.py")
        for name in ("atomic_json", "atomic_npy", "restore_arrays", "summarize"):
            self.assertEqual(current[name], original[name], name)

    def test_invalid_and_pending_labels_are_scored_differently(self):
        names = {"full": ["class A", "class B"], "weak": ["group A", "group B"]}
        rows = [{"full_gt_id": 0, "weak_gt_id": 0}] * 3
        arrays = {"full": np.array(["class A", -1, None], dtype=object),
                  "weak": np.array(["group B", "group A", None], dtype=object)}
        scores = runner.summarize(arrays, rows, names)
        self.assertEqual((scores["full"]["total"], scores["full"]["available"], scores["full"]["correct"]), (2, 1, 1))
        self.assertEqual(scores["full"]["accuracy_overall_percent"], 50)
        self.assertEqual(scores["weak"]["accuracy_overall_percent"], 50)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, filename in runner.LABEL_FILES["cub200"].items():
                runner.atomic_npy(root / filename, arrays[kind])
            restored = runner.restore_arrays(root, "cub200", 3, names)
            self.assertEqual(runner.summarize(restored, rows, names), scores)
            self.assertTrue(all(path.suffix == ".npy" for path in root.iterdir()))

    def test_phi_uses_image_only_native_prompt(self):
        from small_model_adapters import Adapter
        instance = Adapter.__new__(Adapter)
        instance.delegate = None
        class Processor:
            def __call__(self, **kwargs):
                return kwargs
        instance.processor = Processor()
        image = object()
        result = instance.inputs(image, "same classification prompt")
        self.assertIs(result["images"], image)
        self.assertEqual(result["text"], "<|user|><|image_1|>same classification prompt<|end|><|assistant|>")
        self.assertEqual(result["return_tensors"], "pt")

    def test_nested_adapter_weight_link_resolves_to_verified_blob(self):
        import stage_small_models as stage
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "repo/snapshots/pinned"
            snapshot.mkdir(parents=True)
            blob = root / "repo/blobs/verified_hash"
            blob.parent.mkdir()
            blob.write_bytes(b"verified weights")
            link = snapshot / "vision-lora/adapter_model.safetensors"
            link.parent.mkdir()
            link.symlink_to(os.path.relpath(blob, snapshot))
            self.assertFalse(link.exists())
            record = {"snapshot": str(snapshot), "shards": [{"filename": "vision-lora/adapter_model.safetensors",
                      "size": blob.stat().st_size, "sha256": blob.name}]}
            (root / "test_weights_ready.json").write_text(json.dumps(record))
            with patch.object(stage.downloader, "CONTROL", root):
                stage.verify_snapshot_links("test")
                stage.verify_snapshot_links("test")
            self.assertEqual(link.resolve(), blob.resolve())
            self.assertEqual(link.read_bytes(), b"verified weights")


if __name__ == "__main__":
    unittest.main(verbosity=2)
