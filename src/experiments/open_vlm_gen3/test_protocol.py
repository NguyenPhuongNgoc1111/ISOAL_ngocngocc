"""Check scoring, resume arrays, checkpoint scope and native request formats."""

import ast
from pathlib import Path
import tempfile
import unittest

import numpy as np

import label_models as runner
from model_adapters import Adapter, REGISTRY
from prepare_jobs import LIMIT


class Generation3ProtocolTest(unittest.TestCase):
    def test_exact_requested_checkpoints_and_four_datasets(self):
        self.assertEqual({item["repo"] for item in REGISTRY.values()}, {
            "OpenGVLab/InternVL3-8B", "google/gemma-3-12b-it",
            "microsoft/Phi-3-vision-128k-instruct",
        })
        self.assertEqual(set(runner.DATASETS), {"cub200", "aircraft", "mammal", "insect_mini"})
        self.assertEqual(len(REGISTRY) * len(runner.DATASETS), 12)
        self.assertEqual(set(LIMIT.values()), {"06:00:00", "24:00:00"})

    def test_existing_scoring_and_image_preprocessing_are_preserved(self):
        here = Path(__file__).resolve().parent
        old = here.parent / "open_vlm"

        def functions(path):
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef)}

        original, current = functions(old / "label_open_models.py"), functions(here / "label_models.py")
        for name in ("atomic_json", "atomic_npy", "restore_arrays", "summarize"):
            self.assertEqual(current[name], original[name], name)
        self.assertEqual(functions(here / "model_adapters.py")["prepare_image"],
                         functions(old / "open_model_adapters.py")["prepare_image"])
        for filename in ("annotation_metadata.py", "multi_model_metadata.py"):
            self.assertEqual((here / filename).read_bytes(), (old / filename).read_bytes())

    def test_invalid_labels_are_wrong_and_pending_requests_resume(self):
        names = {"full": ["class A", "class B"], "weak": ["group A", "group B"]}
        rows = [{"full_gt_id": 0, "weak_gt_id": 0}] * 3
        arrays = {"full": np.array(["class A", -1, None], dtype=object),
                  "weak": np.array(["group B", "group A", None], dtype=object)}
        before = runner.summarize(arrays, rows, names)
        self.assertEqual(before["full"]["total"], 2)
        self.assertEqual(before["full"]["available"], 1)
        self.assertEqual(before["full"]["accuracy_overall_percent"], 50)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, filename in runner.LABEL_FILES["cub200"].items():
                runner.atomic_npy(root / filename, arrays[kind])
            restored = runner.restore_arrays(root, "cub200", 3, names)
            self.assertEqual(runner.summarize(restored, rows, names), before)
            self.assertIsNone(restored["full"][2])
            self.assertTrue(all(path.suffix == ".npy" for path in root.iterdir()))
            restored["full"][2] = "class A"
            self.assertAlmostEqual(runner.summarize(restored, rows, names)["full"]["accuracy_overall_percent"], 200 / 3)

    def test_phi3_uses_microsoft_image_chat_format(self):
        adapter = Adapter.__new__(Adapter)
        adapter.key = "phi3_vision"

        class Processor:
            def __call__(self, **kwargs):
                return kwargs

        adapter.processor = Processor()
        image = object()
        result = adapter.inputs(image, "choose a class")
        self.assertEqual(result["text"], "<|user|>\n<|image_1|>\nchoose a class<|end|>\n<|assistant|>\n")
        self.assertEqual(result["images"], [image])

    def test_gemma3_sends_the_image_and_classification_prompt_together(self):
        adapter = Adapter.__new__(Adapter)
        adapter.key = "gemma3_12b"

        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                return messages, kwargs

        adapter.processor = Processor()
        image = object()
        messages, options = adapter.inputs(image, "choose a class")
        self.assertIs(messages[0]["content"][0]["image"], image)
        self.assertEqual(messages[0]["content"][1]["text"], "choose a class")
        self.assertTrue(options["add_generation_prompt"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
