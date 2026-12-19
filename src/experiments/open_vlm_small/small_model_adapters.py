"""Small-model interfaces with the reviewed image and generation protocol."""

import importlib.metadata
import json
from pathlib import Path

from open_model_adapters import Adapter as FamilyAdapter, prepare_image

REGISTRY = json.loads(Path(__file__).with_name("small_models.json").read_text())
FAMILY_INTERFACE = {"internvl3_5_4b": "internvl3_5_8b", "gemma4_e4b": "gemma4_12b"}
GEMMA_ATTENTION_BACKENDS = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}


class Adapter:
    def __init__(self, key, snapshot, load_model=True):
        if key not in REGISTRY:
            raise ValueError("Model is outside the three approved CUB200 checkpoints")
        self.key, self.snapshot, self.delegate = key, str(snapshot), None
        if key in FAMILY_INTERFACE:
            # The family implementation loads architecture and weights from the
            # supplied SMALL checkpoint. The alias only selects its native API.
            self.delegate = FamilyAdapter(FAMILY_INTERFACE[key], snapshot,
                                          load_model=load_model and key != "gemma4_e4b")
            if key == "gemma4_e4b" and load_model:
                import torch
                from transformers import AutoModelForMultimodalLM
                # E4B includes an audio tower even for image-only inference. Its
                # native audio implementation requires eager; image/text stay SDPA.
                self.delegate.model = AutoModelForMultimodalLM.from_pretrained(
                    self.snapshot, dtype=torch.bfloat16, device_map={"": 0},
                    attn_implementation=GEMMA_ATTENTION_BACKENDS,
                    trust_remote_code=True, local_files_only=True).eval()
            self.model, self.tokenizer = self.delegate.model, self.delegate.tokenizer
            return
        expected = {"torch": "2.7.1+cu118", "torchvision": "0.22.1+cu118", "transformers": "4.48.2",
                    "huggingface-hub": "0.36.2", "tokenizers": "0.21.0", "peft": "0.13.2",
                    "numpy": "2.2.6", "Pillow": "11.3.0"}
        for name, version in expected.items():
            if importlib.metadata.version(name) != version:
                raise RuntimeError(f"Phi multimodal requires {name}=={version} in its isolated environment")
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor
        options = dict(trust_remote_code=True, local_files_only=True)
        self.config = AutoConfig.from_pretrained(self.snapshot, **options)
        self.processor = AutoProcessor.from_pretrained(self.snapshot, **options)
        self.tokenizer = self.processor.tokenizer
        self.model = None
        if load_model:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.snapshot, torch_dtype=torch.bfloat16, device_map={"": 0},
                attn_implementation="sdpa", **options).eval()

    def inputs(self, image, prompt):
        if self.delegate is not None:
            return self.delegate.inputs(image, prompt)
        # Microsoft's documented image-only instruction format. This checkpoint
        # does not use the <nothink> template of Phi-4-reasoning-vision-15B.
        text = f"<|user|><|image_1|>{prompt}<|end|><|assistant|>"
        return self.processor(text=text, images=image, return_tensors="pt")

    def inspect(self, image, prompt):
        if self.delegate is not None:
            result = self.delegate.inspect(image, prompt)
        else:
            inputs = self.inputs(image, prompt)
            result = {"input_tokens": int(inputs["input_ids"].shape[-1]),
                      "image_processor": type(self.processor.image_processor).__name__,
                      "input_shapes": {key: list(value.shape) for key, value in inputs.items() if hasattr(value, "shape")}}
        result["actual_checkpoint"] = REGISTRY[self.key]["repo"]
        return result

    def check_architecture(self, snapshot):
        if self.key == "gemma4_e4b":
            import torch
            from accelerate import init_empty_weights
            from transformers import AutoModelForMultimodalLM
            with init_empty_weights():
                model = AutoModelForMultimodalLM.from_config(
                    self.delegate.config, dtype=torch.bfloat16,
                    attn_implementation=GEMMA_ATTENTION_BACKENDS)
            result = {"architecture": type(model).__name__, "parameters": sum(p.numel() for p in model.parameters()),
                      "attention_backends": GEMMA_ATTENTION_BACKENDS}
            del model
        elif self.delegate is not None:
            result = self.delegate.check_architecture(snapshot)
        else:
            import torch
            from accelerate import init_empty_weights
            from transformers import AutoModelForCausalLM
            with init_empty_weights():
                model = AutoModelForCausalLM.from_config(
                    self.config, torch_dtype=torch.bfloat16, trust_remote_code=True,
                    attn_implementation="sdpa")
            result = {"architecture": type(model).__name__, "parameters": sum(p.numel() for p in model.parameters())}
            del model
        result["actual_checkpoint"] = REGISTRY[self.key]["repo"]
        return result

    def predict(self, image, prompt):
        if self.delegate is not None:
            return self.delegate.predict(image, prompt)
        if self.model is None:
            raise RuntimeError("This adapter was initialized only for CPU preflight")
        import torch
        inputs = self.inputs(image, prompt).to(device="cuda:0", dtype=torch.bfloat16)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=32, do_sample=False)
        tokens = generated[:, inputs["input_ids"].shape[-1]:]
        return self.tokenizer.batch_decode(tokens, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0].strip()
