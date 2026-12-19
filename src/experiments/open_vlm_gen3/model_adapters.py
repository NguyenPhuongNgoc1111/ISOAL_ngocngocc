"""Pinned generation-3 checkpoints with native image/chat interfaces."""

from io import BytesIO
import importlib.metadata
import json
from pathlib import Path


REGISTRY = json.loads(Path(__file__).with_name("models.json").read_text())


def prepare_image(path):
    from PIL import Image
    with Image.open(path) as source:
        image = source.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        encoded = BytesIO()
        image.save(encoded, format="JPEG")
    return Image.open(BytesIO(encoded.getvalue())).convert("RGB")


class Adapter:
    def __init__(self, key, snapshot, load_model=True):
        spec = REGISTRY[key]
        expected = {
            "torch": "2.7.1+cu118", "torchvision": "0.22.1+cu118",
            "numpy": "2.2.6", "Pillow": "11.3.0", "huggingface-hub": "0.36.2",
            "transformers": "4.40.2" if spec["environment"] == "phi3" else "4.57.1",
            "tokenizers": "0.19.1" if spec["environment"] == "phi3" else "0.22.2",
        }
        for package, version in expected.items():
            actual = importlib.metadata.version(package)
            if actual != version:
                raise RuntimeError(f"{key} requires {package}=={version}; found {actual}")
        import torch
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer
        self.key, self.snapshot = key, str(snapshot)
        self.model, self.processor = None, None
        options = dict(trust_remote_code=True, local_files_only=True)
        self.config = AutoConfig.from_pretrained(self.snapshot, **options)
        if key == "phi3_vision":
            # The checkpoint JSON explicitly selects FlashAttention2. With
            # transformers 4.40.2, AutoModel's config reload can override the
            # attn_implementation keyword. Supply an explicitly updated config.
            self.config._attn_implementation = "eager"
        if key == "internvl3_8b":
            from torchvision import transforms as T
            from torchvision.transforms import InterpolationMode
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.snapshot, use_fast=False, **options
            )
            size = self.config.force_image_size or self.config.vision_config.image_size
            self.transform = T.Compose([
                T.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])
        else:
            self.processor = AutoProcessor.from_pretrained(self.snapshot, **options)
            self.tokenizer = self.processor.tokenizer
        if load_model:
            model_class, model_options = self.model_class_and_options()
            if key == "phi3_vision":
                model_options["config"] = self.config
            self.model = model_class.from_pretrained(
                self.snapshot, torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True, device_map={"": 0},
                **options, **model_options,
            ).eval()

    def model_class_and_options(self):
        from transformers import AutoModel, AutoModelForCausalLM
        if self.key == "internvl3_8b":
            return AutoModel, {"use_flash_attn": False}
        if self.key == "gemma3_12b":
            from transformers import Gemma3ForConditionalGeneration
            return Gemma3ForConditionalGeneration, {"attn_implementation": "sdpa"}
        # Microsoft's Phi-3-V checkpoint does not advertise SDPA support.
        # Eager is its documented alternative to FlashAttention2.
        return AutoModelForCausalLM, {"attn_implementation": "eager"}

    def inputs(self, image, prompt):
        if self.key == "internvl3_8b":
            return {
                "pixel_values": self.transform(image).unsqueeze(0),
                "input_ids": self.tokenizer("<image>\n" + prompt, return_tensors="pt")["input_ids"],
            }
        if self.key == "phi3_vision":
            text = f"<|user|>\n<|image_1|>\n{prompt}<|end|>\n<|assistant|>\n"
            return self.processor(text=text, images=[image], return_tensors="pt")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt},
        ]}]
        return self.processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True,
        )

    def inspect(self, image, prompt):
        inputs = self.inputs(image, prompt)
        count = int(inputs["input_ids"].shape[-1])
        if self.key == "internvl3_8b":
            count += 256
        return {
            "input_tokens": count,
            "image_processor": (
                "InternVL official 448px RGB/ImageNet transform"
                if self.processor is None else type(self.processor.image_processor).__name__
            ),
            "input_shapes": {
                key: list(value.shape) for key, value in inputs.items() if hasattr(value, "shape")
            },
            "actual_checkpoint": REGISTRY[self.key]["repo"],
        }

    def check_architecture(self, snapshot):
        import torch
        from accelerate import init_empty_weights
        model_class, options = self.model_class_and_options()
        if self.key != "gemma3_12b":
            options["trust_remote_code"] = True
        with init_empty_weights():
            if self.key == "gemma3_12b":
                model = model_class._from_config(
                    self.config, torch_dtype=torch.bfloat16, **options
                )
            else:
                model = model_class.from_config(
                    self.config, torch_dtype=torch.bfloat16, **options
                )
        result = {
            "architecture": type(model).__name__,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "actual_checkpoint": REGISTRY[self.key]["repo"],
        }
        del model
        return result

    def predict(self, image, prompt):
        import torch
        if self.model is None:
            raise RuntimeError("This adapter was initialized for CPU preflight only")
        with torch.inference_mode():
            if self.key == "internvl3_8b":
                pixels = self.transform(image).unsqueeze(0).to(
                    device="cuda:0", dtype=torch.bfloat16
                )
                return self.model.chat(
                    self.tokenizer, pixels, "<image>\n" + prompt,
                    dict(max_new_tokens=32, do_sample=False), history=None,
                ).strip()
            inputs = self.inputs(image, prompt).to(device="cuda:0", dtype=torch.bfloat16)
            generated = self.model.generate(**inputs, max_new_tokens=32, do_sample=False)
            tokens = generated[:, inputs["input_ids"].shape[-1]:]
            return self.tokenizer.batch_decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0].strip()
