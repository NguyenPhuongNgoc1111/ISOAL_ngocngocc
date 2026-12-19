"""Pinned, non-thinking image inference through each model's official interface."""

from io import BytesIO
import importlib.metadata
import json
from pathlib import Path


REGISTRY = json.loads(Path(__file__).with_name("open_models.json").read_text())
STACKS = {
    "legacy": {"transformers": "4.57.1", "huggingface-hub": "0.36.2", "tokenizers": "0.22.2"},
    "gemma": {"transformers": "5.23.0", "huggingface-hub": "1.31.0", "tokenizers": "0.23.3"},
}


def prepare_image(path):
    from PIL import Image
    with Image.open(path) as source:
        image = source.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        encoded = BytesIO()
        image.save(encoded, format="JPEG")
    return Image.open(BytesIO(encoded.getvalue())).convert("RGB")


class Adapter:
    def __init__(self, key, snapshot, load_model=True):
        versions = {"torch": "2.7.1+cu118", "torchvision": "0.22.1+cu118", "numpy": "2.2.6", "Pillow": "11.3.0",
                    **STACKS[REGISTRY[key]["environment"]]}
        for package, expected in versions.items():
            if importlib.metadata.version(package) != expected:
                raise RuntimeError(f"Unexpected inference environment: {package} must be {expected}")
        import torch
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoProcessor, AutoTokenizer
        self.key, self.model = key, None
        snapshot = str(snapshot)
        options = dict(trust_remote_code=True, local_files_only=True)
        self.config = AutoConfig.from_pretrained(snapshot, **options)
        if key == "internvl3_5_8b":
            from torchvision import transforms as T
            from torchvision.transforms import InterpolationMode
            self.tokenizer = AutoTokenizer.from_pretrained(snapshot, use_fast=False, **options)
            self.processor = None
            size = self.config.force_image_size or self.config.vision_config.image_size
            self.transform = T.Compose([
                T.Resize((size, size), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
            if load_model:
                self.model = AutoModel.from_pretrained(
                    snapshot, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                    use_flash_attn=False, **options).eval().to("cuda:0")
        else:
            self.processor = AutoProcessor.from_pretrained(snapshot, **options)
            self.tokenizer = self.processor.tokenizer
            if load_model:
                model_class = AutoModelForCausalLM
                if key == "gemma4_12b":
                    from transformers import AutoModelForMultimodalLM
                    model_class = AutoModelForMultimodalLM
                self.model = model_class.from_pretrained(
                    snapshot, torch_dtype=torch.bfloat16, device_map={"": 0},
                    attn_implementation="sdpa", **options).eval()

    def inputs(self, image, prompt):
        if self.key == "internvl3_5_8b":
            return {"pixel_values": self.transform(image).unsqueeze(0),
                    "input_ids": self.tokenizer("<image>\n" + prompt, return_tensors="pt")["input_ids"]}
        if self.key == "phi4_vision_15b":
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": "<image>\n" + prompt}],
                tokenize=False, add_generation_prompt=True) + "<nothink>"
            return self.processor(text=text, images=[image], return_tensors="pt")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        if self.key == "gemma4_12b":
            return self.processor.apply_chat_template(
                messages, tokenize=True, return_dict=True, return_tensors="pt",
                add_generation_prompt=True, enable_thinking=False)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.processor(text=[text], images=[image], return_tensors="pt")

    def inspect(self, image, prompt):
        inputs = self.inputs(image, prompt)
        count = int(inputs["input_ids"].shape[-1])
        if self.key == "internvl3_5_8b":
            count += 256  # One 448px image tile after the official downsampling.
        return {"input_tokens": count,
                "image_processor": ("InternVL official 448px RGB/ImageNet transform" if self.processor is None
                                    else type(self.processor.image_processor).__name__),
                "input_shapes": {key: list(value.shape) for key, value in inputs.items() if hasattr(value, "shape")}}

    def check_architecture(self, snapshot):
        """Import and construct the actual model on meta tensors without allocating weights."""
        import torch
        from accelerate import init_empty_weights
        from transformers import AutoModel, AutoModelForCausalLM
        model_class = AutoModel if self.key == "internvl3_5_8b" else AutoModelForCausalLM
        options = {"trust_remote_code": True}
        if self.key == "gemma4_12b":
            from transformers import AutoModelForMultimodalLM
            model_class = AutoModelForMultimodalLM
        if self.key == "internvl3_5_8b":
            options["use_flash_attn"] = False
        else:
            options["attn_implementation"] = "sdpa"
        with init_empty_weights():
            model = model_class.from_config(self.config, torch_dtype=torch.bfloat16, **options)
        result = {"architecture": type(model).__name__, "parameters": sum(p.numel() for p in model.parameters())}
        del model
        return result

    def predict(self, image, prompt):
        import torch
        if self.model is None:
            raise RuntimeError("The adapter was prepared for CPU preflight only")
        with torch.inference_mode():
            if self.key == "internvl3_5_8b":
                pixels = self.transform(image).unsqueeze(0).to(device="cuda:0", dtype=torch.bfloat16)
                return self.model.chat(self.tokenizer, pixels, "<image>\n" + prompt,
                                       dict(max_new_tokens=32, do_sample=False), history=None).strip()
            inputs = self.inputs(image, prompt).to(device="cuda:0", dtype=torch.bfloat16)
            generated = self.model.generate(**inputs, max_new_tokens=32, do_sample=False)
            tokens = generated[:, inputs["input_ids"].shape[-1]:]
            return self.tokenizer.batch_decode(tokens, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0].strip()
