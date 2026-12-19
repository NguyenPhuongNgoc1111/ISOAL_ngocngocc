"""Retry the approved Phi CUB200 run with an explicit native SDPA configuration."""
from small_model_adapters import Adapter as OriginalAdapter


def force_sdpa(config):
    # This remote config retains its JSON _attn_implementation even when
    # AutoConfig.from_pretrained receives attn_implementation='sdpa'.
    config._attn_implementation = 'sdpa'
    config._attn_implementation_autoset = False
    return config


def load_sdpa(model_class, snapshot, config):
    import torch
    return model_class.from_pretrained(
        str(snapshot), config=force_sdpa(config), torch_dtype=torch.bfloat16,
        device_map={'': 0}, attn_implementation='sdpa',
        trust_remote_code=True, local_files_only=True).eval()


class Adapter(OriginalAdapter):
    def __init__(self, key, snapshot, load_model=True):
        if key != 'phi4_multimodal_5p6b':
            raise ValueError('This corrective entrypoint is only for the approved Phi checkpoint')
        super().__init__(key, snapshot, load_model=False)
        force_sdpa(self.config)
        if load_model:
            from transformers import AutoModelForCausalLM
            self.model = load_sdpa(AutoModelForCausalLM, snapshot, self.config)

    def check_architecture(self, snapshot):
        import torch
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cls = get_class_from_dynamic_module(
            self.config.auto_map['AutoModelForCausalLM'], str(snapshot), local_files_only=True)
        cls._autoset_attn_implementation(
            self.config, torch_dtype=torch.bfloat16, device_map={'': 0}, check_device_map=False)
        if self.config._attn_implementation != 'sdpa':
            raise RuntimeError('The pretrained attention dispatcher did not retain SDPA')
        result = super().check_architecture(snapshot)
        result.update(pretrained_attention_backend='sdpa', explicit_config=True)
        return result


def main():
    import label_small_models
    label_small_models.Adapter = Adapter
    label_small_models.main()


if __name__ == '__main__': main()
