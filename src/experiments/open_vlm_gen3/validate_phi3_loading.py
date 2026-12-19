"""Exercise the real Phi-3 from_pretrained attention gate without loading weights."""

import argparse
import json
from unittest.mock import patch

import torch
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel

from model_adapters import Adapter


class AttentionGatePassed(Exception):
    """Stop before model initialization or GPU allocation."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True)
    args = parser.parse_args()
    options = dict(trust_remote_code=True, local_files_only=True)
    config = AutoConfig.from_pretrained(args.snapshot, **options)
    # AutoConfig registration can cause the remote model class to be reloaded.
    # Hook its shared base class so both loading branches are intercepted.
    original_gate = PreTrainedModel._autoset_attn_implementation.__func__
    observed = []

    def checked_gate(cls, current, *gate_args, **gate_kwargs):
        if current.model_type != "phi3_v":
            return original_gate(cls, current, *gate_args, **gate_kwargs)
        observed.append(current._attn_implementation)
        selected = original_gate(cls, current, *gate_args, **gate_kwargs)
        if selected._attn_implementation != "eager":
            raise AssertionError("Phi-3 did not select the requested eager implementation")
        raise AttentionGatePassed

    with patch.object(PreTrainedModel, "_autoset_attn_implementation", classmethod(checked_gate)):
        try:
            AutoModelForCausalLM.from_pretrained(
                args.snapshot, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                device_map={"": 0}, attn_implementation="eager", **options,
            )
        except ImportError as exc:
            if "flash_attn" not in str(exc):
                raise
        else:
            raise AssertionError("The original loading failure was not reproduced")
        original_modes = list(observed)
        observed.clear()
        try:
            Adapter("phi3_vision", args.snapshot, load_model=True)
        except AttentionGatePassed:
            pass
        else:
            raise AssertionError("The fixed loader did not reach the checked attention gate")

    if original_modes != ["flash_attention_2"] or observed != ["eager"]:
        raise AssertionError((original_modes, observed))
    print(json.dumps({
        "status": "PASS",
        "original_from_pretrained_backend": original_modes,
        "fixed_from_pretrained_backend": observed,
        "torch_cuda_initialized": torch.cuda.is_initialized(),
        "weights_loaded": False,
        "scope": "Real transformers 4.40.2 loading path; stopped before weight allocation",
    }))


if __name__ == "__main__":
    main()
