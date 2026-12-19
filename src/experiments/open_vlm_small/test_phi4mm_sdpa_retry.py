"""Guard the same configuration path used by pretrained loading, not only meta init."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/'open_vlm')]
from phi4mm_sdpa_retry import Adapter, force_sdpa, load_sdpa


class PhiLoadTest(unittest.TestCase):
    def test_stored_flash_attention_is_explicitly_replaced(self):
        config = SimpleNamespace(_attn_implementation='flash_attention_2', _attn_implementation_autoset=True)
        self.assertIs(force_sdpa(config), config)
        self.assertEqual(config._attn_implementation, 'sdpa')
        self.assertFalse(config._attn_implementation_autoset)

    def test_pretrained_loader_receives_the_same_config_and_original_precision(self):
        import torch
        config = SimpleNamespace(_attn_implementation='flash_attention_2')
        seen = {}
        class Factory:
            @staticmethod
            def from_pretrained(snapshot, **kwargs):
                seen.update(snapshot=snapshot, **kwargs)
                return SimpleNamespace(eval=lambda: 'loaded')
        self.assertEqual(load_sdpa(Factory, '/pinned/snapshot', config), 'loaded')
        self.assertIs(seen['config'], config)
        self.assertEqual(seen['attn_implementation'], 'sdpa')
        self.assertIs(seen['torch_dtype'], torch.bfloat16)
        self.assertEqual(seen['device_map'], {'': 0})
        self.assertTrue(seen['local_files_only'])

    def test_other_models_cannot_be_restarted_by_this_entrypoint(self):
        with self.assertRaises(ValueError): Adapter('gemma4_e4b', '/unused')


if __name__ == '__main__': unittest.main(verbosity=2)
