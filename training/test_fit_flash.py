import tempfile
from pathlib import Path
import unittest

import torch
from torch import nn

from acemusic.backend.pytorch.dit_model import FlowText2Music
from acemusic.lora import DIT_ENV, FLASH_DIT, configure, merge_flash_dit
from training.fit_flash import attach_lora, export_adapter, flow_loss


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(8, 12)
        self.mlp.down_proj = nn.Linear(12, 8)

    def forward(self, x):
        return x + self.mlp.down_proj(torch.nn.functional.silu(self.mlp.up_proj(x)))


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Layer(), Layer(), Layer()])

    def positions(self, _length, _dtype):
        return None

    def forward(self, x, positions, **unused):
        for layer in self.layers:
            x = layer(x)
        return x


class FlashFitTests(unittest.TestCase):
    def test_actual_flow_turn_and_adapter_loader(self):
        import os
        torch.manual_seed(19)
        core = FlowText2Music(8, 6, {
            "embeddings.mask_embed.weight": torch.rand(2, 8),
            "embeddings.time_embed.weight": torch.rand(32, 8),
            "embeddings.ace_music_token_embed.weight": torch.rand(64, 7),
        })
        core.transformer = Tower()
        with torch.no_grad():
            core.vocal_ref_encoder.null_token.zero_()
        inputs = torch.randn(11, 128), torch.randn(11, 128), torch.tensor([0.4]), \
            torch.randn(4, 128), torch.arange(11), torch.randn(1, 3, 6), torch.randn(1, 2, 6)
        pristine = {f"model.transformer.{name}": weight.detach().clone()
                    for name, weight in core.transformer.named_parameters()}
        before = flow_loss(core, *inputs)
        modules = attach_lora(core, rank=2, alpha=4, last_blocks=1)
        self.assertTrue(torch.allclose(before, flow_loss(core, *inputs)))
        p = [part for part in core.parameters() if part.requires_grad]
        opt = torch.optim.AdamW(p, lr=0.01)
        objective = flow_loss(core, *inputs)
        objective.backward()
        self.assertTrue(any(part.grad.abs().max() > 0 for part in p))
        opt.step()
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "fixture.safetensors"
            export_adapter(file, modules, 4, {"fixture": "synthetic"})
            try:
                configure(file, 1, FLASH_DIT)
                merged = {k: v.clone() for k, v in pristine.items()}
                self.assertEqual(merge_flash_dit(merged), 2)
            finally:
                os.environ.pop(DIT_ENV, None)
        self.assertTrue(torch.equal(merged["model.transformer.layers.0.mlp.up_proj.weight"],
                                    pristine["model.transformer.layers.0.mlp.up_proj.weight"]))
        for name, wrapper in modules:
            expected = wrapper.base.weight + (wrapper.b.weight @ wrapper.a.weight) * 2
            self.assertTrue(torch.allclose(expected, merged[f"model.transformer.{name}.weight"]))


if __name__ == "__main__":
    unittest.main()
