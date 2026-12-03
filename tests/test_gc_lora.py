"""GC-LoRA module: zero start, padding invariance, the official computation without a mask."""

import pytest
import torch
from torch.nn import functional as F

from pipeline.common.device import get_device
from pipeline.pecopt.gc_lora import GCLoRAModule


def _batch(device, lengths=(50, 37, 21), dim=64):
    torch.manual_seed(0)
    z = torch.randn(len(lengths), max(lengths), dim, device=device)
    mask = torch.zeros(len(lengths), max(lengths), dtype=torch.bool, device=device)
    for i, t in enumerate(lengths):
        mask[i, :t] = True
    return z, mask, lengths


def test_parameter_count_matches_the_released_whisper_medium_layer():
    # 16,840 per layer at D=1024, r=8, k=31: the released whisper-medium GC-LoRA checkpoint
    assert sum(p.numel() for p in GCLoRAModule(1024).parameters()) == 16840


@pytest.mark.parametrize("norm", ["masked_gn", "ln"])
def test_output_is_zero_at_init_and_padding_does_not_leak(norm):
    device = get_device()
    z, mask, lengths = _batch(device)
    m = GCLoRAModule(64, rank=8, kernel_size=31, norm=norm).to(device).eval()
    with torch.no_grad():
        assert m(z, mask).abs().max().item() == 0.0
        torch.nn.init.normal_(m.lora_B.weight, std=0.1)
        batched = m(z, mask)
        for i, t in enumerate(lengths):
            torch.testing.assert_close(batched[i, :t], m(z[i : i + 1, :t])[0], atol=1e-5, rtol=0)
            assert not batched[i, t:].any()


def test_without_a_mask_it_computes_the_official_module():
    device = get_device()
    z, _, _ = _batch(device)
    m = GCLoRAModule(64, rank=8, kernel_size=31).to(device).eval()
    torch.nn.init.normal_(m.lora_B.weight, std=0.1)
    with torch.no_grad():
        h = m.lora_A(z).transpose(1, 2)
        c = m.depthwise_conv(m.glu(m.pointwise_conv1(h)))
        c = F.group_norm(c, 1, m.norm.weight, m.norm.bias, m.norm.eps)
        official = m.lora_B((h + m.pointwise_conv2(m.act(c))).transpose(1, 2)) * m.scaling
        torch.testing.assert_close(m(z), official, atol=1e-5, rtol=1e-5)


def test_even_kernel_is_rejected():
    with pytest.raises(ValueError):
        GCLoRAModule(64, kernel_size=30)
