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


def test_without_the_convolution_it_is_plain_lora_on_the_output_projection():
    device = get_device()
    z, mask, lengths = _batch(device)
    m = GCLoRAModule(64, rank=8, conv=False).to(device).eval()
    assert {n for n, _ in m.named_parameters()} == {"lora_A.weight", "lora_B.weight"}
    assert sum(p.numel() for p in GCLoRAModule(1024, conv=False).parameters()) == 16384
    with torch.no_grad():
        assert m(z, mask).abs().max().item() == 0.0
        torch.nn.init.normal_(m.lora_B.weight, std=0.1)
        torch.testing.assert_close(m(z), m.lora_B(m.lora_A(z)) * m.scaling)
        batched = m(z, mask)
        for i, t in enumerate(lengths):
            torch.testing.assert_close(batched[i, :t], m(z[i : i + 1, :t])[0], atol=1e-5, rtol=0)
            assert not batched[i, t:].any()


def test_even_kernel_is_rejected():
    with pytest.raises(ValueError):
        GCLoRAModule(64, kernel_size=30)


@pytest.mark.parametrize("stable_layer_norm", [True, False])
def test_injection_into_wavlm_is_exact_at_init_and_trains_only_the_branches(stable_layer_norm):
    from transformers import WavLMConfig, WavLMModel

    from pipeline.pecopt import PECoPTConfig, apply_pecopt
    from pipeline.pecopt.gc_lora import adapter_modules

    device = get_device()
    torch.manual_seed(0)
    config = WavLMConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        conv_dim=(32, 32),
        conv_stride=(5, 4),
        conv_kernel=(10, 8),
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=4,
        do_stable_layer_norm=stable_layer_norm,
    )
    stock = WavLMModel(config).to(device).double().eval()
    patched = WavLMModel(config).to(device).double().eval()
    patched.load_state_dict(stock.state_dict())
    assert apply_pecopt(patched, PECoPTConfig(method="gc_lora")) == 2
    patched.double()

    x = torch.randn(2, 4000, device=device, dtype=torch.float64)
    am = torch.ones(2, 4000, dtype=torch.long, device=device)
    am[1, 2500:] = 0
    with torch.no_grad():
        ref = stock(x, attention_mask=am, output_hidden_states=True).hidden_states
        got = patched(x, attention_mask=am, output_hidden_states=True).hidden_states
    for a, b in zip(ref, got):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)

    trainable = {n for n, p in patched.named_parameters() if p.requires_grad}
    assert trainable and all(".attention.gc_lora." in n for n in trainable)
    branches = list(adapter_modules(patched).values())
    with torch.no_grad():
        for m in branches:
            torch.nn.init.normal_(m.lora_B.weight, std=0.1)
    patched(x, attention_mask=am).last_hidden_state.square().sum().backward()
    assert all(
        p.grad is not None and p.grad.abs().max() > 0 for m in branches for p in m.parameters()
    )


def test_the_patch_refuses_another_transformers_version(monkeypatch):
    import transformers
    from transformers import WavLMConfig, WavLMModel

    from pipeline.pecopt import PECoPTConfig
    from pipeline.pecopt.gc_lora import inject_into_model

    model = WavLMModel(
        WavLMConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=128,
            conv_dim=(32,),
            conv_stride=(5,),
            conv_kernel=(10,),
            num_conv_pos_embeddings=16,
            num_conv_pos_embedding_groups=4,
        )
    )
    monkeypatch.setattr(transformers, "__version__", "5.22.1")
    with pytest.raises(RuntimeError, match="copies transformers 5.17"):
        inject_into_model(model, PECoPTConfig(method="gc_lora"))
