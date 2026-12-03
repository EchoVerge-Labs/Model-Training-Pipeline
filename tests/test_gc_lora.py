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
    assert apply_pecopt(patched, PECoPTConfig(method="gc_lora", gc_lora_stem=False)) == 2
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


def _tiny_wavlm_config():
    from transformers import WavLMConfig

    return WavLMConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        conv_dim=(32, 32),
        conv_stride=(5, 4),
        conv_kernel=(10, 8),
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=4,
        do_stable_layer_norm=True,
        feat_extract_norm="layer",
    )


def test_stem_lora_is_the_official_loraconv_and_its_wavlm_large_size():
    from pipeline.pecopt.gc_lora import StemLoRAConv

    torch.manual_seed(0)
    # WavLM-Large's CNN: 512 channels, kernels 10,3,3,3,3,2,2, no conv bias
    convs = [torch.nn.Conv1d(1, 512, 10, stride=5, bias=False)] + [
        torch.nn.Conv1d(512, 512, k, stride=2, bias=False) for k in (3, 3, 3, 3, 2, 2)
    ]
    stems = [StemLoRAConv(c, rank=8, alpha=128.0) for c in convs]
    assert sum(p.numel() for s in stems for p in s.parameters()) == 94_288
    assert all(not s.delta().any() for s in stems)  # B starts at zero

    conv, stem = convs[1], stems[1]
    torch.nn.init.normal_(stem.lora_B, std=0.1)
    x = torch.randn(2, 512, 40)
    # official: conv1._conv_forward(x, W + (B @ A).view(W.shape) * scaling, bias)
    expected = F.conv1d(
        x, conv.weight + (stem.lora_B @ stem.lora_A).view(conv.weight.shape) * 16.0, stride=2
    )
    torch.testing.assert_close(F.conv1d(x, conv.weight + stem.delta(), stride=2), expected)


def test_stem_injection_is_exact_at_init_and_trains_the_cnn_loras():
    from transformers import WavLMModel

    from pipeline.pecopt import PECoPTConfig, apply_pecopt
    from pipeline.pecopt.gc_lora import stem_modules

    device = get_device()
    torch.manual_seed(0)
    stock = WavLMModel(_tiny_wavlm_config()).to(device).double().eval()
    patched = WavLMModel(_tiny_wavlm_config()).to(device).double().eval()
    patched.load_state_dict(stock.state_dict())
    patched.feature_extractor._freeze_parameters()  # the trainer freezes the CNN first
    assert apply_pecopt(patched, PECoPTConfig(method="gc_lora", gc_lora_stem=True)) == 2
    patched.double()

    x = torch.randn(2, 4000, device=device, dtype=torch.float64)
    am = torch.ones(2, 4000, dtype=torch.long, device=device)
    am[1, 2500:] = 0
    with torch.no_grad():
        ref = stock(x, attention_mask=am, output_hidden_states=True).hidden_states
        got = patched(x, attention_mask=am, output_hidden_states=True).hidden_states
    assert torch.equal(ref[0], got[0])  # the CNN with W + 0 is the CNN: h0 bit-exact
    for a, b in zip(ref[1:], got[1:]):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)

    stems = stem_modules(patched)
    assert list(stems) == [f"feature_extractor.conv_layers.{i}.conv.gc_lora" for i in (0, 1)]
    trainable = {n for n, p in patched.named_parameters() if p.requires_grad}
    assert {n for n in trainable if "feature_extractor" in n} == {
        f"{s}.lora_{m}" for s in stems for m in "AB"
    }
    assert all(".gc_lora." in n for n in trainable)  # the CNN's own weights stay frozen
    with torch.no_grad():
        for s in stems.values():
            torch.nn.init.normal_(s.lora_B, std=0.1)
    out = patched(x, attention_mask=am, output_hidden_states=True)
    assert not torch.equal(out.hidden_states[0], ref[0])  # the stem now changes h0
    from pipeline.pecopt.gc_lora import adapter_health

    health = adapter_health(patched)
    assert (
        health["stem_delta_ratio"] > 0
        and {"stem_delta_ratio/conv_0", "stem_delta_ratio/conv_1"} <= health.keys()
    )
    out.last_hidden_state.square().sum().backward()
    assert all(
        p.grad is not None and p.grad.abs().max() > 0
        for s in stems.values()
        for p in s.parameters()
    )

    # freezing the CNN after injecting would freeze its stem LoRAs: the trainer's order matters
    patched.feature_extractor._freeze_parameters()
    assert not any(p.requires_grad for s in stems.values() for p in s.parameters())


def test_a_stem_checkpoint_round_trips_and_needs_a_stem_to_load(tmp_path):
    import json

    from transformers import WavLMModel

    from pipeline.pecopt import PECoPTConfig, apply_pecopt, load_encoder_state, save_encoder
    from pipeline.pecopt.gc_lora import stem_modules

    def model(stem):
        torch.manual_seed(0)
        m = WavLMModel(_tiny_wavlm_config())
        apply_pecopt(m, PECoPTConfig(method="gc_lora", gc_lora_stem=stem))
        return m

    trained = model(True)
    with torch.no_grad():
        for s in stem_modules(trained).values():
            torch.nn.init.normal_(s.lora_B, std=0.1)
    record = save_encoder(trained, tmp_path)
    saved = json.loads((tmp_path / "pecopt.json").read_text())
    assert saved == record and record["stem"] is True and record["stem_layers"] == 2
    assert record["stem_patch"] == "wavlm-cnn-conv-weight-lora-v1"
    assert record["lora_b_abs_max"] > 0

    restored = model(True)
    load_encoder_state(restored, tmp_path)
    for (n, a), (_, b) in zip(stem_modules(trained).items(), stem_modules(restored).items()):
        assert torch.equal(a.lora_B, b.lora_B) and torch.equal(a.lora_A, b.lora_A), n
    with pytest.raises(ValueError, match="stem"):
        load_encoder_state(model(False), tmp_path)
