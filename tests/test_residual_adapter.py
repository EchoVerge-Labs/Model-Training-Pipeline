"""Residual adapters: zero start, the formula, every placement in both WavLM layer types, only
the adapters train, recorded hidden states include them, and the checkpoint round trip."""

import json

import pytest
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

from pipeline.common.device import get_device
from pipeline.pecopt import PECoPTConfig, apply_pecopt, load_encoder_state, save_encoder
from pipeline.pecopt.residual_adapter import (
    ResidualAdapter,
    adapter_health,
    adapter_modules,
    inject_into_model,
)

PLACEMENTS = ["after_layer", "after_attention", "after_ffn"]


def _tiny_wavlm_config(**kwargs):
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
        **kwargs,
    )


def _config(placement="after_layer", dim=8):
    return PECoPTConfig(
        method="residual_adapter", adapter_placement=placement, adapter_bottleneck_dim=dim
    )


def _input(device, dtype=torch.float32):
    torch.manual_seed(1)
    x = torch.randn(2, 4000, device=device, dtype=dtype)
    am = torch.ones(2, 4000, dtype=torch.long, device=device)
    am[1, 2500:] = 0
    return x, am


def _randomise_up(model):
    with torch.no_grad():
        for m in adapter_modules(model).values():
            torch.nn.init.normal_(m.up.weight, std=0.1)


def test_the_module_is_the_residual_bottleneck():
    torch.manual_seed(0)
    m = ResidualAdapter(16, 4)
    h = torch.randn(2, 5, 16)
    assert torch.equal(m(h), h)  # W_up and its bias start at zero
    torch.nn.init.normal_(m.up.weight, std=0.1)
    torch.testing.assert_close(m(h), h + m.up(F.gelu(m.down(m.norm(h)))))


def test_parameter_count_on_wavlm_large_dimensions():
    per_layer = sum(p.numel() for p in ResidualAdapter(1024, 256).parameters())
    assert (per_layer, per_layer * 24) == (527_616, 12_662_784)


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("stable_layer_norm", [True, False])
def test_injection_is_exact_at_init_and_reaches_the_recorded_states(stable_layer_norm, placement):
    from transformers import WavLMModel

    device = get_device()
    torch.manual_seed(0)
    config = _tiny_wavlm_config(do_stable_layer_norm=stable_layer_norm)
    stock = WavLMModel(config).to(device).double().eval()
    patched = WavLMModel(config).to(device).double().eval()
    patched.load_state_dict(stock.state_dict())
    x, am = _input(device, torch.float64)

    def hidden(model):
        with torch.no_grad():
            return model(x, attention_mask=am, output_hidden_states=True).hidden_states

    hidden(patched)  # transformers installs its recording hooks before the injection
    assert apply_pecopt(patched, _config(placement)) == 2
    patched.double()
    for a, b in zip(hidden(stock), hidden(patched)):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)

    _randomise_up(patched)
    ref, got = hidden(stock), hidden(patched)
    assert torch.equal(ref[0], got[0])  # nothing before the first layer changes
    for a, b in zip(ref[1:], got[1:]):  # SLSB probes these: every one must see the adapters
        assert not torch.allclose(a, b)


@pytest.mark.parametrize("placement", PLACEMENTS)
def test_only_the_adapters_train_and_every_one_gets_a_gradient(placement):
    from transformers import WavLMModel

    device = get_device()
    torch.manual_seed(0)
    model = WavLMModel(_tiny_wavlm_config()).to(device).eval()
    apply_pecopt(model, _config(placement))
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(".residual_adapter." in n for n in trainable)
    _randomise_up(model)
    x, am = _input(device)
    model(x, attention_mask=am).last_hidden_state.square().sum().backward()
    for m in adapter_modules(model).values():
        assert all(p.grad is not None and p.grad.abs().max() > 0 for p in m.parameters())


def test_health_comes_from_the_latest_forward():
    from transformers import WavLMModel

    model = WavLMModel(_tiny_wavlm_config()).eval()
    apply_pecopt(model, _config())
    assert adapter_health(model) == {}
    x, am = _input("cpu")
    model(x, attention_mask=am)
    assert adapter_health(model)["adapter_delta_ratio"] == 0.0
    _randomise_up(model)
    model(x, attention_mask=am)
    health = adapter_health(model, per_layer=True)
    assert health["adapter_delta_ratio"] > 0
    assert {k for k in health if "layer_" in k} == {
        "adapter_delta_ratio/layer_00",
        "adapter_delta_ratio/layer_01",
    }


@pytest.mark.parametrize("placement", PLACEMENTS)
def test_checkpoint_keeps_the_backbone_clean_and_restores_the_adapters(tmp_path, placement):
    from transformers import WavLMModel

    torch.manual_seed(0)
    base = tmp_path / "base"
    WavLMModel(_tiny_wavlm_config()).save_pretrained(base)
    trained = WavLMModel.from_pretrained(base)
    apply_pecopt(trained, _config(placement))
    _randomise_up(trained)
    record = save_encoder(trained, tmp_path / "ckpt")
    assert (record["method"], record["layers"], record["placement"]) == (
        "residual_adapter",
        2,
        placement,
    )
    assert record["lora_b_abs_max"] > 0

    # the backbone file is the base model, bit for bit; the adapters sit beside it
    plain = WavLMModel.from_pretrained(tmp_path / "ckpt").state_dict()
    original = WavLMModel.from_pretrained(base).state_dict()
    assert plain.keys() == original.keys()
    assert all(torch.equal(plain[k], original[k]) for k in plain)
    assert len(load_file(tmp_path / "ckpt" / "residual_adapter.safetensors")) == 2 * 6

    restored = WavLMModel.from_pretrained(base)
    apply_pecopt(restored, _config(placement))
    load_encoder_state(restored, tmp_path / "ckpt")
    now, then = restored.state_dict(), trained.state_dict()
    assert all(torch.equal(now[k], then[k]) for k in then)

    other_place = next(p for p in PLACEMENTS if p != placement)
    for other in (_config(other_place), _config(placement, dim=4)):
        wrong = WavLMModel.from_pretrained(base)
        apply_pecopt(wrong, other)
        with pytest.raises(ValueError, match="does not match this run"):
            load_encoder_state(wrong, tmp_path / "ckpt")

    record_path = tmp_path / "ckpt" / "pecopt.json"
    record_path.write_text(json.dumps({**json.loads(record_path.read_text()), "sha256": "0"}))
    with pytest.raises(ValueError, match="sha256"):
        load_encoder_state(restored, tmp_path / "ckpt")


def test_injection_refuses_what_it_cannot_do(monkeypatch):
    import transformers
    from transformers import HubertConfig, HubertModel, WavLMModel

    hubert = HubertModel(
        HubertConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=128,
            conv_dim=(32,),
            conv_stride=(5,),
            conv_kernel=(10,),
        )
    )
    with pytest.raises(NotImplementedError, match="WavLM and wav2vec 2.0"):
        inject_into_model(hubert, _config())
    model = WavLMModel(_tiny_wavlm_config())
    inject_into_model(model, _config())
    with pytest.raises(RuntimeError, match="already injected"):
        inject_into_model(model, _config())
    monkeypatch.setattr(transformers, "__version__", "5.22.1")
    with pytest.raises(RuntimeError, match="assume transformers 5.17"):
        inject_into_model(WavLMModel(_tiny_wavlm_config()), _config())


def test_adapter_variants_and_fingerprint():
    from pipeline.common.schema import load_params

    _, params = load_params("params-wavlm.yaml", ["configs/variants/adapter.yaml"])
    assert params.run == "wavlm-large-adapter-si-ta-200h-v2-b16"
    cfg = params.pretrain.pecopt
    assert (cfg.adapter_bottleneck_dim, cfg.adapter_cnn, cfg.adapter_freeze_head) == (
        16,
        False,
        False,
    )
    dump = cfg.fingerprint_dump()
    assert {"adapter_lr", "head_lr", "head_warmup_updates", "adapter_weight_decay"} <= set(dump)
    assert "gc_lora_alpha" not in dump

    _, smoke = load_params(
        "params-wavlm.yaml",
        [f"configs/variants/{v}.yaml" for v in ("adapter", "smoke-1h", "adapter-smoke")],
    )
    assert smoke.run == "wavlm-large-adapter-si-ta-1h-v2-smoke"
    assert smoke.pretrain.pecopt.head_warmup_updates == 20


def test_size_matched_and_paper_style_counts_on_wavlm_large_dimensions():
    def params(dim, width=1024):
        return sum(p.numel() for p in ResidualAdapter(width, dim).parameters())

    assert 24 * params(16) == 860_544  # adapter.yaml, next to LoRA's 786,432
    assert 24 * params(1024) + params(1024, width=512) == 51_481_088  # adapter-draft.yaml


@pytest.mark.parametrize("stable_layer_norm", [True, False])
def test_cnn_adapter_is_exact_at_init_trains_and_round_trips(tmp_path, stable_layer_norm):
    from transformers import WavLMModel

    device = get_device()
    torch.manual_seed(0)
    base = tmp_path / "base"
    WavLMModel(_tiny_wavlm_config(do_stable_layer_norm=stable_layer_norm)).save_pretrained(base)
    config = PECoPTConfig(method="residual_adapter", adapter_bottleneck_dim=8, adapter_cnn=True)
    stock = WavLMModel.from_pretrained(base).to(device).eval()
    model = WavLMModel.from_pretrained(base)
    model.feature_extractor._freeze_parameters()  # the trainer freezes the CNN first
    assert apply_pecopt(model, config) == 2  # the transformer layers, not counting the CNN
    model.to(device).eval()
    assert len(adapter_modules(model)) == 3
    x, am = _input(device)
    with torch.no_grad():
        torch.testing.assert_close(
            model(x, attention_mask=am).last_hidden_state,
            stock(x, attention_mask=am).last_hidden_state,
        )
        torch.nn.init.normal_(model.feature_extractor.residual_adapter.up.weight, std=0.1)
        assert not torch.allclose(  # only the CNN's adapter moved, and the output with it
            model(x, attention_mask=am).last_hidden_state,
            stock(x, attention_mask=am).last_hidden_state,
        )
    _randomise_up(model)
    model(x, attention_mask=am).last_hidden_state.square().sum().backward()
    cnn = model.feature_extractor.residual_adapter
    assert all(p.grad is not None and p.grad.abs().max() > 0 for p in cnn.parameters())
    health = adapter_health(model, per_layer=True)
    assert health["cnn_adapter_delta_ratio"] > 0
    assert len([k for k in health if "layer_" in k]) == 2

    record = save_encoder(model, tmp_path / "ckpt")
    assert (record["cnn"], record["layers"]) == (True, 2)
    restored = WavLMModel.from_pretrained(base)
    apply_pecopt(restored, config)
    load_encoder_state(restored, tmp_path / "ckpt")
    now, then = restored.state_dict(), model.state_dict()
    assert all(torch.equal(now[k], then[k].cpu()) for k in then)
    without = WavLMModel.from_pretrained(base)
    apply_pecopt(without, _config())
    with pytest.raises(ValueError, match="does not match this run"):
        load_encoder_state(without, tmp_path / "ckpt")


def test_adapter_switches_are_checked():
    from pydantic import ValidationError

    for bad in (
        {"method": "gc_lora", "adapter_cnn": True},
        {"adapter_freeze_head": True},
        {"method": "residual_adapter", "adapter_freeze_head": True, "head_warmup_updates": 0},
    ):
        with pytest.raises(ValidationError):
            PECoPTConfig(**bad)
    dump = PECoPTConfig(method="gc_lora").fingerprint_dump()
    assert "adapter_cnn" not in dump and "adapter_freeze_head" not in dump


@pytest.mark.parametrize(
    ("variants", "name"),
    [
        (("adapter-draft",), "wavlm-large-adapter-si-ta-200h-v2-draft"),
        (("adapter-lr6e-5",), "wavlm-large-adapter-si-ta-200h-u1500-v2-lr6e-5"),
        (("adapter-lr2e-4",), "wavlm-large-adapter-si-ta-200h-u1500-v2-lr2e-4"),
        (("adapter-lr5e-4",), "wavlm-large-adapter-si-ta-200h-u1500-v2-lr5e-4"),
    ],
)
def test_paper_and_pilot_variants(variants, name):
    from pipeline.common.schema import load_params

    paths = [f"configs/variants/{v}.yaml" for v in variants]
    for chain in (paths, ["configs/variants/adapter.yaml", *paths]):  # alone or on adapter.yaml
        _, params = load_params("params-wavlm.yaml", chain)
        cfg = params.pretrain.pecopt
        assert params.run == name and cfg.method == "residual_adapter"
        draft = variants == ("adapter-draft",)
        assert cfg.adapter_bottleneck_dim == (1024 if draft else 16)
        assert (cfg.adapter_cnn, cfg.adapter_freeze_head) == (draft, draft)
