"""LoRA module and WavLM injection: zero start, exactly W + (alpha / r) B A, only A and B
train, and the checkpoint round trip."""

import json

import pytest
import torch
from pydantic import ValidationError
from safetensors.torch import load_file

from pipeline.common.device import get_device
from pipeline.pecopt import PECoPTConfig, apply_pecopt, load_encoder_state, save_encoder
from pipeline.pecopt.lora import LoRALinear, adapter_health, adapter_modules, inject_into_model

ALL = ["q_proj", "k_proj", "v_proj", "out_proj"]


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


def _input(device, dtype=torch.float32):
    torch.manual_seed(1)
    x = torch.randn(2, 4000, device=device, dtype=dtype)
    am = torch.ones(2, 4000, dtype=torch.long, device=device)
    am[1, 2500:] = 0
    return x, am


def _randomise_b(model):
    with torch.no_grad():
        for m in adapter_modules(model).values():
            torch.nn.init.normal_(m.lora_B, std=0.05)


def test_lora_linear_is_the_frozen_linear_plus_b_a():
    torch.manual_seed(0)
    linear = torch.nn.Linear(16, 12)
    lora = LoRALinear(linear, rank=4, alpha=16.0)
    assert lora.weight is linear.weight and lora.bias is linear.bias
    assert {n for n, p in lora.named_parameters() if p.requires_grad} == {"lora_A", "lora_B"}
    assert set(lora.state_dict()) == {"weight", "bias", "lora_A", "lora_B"}
    x = torch.randn(3, 16)
    assert torch.equal(lora(x), linear(x))  # B starts at zero
    torch.nn.init.normal_(lora.lora_B, std=0.1)
    expected = linear(x) + 4.0 * x @ lora.lora_A.T @ lora.lora_B.T  # alpha / rank = 4
    torch.testing.assert_close(lora(x), expected)


def test_parameter_count_on_wavlm_large_dimensions():
    # 2 projections x 8 x (1024 + 1024) = 32,768 per layer, 786,432 over 24 layers
    lora = LoRALinear(torch.nn.Linear(1024, 1024), rank=8, alpha=16.0)
    assert (lora.lora_A.numel() + lora.lora_B.numel()) * 2 * 24 == 786_432


@pytest.mark.parametrize("targets", [["q_proj", "v_proj"], ALL])
@pytest.mark.parametrize("stable_layer_norm", [True, False])
def test_injection_is_exact_at_init_and_equals_merged_weights(stable_layer_norm, targets):
    from transformers import WavLMModel

    device = get_device()
    torch.manual_seed(0)
    config = _tiny_wavlm_config(do_stable_layer_norm=stable_layer_norm)
    stock = WavLMModel(config).to(device).double().eval()
    patched = WavLMModel(config).to(device).double().eval()
    patched.load_state_dict(stock.state_dict())
    assert apply_pecopt(patched, PECoPTConfig(method="lora", lora_target_modules=targets)) == 2
    assert len(adapter_modules(patched)) == 2 * len(targets)

    x, am = _input(device, torch.float64)

    def hidden(model):
        with torch.no_grad():
            return model(x, attention_mask=am, output_hidden_states=True).hidden_states

    for a, b in zip(hidden(stock), hidden(patched)):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)

    # after "training", it must equal stock WavLM with W + (alpha / r) B A written into W
    untrained = hidden(patched)[-1]
    _randomise_b(patched)
    assert not torch.allclose(hidden(patched)[-1], untrained)  # the adapters are really used
    with torch.no_grad():
        for name, m in adapter_modules(patched).items():
            stock.get_submodule(name).weight.add_(m.delta())
    for a, b in zip(hidden(stock), hidden(patched)):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_only_the_adapters_train_and_every_one_gets_a_gradient():
    from transformers import WavLMModel

    device = get_device()
    torch.manual_seed(0)
    model = WavLMModel(_tiny_wavlm_config()).to(device).eval()
    apply_pecopt(model, PECoPTConfig(method="lora", lora_target_modules=ALL))
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.endswith((".lora_A", ".lora_B")) for n in trainable)
    _randomise_b(model)
    x, am = _input(device)
    model(x, attention_mask=am).last_hidden_state.square().sum().backward()
    for m in adapter_modules(model).values():
        assert m.weight.grad is None
        assert m.lora_A.grad.abs().max() > 0 and m.lora_B.grad.abs().max() > 0


def test_health_reports_how_far_the_weights_moved():
    from transformers import WavLMModel

    model = WavLMModel(_tiny_wavlm_config())
    apply_pecopt(model, PECoPTConfig(method="lora"))
    assert adapter_health(model)["adapter_delta_ratio"] == 0.0
    _randomise_b(model)
    health = adapter_health(model, per_layer=True)
    assert health["adapter_delta_ratio"] > 0
    assert {k for k in health if "layer_" in k} == {
        "adapter_delta_ratio/layer_00",
        "adapter_delta_ratio/layer_01",
    }


def test_checkpoint_keeps_the_backbone_clean_and_restores_the_adapters(tmp_path):
    from transformers import WavLMModel

    torch.manual_seed(0)
    base = tmp_path / "base"
    WavLMModel(_tiny_wavlm_config()).save_pretrained(base)
    config = PECoPTConfig(method="lora")
    trained = WavLMModel.from_pretrained(base)
    apply_pecopt(trained, config)
    _randomise_b(trained)
    record = save_encoder(trained, tmp_path / "ckpt")
    assert (record["method"], record["layers"], record["scaling"]) == ("lora", 2, 2.0)
    assert record["target_modules"] == ["q_proj", "v_proj"] and record["lora_b_abs_max"] > 0

    # the backbone file is the base model, bit for bit; the adapters sit beside it
    plain = WavLMModel.from_pretrained(tmp_path / "ckpt").state_dict()
    original = WavLMModel.from_pretrained(base).state_dict()
    assert plain.keys() == original.keys()
    assert all(torch.equal(plain[k], original[k]) for k in plain)
    assert len(load_file(tmp_path / "ckpt" / "lora.safetensors")) == 2 * 2 * 2

    restored = WavLMModel.from_pretrained(base)
    apply_pecopt(restored, config)
    load_encoder_state(restored, tmp_path / "ckpt")
    now, then = restored.state_dict(), trained.state_dict()
    assert all(torch.equal(now[k], then[k]) for k in then)

    for other in ({"lora_rank": 4}, {"lora_alpha": 8.0}, {"lora_target_modules": ["q_proj"]}):
        wrong = WavLMModel.from_pretrained(base)
        apply_pecopt(wrong, PECoPTConfig(method="lora", **other))
        with pytest.raises(ValueError, match="does not match this run"):
            load_encoder_state(wrong, tmp_path / "ckpt")

    record_path = tmp_path / "ckpt" / "pecopt.json"
    record_path.write_text(json.dumps({**json.loads(record_path.read_text()), "sha256": "0"}))
    with pytest.raises(ValueError, match="sha256"):
        load_encoder_state(restored, tmp_path / "ckpt")


def test_injection_refuses_what_it_cannot_do(monkeypatch):
    import transformers
    from transformers import HubertConfig, HubertModel, WavLMModel

    config = PECoPTConfig(method="lora")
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
    with pytest.raises(NotImplementedError, match="WavLM and XLS-R / wav2vec 2.0 only"):
        inject_into_model(hubert, config)
    model = WavLMModel(_tiny_wavlm_config())
    inject_into_model(model, config)
    with pytest.raises(RuntimeError, match="already injected"):
        inject_into_model(model, config)
    monkeypatch.setattr(transformers, "__version__", "5.22.1")
    with pytest.raises(RuntimeError, match="copies transformers 5.17"):
        inject_into_model(WavLMModel(_tiny_wavlm_config()), config)


def test_target_modules_are_validated_and_ordered():
    cfg = PECoPTConfig(method="lora", lora_target_modules=["v_proj", "q_proj"])
    assert cfg.lora_target_modules == ["q_proj", "v_proj"]
    for bad in ([], ["q_proj", "q_proj"], ["intermediate_dense"]):
        with pytest.raises(ValidationError):
            PECoPTConfig(method="lora", lora_target_modules=bad)


def test_lora_variants_and_fingerprint():
    from pipeline.common.schema import load_params

    _, params = load_params("params-wavlm.yaml", ["configs/variants/lora.yaml"])
    assert params.run == "wavlm-large-lora-si-ta-200h-v2"
    cfg = params.pretrain.pecopt
    assert cfg.model_dump() == PECoPTConfig(method="lora").model_dump()
    dump = cfg.fingerprint_dump()
    assert {"adapter_lr", "head_lr", "head_warmup_updates", "adapter_weight_decay"} <= set(dump)
    assert not any(k.startswith("gc_lora_alpha") for k in dump)

    _, smoke = load_params(
        "params-wavlm.yaml",
        [f"configs/variants/{v}.yaml" for v in ("lora", "smoke-1h", "lora-smoke")],
    )
    assert smoke.run == "wavlm-large-lora-si-ta-1h-v2-smoke"
    assert smoke.pretrain.pecopt.head_warmup_updates == 20
