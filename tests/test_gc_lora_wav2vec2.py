"""GC-LoRA on wav2vec 2.0 encoders (XLS-R): the out_proj forward-hook attachment."""

import json

import pytest
import torch

from pipeline.common.device import get_device
from pipeline.pecopt import PECoPTConfig, apply_pecopt, load_encoder_state, save_encoder


def _tiny_config(stable_layer_norm=True, attn="eager"):
    from transformers import Wav2Vec2Config

    config = Wav2Vec2Config(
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
        feat_extract_norm="layer" if stable_layer_norm else "group",
        conv_bias=True,
        num_codevectors_per_group=16,
        num_codevector_groups=2,
        codevector_dim=32,
        proj_codevector_dim=32,
    )
    config._attn_implementation = attn
    return config


def _audio(device, dtype=torch.float64):
    torch.manual_seed(1)
    x = torch.randn(2, 4000, device=device, dtype=dtype)
    am = torch.ones(2, 4000, dtype=torch.long, device=device)
    am[1, 2500:] = 0
    return x, am


def _randomise_b(model):
    from pipeline.pecopt.gc_lora import adapter_modules, stem_modules

    torch.manual_seed(2)
    with torch.no_grad():
        for m in adapter_modules(model).values():
            torch.nn.init.normal_(m.lora_B.weight, std=0.1)
        for s in stem_modules(model).values():
            torch.nn.init.normal_(s.lora_B, std=0.01)


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
@pytest.mark.parametrize("stable_layer_norm", [True, False])
def test_injection_is_exact_at_init_and_trains_only_the_branches(stable_layer_norm, attn):
    from transformers import Wav2Vec2Model

    from pipeline.pecopt.gc_lora import adapter_modules

    device = get_device()
    torch.manual_seed(0)
    config = _tiny_config(stable_layer_norm, attn)
    stock = Wav2Vec2Model(config).to(device).double().eval()
    patched = Wav2Vec2Model(config).to(device).double().eval()
    patched.load_state_dict(stock.state_dict())
    assert apply_pecopt(patched, PECoPTConfig(method="gc_lora")) == 2
    patched.double()

    x, am = _audio(device)
    with torch.no_grad():
        ref = stock(x, attention_mask=am, output_hidden_states=True).hidden_states
        got = patched(x, attention_mask=am, output_hidden_states=True).hidden_states
    for a, b in zip(ref, got):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)

    trainable = {n for n, p in patched.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith("encoder.layers.") for n in trainable)
    assert all(".attention.gc_lora." in n for n in trainable)
    # the base model's own keys are unchanged; the adapters are extra keys
    assert set(stock.state_dict()) == {k for k in patched.state_dict() if ".gc_lora." not in k}

    _randomise_b(patched)
    patched(x, attention_mask=am).last_hidden_state.square().sum().backward()
    branches = list(adapter_modules(patched).values())
    assert all(
        p.grad is not None and p.grad.abs().max() > 0 for m in branches for p in m.parameters()
    )


def test_padding_does_not_reach_the_valid_frames():
    from transformers import Wav2Vec2Model

    device = get_device()
    torch.manual_seed(0)
    model = Wav2Vec2Model(_tiny_config()).to(device)
    apply_pecopt(model, PECoPTConfig(method="gc_lora"))
    model.double().eval()
    _randomise_b(model)
    x, am = _audio(device)
    other = x.clone()
    other[1, 2500:] = 1e3 * torch.randn_like(other[1, 2500:])  # other padding content
    with torch.no_grad():
        batch = model(x, attention_mask=am).last_hidden_state
        repadded = model(other, attention_mask=am).last_hidden_state
        alone = model(x[1:, :2500], attention_mask=am[1:, :2500]).last_hidden_state
    frames = alone.shape[1]
    # what sits in the padding changes nothing, bit for bit
    assert torch.equal(batch[:, :frames], repadded[:, :frames])
    # and a padded utterance gets what it gets alone, up to the fp32 GroupNorm statistics
    torch.testing.assert_close(batch[1:, :frames], alone, atol=1e-5, rtol=1e-5)


def test_dispatch_keeps_wavlm_on_its_own_module():
    from transformers import Wav2Vec2ForPreTraining, Wav2Vec2Model, WavLMConfig, WavLMModel

    from pipeline.pecopt import _method_module

    assert _method_module("gc_lora", WavLMModel(WavLMConfig(num_hidden_layers=1))).__name__ == (
        "pipeline.pecopt.gc_lora"
    )
    config = _tiny_config()
    for model in (Wav2Vec2Model(config), Wav2Vec2ForPreTraining(config)):
        assert _method_module("gc_lora", model).__name__ == "pipeline.pecopt.gc_lora_wav2vec2"


def test_out_proj_outside_the_encoder_forward_is_refused_and_hooks_are_counted():
    from transformers import Wav2Vec2Model

    from pipeline.pecopt.gc_lora_wav2vec2 import hook_calls

    device = get_device()
    model = Wav2Vec2Model(_tiny_config()).to(device)
    apply_pecopt(model, PECoPTConfig(method="gc_lora"))
    model.eval()
    x, am = _audio(device, torch.float32)
    before = hook_calls(model)
    with torch.no_grad():
        model(x, attention_mask=am)
    assert [a - b for a, b in zip(hook_calls(model), before)] == [1, 1]
    with pytest.raises(RuntimeError, match="outside the encoder"):
        model.encoder.layers[0].attention.out_proj(torch.randn(1, 3, 64, device=device))


def test_the_hooks_refuse_another_transformers_version(monkeypatch):
    import transformers
    from transformers import Wav2Vec2Model

    model = Wav2Vec2Model(_tiny_config())
    monkeypatch.setattr(transformers, "__version__", "5.22.1")
    with pytest.raises(RuntimeError, match="rely on transformers 5.17"):
        apply_pecopt(model, PECoPTConfig(method="gc_lora"))


@pytest.mark.parametrize("stem", [False, True])
def test_a_pretraining_checkpoint_round_trips_into_the_downstream_encoder(tmp_path, stem):
    """Saved from Wav2Vec2ForPreTraining (what the contrastive trainer saves), loaded as the
    Wav2Vec2Model a downstream loader builds: same outputs, base weights untouched."""
    from safetensors.torch import load_file
    from transformers import Wav2Vec2ForPreTraining, Wav2Vec2Model

    from pipeline.pecopt.gc_lora_wav2vec2 import save_pretrained

    device = get_device()
    pe = PECoPTConfig(method="gc_lora", gc_lora_stem=stem)
    torch.manual_seed(0)
    base = Wav2Vec2ForPreTraining(_tiny_config())
    base.save_pretrained(tmp_path / "base")
    trained = Wav2Vec2ForPreTraining.from_pretrained(tmp_path / "base")
    trained.freeze_feature_encoder()
    apply_pecopt(trained, pe)
    _randomise_b(trained)
    record = save_pretrained(trained, tmp_path / "ckpt")

    saved = json.loads((tmp_path / "ckpt" / "pecopt.json").read_text())
    assert saved == record
    assert record["encoder_class"] == "Wav2Vec2Model"
    assert record["patch"] == "wav2vec2-out-proj-forward-hook-v1"
    assert record["stem"] is stem and record["lora_b_abs_max"] > 0
    assert record.get("stem_patch") == ("wav2vec2-cnn-conv-weight-lora-v1" if stem else None)
    adapters = load_file(tmp_path / "ckpt" / "gc_lora.safetensors")
    assert adapters and all(k.startswith(("encoder.", "feature_extractor.")) for k in adapters)
    backbone = load_file(tmp_path / "ckpt" / "model.safetensors")
    reference = load_file(tmp_path / "base" / "model.safetensors")
    assert backbone.keys() == reference.keys()
    assert all(torch.equal(backbone[k], reference[k]) for k in reference)

    downstream = Wav2Vec2Model.from_pretrained(tmp_path / "ckpt").to(device)
    apply_pecopt(downstream, pe)
    load_encoder_state(downstream, tmp_path / "ckpt")
    downstream.eval()
    trained.wav2vec2.to(device).eval()
    x, am = _audio(device, torch.float32)
    with torch.no_grad():
        ref = trained.wav2vec2(x, attention_mask=am).last_hidden_state
        got = downstream(x, attention_mask=am).last_hidden_state
    torch.testing.assert_close(got, ref, atol=0, rtol=0)

    # save_encoder from the downstream encoder writes the same adapters
    assert save_encoder(downstream, tmp_path / "again")["sha256"] == record["sha256"]


def test_a_checkpoint_from_another_setting_or_patch_is_refused(tmp_path):
    from transformers import Wav2Vec2Model

    torch.manual_seed(0)
    model = Wav2Vec2Model(_tiny_config())
    apply_pecopt(model, PECoPTConfig(method="gc_lora"))
    save_encoder(model, tmp_path)

    other = Wav2Vec2Model(_tiny_config())
    apply_pecopt(other, PECoPTConfig(method="gc_lora", gc_lora_stem=True))
    with pytest.raises(ValueError, match="stem"):
        load_encoder_state(other, tmp_path)

    record = json.loads((tmp_path / "pecopt.json").read_text())
    record["patch"] = "wavlm-mha-identity-out-proj-v1"
    (tmp_path / "pecopt.json").write_text(json.dumps(record))
    fresh = Wav2Vec2Model(_tiny_config())
    apply_pecopt(fresh, PECoPTConfig(method="gc_lora"))
    with pytest.raises(ValueError, match="patch"):
        load_encoder_state(fresh, tmp_path)
