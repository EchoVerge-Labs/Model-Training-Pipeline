"""Residual adapters on wav2vec 2.0 encoders (XLS-R): exact at init, the recorded hidden states
include them, only they train, and the checkpoint round trip."""

import json

import pytest
import torch
from safetensors.torch import load_file

from pipeline.common.device import get_device
from pipeline.pecopt import PECoPTConfig, apply_pecopt, load_encoder_state, save_encoder
from pipeline.pecopt.residual_adapter import ResidualAdapter, adapter_modules, hook_calls
from tests.test_gc_lora_wav2vec2 import _audio, _tiny_config


def _config(dim=8, **kwargs):
    return PECoPTConfig(method="residual_adapter", adapter_bottleneck_dim=dim, **kwargs)


def _randomise_up(model):
    torch.manual_seed(2)
    with torch.no_grad():
        for m in adapter_modules(model).values():
            torch.nn.init.normal_(m.up.weight, std=0.1)


def _hidden(model, x, am):
    with torch.no_grad():
        return model(x, attention_mask=am, output_hidden_states=True).hidden_states


def test_parameter_count_on_xlsr_dimensions():
    assert 24 * sum(p.numel() for p in ResidualAdapter(1024, 16).parameters()) == 860_544


@pytest.mark.parametrize("stable_layer_norm", [True, False])
def test_one_adapter_per_layer_exact_at_init_and_in_the_recorded_states(stable_layer_norm):
    from transformers import Wav2Vec2Model

    device = get_device()
    torch.manual_seed(0)
    config = _tiny_config(stable_layer_norm)
    stock = Wav2Vec2Model(config).to(device).double().eval().requires_grad_(False)
    patched = Wav2Vec2Model(config).to(device).double().eval()
    patched.load_state_dict(stock.state_dict())
    x, am = _audio(device)
    _hidden(patched, x, am)  # transformers installs its recording hooks before the injection
    assert apply_pecopt(patched, _config()) == 2
    assert len(adapter_modules(patched)) == 2
    patched.double()
    for a, b in zip(_hidden(stock, x, am), _hidden(patched, x, am)):
        assert torch.equal(a, b)
    assert hook_calls(patched) == [1, 1]

    _randomise_up(patched)
    ref, got = _hidden(stock, x, am), _hidden(patched, x, am)
    assert len(got) == 3 and torch.equal(ref[0], got[0])
    for a, b in zip(ref[1:], got[1:]):  # SLSB probes these
        assert not torch.allclose(a, b)

    # the recorded state of layer 1 is that layer's own output plus its adapter
    seen = {}
    layer = patched.encoder.layers[0]
    handle = layer.residual_adapter.register_forward_hook(
        lambda m, args, out: seen.update(before=args[0], after=out)
    )
    states = _hidden(patched, x, am)
    handle.remove()
    assert torch.equal(states[1], seen["after"])
    assert not torch.allclose(states[1], seen["before"])


def test_only_the_adapters_train_and_every_one_gets_a_gradient():
    from transformers import Wav2Vec2Model

    device = get_device()
    torch.manual_seed(0)
    model = Wav2Vec2Model(_tiny_config()).to(device).eval()
    apply_pecopt(model, _config())
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(".residual_adapter." in n for n in trainable)
    _randomise_up(model)
    x, am = _audio(device, torch.float32)
    model(x, attention_mask=am).last_hidden_state.square().sum().backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.abs().max() > 0, name
        else:
            assert p.grad is None, name


def test_checkpoint_keeps_the_backbone_clean_and_restores_the_adapters(tmp_path):
    from transformers import Wav2Vec2Model

    torch.manual_seed(0)
    base = tmp_path / "base"
    Wav2Vec2Model(_tiny_config()).save_pretrained(base)
    trained = Wav2Vec2Model.from_pretrained(base)
    apply_pecopt(trained, _config())
    _randomise_up(trained)
    record = save_encoder(trained, tmp_path / "ckpt")
    assert record["method"] == "residual_adapter" and record["layers"] == 2
    assert record["encoder_class"] == "Wav2Vec2Model"
    assert record["patch"] == "wav2vec2-residual-adapter-forward-v1"

    plain = Wav2Vec2Model.from_pretrained(tmp_path / "ckpt").state_dict()
    original = Wav2Vec2Model.from_pretrained(base).state_dict()
    assert plain.keys() == original.keys()
    assert all(torch.equal(plain[k], original[k]) for k in plain)
    assert len(load_file(tmp_path / "ckpt" / "residual_adapter.safetensors")) == 2 * 6

    restored = Wav2Vec2Model.from_pretrained(base)
    apply_pecopt(restored, _config())
    load_encoder_state(restored, tmp_path / "ckpt")
    now, then = restored.state_dict(), trained.state_dict()
    assert all(torch.equal(now[k], then[k]) for k in then)

    wrong = Wav2Vec2Model.from_pretrained(base)
    apply_pecopt(wrong, _config(dim=4))
    with pytest.raises(ValueError, match="does not match this run"):
        load_encoder_state(wrong, tmp_path / "ckpt")
    record_path = tmp_path / "ckpt" / "pecopt.json"
    record_path.write_text(json.dumps({**json.loads(record_path.read_text()), "sha256": "0"}))
    with pytest.raises(ValueError, match="sha256"):
        load_encoder_state(restored, tmp_path / "ckpt")


@pytest.mark.parametrize("bad", [{"adapter_placement": "after_ffn"}, {"adapter_cnn": True}])
def test_placements_and_the_cnn_adapter_are_refused(bad):
    from transformers import Wav2Vec2Model

    with pytest.raises(NotImplementedError, match="after_layer"):
        apply_pecopt(Wav2Vec2Model(_tiny_config()), _config(**bad))


def test_the_xlsr_adapter_variant():
    from pipeline.common.schema import load_params

    _, params = load_params("params-xlsr.yaml", ["configs/variants/adapter.yaml"])
    assert params.run == "xlsr300m-adapter-si-ta-200h-v2-b16"
    cfg = params.pretrain.pecopt
    assert (cfg.adapter_bottleneck_dim, cfg.adapter_cnn, cfg.head_warmup_updates) == (16, False, 0)
