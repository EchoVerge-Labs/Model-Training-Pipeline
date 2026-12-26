"""LoRA on wav2vec 2.0 encoders (XLS-R): exact at init, the recorded hidden states include it,
only A and B train, and the checkpoint round trip."""

import json

import pytest
import torch
from safetensors.torch import load_file

from pipeline.common.device import get_device
from pipeline.pecopt import PECoPTConfig, apply_pecopt, load_encoder_state, save_encoder
from pipeline.pecopt.lora import LoRALinear, adapter_modules, hook_calls
from tests.test_gc_lora_wav2vec2 import _audio, _tiny_config


def _config(rank=4, **kwargs):
    return PECoPTConfig(method="lora", lora_rank=rank, lora_alpha=2.0 * rank, **kwargs)


def _randomise_b(model):
    torch.manual_seed(2)
    with torch.no_grad():
        for m in adapter_modules(model).values():
            torch.nn.init.normal_(m.lora_B, std=0.1)


def _hidden(model, x, am):
    with torch.no_grad():
        return model(x, attention_mask=am, output_hidden_states=True).hidden_states


def test_parameter_count_on_xlsr_dimensions():
    config = PECoPTConfig(method="lora")  # rank 8, q_proj and v_proj
    dim = 1024  # XLS-R 300M's hidden size
    layer = len(config.lora_target_modules) * config.lora_rank * 2 * dim
    assert 24 * layer == 786_432


@pytest.mark.parametrize("stable_layer_norm", [True, False])
def test_exact_at_init_and_in_the_recorded_states(stable_layer_norm):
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
    assert len(adapter_modules(patched)) == 4  # q_proj and v_proj in 2 layers
    patched.double()
    for a, b in zip(_hidden(stock, x, am), _hidden(patched, x, am)):
        assert torch.equal(a, b)
    assert hook_calls(patched) == [1, 1]

    _randomise_b(patched)
    ref, got = _hidden(stock, x, am), _hidden(patched, x, am)
    assert len(got) == 3 and torch.equal(ref[0], got[0])
    for a, b in zip(ref[1:], got[1:]):  # SLSB probes these
        assert not torch.allclose(a, b)

    # the same output as a stock model whose weights have the update merged in
    with torch.no_grad():
        for name, module in adapter_modules(patched).items():
            stock.get_submodule(name).weight += module.delta()
    for a, b in zip(_hidden(stock, x, am), _hidden(patched, x, am)):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_only_a_and_b_train_and_every_one_gets_a_gradient():
    from transformers import Wav2Vec2Model

    device = get_device()
    torch.manual_seed(0)
    model = Wav2Vec2Model(_tiny_config()).to(device).eval()
    apply_pecopt(model, _config())
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.endswith((".lora_A", ".lora_B")) for n in trainable)
    assert all(isinstance(m, LoRALinear) for m in adapter_modules(model).values())
    _randomise_b(model)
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
    _randomise_b(trained)
    record = save_encoder(trained, tmp_path / "ckpt")
    assert record["method"] == "lora" and record["layers"] == 2
    assert record["encoder_class"] == "Wav2Vec2Model"
    assert record["patch"] == "wav2vec2-attention-lora-linear-v1"

    plain = Wav2Vec2Model.from_pretrained(tmp_path / "ckpt").state_dict()
    original = Wav2Vec2Model.from_pretrained(base).state_dict()
    assert plain.keys() == original.keys()
    assert all(torch.equal(plain[k], original[k]) for k in plain)
    assert len(load_file(tmp_path / "ckpt" / "lora.safetensors")) == 2 * 2 * 2

    restored = Wav2Vec2Model.from_pretrained(base)
    apply_pecopt(restored, _config())
    load_encoder_state(restored, tmp_path / "ckpt")
    now, then = restored.state_dict(), trained.state_dict()
    assert all(torch.equal(now[k], then[k]) for k in then)

    wrong = Wav2Vec2Model.from_pretrained(base)
    apply_pecopt(wrong, _config(rank=2))
    with pytest.raises(ValueError, match="does not match this run"):
        load_encoder_state(wrong, tmp_path / "ckpt")
    record_path = tmp_path / "ckpt" / "pecopt.json"
    record_path.write_text(json.dumps({**json.loads(record_path.read_text()), "sha256": "0"}))
    with pytest.raises(ValueError, match="sha256"):
        load_encoder_state(restored, tmp_path / "ckpt")


def test_a_second_injection_is_refused():
    from transformers import Wav2Vec2Model

    model = Wav2Vec2Model(_tiny_config())
    apply_pecopt(model, _config())
    with pytest.raises(RuntimeError, match="already injected"):
        apply_pecopt(model, _config())


def test_the_xlsr_lora_variant():
    from pipeline.common.schema import load_params

    _, params = load_params("params-xlsr.yaml", ["configs/variants/lora.yaml"])
    assert params.run == "xlsr300m-lora-si-ta-200h-v2"
    cfg = params.pretrain.pecopt
    assert (cfg.lora_rank, cfg.lora_alpha, cfg.head_warmup_updates) == (8, 16.0, 0)
    assert cfg.lora_target_modules == ["q_proj", "v_proj"]
