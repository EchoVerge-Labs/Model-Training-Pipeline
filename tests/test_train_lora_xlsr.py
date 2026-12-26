"""LoRA in the contrastive trainer (XLS-R): only A and B train, the checkpoints hold the base
weights plus the adapters, and a resume restores them."""

import json

import torch
from safetensors.torch import load_file
from transformers import Wav2Vec2ForPreTraining

from pipeline.common.checkpoints import STATE_FILE
from pipeline.pecopt import PECoPTConfig
from tests.test_resume import _hand_over, _make_base, _params, _run


def _lora_params(tmp_path, base, **pretrain):
    params = _params(tmp_path, base, **pretrain)
    params.pretrain.pecopt = PECoPTConfig(
        method="lora", lora_rank=4, lora_alpha=8.0, adapter_lr=1e-3, head_warmup_updates=0
    )
    return params


def test_only_a_and_b_train_and_the_checkpoint_keeps_the_base_weights(tmp_path):
    base = _make_base(tmp_path)
    _run(_lora_params(tmp_path, base), tmp_path)
    ckpt = tmp_path / "out" / "checkpoint-3"

    saved, reference = load_file(ckpt / "model.safetensors"), load_file(base / "model.safetensors")
    assert saved.keys() == reference.keys()
    assert all(torch.equal(saved[k], reference[k]) for k in reference)

    record = json.loads((ckpt / "pecopt.json").read_text())
    assert record["encoder_class"] == "Wav2Vec2Model" and record["layers"] == 2
    assert record["base_model"] == str(base)
    assert record["lora_b_abs_max"] > 0  # B trained
    adapters = load_file(ckpt / "lora.safetensors")
    assert len(adapters) == 8 and all(k.startswith("encoder.layers.") for k in adapters)
    assert (tmp_path / "out" / "pecopt.json").exists()  # the final save too

    state = torch.load(ckpt / STATE_FILE, weights_only=True)
    (group,) = state["optimizer"]["param_groups"]
    assert len(group["params"]) == len(adapters) and group["weight_decay"] == 0.0

    layers = (tmp_path / "reports" / "pretrain_pe_layers.csv").read_text().splitlines()
    assert layers[0] == "step,layer_00,layer_01" and len(layers) == 4
    assert all(float(v) > 0 for v in layers[-1].split(",")[1:])


def test_resume_restores_the_adapters_and_their_optimizer_state(tmp_path, capsys):
    from pipeline.training.contrastive import setup_training_method

    base = _make_base(tmp_path)
    first = _lora_params(tmp_path, base, max_updates=3)
    _run(first, tmp_path)
    ckpt = tmp_path / "out" / "checkpoint-3"
    saved = load_file(ckpt / "lora.safetensors")

    model = Wav2Vec2ForPreTraining.from_pretrained(ckpt)
    setup_training_method(model, first.pretrain, ckpt)
    now = {
        k: v for k, v in model.wav2vec2.state_dict().items() if k.endswith((".lora_A", ".lora_B"))
    }
    assert now.keys() == saved.keys() and all(torch.equal(now[k], saved[k]) for k in saved)

    capsys.readouterr()
    longer = _lora_params(tmp_path, base, max_updates=5, save_every_updates=5)
    _hand_over(tmp_path / "out", longer)
    assert _run(longer, tmp_path) == 5
    assert "Resuming automatically from" in capsys.readouterr().out
    final = load_file(tmp_path / "out" / "lora.safetensors")
    assert any(not torch.equal(final[k], saved[k]) for k in saved)
    state = torch.load(tmp_path / "out" / "checkpoint-5" / STATE_FILE, weights_only=True)
    # restored, not restarted: 3 updates before the resume plus 2 after (LayerDrop can skip a
    # parameter's step, so not exactly 5); a fresh optimizer would have taken 2 at most
    assert 2 < max(s["step"] for s in state["optimizer"]["state"].values()) <= 5
