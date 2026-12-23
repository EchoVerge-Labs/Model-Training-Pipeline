"""GC-LoRA PE-CoPT in the contrastive trainer (XLS-R, wav2vec2): only the adapters train, the
checkpoints hold the base weights plus the adapters, and a resume restores them."""

import json

import pytest
import torch
from safetensors.torch import load_file
from transformers import Wav2Vec2ForPreTraining

from pipeline.common.checkpoints import STATE_FILE
from pipeline.pecopt import PECoPTConfig
from tests.test_resume import _hand_over, _make_base, _params, _run


def _gc_lora_params(tmp_path, base, stem=False, **pretrain):
    params = _params(tmp_path, base, **pretrain)
    params.pretrain.pecopt = PECoPTConfig(
        method="gc_lora", adapter_lr=1e-3, head_warmup_updates=0, gc_lora_stem=stem
    )
    return params


@pytest.mark.parametrize("stem", [False, True])
def test_only_the_adapters_train_and_the_checkpoint_keeps_the_base_weights(tmp_path, stem):
    base = _make_base(tmp_path)
    _run(_gc_lora_params(tmp_path, base, stem=stem), tmp_path)
    ckpt = tmp_path / "out" / "checkpoint-3"

    # model.safetensors is the base model's, quantizer and heads included, bit for bit
    saved, reference = load_file(ckpt / "model.safetensors"), load_file(base / "model.safetensors")
    assert saved.keys() == reference.keys()
    assert all(torch.equal(saved[k], reference[k]) for k in reference)

    record = json.loads((ckpt / "pecopt.json").read_text())
    assert record["encoder_class"] == "Wav2Vec2Model" and record["layers"] == 2
    assert record["patch"] == "wav2vec2-out-proj-forward-hook-v1"
    assert record["base_model"] == str(base) and record["stem"] is stem
    assert record["lora_b_abs_max"] > 0  # the adapters trained
    adapters = load_file(ckpt / "gc_lora.safetensors")
    assert any(".attention.gc_lora.lora_B." in k for k in adapters)
    assert any(".conv.gc_lora.lora_B" in k for k in adapters) is stem
    assert (tmp_path / "out" / "pecopt.json").exists()  # the final save too

    state = torch.load(ckpt / STATE_FILE, weights_only=True)
    (group,) = state["optimizer"]["param_groups"]
    assert len(group["params"]) == len(adapters) and group["weight_decay"] == 0.0

    layers = (tmp_path / "reports" / "pretrain_pe_layers.csv").read_text().splitlines()
    assert layers[0] == "step,layer_00,layer_01" and len(layers) == 4
    assert all(float(v) > 0 for v in layers[-1].split(",")[1:])


def test_the_adapters_follow_their_own_peak_lr(tmp_path):
    base = _make_base(tmp_path)
    _run(_gc_lora_params(tmp_path, base, max_updates=3, warmup_updates=1), tmp_path)
    rows = (tmp_path / "reports" / "pretrain_curves.csv").read_text().splitlines()[1:]
    lrs = [float(r.split(",")[6]) for r in rows]
    assert lrs[0] == 0.0 and lrs[1] == pytest.approx(1e-3)  # adapter_lr, not peak_lr 5e-5


def test_resume_restores_the_adapters_and_their_optimizer_state(tmp_path, capsys):
    from pipeline.training.contrastive import setup_training_method

    base = _make_base(tmp_path)
    first = _gc_lora_params(tmp_path, base, max_updates=3)
    _run(first, tmp_path)
    ckpt = tmp_path / "out" / "checkpoint-3"
    saved = load_file(ckpt / "gc_lora.safetensors")

    # rebuilt the way a resume builds it: the trained adapters are back, bit for bit
    model = Wav2Vec2ForPreTraining.from_pretrained(ckpt)
    setup_training_method(model, first.pretrain, ckpt)
    now = {k: v for k, v in model.wav2vec2.state_dict().items() if ".gc_lora." in k}
    assert now.keys() == saved.keys() and all(torch.equal(now[k], saved[k]) for k in saved)

    capsys.readouterr()
    longer = _gc_lora_params(tmp_path, base, max_updates=5, save_every_updates=5)
    _hand_over(tmp_path / "out", longer)
    assert _run(longer, tmp_path) == 5
    assert "Resuming automatically from" in capsys.readouterr().out
    final = load_file(tmp_path / "out" / "gc_lora.safetensors")
    assert any(not torch.equal(final[k], saved[k]) for k in saved)  # kept training from there
    state = torch.load(tmp_path / "out" / "checkpoint-5" / STATE_FILE, weights_only=True)
    # restored, then 2 more updates: a fresh optimizer could not count past 2 (LayerDrop
    # skips a layer's adapters in some updates, so not every tensor reaches 5)
    assert max(s["step"] for s in state["optimizer"]["state"].values()) == 5


def test_full_copt_still_trains_everything_but_the_frozen_cnn(tmp_path):
    from pipeline.training.contrastive import setup_training_method

    base = _make_base(tmp_path)
    params = _params(tmp_path, base)
    model = Wav2Vec2ForPreTraining.from_pretrained(base)
    assert setup_training_method(model, params.pretrain) == 0
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    assert frozen == {
        n
        for n, _ in model.wav2vec2.feature_extractor.named_parameters(
            prefix="wav2vec2.feature_extractor"
        )
    }


def test_a_contrastive_pe_run_has_no_head_warmup():
    from pathlib import Path

    from pipeline.common.schema import load_params

    root = Path(__file__).resolve().parent.parent
    _, params = load_params(
        str(root / "params-xlsr.yaml"), [str(root / "configs/variants/gclora.yaml")]
    )
    assert params.pretrain.pecopt.method == "gc_lora"
    assert params.pretrain.pecopt.head_warmup_updates == 0
    raw = params.model_dump()
    raw["pretrain"]["pecopt"]["head_warmup_updates"] = 500
    with pytest.raises(ValueError, match="head_warmup_updates must be 0"):
        type(params).model_validate(raw)
