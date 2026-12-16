"""train() with LoRA on a tiny local WavLM: real Shar shards + labels, on the GPU.
B stays zero through the head warm-up and moves after it; a resume restores the adapters."""

import json

import pytest

pytest.importorskip("lhotse")
import torch
from safetensors.torch import load_file

from pipeline.common.checkpoints import STATE_FILE
from pipeline.common.tracking import RUN_FILE, run_record
from pipeline.models.registry import get_model_spec
from pipeline.pecopt import PECoPTConfig
from pipeline.training.masked_prediction import build_masked_model, train
from tests.test_train_e2e_wavlm import _params, _setup


def _lora_params(tmp_path, base, shars, labels_path):
    params = _params(tmp_path, base, shars, labels_path, max_updates=6)
    params.pretrain.pecopt = PECoPTConfig(method="lora", head_warmup_updates=2, adapter_lr=1e-3)
    return params


def _b(folder):
    weights = load_file(folder / "lora.safetensors")
    bs = [v for k, v in weights.items() if k.endswith(".lora_B")]
    assert len(bs) == 4  # q and v in 2 layers
    return bs


def test_head_warmup_then_adapters_train(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    params = _lora_params(tmp_path, base, shars, labels_path)
    train(params)
    assert "lora injected into 2 layers" in capsys.readouterr().out
    rows = (params.reports_dir / "pretrain_pe_layers.csv").read_text().splitlines()
    assert rows[0] == "step,layer_00,layer_01"
    assert all(float(v) > 0 for v in rows[-1].split(",")[1:])

    out = tmp_path / "out"
    assert all(not b.any() for b in _b(out / "checkpoint-2"))  # head warm-up: untouched
    assert all(b.any() for b in _b(out / "checkpoint-4"))
    assert all(b.any() for b in _b(out))


def test_resume_restores_the_adapters_and_keeps_training_them(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    six = _lora_params(tmp_path, base, shars, labels_path)
    four = six.model_copy(update={"pretrain": six.pretrain.model_copy(update={"max_updates": 4})})
    train(four)
    out = tmp_path / "out"
    ckpt = out / "checkpoint-4"
    saved = load_file(ckpt / "lora.safetensors")

    # rebuilt the way a resume builds it: the trained adapters are back, bit for bit
    model, _, injected = build_masked_model(get_model_spec("wavlm"), six.pretrain, 6, ckpt)
    now = model.backbone.state_dict()
    assert injected == 2 and all(torch.equal(now[k], saved[k]) for k in saved)

    capsys.readouterr()
    longer = six.model_copy(update={"run_name": four.run})  # same run folder, more updates
    (out / RUN_FILE).write_text(json.dumps(run_record(longer)))
    train(longer)
    assert "Resuming from" in capsys.readouterr().out
    final = load_file(out / "lora.safetensors")
    assert any(not torch.equal(final[k], saved[k]) for k in saved)
    state = torch.load(out / "checkpoint-6" / STATE_FILE, weights_only=True)
    assert [g["start"] for g in state["optimizer"]["param_groups"]] == [2, 0]


def test_lora_runs_log_their_settings_and_adapter_health(tmp_path):
    from pipeline.common.tracking import nondefault_method_params
    from pipeline.training.masked_prediction import pe_health_metrics

    base, shars, labels_path = _setup(tmp_path)
    cfg = _lora_params(tmp_path, base, shars, labels_path).pretrain
    logged = nondefault_method_params(cfg)
    assert logged["pecopt_method"] == "lora" and logged["pecopt_scaling"] == 2.0
    assert logged["pecopt_target_modules"] == "q_proj,v_proj"
    assert logged["pecopt_adapter_lr"] == 1e-3 and "pecopt_norm" not in logged

    model, _, _ = build_masked_model(get_model_spec("wavlm"), cfg, 6)
    model.cuda().train()
    x = torch.randn(2, 16000, device="cuda")
    am = torch.ones(2, 16000, dtype=torch.long, device="cuda")
    metrics = pe_health_metrics(model, x, am, 0.5, 0.25, torch.bfloat16, True)
    assert metrics["train/adapter_delta_ratio"] == 0.0
    assert "train/gc_lora_conv_std_unmasked" not in metrics
    assert model.training
