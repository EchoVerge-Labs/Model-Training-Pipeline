"""train() with GC-LoRA on a tiny local WavLM: real Shar shards + labels, on the GPU.
The adapters keep their zero B through the head warm-up and move after it; the optimizer
holds exactly the adapters and the head, each on its own schedule."""

import pytest

pytest.importorskip("lhotse")
from safetensors.torch import load_file

from pipeline.pecopt import PECoPTConfig
from pipeline.training.masked_prediction import group_lr, train
from tests.test_train_e2e_wavlm import _params, _setup


def _gc_lora_params(tmp_path, base, shars, labels_path):
    params = _params(tmp_path, base, shars, labels_path, max_updates=6)
    params.pretrain.pecopt = PECoPTConfig(
        method="gc_lora", gc_lora_kernel_size=5, head_warmup_updates=2, adapter_lr=1e-3
    )
    return params


def test_head_warmup_then_adapters_train(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    params = _gc_lora_params(tmp_path, base, shars, labels_path)
    train(params)
    assert "gc_lora injected into 2 layers" in capsys.readouterr().out
    rows = (params.reports_dir / "pretrain_pe_layers.csv").read_text().splitlines()
    assert rows[0] == "step,layer_00,layer_01"
    last = [float(v) for v in rows[-1].split(",")[1:]]
    assert len(rows) > 1 and all(v > 0 for v in last)  # every layer reports, and has moved

    def adapter_b(folder):
        weights = load_file(tmp_path / "out" / folder / "gc_lora.safetensors")
        bs = [v for k, v in weights.items() if k.endswith("gc_lora.lora_B.weight")]
        assert len(bs) == 2
        return bs

    assert all(not b.any() for b in adapter_b("checkpoint-2"))  # head warm-up: untouched
    assert all(b.any() for b in adapter_b("checkpoint-4"))  # then they train
    assert all(b.any() for b in adapter_b("."))  # and the final save has them too


def test_a_head_warmup_as_long_as_the_run_is_the_head_only_reference(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    params = _gc_lora_params(tmp_path, base, shars, labels_path)
    params.pretrain.pecopt.head_warmup_updates = 6  # the whole run: head only
    train(params)
    weights = load_file(tmp_path / "out" / "gc_lora.safetensors")
    assert not any(v.any() for k, v in weights.items() if k.endswith("lora_B.weight"))

    params.pretrain.output_dir = str(tmp_path / "refused")
    params.pretrain.pecopt.head_warmup_updates = 5  # + warmup_updates 1: no adapter schedule
    with pytest.raises(ValueError, match="leave the adapters no update"):
        train(params)


def test_each_pe_group_follows_its_own_schedule(tmp_path):
    base, shars, labels_path = _setup(tmp_path)
    cfg = _gc_lora_params(tmp_path, base, shars, labels_path).pretrain
    adapters = {"lr_mult": 1.0, "peak_lr": 1e-3, "start": 2}
    head = {"lr_mult": 1.0, "peak_lr": 5e-4, "start": 0}
    assert [group_lr(adapters, s, cfg) for s in (0, 1, 2)] == [0.0, 0.0, 0.0]
    assert group_lr(adapters, 3, cfg) == pytest.approx(1e-3)  # warmup_updates=1, then hold
    assert group_lr(head, 1, cfg) == pytest.approx(5e-4)
    full = {"lr_mult": 10.0}
    assert group_lr(full, 1, cfg) == pytest.approx(cfg.peak_lr * 10.0)


def test_resume_restores_the_adapters_and_their_optimizer_state(tmp_path, monkeypatch, capsys):
    import json

    import torch

    from pipeline.common.checkpoints import STATE_FILE
    from pipeline.common.tracking import RUN_FILE, run_record
    from pipeline.models.registry import get_model_spec
    from pipeline.training.masked_prediction import build_masked_model

    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    first = _gc_lora_params(tmp_path, base, shars, labels_path)
    train(
        first.model_copy(update={"pretrain": first.pretrain.model_copy(update={"max_updates": 4})})
    )
    ckpt = tmp_path / "out" / "checkpoint-4"
    saved = load_file(ckpt / "gc_lora.safetensors")

    # rebuilt the way a resume builds it: the trained adapters are back, bit for bit
    cfg = first.pretrain
    model, _, _ = build_masked_model(get_model_spec("wavlm"), cfg, 6, ckpt)
    now = {k: v for k, v in model.backbone.state_dict().items() if ".gc_lora." in k}
    assert now.keys() == saved.keys() and all(torch.equal(now[k], saved[k]) for k in saved)

    # the old order (load, then inject) is refused instead of silently resetting them
    from pipeline.training.masked_model import MaskedPredictionModel

    plain = MaskedPredictionModel("wavlm", str(base), num_clusters=6)
    with pytest.raises(RuntimeError, match="inject"):
        plain.load_checkpoint(ckpt)

    capsys.readouterr()
    longer = first.model_copy(
        update={
            "run_name": first.model_copy(
                update={"pretrain": first.pretrain.model_copy(update={"max_updates": 4})}
            ).run
        }
    )
    (tmp_path / "out" / RUN_FILE).write_text(json.dumps(run_record(longer)))
    train(longer)
    assert "Resuming from" in capsys.readouterr().out
    final = load_file(tmp_path / "out" / "gc_lora.safetensors")
    assert any(not torch.equal(final[k], saved[k]) for k in saved)  # kept training from there
    state = torch.load(tmp_path / "out" / "checkpoint-6" / STATE_FILE, weights_only=True)
    assert [g["start"] for g in state["optimizer"]["param_groups"]] == [2, 0]


def test_pe_runs_log_their_settings_and_adapter_health(tmp_path):
    import torch

    from pipeline.common.tracking import nondefault_method_params
    from pipeline.models.registry import get_model_spec
    from pipeline.training.masked_prediction import build_masked_model, pe_health_metrics

    base, shars, labels_path = _setup(tmp_path)
    full = _params(tmp_path, base, shars, labels_path, max_updates=6).pretrain
    assert nondefault_method_params(full.model_copy(update={"head_lr_mult": 1.0})) == {}
    cfg = _gc_lora_params(tmp_path, base, shars, labels_path).pretrain
    logged = nondefault_method_params(cfg)
    assert logged["pecopt_method"] == "gc_lora" and logged["pecopt_scaling"] == 16.0

    model, _, _ = build_masked_model(get_model_spec("wavlm"), cfg, 6)
    model.cuda().train()
    x = torch.randn(2, 16000, device="cuda")
    am = torch.ones(2, 16000, dtype=torch.long, device="cuda")
    am[1, 9000:] = 0
    model(x, attention_mask=am)
    metrics = pe_health_metrics(model, x, am, 0.5, 0.25, torch.bfloat16, True)
    assert metrics["train/adapter_grad_norm"] == 0.5
    assert metrics["train/adapter_delta_ratio"] == 0.0  # B starts at zero
    assert metrics["train/gc_lora_conv_std"] > 0 and metrics["train/gc_lora_conv_std_unmasked"] > 0
    assert [metrics[f"train/delta_ratio_unmasked/layer_{i:02d}"] for i in (0, 1)] == [0.0, 0.0]
    assert model.training  # put back in training mode


def test_the_stem_loras_train_after_the_head_warmup(tmp_path, monkeypatch):
    # the trainer freezes the CNN (freeze_feature_encoder: true) before injecting, so the
    # stem LoRAs inside it stay trainable and follow the adapters' schedule
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    params = _gc_lora_params(tmp_path, base, shars, labels_path)
    params.pretrain.pecopt = params.pretrain.pecopt.model_copy(update={"gc_lora_stem": True})
    assert params.pretrain.freeze_feature_encoder
    train(params)

    def stem_b(folder):
        weights = load_file(tmp_path / "out" / folder / "gc_lora.safetensors")
        bs = [v for k, v in weights.items() if k.endswith("conv.gc_lora.lora_B")]
        assert bs
        return bs

    assert all(not b.any() for b in stem_b("checkpoint-2"))  # head warm-up: untouched
    assert all(b.any() for b in stem_b("."))
