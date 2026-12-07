"""train() with residual adapters on a tiny local WavLM: real Shar shards + labels, on the GPU.
The up-projections stay zero through the head warm-up and move after it; a resume restores the
adapters."""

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

FILE = "residual_adapter.safetensors"


def _adapter_params(tmp_path, base, shars, labels_path, placement="after_layer"):
    params = _params(tmp_path, base, shars, labels_path, max_updates=6)
    params.pretrain.pecopt = PECoPTConfig(
        method="residual_adapter",
        adapter_bottleneck_dim=8,
        adapter_placement=placement,
        head_warmup_updates=2,
        adapter_lr=1e-3,
    )
    return params


def _up(folder):
    weights = load_file(folder / FILE)
    ups = [v for k, v in weights.items() if k.endswith(".residual_adapter.up.weight")]
    assert len(ups) == 2  # one per layer
    return ups


@pytest.mark.parametrize("placement", ["after_layer", "after_attention", "after_ffn"])
def test_head_warmup_then_adapters_train(tmp_path, monkeypatch, capsys, placement):
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    params = _adapter_params(tmp_path, base, shars, labels_path, placement)
    train(params)
    assert "residual_adapter injected into 2 layers" in capsys.readouterr().out
    rows = (params.reports_dir / "pretrain_pe_layers.csv").read_text().splitlines()
    assert rows[0] == "step,layer_00,layer_01"
    assert all(float(v) > 0 for v in rows[-1].split(",")[1:])

    out = tmp_path / "out"
    assert all(not u.any() for u in _up(out / "checkpoint-2"))  # head warm-up: untouched
    assert all(u.any() for u in _up(out / "checkpoint-4"))
    assert all(u.any() for u in _up(out))


def test_resume_restores_the_adapters_and_keeps_training_them(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    six = _adapter_params(tmp_path, base, shars, labels_path)
    four = six.model_copy(update={"pretrain": six.pretrain.model_copy(update={"max_updates": 4})})
    train(four)
    out = tmp_path / "out"
    ckpt = out / "checkpoint-4"
    saved = load_file(ckpt / FILE)

    # rebuilt the way a resume builds it: the trained adapters are back, bit for bit
    model, _, injected = build_masked_model(get_model_spec("wavlm"), six.pretrain, 6, ckpt)
    now = model.backbone.state_dict()
    assert injected == 2 and all(torch.equal(now[k], saved[k]) for k in saved)

    capsys.readouterr()
    longer = six.model_copy(update={"run_name": four.run})  # same run folder, more updates
    (out / RUN_FILE).write_text(json.dumps(run_record(longer)))
    train(longer)
    assert "Resuming from" in capsys.readouterr().out
    final = load_file(out / FILE)
    assert any(not torch.equal(final[k], saved[k]) for k in saved)
    state = torch.load(out / "checkpoint-6" / STATE_FILE, weights_only=True)
    assert [g["start"] for g in state["optimizer"]["param_groups"]] == [2, 0]


def test_adapter_runs_log_their_settings_and_health(tmp_path):
    from pipeline.common.tracking import nondefault_method_params
    from pipeline.training.masked_prediction import pe_health_metrics

    base, shars, labels_path = _setup(tmp_path)
    cfg = _adapter_params(tmp_path, base, shars, labels_path).pretrain
    logged = nondefault_method_params(cfg)
    assert logged["pecopt_method"] == "residual_adapter"
    assert (logged["pecopt_bottleneck_dim"], logged["pecopt_placement"]) == (8, "after_layer")
    assert logged["pecopt_adapter_lr"] == 1e-3 and "pecopt_norm" not in logged

    model, _, _ = build_masked_model(get_model_spec("wavlm"), cfg, 6)
    model.cuda().train()
    x = torch.randn(2, 16000, device="cuda")
    am = torch.ones(2, 16000, dtype=torch.long, device="cuda")
    model(x, attention_mask=am)
    metrics = pe_health_metrics(model, x, am, 0.5, 0.25, torch.bfloat16, True)
    assert metrics["train/adapter_delta_ratio"] == 0.0
    assert "train/gc_lora_conv_std_unmasked" not in metrics
    assert model.training


def test_a_frozen_head_stops_after_its_warmup_while_the_adapters_train(tmp_path, monkeypatch):
    from pipeline.common.checkpoints import HEAD_FILE

    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)

    def run(folder, freeze):
        params = _adapter_params(tmp_path, base, shars, labels_path)
        params.pretrain.output_dir = str(tmp_path / folder)
        params.pretrain.pecopt = params.pretrain.pecopt.model_copy(
            update={"adapter_freeze_head": freeze, "adapter_cnn": True}
        )
        train(params)
        return tmp_path / folder

    def heads_equal(out):
        a, b = (torch.load(out / f"checkpoint-{s}" / HEAD_FILE, weights_only=True) for s in (2, 4))
        return all(torch.equal(a[k], b[k]) for k in a)

    def ups(folder):
        found = [v for k, v in load_file(folder / FILE).items() if k.endswith("adapter.up.weight")]
        assert len(found) == 3  # two layers and the CNN
        return found

    out = run("frozen", True)
    assert heads_equal(out)  # steps 2 and 3 trained the adapters and left the head alone
    assert all(not u.any() for u in ups(out / "checkpoint-2"))
    assert all(u.any() for u in ups(out / "checkpoint-4"))
    assert any(not torch.equal(a, b) for a, b in zip(ups(out / "checkpoint-4"), ups(out)))
    assert not heads_equal(run("unfrozen", False))  # the control: otherwise the head moves


def test_drop_frozen_grads_picks_the_group_by_step():
    from pipeline.training.masked_prediction import drop_frozen_grads

    def grads(step, **pecopt):
        a, h = torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.ones(1))
        a.grad, h.grad = torch.ones(1), torch.ones(1)
        optimizer = torch.optim.AdamW([{"params": [a]}, {"params": [h]}])
        drop_frozen_grads(optimizer, step, PECoPTConfig(**pecopt))
        return a.grad is not None, h.grad is not None

    adapters = {"method": "residual_adapter", "head_warmup_updates": 2}
    assert grads(1, **adapters) == (False, True)
    assert grads(2, **adapters) == (True, True)
    assert grads(1, **adapters, adapter_freeze_head=True) == (False, True)
    assert grads(2, **adapters, adapter_freeze_head=True) == (True, False)
    assert grads(0) == (True, True)  # full CoPT: nothing is dropped
