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
    train(_gc_lora_params(tmp_path, base, shars, labels_path))
    assert "gc_lora injected into 2 layers" in capsys.readouterr().out

    def adapter_b(folder):
        weights = load_file(tmp_path / "out" / folder / "gc_lora.safetensors")
        bs = [v for k, v in weights.items() if k.endswith("gc_lora.lora_B.weight")]
        assert len(bs) == 2
        return bs

    assert all(not b.any() for b in adapter_b("checkpoint-2"))  # head warm-up: untouched
    assert all(b.any() for b in adapter_b("checkpoint-4"))  # then they train
    assert all(b.any() for b in adapter_b("."))  # and the final save has them too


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
