"""Checkpoint completeness for PE-CoPT: the adapter file is part of a checkpoint."""

import json

from pipeline.common.checkpoints import (
    HEAD_FILE,
    PECOPT_FILE,
    STATE_FILE,
    has_backbone,
    is_complete_checkpoint,
    latest_checkpoint,
)


def _checkpoint(path, weights="model.safetensors", pecopt=True, adapters=True):
    path.mkdir(parents=True)
    for name in ("config.json", HEAD_FILE, STATE_FILE):
        (path / name).write_text("{}")
    if weights:
        (path / weights).write_text("x")
    if pecopt:
        (path / PECOPT_FILE).write_text(json.dumps({"adapter_file": "gc_lora.safetensors"}))
    if adapters:
        (path / "gc_lora.safetensors").write_text("x")
    return path


def test_a_pe_checkpoint_is_complete_only_with_its_adapter_file(tmp_path):
    ok = _checkpoint(tmp_path / "checkpoint-2")
    gone = _checkpoint(tmp_path / "checkpoint-4", adapters=False)
    assert is_complete_checkpoint(ok, parameter_efficient=True)
    assert not has_backbone(gone) and not is_complete_checkpoint(gone, parameter_efficient=True)
    assert latest_checkpoint(tmp_path, parameter_efficient=True)[0] == 2


def test_the_adapter_file_alone_is_not_a_backbone(tmp_path):
    assert not has_backbone(_checkpoint(tmp_path / "c", weights=None))


def test_a_pe_run_needs_pecopt_json_and_a_full_run_does_not(tmp_path):
    plain = _checkpoint(tmp_path / "checkpoint-2", pecopt=False, adapters=False)
    assert is_complete_checkpoint(plain)
    assert not is_complete_checkpoint(plain, parameter_efficient=True)
    assert has_backbone(_checkpoint(tmp_path / "s", weights="model-00001-of-00002.safetensors"))


def test_ckpt_and_bench_refuse_a_pe_checkpoint_slsb_cannot_load(tmp_path):
    import pytest

    from pipeline.eval.slsb import SlsbNotFound, loader_warnings, require_pe_capable

    trained = _checkpoint(tmp_path / "trained")
    (trained / PECOPT_FILE).write_text(
        json.dumps({"adapter_file": "gc_lora.safetensors", "lora_b_abs_max": 0.1})
    )
    head_only = _checkpoint(tmp_path / "head_only")
    (head_only / PECOPT_FILE).write_text(
        json.dumps({"adapter_file": "gc_lora.safetensors", "lora_b_abs_max": 0.0})
    )
    plain = _checkpoint(tmp_path / "plain", pecopt=False, adapters=False)

    with pytest.raises(SlsbNotFound, match="frozen base"):
        require_pe_capable(trained, "0.5.0")
    require_pe_capable(trained, "0.5.1")
    with pytest.raises(SlsbNotFound, match="never trained"):
        require_pe_capable(head_only, "0.5.1")
    stem = _checkpoint(tmp_path / "stem")
    (stem / PECOPT_FILE).write_text(
        json.dumps({"adapter_file": "gc_lora.safetensors", "lora_b_abs_max": 0.1, "stem": True})
    )
    with pytest.raises(SlsbNotFound, match="stem"):
        require_pe_capable(stem, "0.5.1")
    require_pe_capable(stem, "0.5.2")
    xlsr = _checkpoint(tmp_path / "xlsr")
    (xlsr / PECOPT_FILE).write_text(
        json.dumps(
            {
                "adapter_file": "gc_lora.safetensors",
                "lora_b_abs_max": 0.1,
                "encoder_class": "Wav2Vec2Model",
            }
        )
    )
    with pytest.raises(SlsbNotFound, match="wav2vec 2.0"):
        require_pe_capable(xlsr, "0.5.2")
    require_pe_capable(xlsr, "0.5.3")
    require_pe_capable(plain, "0.5.0")  # full CoPT and HF ids are not affected
    require_pe_capable("microsoft/wavlm-large", "0.5.0")
    stderr = "ok\nSome weights of X were not used when initializing Y: [a]\nfine\n"
    assert loader_warnings(stderr) == ["Some weights of X were not used when initializing Y: [a]"]


def test_pe_results_must_show_the_adapters_were_loaded(tmp_path):
    import pytest

    from pipeline.eval.slsb import SlsbNotFound, require_adapters_loaded

    ckpt = _checkpoint(tmp_path / "trained")
    record = {"method": "gc_lora", "format_version": 1, "sha256": "ab12"}
    (ckpt / PECOPT_FILE).write_text(json.dumps(record))
    require_adapters_loaded(
        ckpt, {"upstream_loader": "pecopt:gc_lora:v1", "adapter_sha256": "ab12"}
    )
    for summary in (
        {},  # slsb < 0.5.1 records nothing: it scored the base model
        {"upstream_loader": "stock", "adapter_sha256": None},
        {"upstream_loader": "pecopt:gc_lora:v1", "adapter_sha256": "ffff"},  # other adapters
    ):
        with pytest.raises(SlsbNotFound, match="adapters were loaded"):
            require_adapters_loaded(ckpt, summary)
    plain = _checkpoint(tmp_path / "plain", pecopt=False, adapters=False)
    require_adapters_loaded(plain, {})  # full CoPT and HF ids need no evidence


def test_residual_adapters_on_wav2vec2_need_a_newer_slsb(tmp_path):
    import pytest

    from pipeline.eval.slsb import SlsbNotFound, require_pe_capable

    ckpt = _checkpoint(tmp_path / "xlsr")
    (ckpt / PECOPT_FILE).write_text(
        json.dumps(
            {
                "adapter_file": "gc_lora.safetensors",
                "lora_b_abs_max": 0.1,
                "encoder_class": "Wav2Vec2Model",
                "method": "residual_adapter",
            }
        )
    )
    with pytest.raises(SlsbNotFound, match="residual adapters"):
        require_pe_capable(ckpt, "0.5.4")
    require_pe_capable(ckpt, "0.5.6")
