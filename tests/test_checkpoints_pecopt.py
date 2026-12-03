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
