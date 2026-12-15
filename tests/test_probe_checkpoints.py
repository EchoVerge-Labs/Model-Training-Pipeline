"""scripts/probe_checkpoints.py: saves each score, skips finished ones, retries failed ones."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "probe_checkpoints", ROOT / "scripts" / "probe_checkpoints.py"
)
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def test_resumes_and_retries(tmp_path, monkeypatch):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").touch()
    out = tmp_path / "probe.json"
    results = {"a": 0.2, "b": float("inf")}
    calls = []

    def fake(ckpt, *_):
        calls.append(ckpt.name)
        return results[ckpt.name]

    monkeypatch.setattr(pc, "evaluate_checkpoint", fake)
    monkeypatch.setattr(pc, "find_slsb", lambda version: ["slsb"])
    argv = ["x", "--out", str(out), "--config", str(ROOT / "params-wavlm.yaml")]
    monkeypatch.setattr(sys, "argv", [*argv, str(tmp_path / "a"), str(tmp_path / "b")])

    with pytest.raises(SystemExit, match="failed"):
        pc.main()
    assert json.loads(out.read_text()) == {str(tmp_path / "a"): 0.2}

    results["b"] = 0.3
    pc.main()
    assert calls == ["a", "b", "b"]
    assert json.loads(out.read_text())[str(tmp_path / "b")] == 0.3
