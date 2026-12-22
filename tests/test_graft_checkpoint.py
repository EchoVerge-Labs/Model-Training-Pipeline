"""scripts/graft_checkpoint.py: only the selected tensors move, by the right amount."""

import importlib.util
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "graft_checkpoint", Path(__file__).parents[1] / "scripts" / "graft_checkpoint.py"
)
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)

L = "encoder.layers.0."
NAMES = {
    "attn_out": L + "attention.out_proj.weight",
    "q": L + "attention.q_proj.weight",
    "rel": L + "attention.rel_attn_embed.weight",
    "ffn": L + "feed_forward.output_dense.weight",
    "ffn_bias": L + "feed_forward.output_dense.bias",
    "cnn": "feature_extractor.conv_layers.0.conv.weight",
}


@pytest.fixture
def states():
    g = torch.Generator().manual_seed(0)
    shape = {"ffn_bias": (8,), "cnn": (4, 1, 3)}
    base = {n: torch.randn(shape.get(k, (8, 8)), generator=g) for k, n in NAMES.items()}
    return base, {n: t + torch.randn(t.shape, generator=g) for n, t in base.items()}


def moved(out, base):
    return {k for k, n in NAMES.items() if not torch.equal(out[n], base[n])}


@pytest.mark.parametrize(
    "parts, expected",
    [
        (["attn_out"], {"attn_out"}),
        (["attn_proj"], {"attn_out", "q"}),
        (["attn"], {"attn_out", "q", "rel"}),
        (["ffn"], {"ffn", "ffn_bias"}),
        (["all"], set(NAMES)),
    ],
)
def test_parts(states, parts, expected):
    base, adapted = states
    out = gc.graft(base, adapted, parts, None, 1.0)
    assert moved(out, base) == expected
    assert all(torch.equal(out[NAMES[k]], adapted[NAMES[k]]) for k in expected)


def test_rank_cuts_weights_and_leaves_biases(states):
    base, adapted = states
    out = gc.graft(base, adapted, ["attn_proj", "ffn"], 2, 1.0)
    assert moved(out, base) == {"attn_out", "q", "ffn"}
    for k in ("attn_out", "q", "ffn"):
        s = torch.linalg.svdvals(out[NAMES[k]] - base[NAMES[k]])
        assert s[1] > 1e-2 and s[2] < 1e-4


def test_blend_is_halfway(states):
    base, adapted = states
    out = gc.graft(base, adapted, ["all"], None, 0.5)
    for n in base:
        torch.testing.assert_close(out[n], (base[n] + adapted[n]) / 2)
