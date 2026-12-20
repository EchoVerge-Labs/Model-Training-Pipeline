"""Gradient sensitivity profiling of WavLM (pipeline.gradprofile.masked_prediction).

A tiny random 24-layer WavLM (WavLM Large's layer count and layer-norm layout, a fraction
of its width) saved to tmp_path, synthetic batches with k-means-style labels, CPU and (when
present) GPU. The shared scoring / selection code is tested in tests/test_grad_profile.py.
"""

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import load_file, save_file
from transformers import Wav2Vec2FeatureExtractor, WavLMConfig, WavLMModel

from pipeline.common.schema import load_params
from pipeline.gradprofile import scoring
from pipeline.gradprofile.config import HeadWarmupConfig, load_config
from pipeline.gradprofile.masked_prediction import MaskedPredictionObjective
from pipeline.gradprofile.profile import run
from pipeline.gradprofile.targets import (
    attention_projection_targets,
    fingerprint,
    only_targets_require_grad,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LAYERS = 24
CLUSTERS = 8
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
WARMUP = HeadWarmupConfig(batches_per_language=3, max_epochs=4, minibatch_frames=256)


@pytest.fixture(autouse=True)
def _run_in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _tiny_base(tmp_path: Path) -> Path:
    config = WavLMConfig(
        hidden_size=16,
        num_hidden_layers=LAYERS,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(16, 16),
        conv_kernel=(10, 3),
        conv_stride=(5, 2),
        do_stable_layer_norm=True,  # WavLM Large's layout
        feat_extract_norm="layer",
        layerdrop=0.1,
        num_buckets=32,
        max_bucket_distance=100,
    )
    torch.manual_seed(0)
    base = tmp_path / "base"
    WavLMModel(config).save_pretrained(base)
    Wav2Vec2FeatureExtractor(
        feature_size=1, sampling_rate=16000, do_normalize=True
    ).save_pretrained(base)
    return base


def _params_file(tmp_path: Path, base: Path) -> Path:
    raw = yaml.safe_load((REPO_ROOT / "params-wavlm.yaml").read_text())
    raw["pretrain"]["base_model"] = str(base)
    raw["pretrain"]["precision"] = "fp32"
    raw["pretrain"]["labels_path"] = str(tmp_path / "labels.jsonl.gz")  # never read: injected
    raw["cluster"]["num_clusters"] = CLUSTERS
    path = tmp_path / "params-wavlm.yaml"
    path.write_text(yaml.safe_dump(raw))
    shutil.copy(REPO_ROOT / "params-data.yaml", tmp_path / "params-data.yaml")
    return path


def _batches(n: int, seed: int, language: str | None = None) -> list[dict]:
    """Two utterances of 0.5 s (799 frames), the second padded after 6000 samples (599
    frames), with random cluster ids: these tests check the mechanics, not what is learnt."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.randn(2, 8000, generator=g)
        mask = torch.ones(2, 8000, dtype=torch.long)
        mask[1, 6000:] = 0
        x[1, 6000:] = 0
        labels = torch.randint(0, CLUSTERS, (2, 799), generator=g)
        labels[1, 599:] = -100  # padding, as pad_batch writes it
        batch = {"input_values": x, "attention_mask": mask, "labels": labels}
        if language:
            batch["languages"] = [language] * 2
        out.append(batch)
    return out


def _objective(tmp_path, device, base=None):
    base = base or _tiny_base(tmp_path)
    _, params = load_params(str(_params_file(tmp_path, base)))
    return MaskedPredictionObjective(
        params, str(base), torch.device(device), "fp32", head_warmup=WARMUP, seed=0
    )


def _warmup(seed=50):
    return {"sinhala": _batches(3, seed, "sinhala"), "tamil": _batches(3, seed + 1, "tamil")}


@pytest.mark.parametrize("device", DEVICES)
def test_head_warmup_fits_the_head_and_leaves_the_encoder(tmp_path, device):
    obj = _objective(tmp_path, device)
    assert obj.model.config.layerdrop == 0.0  # forced, although the params file says 0.1
    assert obj.head_check["encoder_matches_checkpoint_file"] is True
    encoder = fingerprint(obj.backbone)
    head_before = obj.model.final_proj.weight.detach().clone()
    fit = obj.prepare(_warmup(), log=lambda *_: None)
    assert fingerprint(obj.backbone) == encoder
    assert not torch.equal(head_before, obj.model.final_proj.weight)
    assert not any(p.requires_grad for p in obj.model.parameters())  # frozen again
    assert fit["warmup_batches"] == 6
    assert fit["train_frames"] > 0 and fit["val_frames"] > 0
    assert fit["val_loss"] <= fit["initial_val_loss"]  # the best held-out state is kept
    assert len(fit["curve"]) == fit["epochs_run"] <= WARMUP.max_epochs


@pytest.mark.parametrize("device", DEVICES)
def test_gradients_reach_every_one_of_the_24_wavlm_layers(tmp_path, device):
    obj = _objective(tmp_path, device)
    obj.prepare(_warmup(), log=lambda *_: None)
    targets = attention_projection_targets(obj.model, obj.backbone, ["q_proj", "v_proj"])
    assert len(targets) == 2 * LAYERS
    assert targets[0].name == "backbone.encoder.layers.0.attention.q_proj.weight"
    only_targets_require_grad(obj.model, targets)
    trainable = [n for n, p in obj.model.named_parameters() if p.requires_grad]
    assert sorted(trainable) == sorted(t.name for t in targets)  # not the head, GRU gate, FFN
    torch.manual_seed(0)
    np.random.seed(0)
    loss, stats = obj.loss(_batches(1, 0)[0])
    loss.backward()
    grads = scoring.collect(targets, LAYERS, ["q_proj", "v_proj"])
    assert (grads.status == scoring.OK).all()
    assert stats["masked_frames"] <= stats["valid_frames"] < 2 * 799  # padding excluded
    assert 0 <= stats["accuracy"] <= 1


def test_refuses_an_encoder_with_a_missing_weight(tmp_path):
    base = _tiny_base(tmp_path)
    state = load_file(base / "model.safetensors")
    del state["masked_spec_embed"]
    save_file(state, base / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="randomly initialised"):
        _objective(tmp_path, "cpu", base=base)


@pytest.mark.parametrize("device", DEVICES)
def test_end_to_end_wavlm_profile(tmp_path, device):
    base = _tiny_base(tmp_path)
    cfg = load_config(
        None,
        {
            "params": str(_params_file(tmp_path, base)),
            "num_batches": 4,
            "device": device,
            "precision": "fp32",
            "top_k": [4, 8],
            "head_warmup": WARMUP.model_dump(),
            "output_dir": str(tmp_path / "profile"),
        },
    )

    def loaders():
        return {"sinhala": _batches(4, 10, "sinhala"), "tamil": _batches(4, 20, "tamil")}

    out = run(cfg, loaders=loaders(), warmup_loaders=_warmup(), log=lambda *_: None)
    meta = json.loads((out / "profile.json").read_text())
    assert meta["model"]["family"] == "masked_prediction"
    assert meta["config"]["targets"] == ["q_proj", "v_proj"]
    assert meta["head_warmup"]["warmup_batches"] == 6 and "curve" not in meta["head_warmup"]
    assert meta["objective"]["regularization"]["layerdrop"] == 0.0
    assert meta["processed"]["tamil"]["batches_used"] == 4
    assert meta["processed"]["tamil"]["mean_accuracy"] is not None
    with open(out / "head_warmup.csv") as f:
        assert len(list(csv.DictReader(f))) == meta["head_warmup"]["epochs_run"]
    with open(out / "batches.csv") as f:
        assert "accuracy" in next(csv.DictReader(f))
    selection = json.loads((out / "layer_selection.json").read_text())
    top8 = selection["selection"]["8"]
    assert len(top8["layer_index"]) == 8 and selection["primary_profile"] == "combined"
    assert top8["module_names"][0].startswith("backbone.encoder.layers.")

    again = run(
        cfg.model_copy(update={"output_dir": str(tmp_path / "again")}),
        loaders=loaders(),
        warmup_loaders=_warmup(),
        log=lambda *_: None,
    )
    assert (again / "batch_gradients.csv").read_text() == (out / "batch_gradients.csv").read_text()
    assert (again / "head_warmup.csv").read_text() == (out / "head_warmup.csv").read_text()


def test_single_language_wavlm_profile_still_warms_up_on_both(tmp_path):
    base = _tiny_base(tmp_path)
    cfg = load_config(
        None,
        {
            "params": str(_params_file(tmp_path, base)),
            "languages": ["sinhala"],
            "num_batches": 2,
            "device": "cpu",
            "top_k": [2],
            "head_warmup": WARMUP.model_dump(),
            "output_dir": str(tmp_path / "si"),
        },
    )
    out = run(
        cfg,
        loaders={"sinhala": _batches(2, 7, "sinhala")},
        warmup_loaders=_warmup(),
        log=lambda *_: None,
    )
    meta = json.loads((out / "profile.json").read_text())
    assert meta["head_warmup"]["warmup_batches"] == 6
    assert set(json.loads((out / "layer_selection.json").read_text())["profiles"]) == {"sinhala"}


def test_wavlm_configs_validate():
    for name in ("wavlm.yaml", "wavlm-smoke.yaml"):
        cfg = load_config(str(REPO_ROOT / "configs/grad-profile" / name), {})
        assert cfg.params == "params-wavlm.yaml"
