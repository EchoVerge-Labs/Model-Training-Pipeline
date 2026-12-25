"""Gradient sensitivity profiling (pipeline.gradprofile).

The scoring, normalisation, ranking and selection tests are pure numpy/torch. The objective
tests use a tiny random 24-layer wav2vec2 (XLS-R's layer count and layer-norm layout, a
fraction of its width) saved to tmp_path, so they run on the CPU in seconds -- and again on
the GPU when there is one. Every output goes to tmp_path, never to the repo's reports/.
"""

import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from transformers import (
    Wav2Vec2Config,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForPreTraining,
    Wav2Vec2Model,
)

from pipeline.common.schema import load_params
from pipeline.gradprofile import analysis, scoring
from pipeline.gradprofile.config import GradProfileConfig, load_config
from pipeline.gradprofile.contrastive import ContrastiveObjective
from pipeline.gradprofile.profile import profile_language, run
from pipeline.gradprofile.select import reselect
from pipeline.gradprofile.targets import (
    attention_projection_targets,
    fingerprint,
    only_targets_require_grad,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LAYERS = 24
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(autouse=True)
def _run_in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# ── pure scoring ─────────────────────────────────────────────────────────────


def _fake_targets(num_layers=3, projections=("q_proj", "v_proj"), shape=(4, 5), seed=0):
    g = torch.Generator().manual_seed(seed)
    targets = []
    for layer in range(num_layers):
        for proj in projections:
            p = torch.nn.Parameter(torch.randn(*shape, generator=g))
            p.grad = torch.randn(*shape, generator=g)
            targets.append(scoring.Target(layer, proj, f"l{layer}.{proj}.weight", p))
    return targets


def test_rms_and_taylor_follow_their_definitions():
    targets = _fake_targets()
    grads = scoring.collect(targets, 3, ["q_proj", "v_proj"])
    rms = scoring.layer_scores(grads.sumsq, grads.abs_wg, grads.numel, "rms")
    tay = scoring.layer_scores(grads.sumsq, grads.abs_wg, grads.numel, "taylor")
    for layer in range(3):
        mine = [t for t in targets if t.layer == layer]
        g = torch.cat([t.param.grad.flatten() for t in mine]).double()
        w = torch.cat([t.param.detach().flatten() for t in mine]).double()
        # sqrt(sum of squared gradients / number of analysed parameters)
        assert rms[layer] == pytest.approx(math.sqrt(float((g**2).sum()) / g.numel()), rel=1e-12)
        assert tay[layer] == pytest.approx(float((w * g).abs().mean()), rel=1e-12)
        assert rms[layer] == pytest.approx(scoring.rms([t.param.grad for t in mine]), rel=1e-12)
        assert tay[layer] == pytest.approx(
            scoring.taylor([t.param for t in mine], [t.param.grad for t in mine]), rel=1e-12
        )
    # one projection alone, from the same collected sums
    only_v = scoring.layer_scores(grads.sumsq, grads.abs_wg, grads.numel, "rms", [1])
    v1 = next(t for t in targets if t.layer == 1 and t.projection == "v_proj").param.grad
    assert only_v[1] == pytest.approx(float(v1.double().pow(2).mean().sqrt()), rel=1e-12)


def test_low_precision_gradients_are_scored_in_fp32():
    p = torch.nn.Parameter(torch.full((64, 64), 3.0, dtype=torch.bfloat16))
    p.grad = torch.full((64, 64), 300.0, dtype=torch.bfloat16)  # g^2 sums overflow bf16's precision
    grads = scoring.collect([scoring.Target(0, "q_proj", "w", p)], 1, ["q_proj"])
    assert grads.sumsq[0, 0] == pytest.approx(64 * 64 * 300.0**2)
    assert grads.abs_wg[0, 0] == pytest.approx(64 * 64 * 900.0)


def test_collect_reports_missing_zero_and_nonfinite_gradients():
    targets = _fake_targets(num_layers=4, projections=("q_proj",))
    targets[0].param.grad = None
    targets[1].param.grad = torch.zeros_like(targets[1].param)
    targets[2].param.grad[0, 0] = float("nan")
    targets[3].param.grad[1, 1] = float("inf")
    grads = scoring.collect(targets, 4, ["q_proj"])
    assert list(grads.status[:, 0]) == [
        scoring.MISSING,
        scoring.ZERO,
        scoring.NONFINITE,
        scoring.NONFINITE,
    ]
    assert not grads.finite
    assert "layer 0 (#1) q_proj: missing" in grads.problems(["q_proj"])


def test_normalisation_per_language_and_equal_weight_combination():
    si = np.array([1.0, 3.0, 4.0, 2.0])
    ta = np.array([10.0, 10.0, 10.0, 70.0])  # larger raw gradients must not dominate
    nsi, nta = scoring.normalize(si), scoring.normalize(ta)
    assert nsi.sum() == pytest.approx(1) and nta.sum() == pytest.approx(1)
    np.testing.assert_allclose(nsi, si / 10)
    combined = scoring.combine({"sinhala": nsi, "tamil": nta})
    np.testing.assert_allclose(combined, (si / 10 + ta / 100) / 2)
    assert combined.sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        scoring.normalize(np.zeros(4))
    with pytest.raises(ValueError):
        scoring.normalize(np.array([1.0, np.nan]))
    with pytest.raises(ValueError):
        scoring.combine({"sinhala": nsi})


def test_ranking_and_top_k():
    s = np.array([0.1, 0.5, 0.3, 0.5, 0.05, 0.2])
    np.testing.assert_array_equal(scoring.ranking(s), [1, 3, 2, 5, 0, 4])  # tie: lower index first
    np.testing.assert_array_equal(scoring.ranks(s), [5, 1, 3, 2, 6, 4])
    assert scoring.top_k(s, 1) == [1]
    assert scoring.top_k(s, 3) == [1, 2, 3]  # ascending layer order
    assert scoring.top_k(s, 6) == [0, 1, 2, 3, 4, 5]
    for bad in (0, 7):
        with pytest.raises(ValueError):
            scoring.top_k(s, bad)


def test_spearman():
    a = [1, 2, 3, 4, 5]
    assert scoring.spearman(a, [10, 20, 30, 40, 50]) == pytest.approx(1)
    assert scoring.spearman(a, [5, 4, 3, 2, 1]) == pytest.approx(-1)
    assert math.isnan(scoring.spearman(a, [1, 1, 1, 1, 1]))
    # with ties (ranks 1, 2.5, 2.5, 4, 5): scipy.stats.spearmanr gives 0.9746794344808963
    assert scoring.spearman(a, [1, 2, 2, 4, 5]) == pytest.approx(0.9746794344808963)
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=24), rng.normal(size=24)
    assert scoring.spearman(x, y) == pytest.approx(scipy_stats.spearmanr(x, y).statistic)


def test_prefix_sizes():
    assert scoring.prefix_sizes(64) == [1, 2, 4, 8, 16, 32, 64]
    assert scoring.prefix_sizes(10) == [1, 2, 4, 8, 10]
    assert scoring.prefix_sizes(1) == [1]


def _raw(per_language: dict[str, np.ndarray]) -> analysis.RawProfile:
    """A RawProfile whose per-batch RMS of the one projection is the given (B, L) array."""
    languages = {}
    for lang, rms in per_language.items():
        b, l_ = rms.shape
        numel = np.full((l_, 1), 4, dtype=np.int64)
        sumsq = (rms**2 * 4)[..., None]
        languages[lang] = analysis.LanguageGrads(sumsq, sumsq.copy(), numel, np.ones(b, bool))
    return analysis.RawProfile(["q_proj"], next(iter(per_language.values())).shape[1], languages)


def test_analysis_profiles_ranking_and_selection():
    si = np.array([[1.0, 2.0, 3.0, 4.0], [3.0, 2.0, 1.0, 4.0]])  # mean 2, 2, 2, 4
    ta = np.array([[40.0, 10.0, 10.0, 20.0], [40.0, 10.0, 10.0, 20.0]])
    result = analysis.analyze(_raw({"sinhala": si, "tamil": ta}), ["rms"], ["q_proj"], [1, 2])
    p = result["profiles"]
    np.testing.assert_allclose(p["sinhala"]["rms"], [2, 2, 2, 4])
    np.testing.assert_allclose(p["sinhala"]["rms_normalized"], [0.2, 0.2, 0.2, 0.4])
    np.testing.assert_allclose(p["tamil"]["rms_normalized"], [0.5, 0.125, 0.125, 0.25])
    np.testing.assert_allclose(p["combined"]["rms_normalized"], [0.35, 0.1625, 0.1625, 0.325])
    assert result["primary_profile"] == "combined"
    assert p["combined"]["top_k"] == {1: [0], 2: [0, 3]}
    assert p["sinhala"]["top_k"][1] == [3]
    record = analysis.selection_record(result, None)
    assert record["selection"]["2"]["layer_index"] == [0, 3]
    assert record["selection"]["2"]["layer_number"] == [1, 4]
    assert record["selection"]["2"]["peft"] == {
        "target_modules": ["q_proj"],
        "layers_to_transform": [0, 3],
    }

    one = analysis.analyze(_raw({"tamil": ta}), ["rms"], ["q_proj"], [2])
    assert one["primary_profile"] == "tamil" and "combined" not in one["profiles"]
    with pytest.raises(ValueError):
        analysis.analyze(_raw({"tamil": ta}), ["rms"], ["q_proj"], [5])  # only 4 layers


# ── the XLS-R objective on a tiny model ──────────────────────────────────────


def _tiny_base(tmp_path: Path, layers: int = LAYERS) -> Path:
    config = Wav2Vec2Config(
        hidden_size=16,
        num_hidden_layers=layers,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(16, 16),
        conv_kernel=(10, 3),
        conv_stride=(5, 2),
        num_codevectors_per_group=8,
        num_codevector_groups=2,
        codevector_dim=16,
        proj_codevector_dim=16,
        num_negatives=10,
        do_stable_layer_norm=True,  # XLS-R's layout
        feat_extract_norm="layer",
        layerdrop=0.1,
    )
    torch.manual_seed(0)
    base = tmp_path / "base"
    Wav2Vec2ForPreTraining(config).save_pretrained(base)
    Wav2Vec2FeatureExtractor(
        feature_size=1, sampling_rate=16000, do_normalize=True
    ).save_pretrained(base)
    return base


def _params_file(tmp_path: Path, base: Path) -> Path:
    raw = yaml.safe_load((REPO_ROOT / "params-xlsr.yaml").read_text())
    raw["pretrain"]["base_model"] = str(base)
    raw["pretrain"]["precision"] = "fp32"
    path = tmp_path / "params-xlsr.yaml"
    path.write_text(yaml.safe_dump(raw))
    shutil.copy(REPO_ROOT / "params-data.yaml", tmp_path / "params-data.yaml")
    return path


def _batches(n: int, seed: int, language: str | None = None) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.randn(2, 8000, generator=g)
        mask = torch.ones(2, 8000, dtype=torch.long)
        mask[1, 6000:] = 0  # one padded utterance
        x[1, 6000:] = 0
        batch = {"input_values": x, "attention_mask": mask}
        if language:
            batch["languages"] = [language] * 2
        out.append(batch)
    return out


def _objective(tmp_path, device):
    base = _tiny_base(tmp_path)
    _, params = load_params(str(_params_file(tmp_path, base)))
    obj = ContrastiveObjective(params, str(base), torch.device(device), "fp32")
    targets = attention_projection_targets(obj.model, obj.backbone, ["q_proj", "v_proj"])
    only_targets_require_grad(obj.model, targets)
    return obj, targets


@pytest.mark.parametrize("device", DEVICES)
def test_gradients_reach_every_one_of_the_24_layers(tmp_path, device):
    obj, targets = _objective(tmp_path, device)
    assert obj.model.config.layerdrop == 0.0  # forced, although the params file says 0.1
    assert obj.model.config.hidden_dropout == 0.0
    assert obj.head_check["head_matches_checkpoint_file"] is True
    assert len(obj.backbone.encoder.layers) == LAYERS
    assert len(targets) == 2 * LAYERS
    assert {t.layer for t in targets} == set(range(LAYERS))
    assert all(".attention." in t.name for t in targets)
    trainable = [n for n, p in obj.model.named_parameters() if p.requires_grad]
    assert sorted(trainable) == sorted(t.name for t in targets)  # no CNN, FFN, head
    torch.manual_seed(0)
    np.random.seed(0)
    loss, stats = obj.loss(_batches(1, 0)[0])
    loss.backward()
    grads = scoring.collect(targets, LAYERS, ["q_proj", "v_proj"])
    assert (grads.status == scoring.OK).all()
    assert np.all(grads.sumsq > 0)
    # the padded tail of utterance 2 has no valid frames, so none of them is masked
    assert stats["masked_frames"] <= stats["valid_frames"]
    assert stats["valid_frames"] < 2 * int(obj.model._get_feat_extract_output_lengths(8000))


def test_ffn_matrices_can_be_profiled_without_changing_attention_gradients(tmp_path):
    obj, qv = _objective(tmp_path, "cpu")
    both = ["q_proj", "v_proj", "intermediate_dense", "output_dense"]
    targets = attention_projection_targets(obj.model, obj.backbone, both)
    assert len(targets) == 4 * LAYERS
    assert {t.name.split(".")[-3] for t in targets} == {"attention", "feed_forward"}
    grads = {}
    for name, ts in (("qv", qv), ("both", targets)):
        only_targets_require_grad(obj.model, ts)
        torch.manual_seed(0)
        np.random.seed(0)
        loss, _ = obj.loss(_batches(1, 0)[0])
        loss.backward()
        projections = ["q_proj", "v_proj"] if name == "qv" else both
        grads[name] = scoring.collect(ts, LAYERS, projections)
        obj.model.zero_grad(set_to_none=True)
    assert (grads["both"].status == scoring.OK).all()
    # a weight's gradient does not depend on which other weights want theirs
    np.testing.assert_array_equal(grads["both"].sumsq[:, :2], grads["qv"].sumsq)


def test_refuses_a_checkpoint_without_the_ssl_head(tmp_path):
    base = _tiny_base(tmp_path)
    encoder_only = tmp_path / "encoder-only"
    Wav2Vec2Model.from_pretrained(base).save_pretrained(encoder_only)
    shutil.copy(base / "preprocessor_config.json", encoder_only)
    _, params = load_params(str(_params_file(tmp_path, base)))
    with pytest.raises(RuntimeError, match="randomly"):
        ContrastiveObjective(params, str(encoder_only), torch.device("cpu"), "fp32")


def _profile(obj, targets, batches, out: Path, language="sinhala") -> analysis.RawProfile:
    cfg = GradProfileConfig(num_batches=len(batches), targets=["q_proj", "v_proj"], seed=3)
    out.mkdir(parents=True, exist_ok=True)
    profile_language(obj, targets, batches, language, cfg, out, log=lambda *_: None)
    return analysis.load_raw(out)


@pytest.mark.parametrize("device", DEVICES)
def test_no_gradient_carries_over_between_batches(tmp_path, device):
    """Batch 1's statistics are the same whatever batch 0 was: nothing accumulates."""
    obj, targets = _objective(tmp_path, device)
    a = _profile(obj, targets, [_batches(1, 1)[0], _batches(1, 2)[0]], tmp_path / "a")
    b = _profile(obj, targets, [_batches(1, 9)[0], _batches(1, 2)[0]], tmp_path / "b")
    ga, gb = a.languages["sinhala"], b.languages["sinhala"]
    assert not np.allclose(ga.sumsq[0], gb.sumsq[0])  # different first batches ...
    np.testing.assert_allclose(ga.sumsq[1], gb.sumsq[1], rtol=1e-5)  # ... same second one
    np.testing.assert_allclose(ga.abs_wg[1], gb.abs_wg[1], rtol=1e-5)
    assert all(t.param.grad is None for t in targets)  # cleared after the last batch


def test_fingerprint_sees_a_one_bit_change(tmp_path):
    obj, targets = _objective(tmp_path, "cpu")
    before = fingerprint(obj.model)
    with torch.no_grad():
        w = targets[5].param
        w.view(-1)[0] = torch.nextafter(w.view(-1)[0], torch.tensor(1e9))
    assert fingerprint(obj.model) != before


@pytest.mark.parametrize("device", DEVICES)
def test_end_to_end_profile_both_languages(tmp_path, device):
    base = _tiny_base(tmp_path)
    params = _params_file(tmp_path, base)
    before = fingerprint(Wav2Vec2ForPreTraining.from_pretrained(base))
    cfg = load_config(
        None,
        {
            "params": str(params),
            "num_batches": 4,
            "device": device,
            "precision": "fp32",
            "top_k": [4, 8, 12],
            "output_dir": str(tmp_path / "profile"),
        },
    )
    loaders = {"sinhala": _batches(4, 10, "sinhala"), "tamil": _batches(4, 20, "tamil")}
    out = run(cfg, loaders=loaders, log=lambda *_: None)

    meta = json.loads((out / "profile.json").read_text())
    assert meta["weights_unchanged"] is True and meta["weights_sha256"] == before
    assert meta["config"]["targets"] == ["q_proj", "v_proj"]  # from pecopt.lora_target_modules
    assert meta["processed"]["sinhala"]["batches_used"] == 4
    assert meta["objective"]["regularization"]["layerdrop"] == 0.0
    assert meta["model"]["num_layers"] == LAYERS

    with open(out / "layer_scores.csv") as f:
        rows = list(csv.DictReader(f))
    assert {r["profile"] for r in rows} == {"sinhala", "tamil", "combined"}
    for profile in ("sinhala", "tamil", "combined"):
        mine = [r for r in rows if r["profile"] == profile]
        assert [int(r["layer_index"]) for r in mine] == list(range(LAYERS))
        assert [int(r["layer_number"]) for r in mine] == list(range(1, LAYERS + 1))
        assert sum(float(r["rms_normalized"]) for r in mine) == pytest.approx(1)
        assert sorted(int(r["rank"]) for r in mine) == list(range(1, LAYERS + 1))
        assert sum(int(r["selected_top8"]) for r in mine) == 8
    si = [float(r["rms_normalized"]) for r in rows if r["profile"] == "sinhala"]
    ta = [float(r["rms_normalized"]) for r in rows if r["profile"] == "tamil"]
    co = [float(r["rms_normalized"]) for r in rows if r["profile"] == "combined"]
    np.testing.assert_allclose(co, (np.array(si) + np.array(ta)) / 2, rtol=1e-6)

    selection = json.loads((out / "layer_selection.json").read_text())
    assert selection["primary_profile"] == "combined"
    top8 = selection["selection"]["8"]
    assert len(top8["layer_index"]) == 8
    assert top8["layer_number"] == [i + 1 for i in top8["layer_index"]]
    assert (
        top8["module_names"][0]
        == f"wav2vec2.encoder.layers.{top8['layer_index'][0]}.attention.q_proj"
    )
    with open(out / "stability.csv") as f:
        stab = list(csv.DictReader(f))
    assert {r["comparison"] for r in stab} == {"first 1", "first 2", "odd vs even"}
    pytest.importorskip("matplotlib")
    for png in ("scores_sinhala.png", "scores_tamil.png", "scores_combined.png", "profiles.png"):
        assert (out / png).stat().st_size > 0

    # the same seed reproduces every gradient exactly
    again = run(
        cfg.model_copy(update={"output_dir": str(tmp_path / "again")}),
        loaders={"sinhala": _batches(4, 10, "sinhala"), "tamil": _batches(4, 20, "tamil")},
        log=lambda *_: None,
    )
    assert (again / "batch_gradients.csv").read_text() == (out / "batch_gradients.csv").read_text()

    # refuses to overwrite; re-selection needs no gradients
    with pytest.raises(SystemExit):
        run(cfg, loaders=loaders, log=lambda *_: None)
    resel = reselect(out, top_k=[6], metric="taylor", targets=["v_proj"], plots=False)
    sel = json.loads((resel / "layer_selection.json").read_text())
    assert sel["metric"] == "taylor" and sel["targets"] == ["v_proj"]
    assert len(sel["selection"]["6"]["layer_index"]) == 6


def test_single_language_mode(tmp_path):
    base = _tiny_base(tmp_path, layers=4)
    cfg = load_config(
        None,
        {
            "params": str(_params_file(tmp_path, base)),
            "languages": ["tamil"],
            "num_batches": 2,
            "device": "cpu",
            "top_k": [2],
            "targets": ["out_proj"],
            "output_dir": str(tmp_path / "ta"),
        },
    )
    out = run(cfg, loaders={"tamil": _batches(2, 5, "tamil")}, log=lambda *_: None)
    selection = json.loads((out / "layer_selection.json").read_text())
    assert selection["primary_profile"] == "tamil"
    assert set(selection["profiles"]) == {"tamil"}
    assert selection["selection"]["2"]["peft"]["target_modules"] == ["out_proj"]


def test_a_mixed_language_batch_is_refused(tmp_path):
    obj, targets = _objective(tmp_path, "cpu")
    batch = _batches(1, 0)[0]
    batch["languages"] = ["sinhala", "tamil"]
    with pytest.raises(RuntimeError, match="holds languages"):
        _profile(obj, targets, [batch], tmp_path / "mixed")


def test_config_validation():
    assert GradProfileConfig(languages=["tamil", "sinhala"]).languages == ["sinhala", "tamil"]
    assert GradProfileConfig(targets=["v_proj", "q_proj"]).targets == ["q_proj", "v_proj"]
    for bad in (
        {"targets": ["fc1"]},
        {"languages": ["english"]},
        {"metrics": ["l1"]},
        {"top_k": [0]},
        {"device": "tpu"},
        {"unknown_key": 1},
    ):
        with pytest.raises(ValueError):
            GradProfileConfig(**bad)
    for name in ("xlsr.yaml", "smoke.yaml"):
        load_config(str(REPO_ROOT / "configs/grad-profile" / name), {})
