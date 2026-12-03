"""PE-CoPT config and templates."""

import sys
import types

import pytest
from pydantic import ValidationError

from pipeline.common.schema import Params, load_raw_params
from pipeline.pecopt import PECoPTConfig, apply_pecopt


def test_full_copt_is_the_default_in_every_params_file():
    for path in (
        "params-mhubert147.yaml",
        "params-hubert.yaml",
        "params-wavlm.yaml",
        "params-xlsr.yaml",
    ):
        cfg = Params.from_yaml(path).pretrain.pecopt
        assert cfg.method == "full_copt"
        assert not cfg.is_parameter_efficient


def test_a_params_file_can_pick_a_method():

    raw = load_raw_params("params-wavlm.yaml")
    raw["pretrain"]["pecopt"] = {"method": "lora", "lora_rank": 4}
    cfg = Params(**raw).pretrain.pecopt
    assert (cfg.method, cfg.lora_rank, cfg.is_parameter_efficient) == ("lora", 4, True)


@pytest.mark.parametrize(
    "bad",
    [
        {"method": "prefix_tuning"},
        {"adapter_placement": "before_layer"},
        {"lora_rank": 0},
        {"gc_lora_rnak": 4},
        {"gc_lora_kernel_size": 30},
        {"gc_lora_norm": "batch_norm"},
        {"gc_lora_dropout": 1.0},
    ],
)
def test_invalid_settings_are_rejected(bad):
    with pytest.raises(ValidationError):
        PECoPTConfig(**bad)


def test_full_copt_injects_nothing():
    assert apply_pecopt(object(), PECoPTConfig()) == 0


def test_inject_dispatches_to_the_method_module(monkeypatch):
    calls = []
    fake = types.ModuleType("pipeline.pecopt.lora")
    fake.inject_into_model = lambda model, config: calls.append((model, config)) or 24
    monkeypatch.setitem(sys.modules, "pipeline.pecopt.lora", fake)
    model, config = object(), PECoPTConfig(method="lora")
    assert apply_pecopt(model, config) == 24
    assert calls == [(model, config)]


# Fingerprints of the full-CoPT runs as of pipeline v2 (abc6b14). Adding a PE-CoPT field must
# not change them, or every existing v2 run folder would refuse to resume, select or bench.
_V2_FINGERPRINTS = {
    ("params-hubert.yaml", ()): "cff5d3e3d20d6dda",
    ("params-hubert.yaml", ("cnn",)): "ed45ef02945fe450",
    ("params-hubert.yaml", ("homog",)): "29eb0c0a2c8328a5",
    ("params-hubert.yaml", ("smoke-1h",)): "20193b73e17b2684",
    ("params-mhubert147.yaml", ()): "e46add3b309c2325",
    ("params-mhubert147.yaml", ("cnn",)): "bf820be42293d676",
    ("params-mhubert147.yaml", ("homog",)): "61b49b89e1d66b98",
    ("params-mhubert147.yaml", ("smoke-1h",)): "a5f752d6e0bc46d4",
    ("params-wav2vec2.yaml", ()): "b0eb071eb3c63ab5",
    ("params-wav2vec2.yaml", ("cnn",)): "689723ff5b9eece2",
    ("params-wav2vec2.yaml", ("homog",)): "cca8fcc93045b588",
    ("params-wav2vec2.yaml", ("smoke-1h",)): "862d109afbb5448d",
    ("params-wavlm.yaml", ()): "618cb3737ed417ba",
    ("params-wavlm.yaml", ("cnn",)): "08d517bd7dc261fc",
    ("params-wavlm.yaml", ("homog",)): "47e5203549a65827",
    ("params-wavlm.yaml", ("smoke-1h",)): "02f4c92fa1cf3274",
    ("params-xlsr.yaml", ()): "ddf07d9eccebf885",
    ("params-xlsr.yaml", ("cnn",)): "6c33e0e66279a8ba",
    ("params-xlsr.yaml", ("homog",)): "506059f3cff4a0ef",
    ("params-xlsr.yaml", ("smoke-1h",)): "fff0e03aa6bc6fef",
}


@pytest.mark.parametrize(("path", "variants"), list(_V2_FINGERPRINTS))
def test_full_copt_fingerprints_are_unchanged_since_v2(path, variants):
    from pipeline.common.schema import load_params
    from pipeline.common.tracking import run_record

    _, params = load_params(path, [f"configs/variants/{v}.yaml" for v in variants])
    assert run_record(params)["fingerprint"] == _V2_FINGERPRINTS[(path, variants)]


def test_post_v2_fields_only_enter_the_fingerprint_of_their_method(monkeypatch):
    monkeypatch.setattr(PECoPTConfig, "FIELDS_ADDED_AFTER_V2", {"gc_lora_rank": ("gc_lora",)})
    assert "gc_lora_rank" not in PECoPTConfig().fingerprint_dump()
    assert "gc_lora_rank" not in PECoPTConfig(method="lora").fingerprint_dump()
    assert PECoPTConfig(method="gc_lora").fingerprint_dump()["gc_lora_rank"] == 8


def test_the_convolution_switch_enters_the_fingerprint_only_when_off():
    # gc_lora_conv came after the first GC-LoRA runs: at its default it leaves their
    # fingerprint as it was; the LoRA-Output control (False) gets its own.
    assert "gc_lora_conv" not in PECoPTConfig(method="gc_lora").fingerprint_dump()
    assert (
        PECoPTConfig(method="gc_lora", gc_lora_conv=False).fingerprint_dump()["gc_lora_conv"]
        is False
    )
    assert "gc_lora_conv" not in PECoPTConfig(gc_lora_conv=False).fingerprint_dump()

    from pipeline.common.schema import load_params
    from pipeline.common.tracking import run_record

    _, params = load_params("params-wavlm.yaml", ["configs/variants/gclora.yaml"])
    assert run_record(params)["fingerprint"] != "a414bbcabd357e2a"  # the stem changed it


def test_every_gc_lora_fingerprint_records_the_stem():
    # the stem LoRA came with a new default, so no GC-LoRA run keeps a fingerprint from
    # before it (a no-stem checkpoint must not resume as a stem run)
    assert PECoPTConfig(method="gc_lora").fingerprint_dump()["gc_lora_stem"] is True
    off = PECoPTConfig(method="gc_lora", gc_lora_stem=False).fingerprint_dump()
    assert off["gc_lora_stem"] is False
    assert "gc_lora_stem" not in PECoPTConfig().fingerprint_dump()  # full CoPT: unchanged


def test_gclora_variant_spells_out_the_defaults():
    from pipeline.common.schema import load_params

    _, params = load_params("params-wavlm.yaml", ["configs/variants/gclora.yaml"])
    cfg = params.pretrain.pecopt
    assert params.run == "wavlm-large-gclora-si-ta-200h-v2"
    assert cfg.model_dump() == PECoPTConfig(method="gc_lora").model_dump()
    assert cfg.gc_lora_stem
    assert (cfg.gc_lora_alpha, cfg.gc_lora_dropout, cfg.gc_lora_norm) == (128.0, 0.1, "masked_gn")
    assert "gc_lora_alpha" in params.training_config["pretrain"]["pecopt"]


@pytest.mark.parametrize(
    ("variants", "name"),
    [
        (("gclora-lr3e-5",), "wavlm-large-gclora-si-ta-200h-u1500-v2-lr3e-5"),
        (("gclora-lr6e-5",), "wavlm-large-gclora-si-ta-200h-u1500-v2-lr6e-5"),
        (("gclora-lr1.2e-4",), "wavlm-large-gclora-si-ta-200h-u1500-v2-lr1.2e-4"),
        (("gclora-headonly",), "wavlm-large-gclora-si-ta-200h-u1500-v2-headonly"),
        (("gclora-ln",), "wavlm-large-gclora-si-ta-200h-u1500-v2-ln"),
        (("gclora-loraout",), "wavlm-large-gclora-si-ta-200h-v2-loraout"),
        (("gclora-nostem",), "wavlm-large-gclora-si-ta-200h-v2-nostem"),
        (("smoke-1h", "gclora-smoke"), "wavlm-large-gclora-si-ta-1h-v2-smoke"),
    ],
)
def test_gclora_pilot_and_control_variants(variants, name):
    from pipeline.common.schema import load_params

    paths = [f"configs/variants/{v}.yaml" for v in ("gclora", *variants)]
    _, params = load_params("params-wavlm.yaml", paths)
    assert params.run == name
    assert params.pretrain.pecopt.method == "gc_lora"
    # every variant also stands alone: it names its method, never a full-CoPT run
    _, alone = load_params("params-wavlm.yaml", paths[1:])
    assert alone.run == name
    assert alone.pretrain.pecopt == params.pretrain.pecopt  # and the same method settings
    assert params.pretrain.pecopt.gc_lora_stem is (variants != ("gclora-nostem",))
