"""Dropout and LayerDrop: set from the params file, never inherited unseen.

`from_pretrained` otherwise takes them from the base checkpoint's config.json. Those are the
values Hugging Face ships, not the ones the models were pre-trained with (XLS-R and HuBERT-Large
were pre-trained with LayerDrop and every dropout at 0; the config.json files say 0.1), and they
differ between models (activation dropout is 0.1 for mHuBERT-147 and wav2vec2-lv60, 0.0 for the
others; LayerDrop is 0.0 for lv60 only). Each params file states the values instead, both
trainers pass them to `from_pretrained`, and the run logs what the loaded model really has.

These are the config fields transformers' wav2vec2, HuBERT and WavLM models read.
`feat_extract_dropout` is not read by any of them and `final_dropout` only by downstream heads,
so neither is set. `feat_quantizer_dropout` is read only by Wav2Vec2ForPreTraining.
"""

from pipeline.common.schema import PretrainConfig

SHARED = (
    "layerdrop",
    "hidden_dropout",
    "attention_dropout",
    "activation_dropout",
    "feat_proj_dropout",
)
CONTRASTIVE_ONLY = ("feat_quantizer_dropout",)


def regularization(cfg: PretrainConfig, family: str) -> dict[str, float]:
    """The regularisation values the params file sets for a model of this family."""
    keys = SHARED + (CONTRASTIVE_ONLY if family == "contrastive" else ())
    return {key: getattr(cfg, key) for key in keys}


def check_loaded(config, expected: dict[str, float]) -> dict[str, float]:
    """The loaded model's own values, after checking they are the ones the params file set:
    a value from_pretrained did not apply would otherwise train unnoticed."""
    loaded = {key: getattr(config, key, None) for key in expected}
    wrong = {key: (loaded[key], value) for key, value in expected.items() if loaded[key] != value}
    if wrong:
        raise RuntimeError(
            "the loaded model's regularisation differs from the params file "
            + ", ".join(f"{k}: loaded {got}, params {want}" for k, (got, want) in wrong.items())
        )
    return loaded
