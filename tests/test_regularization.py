"""Every params file states its model's LayerDrop and dropouts, at the values its base checkpoint's
config.json has, so making them explicit changed no run's training."""

import pytest
import yaml

from pipeline.common.schema import Params
from pipeline.models.registry import MODEL_REGISTRY
from pipeline.training.regularization import CONTRASTIVE_ONLY, SHARED, regularization


@pytest.mark.parametrize("model_key", sorted(MODEL_REGISTRY))
def test_the_params_file_states_every_regulariser(model_key):
    with open(f"params-{model_key}.yaml") as f:
        pretrain = yaml.safe_load(f)["pretrain"]
    family = MODEL_REGISTRY[model_key].family
    wanted = SHARED + (CONTRASTIVE_ONLY if family == "contrastive" else ())
    assert [key for key in wanted if key not in pretrain] == []


@pytest.mark.parametrize("model_key", sorted(MODEL_REGISTRY))
def test_the_values_are_the_base_models_own(model_key):
    """The base checkpoint's config.json (from the local Hugging Face cache)."""
    from transformers import AutoConfig

    params = Params.from_yaml(f"params-{model_key}.yaml")
    try:
        config = AutoConfig.from_pretrained(params.pretrain.base_model, local_files_only=True)
    except OSError:
        pytest.skip(f"{params.pretrain.base_model} is not in the Hugging Face cache")
    values = regularization(params.pretrain, params.model_family)
    assert values == {key: getattr(config, key) for key in values}


def test_a_contrastive_params_file_without_quantizer_dropout_is_refused():
    from pydantic import ValidationError

    from pipeline.common.schema import load_raw_params

    raw = load_raw_params("params-xlsr.yaml")
    del raw["pretrain"]["feat_quantizer_dropout"]
    with pytest.raises(ValidationError, match="feat_quantizer_dropout"):
        Params(**raw)
