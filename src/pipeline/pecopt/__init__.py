"""PE-CoPT (parameter-efficient continued pre-training): config and methods.

`full_copt` (the default) adds nothing. `gc_lora` and `residual_adapter` freeze the encoder
and train adapters inside it (WavLM, XLS-R / wav2vec2). `lora` is still a template: its module says
what it will do and raises NotImplementedError.
"""

import importlib

from pipeline.pecopt.config import PECoPTConfig

_METHOD_MODULES = {
    "residual_adapter": "pipeline.pecopt.residual_adapter",
    "lora": "pipeline.pecopt.lora",
    "gc_lora": "pipeline.pecopt.gc_lora",
}
# GC-LoRA attaches to a wav2vec 2.0 encoder (XLS-R, wav2vec2) with forward hooks instead of
# WavLM's attention patch, in its own module; every other encoder goes to _METHOD_MODULES.
_WAV2VEC2_MODULES = {"gc_lora": "pipeline.pecopt.gc_lora_wav2vec2"}


def method_module(method: str, model):
    """The module implementing `method` for the encoder in `model`."""
    if method in _WAV2VEC2_MODULES:
        from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model

        from pipeline.pecopt.gc_lora import find_encoder

        if isinstance(find_encoder(model), Wav2Vec2Model):
            return importlib.import_module(_WAV2VEC2_MODULES[method])
    return importlib.import_module(_METHOD_MODULES[method])


def apply_pecopt(model, config: PECoPTConfig) -> int:
    """Adds the configured PE-CoPT modules to `model` in place; full_copt adds nothing."""
    if not config.is_parameter_efficient:
        return 0
    return method_module(config.method, model).inject_into_model(model, config)


def is_adapter_key(config: PECoPTConfig, key: str) -> bool:
    """Whether a state_dict key belongs to the configured method's adapters."""
    return importlib.import_module(_METHOD_MODULES[config.method]).is_adapter_key(key)


def save_encoder(encoder, save_dir) -> dict | None:
    """encoder.save_pretrained(save_dir); for an encoder with PE-CoPT modules, the backbone
    is saved clean and the adapters beside it (returns their pecopt.json record)."""
    config = getattr(encoder, "pecopt_config", None)
    if config is None:
        encoder.save_pretrained(save_dir)
        return None
    module = method_module(config.method, encoder)
    return module.save_pretrained(encoder, save_dir)


def load_encoder_state(encoder, ckpt_dir) -> dict | None:
    """Load a checkpoint written by save_encoder into `encoder` (the same architecture, with
    the same PE-CoPT modules injected, if any). Full CoPT: every weight, strictly. PE-CoPT:
    the backbone file must hold exactly the encoder's own weights (every key but the
    adapters'), then the adapters come from their own file (returns their record)."""
    from pathlib import Path

    from pipeline.common.checkpoints import PECOPT_FILE

    config = getattr(encoder, "pecopt_config", None)
    if config is None and (Path(ckpt_dir) / PECOPT_FILE).exists():
        # its backbone file is the frozen base: loading only that would drop the trained
        # adapters without a word (the old load-then-inject order)
        raise RuntimeError(
            f"{ckpt_dir} is a PE-CoPT checkpoint: inject its PE-CoPT modules before loading it"
        )
    loaded = type(encoder).from_pretrained(ckpt_dir).state_dict()
    if config is None:
        encoder.load_state_dict(loaded)
        return None
    module = method_module(config.method, encoder)
    missing, unexpected = encoder.load_state_dict(loaded, strict=False)
    if unexpected or not all(module.is_adapter_key(k) for k in missing):
        raise RuntimeError(
            f"{ckpt_dir}: the backbone weights do not match the encoder (unexpected "
            f"{unexpected[:3]}, missing {[k for k in missing if not module.is_adapter_key(k)][:3]})"
        )
    return module.load_adapters(encoder, ckpt_dir)


def adapter_health(encoder, per_layer: bool = False) -> dict[str, float]:
    """Health metrics of a PE-CoPT encoder's adapters from its latest forward ({} for none);
    per_layer adds each layer's own values."""
    config = getattr(encoder, "pecopt_config", None)
    if config is None:
        return {}
    module = method_module(config.method, encoder)
    return module.adapter_health(encoder, per_layer=per_layer)


__all__ = [
    "PECoPTConfig",
    "adapter_health",
    "apply_pecopt",
    "is_adapter_key",
    "load_encoder_state",
    "save_encoder",
]
