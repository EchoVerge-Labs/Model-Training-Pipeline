"""Residual adapters, DRAFT-style (arXiv 2206.07931).

A bottleneck module in every transformer layer,

    h' = h + W_up(GELU(W_down(LN(h))))        (D -> adapter_bottleneck_dim -> D)

with W_up and its bias zero, so the model is unchanged at step 0. The whole encoder is
frozen, the CNN included; only the adapters (their LayerNorm too) and the masked-prediction
head train, with the model's own SSL loss and the same learning-rate groups and head warm-up
as GC-LoRA (pecopt.adapter_lr / head_lr / ...).

pecopt.adapter_placement says what h is:

    after_layer      the layer's output (the default)
    after_attention  the self-attention sublayer's output, before its skip connection
    after_ffn        the feed-forward sublayer's output, before its skip connection

pecopt.adapter_cnn adds one more adapter on the CNN feature encoder's output (D there is the
CNN's channel count), and pecopt.adapter_freeze_head freezes the masked-prediction head after
its warm-up (the trainer does that).

The DRAFT paper describes LN, two feed-forward layers, an activation and a residual
connection, but gives no activation (GELU here, as WavLM's FFN), biases, initialisation or
place inside a block. configs/variants/adapter-draft.yaml follows what it does state
(bottleneck 1024, an adapter after the CNN too, a frozen head, adapter LR 5e-4);
adapter.yaml is instead sized like the pipeline's LoRA (bottleneck 16).

The adapter runs inside the module's own forward, not in a forward hook: transformers records
output_hidden_states with hooks on the layer modules, and SLSB probes those states, so they
must include the adapter whatever order the hooks were registered in. Padded frames need no
special handling: the adapter works on each frame alone.

wav2vec 2.0 / XLS-R (Wav2Vec2Model, alone or inside Wav2Vec2ForPreTraining) takes the same
adapter, after_layer and without a CNN adapter only. XLS-R uses the stable-layer-norm layer:
its output h is the residual stream after the feed-forward skip connection, which the next
layer (or, after the last one, the encoder's final LayerNorm) normalizes. The layer returns a
tensor, not WavLM's tuple. transformers records Wav2Vec2Model's last hidden state before the
final LayerNorm, so all 24 recorded layer states include their adapter.
"""

import json
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.pecopt.gc_lora import _major_minor, file_sha256, find_encoder

# Bumped whenever a change alters what a saved adapter means (pecopt.json records it, and the
# SLSB loader refuses a format it does not know).
FORMAT_VERSION = 1
# Names the forward overrides below; recorded in pecopt.json so a loader can refuse others.
WAVLM_PATCH_ID = "wavlm-residual-adapter-forward-v1"
WAV2VEC2_PATCH_ID = "wav2vec2-residual-adapter-forward-v1"
# encoder class -> the patch recorded in pecopt.json
PATCH_IDS = {"WavLMModel": WAVLM_PATCH_ID, "Wav2Vec2Model": WAV2VEC2_PATCH_ID}
# The transformers release whose layer outputs the overrides assume. Under another one
# a module could return something else, or not be called at all.
PATCHED_TRANSFORMERS = "5.17"
# Where the adapter sits in its module (state_dict: ...residual_adapter.*).
ADAPTER_ATTR = "residual_adapter"
# The adapters' weights in a checkpoint, next to the (clean, base) backbone weights.
ADAPTER_FILE = "residual_adapter.safetensors"
ACTIVATION = "gelu"


class ResidualAdapter(nn.Module):
    """hidden_size -> bottleneck_dim -> hidden_size, with a residual."""

    def __init__(self, hidden_size: int, bottleneck_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.down = nn.Linear(hidden_size, bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, hidden_size)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.calls = 0  # forwards so far (see hook_calls)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        delta = self.up(F.gelu(self.down(self.norm(h))))
        with torch.no_grad():  # health metric: how much the adapter adds next to h
            self.last_delta_ratio = delta.float().norm() / h.float().norm().clamp_min(1e-12)
        return h + delta


# Each override calls the class's own forward and adapts the hidden states it returns.
def _layer_forward(self, *args, **kwargs):
    hidden_states, position_bias = type(self).forward(self, *args, **kwargs)
    return getattr(self, ADAPTER_ATTR)(hidden_states), position_bias


def _wav2vec2_layer_forward(self, *args, **kwargs):
    return getattr(self, ADAPTER_ATTR)(type(self).forward(self, *args, **kwargs))


def _attention_forward(self, *args, **kwargs):
    hidden_states, weights, position_bias = type(self).forward(self, *args, **kwargs)
    return getattr(self, ADAPTER_ATTR)(hidden_states), weights, position_bias


def _ffn_forward(self, *args, **kwargs):
    return getattr(self, ADAPTER_ATTR)(type(self).forward(self, *args, **kwargs))


def _cnn_forward(self, *args, **kwargs):
    features = type(self).forward(self, *args, **kwargs)  # (B, channels, T)
    return getattr(self, ADAPTER_ATTR)(features.transpose(1, 2)).transpose(1, 2)


# placement -> (the module inside a layer whose forward is overridden, the override)
PLACEMENTS = {
    "after_layer": (None, _layer_forward),
    "after_attention": ("attention", _attention_forward),
    "after_ffn": ("feed_forward", _ffn_forward),
}


def adapter_modules(model) -> dict[str, ResidualAdapter]:
    """name -> ResidualAdapter for every injected adapter (the CNN's first, then in layer
    order)."""
    return {n: m for n, m in model.named_modules() if isinstance(m, ResidualAdapter)}


def layer_adapters(model) -> list[ResidualAdapter]:
    """The transformer layers' adapters, in layer order (not the CNN's)."""
    return [m for n, m in adapter_modules(model).items() if "feature_extractor" not in n]


def hook_calls(encoder) -> list[int]:
    """How many times each layer's adapter has run, in layer order (the trainer's tripwire:
    a forward in eval mode, without LayerDrop, must raise every count by one)."""
    return [a.calls for a in layer_adapters(encoder)]


def cnn_adapter(model) -> ResidualAdapter | None:
    return next((m for n, m in adapter_modules(model).items() if "feature_extractor" in n), None)


def inject_into_model(model, config) -> int:
    """Adds a ResidualAdapter at config.adapter_placement of every encoder layer (and, with
    adapter_cnn, one on the CNN's output) and freezes the encoder, so only the adapters (and whatever sits outside the encoder, such as a
    masked-prediction head) train. Returns the number of transformer layers adapted.

    Call it after from_pretrained (so HF's weight init never touches the zero up-projection)
    and before the optimizer is built and any checkpoint's adapter weights are loaded."""
    import transformers
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model
    from transformers.models.wavlm.modeling_wavlm import WavLMModel

    if _major_minor(transformers.__version__) != PATCHED_TRANSFORMERS:
        raise RuntimeError(
            f"the residual adapters assume transformers {PATCHED_TRANSFORMERS}.x's encoder "
            f"layers, but {transformers.__version__} is installed: reinstall the pinned "
            f"requirements (pip install -e .)"
        )
    encoder = find_encoder(model)
    if not isinstance(encoder, (WavLMModel, Wav2Vec2Model)):
        raise NotImplementedError(
            f"residual adapters are implemented for WavLM and wav2vec 2.0 / XLS-R, not "
            f"{type(encoder).__name__}"
        )
    wav2vec2 = isinstance(encoder, Wav2Vec2Model)
    if wav2vec2 and (config.adapter_placement != "after_layer" or config.adapter_cnn):
        raise NotImplementedError(
            "wav2vec 2.0 / XLS-R residual adapters support adapter_placement after_layer and "
            "adapter_cnn false only"
        )
    if adapter_modules(encoder):
        raise RuntimeError("residual adapters are already injected into this model")
    encoder.requires_grad_(False)
    encoder.pecopt_config = config  # what save_pretrained records in pecopt.json
    child, override = PLACEMENTS[config.adapter_placement]
    if wav2vec2:
        override = _wav2vec2_layer_forward
    for layer in encoder.encoder.layers:
        module = layer if child is None else getattr(layer, child)
        weight = layer.attention.q_proj.weight
        adapter = ResidualAdapter(encoder.config.hidden_size, config.adapter_bottleneck_dim)
        setattr(module, ADAPTER_ATTR, adapter.to(device=weight.device, dtype=weight.dtype))
        module.forward = types.MethodType(override, module)
    if config.adapter_cnn:
        cnn = encoder.feature_extractor
        weight = encoder.encoder.layers[0].attention.q_proj.weight
        adapter = ResidualAdapter(encoder.config.conv_dim[-1], config.adapter_bottleneck_dim)
        setattr(cnn, ADAPTER_ATTR, adapter.to(device=weight.device, dtype=weight.dtype))
        cnn.forward = types.MethodType(_cnn_forward, cnn)
    return len(encoder.encoder.layers)


def is_adapter_key(key: str) -> bool:
    return f".{ADAPTER_ATTR}." in key


def split_state_dict(encoder) -> tuple[dict, dict]:
    """(backbone state without the adapters, the adapters' state), both from state_dict()."""
    backbone, adapters = {}, {}
    for key, value in encoder.state_dict().items():
        (adapters if is_adapter_key(key) else backbone)[key] = value
    return backbone, adapters


def _up_abs_max(adapters: dict) -> float:
    return max(v.abs().max().item() for k, v in adapters.items() if ".up." in k)


def _settings(encoder, config) -> dict:
    """What a loader must match to rebuild the same adapters."""
    return {
        "format_version": FORMAT_VERSION,
        "method": "residual_adapter",
        "encoder_class": type(encoder).__name__,
        "patch": PATCH_IDS[type(encoder).__name__],
        "placement": config.adapter_placement,
        "bottleneck_dim": config.adapter_bottleneck_dim,
        "activation": ACTIVATION,
        "cnn": config.adapter_cnn,
    }


def adapter_record(encoder, config) -> dict:
    """pecopt.json: what a loader needs to rebuild and check the adapters."""
    import transformers

    _, adapters = split_state_dict(encoder)
    return {
        **_settings(encoder, config),
        "layers": len(layer_adapters(encoder)),
        "adapter_file": ADAPTER_FILE,
        "adapter_params": sum(v.numel() for v in adapters.values()),
        # The key the pipeline's never-trained check reads for every method: here the largest
        # weight of the zero-initialised up-projections. 0.0: head warm-up only.
        "lora_b_abs_max": _up_abs_max(adapters),
        "base_model": getattr(encoder, "pecopt_base_model", None)
        or getattr(encoder.config, "_name_or_path", None),
        "transformers": transformers.__version__,
        "torch": torch.__version__,
    }


def save_pretrained(model, save_dir) -> dict:
    """model.save_pretrained without the adapters (the backbone file is then exactly the
    base's weights and loads with plain from_pretrained), plus ADAPTER_FILE and pecopt.json.

    `model` is the encoder, or the Wav2Vec2ForPreTraining around it (then the quantizer,
    project_q and project_hid are saved too, so a resumed run has its whole pre-training
    model). Either way the adapter keys in ADAPTER_FILE are relative to the encoder
    (encoder.layers.N.residual_adapter.*). Returns the record."""
    from safetensors.torch import save_file

    from pipeline.common.checkpoints import PECOPT_FILE

    save_dir = Path(save_dir)
    encoder = find_encoder(model)
    backbone = {k: v for k, v in model.state_dict().items() if not is_adapter_key(k)}
    _, adapters = split_state_dict(encoder)
    model.save_pretrained(save_dir, state_dict=backbone)
    save_file(
        {k: v.detach().contiguous().cpu() for k, v in adapters.items()}, save_dir / ADAPTER_FILE
    )
    record = adapter_record(encoder, encoder.pecopt_config)
    record["sha256"] = file_sha256(save_dir / ADAPTER_FILE)
    (save_dir / PECOPT_FILE).write_text(json.dumps(record, indent=2) + "\n")
    return record


def load_adapters(encoder, ckpt_dir) -> dict:
    """Restore a checkpoint's adapters into an encoder they were injected into, after checking
    that its pecopt.json matches this run (method, format, patch, placement, bottleneck,
    transformers major.minor) and that the adapter file is the one it records. Every adapter
    tensor must be present, and nothing else. Returns the record."""
    import transformers
    from safetensors.torch import load_file

    from pipeline.common.checkpoints import PECOPT_FILE

    encoder = find_encoder(encoder)
    ckpt_dir = Path(ckpt_dir)
    record = json.loads((ckpt_dir / PECOPT_FILE).read_text())
    expected = _settings(encoder, encoder.pecopt_config)
    differ = {k: (record.get(k), v) for k, v in expected.items() if record.get(k) != v}
    if _major_minor(record.get("transformers", "")) != _major_minor(transformers.__version__):
        differ["transformers"] = (record.get("transformers"), transformers.__version__)
    if differ:
        raise ValueError(f"{ckpt_dir / PECOPT_FILE} does not match this run: {differ}")
    path = ckpt_dir / record["adapter_file"]
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"{path} is not the adapter file {PECOPT_FILE} records (sha256)")

    tensors = load_file(path)
    _, current = split_state_dict(encoder)
    if tensors.keys() != current.keys():
        raise ValueError(
            f"{path} holds other adapters than this model: missing "
            f"{sorted(current.keys() - tensors.keys())[:3]}, unexpected "
            f"{sorted(tensors.keys() - current.keys())[:3]}"
        )
    encoder.load_state_dict(tensors, strict=False)
    _, loaded = split_state_dict(encoder)
    if _up_abs_max(loaded) != record["lora_b_abs_max"]:  # tripwire: loaded == saved
        raise RuntimeError(f"adapters after loading {path} differ from the saved ones")
    return record


def adapter_health(encoder, per_layer: bool = False) -> dict[str, float]:
    """From the encoder's latest forward: ||adapter output|| / ||its input||, averaged over
    the transformer layers (per_layer adds adapter_delta_ratio/layer_NN; after a forward that
    ran every layer), and cnn_adapter_delta_ratio for the CNN's adapter. The denominator
    differs from GC-LoRA's and LoRA's metric of the same name, so the values are not
    comparable across methods."""
    values = [getattr(a, "last_delta_ratio", None) for a in layer_adapters(encoder)]
    out = {}
    if per_layer:
        out.update(
            {
                f"adapter_delta_ratio/layer_{i:02d}": v.float().item()
                for i, v in enumerate(values)
                if v is not None
            }
        )
    seen = [v for v in values if v is not None]
    if seen:
        out["adapter_delta_ratio"] = torch.stack([v.float() for v in seen]).mean().item()
    cnn = getattr(cnn_adapter(encoder), "last_delta_ratio", None)
    if cnn is not None:
        out["cnn_adapter_delta_ratio"] = cnn.float().item()
    return out
