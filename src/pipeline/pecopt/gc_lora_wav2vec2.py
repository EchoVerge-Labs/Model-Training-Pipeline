"""GC-LoRA for the wav2vec 2.0 encoders (XLS-R 300M, wav2vec2 Large): the branch of
pipeline.pecopt.gc_lora (WavLM), attached to Wav2Vec2Model.

Same branch, same place: a GCLoRAModule (the same class, init and forward, imported from
gc_lora) on the input z (B, T, D) of each encoder layer's attention output projection,

    out = W_o z + b + (alpha / r) * B (h + Dropout(PW2(SiLU(Norm(DW_k(GLU(PW1(h))))))))
    h = A z,

with the same frame-mask handling, and optionally the same stem LoRA on the 7 CNN convs.
The branch sits at attention.gc_lora (the stem at conv.gc_lora), so the adapter keys read
as WavLM's do: encoder.layers.N.attention.gc_lora.* (feature_extractor.conv_layers.N.conv.
gc_lora.*). The WavLM module is not touched: XLS-R only adds this file and a dispatch on the
encoder class in pipeline.pecopt.

Attached differently. WavLM's attention hands out_proj.weight to
F.multi_head_attention_forward, so gc_lora.py has to copy that attention. transformers
5.17's Wav2Vec2Attention.forward calls `self.out_proj(attn_output)` as a module on
(B, T, D) (modeling_wav2vec2.py L549), for the eager and the SDPA attention alike, so a
forward hook on out_proj sees z and returns W_o z + b + branch(z). No attention code is
copied, and the base model's own modules compute everything else.

The frame mask. Wav2Vec2Model.forward reduces the sample mask to a frame mask (B, T) and
passes it to its encoder as attention_mask; the encoder zeroes padded frames and turns the
mask into a 4-D attention bias before any layer sees it. A forward pre-hook on the encoder
keeps the 2-D frame mask for the out_proj hooks of that forward, and a forward hook (run
even when the forward raises) drops it again. An out_proj call outside an encoder forward
has no mask to use and is refused.

pecopt.json records patch WAV2VEC2_PATCH_ID (and WAV2VEC2_STEM_PATCH_ID for a stem), so a
loader that only knows WavLM's patch refuses these adapters instead of misplacing them.
"""

import json
import types
from pathlib import Path

import torch

from pipeline.pecopt.gc_lora import (
    ADAPTER_ATTR,
    ADAPTER_FILE,
    FORMAT_VERSION,
    PATCHED_TRANSFORMERS,
    StemLoRAConv,
    _conv_with_stem_lora,
    _major_minor,
    adapter_health,
    adapter_modules,
    file_sha256,
    find_encoder,
    gc_lora_module,
    is_adapter_key,
    is_lora_b,
    split_state_dict,
    stem_modules,
)
from pipeline.pecopt.gc_lora import adapter_record as _gc_lora_record

# Names this attachment (forward hooks on out_proj and the encoder); recorded in pecopt.json.
WAV2VEC2_PATCH_ID = "wav2vec2-out-proj-forward-hook-v1"
# Names the stem patch (each CNN conv's weight + its LoRA delta, as for WavLM).
WAV2VEC2_STEM_PATCH_ID = "wav2vec2-cnn-conv-weight-lora-v1"

__all__ = [
    "WAV2VEC2_PATCH_ID",
    "WAV2VEC2_STEM_PATCH_ID",
    "adapter_health",
    "adapter_record",
    "hook_calls",
    "inject_into_model",
    "is_adapter_key",
    "is_lora_b",
    "load_adapters",
    "save_pretrained",
]


class _FrameMask:
    """The frame mask of the encoder forward in progress. active: inside that forward;
    mask: (B, T) bool, true at valid frames, or None when the batch has no padding mask."""

    def __init__(self):
        self.active = False
        self.mask = None


def _keep_frame_mask(holder: _FrameMask):
    def hook(encoder, args, kwargs):
        mask = kwargs.get("attention_mask")
        if mask is None and len(args) > 1:
            mask = args[1]
        if mask is not None and mask.dim() != 2:
            raise RuntimeError(
                f"GC-LoRA expects the encoder's frame mask as (batch, frames), got shape "
                f"{tuple(mask.shape)}: has Wav2Vec2Model.forward changed?"
            )
        holder.mask = None if mask is None else mask.to(torch.bool)
        holder.active = True

    return hook


def _drop_frame_mask(holder: _FrameMask):
    def hook(encoder, args, kwargs, output):
        holder.active, holder.mask = False, None

    return hook


def _add_branch(attention, holder: _FrameMask):
    """Forward hook on attention.out_proj: W_o z + b becomes W_o z + b + gc_lora(z, mask)."""

    def hook(out_proj, args, output):
        if not holder.active:
            raise RuntimeError(
                "GC-LoRA: out_proj ran outside the encoder's forward, so its frame mask is "
                "unknown (call the whole Wav2Vec2Model)"
            )
        z = args[0]
        valid = holder.mask
        if valid is not None and tuple(valid.shape) != tuple(z.shape[:2]):
            raise RuntimeError(
                f"GC-LoRA: frame mask {tuple(valid.shape)} does not match the attention "
                f"output {tuple(z.shape)}"
            )
        branch = getattr(attention, ADAPTER_ATTR)
        delta = branch(z, valid)
        with torch.no_grad():  # health metric: how much the branch adds next to W_o z + b
            branch.last_delta_ratio = delta.float().norm() / output.float().norm().clamp_min(1e-12)
        branch.hook_calls += 1
        return output + delta

    return hook


def hook_calls(encoder) -> list[int]:
    """How many times each layer's branch has run, in layer order. A forward in eval mode
    (no LayerDrop) must raise every count by one: a tripwire for a transformers change that
    stops calling out_proj as a module."""
    return [b.hook_calls for b in adapter_modules(encoder).values()]


def _wav2vec2_encoder(model):
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model

    encoder = find_encoder(model)
    if not isinstance(encoder, Wav2Vec2Model):
        raise NotImplementedError(
            f"this GC-LoRA attachment is for Wav2Vec2Model, not {type(encoder).__name__}"
        )
    return encoder


def inject_into_model(model, config) -> int:
    """Adds a GC-LoRA branch to the attention output projection of every encoder layer of
    the Wav2Vec2Model in `model` (itself, or Wav2Vec2ForPreTraining.wav2vec2), and with
    gc_lora_stem a LoRA to every CNN conv, and freezes that encoder. Returns the number of
    transformer layers patched. Parameters outside the encoder (the quantizer, project_q,
    project_hid of Wav2Vec2ForPreTraining) are left as they are: the trainer decides.

    Freeze the CNN before injecting (a later freeze_feature_encoder() would freeze the stem
    LoRAs too). Call it after from_pretrained and before the optimizer is built and any
    checkpoint's adapters are loaded."""
    import transformers
    from transformers.models.wav2vec2.modeling_wav2vec2 import (
        Wav2Vec2Attention,
        Wav2Vec2Encoder,
        Wav2Vec2EncoderStableLayerNorm,
    )

    if _major_minor(transformers.__version__) != PATCHED_TRANSFORMERS:
        raise RuntimeError(
            f"GC-LoRA's wav2vec2 hooks rely on transformers {PATCHED_TRANSFORMERS}.x (out_proj "
            f"called as a module, a 2-D frame mask into the encoder), but "
            f"{transformers.__version__} is installed: reinstall the pinned requirements"
        )
    encoder = _wav2vec2_encoder(model)
    if adapter_modules(encoder) or stem_modules(encoder):
        raise RuntimeError("GC-LoRA is already injected into this model")
    if not isinstance(encoder.encoder, (Wav2Vec2Encoder, Wav2Vec2EncoderStableLayerNorm)):
        raise NotImplementedError(f"unknown wav2vec2 encoder {type(encoder.encoder).__name__}")
    encoder.requires_grad_(False)
    encoder.pecopt_config = config  # what save_pretrained records in pecopt.json

    holder = _FrameMask()
    handles = [
        encoder.encoder.register_forward_pre_hook(_keep_frame_mask(holder), with_kwargs=True),
        encoder.encoder.register_forward_hook(
            _drop_frame_mask(holder), with_kwargs=True, always_call=True
        ),
    ]
    count = 0
    for layer in encoder.encoder.layers:
        attention = layer.attention
        if not isinstance(attention, Wav2Vec2Attention):
            raise NotImplementedError(f"unknown wav2vec2 attention {type(attention).__name__}")
        weight = attention.out_proj.weight
        branch = gc_lora_module(config, attention.embed_dim).to(weight.device)
        branch.hook_calls = 0
        setattr(attention, ADAPTER_ATTR, branch)
        handles.append(attention.out_proj.register_forward_hook(_add_branch(attention, holder)))
        count += 1
    encoder._gc_lora_hooks = handles  # kept for inspection; the hooks live as long as the model
    if getattr(config, "gc_lora_stem", False):
        for layer in encoder.feature_extractor.conv_layers:
            conv = layer.conv
            stem = StemLoRAConv(conv, config.gc_lora_rank, config.gc_lora_alpha)
            setattr(conv, ADAPTER_ATTR, stem.to(conv.weight.device))
            conv.forward = types.MethodType(_conv_with_stem_lora, conv)
    return count


def adapter_record(encoder, config) -> dict:
    """pecopt.json: gc_lora.adapter_record (the same fields) with this attachment's patch
    ids, and the base model the run started from (encoder.pecopt_base_model, when the
    trainer sets it: a resumed Wav2Vec2ForPreTraining was loaded from a checkpoint dir)."""
    record = _gc_lora_record(encoder, config)
    record["patch"] = WAV2VEC2_PATCH_ID
    if record["stem"]:
        record["stem_patch"] = WAV2VEC2_STEM_PATCH_ID
    record["base_model"] = getattr(encoder, "pecopt_base_model", None) or record["base_model"]
    return record


def save_pretrained(model, save_dir) -> dict:
    """model.save_pretrained without the adapters, plus ADAPTER_FILE and pecopt.json.

    `model` is the Wav2Vec2Model, or the Wav2Vec2ForPreTraining around it (then the
    quantizer, project_q and project_hid are saved too, so a resumed run has its whole
    pre-training model). Either way the adapter keys in ADAPTER_FILE are relative to the
    Wav2Vec2Model (encoder.layers.N.attention.gc_lora.*), which is what a downstream
    loader builds with AutoModel.from_pretrained(save_dir). Returns the record."""
    from safetensors.torch import save_file

    from pipeline.common.checkpoints import PECOPT_FILE

    save_dir = Path(save_dir)
    encoder = _wav2vec2_encoder(model)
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
    """Restore a checkpoint's adapters into a Wav2Vec2Model GC-LoRA was injected into (or
    the Wav2Vec2ForPreTraining around it), after the checks gc_lora.load_adapters makes for
    WavLM: pecopt.json matches this run (method, format, encoder class, patch, settings,
    transformers major.minor), the adapter file is the one it records, it holds exactly
    this model's adapter tensors, and they are in the model after loading. Returns the
    record."""
    import transformers
    from safetensors.torch import load_file

    from pipeline.common.checkpoints import PECOPT_FILE

    encoder = _wav2vec2_encoder(encoder)
    ckpt_dir = Path(ckpt_dir)
    record = json.loads((ckpt_dir / PECOPT_FILE).read_text())
    config = encoder.pecopt_config
    stem = bool(getattr(config, "gc_lora_stem", False))
    expected = {
        "format_version": FORMAT_VERSION,
        "method": "gc_lora",
        "encoder_class": type(encoder).__name__,
        "patch": WAV2VEC2_PATCH_ID,
        "rank": config.gc_lora_rank,
        "alpha": config.gc_lora_alpha,
        "kernel_size": config.gc_lora_kernel_size,
        "dropout": config.gc_lora_dropout,
        "norm": config.gc_lora_norm,
        "conv": config.gc_lora_conv,
        "stem": stem,
        **({"stem_patch": WAV2VEC2_STEM_PATCH_ID} if stem else {}),
    }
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
    b_max = max(v.abs().max().item() for k, v in loaded.items() if is_lora_b(k))
    if b_max != record["lora_b_abs_max"]:  # tripwire: what is in the model is what was saved
        raise RuntimeError(f"adapters after loading {path} differ from the saved ones")
    return record
