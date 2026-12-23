"""GC-LoRA, gated convolutional LoRA (arXiv 2606.10464; code github.com/balaji1312/gc_lora).

A parallel branch on the input z (B, T, D) of each encoder layer's attention output
projection W_o: out = W_o z + b + GCLoRA(z). Inside the rank-r bottleneck it runs a
Conformer-style gated depthwise-separable convolution over time:

    h   = A z                                       (D -> r, no bias)
    g   = GLU(PointConv_r->2r(h))
    c   = Dropout(PointConv_r->r(SiLU(Norm(DepthConv_k(g)))))
    out = (alpha / r) * B (h + c)                   (r -> D, no bias; B starts at zero)

The module mirrors the official `GCLora` (src/models/peft.py L62-137 at 4c278d2): same layer
names, no biases, the same init (A kaiming-uniform a=sqrt(5), B zeros, pointwise convs
xavier-uniform, depthwise kaiming-normal), dropout after the second pointwise conv inside
the internal residual. Because B starts at zero the model is unchanged at step 0.

One deliberate deviation: the official forward takes no padding mask (Whisper's encoder input
is always a fixed 30 s), so on padded WavLM / XLS-R batches padded frames would leak into the
k-tap convolution and into the GroupNorm statistics. Given a frame mask, this module zeroes
the low-rank features at padded frames before the convolutions, computes the norm's
statistics over valid frames only (in fp32), and zeroes its output at padded frames, so the
valid frames of a padded batch get exactly what each utterance gets on its own. Without a
mask it computes what the official module computes.

With conv=False (pecopt.gc_lora_conv: false) the convolution is not built and the branch is
(alpha / r) * B A z: the LoRA-Output control.

Stem (pecopt.gc_lora_stem: true): the official recipes also put plain LoRA on Whisper's conv
stem (`LoRAConv` on conv1/conv2, peft.py L33-60, used in modeling_whisper.py L1421-1435;
inside the paper's 447k parameters). Here the stem is WavLM's CNN feature encoder: each of
its 7 convs runs with W + (alpha / r) * (B A).view(W.shape) instead of W (A: r x in*k,
B: out x r, B starts at zero, no dropout, as there). W itself stays frozen; the stem adds
94,288 parameters to WavLM-Large.
"""

import functools
import hashlib
import json
import math
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# Bumped whenever a change alters what a saved adapter means (pecopt.json records it, and the
# SLSB loader refuses a format it does not know).
FORMAT_VERSION = 1
# Names the attention patch below; recorded in pecopt.json so a loader can refuse another one.
WAVLM_PATCH_ID = "wavlm-mha-identity-out-proj-v1"
# The transformers release whose WavLMAttention code the patch copies. Under another one the
# copied attention could differ from the real one, or not be called at all, without an error;
# requirements.txt pins it, and inject_into_model refuses to patch under any other.
PATCHED_TRANSFORMERS = "5.17"
# Names the stem patch (each CNN conv's weight + its LoRA delta); recorded in pecopt.json.
WAVLM_STEM_PATCH_ID = "wavlm-cnn-conv-weight-lora-v1"
# Where the branch sits in each attention module (state_dict: ...attention.gc_lora.*), and
# the stem LoRA in each CNN conv (...feature_extractor.conv_layers.N.conv.gc_lora.*).
ADAPTER_ATTR = "gc_lora"
# The adapters' weights in a checkpoint, next to the (clean, base) backbone weights.
ADAPTER_FILE = "gc_lora.safetensors"


def _utterance_std(x: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
    """Per-utterance standard deviation of (B, r, T) over its valid frames and all channels
    (the statistic GroupNorm(1, r) divides by), in fp32. Shape (B,)."""
    x = x.float()
    if valid is None:
        return x.std(dim=(1, 2), unbiased=False)
    m = valid[:, None, :].to(x.dtype)
    n = (m.sum(dim=(1, 2)) * x.shape[1]).clamp_min(1.0)
    mean = (x * m).sum(dim=(1, 2)) / n
    return ((((x - mean[:, None, None]) * m) ** 2).sum(dim=(1, 2)) / n).sqrt()


class GCLoRAModule(nn.Module):
    """The GC-LoRA branch for one D -> D projection. forward(z, mask) -> (B, T, D)."""

    def __init__(
        self,
        in_dim: int,
        rank: int = 8,
        alpha: float = 128.0,
        kernel_size: int = 31,
        dropout: float = 0.1,
        norm: str = "masked_gn",
        conv: bool = True,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        if norm not in ("masked_gn", "ln"):
            raise ValueError(f"unknown GC-LoRA norm {norm!r}")
        self.rank, self.norm_kind, self.conv = rank, norm, conv
        self.scaling = alpha / rank

        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, in_dim, bias=False)
        if conv:
            self._build_conv(rank, kernel_size, dropout, norm)
        self.reset_parameters()

    def _build_conv(self, rank: int, kernel_size: int, dropout: float, norm: str) -> None:
        self.pointwise_conv1 = nn.Conv1d(rank, 2 * rank, kernel_size=1, bias=False)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(
            rank, rank, kernel_size, stride=1, padding=kernel_size // 2, groups=rank, bias=False
        )
        self.norm = nn.GroupNorm(1, rank) if norm == "masked_gn" else nn.LayerNorm(rank)
        self.act = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(rank, rank, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        if not self.conv:
            return
        nn.init.xavier_uniform_(self.pointwise_conv1.weight)
        nn.init.kaiming_normal_(self.depthwise_conv.weight)
        nn.init.xavier_uniform_(self.pointwise_conv2.weight)
        self.norm.reset_parameters()

    def _masked_group_norm(self, h: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        """GroupNorm(1, r) on (B, r, T) with one mean/variance per utterance over its valid
        frames and all r channels, computed in fp32; then the per-channel affine."""
        x = h.float()
        if valid is None:
            mean = x.mean(dim=(1, 2), keepdim=True)
            var = x.var(dim=(1, 2), unbiased=False, keepdim=True)
        else:
            m = valid[:, None, :].to(x.dtype)  # (B, 1, T)
            n = (m.sum(dim=(1, 2), keepdim=True) * x.shape[1]).clamp_min(1.0)
            mean = (x * m).sum(dim=(1, 2), keepdim=True) / n
            var = (((x - mean) * m) ** 2).sum(dim=(1, 2), keepdim=True) / n
        x = (x - mean) * torch.rsqrt(var + self.norm.eps)
        x = x * self.norm.weight.float()[None, :, None] + self.norm.bias.float()[None, :, None]
        return x.to(h.dtype)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """z: (B, T, D). mask: (B, T), true/1 at valid frames, or None (all valid)."""
        valid = None if mask is None else mask.to(torch.bool)
        h = self.lora_A(z)  # (B, T, r)
        if valid is not None:
            h = h * valid[..., None].to(h.dtype)
        if not self.conv:  # LoRA-Output: the A -> B path alone
            out = self.lora_B(h) * self.scaling
            return out if valid is None else out * valid[..., None].to(out.dtype)
        h = h.transpose(1, 2)  # (B, r, T)
        residual = h

        c = self.glu(self.pointwise_conv1(h))  # zero stays zero: no biases
        c = self.depthwise_conv(c)
        with torch.no_grad():  # health metric: the conv output's utterance-level spread
            self.last_conv_std = _utterance_std(c, valid).mean()
        if self.norm_kind == "masked_gn":
            c = self._masked_group_norm(c, valid)
        else:
            c = self.norm(c.transpose(1, 2)).transpose(1, 2)  # per frame, over r channels
        c = self.dropout(self.pointwise_conv2(self.act(c)))

        out = self.lora_B((residual + c).transpose(1, 2)) * self.scaling
        if valid is not None:
            out = out * valid[..., None].to(out.dtype)
        return out


class StemLoRAConv(nn.Module):
    """Plain LoRA on a frozen Conv1d's weight, as the official `LoRAConv`: the conv runs with
    W + scaling * (B A).view(W.shape). delta() is that second term (exactly zero at init)."""

    def __init__(self, conv: nn.Conv1d, rank: int = 8, alpha: float = 128.0):
        super().__init__()
        out_dim, in_per_group, kernel = conv.weight.shape
        self.rank, self.weight_shape = rank, tuple(conv.weight.shape)
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(conv.weight.new_zeros(rank, in_per_group * kernel))
        self.lora_B = nn.Parameter(conv.weight.new_zeros(out_dim, rank))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def delta(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A).view(self.weight_shape) * self.scaling


def _conv_with_stem_lora(self, hidden_states):
    """nn.Conv1d.forward with the weight plus its stem LoRA delta (official LoRAConv)."""
    return self._conv_forward(
        hidden_states, self.weight + getattr(self, ADAPTER_ATTR).delta(), self.bias
    )


def stem_modules(model) -> dict[str, StemLoRAConv]:
    """name -> StemLoRAConv for every CNN conv that has one, in layer order."""
    return {n: m for n, m in model.named_modules() if isinstance(m, StemLoRAConv)}


def gc_lora_module(config, dim: int) -> GCLoRAModule:
    """A GCLoRAModule for a dim -> dim projection with the run's pecopt settings."""
    return GCLoRAModule(
        dim,
        rank=config.gc_lora_rank,
        alpha=config.gc_lora_alpha,
        kernel_size=config.gc_lora_kernel_size,
        dropout=config.gc_lora_dropout,
        norm=config.gc_lora_norm,
        conv=config.gc_lora_conv,
    )


@functools.cache
def _identity(dim: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    """(I_dim, 0_dim): an out-projection that changes nothing. Cached rather than registered
    as buffers, so DDP does not broadcast 24 copies of a 1024x1024 identity every step."""
    return torch.eye(dim, device=device, dtype=dtype), torch.zeros(dim, device=device, dtype=dtype)


def _wavlm_self_attention_with_gc_lora(self, hidden_states, attention_mask, gated_position_bias):
    """WavLMAttention.torch_multi_head_self_attention (transformers 5.17.0,
    models/wavlm/modeling_wavlm.py L192-244) with the out-projection taken out of
    F.multi_head_attention_forward, so the per-frame context z (B, T, D) exists:
    returns out_proj(z) + gc_lora(z, frame mask) instead of out_proj(z).

    Stock WavLM hands out_proj.weight to F.multi_head_attention_forward, which applies it on
    a flattened (T*B, D) tensor; a module wrapped around out_proj would never be called."""
    query = key = value = hidden_states.transpose(0, 1)
    key_padding_mask = attention_mask.ne(1) if attention_mask is not None else None
    eye, zero = _identity(self.embed_dim, self.out_proj.weight.device, self.out_proj.weight.dtype)
    context, attn_weights = F.multi_head_attention_forward(
        query,
        key,
        value,
        self.embed_dim,
        self.num_heads,
        torch.empty([0]),
        torch.cat((self.q_proj.bias, self.k_proj.bias, self.v_proj.bias)),
        None,
        None,
        False,
        self.dropout,
        eye,
        zero,
        self.training,
        key_padding_mask,
        need_weights=True,
        attn_mask=gated_position_bias,
        use_separate_proj_weight=True,
        q_proj_weight=self.q_proj.weight,
        k_proj_weight=self.k_proj.weight,
        v_proj_weight=self.v_proj.weight,
    )
    context = context.transpose(0, 1)  # [T, B, D] -> [B, T, D]
    valid = None if key_padding_mask is None else ~key_padding_mask
    base = self.out_proj(context)
    branch = getattr(self, ADAPTER_ATTR)
    delta = branch(context, valid)
    with torch.no_grad():  # health metric: how much the branch adds next to W_o z
        branch.last_delta_ratio = delta.float().norm() / base.float().norm().clamp_min(1e-12)
    attn_output = base + delta

    if attn_weights is not None:  # as stock: averaged weights broadcast over the heads
        attn_weights = attn_weights[:, None].broadcast_to(
            attn_weights.shape[:1] + (self.num_heads,) + attn_weights.shape[1:]
        )
    return attn_output, attn_weights


def find_encoder(model) -> nn.Module:
    """The transformers encoder model inside `model` (MaskedPredictionModel.backbone,
    Wav2Vec2ForPreTraining.wav2vec2) or `model` itself."""
    for attr in ("backbone", "wav2vec2"):
        if isinstance(getattr(model, attr, None), nn.Module):
            return getattr(model, attr)
    return model


def adapter_modules(model) -> dict[str, GCLoRAModule]:
    """name -> GCLoRAModule for every injected attention branch, in layer order (the stem
    LoRAs are stem_modules)."""
    return {n: m for n, m in model.named_modules() if isinstance(m, GCLoRAModule)}


def inject_into_model(model, config) -> int:
    """Adds a GC-LoRA branch to the attention output projection of every encoder layer (and,
    with gc_lora_stem, a LoRA to every CNN conv) and freezes the encoder, so only these (and
    whatever sits outside the encoder, such as a masked-prediction head) train. Returns the
    number of transformer layers patched.

    A later feature_extractor._freeze_parameters() would freeze the stem LoRAs too: freeze
    the CNN before injecting, not after.

    Call it after from_pretrained (so HF's weight init never touches the zero B) and before
    the optimizer is built and any checkpoint's adapter weights are loaded."""
    import transformers
    from transformers.models.wavlm.modeling_wavlm import WavLMAttention, WavLMModel

    if _major_minor(transformers.__version__) != PATCHED_TRANSFORMERS:
        raise RuntimeError(
            f"GC-LoRA's WavLM attention patch copies transformers {PATCHED_TRANSFORMERS}.x, but "
            f"{transformers.__version__} is installed: reinstall the pinned requirements "
            f"(pip install -e .)"
        )
    encoder = find_encoder(model)
    if not isinstance(encoder, WavLMModel):
        raise NotImplementedError(
            f"GC-LoRA is implemented for WavLM only so far, not {type(encoder).__name__}"
        )
    if adapter_modules(encoder) or stem_modules(encoder):
        raise RuntimeError("GC-LoRA is already injected into this model")
    encoder.requires_grad_(False)
    encoder.pecopt_config = config  # what save_pretrained records in pecopt.json
    count = 0
    for attention in encoder.modules():
        if isinstance(attention, WavLMAttention):
            weight = attention.out_proj.weight
            branch = gc_lora_module(config, attention.embed_dim).to(weight.device)
            setattr(attention, ADAPTER_ATTR, branch)
            attention.torch_multi_head_self_attention = types.MethodType(
                _wavlm_self_attention_with_gc_lora, attention
            )
            count += 1
    if getattr(config, "gc_lora_stem", False):
        for layer in encoder.feature_extractor.conv_layers:
            conv = layer.conv
            stem = StemLoRAConv(conv, config.gc_lora_rank, config.gc_lora_alpha)
            setattr(conv, ADAPTER_ATTR, stem.to(conv.weight.device))
            conv.forward = types.MethodType(_conv_with_stem_lora, conv)
    return count


def is_adapter_key(key: str) -> bool:
    return f".{ADAPTER_ATTR}." in key


def is_lora_b(key: str) -> bool:
    """An up-projection B (zero at init): the branches' lora_B.weight, the stem's lora_B."""
    return key.endswith(("lora_B.weight", "lora_B"))


def split_state_dict(encoder) -> tuple[dict, dict]:
    """(backbone state without the adapters, the adapters' state), both from state_dict()."""
    backbone, adapters = {}, {}
    for key, value in encoder.state_dict().items():
        (adapters if is_adapter_key(key) else backbone)[key] = value
    return backbone, adapters


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_record(encoder, config) -> dict:
    """pecopt.json: what a loader needs to rebuild and check the adapters."""
    import torch as _torch
    import transformers

    _, adapters = split_state_dict(encoder)
    b_max = max((v.abs().max().item() for k, v in adapters.items() if is_lora_b(k)), default=0.0)
    stem = bool(getattr(config, "gc_lora_stem", False))
    return {
        "format_version": FORMAT_VERSION,
        "method": "gc_lora",
        "encoder_class": type(encoder).__name__,
        "patch": WAVLM_PATCH_ID,
        "target": "attention.out_proj input (parallel branch)",
        "layers": len(adapter_modules(encoder)),
        "rank": config.gc_lora_rank,
        "alpha": config.gc_lora_alpha,
        "scaling": config.gc_lora_alpha / config.gc_lora_rank,
        "kernel_size": config.gc_lora_kernel_size,
        "dropout": config.gc_lora_dropout,
        "norm": config.gc_lora_norm,
        "conv": config.gc_lora_conv,
        "stem": stem,
        **(
            {"stem_patch": WAVLM_STEM_PATCH_ID, "stem_layers": len(stem_modules(encoder))}
            if stem
            else {}
        ),
        "adapter_file": ADAPTER_FILE,
        "adapter_params": sum(v.numel() for v in adapters.values()),
        "lora_b_abs_max": b_max,  # 0.0: the adapters never trained (head warm-up only)
        "base_model": getattr(encoder.config, "_name_or_path", None),
        "transformers": transformers.__version__,
        "torch": _torch.__version__,
    }


def save_pretrained(encoder, save_dir) -> dict:
    """encoder.save_pretrained without the adapters (the backbone file is then exactly the
    base's weights and loads with plain from_pretrained), plus ADAPTER_FILE and pecopt.json.
    Returns the record."""
    from safetensors.torch import save_file

    from pipeline.common.checkpoints import PECOPT_FILE

    save_dir = Path(save_dir)
    backbone, adapters = split_state_dict(encoder)
    encoder.save_pretrained(save_dir, state_dict=backbone)
    save_file(
        {k: v.detach().contiguous().cpu() for k, v in adapters.items()}, save_dir / ADAPTER_FILE
    )
    record = adapter_record(encoder, encoder.pecopt_config)
    record["sha256"] = file_sha256(save_dir / ADAPTER_FILE)
    (save_dir / PECOPT_FILE).write_text(json.dumps(record, indent=2) + "\n")
    return record


def _major_minor(version: str) -> str:
    return ".".join(version.split(".")[:2])


def load_adapters(encoder, ckpt_dir) -> dict:
    """Restore a checkpoint's adapters into an encoder GC-LoRA was injected into, after
    checking that the checkpoint's pecopt.json matches this run (method, format, patch,
    settings, transformers major.minor) and that the adapter file is the one it records.
    Every adapter tensor must be present, and nothing else. Returns the record."""
    import transformers
    from safetensors.torch import load_file

    from pipeline.common.checkpoints import PECOPT_FILE

    ckpt_dir = Path(ckpt_dir)
    record = json.loads((ckpt_dir / PECOPT_FILE).read_text())
    config = encoder.pecopt_config
    expected = {
        "format_version": FORMAT_VERSION,
        "method": "gc_lora",
        "encoder_class": type(encoder).__name__,
        "patch": WAVLM_PATCH_ID,
        "rank": config.gc_lora_rank,
        "alpha": config.gc_lora_alpha,
        "kernel_size": config.gc_lora_kernel_size,
        "dropout": config.gc_lora_dropout,
        "norm": config.gc_lora_norm,
        "conv": config.gc_lora_conv,
        "stem": bool(getattr(config, "gc_lora_stem", False)),
    }
    # records from before each switch: conv on, no stem
    found = {**record, "conv": record.get("conv", True), "stem": record.get("stem", False)}
    differ = {k: (found.get(k), v) for k, v in expected.items() if found.get(k) != v}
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


def adapter_health(encoder, per_layer: bool = False) -> dict[str, float]:
    """From the encoder's latest forward, averaged over its layers: the branch's output norm
    relative to W_o z's (adapter_delta_ratio) and the depthwise conv output's utterance-level
    standard deviation (gc_lora_conv_std, the scale its GroupNorm removes). per_layer adds
    each layer's adapter_delta_ratio as adapter_delta_ratio/layer_NN (after a forward that
    ran every layer: in training mode LayerDrop skips some, which keep an older value).
    With a stem LoRA: stem_delta_ratio, ||scaling B A|| / ||W|| averaged over the CNN convs,
    and stem_delta_ratio/conv_N for each (from the weights; no forward needed)."""
    branches = list(adapter_modules(encoder).values())
    out = {}
    stems = list(stem_modules(encoder).items())
    if stems:
        with torch.no_grad():
            ratios = []
            for i, (name, stem) in enumerate(stems):
                weight = encoder.get_submodule(name.rsplit(".", 1)[0]).weight
                ratio = (
                    stem.delta().float().norm() / weight.float().norm().clamp_min(1e-12)
                ).item()
                out[f"stem_delta_ratio/conv_{i}"] = ratio
                ratios.append(ratio)
            out["stem_delta_ratio"] = sum(ratios) / len(ratios)
    if per_layer:
        for i, b in enumerate(branches):
            if getattr(b, "last_delta_ratio", None) is not None:
                out[f"adapter_delta_ratio/layer_{i:02d}"] = b.last_delta_ratio.float().item()
    for key, attr in (
        ("adapter_delta_ratio", "last_delta_ratio"),
        ("gc_lora_conv_std", "last_conv_std"),
    ):
        values = [getattr(b, attr) for b in branches if getattr(b, attr, None) is not None]
        if values:
            out[key] = torch.stack([v.float() for v in values]).mean().item()
    return out
