"""LoRA on the attention projections of every encoder layer (arXiv 2106.09685).

Each targeted projection (config.lora_target_modules, default q_proj and v_proj) computes

    y = W x + b + (alpha / rank) * B A x        (A: rank x in, B: out x rank)

with W and b frozen, A kaiming-uniform (a=sqrt(5), as nn.Linear) and B zero, so the model is
unchanged at step 0. There is no LoRA dropout and there are no biases. The whole encoder is
frozen, the CNN included; only A, B and the masked-prediction head train, with the same SSL
loss, learning-rate groups and head warm-up as GC-LoRA (pecopt.adapter_lr / head_lr / ...).

Where the targets and rank come from: arXiv 2407.00756, cited by the original template, puts
LoRA on the *feed-forward* layers with rank 16, for supervised ASR fine-tuning. This module
follows the pipeline's own plan instead (attention projections, rank 8, alpha 16); FFN
targets are not implemented.

WavLM needs a patch. WavLMAttention never calls its projection modules: it hands their
`.weight` tensors to F.multi_head_attention_forward, so a wrapper's forward would be silently
skipped and the adapters would never see a gradient. The patch below hands over
W + (alpha / rank) * B A instead, which is the same linear map. Padded frames need no special
handling: the update is per frame, and attention masks padding as it does without LoRA.

XLS-R and wav2vec 2.0 (Wav2Vec2Model) need no patch: transformers 5.17's Wav2Vec2Attention
calls `self.q_proj(...)`, `self.v_proj(...)` etc. as modules, so swapping a projection for a
LoRALinear is enough, and the adapter runs inside the module's own forward (not in a forward
hook), so the layer outputs transformers records for output_hidden_states, which SLSB probes,
include it. The contrastive trainer keeps the quantizer, project_q and project_hid frozen, as
for GC-LoRA and residual adapters on XLS-R: only A and B train.
"""

import json
import math
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.pecopt.gc_lora import _major_minor, file_sha256, find_encoder

# Bumped whenever a change alters what a saved adapter means (pecopt.json records it, and the
# SLSB loader refuses a format it does not know).
FORMAT_VERSION = 1
# Names the attention patch below; recorded in pecopt.json so a loader can refuse another one.
WAVLM_PATCH_ID = "wavlm-mha-lora-proj-weights-v1"
# XLS-R / wav2vec 2.0: no forward patch, the attention's own projection modules are swapped
# for LoRALinear; the id names that, for the loaders.
WAV2VEC2_PATCH_ID = "wav2vec2-attention-lora-linear-v1"
# encoder class -> the patch it was trained with
PATCH_IDS = {"WavLMModel": WAVLM_PATCH_ID, "Wav2Vec2Model": WAV2VEC2_PATCH_ID}
# The transformers release whose WavLMAttention code the patch copies. Under another one the
# copied attention could differ from the real one, or not be called at all, without an error.
PATCHED_TRANSFORMERS = "5.17"
# The adapters' weights in a checkpoint, next to the (clean, base) backbone weights.
ADAPTER_FILE = "lora.safetensors"


class LoRALinear(nn.Linear):
    """A frozen nn.Linear plus low-rank A and B.

    It takes over `original`'s own weight and bias, so their state_dict keys do not change
    (the backbone stays loadable with plain from_pretrained) and adds lora_A and lora_B.
    """

    def __init__(self, original: nn.Linear, rank: int, alpha: float):
        # nn.Module's init only: nn.Linear's would allocate and randomly fill a weight that is
        # thrown away on the next line, and move the global RNG while doing it.
        nn.Module.__init__(self)
        self.in_features, self.out_features = original.in_features, original.out_features
        self.weight, self.bias = original.weight, original.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.rank, self.scaling = rank, alpha / rank
        self.calls = 0  # forwards so far (see hook_calls)
        self.lora_A = nn.Parameter(original.weight.new_empty(rank, self.in_features))
        self.lora_B = nn.Parameter(original.weight.new_empty(self.out_features, rank))
        self.reset_lora_parameters()

    def reset_lora_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def delta(self) -> torch.Tensor:
        """(alpha / rank) * B A, shaped like the weight (exactly zero at init)."""
        return (self.lora_B @ self.lora_A) * self.scaling

    def merged_weight(self) -> torch.Tensor:
        return self.weight + self.delta()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return F.linear(x, self.merged_weight(), self.bias)


def _weight(projection: nn.Linear) -> torch.Tensor:
    if isinstance(projection, LoRALinear):
        return projection.merged_weight()
    return projection.weight


def _wavlm_self_attention_with_lora(self, hidden_states, attention_mask, gated_position_bias):
    """WavLMAttention.torch_multi_head_self_attention (transformers 5.17.0,
    models/wavlm/modeling_wavlm.py) with each adapted projection's weight replaced by
    W + (alpha / rank) * B A. Everything else is the stock code."""
    query = key = value = hidden_states.transpose(0, 1)
    key_padding_mask = attention_mask.ne(1) if attention_mask is not None else None
    attn_output, attn_weights = F.multi_head_attention_forward(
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
        _weight(self.out_proj),
        self.out_proj.bias,
        self.training,
        key_padding_mask,
        need_weights=True,
        attn_mask=gated_position_bias,
        use_separate_proj_weight=True,
        q_proj_weight=_weight(self.q_proj),
        k_proj_weight=_weight(self.k_proj),
        v_proj_weight=_weight(self.v_proj),
    )
    attn_output = attn_output.transpose(0, 1)  # [T, B, D] -> [B, T, D]
    if attn_weights is not None:  # as stock: averaged weights broadcast over the heads
        attn_weights = attn_weights[:, None].broadcast_to(
            attn_weights.shape[:1] + (self.num_heads,) + attn_weights.shape[1:]
        )
    return attn_output, attn_weights


def adapter_modules(model) -> dict[str, LoRALinear]:
    """name -> LoRALinear for every adapted projection, in layer order."""
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


def hook_calls(encoder) -> list[int]:
    """How many times each layer's adapted projections have run, in layer order (the trainer's
    tripwire: a forward in eval mode, without LayerDrop, must raise every count by one). A
    layer whose projections ran a different number of times from each other reports -1."""
    layers: dict[str, list[int]] = {}
    for name, module in adapter_modules(find_encoder(encoder)).items():
        layers.setdefault(name.rsplit(".", 1)[0], []).append(module.calls)
    return [calls[0] if len(set(calls)) == 1 else -1 for calls in layers.values()]


def inject_into_model(model, config) -> int:
    """Replaces config.lora_target_modules in every encoder layer with LoRALinear and freezes
    the encoder, so only A and B (and whatever sits outside the encoder, such as a
    masked-prediction head) train. Returns the number of transformer layers adapted.

    Call it after from_pretrained (so HF's weight init never touches the zero B) and before
    the optimizer is built and any checkpoint's adapter weights are loaded."""
    import transformers
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Attention, Wav2Vec2Model
    from transformers.models.wavlm.modeling_wavlm import WavLMAttention, WavLMModel

    if _major_minor(transformers.__version__) != PATCHED_TRANSFORMERS:
        raise RuntimeError(
            f"LoRA's WavLM attention patch copies transformers {PATCHED_TRANSFORMERS}.x (XLS-R "
            f"relies on its Wav2Vec2Attention), but {transformers.__version__} is installed: "
            f"reinstall the pinned requirements (pip install -e .)"
        )
    encoder = find_encoder(model)
    if isinstance(encoder, WavLMModel):
        attention_class, patch = WavLMAttention, _wavlm_self_attention_with_lora
    elif isinstance(encoder, Wav2Vec2Model):
        attention_class, patch = Wav2Vec2Attention, None  # calls its projections as modules
    else:
        raise NotImplementedError(
            f"LoRA is implemented for WavLM and XLS-R / wav2vec 2.0 only, not "
            f"{type(encoder).__name__}"
        )
    if adapter_modules(encoder):
        raise RuntimeError("LoRA is already injected into this model")
    encoder.requires_grad_(False)
    encoder.pecopt_config = config  # what save_pretrained records in pecopt.json
    count = 0
    for attention in encoder.modules():
        if isinstance(attention, attention_class):
            for name in config.lora_target_modules:
                original = getattr(attention, name)
                setattr(attention, name, LoRALinear(original, config.lora_rank, config.lora_alpha))
            if patch is not None:
                attention.torch_multi_head_self_attention = types.MethodType(patch, attention)
            count += 1
    return count


def is_adapter_key(key: str) -> bool:
    return key.endswith((".lora_A", ".lora_B"))


def split_state_dict(encoder) -> tuple[dict, dict]:
    """(backbone state without the adapters, the adapters' state), both from state_dict()."""
    backbone, adapters = {}, {}
    for key, value in encoder.state_dict().items():
        (adapters if is_adapter_key(key) else backbone)[key] = value
    return backbone, adapters


def _b_abs_max(adapters: dict) -> float:
    return max(v.abs().max().item() for k, v in adapters.items() if k.endswith(".lora_B"))


def _settings(encoder, config) -> dict:
    """What a loader must match to rebuild the same adapters."""
    return {
        "format_version": FORMAT_VERSION,
        "method": "lora",
        "encoder_class": type(encoder).__name__,
        "patch": PATCH_IDS[type(encoder).__name__],
        "target_modules": list(config.lora_target_modules),
        "rank": config.lora_rank,
        "alpha": config.lora_alpha,
    }


def adapter_record(encoder, config) -> dict:
    """pecopt.json: what a loader needs to rebuild and check the adapters."""
    import transformers

    _, adapters = split_state_dict(encoder)
    return {
        **_settings(encoder, config),
        "layers": len(adapter_modules(encoder)) // len(config.lora_target_modules),
        "scaling": config.lora_alpha / config.lora_rank,
        "adapter_file": ADAPTER_FILE,
        "adapter_params": sum(v.numel() for v in adapters.values()),
        "lora_b_abs_max": _b_abs_max(adapters),  # 0.0: never trained (head warm-up only)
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
    (layers.N.attention.q_proj.lora_A ...). Returns the record."""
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
    """Restore a checkpoint's adapters into an encoder LoRA was injected into, after checking
    that its pecopt.json matches this run (method, format, patch, targets, rank, alpha,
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
    if _b_abs_max(loaded) != record["lora_b_abs_max"]:  # tripwire: loaded == saved
        raise RuntimeError(f"adapters after loading {path} differ from the saved ones")
    return record


def adapter_health(encoder, per_layer: bool = False) -> dict[str, float]:
    """adapter_delta_ratio: ||(alpha / rank) B A|| / ||W|| over a layer's adapted projections,
    averaged over the layers (per_layer adds adapter_delta_ratio/layer_NN). It comes from the
    weights, so it needs no forward. NOT comparable with GC-LoRA's adapter_delta_ratio, which
    is a ratio of output norms."""
    layers: dict[str, list[LoRALinear]] = {}
    for name, module in adapter_modules(encoder).items():
        layers.setdefault(name.rsplit(".", 1)[0], []).append(module)
    ratios = []
    with torch.no_grad():
        for modules in layers.values():
            delta = torch.stack([m.delta().float().norm() for m in modules]).norm()
            base = torch.stack([m.weight.float().norm() for m in modules]).norm()
            ratios.append((delta / base.clamp_min(1e-12)).item())
    if not ratios:
        return {}
    out = {"adapter_delta_ratio": sum(ratios) / len(ratios)}
    if per_layer:
        out.update({f"adapter_delta_ratio/layer_{i:02d}": r for i, r in enumerate(ratios)})
    return out
