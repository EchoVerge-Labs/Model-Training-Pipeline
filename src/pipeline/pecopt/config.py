"""How to train: full continued pre-training (CoPT) or one of three PE-CoPT methods.

`method` names the training approach. `full_copt` is the default: every weight trains
(except the CNN, per pretrain.freeze_feature_encoder). `gc_lora` freezes the encoder and
trains GC-LoRA branches on every attention output projection (WavLM, XLS-R / wav2vec2;
docs/gc-lora.md); `residual_adapter` freezes it and trains a bottleneck adapter in every layer
(WavLM, XLS-R / wav2vec2; docs/residual-adapter.md); `lora` freezes it and trains plain LoRA on the
chosen attention projections (WavLM, XLS-R / wav2vec2; docs/lora.md).

Pure pydantic, so the schema can use it without importing torch.
"""

from typing import ClassVar, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TrainingMethod = Literal["full_copt", "residual_adapter", "lora", "gc_lora"]
# The DRAFT paper says adapters go "after each encoder block" without saying where, so the
# placement is a setting to compare rather than a fixed choice.
AdapterPlacement = Literal["after_attention", "after_ffn", "after_layer"]
# The attention projections LoRA can adapt, in the order a run records them.
LoRATarget = Literal["q_proj", "k_proj", "v_proj", "out_proj"]
# GC-LoRA's norm after the depthwise conv. masked_gn: GroupNorm(1, r) as in the official code,
# but with its statistics over the valid frames only (the official code has no padding mask;
# Whisper's fixed 30 s input never needed one). ln: a per-frame LayerNorm over the r channels,
# which has no statistics across time (no gap between masked SSL input and clean eval input).
GCLoRANorm = Literal["masked_gn", "ln"]


class PECoPTConfig(BaseModel):
    # A misspelt or unknown key would otherwise be dropped without a word, and the run would
    # train with the default it meant to change.
    model_config = ConfigDict(extra="forbid")

    method: TrainingMethod = "full_copt"

    # Residual adapter (DRAFT)
    adapter_bottleneck_dim: int = Field(default=256, gt=0)
    adapter_placement: AdapterPlacement = "after_layer"
    # Also an adapter on the CNN feature encoder's output (DRAFT: "after the convolution block")
    adapter_cnn: bool = False
    # The head trains alone for head_warmup_updates and is then frozen, so only the adapters
    # train against it (DRAFT keeps its SSL prediction head frozen while adapting).
    adapter_freeze_head: bool = False

    # LoRA, on these attention projections (q_proj / k_proj / v_proj / out_proj)
    lora_rank: int = Field(default=8, gt=0)
    lora_alpha: float = Field(default=16.0, gt=0)
    lora_target_modules: list[LoRATarget] = Field(
        default_factory=lambda: ["q_proj", "v_proj"], min_length=1
    )

    # GC-LoRA: LoRA on the attention output projection with a gated convolution inside
    gc_lora_rank: int = Field(default=8, gt=0)
    gc_lora_kernel_size: int = Field(default=31, gt=0)
    # The released code and checkpoints use alpha 128 with rank 8 (scaling alpha/r = 16).
    gc_lora_alpha: float = Field(default=128.0, gt=0)
    # Dropout after the second pointwise conv, inside the internal residual (official code).
    gc_lora_dropout: float = Field(default=0.1, ge=0, lt=1)
    gc_lora_norm: GCLoRANorm = "masked_gn"
    # False drops the gated convolution and leaves the plain A -> B path on W_o's input:
    # the LoRA-Output control, which tells whether the convolution or any W_o adaptation helps.
    gc_lora_conv: bool = True
    # True adds plain LoRA (rank gc_lora_rank, alpha gc_lora_alpha) to every conv of the CNN
    # feature encoder, as the official recipes adapt Whisper's conv stem; the CNN's own weights
    # stay frozen. Off by default, so the CNN stays exactly the base model's, as in full CoPT
    # with a frozen CNN; configs/variants/gclora-stem.yaml is the ablation.
    gc_lora_stem: bool = False

    # Optimisation of a PE-CoPT run (used by the methods listed in FIELDS_ADDED_AFTER_V2).
    # The adapters and the new head get their own peak LRs instead of pretrain.peak_lr x
    # head_lr_mult: the adapters start from zero output and the head from random weights.
    adapter_lr: float = Field(default=6e-5, gt=0)
    head_lr: float = Field(default=5e-4, gt=0)
    # The head trains alone for this many updates first (the adapters' gradients are dropped,
    # so AdamW leaves them and their moments untouched); then the adapters' own tri-stage
    # schedule starts, over the remaining updates.
    head_warmup_updates: int = Field(default=500, ge=0)
    adapter_weight_decay: float = Field(default=0.0, ge=0)

    # Fields added after pipeline v2, each with the methods that use it. A run's fingerprint
    # (run.json) leaves a field out unless the run's method uses it, so adding one never
    # changes the fingerprint of an existing run and never strands its checkpoints.
    FIELDS_ADDED_AFTER_V2: ClassVar[dict[str, tuple[str, ...]]] = {
        "gc_lora_alpha": ("gc_lora",),
        "gc_lora_dropout": ("gc_lora",),
        "gc_lora_norm": ("gc_lora",),
        "adapter_lr": ("gc_lora", "residual_adapter", "lora"),
        "head_lr": ("gc_lora", "residual_adapter", "lora"),
        "head_warmup_updates": ("gc_lora", "residual_adapter", "lora"),
        "adapter_weight_decay": ("gc_lora", "residual_adapter", "lora"),
        "adapter_cnn": ("residual_adapter",),
        "adapter_freeze_head": ("residual_adapter",),
        "gc_lora_conv": ("gc_lora",),
        "gc_lora_stem": ("gc_lora",),
    }
    # Fields also left out of the fingerprint while they hold their default, because they
    # were added after the first GC-LoRA fingerprints were fixed.
    OMITTED_AT_DEFAULT: ClassVar[tuple[str, ...]] = ("gc_lora_conv", "gc_lora_stem")

    @field_validator("lora_target_modules")
    @classmethod
    def targets_are_a_set(cls, targets: list[str]) -> list[str]:
        # one canonical order, so the same targets never give two run fingerprints
        if len(set(targets)) != len(targets):
            raise ValueError(f"lora_target_modules repeats a projection: {targets}")
        return [name for name in get_args(LoRATarget) if name in targets]

    @field_validator("gc_lora_kernel_size")
    @classmethod
    def kernel_is_odd(cls, k: int) -> int:
        # padding k // 2 keeps the length (and frame alignment) only for an odd kernel
        if k % 2 == 0:
            raise ValueError(f"gc_lora_kernel_size must be odd, got {k}")
        return k

    @model_validator(mode="after")
    def adapter_switches_make_sense(self):
        on = [n for n in ("adapter_cnn", "adapter_freeze_head") if getattr(self, n)]
        if on and self.method != "residual_adapter":
            raise ValueError(f"{', '.join(on)} only applies to method residual_adapter")
        if self.adapter_freeze_head and self.head_warmup_updates == 0:
            raise ValueError(
                "adapter_freeze_head needs head_warmup_updates > 0: it would freeze a head "
                "that was never trained"
            )
        return self

    @property
    def is_parameter_efficient(self) -> bool:
        return self.method != "full_copt"

    def fingerprint_dump(self) -> dict:
        """model_dump() without the post-v2 fields this run's method does not use."""
        dump = self.model_dump()
        for field, methods in self.FIELDS_ADDED_AFTER_V2.items():
            if self.method not in methods:
                dump.pop(field, None)
        for field in self.OMITTED_AT_DEFAULT:
            if field in dump and dump[field] == type(self).model_fields[field].default:
                dump.pop(field)
        return dump
