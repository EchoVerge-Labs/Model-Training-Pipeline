"""Configuration of one gradient-profiling experiment (configs/grad-profile/*.yaml).

A profile config names the model's params file (plus any VARIANT overlays), which supplies
everything model-specific: the base checkpoint, the SSL objective's settings (masking,
negatives, diversity weight, Gumbel temperature) and the shards. It is deliberately not a
section of params-<model>.yaml: those sections are part of every run's fingerprint
(models/<run>/run.json), and profiling settings must never rename or strand a training run.

Every field can be overridden on the command line (pipeline.gradprofile.profile --help).
Pure pydantic: importing this does not import torch.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pipeline.gradprofile.scoring import METRICS, PROJECTIONS

LANGUAGES = ("sinhala", "tamil")
# --language: one language, or both (which also gives the combined bilingual profile)
LANGUAGE_MODES = {"sinhala": ["sinhala"], "tamil": ["tamil"], "both": ["sinhala", "tamil"]}
PROJECTION_TOKENS = {
    "q_proj": "q",
    "k_proj": "k",
    "v_proj": "v",
    "out_proj": "o",
    "intermediate_dense": "f1",
    "output_dense": "f2",
}


class HeadWarmupConfig(BaseModel):
    """Fitting a new prediction head before profiling (masked-prediction models: WavLM).

    WavLM's released checkpoint has no masked-prediction head, and CoPT adds a randomly
    initialised one (pipeline.training.masked_model). Gradients through a random head would
    mostly reflect its initialisation, so only the head is fitted first, on the frozen
    encoder's masked-frame outputs (pipeline.gradprofile.masked_prediction.fit_head). The
    encoder never changes. Ignored by models whose head is pre-trained (XLS-R).
    """

    model_config = ConfigDict(extra="forbid")

    # Warm-up batches per language, drawn with their own seed (not the calibration batches);
    # both languages always, so the head is the same whichever languages are profiled.
    batches_per_language: int = Field(default=32, ge=1)
    batch_seconds: float | None = Field(default=None, gt=0)  # default: the profile's
    val_fraction: float = Field(default=0.1, gt=0, lt=1)  # held-out batches, for early stop
    max_epochs: int = Field(default=30, ge=1)
    patience: int = Field(default=3, ge=1)  # epochs without a better held-out loss
    lr: float = Field(default=1e-3, gt=0)
    minibatch_frames: int = Field(default=4096, ge=1)


class GradProfileConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The model: its params file (+ overlays and tag, as for `make train`).
    params: str = "params-xlsr.yaml"
    variants: list[str] = Field(default_factory=list)
    tag: str | None = None
    # Checkpoint to profile: a hub id or a local Wav2Vec2ForPreTraining folder.
    # Default: the params file's pretrain.base_model (the model before any adaptation).
    checkpoint: str | None = None

    # Calibration data: a Lhotse Shar folder whose cuts carry custom.language.
    # Default: the params file's shard.output_dir (data A, data/shars/si-ta-200h).
    shar_dir: str | None = None
    languages: list[str] = Field(default_factory=lambda: list(LANGUAGES))
    num_batches: int = Field(default=64, gt=0)  # per language
    # Batch size in seconds of padded audio, like pretrain.per_device_max_seconds (which a
    # CoPT micro-batch uses): clips are packed by length up to this budget.
    batch_seconds: float = Field(default=200.0, gt=0)
    num_workers: int = Field(default=2, ge=0)
    seed: int = 0  # data order, masks, negatives and Gumbel noise

    # What is analysed. Default: pretrain.pecopt.lora_target_modules (q_proj, v_proj).
    targets: list[str] | None = None
    metrics: list[str] = Field(default_factory=lambda: ["rms", "taylor"])  # first one ranks
    top_k: list[int] = Field(default_factory=lambda: [4, 8, 12])

    # How the objective runs (pipeline.gradprofile.contrastive).
    dropout: Literal["off", "params"] = "off"
    gumbel_temperature: float | None = Field(default=None, gt=0)  # default: CoPT's start
    device: str = "auto"  # auto (cuda if present, else cpu) / cuda / cuda:N / cpu
    precision: Literal["bf16", "fp16", "fp32"] | None = None  # default: pretrain.precision
    # Deterministic GPU kernels (torch.use_deterministic_algorithms), so a rerun with the same
    # seed gives bit-identical gradients on the GPU too (the CPU always does). Without it,
    # attention's backward sums in a varying order and scores differ in the ~7th digit.
    deterministic: bool = True
    head_warmup: HeadWarmupConfig = Field(default_factory=HeadWarmupConfig)
    # Stop if more than this share of a language's batches had non-finite loss/gradients.
    max_skipped_fraction: float = Field(default=0.1, ge=0, le=1)

    name: str | None = None  # default: derived (see derive_name)
    output_dir: str | None = None  # default: reports/grad-profile/<name>

    @field_validator("languages")
    @classmethod
    def known_languages(cls, v):
        v = [x.strip().lower() for x in v]
        if not v or len(set(v)) != len(v) or not set(v) <= set(LANGUAGES):
            raise ValueError(f"languages must be distinct values of {LANGUAGES}, got {v}")
        return [x for x in LANGUAGES if x in v]  # canonical order

    @field_validator("targets")
    @classmethod
    def known_targets(cls, v):
        if v is not None and (not v or len(set(v)) != len(v) or not set(v) <= set(PROJECTIONS)):
            raise ValueError(f"targets must be distinct values of {PROJECTIONS}, got {v}")
        return None if v is None else [p for p in PROJECTIONS if p in v]

    @field_validator("metrics")
    @classmethod
    def known_metrics(cls, v):
        if not v or len(set(v)) != len(v) or not set(v) <= set(METRICS):
            raise ValueError(f"metrics must be distinct values of {METRICS}, got {v}")
        return v

    @field_validator("top_k")
    @classmethod
    def positive_k(cls, v):
        if not v or any(k <= 0 for k in v):
            raise ValueError(f"top_k must be positive layer counts, got {v}")
        return sorted(set(v))

    @model_validator(mode="after")
    def check_device(self):
        d = self.device
        if not (d in ("auto", "cpu", "cuda") or (d.startswith("cuda:") and d[5:].isdigit())):
            raise ValueError(f"device must be auto, cpu, cuda or cuda:N, got {d!r}")
        return self

    @property
    def primary_metric(self) -> str:
        return self.metrics[0]

    @property
    def mode(self) -> str:
        return "both" if len(self.languages) > 1 else self.languages[0]


def load_config(path: str | None, overrides: dict) -> GradProfileConfig:
    """The YAML at `path` (or the defaults), with the non-None `overrides` on top."""
    import yaml

    raw = {}
    if path:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    raw.update({k: v for k, v in overrides.items() if v is not None})
    return GradProfileConfig(**raw)


def derive_name(cfg: GradProfileConfig, model_name: str, base_model: str, checkpoint: str) -> str:
    """e.g. xlsr300m-base-qv-si-ta-64x200s-seed0: model, checkpoint (base = the params file's
    base model), projections, languages, batches x seconds, seed."""
    ckpt = "base" if checkpoint == base_model else Path(checkpoint.rstrip("/")).name
    projections = "".join(PROJECTION_TOKENS[p] for p in cfg.targets)
    langs = "-".join(lang[:2] for lang in cfg.languages)
    seconds = f"{cfg.batch_seconds:g}"
    parts = [
        model_name,
        ckpt,
        projections,
        langs,
        f"{cfg.num_batches}x{seconds}s",
        f"seed{cfg.seed}",
    ]
    if cfg.dropout != "off":
        parts.append("dropout")
    return "-".join(parts)
