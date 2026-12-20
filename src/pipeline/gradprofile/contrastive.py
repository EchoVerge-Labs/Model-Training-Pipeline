"""The wav2vec 2.0 objective (XLS-R 300M, wav2vec2 Large) for gradient profiling.

The loss is exactly continued pre-training's at update 0 (pipeline.training.contrastive):
`Wav2Vec2ForPreTraining`'s own contrastive loss plus diversity_loss_weight x diversity loss,
with the trainer's own `compute_mask_and_negatives` (transformers' span masking and negative
sampling against the CNN output length, padding excluded), the params file's mask settings,
diversity weight and negatives, and the Gumbel temperature CoPT starts from. As in the
trainer, the summed loss is divided by the number of masked frames, so a batch's gradient
does not grow with its length or mask count and padded frames count for nothing.

Two things differ from training, on purpose:
  - LayerDrop is always 0, so every one of the 24 layers is in every forward and gets a
    gradient (a skipped layer would score 0 for that batch).
  - dropout is 0 by default (`dropout: off`), so a batch's gradient depends only on the
    seeded masks, negatives and Gumbel noise. `dropout: params` keeps the params file's
    dropouts (still with LayerDrop 0).

Before anything runs, the SSL head (quantizer codebook, project_q, project_hid) and the
learned mask embedding are checked to be the checkpoint's: `from_pretrained` reports no
missing keys, and those tensors equal the ones in the checkpoint file bit for bit. A
randomly initialised head would still give gradients -- of a meaningless objective.
"""

import json
import math
import warnings
from pathlib import Path

import torch

from pipeline.common.schema import Params
from pipeline.training.contrastive import compute_mask_and_negatives
from pipeline.training.regularization import check_loaded, regularization

# The parts of Wav2Vec2ForPreTraining the SSL objective needs beyond the encoder itself.
HEAD_PREFIXES = ("quantizer.", "project_q.", "project_hid.", "wav2vec2.masked_spec_embed")
_WEIGHT_FILES = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin")


def _checkpoint_tensors(checkpoint: str, keys: list[str]) -> dict[str, torch.Tensor] | None:
    """The tensors `keys` as stored in the checkpoint's weight file(s); None if no weight
    file can be found (then only from_pretrained's loading report is checked)."""
    from transformers.utils import cached_file

    path = None
    for name in _WEIGHT_FILES:
        local = Path(checkpoint) / name
        if local.is_file():
            path = str(local)
        else:
            path = cached_file(checkpoint, name, _raise_exceptions_for_missing_entries=False)
        if path:
            break
    if not path:
        return None
    if path.endswith(".index.json"):
        index = json.loads(Path(path).read_text())["weight_map"]
        files = {index[k] for k in keys if k in index}
        out = {}
        for f in files:
            out.update(_read_weights(str(Path(path).parent / f), keys))
        return out
    return _read_weights(path, keys)


def _read_weights(path: str, keys: list[str]) -> dict[str, torch.Tensor]:
    if path.endswith(".safetensors"):
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            stored = set(f.keys())
            return {k: f.get_tensor(k) for k in keys if k in stored}
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return {k: state[k] for k in keys if k in state}


def verify_ssl_head(model, checkpoint: str, loading_info: dict) -> dict:
    """Refuse a model whose SSL head was not loaded from `checkpoint`. Returns a record of
    the check for the profile's metadata."""
    missing = sorted(loading_info.get("missing_keys") or [])
    mismatched = [str(k) for k in (loading_info.get("mismatched_keys") or [])]
    if missing or mismatched:
        raise RuntimeError(
            f"{checkpoint} did not provide every weight of Wav2Vec2ForPreTraining "
            f"(missing: {missing[:8]}, mismatched: {mismatched[:8]}): those would be randomly "
            f"initialised, and a random quantizer / project_q / project_hid makes the "
            f"contrastive gradients meaningless. Is it a Wav2Vec2Model-only checkpoint?"
        )
    state = model.state_dict()
    head_keys = [k for k in state if k.startswith(HEAD_PREFIXES)]
    if not any(k.startswith("quantizer.") for k in head_keys):
        raise RuntimeError(f"{checkpoint}: the model has no quantizer weights")
    stored = _checkpoint_tensors(checkpoint, head_keys)
    record = {
        "missing_keys": missing,
        "unexpected_keys": sorted(loading_info.get("unexpected_keys") or []),
        "head_tensors": head_keys,
        "head_matches_checkpoint_file": None,
    }
    if stored is None:
        warnings.warn(
            f"no weight file found for {checkpoint}; the SSL head is checked through "
            f"from_pretrained's loading report only"
        )
        return record
    absent = [k for k in head_keys if k not in stored]
    differ = [
        k
        for k in head_keys
        if k in stored and not torch.equal(state[k].cpu(), stored[k].to(state[k].dtype))
    ]
    if absent or differ:
        raise RuntimeError(
            f"the loaded SSL head is not {checkpoint}'s (not in the file: {absent}, "
            f"different from the file: {differ})"
        )
    record["head_matches_checkpoint_file"] = True
    return record


class ContrastiveObjective:
    """Loads a Wav2Vec2ForPreTraining checkpoint for profiling and computes its SSL loss.

    `model` is the whole pre-training model, `backbone` its Wav2Vec2Model (whose
    encoder.layers are profiled). `loss(batch)` returns the per-masked-frame loss to
    backpropagate and the batch's statistics.
    """

    family = "contrastive"

    def __init__(
        self,
        params: Params,
        checkpoint: str,
        device: torch.device,
        precision: str,
        dropout: str = "off",
        gumbel_temperature: float | None = None,
    ):
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForPreTraining

        cfg = params.pretrain
        self.cfg = cfg
        self.device = device
        reg = regularization(cfg, "contrastive")
        if dropout == "off":
            reg = dict.fromkeys(reg, 0.0)
        reg["layerdrop"] = 0.0  # every layer in every forward: see the module docstring
        model, info = Wav2Vec2ForPreTraining.from_pretrained(
            checkpoint, output_loading_info=True, **reg
        )
        self.regularization = check_loaded(model.config, reg)
        self.head_check = verify_ssl_head(model, checkpoint, info)
        # As the trainer does: the params file's objective settings, not the checkpoint's.
        model.config.diversity_loss_weight = cfg.diversity_loss_weight
        if cfg.num_negatives is not None:
            model.config.num_negatives = cfg.num_negatives
        self.gumbel_temperature = (
            gumbel_temperature if gumbel_temperature is not None else cfg.max_gumbel_temperature
        )
        model.set_gumbel_temperature(self.gumbel_temperature)
        # train(): the Gumbel quantizer samples as in CoPT (eval() would take argmax). With
        # LayerDrop and (by default) dropout at 0, train mode adds no other randomness.
        self.model = model.to(device).train()
        self.backbone = model.wav2vec2
        self.normalize = bool(Wav2Vec2FeatureExtractor.from_pretrained(checkpoint).do_normalize)
        self.use_amp = precision in ("bf16", "fp16")
        self.amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        # The loss a random head / untrained encoder gives: log(1 + negatives) per frame.
        self.chance_loss = math.log(1 + model.config.num_negatives)

    @property
    def settings(self) -> dict:
        c = self.model.config
        return {
            "family": self.family,
            "mask_time_prob": self.cfg.mask_time_prob,
            "mask_time_length": self.cfg.mask_time_length,
            "num_negatives": c.num_negatives,
            "diversity_loss_weight": c.diversity_loss_weight,
            "contrastive_logits_temperature": c.contrastive_logits_temperature,
            "gumbel_temperature": self.gumbel_temperature,
            "regularization": self.regularization,
            "normalize_waveform": self.normalize,
            "autocast": str(self.amp_dtype).replace("torch.", "") if self.use_amp else None,
        }

    def loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        x = batch["input_values"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        mask, negatives, sub_attention_mask = compute_mask_and_negatives(
            self.model,
            x,
            attention_mask,
            self.cfg.mask_time_prob,
            self.cfg.mask_time_length,
            self.device,
        )
        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            out = self.model(
                x,
                attention_mask=attention_mask,
                mask_time_indices=mask,
                sampled_negative_indices=negatives,
            )
        masked = mask.sum()
        # Per masked frame (the trainer divides the summed gradient by the same count).
        loss = out.loss.float() / masked.clamp(min=1)
        with torch.no_grad():
            per_frame = lambda v: float(v.float() / masked.clamp(min=1)) if v is not None else None
            stats = {
                "utterances": int(x.shape[0]),
                "audio_seconds": float(attention_mask.sum()) / 16000.0,
                "padded_seconds": x.numel() / 16000.0,
                "valid_frames": int(sub_attention_mask.sum()),
                "masked_frames": int(masked),
                "loss": float(loss),
                "contrastive_loss": per_frame(out.contrastive_loss),
                "diversity_loss": per_frame(out.diversity_loss),
                "codebook_perplexity": float(out.codevector_perplexity),
            }
        return loss, stats
