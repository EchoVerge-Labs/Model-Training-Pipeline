"""The masked-prediction objective (WavLM Large; HuBERT / mHuBERT-147 share it) for gradient
profiling.

The loss is continued pre-training's (pipeline.training.masked_prediction): the trainer's own
`compute_mask` (transformers' span masking against the CNN output length, padding
excluded), the k-means cluster ids of the pipeline's labels file as targets, the shard
loader's WavLM utterance mixing (pretrain.utterance_mix_prob; labels stay the clean
primary's), and cross-entropy averaged over the masked, labelled frames -- already per
masked frame, so padding and batch length do not scale the gradient.

The head. `microsoft/wavlm-large` ships the encoder only: there is no masked-prediction head
to load, and CoPT puts a new, randomly initialised linear head (`final_proj`, hidden size ->
number of clusters) on top (pipeline.training.masked_model). Gradients sent through a random
head would mostly reflect its initialisation, so before profiling `fit_head` fits ONLY that
head, on the frozen encoder's masked-frame outputs of separate warm-up batches, by
cross-entropy with early stopping on held-out batches. The encoder is hashed before and after
and must not change; the head is then frozen like everything else. This is the one place
an optimizer exists, and it never sees an encoder parameter.

As for XLS-R: LayerDrop is always 0 (every layer gets a gradient in every batch) and dropout
is 0 unless `dropout: params`. The encoder must load from the checkpoint with no missing key,
and its tensors (masked_spec_embed and every layer included) must equal the file's bit for bit.
"""

import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.common.provenance import read_provenance, sha256_file
from pipeline.common.schema import Params
from pipeline.gradprofile.checkpoint_files import checkpoint_tensors
from pipeline.gradprofile.seeding import batch_seed, seed_everything
from pipeline.training.masked_model import BACKBONES, MaskedPredictionModel
from pipeline.training.masked_prediction import compute_mask, prediction_perplexity
from pipeline.training.regularization import check_loaded, regularization

WARMUP_STREAM = "head-warmup"


def wrap_backbone(backbone, num_clusters: int) -> MaskedPredictionModel:
    """CoPT's MaskedPredictionModel around an already loaded encoder (so its loading report
    is available), with a new linear head -- what MaskedPredictionModel(...) builds."""
    model = MaskedPredictionModel.__new__(MaskedPredictionModel)
    nn.Module.__init__(model)
    model.model_type = backbone.config.model_type
    model.backbone = backbone
    model._check_maskable()
    model.final_proj = nn.Linear(backbone.config.hidden_size, num_clusters)
    return model


def verify_encoder(backbone, checkpoint: str, loading_info: dict) -> dict:
    """Refuse an encoder that is not entirely the checkpoint's. Returns the check's record."""
    missing = sorted(loading_info.get("missing_keys") or [])
    mismatched = [str(k) for k in (loading_info.get("mismatched_keys") or [])]
    if missing or mismatched:
        raise RuntimeError(
            f"{checkpoint} did not provide every encoder weight (missing: {missing[:8]}, "
            f"mismatched: {mismatched[:8]}); those would be randomly initialised"
        )
    state = backbone.state_dict()
    stored = checkpoint_tensors(checkpoint, list(state))
    record = {
        "missing_keys": missing,
        "unexpected_keys": sorted(loading_info.get("unexpected_keys") or []),
        "encoder_tensors_compared": None,
        "encoder_matches_checkpoint_file": None,
    }
    if stored is None:
        return record
    # The positional convolution may be stored under its pre-parametrisation names
    # (weight_g / weight_v); every other tensor, the layers and the mask embedding included,
    # must be in the file under its own name.
    must = [k for k in state if k.startswith("encoder.layers.") or k == "masked_spec_embed"]
    absent = [k for k in must if k not in stored]
    differ = [k for k in stored if not torch.equal(state[k].cpu(), stored[k].to(state[k].dtype))]
    if absent or differ:
        raise RuntimeError(
            f"the loaded encoder is not {checkpoint}'s (not in the file: {absent[:6]}, "
            f"different from the file: {differ[:6]})"
        )
    record.update(encoder_tensors_compared=len(stored), encoder_matches_checkpoint_file=True)
    return record


class MaskedPredictionObjective:
    """Loads a HuBERT-family checkpoint (WavLM, HuBERT) with CoPT's masked-prediction head
    and computes its SSL loss; `prepare` fits the head (see the module docstring)."""

    family = "masked_prediction"
    stat_fields = ("accuracy", "prediction_perplexity")
    warmup_needed = True

    def __init__(
        self,
        params: Params,
        checkpoint: str,
        device: torch.device,
        precision: str,
        dropout: str = "off",
        head_warmup=None,
        seed: int = 0,
    ):
        from transformers import Wav2Vec2FeatureExtractor

        cfg = params.pretrain
        self.cfg, self.params, self.device, self.seed = cfg, params, device, seed
        self.warmup = head_warmup
        reg = regularization(cfg, "masked_prediction")
        if dropout == "off":
            reg = dict.fromkeys(reg, 0.0)
        reg["layerdrop"] = 0.0  # every layer in every forward
        from transformers import AutoConfig

        model_type = AutoConfig.from_pretrained(checkpoint).model_type
        if model_type not in BACKBONES:
            raise ValueError(
                f"{checkpoint} is a {model_type!r} model, not one of {sorted(BACKBONES)}"
            )
        backbone, info = BACKBONES[model_type][1].from_pretrained(
            checkpoint, output_loading_info=True, **reg
        )
        self.regularization = check_loaded(backbone.config, reg)
        encoder_check = verify_encoder(backbone, checkpoint, info)
        self.num_clusters = params.cluster.num_clusters
        torch.manual_seed(seed)  # the head's initialisation
        self.model = wrap_backbone(backbone, self.num_clusters).to(device).train()
        self.backbone = self.model.backbone
        self.labels_path = cfg.labels_path
        self.normalize = bool(Wav2Vec2FeatureExtractor.from_pretrained(checkpoint).do_normalize)
        self.use_amp = precision in ("bf16", "fp16")
        self.amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        self.chance_loss = math.log(self.num_clusters)
        self.head_check = {
            "head": "new (CoPT's final_proj), fitted before profiling",
            **encoder_check,
        }
        self.head_fit = None

    @property
    def loader_kwargs(self) -> dict:
        return {"labels_path": self.labels_path, "utterance_mix_prob": self.cfg.utterance_mix_prob}

    @property
    def settings(self) -> dict:
        return {
            "family": self.family,
            "mask_time_prob": self.cfg.mask_time_prob,
            "mask_time_length": self.cfg.mask_time_length,
            "num_clusters": self.num_clusters,
            "utterance_mix_prob": self.cfg.utterance_mix_prob,
            "labels_path": self.labels_path,
            "regularization": self.regularization,
            "normalize_waveform": self.normalize,
            "autocast": str(self.amp_dtype).replace("torch.", "") if self.use_amp else None,
            "head_warmup": self.warmup.model_dump() if self.warmup is not None else None,
        }

    def data_record(self) -> dict:
        """The labels' identity: sha256, and their provenance (shards, k-means) if recorded."""
        if not Path(self.labels_path).is_file():
            raise SystemExit(
                f"no labels file {self.labels_path}: run `make fit-kmeans` and `make labels` "
                f"for this model, or set pretrain.labels_path"
            )
        prov = read_provenance(self.labels_path)
        return {
            "labels": {
                "path": str(self.labels_path),
                "sha256": sha256_file(self.labels_path),
                "kmeans": prov["kmeans"]["path"] if prov else None,
                "kmeans_sha256": prov["kmeans"]["sha256"] if prov else None,
                "labelled_shards_cuts_sha256": prov["shards"]["cuts_sha256"] if prov else None,
            }
        }

    def describe_head(self) -> str:
        fit = self.head_fit or {}
        return (
            f"encoder loaded from the checkpoint (file match: "
            f"{self.head_check['encoder_matches_checkpoint_file']}); head fitted on "
            f"{fit.get('train_frames', 0):,} frames, held-out accuracy "
            f"{fit.get('val_accuracy', float('nan')):.3f} (random head "
            f"{fit.get('initial_val_accuracy', float('nan')):.3f})"
        )

    def sanity_warning(self, summary: dict) -> str | None:
        loss = summary.get("mean_loss")
        if loss is not None and loss > 0.9 * self.chance_loss:
            return (
                f"masked-prediction loss {loss:.3f}/frame is near chance (log(clusters) = "
                f"{self.chance_loss:.3f}); did the head warm-up fit?"
            )
        return None

    # ── one batch ──────────────────────────────────────────────────────────

    def _targets(self, batch):
        """(inputs, attention mask, masked labelled targets with -100 elsewhere, mask, valid
        frames): the trainer's masking and label cropping."""
        x = batch["input_values"].to(self.device)
        attention_mask = batch["attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device)
        mask, sub_attention_mask = compute_mask(
            self.model,
            x,
            attention_mask,
            self.cfg.mask_time_prob,
            self.cfg.mask_time_length,
            self.device,
        )
        return x, attention_mask, labels, mask, sub_attention_mask

    @staticmethod
    def _crop(logits_or_hidden, labels, mask):
        common = min(logits_or_hidden.shape[1], labels.shape[1])
        target = labels[:, :common].clone()
        target[~mask[:, :common]] = -100
        return logits_or_hidden[:, :common], target

    def loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        x, attention_mask, labels, mask, sub_attention_mask = self._targets(batch)
        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            logits = self.model(x, attention_mask=attention_mask, mask_time_indices=mask)
        logits, target = self._crop(logits.float(), labels, mask)  # CE in fp32, as the trainer
        valid = target != -100
        n = int(valid.sum())
        # The trainer's loss -- mean CE over masked, labelled frames (NaN when there are none:
        # the batch is skipped) -- over the selected frames rather than as (B, C, T) with
        # ignore_index: the same value, but CUDA's 2-D nll_loss has no deterministic kernel.
        loss = F.cross_entropy(logits[valid], target[valid])
        with torch.no_grad():
            picked = logits[valid]
            stats = {
                "utterances": int(x.shape[0]),
                "audio_seconds": float(attention_mask.sum()) / 16000.0,
                "padded_seconds": x.numel() / 16000.0,
                "valid_frames": int(sub_attention_mask.sum()),
                "masked_frames": n,
                "loss": float(loss),
                "accuracy": float((picked.argmax(-1) == target[valid]).float().mean())
                if n
                else None,
                "prediction_perplexity": (
                    prediction_perplexity(torch.softmax(picked, -1).sum(0), n) if n else None
                ),
            }
        return loss, stats

    # ── the head warm-up ───────────────────────────────────────────────────

    @torch.no_grad()
    def _features(self, batch, index: int):
        """The frozen encoder's last hidden state at the masked, labelled frames of one
        warm-up batch (masked exactly as when profiling), and their cluster ids."""
        seed_everything(batch_seed(self.seed, WARMUP_STREAM, index))
        x, attention_mask, labels, mask, _ = self._targets(batch)
        with torch.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            hidden = self.backbone(
                x, attention_mask=attention_mask, mask_time_indices=mask
            ).last_hidden_state
        hidden, target = self._crop(hidden.float(), labels, mask)
        valid = target != -100
        return hidden[valid], target[valid]

    def _evaluate(self, feats, labels, chunk: int) -> tuple[float, float]:
        head = self.model.final_proj
        loss_sum, correct = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(labels), chunk):
                logits = head(feats[i : i + chunk])
                y = labels[i : i + chunk]
                loss_sum += float(F.cross_entropy(logits, y, reduction="sum"))
                correct += int((logits.argmax(-1) == y).sum())
        return loss_sum / len(labels), correct / len(labels)

    def prepare(self, warmup_batches: dict, log=print) -> dict:
        """Fit the head (and only the head) on `warmup_batches` ({language: iterable}),
        taking hw.batches_per_language from each, interleaved. Returns the fit's record;
        its per-epoch curve is under "curve"."""
        hw = self.warmup
        started = time.perf_counter()
        self.model.requires_grad_(False)
        iterators = {lang: iter(b) for lang, b in warmup_batches.items()}
        per_batch = []  # (features, labels) per warm-up batch, languages interleaved
        index = 0
        for _ in range(hw.batches_per_language):
            for lang, it in iterators.items():
                try:
                    batch = next(it)
                except StopIteration:
                    log(f"WARNING: head warm-up: {lang} data ran out")
                    continue
                f, y = self._features(batch, index)
                index += 1
                if len(y):
                    per_batch.append((f, y))
        n_val = max(1, round(hw.val_fraction * len(per_batch)))
        if len(per_batch) - n_val < 1:
            raise RuntimeError(
                f"head warm-up needs at least 2 batches with masked frames, got {len(per_batch)}"
            )
        # Held-out = every k-th batch (both languages), so it is not one language's tail.
        step = max(1, len(per_batch) // n_val)
        val_ids = set(range(step - 1, len(per_batch), step)[:n_val])
        train = [p for i, p in enumerate(per_batch) if i not in val_ids]
        val = [p for i, p in enumerate(per_batch) if i in val_ids]
        x_tr, y_tr = torch.cat([f for f, _ in train]), torch.cat([y for _, y in train])
        x_va, y_va = torch.cat([f for f, _ in val]), torch.cat([y for _, y in val])
        if int(y_tr.max()) >= self.num_clusters:
            raise RuntimeError(f"label {int(y_tr.max())} >= num_clusters {self.num_clusters}")

        head = self.model.final_proj
        torch.manual_seed(self.seed)
        head.reset_parameters()
        chunk = hw.minibatch_frames
        initial = self._evaluate(x_va, y_va, chunk)
        head.requires_grad_(True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=hw.lr, weight_decay=0.0)
        generator = torch.Generator().manual_seed(self.seed)
        best = (initial[0], {k: v.clone() for k, v in head.state_dict().items()}, 0)
        curve, bad = [], 0
        for epoch in range(1, hw.max_epochs + 1):
            for idx in torch.randperm(len(y_tr), generator=generator).split(chunk):
                idx = idx.to(x_tr.device)
                loss = F.cross_entropy(head(x_tr[idx]), y_tr[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            tr = self._evaluate(x_tr, y_tr, chunk)
            va = self._evaluate(x_va, y_va, chunk)
            curve.append(
                {
                    "epoch": epoch,
                    "train_loss": tr[0],
                    "train_accuracy": tr[1],
                    "val_loss": va[0],
                    "val_accuracy": va[1],
                }
            )
            if va[0] < best[0] - 1e-4:
                best, bad = (va[0], {k: v.clone() for k, v in head.state_dict().items()}, epoch), 0
            else:
                bad += 1
                if bad >= hw.patience:
                    break
        head.load_state_dict(best[1])
        head.requires_grad_(False)
        del optimizer
        val_loss, val_acc = self._evaluate(x_va, y_va, chunk)
        majority = float(torch.bincount(y_va, minlength=self.num_clusters).max()) / len(y_va)
        self.head_fit = {
            "warmup_batches": len(per_batch),
            "train_frames": len(y_tr),
            "val_frames": len(y_va),
            "epochs_run": len(curve),
            "best_epoch": best[2],
            "stopped_early": len(curve) < hw.max_epochs,
            "initial_val_loss": initial[0],
            "initial_val_accuracy": initial[1],
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "val_majority_class_accuracy": majority,
            "chance_loss": self.chance_loss,
            "seconds": round(time.perf_counter() - started, 1),
            "curve": curve,
        }
        if best[2] == 0:
            log("WARNING: head warm-up never beat the random head on held-out batches")
        elif not self.head_fit["stopped_early"]:
            log(f"WARNING: head warm-up was still improving after {hw.max_epochs} epochs")
        return self.head_fit
