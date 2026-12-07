"""Continued pre-training of the HuBERT family (mHuBERT-147, HuBERT Large, WavLM Large).

One trainer for all three models. `params.model_key` (set in each params file) picks
the encoder class; the run's name and folders come from pipeline.common.naming; everything
else is shared. All three keep the HuBERT objective: masked prediction of k-means
pseudo-labels (data/labels/, produced by pipeline.labels.fit_kmeans +
pipeline.labels.assign_cluster_labels from layer-N features of the original
pretrained model -- see pipeline.labels.layer_features), not wav2vec2's contrastive learning with a
quantizer/codebook. transformers has no pretraining class for it, so this loads the
plain encoder (pipeline.training.masked_model.MaskedPredictionModel) and trains a
linear head against the precomputed cluster ids. The encoder is the already-pretrained
checkpoint; its architecture and the objective are not changed. WavLM additionally mixes
utterances (pretrain.utterance_mix_prob > 0; the labels stay those of the clean primary).
Re-running the launch script resumes from the newest complete checkpoint
(backbone + head + optimizer + step).

Key changes from a typical HF fine-tuning script:
  - Loads from Lhotse Shar tarballs (not HF datasets)
  - Uses raw DDP + torch.amp (not HF Accelerator)
  - Tri-stage LR schedule (warmup / hold / exponential decay)
  - MLflow logging to DagsHub

Mask generation reuses transformers' own `_compute_mask_indices` (the same
helper the encoders' `_mask_hidden_states` fall back to when no
mask_time_indices is given) so training explicitly controls which frames are
masked -- masking is the encoder's own mechanism (via `masked_spec_embed`),
not a hand-rolled one. `mask_time_indices` must be `torch.bool`: the encoders index
`hidden_states[mask_time_indices] = ...` directly with no internal dtype
cast (unlike Wav2Vec2ForPreTraining, which casts before use).

Usage:
  # Single node (the model comes from model_key in the params file)
  torchrun --nproc_per_node=1 -m pipeline.training.masked_prediction --config params-wavlm.yaml

  # Two nodes
  torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \
           --rdzv_backend=c10d --rdzv_endpoint=10.0.0.1:29500 \
           -m pipeline.training.masked_prediction --config params-wavlm.yaml
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import Wav2Vec2FeatureExtractor
from transformers.models.hubert.modeling_hubert import _compute_mask_indices

from pipeline.common.callbacks import MaskedAccuracyStallDetector
from pipeline.common.checkpoints import (
    HEAD_FILE,
    STATE_FILE,
    checkpoint_step,
    is_complete_checkpoint,
    latest_checkpoint,
    load_training_state,
    prepare_curves,
    prune_checkpoints,
    save_checkpoint,
)
from pipeline.common.data_check import check_training_data
from pipeline.common.datamodule import create_dataloader, create_language_dataloaders
from pipeline.common.device import get_device
from pipeline.common.provenance import require_committed_code
from pipeline.common.schema import Params, add_run_args, load_params, variants_arg
from pipeline.common.tracking import (
    CONFIG_FILE,
    claim_run_folder,
    finish_training_run,
    language_batching_params,
    nondefault_method_params,
    start_training_run,
    write_run_config,
)
from pipeline.models.registry import (
    describe_feature_encoder,
    feature_encoder_status,
    get_model_spec,
)
from pipeline.pecopt import adapter_health, apply_pecopt, is_adapter_key
from pipeline.training.language_batching import (
    LanguageBatchSource,
    LanguageSchedule,
    LanguageTracker,
    assert_ranks_agree,
    language_curves_header,
    log_languages,
)
from pipeline.training.masked_model import MaskedPredictionModel
from pipeline.training.regularization import check_loaded, regularization

# Must be set before the first CUDA allocation. Less fragmentation on the GB10's
# unified memory (same as main's wav2vec2 run).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ─── Tri-stage LR schedule ──────────────────────────────────────────────
#
# Phase 1: linear warmup from 0 → peak_lr         (0 → warmup_updates)
# Phase 2: hold at peak_lr                        (warmup_updates → hold_end)
# Phase 3: exponential decay from peak_lr → 0     (hold_end → max_updates)
#
# hold_end = warmup_updates + hold_ratio * (max_updates - warmup_updates)
#
# This is the schedule fairseq uses for HuBERT/Wav2Vec2 pre-training, not a cosine.


CURVES_HEADER = "step,loss,masked_accuracy,unmasked_accuracy,pred_perplexity,grad_norm,lr,audio_sec_per_wall_sec"


def get_tri_stage_lr(
    step: int,
    peak_lr: float,
    warmup_updates: int,
    hold_ratio: float,
    max_updates: int,
) -> float:
    """Compute learning rate at a given step using the tri-stage schedule."""
    hold_updates = int(hold_ratio * (max_updates - warmup_updates))
    hold_end = warmup_updates + hold_updates
    decay_updates = max_updates - hold_end

    if step < warmup_updates:
        # Phase 1: linear warmup
        if warmup_updates == 0:
            return peak_lr
        return peak_lr * step / warmup_updates

    elif step < hold_end:
        # Phase 2: hold
        return peak_lr

    else:
        # Phase 3: exponential decay
        if decay_updates == 0:
            return peak_lr
        decay_step = step - hold_end
        # Exponential decay to ~0 at max_updates
        # lr = peak_lr * gamma^decay_step, where gamma chosen so final lr ≈ peak_lr * 0.01
        gamma = (0.01) ** (1.0 / max(decay_updates, 1))
        return peak_lr * (gamma**decay_step)


# ─── Mask generation ─────────────────────────────────────────────────────
#
# Reuses transformers' own `_compute_mask_indices` (numpy-based), computed
# against the *feature-extractor output* length (the transformer's input
# length after the CNN downsamples), using the reduced attention mask so
# padded frames are never masked.


def compute_mask(
    model,
    input_values: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_prob: float,
    mask_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (mask_time_indices, sub_attention_mask), both as torch tensors
    on `device`. mask_time_indices is torch.bool -- HubertModel indexes
    hidden_states with it directly (hidden_states[mask_time_indices] = ...),
    with no internal dtype cast."""
    batch_size = input_values.shape[0]
    seq_length = int(model._get_feat_extract_output_lengths(input_values.shape[-1]))

    sub_attention_mask = model._get_feature_vector_attention_mask(seq_length, attention_mask)

    features_shape = (batch_size, seq_length)
    mask_time_indices = _compute_mask_indices(
        features_shape,
        mask_prob=mask_prob,
        mask_length=mask_length,
        attention_mask=sub_attention_mask,
        min_masks=2,
    )
    mask_time_indices = torch.tensor(mask_time_indices, dtype=torch.bool, device=device)
    return mask_time_indices, sub_attention_mask


# ─── Checkpointing ───────────────────────────────────────────────────────


def prediction_perplexity(prob_sum: torch.Tensor, n_frames: int) -> float:
    """exp(entropy) of the average predicted distribution over masked frames:
    ~1 means the model predicts one cluster for everything (collapse), up to
    num_clusters when it uses them all evenly."""
    mean_probs = prob_sum / max(n_frames, 1)
    entropy = -(mean_probs * torch.log(mean_probs.clamp_min(1e-10))).sum()
    return float(torch.exp(entropy).item())


# ─── Training ──────────────────────────────────────────────────────────


def resume_point(
    resume_from: str | Path | None,
    output_dir: Path,
    auto_resume: bool,
    parameter_efficient: bool = False,
) -> tuple[int, Path] | None:
    """(step, checkpoint dir) to resume from, or None to start fresh. An explicit
    --resume-from must be a complete checkpoint; otherwise the newest complete one in
    output_dir is used (--no-resume disables that). A PE-CoPT run's checkpoint is only
    complete with its pecopt.json and adapter file. Mirrors the contrastive trainer."""
    if resume_from is not None:
        path = Path(resume_from)
        if not is_complete_checkpoint(path, parameter_efficient=parameter_efficient):
            raise FileNotFoundError(
                f"--resume-from {path}: not a complete checkpoint (needs config.json, model "
                f"weights, {HEAD_FILE} and {STATE_FILE}, and for PE-CoPT pecopt.json and "
                f"its adapter file)"
            )
        return checkpoint_step(path), path
    if not auto_resume:
        return None
    return latest_checkpoint(output_dir, parameter_efficient=parameter_efficient)


def build_masked_model(spec, cfg, num_clusters: int, resume_dir: Path | None = None):
    """The model a run trains: base encoder + new head, then the CNN switch, then the
    PE-CoPT method (if any), then a resumed checkpoint's weights (if any). The CNN is frozen
    before PE-CoPT injects anything, so freezing it cannot freeze a stem adapter inside it.
    Returns (model, the regularisation it really has, number of layers PE-CoPT injected into).

    The PE-CoPT modules are injected before the checkpoint is loaded, so a resumed run
    restores its trained adapters instead of training fresh ones under a restored optimizer.
    """
    model = MaskedPredictionModel(
        spec.hf_model_type,
        cfg.base_model,
        num_clusters=num_clusters,
        regularization=regularization(cfg, "masked_prediction"),
    )
    # What the model really has, checked against the params file; logged by the caller.
    loaded_regularization = check_loaded(model.config, regularization(cfg, "masked_prediction"))

    # Full CoPT trains the CNN feature encoder too; pretrain.freeze_feature_encoder: true
    # freezes it (transformer-only). Same switch for every model.
    if cfg.freeze_feature_encoder:
        model.freeze_feature_encoder()

    # Training method: full_copt (the default) changes nothing.
    injected = apply_pecopt(model, cfg.pecopt)
    if cfg.pecopt.is_parameter_efficient and injected != model.config.num_hidden_layers:
        raise RuntimeError(
            f"{cfg.pecopt.method} was injected into {injected} layers, but the encoder has "
            f"{model.config.num_hidden_layers}"
        )
    if cfg.pecopt.is_parameter_efficient:
        frozen = [
            n
            for n, p in model.backbone.named_parameters()
            if is_adapter_key(cfg.pecopt, n) and not p.requires_grad
        ]
        if frozen:
            raise RuntimeError(f"PE-CoPT adapters are frozen and would never train: {frozen[:3]}")
    if resume_dir is not None:
        model.load_checkpoint(resume_dir)
    return model, loaded_regularization, injected


def build_optimizer(raw_model, cfg) -> torch.optim.Optimizer:
    """AdamW over exactly the trainable parameters, in two groups: the encoder (or, in a
    PE-CoPT run, its injected adapters) and the masked-prediction head.

    Full CoPT: the head starts random while the encoder is pretrained, so the head gets
    pretrain.peak_lr x head_lr_mult (lr_mult), both on the tri-stage schedule.
    PE-CoPT: each group has its own peak LR (pecopt.adapter_lr / pecopt.head_lr); the
    adapters' schedule starts after pecopt.head_warmup_updates (start) and they get
    pecopt.adapter_weight_decay. A head warm-up as long as the run trains the head alone:
    the head-only reference (the adapters keep B = 0).
    """
    encoder = [p for p in raw_model.backbone.parameters() if p.requires_grad]
    head = list(raw_model.final_proj.parameters())
    pe = cfg.pecopt
    if pe.is_parameter_efficient:
        head_only = pe.head_warmup_updates >= cfg.max_updates
        if not head_only and pe.head_warmup_updates + cfg.warmup_updates >= cfg.max_updates:
            raise ValueError(
                f"pecopt.head_warmup_updates ({pe.head_warmup_updates}) + warmup_updates "
                f"({cfg.warmup_updates}) leave the adapters no update past their warmup in "
                f"max_updates={cfg.max_updates}"
            )
        groups = [
            {
                "params": encoder,
                "lr_mult": 1.0,
                "peak_lr": pe.adapter_lr,
                "start": pe.head_warmup_updates,
                "weight_decay": pe.adapter_weight_decay,
            },
            {"params": head, "lr_mult": 1.0, "peak_lr": pe.head_lr, "start": 0},
        ]
    else:
        groups = [
            {"params": encoder, "lr_mult": 1.0},
            {"params": head, "lr_mult": cfg.head_lr_mult},
        ]
    optimizer = torch.optim.AdamW(
        groups,
        lr=cfg.peak_lr,
        betas=tuple(cfg.adam_betas),
        eps=cfg.adam_eps,
        weight_decay=cfg.weight_decay,
    )
    in_optimizer = {id(p) for g in optimizer.param_groups for p in g["params"]}
    trainable = {id(p) for p in raw_model.parameters() if p.requires_grad}
    if in_optimizer != trainable:
        raise RuntimeError(
            f"the optimizer holds {len(in_optimizer)} tensors but {len(trainable)} are trainable"
        )
    return optimizer


def group_lr(group: dict, step: int, cfg) -> float:
    """A parameter group's LR at `step`: the run's tri-stage schedule x lr_mult, or for a
    group with its own peak_lr, that schedule shifted to begin at the group's start."""
    if "peak_lr" not in group:
        lr = get_tri_stage_lr(
            step, cfg.peak_lr, cfg.warmup_updates, cfg.hold_ratio, cfg.max_updates
        )
        return lr * group["lr_mult"]
    start = group["start"]
    if step < start:
        return 0.0
    return get_tri_stage_lr(
        step - start, group["peak_lr"], cfg.warmup_updates, cfg.hold_ratio, cfg.max_updates - start
    )


def group_grad_norm(group: dict) -> float:
    """L2 norm of a parameter group's gradients (parameters without one count as zero)."""
    grads = [p.grad.detach().float().norm() for p in group["params"] if p.grad is not None]
    return torch.stack(grads).norm().item() if grads else 0.0


def drop_frozen_grads(optimizer, step: int, pecopt) -> None:
    """PE-CoPT: drop the gradients of the group that does not train at `step`, so AdamW leaves
    its weights and moments untouched. During the head warm-up that is the adapters (group 0);
    afterwards, with adapter_freeze_head, it is the head (group 1)."""
    if not pecopt.is_parameter_efficient:
        return
    if step < pecopt.head_warmup_updates:
        frozen = optimizer.param_groups[0]
    elif pecopt.adapter_freeze_head:
        frozen = optimizer.param_groups[1]
    else:
        return
    for p in frozen["params"]:
        p.grad = None


def pe_size_params(raw_model, cfg, injected: int) -> dict:
    """MLflow params of a PE-CoPT run: where it injected and how much it trains."""
    if not cfg.pecopt.is_parameter_efficient:
        return {}
    import transformers

    total = sum(p.numel() for p in raw_model.parameters())
    trainable = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    adapters = sum(p.numel() for p in raw_model.backbone.parameters() if p.requires_grad)
    return {
        "pecopt_injected_layers": injected,
        "pecopt_adapter_params": adapters,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_fraction": round(trainable / total, 6),
        "transformers_version": transformers.__version__,
    }


def pe_health_metrics(
    raw_model, input_values, attention_mask, adapter_gn, head_gn, amp_dtype, use_amp
) -> dict:
    """Adapter health at a log step: mean gradient norms over the window, the branch/W_o
    output ratio and conv spread of the latest (masked) training forward, and the conv
    spread of the same micro-batch without SSL masking -- what the adapters see downstream
    (a large gap means utterance-level GroupNorm statistics differ between the two) -- and,
    from that unmasked eval forward (every layer runs), each layer's delta ratio."""
    metrics = {
        "train/adapter_grad_norm": round(adapter_gn, 6),
        "train/head_grad_norm": round(head_gn, 6),
    }
    metrics.update(
        {f"train/{k}": round(v, 6) for k, v in adapter_health(raw_model.backbone).items()}
    )
    was_training = raw_model.training
    raw_model.eval()  # no dropout or LayerDrop, so every layer reports
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
        raw_model(input_values, attention_mask=attention_mask)
    raw_model.train(was_training)
    unmasked = adapter_health(raw_model.backbone, per_layer=True)
    if "gc_lora_conv_std" in unmasked:  # not in the LoRA-Output control
        metrics["train/gc_lora_conv_std_unmasked"] = round(unmasked["gc_lora_conv_std"], 6)
    for key, value in unmasked.items():
        if key.startswith("adapter_delta_ratio/layer_"):
            metrics[f"train/{key.replace('adapter_delta_ratio', 'delta_ratio_unmasked')}"] = round(
                value, 6
            )
    return metrics


def pe_layers_header(layers: int) -> str:
    return "step," + ",".join(f"layer_{i:02d}" for i in range(layers))


def pe_layers_row(step: int, metrics: dict, layers: int) -> str:
    """One row of pretrain_pe_layers.csv: each layer's unmasked delta ratio at `step`."""
    values = [metrics.get(f"train/delta_ratio_unmasked/layer_{i:02d}") for i in range(layers)]
    return f"{step}," + ",".join("" if v is None else f"{v:.6f}" for v in values)


def train(
    params: Params,
    config_path: str = "params-mhubert147.yaml",
    resume_from: str | Path | None = None,
    auto_resume: bool = True,
):
    """config_path is only read back for the MLflow section; everything else is in `params`."""
    spec = get_model_spec(params.model_key)
    if spec.family != "masked_prediction":
        raise ValueError(f"{spec.key} is a {spec.family} model; use the contrastive trainer")
    reports_dir = params.reports_dir  # reports/<run name>/
    cfg = params.pretrain
    num_clusters = params.cluster.num_clusters
    lb = cfg.language_batching
    homogeneous = lb.enabled

    # ── Distributed setup ──
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0

    if world_size > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)

    device = get_device(local_rank)
    torch.cuda.set_per_process_memory_fraction(cfg.max_gpu_memory_fraction, device)

    # Checked before the run folder is claimed, so a refused start leaves nothing behind.
    # The shards (and labels, k-means) must be the data the config names: checked on every
    # rank, since each node reads its own copy.
    data_tags = check_training_data(params)
    require_committed_code()  # no run on code no commit could reproduce (ALLOW_DIRTY=1)
    # models/<run>/run.json: this folder is this config's, or the run stops here.
    claim_run_folder(params, write=int(os.environ.get("LOCAL_RANK", "0")) == 0)

    if is_main:
        print(f"Run: {params.run} (data {params.data_id})")
        print(f"World size: {world_size}, device: {device}")
        print(f"Base model: {cfg.base_model}")
        print(f"Precision: {cfg.precision}")
        print(f"Max updates: {cfg.max_updates}")
        print(f"Peak LR: {cfg.peak_lr}")
        print(f"Num clusters: {num_clusters}")
        print(f"Target batch seconds: {cfg.target_batch_seconds}")
        if homogeneous:
            print(
                f"Language-homogeneous updates: {lb.mode}, languages={lb.languages}, "
                f"p={lb.probabilities}, window={lb.window}, seed={lb.seed}"
            )

    # ── Resume point ──
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if is_main:
        for stale in output_dir.glob("checkpoint-*.tmp"):  # a save that never finished
            shutil.rmtree(stale, ignore_errors=True)
    resume = resume_point(resume_from, output_dir, auto_resume, cfg.pecopt.is_parameter_efficient)
    resume_step = resume[0] if resume else 0
    if world_size > 1:
        # Every rank reads its own output_dir; ranks on different nodes must
        # agree on where they resume or their optimizer states would diverge.
        steps = torch.tensor([resume_step], device=device)
        lo, hi = steps.clone(), steps.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX)
        if lo.item() != hi.item():
            raise RuntimeError(
                f"ranks disagree on the resume checkpoint (steps {lo.item()}..{hi.item()}) -- "
                f"copy {output_dir}/checkpoint-{hi.item()} to every node"
            )

    # ── Load model ──
    model, loaded_regularization, injected = build_masked_model(
        spec, cfg, num_clusters, resume[1] if resume else None
    )
    if is_main:
        print(f"Regularisation: {loaded_regularization}")
        if resume:
            print(f"Resuming from {resume[1]} (step {resume_step})")
        if cfg.pecopt.is_parameter_efficient:
            print(f"PE-CoPT: {cfg.pecopt.method} injected into {injected} layers")

    if is_main:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {total / 1e6:.1f}M total, {trainable / 1e6:.1f}M trainable")
        print(describe_feature_encoder(model, spec))

    model.to(device)

    if world_size > 1:
        # layerdrop skips layers at random, leaving their parameters without a
        # gradient in that step, which DDP only tolerates with this flag.
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=cfg.layerdrop > 0)

    # Unwrap for accessing config/methods not proxied by DDP (mask helpers,
    # save_pretrained)
    raw_model = model.module if hasattr(model, "module") else model

    # ── Feature extractor (saved with checkpoints; its do_normalize flag decides
    #    whether utterances are normalised, exactly as the base model expects) ──
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(cfg.base_model)
    normalize = bool(feature_extractor.do_normalize)
    if is_main:
        print(f"Waveform normalisation (do_normalize): {normalize}")

    # ── Optimizer ──
    optimizer = build_optimizer(raw_model, cfg)
    state = None
    if resume:
        state = load_training_state(resume[1], "cpu")
        try:
            optimizer.load_state_dict(state["optimizer"])
        except ValueError as e:
            raise RuntimeError(
                f"cannot restore the optimizer from {resume[1]}: {e} -- do "
                f"freeze_feature_encoder, pecopt or the model differ from when it was saved?"
            ) from e

    # ── Data ──
    # Seed with the resume step so a resumed run doesn't replay the exact shard order
    # it already trained on (a fresh run is step 0, i.e. seed 0 as before). Matches
    # the contrastive trainer.
    loader_args = {
        "shar_dir": params.shard.output_dir,
        "per_device_max_seconds": cfg.per_device_max_seconds,
        "num_workers": cfg.num_workers,
        "seed": resume_step,
        "labels_path": cfg.labels_path,
        "normalize": normalize,
        "utterance_mix_prob": cfg.utterance_mix_prob,
    }
    schedule = tracker = batch_source = data_iter = None
    if homogeneous:
        # One stream per language; each update draws all its micro-batches from the language
        # the schedule (a pure function of seed and step) gives it.
        schedule = LanguageSchedule(lb)
        tracker = LanguageTracker(lb.languages)
        batch_source = LanguageBatchSource(
            create_language_dataloaders(languages=lb.languages, **loader_args)
        )
        tracker.load_state((state or {}).get("language_stats"), schedule.counts_before(resume_step))
    else:
        dataloader = create_dataloader(**loader_args)
        data_iter = iter(dataloader)

    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    # ── Gradient accumulation ──
    # target_batch_seconds / (per_device_max_seconds * world_size)
    grad_accum_steps = max(
        1, int(cfg.target_batch_seconds / (cfg.per_device_max_seconds * world_size))
    )
    if is_main:
        print(f"Gradient accumulation steps: {grad_accum_steps}")
        print(
            f"Effective batch: ~{cfg.per_device_max_seconds * world_size * grad_accum_steps:.0f}s "
            f"audio per update"
        )

    # ── Logging ──
    mlflow_logger = None
    stall_detector = None
    if is_main:
        try:
            # One MLflow run per training run, reopened on resume (pipeline.common.tracking).
            run_params = {
                "base_model": cfg.base_model,
                "precision": cfg.precision,
                "max_updates": cfg.max_updates,
                "warmup_updates": cfg.warmup_updates,
                "peak_lr": cfg.peak_lr,
                "lr_schedule": cfg.lr_schedule,
                "hold_ratio": cfg.hold_ratio,
                "target_batch_seconds": cfg.target_batch_seconds,
                "per_device_max_seconds": cfg.per_device_max_seconds,
                "grad_accum_steps": grad_accum_steps,
                "mask_time_prob": cfg.mask_time_prob,
                "mask_time_length": cfg.mask_time_length,
                "num_clusters": num_clusters,
                "freeze_feature_encoder": cfg.freeze_feature_encoder,
                "cnn_params_trainable": feature_encoder_status(raw_model, spec)[1],
                **loaded_regularization,
                "utterance_mix_prob": cfg.utterance_mix_prob,
                "normalize": normalize,
                **nondefault_method_params(cfg),
                **language_batching_params(lb),
                **pe_size_params(raw_model, cfg, injected),
            }
            mlflow_logger = start_training_run(params, config_path, resume_step, run_params)
            if mlflow_logger is not None:
                mlflow_logger.set_tags(data_tags)
        except Exception as e:  # noqa: BLE001 -- experiment tracking must never kill a training run
            print(f"WARNING: MLflow setup failed: {e}")
            mlflow_logger = None

        # Kill only after ~a fifth of the run (at least 3 checks) sits at chance
        # or collapsed, so the threshold is reachable within max_updates.
        stall_detector = MaskedAccuracyStallDetector(
            num_clusters=num_clusters,
            max_consecutive_before_kill=max(3, cfg.max_updates // cfg.eval_every_updates // 5),
        )

    # ── Precision ──
    use_amp = cfg.precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if cfg.precision == "bf16" else torch.float16

    # ── Training loop ──
    model.train()
    global_step = resume_step
    accum_loss = 0.0
    accum_correct = 0
    accum_valid = 0
    accum_un_correct = 0
    accum_un_valid = 0
    accum_probs = torch.zeros(num_clusters, device=device)
    accum_grad_norm = 0.0
    accum_num_losses = 0
    accum_audio_seconds = 0.0
    accum_adapter_grad_norm = accum_head_grad_norm = 0.0  # PE-CoPT only
    last_logged_loss = None  # the accumulators reset at every log step, so keep the last value
    log_start_time = time.perf_counter()

    # CSV for loss curves (and per-language curves for a homogeneous run)
    curves_path = reports_dir / "pretrain_curves.csv"
    lang_curves_path = reports_dir / "pretrain_language_curves.csv"
    # PE-CoPT: each layer's adapter delta ratio, for plots without DagsHub
    pe_layers_path = reports_dir / "pretrain_pe_layers.csv"
    if is_main:
        prepare_curves(curves_path, resume_step, CURVES_HEADER)
        if cfg.pecopt.is_parameter_efficient:
            prepare_curves(pe_layers_path, resume_step, pe_layers_header(injected))
        if homogeneous:
            prepare_curves(lang_curves_path, resume_step, language_curves_header(lb.languages))

    if is_main:
        print(f"\n{'=' * 60}")
        print("Starting continued pre-training")
        print(f"{'=' * 60}\n")

    # Rank-0-only decision (masked-accuracy stall) that every rank must agree
    # to act on before the next collective op (DDP's backward all-reduce) --
    # otherwise a `break` gated by `if is_main:` alone would leave non-main
    # ranks waiting forever on a gradient sync that rank 0 never issues again.
    stop_signal = torch.zeros(1, device=device)

    while global_step < cfg.max_updates:
        optimizer.zero_grad()

        # Homogeneous: one language for the whole update, the same on every rank.
        update_language = None
        if homogeneous:
            update_language = schedule.language_at(global_step)
            assert_ranks_agree(update_language, lb.languages, device, tracker)
            tracker.begin_update()

        for accum_step in range(grad_accum_steps):
            if homogeneous:
                batch = batch_source.next(update_language)
                tracker.check_microbatch(batch, update_language)
            else:
                # Get batch (restart iterator if exhausted = new epoch)
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(dataloader)
                    batch = next(data_iter)

            input_values = batch["input_values"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            mask_time_indices, _sub_attention_mask = compute_mask(
                raw_model,
                input_values,
                attention_mask,
                cfg.mask_time_prob,
                cfg.mask_time_length,
                device,
            )

            # Forward pass
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(
                    input_values,
                    attention_mask=attention_mask,
                    mask_time_indices=mask_time_indices,
                )

            # Frame counts should already agree by construction (MFCC labels
            # were extracted to the same conv-output length the trainer computes
            # here) -- crop to the overlap as a defensive guard against any
            # off-by-a-few edge case rather than crashing mid-run.
            common_len = min(logits.shape[1], labels.shape[1])
            logits = logits[:, :common_len].float()  # CE in fp32, not bf16
            label_frames = labels[:, :common_len]
            mask_time_indices = mask_time_indices[:, :common_len]
            target = label_frames.clone()
            target[~mask_time_indices] = -100

            if (target != -100).any():
                loss = loss_fn(logits.transpose(1, 2), target)
            else:
                # no masked, labelled frame (all-padding crop): a zero loss that
                # still touches the graph, so DDP's gradient sync stays in step
                loss = logits.sum() * 0.0

            scaled_loss = loss / grad_accum_steps
            scaled_loss.backward()

            # Track losses for logging
            with torch.no_grad():
                valid = target != -100
                n_valid = int(valid.sum().item())
                preds = logits.argmax(-1)
                if n_valid > 0:
                    accum_correct += int((preds[valid] == target[valid]).sum().item())
                    accum_valid += n_valid
                    accum_probs += torch.softmax(logits[valid], dim=-1).sum(0)
                unmasked = (label_frames != -100) & ~mask_time_indices
                n_un = int(unmasked.sum().item())
                if n_un > 0:
                    accum_un_correct += int(
                        (preds[unmasked] == label_frames[unmasked]).sum().item()
                    )
                    accum_un_valid += n_un
                accum_loss += loss.item()
                accum_num_losses += 1
                accum_audio_seconds += attention_mask.sum().item() / 16000.0  # 16kHz
                if homogeneous:
                    tracker.add_microbatch(
                        update_language, attention_mask.sum().item() / 16000.0, loss.item()
                    )

        if homogeneous:
            tracker.end_update(update_language)

        # PE-CoPT head warm-up: only the head steps, the adapters keep their init (and their
        # AdamW state stays empty); a frozen head stops stepping after it. After DDP's
        # all-reduce, so every rank drops the same grads.
        drop_frozen_grads(optimizer, global_step, cfg.pecopt)

        if cfg.pecopt.is_parameter_efficient and is_main:
            adapter_gn, head_gn = (group_grad_norm(g) for g in optimizer.param_groups)
            accum_adapter_grad_norm += adapter_gn
            accum_head_grad_norm += head_gn

        # Gradient clipping
        if cfg.max_grad_norm > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.max_grad_norm,
            )
            accum_grad_norm += grad_norm.item()
        else:
            accum_grad_norm += 0.0

        # LR schedule (logged: the first group's, the encoder's or the adapters')
        for param_group in optimizer.param_groups:
            param_group["lr"] = group_lr(param_group, global_step, cfg)
        lr = optimizer.param_groups[0]["lr"]

        # Optimizer step
        optimizer.step()
        global_step += 1

        # Per-language audio totals are summed over ranks: a collective every rank joins,
        # at the same (step-determined) moments.
        if homogeneous and (
            global_step % cfg.eval_every_updates == 0 or global_step % cfg.save_every_updates == 0
        ):
            tracker.reduce_seconds(device)

        # ── Logging ──
        if is_main and global_step % cfg.eval_every_updates == 0:
            elapsed = time.perf_counter() - log_start_time
            avg_loss = accum_loss / max(accum_num_losses, 1)
            last_logged_loss = avg_loss
            masked_accuracy = accum_correct / max(accum_valid, 1)
            unmasked_accuracy = accum_un_correct / max(accum_un_valid, 1)
            perplexity = prediction_perplexity(accum_probs, accum_valid)
            avg_grad_norm = accum_grad_norm / (cfg.eval_every_updates)
            audio_throughput = accum_audio_seconds / elapsed if elapsed > 0 else 0

            metrics = {
                "train/loss": round(avg_loss, 4),
                "train/masked_accuracy": round(masked_accuracy, 4),
                "train/unmasked_accuracy": round(unmasked_accuracy, 4),
                "train/pred_perplexity": round(perplexity, 2),
                "train/grad_norm": round(avg_grad_norm, 4),
                "train/lr": lr,
                "train/audio_sec_per_wall_sec": round(audio_throughput, 1),
            }

            print(
                f"Step {global_step}/{cfg.max_updates} | "
                f"loss={avg_loss:.4f} | "
                f"acc={masked_accuracy:.4f} | "
                f"acc_unmasked={unmasked_accuracy:.4f} | "
                f"ppl={perplexity:.1f} | "
                f"gnorm={avg_grad_norm:.3f} | "
                f"lr={lr:.2e} | "
                f"{audio_throughput:.0f} aud-s/wall-s"
            )

            if homogeneous:
                metrics.update(
                    log_languages(tracker, update_language, global_step, lang_curves_path)
                )
            if cfg.pecopt.is_parameter_efficient:
                metrics.update(
                    pe_health_metrics(
                        raw_model,
                        input_values,
                        attention_mask,
                        accum_adapter_grad_norm / cfg.eval_every_updates,
                        accum_head_grad_norm / cfg.eval_every_updates,
                        amp_dtype,
                        use_amp,
                    )
                )
                accum_adapter_grad_norm = accum_head_grad_norm = 0.0
                with open(pe_layers_path, "a") as f:
                    f.write(pe_layers_row(global_step, metrics, injected) + "\n")

            if mlflow_logger:
                mlflow_logger.log_metrics(metrics, step=global_step)

            # Write to CSV
            with open(curves_path, "a") as f:
                f.write(
                    f"{global_step},{avg_loss:.6f},{masked_accuracy:.6f},"
                    f"{unmasked_accuracy:.6f},{perplexity:.3f},"
                    f"{avg_grad_norm:.4f},{lr:.8f},{audio_throughput:.1f}\n"
                )

            # Masked-accuracy stall check
            if stall_detector:
                should_continue = stall_detector.check(masked_accuracy, global_step, perplexity)
                if not should_continue:
                    print("KILLING TRAINING: masked-prediction accuracy stalled")
                    stop_signal[0] = 1.0

            # Reset accumulators
            accum_loss = 0.0
            accum_correct = 0
            accum_valid = 0
            accum_un_correct = 0
            accum_un_valid = 0
            accum_probs.zero_()
            accum_grad_norm = 0.0
            accum_num_losses = 0
            accum_audio_seconds = 0.0
            log_start_time = time.perf_counter()

        # Every rank must agree to stop before any rank stops calling
        # collective ops (DDP's backward-time gradient all-reduce), or the
        # surviving ranks hang forever waiting on rank 0.
        if world_size > 1:
            dist.broadcast(stop_signal, src=0)
        if stop_signal.item() > 0:
            break

        # ── Checkpointing ──
        if is_main and global_step % cfg.save_every_updates == 0:
            ckpt_dir = output_dir / f"checkpoint-{global_step}"
            save_checkpoint(
                raw_model,
                feature_extractor,
                optimizer,
                global_step,
                ckpt_dir,
                **({"language_stats": tracker.state_dict()} if homogeneous else {}),
            )
            print(f"  Saved checkpoint: {ckpt_dir}")

            prune_checkpoints(output_dir, cfg.milestone_checkpoints, cfg.keep_last_n_checkpoints)

    # ── Final save ──
    if is_main:
        raw_model.save_pretrained(output_dir)
        feature_extractor.save_pretrained(output_dir)

        # Final metrics
        final_metrics = {
            "final_step": global_step,
            # the last logged value: max_updates is usually a multiple of eval_every_updates,
            # so the accumulators are always freshly reset by the time training ends
            "final_loss": round(last_logged_loss, 4) if last_logged_loss is not None else None,
            "completed": global_step >= cfg.max_updates,
        }
        if homogeneous:
            final_metrics.update(tracker.summary())
        metrics_path = reports_dir / "pretrain_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(final_metrics, f, indent=2)

        finish_training_run(
            mlflow_logger,
            config_path,
            completed=final_metrics["completed"],
            artifacts={
                "params.yaml": reports_dir / CONFIG_FILE,
                "pretrain_curves.csv": curves_path,
                "pretrain_metrics.json": metrics_path,
                "pretrain_language_curves.csv": lang_curves_path,
                "kmeans_stats.json": params.kmeans_stats_path,
            },
        )

        print(f"\nPre-training complete. {global_step} updates.")
        print(f"Model saved to {output_dir}")

    if world_size > 1:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume-from",
        metavar="CKPT_DIR",
        default=None,
        help="resume from this checkpoint directory (e.g. models/.../checkpoint-9000)",
    )
    resume.add_argument(
        "--no-resume",
        action="store_true",
        help="ignore checkpoints in pretrain.output_dir and start from the base model "
        "(by default the newest complete checkpoint there is resumed automatically)",
    )
    args = parser.parse_args()

    raw, params = load_params(args.config, variants_arg(args.variant), args.tag)
    if int(os.environ.get("RANK", "0")) == 0:
        write_run_config(params, raw)
    train(
        params,
        config_path=args.config,
        resume_from=args.resume_from,
        auto_resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
