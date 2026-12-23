"""Continued pre-training of the wav2vec 2.0 models (XLS-R 300M, wav2vec2 Large) on Sinhala/Tamil.

One trainer for both. `params.model_key` (set in each params file) picks the report
run's name and folders (pipeline.common.naming); the base checkpoint comes from
pretrain.base_model.
XLS-R continues the multilingual checkpoint and wav2vec2 Large the monolingual (English)
one, so the two runs are a fair mono-vs-multilingual base comparison.

Adapted from HuggingFace's run_wav2vec2_pretraining_no_trainer.py.
Key changes from the HF example:
  - Loads from Lhotse Shar tarballs (not HF datasets)
  - Uses raw DDP + torch.amp (not HF Accelerator)
  - Tri-stage LR schedule (warmup / hold / exponential decay)
  - MLflow logging to DagsHub
  - Codebook collapse detection
  - Asserts quantizer weights are present in checkpoint
  - Reads all config from the params file (--config) via Pydantic schema

Mask generation and negative sampling reuse transformers' own
`_compute_mask_indices` / `_sample_negative_indices` (the same helpers the HF
reference script's DataCollator uses) rather than a hand-rolled version:
`Wav2Vec2ForPreTraining.forward()` returns `loss=None` unless
`sampled_negative_indices` is supplied (see its forward() docstring --
"Required input for pre-training"), so negative sampling isn't optional.

PE-CoPT (pretrain.pecopt.method gc_lora, configs/variants/gclora.yaml, or residual_adapter,
configs/variants/adapter.yaml): GC-LoRA branches on every attention output projection, or a
bottleneck adapter after every layer, train and nothing else (see setup_training_method);
checkpoints hold the base weights plus the adapter file and pecopt.json.

Resuming: checkpoints (model + optimizer + step) are written every
pretrain.save_every_updates. Relaunching the SAME command after a crash resumes
automatically from the newest complete checkpoint in pretrain.output_dir; pass
--resume-from CKPT_DIR to pick a specific one, or --no-resume to start over.

Usage:
  # Single node
  torchrun --nproc_per_node=1 -m pipeline.training.contrastive --config params-xlsr.yaml

  # Two nodes
  torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \
           --rdzv_backend=c10d --rdzv_endpoint=10.0.0.1:29500 \
           -m pipeline.training.contrastive --config params-xlsr.yaml
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

# Must be set before torch initialises CUDA. Batches vary in shape every step, and
# with the default allocator the cache fragments and keeps growing (measured: 46GB
# live -> 75GB+ reserved within ~20 micro-batches). On GB10's unified memory that
# growth eats system RAM until the host locks up. Expandable segments hold it flat.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import (
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForPreTraining,
)
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    _compute_mask_indices,
    _sample_negative_indices,
)

from pipeline.common.callbacks import CodebookCollapseDetector
from pipeline.common.checkpoints import (
    find_resume,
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
from pipeline.pecopt import adapter_health, apply_pecopt, is_adapter_key, method_module
from pipeline.pecopt.gc_lora import find_encoder
from pipeline.training.language_batching import (
    LanguageBatchSource,
    LanguageSchedule,
    LanguageTracker,
    assert_ranks_agree,
    language_curves_header,
    log_languages,
)
from pipeline.training.masked_prediction import pe_layers_header, pe_layers_row
from pipeline.training.regularization import check_loaded, regularization

# ─── Tri-stage LR schedule ──────────────────────────────────────────────
#
# Phase 1: linear warmup from 0 → peak_lr         (0 → warmup_updates)
# Phase 2: hold at peak_lr                        (warmup_updates → hold_end)
# Phase 3: exponential decay from peak_lr → 0     (hold_end → max_updates)
#
# hold_end = warmup_updates + hold_ratio * (max_updates - warmup_updates)
#
# This is the schedule fairseq uses for wav2vec2 pre-training, not a cosine.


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


# ─── Mask generation + negative sampling ────────────────────────────────
#
# Reuses transformers' own `_compute_mask_indices` / `_sample_negative_indices`
# (numpy-based) exactly as HuggingFace's DataCollatorForWav2Vec2Pretraining
# does. Both are computed against the *feature-extractor output* length (the
# transformer's input length after the CNN downsamples), using the reduced
# attention mask so padded frames are never masked/sampled.


def compute_mask_and_negatives(
    model,
    input_values: torch.Tensor,
    attention_mask: torch.Tensor,
    mask_prob: float,
    mask_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (mask_time_indices, sampled_negative_indices, sub_attention_mask),
    all as torch tensors on `device`."""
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
    sampled_negative_indices = _sample_negative_indices(
        features_shape,
        model.config.num_negatives,
        mask_time_indices=mask_time_indices,
    )

    mask_time_indices = torch.tensor(mask_time_indices, dtype=torch.long, device=device)
    sampled_negative_indices = torch.tensor(
        sampled_negative_indices, dtype=torch.long, device=device
    )
    return mask_time_indices, sampled_negative_indices, sub_attention_mask


# ─── Gumbel temperature ────────────────────────────────────────────────


def get_gumbel_temperature(
    step: int,
    max_temp: float,
    min_temp: float,
    decay: float,
) -> float:
    """Exponential decay of Gumbel softmax temperature.

    For continued pre-training from a checkpoint with a trained codebook,
    start at a LOWER max_temp (1.0 vs 2.0) because the codebook is already
    meaningful — high temperature would noise out the existing structure.
    """
    return max(min_temp, max_temp * (decay**step))


# ─── Gradient rescaling by mask count ───────────────────────────────────
#
# Wav2Vec2ForPreTraining's contrastive_loss (reduction="sum") and
# diversity_loss (scaled by mask_time_indices.sum()) are UNNORMALIZED sums
# over masked positions -- dividing only by grad_accum_steps would let
# gradient magnitude swing with batch size / mask density between steps.
# (This is about the GRADIENT. What gets logged is normalised per masked
# frame at the accumulation site, so the curves stay comparable.)
# The training loop therefore sums the gradients of every micro-batch of an
# update and rescales them ONCE by 1/(masked positions in the whole update), like
# fairseq. (The HF example rescales after every backward(), which is only correct
# without gradient accumulation: with accumulation it shrinks the gradients already
# accumulated, so only the last micro-batch would count.) Under DDP, gradients are
# already averaged across ranks by DDP's backward-time all-reduce, so the
# multiplier is world_size/total_num_losses.


def skips_layers(model) -> bool:
    """True if LayerDrop can skip transformer layers. A skipped layer's parameters get no
    gradient that step, which DDP only tolerates with find_unused_parameters=True (without it
    the next step fails with "Expected to have finished reduction in the prior iteration").
    Left off when LayerDrop is 0, since the unused-parameter search costs an extra graph walk."""
    return model.config.layerdrop > 0


def multiply_grads(params, c):
    """Multiplies grads by a constant *c*."""
    for p in params:
        if p.grad is not None:
            if torch.is_tensor(c):
                c = c.to(p.grad.device)
            p.grad.data.mul_(c)


# ─── PE-CoPT ────────────────────────────────────────────────────────────
#
# A PE-CoPT run (pretrain.pecopt.method != full_copt) trains its adapters and nothing else,
# as the adaptation stage of DRAFT (Fan & Alwan, Interspeech 2022, arXiv 2206.07931) does:
# the encoder, the quantizer, project_q and project_hid all stay the base model's. So the
# contrastive targets (the frozen quantizer on the frozen CNN's features; a stem LoRA would
# move those features) are fixed, and only the adapters can lower the loss, through the
# encoder's output. The masked-prediction trainer has to train a new head instead, as
# WavLM's k-means targets come without one.
#
# The Gumbel temperature does not change such a run: a hard Gumbel-softmax sample is
# argmax(logits + noise) whatever the temperature, which only scales the straight-through
# gradient into the quantizer and the CNN, both frozen. (With a stem LoRA it reaches the
# stem through the CNN's features.)


def setup_training_method(model, cfg, resume_dir: Path | None = None) -> int:
    """The CNN switch, then the PE-CoPT method. Returns the number of layers PE-CoPT
    injected into (0 for full CoPT, which changes nothing here).

    The CNN is frozen before anything is injected, so freezing it cannot freeze a stem
    adapter inside it. PE-CoPT then freezes every parameter but the adapters, and a resumed
    run gets its trained adapters back from resume_dir (the rest of the model was loaded
    from it by from_pretrained)."""
    # Full CoPT trains the CNN feature encoder too; pretrain.freeze_feature_encoder: true
    # freezes it (transformer-only). Same switch for every model.
    if cfg.freeze_feature_encoder:
        model.freeze_feature_encoder()
    injected = apply_pecopt(model, cfg.pecopt)
    if not cfg.pecopt.is_parameter_efficient:
        return injected
    if injected != model.config.num_hidden_layers:
        raise RuntimeError(
            f"{cfg.pecopt.method} was injected into {injected} layers, but the encoder has "
            f"{model.config.num_hidden_layers}"
        )
    for name, p in model.named_parameters():
        if not is_adapter_key(cfg.pecopt, name):
            p.requires_grad_(False)
    frozen = [
        n
        for n, p in model.named_parameters()
        if is_adapter_key(cfg.pecopt, n) and not p.requires_grad
    ]
    if frozen:
        raise RuntimeError(f"PE-CoPT adapters are frozen and would never train: {frozen[:3]}")
    encoder = find_encoder(model)
    encoder.pecopt_base_model = cfg.base_model  # pecopt.json's base_model, also after a resume
    if resume_dir is not None:
        method_module(cfg.pecopt.method, encoder).load_adapters(encoder, resume_dir)
    return injected


class PECoPTCheckpoint:
    """What save_checkpoint saves for a PE-CoPT run: the whole Wav2Vec2ForPreTraining
    without its adapters (the base model's weights), plus the adapters and pecopt.json
    (the method's save_pretrained)."""

    def __init__(self, model):
        self.model = model

    def save_pretrained(self, save_dir) -> dict:
        encoder = find_encoder(self.model)
        module = method_module(encoder.pecopt_config.method, encoder)
        return module.save_pretrained(self.model, save_dir)


def pe_size_params(raw_model, injected: int) -> dict:
    """MLflow params of a PE-CoPT run: where it injected and how much it trains."""
    import transformers

    total = sum(p.numel() for p in raw_model.parameters())
    trainable = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    return {
        "pecopt_injected_layers": injected,
        "pecopt_adapter_params": trainable,  # only the adapters train
        "trainable_params": trainable,
        "total_params": total,
        "trainable_fraction": round(trainable / total, 6),
        "transformers_version": transformers.__version__,
    }


def pe_health_metrics(raw_model, input_values, attention_mask, amp_dtype, use_amp) -> dict:
    """Adapter health at a log step, as the masked-prediction trainer logs it: the
    branch/W_o output ratio and conv spread of the latest (masked) training forward, then
    from the same micro-batch without SSL masking (eval mode: every layer runs) the conv
    spread the adapters see downstream and each layer's delta ratio. The unmasked forward
    must run every layer's adapter once (a tripwire for GC-LoRA's out_proj hook or the
    residual adapter's forward override not being called)."""
    encoder = raw_model.wav2vec2
    hook_calls = method_module(encoder.pecopt_config.method, encoder).hook_calls
    metrics = {f"train/{k}": round(v, 6) for k, v in adapter_health(encoder).items()}
    before = hook_calls(encoder)
    was_training = raw_model.training
    raw_model.eval()  # no dropout or LayerDrop, so every layer reports
    with (
        torch.no_grad(),
        torch.autocast(device_type=input_values.device.type, dtype=amp_dtype, enabled=use_amp),
    ):
        encoder(input_values, attention_mask=attention_mask)
    raw_model.train(was_training)
    missed = [i for i, (a, b) in enumerate(zip(hook_calls(encoder), before)) if a != b + 1]
    if missed:
        raise RuntimeError(f"the PE-CoPT adapters did not run once in layers {missed}")
    unmasked = adapter_health(encoder, per_layer=True)
    if "gc_lora_conv_std" in unmasked:  # not in the LoRA-Output control
        metrics["train/gc_lora_conv_std_unmasked"] = round(unmasked["gc_lora_conv_std"], 6)
    for key, value in unmasked.items():
        if key.startswith("adapter_delta_ratio/layer_"):
            metrics[f"train/{key.replace('adapter_delta_ratio', 'delta_ratio_unmasked')}"] = round(
                value, 6
            )
    return metrics


# ─── Checkpointing and resume ──────────────────────────────────────────
#
# A checkpoint is a directory checkpoint-<step>/ holding the model
# (save_pretrained), the feature extractor, and training_state.pt (optimizer
# state, global_step, Gumbel temperature). Everything else the loop needs -- the
# LR, the Gumbel temperature, the data-loader seed -- is a pure function of
# global_step, so restoring the optimizer and the step is all a resume takes.

CURVES_HEADER = (
    "step,loss,contrastive_loss,diversity_loss,codebook_perplexity,"
    "grad_norm,lr,gumbel_temp,audio_sec_per_wall_sec"
)


def _assert_ranks_agree_on_resume(local_step: int, device) -> None:
    """A checkpoint only exists on the node that saved it. If ranks resumed from
    different steps their optimizer states would silently diverge, so fail every
    rank together (a one-sided error would leave the others hanging)."""
    reference = torch.tensor([local_step], device=device)
    dist.broadcast(reference, src=0)
    disagree = torch.tensor([int(local_step != int(reference.item()))], device=device)
    dist.all_reduce(disagree, op=dist.ReduceOp.MAX)
    if disagree.item():
        raise RuntimeError(
            f"ranks disagree on the resume checkpoint (this rank: step {local_step}, rank 0: "
            f"step {int(reference.item())}). Copy the checkpoint directory to every node, or "
            f"pass --no-resume to start fresh."
        )


# ─── Training ──────────────────────────────────────────────────────────


def train(
    params: Params,
    *,
    config_path: str = "params-xlsr.yaml",  # only read back for the MLflow section
    resume_from: str | Path | None = None,
    auto_resume: bool = True,
    dataloader=None,
    reports_dir: str | Path | None = None,
    use_mlflow: bool = True,
    device: str | None = None,
) -> int:
    """Run (or resume) pre-training. Returns the global step reached.

    resume_from: restart from this checkpoint directory.
    auto_resume: with no resume_from, restart from the newest complete
        checkpoint in pretrain.output_dir if there is one (so a crash followed by
        the same launch command just continues).
    dataloader / device / reports_dir / use_mlflow: seams for tests; in a real run
        they default to the shard loader (one per language for a homogeneous run, which a
        test passes as {language: loader}), CUDA, reports/<run name>/, and MLflow.
    """
    spec = get_model_spec(params.model_key)
    if spec.family != "contrastive":
        raise ValueError(f"{spec.key} is a {spec.family} model; use the masked-prediction trainer")
    cfg = params.pretrain
    reports_dir = Path(reports_dir) if reports_dir is not None else params.reports_dir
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

    device = get_device(local_rank, device)
    torch.cuda.set_per_process_memory_fraction(cfg.max_gpu_memory_fraction, device)

    # Checked before the run folder is claimed, so a refused start leaves nothing behind.
    # The shards must be the data the config names: checked on every rank, since each node
    # reads its own copy. (A test that injects a dataloader reads nothing from disk.)
    data_tags = check_training_data(params) if dataloader is None else {}
    require_committed_code()  # no run on code no commit could reproduce (ALLOW_DIRTY=1)
    # models/<run>/run.json: this folder is this config's, or the run stops here.
    claim_run_folder(params, write=local_rank == 0)

    # ── Output dir + resume ──
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if is_main:
        for stale in output_dir.glob("checkpoint-*.tmp"):  # a save that never finished
            shutil.rmtree(stale, ignore_errors=True)

    pe = cfg.pecopt
    resume = find_resume(
        resume_from,
        output_dir,
        device,
        auto_resume,
        with_head=False,
        parameter_efficient=pe.is_parameter_efficient,
    )
    resume_step = int(resume[1]["global_step"]) if resume else 0
    if world_size > 1:
        _assert_ranks_agree_on_resume(resume_step if resume else -1, device)

    if resume and resume_step >= cfg.max_updates:
        if is_main:
            print(
                f"{resume[0].name} is at step {resume_step}, which already reaches "
                f"max_updates ({cfg.max_updates}): nothing to train. "
                f"(Pass --no-resume to start over.)"
            )
        if world_size > 1:
            dist.destroy_process_group()
        return resume_step

    model_source = str(resume[0]) if resume else cfg.base_model

    if is_main:
        print(f"Run: {params.run} (data {params.data_id})")
        print(f"World size: {world_size}, device: {device}")
        print(f"Base model: {cfg.base_model}")
        if resume:
            how = "explicitly" if resume_from is not None else "automatically"
            print(f"Resuming {how} from {resume[0]} at step {resume_step}")
        else:
            print("Starting from the base model (no checkpoint resumed)")
        print(f"Precision: {cfg.precision}")
        print(f"Max updates: {cfg.max_updates}")
        print(f"Peak LR: {cfg.peak_lr}")
        print(f"Target batch seconds: {cfg.target_batch_seconds}")
        if homogeneous:
            print(
                f"Language-homogeneous updates: {lb.mode}, languages={lb.languages}, "
                f"p={lb.probabilities}, window={lb.window}, seed={lb.seed}"
            )

    # ── Load model ──
    # LayerDrop and dropouts come from the params file, not the checkpoint's config.json
    # (pipeline.training.regularization), and are checked on the loaded model.
    model = Wav2Vec2ForPreTraining.from_pretrained(
        model_source, **regularization(cfg, "contrastive")
    )
    loaded_regularization = check_loaded(model.config, regularization(cfg, "contrastive"))
    # The model computes its own loss from config.diversity_loss_weight, and negatives are
    # sampled with config.num_negatives, so the params file only counts if it is applied here.
    model.config.diversity_loss_weight = cfg.diversity_loss_weight
    if cfg.num_negatives is not None:
        model.config.num_negatives = cfg.num_negatives
    if is_main:
        print(
            f"Diversity loss weight: {model.config.diversity_loss_weight}, "
            f"negatives per position: {model.config.num_negatives}"
        )
        print(f"Regularisation: {loaded_regularization}")

    # CRITICAL: verify quantizer weights are present
    state_keys = set(model.state_dict().keys())
    quantizer_keys = [k for k in state_keys if "quantizer" in k]
    project_q_keys = [k for k in state_keys if "project_q" in k]
    project_hid_keys = [k for k in state_keys if "project_hid" in k]

    if is_main:
        print(f"Quantizer keys: {len(quantizer_keys)}")
        print(f"project_q keys: {len(project_q_keys)}")
        print(f"project_hid keys: {len(project_hid_keys)}")

    if not quantizer_keys:
        raise RuntimeError(
            "FATAL: No quantizer weights found in checkpoint. "
            "This checkpoint cannot be used for continued pre-training. "
            "Make sure you are loading Wav2Vec2ForPreTraining, not Wav2Vec2Model. "
            f"Loaded from: {model_source}"
        )

    # The CNN switch, then the training method: full_copt (the default) changes nothing;
    # PE-CoPT injects its adapters and trains only them (setup_training_method).
    injected = setup_training_method(model, cfg, resume[0] if resume else None)
    if is_main:
        if pe.is_parameter_efficient:
            print(
                f"PE-CoPT: {pe.method} injected into {injected} layers; only the adapters "
                f"train (encoder, quantizer, project_q, project_hid frozen)"
            )
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {total / 1e6:.1f}M total, {trainable / 1e6:.1f}M trainable")
        print(describe_feature_encoder(model, spec))

    model.to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=skips_layers(model))

    # Unwrap for accessing config/methods not proxied by DDP (mask/negative
    # sampling helpers, save_pretrained, set_gumbel_temperature)
    raw_model = model.module if hasattr(model, "module") else model
    # what checkpoints save: a PE-CoPT run's adapters go to their own file, with pecopt.json
    to_save = PECoPTCheckpoint(raw_model) if pe.is_parameter_efficient else raw_model

    # ── Feature extractor (saved with checkpoints; its do_normalize flag decides
    #    whether utterances are normalised, exactly as the base model expects) ──
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(cfg.base_model)
    normalize = bool(feature_extractor.do_normalize)
    if is_main:
        print(f"Waveform normalisation (do_normalize): {normalize}")

    # ── Optimizer ──
    # PE-CoPT: the adapters' own peak LR and weight decay (pecopt.adapter_lr /
    # adapter_weight_decay) on the same tri-stage schedule. Nothing else trains, so there is
    # no head group and no head warm-up (the schema refuses pecopt.head_warmup_updates > 0).
    peak_lr = pe.adapter_lr if pe.is_parameter_efficient else cfg.peak_lr
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=peak_lr,
        betas=tuple(cfg.adam_betas),
        eps=cfg.adam_eps,
        weight_decay=pe.adapter_weight_decay if pe.is_parameter_efficient else cfg.weight_decay,
    )
    if resume:
        try:
            optimizer.load_state_dict(resume[1]["optimizer"])
        except ValueError as e:
            raise RuntimeError(
                f"cannot restore the optimizer from {resume[0]}: {e} -- do "
                f"freeze_feature_encoder, pecopt or the model differ from when it was saved?"
            ) from e
        if is_main:
            saved_temp = resume[1].get("gumbel_temperature")
            print(f"Restored optimizer state (saved Gumbel temperature: {saved_temp})")

    # ── Data ──
    # Seeded with the resume step, so a resumed run doesn't replay the exact
    # shard order of the first epoch (a fresh run has step 0, i.e. seed 0 as before).
    loader_args = {
        "shar_dir": params.shard.output_dir,
        "per_device_max_seconds": cfg.per_device_max_seconds,
        "num_workers": cfg.num_workers,
        "seed": resume_step,
        "normalize": normalize,
    }
    schedule = tracker = batch_source = data_iter = None
    if homogeneous:
        # One stream per language; each update draws all its micro-batches from the language
        # the schedule (a pure function of seed and step) gives it.
        schedule = LanguageSchedule(lb)
        tracker = LanguageTracker(lb.languages)
        if dataloader is None:
            dataloader = create_language_dataloaders(languages=lb.languages, **loader_args)
        batch_source = LanguageBatchSource(dataloader)
        tracker.load_state(
            (resume[1] if resume else {}).get("language_stats"),
            schedule.counts_before(resume_step),
        )
    else:
        if dataloader is None:
            dataloader = create_dataloader(**loader_args)
        data_iter = iter(dataloader)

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
    collapse_detector = None
    if is_main:
        if use_mlflow:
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
                    "diversity_loss_weight": cfg.diversity_loss_weight,
                    "max_gumbel_temperature": cfg.max_gumbel_temperature,
                    "min_gumbel_temperature": cfg.min_gumbel_temperature,
                    "gumbel_temperature_decay": cfg.gumbel_temperature_decay,
                    "freeze_feature_encoder": cfg.freeze_feature_encoder,
                    "cnn_params_trainable": feature_encoder_status(raw_model, spec)[1],
                    **loaded_regularization,
                    "normalize": normalize,
                    **nondefault_method_params(cfg),
                    **language_batching_params(lb),
                    **(pe_size_params(raw_model, injected) if pe.is_parameter_efficient else {}),
                }
                mlflow_logger = start_training_run(params, config_path, resume_step, run_params)
                if mlflow_logger is not None:
                    mlflow_logger.set_tags(data_tags)
            except Exception as e:  # noqa: BLE001 -- experiment tracking must never kill a training run
                print(f"WARNING: MLflow setup failed: {e}")
                mlflow_logger = None

        collapse_detector = CodebookCollapseDetector(
            num_codebooks=raw_model.config.num_codevector_groups,
            alert_threshold=params.monitoring.perplexity_floor,
            consecutive_alerts=params.monitoring.consecutive_alerts,
        )

    # ── Precision ──
    use_amp = cfg.precision in ("bf16", "fp16")
    amp_dtype = torch.bfloat16 if cfg.precision == "bf16" else torch.float16

    # ── Training loop ──
    model.train()
    global_step = resume_step
    accum_loss = 0.0
    accum_contrastive_loss = 0.0
    accum_diversity_loss = 0.0
    accum_perplexity = 0.0
    accum_grad_norm = 0.0
    accum_num_losses = 0
    accum_audio_seconds = 0.0
    last_logged_loss = None  # the accumulators reset at every log step, so keep the last value
    log_start_time = time.perf_counter()

    # CSV for loss curves (kept across a resume, see prepare_curves)
    curves_path = reports_dir / "pretrain_curves.csv"
    lang_curves_path = reports_dir / "pretrain_language_curves.csv"
    # PE-CoPT: each layer's adapter delta ratio, for plots without DagsHub
    pe_layers_path = reports_dir / "pretrain_pe_layers.csv"
    if is_main:
        prepare_curves(curves_path, resume_step, CURVES_HEADER)
        if pe.is_parameter_efficient:
            prepare_curves(pe_layers_path, resume_step, pe_layers_header(injected))
        if homogeneous:
            prepare_curves(lang_curves_path, resume_step, language_curves_header(lb.languages))

    if is_main:
        print(f"\n{'=' * 60}")
        print(
            "Starting continued pre-training" if not resume else f"Resuming at step {resume_step}"
        )
        print(f"{'=' * 60}\n")

    # Rank-0-only decision (codebook collapse) that every rank must agree to
    # act on before the next collective op (DDP's backward all-reduce) --
    # otherwise a `break` gated by `if is_main:` alone would leave non-main
    # ranks waiting forever on a gradient sync that rank 0 never issues again.
    stop_signal = torch.zeros(1, device=device)

    while global_step < cfg.max_updates:
        optimizer.zero_grad()
        update_num_losses = torch.zeros((), device=device)  # masked positions in this update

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

            # Compute Gumbel temperature for this step
            gumbel_temp = get_gumbel_temperature(
                global_step,
                cfg.max_gumbel_temperature,
                cfg.min_gumbel_temperature,
                cfg.gumbel_temperature_decay,
            )
            raw_model.set_gumbel_temperature(gumbel_temp)

            # Mask + negatives (required -- forward() returns loss=None without them)
            mask_time_indices, sampled_negative_indices, _sub_attention_mask = (
                compute_mask_and_negatives(
                    raw_model,
                    input_values,
                    attention_mask,
                    cfg.mask_time_prob,
                    cfg.mask_time_length,
                    device,
                )
            )

            # Forward pass
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(
                    input_values,
                    attention_mask=attention_mask,
                    mask_time_indices=mask_time_indices,
                    sampled_negative_indices=sampled_negative_indices,
                )

            # Loss = contrastive + diversity_weight * diversity (computed internally
            # by Wav2Vec2ForPreTraining -- do not add diversity loss a second time).
            # Both components use reduction="sum" over masked positions, so the raw
            # loss/gradient scales with mask count. Backward the UNNORMALISED sum: the
            # gradients of all micro-batches add up in .grad and are divided once,
            # after this loop, by the masked-position count of the whole update.
            loss = outputs.loss
            num_losses = mask_time_indices.sum().float()

            loss.backward()
            update_num_losses += num_losses.detach().to(device)

            # Track losses for logging. Everything logged is PER MASKED FRAME, including the
            # total: the backward above uses the unnormalised sum (that is what the gradient
            # normalisation below expects), but a logged sum would scale with each micro-batch's
            # mask count instead of only with training progress, and would not be comparable
            # with contrastive_loss / diversity_loss beside it, nor with the masked-prediction
            # trainer's per-frame loss. loss ~= contrastive_loss + diversity_loss_weight * diversity_loss.
            with torch.no_grad():
                num_losses_safe = num_losses.clamp(min=1)
                accum_loss += (loss / num_losses_safe).item()
                accum_contrastive_loss += (
                    (outputs.contrastive_loss / num_losses_safe).item()
                    if outputs.contrastive_loss is not None
                    else 0.0
                )
                accum_diversity_loss += (
                    (outputs.diversity_loss / num_losses_safe).item()
                    if outputs.diversity_loss is not None
                    else 0.0
                )
                if getattr(outputs, "codevector_perplexity", None) is not None:
                    accum_perplexity += outputs.codevector_perplexity.item()
                accum_num_losses += 1
                accum_audio_seconds += attention_mask.sum().item() / 16000.0  # 16kHz
                if homogeneous:
                    tracker.add_microbatch(
                        update_language,
                        attention_mask.sum().item() / 16000.0,
                        (loss / num_losses_safe).item(),
                    )

        if homogeneous:
            tracker.end_update(update_language)

        # Normalise the accumulated gradient ONCE per update by the masked-position count
        # of the whole update (all micro-batches, all ranks). Rescaling after every
        # micro-batch instead shrinks the gradients already accumulated, so only the
        # last micro-batch would count. DDP averages each backward across ranks, hence
        # world_size / total_num_losses.
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        if world_size > 1:
            dist.all_reduce(update_num_losses, op=dist.ReduceOp.SUM)
        multiply_grads(trainable_params, world_size / update_num_losses.clamp(min=1))

        # Gradient clipping (grads are already rescaled by mask count above, so
        # this clips the properly-normalised gradient)
        if cfg.max_grad_norm > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg.max_grad_norm,
            )
            accum_grad_norm += grad_norm.item()
        else:
            accum_grad_norm += 0.0

        # LR schedule
        lr = get_tri_stage_lr(
            global_step,
            peak_lr,
            cfg.warmup_updates,
            cfg.hold_ratio,
            cfg.max_updates,
        )
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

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
            avg_contrastive = accum_contrastive_loss / max(accum_num_losses, 1)
            last_logged_loss = avg_contrastive
            avg_diversity = accum_diversity_loss / max(accum_num_losses, 1)
            avg_grad_norm = accum_grad_norm / (cfg.eval_every_updates)
            audio_throughput = accum_audio_seconds / elapsed if elapsed > 0 else 0

            # Codebook perplexity (exp of the entropy of codebook usage), averaged over every
            # micro-batch since the last log -- one micro-batch is a noisy reading, and the
            # collapse detector acts on this value.
            codebook_perplexity = accum_perplexity / max(accum_num_losses, 1)

            metrics = {
                "train/loss": round(avg_loss, 4),
                "train/contrastive_loss": round(avg_contrastive, 4),
                "train/diversity_loss": round(avg_diversity, 4),
                "train/codebook_perplexity": round(codebook_perplexity, 2),
                "train/grad_norm": round(avg_grad_norm, 4),
                "train/lr": lr,
                "train/gumbel_temp": round(gumbel_temp, 6),
                "train/audio_sec_per_wall_sec": round(audio_throughput, 1),
            }

            print(
                f"Step {global_step}/{cfg.max_updates} | "
                f"loss={avg_loss:.4f} (contr={avg_contrastive:.4f} div={avg_diversity:.4f}) | "
                f"ppl={codebook_perplexity:.1f} | "
                f"gnorm={avg_grad_norm:.3f} | "
                f"lr={lr:.2e} | "
                f"temp={gumbel_temp:.4f} | "
                f"{audio_throughput:.0f} aud-s/wall-s"
            )

            if homogeneous:
                metrics.update(
                    log_languages(tracker, update_language, global_step, lang_curves_path)
                )

            if pe.is_parameter_efficient:
                metrics.update(
                    pe_health_metrics(raw_model, input_values, attention_mask, amp_dtype, use_amp)
                )
                with open(pe_layers_path, "a") as f:
                    f.write(pe_layers_row(global_step, metrics, injected) + "\n")

            if mlflow_logger:
                mlflow_logger.log_metrics(metrics, step=global_step)

            # Write to CSV
            with open(curves_path, "a") as f:
                f.write(
                    f"{global_step},{avg_loss:.6f},{avg_contrastive:.6f},"
                    f"{avg_diversity:.6f},{codebook_perplexity:.2f},"
                    f"{avg_grad_norm:.4f},{lr:.8f},{gumbel_temp:.6f},"
                    f"{audio_throughput:.1f}\n"
                )

            # Codebook collapse check
            if collapse_detector:
                should_continue = collapse_detector.check(codebook_perplexity, global_step)
                if not should_continue:
                    print("KILLING TRAINING DUE TO CODEBOOK COLLAPSE")
                    stop_signal[0] = 1.0

            # Reset accumulators
            accum_loss = 0.0
            accum_contrastive_loss = 0.0
            accum_diversity_loss = 0.0
            accum_perplexity = 0.0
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
            ckpt_dir = save_checkpoint(
                to_save,
                feature_extractor,
                optimizer,
                global_step,
                output_dir / f"checkpoint-{global_step}",
                gumbel_temperature=gumbel_temp,
                **({"language_stats": tracker.state_dict()} if homogeneous else {}),
            )
            print(f"  Saved checkpoint: {ckpt_dir}")
            prune_checkpoints(output_dir, cfg.milestone_checkpoints, cfg.keep_last_n_checkpoints)

    # ── Final save ──
    if is_main:
        to_save.save_pretrained(output_dir)
        feature_extractor.save_pretrained(output_dir)

        # Final metrics
        final_metrics = {
            "final_step": global_step,
            # the last logged contrastive loss per masked frame (the CSV's contrastive_loss
            # column). The accumulators are freshly reset when training ends, since
            # max_updates is usually a multiple of eval_every_updates.
            "final_loss": round(last_logged_loss, 4) if last_logged_loss is not None else None,
            "completed": global_step >= cfg.max_updates,
        }
        if homogeneous:
            final_metrics.update(tracker.summary())
        reports_dir.mkdir(parents=True, exist_ok=True)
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
            },
        )

        print(f"\nPre-training complete. {global_step} updates.")
        print(f"Model saved to {output_dir}")

    if world_size > 1:
        dist.destroy_process_group()
    return global_step


def main():
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume-from",
        metavar="CKPT_DIR",
        default=None,
        help="resume from this checkpoint directory (e.g. models/.../checkpoint-3000)",
    )
    resume.add_argument(
        "--no-resume",
        action="store_true",
        help="ignore checkpoints already in pretrain.output_dir and start from the base model "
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
