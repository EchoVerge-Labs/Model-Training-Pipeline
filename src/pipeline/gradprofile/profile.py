"""Layer-wise gradient sensitivity profiling of a pre-trained speech encoder (no training).

For every calibration batch of one language: seed, forward with the model's own SSL
objective, backward once, read the gradients of the chosen weight matrices of every encoder
layer (attention projections, optionally the FFN's two) (pipeline.gradprofile.scoring.collect), clear them. No optimizer exists, so
nothing is stepped, clipped or scheduled; the weights are hashed before and after and the
run fails if a single bit changed. Sinhala and Tamil are profiled separately, each from
language-homogeneous batches of the existing shard loader.

The model-specific part is the objective: wav2vec 2.0's contrastive loss for XLS-R 300M and
wav2vec2 Large (pipeline.gradprofile.contrastive), masked prediction of k-means ids for WavLM
Large (pipeline.gradprofile.masked_prediction, whose new head is fitted first -- the only
optimizer, and it never touches the encoder). See docs/gradient-layer-selection.md.

    python -m pipeline.gradprofile.profile --config configs/grad-profile/xlsr.yaml
    python -m pipeline.gradprofile.profile --config configs/grad-profile/wavlm.yaml
    python -m pipeline.gradprofile.profile --config configs/grad-profile/xlsr.yaml \\
        --language sinhala --num-batches 32 --targets q_proj,v_proj --device cuda
"""

import argparse
import contextlib
import csv
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # as the trainers

import numpy as np
import torch

from pipeline.common.provenance import code_version, read_provenance, sha256_file, utc_now
from pipeline.common.schema import load_params
from pipeline.gradprofile import analysis, scoring
from pipeline.gradprofile.config import (
    LANGUAGE_MODES,
    LANGUAGES,
    GradProfileConfig,
    derive_name,
    load_config,
)
from pipeline.gradprofile.seeding import batch_seed, seed_everything
from pipeline.gradprofile.targets import (
    attention_projection_targets,
    fingerprint,
    only_targets_require_grad,
)
from pipeline.models.registry import get_model_spec

PROFILE_FILE = "profile.json"
HEAD_WARMUP_FILE = "head_warmup.csv"
# batches.csv: these, then the objective's own stat_fields, then zero_grads.
BATCH_FIELDS = [
    "language",
    "batch",
    "seed",
    "used",
    "skip_reason",
    "utterances",
    "audio_seconds",
    "padded_seconds",
    "valid_frames",
    "masked_frames",
    "loss",
]


def batch_fields(objective) -> list[str]:
    return [*BATCH_FIELDS, *objective.stat_fields, "zero_grads"]


def resolve_device(name: str) -> torch.device:
    """auto = the GPU if there is one, else the CPU. Profiling is a few hundred
    forward/backward passes, so unlike training it may run (slowly) on the CPU."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cpu":
        return torch.device("cpu")
    from pipeline.common.device import get_device

    return get_device(device=name)


@contextlib.contextmanager
def deterministic_kernels(enabled: bool):
    """torch.use_deterministic_algorithms for the duration of one profile, restored after
    (it is process-wide). Strict, not warn_only: in warn-only mode the memory-efficient
    attention backward keeps its non-deterministic kernel. cuBLAS needs
    CUBLAS_WORKSPACE_CONFIG for deterministic matmuls; it is set unless already set."""
    if not enabled:
        yield
        return
    previous = torch.are_deterministic_algorithms_enabled()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)


def make_objective(spec, params, cfg: GradProfileConfig, checkpoint, device, precision):
    if spec.family == "contrastive":
        from pipeline.gradprofile.contrastive import ContrastiveObjective

        return ContrastiveObjective(
            params, checkpoint, device, precision, cfg.dropout, cfg.gumbel_temperature
        )
    if spec.family == "masked_prediction":
        from pipeline.gradprofile.masked_prediction import MaskedPredictionObjective

        return MaskedPredictionObjective(
            params, checkpoint, device, precision, cfg.dropout, cfg.head_warmup, cfg.seed
        )
    raise NotImplementedError(f"gradient profiling has no {spec.family} objective ({spec.key})")


def profile_language(objective, targets, batches, language, cfg, out: Path, log=print) -> dict:
    """Profile one language from the iterable `batches`; appends to batches.csv and
    batch_gradients.csv in `out` and returns the language's processing summary."""
    model, projections = objective.model, cfg.targets
    num_layers = len(objective.backbone.encoder.layers)
    summary = {"batches_requested": cfg.num_batches, "batches_processed": 0, "batches_used": 0}
    skipped, zero_grads = {}, 0
    totals = dict.fromkeys(("utterances", "audio_seconds", "masked_frames", "valid_frames"), 0)
    losses = []
    iterator = iter(batches)
    batches_csv = out / analysis.BATCHES
    for index in range(cfg.num_batches):
        try:
            batch = next(iterator)
        except StopIteration:
            log(f"WARNING: {language}: the data ran out after {index} of {cfg.num_batches} batches")
            break
        tagged = batch.get("languages")
        if tagged is not None and set(tagged) != {language}:
            raise RuntimeError(f"{language} batch {index} holds languages {sorted(set(tagged))}")

        seed = batch_seed(cfg.seed, language, index)
        seed_everything(seed)
        model.zero_grad(set_to_none=True)
        stale = [t.name for t in targets if t.param.grad is not None]
        if stale:  # cannot happen after zero_grad(set_to_none=True); guards a future change
            raise RuntimeError(f"gradients left over from an earlier batch: {stale[:4]}")

        loss, stats = objective.loss(batch)
        reason = None
        if not torch.isfinite(loss):
            reason = "nonfinite_loss"
            grads = None
        else:
            loss.backward()
            grads = scoring.collect(targets, num_layers, projections)
            missing = grads.status == scoring.MISSING
            if missing.any():
                raise RuntimeError(
                    f"{language} batch {index}: no gradient for "
                    f"{grads.problems(projections)[:6]} -- every layer must take part in the "
                    f"loss (LayerDrop is forced to 0 for this reason)"
                )
            if not grads.finite:
                reason = "nonfinite_grad"
                log(f"WARNING: {language} batch {index}: {grads.problems(projections)[:6]}")
            n_zero = int((grads.status == scoring.ZERO).sum())
            if n_zero:
                zero_grads += n_zero
                log(
                    f"WARNING: {language} batch {index}: zero gradient {grads.problems(projections)[:6]}"
                )
            analysis.write_batch_gradients(
                out / analysis.BATCH_GRADIENTS, language, index, grads, projections
            )
        model.zero_grad(set_to_none=True)

        summary["batches_processed"] += 1
        if reason:
            skipped[reason] = skipped.get(reason, 0) + 1
        else:
            summary["batches_used"] += 1
            losses.append(stats)
            for key in totals:
                totals[key] += stats[key]
        row = {
            "language": language,
            "batch": index,
            "seed": seed,
            "used": reason is None,
            "skip_reason": reason or "",
            "zero_grads": int((grads.status == scoring.ZERO).sum()) if grads is not None else "",
            **{k: stats[k] for k in batch_fields(objective) if k in stats},
        }
        new = not batches_csv.exists()
        with open(batches_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=batch_fields(objective))
            if new:
                w.writeheader()
            w.writerow(row)
        if (index + 1) % 8 == 0 or index + 1 == cfg.num_batches:
            log(
                f"  {language}: {index + 1}/{cfg.num_batches} batches, "
                f"loss/frame {stats['loss']:.3f}, {totals['audio_seconds'] / 3600:.2f} h used"
            )

    if summary["batches_processed"] == 0:
        raise RuntimeError(f"{language}: no calibration batch could be read")
    share = 1 - summary["batches_used"] / summary["batches_processed"]
    if share > cfg.max_skipped_fraction:
        raise RuntimeError(
            f"{language}: {share:.0%} of the batches had non-finite loss or gradients "
            f"({skipped}); above max_skipped_fraction {cfg.max_skipped_fraction} -- try "
            f"precision fp32"
        )

    def mean(key):
        values = [s[key] for s in losses if s.get(key) is not None]
        return float(np.mean(values)) if values else None

    summary.update(
        skipped=skipped,
        zero_gradients=zero_grads,
        utterances=totals["utterances"],
        audio_hours=round(totals["audio_seconds"] / 3600, 4),
        valid_frames=totals["valid_frames"],
        masked_frames=totals["masked_frames"],
        # losses are per masked frame; the other stats are per-batch means
        mean_loss=mean("loss"),
        **{f"mean_{key}": mean(key) for key in objective.stat_fields},
    )
    warning = objective.sanity_warning(summary)
    if warning:
        log(f"WARNING: {language}: {warning}")
    return summary


def dataset_record(shar_dir: str) -> dict:
    """What the calibration data is: its provenance (if the data stages wrote one), the
    sha256 of its cuts files, and its clips and hours by language."""
    import gzip

    shar = Path(shar_dir)
    cuts_files = sorted(shar.glob("cuts.*.jsonl.gz"))
    if not cuts_files:
        raise SystemExit(f"{shar_dir} holds no Lhotse Shar cuts.*.jsonl.gz files")
    digest = hashlib.sha256()
    clips, seconds = {}, {}
    for f in cuts_files:
        digest.update(sha256_file(f).encode())
        with gzip.open(f, "rt") as fh:
            for line in fh:
                cut = json.loads(line)
                lang = str((cut.get("custom") or {}).get("language")).lower()
                clips[lang] = clips.get(lang, 0) + 1
                seconds[lang] = seconds.get(lang, 0.0) + float(cut["duration"])
    prov = read_provenance(shar)
    return {
        "shar_dir": str(shar_dir),
        "shards": len(cuts_files),
        "cuts_sha256": digest.hexdigest(),
        "clips_by_language": clips,
        "hours_by_language": {k: round(v / 3600, 3) for k, v in seconds.items()},
        "provenance": (
            {"data_id": prov.get("data_id"), "manifest_sha256": prov["manifest"]["sha256"]}
            if prov
            else None
        ),
    }


def run(
    cfg: GradProfileConfig, loaders=None, force: bool = False, log=print, warmup_loaders=None
) -> Path:
    """Profile, write every output, return the output folder.

    loaders / warmup_loaders: {language: iterable of batches}, seams for tests; by default one
    language-homogeneous shard loader per language (pipeline.common.datamodule), the head
    warm-up's (masked-prediction models only) with its own seed.
    """
    with deterministic_kernels(cfg.deterministic):
        return _run(cfg, loaders, force, log, warmup_loaders)


def _loader(shar_dir, seconds, cfg, objective, language, seed):
    from pipeline.common.datamodule import create_dataloader

    return create_dataloader(
        shar_dir,
        seconds,
        cfg.num_workers,
        seed=seed,
        normalize=objective.normalize,
        language=language,
        **objective.loader_kwargs,
    )


# The head warm-up's data order is seeded apart from the calibration batches'.
WARMUP_SEED_OFFSET = 1_000_003


def _run(cfg: GradProfileConfig, loaders, force: bool, log, warmup_loaders) -> Path:
    started = time.perf_counter()
    raw_params, params = load_params(cfg.params, cfg.variants, cfg.tag)
    spec = get_model_spec(params.model_key)
    base_model = params.pretrain.base_model
    checkpoint = cfg.checkpoint or base_model
    if cfg.targets is None:
        cfg = cfg.model_copy(update={"targets": list(params.pretrain.pecopt.lora_target_modules)})
        cfg = GradProfileConfig(**cfg.model_dump())  # validate (and order) the inherited targets
    precision = cfg.precision or params.pretrain.precision
    shar_dir = cfg.shar_dir or params.shard.output_dir
    name = cfg.name or derive_name(cfg, spec.slsb_name, base_model, checkpoint)
    out = Path(cfg.output_dir or Path("reports/grad-profile") / name)

    if (out / PROFILE_FILE).exists() or (out / analysis.BATCH_GRADIENTS).exists():
        if not force:
            raise SystemExit(f"{out} already holds a profile; pass --force to replace it")
        for f in out.iterdir():  # the profile, and the re-selections made from it
            if f.is_file():
                f.unlink()
            elif f.is_dir() and f.name.startswith("select-"):
                shutil.rmtree(f)
    out.mkdir(parents=True, exist_ok=True)

    device = resolve_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(params.pretrain.max_gpu_memory_fraction, device)
    log(f"Profile: {name} -> {out}")
    log(f"Model: {spec.key} ({checkpoint}); device {device}, precision {precision}")
    log(f"Targets: {cfg.targets}; languages: {cfg.languages}; metrics: {cfg.metrics}")

    data = dataset_record(shar_dir) if loaders is None else {"shar_dir": None, "injected": True}
    seed_everything(cfg.seed)
    objective = make_objective(spec, params, cfg, checkpoint, device, precision)
    if loaders is None:  # injected batches (tests) carry their own labels
        data.update(objective.data_record())
    model = objective.model
    encoder_before = fingerprint(objective.backbone)  # as loaded from the checkpoint

    head_fit = None
    if objective.warmup_needed:
        hw = cfg.head_warmup
        log(
            f"Fitting the new prediction head on the frozen encoder ({hw.batches_per_language} "
            f"warm-up batches per language) ..."
        )
        if warmup_loaders is None:
            seconds = hw.batch_seconds or cfg.batch_seconds
            warmup_loaders = {
                lang: _loader(
                    shar_dir, seconds, cfg, objective, lang, cfg.seed + WARMUP_SEED_OFFSET
                )
                for lang in LANGUAGES
            }
        head_fit = objective.prepare(warmup_loaders, log)
        del warmup_loaders
        if fingerprint(objective.backbone) != encoder_before:
            raise RuntimeError("the encoder changed during the head warm-up")
        _write_curve(out / HEAD_WARMUP_FILE, head_fit["curve"])
    num_layers = len(objective.backbone.encoder.layers)
    if num_layers != model.config.num_hidden_layers:
        raise RuntimeError(
            f"{num_layers} encoder layers, config says {model.config.num_hidden_layers}"
        )
    targets = attention_projection_targets(model, objective.backbone, cfg.targets)
    only_targets_require_grad(model, targets)
    log(objective.describe_head())
    log(
        f"{num_layers} layers, {len(targets)} matrices, "
        f"{sum(t.param.numel() for t in targets) / 1e6:.1f}M weights analysed"
    )
    before = fingerprint(model)

    processed = {}
    for language in cfg.languages:
        log(f"Profiling {language} ...")
        if loaders is not None:
            batches = loaders[language]
        else:
            batches = _loader(shar_dir, cfg.batch_seconds, cfg, objective, language, cfg.seed)
        processed[language] = profile_language(objective, targets, batches, language, cfg, out, log)
        del batches

    after = fingerprint(model)
    if after != before or fingerprint(objective.backbone) != encoder_before:
        raise RuntimeError("the model's weights changed during profiling (fingerprints differ)")

    raw = analysis.load_raw(out)
    result = analysis.analyze(raw, cfg.metrics, cfg.targets, cfg.top_k)
    module_names = {}
    for t in targets:
        module_names.setdefault(str(t.layer), {})[t.projection] = t.name.removesuffix(".weight")
    metadata = {
        "name": name,
        "created": utc_now(),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "code": code_version(),
        "config": {**cfg.model_dump(), "mode": cfg.mode},
        "resolved": {
            "checkpoint": checkpoint,
            "base_model": base_model,
            "shar_dir": shar_dir,
            "precision": precision,
            "device": str(device),
            "run_config": raw_params.get("run"),
        },
        "model": {
            "key": spec.key,
            "family": spec.family,
            "num_layers": num_layers,
            "hidden_size": model.config.hidden_size,
            "analysed_weights_per_layer": int(sum(t.param.numel() for t in targets) / num_layers),
        },
        "objective": objective.settings,
        "ssl_head_check": objective.head_check,
        "head_warmup": {k: v for k, v in head_fit.items() if k != "curve"} if head_fit else None,
        "data": data,
        "processed": processed,
        "weights_unchanged": True,
        "weights_sha256": before,  # the whole model as profiled (a fitted head included)
        "encoder_sha256": encoder_before,  # the encoder as loaded = as after the run
        "module_names": module_names,
        "versions": {"torch": torch.__version__, "transformers": _version("transformers")},
    }
    (out / PROFILE_FILE).write_text(json.dumps(metadata, indent=2) + "\n")
    written = analysis.write_outputs(out, result, module_names)
    log_summary(result, log)
    log(f"Wrote {out}/: {PROFILE_FILE}, {', '.join(p.name for p in written)}")
    return out


def _write_curve(path: Path, curve: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0]) if curve else ["epoch"])
        w.writeheader()
        w.writerows(curve)


def _version(package: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(package)
    except Exception:  # noqa: BLE001
        return None


def log_summary(result: dict, log=print) -> None:
    primary = result["profiles"][result["primary_profile"]]
    metric = result["primary_metric"]
    log(f"Ranking ({result['primary_profile']}, {metric}), layer numbers 1-{result['num_layers']}:")
    log("  " + " ".join(str(int(i) + 1) for i in primary["ranking"]))
    for k, sel in primary["top_k"].items():
        log(f"  top-{k}: index {sel} = layer number {[i + 1 for i in sel]}")
    for m, rho in result["cross_language_spearman"].items():
        log(f"  Sinhala vs Tamil Spearman ({m}): {rho:.3f}")
    split = [
        r
        for r in result["stability"]
        if r["profile"] == result["primary_profile"] and r["comparison"] == "odd vs even"
    ]
    if split:
        log(f"  odd vs even batches Spearman: {split[0]['spearman']:.3f}")


def _csv_list(value: str | None, cast=str):
    return None if value is None else [cast(v.strip()) for v in value.split(",") if v.strip()]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default=None, help="profile config YAML (configs/grad-profile/)")
    p.add_argument("--params", default=None, help="the model's params file (default: config's)")
    p.add_argument("--variant", action="append", default=None, help="params overlay (repeatable)")
    p.add_argument("--tag", default=None)
    p.add_argument("--checkpoint", default=None, help="hub id or folder (default: base model)")
    p.add_argument("--shar-dir", default=None, help="calibration shards (default: data A)")
    p.add_argument("--language", choices=sorted(LANGUAGE_MODES), default=None)
    p.add_argument("--num-batches", type=int, default=None, help="per language")
    p.add_argument("--batch-seconds", type=float, default=None, help="padded audio per batch")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--targets", default=None, help="e.g. q_proj,v_proj")
    p.add_argument("--metrics", default=None, help="rms,taylor (the first ranks)")
    p.add_argument("--top-k", default=None, help="e.g. 4,8,12")
    p.add_argument("--dropout", choices=("off", "params"), default=None)
    p.add_argument("--device", default=None, help="auto / cuda / cuda:N / cpu")
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default=None)
    p.add_argument("--name", default=None)
    p.add_argument(
        "--out", default=None, help="output folder (default reports/grad-profile/<name>)"
    )
    p.add_argument("--force", action="store_true", help="replace an existing profile in --out")
    a = p.parse_args(argv)

    variants = [v for value in a.variant or [] for v in value.split(",") if v] or None
    cfg = load_config(
        a.config,
        {
            "params": a.params,
            "variants": variants,
            "tag": a.tag,
            "checkpoint": a.checkpoint,
            "shar_dir": a.shar_dir,
            "languages": LANGUAGE_MODES[a.language] if a.language else None,
            "num_batches": a.num_batches,
            "batch_seconds": a.batch_seconds,
            "num_workers": a.num_workers,
            "seed": a.seed,
            "targets": _csv_list(a.targets),
            "metrics": _csv_list(a.metrics),
            "top_k": _csv_list(a.top_k, int),
            "dropout": a.dropout,
            "device": a.device,
            "precision": a.precision,
            "name": a.name,
            "output_dir": a.out,
        },
    )
    run(cfg, force=a.force)


if __name__ == "__main__":
    main()
