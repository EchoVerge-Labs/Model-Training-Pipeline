"""Checks of XLS-R layer 21's outlier k_proj gradient (profile xlsr300m-base-qkvo-si-ta-64x200s-seed0).

A. Per batch: layer 21's k_proj RMS against the batch's median k_proj, over the three
   q,k,v,o profiles (seeds 0-2); no GPU.
B. Precision: the first 16 batches per language of the seed-0 profile, same seed, data,
   masks, negatives and Gumbel noise, profiled again in bf16 (must reproduce the profile's
   numbers bit for bit) and then in FP32 (only the precision changes; TF32 off).
C. Finite differences: on one fixed batch (the first 3 utterances of Sinhala batch 0, for
   FP64 memory; masks, negatives and Gumbel
   noise frozen), the analytic gradient of layer 21's k_proj (layer 20's as control) in FP64
   is compared with central differences (L(W + eps v) - L(W - eps v)) / (2 eps) along
   several directions v. transformers computes the contrastive cross-entropy on logits cast
   to FP32, so in FP64 the loss's last step (contrastive logits, cross-entropy, diversity
   term) is recomputed from the model's outputs; in FP32 that recomputation is checked
   against transformers' loss. The weights are perturbed on a copy and restored exactly.
   The bf16 and FP32 analytic gradients of the same batch are compared with FP64's.

Nothing is clipped or removed. Writes reports/grad-profile/xlsr-k21-outlier-check/.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from pipeline.common.schema import load_params
from pipeline.gradprofile import analysis
from pipeline.gradprofile.config import load_config
from pipeline.gradprofile.profile import (
    batch_seed,
    deterministic_kernels,
    make_objective,
    profile_language,
    resolve_device,
    seed_everything,
)
from pipeline.gradprofile.targets import (
    attention_projection_targets,
    fingerprint,
    only_targets_require_grad,
)
from pipeline.models.registry import get_model_spec
from pipeline.training.contrastive import compute_mask_and_negatives

PROFILES = [
    Path(f"reports/grad-profile/xlsr300m-base-qkvo-si-ta-64x200s-seed{s}") for s in range(3)
]
REFERENCE = PROFILES[0]
OUT = Path("reports/grad-profile/xlsr-k21-outlier-check")
NUM_BATCHES = 16
SUSPECT = 20  # zero-based index of layer 21
LAYERS = (19, 20, 21)  # layer numbers 20, 21, 22
FD_LAYERS = (19, 20)  # finite differences on layers 20 (control) and 21
EPSILONS = (1e-2, 1e-3, 1e-4)
RANDOM_DIRECTIONS = 2
C_UTTERANCES = 3
REUSE_B = True  # reuse finished bf16/FP32 passes in OUT instead of profiling again


def log(msg):
    print(msg, flush=True)


def k_rms(path: Path) -> dict:
    """{(language, batch): [24 k_proj RMS values]} from a batch_gradients.csv."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        if r["projection"] != "k_proj":
            continue
        key = (r["language"], int(r["batch"]))
        out.setdefault(key, [0.0] * 24)[int(r["layer_index"])] = (
            float(r["sumsq"]) / int(r["numel"])
        ) ** 0.5
    return out


def summarize(rms: dict) -> dict:
    vals = list(rms.values())
    ratio = np.array([v[SUSPECT] / np.median(v) for v in vals])
    nxt = np.array([v[SUSPECT] / max(x for i, x in enumerate(v) if i != SUSPECT) for v in vals])
    top = np.mean([int(np.argmax(v)) == SUSPECT for v in vals])
    return {
        "batches": len(ratio),
        "k21_rms_mean": float(np.mean([v[SUSPECT] for v in vals])),
        "ratio_to_median_k": {
            "mean": float(ratio.mean()),
            "median": float(np.median(ratio)),
            "sd": float(ratio.std(ddof=1)),
            "min": float(ratio.min()),
            "max": float(ratio.max()),
            "p95": float(np.percentile(ratio, 95)),
        },
        "ratio_to_next_largest_k_median": float(np.median(nxt)),
        "percent_batches_layer21_top_k": float(100 * top),
    }


def _loader(shar_dir, seconds, cfg, objective, language, seed):
    """The profile's own loader call (pipeline.gradprofile.profile._run)."""
    from pipeline.common.datamodule import create_dataloader

    return create_dataloader(
        shar_dir,
        seconds,
        cfg.num_workers,
        seed=seed,
        normalize=objective.normalize,
        language=language,
    )


def profile_pass(objective, cfg, targets, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for f in out.iterdir():
        f.unlink()
    for language in cfg.languages:
        batches = _loader(cfg.shar_dir, cfg.batch_seconds, cfg, objective, language, cfg.seed)
        profile_language(objective, targets, batches, language, cfg, out, log)
        del batches
    return k_rms(out / analysis.BATCH_GRADIENTS)


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"reference_profile": str(REFERENCE), "num_batches_per_language": NUM_BATCHES}

    # ── A ──
    per_batch = {}
    for s, p in enumerate(PROFILES):
        for (lang, b), v in k_rms(p / analysis.BATCH_GRADIENTS).items():
            per_batch[(s, lang, b)] = v
    report["a_all_seeds"] = summarize(per_batch)
    for lang in ("sinhala", "tamil"):
        report[f"a_{lang}"] = summarize({k: v for k, v in per_batch.items() if k[1] == lang})
    for s in range(3):
        report[f"a_seed{s}"] = summarize({k: v for k, v in per_batch.items() if k[0] == s})
    log(f"A: {report['a_all_seeds']}")

    cfg = load_config(
        "configs/grad-profile/xlsr.yaml",
        {
            "shar_dir": "data/shars_xlsr",
            "device": "cuda",
            "targets": ["q_proj", "k_proj", "v_proj", "out_proj"],
            "seed": 0,
            "num_batches": NUM_BATCHES,
            "precision": "bf16",
        },
    )
    with open(REFERENCE / "profile.json") as f:
        ref = json.load(f)
    assert ref["config"]["seed"] == cfg.seed and ref["config"]["batch_seconds"] == cfg.batch_seconds
    _, params = load_params(cfg.params, cfg.variants, cfg.tag)
    spec = get_model_spec(params.model_key)
    device = resolve_device(cfg.device)
    torch.cuda.set_per_process_memory_fraction(params.pretrain.max_gpu_memory_fraction, device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False  # no TF32 anywhere, also not in the CNN's convolutions

    with deterministic_kernels(True):
        seed_everything(cfg.seed)
        objective = make_objective(spec, params, cfg, params.pretrain.base_model, device, "bf16")
        model = objective.model
        targets = attention_projection_targets(model, objective.backbone, cfg.targets)
        only_targets_require_grad(model, targets)
        weights0 = fingerprint(model)

        # ── B ──
        if REUSE_B and (OUT / "fp32" / analysis.BATCH_GRADIENTS).exists():
            log("B: reusing the bf16 and FP32 passes already in the output folder")
            bf16 = k_rms(OUT / "bf16" / analysis.BATCH_GRADIENTS)
        else:
            log("B: profiling 16 batches per language in bf16 ...")
            bf16 = profile_pass(objective, cfg, targets, OUT / "bf16")
        reference = k_rms(REFERENCE / analysis.BATCH_GRADIENTS)
        report["bf16_reproduces_reference_bit_for_bit"] = bool(
            all(bf16[k] == reference[k] for k in bf16)
        )
        report["bf16"] = summarize(bf16)
        log(f"  reproduces: {report['bf16_reproduces_reference_bit_for_bit']}; {report['bf16']}")
        objective.use_amp = False
        if REUSE_B and (OUT / "fp32" / analysis.BATCH_GRADIENTS).exists():
            fp32 = k_rms(OUT / "fp32" / analysis.BATCH_GRADIENTS)
        else:
            log("B: profiling the same batches in FP32 ...")
            fp32 = profile_pass(objective, cfg, targets, OUT / "fp32")
        report["fp32"] = summarize(fp32)
        rel = np.array([np.array(fp32[k]) / np.array(bf16[k]) for k in bf16])
        report["fp32_over_bf16_k_rms_per_layer_median"] = np.median(rel, 0).round(4).tolist()
        log(f"  {report['fp32']}")
        if fingerprint(model) != weights0:
            raise RuntimeError("weights changed")

        # ── C ──
        batch = next(
            iter(_loader(cfg.shar_dir, cfg.batch_seconds, cfg, objective, "sinhala", cfg.seed))
        )
        seed = batch_seed(cfg.seed, "sinhala", 0)
        seed_everything(seed)
        # The batch's first C_UTTERANCES utterances, cropped to their longest (FP64 memory);
        # masks and negatives are drawn for this sub-batch.
        am = batch["attention_mask"][:C_UTTERANCES]
        length = int(am.sum(1).max())
        am = am[:, :length].to(device)
        x = batch["input_values"][:C_UTTERANCES, :length].to(device)
        mask, negatives, _ = compute_mask_and_negatives(
            model, x, am, objective.cfg.mask_time_prob, objective.cfg.mask_time_length, device
        )
        masked = mask.sum()
        layers = objective.backbone.encoder.layers
        conf = model.config

        def hf_loss(amp):
            seed_everything(seed)  # the same Gumbel noise in every forward
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                out = model(
                    x, attention_mask=am, mask_time_indices=mask, sampled_negative_indices=negatives
                )
            return out.loss.float() / masked

        def own_loss(dtype):
            """transformers' contrastive + diversity loss, computed in `dtype` throughout."""
            seed_everything(seed)
            out = model(x.to(dtype), attention_mask=am, mask_time_indices=mask)
            q = out.projected_quantized_states
            c = out.projected_states
            b, t, h = q.shape
            neg = q.reshape(-1, h)[negatives.long().view(-1)].view(b, t, -1, h).permute(2, 0, 1, 3)
            # transformers' compute_contrastive_logits, without its cast to FP32
            targets_ = torch.cat([q[None, :], neg], dim=0)
            logits = torch.cosine_similarity(c, targets_, dim=-1)
            logits = logits / conf.contrastive_logits_temperature
            neg_is_pos = (q == neg).all(-1)
            if neg_is_pos.any():
                logits[1:][neg_is_pos] = float("-inf")
            logits = logits.transpose(0, 2).reshape(-1, logits.size(0))
            target = ((1 - mask.long()) * -100).transpose(0, 1).flatten()
            ce = F.cross_entropy(logits, target, reduction="sum")
            n_cv = conf.num_codevectors_per_group * conf.num_codevector_groups
            diversity = ((n_cv - out.codevector_perplexity) / n_cv) * mask.sum()
            return (ce + conf.diversity_loss_weight * diversity.to(dtype)) / masked

        def grads(fn):
            model.requires_grad_(False)
            ws = [layers[i].attention.k_proj.weight for i in LAYERS]
            for w in ws:
                w.requires_grad_(True)
            loss = fn()
            g = torch.autograd.grad(loss, ws)
            for w in ws:
                w.requires_grad_(False)
            return float(loss.detach()), [t.detach().double() for t in g]

        with torch.no_grad():
            check = (float(hf_loss(False)), float(own_loss(torch.float32)))
        report["c_own_loss_matches_transformers_fp32"] = {
            "transformers": check[0],
            "recomputed": check[1],
            "relative_difference": abs(check[0] - check[1]) / abs(check[0]),
        }
        log(f"C: loss check {report['c_own_loss_matches_transformers_fp32']}")
        log("C: analytic gradients in bf16 autocast, FP32 and FP64 ...")
        l_bf16, g_bf16 = grads(lambda: hf_loss(True))
        l_fp32, g_fp32 = grads(lambda: hf_loss(False))
        model.double()
        l_fp64, g_fp64 = grads(lambda: own_loss(torch.float64))

        def cos(a, b):
            return float((a * b).sum() / (a.norm() * b.norm()))

        report["c_batch"] = {
            "language": "sinhala",
            "batch": 0,
            "utterances": int(x.shape[0]),
            "masked_frames": int(masked),
            "loss_bf16": l_bf16,
            "loss_fp32": l_fp32,
            "loss_fp64": l_fp64,
        }
        report["c_analytic"] = {
            f"layer{i + 1}_k_proj": {
                "rms_bf16": float(g_bf16[j].pow(2).mean().sqrt()),
                "rms_fp32": float(g_fp32[j].pow(2).mean().sqrt()),
                "rms_fp64": float(g_fp64[j].pow(2).mean().sqrt()),
                "cosine_bf16_fp64": cos(g_bf16[j], g_fp64[j]),
                "cosine_fp32_fp64": cos(g_fp32[j], g_fp64[j]),
            }
            for j, i in enumerate(LAYERS)
        }
        log(json.dumps(report["c_analytic"], indent=1))

        log("C: central differences in FP64 ...")
        gen = torch.Generator(device="cpu").manual_seed(1234)
        fd = {}
        with torch.no_grad():
            for j, i in enumerate(LAYERS):
                if i not in FD_LAYERS:
                    continue
                w = layers[i].attention.k_proj.weight
                w0 = w.detach().clone()
                g = g_fp64[j]
                dirs = {"gradient": g / g.norm()}
                for r in range(RANDOM_DIRECTIONS):
                    v = torch.randn(w.shape, generator=gen, dtype=torch.float64).to(w.device)
                    dirs[f"random{r + 1}"] = v / v.norm()
                rows = []
                for name, v in dirs.items():
                    analytic = float((g * v).sum())
                    for eps in EPSILONS:
                        w.copy_(w0 + eps * v)
                        lp = float(own_loss(torch.float64))
                        w.copy_(w0 - eps * v)
                        lm = float(own_loss(torch.float64))
                        w.copy_(w0)
                        numeric = (lp - lm) / (2 * eps)
                        rows.append(
                            {
                                "direction": name,
                                "eps": eps,
                                "analytic": analytic,
                                "numeric": numeric,
                                "relative_error": abs(numeric - analytic)
                                / max(abs(analytic), 1e-300),
                            }
                        )
                        log(
                            f"  layer {i + 1} {name} eps={eps:g}: analytic {analytic:.6e} "
                            f"numeric {numeric:.6e}"
                        )
                if not torch.equal(w, w0):
                    raise RuntimeError("weights not restored")
                fd[f"layer{i + 1}_k_proj"] = rows
        report["c_finite_differences"] = fd
        model.float()
        report["weights_restored_bit_for_bit"] = fingerprint(model) == weights0
        if not report["weights_restored_bit_for_bit"]:
            raise RuntimeError("weights differ after the checks")

    report["seconds"] = round(time.perf_counter() - started, 1)
    with open(OUT / "report.json", "w") as f:
        json.dump(report, f, indent=1)
    log(f"Wrote {OUT / 'report.json'} ({report['seconds']} s)")


if __name__ == "__main__":
    main()
