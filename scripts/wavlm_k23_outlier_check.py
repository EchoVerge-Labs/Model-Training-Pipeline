"""Checks of WavLM layer 23's outlier k_proj gradient (profile wavlm-large-base-qkvo-si-ta-64x200s-seed0).

B. Precision: the first 16 batches per language of that profile, same seed, data, masks and
   head, profiled again in bf16 (must reproduce the profile's numbers bit for bit), then in
   FP32 with the same head (only the precision changes; TF32 off), then in FP32 with a head
   refitted in FP32 (end-to-end FP32).
C. Finite differences: on one fixed batch (Sinhala batch 0, its masks and labels frozen), the
   analytic gradient of layer 23's k_proj (and of layers 22 and 24 as controls) in FP64 is
   compared with central differences (L(W + eps v) - L(W - eps v)) / (2 eps) along several
   directions v. The weights are perturbed on a copy and restored exactly afterwards.
   The bf16 and FP32 analytic gradients of the same batch are compared with FP64's.

Nothing is clipped or removed. Writes reports/grad-profile/wavlm-k23-outlier-check/.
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
from pipeline.gradprofile.config import LANGUAGES, load_config
from pipeline.gradprofile.profile import (
    WARMUP_SEED_OFFSET,
    _loader,
    deterministic_kernels,
    make_objective,
    profile_language,
    resolve_device,
)
from pipeline.gradprofile.seeding import batch_seed, seed_everything
from pipeline.gradprofile.targets import (
    attention_projection_targets,
    fingerprint,
    only_targets_require_grad,
)
from pipeline.models.registry import get_model_spec

REFERENCE = Path("reports/grad-profile/wavlm-large-base-qkvo-si-ta-64x200s-seed0")
OUT = Path("reports/grad-profile/wavlm-k23-outlier-check")
NUM_BATCHES = 16
LAYERS = (21, 22, 23)  # zero-based: layer numbers 22, 23, 24
SUSPECT = 22  # zero-based index of layer 23
EPSILONS = (1e-2, 1e-3, 1e-4)
RANDOM_DIRECTIONS = 2


def log(msg):
    print(msg, flush=True)


def k_rms(path: Path) -> dict:
    """{(language, batch): [24 k_proj RMS values]} from a batch_gradients.csv."""
    out = {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["projection"] != "k_proj":
            continue
        key = (r["language"], int(r["batch"]))
        out.setdefault(key, [0.0] * 24)[int(r["layer_index"])] = (
            float(r["sumsq"]) / int(r["numel"])
        ) ** 0.5
    return out


def summarize(rms: dict) -> dict:
    ratio = np.array([v[SUSPECT] / np.median(v) for v in rms.values()])
    nxt = np.array(
        [v[SUSPECT] / max(x for i, x in enumerate(v) if i != SUSPECT) for v in rms.values()]
    )
    top = np.mean([int(np.argmax(v)) == SUSPECT for v in rms.values()])
    k23 = np.array([v[SUSPECT] for v in rms.values()])
    return {
        "batches": len(ratio),
        "k23_rms_mean": float(k23.mean()),
        "ratio_to_median_k": {
            "mean": float(ratio.mean()),
            "median": float(np.median(ratio)),
            "sd": float(ratio.std(ddof=1)),
            "min": float(ratio.min()),
            "max": float(ratio.max()),
            "p95": float(np.percentile(ratio, 95)),
        },
        "ratio_to_next_largest_k_median": float(np.median(nxt)),
        "percent_batches_layer23_top_k": float(100 * top),
    }


def profile_pass(objective, cfg, targets, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for f in out.iterdir():
        f.unlink()
    for language in cfg.languages:
        batches = _loader(cfg.shar_dir, cfg.batch_seconds, cfg, objective, language, cfg.seed)
        profile_language(objective, targets, batches, language, cfg, out, log)
        del batches
    return k_rms(out / analysis.BATCH_GRADIENTS)


def fit_head(objective, cfg):
    seconds = cfg.head_warmup.batch_seconds or cfg.batch_seconds
    warm = {
        lang: _loader(cfg.shar_dir, seconds, cfg, objective, lang, cfg.seed + WARMUP_SEED_OFFSET)
        for lang in LANGUAGES
    }
    fit = objective.prepare(warm, log)
    del warm
    return {k: v for k, v in fit.items() if k != "curve"}


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(
        "configs/grad-profile/wavlm.yaml",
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
    report = {"reference_profile": str(REFERENCE), "num_batches_per_language": NUM_BATCHES}

    with deterministic_kernels(True):
        seed_everything(cfg.seed)
        objective = make_objective(spec, params, cfg, params.pretrain.base_model, device, "bf16")
        model = objective.model
        encoder0 = fingerprint(objective.backbone)

        # ── B1: bf16, W1's head, first 16 batches ──
        log("B: fitting the head in bf16 (as in the reference profile) ...")
        fit_bf16 = fit_head(objective, cfg)
        report["head_bf16"] = fit_bf16
        report["head_bf16_matches_reference"] = (
            fit_bf16["val_accuracy"] == ref["head_warmup"]["val_accuracy"]
            and fit_bf16["val_loss"] == ref["head_warmup"]["val_loss"]
        )
        head_bf16 = {k: v.clone() for k, v in model.final_proj.state_dict().items()}
        targets = attention_projection_targets(model, objective.backbone, cfg.targets)
        only_targets_require_grad(model, targets)
        weights0 = fingerprint(model)

        log("B: profiling 16 batches per language in bf16 ...")
        bf16 = profile_pass(objective, cfg, targets, OUT / "bf16")
        reference = k_rms(REFERENCE / analysis.BATCH_GRADIENTS)
        same = [bf16[k] == reference[k] for k in bf16]
        report["bf16_reproduces_reference_bit_for_bit"] = bool(all(same))
        report["bf16"] = summarize(bf16)
        log(f"  bf16 reproduces the reference: {all(same)}; {report['bf16']}")

        # ── B2: FP32, same head ──
        objective.use_amp = False
        log("B: profiling the same batches in FP32 with the same head ...")
        fp32 = profile_pass(objective, cfg, targets, OUT / "fp32-same-head")
        report["fp32_same_head"] = summarize(fp32)
        rel = np.array([np.array(fp32[k]) / np.array(bf16[k]) for k in bf16])
        report["fp32_over_bf16_k_rms_per_layer_median"] = np.median(rel, 0).round(4).tolist()
        log(f"  {report['fp32_same_head']}")

        # ── B3: FP32 end to end (head refitted in FP32) ──
        log("B: refitting the head in FP32 and profiling again ...")
        report["head_fp32"] = fit_head(objective, cfg)
        only_targets_require_grad(model, targets)
        fp32h = profile_pass(objective, cfg, targets, OUT / "fp32-fp32-head")
        report["fp32_fp32_head"] = summarize(fp32h)
        log(f"  {report['fp32_fp32_head']}")
        if fingerprint(objective.backbone) != encoder0:
            raise RuntimeError("the encoder changed")

        # ── C: finite differences on one fixed batch, W1's head ──
        model.final_proj.load_state_dict(head_bf16)
        if fingerprint(model) != weights0:
            raise RuntimeError("weights differ from those profiled")
        batch = next(
            iter(_loader(cfg.shar_dir, cfg.batch_seconds, cfg, objective, "sinhala", cfg.seed))
        )
        seed_everything(batch_seed(cfg.seed, "sinhala", 0))
        x, am, labels, mask, _ = objective._targets(batch)  # masks and labels frozen from here on
        layers = objective.backbone.encoder.layers

        def loss_of(dtype, amp):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(x.to(dtype), attention_mask=am, mask_time_indices=mask)
            logits, target = objective._crop(logits.to(dtype), labels, mask)
            valid = target != -100
            return F.cross_entropy(logits[valid], target[valid])

        def grads(dtype, amp):
            model.requires_grad_(False)
            ws = [layers[i].attention.k_proj.weight for i in LAYERS]
            for w in ws:
                w.requires_grad_(True)
            loss = loss_of(dtype, amp)
            g = torch.autograd.grad(loss, ws)
            for w in ws:
                w.requires_grad_(False)
            return float(loss), [t.detach().double() for t in g]

        log("C: analytic gradients in bf16 autocast and FP32 ...")
        l_bf16, g_bf16 = grads(torch.float32, True)
        l_fp32, g_fp32 = grads(torch.float32, False)
        model.double()
        log("C: analytic gradient in FP64 ...")
        l_fp64, g_fp64 = grads(torch.float64, False)

        def cos(a, b):
            return float((a * b).sum() / (a.norm() * b.norm()))

        report["c_batch"] = {
            "language": "sinhala",
            "batch": 0,
            "utterances": int(x.shape[0]),
            "masked_frames": int(mask.sum()),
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
                if i == 23:  # layer 24: analytic comparison only, keeps the run short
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
                        lp = float(loss_of(torch.float64, False))
                        w.copy_(w0 - eps * v)
                        lm = float(loss_of(torch.float64, False))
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
                            f"  layer {i + 1} {name} eps={eps:g}: analytic {analytic:.6e} numeric {numeric:.6e}"
                        )
                if not torch.equal(w, w0):
                    raise RuntimeError("weights not restored")
                fd[f"layer{i + 1}_k_proj"] = rows
        report["c_finite_differences"] = fd
        model.float()
        restored = fingerprint(model) == weights0
        report["weights_restored_bit_for_bit"] = restored
        if not restored:
            raise RuntimeError("weights differ after the checks")

    report["seconds"] = round(time.perf_counter() - started, 1)
    with open(OUT / "report.json", "w") as f:
        json.dump(report, f, indent=1)
    log(f"Wrote {OUT / 'report.json'} ({report['seconds']} s)")


if __name__ == "__main__":
    main()
