"""Does a layer's initial SSL gradient say where full CoPT later moved the weights?

Compares the gradient profile of the base model (pipeline.gradprofile.profile, before any
training) with what a full continued-pretraining (CoPT) run actually did to each encoder
layer. Everything is read from disk: no training, no forward pass, CPU only.

For every saved checkpoint of the run, and every encoder layer l and component (q, k, v, o,
fc1 = feed_forward.intermediate_dense, fc2 = feed_forward.output_dense; attention = q,k,v,o;
ffn = fc1,fc2; layer = all six; layer_all = every parameter of the layer):

    D_l          = sqrt( sum (W_copt - W_base)^2 / N )        RMS displacement
    D_l^rel      = ||W_copt - W_base||_F / (||W_base||_F + eps) relative displacement
    shrink       = -<dW, W_base> / ||W_base||^2   (the part of dW that scales W toward 0;
                   AdamW's decoupled weight decay alone gives 1 - prod(1 - lr_t * wd))
    D_l^rel,orth = ||dW + shrink * W_base||_F / ||W_base||_F  (relative change minus that
                   rescaling)

From the AdamW state saved with each checkpoint (bias-corrected, beta2 = 0.98, so an
average over roughly the last 50 updates before the checkpoint):

    grad_rms   = sqrt(mean v_hat)                    the gradient RMS *during* CoPT
    update_rms = RMS(m_hat / (sqrt(v_hat) + eps))    the size of Adam's normalised step

The gradient profile of each component is scored per language from batch_gradients.csv
exactly as the profiler scores a layer, normalised per language and averaged with equal
weight (the combined bilingual profile), for the RMS gradient and the Taylor score.

Comparisons over the 24 layers: Spearman rho (and its p), Spearman rho after removing a
linear trend in depth from both rank vectors (partial on layer index), and top-K overlap
for K = 4, 8, 12 with its chance level K^2/L and the hypergeometric p of at least that
overlap. Also pooled over all 6 x L matrices.

    python scripts/copt_displacement_vs_gradient.py --model xlsr \\
        --run models/xlsr300m-si-ta-200h-homogeneous --selected 9000 \\
        --profile reports/grad-profile/xlsr300m-base-qkvof1f2-si-ta-64x200s-seed0 \\
        --profile-fp32 reports/grad-profile/xlsr300m-base-qkvof1f2-si-ta-64x200s-seed0-fp32 \\
        --attention-seeds reports/grad-profile/xlsr300m-base-qkvo-si-ta-64x200s-seed{0,1,2}
"""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from safetensors import safe_open
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline.gradprofile import analysis, scoring

MATRICES = {
    "q": "attention.q_proj.weight",
    "k": "attention.k_proj.weight",
    "v": "attention.v_proj.weight",
    "o": "attention.out_proj.weight",
    "fc1": "feed_forward.intermediate_dense.weight",
    "fc2": "feed_forward.output_dense.weight",
}
PROFILE_NAME = {
    "q": "q_proj",
    "k": "k_proj",
    "v": "v_proj",
    "o": "out_proj",
    "fc1": "intermediate_dense",
    "fc2": "output_dense",
}
GROUPS = {
    **{m: [m] for m in MATRICES},
    "attention": ["q", "k", "v", "o"],
    "qv": ["q", "v"],
    "ffn": ["fc1", "fc2"],
    "layer": list(MATRICES),
}
MODELS = {
    "xlsr": {
        "base": "facebook/wav2vec2-xls-r-300m",
        "prefix": "wav2vec2.encoder.layers.",
        "label": "XLS-R 300M",
    },
    "wavlm": {
        "base": "microsoft/wavlm-large",
        "prefix": "encoder.layers.",
        "label": "WavLM Large",
    },
}
TOP_K = (4, 8, 12)
BETA2 = 0.98
ADAM_EPS = 1e-6


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- weights


def base_files(repo: str) -> tuple[Path, Path | None]:
    """The base checkpoint from_pretrained resolves (refs/main, which the profiles loaded),
    and the other cached snapshot's safetensors (for a cross-check), if there is one."""
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    main = None
    for fname in ("model.safetensors", "pytorch_model.bin"):
        hit = try_to_load_from_cache(repo, fname)
        if isinstance(hit, str):
            main = Path(hit)
            break
    if main is None:
        main = Path(hf_hub_download(repo, "pytorch_model.bin", local_files_only=True))
    root = Path(main).parents[2]
    others = [
        Path(p)
        for p in glob.glob(str(root / "snapshots" / "*" / "model.safetensors"))
        if Path(p).resolve() != main.resolve()
    ]
    return main, (others[0] if others else None)


def load_state(path: Path, prefix: str) -> dict[str, torch.Tensor]:
    """Every encoder-layer tensor of a checkpoint, in FP32 (FP64 is used for the sums)."""
    if path.suffix == ".safetensors":
        with safe_open(str(path), "pt") as f:
            return {k: f.get_tensor(k).float() for k in f.keys() if k.startswith(prefix)}  # noqa: SIM118 (safe_open is not a dict)
    sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return {k: v.float() for k, v in sd.items() if k.startswith(prefix)}


def layer_key(prefix, layer, rest):
    return f"{prefix}{layer}.{rest}"


def tensor_digest(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def displacement(base: dict, copt: dict, prefix: str, num_layers: int) -> list[dict]:
    rows = []
    for layer in range(num_layers):
        lp = f"{prefix}{layer}."
        names = {
            "layer_all": sorted(k for k in base if k.startswith(lp)),
            **{g: [layer_key(prefix, layer, MATRICES[m]) for m in ms] for g, ms in GROUPS.items()},
        }
        for group, keys in names.items():
            d2 = w2 = dw = 0.0
            n = 0
            for k in keys:
                w0, w1 = base[k].double(), copt[k].double()
                d = w1 - w0
                d2 += float(d.pow(2).sum())
                w2 += float(w0.pow(2).sum())
                dw += float((d * w0).sum())
                n += w0.numel()
            shrink = -dw / w2
            # ||d + shrink*w0||^2 = d2 + 2 shrink dw + shrink^2 w2 = d2 - dw^2 / w2
            orth = math.sqrt(max(d2 - dw * dw / w2, 0.0))
            rows.append(
                {
                    "layer_index": layer,
                    "component": group,
                    "numel": n,
                    "rms": math.sqrt(d2 / n),
                    "relative": math.sqrt(d2) / (math.sqrt(w2) + 1e-12),
                    "shrink": shrink,
                    "relative_orth": orth / (math.sqrt(w2) + 1e-12),
                }
            )
    return rows


# ---------------------------------------------------------------- optimizer state


def trainable_names(model_kind: str, config_dir: Path) -> list[list[str]]:
    """Names of the parameters in each AdamW group, in the order the trainer passed them
    (src/pipeline/train.py at the runs' commits): XLS-R one group, model.parameters() of
    Wav2Vec2ForPreTraining with the CNN frozen; WavLM group 0 the WavLMModel's trainable
    parameters, group 1 the prediction head (not needed here). Built on the meta device."""
    from transformers import AutoConfig, Wav2Vec2ForPreTraining, WavLMModel

    config = AutoConfig.from_pretrained(config_dir)
    with torch.device("meta"):
        model = (Wav2Vec2ForPreTraining if model_kind == "xlsr" else WavLMModel)(config)
    model.freeze_feature_encoder()
    names = [(n, tuple(p.shape)) for n, p in model.named_parameters() if p.requires_grad]
    return names


def optimizer_stats(state_path: Path, names, prefix: str, num_layers: int) -> tuple:
    blob = torch.load(state_path, map_location="cpu", mmap=True, weights_only=False)
    opt = blob["optimizer"]
    group0 = opt["param_groups"][0]["params"]
    if len(group0) != len(names):
        raise RuntimeError(f"{state_path}: group 0 has {len(group0)} params, model {len(names)}")
    by_name = {}
    for idx, (name, shape) in zip(group0, names):
        st = opt["state"][idx]
        if tuple(st["exp_avg_sq"].shape) != shape:
            raise RuntimeError(f"{state_path}: state {idx} shape != {name} {shape}")
        by_name[name] = st
    steps = {float(by_name[n]["step"]) for n, _ in names}
    if len(steps) != 1:
        raise RuntimeError(f"{state_path}: parameters at different Adam steps {steps}")
    step = steps.pop()
    bc1, bc2 = 1 - 0.9**step, 1 - BETA2**step
    rows = []
    for layer in range(num_layers):
        for group, ms in GROUPS.items():
            v_sum = u_sum = 0.0
            n = 0
            for m in ms:
                st = by_name[layer_key(prefix, layer, MATRICES[m])]
                v = st["exp_avg_sq"].double() / bc2
                mh = st["exp_avg"].double() / bc1
                v_sum += float(v.sum())
                u_sum += float((mh / (v.sqrt() + ADAM_EPS)).pow(2).sum())
                n += v.numel()
            rows.append(
                {
                    "layer_index": layer,
                    "component": group,
                    "grad_rms": math.sqrt(v_sum / n),
                    "update_rms": math.sqrt(u_sum / n),
                }
            )
    return int(blob["global_step"]), step, rows


# ---------------------------------------------------------------- gradient profiles


def profile_scores(profile_dir: Path) -> dict:
    """{(component, metric): combined normalised profile (L,)} plus per-language raw."""
    raw = analysis.load_raw(profile_dir)
    out = {}
    have = set(raw.projections)
    for group, ms in GROUPS.items():
        projections = [PROFILE_NAME[m] for m in ms]
        if not set(projections) <= have:
            continue
        for metric in scoring.METRICS:
            per_lang = {
                lang: raw.batch_scores(lang, metric, projections).mean(axis=0)
                for lang in raw.languages
            }
            normalized = {lang: scoring.normalize(s) for lang, s in per_lang.items()}
            out[(group, metric)] = {
                "combined": scoring.combine(normalized),
                **{f"raw_{lang}": s for lang, s in per_lang.items()},
            }
    return out


# ---------------------------------------------------------------- comparisons


def ranks(x):
    return stats.rankdata(x)


def partial_spearman(x, y):
    """Spearman of x and y with layer depth partialled out (on ranks)."""
    rx, ry, rz = ranks(x), ranks(y), np.arange(len(x), dtype=float)

    def resid(a):
        b = np.polyfit(rz, a, 1)
        return a - np.polyval(b, rz)

    return float(np.corrcoef(resid(rx), resid(ry))[0, 1])


def top(x, k):
    return set(np.argsort(-np.asarray(x), kind="stable")[:k].tolist())


def compare(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    rho, p = stats.spearmanr(x, y)
    out = {"n": n, "spearman": float(rho), "spearman_p": float(p)}
    if n <= 64:
        out["spearman_depth_partialled"] = partial_spearman(x, y)
        for k in TOP_K:
            ov = len(top(x, k) & top(y, k))
            out[f"top{k}_overlap"] = ov
            out[f"top{k}_chance"] = k * k / n
            out[f"top{k}_p"] = float(stats.hypergeom.sf(ov - 1, n, k, k))
    return out


# ---------------------------------------------------------------- schedule


def tri_stage_lr(step, peak, warmup, hold_ratio, max_updates):
    """Same as get_tri_stage_lr in src/pipeline/train.py (the runs' trainer)."""
    hold = int(hold_ratio * (max_updates - warmup))
    hold_end = warmup + hold
    decay = max_updates - hold_end
    if step < warmup:
        return peak * step / warmup if warmup else peak
    if step < hold_end:
        return peak
    return peak * (0.01 ** (1.0 / max(decay, 1))) ** (step - hold_end)


def decay_shrink(steps, args):
    keep = 1.0
    for s in range(steps):
        keep *= (
            1
            - tri_stage_lr(s, args.peak_lr, args.warmup, args.hold_ratio, args.max_updates)
            * args.weight_decay
        )
    return 1 - keep


# ---------------------------------------------------------------- figure

GRADIENT_COLOR, DISPLACEMENT_COLOR, ADAM_COLOR = "#257de0", "#f47230", "#00b894"


def plot(out: Path, label: str, sel: int, gradient: dict, displaced: dict, adam_rms: dict):
    """One panel per component: the base model's gradient RMS profile, AdamW's gradient RMS
    at the selected checkpoint and the RMS displacement there, each normalised to sum 1."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comps = [
        ("attention", "Attention (q, k, v, o)"),
        ("ffn", "FFN (fc1, fc2)"),
        ("layer", "Whole layer (6 matrices)"),
    ]
    fig, axes = plt.subplots(len(comps), 1, figsize=(10, 9), sharex=True)
    for ax, (comp, title) in zip(axes, comps):
        x = np.arange(1, len(gradient[comp]) + 1)
        series = [
            ("Base-model gradient RMS", gradient[comp], GRADIENT_COLOR, "o"),
            (f"AdamW gradient RMS at update {sel}", adam_rms[comp], ADAM_COLOR, "s"),
            (f"RMS displacement at update {sel}", displaced[comp], DISPLACEMENT_COLOR, "^"),
        ]
        for name, y, color, marker in series:
            ax.plot(
                x, np.asarray(y) / np.sum(y), color=color, lw=2, marker=marker, ms=5, label=name
            )
        rho = stats.spearmanr(gradient[comp], displaced[comp])[0]
        rho_a = stats.spearmanr(gradient[comp], adam_rms[comp])[0]
        ax.set_title(
            f"{title}: Spearman, gradient vs displacement {rho:+.2f}; gradient vs AdamW {rho_a:+.2f}",
            loc="left",
            fontsize=10,
        )
        ax.set_ylabel("share of total")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=9,
        loc="upper left",
        ncol=3,
        bbox_to_anchor=(0.01, 0.965),
    )
    axes[-1].set_xlabel("Encoder layer (1-based)")
    axes[-1].set_xticks(np.arange(1, len(gradient["layer"]) + 1))
    fig.suptitle(
        f"{label}: initial gradient vs full CoPT (each curve sums to 1)", x=0.01, ha="left"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / "gradient_vs_displacement.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- main


def write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--run", type=Path, required=True, help="models/<CoPT run>")
    ap.add_argument("--selected", type=int, required=True, help="the selected checkpoint's update")
    ap.add_argument("--profile", type=Path, required=True, help="six-matrix base profile (seed 0)")
    ap.add_argument("--profile-fp32", type=Path, default=None)
    ap.add_argument("--attention-seeds", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, default=None)
    # the runs' optimizer and schedule (their model cards, Training details)
    ap.add_argument("--peak-lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--hold-ratio", type=float, default=0.4)
    ap.add_argument("--max-updates", type=int, default=13500)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    args = ap.parse_args()
    spec = MODELS[args.model]
    out = args.out or Path("reports/grad-profile") / f"{args.model}-copt-displacement-vs-gradient"
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    prefix = spec["prefix"]

    # base weights
    main_file, other = base_files(spec["base"])
    base = load_state(main_file, prefix)
    num_layers = 1 + max(int(k[len(prefix) :].split(".")[0]) for k in base)
    log(f"base {spec['base']}: {main_file} ({len(base)} layer tensors, {num_layers} layers)")
    cross = None
    if other is not None:
        alt = load_state(other, prefix)
        same = set(alt) == set(base) and all(torch.equal(alt[k], base[k]) for k in base)
        cross = {"file": str(other), "identical_layer_tensors": bool(same)}
        log(f"cross-check against {other}: identical = {same}")
        if not same:
            raise RuntimeError("the two cached base snapshots differ in the encoder layers")
        del alt

    # checkpoints
    ckpts = sorted(
        (int(p.name.split("-")[1]), p / "model.safetensors")
        for p in args.run.glob("checkpoint-*")
        if (p / "model.safetensors").exists()
    )
    final = args.run / "model.safetensors"
    if args.selected not in dict(ckpts):
        raise SystemExit(f"no checkpoint-{args.selected} in {args.run}")
    names = trainable_names(args.model, args.run)

    disp_rows, inc_rows, opt_rows, ckpt_meta = [], [], [], []
    previous, previous_step = base, 0
    for step, path in ckpts:
        copt = load_state(path, prefix)
        if set(copt) != set(base):
            raise RuntimeError(f"{path}: layer tensors differ from the base's")
        digest = tensor_digest(copt)
        for r in displacement(base, copt, prefix, num_layers):
            disp_rows.append({"step": step, **r})
        # the change over this interval alone (relative to the weights at its start)
        for r in displacement(previous, copt, prefix, num_layers):
            inc_rows.append({"from_step": previous_step, "step": step, **r})
        state = path.parent / "training_state.pt"
        meta = {"step": step, "weights_sha256_16": digest}
        if state.exists():
            gstep, adam_step, rows = optimizer_stats(state, names, prefix, num_layers)
            if gstep != step:
                raise RuntimeError(f"{state}: global_step {gstep} != {step}")
            meta["adam_step"] = adam_step
            opt_rows += [{"step": step, **r} for r in rows]
        meta["weight_decay_shrink"] = decay_shrink(step, args)
        ckpt_meta.append(meta)
        if step == ckpts[-1][0] and final.exists():
            meta["equals_final_model"] = tensor_digest(load_state(final, prefix)) == digest
        log(f"checkpoint {step}: done")
        if previous is not base:
            del previous
        previous, previous_step = copt, step
    del previous
    write_csv(out / "displacement.csv", disp_rows)
    write_csv(out / "increments.csv", inc_rows)
    write_csv(out / "optimizer_state.csv", opt_rows)

    # increments between successive checkpoints (and from base to the first)
    steps = [s for s, _ in ckpts]

    def disp(step, comp, col="rms"):
        v = np.zeros(num_layers)
        for r in disp_rows:
            if r["step"] == step and r["component"] == comp:
                v[r["layer_index"]] = r[col]
        return v

    def adam(step, comp, col):
        v = np.full(num_layers, np.nan)
        for r in opt_rows:
            if r["step"] == step and r["component"] == comp:
                v[r["layer_index"]] = r[col]
        return v

    # gradient profiles
    prof = profile_scores(args.profile)
    prof32 = profile_scores(args.profile_fp32) if args.profile_fp32 else None
    seeds = [profile_scores(p) for p in args.attention_seeds]

    # check: the six-matrix profile's attention scores reproduce the q,k,v,o seed-0 profile
    reproduces = None
    if seeds:
        a = prof[("attention", "rms")]["combined"]
        b = seeds[0][("attention", "rms")]["combined"]
        reproduces = {
            "max_abs_diff": float(np.abs(a - b).max()),
            "identical": bool(np.array_equal(a, b)),
        }
        log(f"attention profile vs {args.attention_seeds[0].name}: {reproduces}")

    sel = args.selected
    comps = ["attention", "qv", "ffn", "layer", *MATRICES]
    results = []
    for profile_name, p in [("bf16", prof)] + ([("fp32", prof32)] if prof32 else []):
        for comp in comps:
            for metric in scoring.METRICS:
                g = p[(comp, metric)]["combined"]
                for target in ("rms", "relative", "relative_orth"):
                    for step in (sel, steps[-1]):
                        results.append(
                            {
                                "profile": profile_name,
                                "component": comp,
                                "gradient": metric,
                                "against": f"displacement_{target}",
                                "step": step,
                                **compare(g, disp(step, comp, target)),
                            }
                        )
                for col in ("grad_rms", "update_rms"):
                    for step in (steps[0], sel):
                        y = adam(step, comp, col)
                        if np.isfinite(y).all():
                            results.append(
                                {
                                    "profile": profile_name,
                                    "component": comp,
                                    "gradient": metric,
                                    "against": f"adam_{col}",
                                    "step": step,
                                    **compare(g, y),
                                }
                            )
    # what the optimizer did with its gradients: Adam's quantities against displacement
    for comp in comps:
        for col in ("grad_rms", "update_rms"):
            y = adam(sel, comp, col)
            if np.isfinite(y).all():
                results.append(
                    {
                        "profile": "adam",
                        "component": comp,
                        "gradient": col,
                        "against": "displacement_rms",
                        "step": sel,
                        **compare(y, disp(sel, comp, "rms")),
                    }
                )
    # seeds of the attention profile
    for i, s in enumerate(seeds):
        for comp in ("attention", "qv", "q", "k", "v", "o"):
            results.append(
                {
                    "profile": f"bf16_qkvo_seed{i}",
                    "component": comp,
                    "gradient": "rms",
                    "against": "displacement_rms",
                    "step": sel,
                    **compare(s[(comp, "rms")]["combined"], disp(sel, comp, "rms")),
                }
            )
    write_csv(out / "comparisons.csv", results)

    # pooled over all matrices (component-wise analysis)
    pooled = {}
    for profile_name, p in [("bf16", prof)] + ([("fp32", prof32)] if prof32 else []):
        for metric, target in (("rms", "rms"), ("taylor", "relative"), ("rms", "relative")):
            # per-matrix raw scores, averaged over the two languages without normalising
            # (normalising each matrix type separately would remove the between-type scale)
            gx = np.concatenate(
                [
                    np.mean(
                        [p[(m, metric)][k] for k in p[(m, metric)] if k.startswith("raw_")],
                        axis=0,
                    )
                    for m in MATRICES
                ]
            )
            dy = np.concatenate([disp(sel, m, target) for m in MATRICES])
            pooled[f"{profile_name}:{metric}_vs_{target}"] = compare(gx, dy)
            # within matrix types: mean of the per-type Spearman
            pooled[f"{profile_name}:{metric}_vs_{target}:within_type_mean_rho"] = float(
                np.mean(
                    [
                        stats.spearmanr(p[(m, metric)]["combined"], disp(sel, m, target))[0]
                        for m in MATRICES
                    ]
                )
            )

    # trajectory: cumulative displacement up to each checkpoint, the increment over each
    # checkpoint interval, and Adam's gradient RMS at the checkpoint
    def increment(step, comp, col="rms"):
        v = np.zeros(num_layers)
        for r in inc_rows:
            if r["step"] == step and r["component"] == comp:
                v[r["layer_index"]] = r[col]
        return v

    trajectory = []
    for comp in ("attention", "qv", "ffn", "layer"):
        g = prof[(comp, "rms")]["combined"]
        for step in steps:
            a = adam(step, comp, "grad_rms")
            trajectory.append(
                {
                    "component": comp,
                    "step": step,
                    "from_step": next(r["from_step"] for r in inc_rows if r["step"] == step),
                    "rho_cumulative_rms": compare(g, disp(step, comp, "rms"))["spearman"],
                    "rho_increment_rms": compare(g, increment(step, comp, "rms"))["spearman"],
                    "rho_adam_grad_rms": compare(g, a)["spearman"] if np.isfinite(a).all() else "",
                    "rho_cumulative_vs_selected": compare(
                        disp(sel, comp, "rms"), disp(step, comp, "rms")
                    )["spearman"],
                }
            )
    write_csv(out / "trajectory.csv", trajectory)

    # depth of each top-8 set, for the report
    tops = {}
    for comp in ("attention", "qv", "ffn", "layer"):
        tops[comp] = {
            "gradient_rms_top8": sorted(i + 1 for i in top(prof[(comp, "rms")]["combined"], 8)),
            "displacement_rms_top8": sorted(i + 1 for i in top(disp(sel, comp, "rms"), 8)),
            "displacement_relative_top8": sorted(
                i + 1 for i in top(disp(sel, comp, "relative"), 8)
            ),
        }

    figure = plot(
        out,
        spec["label"],
        sel,
        {c: prof[(c, "rms")]["combined"] for c in ("attention", "ffn", "layer")},
        {c: disp(sel, c, "rms") for c in ("attention", "ffn", "layer")},
        {c: adam(sel, c, "grad_rms") for c in ("attention", "ffn", "layer")},
    )

    # spread across layers (max / min) of each per-layer curve at the selected checkpoint
    spread = {
        comp: {
            "gradient_rms": float(np.ptp(np.log(prof[(comp, "rms")]["combined"]))),
            "gradient_taylor": float(np.ptp(np.log(prof[(comp, "taylor")]["combined"]))),
            "adam_grad_rms": float(np.ptp(np.log(adam(sel, comp, "grad_rms")))),
            "adam_update_rms": float(np.ptp(np.log(adam(sel, comp, "update_rms")))),
            "displacement_rms": float(np.ptp(np.log(disp(sel, comp, "rms")))),
            "displacement_relative": float(np.ptp(np.log(disp(sel, comp, "relative")))),
        }
        for comp in comps
    }
    spread = {c: {k: round(float(np.exp(v)), 3) for k, v in d.items()} for c, d in spread.items()}

    report = {
        "model": spec["label"],
        "base": spec["base"],
        "base_file": str(main_file),
        "base_cross_check": cross,
        "run": str(args.run),
        "selected_step": sel,
        "checkpoints": ckpt_meta,
        "profile": str(args.profile),
        "profile_fp32": str(args.profile_fp32) if args.profile_fp32 else None,
        "attention_seeds": [str(p) for p in args.attention_seeds],
        "attention_profile_reproduces_seed0": reproduces,
        "top8_layers_1_based": tops,
        "max_over_min_across_layers": spread,
        "pooled_matrices": pooled,
        "figure": figure.name,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    log(f"wrote {out} in {report['elapsed_seconds']} s")


if __name__ == "__main__":
    main()
