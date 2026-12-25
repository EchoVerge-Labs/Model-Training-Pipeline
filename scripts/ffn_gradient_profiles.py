"""Separate attention and FFN gradient profiles from saved six-matrix profiles (CPU only).

Investigation 1 of the gradient layer selection: the profiler scores q, k, v, o and the
FFN's two matrices (intermediate_dense = fc1, output_dense = fc2) when they are all in
`targets`, and saves every batch's sum of squared gradients per matrix
(batch_gradients.csv). That is enough to re-score any group of matrices without new
gradients, with the profiler's own scoring: per batch and layer,

    S_l = sqrt( sum_{p in P_l} ||grad_p||_F^2 / sum_{p in P_l} numel(p) )    (rms)
    T_l = sum_{p in P_l} sum |w * grad| / sum_{p in P_l} numel(p)             (taylor)

averaged over batches, normalised per language to sum to 1, and combined as the
equal-weight mean of the two languages (pipeline.gradprofile.scoring).

Seven profiles per model: qv, o, attention (q,k,v,o), ffn1 (fc1), ffn2 (fc2), ffn
(fc1+fc2) and layer (all six). Because the scores are per weight, `layer` weights FFN
by its 8.4M of 12.6M weights; `attention+ffn (equal)` is the mean of the two normalised
profiles instead, for comparison.

Answers, per model and over seeds:
  1. per-weight strength: raw RMS / Taylor of ffn, fc1, fc2 against attention, per layer;
  2. do attention and FFN profiles pick the same layers (Spearman, depth-partialled
     Spearman, top-4/8/12 overlap);
  3. XLS-R against WavLM, per profile;
  4. does including the FFN change the ranking (layer and the equal mix against attention
     and qv);
  5. Sinhala against Tamil per profile;
plus seed-to-seed and bf16-against-FP32 stability.

Usage:
  .venv/bin/python scripts/ffn_gradient_profiles.py \
      --xlsr reports/grad-profile/xlsr300m-base-qkvof1f2-si-ta-64x200s-seed{0,1,2} \
      --xlsr-fp32 reports/grad-profile/xlsr300m-base-qkvof1f2-si-ta-64x200s-seed0-fp32 \
      --wavlm .../wavlm-large-base-qkvof1f2-si-ta-64x200s-seed{0,1,2} \
      --wavlm-fp32 .../wavlm-large-base-qkvof1f2-si-ta-64x200s-seed0-fp32 \
      --out reports/grad-profile/ffn-profiles
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator
from scipy import stats

from pipeline.gradprofile import analysis, scoring

PROFILE_NAME = {
    "q": "q_proj",
    "k": "k_proj",
    "v": "v_proj",
    "o": "out_proj",
    "fc1": "intermediate_dense",
    "fc2": "output_dense",
}
PROFILES = {
    "qv": ["q", "v"],
    "o": ["o"],
    "attention": ["q", "k", "v", "o"],
    "ffn1": ["fc1"],
    "ffn2": ["fc2"],
    "ffn": ["fc1", "fc2"],
    "layer": ["q", "k", "v", "o", "fc1", "fc2"],
}
EQUAL_MIX = "attention+ffn (equal)"
TOP_K = (4, 8, 12)
LABEL = {"xlsr": "XLS-R 300M", "wavlm": "WavLM Large"}
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- scoring


def load_profile(profile_dir: Path) -> dict:
    """{(profile, metric): {"combined": (L,), "<lang>": normalised (L,), "raw_<lang>": (L,)}}."""
    raw = analysis.load_raw(profile_dir)
    missing = set(PROFILE_NAME.values()) - set(raw.projections)
    if missing:
        raise SystemExit(f"{profile_dir}: no gradients for {sorted(missing)}")
    if len(raw.languages) != 2:
        raise SystemExit(f"{profile_dir}: expected two languages, got {list(raw.languages)}")
    out = {}
    for metric in scoring.METRICS:
        for name, ms in PROFILES.items():
            projections = [PROFILE_NAME[m] for m in ms]
            per_lang = {
                lang: raw.batch_scores(lang, metric, projections).mean(axis=0)
                for lang in raw.languages
            }
            normalized = {lang: scoring.normalize(s) for lang, s in per_lang.items()}
            out[(name, metric)] = {
                "combined": scoring.combine(normalized),
                **normalized,
                **{f"raw_{lang}": s for lang, s in per_lang.items()},
            }
        att, ffn = out[("attention", metric)], out[("ffn", metric)]
        mix = {lang: (att[lang] + ffn[lang]) / 2 for lang in raw.languages}
        out[(EQUAL_MIX, metric)] = {"combined": scoring.combine(mix), **mix}
    # The FFN's share of the full layer's squared gradient (what `layer` RMS weights it by).
    shares = {}
    for lang in raw.languages:
        g = raw.languages[lang]
        cols = {p: raw.projections.index(PROFILE_NAME[p]) for p in PROFILE_NAME}
        ss = g.sumsq[g.used].sum(axis=0)  # (L, P)
        ffn = ss[:, [cols["fc1"], cols["fc2"]]].sum(axis=1)
        shares[lang] = ffn / ss[:, list(cols.values())].sum(axis=1)
    out["ffn_sumsq_share"] = shares
    out["languages"] = list(raw.languages)
    return out


def ranks(x):
    return stats.rankdata(x)


def partial_spearman(x, y):
    """Spearman of x and y with layer depth partialled out (on ranks)."""
    rx, ry, rz = ranks(x), ranks(y), np.arange(len(x), dtype=float)

    def resid(a):
        return a - np.polyval(np.polyfit(rz, a, 1), rz)

    return float(np.corrcoef(resid(rx), resid(ry))[0, 1])


def top(x, k):
    return set(np.argsort(-np.asarray(x), kind="stable")[:k].tolist())


def compare(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    rho, p = stats.spearmanr(x, y)
    out = {
        "spearman": float(rho),
        "spearman_p": float(p),
        "spearman_depth_partialled": partial_spearman(x, y),
    }
    for k in TOP_K:
        ov = len(top(x, k) & top(y, k))
        out[f"top{k}_overlap"] = ov
        out[f"top{k}_p"] = float(stats.hypergeom.sf(ov - 1, n, k, k))
    out["top_chance"] = {k: k * k / n for k in TOP_K}
    return out


def layers1(idx) -> list[int]:
    """1-based layer numbers, sorted."""
    return sorted(int(i) + 1 for i in idx)


# ---------------------------------------------------------------- output


def write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean_over_seeds(profiles: list[dict], key, field) -> np.ndarray:
    return np.mean([p[key][field] for p in profiles], axis=0)


def raw_mean(p: dict, key) -> np.ndarray:
    """Raw per-weight score averaged over the two languages (geometric mean)."""
    return np.sqrt(np.prod([p[key][f"raw_{lang}"] for lang in p["languages"]], axis=0))


def plot(path: Path, models: dict):
    fig, axes = plt.subplots(len(models), 2, figsize=(11, 3.4 * len(models)), squeeze=False)
    for row, (model, profiles) in enumerate(models.items()):
        x = np.arange(1, len(profiles[0][("attention", "rms")]["combined"]) + 1)
        ax = axes[row][0]
        for key, color, label in [
            ("attention", BLUE, "Attention (q,k,v,o)"),
            ("ffn1", ORANGE, "FFN1 (intermediate dense)"),
            ("ffn2", AQUA, "FFN2 (output dense)"),
        ]:
            y = np.mean([raw_mean(p, (key, "rms")) for p in profiles], axis=0)
            ax.plot(x, y, color=color, lw=2, marker="o", ms=4, label=label)
        ax.set_yscale("log")
        ax.set_title(f"{LABEL[model]}: gradient RMS per weight", loc="left", color=INK)
        ax.set_ylabel("RMS gradient (log)", color=INK2)
        ax2 = axes[row][1]
        for key, color, label in [
            ("attention", BLUE, "Attention"),
            ("ffn", ORANGE, "FFN (fc1+fc2)"),
            ("layer", AQUA, "Full layer (all six)"),
        ]:
            y = mean_over_seeds(profiles, (key, "rms"), "combined")
            ax2.plot(x, y, color=color, lw=2, marker="o", ms=4, label=label)
        ax2.set_title(f"{LABEL[model]}: normalised profile (sums to 1)", loc="left", color=INK)
        ax2.set_yscale("log")
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax2.yaxis.set_minor_locator(LogLocator(subs=(2.0, 5.0)))
        ax2.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax2.set_ylabel("share of the profile (log)", color=INK2)
        for a in (ax, ax2):
            a.set_xlabel("layer", color=INK2)
            a.set_xticks([1, 4, 8, 12, 16, 20, 24])
            a.grid(True, color=GRID, lw=0.8)
            a.set_axisbelow(True)
            for s in ("top", "right"):
                a.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                a.spines[s].set_color(INK2)
            a.tick_params(which="both", colors=INK2)
        if row == 0:
            ax.legend(frameon=False, fontsize=9)
            ax2.legend(frameon=False, fontsize=9)
    seeds = sorted({len(p) for p in models.values()})
    n = " or ".join(str(k) for k in seeds)
    note = f"Mean of {n} seeds per model, bf16, 64 x 200 s per language."
    fig.text(0.01, 0.005, note, color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main


def analyse(model: str, dirs: list[Path], fp32_dir: Path | None) -> tuple[dict, list, list, list]:
    profiles = [load_profile(d) for d in dirs]
    keys = list(PROFILES) + [EQUAL_MIX]
    report = {
        "profile_dirs": [str(d) for d in dirs],
        "fp32_dir": str(fp32_dir) if fp32_dir else None,
    }
    layer_rows, pair_rows = [], []

    for metric in scoring.METRICS:
        for key in keys:
            combined = mean_over_seeds(profiles, (key, metric), "combined")
            for seed, p in enumerate(profiles):
                for i in range(len(combined)):
                    row = {
                        "model": model,
                        "seed": seed,
                        "metric": metric,
                        "profile": key,
                        "layer": i + 1,
                        "combined": p[(key, metric)]["combined"][i],
                    }
                    for lang in p["languages"]:
                        row[f"raw_{lang}"] = p[(key, metric)].get(f"raw_{lang}", [np.nan] * 24)[i]
                    layer_rows.append(row)

    def pair(question, a_name, b_name, x, y, metric, seed="mean"):
        c = compare(x, y)
        pair_rows.append(
            {
                "model": model,
                "question": question,
                "metric": metric,
                "seed": seed,
                "a": a_name,
                "b": b_name,
                **{k: v for k, v in c.items() if k != "top_chance"},
            }
        )
        return c

    out = {}
    for metric in scoring.METRICS:
        m = {}
        # 1. per-weight strength: ffn (and fc1, fc2) raw score / attention raw score
        ratios = {}
        for key in ("ffn", "ffn1", "ffn2", "qv", "o"):
            per_seed = []
            for p in profiles:
                per_seed.append(
                    np.mean(
                        [
                            p[(key, metric)][f"raw_{lang}"]
                            / p[("attention", metric)][f"raw_{lang}"]
                            for lang in p["languages"]
                        ],
                        axis=0,
                    )
                )
            r = np.mean(per_seed, axis=0)
            ratios[key] = {
                "per_layer": r.tolist(),
                "median": float(np.median(r)),
                "min": float(r.min()),
                "max": float(r.max()),
                "layers_above_attention": int((r > 1).sum()),
                "min_layer": int(r.argmin()) + 1,
                "max_layer": int(r.argmax()) + 1,
            }
        m["ratio_to_attention"] = ratios

        mean = {key: mean_over_seeds(profiles, (key, metric), "combined") for key in keys}
        m["top8"] = {key: layers1(top(mean[key], 8)) for key in keys}
        m["top4"] = {key: layers1(top(mean[key], 4)) for key in keys}
        m["spread_max_over_min"] = {key: float(mean[key].max() / mean[key].min()) for key in keys}

        # 2. attention against FFN profiles;  4. does adding the FFN change the ranking
        comps = {}
        for a, b in [
            ("attention", "ffn"),
            ("attention", "ffn1"),
            ("attention", "ffn2"),
            ("ffn1", "ffn2"),
            ("qv", "ffn"),
            ("o", "ffn"),
            ("qv", "o"),
            ("attention", "layer"),
            ("qv", "layer"),
            ("ffn", "layer"),
            ("attention", EQUAL_MIX),
            ("qv", EQUAL_MIX),
            ("layer", EQUAL_MIX),
        ]:
            q = (
                "4_ranking_change"
                if "layer" in (a, b) or EQUAL_MIX in (a, b)
                else "2_attention_vs_ffn"
            )
            comps[f"{a} vs {b}"] = pair(q, a, b, mean[a], mean[b], metric)
            for seed, p in enumerate(profiles):
                pair(q, a, b, p[(a, metric)]["combined"], p[(b, metric)]["combined"], metric, seed)
        m["comparisons"] = comps

        # 5. Sinhala against Tamil, per profile and seed
        langs = profiles[0]["languages"]
        lang_c = {}
        for key in keys:
            rhos, ov8 = [], []
            for seed, p in enumerate(profiles):
                c = pair(
                    "5_sinhala_vs_tamil",
                    langs[0],
                    langs[1],
                    p[(key, metric)][langs[0]],
                    p[(key, metric)][langs[1]],
                    metric,
                    seed,
                )
                rhos.append(c["spearman"])
                ov8.append(c["top8_overlap"])
            lang_c[key] = {"spearman": rhos, "top8_overlap": ov8}
        m["sinhala_vs_tamil"] = lang_c

        # seed stability
        seed_c = {}
        for key in keys:
            rhos, same8 = [], []
            for (i, p), (j, q2) in itertools.combinations(enumerate(profiles), 2):
                x, y = p[(key, metric)]["combined"], q2[(key, metric)]["combined"]
                c = pair("seed_vs_seed", f"seed{i}", f"seed{j}", x, y, metric, f"{i}-{j}")
                rhos.append(c["spearman"])
                same8.append(top(x, 8) == top(y, 8))
            if not rhos:
                continue
            seed_c[key] = {
                "spearman_min": min(rhos),
                "spearman_max": max(rhos),
                "top8_identical_pairs": int(sum(same8)),
                "pairs": len(same8),
            }
        m["seed_stability"] = seed_c

        # precision
        if fp32_dir is not None:
            f = load_profile(fp32_dir)
            prec = {}
            for key in keys:
                x, y = profiles[0][(key, metric)]["combined"], f[(key, metric)]["combined"]
                c = pair("bf16_vs_fp32", "bf16 seed0", "fp32 seed0", x, y, metric, 0)
                prec[key] = {
                    "spearman": c["spearman"],
                    "top8_overlap": c["top8_overlap"],
                    "top8_fp32": layers1(top(y, 8)),
                }
            m["bf16_vs_fp32"] = prec
        out[metric] = m

    share = np.mean(
        [np.mean(list(p["ffn_sumsq_share"].values()), axis=0) for p in profiles], axis=0
    )
    report["ffn_share_of_layer_sumsq"] = {
        "per_layer": share.tolist(),
        "min": float(share.min()),
        "max": float(share.max()),
        "weights_share": 8388608 / 12582912,
    }
    report["metrics"] = out
    return report, layer_rows, pair_rows, profiles


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--xlsr", nargs="+", type=Path, required=True, help="six-matrix profiles, one per seed"
    )
    ap.add_argument("--wavlm", nargs="+", type=Path, required=True)
    ap.add_argument("--xlsr-fp32", type=Path)
    ap.add_argument("--wavlm-fp32", type=Path)
    ap.add_argument("--out", type=Path, default=Path("reports/grad-profile/ffn-profiles"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    reports, layer_rows, pair_rows, all_profiles = {}, [], [], {}
    for model, dirs, fp32 in [
        ("xlsr", args.xlsr, args.xlsr_fp32),
        ("wavlm", args.wavlm, args.wavlm_fp32),
    ]:
        r, lr, pr, profiles = analyse(model, dirs, fp32)
        reports[model], all_profiles[model] = r, profiles
        layer_rows += lr
        pair_rows += pr

    # 3. XLS-R against WavLM, per profile (seed means)
    cross = {}
    for metric in scoring.METRICS:
        cross[metric] = {}
        for key in list(PROFILES) + [EQUAL_MIX]:
            x = mean_over_seeds(all_profiles["xlsr"], (key, metric), "combined")
            y = mean_over_seeds(all_profiles["wavlm"], (key, metric), "combined")
            c = compare(x, y)
            cross[metric][key] = {k: v for k, v in c.items() if k != "top_chance"}
            pair_rows.append(
                {
                    "model": "both",
                    "question": "3_xlsr_vs_wavlm",
                    "metric": metric,
                    "seed": "mean",
                    "a": f"xlsr {key}",
                    "b": f"wavlm {key}",
                    **cross[metric][key],
                }
            )
    reports["xlsr_vs_wavlm"] = cross

    write_csv(args.out / "layer_profiles.csv", layer_rows)
    write_csv(args.out / "comparisons.csv", pair_rows)
    with open(args.out / "report.json", "w") as f:
        json.dump(reports, f, indent=2)
    plot(args.out / "ffn_vs_attention.png", all_profiles)
    print(
        f"Wrote {args.out}/: layer_profiles.csv, comparisons.csv, report.json, ffn_vs_attention.png"
    )


if __name__ == "__main__":
    main()
