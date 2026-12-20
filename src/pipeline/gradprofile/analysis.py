"""From per-batch gradient statistics to profiles, rankings, selections and their files.

The profiler writes every batch's raw sums to batch_gradients.csv (and the batch's own
statistics to batches.csv). Everything else -- the language profiles, the bilingual
profile, rankings, top-K selections, ranking stability and the plots -- is computed from
those two files by `analyze`, so a different K, metric or subset of the profiled
projections needs no new gradients (pipeline.gradprofile.select).

Files written by `write_outputs` (into one folder):
  layer_scores.csv        one row per (profile, layer): raw and normalised scores of every
                          metric, rank by the primary metric, selected_top<K> flags
  projection_scores.csv   one row per (language, layer, projection): per-matrix scores
  layer_selection.json    rankings and top-K selections, zero-based and 1-based, with the
                          module names and the PEFT arguments for the primary profile
  stability.csv           Spearman rho and top-K overlap of the ranking from the first n
                          batches against all batches, and odd vs even batches
  scores_<profile>.png    the layer-wise scores of each profile, top-K highlighted
  profiles.png            the normalised profiles side by side
  stability.png           Spearman rho against the number of batches
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.gradprofile import scoring

COMBINED = "combined"
INDEX_CONVENTION = (
    "layer_index is zero-based (0..L-1): the index into <backbone>.encoder.layers, and what "
    "HF PEFT's LoraConfig(layers_to_transform=...) expects. layer_number = layer_index + 1 "
    "(1..L) is for people and papers."
)
# Profile colours follow the profile in every figure (dataviz reference palette, slots 1-3,
# validated all-pairs in light mode); unselected layers are neutral gray.
COLORS = {"sinhala": "#257de0", "tamil": "#f47230", COMBINED: "#00b894"}
GRAY, TEXT, TEXT_2, GRID = "#c4c4c4", "#191919", "#666666", "#e6e6e6"

BATCH_GRADIENTS = "batch_gradients.csv"
BATCHES = "batches.csv"
GRAD_FIELDS = [
    "language",
    "batch",
    "layer_index",
    "layer_number",
    "projection",
    "status",
    "numel",
    "sumsq",
    "abs_wg_sum",
]


@dataclass
class LanguageGrads:
    """One language's collected statistics: arrays (batches, layers, projections)."""

    sumsq: np.ndarray
    abs_wg: np.ndarray
    numel: np.ndarray  # (layers, projections)
    used: np.ndarray  # (batches,) bool: the batch's gradients count


@dataclass
class RawProfile:
    projections: list[str]
    num_layers: int
    languages: dict[str, LanguageGrads]

    def batch_scores(self, language: str, metric: str, projections: list[str]) -> np.ndarray:
        """(used batches, layers) per-batch layer scores over `projections`."""
        g = self.languages[language]
        cols = [self.projections.index(p) for p in projections]
        numel = np.broadcast_to(g.numel, g.sumsq.shape)
        scores = scoring.layer_scores(g.sumsq, g.abs_wg, numel, metric, cols)
        return scores[g.used]

    def projection_scores(self, language: str, metric: str) -> np.ndarray:
        """(layers, projections) mean per-matrix score over used batches."""
        g = self.languages[language]
        per = np.stack(
            [
                scoring.layer_scores(
                    g.sumsq[..., [j]],
                    g.abs_wg[..., [j]],
                    np.broadcast_to(g.numel[:, [j]], g.sumsq[..., [j]].shape),
                    metric,
                )
                for j in range(len(self.projections))
            ],
            axis=-1,
        )
        return per[g.used].mean(axis=0)


def write_batch_gradients(path: Path, language: str, index: int, grads, projections) -> None:
    """Append one batch's BatchGrads to batch_gradients.csv (header on first write)."""
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(GRAD_FIELDS)
        for layer in range(grads.sumsq.shape[0]):
            for j, proj in enumerate(projections):
                w.writerow(
                    [
                        language,
                        index,
                        layer,
                        layer + 1,
                        proj,
                        grads.status[layer, j],
                        int(grads.numel[layer, j]),
                        repr(float(grads.sumsq[layer, j])),
                        repr(float(grads.abs_wg[layer, j])),
                    ]
                )


def load_raw(folder: Path) -> RawProfile:
    """The RawProfile a profiler run wrote (batch_gradients.csv + batches.csv)."""
    folder = Path(folder)
    with open(folder / BATCHES) as f:
        batches = list(csv.DictReader(f))
    with open(folder / BATCH_GRADIENTS) as f:
        rows = list(csv.DictReader(f))
    projections = list(dict.fromkeys(r["projection"] for r in rows))
    num_layers = max(int(r["layer_index"]) for r in rows) + 1
    languages = {}
    for lang in dict.fromkeys(r["language"] for r in rows):
        lang_rows = [r for r in rows if r["language"] == lang]
        n = max(int(r["batch"]) for r in lang_rows) + 1
        shape = (n, num_layers, len(projections))
        sumsq, abs_wg = np.full(shape, np.nan), np.full(shape, np.nan)
        numel = np.zeros((num_layers, len(projections)), dtype=np.int64)
        for r in lang_rows:
            b, i, j = int(r["batch"]), int(r["layer_index"]), projections.index(r["projection"])
            sumsq[b, i, j], abs_wg[b, i, j] = float(r["sumsq"]), float(r["abs_wg_sum"])
            numel[i, j] = int(r["numel"])
        used = np.zeros(n, dtype=bool)
        for r in batches:
            if r["language"] == lang and int(r["batch"]) < n:
                used[int(r["batch"])] = r["used"] == "True"
        languages[lang] = LanguageGrads(sumsq, abs_wg, numel, used)
    return RawProfile(projections, num_layers, languages)


def _profiles(raw, languages, metrics, projections, first_n=None, take=None) -> dict:
    """{profile: {metric: normalised (L,)}} from all used batches, the first n, or the used
    batches picked by `take` (a slice)."""
    out = {}
    for lang in languages:
        out[lang] = {}
        for m in metrics:
            s = raw.batch_scores(lang, m, projections)
            s = s[:first_n] if first_n is not None else (s[take] if take is not None else s)
            out[lang][m] = scoring.normalize(s.mean(axis=0))
    if len(languages) > 1:
        out[COMBINED] = {
            m: scoring.combine({lang: out[lang][m] for lang in languages}) for m in metrics
        }
    return out


def analyze(raw: RawProfile, metrics: list[str], projections: list[str], top_ks: list[int]) -> dict:
    """Profiles, rankings, selections and ranking stability. The first metric ranks."""
    languages = list(raw.languages)
    primary = metrics[0]
    L = raw.num_layers
    bad = [k for k in top_ks if not 1 <= k <= L]
    if bad:
        raise ValueError(f"top-k {bad} outside 1..{L} layers")
    for lang in languages:
        if not raw.languages[lang].used.any():
            raise ValueError(f"{lang}: no batch with usable gradients")

    profiles = {}
    for lang in languages:
        p = {"used_batches": int(raw.languages[lang].used.sum())}
        for m in metrics:
            s = raw.batch_scores(lang, m, projections)
            p[m] = s.mean(axis=0)
            p[f"{m}_std"] = s.std(axis=0, ddof=1) if len(s) > 1 else np.zeros(L)
            p[f"{m}_normalized"] = scoring.normalize(p[m])
        profiles[lang] = p
    if len(languages) > 1:
        profiles[COMBINED] = {
            f"{m}_normalized": scoring.combine(
                {lang: profiles[lang][f"{m}_normalized"] for lang in languages}
            )
            for m in metrics
        }
    primary_profile = COMBINED if len(languages) > 1 else languages[0]

    for p in profiles.values():
        key = p[f"{primary}_normalized"]
        p["ranking"] = scoring.ranking(key)
        p["rank"] = scoring.ranks(key)
        p["top_k"] = {k: scoring.top_k(key, k) for k in top_ks}

    # Ranking stability: the first n used batches (n = 1, 2, 4, ...) and odd vs even batches
    # against all of them. For the combined profile, n batches of each language.
    n_all = min(int(raw.languages[lang].used.sum()) for lang in languages)
    full = _profiles(raw, languages, [primary], projections, first_n=n_all)
    stability = []
    for n in scoring.prefix_sizes(n_all)[:-1]:  # the last size is n_all itself (rho = 1)
        part = _profiles(raw, languages, [primary], projections, first_n=n)
        stability += _stability_rows(part, full, primary, f"first {n}", n, top_ks)
    if n_all >= 2:
        odd = _profiles(raw, languages, [primary], projections, take=slice(1, n_all, 2))
        even = _profiles(raw, languages, [primary], projections, take=slice(0, n_all, 2))
        stability += _stability_rows(odd, even, primary, "odd vs even", n_all // 2, top_ks)

    cross = {}
    if len(languages) > 1:
        a, b = languages[:2]
        cross = {
            m: scoring.spearman(profiles[a][f"{m}_normalized"], profiles[b][f"{m}_normalized"])
            for m in metrics
        }
    return {
        "languages": languages,
        "metrics": metrics,
        "primary_metric": primary,
        "primary_profile": primary_profile,
        "projections": projections,
        "num_layers": L,
        "top_k": top_ks,
        "profiles": profiles,
        "stability": stability,
        "cross_language_spearman": cross,
        "projection_scores": {
            lang: {m: raw.projection_scores(lang, m) for m in metrics} for lang in languages
        },
        "collected_projections": raw.projections,
    }


def _stability_rows(part, reference, metric, comparison, n, top_ks) -> list[dict]:
    rows = []
    for name in reference:
        a, b = part[name][metric], reference[name][metric]
        row = {
            "profile": name,
            "comparison": comparison,
            "batches": n,
            "spearman": scoring.spearman(a, b),
        }
        for k in top_ks:
            row[f"top{k}_overlap"] = scoring.overlap(scoring.top_k(a, k), scoring.top_k(b, k))
        rows.append(row)
    return rows


# ── files ────────────────────────────────────────────────────────────────────


def _fmt(x) -> str:
    return "" if x is None else f"{float(x):.8g}"


def write_outputs(out: Path, result: dict, module_names: dict | None, plots: bool = True) -> list:
    """Every analysis file of `result` into `out`; returns their paths."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    L, metrics, top_ks = result["num_layers"], result["metrics"], result["top_k"]
    written = []

    path = out / "layer_scores.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        cols = []
        for m in metrics:
            cols += [m, f"{m}_std", f"{m}_normalized"]
        w.writerow(
            ["profile", "layer_index", "layer_number", *cols, "rank"]
            + [f"selected_top{k}" for k in top_ks]
        )
        for name, p in result["profiles"].items():
            for i in range(L):
                vals = []
                for m in metrics:
                    raw_vals = (p[m][i], p[f"{m}_std"][i]) if m in p else (None, None)
                    vals += [_fmt(raw_vals[0]), _fmt(raw_vals[1]), _fmt(p[f"{m}_normalized"][i])]
                w.writerow(
                    [name, i, i + 1, *vals, int(p["rank"][i])]
                    + [int(i in p["top_k"][k]) for k in top_ks]
                )
    written.append(path)

    path = out / "projection_scores.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["language", "layer_index", "layer_number", "projection", *metrics])
        for lang, by_metric in result["projection_scores"].items():
            for i in range(L):
                for j, proj in enumerate(result["collected_projections"]):
                    w.writerow([lang, i, i + 1, proj, *(_fmt(by_metric[m][i, j]) for m in metrics)])
    written.append(path)

    path = out / "stability.csv"
    with open(path, "w", newline="") as f:
        keys = ["profile", "comparison", "batches", "spearman"] + [
            f"top{k}_overlap" for k in top_ks
        ]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in result["stability"]:
            w.writerow({k: (_fmt(v) if isinstance(v, float) else v) for k, v in row.items()})
    written.append(path)

    path = out / "layer_selection.json"
    path.write_text(json.dumps(selection_record(result, module_names), indent=2) + "\n")
    written.append(path)

    if plots:
        written += plot_all(out, result)
    return written


def selection_record(result: dict, module_names: dict | None) -> dict:
    """layer_selection.json: what a PEFT experiment reads to place its adapters."""
    primary, metric = result["primary_profile"], result["primary_metric"]
    profiles = {}
    for name, p in result["profiles"].items():
        profiles[name] = {
            "ranking": {
                "layer_index": [int(i) for i in p["ranking"]],
                "layer_number": [int(i) + 1 for i in p["ranking"]],
            },
            f"{metric}_normalized": [round(float(x), 8) for x in p[f"{metric}_normalized"]],
            "top_k": {
                str(k): {
                    "layer_index": sel,
                    "layer_number": [i + 1 for i in sel],
                    "score_share": round(float(p[f"{metric}_normalized"][sel].sum()), 6),
                }
                for k, sel in p["top_k"].items()
            },
        }
    selection = {}
    for k, sel in result["profiles"][primary]["top_k"].items():
        entry = {"layer_index": sel, "layer_number": [i + 1 for i in sel]}
        if module_names:
            entry["module_names"] = [
                module_names[str(i)][proj] for i in sel for proj in result["projections"]
            ]
        entry["peft"] = {"target_modules": result["projections"], "layers_to_transform": sel}
        selection[str(k)] = entry
    stab = [
        r
        for r in result["stability"]
        if r["profile"] == primary and r["comparison"].startswith("first")
    ]
    split = [
        r
        for r in result["stability"]
        if r["profile"] == primary and r["comparison"] == "odd vs even"
    ]
    return {
        "index_convention": INDEX_CONVENTION,
        "num_layers": result["num_layers"],
        "targets": result["projections"],
        "metric": metric,
        "primary_profile": primary,
        "selection": selection,
        "profiles": profiles,
        "cross_language_spearman": {
            m: round(v, 6) for m, v in result["cross_language_spearman"].items()
        },
        "stability": {
            "spearman_first_n_vs_all": {str(r["batches"]): round(r["spearman"], 6) for r in stab},
            "spearman_odd_vs_even": round(split[0]["spearman"], 6) if split else None,
        },
    }


# ── plots ────────────────────────────────────────────────────────────────────


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_all(out: Path, result: dict) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except ImportError:
        print("WARNING: matplotlib is not installed; skipping the plots")
        return []

    L, metric, ks = result["num_layers"], result["primary_metric"], result["top_k"]
    k = ks[len(ks) // 2]  # the middle K is highlighted (8 of 4, 8, 12)
    x = np.arange(1, L + 1)
    label = {"rms": "RMS gradient", "taylor": "mean |w·g|"}[metric]
    targets = "+".join(result["projections"])
    paths = []

    for name, p in result["profiles"].items():
        fig, ax = plt.subplots(figsize=(10, 3.8))
        raw = metric in p  # a language: raw score with batch std; combined: normalised only
        values = p[metric] if raw else p[f"{metric}_normalized"]
        selected = set(p["top_k"][k])
        colors = [COLORS[name] if i in selected else GRAY for i in range(L)]
        ax.bar(x, values, width=0.62, color=colors, edgecolor="white", linewidth=1)
        if raw and p["used_batches"] > 1:
            ax.errorbar(
                x,
                values,
                yerr=p[f"{metric}_std"],
                fmt="none",
                ecolor=TEXT_2,
                elinewidth=0.8,
                capsize=0,
            )
        for i in p["ranking"][:3]:
            ax.annotate(
                f"#{int(p['rank'][i])}",
                # above the error bar's whisker, not inside it
                (i + 1, values[i] + (p[f"{metric}_std"][i] if raw else 0.0)),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=7,
                color=TEXT,
            )
        ax.set_ylim(top=ax.get_ylim()[1] * 1.08)  # headroom for the rank labels
        ax.set_xticks(x)
        ax.set_xlim(0.3, L + 0.7)
        ax.set_xlabel(
            "transformer layer number (1-24; zero-based index = number - 1)",
            color=TEXT_2,
            fontsize=8,
        )
        ax.set_ylabel(label if raw else f"normalised {label} (share)", color=TEXT_2, fontsize=8)
        what = (
            f"{name}: {label} of {targets}, mean ± sd over {p['used_batches']} batches"
            if raw
            else f"combined: mean of the normalised Sinhala and Tamil {label} profiles ({targets})"
        )
        ax.set_title(what, color=TEXT, fontsize=10, loc="left")
        ax.legend(
            handles=[
                Patch(color=COLORS[name], label=f"top-{k} selected"),
                Patch(color=GRAY, label="not selected"),
            ],
            frameon=False,
            fontsize=8,
            loc="upper right",
            labelcolor=TEXT,
        )
        _style(ax)
        fig.tight_layout()
        path = out / f"scores_{name}.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    for name, p in result["profiles"].items():
        y = p[f"{metric}_normalized"]
        ax.plot(x, y, color=COLORS[name], linewidth=2, marker="o", markersize=4, label=name)
    ax.axhline(1 / L, color=TEXT_2, linewidth=1.2, linestyle=(0, (6, 4)))
    ax.annotate(
        f"uniform 1/{L}", (L + 0.4, 1 / L), fontsize=7, color=TEXT_2, va="bottom", ha="right"
    )
    ax.set_xticks(x)
    ax.set_xlabel("transformer layer number (1-24)", color=TEXT_2, fontsize=8)
    ax.set_ylabel(f"share of total {label}", color=TEXT_2, fontsize=8)
    ax.set_title(f"Normalised {label} profiles ({targets})", color=TEXT, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _style(ax)
    fig.tight_layout()
    path = out / "profiles.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(path)

    rows = [r for r in result["stability"] if r["comparison"].startswith("first")]
    if rows:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for name in result["profiles"]:
            pts = [r for r in rows if r["profile"] == name]
            ax.plot(
                [r["batches"] for r in pts],
                [r["spearman"] for r in pts],
                color=COLORS[name],
                linewidth=2,
                marker="o",
                markersize=5,
                label=name,
            )
        ax.set_xscale("log", base=2)
        ax.set_ylim(min(0.0, min(r["spearman"] for r in rows) - 0.05), 1.02)
        ax.set_xlabel("batches per language used for the ranking", color=TEXT_2, fontsize=8)
        ax.set_ylabel("Spearman ρ vs all batches", color=TEXT_2, fontsize=8)
        ax.set_title("Ranking stability", color=TEXT, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
        _style(ax)
        fig.tight_layout()
        path = out / "stability.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(path)
    return paths
