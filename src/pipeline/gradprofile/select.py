"""Re-rank and re-select layers from a finished profile, without new gradients.

Reads the per-batch statistics a profile saved (batch_gradients.csv, batches.csv) and
writes a fresh set of analysis files (layer_scores.csv, layer_selection.json, ...) for other
top-K values, another primary metric, or a subset of the profiled projections.

    python -m pipeline.gradprofile.select reports/grad-profile/<name> --top-k 6,10
    python -m pipeline.gradprofile.select reports/grad-profile/<name> --metric taylor
    python -m pipeline.gradprofile.select reports/grad-profile/<name> --targets v_proj

By default the files go to <profile>/select-<metric>-<targets>-k<K...>/, so the profile's
own analysis is never overwritten.
"""

import argparse
import json
from pathlib import Path

from pipeline.gradprofile import analysis
from pipeline.gradprofile.config import PROJECTION_TOKENS
from pipeline.gradprofile.profile import PROFILE_FILE, log_summary
from pipeline.gradprofile.scoring import METRICS


def reselect(
    profile_dir: Path,
    top_k: list[int] | None = None,
    metric: str | None = None,
    targets: list[str] | None = None,
    out: Path | None = None,
    plots: bool = True,
) -> Path:
    profile_dir = Path(profile_dir)
    meta = json.loads((profile_dir / PROFILE_FILE).read_text())
    cfg = meta["config"]
    raw = analysis.load_raw(profile_dir)
    targets = targets or cfg["targets"]
    not_collected = [t for t in targets if t not in raw.projections]
    if not_collected:
        raise SystemExit(
            f"{not_collected} were not profiled (only {raw.projections}); profile them first"
        )
    targets = [p for p in raw.projections if p in targets]
    metrics = list(cfg["metrics"])
    if metric:
        if metric not in METRICS:
            raise SystemExit(f"--metric must be one of {METRICS}")
        metrics = [metric] + [m for m in metrics if m != metric]
    top_k = sorted(set(top_k or cfg["top_k"]))
    result = analysis.analyze(raw, metrics, targets, top_k)
    if out is None:
        tokens = "".join(PROJECTION_TOKENS[p] for p in targets)
        out = profile_dir / f"select-{metrics[0]}-{tokens}-k{'-'.join(map(str, top_k))}"
    written = analysis.write_outputs(Path(out), result, meta.get("module_names"), plots=plots)
    (Path(out) / "selection_source.json").write_text(
        json.dumps(
            {
                "profile": str(profile_dir),
                "profile_name": meta["name"],
                "metrics": metrics,
                "targets": targets,
                "top_k": top_k,
            },
            indent=2,
        )
        + "\n"
    )
    log_summary(result)
    print(f"Wrote {out}/: {', '.join(p.name for p in written)}")
    return Path(out)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("profile_dir", help="a folder written by pipeline.gradprofile.profile")
    p.add_argument("--top-k", default=None, help="e.g. 4,8,12 (default: the profile's)")
    p.add_argument("--metric", default=None, help="the metric that ranks (rms / taylor)")
    p.add_argument("--targets", default=None, help="a subset of the profiled projections")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    reselect(
        Path(a.profile_dir),
        [int(k) for k in a.top_k.split(",")] if a.top_k else None,
        a.metric,
        [t.strip() for t in a.targets.split(",")] if a.targets else None,
        Path(a.out) if a.out else None,
    )


if __name__ == "__main__":
    main()
