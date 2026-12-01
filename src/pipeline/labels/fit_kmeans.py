"""Fit k-means on layer features of the pretrained model, sampled from the
training set -- the cluster centroids that define WavLM's masked-prediction
targets (see pipeline.labels.layer_features).

Usage:
  python -m pipeline.labels.fit_kmeans --config params-mhubert147.yaml
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from pipeline.common.device import get_device
from pipeline.common.provenance import (
    code_version,
    read_kmeans_provenance,
    sha256_file,
    shard_identity,
    sidecar,
    utc_now,
)
from pipeline.common.schema import Params, add_run_args, variants_arg
from pipeline.labels.layer_features import (
    base_normalizes,
    layer_features,
    load_feature_model,
    load_shar_cuts,
    load_waveform,
)

FRAMES_PER_SECOND = 50  # WavLMModel's CNN stride: 320 samples at 16 kHz


def collect_frames(
    cuts, extract, sample_hours: float, max_frames: int, seed: int
) -> tuple[np.ndarray, int, float]:
    """Streams cuts until sample_hours of audio, features of each via
    extract(waveform) -> (T', D), randomly thinned so about max_frames survive
    (fairseq HuBERT clusters a sample of frames, not all of them). Returns
    (features, n_cuts, hours). `cuts` should already be in random order."""
    rng = np.random.default_rng(seed)
    budget = sample_hours * 3600
    keep_fraction = min(1.0, max_frames / (budget * FRAMES_PER_SECOND))
    frames, n_cuts, seconds = [], 0, 0.0
    for cut in cuts:
        if seconds >= budget:
            break
        feats = extract(load_waveform(cut))
        n_keep = min(len(feats), max(1, round(len(feats) * keep_fraction)))
        frames.append(feats[rng.choice(len(feats), size=n_keep, replace=False)])
        n_cuts += 1
        seconds += cut.duration
    if not frames:
        raise RuntimeError("no frames collected -- is the Shar directory empty?")
    features = np.concatenate(frames, axis=0)
    if len(features) > max_frames:
        features = features[rng.choice(len(features), size=max_frames, replace=False)]
    return features, n_cuts, seconds / 3600


def fit_kmeans(features: np.ndarray, num_clusters: int, seed: int) -> MiniBatchKMeans:
    """Same settings as fairseq's HuBERT learn_kmeans.py."""
    km = MiniBatchKMeans(
        n_clusters=num_clusters,
        init="k-means++",
        batch_size=10000,
        n_init=20,
        max_no_improvement=100,
        reassignment_ratio=0.0,
        random_state=seed,
    )
    return km.fit(features)


def write_kmeans_provenance(kmeans_path: Path, fitted_on: dict, settings: dict) -> dict:
    """Record next to the k-means model which shards it was fitted on and its own sha256,
    so labels made with it (and the runs trained on them) can show both."""
    record = {
        "kmeans": {"path": str(kmeans_path), "sha256": sha256_file(kmeans_path)},
        "fitted_on": fitted_on,
        **settings,
        "code": code_version(),
        "made_at": utc_now(),
    }
    sidecar(kmeans_path).write_text(json.dumps(record, indent=2) + "\n")
    return record


def kmeans_up_to_date(kmeans_path: Path, shar_dir: str, data_id: str, settings: dict) -> bool:
    """True if the k-means model's record shows it was fitted on the current shards of
    `data_id` with these settings, so fitting again would only reproduce it."""
    try:
        record = read_kmeans_provenance(kmeans_path)
        shards = shard_identity(shar_dir)
    except SystemExit:
        return False
    fitted_on = record["fitted_on"]
    return (
        fitted_on.get("data_id") == data_id
        and fitted_on.get("cuts_sha256") == shards["cuts_sha256"]
        and all(record.get(key) == value for key, value in settings.items())
    )


def main():
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    parser.add_argument("--force", action="store_true", help="overwrite an existing k-means model")
    args = parser.parse_args()

    params = Params.from_yaml(args.config, variants_arg(args.variant), args.tag)
    cfg = params.cluster
    out_path = Path(cfg.kmeans_output)
    shar_dir = f"data/shars/{params.kmeans_data_id}"
    settings = {
        "base_model": params.pretrain.base_model,
        "layer": cfg.layer,
        "num_clusters": cfg.num_clusters,
        "seed": cfg.seed,
    }
    if out_path.exists() and not args.force:
        if kmeans_up_to_date(out_path, shar_dir, params.kmeans_data_id, settings):
            print(f"{out_path} is up to date with {shar_dir}; nothing to do (FORCE=1 refits)")
            return
        raise SystemExit(
            f"{out_path} already exists (k-means on {params.kmeans_data_id}) but its record does "
            f"not show it was fitted on the current {shar_dir} with these settings; every run "
            f"on that data uses it. Pass --force (make fit-kmeans FORCE=1) to refit it, then "
            f"re-run `make labels`."
        )
    fitted_on = shard_identity(shar_dir)  # before the feature pass, which takes a while
    print(f"Fitting {out_path} on {shar_dir}")
    device = get_device()

    cuts = load_shar_cuts(shar_dir, shuffle=True, seed=cfg.seed)
    model = load_feature_model(params.pretrain.base_model, cfg.layer, device)
    normalize = base_normalizes(params.pretrain.base_model)
    features, n_cuts, sampled_hours = collect_frames(
        cuts,
        lambda w: layer_features(model, w, normalize, device),
        cfg.sample_hours,
        cfg.max_frames,
        cfg.seed,
    )
    model = None  # free the feature model (GPU memory) before k-means
    print(
        f"Read {n_cuts} cuts ({sampled_hours:.1f}h) -> {features.shape[0]} frames of "
        f"layer {cfg.layer}, dim={features.shape[1]}"
    )

    km = fit_kmeans(features, cfg.num_clusters, cfg.seed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(km, out_path)
    print(f"Saved k-means model to {out_path}")
    provenance = write_kmeans_provenance(out_path, fitted_on, settings)

    _, counts = np.unique(km.labels_, return_counts=True)
    stats = {
        "layer": cfg.layer,
        "num_clusters": cfg.num_clusters,
        "frames_used": int(features.shape[0]),
        "sampled_cuts": n_cuts,
        "sampled_hours": round(sampled_hours, 2),
        "inertia": float(km.inertia_),
        "cluster_usage_min": int(counts.min()) if len(counts) else 0,
        "cluster_usage_max": int(counts.max()) if len(counts) else 0,
        "clusters_used": len(counts),
        "kmeans_sha256": provenance["kmeans"]["sha256"],
        "fitted_on": fitted_on,
    }
    reports_path = params.kmeans_stats_path
    reports_path.parent.mkdir(parents=True, exist_ok=True)
    with open(reports_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Wrote {reports_path}: {stats}")


if __name__ == "__main__":
    main()
