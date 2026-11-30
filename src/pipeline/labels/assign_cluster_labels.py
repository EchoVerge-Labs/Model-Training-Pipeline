"""Assign k-means cluster ids to every training cut's layer features -- the
masked-prediction targets pipeline.training.masked_prediction reads via pretrain.labels_path.

Usage:
  python -m pipeline.labels.assign_cluster_labels --config params-mhubert147.yaml
"""

import argparse
import gzip
import json
from pathlib import Path

import joblib

from pipeline.common.data_check import check_kmeans_fit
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


def assign_cut(cut, km, extract) -> list[int]:
    """Nearest-centroid cluster id per frame, from extract(waveform) -> (T', D)."""
    feats = extract(load_waveform(cut))
    if len(feats) == 0:
        return []
    return km.predict(feats).astype(int).tolist()


def write_labels_provenance(
    labels_path: Path, counts: dict, shards: dict, kmeans: dict, settings: dict
) -> dict:
    """Record next to the labels which shards they label and which k-means made them
    (with the shards that k-means was fitted on), so training can check all three."""
    record = {
        "labels": {"path": str(labels_path), "sha256": sha256_file(labels_path), **counts},
        "shards": shards,
        "kmeans": {
            "path": kmeans["kmeans"]["path"],
            "sha256": kmeans["kmeans"]["sha256"],
            "fitted_on": kmeans["fitted_on"],
        },
        **settings,
        "code": code_version(),
        "made_at": utc_now(),
    }
    sidecar(labels_path).write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    args = parser.parse_args()

    params = Params.from_yaml(args.config, variants_arg(args.variant), args.tag)
    cfg = params.cluster

    shards = shard_identity(params.shard.output_dir)
    kmeans = read_kmeans_provenance(cfg.kmeans_output)
    check_kmeans_fit(params, kmeans, shards["cuts_sha256"])  # before the GPU pass
    km = joblib.load(cfg.kmeans_output)
    device = get_device()
    model = load_feature_model(params.pretrain.base_model, cfg.layer, device)
    normalize = base_normalizes(params.pretrain.base_model)

    def extract(waveform):
        return layer_features(model, waveform, normalize, device)

    cuts = load_shar_cuts(params.shard.output_dir)
    print(f"Assigning cluster labels to every cut in {params.shard.output_dir}")

    out_path = Path(cfg.labels_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")  # never leave a half-written file
    n_written = n_empty = 0
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        for cut in cuts:
            labels = assign_cut(cut, km, extract)
            if not labels:
                n_empty += 1
                continue
            f.write(json.dumps({"id": cut.id, "labels": labels}) + "\n")
            n_written += 1
            if n_written % 1000 == 0:
                print(f"  {n_written} cuts labelled")
    tmp_path.replace(out_path)
    write_labels_provenance(
        out_path,
        {"cuts": n_written, "empty_cuts": n_empty},
        shards,
        kmeans,
        {"base_model": params.pretrain.base_model, "layer": cfg.layer},
    )

    if n_empty:
        print(f"WARNING: {n_empty} cuts produced no frames and were skipped")
    print(f"Wrote labels for {n_written} cuts to {out_path}")


if __name__ == "__main__":
    main()
