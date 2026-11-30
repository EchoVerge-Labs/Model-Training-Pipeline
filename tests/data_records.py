"""Test data with the provenance records the real data stages write, so the trainers'
pre-training data check (pipeline.common.data_check) runs on it as it does on real data."""

import json
from pathlib import Path

from pipeline.common.provenance import manifest_record, read_kmeans_provenance, shard_identity
from pipeline.data.shard import shard_cuts
from pipeline.labels.assign_cluster_labels import write_labels_provenance
from pipeline.labels.fit_kmeans import write_kmeans_provenance


def shard_with_record(cuts, shars: Path, manifest_dir: Path, data_id: str, shard_size: int):
    """Write a manifest listing the cuts, then shard them with a provenance record of it."""
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_dir / "train.jsonl"
    manifest.write_text(
        "".join(json.dumps({"id": c.id, "duration": c.duration}) + "\n" for c in cuts)
    )
    record = {"data_id": data_id, "manifest": manifest_record(manifest)}
    shard_cuts(cuts, str(shars), shard_size=shard_size, audio_format="flac", record=record)


def record_labels(labels_path: Path, shars: Path, kmeans_path: Path) -> None:
    """Record labels as made from these shards with a (placeholder) k-means fitted on them."""
    shards = shard_identity(shars)
    kmeans_path.write_bytes(b"placeholder k-means model")
    write_kmeans_provenance(kmeans_path, shards, {})
    write_labels_provenance(labels_path, {}, shards, read_kmeans_provenance(kmeans_path), {})
