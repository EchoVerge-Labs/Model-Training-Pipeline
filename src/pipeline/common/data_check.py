"""Refuse to train on data other than the data the run's config names.

A data id such as si-ta-200h is only a name: two different selections have shared it, and
runs trained on one while their records described the other. Before update 0 this checks,
from the provenance records the data stages write (pipeline.common.provenance), that

  - the shards were made from the manifest now in data/manifests/<data id>/,
  - the shard folder holds exactly the files that were written, unchanged,
  - (HuBERT family) the labels were made for these shards, with the k-means model now on
    disk, and that k-means was fitted on the selection the config names
    (cluster.kmeans_data, by default the run's own data).

It returns the data's identity as tags for the run's DagsHub record.
"""

import json
from pathlib import Path

from pipeline.common.provenance import read_kmeans_provenance, read_provenance, sha256_file
from pipeline.common.schema import Params


def _refuse(problem: str, fix: str) -> None:
    raise SystemExit(f"Refusing to use this data: {problem}. {fix}")


def check_shards(shar_dir: str | Path, manifest: str | Path) -> dict:
    """The shards' provenance record, after checking it against the manifest and the folder."""
    prov = read_provenance(shar_dir)
    if prov is None:
        _refuse(
            f"{shar_dir} has no provenance record, so nothing shows which manifest it was "
            f"made from",
            "Re-run `make shard`.",
        )
    if not Path(manifest).is_file():
        _refuse(f"the manifest {manifest} does not exist", "Run `make select` (or restore it).")
    manifest_sha = sha256_file(manifest)
    if prov["manifest"]["sha256"] != manifest_sha:
        _refuse(
            f"{shar_dir} was made from a different manifest than {manifest} "
            f"(sha256 {prov['manifest']['sha256'][:12]} vs {manifest_sha[:12]})",
            "Re-run `make shard` for this selection, or train with the data id the shards "
            "belong to.",
        )
    expected = prov["shards"]["files"]
    found = {p.name for p in Path(shar_dir).iterdir()}
    if found != set(expected):
        extra, missing = sorted(found - set(expected)), sorted(set(expected) - found)
        _refuse(
            f"{shar_dir} does not hold the files it was written with "
            f"(extra: {extra[:5]}, missing: {missing[:5]})",
            "Re-run `make shard`.",
        )
    # Every file's size (the audio tars are too big to hash at every start), and the
    # sha256 of the small cuts.* files, which say what the tars hold.
    for name, entry in expected.items():
        path = Path(shar_dir) / name
        if path.stat().st_size != entry["bytes"] or (
            "sha256" in entry and sha256_file(path) != entry["sha256"]
        ):
            _refuse(f"{shar_dir}/{name} changed after it was written", "Re-run `make shard`.")
    return prov


def check_labels(params: Params, shards: dict) -> dict:
    """The labels' provenance record, after checking it against the shards and the k-means."""
    labels_path = params.pretrain.labels_path
    kmeans_path = params.cluster.kmeans_output
    record = read_provenance(labels_path)
    if record is None:
        _refuse(
            f"{labels_path} has no provenance record, so nothing shows which shards and "
            f"k-means it was made from",
            "Re-run `make labels`.",
        )
    if sha256_file(labels_path) != record["labels"]["sha256"]:
        _refuse(f"{labels_path} changed after it was written", "Re-run `make labels`.")
    if record["shards"]["cuts_sha256"] != shards["shards"]["cuts_sha256"]:
        _refuse(
            f"{labels_path} labels other shards than {params.shard.output_dir}",
            "Re-run `make labels` after the last `make shard`.",
        )
    kmeans = read_kmeans_provenance(kmeans_path)
    if record["kmeans"]["sha256"] != kmeans["kmeans"]["sha256"]:
        _refuse(
            f"{labels_path} was made with another k-means model than {kmeans_path}",
            "Re-run `make labels`.",
        )
    check_kmeans_fit(params, kmeans, shards["shards"]["cuts_sha256"])
    return record


def check_kmeans_fit(params: Params, kmeans: dict, cuts_sha256: str) -> None:
    """The k-means model was fitted on the selection the config names (cluster.kmeans_data,
    by default the run's own data) and, when that is the run's own data, on these shards."""
    path = kmeans["kmeans"]["path"]
    fitted_on = kmeans["fitted_on"]
    if fitted_on.get("data_id") != params.kmeans_data_id:
        _refuse(
            f"{path} was fitted on {fitted_on.get('data_id')}, but the config says "
            f"{params.kmeans_data_id}",
            "Refit it with `make fit-kmeans FORCE=1`.",
        )
    if params.kmeans_data_id == params.data_id and fitted_on["cuts_sha256"] != cuts_sha256:
        _refuse(
            f"{path} was fitted on an older set of {params.data_id} shards",
            "Refit it with `make fit-kmeans FORCE=1`, then re-run `make labels`.",
        )


def check_training_data(params: Params) -> dict:
    """Check the run's data (see the module docstring) and return it as DagsHub tags."""
    manifest = Path(params.select.manifest_dir) / "train.jsonl"
    shards = check_shards(params.shard.output_dir, manifest)
    tags = {
        "data.id": params.data_id,
        "data.manifest_sha256": shards["manifest"]["sha256"],
        "data.cuts_sha256": shards["shards"]["cuts_sha256"],
        "data.cuts": str(shards["shards"]["cuts"]),
        "data.hours": str(shards["shards"]["hours"]),
        "data.hours_by_language": json.dumps(shards["shards"]["hours_by_language"]),
    }
    if params.cluster is not None:
        labels = check_labels(params, shards)
        tags.update(
            {
                "data.labels_sha256": labels["labels"]["sha256"],
                "data.kmeans_sha256": labels["kmeans"]["sha256"],
                "data.kmeans_fitted_on": labels["kmeans"]["fitted_on"]["data_id"],
            }
        )
    return tags
