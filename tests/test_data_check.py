"""The trainers' pre-training data check refuses data other than the config names."""

import json

import pytest

pytest.importorskip("lhotse")

from pipeline.common.data_check import check_training_data
from pipeline.common.provenance import sidecar
from tests.test_train_e2e_hubert import _params, _setup


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base, shars, labels_path = _setup(tmp_path)
    return _params(tmp_path, base, shars, labels_path, max_updates=2), tmp_path


def test_consistent_data_passes_and_is_tagged(run):
    params, _ = run
    tags = check_training_data(params)
    assert tags["data.id"] == "si-1h"
    assert tags["data.cuts"] == "8"
    assert tags["data.kmeans_fitted_on"] == "si-1h"
    assert len(tags["data.manifest_sha256"]) == 64


def test_a_different_manifest_under_the_same_data_id_is_refused(run):
    params, tmp_path = run
    manifest = tmp_path / "manifest" / "train.jsonl"
    manifest.write_text(manifest.read_text() + '{"id": "extra", "duration": 3.0}\n')
    with pytest.raises(SystemExit, match="different manifest"):
        check_training_data(params)


def test_leftover_shards_from_an_older_set_are_refused(run):
    params, tmp_path = run
    (tmp_path / "shars" / "cuts.000099.jsonl.gz").write_bytes(b"left over")
    with pytest.raises(SystemExit, match="does not hold the files it was written with"):
        check_training_data(params)


def test_a_truncated_audio_shard_is_refused(run):
    params, tmp_path = run
    tar = min((tmp_path / "shars").glob("recording.*.tar"))
    tar.write_bytes(tar.read_bytes()[:-512])
    with pytest.raises(SystemExit, match="changed after it was written"):
        check_training_data(params)


def test_labels_made_for_other_shards_are_refused(run):
    params, tmp_path = run
    labels = sidecar(tmp_path / "labels.jsonl.gz")
    record = json.loads(labels.read_text())
    record["shards"]["cuts_sha256"] = "0" * 64
    labels.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="labels other shards"):
        check_training_data(params)


def test_labels_made_with_another_kmeans_are_refused(run):
    """k-means refitted (with its own record) after the labels were made."""
    from pipeline.common.provenance import shard_identity
    from pipeline.labels.fit_kmeans import write_kmeans_provenance

    params, tmp_path = run
    (tmp_path / "km.joblib").write_bytes(b"refitted k-means")
    write_kmeans_provenance(tmp_path / "km.joblib", shard_identity(tmp_path / "shars"), {})
    with pytest.raises(SystemExit, match="another k-means model"):
        check_training_data(params)


def test_a_kmeans_file_replaced_without_refitting_is_refused(run):
    params, tmp_path = run
    (tmp_path / "km.joblib").write_bytes(b"copied over")
    with pytest.raises(SystemExit, match="sha256 differs"):
        check_training_data(params)


def test_kmeans_fitted_on_another_selection_is_refused(run):
    params, tmp_path = run
    km = sidecar(tmp_path / "km.joblib")
    record = json.loads(km.read_text())
    record["fitted_on"]["data_id"] = "si-ta-200h"
    km.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="fitted on si-ta-200h"):
        check_training_data(params)


def test_kmeans_fitted_on_an_older_set_of_the_same_shards_is_refused(run):
    """What `make labels` checks before labelling, and training checks again."""
    from pipeline.common.data_check import check_kmeans_fit
    from pipeline.common.provenance import read_kmeans_provenance, shard_identity

    params, tmp_path = run
    km = sidecar(tmp_path / "km.joblib")
    record = json.loads(km.read_text())
    record["fitted_on"]["cuts_sha256"] = "0" * 64
    km.write_text(json.dumps(record))
    current = shard_identity(tmp_path / "shars")["cuts_sha256"]
    with pytest.raises(SystemExit, match="older set of si-1h shards"):
        check_kmeans_fit(params, read_kmeans_provenance(tmp_path / "km.joblib"), current)
    with pytest.raises(SystemExit, match="older set of si-1h shards"):
        check_training_data(params)


def test_kmeans_and_labels_are_up_to_date_only_for_the_current_shards(run):
    """make fit-kmeans / make labels skip only outputs that would come out the same."""
    from pipeline.common.provenance import read_kmeans_provenance, shard_identity
    from pipeline.labels.assign_cluster_labels import labels_up_to_date
    from pipeline.labels.fit_kmeans import kmeans_up_to_date

    _, tmp_path = run
    shars, km, labels = tmp_path / "shars", tmp_path / "km.joblib", tmp_path / "labels.jsonl.gz"
    assert kmeans_up_to_date(km, str(shars), "si-1h", {})
    assert not kmeans_up_to_date(km, str(shars), "si-ta-200h", {})  # another selection's
    assert not kmeans_up_to_date(km, str(shars), "si-1h", {"layer": 18})  # other settings

    shards, kmeans = shard_identity(shars), read_kmeans_provenance(km)
    assert labels_up_to_date(labels, shards, kmeans, {})
    assert not labels_up_to_date(labels, {**shards, "cuts_sha256": "0" * 64}, kmeans, {})
    labels.write_bytes(labels.read_bytes() + b"\n")  # changed after it was written
    assert not labels_up_to_date(labels, shards, kmeans, {})
