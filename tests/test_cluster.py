"""fit_kmeans / assign_cluster_labels: layer features of a (tiny, random)
HuBERT -> k-means -> per-cut pseudo-labels, on synthetic audio (needs lhotse)."""

import numpy as np
import pytest

pytest.importorskip("lhotse")
import joblib
import soundfile as sf
import torch
from lhotse import CutSet, MonoCut, Recording
from transformers import HubertConfig, HubertModel

from pipeline.data.shard import shard_cuts
from pipeline.labels.assign_cluster_labels import assign_cut
from pipeline.labels.fit_kmeans import collect_frames, fit_kmeans
from pipeline.labels.layer_features import layer_features, load_shar_cuts, truncate_to_layer

TINY_CONFIG = HubertConfig(
    hidden_size=16,
    num_hidden_layers=3,
    num_attention_heads=2,
    intermediate_size=32,
    conv_dim=(16, 16),
    conv_kernel=(10, 3),
    conv_stride=(5, 2),
    do_stable_layer_norm=True,
)
DEVICE = torch.device("cuda")


def _make_shars(tmp_path, seconds_per_clip, record=None):
    """One cut per clip of synthetic audio, sharded like pipeline.data.shard does
    (with a provenance.json when given a `record`)."""
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    cuts = []
    for i, seconds in enumerate(seconds_per_clip):
        path = raw / f"c{i}.wav"
        sf.write(path, (np.random.randn(int(16000 * seconds)) * 0.1).astype("float32"), 16000)
        rec = Recording.from_file(path, recording_id=f"c{i}")
        cuts.append(MonoCut(id=f"c{i}", start=0, duration=rec.duration, channel=0, recording=rec))
    out = tmp_path / "shars"
    if record is not None:
        record = {**record, "manifest": {"sha256": "0" * 64}}
    shard_cuts(CutSet.from_cuts(cuts), str(out), shard_size=4, audio_format="flac", record=record)
    return str(out)


def _feature_model():
    torch.manual_seed(0)
    model = HubertModel(TINY_CONFIG)
    return truncate_to_layer(model, 2).eval().to(DEVICE)


def test_truncate_to_layer_gives_the_raw_output_of_that_layer():
    """For the pre-LN (large) encoder the full model's hidden_states[N] is the
    raw output of layer N; the truncated model must return exactly that, not
    the LayerNorm'd one."""
    torch.manual_seed(0)
    full = HubertModel(TINY_CONFIG).eval().to(DEVICE)
    x = torch.randn(1, 8000, device=DEVICE)
    with torch.no_grad():
        expected = full(x, output_hidden_states=True).hidden_states[2]
        truncated = truncate_to_layer(full, 2)
        got = truncated(x).last_hidden_state
    assert len(truncated.encoder.layers) == 2
    torch.testing.assert_close(got, expected)


def test_layer_features_frame_count_matches_the_training_side_arithmetic():
    model = _feature_model()
    for n_samples in (8000, 16001, 24123):
        feats = layer_features(model, torch.randn(n_samples), True, DEVICE)
        assert feats.shape == (int(model._get_feat_extract_output_lengths(n_samples)), 16)


def test_load_shar_cuts_yields_exactly_the_sharded_ids_with_audio(tmp_path):
    shars = _make_shars(tmp_path, [2.0] * 9)
    cuts = list(load_shar_cuts(shars))
    assert sorted(c.id for c in cuts) == sorted(f"c{i}" for i in range(9))
    assert all(len(c.load_audio()[0]) == 32000 for c in cuts)  # audio comes from the shards
    # shuffled shard order still covers everything once
    shuffled = list(load_shar_cuts(shars, shuffle=True, seed=1))
    assert sorted(c.id for c in shuffled) == sorted(c.id for c in cuts)


def test_fit_and_assign_labels_round_trip(tmp_path):
    shars = _make_shars(tmp_path, [2.0 + 0.1 * i for i in range(9)])
    model = _feature_model()

    def extract(waveform):
        return layer_features(model, waveform, True, DEVICE)

    features, n_cuts, hours = collect_frames(
        load_shar_cuts(shars, shuffle=True, seed=1),
        extract,
        sample_hours=1.0,
        max_frames=10_000,
        seed=1,
    )
    assert n_cuts == 9 and hours == pytest.approx(sum(2.0 + 0.1 * i for i in range(9)) / 3600)
    assert features.shape[1] == TINY_CONFIG.hidden_size

    km = fit_kmeans(features, num_clusters=4, seed=0)
    km_path = tmp_path / "km.joblib"
    joblib.dump(km, km_path)
    km = joblib.load(km_path)

    for cut in load_shar_cuts(shars):
        labels = assign_cut(cut, km, extract)
        # one label per CNN frame of the audio the dataloader will feed the model
        n_samples = len(cut.load_audio()[0])
        assert len(labels) == int(model._get_feat_extract_output_lengths(n_samples))
        assert all(0 <= label < 4 for label in labels)


def test_kmeans_and_labels_record_the_shards_they_were_made_from(tmp_path):
    import gzip
    import json

    from pipeline.common.provenance import (
        read_kmeans_provenance,
        read_provenance,
        shard_identity,
        sidecar,
    )
    from pipeline.labels.assign_cluster_labels import write_labels_provenance
    from pipeline.labels.fit_kmeans import write_kmeans_provenance

    with pytest.raises(SystemExit, match="Re-run `make shard`"):
        shard_identity(_make_shars(tmp_path / "old", [2.0, 2.1]))  # no provenance.json

    shars = _make_shars(tmp_path, [2.0 + 0.1 * i for i in range(6)], record={"data_id": "x-1h"})
    shards = shard_identity(shars)
    assert shards["cuts_sha256"] == read_provenance(shars)["shards"]["cuts_sha256"]
    model = _feature_model()

    def extract(waveform):
        return layer_features(model, waveform, True, DEVICE)

    features, _, _ = collect_frames(
        load_shar_cuts(shars, shuffle=True, seed=1), extract, 1.0, 10_000, 1
    )
    km_path = tmp_path / "km.joblib"
    joblib.dump(fit_kmeans(features, num_clusters=4, seed=0), km_path)
    write_kmeans_provenance(km_path, shards, {"layer": 2, "num_clusters": 4})
    kmeans = read_kmeans_provenance(km_path)

    labels_path = tmp_path / "labels.jsonl.gz"
    km = joblib.load(km_path)
    with gzip.open(labels_path, "wt") as f:
        for cut in load_shar_cuts(shars):
            f.write(json.dumps({"id": cut.id, "labels": assign_cut(cut, km, extract)}) + "\n")
    record = write_labels_provenance(labels_path, {"cuts": 6}, shards, kmeans, {"layer": 2})

    assert record["shards"]["cuts_sha256"] == shards["cuts_sha256"]
    assert record["kmeans"]["sha256"] == kmeans["kmeans"]["sha256"]
    assert record["kmeans"]["fitted_on"]["cuts_sha256"] == shards["cuts_sha256"]
    assert json.loads(sidecar(labels_path).read_text()) == record

    km_path.write_bytes(km_path.read_bytes() + b"x")  # replaced without refitting
    with pytest.raises(SystemExit, match="sha256 differs"):
        read_kmeans_provenance(km_path)


def test_collect_frames_stops_at_the_hour_budget_and_caps_the_frames(tmp_path):
    shars = _make_shars(tmp_path, [2.0] * 8)
    model = _feature_model()
    feats, n_cuts, hours = collect_frames(
        load_shar_cuts(shars),
        lambda w: layer_features(model, w, True, DEVICE),
        sample_hours=5.0 / 3600,  # 5 s: the first 3 two-second cuts cross it
        max_frames=100,
        seed=0,
    )
    assert n_cuts == 3 and hours == pytest.approx(6.0 / 3600)
    assert 0 < len(feats) <= 100
