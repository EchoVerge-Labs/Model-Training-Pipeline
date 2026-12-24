"""Importing a selection made outside the pipeline (pipeline.data.import_selection)."""

import csv
import json
import sys

import pytest
import yaml

from pipeline.data import import_selection
from pipeline.data.import_selection import COLUMNS, find_problems

TARGETS = {"sinhala": 1.0, "tamil": 1.0}


def _row(language="sinhala", n=0, **overrides) -> dict:
    folder = f"{language.capitalize()}/news/video{n}_Channel"
    row = {
        "path": f"{folder}/clip.wav",
        "bytes": "4",
        "sec": "1800",
        "language": language,
        "genre": "news",
        "channel": "Channel",
        "source_id": f"{language}-{n}",
        "title": f"Video {n}",
        "tagged": "yes",
        "speaking_style": "spontaneous",
        "language_formality": "mixed",
        "code_switching": "none",
    }
    return {**row, **overrides}


def _train() -> list[dict]:
    return [_row(lang, n) for lang in TARGETS for n in range(2)]


def _dev() -> list[dict]:
    return [_row("sinhala", 9, sec="60")]


def _problems(train, dev, forbidden=("aaivu",), blocklist=frozenset()):
    return find_problems(train, dev, TARGETS, list(forbidden), set(blocklist))


def test_a_clean_selection_has_no_problems():
    assert _problems(_train(), _dev()) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"tagged": ""}, "not tagged=yes"),
        ({"source_id": " "}, "no source_id"),
        ({"channel": "AAIVU"}, "excluded channel 'aaivu'"),
        ({"path": "Sinhala/news/video0_Aaivu/clip.wav"}, "excluded channel 'aaivu'"),
        ({"source_id": "sinhala-9"}, "share a source with dev"),
        ({"path": "Sinhala/news/video1_Channel/clip.wav"}, "more than once"),
        ({"language": "hindi"}, "not in sinhala/tamil"),
        ({"sec": "10"}, "sinhala has 0.5 h"),
    ],
)
def test_each_broken_rule_is_reported(change, message):
    train = _train()
    train[0].update(change)
    assert any(message in p for p in _problems(train, _dev()))


def test_blocklisted_sources_are_refused():
    assert any("blocklisted" in p for p in _problems(_train(), _dev(), blocklist={"tamil-1"}))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = {
        "select": {
            "seed": 1,
            "target_hours": 2.0,
            "language_mix": {"sinhala": 0.5, "tamil": 0.5},
            "min_segment_seconds": 3.0,
            "max_segment_seconds": 900,
            "max_hours_per_channel": 12.0,
            "holdout_hours": 2.0,
            "catalog_path": "catalog.csv",
            "exclude_channels_file": "",
            "drive_root": "drive",
            "drive_index_path": "index.tsv",
        },
        "shard": {
            "shard_size": 10,
            "min_cut_seconds": 5.0,
            "target_cut_seconds": 15.0,
            "max_cut_seconds": 30.0,
        },
    }
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(config))

    def run(train, dev, *extra):
        for name, rows in (("train.csv", train), ("dev.csv", dev)):
            with open(name, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
        argv = ["x", "--config", "data.yaml", "--train-csv", "train.csv", "--dev-csv", "dev.csv"]
        monkeypatch.setattr(sys, "argv", [*argv, *extra])
        import_selection.main()
        return tmp_path / "data/manifests/si-ta-2h"

    return run


def test_import_writes_the_manifests_the_other_stages_read(workspace):
    out = workspace(_train(), _dev())
    rows = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    assert [r["filename"] for r in rows] == [r["path"] for r in _train()]
    assert rows[0]["channel_id"] == "sinhala-0" and rows[0]["duration"] == 1800
    assert len({r["id"] for r in rows}) == len(rows)  # every clip is named clip.wav
    record = json.loads((out / "selection.json").read_text())
    assert record["data_id"] == "si-ta-2h" and "train_csv_sha256" in record["imported_from"]


def test_a_broken_rule_or_check_only_writes_nothing(workspace, tmp_path):
    bad = _train()
    bad[0]["tagged"] = "no"
    with pytest.raises(SystemExit, match="not tagged=yes"):
        workspace(bad, _dev())
    workspace(_train(), _dev(), "--check-only")
    assert not (tmp_path / "data").exists()


def test_a_different_list_needs_force(workspace):
    workspace(_train(), _dev())
    other = _train()
    other[0]["path"] = "Sinhala/news/other_Channel/clip.wav"
    with pytest.raises(SystemExit, match="train.jsonl would change"):
        workspace(other, _dev())
    out = workspace(other, _dev(), "--force")
    assert "other_Channel" in (out / "train.jsonl").read_text()


def test_a_file_on_disk_with_another_size_is_refused(workspace, tmp_path):
    clip = tmp_path / "data/raw" / _train()[0]["path"]
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"truncated")
    with pytest.raises(SystemExit, match="another size"):
        workspace(_train(), _dev())
