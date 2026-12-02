"""materialise: copy manifest clips from the Drive mount to data/raw, preserving paths."""

import json

from pipeline.data.materialise import materialise, read_filenames


def _drive(tmp_path):
    root = tmp_path / "drive"
    files = {
        "Sinhala/drama/vidA/a_000.wav": b"A" * 10,
        "Sinhala/drama/vidB/a_000.wav": b"B" * 20,  # same basename, different video
        "Tamil/news/vidC/c_000.wav": b"C" * 30,
    }
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return root, files


def test_copies_keep_the_drive_layout_so_same_named_clips_do_not_collide(tmp_path):
    root, files = _drive(tmp_path)
    raw = tmp_path / "raw"
    report = materialise(list(files), root, raw, workers=2)
    assert (report["copied"], report["skipped"], report["missing"], report["failed"]) == (
        3,
        0,
        0,
        0,
    )
    for rel, data in files.items():
        assert (raw / rel).read_bytes() == data
    assert not list(raw.rglob("*.part"))


def test_rerun_skips_files_already_present_and_recopies_wrong_sized_ones(tmp_path):
    root, files = _drive(tmp_path)
    raw = tmp_path / "raw"
    materialise(list(files), root, raw, workers=2)
    (raw / "Tamil/news/vidC/c_000.wav").write_bytes(b"truncated")  # interrupted earlier copy
    report = materialise(list(files), root, raw, workers=2)
    assert (report["copied"], report["skipped"]) == (1, 2)
    assert (raw / "Tamil/news/vidC/c_000.wav").read_bytes() == files["Tamil/news/vidC/c_000.wav"]


def test_missing_files_are_reported_not_silently_skipped(tmp_path):
    root, files = _drive(tmp_path)
    report = materialise([*files, "Sinhala/drama/vidZ/gone.wav"], root, tmp_path / "raw", workers=2)
    assert report["missing"] == 1 and report["missing_files"] == ["Sinhala/drama/vidZ/gone.wav"]
    assert report["copied"] == 3


def test_read_filenames_merges_train_and_dev_without_repeats(tmp_path):
    for name, paths in (("train", ["b.wav", "a.wav"]), ("dev", ["c.wav", "a.wav"])):
        (tmp_path / f"{name}.jsonl").write_text(
            "".join(json.dumps({"filename": p}) + "\n" for p in paths), encoding="utf-8"
        )
    assert read_filenames([tmp_path / "train.jsonl", tmp_path / "dev.jsonl"]) == [
        "a.wav",
        "b.wav",
        "c.wav",
    ]


def test_an_already_local_clip_is_done_even_if_the_mount_is_detached(tmp_path):
    """Re-running (or selecting a subset of) an already-materialised set must not report every
    file as missing just because the Drive mount is gone -- the audio is already on disk."""
    from pipeline.data.materialise import copy_one

    dst = tmp_path / "raw" / "Sinhala" / "news" / "clip.wav"
    dst.parent.mkdir(parents=True)
    dst.write_bytes(b"audio")
    missing_src = tmp_path / "not-mounted" / "Sinhala" / "news" / "clip.wav"

    assert copy_one(missing_src, dst) == ("skipped", 5)
    # genuinely absent on both sides is still an error
    assert copy_one(missing_src, tmp_path / "raw" / "nope.wav") == ("missing", 0)


def test_pull_without_the_drive_says_so_and_leaves_the_committed_report(
    tmp_path, monkeypatch, capsys
):
    """make pull's report is this server's: it goes to logs/ (git-ignored), never over the
    committed reports/data/<data id>/materialise.json, and a missing mount is reported."""
    import sys
    from pathlib import Path

    from pipeline.data import materialise as stage

    repo = Path(__file__).resolve().parents[1]
    _, files = _drive(tmp_path)
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    for split in ("train", "dev"):
        (manifests / f"{split}.jsonl").write_text(
            "".join(json.dumps({"filename": name}) + "\n" for name in files)
        )
    raw = tmp_path / "raw"
    for name, data in files.items():  # already copied earlier; the Drive is not mounted now
        (raw / name).parent.mkdir(parents=True, exist_ok=True)
        (raw / name).write_bytes(data)
    variant = tmp_path / "v.yaml"
    variant.write_text(
        f"select:\n  manifest_dir: {manifests}\n  drive_root: {tmp_path / 'not-mounted'}\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "x",
            "--config",
            str(repo / "params-data.yaml"),
            f"--variant={variant}",
            "--raw-dir",
            str(raw),
        ],
    )
    stage.main()
    report = json.loads((tmp_path / "logs/data/si-ta-200h/materialise.json").read_text())
    assert (report["skipped"], report["missing"], report["drive_mounted"]) == (3, 0, False)
    assert not (tmp_path / "reports").exists()
    assert "is not mounted" in capsys.readouterr().out
