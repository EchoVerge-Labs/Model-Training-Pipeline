"""Shard WAV files into Lhotse Shar tarballs for efficient training IO."""

import argparse
import gzip
import json
import math
import random
import shutil
import sys
import tempfile
from pathlib import Path

from pipeline.common.provenance import (
    code_version,
    manifest_record,
    read_provenance,
    sha256_file,
    sha256_text,
    sidecar,
    utc_now,
    write_provenance,
)
from pipeline.common.schema import DataParams, add_data_args, variants_arg

try:
    from lhotse import CutSet, MonoCut, Recording
    from lhotse.cut import MixedCut
    from lhotse.shar import SharWriter

    HAS_LHOTSE = True
except ImportError:
    HAS_LHOTSE = False


def load_manifest_as_cuts(manifest_path: str, raw_dir: str) -> "CutSet":
    """Load our JSONL manifest and convert to Lhotse CutSet.

    entry["filename"] is the clip's path under raw_dir (<Lang>/<genre>/<source-dir>/<file>)
    and entry["id"] is unique per clip. A missing file or a repeated id is an
    error, not a warning: sharding a silently partial or ambiguous dataset would
    only surface much later, mid-training.
    """
    cuts, seen_ids, missing = [], set(), []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            if entry["id"] in seen_ids:
                raise ValueError(f"duplicate clip id in {manifest_path}: {entry['id']}")
            seen_ids.add(entry["id"])
            wav_path = Path(raw_dir) / entry["filename"]
            if not wav_path.exists():
                missing.append(entry["filename"])
                continue

            recording = Recording.from_file(wav_path, recording_id=entry["id"])
            cut = MonoCut(
                id=entry["id"],
                start=0,
                duration=recording.duration,
                channel=0,
                recording=recording,
                custom={
                    "language": entry.get("language", "unknown"),
                    "genre": entry.get("genre", "unknown"),
                    "channel_id": entry.get("channel_id", "unknown"),
                },
            )
            cuts.append(cut)

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(seen_ids)} clips in {manifest_path} are not under {raw_dir} "
            f"(first: {missing[0]}) -- run the materialise step"
        )
    return CutSet.from_cuts(cuts)


def split_long_cuts(cuts: "CutSet", max_sec: float) -> "CutSet":
    """Split every cut longer than max_sec into ceil(duration/max_sec) EQUAL windows.

    Equal windows (70s -> 3 x 23.3s, not 30 + 30 + 10) mean no window is shorter
    than max_sec/2, so none falls below the minimum cut length. Bounds each
    clip so one batch item can't blow the per-device seconds budget, while
    keeping all the audio. Window ids are derived from the source id, so
    they're stable across runs.
    """
    out = []
    for cut in cuts:
        if cut.duration <= max_sec:
            out.append(cut)
            continue
        n = math.ceil(cut.duration / max_sec)
        piece = cut.duration / n
        for i in range(n):
            dur = cut.duration - i * piece if i == n - 1 else piece  # last window: no float overrun
            out.append(cut.truncate(offset=i * piece, duration=dur).with_id(f"{cut.id}-p{i}"))
    return CutSet.from_cuts(out)


def shuffle_cuts(cuts: "CutSet", seed: int) -> "CutSet":
    """Seeded shuffle, so each shard mixes many sources. The manifest lists
    clips grouped by source; unshuffled, a shard (and so a training batch) would
    hold consecutive clips from the same video and speaker."""
    return cuts.shuffle(rng=random.Random(seed))


def _merge_buffer(buffer: list, min_sec: float) -> list:
    """Concatenate buffer's cuts in time into one cut with a deterministic id
    (Lhotse would otherwise give it a random UUID, making shards irreproducible).
    If merging fails, fall back to keeping the individually long-enough cuts."""
    if len(buffer) == 1:
        return buffer
    try:
        merged = buffer[0]
        for c in buffer[1:]:
            merged = merged.append(c)
        return [merged.with_id(f"concat-{buffer[0].id}-x{len(buffer)}")]
    except Exception as e:  # noqa: BLE001 -- Lhotse's append can raise assorted errors; fall back and warn
        print(f"WARNING: could not merge {len(buffer)} cuts starting at {buffer[0].id}: {e}")
        return [c for c in buffer if c.duration >= min_sec]


def concatenate_short_cuts(cuts: "CutSet", min_sec: float, target_sec: float) -> "CutSet":
    """Concatenate short cuts from the same channel into longer windows."""
    # Group by channel
    from collections import defaultdict

    by_channel = defaultdict(list)
    long_enough = []

    for cut in cuts:
        if cut.duration >= min_sec:
            long_enough.append(cut)
        else:
            ch = cut.custom.get("channel_id", "unknown")
            by_channel[ch].append(cut)

    # Concatenate shorts within each channel
    for short_cuts in by_channel.values():
        buffer = []
        buffer_dur = 0.0
        for cut in short_cuts:
            buffer.append(cut)
            buffer_dur += cut.duration
            if buffer_dur >= target_sec:
                long_enough.extend(_merge_buffer(buffer, min_sec))
                buffer = []
                buffer_dur = 0.0

        # Remaining buffer — keep if above minimum
        if buffer:
            total = sum(c.duration for c in buffer)
            if total >= min_sec:
                long_enough.extend(_merge_buffer(buffer, min_sec))

    return CutSet.from_cuts(long_enough)


def shard_cuts(
    cuts: "CutSet",
    output_dir: str,
    shard_size: int,
    audio_format: str,
    languages: list[str] | None = None,
    record: dict | None = None,
):
    """Write CutSet to Shar tarballs in output_dir, replacing whatever was there.

    The shards are written to a sibling `<output_dir>.tmp` and swapped in only once they
    are complete (and, given `languages`, checked). Writing straight into an existing
    folder would leave an older, larger set's extra shards in place, and training reads
    every shard in the folder. Given `record` (what the shards were made from), a
    `<output_dir>.provenance.json` describing them is written next to the folder.
    """
    output_path = Path(output_dir)
    staging = output_path.with_name(output_path.name + ".tmp")
    if staging.exists():
        shutil.rmtree(staging)  # left by an interrupted run
    staging.mkdir(parents=True)

    # Merged cuts are MixedCuts, which SharWriter can't write (they have no single
    # `recording`). Render each to a temp audio file, giving a plain single-recording
    # cut; the temp dir only has to outlive the writes.
    with (
        tempfile.TemporaryDirectory(prefix="shar-concat-") as scratch,
        SharWriter(
            output_dir=str(staging),
            shard_size=shard_size,
            fields={"recording": audio_format},
        ) as writer,
    ):
        for cut in cuts:
            if isinstance(cut, MixedCut):
                cut = cut.save_audio(
                    Path(scratch) / f"{cut.id}.{audio_format}", format=audio_format
                )
            writer.write(cut)

    if languages is not None:
        check_shard_languages(str(staging), languages)
    summary = shard_summary(staging) if record is not None else None
    sidecar(output_path).unlink(missing_ok=True)  # it describes the shards being replaced
    replace_dir(staging, output_path)
    if record is not None:
        write_provenance(output_path, {**record, "shards": summary, "made_at": utc_now()})

    n_shards = len(list(output_path.glob("*.tar")))
    total_dur = sum(c.duration for c in cuts)
    print(f"Wrote {n_shards} shards, {len(cuts)} cuts, {total_dur / 3600:.1f}h total")


def shard_summary(shar_dir: str | Path) -> dict:
    """What a set of shards holds, for its provenance record.

    `cuts_sha256` hashes the sorted (cut id, duration, language) lines, so it identifies
    the content and is the same wherever the same selection is sharded with the same
    settings; the per-file sha256 values (gzip headers carry a timestamp) only check
    that this copy is intact.
    """
    shar_dir = Path(shar_dir)
    lines, seconds = [], {}
    for cuts_file in sorted(shar_dir.glob("cuts.*.jsonl.gz")):
        with gzip.open(cuts_file, "rt", encoding="utf-8") as f:
            for line in f:
                cut = json.loads(line)
                lang = str((cut.get("custom") or {}).get("language", "unknown")).lower()
                lines.append(f"{cut['id']}\t{cut['duration']:.4f}\t{lang}")
                seconds[lang] = seconds.get(lang, 0.0) + cut["duration"]
    files = {}
    for path in sorted(shar_dir.iterdir()):
        files[path.name] = {"bytes": path.stat().st_size}
        if path.name.startswith("cuts."):
            files[path.name]["sha256"] = sha256_file(path)
    return {
        "cuts": len(lines),
        "hours": round(sum(seconds.values()) / 3600, 4),
        "hours_by_language": {k: round(v / 3600, 4) for k, v in sorted(seconds.items())},
        "cuts_sha256": sha256_text("\n".join(sorted(lines)) + "\n"),
        "files": files,
    }


def shards_up_to_date(shar_dir: str | Path, manifest: Path, settings: dict) -> bool:
    """True if shar_dir holds intact shards made from this manifest with these settings, so
    sharding again would only reproduce them (it takes hours for a 200 h selection)."""
    from pipeline.common.data_check import check_shards

    prov = read_provenance(shar_dir)
    if prov is None or not Path(shar_dir).is_dir():
        return False
    if any(prov.get(key) != value for key, value in settings.items()):
        return False
    try:
        check_shards(shar_dir, manifest)  # made from this manifest, files unchanged
    except SystemExit:
        return False
    return True


def replace_dir(new: Path, target: Path) -> None:
    """Put the finished folder `new` at `target`, removing any previous `target`.

    The old folder is first renamed aside, so at no point does `target` hold a mix of
    old and new files."""
    old = target.with_name(target.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if target.exists():
        target.rename(old)
    new.rename(target)
    if old.exists():
        shutil.rmtree(old)


def check_manifest_languages(manifest: Path, languages: list[str]) -> int:
    """Raise if a clip in the manifest is in another language. Returns the clip count."""
    n, foreign = 0, {}
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            lang = str(json.loads(line).get("language", "unknown")).lower()
            n += 1
            if lang not in languages:
                foreign[lang] = foreign.get(lang, 0) + 1
    if foreign:
        raise ValueError(f"{manifest}: expected only {languages} but found {foreign} of {n}")
    return n


def check_shard_languages(shar_dir: str, languages: list[str]) -> int:
    """Raise if any cut in the shards (or none at all) is in another language."""
    n, foreign = 0, {}
    for cuts_file in sorted(Path(shar_dir).glob("cuts.*.jsonl.gz")):
        with gzip.open(cuts_file, "rt", encoding="utf-8") as f:
            for line in f:
                cut = json.loads(line)
                lang = str((cut.get("custom") or {}).get("language", "unknown")).lower()
                n += 1
                if lang not in languages:
                    foreign[lang] = foreign.get(lang, 0) + 1
    if n == 0:
        raise ValueError(f"{shar_dir}: no cuts found")
    if foreign:
        raise ValueError(f"{shar_dir}: expected only {languages} but found {foreign} of {n}")
    return n


def main():
    if not HAS_LHOTSE:
        print("ERROR: lhotse is not installed. Install with: pip install lhotse[webdataset]")
        print("On ARM64 DGX Spark, install inside the NGC PyTorch container.")
        sys.exit(1)

    parser = argparse.ArgumentParser()
    add_data_args(parser)
    parser.add_argument("--force", action="store_true", help="rebuild shards that are up to date")
    args = parser.parse_args()

    params = DataParams.from_yaml(args.config, variants_arg(args.variant), args.tag)
    cfg = params.shard
    languages = params.select.languages
    manifest = Path(params.select.manifest_dir) / "train.jsonl"
    settings = {
        "select_seed": params.select.seed,
        "shard_params": cfg.model_dump(exclude={"output_dir"}),
    }
    if not args.force and shards_up_to_date(cfg.output_dir, manifest, settings):
        print(f"{cfg.output_dir} is up to date with {manifest}; nothing to do (FORCE=1 rebuilds)")
        return
    print(f"Sharding {params.data_id}: {manifest} -> {cfg.output_dir}")
    check_manifest_languages(manifest, languages)

    cuts = load_manifest_as_cuts(str(manifest), "data/raw")
    print(f"Loaded {len(cuts)} cuts")

    # Split long clips first, then concatenate short ones
    n_long = sum(1 for c in cuts if c.duration > cfg.max_cut_seconds)
    cuts = split_long_cuts(cuts, cfg.max_cut_seconds)
    print(f"After splitting {n_long} clips longer than {cfg.max_cut_seconds}s: {len(cuts)} cuts")
    cuts = concatenate_short_cuts(cuts, cfg.min_cut_seconds, cfg.target_cut_seconds)
    print(f"After concatenation: {len(cuts)} cuts")

    cuts = shuffle_cuts(cuts, params.select.seed)

    longest = max(c.duration for c in cuts)
    if longest > cfg.max_cut_seconds + 0.01:
        raise RuntimeError(
            f"a {longest:.1f}s cut survived splitting (max_cut_seconds={cfg.max_cut_seconds})"
        )
    print(f"Longest cut: {longest:.1f}s")

    record = {
        "data_id": params.data_id,
        "manifest": manifest_record(manifest),
        **settings,
        "code": code_version(),
    }
    shard_cuts(cuts, cfg.output_dir, cfg.shard_size, cfg.format, languages, record)
    n = check_shard_languages(cfg.output_dir, languages)
    print(f"Verified: all {n} cuts in {cfg.output_dir} are {'/'.join(languages)}")


if __name__ == "__main__":
    main()
