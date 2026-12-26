"""Import a selection made outside this pipeline as data/manifests/<data id>/.

`make select` picks clips by whole channels; the 2000 h selection balances channels,
programmes and speakers per genre, and is made elsewhere. This turns its two CSVs (train and
dev, one row per clip) into the same manifests, selection.json and reports that `make select`
writes, so every later stage, and every model, uses it like any other selection.

Nothing is written unless every rule holds: each clip is tagged, no clip comes from an
excluded channel, no file or clip repeats, train and dev share no source, and the hours match
the config.
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.common.provenance import sha256_file
from pipeline.common.schema import DataParams, add_data_args, variants_arg
from pipeline.data.select import Segment, claim_manifest_dir, manifest_text, write_report

COLUMNS = (
    "path",
    "bytes",
    "sec",
    "language",
    "genre",
    "channel",
    "source_id",
    "title",
    "tagged",
    "speaking_style",
    "language_formality",
    "code_switching",
)
HOURS_TOLERANCE = 0.02  # per language, relative to the config's target


def load_rows(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            sys.exit(f"ERROR: {path} has no column {missing}")
        return list(reader)


def to_segment(row: dict, index: int) -> Segment:
    return Segment(
        filename=Path(row["path"]).name,
        language=row["language"].strip().lower(),
        duration_seconds=float(row["sec"]),
        genre=row["genre"],
        speaking_style=row["speaking_style"],
        language_formality=row["language_formality"],
        code_switching=row["code_switching"],
        channel_id=row["source_id"].strip(),
        title=row["title"],
        source_url="",
        size_bytes=int(row["bytes"]),
        row_index=index,
        relpath=row["path"],
    )


def find_problems(
    train: list[dict],
    dev: list[dict],
    targets: dict[str, float],
    forbidden: list[str],
    blocklist: set[str],
) -> list[str]:
    """Every broken rule, each with a count and one example. `targets` is hours by language."""
    rows = train + dev
    problems = []

    def rule(text: str, bad: list[dict]) -> None:
        if bad:
            problems.append(f"{len(bad):,} clips {text} (first: {bad[0]['path']})")

    rule("are not tagged=yes", [r for r in rows if r["tagged"].strip().lower() != "yes"])
    rule("have no source_id", [r for r in rows if not r["source_id"].strip()])
    rule("are in a blocklisted source", [r for r in rows if r["source_id"].strip() in blocklist])
    rule(
        f"are not in {'/'.join(targets)}",
        [r for r in rows if r["language"].strip().lower() not in targets],
    )
    for name in forbidden:
        name = name.lower()
        rule(
            f"come from the excluded channel {name!r}",
            [r for r in rows if name in f"{r['channel']} {r['path']}".lower()],
        )
    count = Counter(r["path"] for r in rows)
    rule("are listed more than once", [r for r in rows if count[r["path"]] > 1])

    def source(r):
        return r["language"].strip().lower(), r["source_id"].strip()

    dev_sources = {source(r) for r in dev}
    rule("in train share a source with dev", [r for r in train if source(r) in dev_sources])

    hours: dict[str, float] = defaultdict(float)
    for r in train:
        hours[r["language"].strip().lower()] += float(r["sec"]) / 3600
    for lang, target in targets.items():
        if abs(hours[lang] - target) > HOURS_TOLERANCE * target:
            problems.append(f"{lang} has {hours[lang]:.1f} h of training audio, not {target:.0f} h")
    return problems


def check_files(rows: list[dict], raw_dir: str | Path) -> tuple[int, list[str]]:
    """(clips not on disk yet, clips on disk with another size than the CSV gives)."""
    absent, wrong = 0, []
    for r in rows:
        path = Path(raw_dir) / r["path"]
        if not path.is_file():
            absent += 1
        elif path.stat().st_size != int(r["bytes"]):
            wrong.append(r["path"])
    return absent, wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_data_args(parser)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--dev-csv", required=True)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument(
        "--forbid-channel",
        action="append",
        default=[],
        help="refuse clips whose channel or path contains this (repeatable)",
    )
    parser.add_argument("--check-only", action="store_true", help="check the CSVs, write nothing")
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing, different selection under the same data id",
    )
    args = parser.parse_args()

    params = DataParams.from_yaml(args.config, variants_arg(args.variant), args.tag)
    cfg = params.select
    train, dev = load_rows(args.train_csv), load_rows(args.dev_csv)
    print(f"Importing {params.data_id}: {len(train):,} train + {len(dev):,} dev clips")

    blocklist: set[str] = set()
    if cfg.exclude_channels_file and Path(cfg.exclude_channels_file).is_file():
        lines = Path(cfg.exclude_channels_file).read_text().splitlines()
        blocklist = {line.strip() for line in lines if line.strip()}
    elif cfg.exclude_channels_file:
        print(f"WARNING: blocklist {cfg.exclude_channels_file} not found -- not checked")
    targets = {k.strip().lower(): cfg.target_hours * v for k, v in cfg.language_mix.items()}

    problems = find_problems(train, dev, targets, args.forbid_channel, blocklist)
    absent, wrong = check_files(train + dev, args.raw_dir)
    if wrong:
        problems.append(f"{len(wrong):,} files on disk have another size (first: {wrong[0]})")
    if problems:
        sys.exit("ERROR: nothing was written:\n  - " + "\n  - ".join(problems))
    print(f"All rules hold; {absent:,} clips are not under {args.raw_dir}/ yet")
    if args.check_only:
        return

    train_segments = [to_segment(r, i) for i, r in enumerate(train)]
    dev_segments = [to_segment(r, i) for i, r in enumerate(dev)]
    manifests = {
        "train.jsonl": manifest_text(train_segments),
        "dev.jsonl": manifest_text(dev_segments),
    }
    source = {
        "note": "chosen outside this pipeline; of the select settings only target_hours and "
        "language_mix were applied",
        "train_csv_sha256": sha256_file(args.train_csv),
        "dev_csv_sha256": sha256_file(args.dev_csv),
        "forbidden_channels": args.forbid_channel,
    }
    claim_manifest_dir(params, manifests, force=args.force, source=source)
    for name, text in manifests.items():
        (Path(cfg.manifest_dir) / name).write_text(text, encoding="utf-8")
    write_report(
        train_segments,
        dev_segments,
        train_segments + dev_segments,
        cfg,
        report_path=params.reports_dir / "selection_report.md",
        stats_path=params.reports_dir / "selection_stats.json",
    )
    print(f"Wrote {cfg.manifest_dir}/")


if __name__ == "__main__":
    main()
