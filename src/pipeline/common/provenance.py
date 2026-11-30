"""What a piece of data or a model was made from: content hashes and the code version.

Each stage that writes data the next stage depends on (shards, k-means, labels) records
these in a sidecar file next to its output, `<output>.provenance.json`, so a later stage
can check it is reading what it expects instead of trusting a folder name. The record
sits beside a shard folder, not inside it: Lhotse reads every file in a Shar folder as
a data field.
"""

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# What counts as the code a run trains with: uncommitted or untracked changes here make the
# working tree "dirty". Notes and results (reports/, research_notes/, data/) do not count.
CODE_PATHS = (
    "src",
    "scripts",
    "configs",
    "Makefile",
    "pyproject.toml",
    "requirements.txt",
    "dvc.yaml",
    ":(glob)params-*.yaml",
)


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None


def code_version() -> dict:
    """The full commit checked out, and the code files that differ from it (uncommitted or
    untracked). `dirty` is None outside a git checkout, where neither can be known."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS)
    changed = [line[3:] for line in status.splitlines() if line.strip()] if status else []
    return {
        "commit": commit.strip() if commit else "unknown",
        "dirty": bool(changed) if status is not None else None,
        "changed": changed,
    }


def code_diff() -> str:
    """The uncommitted changes to the code, with the content of untracked code files, so a
    run trained on a dirty tree can still be reproduced."""
    parts = [_git("diff", "HEAD", "--", *CODE_PATHS) or ""]
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS) or ""
    for name in untracked.splitlines():
        path = Path(name)
        if path.is_file() and path.stat().st_size <= 1_000_000:
            parts.append(f"=== untracked file: {name} ===\n{path.read_text(errors='replace')}")
    return "\n".join(part for part in parts if part)


ALLOW_DIRTY = "ALLOW_DIRTY"


def require_committed_code() -> dict:
    """Stop a training run on uncommitted code, which no commit could reproduce later
    (ALLOW_DIRTY=1 trains anyway; the diff is then saved with the run). Returns the version."""
    version = code_version()
    if version["dirty"] is None:
        print("WARNING: not in a git checkout, so the code version cannot be recorded")
    elif version["dirty"] and os.environ.get(ALLOW_DIRTY) != "1":
        shown = ", ".join(version["changed"][:8]) + (" ..." if len(version["changed"]) > 8 else "")
        raise SystemExit(
            f"Refusing to train on uncommitted code ({shown}): no commit could reproduce this "
            f"run. Commit the changes first, or set {ALLOW_DIRTY}=1 to train anyway (the diff "
            f"is then saved with the run)."
        )
    return version


def manifest_record(manifest: str | Path) -> dict:
    """Path, sha256, clip count and hours of a selection manifest (train.jsonl)."""
    clips, seconds = 0, 0.0
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                clips += 1
                seconds += float(json.loads(line).get("duration", 0.0))
    return {
        "path": str(manifest),
        "sha256": sha256_file(manifest),
        "clips": clips,
        "hours": round(seconds / 3600, 4),
    }


def sidecar(path: str | Path) -> Path:
    """Where a single file's provenance lives: `<file>.provenance.json` next to it."""
    return Path(f"{path}.provenance.json")


def shard_identity(shar_dir: str | Path) -> dict:
    """The identity of a set of shards, from their provenance.json, for the records of what
    is made from them. Shards without one predate these records and must be rebuilt."""
    prov = read_provenance(shar_dir)
    if prov is None:
        raise SystemExit(
            f"{shar_dir} has no {sidecar(shar_dir).name}, so nothing shows which manifest these shards "
            f"came from. Re-run `make shard` to rebuild them with one."
        )
    return {
        "dir": str(shar_dir),
        "data_id": prov.get("data_id"),
        "cuts_sha256": prov["shards"]["cuts_sha256"],
        "manifest_sha256": prov["manifest"]["sha256"],
    }


def write_provenance(target: str | Path, record: dict) -> Path:
    path = sidecar(target)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def read_provenance(target: str | Path) -> dict | None:
    path = sidecar(target)
    return json.loads(path.read_text()) if path.is_file() else None


def read_kmeans_provenance(kmeans_path: str | Path) -> dict:
    """The k-means model's provenance, checked against the model file itself."""
    path = sidecar(kmeans_path)
    if not path.is_file():
        raise SystemExit(
            f"{kmeans_path} has no {path.name}, so nothing shows which shards it was fitted "
            f"on. Refit it with `make fit-kmeans FORCE=1`."
        )
    record = json.loads(path.read_text())
    if record["kmeans"]["sha256"] != sha256_file(kmeans_path):
        raise SystemExit(
            f"{kmeans_path} is not the k-means model its {path.name} describes (sha256 "
            f"differs); it was replaced without being refitted. Refit it with "
            f"`make fit-kmeans FORCE=1`."
        )
    return record
