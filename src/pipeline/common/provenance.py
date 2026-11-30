"""What a piece of data or a model was made from: content hashes and the code version.

Each stage that writes data the next stage depends on (shards, k-means, labels) records
these in a sidecar file next to its output, `<output>.provenance.json`, so a later stage
can check it is reading what it expects instead of trusting a folder name. The record
sits beside a shard folder, not inside it: Lhotse reads every file in a Shar folder as
a data field.
"""

import hashlib
import json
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


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def code_version() -> dict:
    """The full commit of the working tree, and whether tracked files differ from it."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit or "unknown", "dirty": bool(status) if status is not None else None}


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
