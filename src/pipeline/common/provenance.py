"""What a piece of data or a model was made from: content hashes and the code version.

Each stage that writes data the next stage depends on (shards, k-means, labels) records
these next to its output, so a later stage can check it is reading what it expects
instead of trusting a folder name.
"""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

PROVENANCE_FILE = "provenance.json"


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


def write_provenance(folder: str | Path, record: dict) -> Path:
    path = Path(folder) / PROVENANCE_FILE
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def read_provenance(folder: str | Path) -> dict | None:
    path = Path(folder) / PROVENANCE_FILE
    return json.loads(path.read_text()) if path.is_file() else None
