"""Finding the SLSB-benchmark install this pipeline benchmarks with, and checking its version.

SLSB is a separate repository (EchoVerge-Labs/SLSB-benchmark) with its own environment. Its
scores are only comparable within one protocol version, so the pipeline refuses to benchmark
against an slsb other than the version the params file names (`benchmark.slsb_version`).

Where slsb is looked for, in order:
  1. $SLSB_BIN                           the slsb executable itself
  2. $SLSB_DIR/.venv/bin/slsb            a checkout with its own virtualenv ($SLSB_DIR defaults
                                         to ../SLSB-benchmark, the sibling checkout)
  3. `slsb` on PATH
SLSB's own scripts/log_results.py (the leaderboard logger) is taken from $SLSB_DIR.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


class SlsbNotFound(RuntimeError):
    pass


def slsb_dir() -> Path:
    return Path(os.environ.get("SLSB_DIR") or REPO_ROOT.parent / "SLSB-benchmark")


def slsb_command() -> list[str]:
    """The command that runs slsb (a one-element list), or SlsbNotFound."""
    candidates = [os.environ.get("SLSB_BIN"), str(slsb_dir() / ".venv" / "bin" / "slsb")]
    for c in candidates:
        if c and Path(c).exists():
            return [c]
    found = shutil.which("slsb")
    if found:
        return [found]
    raise SlsbNotFound(
        "slsb not found. Install SLSB-benchmark next to this repo "
        f"({slsb_dir()}) or set SLSB_DIR / SLSB_BIN, or put `slsb` on PATH."
    )


def slsb_python() -> str | None:
    """The Python of slsb's own environment (to run its scripts with), if it has one."""
    py = slsb_dir() / ".venv" / "bin" / "python"
    return str(py) if py.exists() else None


def log_results_script() -> Path:
    script = slsb_dir() / "scripts" / "log_results.py"
    if not script.is_file():
        raise SlsbNotFound(f"{script} not found -- set SLSB_DIR to the SLSB-benchmark checkout")
    return script


def slsb_version(command: list[str] | None = None) -> str:
    """e.g. "0.5.0" from `slsb --version`."""
    out = subprocess.run(
        [*(command or slsb_command()), "--version"], capture_output=True, text=True, check=False
    )
    match = re.search(r"(\d+\.\d+\.\d+)", out.stdout + out.stderr)
    if not match:
        raise SlsbNotFound(f"could not read a version from `slsb --version`: {out.stdout!r}")
    return match.group(1)


def require_version(expected: str, command: list[str] | None = None) -> str:
    """Return the installed version, or raise if it is not `expected`."""
    have = slsb_version(command)
    if have != expected:
        raise SlsbNotFound(
            f"slsb {have} is installed but benchmark.slsb_version is {expected}: scores from "
            f"different protocol versions are not comparable. Check out the matching tag of "
            f"SLSB-benchmark (git checkout v{expected}) or change benchmark.slsb_version."
        )
    return have


# The first slsb whose upstream loader re-attaches PE-CoPT adapters (pecopt.json). An older one
# loads a PE checkpoint with plain from_pretrained -- the frozen base model -- and would score
# that under the PE run's name.
PE_CAPABLE_SLSB = "0.5.1"
# The first slsb that also rebuilds a GC-LoRA checkpoint's CNN stem LoRA ("stem": true); 0.5.1
# refuses such a checkpoint (unexpected tensors).
STEM_CAPABLE_SLSB = "0.5.2"
# The first slsb that attaches GC-LoRA to a wav2vec 2.0 encoder (XLS-R, wav2vec2: patch
# "wav2vec2-out-proj-forward-hook-v1"); older ones know WavLM's patch only and refuse it.
WAV2VEC2_CAPABLE_SLSB = "0.5.3"
# The first slsb that attaches residual adapters to a wav2vec 2.0 encoder (patch
# "wav2vec2-residual-adapter-forward-v1").
WAV2VEC2_ADAPTER_CAPABLE_SLSB = "0.5.6"
# The first slsb that loads plain LoRA ("method": "lora", WavLM), and the first that also loads
# it on a wav2vec 2.0 encoder (patch "wav2vec2-attention-lora-linear-v1").
LORA_CAPABLE_SLSB = "0.5.5"
WAV2VEC2_LORA_CAPABLE_SLSB = "0.5.7"


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", version)[:3])


def require_pe_capable(upstream, version: str) -> None:
    """Refuse to evaluate a PE-CoPT checkpoint (a directory holding pecopt.json) with an slsb
    that cannot load its adapters, or one whose adapters never trained (a head-only warm-up:
    its encoder is exactly the frozen base, so its scores would be the base model's)."""
    import json

    from pipeline.common.checkpoints import PECOPT_FILE

    record_path = Path(upstream) / PECOPT_FILE
    if not record_path.is_file():
        return
    if _version_tuple(version) < _version_tuple(PE_CAPABLE_SLSB):
        raise SlsbNotFound(
            f"{upstream} is a PE-CoPT checkpoint, and slsb {version} cannot load its adapters "
            f"(it would score the frozen base model). It needs slsb >= {PE_CAPABLE_SLSB}."
        )
    record = json.loads(record_path.read_text())
    if record.get("stem") and _version_tuple(version) < _version_tuple(STEM_CAPABLE_SLSB):
        raise SlsbNotFound(
            f"{upstream} has a CNN stem LoRA, which slsb {version} cannot load. It needs slsb "
            f">= {STEM_CAPABLE_SLSB}."
        )
    if record.get("encoder_class") == "Wav2Vec2Model" and _version_tuple(version) < _version_tuple(
        WAV2VEC2_CAPABLE_SLSB
    ):
        raise SlsbNotFound(
            f"{upstream} has PE-CoPT adapters on a wav2vec 2.0 encoder, which slsb {version} "
            f"cannot load. It needs slsb >= {WAV2VEC2_CAPABLE_SLSB}."
        )
    if (
        record.get("encoder_class") == "Wav2Vec2Model"
        and record.get("method") == "residual_adapter"
        and _version_tuple(version) < _version_tuple(WAV2VEC2_ADAPTER_CAPABLE_SLSB)
    ):
        raise SlsbNotFound(
            f"{upstream} has residual adapters on a wav2vec 2.0 encoder, which slsb {version} "
            f"cannot load. It needs slsb >= {WAV2VEC2_ADAPTER_CAPABLE_SLSB}."
        )
    if record.get("method") == "lora" and _version_tuple(version) < _version_tuple(
        LORA_CAPABLE_SLSB
    ):
        raise SlsbNotFound(
            f"{upstream} has LoRA adapters, which slsb {version} cannot load. It needs slsb "
            f">= {LORA_CAPABLE_SLSB}."
        )
    if (
        record.get("encoder_class") == "Wav2Vec2Model"
        and record.get("method") == "lora"
        and _version_tuple(version) < _version_tuple(WAV2VEC2_LORA_CAPABLE_SLSB)
    ):
        raise SlsbNotFound(
            f"{upstream} has LoRA adapters on a wav2vec 2.0 encoder, which slsb {version} "
            f"cannot load. It needs slsb >= {WAV2VEC2_LORA_CAPABLE_SLSB}."
        )
    if not record.get("lora_b_abs_max"):
        raise SlsbNotFound(
            f"{upstream}: its adapters never trained (B is still zero: a head-only warm-up), so "
            f"its encoder is the frozen base model -- benchmark that with FROZEN=1 instead."
        )


def require_adapters_loaded(upstream, summary: dict) -> None:
    """For a PE-CoPT checkpoint, slsb's results must say it loaded these adapters: the loader
    it records (upstream_loader) and the adapter file's sha256. Anything else means the scores
    may be the frozen base model's, or another checkpoint's."""
    import json

    from pipeline.common.checkpoints import PECOPT_FILE

    record_path = Path(upstream) / PECOPT_FILE
    if not record_path.is_file():
        return
    record = json.loads(record_path.read_text())
    expected = (f"pecopt:{record['method']}:v{record['format_version']}", record["sha256"])
    found = (summary.get("upstream_loader"), summary.get("adapter_sha256"))
    if found != expected:
        raise SlsbNotFound(
            f"slsb's results for {upstream} do not show its adapters were loaded: they record "
            f"upstream_loader={found[0]!r}, adapter_sha256={found[1]!r}; expected {expected}."
        )


def loader_warnings(stderr: str) -> list[str]:
    """Lines where transformers says it ignored or freshly initialised weights while loading
    an upstream: on a checkpoint that should load exactly, a sign the scores are not its own."""
    flags = ("were not used", "newly initialized", "were not initialized")
    return [line for line in stderr.splitlines() if any(f in line for f in flags)]


if __name__ == "__main__":  # make check-slsb
    import sys

    try:
        command = slsb_command()
        print(f"{command[0]}: slsb {slsb_version(command)}")
    except SlsbNotFound as e:
        sys.exit(f"ERROR: {e}")
