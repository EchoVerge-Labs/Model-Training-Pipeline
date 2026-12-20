"""Read tensors straight from a checkpoint's weight file, to check what from_pretrained loaded."""

import json
from pathlib import Path

import torch

_WEIGHT_FILES = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin")


def checkpoint_tensors(checkpoint: str, keys: list[str]) -> dict[str, torch.Tensor] | None:
    """The tensors `keys` as stored in the checkpoint's weight file(s); None if no weight
    file can be found (then only from_pretrained's loading report is checked)."""
    from transformers.utils import cached_file

    path = None
    for name in _WEIGHT_FILES:
        local = Path(checkpoint) / name
        if local.is_file():
            path = str(local)
        else:
            path = cached_file(checkpoint, name, _raise_exceptions_for_missing_entries=False)
        if path:
            break
    if not path:
        return None
    if path.endswith(".index.json"):
        index = json.loads(Path(path).read_text())["weight_map"]
        files = {index[k] for k in keys if k in index}
        out = {}
        for f in files:
            out.update(_read_weights(str(Path(path).parent / f), keys))
        return out
    return _read_weights(path, keys)


def _read_weights(path: str, keys: list[str]) -> dict[str, torch.Tensor]:
    if path.endswith(".safetensors"):
        from safetensors import safe_open

        with safe_open(path, framework="pt") as f:
            stored = set(f.keys())
            return {k: f.get_tensor(k) for k in keys if k in stored}
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return {k: state[k] for k in keys if k in state}
