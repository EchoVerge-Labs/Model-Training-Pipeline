"""Build a WavLM checkpoint that holds only part of what full CoPT changed.

    python scripts/graft_checkpoint.py --adapted models/<run>/checkpoint-N --out models/graft/ffn --parts ffn
    ... --parts attn_out            only the attention output projections
    ... --parts attn                every attention tensor
    ... --parts attn_proj ffn --rank 64    the weights a rank-64 LoRA could reach, cut to rank 64
    ... --parts all --blend 0.5     halfway between the base and the adapted model

Each selected tensor becomes base + blend * change, the others stay the base model's. The
result is a plain WavLMModel folder that slsb loads as usual. Scoring these shows which part
of the network carries full CoPT's gain, before a parameter-efficient method is built for it.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import torch

PARTS = {
    "attn_out": r"^encoder\.layers\.\d+\.attention\.out_proj\.",
    "attn_proj": r"^encoder\.layers\.\d+\.attention\.(q|k|v|out)_proj\.",
    "attn": r"^encoder\.layers\.\d+\.attention\.",
    "ffn": r"^encoder\.layers\.\d+\.feed_forward\.",
    "all": r"",
}


def low_rank(delta: torch.Tensor, rank: int) -> torch.Tensor:
    """The closest rank-`rank` matrix to `delta` (truncated SVD)."""
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    return (u[:, :rank] * s[:rank]) @ vh[:rank]


def graft(base: dict, adapted: dict, parts: list[str], rank: int | None, blend: float) -> dict:
    """base + blend * (adapted - base) on the tensors `parts` selects, base elsewhere. With a
    rank, only 2-D weights are grafted, each change cut to that rank: a LoRA has no biases."""
    if base.keys() != adapted.keys():
        raise ValueError(f"different tensors: {sorted(base.keys() ^ adapted.keys())[:5]}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    for name, b in base.items():
        picked = any(re.search(PARTS[p], name) for p in parts)
        if not picked or (rank is not None and b.dim() != 2):
            out[name] = b.clone()
            continue
        a = adapted[name]
        if rank is None and blend == 1.0:
            out[name] = a.clone()  # exact, with no rounding from base + (a - base)
            continue
        delta = a.float() - b.float()
        if rank is not None:
            delta = low_rank(delta.to(device), rank).cpu()
        out[name] = (b.float() + blend * delta).to(b.dtype)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="microsoft/wavlm-large")
    parser.add_argument("--adapted", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--parts", nargs="+", required=True, choices=sorted(PARTS))
    parser.add_argument("--rank", type=int)
    parser.add_argument("--blend", type=float, default=1.0)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"ERROR: {args.out} exists")

    from transformers import WavLMModel

    base = WavLMModel.from_pretrained(args.base).state_dict()
    model = WavLMModel.from_pretrained(args.adapted)
    grafted = graft(base, model.state_dict(), args.parts, args.rank, args.blend)
    changed = sum(not torch.equal(grafted[k], base[k]) for k in base)
    model.load_state_dict(grafted)

    tmp = args.out.with_name(args.out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    shutil.copy2(Path(args.adapted) / "preprocessor_config.json", tmp)
    record = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (tmp / "graft.json").write_text(json.dumps({**record, "tensors_changed": changed}, indent=2))
    tmp.rename(args.out)  # only a finished folder gets the final name
    print(f"{args.out}: {changed} of {len(base)} tensors changed")


if __name__ == "__main__":
    main()
