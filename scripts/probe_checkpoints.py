"""Score checkpoint folders with the ASR proxy that `make ckpt` ranks milestones on.

    python scripts/probe_checkpoints.py --out logs/graft/probe.json models/graft/ffn models/graft/attn

Same slsb, task, seed and dev CER as checkpoint selection, so the scores compare with the
runs' checkpoint_selection.json. About 35 minutes each. Scores are saved one by one and
finished folders are skipped, so it can be stopped and started again.
"""

import argparse
import json
from pathlib import Path

import yaml

from pipeline.eval.select_checkpoint import evaluate_checkpoint, find_slsb


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", default="params-wavlm.yaml")
    args = parser.parse_args()

    missing = [str(c) for c in args.checkpoints if not (c / "model.safetensors").is_file()]
    if missing:
        raise SystemExit(f"ERROR: no model.safetensors in {missing}")
    raw = yaml.safe_load(Path(args.config).read_text())
    sel = raw["checkpoint_selection"]
    slsb = find_slsb(str(raw["benchmark"]["slsb_version"]))
    scores = json.loads(args.out.read_text()) if args.out.exists() else {}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    failed = []
    for ckpt in args.checkpoints:
        if str(ckpt) not in scores:
            score = evaluate_checkpoint(
                ckpt, sel["proxy_task"], sel["proxy_seed"], sel["proxy_data_dir"], slsb
            )
            if score == float("inf"):  # not saved, so the next start tries it again
                failed.append(str(ckpt))
                continue
            scores[str(ckpt)] = score
            args.out.write_text(json.dumps(scores, indent=2))
        print(f"{ckpt}: {sel['proxy_task']} score = {scores[str(ckpt)]:.4f}", flush=True)
    if failed:
        raise SystemExit(f"ERROR: the proxy eval failed for {', '.join(failed)}")


if __name__ == "__main__":
    main()
