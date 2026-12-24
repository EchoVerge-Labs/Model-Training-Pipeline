"""How far each layer of an adapted encoder moved from the frozen base model.

Full CoPT changes every transformer weight (and the CNN when it trains); PE-CoPT keeps the
weights and adds branches, so weights cannot be compared across methods. This compares
what the layers output instead: the same held-out clips go through the base model and each
adapted checkpoint, and for every hidden state (0 = CNN + feature projection, 1..N = the
transformer layers) it reports, per language,

  1 - CKA     1 - linear CKA (Kornblith et al. 2019) between the base and adapted features
              of the same frames: 0 when the layer's representation is the base one up to a
              rotation and scale, larger the further it moved
  rel_change  ||h_adapted - h_base|| / ||h_base|| over the same frames

Clips come from the data id's dev split (held out from training), cropped to the first
--seconds and run one at a time (no padding). Writes drift.csv, drift.json and drift.png.

    python -m pipeline.eval.layer_drift --out reports/layer-drift/<name> \\
        --model full-copt=models/<run> --model gclora=models/<run>/checkpoint-<N>
"""

import argparse
import json
import random
from pathlib import Path

import soundfile as sf
import torch

from pipeline.common.checkpoints import PECOPT_FILE

LANGUAGES = ("sinhala", "tamil")


def load_encoder(path: str, device):
    """The encoder at `path` (a hub id or a checkpoint dir), PE-CoPT adapters included,
    frozen in eval mode."""
    from transformers import AutoModel

    record_path = Path(path) / PECOPT_FILE
    if not record_path.is_file():
        return AutoModel.from_pretrained(path).to(device).eval().requires_grad_(False)

    from pipeline.pecopt import PECoPTConfig, apply_pecopt, load_encoder_state

    record = json.loads(record_path.read_text())
    if record["method"] == "residual_adapter":
        config = PECoPTConfig(
            method="residual_adapter",
            adapter_bottleneck_dim=record["bottleneck_dim"],
            adapter_placement=record["placement"],
            adapter_cnn=record.get("cnn", False),
        )
    elif record["method"] == "lora":
        config = PECoPTConfig(
            method="lora",
            lora_rank=record["rank"],
            lora_alpha=record["alpha"],
            lora_target_modules=record["target_modules"],
        )
    else:
        config = PECoPTConfig(
            method=record["method"],
            gc_lora_rank=record["rank"],
            gc_lora_alpha=record["alpha"],
            gc_lora_kernel_size=record["kernel_size"],
            gc_lora_dropout=record["dropout"],
            gc_lora_norm=record["norm"],
            gc_lora_conv=record.get("conv", True),
            gc_lora_stem=record.get("stem", False),
        )
    encoder = AutoModel.from_pretrained(path)
    apply_pecopt(encoder, config)  # the module for WavLM or XLS-R is picked by encoder class
    load_encoder_state(encoder, path)
    return encoder.to(device).eval().requires_grad_(False)


def pick_clips(manifest: Path, audio_root: Path, per_language: int, seed: int) -> dict:
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    clips = {}
    for language in LANGUAGES:
        paths = sorted(str(audio_root / r["filename"]) for r in rows if r["language"] == language)
        random.Random(seed).shuffle(paths)
        clips[language] = paths[:per_language]
    return clips


class Stats:
    """Streaming sums for linear CKA and the relative change of one (layer, language)."""

    def __init__(self, dim, device):
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)
        self.n = 0
        self.sx, self.sy = z(dim), z(dim)
        self.xx, self.yy, self.xy = z(dim, dim), z(dim, dim), z(dim, dim)
        self.diff2 = self.base2 = 0.0

    def add(self, x, y):  # (frames, dim) each, base and adapted
        x, y = x.double(), y.double()
        self.n += x.shape[0]
        self.sx += x.sum(0)
        self.sy += y.sum(0)
        self.xx += x.T @ x
        self.yy += y.T @ y
        self.xy += x.T @ y
        self.diff2 += (y - x).pow(2).sum().item()
        self.base2 += x.pow(2).sum().item()

    def result(self) -> dict:
        mx, my = self.sx / self.n, self.sy / self.n
        cxx = self.xx - self.n * torch.outer(mx, mx)
        cyy = self.yy - self.n * torch.outer(my, my)
        cxy = self.xy - self.n * torch.outer(mx, my)
        cka = (cxy.norm() ** 2 / (cxx.norm() * cyy.norm())).item()
        return {"one_minus_cka": 1.0 - cka, "rel_change": (self.diff2 / self.base2) ** 0.5}


@torch.no_grad()
def hidden_states(encoder, extractor, wav, device):
    inputs = extractor(wav, sampling_rate=16000, return_tensors="pt")
    out = encoder(inputs["input_values"].to(device), output_hidden_states=True)
    return [h[0].float() for h in out.hidden_states]  # each (frames, dim)


def drift(base: str, models: dict, clips: dict, seconds: float, device) -> list[dict]:
    from transformers import AutoFeatureExtractor

    extractor = AutoFeatureExtractor.from_pretrained(base)
    audio = {
        lang: [sf.read(p, dtype="float32")[0][: int(16000 * seconds)] for p in paths]
        for lang, paths in clips.items()
    }
    base_model = load_encoder(base, device)
    reference = {
        lang: [hidden_states(base_model, extractor, w, device) for w in wavs]
        for lang, wavs in audio.items()
    }
    del base_model
    rows = []
    for name, path in models.items():
        encoder = load_encoder(path, device)
        for lang, wavs in audio.items():
            stats = None
            for wav, ref in zip(wavs, reference[lang]):
                hs = hidden_states(encoder, extractor, wav, device)
                if stats is None:
                    stats = [Stats(h.shape[-1], device) for h in hs]
                for s, x, y in zip(stats, ref, hs):
                    s.add(x, y)
            for layer, s in enumerate(stats):
                rows.append({"model": name, "language": lang, "layer": layer, **s.result()})
        del encoder
        torch.cuda.empty_cache()
    return rows


def plot(rows: list[dict], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(r["model"] for r in rows))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for col, lang in enumerate(LANGUAGES):
        for row, (key, label) in enumerate(
            (("one_minus_cka", "1 - CKA vs base"), ("rel_change", "relative change vs base"))
        ):
            ax = axes[row][col]
            for model in models:
                pts = [r for r in rows if r["model"] == model and r["language"] == lang]
                ax.plot(
                    [r["layer"] for r in pts], [r[key] for r in pts], marker="o", ms=3, label=model
                )
            ax.set_title(f"{lang}: {label}")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
            if row == 1:
                ax.set_xlabel("hidden state (0 = CNN + projection, 1-24 = transformer layers)")
    axes[0][0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", default="microsoft/wavlm-large")
    parser.add_argument("--model", action="append", required=True, help="NAME=PATH, repeatable")
    parser.add_argument("--manifest", default="data/manifests/si-ta-200h/dev.jsonl")
    parser.add_argument("--audio-root", default="data/raw")
    parser.add_argument("--clips", type=int, default=60, help="per language")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    models = dict(m.split("=", 1) for m in args.model)
    clips = pick_clips(Path(args.manifest), Path(args.audio_root), args.clips, args.seed)
    rows = drift(args.base, models, clips, args.seconds, torch.device("cuda"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "drift.csv", "w") as f:
        f.write("model,language,layer,one_minus_cka,rel_change\n")
        f.writelines(
            f"{r['model']},{r['language']},{r['layer']},"
            f"{r['one_minus_cka']:.6f},{r['rel_change']:.6f}\n"
            for r in rows
        )
    (out / "drift.json").write_text(
        json.dumps(
            {
                "base": args.base,
                "models": models,
                "clips": clips,
                "seconds": args.seconds,
                "rows": rows,
            },
            indent=1,
        )
    )
    plot(rows, out / "drift.png", f"Layer drift from {args.base} ({args.clips} dev clips/language)")
    print(f"wrote {out}/drift.csv, drift.json, drift.png")


if __name__ == "__main__":
    main()
