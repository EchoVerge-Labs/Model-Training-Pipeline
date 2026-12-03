"""GC-LoRA, gated convolutional LoRA (arXiv 2606.10464; code github.com/balaji1312/gc_lora).

A parallel branch on the input z (B, T, D) of each encoder layer's attention output
projection W_o: out = W_o z + b + GCLoRA(z). Inside the rank-r bottleneck it runs a
Conformer-style gated depthwise-separable convolution over time:

    h   = A z                                       (D -> r, no bias)
    g   = GLU(PointConv_r->2r(h))
    c   = Dropout(PointConv_r->r(SiLU(Norm(DepthConv_k(g)))))
    out = (alpha / r) * B (h + c)                   (r -> D, no bias; B starts at zero)

The module mirrors the official `GCLora` (src/models/peft.py L62-137 at 4c278d2): same layer
names, no biases, the same init (A kaiming-uniform a=sqrt(5), B zeros, pointwise convs
xavier-uniform, depthwise kaiming-normal), dropout after the second pointwise conv inside
the internal residual. Because B starts at zero the model is unchanged at step 0.

One deliberate deviation: the official forward takes no padding mask (Whisper's encoder input
is always a fixed 30 s), so on padded WavLM / XLS-R batches padded frames would leak into the
k-tap convolution and into the GroupNorm statistics. Given a frame mask, this module zeroes
the low-rank features at padded frames before the convolutions, computes the norm's
statistics over valid frames only (in fp32), and zeroes its output at padded frames, so the
valid frames of a padded batch get exactly what each utterance gets on its own. Without a
mask it computes what the official module computes.
"""

import math

import torch
from torch import nn

# Bumped whenever a change alters what a saved adapter means (pecopt.json records it, and the
# SLSB loader refuses a format it does not know).
FORMAT_VERSION = 1


class GCLoRAModule(nn.Module):
    """The GC-LoRA branch for one D -> D projection. forward(z, mask) -> (B, T, D)."""

    def __init__(
        self,
        in_dim: int,
        rank: int = 8,
        alpha: float = 128.0,
        kernel_size: int = 31,
        dropout: float = 0.1,
        norm: str = "masked_gn",
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        if norm not in ("masked_gn", "ln"):
            raise ValueError(f"unknown GC-LoRA norm {norm!r}")
        self.rank, self.norm_kind = rank, norm
        self.scaling = alpha / rank

        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.pointwise_conv1 = nn.Conv1d(rank, 2 * rank, kernel_size=1, bias=False)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(
            rank, rank, kernel_size, stride=1, padding=kernel_size // 2, groups=rank, bias=False
        )
        self.norm = nn.GroupNorm(1, rank) if norm == "masked_gn" else nn.LayerNorm(rank)
        self.act = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(rank, rank, kernel_size=1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.lora_B = nn.Linear(rank, in_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        nn.init.xavier_uniform_(self.pointwise_conv1.weight)
        nn.init.kaiming_normal_(self.depthwise_conv.weight)
        nn.init.xavier_uniform_(self.pointwise_conv2.weight)
        self.norm.reset_parameters()

    def _masked_group_norm(self, h: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        """GroupNorm(1, r) on (B, r, T) with one mean/variance per utterance over its valid
        frames and all r channels, computed in fp32; then the per-channel affine."""
        x = h.float()
        if valid is None:
            mean = x.mean(dim=(1, 2), keepdim=True)
            var = x.var(dim=(1, 2), unbiased=False, keepdim=True)
        else:
            m = valid[:, None, :].to(x.dtype)  # (B, 1, T)
            n = (m.sum(dim=(1, 2), keepdim=True) * x.shape[1]).clamp_min(1.0)
            mean = (x * m).sum(dim=(1, 2), keepdim=True) / n
            var = (((x - mean) * m) ** 2).sum(dim=(1, 2), keepdim=True) / n
        x = (x - mean) * torch.rsqrt(var + self.norm.eps)
        x = x * self.norm.weight.float()[None, :, None] + self.norm.bias.float()[None, :, None]
        return x.to(h.dtype)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """z: (B, T, D). mask: (B, T), true/1 at valid frames, or None (all valid)."""
        valid = None if mask is None else mask.to(torch.bool)
        h = self.lora_A(z)  # (B, T, r)
        if valid is not None:
            h = h * valid[..., None].to(h.dtype)
        h = h.transpose(1, 2)  # (B, r, T)
        residual = h

        c = self.glu(self.pointwise_conv1(h))  # zero stays zero: no biases
        c = self.depthwise_conv(c)
        if self.norm_kind == "masked_gn":
            c = self._masked_group_norm(c, valid)
        else:
            c = self.norm(c.transpose(1, 2)).transpose(1, 2)  # per frame, over r channels
        c = self.dropout(self.pointwise_conv2(self.act(c)))

        out = self.lora_B((residual + c).transpose(1, 2)) * self.scaling
        if valid is not None:
            out = out * valid[..., None].to(out.dtype)
        return out


def gc_lora_module(config, dim: int) -> GCLoRAModule:
    """A GCLoRAModule for a dim -> dim projection with the run's pecopt settings."""
    return GCLoRAModule(
        dim,
        rank=config.gc_lora_rank,
        alpha=config.gc_lora_alpha,
        kernel_size=config.gc_lora_kernel_size,
        dropout=config.gc_lora_dropout,
        norm=config.gc_lora_norm,
    )


def inject_into_model(model, config) -> int:
    """Template: wrap the attention output projection of every encoder layer."""
    raise NotImplementedError("GC-LoRA: injection not implemented yet")
