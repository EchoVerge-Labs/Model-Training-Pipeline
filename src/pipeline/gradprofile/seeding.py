"""Per-batch seeding: every random draw of a batch (masks, negatives, Gumbel noise, dropout)
is a function of (seed, stream, batch index) only."""

import hashlib
import random

import numpy as np
import torch


def batch_seed(seed: int, stream: str, index: int) -> int:
    """The seed of batch `index` of `stream` (a language, or "head-warmup"), so batch b is
    the same whether or not other batches ran before it."""
    digest = hashlib.sha256(f"{seed}/{stream}/{index}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # transformers' _compute_mask_indices / _sample_negative_indices
    torch.manual_seed(seed)  # Gumbel noise (and dropout, if on); all devices
