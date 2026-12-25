"""Model-agnostic gradient sensitivity scoring, ranking and layer selection.

Nothing here knows which encoder or SSL objective produced the gradients: the caller hands
over a list of `Target`s (a parameter, the zero-based layer it belongs to and the projection
it is), runs its own forward/backward, and calls `collect`. The same code therefore serves
XLS-R / wav2vec2 (pipeline.gradprofile.contrastive) and, later, WavLM or HuBERT with their
own objective module.

Per batch and per (layer, projection) three sums are kept, in float64 from FP32 gradients:

    sumsq   sum g^2           numel   number of weights
    abs_wg  sum |w * g|

from which a layer's per-batch scores follow over the analysed projections P of that layer:

    RMS     sqrt( sum_P sumsq / sum_P numel )       (primary)
    Taylor  sum_P abs_wg / sum_P numel  = mean |w * g|  (secondary, first-order Taylor)

A language's profile is the mean of the per-batch scores over its valid batches; a
normalised profile divides it by its sum over layers; the bilingual profile is the equally
weighted mean of the normalised Sinhala and Tamil profiles.

Layer indices are zero-based everywhere in code (0..L-1, the index into encoder.layers);
`layer_number = index + 1` (1..L) is only for people.
"""

from dataclasses import dataclass, field

import numpy as np
import torch

# The weight matrices a profile can analyse, by their nn.Linear name in an encoder layer:
# the four attention projections (layer.attention) and the feed-forward block's two
# (layer.feed_forward: intermediate_dense = fc1, output_dense = fc2). The default and the
# LoRA question are about attention; the FFN pair is there so a profile can also score
# the feed-forward block and whole layers (e.g. to compare with full-CoPT weight changes).
ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj")
FFN_PROJECTIONS = ("intermediate_dense", "output_dense")
PROJECTIONS = ATTENTION_PROJECTIONS + FFN_PROJECTIONS
METRICS = ("rms", "taylor")
# Status of one (layer, projection) gradient in one batch.
OK, ZERO, NONFINITE, MISSING = "ok", "zero", "nonfinite", "missing"


@dataclass(frozen=True)
class Target:
    """One analysed weight matrix."""

    layer: int  # zero-based index into encoder.layers
    projection: str  # one of PROJECTIONS
    name: str  # its name in model.named_parameters()
    param: torch.nn.Parameter = field(repr=False, compare=False)


@dataclass
class BatchGrads:
    """The gradient statistics of one batch, as (num_layers, num_projections) arrays."""

    sumsq: np.ndarray
    abs_wg: np.ndarray
    numel: np.ndarray
    status: np.ndarray  # dtype object: OK / ZERO / NONFINITE / MISSING

    @property
    def finite(self) -> bool:
        return not np.isin(self.status, (NONFINITE, MISSING)).any()

    def problems(self, projections) -> list[str]:
        """'layer 5 (#6) v_proj: zero', ... for every gradient that is not OK."""
        out = []
        for layer, p in zip(*np.nonzero(self.status != OK)):
            out.append(f"layer {layer} (#{layer + 1}) {projections[p]}: {self.status[layer, p]}")
        return out


def collect(targets: list[Target], num_layers: int, projections: list[str]) -> BatchGrads:
    """Read the gradients of `targets` (after one backward) into a BatchGrads.

    Gradients are cast to FP32 before anything is computed and the sums are taken in
    float64, so neither bf16 gradients nor a sum over a million weights lose precision. A
    target whose .grad is None is MISSING (it took no part in the loss -- e.g. a layer
    LayerDrop skipped); one with any NaN/Inf is NONFINITE (its sums are NaN); one whose
    gradient is exactly zero is ZERO.
    """
    shape = (num_layers, len(projections))
    sumsq = np.full(shape, np.nan)
    abs_wg = np.full(shape, np.nan)
    numel = np.zeros(shape, dtype=np.int64)
    status = np.full(shape, MISSING, dtype=object)
    col = {p: i for i, p in enumerate(projections)}
    for t in targets:
        i, j = t.layer, col[t.projection]
        numel[i, j] = t.param.numel()
        g = t.param.grad
        if g is None:
            continue
        g = g.detach().float()
        if not bool(torch.isfinite(g).all()):
            status[i, j] = NONFINITE
            continue
        g64 = g.double()
        sumsq[i, j] = float(g64.pow(2).sum())
        abs_wg[i, j] = float((t.param.detach().double() * g64).abs().sum())
        status[i, j] = ZERO if sumsq[i, j] == 0.0 else OK
    return BatchGrads(sumsq, abs_wg, numel, status)


def layer_scores(sumsq, abs_wg, numel, metric: str, columns=None) -> np.ndarray:
    """Per-layer score of one or many batches: arrays (..., L, P) -> (..., L).

    `columns` restricts the score to some of the collected projections (indices into P),
    so a profile collected on q,k,v,o can be re-scored for q,v alone without new gradients.
    """
    if columns is not None:
        sumsq, abs_wg, numel = sumsq[..., columns], abs_wg[..., columns], numel[..., columns]
    n = numel.sum(axis=-1).astype(np.float64)
    if metric == "rms":
        return np.sqrt(sumsq.sum(axis=-1) / n)
    if metric == "taylor":
        return abs_wg.sum(axis=-1) / n
    raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")


def rms(grads: list[torch.Tensor]) -> float:
    """RMS of the gradients of one layer: sqrt(sum g^2 / number of weights) (reference
    implementation of the `rms` metric for a list of tensors)."""
    g = [x.detach().double() for x in grads]
    return float(torch.sqrt(sum(x.pow(2).sum() for x in g) / sum(x.numel() for x in g)))


def taylor(weights: list[torch.Tensor], grads: list[torch.Tensor]) -> float:
    """mean |w * g| over one layer's weights (reference implementation of `taylor`)."""
    prods = [(w.detach().double() * g.detach().double()).abs() for w, g in zip(weights, grads)]
    return float(sum(p.sum() for p in prods) / sum(p.numel() for p in prods))


def normalize(scores: np.ndarray) -> np.ndarray:
    """Scores divided by their sum over layers (a profile that sums to 1)."""
    scores = np.asarray(scores, dtype=np.float64)
    total = scores.sum(axis=-1, keepdims=True)
    if not np.all(np.isfinite(scores)) or np.any(total <= 0):
        raise ValueError(f"cannot normalise scores with sum {total.ravel()} ({scores})")
    return scores / total


def combine(normalized: dict[str, np.ndarray]) -> np.ndarray:
    """The bilingual profile: the equally weighted mean of each language's normalised profile
    (so neither language counts more for having larger raw gradients or more batches)."""
    if len(normalized) < 2:
        raise ValueError("a combined profile needs at least two languages")
    return np.mean(np.stack(list(normalized.values())), axis=0)


def ranking(scores: np.ndarray) -> np.ndarray:
    """Zero-based layer indices from most to least sensitive (ties: lower index first)."""
    return np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")


def ranks(scores: np.ndarray) -> np.ndarray:
    """rank[layer] = 1 for the most sensitive layer ... L for the least."""
    order = ranking(scores)
    out = np.empty(len(order), dtype=np.int64)
    out[order] = np.arange(1, len(order) + 1)
    return out


def top_k(scores: np.ndarray, k: int) -> list[int]:
    """The k most sensitive layers' zero-based indices, in ascending layer order."""
    n = len(scores)
    if not 1 <= k <= n:
        raise ValueError(f"top-k must be between 1 and {n} layers, got {k}")
    return sorted(int(i) for i in ranking(scores)[:k])


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks with ties sharing their mean rank (as Spearman's rho needs)."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        r[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b) -> float:
    """Spearman's rank correlation (ties averaged); NaN when either side is constant."""
    ra, rb = _average_ranks(a), _average_ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def overlap(a: list[int], b: list[int]) -> float:
    """|a & b| / |a| for two selections of the same size."""
    return len(set(a) & set(b)) / len(a)


def prefix_sizes(n: int) -> list[int]:
    """1, 2, 4, 8, ... below n, then n: the batch counts ranking stability is checked at."""
    sizes, k = [], 1
    while k < n:
        sizes.append(k)
        k *= 2
    return sizes + [n] if n > 0 else []
