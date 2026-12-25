"""Which weights are analysed, and proof that profiling left the model as it was.

transformers' wav2vec2, HuBERT and WavLM encoders all keep their transformer blocks in
`<backbone>.encoder.layers` with the self-attention at `layer.attention` and its four
projections as nn.Linear `q_proj`, `k_proj`, `v_proj`, `out_proj` -- the same modules
pipeline.pecopt's LoRA targets by name -- and the feed-forward block at `layer.feed_forward`
with nn.Linear `intermediate_dense` (fc1) and `output_dense` (fc2). So one function finds them for every model; only
the SSL objective that produces the gradients is model-specific.
"""

import hashlib

import torch

from pipeline.gradprofile.scoring import ATTENTION_PROJECTIONS, PROJECTIONS, Target


def attention_projection_targets(model, backbone, projections: list[str]) -> list[Target]:
    """The weight matrix of every requested projection in every encoder layer.

    Only `.weight` (the matrix a LoRA wraps); biases, layer norms, the positional
    convolution and the CNN are left out, and the FFN unless its matrices are requested.
    Raises if a layer lacks one of the projections.
    """
    unknown = [p for p in projections if p not in PROJECTIONS]
    if unknown or not projections:
        raise ValueError(
            f"projections must be a non-empty subset of {PROJECTIONS}, got {projections}"
        )
    names = {id(p): n for n, p in model.named_parameters()}
    targets = []
    for index, layer in enumerate(backbone.encoder.layers):
        for proj in projections:
            block = "attention" if proj in ATTENTION_PROJECTIONS else "feed_forward"
            linear = getattr(getattr(layer, block, None), proj, None)
            if not isinstance(linear, torch.nn.Linear):
                raise TypeError(f"encoder layer {index} has no {block}.{proj} nn.Linear")
            targets.append(Target(index, proj, names[id(linear.weight)], linear.weight))
    return targets


def only_targets_require_grad(model, targets: list[Target]) -> None:
    """Gradients are wanted for the analysed matrices only. Everything else is frozen, which
    saves the memory and time of their .grad buffers and changes no analysed gradient (a
    parameter's gradient does not depend on whether other parameters want theirs)."""
    model.requires_grad_(False)
    for t in targets:
        t.param.requires_grad_(True)


def fingerprint(model) -> str:
    """sha256 over the exact bytes of every parameter and buffer, in state_dict order: equal
    before and after profiling means no weight changed by even one bit."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict(keep_vars=False).items():
        digest.update(name.encode())
        t = tensor.detach().cpu().contiguous().reshape(-1)  # 0-d tensors cannot be re-viewed
        digest.update(str(t.dtype).encode())
        digest.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return digest.hexdigest()
