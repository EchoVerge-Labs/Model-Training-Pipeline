# GC-LoRA continued pre-training (PE-CoPT)

GC-LoRA (gated convolutional LoRA, [arXiv 2606.10464](https://arxiv.org/abs/2606.10464),
code [balaji1312/gc_lora](https://github.com/balaji1312/gc_lora)) is the first
parameter-efficient method of `pretrain.pecopt`. Instead of updating every transformer weight
(full CoPT), the run freezes the whole encoder and trains small branches inside it, plus the
masked-prediction head. Supported for **WavLM** (masked-prediction trainer); XLS-R / wav2vec2
come later.

## Where the branches sit

One branch per transformer layer, in parallel with the attention output projection W_o
(all 24 layers of WavLM-Large), on W_o's input z:

```
out = W_o z + b + (alpha / r) * B (h + Dropout(PW2(SiLU(Norm(DW_31(GLU(PW1(h))))))))
h   = A z
```

- Rank r = 8, alpha = 128 (scaling 16), depthwise kernel 31 (about 620 ms at 20 ms frames),
  as in the released code. B starts at zero, so step 0 is exactly the base model.
- Norm: GroupNorm with its statistics over valid frames only (`masked_gn`, default), or a
  per-frame LayerNorm (`gc_lora_norm: ln`). Padded frames never reach the convolution.
- Trainable: 404,160 adapter parameters, plus the 512,500 of the new head. Frozen: the CNN,
  the feature projection, the positional convolution and every transformer weight.
- `gc_lora_conv: false` drops the gated convolution (plain A -> B on z, 393,216 params): the
  LoRA-Output control.

Code: `src/pipeline/pecopt/gc_lora.py` (module, WavLM attention patch, save/load);
settings: `src/pipeline/pecopt/config.py`.

## Training schedule

- The head trains alone for `head_warmup_updates` (500): it starts random while the
  adapters start at zero, so their first gradients would otherwise chase a random head.
- Then the adapters get their own tri-stage schedule over the remaining updates, peaking at
  `adapter_lr` (6e-5 until the LR pilot picks a value); the head uses `head_lr` (5e-4).
- A run whose head warm-up covers the whole run trains the head only (the reference below).

## Runs, in order

Each is `make train MODEL=wavlm VARIANT=configs/variants/gclora.yaml,<variant>`; the name
follows from the variants.

| Step | Variant | Run name | Why |
|---|---|---|---|
| 1. smoke | `smoke-1h.yaml,gclora-smoke.yaml` | `wavlm-large-gclora-si-ta-1h-v2-smoke` | 68 updates end to end (train, `make ckpt`, `make bench NO_LOG=1`) |
| 2. floor | `gclora-headonly.yaml` | `…-gclora-si-ta-200h-u1500-v2-headonly` | masked accuracy of the head alone; the adapters must beat it |
| 3. LR pilot | `gclora-lr3e-5.yaml`, `gclora-lr6e-5.yaml`, `gclora-lr1.2e-4.yaml` | `…-u1500-v2-lr3e-5` etc. | 1,500 updates each; pick the highest LR with a smooth loss, a bounded `adapter_delta_ratio` and the best masked accuracy above the floor |
| 4. norm pilot | `gclora-ln.yaml` | `…-u1500-v2-ln` | masked GroupNorm vs per-frame LayerNorm, at the chosen LR |
| 5. main | `gclora.yaml` alone | `wavlm-large-gclora-si-ta-200h-v2` | 13,500 updates, milestones 4.5k / 9k / 13.5k, full SLSB |
| 6. control | `gclora-loraout.yaml` | `…-gclora-si-ta-200h-v2-loraout` | same schedule without the convolution: does the convolution carry the gain? |

Between steps 3 and 5 the chosen LR becomes the `adapter_lr` default, so the main run stays
untagged. Compare the main run with the frozen WavLM-Large row and the joint full-CoPT run.

## Checkpoints

A GC-LoRA checkpoint folder holds

```
model.safetensors, config.json, ...   the backbone: bit-identical to microsoft/wavlm-large
gc_lora.safetensors                   the adapters
pecopt.json                           what they are (method, rank, alpha, norm, conv, sha256, ...)
```

**`WavLMModel.from_pretrained(<ckpt>)` alone loads the base model**, not the adapted one. The
pipeline re-injects the branches before loading (`pipeline.pecopt.load_encoder_state`), and so
does SLSB >= 0.5.1 (`slsb.upstream.pecopt.attach_adapters`), which checks the format, the
transformers version (5.17.x, the attention patch copies its code) and the adapter file's
sha256.

## Evaluation

`make ckpt` and `make bench` work as for full CoPT, with two extra checks:

- they need slsb 0.5.1 (`benchmark.slsb_version`) and refuse a checkpoint whose adapters are
  still zero (the head-only run: its scores would be the base model's);
- slsb's results must record `upstream_loader: pecopt:gc_lora:v1` and the checkpoint's
  adapter sha256, or nothing is ranked or logged.

## Monitoring

On DagsHub (`ssl-pretraining`), besides the usual curves:

| Metric | Meaning |
|---|---|
| `train/adapter_delta_ratio` | norm of the branch output / norm of W_o z, mean over layers |
| `train/delta_ratio_unmasked/layer_NN` | the same per layer, on the unmasked batch (every layer runs) |
| `train/gc_lora_conv_std`, `…_unmasked` | spread of the convolution output with and without SSL masking; a large gap means the GroupNorm sees different statistics in training and evaluation |
| `train/adapter_grad_norm`, `train/head_grad_norm` | per-group gradient norms |

The per-layer ratios are also written to `reports/<run>/pretrain_pe_layers.csv`.

To see how far each layer moved from the base model, for full CoPT and PE-CoPT alike, run
the layer drift analysis on held-out dev clips (1 - CKA and relative change per layer and
language, with a plot):

```bash
python -m pipeline.eval.layer_drift --out reports/layer-drift/<name> \
  --model full-copt=models/<full run> --model gclora=models/<gclora run>
```
