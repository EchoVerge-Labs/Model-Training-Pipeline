# GC-LoRA continued pre-training (PE-CoPT)

GC-LoRA (gated convolutional LoRA, [arXiv 2606.10464](https://arxiv.org/abs/2606.10464),
code [balaji1312/gc_lora](https://github.com/balaji1312/gc_lora)) is the first
parameter-efficient method of `pretrain.pecopt`. Instead of updating every transformer weight
(full CoPT), the run freezes the whole encoder and trains small branches inside it, plus the
masked-prediction head. Supported for **WavLM** (masked-prediction trainer) and for
**XLS-R / wav2vec2** (contrastive trainer; see [XLS-R and wav2vec2](#xls-r-and-wav2vec2)).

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
- `gc_lora_conv: false` drops the gated convolution (plain A -> B on z, 393,216 params): the
  LoRA-Output control.

## The CNN stem LoRA

The official recipes also put plain LoRA on Whisper's conv stem (`LoRAConv` on conv1 and
conv2; inside the paper's 447k parameters, though its text never mentions it). Here the stem
is WavLM's CNN feature encoder, and `gc_lora_stem: true` (`configs/variants/gclora-stem.yaml`,
tag `stem`) does the same to each of its 7 convs:

```
conv(x) with W + (alpha / r) * (B A).view(W.shape)     A: r x (in * k), B: out x r, B = 0 at start
```

Same rank and alpha as the branches, no dropout (as there). The CNN's own 4.2M weights stay
frozen; the stem adds 94,288 parameters. Because B starts at zero the CNN's output is
bit-identical to the base model's at step 0; during training h0 (the input to layer 1) moves.

**It is off by default** (`gc_lora_stem: false`): the main run keeps the CNN exactly the base
model's, as full CoPT with a frozen CNN does, so the two differ only in how the transformer
adapts. The stem also costs about 20 % in speed (phase0: 51.9 vs 63.7 audio-s/s), because
the backward pass then runs through the CNN at raw-audio resolution. A trainable CNN
(`configs/variants/cnn.yaml`) is refused for GC-LoRA: the whole encoder is frozen, so it
would only rename the run.

## What trains

| | Parameters |
|---|---|
| Attention branches (24 x 16,840) | 404,160 |
| Masked-prediction head (new) | 512,500 |
| **Trainable** | **916,660 (0.29 % of 316.37M)** |
| with the stem ablation: + CNN stem LoRA (7 convs) | + 94,288 → 1,010,948 (0.32 %) |

Frozen: the CNN, the feature projection, the positional convolution, the [MASK] vector and
every transformer weight.

Code: `src/pipeline/pecopt/gc_lora.py` (module, WavLM attention patch, save/load);
`src/pipeline/pecopt/gc_lora_wav2vec2.py` (XLS-R / wav2vec2 hooks, save/load); settings:
`src/pipeline/pecopt/config.py`. (This table is WavLM's; XLS-R trains the adapters alone,
see below.)

## Training schedule

- The head trains alone for `head_warmup_updates` (500): it starts random while the
  adapters start at zero, so their first gradients would otherwise chase a random head.
- Then the adapters (and the stem LoRAs, if on) get their own tri-stage schedule over the
  remaining updates, peaking at `adapter_lr` (6e-5, between the paper's 1e-4 and the
  released recipes' 3e-5); the head uses `head_lr` (5e-4).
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
| 7. ablation | `gclora-stem.yaml` | `…-gclora-si-ta-200h-v2-stem` | same schedule plus the CNN stem LoRA: what does the stem add? |

Steps 2-4 are optional: the first comparison goes straight from the smoke run to the main run
at the default `adapter_lr` (6e-5), judged at about 1,500 updates from its curves. If the pilots run, the chosen LR becomes the default
between steps 3 and 5, so the main run stays untagged. Compare the main run with the frozen
WavLM-Large row and the joint full-CoPT runs (CNN frozen and CNN trained).

## XLS-R and wav2vec2

`make train MODEL=xlsr VARIANT=configs/variants/gclora.yaml` (run
`xlsr300m-gclora-si-ta-200h-v2`) trains the same branch, at the same place, with the same
settings and `adapter_lr` as the WavLM run. What differs:

- **How it attaches.** Wav2Vec2Attention calls `out_proj` as a module, so a forward hook on
  `out_proj` adds the branch and no attention code is copied; a pre-hook on the encoder keeps
  the frame mask (`src/pipeline/pecopt/gc_lora_wav2vec2.py`, patch
  `wav2vec2-out-proj-forward-hook-v1`). WavLM keeps its attention patch in `gc_lora.py`,
  which XLS-R does not touch; `pipeline.pecopt` picks the module by encoder class.
- **Only the adapters train: 404,160 parameters (0.13 % of 317.8M).** The quantizer,
  project_q and project_hid are pretrained, so they stay frozen with the encoder, as in
  DRAFT's adaptation stage (arXiv 2206.07931). The contrastive targets are then fixed (the
  frozen quantizer on the frozen CNN), and only the adapters can lower the loss. With the
  stem ablation (`gclora-stem.yaml`): + 94,288 (the same CNN as WavLM's).
- **No head warm-up.** There is no new head, so `head_warmup_updates` is 0 in
  `params-xlsr.yaml` / `params-wav2vec2.yaml` (the schema refuses more) and the adapters
  start at update 0; `head_lr` is unused.
- **The Gumbel temperature does nothing** without a stem: a hard Gumbel-softmax sample is
  argmax(logits + noise) at any temperature, and the temperature only scales the gradient
  into the frozen quantizer and CNN. `gumbel05.yaml` on top would only rename the run.
- **Checkpoints** hold the whole Wav2Vec2ForPreTraining (quantizer and heads included, all
  bit-identical to `facebook/wav2vec2-xls-r-300m`), plus `gc_lora.safetensors` with keys
  relative to the Wav2Vec2Model (what a downstream `AutoModel.from_pretrained` builds) and
  `pecopt.json`. A resume loads the adapters back after `from_pretrained`.
- **Benchmarking needs slsb >= 0.5.3**, the first that attaches the wav2vec2 hooks;
  ckpt/bench refuse an older one (the params pin 0.5.3).

## Checkpoints

A GC-LoRA checkpoint folder holds

```
model.safetensors, config.json, ...   the backbone: bit-identical to microsoft/wavlm-large
gc_lora.safetensors                   the adapters (attention branches and CNN stem LoRAs)
pecopt.json                           what they are (method, rank, alpha, norm, conv, stem, sha256, ...)
```

**`WavLMModel.from_pretrained(<ckpt>)` alone loads the base model**, not the adapted one. The
pipeline re-injects the branches before loading (`pipeline.pecopt.load_encoder_state`), and so
does SLSB (`slsb.upstream.pecopt.attach_adapters`; >= 0.5.1, >= 0.5.2 for a stem, >= 0.5.3
for XLS-R / wav2vec2), which
checks the format, the patches, the transformers version (5.17.x, the attention patch copies
its code) and the adapter file's sha256.

## Evaluation

`make ckpt` and `make bench` work as for full CoPT, with two extra checks:

- they need slsb 0.5.3 (`benchmark.slsb_version`; a stem checkpoint cannot load in 0.5.1, an
  XLS-R one not before 0.5.3; the WavLM main run was benchmarked with 0.5.2, the same v0.5
  protocol) and
  refuse a checkpoint whose adapters are still zero (the head-only run: its scores would be
  the base model's);
- slsb's results must record `upstream_loader: pecopt:gc_lora:v1` and the checkpoint's
  adapter sha256, or nothing is ranked or logged.

## Monitoring

On DagsHub (`ssl-pretraining`), besides the usual curves:

| Metric | Meaning |
|---|---|
| `train/adapter_delta_ratio` | norm of the branch output / norm of W_o z, mean over layers |
| `train/delta_ratio_unmasked/layer_NN` | the same per layer, on the unmasked batch (every layer runs) |
| `train/gc_lora_conv_std`, `…_unmasked` | spread of the convolution output with and without SSL masking; a large gap means the GroupNorm sees different statistics in training and evaluation |
| `train/stem_delta_ratio`, `…/conv_N` | norm of each CNN conv's LoRA delta / norm of its weight (mean, and per conv) |
| `train/adapter_grad_norm`, `train/head_grad_norm` | per-group gradient norms |

The per-layer ratios are also written to `reports/<run>/pretrain_pe_layers.csv`.

To see how far each layer moved from the base model, for full CoPT and PE-CoPT alike, run
the layer drift analysis on held-out dev clips (1 - CKA and relative change per layer and
language, with a plot):

```bash
python -m pipeline.eval.layer_drift --out reports/layer-drift/<name> \
  --model full-copt=models/<full run> --model gclora=models/<gclora run>
```
