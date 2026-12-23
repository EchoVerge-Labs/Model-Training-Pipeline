# Residual-adapter continued pre-training

`pretrain.pecopt.method: residual_adapter` (variant `configs/variants/adapter.yaml`). The run
freezes the whole encoder, CNN included, and trains a bottleneck adapter in every transformer
layer plus the masked-prediction head, with the same SSL loss as full CoPT. Supported for
**WavLM** (masked-prediction trainer) and **XLS-R / wav2vec2** (contrastive trainer; see
[XLS-R and wav2vec2](#xls-r-and-wav2vec2)).

## The adapter

    h' = h + W_up(GELU(W_down(LN(h))))

`W_up` and its bias start at zero, so the model is unchanged at step 0.

| Setting | Code default | `adapter.yaml` | `adapter-draft.yaml` |
|---|---|---|---|
| `adapter_bottleneck_dim` | 256 | 16 | 1024 |
| `adapter_placement` | `after_layer` | `after_layer` | `after_layer` |
| `adapter_cnn` (adapter on the CNN output) | false | false | true |
| `adapter_freeze_head` | false | false | true |
| `head_warmup_updates` | 500 | 500 | 2000 |
| `adapter_lr` | 6e-5 | 6e-5 | 5e-4 |
| Adapter parameters on WavLM-Large | 12,662,784 | 860,544 | 51,481,088 |

Always pick a variant: the bare code default is neither of the two intended runs.
`adapter_placement` may also be `after_attention` or `after_ffn` (sublayer output, before its
skip connection). A change to any of these is not visible in the run name, so give such a
variant its own `tag`.

## XLS-R and wav2vec2

`make train MODEL=xlsr VARIANT=configs/variants/adapter.yaml` (run
`xlsr300m-adapter-si-ta-200h-v2-b16`) trains the same adapter after each of the 24 layers,
with the same `adapter_lr` as WavLM (untuned). What differs:

- **What h is.** XLS-R uses the stable-layer-norm layer, whose output is the residual stream
  before the encoder's final LayerNorm. transformers records that stream as the last hidden
  state, so every probed layer state includes its adapter.
- **Only the adapters train: 860,544 parameters.** The CNN, quantizer, project_q and
  project_hid stay frozen. `head_warmup_updates` is 0 (there is no new head).
- **Only `after_layer`, without a CNN adapter**; other settings are refused.
- **Checkpoints** hold the whole Wav2Vec2ForPreTraining (bit-identical to the base) plus
  `residual_adapter.safetensors`, keys relative to the Wav2Vec2Model, and `pecopt.json`
  (patch `wav2vec2-residual-adapter-forward-v1`).
- **Benchmarking needs slsb >= 0.5.6** (`params-xlsr.yaml` pins it). `params-wav2vec2.yaml`
  still pins 0.5.3: raise it before benchmarking a wav2vec2 adapter run.

## Which run for what

- `adapter.yaml` (run name ends `-b16`): the comparison with other PE-CoPT methods. It is about the size of rank-8
  LoRA on q and v (786,432).
- `adapter-draft.yaml`: the paper-style run. Its size makes it unfit for that comparison.

## Learning rate

6e-5 is GC-LoRA's value and has **not been tuned for adapters**. Run the three pilots
(`adapter-lr6e-5`, `-lr2e-4`, `-lr5e-4`) and set `adapter_lr` in `adapter.yaml` from them
before the full run.

## Relation to the DRAFT paper (arXiv 2206.07931)

`adapter-draft.yaml` follows the paper's bottleneck, its adapter after the convolution block,
its frozen head and its peak LR for wav2vec 2.0 / HuBERT. It still differs:

- the paper's head comes from SSL pre-training; here a new head trains for 2,000 updates and
  is then frozen, so the adapters get 11,500 updates rather than 13,000;
- the schedule is the pipeline's tri-stage one, not the paper's ramp and linear decay;
- the encoder is WavLM-Large (the paper: APC, wav2vec 2.0 Base, HuBERT Base);
- the paper then fine-tunes the whole model on labels; here SLSB probes the frozen encoder;
- activation (GELU), biases and initialisation are not stated in the paper.

## Checkpoints

    model.safetensors, config.json, ...   the backbone, bit-identical to the base model
    residual_adapter.safetensors          the adapters
    pecopt.json                           method, placement, bottleneck, patch, sha256

**`WavLMModel.from_pretrained(<ckpt>)` alone loads the base model**, not the adapted one.

## Running it

    make train MODEL=wavlm VARIANT=configs/variants/adapter.yaml,configs/variants/smoke-1h.yaml,configs/variants/adapter-smoke.yaml
    make train MODEL=wavlm VARIANT=configs/variants/adapter.yaml,configs/variants/adapter-lr2e-4.yaml
    make train MODEL=wavlm VARIANT=configs/variants/adapter.yaml
    make train MODEL=wavlm VARIANT=configs/variants/adapter-draft.yaml

`make ckpt` and `make bench` need an SLSB whose upstream loader knows
`method: residual_adapter`. SLSB 0.5.1 knows only `gc_lora` and refuses it.

`train/adapter_delta_ratio` is `||adapter output|| / ||its input||`. It is **not** comparable
with the GC-LoRA metric of the same name, whose denominator is the output projection's output.
