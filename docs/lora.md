# LoRA continued pre-training

`pretrain.pecopt.method: lora` (variant `configs/variants/lora.yaml`). The run freezes the
whole encoder, CNN included, and trains low-rank updates to chosen attention projections plus
the masked-prediction head, with the same SSL loss as full CoPT. Supported for **WavLM**
(masked-prediction trainer) only.

## What is adapted

Each targeted projection in every transformer layer computes

    y = W x + b + (alpha / r) * B A x

`W`, `b` frozen; `A` kaiming-uniform; `B` zero, so the model is unchanged at step 0. No LoRA
dropout, no biases.

| Setting | Default |
|---|---|
| `lora_rank` | 8 |
| `lora_alpha` | 16 (scaling alpha / r = 2) |
| `lora_target_modules` | `[q_proj, v_proj]`; any of `q_proj`, `k_proj`, `v_proj`, `out_proj` |

With the defaults WavLM-Large trains 786,432 adapter parameters.

`adapter_lr`, `head_lr`, `head_warmup_updates` and `adapter_weight_decay` are shared with
GC-LoRA. Their defaults were set for GC-LoRA and **have not been tuned for LoRA**. A rank,
alpha or target change is not visible in the run name, so give such a variant its own `tag`.

## Relation to the cited paper

The original template cited arXiv 2407.00756. That paper puts LoRA on the **feed-forward**
layers with rank 16, for supervised ASR fine-tuning (Data2Vec, XLSR-53), and does not state
alpha, dropout or learning rate. This implementation does not reproduce it: it follows the
pipeline's plan (attention projections, rank 8). FFN targets are not implemented.

## Why WavLM is patched

`WavLMAttention` passes `q_proj.weight` and the other projection weights straight to
`F.multi_head_attention_forward` and never calls the modules, so a wrapper's `forward` would
be skipped without any error. The patch passes `W + (alpha / r) B A` instead. It copies
transformers 5.17 code, and injection refuses any other major.minor version.

## Checkpoints

    model.safetensors, config.json, ...   the backbone, bit-identical to the base model
    lora.safetensors                      A and B
    pecopt.json                           method, targets, rank, alpha, patch, sha256

**`WavLMModel.from_pretrained(<ckpt>)` alone loads the base model**, not the adapted one.

## Running it

    make train MODEL=wavlm VARIANT=configs/variants/lora.yaml,configs/variants/smoke-1h.yaml,configs/variants/lora-smoke.yaml
    make train MODEL=wavlm VARIANT=configs/variants/lora.yaml

`make ckpt` and `make bench` need SLSB 0.5.5, whose upstream loader knows `method: lora`
(SLSB-benchmark branch `pecopt/lora`, not released yet). Earlier versions refuse a LoRA
checkpoint.

## On another server

Set up the server as in the README (venv, data A with `make pull` and `make shard`, `.env`).
The labels and the k-means model they were made with are committed on this branch, so do
**not** run `make fit-kmeans` or `make labels`. Then, in `tmux`:

    make train MODEL=wavlm VARIANT=configs/variants/lora.yaml
    make ckpt  MODEL=wavlm VARIANT=configs/variants/lora.yaml
    make bench MODEL=wavlm VARIANT=configs/variants/lora.yaml NO_LOG=1
    make report MODEL=wavlm VARIANT=configs/variants/lora.yaml

`train/adapter_delta_ratio` is `||(alpha / r) B A|| / ||W||`. It is **not** comparable with
GC-LoRA's value of the same name, which is a ratio of output norms.
