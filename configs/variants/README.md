# Variant overlays

A variant holds only the keys it changes; it is deep-merged over the model's
`params-<model>.yaml` (and `params-data.yaml`). Pass one or more with
`VARIANT=configs/variants/cnn.yaml,configs/variants/homog.yaml`, and print the
resulting run name with `make name MODEL=<key> VARIANT=...`.

| File | Changes | Name token |
|---|---|---|
| `cnn.yaml` | the CNN feature encoder trains | `-cnn` |
| `homog.yaml` | language-homogeneous updates | `-homog` |
| `adapter.yaml` | PE-CoPT with a residual adapter in every layer, bottleneck 16 (about LoRA's size; WavLM, XLS-R, wav2vec2; `docs/residual-adapter.md`) | method slot |
| `adapter-draft.yaml` | paper-style: bottleneck 1024, CNN adapter too, head frozen after 2,000 updates, adapter LR 5e-4 | `-draft` |
| `adapter-lr6e-5.yaml` / `-lr2e-4` / `-lr5e-4` | adapter LR pilots, 1,500 updates (500 head-only) | `-u1500`, `-lr…` |
| `adapter-smoke.yaml` | after `smoke-1h.yaml`: a 20-update head warm-up | `-smoke` |
| `gclora.yaml` | PE-CoPT with GC-LoRA on every attention output projection, CNN frozen | method slot |
| `lora.yaml` | PE-CoPT with LoRA on every layer's query and value projections (WavLM, XLS-R; `docs/lora.md`) | method slot |
| `lora-smoke.yaml` | after `smoke-1h.yaml`: a 20-update head warm-up | `-smoke` |
| `gclora-lr3e-5.yaml` / `-lr6e-5` / `-lr1.2e-4` | GC-LoRA adapter LR pilots, 1,500 updates (500 head-only) | `-u1500`, `-lr…` |
| `gclora-r32.yaml` / `-r64` | GC-LoRA rank pilots, same 1,500-update block at LR 6e-5, alpha = 16 r | `-u1500`, `-r32` / `-r64` |
| `gclora-headonly.yaml` | pilot block with the head alone (adapters stay at zero): the floor | `-u1500`, `-headonly` |
| `gclora-ln.yaml` | pilot block with a per-frame LayerNorm in GC-LoRA | `-u1500`, `-ln` |
| `gclora-loraout.yaml` | LoRA-Output control: GC-LoRA without the gated convolution | `-loraout` |
| `gclora-stem.yaml` | GC-LoRA plus LoRA on every CNN conv (the official recipes' conv-stem LoRA) | `-stem` |
| `gclora-smoke.yaml` | after `smoke-1h.yaml`: a 20-update head warm-up | `-smoke` |
| `smoke-1h.yaml` | 1 h selection, 30 passes (68 updates), ER-only benchmark | `-si-ta-1h-smoke` |
| `gumbel05.yaml` | Gumbel temperature constant at 0.5 (xlsr, wav2vec2 only), to match `xlsr300m-copt200h-cnn-unfreeze` | `-gumbel05` (tag) |

A variant may change any setting, but one the name does not show (anything other than
the CNN switch, the schedule length, the method, the hours and language batching) needs a `tag`, or two different runs would share one name.
