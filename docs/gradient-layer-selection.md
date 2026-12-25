# Gradient-based layer selection

Which transformer layers of a pre-trained encoder should get adaptation capacity (LoRA,
GC-LoRA, adapters) when it is adapted to Sinhala and Sri Lankan Tamil? This stage measures,
before any PEFT module exists, how strongly the model's **own self-supervised objective**
pulls on each layer's attention projections on Sinhala and on Tamil audio. Then it ranks
the layers and exports a top-K selection.

It is analysis only. Nothing is trained: there is no optimizer, no gradient clipping and no
LR schedule, and the run fails if any weight changes by a single bit. LoRA, GC-LoRA and
rank allocation are not part of this stage.

Code: `src/pipeline/gradprofile/`. Config: `configs/grad-profile/`. Tests:
`tests/test_grad_profile.py`.

## Method

For each calibration batch of one language:

1. **Data.** Unlabelled audio from the shard loader the trainers use
   (`pipeline.common.datamodule.create_dataloader`). It is filtered to one language, so
   every batch is language-homogeneous, and normalised exactly as the checkpoint expects
   (`do_normalize`). A batch is packed by length up to `batch_seconds` of padded audio, the
   same way a CoPT micro-batch is packed up to `per_device_max_seconds`.
2. **Forward.** XLS-R's native wav2vec 2.0 pre-training loss, as in continued pre-training
   (`pipeline.training.contrastive`):
   - the trainer's `compute_mask_and_negatives`, with the params file's `mask_time_prob`
     and `mask_time_length`;
   - `num_negatives` distractors;
   - the contrastive loss plus `diversity_loss_weight` × the diversity loss;
   - the Gumbel quantizer in sampling mode at the temperature CoPT starts from
     (`max_gumbel_temperature`).
3. **Normalise.** The summed loss is divided by the number of masked frames, which is the
   trainer's per-update normalisation. Masks and negatives are drawn only from valid
   (non-padded) frames, so padding contributes nothing, and a long batch does not get
   larger gradients than a short one.
4. **Backward**, once.
5. **Read** the gradient of each selected attention projection **weight matrix** in every
   one of the 24 encoder layers, cast to FP32, and record three sums per (layer,
   projection) in float64: Σg², Σ|w·g| and the number of weights.
6. **Clear** the gradients (`zero_grad(set_to_none=True)`). Before the next forward, the
   profiler checks that no gradient is left over.

Only the analysed matrices have `requires_grad`. The CNN, the layer norms, the biases, the
SSL head and any matrix not in `targets` (by default the FFNs) are frozen. This saves memory and changes no analysed gradient.

### Scores

For layer ℓ with analysed projections P (default `q_proj` and `v_proj`, 2 × 1024 × 1024
weights), per batch b:

```
RMS_ℓ,b    = sqrt( Σ_{p∈P} Σ g²  /  Σ_{p∈P} numel )        primary
Taylor_ℓ,b = Σ_{p∈P} Σ |w · g|  /  Σ_{p∈P} numel          secondary  (= mean |w·g|)
```

- A language's score for layer ℓ is the **mean of the per-batch scores** over its usable
  batches. The batch standard deviation is reported too.
- **Normalised** scores divide each layer's score by that language's sum over the 24
  layers, so each language's profile sums to 1.
- The **combined bilingual profile** is the equally weighted mean of the normalised Sinhala
  and Tamil profiles. Neither language dominates for having larger raw gradients.
- Layers are **ranked** by the primary metric's normalised profile, in descending order
  (ties go to the lower index). The **top-K** are the first K of that ranking.

The primary profile is the combined one when both languages are profiled, otherwise the
single language's.

### Layer numbering

| | range | used for |
|---|---|---|
| `layer_index` | 0–23 | code; `<backbone>.encoder.layers[i]`; HF PEFT `layers_to_transform`; module names `wav2vec2.encoder.layers.{i}.attention.q_proj` |
| `layer_number` | 1–24 | people, plots and papers (`layer_number = layer_index + 1`) |

Every CSV and JSON carries both. The plots' axes use layer numbers.

### Randomness and reproducibility

- **LayerDrop is always 0** while profiling, whatever the params file says. A skipped
  layer would get no gradient for that batch. A missing gradient therefore stops the run as
  a bug.
- **Dropout is 0** by default (`dropout: off`). `dropout: params` keeps the params file's
  dropouts, still with LayerDrop at 0.
- Each batch's masks, negatives and Gumbel noise are seeded from `(seed, language, batch
  index)`. Batch *b* is therefore identical whatever ran before it, and so is its data
  order (`seed`).
- With `deterministic: true` (the default), PyTorch's deterministic kernels are switched on
  for the run, so a rerun with the same seed gives **bit-identical** gradients on the GPU,
  as on the CPU. Without them, attention's backward reduces in a varying order and GPU
  scores differ around the 7th significant digit.

### Checks the profiler makes

- **SSL head.** `from_pretrained` must report no missing or mismatched keys, and the loaded
  quantizer codebook, `weight_proj`, `project_q`, `project_hid` and `masked_spec_embed` must
  equal the tensors in the checkpoint file bit for bit. Otherwise the run is refused. A
  randomly initialised head would still produce gradients, of a meaningless objective.
  As a second signal, a warning is printed when the mean contrastive loss is near chance,
  log(1 + negatives) ≈ 4.6.
- **Unchanged weights.** A sha256 over every parameter and buffer is taken before and
  after the run, and the two must be equal (`weights_unchanged`, `weights_sha256` in
  `profile.json`).
- **Gradient health**, for each matrix in each batch:
  - *missing* (no gradient) stops the run;
  - *NaN/Inf* excludes the batch, which is recorded in `batches.csv`; if more than
    `max_skipped_fraction` (10%) of a language's batches are excluded, the run stops;
  - an *exactly zero* gradient is warned about and counted (`zero_grads`).
  A non-finite loss also excludes its batch.
- **Language-homogeneous batches.** A batch tagged with a language other than the one being
  profiled stops the run.

## Running it

GPU jobs share the server: before a GPU run, check `nvidia-smi` and `tmux ls`, as the
README asks. A profile needs no `torchrun` and does not touch DagsHub.

```bash
source .venv/bin/activate
make grad-profile                                    # both languages + combined, configs/grad-profile/xlsr.yaml
make grad-profile LANGUAGE=sinhala                   # Sinhala only (or LANGUAGE=tamil)
make grad-profile GRAD_ARGS="--targets out_proj"     # GC-LoRA's matrix instead of q,v
make grad-profile GRAD_ARGS="--targets q_proj,k_proj,v_proj,out_proj,intermediate_dense,output_dense"  # + the FFN
make grad-profile GRAD_ARGS="--num-batches 128 --seed 1 --device cuda:0 --precision fp32"
make grad-select DIR=reports/grad-profile/<name> K=6,10              # new K, no new gradients
make grad-select DIR=reports/grad-profile/<name> METRIC=taylor TARGETS=v_proj
```

Without make: `python -m pipeline.gradprofile.profile --config configs/grad-profile/xlsr.yaml
[flags]` and `python -m pipeline.gradprofile.select <dir> [flags]`, with `PYTHONPATH=src`
(make sets it). `--help` lists every flag. Every config key has a flag.

**A quick end-to-end check** of the real checkpoint, on the CPU: two short batches per
language, about a minute. It writes to the git-ignored `logs/`.

```bash
PYTHONPATH=src python -m pipeline.gradprofile.profile --config configs/grad-profile/smoke.yaml
```

**Shards.** By default the calibration data is the params file's `shard.output_dir` (data A,
`data/shars/si-ta-200h`). Any Lhotse Shar folder whose cuts carry `custom.language` works
with `--shar-dir`. The dataset's cut hashes, clips and hours by language are recorded in
`profile.json`, along with its provenance record if it has one.

### Configuration (`configs/grad-profile/xlsr.yaml`)

| key | default | meaning |
|---|---|---|
| `params`, `variants`, `tag` | `params-xlsr.yaml` | the model's params file and overlays: checkpoint, objective settings, shards |
| `checkpoint` | base model | hub id or local `Wav2Vec2ForPreTraining` folder (a CoPT checkpoint can be profiled too) |
| `shar_dir` | data A | calibration shards |
| `languages` / `--language` | both | `sinhala`, `tamil` or both (both also gives `combined`) |
| `num_batches` | 64 | per language |
| `batch_seconds` | 200 | padded audio per batch (one CoPT micro-batch) |
| `seed` | 0 | data order, masks, negatives, Gumbel noise |
| `targets` | `pretrain.pecopt.lora_target_modules` = `[q_proj, v_proj]` | any of `q_proj k_proj v_proj out_proj` (attention) and `intermediate_dense output_dense` (the FFN's fc1, fc2; name tokens `f1`, `f2`) |
| `metrics` | `[rms, taylor]` | the first one ranks |
| `top_k` | `[4, 8, 12]` | selections to export |
| `dropout` | `off` | `off` or `params` (LayerDrop is always 0) |
| `gumbel_temperature` | `max_gumbel_temperature` | quantizer temperature |
| `device` | `auto` | `auto` (GPU if present), `cuda`, `cuda:N`, `cpu` |
| `precision` | `pretrain.precision` (bf16) | `bf16`/`fp16` autocast or `fp32`; scores are always computed in FP32 |
| `deterministic` | true | deterministic GPU kernels |
| `output_dir`, `name` | `reports/grad-profile/<name>` | name derived, e.g. `xlsr300m-base-qv-si-ta-64x200s-seed0` |

An existing profile is never overwritten without `--force`.

## Output

`reports/grad-profile/<name>/`:

| file | content |
|---|---|
| `profile.json` | metadata: config (resolved), checkpoint, code commit, data identity and size, batches processed / used / skipped per language, audio hours, masked frames, mean losses and codebook perplexity, gradient health, SSL head check, objective settings, weight hash, module names, versions |
| `layer_scores.csv` | one row per (profile, layer): `rms`, `rms_std`, `rms_normalized`, `taylor`, …, `rank`, `selected_top4/8/12`. The `combined` rows have normalised scores only. |
| `layer_selection.json` | per profile: the ranking and top-K (zero-based and 1-based) with each selection's share of the total score; for the primary profile, `selection.<K>` with `module_names` and `peft: {target_modules, layers_to_transform}`; Sinhala vs Tamil Spearman; stability summary |
| `projection_scores.csv` | per (language, layer, projection): the scores of each matrix alone (q vs v) |
| `stability.csv` | Spearman ρ and top-K overlap of the ranking from the first 1, 2, 4, … batches against all batches, and odd vs even batches |
| `batches.csv`, `batch_gradients.csv` | the raw record: every batch's statistics and every matrix's Σg², Σ\|w·g\|, size and status. `select` recomputes everything from these. |
| `scores_sinhala.png`, `scores_tamil.png`, `scores_combined.png` | layer-wise scores (mean ± sd over batches for a language), with the middle K highlighted and the top 3 ranks labelled |
| `profiles.png` | the normalised profiles side by side against the uniform 1/24 |
| `stability.png` | Spearman ρ against the number of batches |

### Reading it

- **A normalised score** is a layer's share of the total gradient signal: 1/24 ≈ 0.042 is
  the uniform share. A selection's `score_share` says how much of the signal the chosen
  layers hold. If top-8 holds little more than 8/24 = 0.33, the profile is flat and the
  selection matters little.
- **Stability.**
  - Trust a ranking whose ρ against all batches reaches about 0.9 well before the last
    prefix, and whose odd-vs-even ρ is high. If ρ is still climbing at the end, profile
    more batches.
  - Top-K overlap is the practical measure. A ranking can reshuffle among near-equal
    layers (high ρ) while the top-8 changes by one layer.
  - A rerun with another `--seed` (different data and masks) is the stronger test.
- **Sinhala vs Tamil.** A high cross-language Spearman means one shared selection
  (`combined`) loses little. A low one argues for language-specific placement or a
  union of the two top-K sets.
- **RMS vs Taylor.** Taylor also weighs the gradient by the weights' size (first-order
  estimate of the loss change from removing a weight). Where the two disagree, the layer's
  weights are unusually large or small, and the ranking should be read with care.

## Reusing the selection in PEFT experiments

`layer_selection.json` → `selection["8"]` has this shape (indices illustrative):

```json
{"layer_index": [2, 3, 6, 7, 13, 15, 16, 17], "layer_number": [3, 4, 7, 8, 14, 16, 17, 18],
 "module_names": ["wav2vec2.encoder.layers.2.attention.q_proj", "..."],
 "peft": {"target_modules": ["q_proj", "v_proj"], "layers_to_transform": [2, 3, 6, 7, 13, 15, 16, 17]}}
```

- **HF PEFT:** `LoraConfig(target_modules=sel["peft"]["target_modules"],
  layers_to_transform=sel["peft"]["layers_to_transform"], layers_pattern="layers")`.
  The indices are zero-based, as PEFT expects.
- **This pipeline's PE-CoPT modules** (`pipeline.pecopt`) inject into every encoder layer
  today. Restricting them is a matter of skipping layers not in `layer_index`, or matching
  `module_names` exactly.
- **Profile the matrices the method adapts.** LoRA on q,v → `targets: [q_proj, v_proj]`.
  GC-LoRA, which adapts the attention output projection → `--targets out_proj`.
- **Different K.** For a K that was not exported, run `make grad-select` (no new
  gradients). To compare projections, profile all four once and re-select subsets with
  `TARGETS=`.

The scoring, ranking and selection code (`scoring.py`, `analysis.py`, `select.py`,
`targets.py`) is model-agnostic. WavLM and HuBERT keep their attention projections at the
same paths, so they need only an objective module with the same interface as
`contrastive.py` (`model`, `backbone`, `loss(batch)`), registered in
`profile.make_objective`.

## Limitations

Gradient magnitude is a proxy for adaptation demand, not a measure of it:

- **Local and first-order.** It says how fast the SSL loss would change under a small
  update of a layer *at the pre-trained weights*. It does not say how far that layer
  should move over a whole CoPT run, and it says nothing about curvature. A layer with a
  small gradient may still need to change a lot once others have moved.
- **It is the pre-training objective's demand, not the downstream task's.** wav2vec 2.0's
  last layers specialise in the contrastive task, while ASR and speaker tasks read middle
  layers (Pasad et al., 2021, layer-wise analysis of wav2vec 2.0). Layers the SSL loss pulls on are not necessarily the layers SLSB scores depend
  on.
- **Only the contrastive loss reaches the transformer.** The diversity loss depends only on
  the quantizer's input (the CNN features), so it adds nothing to the attention gradients.
  The contrastive gradient enters through `project_hid` above layer 24 and flows down.
  Depth therefore shapes the profile: gradients are attenuated or amplified through the
  residual stream and the pre-LayerNorm blocks.
- **Scale-dependent.** RMS compares layers in their own parameterisation. Here all
  analysed matrices have the same shape (1024 × 1024), but layers with larger activations
  get larger weight gradients for reasons unrelated to need. Taylor partly corrects for
  weight scale.
- **Independent per layer.** Top-K takes the K individually strongest layers and ignores
  interactions: two adjacent layers may carry the same signal. Gradient norm also says
  nothing about the gradient's rank structure, which is what a low-rank adapter can
  capture.
- **Stochastic.** Masks, negatives and Gumbel noise make the gradient noisy. The batch
  standard deviations and `stability.csv` show how much. Rankings among near-equal layers
  are not meaningful.
- **Calibration data.** By default the profile uses the training shards (data A), not
  held-out audio, and the batches are mostly 5–30 s clips. Different genres or speakers
  could shift the profile.
- **Not yet validated.** Whether gradient-selected layers beat uniform, random or
  bottom-K placement at an equal parameter budget is an empirical question for the PEFT
  experiments this stage feeds. That comparison should be part of them.
