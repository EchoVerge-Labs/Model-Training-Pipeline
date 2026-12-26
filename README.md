# Model Training Pipeline: Continued Pre-training on Sinhala/Tamil

Continued self-supervised pre-training (CoPT) of five speech encoders on Sinhala/Tamil,
each **keeping its own native SSL objective**, followed by automatic checkpoint selection
and SLSB benchmarking. One codebase, one entry point, one config per model; pick the model
with `MODEL=<key>`.

| `MODEL` key  | Base checkpoint                     | Objective family              | Name (runs / frozen baseline) |
|--------------|-------------------------------------|-------------------------------|-------------------------------|
| `mhubert147` | `utter-project/mHuBERT-147`         | masked prediction (k-means)   | `mhubert147-…` / `mhubert147-frozen` |
| `hubert`     | `facebook/hubert-large-ll60k`       | masked prediction (k-means)   | `hubert-large-…` / `hubert-large-frozen` |
| `wavlm`      | `microsoft/wavlm-large`             | masked prediction + utterance mixing | `wavlm-large-…` / `wavlm-large-frozen` |
| `xlsr`       | `facebook/wav2vec2-xls-r-300m`      | wav2vec 2.0 contrastive       | `xlsr300m-…` / `xlsr300m-frozen` |
| `wav2vec2`   | `facebook/wav2vec2-large-lv60`      | wav2vec 2.0 contrastive       | `wav2vec2-large-lv60-…` / `wav2vec2-large-lv60-frozen` |

`MODEL` has no default: every per-model target stops with an error when it is missing. A run's
full name is derived from its config, e.g. `wavlm-large-copt-si-ta-200h-v2` (see [Run names](#run-names)).

## What runs, and in what order

```
                      ┌─ ONCE PER SERVER ─────────────────────────────────────────────┐
  setup  →  data A:   pull → shard                                (→ data/shars/si-ta-200h/)
                      └───────────────────────────────────────────────────────────────┘
                      ┌─ ONCE PER MODEL ──────────────────────────────────────────────┐
  HuBERT family only: fit-kmeans → labels          every model: bench FROZEN=1 (baseline)
                      └───────────────────────────────────────────────────────────────┘
                      ┌─ EVERY RUN ───────────────────────────────────────────────────┐
                      train  →  (when it has finished)  ckpt → bench → report → release
                      └───────────────────────────────────────────────────────────────┘
```

Every run trains on **data A**, the fixed 200 h selection `si-ta-200h` (193.63 h, 30,965
clips; its manifests are committed in `data/manifests/si-ta-200h/`). `snapshot`, `index` and
`select` only make a *new* selection and are not part of the normal workflow; `make select`
refuses to replace data A. The step-by-step guide is in [How to run](#how-to-run).

## How to run

Steps 1 to 4 are done **once per server** (step 3 once per model); steps 5 and 6 for **every run**.
Each step says how to tell it is already done, so nothing is repeated by accident.

### 0. Every new terminal

```bash
cd ~/EchoVerge-LABS/Model-Training-Pipeline   # or wherever this server's checkout is
git status                       # the branch you mean, and no uncommitted code (training refuses it)
source .venv/bin/activate        # make train needs `torchrun` from the venv
set -a; source .env; set +a      # DagsHub login for MLflow (DAGSHUB_USER / DAGSHUB_TOKEN)
make check-slsb                  # the slsb make ckpt / make bench will run: must say slsb 0.5.3
```

`make train` and `make phase0` start **real, hours-to-days-long GPU jobs on shared hardware**:
run training with `make start` (it opens its own tmux session), and check nothing else of this pipeline is running on the GPU
(`nvidia-smi`, `tmux ls`). Every per-model target needs `MODEL=` (`mhubert147`, `hubert`,
`wavlm`, `xlsr`, `wav2vec2`); there is no default.

### 1. Once per server: install

See [Setup](#setup): the venv, `make setup`, `slsb` from `../SLSB-benchmark` at v0.5.3, and
`.env` from `.env.example`. Then `make test` (GPU) and `make lint` should both pass, and
`make check-slsb` should print `slsb 0.5.3`.

### 2. Once per server: the training data (data A)

```bash
make pull      # copy data A's clips from the Drive mount to data/raw/ (skips files already there)
make shard     # cut and pack them -> data/shars/si-ta-200h/ + data/shars/si-ta-200h.provenance.json
```

- **No Drive mount on this server?** If every clip is already under `data/raw/`, `make pull`
  still passes (`missing 0`) but says the Drive is not mounted: it could only check that each
  clip exists, not compare it with the Drive. Its report goes to
  `logs/data/si-ta-200h/materialise.json` (this server's copy; git ignores `logs/`), so the
  committed `reports/data/si-ta-200h/` is never rewritten.
- **Done already?** `make shard` prints `... is up to date ...; nothing to do` when the shards
  were made from the current manifest with the current settings and are intact. It is safe to
  run again; `FORCE=1` rebuilds.
- **Shards made before the provenance record** (for example the old `data/shars/cuts.*`
  layout) are refused by every later step, with a message saying to re-run `make shard`.
  Nothing reads the old flat files (`data/shars/cuts.*`, `data/shars/recording.*`), so once
  `data/shars/si-ta-200h/` exists they can be deleted.
- Do **not** run `make snapshot`, `make index` or `make select` here: data A's manifests are
  committed, and `make select` refuses to replace them (see [New selections](#new-selections)).

### 3. Once per model: k-means targets and the frozen baseline

**HuBERT family only** (`mhubert147`, `hubert`, `wavlm`), once per model on data A:

```bash
make fit-kmeans MODEL=wavlm      # k-means on 40 h of the base model's layer features (GPU)
make labels     MODEL=wavlm      # a cluster id for every frame of every training cut (GPU)
#  -> models/kmeans/wavlm-large-L18-k500-si-ta-200h.joblib (+ .provenance.json)
#  -> data/labels/wavlm-large-L18-k500-si-ta-200h.jsonl.gz (+ .provenance.json)
```

Both are safe to run again: each prints `... is up to date ...; nothing to do` when its output
was already made from the current shards (and, for labels, the current k-means). An existing
k-means fitted on other shards is refused rather than overwritten (`FORCE=1` refits it; the next
`make labels` then relabels on its own). `make labels` refuses a k-means fitted on other
shards. The contrastive models (`xlsr`, `wav2vec2`) have no k-means: skip this part for them.

**Every model**, once per SLSB protocol: the frozen baseline's leaderboard row, which
`make report` compares runs against.

```bash
make bench MODEL=wavlm FROZEN=1  # microsoft/wavlm-large -> row wavlm-large-frozen
```

If the row already exists, `make bench` says so and stops before benchmarking. `make report`
reads the frozen results from `reports/<model>-frozen/bench/` on this server, so if they were
benchmarked on another server, copy that folder here (or benchmark again with `NO_LOG=1`).

### 4. Once per server: a smoke test (recommended)

A 1 h, 68-update run through the whole procedure, to check the server before a multi-day run:

```bash
make select VARIANT=configs/variants/smoke-1h.yaml   # its own 1 h selection, si-ta-1h-smoke
make pull   VARIANT=configs/variants/smoke-1h.yaml
make shard  VARIANT=configs/variants/smoke-1h.yaml
export M="MODEL=xlsr VARIANT=configs/variants/smoke-1h.yaml"
make train $M                    # minutes, not days
make ckpt  $M
make bench $M NO_LOG=1           # ER only; NO_LOG keeps the smoke result off the leaderboard
make report $M
```

The smoke run is logged to DagsHub as `xlsr300m-copt-si-ta-1h-v2-smoke`. If another server
already used that name, `make train` refuses it: add `ALLOW_EXISTING_NAME=1`. For a HuBERT-family
smoke test, run step 3 for that model first (the smoke variant reuses the 200 h k-means).

### 5. Every run: train

```bash
# The SAME MODEL / VARIANT / TAG for every command of a run. `export`, not a plain assignment:
# tmux starts a fresh shell, and an unexported $M would expand to nothing there.
export M="MODEL=xlsr"                         # e.g. "MODEL=wavlm VARIANT=configs/variants/cnn.yaml TAG=…"
RUN=$(make -s name $M); echo $RUN             # -> xlsr300m-copt-si-ta-200h-v2: is it the run you mean?
make phase0 MODEL=xlsr                        # first run of a model/variant on this server: memory + time estimate
make start $M                                 # `make train` in a tmux session named $RUN
#   13,500 updates; checkpoints every 1,500; milestones 4500/9000/13500. It restarts by itself
#   after a power cut, a reboot or a crash (see "Restarting by itself").
#   watch: tmux attach -t $RUN   |   leave it running: Ctrl-b d
#   make status   what is running, its newest checkpoint   |   make stop   stop it for good
grep -m2 -E "^(Run|Base model):" logs/$RUN/train.log   # the run, its data and its base model
tail -f reports/$RUN/pretrain_curves.csv      # progress (also the DagsHub ssl-pretraining run $RUN)
```

The run's name comes from `MODEL`, `VARIANT` and `TAG` (see [Choosing a run's
name](#choosing-a-runs-name)); use the same three for every command of the run, steps 5 and 6.

Before update 0, training stops if:

- the data is not data A as recorded: the shards were made from another manifest or changed,
  or (HuBERT family) the labels or k-means were made from other shards;
- the working tree has **uncommitted code** (`ALLOW_DIRTY=1` trains anyway and saves the diff);
- the run's name already belongs to another DagsHub training run or leaderboard row
  (`ALLOW_EXISTING_NAME=1` reuses it on purpose);
- `models/$RUN/` belongs to a different config or pipeline version.

If training stops for good, run the same `make start $M` again: it resumes from the newest checkpoint
(see [Resuming after a crash](#resuming-after-a-crash)).

### 6. Every run, after training has finished: in this order

`reports/$RUN/pretrain_metrics.json` shows `"completed": true` when training reached its last
update; `make ckpt` and `make bench` refuse an unfinished run.

```bash
make ckpt   $M     # 1. proxy-evaluate the milestones on SLSB ASR (dev CER), keep the best
                   #    -> models/$RUN/selected/ + reports/$RUN/checkpoint_selection.json (+ DagsHub)
make bench  $M     # 2. the full SLSB benchmark of the selected checkpoint (all six task families)
                   #    -> reports/$RUN/bench/ + the leaderboard row $RUN
make report $M     # 3. the run against its frozen baselines -> reports/$RUN/results.md
```

4. **Release to Hugging Face** (EchoVerge org, private): for now with the release tooling
   outside this repo, prepared per run; a `make release` command is planned.
5. **Keep the results**: `reports/$RUN/` holds small text files (config, curves, metrics,
   selection, benchmark results); commit them on a branch so they are not only on this server.

### Runs started before the current code

Runs started before names carried a pipeline version (no `-v2` in the name, no `version` in
`models/<name>/run.json`) cannot be selected or benchmarked with the current code: their folder
name and run record no longer match. Finish them (`make ckpt`, `make bench`, `make report`)
with the commit they were started from (`git checkout <commit>`; it is the `params_commit` of
their DagsHub run).

### Recommended order of the next runs

1. The smoke test (step 4) on each server that will train.
2. `xlsr` 200 h (CNN frozen): the XLS-R models released before were trained with a
   gradient-accumulation bug, fixed in this pipeline, so this run is the clean XLS-R baseline.
3. `wav2vec2` 200 h, for the same reason.
4. `hubert`, `mhubert147` and `wavlm` 200 h on this pipeline, so all five models are compared
   under one pipeline version and one selection procedure.
5. Variants (`cnn`, `homog`) and the planned recipe pilots, each a new run with its own name.

`make all MODEL=<key> VARIANT=… TAG=…` chains steps 2 (shard, skipped when up to date), 3
(k-means and labels, HuBERT family), 5, and 6.1 to 6.3 in one command; run it inside `tmux`.

## Two objective families

[`pipeline.train`](src/pipeline/train.py) dispatches to the trainer for the model's objective:

- **Masked prediction** (`mhubert147`, `hubert`, `wavlm`): predict a k-means cluster id for
  every masked frame (cross-entropy, `ignore_index=-100`). The cluster ids are made **once,
  offline**: `fit-kmeans` runs the *original* checkpoint over a sample of the training audio and
  clusters one transformer layer's features; `labels` assigns every frame its nearest centroid.
  Training then continues that same model against those ids: not distillation, no second model
  at train time. WavLM additionally mixes a second utterance into each one
  (`pretrain.utterance_mix_prob`); the labels stay those of the clean primary.
- **Contrastive** (`xlsr`, `wav2vec2`): the wav2vec 2.0 objective (`Wav2Vec2ForPreTraining`):
  contrastive loss over jointly-learned quantised targets, with the diversity loss and Gumbel
  temperature schedule.

Both families: reset optimizer/schedule, a low peak LR (CoPT, not from scratch), a trainable
quantizer/head, tri-stage LR (warmup → hold → exp decay), gradient accumulation to a target
seconds-of-audio batch, atomic checkpoints with auto-resume, a training-health detector
(below), and MLflow logging to DagsHub (see [Where results go](#where-results-go-dagshub)).
Both can also build every optimizer update from **one language** (language-homogeneous
updates, `VARIANT=configs/variants/homog.yaml`, runs named `…-homog`): all of an update's
gradient-accumulation micro-batches, on every rank, come from the same language, chosen by a
seeded schedule that a resumed run continues exactly.

## Prerequisites

- An NVIDIA GPU with a recent PyTorch (on DGX Spark / GB10 ARM64, the NGC container
  `nvcr.io/nvidia/pytorch:25.11-py3`). Everything runs on GPU; there is no CPU path.
- **For the data stages only** (not needed to train from existing shards):
  - The pre-processed audio reachable as a local Google Drive mount (e.g. `rclone mount` at
    `~/google-drive/Pre Processed Data`), laid out `<Lang>/<genre>/<source-dir>/<hash>_NNN.wav`;
    point `select.drive_root` / `drive_index_path` / `catalog_path` in `params-data.yaml` at it.
  - A Google OAuth client-secret JSON (Desktop-app type) for an account that can read the
    "Sinhala X Tamil Voice Dataset" sheet. The first `make snapshot` opens a browser sign-in and
    caches the token at `~/.config/gspread/authorized_user.json`.
- A DagsHub account for the DVC remote + MLflow tracking (see `.env.example`).
- The `slsb` CLI, for `make ckpt` / `make bench` (see Setup).

## Setup

```bash
cd ~/EchoVerge-LABS/Model-Training-Pipeline
python -m venv .venv && source .venv/bin/activate
make setup                        # pip install -e ".[data,dev]"
pip install -e ../SLSB-benchmark   # the `slsb` CLI, for make ckpt / bench (see note)
cp .env.example .env              # then fill DAGSHUB_TOKEN, GOOGLE_SHEET_ID,
                                  #           GOOGLE_CLIENT_SECRET_JSON, HF_TOKEN
```

> **slsb:** install it from the sibling **`../SLSB-benchmark`** checkout at **v0.5.3**, which is
> what `make ckpt`/`make bench` use for the CLI, its benchmark data (`benchmark.slsb_data_dir`)
> and its leaderboard logger (`scripts/log_results.py`). Both look for the `slsb` executable in
> this order: `SLSB_BIN`, then `../SLSB-benchmark/.venv/bin/slsb`, then `slsb` on `PATH`. If this
> server's slsb is somewhere else (for example `~/venv/bin/slsb`), set `SLSB_BIN` to it in `.env`.
> `make check-slsb` prints the one they will use and its version. Both refuse any version other
> than `benchmark.slsb_version`; the `[benchmark]` extra in `pyproject.toml` pins the same tag.

## Configuration

Config is split so the five models share one data definition:

- **`params-data.yaml`**: data selection + sharding, **shared by all models** (they train on
  the same shards). Read by the data stages (`index`, `select`, `pull`, `shard`).
- **`params-<model>.yaml`**: one per model: base checkpoint, objective settings, cluster
  config, checkpoint selection, and benchmark settings (`benchmark.baselines`: the frozen
  baselines in the results table). `Params.from_yaml` merges the shared `select`/`shard`
  sections in automatically. No file holds an output path: every path is derived from the
  run's name or its data id.
- **`configs/variants/*.yaml`**: overlays holding only the keys a variant changes, deep-merged
  over the params file with `VARIANT=` (see [Variants and tags](#variants-and-tags)).

`src/pipeline/common/schema.py` validates every section with Pydantic before any stage runs
(`make test` / CI run this too), so a bad config (a milestone past `max_updates`, warmup ≥
`max_updates`, an inconsistent shard window) is caught before it wastes GPU hours.

### Run names

Every run has **one name, derived from its config** (`src/pipeline/common/naming.py`), never
typed by hand:

```
<model>-<method>-si-ta-<hours>h[-cnn][-homog][-u<N>]-v<N>[-<tag>]
```

| Slot | Values | From |
|---|---|---|
| model | `wavlm-large`, `hubert-large`, `mhubert147`, `xlsr300m`, `wav2vec2-large-lv60` | `MODEL` |
| method | `copt`, `adapter`, `lora`, `gclora` | `pretrain.pecopt.method` |
| languages | `si-ta` | `select.language_mix` |
| hours | `200h`, `1h`, `1000h`, … | `select.target_hours` |
| `cnn` | the CNN feature encoder trains | `pretrain.freeze_feature_encoder: false` |
| `homog` | language-homogeneous updates | `pretrain.language_batching.enabled` |
| `u<N>` | the planned number of updates, only when not the default 67.5 per hour (13,500 at 200 h) | `pretrain.max_updates` |
| `v<N>` | the pipeline version, always shown; bumped when training code changes what a run computes | `VERSION` in `naming.py` |
| tag | free text, e.g. `smoke` | `TAG=` (or `tag:` in an overlay) |

A name never carries a pass count: it is fixed when the run starts, while the passes a
checkpoint has made depend on which checkpoint is selected and on the real audio per update.
The planned passes are a tag on the run (`passes_planned`). A tag may not contain a token that
reads like a count (`p30`, `u9000`, `v2`).

#### Choosing a run's name

You never type the name itself: you choose the config, and `make name` prints the name it
gives. Check it before every launch.

| You want | You set | The name |
|---|---|---|
| a default run of a model | `MODEL=xlsr` | `xlsr300m-copt-si-ta-200h-v2` |
| the CNN trained, or language-homogeneous updates | `VARIANT=configs/variants/cnn.yaml` (and/or `homog.yaml`) | `xlsr300m-copt-si-ta-200h-cnn-v2` |
| a different training length | `pretrain.max_updates` in an overlay | `xlsr300m-copt-si-ta-200h-u27000-v2` |
| your own label for the run | `TAG=pilot-gumbel01` | `xlsr300m-copt-si-ta-200h-v2-pilot-gumbel01` |

```bash
make name MODEL=xlsr TAG=pilot-gumbel01      # -> xlsr300m-copt-si-ta-200h-v2-pilot-gumbel01
```

**`TAG=` is how you name a run yourself**, and it is required whenever an overlay changes a
setting no other token shows (a learning rate, a mask probability, …): the stage refuses to
start without one. A tag uses lower-case letters, digits, `.` and `-`, and may not contain a
token that reads like a count (`p30`, `u9000`, `v2`). Give every stage of the run the same
`TAG=`.

**A fully hand-set name** is possible with `run_name: <name>` in an overlay, for the rare case
of continuing an existing run folder under its name. It replaces the derived name completely,
so it is checked against the convention: it must start with the model's name, contain the
pipeline version token (`-v2`), and contain no pass count, e.g. `run_name:
xlsr300m-copt-si-ta-200h-v2-baseline`. Prefer `TAG=`.

#### One name, one run

A name belongs to one run. `make train` refuses to start a new run whose name already
belongs to another DagsHub training run or a leaderboard row (`ALLOW_EXISTING_NAME=1` reuses
it on purpose), and `make bench` stops before benchmarking when the protocol's leaderboard
already has the row (`REPLACE=1` replaces it).

`make train` also refuses to start on uncommitted code (changes under `src/`, `scripts/`,
`configs/`, the params files, …), since no commit could reproduce such a run; `ALLOW_DIRTY=1`
trains anyway and saves the diff with the run. Each start and resume tags the commit it ran on
(`code.commit.from_update_<N>`) on the DagsHub run.

e.g. `wavlm-large-copt-si-ta-200h-v2`, `hubert-large-copt-si-ta-200h-cnn-v2`,
`xlsr300m-copt-si-ta-200h-homog-v2`, `hubert-large-lora-si-ta-200h-cnn-v2`,
`wavlm-large-copt-si-ta-1h-v2-smoke`. `make name MODEL=… VARIANT=… TAG=…` prints it. A model's
un-adapted base is its **frozen baseline**, `<model>-frozen` (e.g. `wavlm-large-frozen`).

The name is the run's folders, its tmux session, its DagsHub training run and its SLSB
leaderboard row:

| Output | Path |
|---|---|
| Checkpoints, final model, `run.json` | `models/<name>/` |
| Selected checkpoint | `models/<name>/selected/` |
| Merged config, curves, metrics, selection report | `reports/<name>/` (`config.yaml`, `pretrain_curves.csv`, `pretrain_metrics.json`, `checkpoint_selection.json`; homog: `pretrain_language_curves.csv`) |
| Benchmark | `reports/<name>/bench/` (SLSB's files + `metrics.json`) |
| Results table | `reports/<name>/results.md`, `results_table.csv` |
| Logs | `logs/<name>/train.log`, `ckpt.log`, `bench.log` |
| DagsHub | ssl-pretraining run `<name>` and leaderboard row `<name>` |

Data shared between runs is named by its **data id**, `si-ta-<hours>h[-<tag>]`:
`data/manifests/<data id>/`, `data/shars/<data id>/`, `reports/data/<data id>/` (selection and
pull reports), `models/kmeans/<model>-L<layer>-k<k>-<data id>.joblib` and
`data/labels/<model>-L<layer>-k<k>-<data id>.jsonl.gz`.

**What each piece of data was made from.** A data id is only a name, so every data stage also
writes a provenance record next to its output: `data/shars/<data id>.provenance.json` (the
manifest's sha256, the cuts, hours by language, each shard file's hash and the commit),
`<k-means>.provenance.json` (the shards it was fitted on and its own sha256) and
`<labels>.provenance.json` (the shards labelled and the k-means used). Training checks these
against the manifest and the files on disk before update 0, and logs the result as `data.*`
tags on its DagsHub run.

**One name, one config, one version.** `models/<name>/run.json` records the name's slots, the
pipeline version and a fingerprint of the config; `make train`, `ckpt` and `bench` stop if the
folder belongs to a different config or version, or holds checkpoints without a `run.json`.
`make select` refuses to replace a selection with a different one (`FORCE=1` does it on
purpose), and `make fit-kmeans` refuses to overwrite a k-means fitted on other shards
(`FORCE=1` refits).

### New selections

Every run trains on data A, so this is only needed for a deliberately different selection
(other hours, languages or settings). A selection is named by its data id, so it needs a variant
that changes the selection settings, plus a tag; it then gets its own `data/manifests/<data id>/`
and never touches data A. The `smoke-1h` variant is an example.

```bash
make snapshot              # freeze the Google Sheet catalog -> data/catalog/catalog_latest.csv (all selections)
make index                 # list every wav on the Drive mount (relpath + size) -> drive_index.tsv (all selections)
make select    VARIANT=…   # dedupe, pin each clip to its file, split train/holdout -> data/manifests/<data id>/
make pull      VARIANT=…   # copy the selected clips off the mount -> data/raw/
make shard     VARIANT=…   # -> data/shars/<data id>/ (+ its provenance record)
```

`make select` needs `data/catalog/eval_contamination_blocklist.txt` (the channels used by the
SLSB evaluation sets, which must never be trained on); without it, it warns that no channel is
excluded. It refuses to replace an existing selection under the same data id with a different
one (other settings, or other clips because the catalog changed); `FORCE=1` replaces it on
purpose.

**Why `make index` exists.** The sheet's `name_in_drive` (`<hash>_NNN.wav`) is **not** unique
on the Drive: the same name recurs across different source videos with different audio.
`select` therefore pins each catalog row to a real file by `(language, genre, name, size)`
against the index, records that path (not the bare name) in the manifests, and gives every clip
a unique id. Repeated sheet rows are collapsed; rows that don't resolve to exactly one file are
set aside in `reports/data/<data id>/unresolved_clips.csv` rather than guessed.

**Importing a selection made elsewhere (2000 h).** `make select` picks whole channels and cannot
balance programmes and speakers, so the 2000 h selection (`si-ta-2000h`, 1000 h per language) is
chosen outside the pipeline and imported. All five models then use the same clips:

```bash
export D="VARIANT=configs/variants/2000h.yaml"
make import-selection $D TRAIN_CSV=… DEV_CSV=… CHECK=1   # check only
make import-selection $D TRAIN_CSV=… DEV_CSV=…           # -> data/manifests/si-ta-2000h/
make shard $D                                            # once per server, for every model
```

It writes nothing if a clip is not `tagged=yes`, comes from an excluded channel (`FORBID=`,
default `aaivu`), is listed twice, has another size on disk, or shares a source with the dev
clips, or if a language is more than 2% off its hours. `selection.json` records the sha256 of
both CSVs. Pass the same `VARIANT` to every later stage: it also sets 45,000 updates (about 9
passes) for every model, a milestone every 4,500 and a 3-seed ASR probe with a speaker tie-break
for `make ckpt`. For `xlsr` add `gumbel05.yaml`
(`VARIANT=configs/variants/2000h.yaml,configs/variants/gumbel05.yaml`), so the Gumbel temperature
stays at 0.5 as in its 200 h runs. The label files (about 400 MB each) are not in git; copy one with its
`.provenance.json` and its k-means model to reuse it.

`train.jsonl` (176 MB) is over GitHub's file limit too, so git holds `train.jsonl.gz`. On another
server, unpack it before `make shard` or `make train`; it needs no import and no CSVs:

```bash
gzip -dk data/manifests/si-ta-2000h/train.jsonl.gz
```

### Variants and tags

A **variant** is an overlay in `configs/variants/` holding only what it changes; pass one or
more with `VARIANT=` (comma-separated), and the run's name follows:

| Variant | Changes | Name |
|---|---|---|
| `cnn.yaml` | the CNN feature encoder trains (full CoPT) | `…-cnn` |
| `homog.yaml` | language-homogeneous updates | `…-homog` |
| `gclora.yaml` | PE-CoPT with GC-LoRA on every W_o, CNN frozen (WavLM, XLS-R, wav2vec2; see [docs/gc-lora.md](docs/gc-lora.md)) | method slot |
| `gclora-*.yaml` | GC-LoRA pilots, head-only reference, LoRA-Output control, CNN stem LoRA ablation, smoke | `…-u1500-v2-lr6e-5`, `…-v2-loraout`, `…-v2-stem`, … |
| `adapter.yaml`, `lora.yaml` | other PE-CoPT methods (templates, not implemented yet) | method slot |
| `2000h.yaml` | the shared 2000 h selection, 45,000 updates (see [New selections](#new-selections)) | `…-si-ta-2000h-u45000` |
| `smoke-1h.yaml` | 1 h selection, 68 updates, ER-only benchmark, the 200 h k-means; tag `smoke` | `…-si-ta-1h-v2-smoke` |

```bash
make train MODEL=hubert                                          # -> hubert-large-copt-si-ta-200h-v2
make train MODEL=hubert VARIANT=configs/variants/cnn.yaml        # -> hubert-large-copt-si-ta-200h-cnn-v2
make train MODEL=xlsr VARIANT=configs/variants/cnn.yaml,configs/variants/homog.yaml
                                                                 # -> xlsr300m-copt-si-ta-200h-cnn-homog-v2
```

A variant may change any setting, but one the name does not show (a learning rate, a mask
probability, …) needs a **tag** (`TAG=lr1e-4`), or the stage refuses to start, so two
different runs can never share a name. A variant that changes the *selection* (like
`smoke-1h`) also gives the data its own id (`si-ta-1h-smoke`), so it never overwrites the
200 h manifests or shards. Use the same `MODEL`/`VARIANT`/`TAG` for every stage of the run.

**k-means and labels are per model and data**, not per run: every run of a model on
`si-ta-200h` shares `models/kmeans/<model>-L<layer>-k<k>-si-ta-200h.joblib` and its labels, so
`make fit-kmeans`/`make labels` run once per model and data. A run on other data labels its own
shards; `cluster.kmeans_data` can point it at another selection's k-means (the smoke variant
reuses the 200 h one).

## Training knobs

- **Memory / OOM**: run `make phase0 MODEL=<key>` first; it prints peak GPU memory and a
  wall-clock estimate for the configured `max_updates`, and saves them to
  `logs/phase0/<key>-cnn-<frozen|trainable>.json` (this server's; the older measurements
  committed as `reports/phase0-<key>.json` are kept and never overwritten). If training OOMs, lower
  `pretrain.per_device_max_seconds` in the model's params file to a divisor of
  `target_batch_seconds` (1600: e.g. 200 → 160 or 100), so gradient accumulation keeps the
  effective batch the same (accumulation steps are `int(1600 / (seconds × GPUs))`, so 150 would
  give 10 × 150 = 1,500 s updates). The setting is not in the run's name, so give the run a
  `TAG=`. `PHASE0_ARGS=--no-freeze-cnn` measures the
  trainable-CNN case.
- **CNN feature encoder**: frozen by default (`pretrain.freeze_feature_encoder: true`,
  transformer-only CoPT). `VARIANT=configs/variants/cnn.yaml` trains it too (full CoPT, the run
  is named `…-cnn`; more memory, so check `make phase0` with `PHASE0_ARGS=--no-freeze-cnn`
  first). Configurable for all five models.
- **Dropout and LayerDrop**: set in each params file (`pretrain.layerdrop`, `hidden_dropout`,
  `attention_dropout`, `activation_dropout`, `feat_proj_dropout`, and for XLS-R and wav2vec2
  `feat_quantizer_dropout`), passed to the model when it is loaded, checked on the loaded model,
  and logged to DagsHub from the loaded model. Training stops if the model did not take a value.
  Every params file has its base model's own `config.json` values, which `main`'s trainers
  already used (the HuBERT family set LayerDrop and inherited the dropouts; XLS-R and wav2vec2
  inherited all of them), so making them explicit changed no training:

  | Model | LayerDrop | hidden | attention | activation | feat_proj | quantizer |
  |---|---|---|---|---|---|---|
  | hubert (`hubert-large-ll60k`) | 0.1 | 0.1 | 0.1 | 0.0 | 0.1 | |
  | mhubert147 (`mHuBERT-147`) | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | |
  | wavlm (`wavlm-large`) | 0.1 | 0.1 | 0.1 | 0.0 | 0.1 | |
  | xlsr (`wav2vec2-xls-r-300m`) | 0.1 | 0.1 | 0.1 | 0.0 | 0.1 | 0.0 |
  | wav2vec2 (`wav2vec2-large-lv60`) | 0.0 | 0.1 | 0.1 | 0.1 | 0.1 | 0.0 |

  These are not the values the models were originally pre-trained with (XLS-R and HuBERT-Large
  used LayerDrop 0 and no dropout), so they are a candidate for a pilot; a change to them is a
  change of method, and would come with a new pipeline version.

## Resuming after a crash

### Restarting by itself

`make start` runs `make train` in tmux and brings it back without anyone logging in
(`scripts/autoresume.sh`). It registers the run in `runs/<name>.run` and adds one `@reboot` line to
your crontab (once; other lines are kept; no sudo). Then:

- **Power cut or reboot:** once the machine is on again, the tmux session reopens, waits for the GPU
  and up to 30 minutes for the network (DagsHub), and training resumes from the newest checkpoint.
- **Crash:** it tries again after a minute, and gives up after 3 failures in a row without a new
  checkpoint. The next reboot tries again.
- **The later stages too:** `make start $M THEN="ckpt bench report"` also selects the checkpoint,
  benchmarks it and writes the results table once training has finished. After a power cut it goes
  on with the stage it was in. They do not run if training stops before its last update.
- **Same code:** the run trains from its own checkout of the commit it was started from
  (`runs/code-<commit>/`), so you can commit, switch branches or leave edits unfinished meanwhile.
- **It ends** when training and the `THEN=` stages finish, when the health checks stop it, or with `make stop` or Ctrl-C
  in its window. Continue a stopped run with the same `make start`.

`make start` refuses uncommitted code and a second run on the same GPU. What happened is in
`logs/<name>/autoresume.log`. It is for one server; start multi-node runs with `make train`.
The machine must switch itself on when the power returns: that is a BIOS setting, not ours.

### What a resume does

Checkpoints (model + optimizer state + step) are written every `pretrain.save_every_updates`,
**atomically**: everything lands in a `.tmp` dir that is renamed into place, so a crash
mid-save can never leave a checkpoint that looks valid, and it is synced to disk first, so neither
can a power cut. Relaunching the same `make train`
command **resumes automatically** from the newest complete checkpoint in `models/<name>/`
(falling back to the previous one if the newest is unreadable), the loss-curve CSV keeps its
history, and the DagsHub run continues. Relaunching a run that already reached `max_updates`
does nothing. A run can only resume its own folder (`run.json`): training it longer or with
other settings is a different run, with its own name; resume it from the old checkpoint with
`--resume-from`. Steps logged between the last checkpoint and the crash are trained again,
so on DagsHub they appear twice in the run's metric history (MLflow keeps every point it was
sent); `reports/<name>/pretrain_curves.csv` keeps only the re-run values.

To choose explicitly:

```bash
bash scripts/launch_pretrain.sh --model wavlm \
    --resume-from models/wavlm-large-copt-si-ta-200h-v2/checkpoint-9000   # a specific checkpoint
bash scripts/launch_pretrain.sh --model wavlm --no-resume          # ignore checkpoints, start over
```

Resume restores the model, optimizer and step, **not** the exact data position: the loader is
re-seeded with the resume step, so a resumed run re-sees some clips, which is fine for SSL pre-training
but not a bit-for-bit continuation.

## Training-health detection

The trainer stops a run that is clearly going nowhere, counted once per
`pretrain.eval_every_updates` updates:

- **Contrastive** (`xlsr`, `wav2vec2`): codebook collapse: training stops when codebook
  perplexity stays below `monitoring.perplexity_floor` for `monitoring.consecutive_alerts`
  readings in a row (defaults 10.0 and 5 → 2,500 updates at the default interval).
- **Masked prediction** (`mhubert147`, `hubert`, `wavlm`): a stall: masked-frame accuracy at
  the random-guess floor, or prediction perplexity near 1 (one cluster predicted for
  everything), for the configured number of consecutive checks.

## Checkpoint selection

`make ckpt` evaluates the milestone checkpoints with a fast SLSB proxy task
(`checkpoint_selection.proxy_task`) and keeps the best, **ranked on the dev score** slsb records
in each result's `details` (dev CER for ASR, dev accuracy for SID, …), never the test metric,
so the test set never influences selection. The winner is copied to `models/<name>/selected/`,
and the scores go to `reports/<name>/checkpoint_selection.json` and to the run on DagsHub.
If the proxy eval fails for any milestone, `make ckpt` stops without selecting (a failed
milestone would otherwise just rank last); fix the slsb error it prints and run it again.

**Near-ties.** With `checkpoint_selection.tie_break` set (as in `2000h.yaml`), milestones whose
dev CER is within `margin` of the best are treated as level, since the probe itself varies by
about 0.002. They are compared on the dev error of `tasks` (speaker ID and verification, mean);
if that is also within `margin`, the latest one is kept. Without `tie_break` the lowest dev CER
wins. The report lists the tied checkpoints and their errors.

**Speaker scores of every checkpoint (optional).** `make ckpt` probes the speaker tasks only for
near-ties. To see how speaker information changes over the whole training, run this after it:

```bash
make score-ckpt $M               # speaker ID and verification, every milestone
make score-ckpt $M TASKS=sid     # speaker ID only
```

It uses the same probes, seeds and dev scores as `make ckpt` and **does not change the selected
checkpoint**. The scores go to `reports/<name>/checkpoint_scores.csv` (one row per checkpoint and
task: mean, s.d. and each seed) and to the run on DagsHub as `checkpoint_scores/*` curves over
updates (`NO_LOG=1` skips DagsHub). An interrupted run is completed by the same command;
`FORCE=1` scores everything again. With 10 milestones and 3 seeds, expect about 9 h for WavLM
Large and 5 h for XLS-R. To run it by itself after everything else, end `make start`'s stages with
it: `THEN="ckpt bench report score-ckpt"`.

**Completion gate.** `make ckpt` and `make bench` refuse to run until the run's pre-training has
**finished** (`reports/<name>/pretrain_metrics.json` with `completed: true`), so a half-trained
checkpoint is never selected or scored. Override with `ALLOW_INCOMPLETE=1` (e.g. a smoke test);
`FROZEN=1` and an explicit `UPSTREAM=` skip the gate. `make bench` also fails if `slsb`
left any task unfinished (it exits 0 even on a partial run), so a partial benchmark is never
recorded as complete.

## Baseline comparisons

`make report` writes `reports/<name>/results.md` (and `results_table.csv`): one row for the run
and one per frozen baseline in the model's `benchmark.baselines` (model keys), leaving a row empty (a single dash) when
it has no `metrics.json` for it, rather than fabricating a score. A frozen baseline is a
model's un-adapted base, named `<model>-frozen`; benchmark each once with `FROZEN=1`:

```bash
make bench MODEL=wavlm FROZEN=1        # microsoft/wavlm-large -> reports/wavlm-large-frozen/bench/
make bench MODEL=xlsr FROZEN=1         #                       -> reports/xlsr300m-frozen/bench/
make report MODEL=wavlm
```

Each also logs its leaderboard row (`wavlm-large-frozen`), and has no training run. Any other
checkpoint or Hugging Face id can be benchmarked with `UPSTREAM=` (results in
`reports/<OUT or its path>/bench/`); it is logged to the leaderboard only with a row name,
`NAME=`, so an ad-hoc checkpoint can never overwrite a run's row.

## Where results go (DagsHub)

Credentials: `DAGSHUB_USER` / `DAGSHUB_TOKEN` in `.env`. A run has the same name on both:
its training run in Model-Training-Pipeline and its row on the SLSB leaderboard. Checkpoints
stay on the training server, and the files in `reports/<name>/` stay there until someone
commits them.

**Training → `Model-Training-Pipeline.mlflow`, experiment `ssl-pretraining`** (`mlflow:` in the
params file), one run per training run, named `<name>`:

- tags `kind=adapted`, `family`, `base_model`, `slsb.model=<name>`, the name's slots (`model`,
  `method`, `languages`, `hours`, `cnn`, `updates`, `passes_planned`, `batching`, `version`,
  `data`, `tag`), the data trained on (`data.*`: manifest and cut hashes, hours, k-means), the
  code each segment ran with (`code.commit.from_update_<N>`, `code.dirty.from_update_<N>`;
  the diff under `code/` when dirty) and a note;
- params: the training settings, `output_dir`, `params_commit` (the full commit the run started
  from), `trained` (start to end),
  `selected_checkpoint` once `make ckpt` ran, and `language_batching_*` for a homog run;
- metrics: the `train/*` curves every `eval_every_updates`, `lang/<language>/*` for a homog
  run, and `checkpoint_selection/<checkpoint>` (each milestone's dev score) from `make ckpt`;
- files: `params.yaml` (the merged config), `pretrain_curves.csv`, `pretrain_metrics.json`,
  `pretrain_language_curves.csv` (homog), `kmeans_stats.json` (HuBERT family), and
  `checkpoint_selection.json` from `make ckpt`, `checkpoint_scores.csv` from `make score-ckpt`.

A resumed run continues the same MLflow run (its id is in `models/<name>/mlflow_run_id.txt`). A
run ends **FINISHED** only when it reached `max_updates`; stopped early (stall / collapse
detector, kill signal) it ends **KILLED**, crashed **FAILED**. Frozen baselines have no
training run.

**Benchmark → `SLSB-benchmark.mlflow`, experiment `slsb-<protocol>`** (the leaderboard), written
by `make bench` itself as **one row per run**: `slsb run` (without live MLflow logging) writes
`reports/<name>/bench/`, and SLSB's own `scripts/log_results.py` logs it as the row `<name>`
(or `<model>-frozen` with `FROZEN=1`): every task's metric (mean over seeds) and its `_std`,
with `kind`, `family`, `base_model`, `checkpoint`, `pretrain_hours`, protocol and slsb version,
and `per_seed.csv` plus the results folder as files. A run's row then gets the same name-slot
tags as its training run. A full row covers all six task families (`benchmark.tasks`); a
variant may benchmark fewer (the smoke variant: ER only), and the row's note then says which.
A model that already has a row is left alone unless `REPLACE=1`; after a protocol release that
changed only some tasks, re-run those with `CARRY_OVER=1`. Without the credentials (or with
`NO_LOG=1`) the results stay local and the logging command is printed. `DRY_RUN=1` prints the
commands only. `benchmark.slsb_version` pins the protocol (`make bench` refuses another slsb).

## Multi-node (DDP)

Training uses `torchrun` via [`scripts/launch_pretrain.sh`](scripts/launch_pretrain.sh).
Gradients are normalised once per update by the masked-position count across all micro-batches
and ranks; ranks verify they agree on the resume step before starting. One shared `.env` supplies
defaults; shell-provided values win, so per node (inside `tmux` on each):

```bash
# first, confirm the inter-node link is actually used (ConnectX-7); see configs/nccl-env.sh,
# NCCL_SOCKET_IFNAME must match your real interface name:
MASTER_ADDR=<node 0 address> NODE_RANK=0 bash scripts/nccl_bandwidth_test.sh   # on node 0
MASTER_ADDR=<node 0 address> NODE_RANK=1 bash scripts/nccl_bandwidth_test.sh   # on node 1

# then train:
NNODES=2 NODE_RANK=0 MASTER_ADDR=<node 0 address> make train MODEL=wavlm   # node 0 (rendezvous host)
NNODES=2 NODE_RANK=1 MASTER_ADDR=<node 0 address> make train MODEL=wavlm   # node 1
```

Copy the run folder (`models/<name>/`, including its `run.json`) to every node before resuming a
multi-node run (each rank reads its own folder; a mismatch is detected and stops all ranks rather
than letting their optimizers diverge).

## DVC

`dvc.yaml` describes the data stages and the default **mHuBERT-147** run
(`mhubert147-copt-si-ta-200h-v2`, data `si-ta-200h`) end to end (its `vars` come from
`params-mhubert147.yaml`); `dvc repro` runs whatever is stale. The other four models
are driven by `make`, not DVC; there is no `dvc-<model>.yaml`. `pipeline.eval.benchmark` bridges
slsb's real output filename (`results_<upstream-with-/-as-__>.json`) to the fixed `metrics.json`
path `dvc.yaml` and `report.py` expect. **Don't `dvc repro` blindly**, as it can retrain for
hours.

There is no `dvc.lock` until a stage is run (or `dvc commit`ted) with the current layout: the old
one described pre-refactor paths and was removed rather than rewritten, because DVC would have
recorded today's catalog as the source of the existing selection. The selection every run uses,
`si-ta-200h` (193.63 h), is fixed by its committed manifests and `selection.json`, which records
the catalog's md5 from the original lock; `make select` refuses to replace it.

## Testing

```bash
make test     # pytest (GPU-only: builds models on CUDA, no CPU fallbacks)
make lint     # ruff check + format --check
```

## Layout

Code is grouped by concern; a model differs from another only by its registry spec and its
`params-<model>.yaml`, so there is no per-model trainer: the engine is per objective *family*.

```
params-data.yaml            shared data selection + sharding
params-<model>.yaml         one per model: base, objective, cluster, selection, benchmark
configs/variants/           overlays: cnn, homog, adapter / lora / gclora (+ gclora-*), 2000h, smoke-1h
docs/gc-lora.md             GC-LoRA continued pre-training: placement, runs, checkpoints, checks
src/pipeline/
  train.py                  CLI entry point; dispatches on objective family
  common/                   infra used everywhere (no model/family logic)
    schema.py  device.py  checkpoints.py  callbacks.py  datamodule.py
    naming.py                 run names and data ids
    tracking.py               the run's folder (run.json) and its DagsHub record (ssl-pretraining)
  models/                   one file per model (its ModelSpec) + the registry
    registry.py  spec.py  mhubert147.py  hubert.py  wavlm.py  xlsr.py  wav2vec2.py
  training/                 the engine: one trainer per objective family
    masked_prediction.py       HuBERT / mHuBERT-147 / WavLM
    contrastive.py             XLS-R / wav2vec2
    masked_model.py            backbone + linear cluster-id head
    language_batching.py       language-homogeneous updates (homog)
  pecopt/                   full_copt (default), GC-LoRA (gc_lora.py; gc_lora_wav2vec2.py for XLS-R), adapter / LoRA templates
  data/                     snapshot_catalog / drive_index / select / import_selection / materialise / shard
  labels/                   fit_kmeans / assign_cluster_labels / layer_features (k-means targets)
  eval/                     select_checkpoint / score_checkpoints / benchmark (+ slsb.py) / report / layer_drift
scripts/
  launch_pretrain.sh        torchrun wrapper (single- and multi-node)
  phase0_throughput.py      throughput / memory probe
  nccl_bandwidth_test.sh    inter-node link check before multi-node training
```
