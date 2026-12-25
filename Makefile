.PHONY: setup lint test check-slsb phase0 snapshot index select import-selection pull shard fit-kmeans labels train start stop status ckpt score-ckpt bench report name run-name all clean help

# Load local credentials/config for recipes. Values already supplied by the
# shell win over .env (make's own include would otherwise overwrite them, e.g.
# NODE_RANK=1 make train would silently run as rank 0): remember what the
# environment had, include .env, then put those values back.
ENV_VARS := DAGSHUB_USER DAGSHUB_TOKEN GOOGLE_SHEET_ID GOOGLE_CLIENT_SECRET_JSON HF_TOKEN MASTER_ADDR MASTER_PORT NNODES NODE_RANK SLSB_BIN SLSB_DIR
$(foreach v,$(ENV_VARS),$(if $(filter environment,$(origin $(v))),$(eval _SHELL_$(v) := $($(v)))))
-include .env
$(foreach v,$(ENV_VARS),$(if $(filter environment,$(origin _SHELL_$(v))),,$(if $(filter file,$(origin _SHELL_$(v))),$(eval $(v) := $(_SHELL_$(v))))))
export $(ENV_VARS)

PYTHON ?= $(if $(wildcard $(CURDIR)/.venv/bin/python),$(CURDIR)/.venv/bin/python,python3)
export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH))

# Model-specific targets (name, phase0, fit-kmeans, labels, train, start, ckpt, score-ckpt, bench, report, all)
# need MODEL=mhubert147|hubert|wavlm|xlsr|wav2vec2, e.g. `make train MODEL=wavlm`. There is
# deliberately no default: a forgotten MODEL= would otherwise train the wrong model for days.
MODEL ?=
MODEL_KEYS := mhubert147, hubert, wavlm, xlsr or wav2vec2
# First recipe line of every model-specific target: stops make before anything runs.
REQUIRE_MODEL = $(if $(MODEL),,$(error MODEL is not set; pass one of $(MODEL_KEYS), e.g. `make $@ MODEL=wavlm`))
# The shared data config the data stages read (with the same VARIANT/TAG as the run, a variant
# that changes the selection -- e.g. smoke-1h -- gets its own data id and folders).
DATA_CONFIG ?= params-data.yaml
ifeq ($(MODEL),)
  # data stages, lint, test, ... don't need a model
else ifeq ($(MODEL),mhubert147)
  CONFIG := params-mhubert147.yaml
  HAS_KMEANS := 1
else ifeq ($(MODEL),hubert)
  CONFIG := params-hubert.yaml
  HAS_KMEANS := 1
else ifeq ($(MODEL),wavlm)
  CONFIG := params-wavlm.yaml
  HAS_KMEANS := 1
else ifeq ($(MODEL),xlsr)
  CONFIG := params-xlsr.yaml
else ifeq ($(MODEL),wav2vec2)
  CONFIG := params-wav2vec2.yaml
else
  $(error Unknown MODEL '$(MODEL)'; use $(MODEL_KEYS))
endif

# A run's name is derived from its config (pipeline.common.naming):
#   <model>-<method>-si-ta-<hours>h[-cnn][-homog][-u<N>]-v<N>[-<tag>]   e.g. wavlm-large-copt-si-ta-200h-v2
# VARIANT= overlays the params file (comma-separated: VARIANT=configs/variants/cnn.yaml,...),
# TAG= adds a free-text suffix. Pass the SAME MODEL/VARIANT/TAG to every stage of a run.
VARIANT ?=
TAG ?=
comma := ,
RUN_ARGS := $(foreach v,$(subst $(comma), ,$(VARIANT)),--variant=$(v)) $(if $(TAG),--tag=$(TAG))
# Benchmark/selection refuse an unfinished run; ALLOW_INCOMPLETE=1 overrides (e.g. a smoke test).
INCOMPLETE_ARG := $(if $(ALLOW_INCOMPLETE),--allow-incomplete)
NAME_CMD = $(PYTHON) -m pipeline.common.naming --config $(CONFIG) $(RUN_ARGS)
RUN = $(shell $(NAME_CMD))
# Second recipe line of the run targets: a config that cannot be named (the error is printed
# above) must stop make, not go on with an empty name (logs//train.log, a torchrun to nowhere).
REQUIRE_RUN = $(if $(RUN),,$(error could not compute the run name for MODEL=$(MODEL) VARIANT=$(VARIANT) TAG=$(TAG); see the error above))
# the bench log goes with what is benchmarked: the run, or the model's frozen baseline
BENCH_LOG = logs/$(if $(FROZEN),$(shell $(NAME_CMD) --frozen),$(if $(UPSTREAM),$(or $(NAME),adhoc),$(RUN)))/bench.log

name:  ## print this MODEL/VARIANT/TAG's run name (folders, tmux session, DagsHub run and row)
	$(REQUIRE_MODEL)
	@$(NAME_CMD)

run-name: name  ## same as `make name`

help:  ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(firstword $(MAKEFILE_LIST)) | sort | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "  %-15s %s\n", $$1, $$2}'

setup:  ## install package + dev deps
	$(PYTHON) -m pip install -e ".[data,dev]"

lint:  ## ruff check + format check
	$(PYTHON) -m ruff check src tests scripts && $(PYTHON) -m ruff format --check src tests scripts

test:  ## run unit tests
	$(PYTHON) -m pytest -q tests/

# ── Individual pipeline stages ──────────────────────

phase0:  ## measure GPU throughput (run first!); VARIANT= for a PE-CoPT method, PHASE0_ARGS=--no-freeze-cnn for a trainable CNN
	$(REQUIRE_MODEL)
	$(PYTHON) scripts/phase0_throughput.py --model $(MODEL) --steps 100 $(RUN_ARGS) $(PHASE0_ARGS)

snapshot:  ## pull catalog from Google Sheet
	@if [ -z "$${GOOGLE_SHEET_ID:-}" ]; then \
		echo "ERROR: set GOOGLE_SHEET_ID before running make snapshot" >&2; \
		exit 1; \
	fi
	$(PYTHON) -m pipeline.data.snapshot_catalog \
	  --sheet-id $${GOOGLE_SHEET_ID} --out data/catalog

index:  ## index every wav on the Drive mount (relpath + size)
	$(PYTHON) -m pipeline.data.drive_index --config $(DATA_CONFIG)

select:  ## select the training subset (needs `make index` first; FORCE=1 to replace a different selection)
	$(PYTHON) -m pipeline.data.select --config $(DATA_CONFIG) $(RUN_ARGS) $(if $(FORCE),--force)

# Channels an imported selection may never contain (comma-separated).
FORBID ?= aaivu
import-selection:  ## import a selection made elsewhere: TRAIN_CSV= DEV_CSV= VARIANT= (CHECK=1 writes nothing; FORCE=1 replaces)
	$(if $(and $(TRAIN_CSV),$(DEV_CSV)),,$(error set TRAIN_CSV= and DEV_CSV=, the two lists to import))
	$(PYTHON) -m pipeline.data.import_selection --config $(DATA_CONFIG) $(RUN_ARGS) \
	  --train-csv "$(TRAIN_CSV)" --dev-csv "$(DEV_CSV)" \
	  $(foreach c,$(subst $(comma), ,$(FORBID)),--forbid-channel=$(c)) \
	  $(if $(CHECK),--check-only) $(if $(FORCE),--force)

pull:  ## copy the selected clips from the Drive mount to data/raw/
	$(PYTHON) -m pipeline.data.materialise --config $(DATA_CONFIG) $(RUN_ARGS)

shard:  ## shard WAVs into Lhotse Shar tarballs (skipped when up to date; FORCE=1 to rebuild)
	$(PYTHON) -m pipeline.data.shard --config $(DATA_CONFIG) $(RUN_ARGS) $(if $(FORCE),--force)

fit-kmeans:  ## fit k-means on layer features of MODEL's base model -> models/kmeans/ (skipped when up to date; FORCE=1 refits)
	$(REQUIRE_MODEL)
ifndef HAS_KMEANS
	$(error MODEL=$(MODEL) uses a contrastive objective and has no k-means step)
endif
	$(PYTHON) -m pipeline.labels.fit_kmeans --config $(CONFIG) $(RUN_ARGS) $(if $(FORCE),--force)

labels:  ## assign cluster-id pseudo-labels to every training cut (needs `make fit-kmeans` first; skipped when up to date; FORCE=1 relabels)
	$(REQUIRE_MODEL)
ifndef HAS_KMEANS
	$(error MODEL=$(MODEL) uses a contrastive objective and has no cluster labels)
endif
	$(PYTHON) -m pipeline.labels.assign_cluster_labels --config $(CONFIG) $(RUN_ARGS) $(if $(FORCE),--force)

train:  ## continued pre-training of MODEL -> models/<run>/, reports/<run>/ (HuBERT family: `make labels` first)
	$(REQUIRE_MODEL)
	$(REQUIRE_RUN)
	@mkdir -p logs/$(RUN)
	bash -o pipefail -c 'bash scripts/launch_pretrain.sh --config $(CONFIG) $(RUN_ARGS) 2>&1 | tee -a logs/$(RUN)/train.log'

start:  ## `make train` in tmux, restarted by itself after a power cut, a reboot or a crash; THEN="ckpt bench report" runs those after it
	$(REQUIRE_MODEL)
	$(REQUIRE_RUN)
	@MODEL='$(MODEL)' VARIANT='$(VARIANT)' TAG='$(TAG)' THEN='$(THEN)' bash scripts/autoresume.sh start $(RUN)

stop:  ## stop the run started with `make start`, for good (the same `make start` continues it)
	@bash scripts/autoresume.sh stop

status:  ## the runs that restart by themselves, and their newest checkpoints
	@bash scripts/autoresume.sh status

check-slsb:  ## the slsb make ckpt / make bench will run (SLSB_BIN, else ../SLSB-benchmark/.venv, else PATH) and its version
	@$(PYTHON) -m pipeline.eval.slsb

ckpt:  ## select the best checkpoint via proxy eval -> models/<run>/selected/
	$(REQUIRE_MODEL)
	$(REQUIRE_RUN)
	@mkdir -p logs/$(RUN)
	bash -o pipefail -c '$(PYTHON) -m pipeline.eval.select_checkpoint --config $(CONFIG) $(RUN_ARGS) $(INCOMPLETE_ARG) 2>&1 | tee -a logs/$(RUN)/ckpt.log'

score-ckpt:  ## optional: speaker dev scores of EVERY milestone -> reports/<run>/checkpoint_scores.csv (TASKS=sid,asv; FORCE=1 rescores; NO_LOG=1); does not change the selection
	$(REQUIRE_MODEL)
	$(REQUIRE_RUN)
	@mkdir -p logs/$(RUN)
	bash -o pipefail -c '$(PYTHON) -m pipeline.eval.score_checkpoints --config $(CONFIG) $(RUN_ARGS) $(INCOMPLETE_ARG) $(if $(TASKS),--tasks=$(TASKS)) $(if $(FORCE),--force) $(if $(NO_LOG),--no-log) 2>&1 | tee -a logs/$(RUN)/score-ckpt.log'

bench:  ## SLSB benchmark -> reports/<run>/bench/ + one leaderboard row; FROZEN=1 for <model>-frozen, UPSTREAM= NAME= for any other
	$(REQUIRE_MODEL)
	$(REQUIRE_RUN)
	@mkdir -p $(dir $(BENCH_LOG))
	bash -o pipefail -c '$(PYTHON) -m pipeline.eval.benchmark --config $(CONFIG) $(RUN_ARGS) $(INCOMPLETE_ARG) $(if $(FROZEN),--frozen) $(if $(UPSTREAM),--upstream=$(UPSTREAM)) $(if $(NAME),--name=$(NAME)) $(if $(OUT),--out=$(OUT)) $(if $(NOTE),--note="$(NOTE)") $(if $(REPLACE),--replace) $(if $(CARRY_OVER),--carry-over) $(if $(NO_LOG),--no-log) $(if $(DRY_RUN),--dry-run) 2>&1 | tee -a $(BENCH_LOG)'

report:  ## results table of the run vs its frozen baselines -> reports/<run>/results.md
	$(REQUIRE_MODEL)
	$(REQUIRE_RUN)
	$(PYTHON) -m pipeline.eval.report --config $(CONFIG) $(RUN_ARGS)

# ── Full pipeline ───────────────────────────────────

all:  ## MODEL's whole pipeline (needs data/ selected+materialised): shard, [k-means, labels,] train, ckpt, bench, report
	$(REQUIRE_MODEL)
	$(MAKE) shard VARIANT=$(VARIANT) TAG=$(TAG)
ifdef HAS_KMEANS
	$(MAKE) fit-kmeans labels MODEL=$(MODEL) VARIANT=$(VARIANT) TAG=$(TAG)
endif
	$(MAKE) train ckpt bench report MODEL=$(MODEL) VARIANT=$(VARIANT) TAG=$(TAG)

clean:  ## remove local data and models: data/raw, data/shars, models/ (keeps reports/ and the DVC cache)
	rm -rf data/raw data/shars models/
