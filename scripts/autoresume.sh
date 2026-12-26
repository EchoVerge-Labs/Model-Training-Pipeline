#!/usr/bin/env bash
# Train a run in tmux and carry on by itself after a power cut, a reboot or a crash.
# Used through make (MODEL= VARIANT= TAG= as for `make train`):
#   make start    train in a tmux session named after the run; THEN="ckpt bench report" runs those
#                 stages, in that order, once training has finished
#   make stop     stop it, and do not restart it (needs no MODEL=)
#   make status   what is registered, whether it is running, its newest checkpoint
#
# `make start` registers the run in runs/<run>.run and checks out the current commit in
# runs/code-<commit>/, so every restart trains with the code the run began with, whatever branch or
# unfinished edits the repository holds by then. data/, models/, logs/ and reports/ there are
# links to the real ones. An @reboot line in the user's crontab runs `boot`, which reopens the
# tmux session of every registered run; `make train` then resumes from the newest checkpoint.
# The registration ends when training ends (finished, or stopped by the health checks) and the THEN
# stages are done, or by `make stop` / Ctrl-C.
#
# Runs from the repository root. The copy in runs/ is the one that keeps running, so changing
# this file or the branch does not touch a run in progress.
set -uo pipefail

REPO=$(pwd -P)
RUNS=$REPO/runs
LINKS=(data models logs reports .venv .env)
RETRY_SECONDS=${RETRY_SECONDS:-60}
MAX_FAILURES=3                       # in a row without a new checkpoint
THEN=$(echo ${THEN:-})               # stages to run after training, single-spaced
NETWORK_WAIT_MINUTES=${NETWORK_WAIT_MINUTES:-30}

say() { echo "$(date '+%F %T') $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
running() { tmux has-session -t "=$1" 2>/dev/null; }
newest_checkpoint() {
    ls "$REPO/models/$1" 2>/dev/null | sed -n 's/^checkpoint-\([0-9]\+\)$/\1/p' | sort -n | tail -1
}

set_record() {  # KEY VALUE (plain words), only in a registration that still exists
    [ -e "$record" ] && sed -i "s|^$1=.*|$1='$2'|" "$record" && sync
}

checkout_code() {  # runs/code-<commit>/: that commit, with the data folders linked
    local code=$1 commit=$2 link skip=()
    [ -e "$code/.ready" ] && return 0
    [ -e "$code" ] && die "$code is incomplete; remove it with: git worktree remove --force $code"
    for link in "${LINKS[@]}"; do skip+=(":!$link"); done
    git worktree add --quiet --detach --no-checkout "$code" "$commit" || return 1
    git -C "$code" checkout --quiet "$commit" -- . "${skip[@]}" || return 1
    for link in "${LINKS[@]}"; do
        if [ -e "$REPO/$link" ]; then ln -s "$REPO/$link" "$code/$link" || return 1; fi
    done
    touch "$code/.ready"
}

open_window() {
    # Without make's own variables: the tmux server would pass them on to every later window.
    env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL -u PYTHONPATH \
        tmux new-session -d -s "$1" -c "$REPO" "bash runs/autoresume.sh loop '$1'; exec bash"
}

install_boot_line() {
    local line current
    line="@reboot sleep 30; cd '$REPO' && bash runs/autoresume.sh boot >> logs/autoresume.log 2>&1"
    current=$(crontab -l 2>/dev/null)
    grep -qxF "$line" <<< "$current" && return 0
    printf '%s\n' ${current:+"$current"} "$line" | crontab - || return 1
    echo "Added to your crontab: $line"
}

start() {
    local run=$1 other stage dirty commit code
    for stage in $THEN; do
        case $stage in
            ckpt | bench | report | score-ckpt) ;;
            *) die "THEN= takes ckpt, bench, report and score-ckpt, not '$stage'" ;;
        esac
    done
    running "$run" && die "tmux session $run already exists: tmux attach -t $run"
    for other in "$RUNS"/*.run; do
        [ -e "$other" ] || continue
        other=$(basename "$other" .run)
        [ "$other" = "$run" ] || die "$other is registered on this GPU; 'make stop' it first"
    done
    pgrep -u "$(id -u)" -f 'src/pipeline/train.py' > /dev/null &&
        die "a training is already running on this machine (nvidia-smi, tmux ls)"
    dirty=$(git status --porcelain -- src scripts configs Makefile pyproject.toml ':(glob)params-*.yaml')
    [ -z "$dirty" ] || die "uncommitted code; commit it first, so the run can be reproduced:
$dirty"
    mkdir -p "$RUNS" "logs/$run"
    install -m 755 scripts/autoresume.sh "$RUNS/autoresume.sh" || die "cannot write to $RUNS"
    commit=$(git rev-parse HEAD)
    code=$RUNS/code-${commit:0:12}
    checkout_code "$code" "$commit" || die "could not check out the code in $code"
    if [ -d "$REPO/../SLSB-benchmark" ]; then  # ckpt and bench look for it next to the code
        ln -sfn "$REPO/../SLSB-benchmark" "$RUNS/SLSB-benchmark" || die "cannot write to $RUNS"
    fi
    install_boot_line || die "could not add the @reboot line to your crontab"
    printf '%s=%q\n' MODEL "$MODEL" VARIANT "$VARIANT" TAG "$TAG" \
        ALLOW_EXISTING_NAME "${ALLOW_EXISTING_NAME:-}" CODE "$code" \
        THEN "$THEN" TRAINED "" > "$RUNS/$run.run"
    sync  # a power cut in the next minute must not lose the registration
    open_window "$run" || die "could not open the tmux session"
    echo "Started $run. Watch: tmux attach -t $run (leave with Ctrl-b d). Stop: make stop"
}

wait_until_ready() {  # after a boot the GPU driver and the network can take a while
    local i
    for i in $(seq 40); do
        .venv/bin/python -c 'import torch; torch.zeros(1).cuda()' 2>/dev/null && break
        [ "$i" = 1 ] && say "Waiting for the GPU"
        sleep 15
    done
    # Training works without DagsHub, but would then stay offline until the next restart.
    for i in $(seq "$NETWORK_WAIT_MINUTES"); do
        curl -s -o /dev/null --max-time 10 https://dagshub.com && return
        [ "$i" = 1 ] && say "Waiting up to $NETWORK_WAIT_MINUTES min for the network (DagsHub)"
        sleep 60
    done
}

loop() {
    local run=$1 record=$RUNS/$1.run failures=0 before after status stage
    local MODEL VARIANT TAG ALLOW_EXISTING_NAME CODE THEN='' TRAINED=''
    local metrics=reports/$1/pretrain_metrics.json
    log() { say "$*" | tee -a "logs/$run/autoresume.log"; }
    trap 'rm -f "$record"; log "Stopped by Ctrl-C; it will not restart by itself"; exit 130' INT
    source "$record" || return 1
    [ -n "$ALLOW_EXISTING_NAME" ] && export ALLOW_EXISTING_NAME
    source .venv/bin/activate
    while [ -e "$record" ]; do
        wait_until_ready
        before=$(newest_checkpoint "$run")
        if [ -z "$TRAINED" ]; then
            stage=train
            log "Training $run from ${before:+checkpoint }${before:-the start}"
        else
            stage=${THEN%% *}
            log "Running make $stage"
        fi
        make -C "$CODE" "$stage" MODEL="$MODEL" VARIANT="$VARIANT" TAG="$TAG"
        status=$?
        if [ $status -eq 0 ]; then
            failures=0
            if [ "$stage" = train ]; then
                log "Training ended: $(tr -d '\n' < "$metrics" 2>/dev/null)"
                TRAINED=yes
                if [ -n "$THEN" ] && ! grep -q '"completed": true' "$metrics" 2>/dev/null; then
                    log "Training did not reach its last update, so not running: $THEN"
                    THEN=
                fi
            else
                log "make $stage finished"
                THEN=$(echo "$THEN" | cut -s -d ' ' -f 2-)
                [ -n "$THEN" ] || log "Everything finished"
            fi
            if [ -n "$THEN" ]; then  # a reboot goes on from here
                set_record THEN "$THEN"
                set_record TRAINED "$TRAINED"
                continue
            fi
            rm -f "$record"
            return 0
        fi
        [ -e "$record" ] || return 0  # make stop
        after=$(newest_checkpoint "$run")
        if [ "$after" != "$before" ]; then failures=1; else failures=$((failures + 1)); fi
        log "make $stage failed (exit $status) at ${after:+checkpoint }${after:-no checkpoint}; failure $failures of $MAX_FAILURES"
        if [ $failures -ge $MAX_FAILURES ]; then
            log "Giving up until the next reboot, or 'make stop' and 'make start': see logs/$run/$stage.log"
            return 1
        fi
        sleep $((RETRY_SECONDS * failures))
    done
}

boot() {
    local record run
    for record in "$RUNS"/*.run; do
        [ -e "$record" ] || continue
        run=$(basename "$record" .run)
        running "$run" && continue
        say "Reopening $run after a boot"
        open_window "$run"
    done
}

stop() {
    local record run found=
    for record in "$RUNS"/*.run; do
        [ -e "$record" ] || continue
        found=1
        run=$(basename "$record" .run)
        rm -f "$record"
        running "$run" && tmux kill-session -t "=$run"
        echo "Stopped $run (newest checkpoint: $(newest_checkpoint "$run"))." \
            "The same 'make start' continues it."
    done
    [ -n "$found" ] || die "no run is registered; close its tmux session yourself (tmux ls)"
}

status() {
    local record run found=
    for record in "$RUNS"/*.run; do
        [ -e "$record" ] || continue
        found=1
        run=$(basename "$record" .run)
        echo "$run: $(running "$run" && echo "tmux session open" || echo "NOT running")," \
            "newest checkpoint $(newest_checkpoint "$run")"
        tail -n 5 "logs/$run/autoresume.log" 2>/dev/null | sed 's/^/  /'
    done
    [ -n "$found" ] || echo "No run is registered to restart by itself."
    crontab -l 2>/dev/null | grep -qF "cd '$REPO' && bash runs/autoresume.sh boot" ||
        echo "The @reboot line is not in your crontab yet; 'make start' adds it."
}

case "${1:-}" in
    start | loop) [ -n "${2:-}" ] || die "usage: $0 $1 <run>"; "$1" "$2" ;;
    boot | stop | status) "$1" ;;
    *) die "usage: make start | stop | status" ;;
esac
