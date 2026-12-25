"""Score EVERY milestone checkpoint of a finished run on the speaker tasks (`make score-ckpt`).

Optional, and separate from the selection: `make ckpt` probes the speaker tasks only for
checkpoints that are level on ASR, so it does not show how speaker information changes over
training. This does. It reads the milestones in models/<run>/ and never touches selected/ or
checkpoint_selection.json.

Scores are dev scores, from the same probes, seeds and data as `make ckpt`. They go to
reports/<run>/checkpoint_scores.csv, one row per checkpoint and task, written as soon as it is
scored: a run that was interrupted, or had a failure, is completed by the same command. They are
also added to the run on DagsHub as checkpoint_scores/<task>_<score>, a curve over updates.
"""

import argparse
import csv
import os
import statistics
from pathlib import Path

from pipeline.common.checkpoints import checkpoint_step
from pipeline.common.schema import Params, add_run_args, load_params, variants_arg
from pipeline.common.tracking import claim_run_folder, reopen_training_run
from pipeline.eval.benchmark import require_complete_pretraining
from pipeline.eval.select_checkpoint import (
    DEV_SCORE,
    dev_scores,
    find_milestone_checkpoints,
    find_slsb,
    require_loadable_adapters,
)
from pipeline.eval.slsb import slsb_version

DEFAULT_TASKS = "sid,asv"
SCORES_FILE = "checkpoint_scores.csv"
COLUMNS = ["update", "task", "score", "mean", "sd", "per_seed", "seeds", "slsb_version"]


def parse_tasks(text: str) -> list[str]:
    tasks = list(dict.fromkeys(t.strip() for t in text.split(",") if t.strip()))
    unknown = [t for t in tasks if t not in DEV_SCORE]
    if unknown or not tasks:
        raise SystemExit(f"ERROR: TASKS={text!r}: use tasks with a dev score, {sorted(DEV_SCORE)}")
    return tasks


def seed_means(scores: list[tuple[int | None, float]]) -> list[float]:
    """One value per seed: its mean over the task's languages. Empty if a seed lacks a language."""
    by_seed: dict = {}
    for seed, value in scores:
        by_seed.setdefault(seed, []).append(value)
    if len({len(values) for values in by_seed.values()}) > 1:
        return []
    return [statistics.fmean(by_seed[seed]) for seed in sorted(by_seed, key=str)]


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["task"], int(r["update"]))))
    os.replace(tmp, path)


def log_scores(params: Params, config_path: str, rows: list[dict], path: Path) -> None:
    logger = reopen_training_run(params, config_path)
    if logger is None:
        return
    for row in rows:
        name = f"checkpoint_scores/{row['task']}_{row['score']}"
        logger.log_metrics({name: float(row["mean"])}, step=int(row["update"]))
    logger.log_artifact(str(path), SCORES_FILE)
    logger.end(logger.status)
    print(f"Logged the scores to MLflow run {logger.run_id}")


def main() -> int:
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    parser.add_argument("--tasks", default=DEFAULT_TASKS, help="comma-separated (sid,asv)")
    parser.add_argument("--force", action="store_true", help="score again what is already scored")
    parser.add_argument("--no-log", action="store_true", help="do not add the scores to DagsHub")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="score this run even if its pre-training did not finish",
    )
    args = parser.parse_args()

    tasks = parse_tasks(args.tasks)
    raw, params = load_params(args.config, variants_arg(args.variant), args.tag)
    print(f"Run: {params.run}")
    claim_run_folder(params, write=False)  # the folder must be this config's run
    require_complete_pretraining(params, args.allow_incomplete)
    sel_cfg = raw.get("checkpoint_selection", {})
    seeds = str(sel_cfg.get("proxy_seed", 0))

    checkpoints = find_milestone_checkpoints(
        params.pretrain.output_dir, params.pretrain.milestone_checkpoints
    )
    if not checkpoints:
        raise SystemExit(f"ERROR: no milestone checkpoints in {params.pretrain.output_dir}")
    slsb = find_slsb(str(raw.get("benchmark", {}).get("slsb_version")))
    if params.pretrain.pecopt.is_parameter_efficient:
        require_loadable_adapters(checkpoints, slsb)
    version = slsb_version(slsb)

    path = params.reports_dir / SCORES_FILE
    rows = {(int(r["update"]), r["task"]): r for r in read_rows(path)}
    print(f"Scoring {len(checkpoints)} checkpoints on {', '.join(tasks)}, seeds {seeds}")
    new, failed = [], []
    for ckpt in checkpoints:
        for task in tasks:
            key = (checkpoint_step(ckpt), task)
            old = rows.get(key)
            # only a score from the same probes counts as done
            if old and not args.force and (old["seeds"], old["slsb_version"]) == (seeds, version):
                print(f"  {ckpt.name}: {task} already scored ({old['mean']})")
                continue
            values = seed_means(dev_scores(ckpt, task, seeds, sel_cfg.get("proxy_data_dir"), slsb))
            if len(values) != len(seeds.split(",")):  # none, or a seed is missing
                failed.append(f"{ckpt.name}/{task}")
                continue
            rows[key] = {
                "update": key[0],
                "task": task,
                "score": DEV_SCORE[task][0],
                "mean": f"{statistics.fmean(values):.6f}",
                "sd": f"{statistics.stdev(values):.6f}" if len(values) > 1 else "",
                "per_seed": " ".join(f"{v:.6f}" for v in values),
                "seeds": seeds,
                "slsb_version": version,
            }
            new.append(key)
            write_rows(path, list(rows.values()))
            print(f"  {ckpt.name}: {DEV_SCORE[task][0]} = {rows[key]['mean']}")

    if failed:
        print(
            f"ERROR: no complete score for {', '.join(failed)}. The others are in {path}; fix the "
            "slsb errors above and run the same command again."
        )
        return 1
    print(f"Scores: {path}")
    if not args.no_log:
        done = [rows[checkpoint_step(c), t] for c in checkpoints for t in tasks]
        log_scores(params, args.config, done, path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
