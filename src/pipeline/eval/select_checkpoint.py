"""Select the best pre-training checkpoint using a fast proxy evaluation.

Serves all five models: the params file (--config, plus --variant / --tag) names the run, and
the run's name says where everything is: it evaluates the milestones in models/<run>/, copies
the best to models/<run>/selected/ and writes reports/<run>/checkpoint_selection.json.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from pipeline.common.checkpoints import PECOPT_FILE, has_backbone
from pipeline.common.schema import Params, add_run_args, load_params, variants_arg
from pipeline.common.tracking import RUN_FILE, RUN_ID_FILE, claim_run_folder, reopen_training_run
from pipeline.eval.benchmark import require_complete_pretraining
from pipeline.eval.slsb import (
    SlsbNotFound,
    loader_warnings,
    require_adapters_loaded,
    require_pe_capable,
    require_version,
    slsb_command,
    slsb_version,
)

# Checkpoints are ranked on the DEV score slsb records in each result entry's `details` (the
# score its probe head was selected on), never on the test metric: choosing a checkpoint by
# test score would make the test numbers reported for it optimistic. Maps proxy task ->
# (details key, higher is better). Emotion recognition is absent on purpose: its 5-fold runs
# record no dev score, so it cannot be a proxy task.
DEV_SCORE = {
    "asr": ("dev_cer", False),
    "sid": ("dev_accuracy", True),
    "asv": ("dev_eer", False),
    "sd": ("dev_der", False),
}


def find_milestone_checkpoints(model_dir: str, milestones: list[int]) -> list[Path]:
    """Milestone checkpoint directories with a loadable backbone, oldest first.

    Only milestones are proxy-evaluated: each eval is a full downstream
    fine-tune, so scoring every rolling checkpoint is too expensive. Checkpoints
    are written atomically (see training/masked_prediction.py), so a checkpoint-<step> directory
    that has a backbone is a finished one, for the contrastive models too, whose
    checkpoints have no masked-prediction head.
    """
    wanted = sorted(milestones)
    found = {step: Path(model_dir) / f"checkpoint-{step}" for step in wanted}
    missing = [f"checkpoint-{step}" for step, path in found.items() if not has_backbone(path)]
    if missing:
        print(f"WARNING: milestone checkpoints missing or incomplete, skipping: {missing}")
    return [path for path in found.values() if has_backbone(path)]


def find_slsb(expected_version: str) -> list[str]:
    """The slsb command, found the way `make bench` finds it (pipeline.eval.slsb: $SLSB_BIN,
    ../SLSB-benchmark/.venv, then PATH), after checking it is the protocol version
    benchmark.slsb_version names: checkpoints scored on another version's probes are not
    ranked on the protocol their benchmark uses."""
    try:
        slsb = slsb_command()
        print(f"slsb {require_version(expected_version, slsb)} (= benchmark.slsb_version)")
    except SlsbNotFound as e:
        raise SystemExit(f"ERROR: {e}") from e
    return slsb


def require_loadable_adapters(checkpoints: list[Path], slsb: list[str]) -> None:
    """Stop unless every PE-CoPT checkpoint has its adapters and this slsb can load them."""
    version = slsb_version(slsb)
    try:
        for ckpt in checkpoints:
            if not (ckpt / PECOPT_FILE).is_file():
                raise SlsbNotFound(f"{ckpt} is a PE-CoPT run's checkpoint without {PECOPT_FILE}")
            require_pe_capable(ckpt, version)
    except SlsbNotFound as e:
        raise SystemExit(f"ERROR: {e}") from e


def evaluate_checkpoint(
    ckpt_path: Path,
    task: str,
    seed: int,
    data_dir: str | None = None,
    slsb: list[str] | None = None,
) -> float:
    """Run a fast proxy evaluation using slsb (`slsb`: its command, default slsb_command()).

    slsb writes its results to <out>/results_<upstream-with-/-as-__>.json, a
    list of per-(task,language,seed) result entries -- not a flat
    {task: score} dict. See pipeline.eval.benchmark for the same convention
    used by the dvc.yaml `benchmark` stage.
    """
    by_seed = dev_scores(ckpt_path, task, seed, data_dir, slsb)
    if not by_seed:
        return float("inf")
    mean_value = sum(value for _, value in by_seed) / len(by_seed)
    # lower is better throughout: a higher-is-better score (accuracy) is negated
    return -mean_value if DEV_SCORE[task][1] else mean_value


def dev_scores(
    ckpt_path: Path,
    task: str,
    seed: int | str,
    data_dir: str | None = None,
    slsb: list[str] | None = None,
) -> list[tuple[int | None, float]]:
    """Every (seed, dev score) of one slsb evaluation, one per language and seed, as slsb
    records them (accuracy not negated); empty if the evaluation failed."""
    # slsb's output is only needed to read the score: a private directory per call (so
    # concurrent selections never collide) that is removed afterwards.
    with tempfile.TemporaryDirectory(prefix=f"ckpt_eval_{ckpt_path.name}_") as tmp:
        return _evaluate(ckpt_path, task, seed, data_dir, Path(tmp), slsb or slsb_command())


def _evaluate(
    ckpt_path: Path,
    task: str,
    seed: int | str,
    data_dir: str | None,
    out_dir: Path,
    slsb: list[str],
) -> list[tuple[int | None, float]]:
    upstream = str(ckpt_path)
    cmd = [
        *slsb,
        "run",
        "--upstream",
        upstream,
        "--tasks",
        task,
        "--seeds",
        str(seed),
        "--out",
        str(out_dir),
    ]
    if data_dir:
        # slsb reads its probe hyperparams from ./params.yaml by default, which here
        # is the pipeline's params file -- use the one next to the benchmark data.
        slsb_params = Path(data_dir).parent / "params.yaml"
        cmd.extend(["--data-dir", data_dir, "--params", str(slsb_params)])

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in loader_warnings(result.stderr):  # shown even when the eval succeeds
        print(f"WARNING ({ckpt_path.name}, slsb): {line.strip()}")
    if result.returncode != 0:
        print(f"WARNING: Eval failed for {ckpt_path.name}:\n{result.stderr[-2000:]}")
        return []

    safe_upstream = upstream.replace("/", "__")
    results_path = out_dir / f"results_{safe_upstream}.json"
    if not results_path.exists():
        print(f"WARNING: expected results file not found: {results_path}")
        return []

    with open(results_path) as f:
        summary = json.load(f)
    try:  # a score of the base model must never rank a PE-CoPT checkpoint
        require_adapters_loaded(ckpt_path, summary)
    except SlsbNotFound as e:
        raise SystemExit(f"ERROR: {e}") from e

    ok_entries = [r for r in summary.get("results", []) if r.get("status") == "ok"]
    if not ok_entries:
        print(f"WARNING: no successful runs for {ckpt_path.name} (task={task})")
        return []

    if task not in DEV_SCORE:
        print(f"WARNING: no dev score known for proxy task '{task}'")
        return []
    key = DEV_SCORE[task][0]
    values = [(e.get("seed"), e["details"][key]) for e in ok_entries if key in e.get("details", {})]
    if not values:
        print(f"WARNING: no dev score ({key}) in the results for {ckpt_path.name} (task={task})")
    return values


def tie_break_config(sel_cfg: dict) -> tuple[float, list[str]] | None:
    """(margin, tasks) of checkpoint_selection.tie_break, or None when it is not set."""
    cfg = sel_cfg.get("tie_break")
    if not cfg:
        return None
    margin, tasks = float(cfg["margin"]), list(cfg["tasks"])
    unknown = [task for task in tasks if task not in DEV_SCORE]
    if margin < 0 or not tasks or unknown:
        raise SystemExit(
            f"ERROR: checkpoint_selection.tie_break needs a margin >= 0 and tasks from "
            f"{sorted(DEV_SCORE)}; got margin={margin}, tasks={tasks}"
        )
    return margin, tasks


def within(scores: dict[str, float], margin: float) -> list[str]:
    """The names whose score (lower is better) is at most `margin` above the lowest."""
    limit = min(scores.values()) + margin + 1e-9
    return [name for name, score in scores.items() if score <= limit]


def break_tie(tied: list[str], margin: float, tasks: list[str], evaluate) -> tuple[str, dict]:
    """Choose between checkpoints whose proxy scores differ by no more than probe noise.

    `evaluate(name, task)` is evaluate_checkpoint's score (lower is better, accuracy negated).
    The lowest mean dev error over `tasks` wins (speaker ID: 1 - accuracy; verification: EER);
    checkpoints within `margin` of it are still level, and the latest of them is kept.
    Returns the winner and every task's error, for the report.
    """
    errors = {}
    for name in tied:
        errors[name] = {}
        for task in tasks:
            score = evaluate(name, task)
            if score == float("inf"):
                raise SystemExit(
                    f"ERROR: the tie-break eval ({task}) failed for {name} -- not selecting a "
                    "checkpoint. Fix the slsb errors above, then re-run `make ckpt`."
                )
            errors[name][task] = 1 + score if DEV_SCORE[task][1] else score
        print(
            f"  {name}: " + ", ".join(f"{t} dev error = {e:.4f}" for t, e in errors[name].items())
        )
    means = {name: sum(e.values()) / len(e) for name, e in errors.items()}
    best = max(within(means, margin), key=lambda name: int(name.rsplit("-", 1)[1]))
    return best, errors


def main():
    parser = argparse.ArgumentParser()
    add_run_args(parser)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="select from this run even if its pre-training did not finish",
    )
    args = parser.parse_args()

    raw, params = load_params(args.config, variants_arg(args.variant), args.tag)
    cfg = params.pretrain
    print(f"Run: {params.run}")
    claim_run_folder(params, write=False)  # the folder must be this config's run
    # Don't pick a "best" checkpoint from a run that hasn't finished -- the later milestones
    # it would choose among may not exist yet.
    require_complete_pretraining(params, args.allow_incomplete)
    sel_cfg = raw.get("checkpoint_selection", {})

    proxy_task = sel_cfg.get("proxy_task", "asr")
    proxy_seed = sel_cfg.get("proxy_seed", 0)
    proxy_data = sel_cfg.get("proxy_data_dir")
    output_dir = params.selected_dir  # models/<run>/selected/

    if proxy_task not in DEV_SCORE:
        raise SystemExit(
            f"ERROR: checkpoint_selection.proxy_task={proxy_task!r} has no dev score to rank on; "
            f"use one of {sorted(DEV_SCORE)} (emotion recognition records no dev score)."
        )

    tie_break = tie_break_config(sel_cfg)

    checkpoints = find_milestone_checkpoints(cfg.output_dir, cfg.milestone_checkpoints)
    if not checkpoints:
        print("No checkpoints found — using the final model directory directly")
        output_dir.mkdir(parents=True, exist_ok=True)
        # Copy/symlink the main model dir
        for f in Path(cfg.output_dir).iterdir():
            if f.name.startswith("checkpoint-") or f.name in (
                output_dir.name,
                RUN_FILE,
                RUN_ID_FILE,
            ):
                continue
            dest = output_dir / f.name
            if not dest.exists():
                shutil.copy2(f, dest) if f.is_file() else shutil.copytree(f, dest)
        return

    slsb = find_slsb(str(raw.get("benchmark", {}).get("slsb_version")))
    if cfg.pecopt.is_parameter_efficient:
        require_loadable_adapters(checkpoints, slsb)
    print(f"Evaluating {len(checkpoints)} checkpoints on proxy task: {proxy_task}")
    results = {}
    for ckpt in checkpoints:
        score = evaluate_checkpoint(ckpt, proxy_task, proxy_seed, proxy_data, slsb)
        results[ckpt.name] = score
        print(f"  {ckpt.name}: {proxy_task} score = {score:.4f}")

    # A failed eval scores inf, so it would only rank last and the others would be compared
    # without it: never select unless every milestone was scored.
    failed = [name for name, score in results.items() if score == float("inf")]
    if failed:
        raise SystemExit(
            f"ERROR: the proxy eval failed for {', '.join(failed)} -- not selecting a checkpoint. "
            "Fix the slsb errors above (and checkpoint_selection.proxy_data_dir), then re-run "
            "`make ckpt`."
        )
    best_name = min(results, key=results.get)
    tie_report = None
    if tie_break:
        margin, tasks = tie_break
        tied = within(results, margin)
        tie_report = {"margin": margin, "tasks": tasks, "tied": tied}
        if len(tied) > 1:
            print(f"\n{len(tied)} checkpoints within {margin} of the best: comparing {tasks}")
            paths = {ckpt.name: ckpt for ckpt in checkpoints}
            best_name, tie_report["dev_errors"] = break_tie(
                tied,
                margin,
                tasks,
                lambda name, task: evaluate_checkpoint(
                    paths[name], task, proxy_seed, proxy_data, slsb
                ),
            )
    best_path = Path(cfg.output_dir) / best_name
    print(f"\nBest checkpoint: {best_name} (score: {results[best_name]:.4f})")

    # Copy to selected
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.copytree(best_path, output_dir)

    # Write selection report
    report = {
        "proxy_task": proxy_task,
        "proxy_seed": proxy_seed,
        "ranked_on": DEV_SCORE[proxy_task][0],  # a dev score, never the test metric
        "best_checkpoint": best_name,
        "best_score": results[best_name],
        "all_scores": results,
    }
    if tie_report:
        report["tie_break"] = tie_report
    report_path = params.reports_dir / "checkpoint_selection.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    log_selection(params, args.config, proxy_task, results, best_name, report_path)


def log_selection(
    params: Params,
    config_path: str,
    proxy_task: str,
    results: dict,
    best_name: str,
    report_path: Path,
) -> None:
    """Add the selection to the run's ssl-pretraining MLflow run: each milestone's dev score as
    checkpoint_selection/<checkpoint>, the winner as `selected_checkpoint`, and the report."""
    logger = reopen_training_run(params, config_path)
    if logger is None:
        return
    higher_is_better = DEV_SCORE[proxy_task][1]
    scores = {
        f"checkpoint_selection/{name}": -score if higher_is_better else score
        for name, score in results.items()
        if score != float("inf")
    }
    logger.log_metrics(scores, step=0)
    logger.log_params({"selected_checkpoint": best_name})
    logger.log_artifact(str(report_path), "checkpoint_selection.json")
    logger.end(logger.status)
    print(f"Logged the selection to MLflow run {logger.run_id}")


if __name__ == "__main__":
    main()
