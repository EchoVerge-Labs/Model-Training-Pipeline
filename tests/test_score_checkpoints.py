"""score_checkpoints: the speaker dev scores of every milestone, apart from the selection."""

import csv
import sys

import pytest
import yaml

from pipeline.common.schema import Params, load_raw_params
from pipeline.common.tracking import claim_run_folder
from pipeline.eval import score_checkpoints

RUN = "wavlm-large-copt-si-ta-200h-v2"
STEPS = (4500, 9000, 13500)


class Scorer:
    """A finished run whose slsb evaluations are replaced by `values(step, task)`."""

    def __init__(self, tmp_path, monkeypatch):
        raw = load_raw_params("params-wavlm.yaml")
        raw["pretrain"]["output_dir"] = str(tmp_path / "model")
        raw["checkpoint_selection"]["proxy_seed"] = "0,1,2"
        self.cfg = tmp_path / "params-wavlm.yaml"
        self.cfg.write_text(yaml.safe_dump(raw))
        claim_run_folder(Params.from_yaml(str(self.cfg)))
        for step in STEPS:
            ckpt = tmp_path / "model" / f"checkpoint-{step}"
            ckpt.mkdir(parents=True)
            (ckpt / "config.json").write_text("{}")
            (ckpt / "model.safetensors").write_bytes(b"")
        self.reports = tmp_path / "reports" / RUN
        self.reports.mkdir(parents=True)
        self.finished(True)
        self.evals, self.logged = [], []
        self.values = lambda step, task: [0.8, 0.9, 0.7]
        self.monkeypatch = monkeypatch
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(score_checkpoints, "find_slsb", lambda version: ["slsb"])
        monkeypatch.setattr(score_checkpoints, "slsb_version", lambda slsb: "0.5.3")
        monkeypatch.setattr(score_checkpoints, "dev_scores", self._dev_scores)
        monkeypatch.setattr(score_checkpoints, "reopen_training_run", lambda *a: self)

    def finished(self, completed):
        done = str(completed).lower()
        (self.reports / "pretrain_metrics.json").write_text(f'{{"completed": {done}}}')

    def _dev_scores(self, ckpt, task, seeds, data_dir, slsb):
        step = int(ckpt.name.split("-")[1])
        self.evals.append((step, task))
        return list(enumerate(self.values(step, task)))

    # the MLflow logger's side
    status, run_id = "FINISHED", "id"

    def log_metrics(self, metrics, step):
        self.logged += [(step, name, value) for name, value in metrics.items()]

    def log_artifact(self, path, name):
        self.logged.append(name)

    def end(self, status):
        self.logged.append(status)

    def run(self, *args):
        self.evals.clear()
        self.logged.clear()
        self.monkeypatch.setattr(sys, "argv", ["x", "--config", str(self.cfg), *args])
        return score_checkpoints.main()

    @property
    def rows(self):
        with open(self.reports / "checkpoint_scores.csv", newline="") as f:
            return {(int(r["update"]), r["task"]): r for r in csv.DictReader(f)}


@pytest.fixture
def scorer(tmp_path, monkeypatch):
    return Scorer(tmp_path, monkeypatch)


def test_every_milestone_is_scored_and_the_selection_is_left_alone(scorer):
    assert scorer.run() == 0
    assert set(scorer.rows) == {(step, task) for step in STEPS for task in ("sid", "asv")}
    row = scorer.rows[4500, "sid"]
    assert (row["score"], float(row["mean"]), float(row["sd"])) == ("dev_accuracy", 0.8, 0.1)
    assert row["per_seed"].split() == ["0.800000", "0.900000", "0.700000"]
    assert (4500, "checkpoint_scores/sid_dev_accuracy", 0.8) in scorer.logged
    assert (13500, "checkpoint_scores/asv_dev_eer", 0.8) in scorer.logged
    assert scorer.logged[-2:] == ["checkpoint_scores.csv", "FINISHED"]
    assert not (scorer.reports / "checkpoint_selection.json").exists()
    assert not (scorer.cfg.parent / "model" / "selected").exists()


def test_a_failure_keeps_the_other_scores_and_the_next_run_fills_the_gap(scorer):
    # checkpoint-9000's verification loses a seed: not a 3-seed score, so not kept
    scorer.values = lambda step, task: [0.1, 0.2] if (step, task) == (9000, "asv") else [0.5] * 3
    assert scorer.run() == 1
    assert (9000, "asv") not in scorer.rows and len(scorer.rows) == 5
    assert scorer.logged == []  # an unfinished curve is not logged
    scorer.values = lambda step, task: [0.5] * 3
    assert scorer.run() == 0
    assert scorer.evals == [(9000, "asv")]
    assert len([entry for entry in scorer.logged if isinstance(entry, tuple)]) == 6


def test_scores_of_other_seeds_and_force_are_scored_again(scorer):
    scorer.run("--no-log")
    assert scorer.logged == []
    path = scorer.reports / "checkpoint_scores.csv"
    path.write_text(path.read_text().replace('"0,1,2"', "0", 1))  # an older one-seed score
    scorer.run()
    assert len(scorer.evals) == 1
    scorer.run("--tasks=sid", "--force")
    assert scorer.evals == [(step, "sid") for step in STEPS]
    assert len(scorer.rows) == 6  # verification scores are kept


def test_an_unfinished_run_or_an_unusable_task_is_refused(scorer):
    with pytest.raises(SystemExit, match="tasks with a dev score"):
        scorer.run("--tasks=er")
    scorer.finished(False)
    with pytest.raises(SystemExit, match="incomplete"):
        scorer.run()
    assert scorer.evals == []


def test_a_seeds_score_is_its_mean_over_languages():
    scores = [(0, 0.1), (1, 0.2), (0, 0.3), (1, 0.4)]
    assert score_checkpoints.seed_means(scores) == pytest.approx([0.2, 0.3])
    assert score_checkpoints.seed_means(scores[:3]) == []  # seed 1 lacks a language
