"""scripts/autoresume.sh: a registered run comes back after a power cut. Runs the real script
in a throwaway repository, with a stand-in for `make train`, a private tmux server and a fake
crontab, so it never touches the machine's own."""

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "autoresume.sh"
RUN = "wavlm-test-v2"
pytestmark = pytest.mark.skipif(shutil.which("tmux") is None, reason="needs tmux")

# Each attempt logs the code it ran with and adds a checkpoint; files in logs/ make it
# fail at once (broken), run on (hang) or crash one time after its checkpoint (crash).
MAKEFILE = """
CODE := first
train:
	@echo "$(MODEL) $(VARIANT) $(TAG) $(CODE)" >> logs/attempts
	@if [ -e logs/broken ]; then exit 1; fi
	@n=$$(ls models/wavlm-test-v2 2>/dev/null | wc -l); \\
	  mkdir -p models/wavlm-test-v2/checkpoint-$$(( (n + 1) * 500 ))
	@if [ -e logs/hang ]; then sleep 60; fi
	@if [ -e logs/crash ] && [ $$(wc -l < logs/attempts) = 1 ]; then exit 1; fi
	@mkdir -p reports/wavlm-test-v2
	@if [ -e logs/unfinished ]; then done=false; else done=true; fi; \\
	  echo "{\\"completed\\": $$done}" > reports/wavlm-test-v2/pretrain_metrics.json
ckpt bench report score-ckpt:
	@echo "$@ $(MODEL) $(VARIANT) $(CODE) $$(cat ../SLSB-benchmark/name)" >> logs/stages
	@if [ -e logs/hang-$@ ]; then sleep 60; fi
	@if [ -e logs/broken-$@ ]; then exit 1; fi
.PHONY: ckpt bench report score-ckpt
"""


class Repo:
    def __init__(self, root: Path, env: dict, crontab: Path):
        self.root, self.env, self.crontab = root, env, crontab
        self.logs = root / "logs"

    def sh(self, *args, check=True):
        return subprocess.run(
            args, cwd=self.root, env=self.env, check=check, capture_output=True, text=True
        )

    def auto(self, *args, check=True):
        return self.sh("bash", "scripts/autoresume.sh", *args, check=check)

    def boot(self) -> str:
        """What the crontab line runs."""
        return self.sh("bash", "runs/autoresume.sh", "boot").stdout

    def power_cut(self):
        self.sh("tmux", "kill-server")

    @property
    def registered(self) -> bool:
        return (self.root / "runs" / f"{RUN}.run").exists()

    @property
    def attempts(self) -> list[str]:
        path = self.logs / "attempts"
        return path.read_text().splitlines() if path.exists() else []

    @property
    def stages(self) -> list[str]:
        """The stages run after training: each with its arguments, code and the slsb it finds."""
        path = self.logs / "stages"
        return path.read_text().splitlines() if path.exists() else []

    @property
    def log(self) -> str:
        path = self.logs / RUN / "autoresume.log"
        return path.read_text() if path.exists() else ""


def wait_for(condition, seconds=20):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.05)


@pytest.fixture
def repo(tmp_path):
    root, fake, crontab = tmp_path / "repo", tmp_path / "bin", tmp_path / "crontab.txt"
    for folder in ("scripts", ".venv/bin", "data", "models", "logs", "reports"):
        (root / folder).mkdir(parents=True)
    fake.mkdir()
    (tmp_path / "SLSB-benchmark").mkdir()
    (tmp_path / "SLSB-benchmark" / "name").write_text("slsb\n")
    shutil.copy(SCRIPT, root / "scripts")
    (root / "Makefile").write_text(MAKEFILE)
    (root / "reports" / "tracked.md").write_text("x\n")
    (root / ".gitignore").write_text("/runs/\n/logs/*\n/models/*\n.venv\n")
    (root / ".venv/bin/activate").write_text("")
    crontab.write_text("@reboot existing-job\n")
    new = tmp_path / "crontab.new"
    stubs = {
        root / ".venv/bin/python": "exit 0",
        fake / "curl": "exit 0",
        fake / "pgrep": "exit 1",
        fake / "crontab": (
            f'if [ "$1" = -l ]; then cat {crontab}; else cat > {new}; cp {new} {crontab}; fi'
        ),
    }
    for path, body in stubs.items():
        path.write_text(f"#!/bin/bash\n{body}\n")
        path.chmod(0o755)
    # a private tmux server; its socket path must be short, which pytest's tmp_path is not
    with tempfile.TemporaryDirectory() as sockets:
        env = {k: v for k, v in os.environ.items() if k not in ("TMUX", "MAKEFLAGS", "PYTHONPATH")}
        env |= {
            "PATH": f"{fake}:{env['PATH']}",
            "TMUX_TMPDIR": sockets,
            "RETRY_SECONDS": "0",
            "MODEL": "wavlm",
            "VARIANT": "a.yaml,b.yaml",
            "TAG": "",
        }
        r = Repo(root, env, crontab)
        r.sh("git", "init", "-q")
        r.sh("git", "config", "user.name", "t")
        r.sh("git", "config", "user.email", "t@example.com")
        r.sh("git", "add", "-A")
        r.sh("git", "commit", "-qm", "first")
        yield r
        r.sh("tmux", "kill-server", check=False)


def test_a_finished_run_is_not_restarted(repo):
    repo.auto("start", RUN)
    wait_for(lambda: "Training ended" in repo.log)
    assert repo.attempts == ["wavlm a.yaml,b.yaml  first"]
    assert not repo.registered
    repo.power_cut()
    assert repo.boot() == ""


def test_a_power_cut_resumes_the_run_with_the_code_it_started_with(repo):
    hang, models = repo.logs / "hang", repo.root / "models" / RUN
    hang.touch()
    repo.auto("start", RUN)
    wait_for((models / "checkpoint-500").exists)
    repo.power_cut()
    assert repo.registered

    # meanwhile the repository moved on: a new commit, and an edit in progress
    (repo.root / "Makefile").write_text(MAKEFILE.replace("first", "second"))
    repo.sh("git", "commit", "-qam", "second")
    (repo.root / "Makefile").write_text("half-finished edit")
    (repo.root / "scripts" / "autoresume.sh").write_text("half-finished edit")

    hang.unlink()
    assert "Reopening" in repo.boot()
    wait_for(lambda: "Training ended" in repo.log)
    assert repo.attempts == ["wavlm a.yaml,b.yaml  first"] * 2
    assert "from checkpoint 500" in repo.log
    assert (models / "checkpoint-1000").exists()


def test_boot_leaves_a_running_session_alone(repo):
    (repo.logs / "hang").touch()
    repo.auto("start", RUN)
    wait_for(lambda: repo.attempts)
    assert repo.boot() == ""


def test_a_crash_is_retried(repo):
    (repo.logs / "crash").touch()
    repo.auto("start", RUN)
    wait_for(lambda: "Training ended" in repo.log)
    assert len(repo.attempts) == 2


def test_a_run_that_keeps_failing_is_given_up_until_the_next_boot(repo):
    broken = repo.logs / "broken"
    broken.touch()
    repo.auto("start", RUN)
    wait_for(lambda: "Giving up" in repo.log)
    assert len(repo.attempts) == 3 and repo.registered
    repo.power_cut()
    broken.unlink()
    repo.boot()
    wait_for(lambda: "Training ended" in repo.log)


def test_stop_and_ctrl_c_are_final(repo):
    (repo.logs / "hang").touch()
    repo.auto("start", RUN)
    wait_for(lambda: repo.attempts)
    assert "Stopped" in repo.auto("stop").stdout
    assert not repo.registered and repo.boot() == ""

    repo.auto("start", RUN)
    wait_for(lambda: len(repo.attempts) == 2)
    repo.sh("tmux", "send-keys", "-t", RUN, "C-c")
    wait_for(lambda: "Stopped by Ctrl-C" in repo.log)
    assert not repo.registered and len(repo.attempts) == 2


def test_the_crontab_line_is_added_once_and_the_rest_is_kept(repo):
    for _ in range(2):
        repo.auto("start", RUN)
        wait_for(lambda: not repo.registered)
        repo.power_cut()
    lines = repo.crontab.read_text().splitlines()
    assert lines[0] == "@reboot existing-job" and len(lines) == 2
    assert lines[1].startswith("@reboot ") and "runs/autoresume.sh boot" in lines[1]


def test_start_refuses_uncommitted_code_and_a_second_run(repo):
    script = repo.root / "scripts" / "autoresume.sh"
    committed = script.read_text()
    script.write_text(committed + "# edit\n")
    assert "uncommitted code" in repo.auto("start", RUN, check=False).stderr
    script.write_text(committed)
    (repo.logs / "hang").touch()
    repo.auto("start", RUN)
    assert "is registered on this GPU" in repo.auto("start", "other-v2", check=False).stderr
    assert "already exists" in repo.auto("start", RUN, check=False).stderr


def stages(*names):
    return [f"{name} wavlm a.yaml,b.yaml first slsb" for name in names]


def test_then_runs_the_later_stages_in_order(repo):
    repo.env["THEN"] = " ckpt  bench report score-ckpt"
    repo.auto("start", RUN)
    wait_for(lambda: "Everything finished" in repo.log)
    wait_for(lambda: not repo.registered)
    assert repo.stages == stages("ckpt", "bench", "report", "score-ckpt")
    assert len(repo.attempts) == 1


def test_a_power_cut_during_the_benchmark_repeats_only_the_benchmark(repo):
    repo.env["THEN"] = "ckpt bench report"
    hang = repo.logs / "hang-bench"
    hang.touch()
    repo.auto("start", RUN)
    wait_for(lambda: len(repo.stages) == 2)
    repo.power_cut()
    hang.unlink()
    del repo.env["THEN"]  # a boot knows it from the registration only
    repo.boot()
    wait_for(lambda: "Everything finished" in repo.log)
    assert repo.stages == stages("ckpt", "bench", "bench", "report")
    assert len(repo.attempts) == 1


def test_a_failing_later_stage_is_retried_then_given_up(repo):
    repo.env["THEN"] = "ckpt bench"
    (repo.logs / "broken-ckpt").touch()
    repo.auto("start", RUN)
    wait_for(lambda: "Giving up" in repo.log)
    assert repo.stages == stages("ckpt") * 3 and repo.registered
    assert len(repo.attempts) == 1


def test_unfinished_training_is_not_benchmarked(repo):
    repo.env["THEN"] = "ckpt bench"
    (repo.logs / "unfinished").touch()
    repo.auto("start", RUN)
    wait_for(lambda: "not running: ckpt bench" in repo.log)
    wait_for(lambda: not repo.registered)
    assert repo.stages == []


def test_then_takes_only_the_later_stages(repo):
    repo.env["THEN"] = "ckpt clean"
    assert "not 'clean'" in repo.auto("start", RUN, check=False).stderr
    assert not repo.registered
