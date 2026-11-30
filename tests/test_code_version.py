"""What code a run trained with: the full commit, and whether the code differs from it."""

import subprocess

import pytest

from pipeline.common.provenance import code_diff, code_version, require_committed_code


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", "init", "-q"], check=True)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "train.py").write_text("lr = 1\n")
    subprocess.run(["git", "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "init"], check=True)
    return tmp_path


def test_a_clean_tree_records_the_full_commit(repo):
    version = code_version()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert version == {"commit": head, "dirty": False, "changed": []}
    assert len(version["commit"]) == 40


def test_changed_and_new_code_make_the_tree_dirty_but_notes_do_not(repo):
    (repo / "research_notes").mkdir()
    (repo / "research_notes" / "idea.md").write_text("notes\n")
    assert code_version()["dirty"] is False

    (repo / "src" / "train.py").write_text("lr = 2\n")
    (repo / "src" / "new.py").write_text("x = 1\n")
    version = code_version()
    assert version["dirty"] is True
    assert sorted(version["changed"]) == ["src/new.py", "src/train.py"]
    diff = code_diff()
    assert "+lr = 2" in diff and "=== untracked file: src/new.py ===" in diff


def test_training_refuses_uncommitted_code_unless_allowed(repo, monkeypatch):
    monkeypatch.delenv("ALLOW_DIRTY")
    require_committed_code()  # clean: fine
    (repo / "src" / "train.py").write_text("lr = 2\n")
    with pytest.raises(SystemExit, match="uncommitted code"):
        require_committed_code()
    monkeypatch.setenv("ALLOW_DIRTY", "1")
    assert require_committed_code()["dirty"] is True


def test_outside_a_git_checkout_the_version_is_unknown(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert code_version() == {"commit": "unknown", "dirty": None, "changed": []}
