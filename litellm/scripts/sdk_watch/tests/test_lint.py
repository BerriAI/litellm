from pathlib import Path

import pytest
from conftest import git
from sdk_watch.lint import Command, lint_failures


def status_of_the_linted_tree(tree: Path, venv: Path, changed: tuple[str, ...]) -> tuple[Command, ...]:
    return ((tree, ("sh", "-c", f"echo changed {' '.join(changed)}; git status --porcelain; exit 1")),)


def linted_lines(repo: Path) -> set[str]:
    (failure,) = lint_failures(repo, None, status_of_the_linted_tree)
    return set(failure.output.splitlines()[1:])


def test_lint_checks_the_change_against_its_base_commit_in_a_checkout_of_its_own(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (repo / "litellm" / "shout.py").write_text("def shout(text):\n    return text.upper()\n")
    (repo / "litellm" / "whisper.py").write_text("def whisper(text):\n    return text.lower()\n")
    (repo / "tests" / "unit" / "test_existing.py").unlink()

    assert linted_lines(repo) == {
        "changed litellm/shout.py litellm/whisper.py",
        "M  litellm/shout.py",
        "A  litellm/whisper.py",
        "D  tests/unit/test_existing.py",
    }
    assert (repo / "litellm" / "whisper.py").exists()
    assert not (repo / "tests" / "unit" / "test_existing.py").exists()


def test_a_later_lint_sees_only_what_the_change_holds_now(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (repo / "litellm" / "whisper.py").write_text("def whisper(text):\n    return text.lower()\n")
    linted_lines(repo)
    git(repo, "rm", "--quiet", "--cached", "litellm/whisper.py")
    (repo / "litellm" / "whisper.py").unlink()
    (repo / "litellm" / "shout.py").write_text("def shout(text):\n    return text.upper()\n")

    assert linted_lines(repo) == {"changed litellm/shout.py", "M  litellm/shout.py"}


def run_ruff(tree: Path, venv: Path, changed: tuple[str, ...]) -> tuple[Command, ...]:
    return ((tree, ("sh", "-c", "ruff; exit 1")),)


def test_lint_commands_find_the_checkouts_own_tools_first(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (repo / ".git" / "info" / "exclude").write_text(".venv/\n")
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "ruff").write_text("#!/bin/sh\necho the venv ruff\n")
    (repo / ".venv" / "bin" / "ruff").chmod(0o755)

    (failure,) = lint_failures(repo, None, run_ruff)

    assert failure.output.splitlines()[1:] == ["the venv ruff"]
