import importlib.util
import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest

ROOT: Final = Path(__file__).resolve().parents[2]
REPO: Final = "BerriAI/litellm"


def _load() -> ModuleType:
    path: Final = ROOT / "litellm/scripts/ci_cd/launch_tests_gate.py"
    spec = importlib.util.spec_from_file_location("launch_tests_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate: Final = _load()


def _commit(repo: Path, models: dict[str, list[str]] | None) -> str:
    launch_file: Final = repo / gate.LAUNCH_MODELS_PATH
    if models is not None:
        launch_file.parent.mkdir(parents=True, exist_ok=True)
        launch_file.write_text(json.dumps({"models": models, "not_launched_here": {"other": "why"}}))
    git: Final = ("git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com")
    subprocess.run((*git, "add", "-A"), check=True)
    subprocess.run((*git, "commit", "-q", "--allow-empty", "-m", "x"), check=True)
    return subprocess.run((*git, "rev-parse", "HEAD"), check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    subprocess.run(("git", "init", "-q", str(tmp_path)), check=True)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _run(base: str, head: str, state: str | None, *, ref: str = "litellm_new", head_repo: str = REPO) -> int:
    argv: Final = ["--base", base, "--head", head, "--head-ref", ref, "--head-repo", head_repo, "--repo", REPO]

    def read_state(repo: str, sha: str) -> str | None:
        assert (repo, sha) == (REPO, head)
        return state

    return gate.main([*argv, "--timeout-minutes", "0"], read_state=read_state)


@pytest.mark.parametrize(
    ("before", "after"),
    [(None, {"new": ["openai"]}), ({"a": ["openai"]}, {"a": ["openai", "bedrock"]})],
    ids=["new model", "new route"],
)
@pytest.mark.parametrize(("state", "code"), [("success", 0), ("failure", 1), ("error", 1), ("pending", 1), (None, 1)])
def test_an_added_launch_passes_only_on_a_green_status(
    repo: Path,
    before: dict[str, list[str]] | None,
    after: dict[str, list[str]],
    state: str | None,
    code: int,
) -> None:
    base: Final = _commit(repo, before)
    assert _run(base, _commit(repo, after), state) == code


@pytest.mark.parametrize("after", [{"a": ["openai"]}, {}], ids=["unchanged", "removed"])
def test_a_pr_that_adds_no_launch_passes_whatever_the_status(repo: Path, after: dict[str, list[str]]) -> None:
    base: Final = _commit(repo, {"a": ["openai"]})
    assert _run(base, _commit(repo, after), "failure", ref="any", head_repo="fork/litellm") == 0


@pytest.mark.parametrize(("ref", "head_repo"), [("fix-model", REPO), ("litellm_new", "fork/litellm")])
def test_a_launch_buildkite_never_builds_fails_with_the_way_out(
    repo: Path, capsys: pytest.CaptureFixture[str], ref: str, head_repo: str
) -> None:
    base: Final = _commit(repo, {})
    assert _run(base, _commit(repo, {"new": ["openai"]}), "success", ref=ref, head_repo=head_repo) == 1
    assert "maintainer has to reopen" in capsys.readouterr().out


def test_it_keeps_waiting_while_the_tests_run() -> None:
    states: Final[Iterator[str | None]] = iter([None, "pending", "success"])
    waits: Final[list[float]] = []
    assert gate.wait_for_status(lambda: next(states), timeout=60, sleep=waits.append, clock=lambda: 0.0) is None
    assert waits == [gate.POLL_SECONDS, gate.POLL_SECONDS]
