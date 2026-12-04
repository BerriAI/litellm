"""Tests for .github/scripts/check_pr_file_cap.py."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

_REPO_ROOT: Final = Path(__file__).resolve().parents[2]
_MODULE_PATH: Final = _REPO_ROOT / ".github" / "scripts" / "check_pr_file_cap.py"
_spec: Final = importlib.util.spec_from_file_location("check_pr_file_cap", _MODULE_PATH)
cap: Final = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cap
_spec.loader.exec_module(cap)

_REPO: Final = "BerriAI/litellm"


def _event(
    changed_files: int,
    association: str = "CONTRIBUTOR",
    head_repo: str | None = "someone/litellm",
    labels: tuple[str, ...] = (),
) -> dict[str, object]:
    return {
        "pull_request": {
            "changed_files": changed_files,
            "author_association": association,
            "head": {"repo": None if head_repo is None else {"full_name": head_repo}},
            "labels": [{"name": name} for name in labels],
        }
    }


def _run(event: dict[str, object], tmp_path: Path) -> subprocess.CompletedProcess[str]:
    event_path: Final = tmp_path / "event.json"
    event_path.write_text(json.dumps(event), encoding="utf-8")
    return subprocess.run(
        (sys.executable, str(_MODULE_PATH)),
        env={**os.environ, "GITHUB_EVENT_PATH": str(event_path), "GITHUB_REPOSITORY": _REPO},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("association", ["CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR", "FIRST_TIMER", "NONE"])
def test_outside_fork_pr_over_the_cap_fails_with_the_count_and_the_way_out(tmp_path: Path, association: str):
    result: Final = _run(_event(cap.MAX_CHANGED_FILES + 1, association=association), tmp_path)
    assert result.returncode == 1
    assert f"changes {cap.MAX_CHANGED_FILES + 1} files" in result.stdout
    assert cap.OVERRIDE_LABEL in result.stdout


def test_outside_fork_pr_exactly_at_the_cap_passes(tmp_path: Path):
    assert _run(_event(cap.MAX_CHANGED_FILES), tmp_path).returncode == 0


@pytest.mark.parametrize(
    "event",
    [
        pytest.param(_event(500, association="MEMBER"), id="org member from a fork"),
        pytest.param(_event(500, association="OWNER"), id="owner"),
        pytest.param(_event(500, association="COLLABORATOR"), id="collaborator"),
        pytest.param(_event(500, head_repo=_REPO), id="branch in this repo, like a bot with write access"),
        pytest.param(_event(500, labels=("bug", cap.OVERRIDE_LABEL)), id="maintainer added the override label"),
    ],
)
def test_exempt_prs_over_the_cap_pass(tmp_path: Path, event: dict[str, object]):
    assert _run(event, tmp_path).returncode == 0


def test_pr_whose_fork_was_deleted_is_still_capped(tmp_path: Path):
    assert _run(_event(cap.MAX_CHANGED_FILES + 1, head_repo=None), tmp_path).returncode == 1
