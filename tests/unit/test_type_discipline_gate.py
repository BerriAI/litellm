"""Tests for litellm/scripts/type_discipline_gate.py.

The gate compares each LIT rule's codebase count against the merge-base count, so
what is pinned here is the identity that keys those base counts and the diff scan
that turns a breach into file:line.
"""

import subprocess
from pathlib import Path
from typing import Final

import pytest
import type_discipline_gate as gate


def test_checker_exit_one_without_violations_fails_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    command: Final = ("checker",)
    result: Final = subprocess.CompletedProcess(command, 1, stdout="", stderr="checker stopped")
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: result)

    with pytest.raises(SystemExit, match="checker exited 1"):
        gate._run(command)


def test_editing_the_checker_rekeys_the_base_counts(tmp_path: Path) -> None:
    checker: Final = tmp_path / "check.py"
    checker.write_text("print('v1')\n")
    before: Final = gate.checker_identity(checker).artifact_name("abc123")
    assert gate.checker_identity(checker).artifact_name("abc123") == before
    checker.write_text("print('v2')\n")
    assert gate.checker_identity(checker).artifact_name("abc123") != before


def test_parse_changed_lines_groups_hunks_under_their_own_file() -> None:
    diff: Final = (
        "diff --git a/litellm/a.py b/litellm/a.py\n"
        "--- a/litellm/a.py\n"
        "+++ b/litellm/a.py\n"
        "@@ -0,0 +3,2 @@\n"
        "+one\n"
        "+two\n"
        "diff --git a/litellm/b.py b/litellm/b.py\n"
        "--- a/litellm/b.py\n"
        "+++ b/litellm/b.py\n"
        "@@ -0,0 +10 @@\n"
        "+only\n"
    )
    changed: Final = gate.parse_changed_lines(diff)
    assert changed["litellm/a.py"] == {3, 4}
    assert changed["litellm/b.py"] == {10}


def test_parse_changed_lines_handles_several_hunks_in_one_file() -> None:
    diff: Final = (
        "+++ b/litellm/a.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+a\n"
        "@@ -9,0 +20,1 @@\n"
        "+b\n"
    )
    assert gate.parse_changed_lines(diff)["litellm/a.py"] == {1, 2, 20}


def test_parse_changed_lines_on_an_empty_diff_is_empty() -> None:
    assert gate.parse_changed_lines("") == {}


def test_introduced_keeps_only_violations_on_changed_lines() -> None:
    violations: Final = (
        gate.Violation("litellm/a.py", 3, "LIT006"),
        gate.Violation("litellm/a.py", 99, "LIT006"),
        gate.Violation("litellm/b.py", 3, "LIT001"),
    )
    kept: Final = gate.introduced(violations, {"litellm/a.py": {3}})
    assert kept == [gate.Violation("litellm/a.py", 3, "LIT006")]
