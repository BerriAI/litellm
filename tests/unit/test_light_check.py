"""Tests for litellm/scripts/light_check.py, the changed-files-only pre-push lint."""

from pathlib import Path
from typing import Final

import light_check as light
import pytest


def test_scope_takes_changed_python_files_and_their_base_names() -> None:
    scope: Final = light.parse_scope(
        "M\tlitellm/a.py\nA\tlitellm/new.py\nD\tlitellm/gone.py\nR090\tlitellm/old.py\tlitellm/moved.py\nM\tREADME.md\n",
        untracked=("tests/unit/test_x.py", "notes.txt"),
    )
    assert scope.head == ("litellm/a.py", "litellm/moved.py", "litellm/new.py", "tests/unit/test_x.py")
    assert scope.base == ("litellm/a.py", "litellm/gone.py", "litellm/old.py")
    assert scope.added == {"litellm/new.py", "tests/unit/test_x.py", "notes.txt"}


def test_changed_lines_skip_pure_deletions() -> None:
    diff: Final = "+++ b/litellm/a.py\n@@ -3,2 +2,0 @@\n-x\n-y\n@@ -9,0 +20,2 @@\n+a\n+b\n@@ -30 +31 @@\n-c\n+d\n"
    assert light.parse_changed_lines(diff) == {"litellm/a.py": frozenset({20, 21, 31})}


def test_a_rule_that_grew_is_a_breach_listing_only_the_changed_lines() -> None:
    old: Final = light.Finding("litellm/a.py", 5, "LIT010", "old")
    new: Final = light.Finding("litellm/a.py", 12, "LIT010", "new")
    found: Final = light.breaches("type-discipline", (old, new), (old,), {"litellm/a.py": frozenset({12})})
    assert found == (light.Breach("type-discipline", "LIT010", 1, 2, (new,)),)
    assert "litellm/a.py:12: new" in light.render(found[0])
    assert "litellm/a.py:5" not in light.render(found[0])


def test_existing_violations_that_only_moved_are_not_a_breach() -> None:
    before: Final = (light.Finding("litellm/a.py", 5, "E501", "long"), light.Finding("litellm/a.py", 9, "LIT001", "m"))
    after: Final = (light.Finding("litellm/a.py", 7, "E501", "long"),)
    assert light.breaches("ruff", after, before, {"litellm/a.py": frozenset({7})}) == ()


def test_an_added_file_reports_every_finding_in_it() -> None:
    finding: Final = light.Finding("litellm/new.py", 3, "reportUnknownVariableType", "unknown")
    found: Final = light.breaches("basedpyright", (finding,), (), {}, frozenset({"litellm/new.py"}))
    assert found[0].findings == (finding,)


def test_a_breach_with_no_finding_on_a_changed_line_still_says_so() -> None:
    finding: Final = light.Finding("litellm/a.py", 40, "reportArgumentType", "bad")
    found: Final = light.breaches("basedpyright", (finding,), (), {"litellm/a.py": frozenset({2})})
    assert "reportArgumentType: 0 -> 1" in light.render(found[0])
    assert "none sit on a changed line" in light.render(found[0])


def test_format_targets_match_the_files_ci_formats() -> None:
    files: Final = ("litellm/deploy/a.py", "litellm/cli/b.py", "litellm/scripts/c.py", "litellm/main.py", "tests/t.py")
    assert light.format_targets(files) == ("litellm/deploy/a.py", "litellm/main.py")


def test_any_growth_alone_passes_and_every_other_growth_or_reformat_fails() -> None:
    any_growth: Final = light.Breach("basedpyright", "reportAny", 3, 4, ())
    real_growth: Final = light.Breach("type-discipline", "LIT010", 0, 1, ())
    assert light.exit_code((), ()) == 0
    assert light.exit_code((any_growth,), ()) == 0
    assert light.exit_code((any_growth, real_growth), ()) == 1
    assert light.exit_code((), ("litellm/main.py",)) == 1


def test_a_base_with_no_shared_history_stops_instead_of_diffing_against_its_tip() -> None:
    def git(found: str) -> light.Git:
        return lambda cmd: found if cmd[0] == "merge-base" else ""

    assert light.shared_base_point("origin/main", git("abc123\n")) == "abc123"
    with pytest.raises(SystemExit, match="shallow"):
        light.shared_base_point("origin/main", git(""))


def test_a_fail_names_each_flagged_file_and_every_file_an_unlocated_breach_covers() -> None:
    scope: Final = light.parse_scope("M\tlitellm/a.py\nM\tlitellm/b.py\nM\ttests/unit/test_c.py\n")
    located: Final = light.Breach("ruff", "E501", 0, 1, (light.Finding("litellm/a.py", 3, "E501", "long"),))
    unlocated: Final = light.Breach("test-quality", "TQ001", 0, 1, ())
    capped: Final = light.Breach(
        "basedpyright", "reportAny", 3, 4, (light.Finding("litellm/b.py", 1, "reportAny", "any"),)
    )
    assert light.failing_files((located, unlocated, capped), ("litellm/d.py",), scope) == (
        "litellm/a.py",
        "litellm/d.py",
        "tests/unit/test_c.py",
    )


def test_each_run_replaces_the_saved_log_and_saves_what_it_prints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log: Final = tmp_path / "check_light.log"
    _ = log.write_text("check-light: failed on litellm/a.py\ncheck-light: FAIL in 3s\n")
    say: Final = light.printer(light.start_log(lambda _cmd: f"{log}\n"))
    assert log.read_text() == ""
    say("check-light: PASS in 2s. CI still runs the whole-tree gates.")
    assert log.read_text() == "check-light: PASS in 2s. CI still runs the whole-tree gates.\n"
    assert capsys.readouterr().out == "check-light: PASS in 2s. CI still runs the whole-tree gates.\n"


def test_an_unwritable_log_still_prints_the_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert light.start_log(lambda _cmd: str(tmp_path)) is None
    light.printer(None)("check-light: FAIL in 1s")
    assert capsys.readouterr().out == "check-light: FAIL in 1s\n"
