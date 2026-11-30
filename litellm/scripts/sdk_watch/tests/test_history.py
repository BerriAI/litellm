from datetime import date
from pathlib import Path

from sdk_watch.changelog import Release
from sdk_watch.dedupe import Match
from sdk_watch.graph import Handled, WatchState
from sdk_watch.history import CheckedRelease, RunHistory, carried_findings, load_history, next_history, save_history
from sdk_watch.implement import Implementation, ImplementationReport, Outcome
from sdk_watch.sources import Candidate, Sdk
from sdk_watch.triage import ChangeKind, Finding, NeededChange

ANTHROPIC = Sdk(name="anthropic", repo="anthropics/anthropic-sdk-python")

LEFTOVER = Finding(
    candidate=Candidate(sdk=ANTHROPIC, release=Release(version="0.105.0", released=date(2026, 11, 24), entries=())),
    change=NeededChange(
        kind=ChangeKind.BEHAVIOR_CHANGE,
        slug="mid_conversation_system",
        sdk_change="**api:** mid-conversation system blocks",
        litellm_change="Keep system blocks in place",
        search_terms=("mid_conversation_system",),
    ),
)


def test_the_saved_history_keeps_checked_releases_inside_the_window_and_the_changes_left_over(tmp_path: Path) -> None:
    before_window = CheckedRelease(sdk="openai", version="3.50.0", released=date(2026, 11, 10))
    in_window = CheckedRelease(sdk="openai", version="3.58.0", released=date(2026, 11, 23))
    path = tmp_path / "history.json"

    save_history(
        path,
        next_history(
            RunHistory(checked=(before_window, in_window)),
            date(2026, 11, 18),
            WatchState(candidates=(LEFTOVER.candidate,), deferred=(LEFTOVER,)),
        ),
    )
    history = load_history(path)

    assert history.checked_keys == {("openai", "3.58.0"), ("anthropic", "0.105.0")}
    assert carried_findings(history, (ANTHROPIC,)) == (LEFTOVER,)


def test_the_first_run_starts_from_an_empty_history(tmp_path: Path) -> None:
    assert load_history(tmp_path / "history.json") == RunHistory()


def tried(slug: str, released: date, outcome: Outcome) -> Implementation:
    finding = Finding(
        candidate=Candidate(sdk=ANTHROPIC, release=Release(version=slug, released=released, entries=())),
        change=LEFTOVER.change.model_copy(update={"slug": slug}),
    )
    report = ImplementationReport(outcome=outcome, reason="", pr_title="", walkthrough="", test_files=())
    return Implementation(finding=finding, report=report, patch="")


def test_a_change_that_failed_or_shipped_is_tried_again_while_its_release_is_in_the_window() -> None:
    implementations = (
        tried("failed", date(2026, 11, 24), Outcome.FAILED),
        tried("shipped", date(2026, 11, 18), Outcome.CHANGED),
        tried("not_needed", date(2026, 11, 24), Outcome.NOT_NEEDED),
        tried("failed_before_window", date(2026, 11, 17), Outcome.FAILED),
    )

    history = next_history(RunHistory(), date(2026, 11, 18), WatchState(implementations=implementations))

    assert [finding.change.slug for finding in carried_findings(history, (ANTHROPIC,))] == ["failed", "shipped"]


def handled(slug: str, released: date, still_open: bool) -> Handled:
    finding = tried(slug, released, Outcome.CHANGED).finding
    return Handled(finding=finding, match=Match(by="https://github.com/BerriAI/litellm/pull/9", open=still_open))


def test_a_change_an_open_pr_covers_is_checked_again_while_its_release_is_in_the_window() -> None:
    state = WatchState(
        handled=(
            handled("open_pr", date(2026, 11, 24), True),
            handled("merged_pr", date(2026, 11, 24), False),
            handled("open_pr_before_window", date(2026, 11, 17), True),
        )
    )

    history = next_history(RunHistory(), date(2026, 11, 18), state)

    assert [finding.change.slug for finding in carried_findings(history, (ANTHROPIC,))] == ["open_pr"]
