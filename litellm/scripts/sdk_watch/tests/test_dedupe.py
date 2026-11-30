from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import pytest
from sdk_watch.changelog import Release
from sdk_watch.dedupe import Match, already_handled, candidate_queries
from sdk_watch.github import PullRequest
from sdk_watch.sources import Candidate, Sdk
from sdk_watch.triage import ChangeKind, Finding, NeededChange

FINDING = Finding(
    candidate=Candidate(
        sdk=Sdk(name="openai", repo="openai/openai-python"),
        release=Release(version="3.57.0", released=date(2026, 11, 20), entries=()),
    ),
    change=NeededChange(
        kind=ChangeKind.NEW_ENDPOINT,
        slug="realtime_webrtc_calls",
        sdk_change="**api:** add WebRTC calls",
        litellm_change="Route realtime WebRTC calls",
        search_terms=("webrtc",),
    ),
)
TITLE_QUERY = 'in:title "webrtc"'
BOT_QUERY = candidate_queries(FINDING)[0]


def pr(number: int, state: str = "open", author: str = "someone", merged: date | None = None) -> PullRequest:
    return PullRequest(
        html_url=f"https://github.com/BerriAI/litellm/pull/{number}",
        title=f"PR {number}",
        state=state,
        author=author,
        merged_at=None if merged is None else datetime(merged.year, merged.month, merged.day, tzinfo=UTC),
    )


@dataclass(frozen=True)
class FakeGitHub:
    searches: Mapping[str, tuple[PullRequest, ...]] = field(default_factory=dict)
    on_branch: tuple[PullRequest, ...] = ()
    branches: frozenset[str] = frozenset()

    def search_prs(self, query: str) -> tuple[PullRequest, ...]:
        return self.searches.get(query, ())

    def branch_prs(self, branch: str) -> tuple[PullRequest, ...]:
        return self.on_branch if branch == FINDING.branch else ()

    def branch_exists(self, branch: str) -> bool:
        return branch in self.branches

    def create_pr(self, title: str, head: str, base: str, body: str) -> str:
        raise AssertionError("dedupe never opens a PR")


@dataclass
class Judge:
    answer: str | None
    shown: list[tuple[str, ...]] = field(default_factory=list)

    def __call__(self, finding: Finding, candidates: tuple[PullRequest, ...]) -> str | None:
        self.shown.append(tuple(candidate.html_url for candidate in candidates))
        return self.answer


def never_asked(finding: Finding, candidates: tuple[PullRequest, ...]) -> str | None:
    raise AssertionError("nothing to judge")


def test_a_title_hit_the_judge_rejects_leaves_the_change_fresh() -> None:
    github = FakeGitHub(searches={TITLE_QUERY: (pr(48775),)})

    assert already_handled(github, Judge(answer=None), FINDING) is None


def test_the_pr_the_judge_confirms_handles_the_change_and_stays_open_for_a_recheck() -> None:
    github = FakeGitHub(searches={TITLE_QUERY: (pr(48775), pr(49001))})

    assert already_handled(github, Judge(answer=pr(49001).html_url), FINDING) == Match(by=pr(49001).html_url, open=True)


def test_a_url_the_judge_makes_up_handles_nothing() -> None:
    github = FakeGitHub(searches={TITLE_QUERY: (pr(48775),)})

    assert already_handled(github, Judge(answer="https://github.com/BerriAI/litellm/pull/1"), FINDING) is None


@pytest.mark.parametrize(
    "on_branch",
    [(pr(50001, state="closed", author="github-actions[bot]"),), (pr(50001, state="closed", author="a-human"),)],
    ids=["closed-bot-pr", "closed-human-pr"],
)
def test_any_pr_ever_opened_on_the_change_branch_handles_it_without_asking(on_branch: tuple[PullRequest]) -> None:
    github = FakeGitHub(on_branch=on_branch)

    assert already_handled(github, never_asked, FINDING) == Match(by=pr(50001).html_url, open=False)


def test_a_left_over_change_branch_handles_the_change() -> None:
    github = FakeGitHub(branches=frozenset({FINDING.branch}))

    assert already_handled(github, never_asked, FINDING) == Match(by=f"branch {FINDING.branch}", open=True)


def test_only_open_prs_merges_since_the_release_and_rejected_bot_prs_reach_the_judge() -> None:
    found = (
        pr(1),
        pr(2, state="closed", merged=date(2026, 11, 21)),
        pr(3, state="closed", merged=date(2026, 11, 19)),
        pr(4, state="closed", author="a-human"),
    )
    rejected_bot_pr = pr(5, state="closed", author="github-actions[bot]")
    judge = Judge(answer=None)

    already_handled(FakeGitHub(searches={TITLE_QUERY: found, BOT_QUERY: (rejected_bot_pr, pr(1))}), judge, FINDING)

    assert judge.shown == [(rejected_bot_pr.html_url, pr(1).html_url, pr(2).html_url)]


def test_with_no_candidate_left_the_judge_is_never_asked() -> None:
    github = FakeGitHub(searches={TITLE_QUERY: (pr(3, state="closed", merged=date(2026, 11, 1)),)})

    assert already_handled(github, never_asked, FINDING) is None
