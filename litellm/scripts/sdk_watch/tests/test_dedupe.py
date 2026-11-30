import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import pytest
from sdk_watch.changelog import Release
from sdk_watch.dedupe import Match, already_handled
from sdk_watch.github import SEARCH_PAGE_SIZE, PullRequest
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
BOT = "github-actions[bot]"


def pr(
    number: int,
    state: str = "open",
    author: str = "someone",
    merged: date | None = None,
    title: str = "Support webrtc",
    body: str = "",
) -> PullRequest:
    return PullRequest(
        html_url=f"https://github.com/BerriAI/litellm/pull/{number}",
        title=title,
        state=state,
        body=body,
        author=author,
        merged_at=None if merged is None else datetime(merged.year, merged.month, merged.day, tzinfo=UTC),
    )


def quoted(qualifier: str, query: str) -> str | None:
    found = re.search(rf'{qualifier}:"([^"]+)"|{qualifier} "([^"]+)"', query)
    return None if found is None else found.group(1) or found.group(2)


def searched(pull: PullRequest, query: str) -> bool:
    title, body = quoted("in:title", query), quoted("in:body", query)
    merged_since = re.search(r"merged:>=(\S+)", query)
    return all(
        (
            title is None or title.lower() in pull.title.lower(),
            body is None or body in (pull.body or ""),
            "author:app/github-actions" not in query or pull.author == BOT,
            "is:open" not in query or pull.state == "open",
            "is:merged" not in query or pull.merged_at is not None,
            merged_since is None
            or (pull.merged_at is not None and pull.merged_at.date() >= date.fromisoformat(merged_since[1])),
        )
    )


@dataclass(frozen=True)
class FakeGitHub:
    newest_first: tuple[PullRequest, ...] = ()
    on_branch: tuple[PullRequest, ...] = ()
    branches: frozenset[str] = frozenset()

    def search_prs(self, query: str) -> tuple[PullRequest, ...]:
        return tuple(pull for pull in self.newest_first if searched(pull, query))[:SEARCH_PAGE_SIZE]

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
    github = FakeGitHub(newest_first=(pr(48775),))

    assert already_handled(github, Judge(answer=None), FINDING) is None


def test_the_pr_the_judge_confirms_handles_the_change_and_stays_open_for_a_recheck() -> None:
    github = FakeGitHub(newest_first=(pr(48775), pr(49001)))

    assert already_handled(github, Judge(answer=pr(49001).html_url), FINDING) == Match(by=pr(49001).html_url, open=True)


def test_a_url_the_judge_makes_up_handles_nothing() -> None:
    github = FakeGitHub(newest_first=(pr(48775),))

    assert already_handled(github, Judge(answer="https://github.com/BerriAI/litellm/pull/1"), FINDING) is None


@pytest.mark.parametrize(
    "on_branch",
    [(pr(50001, state="closed", author=BOT),), (pr(50001, state="closed", author="a-human"),)],
    ids=["closed-bot-pr", "closed-human-pr"],
)
def test_any_pr_ever_opened_on_the_change_branch_handles_it_without_asking(on_branch: tuple[PullRequest]) -> None:
    github = FakeGitHub(on_branch=on_branch)

    assert already_handled(github, never_asked, FINDING) == Match(by=pr(50001).html_url, open=False)


def test_a_left_over_change_branch_handles_the_change() -> None:
    github = FakeGitHub(branches=frozenset({FINDING.branch}))

    assert already_handled(github, never_asked, FINDING) == Match(by=f"branch {FINDING.branch}", open=True)


def test_only_open_prs_merges_since_the_release_and_rejected_bot_prs_reach_the_judge() -> None:
    rejected_bot_pr = pr(5, state="closed", author=BOT, title="feat: openai release", body="openai 3.57.0")
    newest_first = (
        rejected_bot_pr,
        pr(4, state="closed", author="a-human"),
        pr(3, state="closed", merged=date(2026, 11, 19)),
        pr(2, state="closed", merged=date(2026, 11, 21)),
        pr(1),
    )
    judge = Judge(answer=None)

    already_handled(FakeGitHub(newest_first=newest_first), judge, FINDING)

    assert [set(shown) for shown in judge.shown] == [{rejected_bot_pr.html_url, pr(1).html_url, pr(2).html_url}]


def test_an_open_pr_older_than_a_page_of_closed_title_hits_still_reaches_the_judge() -> None:
    closed = tuple(pr(60000 + number, state="closed") for number in range(SEARCH_PAGE_SIZE))
    judge = Judge(answer=pr(48775).html_url)

    match = already_handled(FakeGitHub(newest_first=(*closed, pr(48775))), judge, FINDING)

    assert match == Match(by=pr(48775).html_url, open=True)


def test_with_no_candidate_left_the_judge_is_never_asked() -> None:
    github = FakeGitHub(newest_first=(pr(3, state="closed", merged=date(2026, 11, 1)),))

    assert already_handled(github, never_asked, FINDING) is None
