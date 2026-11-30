from datetime import UTC, datetime

import httpx
import pytest
from sdk_watch.github import PullRequest, RestGitHub

PR = "https://github.com/BerriAI/litellm/pull/2"
SEARCH_ITEM = {
    "html_url": PR,
    "title": "feat(anthropic): billing_policy",
    "state": "closed",
    "body": None,
    "user": {"login": "someone"},
    "pull_request": {"merged_at": "2026-11-21T10:00:00Z"},
}


def github_on(transport: httpx.MockTransport, waits: list[float]) -> RestGitHub:
    client = httpx.Client(base_url="https://api.github.com", transport=transport)
    return RestGitHub(client=client, repo="BerriAI/litellm", sleep=waits.append, clock=lambda: 1000.0)


def github_answering(responses: tuple[httpx.Response, ...], waits: list[float]) -> RestGitHub:
    replies = iter(responses)
    return github_on(httpx.MockTransport(lambda _: next(replies)), waits)


@pytest.mark.parametrize(
    ("limit_headers", "wait"),
    [
        ({"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1030"}, 31.0),
        ({"retry-after": "20"}, 20.0),
    ],
    ids=["search-quota-used-up", "secondary-limit"],
)
def test_a_rate_limited_lookup_waits_for_github_and_retries(limit_headers: dict[str, str], wait: float) -> None:
    waits: list[float] = []
    limited = httpx.Response(403, headers=limit_headers)
    github = github_answering((limited, httpx.Response(200, json={"items": [SEARCH_ITEM]})), waits)

    assert [pr.html_url for pr in github.search_prs('in:title "billing_policy"')] == [PR]
    assert waits == [wait]


def test_a_search_result_carries_state_author_and_merge_time() -> None:
    github = github_answering((httpx.Response(200, json={"items": [SEARCH_ITEM]}),), [])

    assert github.search_prs('in:title "billing_policy"') == (
        PullRequest(
            html_url=PR,
            title="feat(anthropic): billing_policy",
            state="closed",
            author="someone",
            merged_at=datetime(2026, 11, 21, 10, tzinfo=UTC),
        ),
    )


def test_the_prs_on_a_branch_include_closed_ones() -> None:
    closed = {**SEARCH_ITEM, "pull_request": None, "merged_at": None, "user": {"login": "github-actions[bot]"}}

    def pulls(request: httpx.Request) -> httpx.Response:
        assert request.url.params["head"] == "BerriAI:litellm_sdk_watch_x"
        return httpx.Response(200, json=[closed] if request.url.params.get("state") == "all" else [])

    [pr] = github_on(httpx.MockTransport(pulls), []).branch_prs("litellm_sdk_watch_x")

    assert (pr.state, pr.author, pr.merged_at) == ("closed", "github-actions[bot]", None)


def test_a_limit_that_resets_much_later_fails_at_once_instead_of_stalling_the_run() -> None:
    waits: list[float] = []
    limited = httpx.Response(403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "4600"})
    github = github_answering((limited,) * 4, waits)

    with pytest.raises(httpx.HTTPStatusError):
        github.branch_exists("litellm_sdk_watch_anthropic_0_110_0_billing_policy")
    assert waits == []


def test_a_rate_limit_that_names_no_wait_is_retried_after_one_two_then_four_minutes() -> None:
    waits: list[float] = []
    limited = httpx.Response(403, json={"message": "You have exceeded a secondary rate limit."})
    github = github_answering((limited, limited, limited, httpx.Response(200, json={"items": [SEARCH_ITEM]})), waits)

    assert [pr.html_url for pr in github.search_prs('in:title "billing_policy"')] == [PR]
    assert waits == [60.0, 120.0, 240.0]


def test_a_refusal_that_is_no_rate_limit_fails_at_once() -> None:
    waits: list[float] = []
    refused = httpx.Response(403, json={"message": "Resource not accessible by integration"})
    github = github_answering((refused,), waits)

    with pytest.raises(httpx.HTTPStatusError):
        github.search_prs('in:title "billing_policy"')
    assert waits == []
