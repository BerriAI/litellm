import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Protocol

import httpx
from pydantic import AliasChoices, AliasPath, BaseModel, ConfigDict, Field, TypeAdapter


class PullRequest(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)

    html_url: str
    title: str
    state: str
    body: str | None = None
    author: str = Field(validation_alias=AliasChoices("author", AliasPath("user", "login")))
    merged_at: datetime | None = Field(
        default=None, validation_alias=AliasChoices("merged_at", AliasPath("pull_request", "merged_at"))
    )


class GitHub(Protocol):
    def search_prs(self, query: str) -> tuple[PullRequest, ...]: ...

    def branch_prs(self, branch: str) -> tuple[PullRequest, ...]: ...

    def branch_exists(self, branch: str) -> bool: ...

    def create_pr(self, title: str, head: str, base: str, body: str) -> str: ...


class _SearchResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    items: tuple[PullRequest, ...]


_PULL_REQUESTS: Final = TypeAdapter(tuple[PullRequest, ...])
SEARCH_PAGE_SIZE: Final = 10
MAX_RATE_LIMIT_WAIT_SECONDS: Final = 90.0
UNTIMED_RATE_LIMIT_WAITS: Final = (60.0, 120.0, 240.0)
RATE_LIMIT_RETRIES: Final = len(UNTIMED_RATE_LIMIT_WAITS)


def rate_limit_wait(response: httpx.Response, now: float, retries: int) -> float | None:
    if response.status_code not in (403, 429):
        return None
    if "retry-after" in response.headers:
        return _bounded(float(response.headers["retry-after"]))
    if response.headers.get("x-ratelimit-remaining") == "0":
        return _bounded(float(response.headers["x-ratelimit-reset"]) - now + 1)
    if response.status_code == 429 or "rate limit" in response.text.lower():
        return UNTIMED_RATE_LIMIT_WAITS[retries]
    return None


def _bounded(wait: float) -> float | None:
    return max(wait, 0.0) if wait <= MAX_RATE_LIMIT_WAIT_SECONDS else None


@dataclass(frozen=True, slots=True)
class RestGitHub:
    client: httpx.Client
    repo: str
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.time

    def search_prs(self, query: str) -> tuple[PullRequest, ...]:
        response: Final = self._get(
            "/search/issues",
            {"q": f"repo:{self.repo} is:pr {query}", "sort": "created", "order": "desc", "per_page": SEARCH_PAGE_SIZE},
        )
        response.raise_for_status()
        return _SearchResult.model_validate_json(response.content).items

    def branch_prs(self, branch: str) -> tuple[PullRequest, ...]:
        owner: Final = self.repo.split("/")[0]
        response: Final = self._get(
            f"/repos/{self.repo}/pulls", {"head": f"{owner}:{branch}", "state": "all", "per_page": 1}
        )
        response.raise_for_status()
        return _PULL_REQUESTS.validate_json(response.content)

    def branch_exists(self, branch: str) -> bool:
        response: Final = self._get(f"/repos/{self.repo}/branches/{branch}")
        if response.status_code == 404:
            return False
        response.raise_for_status()
        return True

    def create_pr(self, title: str, head: str, base: str, body: str) -> str:
        response: Final = self.client.post(
            f"/repos/{self.repo}/pulls", json={"title": title, "head": head, "base": base, "body": body}
        )
        response.raise_for_status()
        return PullRequest.model_validate_json(response.content).html_url

    def _get(self, path: str, params: Mapping[str, str | int] | None = None, retries: int = 0) -> httpx.Response:
        response: Final = self.client.get(path, params=params)
        if retries == RATE_LIMIT_RETRIES:
            return response
        wait: Final = rate_limit_wait(response, self.clock(), retries)
        if wait is None:
            return response
        self.sleep(wait)
        return self._get(path, params, retries + 1)


def github_client(token: str | None) -> httpx.Client:
    auth: Final = {} if token is None else {"Authorization": f"Bearer {token}"}
    return httpx.Client(
        base_url="https://api.github.com",
        headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", **auth},
        timeout=30,
    )
