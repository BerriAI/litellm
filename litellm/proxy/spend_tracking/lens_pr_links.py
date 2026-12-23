"""Late links from Lens sessions to the pull requests they produced.

A push of (repo, branch) is the only link source. This job asks GitHub which PR has
that head branch and writes the answer to the ``prs`` column of every row in the
pushing session's tree. That covers the late cases: the PR opened after the push,
the PR merged or closed later, spend from earlier days of the session, and parent
sessions whose children did the pushing.

The PR picked for a push is the one open on that branch at push time, else the next
one opened on it. There is no time-window guard: the branch is the one source of truth.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain, groupby
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, TypeAlias

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError, field_validator

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, loads_json_object
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.types.llms.custom_http import httpxSpecialProvider

if TYPE_CHECKING:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.utils import PrismaClient

router: Final = APIRouter()

WEBHOOK_PATH: Final = "/lens/webhooks/github"
_CLOSES: Final = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s*:?\s+([A-Z][A-Z0-9]+-\d+)\b", re.I)
_BRANCH_TICKET: Final = re.compile(r"(?:^|/)([A-Za-z][A-Za-z0-9]+-\d+)(?:[-_/]|$)")
_FETCH_TIMEOUT_SECONDS: Final = 15.0
_JSON_VALUE: Final = TypeAdapter(object)

BranchKey: TypeAlias = tuple[str, str]
PrKey: TypeAlias = tuple[str, int]
Credit: TypeAlias = tuple[str | None, str | None]


def _github_api() -> str:
    return os.environ.get("LENS_GITHUB_API", "https://api.github.com").rstrip("/")


def _github_token() -> str | None:
    return os.environ.get("LENS_GITHUB_TOKEN") or None


def _sync_seconds() -> float:
    return float(os.environ.get("LENS_SYNC_SECONDS", "300"))


def _window_days() -> int:
    return int(os.environ.get("LENS_WINDOW_DAYS", "30"))


@dataclass(frozen=True, slots=True)
class PullRequest:
    repo: str
    number: int
    head: str
    title: str | None
    state: str
    created_at: datetime
    merged_at: datetime | None
    closed_at: datetime | None
    tickets: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Fetched:
    prs: tuple[PullRequest, ...]


@dataclass(frozen=True, slots=True)
class FetchFailed:
    error: str


FetchResult: TypeAlias = Fetched | FetchFailed


@dataclass(frozen=True, slots=True)
class PushRow:
    session_id: str
    key: BranchKey
    first_at: datetime
    last_at: datetime


class SyncReport(BaseModel):
    model_config = ConfigDict(frozen=True)
    branches: int
    trees: int
    trees_skipped: int
    rows_updated: int
    linked_prs: Sequence[str]
    errors: Sequence[str]


def owner_repo(remote_path: str) -> str:
    """``github.com/acme/app.git`` or ``acme/app`` -> ``acme/app``."""
    return "/".join(remote_path.strip("/").removesuffix(".git").split("/")[-2:])


def parse_time(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed: Final = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def tickets_for(title: str | None, body: str | None, branch: str) -> tuple[str, ...]:
    text: Final = " ".join(part for part in (title, body) if part)
    matches: Final = chain(_CLOSES.finditer(text), _BRANCH_TICKET.finditer(branch))
    found: Final = {match.group(1).upper() for match in matches}
    return tuple(sorted(found))


def pull_request(base_repo: str, branch: str, raw: Mapping[str, object]) -> PullRequest | None:
    number: Final = raw.get("number")
    created_at: Final = parse_time(raw.get("created_at"))
    merged_at: Final = parse_time(raw.get("merged_at"))
    title: Final = raw.get("title")
    body: Final = raw.get("body")
    if not isinstance(number, int) or created_at is None:
        return None
    return PullRequest(
        repo=base_repo,
        number=number,
        head=branch,
        title=title if isinstance(title, str) else None,
        state="merged" if merged_at else str(raw.get("state") or "open"),
        created_at=created_at,
        merged_at=merged_at,
        closed_at=parse_time(raw.get("closed_at")),
        tickets=tickets_for(title if isinstance(title, str) else None, body if isinstance(body, str) else None, branch),
    )


def pick(prs: Sequence[PullRequest], pushed_at: datetime) -> PullRequest | None:
    """The PR open on the branch at push time, else the next one opened on it."""
    open_then: Final = tuple(
        pr for pr in prs if pr.created_at <= pushed_at and (pr.closed_at is None or pr.closed_at >= pushed_at)
    )
    if open_then:
        return max(open_then, key=lambda pr: pr.created_at)
    later: Final = tuple(pr for pr in prs if pr.created_at > pushed_at)
    return min(later, key=lambda pr: pr.created_at, default=None)


def _root_of(session_id: str, parent_of: Mapping[str, str], seen: frozenset[str] = frozenset()) -> str:
    parent: Final = parent_of.get(session_id, session_id)
    if parent == session_id or parent in seen:
        return session_id
    return _root_of(parent, parent_of, seen | {session_id})


def top_roots(parent_of: Mapping[str, str]) -> Mapping[str, str]:
    """Map each session to its top-level session, following parents any number of levels."""
    return MappingProxyType({session_id: _root_of(session_id, parent_of) for session_id in parent_of})


def _headers() -> Mapping[str, str]:
    token: Final = _github_token()
    accept: Final = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    return {**accept, "Authorization": f"Bearer {token}"} if token else accept


async def _get_json(client: AsyncHTTPHandler, url: str, params: Mapping[str, str | int] | None = None) -> object:
    response: Final = await client.get(url, params=dict(params or {}), headers=dict(_headers()))
    if response.status_code != 200:
        raise ValueError(f"GitHub {response.status_code} for {url}")
    return _JSON_VALUE.validate_json(response.content)


async def _pulls(client: AsyncHTTPHandler, base_repo: str, head_owner: str, branch: str) -> tuple[PullRequest, ...]:
    raw: Final = as_object_list(
        await _get_json(
            client,
            f"{_github_api()}/repos/{base_repo}/pulls",
            {"state": "all", "head": f"{head_owner}:{branch}", "per_page": 30},
        )
    )
    entries: Final = tuple(entry for item in raw or () if (entry := as_str_mapping(item)) is not None)
    return tuple(pr for entry in entries if (pr := pull_request(base_repo, branch, entry)) is not None)


async def fetch_prs(client: AsyncHTTPHandler, key: BranchKey) -> FetchResult:
    """PRs whose head is repo:branch, including PRs into the fork's parent."""
    repo, branch = key
    owner: Final = repo.split("/")[0]
    try:
        own: Final = await _pulls(client, repo, owner, branch)
        info: Final = as_str_mapping(await _get_json(client, f"{_github_api()}/repos/{repo}"))
        parent_info: Final = as_str_mapping(info.get("parent")) if info else None
        parent: Final = parent_info.get("full_name") if parent_info else None
        upstream: Final = await _pulls(client, parent, owner, branch) if isinstance(parent, str) else ()
    except Exception as fetch_err:  # noqa: BLE001  # one branch failing marks its trees skipped, never a partial overwrite
        return FetchFailed(error=f"{repo}:{branch}: {fetch_err}")
    return Fetched(prs=(*own, *upstream))


def _pr_json(pr: PullRequest) -> Mapping[str, object]:
    return {
        "repo": pr.repo,
        "number": pr.number,
        "head": pr.head,
        "title": pr.title,
        "state": pr.state,
        "created_at": pr.created_at.isoformat(),
        "merged_at": pr.merged_at.isoformat() if pr.merged_at else None,
        "closed_at": pr.closed_at.isoformat() if pr.closed_at else None,
        "tickets": list(pr.tickets),
    }


_SESSIONS_SQL: Final = """
SELECT DISTINCT session_id, root_session_id FROM "LiteLLM_DailyLensSession" WHERE date >= $1"""

_PUSHES_SQL: Final = """
SELECT session_id, x->>'repo' AS repo, x->>'branch' AS branch, x->>'at' AS at,
       COALESCE(x->>'last', x->>'at') AS last
FROM "LiteLLM_DailyLensSession", jsonb_array_elements(pushed) x
WHERE date >= $1"""

_UPDATE_SQL: Final = """
UPDATE "LiteLLM_DailyLensSession" SET prs = $1::jsonb, updated_at = CURRENT_TIMESTAMP
WHERE session_id = ANY($2::text[])"""


class _SessionRow(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: str
    root_session_id: str


class _PushRow(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: str
    repo: str
    branch: str
    at: str
    last: str


def _parent_map(sessions: Sequence[_SessionRow]) -> Mapping[str, str]:
    known: Final = {row.session_id: row.root_session_id for row in sessions}
    orphans: Final = {parent: parent for parent in known.values() if parent not in known}
    return MappingProxyType({**orphans, **known})


def _push_rows(rows: Sequence[_PushRow]) -> tuple[PushRow, ...]:
    parsed: Final = ((row, parse_time(row.at), parse_time(row.last)) for row in rows)
    return tuple(
        PushRow(session_id=row.session_id, key=(owner_repo(row.repo), row.branch), first_at=first, last_at=last)
        for row, first, last in parsed
        if first is not None and last is not None
    )


def links_for_tree(
    pushes: Sequence[PushRow], prs_by_branch: Mapping[BranchKey, Sequence[PullRequest]]
) -> tuple[PullRequest, ...]:
    """Every PR one tree's pushes link to, ordered by (repo, number)."""
    moments: Final = chain.from_iterable(((push.key, push.first_at), (push.key, push.last_at)) for push in pushes)
    picked: Final = (pick(prs_by_branch.get(key, ()), moment) for key, moment in moments)
    unique: Final = {(pr.repo, pr.number): pr for pr in picked if pr is not None}
    return tuple(unique[key] for key in sorted(unique))


async def sync(prisma_client: PrismaClient, only: frozenset[BranchKey] | None = None) -> SyncReport:
    """Recompute links for every session tree that pushed in the window, or only the
    trees that pushed one of ``only`` (the webhook path). Idempotent, so two replicas
    running it only cost GitHub calls."""
    since: Final = (datetime.now(timezone.utc) - timedelta(days=_window_days())).date().isoformat()
    db: Final = prisma_client.db
    sessions: Final = TypeAdapter(tuple[_SessionRow, ...]).validate_python(await db.query_raw(_SESSIONS_SQL, since))
    top: Final = top_roots(_parent_map(sessions))
    all_pushes: Final = _push_rows(
        TypeAdapter(tuple[_PushRow, ...]).validate_python(await db.query_raw(_PUSHES_SQL, since))
    )
    trees: Final = frozenset(
        top.get(push.session_id, push.session_id) for push in all_pushes if only is None or push.key in only
    )
    pushes: Final = tuple(push for push in all_pushes if top.get(push.session_id, push.session_id) in trees)
    keys: Final = tuple(sorted({push.key for push in pushes}))
    client: Final = get_async_httpx_client(
        llm_provider=httpxSpecialProvider.LensPrLinks, params={"timeout": _FETCH_TIMEOUT_SECONDS}
    )
    results: Final = {key: await fetch_prs(client, key) for key in keys}
    prs_by_branch: Final = {key: result.prs for key, result in results.items() if isinstance(result, Fetched)}
    errors: Final = tuple(result.error for result in results.values() if isinstance(result, FetchFailed))
    skipped: Final = frozenset(
        top.get(push.session_id, push.session_id) for push in pushes if push.key not in prs_by_branch
    )
    members: Final = {tree: [sid for sid, root in top.items() if root == tree] for tree in trees - skipped}
    linked: Final = {
        tree: links_for_tree(tuple(p for p in pushes if top.get(p.session_id, p.session_id) == tree), prs_by_branch)
        for tree in members
    }
    updated: Final = [
        await db.execute_raw(_UPDATE_SQL, json.dumps([_pr_json(pr) for pr in linked[tree]]), session_ids)
        for tree, session_ids in members.items()
    ]
    return SyncReport(
        branches=len(keys),
        trees=len(trees),
        trees_skipped=len(skipped),
        rows_updated=sum(updated),
        linked_prs=sorted({f"{pr.repo}#{pr.number}" for pr in chain.from_iterable(linked.values())}),
        errors=errors,
    )


_sync_task: Final[list[asyncio.Task[None]]] = []  # mutable-ok: one background loop per process


async def _loop(prisma_client: PrismaClient) -> None:
    while True:
        await asyncio.sleep(_sync_seconds())
        try:
            await sync(prisma_client)
        except Exception as sync_err:  # noqa: BLE001  # the next tick retries
            verbose_proxy_logger.error("Lens PR link sync failed, next tick retries: %s", sync_err)


def ensure_pr_link_sync(prisma_client: PrismaClient) -> None:
    """Start the periodic link sync once per process, only when a GitHub token is set."""
    if _github_token() is None or (_sync_task and not _sync_task[0].done()):
        return
    _sync_task.clear()
    _sync_task.append(asyncio.get_running_loop().create_task(_loop(prisma_client)))


# ---------------------------------------------------------------------------
# Credit: each merged PR counts once, for the (team, user) whose sessions put the
# most spend into it. A tree's spend is split evenly across that tree's PRs.
# ---------------------------------------------------------------------------


class LinkedPr(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    repo: str
    number: int
    state: str = "open"
    merged_at: str | None = None


class LensSessionRow(BaseModel):
    model_config = ConfigDict(frozen=True)
    date: str
    session_id: str
    root_session_id: str
    team_id: str | None = None
    user_id: str | None = None
    spend: float = 0.0
    prs: tuple[LinkedPr, ...] = ()

    @field_validator("prs", mode="before")
    @classmethod
    def _decode(cls, value: object) -> object:
        return _JSON_VALUE.validate_json(value) if isinstance(value, str) else value

    @field_validator("team_id", "user_id", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        return value or None


@dataclass(frozen=True, slots=True)
class Credits:
    merged: Mapping[PrKey, LinkedPr]
    owner: Mapping[PrKey, Credit]


def _sum_shares(pairs: Iterable[tuple[tuple[PrKey, Credit], float]]) -> Mapping[tuple[PrKey, Credit], float]:
    ordered: Final = sorted(pairs, key=lambda pair: repr(pair[0]))
    return MappingProxyType(
        {key: sum(share for _, share in group) for key, group in groupby(ordered, key=lambda pair: pair[0])}
    )


def _best(weights: Mapping[Credit, float]) -> Credit:
    return max(weights.items(), key=lambda item: (item[1], repr(item[0])))[0]


def _tree_prs(tree: str, rows: Sequence[LensSessionRow], top: Mapping[str, str]) -> frozenset[PrKey]:
    tree_links: Final = chain.from_iterable(row.prs for row in rows if top[row.session_id] == tree)
    return frozenset((pr.repo, pr.number) for pr in tree_links)


def credit_merged_prs(rows: Sequence[LensSessionRow]) -> Credits:
    sessions: Final = tuple(_SessionRow(session_id=r.session_id, root_session_id=r.root_session_id) for r in rows)
    top: Final = top_roots(_parent_map(sessions))
    tree_prs: Final = {tree: _tree_prs(tree, rows, top) for tree in frozenset(top[row.session_id] for row in rows)}
    links: Final = chain.from_iterable(row.prs for row in rows)
    merged_only: Final = MappingProxyType({(pr.repo, pr.number): pr for pr in links if pr.state == "merged"})

    def row_shares(row: LensSessionRow) -> tuple[tuple[PrKey, Credit, float], ...]:
        targets: Final = tree_prs[top[row.session_id]]
        return tuple(
            (key, (row.team_id, row.user_id), row.spend / len(targets)) for key in targets & merged_only.keys()
        )

    shares: Final = tuple(chain.from_iterable(row_shares(row) for row in rows))
    totals: Final = _sum_shares(((key, who), share) for key, who, share in shares)

    def owner_of(key: PrKey) -> Credit:
        return _best({who: total for (pr_key, who), total in totals.items() if pr_key == key})

    return Credits(merged=merged_only, owner=MappingProxyType({key: owner_of(key) for key, _who, _share in shares}))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


def _signature_ok(secret: str, body: bytes, header: str | None) -> bool:
    expected: Final = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return header is not None and hmac.compare_digest(expected.encode(), header.encode())


def webhook_branch(event: str | None, payload: Mapping[str, object] | None) -> BranchKey | None:
    """The (repo, branch) a pull_request or push event is about."""
    if payload is None:
        return None
    if event == "push":
        repo_info: Final = as_str_mapping(payload.get("repository"))
        ref: Final = payload.get("ref")
        name: Final = repo_info.get("full_name") if repo_info else None
        if isinstance(name, str) and isinstance(ref, str) and ref.startswith("refs/heads/"):
            return (name, ref.removeprefix("refs/heads/"))
        return None
    pr: Final = as_str_mapping(payload.get("pull_request")) if event == "pull_request" else None
    head: Final = as_str_mapping(pr.get("head")) if pr else None
    head_repo: Final = as_str_mapping(head.get("repo")) if head else None
    head_name: Final = head_repo.get("full_name") if head_repo else None
    head_ref: Final = head.get("ref") if head else None
    return (head_name, head_ref) if isinstance(head_name, str) and isinstance(head_ref, str) else None


def _prisma() -> PrismaClient:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={"error": "database not connected"})
    return prisma_client


@router.post(WEBHOOK_PATH, tags=["Budget & Spend Tracking"], response_model=SyncReport | None)
async def lens_github_webhook(request: Request) -> SyncReport | None:
    """Relink the sessions that pushed the branch a GitHub pull_request or push event is about."""
    secret: Final = os.environ.get("LENS_GITHUB_WEBHOOK_SECRET")
    if not secret:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail={"error": "webhook not configured"})
    body: Final = await request.body()
    if not _signature_ok(secret, body, request.headers.get("x-hub-signature-256")):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"error": "bad signature"})
    key: Final = webhook_branch(request.headers.get("x-github-event"), loads_json_object(body))
    return None if key is None else await sync(_prisma(), frozenset((key,)))


@router.post(
    "/lens/pr-links/sync",
    tags=["Budget & Spend Tracking"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=SyncReport,
)
async def lens_pr_links_sync(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> SyncReport:
    """Recompute session to PR links now instead of waiting for the next tick. Admin only."""
    from litellm.proxy.spend_tracking.spend_management_endpoints import is_admin_view_safe

    if not is_admin_view_safe(user_api_key_dict=user_api_key_dict):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail={"error": "Lens is admin only"})
    try:
        return await sync(_prisma())
    except ValidationError as shape_err:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail={"error": str(shape_err)})
