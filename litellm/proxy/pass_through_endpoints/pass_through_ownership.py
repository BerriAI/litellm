import asyncio
import posixpath
import re
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Final, TypeAlias

import httpx

from litellm._logging import verbose_proxy_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import UI_SESSION_TOKEN_TEAM_ID
from litellm.integrations.otel.runtime import background_job_span
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.resource_ownership import is_proxy_admin
from litellm.repositories.pass_through_object_owner_repository import (
    Owner,
    PassThroughObject,
    PassThroughObjectOwnerRepository,
)
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth, hash_token

OWNER_RETENTION: Final = timedelta(days=30)
OWNER_PRUNE_INTERVAL_SECONDS: Final = 3600.0
_QUERY_TIMEOUT_SECONDS: Final = 2.0
_PRUNE_TIMEOUT_SECONDS: Final = 60.0
_RECORD_RETRY_DELAYS_SECONDS: Final = (0.2, 1.0)
_RECHECK_AFTER_SECONDS: Final = 600
_MAX_REMEMBERED_CHECKS: Final = 10_000
_MAX_OBJECT_ID_LENGTH: Final = 256
_LOGGED_ID_LENGTH: Final = 12
_STORED_KEY_HASH: Final = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class JobRoute:
    """A provider's jobs: a POST to a path ending in one of ``created_at`` makes one and its reply names it in
    ``reply_id``. Any path that holds ``used_under`` uses the job named by the segment after it."""

    route_prefixes: tuple[str, ...]
    provider: str
    kind: str
    created_at: tuple[tuple[str, ...], ...]
    reply_id: str
    used_under: tuple[str, ...]


_ANY_PATH: Final[tuple[str, ...]] = ()

JOB_ROUTES: Final = (
    JobRoute(
        route_prefixes=("/fal_ai/",),
        provider="fal_ai",
        kind="job",
        created_at=(_ANY_PATH,),
        reply_id="request_id",
        used_under=("requests",),
    ),
    JobRoute(
        route_prefixes=("/assemblyai/", "/eu.assemblyai/"),
        provider="assemblyai",
        kind="transcript",
        created_at=(("v2", "transcript"),),
        reply_id="id",
        used_under=("v2", "transcript"),
    ),
    JobRoute(
        route_prefixes=("/tinyfish/",),
        provider="tinyfish",
        kind="run",
        created_at=(("v1", "automation", "run"), ("v1", "automation", "run-async")),
        reply_id="run_id",
        used_under=("v1", "runs"),
    ),
    JobRoute(
        route_prefixes=("/anthropic/",),
        provider="anthropic",
        kind="message_batch",
        created_at=(("v1", "messages", "batches"),),
        reply_id="id",
        used_under=("v1", "messages", "batches"),
    ),
)


def job_route(route: str) -> JobRoute | None:
    return next((row for row in JOB_ROUTES if route.startswith(row.route_prefixes)), None)


def _segments(url: httpx.URL) -> tuple[str, ...]:
    return tuple(segment for segment in posixpath.normpath(url.path).split("/") if segment)


def _object(row: JobRoute, url: httpx.URL, object_id: object) -> PassThroughObject | None:
    if not isinstance(object_id, str) or not 0 < len(object_id) <= _MAX_OBJECT_ID_LENGTH:
        return None
    account: Final = str(httpx.URL(scheme=url.scheme, host=url.host, port=url.port))
    return PassThroughObject(provider=row.provider, provider_account=account, kind=row.kind, object_id=object_id)


def used_object(row: JobRoute, url: httpx.URL) -> PassThroughObject | None:
    segments: Final = _segments(url)
    width: Final = len(row.used_under)
    ids: Final = (
        segments[start + width]
        for start in range(len(segments) - width)
        if segments[start : start + width] == row.used_under
    )
    return _object(row, url, next(ids, None))


def created_object(
    row: JobRoute, method: str, url: httpx.URL, status_code: int, reply: object
) -> PassThroughObject | None:
    if method != "POST" or not 200 <= status_code < 300 or used_object(row, url) is not None:
        return None
    segments: Final = _segments(url)
    if not any(segments[max(len(segments) - len(ending), 0) :] == ending for ending in row.created_at):
        return None
    fields: Final = as_str_mapping(reply)
    return None if fields is None else _object(row, url, fields.get(row.reply_id))


@dataclass(frozen=True, slots=True)
class Nobody:
    pass


@dataclass(frozen=True, slots=True)
class Unread:
    pass


Recorded: TypeAlias = Owner | Nobody | Unread


class Verdict(Enum):
    OWN = "own"
    ANOTHER_CALLERS = "another_callers"
    UNKNOWN = "unknown"


def may_touch(caller: Owner, recorded: Recorded) -> Verdict:
    match recorded:
        case Nobody() | Unread():
            return Verdict.UNKNOWN
        case Owner():
            shared: Final = (
                (caller.user_id, recorded.user_id),
                (caller.team_id, recorded.team_id),
                (caller.key_hash, recorded.key_hash),
            )
            return Verdict.OWN if any(mine and mine == theirs for mine, theirs in shared) else Verdict.ANOTHER_CALLERS


def _key_hash(caller: UserAPIKeyAuth) -> str | None:
    key: Final = caller.token or caller.api_key
    if not key:
        return None
    from_key_table: Final = not caller.authenticated_by_custom_auth and (
        caller.via_virtual_key or caller.token not in (None, caller.api_key) or caller.jwt_claims is not None
    )
    return key if from_key_table and _STORED_KEY_HASH.fullmatch(key) else hash_token(key)


def owner_of(caller: UserAPIKeyAuth) -> Owner:
    return Owner(
        user_id=caller.authenticated_user_id or None,
        team_id=None if caller.team_id == UI_SESSION_TOKEN_TEAM_ID else caller.team_id or None,
        key_hash=_key_hash(caller),
    )


def _shortened(value: str) -> str:
    return f"{value[: min(_LOGGED_ID_LENGTH, len(value) // 2)]}..."


def _proxy_repository() -> PassThroughObjectOwnerRepository | None:
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # runtime global, set after load

    return None if prisma_client is None else PassThroughObjectOwnerRepository(prisma_client)


@dataclass(frozen=True, slots=True)
class PassThroughOwnership:
    repository: Callable[[], PassThroughObjectOwnerRepository | None] = _proxy_repository
    enqueue: Callable[[Coroutine[object, None, None]], None] = GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    checked: InMemoryCache = field(
        default_factory=lambda: InMemoryCache(
            max_size_in_memory=_MAX_REMEMBERED_CHECKS, default_ttl=_RECHECK_AFTER_SECONDS
        )
    )

    def on_request(self, route: str, url: httpx.URL, caller: UserAPIKeyAuth) -> None:
        row: Final = job_route(route)
        used: Final = None if row is None else used_object(row, url)
        if used is None or is_proxy_admin(caller) or (repository := self.repository()) is None:
            return
        identity: Final = owner_of(caller)
        check: Final = repr((used, identity))
        if self.checked.get_cache(check) is not None:  # pyright: ignore[reportUnknownMemberType]  # InMemoryCache is untyped
            return
        self.checked.set_cache(check, True)  # pyright: ignore[reportUnknownMemberType]  # InMemoryCache is untyped
        self.enqueue(self._log_another_callers_use(repository, used, identity, check))

    def on_reply(
        self, route: str, method: str, url: httpx.URL, status_code: int, reply: object, caller: UserAPIKeyAuth
    ) -> None:
        row: Final = job_route(route)
        created: Final = None if row is None else created_object(row, method, url, status_code, reply)
        if created is None:
            return
        owner: Final = owner_of(caller)
        if self.repository() is None or not (owner.user_id or owner.team_id or owner.key_hash):
            return
        self.enqueue(
            self._write(
                lambda owners: owners.record_first(created, owner),
                f"record who created {created.provider} {created.kind} {_shortened(created.object_id)!r}",
                retry_delays=_RECORD_RETRY_DELAYS_SECONDS,
            )
        )

    async def key_regenerated(self, previous_key_hash: str, new_key_hash: str) -> None:
        await self._write(
            lambda owners: owners.move_key(previous_key_hash, new_key_hash),
            "move pass-through job owners to a new key",
        )

    async def prune(self) -> None:
        with background_job_span("prune_pass_through_object_owners"):
            await self._write(
                lambda owners: owners.delete_created_before(datetime.now(timezone.utc) - OWNER_RETENTION),
                "delete old pass-through job owners",
                timeout=_PRUNE_TIMEOUT_SECONDS,
            )

    async def _write(
        self,
        query: Callable[[PassThroughObjectOwnerRepository], Awaitable[None]],
        action: str,
        timeout: float = _QUERY_TIMEOUT_SECONDS,
        retry_delays: tuple[float, ...] = (),
    ) -> None:
        repository: Final = self.repository()
        if repository is None:
            return
        for delay in (*retry_delays, None):
            try:
                return await asyncio.wait_for(query(repository), timeout=timeout)
            except Exception as e:  # noqa: BLE001  # a missing owner row must never fail the caller's work
                if delay is None:
                    verbose_proxy_logger.warning("Could not %s: %s: %s", action, type(e).__name__, e)
                else:
                    await self.sleep(delay)

    async def _log_another_callers_use(
        self, repository: PassThroughObjectOwnerRepository, used: PassThroughObject, caller: Owner, check: str
    ) -> None:
        recorded: Final = await self._recorded(repository, used)
        if isinstance(recorded, Unread):
            self.checked.delete_cache(check)
        if may_touch(caller, recorded) is Verdict.ANOTHER_CALLERS:
            verbose_proxy_logger.warning(
                "Pass-through %s %s %r was created by a different user, team, and key than this request's (key hash %s)",
                used.provider,
                used.kind,
                _shortened(used.object_id),
                None if caller.key_hash is None else _shortened(caller.key_hash),
            )

    async def _recorded(self, repository: PassThroughObjectOwnerRepository, used: PassThroughObject) -> Recorded:
        try:
            owner: Final = await asyncio.wait_for(repository.find_owner(used), timeout=_QUERY_TIMEOUT_SECONDS)
        except Exception as e:  # noqa: BLE001  # an unread owner only skips a log line
            verbose_proxy_logger.debug("Could not read who created a pass-through job: %s", e)
            return Unread()
        return Nobody() if owner is None else owner


pass_through_ownership: Final = PassThroughOwnership()
