from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Final, TypeAlias, TypeVar

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_endpoints.agent_snapshot import (
    HistoryKeyUnavailable,
    UnreadableRevision,
)
from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.identity_store import evict_cached_bindings
from litellm.proxy.common_utils.cache_invalidation_pubsub import evict_and_broadcast
from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.management_helpers.access_group_team_sync import invalidate_access_group_caches
from litellm.proxy.utils import PrismaClient
from litellm.repositories.base_repository import is_unique_violation
from litellm.repositories.table_repositories import AgentsRepository
from litellm.types.agents import AgentResponse

if TYPE_CHECKING:
    from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
    from litellm.proxy.db.prisma_client import PrismaTransaction

T = TypeVar("T")
BindingKeys: TypeAlias = tuple[tuple[str, str, str], ...]

_LOCK_TIMEOUT_MS: Final = 3_000
_STATEMENT_TIMEOUT_MS: Final = 10_000
_TRANSACTION_TIMEOUT: Final = timedelta(seconds=15)
_DEADLINE_SECONDS: Final = 20
_UNIQUE_VIOLATION: Final = "23505"
_BAD_VALUE_STATES: Final = ("22", "23")  # data exceptions and broken constraints


@dataclass(frozen=True, slots=True)
class Saved:
    """One agent change. Call ``publish`` once its transaction has committed."""

    agent_id: str
    row: AgentResponse | Mapping[str, object] = field(repr=False)
    stale_bindings: BindingKeys = ()
    detached_groups: tuple[str, ...] = ()

    async def publish(
        self, client: PrismaClient, registry: AgentRegistry, *, team_cache_keys: tuple[str, ...] = ()
    ) -> None:
        from litellm.proxy.proxy_server import user_api_key_cache

        if self.detached_groups:
            await _attempt("access group eviction", invalidate_access_group_caches(self.detached_groups))
        if isinstance(self.row, AgentResponse):
            await _attempt("config sync", publish_config_change_for_object_type(AgentsRepository.table_name))
        await _attempt("identity eviction", evict_cached_bindings(user_api_key_cache, self.stale_bindings))
        if team_cache_keys:
            await _attempt("team eviction", evict_and_broadcast(team_cache_keys, user_api_key_cache))
        committed: Final = self.row if isinstance(self.row, AgentResponse) else None
        await _attempt("registry refresh", registry.apply_committed_agent(client, self.agent_id, committed))


async def _attempt(step: str, effect: Awaitable[object]) -> None:
    try:
        await effect
    except Exception as exc:  # noqa: BLE001  # the change is already committed, and periodic syncs repair a missed step
        verbose_proxy_logger.warning("Agent change %s failed: %s", step, type(exc).__name__)


class _RollBack(Exception):
    def __init__(self, refusal: Refused) -> None:
        super().__init__(refusal.code)
        self.refusal: Final = refusal


def _refusal_for(error: Exception) -> Refused | None:
    """The refusal for a failure this module expects. None for a bug, which has to surface as one."""
    if isinstance(error, _RollBack):
        return error.refusal
    if isinstance(error, HistoryKeyUnavailable):
        return Refused("history_key_unavailable", "History encryption key is unavailable.")
    if isinstance(error, UnreadableRevision):
        return Refused("unreadable_version", "Stored revision cannot be read.")
    if is_contention(error):
        return Refused("retry_transaction", "Another change holds this agent. Try again.")
    if is_unique_violation(error) or PrismaDBExceptionHandler.postgres_sqlstate(error) == _UNIQUE_VIOLATION:
        return Refused("name_conflict", "An agent with this name or ID already exists.")
    if is_outage(error):
        verbose_proxy_logger.warning("Agent change transaction failed: %s", type(error).__name__)
        return Refused("store_unavailable", "The database is unavailable. Try again.")
    return None


def is_contention(error: Exception) -> bool:
    return PrismaDBExceptionHandler.is_deadlock_error(error) or PrismaDBExceptionHandler.is_lock_timeout_error(error)


def _is_bad_value(error: Exception) -> bool:
    """The database works but rejected what it was sent, such as a number too large for its column."""
    state: Final = PrismaDBExceptionHandler.postgres_sqlstate(error)
    if state is not None:
        return state[:2] in _BAD_VALUE_STATES
    return PrismaDBExceptionHandler.is_prisma_data_error(
        error
    ) and not PrismaDBExceptionHandler.is_database_service_unavailable_error(error)


def is_outage(error: Exception) -> bool:
    return (
        isinstance(error, asyncio.TimeoutError)
        or PrismaDBExceptionHandler.is_database_infrastructure_error(error)
        or (PrismaDBExceptionHandler.is_prisma_error(error) and not _is_bad_value(error))
    )


async def transaction(client: PrismaClient, work: Callable[[PrismaTransaction], Awaitable[T | Refused]]) -> T | Refused:
    """Run ``work`` on the primary. Nothing it wrote is kept when it returns a refusal or fails."""

    async def run() -> T:
        async with client.writer_db.tx(timeout=_TRANSACTION_TIMEOUT) as tx:
            await tx.execute_raw(f"SET LOCAL lock_timeout = '{_LOCK_TIMEOUT_MS}ms'")
            await tx.execute_raw(f"SET LOCAL statement_timeout = '{_STATEMENT_TIMEOUT_MS}ms'")
            result: Final = await work(tx)
            if isinstance(result, Refused):
                raise _RollBack(result)
            return result

    try:
        return await asyncio.wait_for(run(), timeout=_DEADLINE_SECONDS)
    except Exception as exc:  # noqa: BLE001  # re-raised below unless it is an expected failure
        refusal: Final = _refusal_for(exc)
        if refusal is None:
            raise
        return refusal
