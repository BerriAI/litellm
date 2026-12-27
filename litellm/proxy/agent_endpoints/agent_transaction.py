from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Final, TypeVar

from litellm._logging import verbose_proxy_logger
from litellm.proxy.agent_endpoints.change_refusal import HistoryKeyUnavailable, Refused, UnreadableRevision
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.utils import PrismaClient
from litellm.repositories import transactions
from litellm.repositories.base_repository import is_unique_violation

T = TypeVar("T")

_LOCK_TIMEOUT_MS: Final = 3_000
_STATEMENT_TIMEOUT_MS: Final = 10_000
_MAX_WAIT_MS: Final = 10_000
_TRANSACTION_TIMEOUT_MS: Final = 15_000
_DEADLINE_SECONDS: Final = 20
# A waiting save holds a connection, and chat needs the rest of the pool.
_SLOTS: Final = asyncio.Semaphore(4)
_UNIQUE_VIOLATION: Final = "23505"
_DEADLOCK_DETECTED: Final = "40P01"
_LOCK_NOT_AVAILABLE: Final = "55P03"
_CONTENTION_STATES: Final = (_DEADLOCK_DETECTED, _LOCK_NOT_AVAILABLE)
# SQLSTATE classes: connection, out of resources, server shutdown or statement timeout, system error. 25006: read-only
_OUTAGE_STATES: Final = ("08", "53", "57", "58", "25006")
_OUTAGE_CODES: Final = ("P1001", "P2024")  # Prisma: cannot reach the server, no free pooled connection
_AGENT_KEY: Final = re.compile(r"[^(]*\((?:agent_id|agent_name)\)=\(")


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
    if _is_contention(error):
        return Refused("retry_transaction", "Another change holds this agent. Try again.")
    if is_unique_violation(error) or PrismaDBExceptionHandler.postgres_sqlstate(error) == _UNIQUE_VIOLATION:
        taken: Final = Refused("name_conflict", "An agent with this name or ID already exists.")
        return taken if _is_agent_key(error) else None
    if is_outage(error):
        verbose_proxy_logger.warning("Agent change transaction failed: %s", type(error).__name__)
        return Refused("store_unavailable", "The database is unavailable. Try again.")
    return None


def _is_contention(error: Exception) -> bool:
    state: Final = PrismaDBExceptionHandler.postgres_sqlstate(error)
    if state is not None:
        return state in _CONTENTION_STATES
    return PrismaDBExceptionHandler.is_deadlock_error(error) or PrismaDBExceptionHandler.is_lock_timeout_error(error)


def _is_agent_key(error: Exception) -> bool:
    """Whether a duplicate key is an agent's name or ID. Prisma reports the columns and never the table."""
    if isinstance(error, transactions.QueryFailure):
        return error.constraint in {"LiteLLM_AgentsTable_pkey", "LiteLLM_AgentsTable_agent_name_key"}
    match getattr(error, "meta", None):
        case {"target": ["agent_id" | "agent_name"]}:
            return True
        case {"message": str(message)}:
            return _AGENT_KEY.match(message) is not None
        case _:
            return False


def is_outage(error: Exception) -> bool:
    """Whether the database could not serve the request. What this does not name is raised as a bug."""
    state: Final = PrismaDBExceptionHandler.postgres_sqlstate(error)
    if state is not None:
        return state.startswith(_OUTAGE_STATES)
    if isinstance(error, transactions.QueryFailure):
        return error.unavailable or error.transaction_expired
    return (
        isinstance(error, asyncio.TimeoutError)
        or PrismaDBExceptionHandler.is_database_infrastructure_error(error)
        or PrismaDBExceptionHandler.is_prisma_engine_internal_error(error)  # a connection cut mid-transaction
        or getattr(error, "code", None) in _OUTAGE_CODES
    )


async def transaction(
    client: PrismaClient, work: Callable[[transactions.QueryTransaction], Awaitable[T | Refused]]
) -> T | Refused:
    """Run ``work`` on the primary. Nothing it wrote is kept when it returns a refusal or fails."""
    work_done: Final = asyncio.Event()

    async def run() -> T:
        async with (
            _SLOTS,
            transactions.transaction(
                client,
                max_wait_ms=_MAX_WAIT_MS,
                timeout_ms=_TRANSACTION_TIMEOUT_MS,
                lock_timeout_ms=_LOCK_TIMEOUT_MS,
                statement_timeout_ms=_STATEMENT_TIMEOUT_MS,
            ) as tx,
        ):
            result: Final = await work(tx)
            if isinstance(result, Refused):
                raise _RollBack(result)
            work_done.set()
            return result

    saving: Final = asyncio.create_task(run())
    try:
        await asyncio.wait((saving,), timeout=_DEADLINE_SECONDS)
        # Past this point only the commit is left. Giving up on it would report a stored save as failed.
        if not saving.done() and not work_done.is_set():
            saving.cancel()
            await asyncio.wait((saving,))
            raise asyncio.TimeoutError
        return await saving
    except Exception as exc:  # noqa: BLE001  # re-raised below unless it is an expected failure
        refusal: Final = _refusal_for(exc)
        if refusal is None:
            raise
        return refusal
    finally:
        saving.cancel()
