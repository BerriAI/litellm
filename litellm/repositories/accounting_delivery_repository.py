import json
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import timedelta
from itertools import chain
from types import MappingProxyType
from typing import Final, Generic, NamedTuple, TypeVar

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import Never, TypeAliasType

from litellm.repositories import rows as database_rows
from litellm.repositories import transactions as database_transactions
from litellm.repositories.transactions import QueryTransaction as LedgerTransaction


class _Delivery(BaseModel):
    model_config = ConfigDict(frozen=True)

    delivery_id: str
    attempts: int


class _ClaimedDelivery(_Delivery):
    accounting_payload: str


@dataclass(frozen=True, slots=True)
class DeliveryProjection:
    row: Mapping[str, object]


_Applied = TypeVar("_Applied")
_Committed = TypeVar("_Committed", covariant=True)


@dataclass(frozen=True, slots=True)
class DeliveryBatchResult(Generic[_Committed]):
    applied: int = 0
    failed: int = 0
    deferred: int = 0
    parked: tuple[str, ...] = ()
    error: str | None = None
    committed: tuple[_Committed, ...] = ()


class DeliveryBacklog(BaseModel):
    model_config = ConfigDict(frozen=True)

    pending_count: int
    parked_count: int
    oldest_pending_seconds: float


class DeliveryStorage(BaseModel):
    model_config = ConfigDict(frozen=True)

    batch_count: int
    table_bytes: int


_DELIVERIES: Final = TypeAdapter(tuple[_Delivery, ...])
_CLAIMED: Final = TypeAdapter(tuple[_ClaimedDelivery, ...])
_PAYLOAD: Final = TypeAdapter(dict[str, object])
_LOCKS_TAKEN: Final = TypeAdapter(tuple[dict[str, str], ...])
_CONTENDED_GROUP_LIMIT: Final = 2
_SPLIT_SECONDS: Final = 5.0
_LOCK_MARGIN_SECONDS: Final = 15.0
_HARD_STOP_MARGIN_SECONDS: Final = 5.0
_SHORTEST_TRANSACTION_SECONDS: Final = 1.0
_SPLIT_LIMIT_REACHED: Final = "SplitLimitReached"
_LOCK_TIMEOUT: Final = "LockTimeout"
_STATEMENT_TIMEOUT: Final = "StatementTimeout"
_DRAIN_SLOTS_BUSY: Final = "DrainSlotsBusy"


class DrainLock(NamedTuple):
    """The holder a repository drains as, and how long its lock on the drain lasts when it is never released."""

    holder: str
    expiry: timedelta


_Claim = TypeAliasType("_Claim", tuple[_Delivery, DeliveryProjection])
_Claimer = TypeAliasType(
    "_Claimer", Callable[[LedgerTransaction], Awaitable[tuple[tuple[_Claim, ...], tuple[str, ...]]]]
)
_Apply = TypeAliasType(
    "_Apply",
    Callable[[LedgerTransaction, tuple[DeliveryProjection, ...]], Awaitable[_Applied]],
    type_params=(_Applied,),
)
LockGroup = TypeAliasType("LockGroup", Callable[[DeliveryProjection], tuple[str, ...]])


class GroupLockTimeout(Exception):
    """A lock timeout on a lock group's own lock, which Postgres reports with the same code as one on a row."""

    def __init__(self, group: str) -> None:
        super().__init__(group)
        self.group: Final = group


def _decoded(delivery: _ClaimedDelivery) -> DeliveryProjection | None:
    try:
        return DeliveryProjection(_PAYLOAD.validate_json(delivery.accounting_payload))
    except ValueError:
        return None


def _is_lock_timeout(error: Exception) -> bool:
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    return isinstance(error, GroupLockTimeout) or PrismaDBExceptionHandler.is_lock_timeout_error(error)


def _error_label(error: Exception) -> str:
    if _is_lock_timeout(error):
        return _LOCK_TIMEOUT
    if isinstance(error, database_transactions.QueryFailure):
        if error.sqlstate == "57014" or error.statement_timed_out:
            return _STATEMENT_TIMEOUT
        if error.transaction_expired:
            return "TransactionExpiredError"
    return _STATEMENT_TIMEOUT if "due to statement timeout" in str(error) else type(error).__name__


def _snapshot(deliveries: Iterable[_Delivery]) -> str:
    return json.dumps([{"delivery_id": row.delivery_id, "attempts": row.attempts} for row in deliveries])


def _one_lock_group(delivery: DeliveryProjection) -> tuple[str, ...]:
    return ()


def _lock_groups(claimed: tuple[_Claim, ...], lock_group: LockGroup) -> tuple[tuple[_Claim, ...], ...]:
    keyed: Final = tuple((lock_group(projection), (row, projection)) for row, projection in claimed)
    return tuple(
        tuple(claim for key, claim in keyed if key == group) for group in dict.fromkeys(key for key, _ in keyed)
    )


def _combined(results: tuple[DeliveryBatchResult[_Applied], ...]) -> DeliveryBatchResult[_Applied]:
    return DeliveryBatchResult(
        applied=sum(result.applied for result in results),
        failed=sum(result.failed for result in results),
        deferred=sum(result.deferred for result in results),
        parked=tuple(chain.from_iterable(result.parked for result in results)),
        error=next((result.error for result in results if result.error), None),
        committed=tuple(chain.from_iterable(result.committed for result in results)),
    )


async def _apply(
    transaction: LedgerTransaction, claimed: tuple[_Claim, ...], apply: _Apply[_Applied]
) -> tuple[_Applied]:
    applied: Final = await apply(transaction, tuple(projection for _, projection in claimed))
    await database_rows.SpendLogDeliveryRowsRepository(transaction).mark_applied(
        tuple((row.delivery_id for row, _ in claimed))
    )
    return (applied,)


class AccountingDeliveryRepository:
    def __init__(
        self,
        database: object,
        clock: Callable[[], float] = time.monotonic,
        drain_lock: DrainLock | None = None,
        transaction_timeout: timedelta = timedelta(seconds=60),
        drain_deadline: float | None = None,
    ) -> None:
        if transaction_timeout <= timedelta(0):
            raise ValueError("Accounting delivery transaction timeout must be positive")
        self._database = database
        self._clock = clock
        self._drain_lock = drain_lock
        self._holds_drain_lock: bool | None = None
        self._lock_taken_at: str | None = None
        self._transaction_timeout = transaction_timeout
        self._drain_deadline = drain_deadline
        self._lock_ends: float | None = None

    def _split_deadline(self) -> float:
        """When a failed batch stops being split, which is never later than the flush's own deadline on this
        repository's clock, so a split does not keep opening transactions after the drain lock may have expired."""
        split: Final = self._clock() + _SPLIT_SECONDS
        return split if self._drain_deadline is None else min(split, self._drain_deadline)

    def _transaction(self, timeout: timedelta | None = None) -> AbstractAsyncContextManager[LedgerTransaction]:
        duration: Final = self._transaction_timeout if timeout is None else timeout
        return database_transactions.transaction(
            self._database,
            timeout_ms=math.ceil(duration.total_seconds() * 1000),
            statement_timeout_ms=None if timeout is None else math.ceil(timeout.total_seconds()) * 1000,
        )

    def _ledger_timeout(self) -> timedelta | None:
        """How long a transaction that applies deliveries may run, which ends it a margin before this flush's drain
        lock expires so that it rolls back whole instead of committing while another pod drains. None once that
        margin has been reached, when no further transaction may start."""
        if self._lock_ends is None:
            return self._transaction_timeout
        left: Final = self._lock_ends - _LOCK_MARGIN_SECONDS - self._clock()
        return min(self._transaction_timeout, timedelta(seconds=left)) if left > 0 else None

    def _bookkeeping_timeout(self) -> timedelta:
        """How long a transaction that records a failed batch's outcome may hold its delivery rows, which ends by the
        time the flush is cancelled, a margin before its drain lock expires, so the next pod to drain does not find
        them locked."""
        if self._lock_ends is None:
            return self._transaction_timeout
        left: Final = max(self._lock_ends - _HARD_STOP_MARGIN_SECONDS - self._clock(), _SHORTEST_TRANSACTION_SECONDS)
        return min(self._transaction_timeout, timedelta(seconds=left))

    async def _drains(self) -> bool:
        """Takes the drain lock for this repository's flush unless an unexpired one exists, this pod's own included.
        The lock is never extended, so a holder that dies or hangs stops blocking other pods once it expires. It is
        taken in its own transaction so the lock row is never locked for as long as a drain runs."""
        if self._drain_lock is None:
            return True
        if self._holds_drain_lock is None:
            self._lock_ends = self._clock() + self._drain_lock.expiry.total_seconds()
            async with self._transaction() as transaction:
                taken: Final = _LOCKS_TAKEN.validate_python(
                    await database_rows.CronJobRowsRepository(transaction).acquire_drain_lock(
                        self._drain_lock.holder, self._drain_lock.expiry.total_seconds()
                    )
                )
                self._lock_taken_at = taken[0]["taken_at"] if taken else None
                self._holds_drain_lock = bool(taken)
        return self._holds_drain_lock

    async def release_drain_lock(self) -> None:
        """Ends the lock this flush took, so the next pod to drain does not wait for it to expire."""
        if self._drain_lock is None or not self._holds_drain_lock:
            return
        self._holds_drain_lock = None
        async with self._transaction() as transaction:
            await database_rows.CronJobRowsRepository(transaction).release_drain_lock(
                self._drain_lock.holder, self._lock_taken_at
            )

    async def backlog(self) -> DeliveryBacklog:
        async with self._transaction() as transaction:
            return DeliveryBacklog.model_validate(
                (await database_rows.SpendLogDeliveryRowsRepository(transaction).backlog())[0]
            )

    async def storage(self) -> DeliveryStorage:
        async with self._transaction() as transaction:
            return DeliveryStorage.model_validate(
                (await database_rows.SpendLogDeliveryRowsRepository(transaction).storage())[0]
            )

    async def cleanup_applied(self, *, retention_days: int = 1, batch_size: int = 1000) -> int:
        if retention_days < 1 or batch_size < 1:
            raise ValueError("Delivery retention and cleanup batch size must be positive")
        async with self._transaction() as transaction:
            return await database_rows.SpendLogDeliveryRowsRepository(transaction).cleanup_applied(
                retention_days, batch_size
            )

    async def apply_pending(
        self,
        apply: _Apply[_Applied],
        *,
        batch_size: int = 100,
        max_attempts: int = 3,
        retry_only: bool | None = None,
        lock_group: LockGroup = _one_lock_group,
        retry_batch_size: int = 1,
    ) -> DeliveryBatchResult[_Applied]:
        if batch_size < 1 or max_attempts < 1 or retry_batch_size < 1:
            raise ValueError("Delivery batch size and maximum attempts must be positive")

        async def claim(transaction: LedgerTransaction) -> tuple[tuple[_Claim, ...], tuple[str, ...]]:
            retries: Final = (
                _CLAIMED.validate_python(
                    await database_rows.SpendLogDeliveryRowsRepository(transaction).claim_retries(retry_batch_size)
                )
                if retry_only is not False
                else ()
            )
            rows: Final = retries or (
                _CLAIMED.validate_python(
                    await database_rows.SpendLogDeliveryRowsRepository(transaction).claim_fresh(batch_size)
                )
                if retry_only is not True
                else ()
            )
            decoded: Final = tuple((row, _decoded(row)) for row in rows)
            undecodable: Final = tuple(row.delivery_id for row, projection in decoded if projection is None)
            if undecodable:
                await database_rows.SpendLogDeliveryRowsRepository(transaction).park_undecodable(undecodable)
            return tuple((row, projection) for row, projection in decoded if projection is not None), undecodable

        return await self._apply_claimed(claim, apply, max_attempts, lock_group) or DeliveryBatchResult()

    async def _apply_claimed(
        self,
        claim: _Claimer,
        apply: _Apply[_Applied],
        max_attempts: int,
        lock_group: LockGroup,
    ) -> DeliveryBatchResult[_Applied] | None:
        claimed: tuple[_Claim, ...] = ()  # rebind-ok: preserve claims for retry accounting after rollback
        if not await self._drains():
            return None
        timeout: Final = self._ledger_timeout()
        if timeout is None:
            return None
        try:
            async with self._transaction(timeout) as transaction:
                claimed, parked = await claim(transaction)  # rebind-ok: retain claimed identities after rollback
                committed: Final = await _apply(transaction, claimed, apply) if claimed else ()
            return DeliveryBatchResult(applied=len(claimed), parked=parked, committed=committed)
        except Exception as error:  # noqa: BLE001  # roll back all destinations before recording a retry
            if not claimed:
                raise
            groups: Final = _lock_groups(claimed, lock_group) if _is_lock_timeout(error) else ()
            if len(groups) > 1:
                split: Final = self._apply_groups(groups, apply, max_attempts, lock_group, error)
                return _combined(tuple([result async for result in split]))
            if _is_lock_timeout(error):
                return await self._defer(claimed, error)
            return await self._record_failure(tuple(row for row, _ in claimed), error, max_attempts)

    async def _apply_groups(
        self,
        groups: tuple[tuple[_Claim, ...], ...],
        apply: _Apply[_Applied],
        max_attempts: int,
        lock_group: LockGroup,
        error: Exception,
    ) -> AsyncIterator[DeliveryBatchResult[_Applied]]:
        """Groups that need the lock that just timed out step aside without waiting on it again and count as the
        first held group, so a split waits on no more locks than one that tried them again."""
        held: Final = error.group if isinstance(error, GroupLockTimeout) else None
        timed_out: Final = tuple(group for group in groups if held in lock_group(group[0][1]))
        for aside in timed_out:
            yield await self._defer(aside, error)
        deadline: Final = self._split_deadline()
        waiting: Final = tuple(group for group in groups if held not in lock_group(group[0][1]))
        contended = int(bool(timed_out))  # rebind-ok: each held group costs the remaining ones another lock wait
        for index, group in enumerate(waiting):
            if contended >= _CONTENDED_GROUP_LIMIT or self._clock() >= deadline:
                yield DeliveryBatchResult(deferred=len(group), error=_SPLIT_LIMIT_REACHED)
                continue
            result = await self._apply_group(group, apply, max_attempts, lock_group)
            if result is None:
                yield DeliveryBatchResult(deferred=sum(len(rest) for rest in waiting[index:]), error=_DRAIN_SLOTS_BUSY)
                return
            contended += int(result.deferred > 0)
            yield result

    async def _apply_group(
        self, group: tuple[_Claim, ...], apply: _Apply[_Applied], max_attempts: int, lock_group: LockGroup
    ) -> DeliveryBatchResult[_Applied] | None:
        projections: Final = MappingProxyType({row.delivery_id: projection for row, projection in group})

        async def reclaim(transaction: LedgerTransaction) -> tuple[tuple[_Claim, ...], tuple[str, ...]]:
            rows: Final = _DELIVERIES.validate_python(
                await database_rows.SpendLogDeliveryRowsRepository(transaction).reclaim_deliveries(
                    _snapshot((row for row, _ in group))
                )
            )
            return tuple((row, projections[row.delivery_id]) for row in rows), ()

        try:
            return await self._apply_claimed(reclaim, apply, max_attempts, lock_group)
        except Exception as error:  # noqa: BLE001  # earlier groups committed and still need their cache refresh
            return DeliveryBatchResult(deferred=len(group), error=_error_label(error))

    async def _defer(self, claimed: tuple[_Claim, ...], error: Exception) -> DeliveryBatchResult[Never]:
        timeout: Final = self._bookkeeping_timeout()
        async with self._transaction(timeout) as transaction:
            await database_rows.SpendLogDeliveryRowsRepository(transaction).defer_deliveries(
                _snapshot((row for row, _ in claimed)), _error_label(error)
            )
        return DeliveryBatchResult(deferred=len(claimed), error=_error_label(error))

    async def _record_failure(
        self, claimed: tuple[_Delivery, ...], error: Exception, max_attempts: int
    ) -> DeliveryBatchResult[Never]:
        """Charges every delivery of the failed batch an attempt and parks each one that has used up its attempts,
        whatever failed, since a batch is retried whole and nothing tells which of its deliveries failed it."""
        timeout: Final = self._bookkeeping_timeout()
        async with self._transaction(timeout) as transaction:
            updated: Final = _DELIVERIES.validate_python(
                await database_rows.SpendLogDeliveryRowsRepository(transaction).record_failure(
                    _snapshot(claimed), _error_label(error), max_attempts
                )
            )
        return DeliveryBatchResult(
            failed=len(claimed),
            parked=tuple(row.delivery_id for row in updated if row.attempts >= max_attempts),
            error=_error_label(error),
        )
