import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from itertools import chain
from types import MappingProxyType, TracebackType
from typing import TYPE_CHECKING, Final, Generic, NamedTuple, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import Never, TypeAliasType

from litellm.repositories.prisma_protocols import TableActions

if TYPE_CHECKING:
    from litellm.proxy.db.db_spend_update_writer import SpendBatchManager


class LedgerTransaction(Protocol):
    @property
    def litellm_dailycustomermemberspend(self) -> TableActions[object]: ...

    @property
    def litellm_customerorganizationtable(self) -> TableActions[object]: ...

    @property
    def litellm_customerteamtable(self) -> TableActions[object]: ...

    @property
    def litellm_customermembertable(self) -> TableActions[object]: ...

    @property
    def litellm_dailyguardrailusageunits(self) -> TableActions[object]: ...

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...

    async def execute_raw(self, query: str, *args: object) -> int: ...

    def batch_(self) -> "SpendBatchManager": ...


class _TransactionManager(Protocol):
    async def __aenter__(self) -> LedgerTransaction: ...

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, exc_tb: TracebackType | None
    ) -> None: ...


class LedgerDatabase(Protocol):
    def tx(self, *, timeout: timedelta) -> _TransactionManager: ...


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
_TAKE_DRAIN_LOCK: Final = """INSERT INTO "LiteLLM_CronJob" AS lease (cronjob_id, pod_id, status, last_updated, ttl)
VALUES ('accounting_delivery', $1, 'ACTIVE', (NOW() AT TIME ZONE 'UTC'),
    (NOW() AT TIME ZONE 'UTC') + make_interval(secs => $2::double precision))
ON CONFLICT (cronjob_id) DO UPDATE
SET pod_id = EXCLUDED.pod_id, status = EXCLUDED.status, last_updated = EXCLUDED.last_updated, ttl = EXCLUDED.ttl
WHERE lease.ttl <= (NOW() AT TIME ZONE 'UTC')
RETURNING lease.last_updated::text AS taken_at"""
_RELEASE_DRAIN_LOCK: Final = """UPDATE "LiteLLM_CronJob" SET ttl = (NOW() AT TIME ZONE 'UTC')
WHERE cronjob_id = 'accounting_delivery' AND pod_id = $1 AND last_updated::text = $2"""
_CLAIM_RETRY: Final = """SELECT delivery_id, attempts, accounting_payload::text AS accounting_payload
FROM "LiteLLM_SpendLogDelivery"
WHERE state = 'pending' AND attempts > 0 AND next_attempt_at <= (NOW() AT TIME ZONE 'UTC')
ORDER BY next_attempt_at, delivery_id LIMIT $1::integer FOR UPDATE SKIP LOCKED"""
_CLAIM_FRESH: Final = """SELECT delivery_id, attempts, accounting_payload::text AS accounting_payload
FROM "LiteLLM_SpendLogDelivery"
WHERE state = 'pending' AND attempts <= 0 AND next_attempt_at <= (NOW() AT TIME ZONE 'UTC')
ORDER BY next_attempt_at, delivery_id LIMIT $1::integer FOR UPDATE SKIP LOCKED"""
_APPLIED: Final = """UPDATE "LiteLLM_SpendLogDelivery"
SET state = 'applied', applied_at = (NOW() AT TIME ZONE 'UTC'), last_error = NULL
WHERE delivery_id = ANY($1::text[]) AND state = 'pending' """
_FAILED: Final = """WITH failed AS (
    SELECT delivery.delivery_id
    FROM "LiteLLM_SpendLogDelivery" AS delivery
    JOIN jsonb_to_recordset($1::jsonb) AS claimed(delivery_id text, attempts integer)
      ON claimed.delivery_id = delivery.delivery_id AND claimed.attempts = delivery.attempts
    WHERE delivery.state = 'pending'
    ORDER BY delivery.delivery_id
    FOR UPDATE OF delivery
)
UPDATE "LiteLLM_SpendLogDelivery" AS delivery
SET attempts = attempts + 1, last_error = $2,
    next_attempt_at = (NOW() AT TIME ZONE 'UTC') + make_interval(secs => LEAST(300, power(2, LEAST(attempts, 8)) * (0.5 + random()))),
    state = $3::"AccountingDeliveryState"
FROM failed
WHERE delivery.delivery_id = failed.delivery_id
RETURNING delivery.delivery_id, delivery.attempts"""
_BACKLOG: Final = """SELECT COUNT(*) FILTER (WHERE state = 'pending') AS pending_count,
    COUNT(*) FILTER (WHERE state = 'parked') AS parked_count,
    COALESCE(EXTRACT(EPOCH FROM (NOW() AT TIME ZONE 'UTC') - MIN(created_at) FILTER (WHERE state = 'pending')), 0)
        AS oldest_pending_seconds
FROM "LiteLLM_SpendLogDelivery"
WHERE state IN ('pending', 'parked')"""
_STORAGE: Final = """SELECT (SELECT COUNT(*) FROM "LiteLLM_SpendLogDelivery" WHERE is_batch) AS batch_count,
    pg_total_relation_size('"LiteLLM_SpendLogDelivery"') AS table_bytes"""
_UNDECODABLE: Final = """UPDATE "LiteLLM_SpendLogDelivery"
SET state = 'parked', attempts = attempts + 1, last_error = 'UndecodablePayload'
WHERE delivery_id = ANY($1::text[]) AND state = 'pending'"""
_RECLAIM: Final = """SELECT delivery.delivery_id, delivery.attempts
FROM "LiteLLM_SpendLogDelivery" AS delivery
JOIN jsonb_to_recordset($1::jsonb) AS claimed(delivery_id text, attempts integer)
  ON claimed.delivery_id = delivery.delivery_id AND claimed.attempts = delivery.attempts
WHERE delivery.state = 'pending' AND delivery.next_attempt_at <= (NOW() AT TIME ZONE 'UTC')
ORDER BY delivery.delivery_id FOR UPDATE OF delivery SKIP LOCKED"""
_DEFERRED: Final = """WITH deferred AS (
    SELECT delivery.delivery_id
    FROM "LiteLLM_SpendLogDelivery" AS delivery
    JOIN jsonb_to_recordset($1::jsonb) AS claimed(delivery_id text, attempts integer)
      ON claimed.delivery_id = delivery.delivery_id AND claimed.attempts = delivery.attempts
    WHERE delivery.state = 'pending' AND delivery.next_attempt_at <= (NOW() AT TIME ZONE 'UTC')
    ORDER BY delivery.delivery_id
    FOR UPDATE OF delivery SKIP LOCKED
)
UPDATE "LiteLLM_SpendLogDelivery" AS delivery
SET next_attempt_at = (NOW() AT TIME ZONE 'UTC') + make_interval(secs => 10 * (0.5 + random())), last_error = $2
FROM deferred
WHERE delivery.delivery_id = deferred.delivery_id"""
_CONTENDED_GROUP_LIMIT: Final = 2
_SPLIT_SECONDS: Final = 5.0
_LOCK_MARGIN_SECONDS: Final = 5.0
_SHORTEST_TRANSACTION_SECONDS: Final = 1.0
_SPLIT_LIMIT_REACHED: Final = "SplitLimitReached"
_CLAIM_LOST: Final = "ClaimLost"
_LOCK_TIMEOUT: Final = "LockTimeout"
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


@dataclass(frozen=True, slots=True)
class _Halving(Generic[_Applied]):
    apply: _Apply[_Applied]
    max_attempts: int
    lock_group: LockGroup
    deadline: float


def _decoded(delivery: _ClaimedDelivery) -> DeliveryProjection | None:
    try:
        return DeliveryProjection(_PAYLOAD.validate_json(delivery.accounting_payload))
    except ValueError:
        return None


def _is_permanent_failure(error: Exception) -> bool:
    """A delivery whose own data failed fails the same way on every retry, while any other error is the database's
    and clears once it recovers."""
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    if PrismaDBExceptionHandler.is_database_service_unavailable_error(error) or _is_contention(error):
        return False
    return isinstance(error, (ValueError, TypeError, KeyError)) or PrismaDBExceptionHandler.is_rejected_row_error(error)


def _is_lock_timeout(error: Exception) -> bool:
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    return isinstance(error, GroupLockTimeout) or PrismaDBExceptionHandler.is_lock_timeout_error(error)


def _is_unavailable(error: Exception) -> bool:
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    return PrismaDBExceptionHandler.is_database_service_unavailable_error(error)


def _is_database_down(error: Exception) -> bool:
    return _is_unavailable(error) and not _is_contention(error)


def _is_transaction_expired(error: Exception) -> bool:
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    return PrismaDBExceptionHandler.is_transaction_expired_error(error)


def _is_contention(error: Exception) -> bool:
    return _is_lock_timeout(error) or _is_transaction_expired(error)


def _error_label(error: Exception) -> str:
    return _LOCK_TIMEOUT if _is_lock_timeout(error) else type(error).__name__


def _snapshot(deliveries: Iterable[_Delivery]) -> str:
    return json.dumps([{"delivery_id": row.delivery_id, "attempts": row.attempts} for row in deliveries])


def _one_lock_group(delivery: DeliveryProjection) -> tuple[str, ...]:
    return ()


def _lock_groups(claimed: tuple[_Claim, ...], lock_group: LockGroup) -> tuple[tuple[_Claim, ...], ...]:
    keyed: Final = tuple((lock_group(projection), (row, projection)) for row, projection in claimed)
    return tuple(
        tuple(claim for key, claim in keyed if key == group) for group in dict.fromkeys(key for key, _ in keyed)
    )


def _settled(results: Sequence[DeliveryBatchResult[object]]) -> int:
    return sum(result.applied + result.failed + result.deferred for result in results)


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
    await transaction.execute_raw(_APPLIED, tuple(row.delivery_id for row, _ in claimed))
    return (applied,)


class AccountingDeliveryRepository:
    def __init__(
        self,
        database: LedgerDatabase,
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

    def _ledger_timeout(self) -> timedelta:
        """How long a transaction that applies deliveries may run, which ends it a margin before this flush's drain
        lock expires so that it rolls back whole instead of committing while another pod drains."""
        if self._lock_ends is None:
            return self._transaction_timeout
        left: Final = max(self._lock_ends - _LOCK_MARGIN_SECONDS - self._clock(), _SHORTEST_TRANSACTION_SECONDS)
        return min(self._transaction_timeout, timedelta(seconds=left))

    async def _drains(self) -> bool:
        """Takes the drain lock for this repository's flush unless an unexpired one exists, this pod's own included.
        The lock is never extended, so a holder that dies or hangs stops blocking other pods once it expires. It is
        taken in its own transaction so the lock row is never locked for as long as a drain runs."""
        if self._drain_lock is None:
            return True
        if self._holds_drain_lock is None:
            self._lock_ends = self._clock() + self._drain_lock.expiry.total_seconds()
            async with self._database.tx(timeout=self._transaction_timeout) as transaction:
                taken: Final = _LOCKS_TAKEN.validate_python(
                    await transaction.query_raw(
                        _TAKE_DRAIN_LOCK, self._drain_lock.holder, self._drain_lock.expiry.total_seconds()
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
        async with self._database.tx(timeout=self._transaction_timeout) as transaction:
            await transaction.execute_raw(_RELEASE_DRAIN_LOCK, self._drain_lock.holder, self._lock_taken_at)

    async def backlog(self) -> DeliveryBacklog:
        async with self._database.tx(timeout=self._transaction_timeout) as transaction:
            return DeliveryBacklog.model_validate((await transaction.query_raw(_BACKLOG))[0])

    async def storage(self) -> DeliveryStorage:
        async with self._database.tx(timeout=self._transaction_timeout) as transaction:
            return DeliveryStorage.model_validate((await transaction.query_raw(_STORAGE))[0])

    async def cleanup_applied(self, *, retention_days: int = 1, batch_size: int = 1000) -> int:
        if retention_days < 1 or batch_size < 1:
            raise ValueError("Delivery retention and cleanup batch size must be positive")
        async with self._database.tx(timeout=self._transaction_timeout) as transaction:
            return await transaction.execute_raw(
                'DELETE FROM "LiteLLM_SpendLogDelivery" WHERE delivery_id IN ('
                'SELECT delivery_id FROM "LiteLLM_SpendLogDelivery" '
                "WHERE state = 'applied' AND NOT is_batch AND applied_at < (NOW() AT TIME ZONE 'UTC') - make_interval(days => $1::integer) "
                "ORDER BY applied_at, delivery_id LIMIT $2::integer FOR UPDATE SKIP LOCKED)",
                retention_days,
                batch_size,
            )

    async def apply_pending(
        self,
        apply: _Apply[_Applied],
        *,
        batch_size: int = 100,
        max_attempts: int = 5,
        retry_only: bool | None = None,
        lock_group: LockGroup = _one_lock_group,
        retry_batch_size: int = 1,
        apply_without_waiting: _Apply[_Applied] | None = None,
    ) -> DeliveryBatchResult[_Applied]:
        if batch_size < 1 or max_attempts < 1 or retry_batch_size < 1:
            raise ValueError("Delivery batch size and maximum attempts must be positive")

        async def claim(transaction: LedgerTransaction) -> tuple[tuple[_Claim, ...], tuple[str, ...]]:
            retries: Final = (
                _CLAIMED.validate_python(await transaction.query_raw(_CLAIM_RETRY, retry_batch_size))
                if retry_only is not False
                else ()
            )
            rows: Final = retries or (
                _CLAIMED.validate_python(await transaction.query_raw(_CLAIM_FRESH, batch_size))
                if retry_only is not True
                else ()
            )
            decoded: Final = tuple((row, _decoded(row)) for row in rows)
            undecodable: Final = tuple(row.delivery_id for row, projection in decoded if projection is None)
            if undecodable:
                await transaction.execute_raw(_UNDECODABLE, undecodable)
            return tuple((row, projection) for row, projection in decoded if projection is not None), undecodable

        return (
            await self._apply_claimed(claim, apply, max_attempts, lock_group, apply_without_waiting)
            or DeliveryBatchResult()
        )

    async def _apply_claimed(
        self,
        claim: _Claimer,
        apply: _Apply[_Applied],
        max_attempts: int,
        lock_group: LockGroup,
        apply_without_waiting: _Apply[_Applied] | None = None,
    ) -> DeliveryBatchResult[_Applied] | None:
        claimed: tuple[_Claim, ...] = ()  # rebind-ok: preserve claims for retry accounting after rollback
        if not await self._drains():
            return None
        try:
            async with self._database.tx(timeout=self._ledger_timeout()) as transaction:
                claimed, parked = await claim(transaction)  # rebind-ok: retain claimed identities after rollback
                committed: Final = await _apply(transaction, claimed, apply) if claimed else ()
            return DeliveryBatchResult(applied=len(claimed), parked=parked, committed=committed)
        except Exception as error:  # noqa: BLE001  # roll back all destinations before recording a retry
            if not claimed:
                raise
            if len(claimed) > 1 and all(row.attempts for row, _ in claimed):
                return await self._apply_retries_halved(
                    claimed, apply, max_attempts, lock_group, error, apply_without_waiting
                )
            groups: Final = _lock_groups(claimed, lock_group) if _is_contention(error) else ()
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
                await transaction.query_raw(_RECLAIM, _snapshot(row for row, _ in group))
            )
            return tuple((row, projections[row.delivery_id]) for row in rows), ()

        try:
            return await self._apply_claimed(reclaim, apply, max_attempts, lock_group)
        except Exception as error:  # noqa: BLE001  # earlier groups committed and still need their cache refresh
            return DeliveryBatchResult(deferred=len(group), error=_error_label(error))

    async def _apply_retries_halved(
        self,
        claimed: tuple[_Claim, ...],
        apply: _Apply[_Applied],
        max_attempts: int,
        lock_group: LockGroup,
        error: Exception,
        apply_without_waiting: _Apply[_Applied] | None,
    ) -> DeliveryBatchResult[_Applied]:
        """Settles a failed batch of retries by halving it. Each half is tried as its own batch and only a half that
        fails is halved again, so the deliveries that can apply do, and one that fails on its own data or waits on a
        locked row ends up alone and backs off or parks as a single claimed retry would. Only a delivery that fails
        alone is charged an attempt. A lock group's lock that timed out says nothing about the other groups, so its
        deliveries back off without waiting on it again and the rest get one batch of their own, which gives up on any
        held lock at once when the caller can apply without waiting. A batch that fails as an unavailable database
        does first retries one delivery alone. If that fails too the pass ends there, so a database that is down
        costs one more transaction, and if it applies the rest is halved, so an error that only looks like an outage
        cannot hold its neighbours back. The pass also stops when time runs out or the drain slots are taken. A half
        that failed with no time left to halve it waits without an attempt, so the next flush does not start on the
        same failure, and deliveries left untried stay untouched. A batch whose transaction expired past
        that time retries its first delivery alone, so each pass still settles something."""
        held: Final = error.group if isinstance(error, GroupLockTimeout) else None
        needs_held: Final = tuple(held is not None and held in lock_group(projection) for _, projection in claimed)
        aside: Final = tuple(claim for claim, needs in zip(claimed, needs_held) if needs)
        rest: Final = tuple(claim for claim, needs in zip(claimed, needs_held) if not needs)
        deferred: Final = (await self._defer(aside, error),) if aside else ()
        outcome: Final = (
            await self._apply_at_once(rest, apply_without_waiting or apply)
            if held is not None and rest and (aside or apply_without_waiting is not None)
            else error
        )
        if isinstance(outcome, DeliveryBatchResult):
            return _combined((*deferred, outcome))
        halving: Final = _Halving(apply, max_attempts, lock_group, self._split_deadline())
        settled: Final = tuple([result async for result in self._halve(rest, outcome, halving)])
        untried: Final[DeliveryBatchResult[Never]] = DeliveryBatchResult(
            deferred=len(rest) - _settled(settled),
            error=_SPLIT_LIMIT_REACHED if _settled(settled) < len(rest) else None,
        )
        return _combined((*deferred, *settled, untried))

    async def _halve(
        self, failed: tuple[_Claim, ...], error: Exception, halving: _Halving[_Applied]
    ) -> AsyncIterator[DeliveryBatchResult[_Applied]]:
        if isinstance(error, GroupLockTimeout):
            async for result in self._without_held_group(failed, error, halving):
                yield result
            return
        if len(failed) == 1:
            yield await self._back_off(failed, error, halving.max_attempts)
            return
        out_of_time: Final = self._clock() >= halving.deadline
        if out_of_time and not _is_transaction_expired(error):
            yield await self._back_off(failed, error, halving.max_attempts, out_of_time=True)
            return
        down: Final = _is_database_down(error)
        middle: Final = 1 if out_of_time else len(failed) // 2
        parts: Final = (failed[:1], failed[1:middle], failed[middle:]) if down else (failed[:middle], failed[middle:])
        for part in filter(None, parts):
            if self._clock() >= halving.deadline and not (out_of_time and part is parts[0]):
                return
            outcome = await self._apply_at_once(part, halving.apply)
            results = (
                (outcome,)
                if isinstance(outcome, DeliveryBatchResult)
                else tuple([result async for result in self._halve(part, outcome, halving)])
            )
            for result in results:
                yield result
            database_is_down = down and part is parts[0] and isinstance(outcome, Exception)
            if database_is_down or _settled(results) < len(part) or results[-1].error == _DRAIN_SLOTS_BUSY:
                return

    async def _without_held_group(
        self, failed: tuple[_Claim, ...], error: GroupLockTimeout, halving: _Halving[_Applied]
    ) -> AsyncIterator[DeliveryBatchResult[_Applied]]:
        needs_held: Final = tuple(error.group in halving.lock_group(projection) for _, projection in failed)
        aside: Final = tuple(claim for claim, needs in zip(failed, needs_held) if needs)
        rest: Final = tuple(claim for claim, needs in zip(failed, needs_held) if not needs)
        if not aside or not rest:
            yield await self._back_off(failed, error, halving.max_attempts)
            return
        yield await self._back_off(aside, error, halving.max_attempts)
        if self._clock() >= halving.deadline:
            return
        outcome: Final = await self._apply_at_once(rest, halving.apply)
        if isinstance(outcome, DeliveryBatchResult):
            yield outcome
            return
        async for result in self._halve(rest, outcome, halving):
            yield result

    async def _back_off(
        self, failed: tuple[_Claim, ...], error: Exception, max_attempts: int, *, out_of_time: bool = False
    ) -> DeliveryBatchResult[Never]:
        try:
            if len(failed) > 1 or out_of_time or _is_lock_timeout(error):
                return await self._defer(failed, error)
            return await self._record_failure(tuple(row for row, _ in failed), error, max_attempts)
        except Exception as unrecorded:  # noqa: BLE001  # halves already settled in this pass keep their outcome
            return DeliveryBatchResult(deferred=len(failed), error=_error_label(unrecorded))

    async def _apply_at_once(
        self, claims: tuple[_Claim, ...], apply: _Apply[_Applied]
    ) -> DeliveryBatchResult[_Applied] | Exception:
        projections: Final = MappingProxyType({row.delivery_id: projection for row, projection in claims})
        try:
            async with self._database.tx(timeout=self._ledger_timeout()) as transaction:
                rows: Final = _DELIVERIES.validate_python(
                    await transaction.query_raw(_RECLAIM, _snapshot(row for row, _ in claims))
                )
                reclaimed: Final = tuple((row, projections[row.delivery_id]) for row in rows)
                committed: Final = await _apply(transaction, reclaimed, apply) if reclaimed else ()
            return DeliveryBatchResult(
                applied=len(reclaimed),
                deferred=len(claims) - len(reclaimed),
                error=_CLAIM_LOST if len(reclaimed) < len(claims) else None,
                committed=committed,
            )
        except Exception as failure:  # noqa: BLE001  # the caller halves the batch or backs it off on this failure
            return failure

    async def _defer(self, claimed: tuple[_Claim, ...], error: Exception) -> DeliveryBatchResult[Never]:
        async with self._database.tx(timeout=self._transaction_timeout) as transaction:
            await transaction.execute_raw(_DEFERRED, _snapshot(row for row, _ in claimed), _error_label(error))
        return DeliveryBatchResult(deferred=len(claimed), error=_error_label(error))

    async def _record_failure(
        self, claimed: tuple[_Delivery, ...], error: Exception, max_attempts: int
    ) -> DeliveryBatchResult[Never]:
        parked: Final = len(claimed) == 1 and _is_permanent_failure(error) and claimed[0].attempts + 1 >= max_attempts
        async with self._database.tx(timeout=self._transaction_timeout) as transaction:
            updated: Final = _DELIVERIES.validate_python(
                await transaction.query_raw(
                    _FAILED,
                    _snapshot(claimed),
                    _error_label(error),
                    "parked" if parked else "pending",
                )
            )
        return DeliveryBatchResult(
            failed=len(claimed),
            parked=tuple(row.delivery_id for row in updated) if parked else (),
            error=_error_label(error),
        )
