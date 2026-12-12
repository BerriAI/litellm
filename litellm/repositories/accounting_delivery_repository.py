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
_HOLD_LEADERSHIP: Final = """INSERT INTO "LiteLLM_CronJob" AS lease (cronjob_id, pod_id, status, last_updated, ttl)
VALUES ('accounting_delivery', $1, 'ACTIVE', (NOW() AT TIME ZONE 'UTC'),
    (NOW() AT TIME ZONE 'UTC') + make_interval(secs => $2::double precision))
ON CONFLICT (cronjob_id) DO UPDATE
SET pod_id = EXCLUDED.pod_id, status = EXCLUDED.status, last_updated = EXCLUDED.last_updated, ttl = EXCLUDED.ttl
WHERE lease.pod_id = EXCLUDED.pod_id OR lease.ttl <= (NOW() AT TIME ZONE 'UTC')
RETURNING lease.pod_id"""
_GIVE_UP_LEADERSHIP: Final = """UPDATE "LiteLLM_CronJob" SET ttl = (NOW() AT TIME ZONE 'UTC')
WHERE cronjob_id = 'accounting_delivery' AND pod_id = $1"""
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
_RETAKE: Final = """SELECT delivery_id, attempts FROM "LiteLLM_SpendLogDelivery"
WHERE delivery_id = $1 AND attempts = $2::integer AND state = 'pending'
  AND next_attempt_at <= (NOW() AT TIME ZONE 'UTC')
FOR UPDATE SKIP LOCKED"""
_CONTENDED_GROUP_LIMIT: Final = 2
_SPLIT_SECONDS: Final = 5.0
_SPLIT_LIMIT_REACHED: Final = "SplitLimitReached"
_CLAIM_LOST: Final = "ClaimLost"
_LOCK_TIMEOUT: Final = "LockTimeout"
_DRAIN_SLOTS_BUSY: Final = "DrainSlotsBusy"


class DrainLeader(NamedTuple):
    """The holder a repository drains as, and how long it may go without draining before another holder takes over."""

    holder: str
    drain_interval: timedelta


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


def _is_contention(error: Exception) -> bool:
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    return _is_lock_timeout(error) or PrismaDBExceptionHandler.is_transaction_expired_error(error)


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


def _claim_lost(result: DeliveryBatchResult[object]) -> bool:
    """A single retake that claimed its delivery reports it applied, failed or deferred, so reporting none of them
    means another worker had already taken, applied or rescheduled it."""
    return not (result.applied or result.failed or result.deferred)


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
        leader: DrainLeader | None = None,
        transaction_timeout: timedelta = timedelta(seconds=60),
    ) -> None:
        if transaction_timeout <= timedelta(0):
            raise ValueError("Accounting delivery transaction timeout must be positive")
        self._database = database
        self._clock = clock
        self._leader = leader
        self._transaction_timeout = transaction_timeout

    async def _leads(self) -> bool:
        """Takes the drain lease when no other holder has an unexpired one and extends this holder's own. Every
        transaction of a flush is preceded by this, so the lease outlasts the longest a live leader can go between two
        renewals, one transaction plus the wait for its next drain. It is taken in its own transaction so the lease row
        is never locked for as long as a drain runs."""
        if self._leader is None:
            return True
        async with self._database.tx(timeout=self._transaction_timeout) as transaction:
            lease: Final = self._leader.drain_interval + self._transaction_timeout
            return bool(await transaction.query_raw(_HOLD_LEADERSHIP, self._leader.holder, lease.total_seconds()))

    async def step_down(self) -> None:
        """Ends this holder's lease now, so the next pod to drain takes it without waiting for it to run out."""
        if self._leader is None:
            return
        async with self._database.tx(timeout=self._transaction_timeout) as transaction:
            await transaction.execute_raw(_GIVE_UP_LEADERSHIP, self._leader.holder)

    async def backlog(self) -> DeliveryBacklog:
        await self._leads()
        async with self._database.tx(timeout=self._transaction_timeout) as transaction:
            return DeliveryBacklog.model_validate((await transaction.query_raw(_BACKLOG))[0])

    async def storage(self) -> DeliveryStorage:
        await self._leads()
        async with self._database.tx(timeout=self._transaction_timeout) as transaction:
            return DeliveryStorage.model_validate((await transaction.query_raw(_STORAGE))[0])

    async def cleanup_applied(self, *, retention_days: int = 1, batch_size: int = 1000) -> int:
        if retention_days < 1 or batch_size < 1:
            raise ValueError("Delivery retention and cleanup batch size must be positive")
        await self._leads()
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
        if not await self._leads():
            return None
        try:
            async with self._database.tx(timeout=self._transaction_timeout) as transaction:
                claimed, parked = await claim(transaction)  # rebind-ok: retain claimed identities after rollback
                committed: Final = await _apply(transaction, claimed, apply) if claimed else ()
            return DeliveryBatchResult(applied=len(claimed), parked=parked, committed=committed)
        except Exception as error:  # noqa: BLE001  # roll back all destinations before recording a retry
            if not claimed:
                raise
            if len(claimed) > 1 and all(row.attempts for row, _ in claimed):
                return await self._apply_retries_singly(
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
        deadline: Final = self._clock() + _SPLIT_SECONDS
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

    async def _apply_retries_singly(
        self,
        claimed: tuple[_Claim, ...],
        apply: _Apply[_Applied],
        max_attempts: int,
        lock_group: LockGroup,
        error: Exception,
        apply_without_waiting: _Apply[_Applied] | None,
    ) -> DeliveryBatchResult[_Applied]:
        """Retries a failed batch of retries one delivery at a time, so each delivery succeeds, backs off or parks on
        its own outcome exactly as a single claimed retry would. When a lock group's lock timed out, its deliveries
        back off without waiting on it again, and the rest first get one batch that gives up on any held lock at
        once. An unavailable database retries only the first delivery. The pass stops when time runs out or a
        snapshot claim is no longer available. Deliveries left untried stay untouched."""
        held: Final = error.group if isinstance(error, GroupLockTimeout) else None
        needs_held: Final = tuple(held is not None and held in lock_group(projection) for _, projection in claimed)
        aside: Final = tuple(claim for claim, needs in zip(claimed, needs_held) if needs)
        rest: Final = tuple(claim for claim, needs in zip(claimed, needs_held) if not needs)
        deferred: Final = (await self._defer(aside, error),) if aside else ()
        outcome: Final = (
            await self._apply_at_once(rest, apply_without_waiting)
            if held is not None and rest and apply_without_waiting is not None
            else error
        )
        if isinstance(outcome, DeliveryBatchResult):
            return _combined((*deferred, outcome))
        deadline: Final = self._clock() + _SPLIT_SECONDS
        alone: Final = rest[:1] if _is_unavailable(outcome) and not _is_contention(outcome) else rest
        tried: Final = tuple([result async for result in self._retry_singly(alone, apply, max_attempts, deadline)])
        lost: Final = bool(tried) and _claim_lost(tried[-1])
        untried: Final[DeliveryBatchResult[Never]] = DeliveryBatchResult(
            deferred=len(rest) - len(tried),
            error=_CLAIM_LOST if lost else _SPLIT_LIMIT_REACHED if len(tried) < len(alone) else _error_label(error),
        )
        return _combined((*deferred, *tried, untried))

    async def _apply_at_once(
        self, claims: tuple[_Claim, ...], apply: _Apply[_Applied]
    ) -> DeliveryBatchResult[_Applied] | Exception:
        projections: Final = MappingProxyType({row.delivery_id: projection for row, projection in claims})
        try:
            if not await self._leads():
                return DeliveryBatchResult(deferred=len(claims), error=_DRAIN_SLOTS_BUSY)
            async with self._database.tx(timeout=self._transaction_timeout) as transaction:
                rows: Final = _DELIVERIES.validate_python(
                    await transaction.query_raw(_RECLAIM, _snapshot(row for row, _ in claims))
                )
                reclaimed: Final = tuple((row, projections[row.delivery_id]) for row in rows)
                committed: Final = await _apply(transaction, reclaimed, apply) if reclaimed else ()
            return DeliveryBatchResult(applied=len(reclaimed), committed=committed)
        except Exception as failure:  # noqa: BLE001  # the one-at-a-time pass settles each delivery on its own outcome
            return failure

    async def _retry_singly(
        self, alone: tuple[_Claim, ...], apply: _Apply[_Applied], max_attempts: int, deadline: float
    ) -> AsyncIterator[DeliveryBatchResult[_Applied]]:
        for claim in alone:
            if self._clock() >= deadline:
                return
            result = await self._apply_one(claim, apply, max_attempts)
            if result is None:
                yield DeliveryBatchResult(deferred=1, error=_DRAIN_SLOTS_BUSY)
                return
            yield result
            if _claim_lost(result):
                return

    async def _apply_one(
        self, claim: _Claim, apply: _Apply[_Applied], max_attempts: int
    ) -> DeliveryBatchResult[_Applied] | None:
        snapshot, projection = claim

        async def retake(transaction: LedgerTransaction) -> tuple[tuple[_Claim, ...], tuple[str, ...]]:
            rows: Final = _DELIVERIES.validate_python(
                await transaction.query_raw(_RETAKE, snapshot.delivery_id, snapshot.attempts)
            )
            return tuple((row, projection) for row in rows), ()

        try:
            return await self._apply_claimed(retake, apply, max_attempts, _one_lock_group)
        except Exception as error:  # noqa: BLE001  # deliveries already retried in this pass keep their outcome
            return DeliveryBatchResult(deferred=1, error=_error_label(error))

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
