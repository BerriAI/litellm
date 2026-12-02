import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from types import TracebackType
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter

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


@dataclass(frozen=True, slots=True)
class DeliveryBatchResult:
    applied: int = 0
    failed: int = 0
    parked: tuple[str, ...] = ()
    error: str | None = None
    deferred: int = 0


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
_TIMEOUT: Final = timedelta(seconds=60)
_CLAIM: Final = """SELECT delivery_id, attempts, accounting_payload::text AS accounting_payload
FROM "LiteLLM_SpendLogDelivery"
WHERE state = 'pending' AND next_attempt_at <= (NOW() AT TIME ZONE 'UTC')
  AND (attempts > 0) = $2::boolean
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
_DEFERRED: Final = """UPDATE "LiteLLM_SpendLogDelivery"
SET next_attempt_at = (NOW() AT TIME ZONE 'UTC') + make_interval(secs => 5)
WHERE delivery_id = ANY($1::text[]) AND state = 'pending'"""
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


def _decoded(delivery: _ClaimedDelivery) -> DeliveryProjection | None:
    try:
        return DeliveryProjection(_PAYLOAD.validate_json(delivery.accounting_payload))
    except ValueError:
        return None


def _is_permanent_failure(error: Exception) -> bool:
    """A delivery whose own data failed fails the same way on every retry, while any other error is the database's
    and clears once it recovers."""
    from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

    if PrismaDBExceptionHandler.is_database_service_unavailable_error(error):
        return False
    return isinstance(error, (ValueError, TypeError, KeyError)) or PrismaDBExceptionHandler.is_rejected_row_error(error)


class AccountingDeliveryRepository:
    def __init__(self, database: LedgerDatabase) -> None:
        self._database = database

    async def backlog(self) -> DeliveryBacklog:
        async with self._database.tx(timeout=_TIMEOUT) as transaction:
            return DeliveryBacklog.model_validate((await transaction.query_raw(_BACKLOG))[0])

    async def storage(self) -> DeliveryStorage:
        async with self._database.tx(timeout=_TIMEOUT) as transaction:
            return DeliveryStorage.model_validate((await transaction.query_raw(_STORAGE))[0])

    async def cleanup_applied(self, *, retention_days: int = 1, batch_size: int = 1000) -> int:
        if retention_days < 1 or batch_size < 1:
            raise ValueError("Delivery retention and cleanup batch size must be positive")
        async with self._database.tx(timeout=_TIMEOUT) as transaction:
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
        apply: Callable[[LedgerTransaction, tuple[DeliveryProjection, ...]], Awaitable[None]],
        *,
        batch_size: int = 100,
        max_attempts: int = 5,
        retry_only: bool | None = None,
        eligible: Callable[[LedgerTransaction, tuple[DeliveryProjection, ...]], Awaitable[tuple[bool, ...]]]
        | None = None,
    ) -> DeliveryBatchResult:
        if batch_size < 1 or max_attempts < 1:
            raise ValueError("Delivery batch size and maximum attempts must be positive")
        claimed: tuple[_Delivery, ...] = ()  # rebind-ok: preserve claims for retry accounting after rollback
        try:
            async with self._database.tx(timeout=_TIMEOUT) as transaction:
                retries: Final = (
                    _CLAIMED.validate_python(await transaction.query_raw(_CLAIM, 1, True))
                    if retry_only is not False
                    else ()
                )
                rows: Final = retries or (
                    _CLAIMED.validate_python(await transaction.query_raw(_CLAIM, batch_size, False))
                    if retry_only is not True
                    else ()
                )
                decoded: Final = tuple((row, _decoded(row)) for row in rows)
                undecodable: Final = tuple(row.delivery_id for row, projection in decoded if projection is None)
                applicable: Final = tuple((row, projection) for row, projection in decoded if projection is not None)
                if undecodable:
                    await transaction.execute_raw(_UNDECODABLE, undecodable)
                claimed = tuple(row for row, _ in applicable)  # rebind-ok: retain claimed identities after rollback
                selected: Final = (
                    await eligible(transaction, tuple(projection for _, projection in applicable))
                    if eligible is not None and applicable
                    else tuple(True for _ in applicable)
                )
                deferred: Final = tuple(
                    row.delivery_id for (row, _), due in zip(applicable, selected, strict=True) if not due
                )
                if deferred:
                    await transaction.execute_raw(_DEFERRED, deferred)
                due_now: Final = tuple(item for item, due in zip(applicable, selected, strict=True) if due)
                claimed = tuple(row for row, _ in due_now)  # rebind-ok: deferred rows roll back untouched on failure
                if claimed:
                    await apply(transaction, tuple(projection for _, projection in due_now))
                    await transaction.execute_raw(_APPLIED, tuple(row.delivery_id for row in claimed))
            return DeliveryBatchResult(applied=len(claimed), parked=undecodable, deferred=len(deferred))
        except Exception as error:  # noqa: BLE001  # roll back all destinations before recording a retry
            if not claimed:
                raise
            return await self._record_failure(claimed, error, max_attempts)

    async def _record_failure(
        self, claimed: tuple[_Delivery, ...], error: Exception, max_attempts: int
    ) -> DeliveryBatchResult:
        parked: Final = len(claimed) == 1 and _is_permanent_failure(error) and claimed[0].attempts + 1 >= max_attempts
        async with self._database.tx(timeout=_TIMEOUT) as transaction:
            updated: Final = _DELIVERIES.validate_python(
                await transaction.query_raw(
                    _FAILED,
                    json.dumps([{"delivery_id": row.delivery_id, "attempts": row.attempts} for row in claimed]),
                    type(error).__name__,
                    "parked" if parked else "pending",
                )
            )
        return DeliveryBatchResult(
            failed=len(claimed),
            parked=tuple(row.delivery_id for row in updated) if parked else (),
            error=type(error).__name__,
        )
