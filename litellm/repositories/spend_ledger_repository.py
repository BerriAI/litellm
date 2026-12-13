"""
Spend ledger repository: the append-only charge log and the one watermark its rollups are complete through.

A ledger row carries the id of the transaction that inserted it. A window holds the rows past the watermark
whose transaction id is below the oldest transaction still running, so no insert can commit behind a window
that was already rolled up. The watermark advances in the transaction that writes the window's rollups.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Final, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import TypeAliasType

from litellm.repositories.accounting_delivery_repository import (
    DeliveryBacklog,
    DeliveryProjection,
    DeliveryStorage,
    LedgerDatabase,
    LedgerTransaction,
)

_Applied = TypeVar("_Applied")
_Apply = TypeAliasType(
    "_Apply",
    Callable[[LedgerTransaction, tuple[DeliveryProjection, ...]], Awaitable[_Applied]],
    type_params=(_Applied,),
)


class _Watermark(BaseModel):
    model_config = ConfigDict(frozen=True)

    txid: int
    seq: int


class _LedgerRow(_Watermark):
    accounting_payload: str


@dataclass(frozen=True, slots=True)
class LedgerWindow(Generic[_Applied]):
    """One committed window: how many ledger rows it covered, which of them were dead-lettered, and what the
    rest applied."""

    rows: int = 0
    first_seq: int | None = None
    dead_lettered: tuple[int, ...] = ()
    applied: _Applied | None = None


@dataclass(frozen=True, slots=True)
class LedgerWindowState:
    """What one pod carries between flushes: the window size the last failure narrowed it to, and which single
    row failed alone on its own data, how many times in a row, and with what error."""

    limit: int | None = None
    lone_seq: int | None = None
    lone_failures: int = 0
    error: str = ""


@dataclass(frozen=True, slots=True)
class DeadLetter:
    """The one row a worker gives up on, named by its sequence so no other row is skipped in its place."""

    seq: int
    error: str


class WatermarkLost(Exception):
    """Another worker advanced the watermark first, so this window's rollups must not commit."""


class LedgerWindowFailed(Exception):
    """Applying a window raised and rolled back whole. The cause is the original error."""

    def __init__(self, first_seq: int, rows: int) -> None:
        super().__init__(f"Spend ledger window of {rows} rows starting at {first_seq} failed")
        self.first_seq: Final = first_seq
        self.rows: Final = rows


INSERT_LEDGER_ROWS_SQL: Final = """INSERT INTO "LiteLLM_SpendLedger" (delivery_id, request_id, accounting_payload, is_batch, created_at)
SELECT inputs.delivery_id, inputs.request_id, inputs.accounting_payload, inputs.is_batch, (NOW() AT TIME ZONE 'UTC')
FROM jsonb_to_recordset($1::jsonb)
    AS inputs(delivery_id text, request_id text, accounting_payload jsonb, is_batch boolean)
WHERE NOT EXISTS (SELECT 1 FROM "LiteLLM_SpendLogDelivery" AS delivery WHERE delivery.delivery_id = inputs.delivery_id)
  AND NOT (inputs.is_batch AND EXISTS (SELECT 1 FROM "LiteLLM_SpendLogs" AS logged
        WHERE logged.request_id = inputs.request_id AND logged.status = 'success' AND logged.spend > 0))
ON CONFLICT (delivery_id) DO NOTHING RETURNING delivery_id"""

_TIMEOUT: Final = timedelta(seconds=60)
_WATERMARKS: Final = TypeAdapter(tuple[_Watermark, ...])
_ROWS: Final = TypeAdapter(tuple[_LedgerRow, ...])
_PAYLOAD: Final = TypeAdapter(dict[str, object])
_UNDECODABLE: Final = "UndecodablePayload"
_TRY_WATERMARK: Final = """SELECT txid::text AS txid, seq::text AS seq FROM "LiteLLM_SpendLedgerWatermark"
WHERE id = 1 FOR UPDATE SKIP LOCKED"""
_CREATE_WATERMARK: Final = """INSERT INTO "LiteLLM_SpendLedgerWatermark" (id) VALUES (1) ON CONFLICT (id) DO NOTHING"""
_WINDOW: Final = """SELECT ledger.txid::text AS txid, ledger.seq::text AS seq,
    ledger.accounting_payload::text AS accounting_payload
FROM "LiteLLM_SpendLedger" AS ledger
WHERE (ledger.txid, ledger.seq) > ($1::text::bigint, $2::text::bigint)
  AND ledger.txid < txid_snapshot_xmin(txid_current_snapshot())
ORDER BY ledger.txid, ledger.seq LIMIT $3::integer"""
_ADVANCE: Final = """UPDATE "LiteLLM_SpendLedgerWatermark"
SET txid = $3::text::bigint, seq = $4::text::bigint, updated_at = (NOW() AT TIME ZONE 'UTC')
WHERE id = 1 AND txid = $1::text::bigint AND seq = $2::text::bigint"""
_DEAD_LETTER: Final = """INSERT INTO "LiteLLM_SpendLedgerDeadLetter" (seq, delivery_id, request_id, accounting_payload, error)
SELECT seq, delivery_id, request_id, accounting_payload, $2 FROM "LiteLLM_SpendLedger"
WHERE seq = ANY($1::text[]::bigint[]) ON CONFLICT (seq) DO NOTHING"""
_BACKLOG: Final = """WITH mark AS (
    SELECT COALESCE(MAX(txid), 0) AS txid, COALESCE(MAX(seq), 0) AS seq FROM "LiteLLM_SpendLedgerWatermark"
), pending AS (
    SELECT ledger.created_at FROM "LiteLLM_SpendLedger" AS ledger, mark WHERE (ledger.txid, ledger.seq) > (mark.txid, mark.seq)
)
SELECT (SELECT COUNT(*) FROM pending) AS pending_count,
    (SELECT COUNT(*) FROM "LiteLLM_SpendLedgerDeadLetter" WHERE resolved_at IS NULL) AS parked_count,
    COALESCE(EXTRACT(EPOCH FROM (NOW() AT TIME ZONE 'UTC') - (SELECT MIN(created_at) FROM pending)), 0)
        AS oldest_pending_seconds"""
_STORAGE: Final = """SELECT (SELECT COUNT(*) FROM "LiteLLM_SpendLedger" WHERE is_batch) AS batch_count,
    pg_total_relation_size('"LiteLLM_SpendLedger"') AS table_bytes"""
_CLEANUP: Final = """DELETE FROM "LiteLLM_SpendLedger" WHERE seq IN (
    SELECT ledger.seq FROM "LiteLLM_SpendLedger" AS ledger, "LiteLLM_SpendLedgerWatermark" AS mark
    WHERE ledger.is_batch = FALSE
      AND ledger.created_at < (NOW() AT TIME ZONE 'UTC') - make_interval(days => $1::integer)
      AND (ledger.txid, ledger.seq) <= (mark.txid, mark.seq)
    ORDER BY ledger.created_at LIMIT $2::integer FOR UPDATE OF ledger SKIP LOCKED)"""


def _decoded(row: _LedgerRow) -> DeliveryProjection | None:
    try:
        return DeliveryProjection(_PAYLOAD.validate_json(row.accounting_payload))
    except ValueError:
        return None


def _decode_all(rows: tuple[_LedgerRow, ...]) -> tuple[tuple[_LedgerRow, DeliveryProjection | None], ...]:
    """Run off the event loop: a full window takes long enough to stall the pod's requests."""
    return tuple((row, _decoded(row)) for row in rows)


async def _try_watermark(transaction: LedgerTransaction) -> _Watermark | None:
    """The watermark, locked for this transaction, or None while another worker holds it."""
    held: Final = _WATERMARKS.validate_python(await transaction.query_raw(_TRY_WATERMARK))
    if held:
        return held[0]
    if not await transaction.execute_raw(_CREATE_WATERMARK):
        return None
    created: Final = _WATERMARKS.validate_python(await transaction.query_raw(_TRY_WATERMARK))
    return created[0] if created else None


class SpendLedgerRepository:
    def __init__(self, database: LedgerDatabase, *, transaction_timeout: timedelta = _TIMEOUT) -> None:
        self._database = database
        self._timeout = transaction_timeout

    async def roll_up(
        self, apply: _Apply[_Applied], *, limit: int, dead_letter: DeadLetter | None = None
    ) -> LedgerWindow[_Applied] | None:
        """Applies the next window of at most ``limit`` rows and advances the watermark past it, all in one
        transaction, or returns None while another worker holds the watermark. A row whose payload does not
        decode, and the ``dead_letter`` row when it is in the window, are recorded as dead letters and skipped."""
        if limit < 1:
            raise ValueError("Ledger window size must be positive")
        async with self._database.tx(timeout=self._timeout) as transaction:
            mark: Final = await _try_watermark(transaction)
            if mark is None:
                return None
            rows: Final = _ROWS.validate_python(
                await transaction.query_raw(_WINDOW, str(mark.txid), str(mark.seq), limit)
            )
            if not rows:
                return LedgerWindow()
            given_up: Final = dead_letter.seq if dead_letter is not None else None
            decoded: Final = await asyncio.to_thread(_decode_all, tuple(row for row in rows if row.seq != given_up))
            undecodable: Final = tuple(row.seq for row, projection in decoded if projection is None)
            projections: Final = tuple(projection for _, projection in decoded if projection is not None)
            if undecodable:
                await transaction.execute_raw(_DEAD_LETTER, [str(seq) for seq in undecodable], _UNDECODABLE)
            if dead_letter is not None and len(decoded) < len(rows):
                await transaction.execute_raw(_DEAD_LETTER, [str(dead_letter.seq)], dead_letter.error)
            skipped: Final = tuple(row.seq for row in rows if row.seq == given_up or row.seq in undecodable)
            try:
                applied: Final = await apply(transaction, projections) if projections else None
            except Exception as error:
                raise LedgerWindowFailed(rows[0].seq, len(rows)) from error
            advanced: Final = await transaction.execute_raw(
                _ADVANCE, str(mark.txid), str(mark.seq), str(rows[-1].txid), str(rows[-1].seq)
            )
            if advanced != 1:
                raise WatermarkLost
        return LedgerWindow(rows=len(rows), first_seq=rows[0].seq, dead_lettered=skipped, applied=applied)

    async def backlog(self) -> DeliveryBacklog:
        async with self._database.tx(timeout=self._timeout) as transaction:
            return DeliveryBacklog.model_validate((await transaction.query_raw(_BACKLOG))[0])

    async def storage(self) -> DeliveryStorage:
        async with self._database.tx(timeout=self._timeout) as transaction:
            return DeliveryStorage.model_validate((await transaction.query_raw(_STORAGE))[0])

    async def cleanup_rolled_up(self, *, retention_days: int = 7, batch_size: int = 1000) -> int:
        """Deletes rolled-up rows older than the retention. Batch and video rows stay, since their delivery id
        is what stops a repeated poll of the job from charging it again."""
        if retention_days < 1 or batch_size < 1:
            raise ValueError("Ledger retention and cleanup batch size must be positive")
        async with self._database.tx(timeout=self._timeout) as transaction:
            return await transaction.execute_raw(_CLEANUP, retention_days, batch_size)
