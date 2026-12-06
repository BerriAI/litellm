"""Keeps a key, user, or team charge that completed inside a budget period out of the period after it.

A charge names its period only when the request completed before the boundary auth saw for that entity, auth also
saw the entity's budget duration, and global rollover was off. The commit still increments the full amount, then
takes the named part back in the same transaction only when the row holds a reset record for that boundary. Only a
non-rollover reset that actually applied writes the record, in the same statement, signed with the proxy's salt key
over the table, the entity, and the closed boundary. A copied, edited, or hand-written record never matches, and a
missing, stale, or malformed one leaves the full charge.
"""

import hashlib
import hmac
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain, groupby
from math import isfinite
from types import MappingProxyType
from typing import Final, Protocol

from pydantic import TypeAdapter, ValidationError
from typing_extensions import LiteralString

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy._types import (
    BudgetPeriodCharge,
    BudgetPeriodField,
    DBSpendUpdateTransactions,
    Litellm_EntityType,
    SpendUpdateQueueItem,
)

RESET_RECORD_KEY: Final = "litellm_budget_reset"
_REVERSAL_WHERE: Final = (
    " AND metadata->'litellm_budget_reset'->>'closed' = $3 AND metadata->'litellm_budget_reset'->>'sig' = $4"
)
_SPEND_REVERSAL: Final = " SET spend = spend - $2::text::double precision WHERE "


@dataclass(frozen=True, slots=True)
class PeriodEntity:
    field: BudgetPeriodField
    table: str
    entity_type: Litellm_EntityType
    ledger_entity: str
    auth_prefix: str


PERIOD_ENTITIES: Final = (
    PeriodEntity(
        "key_list_transactions",
        "LiteLLM_VerificationToken",
        Litellm_EntityType.KEY,
        "api_key",
        "user_api_key",
    ),
    PeriodEntity(
        "user_list_transactions",
        "LiteLLM_UserTable",
        Litellm_EntityType.USER,
        "user",
        "user_api_key_user",
    ),
    PeriodEntity(
        "team_list_transactions",
        "LiteLLM_TeamTable",
        Litellm_EntityType.TEAM,
        "team_id",
        "user_api_key_team",
    ),
)
_REVERSAL_SQL: Final[Mapping[BudgetPeriodField, LiteralString]] = MappingProxyType(
    {
        "key_list_transactions": 'UPDATE "LiteLLM_VerificationToken"'
        + _SPEND_REVERSAL
        + "token = $1"
        + _REVERSAL_WHERE,
        "user_list_transactions": 'UPDATE "LiteLLM_UserTable"' + _SPEND_REVERSAL + "user_id = $1" + _REVERSAL_WHERE,
        "team_list_transactions": 'UPDATE "LiteLLM_TeamTable"' + _SPEND_REVERSAL + "team_id = $1" + _REVERSAL_WHERE,
    }
)
PERIOD_ENTITY_BY_FIELD: Final = MappingProxyType({entity.field: entity for entity in PERIOD_ENTITIES})
PERIOD_ENTITY_BY_TYPE: Final = MappingProxyType({entity.entity_type: entity for entity in PERIOD_ENTITIES})
PERIOD_ENTITY_BY_TABLE: Final = MappingProxyType({entity.table: entity for entity in PERIOD_ENTITIES})
AUTH_PERIOD_KEYS: Final = tuple(
    chain.from_iterable(
        (f"{entity.auth_prefix}_budget_reset_at", f"{entity.auth_prefix}_budget_duration") for entity in PERIOD_ENTITIES
    )
)
PERIOD_END_VALUE: Final = "budget_period_end"
PERIOD_DURATION_VALUE: Final = "budget_duration"
CHARGES_FIELD: Final = "budget_period_charges"

_CHARGES: Final = TypeAdapter(tuple[BudgetPeriodCharge, ...])
_TIMESTAMP: Final = TypeAdapter(datetime)
_RELATIVE_TOLERANCE: Final = 1e-9


@dataclass(frozen=True, slots=True)
class BudgetPeriod:
    end: str
    duration: str


def ledger_period_key(ledger_entity: str) -> str:
    return f"{ledger_entity}_budget_period_end"


def ledger_duration_key(ledger_entity: str) -> str:
    return f"{ledger_entity}_budget_duration"


def _parsed(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        return None
    try:
        return _TIMESTAMP.validate_python(value)
    except ValidationError:
        return None


def _utc_naive(value: object) -> datetime | None:
    parsed: Final = _parsed(value)
    if parsed is None or parsed.tzinfo is None:
        return parsed
    try:
        return parsed.astimezone(timezone.utc).replace(tzinfo=None)
    except OverflowError:
        return None


def _latest_utc_naive(value: datetime) -> datetime | None:
    """Logging stamps naive local times while other callers pass naive UTC, so a naive time takes the later
    reading. The ambiguity can then only leave a charge where it is, never move it into a closed period."""
    if value.tzinfo is not None:
        return _utc_naive(value)
    try:
        return max(value, value.astimezone(timezone.utc).replace(tzinfo=None))
    except (OverflowError, ValueError, OSError):
        return None


def canonical_period_end(value: object) -> str | None:
    """The naive-UTC microsecond form, or None for anything that is not a timestamp."""
    parsed: Final = _utc_naive(value)
    return None if parsed is None else parsed.isoformat(timespec="microseconds")


def reset_record_boundary(value: object) -> str | None:
    """The boundary at the millisecond a TIMESTAMP(3) column keeps, rounded half up the way PostgreSQL rounds it."""
    parsed: Final = _utc_naive(value)
    if parsed is None:
        return None
    try:
        rounded: Final = parsed + timedelta(microseconds=500)
    except OverflowError:
        return None
    return rounded.replace(microsecond=rounded.microsecond // 1000 * 1000).isoformat(timespec="milliseconds")


def _record_signature(secret: str, field: BudgetPeriodField, entity_id: str, boundary: str) -> str:
    table: Final = PERIOD_ENTITY_BY_FIELD[field].table
    message: Final = "\x00".join(("litellm-budget-reset", table, entity_id, boundary)).encode()
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


def budget_reset_record(field: BudgetPeriodField, entity_id: str, closed: object, secret: str | None) -> str | None:
    """The record a non-rollover reset writes for the boundary it closed, or None when it cannot be signed."""
    boundary: Final = reset_record_boundary(closed)
    if not secret or boundary is None:
        return None
    return json.dumps({"closed": boundary, "sig": _record_signature(secret, field, entity_id, boundary)})


def auth_period_fields(kwargs: Mapping[str, object] | None) -> Mapping[str, object]:
    """Only the named budget period fields, read without validating the rest of the caller's metadata."""
    params: Final = as_str_mapping((kwargs or MappingProxyType({})).get("litellm_params")) or MappingProxyType({})
    buckets: Final = tuple(
        bucket for name in ("litellm_metadata", "metadata") if (bucket := as_str_mapping(params.get(name))) is not None
    )
    return MappingProxyType(
        {key: next((bucket[key] for bucket in buckets if key in bucket), None) for key in AUTH_PERIOD_KEYS}
    )


def ledger_period_entities(periods: Mapping[str, BudgetPeriod]) -> tuple[tuple[str, str], ...]:
    """The pairs a ledger row's accounting entities carry for each named period."""
    return tuple(
        chain.from_iterable(
            ((ledger_period_key(entity), period.end), (ledger_duration_key(entity), period.duration))
            for entity, period in periods.items()
        )
    )


def budget_period(end: object, duration: object) -> BudgetPeriod | None:
    period_end: Final = canonical_period_end(end)
    if period_end is None or not isinstance(duration, str) or not duration:
        return None
    return BudgetPeriod(period_end, duration)


def charge_completed_at(kwargs: Mapping[str, object] | None, end_time: object) -> object:
    """When the request completed: the logging payload's epoch endTime when it holds a finite one, else ``end_time``.

    Logging stamps ``end_time`` as a naive local time, which no reading can place on a host east of UTC, while the
    payload's endTime is the same instant as an epoch."""
    payload: Final = as_str_mapping((kwargs or MappingProxyType({})).get("standard_logging_object"))
    epoch: Final[object] = None if payload is None else payload.get("endTime")
    if not isinstance(epoch, (int, float)) or isinstance(epoch, bool) or not isfinite(epoch):
        return end_time
    try:
        return datetime.fromtimestamp(epoch, tz=timezone.utc)
    except (OverflowError, ValueError, OSError):
        return end_time


def completed_periods(
    auth_metadata: Mapping[str, object], completed_at: object, *, rollover_enabled: bool
) -> Mapping[str, BudgetPeriod]:
    """Each entity's period, keyed by ledger entity, when the request completed before its boundary.

    The boundary is floored to the millisecond the database keeps, so a completion the stored boundary already
    passed is never named, whichever way the database rounded it.
    """
    completed: Final = _latest_utc_naive(completed_at) if isinstance(completed_at, datetime) else None
    if rollover_enabled or completed is None:
        return MappingProxyType({})
    periods: Final = tuple(
        (
            entity.ledger_entity,
            _utc_naive(auth_metadata.get(f"{entity.auth_prefix}_budget_reset_at")),
            auth_metadata.get(f"{entity.auth_prefix}_budget_duration"),
        )
        for entity in PERIOD_ENTITIES
    )
    return MappingProxyType(
        {
            ledger_entity: BudgetPeriod(end.isoformat(timespec="microseconds"), duration)
            for ledger_entity, end, duration in periods
            if end is not None
            and isinstance(duration, str)
            and duration
            and completed < end.replace(microsecond=end.microsecond // 1000 * 1000)
        }
    )


def _valid(charge: BudgetPeriodCharge) -> bool:
    return (
        bool(charge["entity_id"])
        and bool(charge["budget_duration"])
        and isfinite(charge["spend"])
        and charge["spend"] > 0
        and canonical_period_end(charge["budget_period_end"]) == charge["budget_period_end"]
    )


def charges_in(transactions: Mapping[str, object]) -> tuple[BudgetPeriodCharge, ...]:
    """Charges a buffered payload carries. A missing or malformed list yields none, so its totals charge as before."""
    raw: Final = transactions.get(CHARGES_FIELD)
    if raw is None:
        return ()
    try:
        parsed: Final = _CHARGES.validate_python(raw)
    except ValidationError:
        return ()
    return tuple(charge for charge in parsed if _valid(charge))


def _identity(charge: BudgetPeriodCharge) -> tuple[BudgetPeriodField, str, str, str]:
    return charge["field"], charge["entity_id"], charge["budget_period_end"], charge["budget_duration"]


def summed_charges(charges: Iterable[BudgetPeriodCharge]) -> tuple[BudgetPeriodCharge, ...]:
    return tuple(
        BudgetPeriodCharge(
            field=field,
            entity_id=entity_id,
            budget_period_end=period_end,
            budget_duration=duration,
            spend=sum(charge["spend"] for charge in group),
        )
        for (field, entity_id, period_end, duration), group in groupby(sorted(charges, key=_identity), key=_identity)
    )


def with_charges(
    transactions: DBSpendUpdateTransactions, charges: Sequence[BudgetPeriodCharge]
) -> DBSpendUpdateTransactions:
    if not charges:
        return transactions
    return {**transactions, "budget_period_charges": tuple(charges)}


def _entity_identity(charge: BudgetPeriodCharge) -> tuple[str, str]:
    return charge["field"], charge["entity_id"]


def charges_by_entity(
    charges: Iterable[BudgetPeriodCharge],
) -> Mapping[tuple[str, str], tuple[BudgetPeriodCharge, ...]]:
    return MappingProxyType(
        {identity: tuple(group) for identity, group in groupby(sorted(charges, key=_identity), key=_entity_identity)}
    )


def _within(total: float, part: float) -> bool:
    return part <= total + _RELATIVE_TOLERANCE * max(1.0, abs(total))


def _kept_charges(named: tuple[BudgetPeriodCharge, ...], total: float) -> tuple[BudgetPeriodCharge, ...]:
    return named if _within(total, sum(charge["spend"] for charge in named)) else ()


def consistent_charges(
    charges: Sequence[BudgetPeriodCharge], field: BudgetPeriodField, totals: Mapping[str, float]
) -> tuple[BudgetPeriodCharge, ...]:
    """An entity's charges, dropped together when they exceed the total they are part of."""
    by_entity: Final = charges_by_entity(charges)
    return tuple(
        chain.from_iterable(
            _kept_charges(by_entity.get((field, entity_id), ()), total) for entity_id, total in sorted(totals.items())
        )
    )


def requeue_parts(named: tuple[BudgetPeriodCharge, ...], total: float) -> tuple[tuple[float, BudgetPeriod | None], ...]:
    """Splits one entity's buffered total back into per-period amounts plus every remaining amount, however small,
    so the requeued parts always add back up to the total."""
    named_spend: Final = sum(charge["spend"] for charge in named)
    if not named or not _within(total, named_spend):
        return ((total, None),)
    remainder: Final = total - named_spend
    return (
        *((charge["spend"], BudgetPeriod(charge["budget_period_end"], charge["budget_duration"])) for charge in named),
        *(((remainder, None),) if remainder != 0 else ()),
    )


def spend_update_item(
    entity_type: Litellm_EntityType, entity_id: str, cost: float | None, period: BudgetPeriod | None
) -> SpendUpdateQueueItem:
    if period is None:
        return SpendUpdateQueueItem(entity_type=entity_type, entity_id=entity_id, response_cost=cost)
    return SpendUpdateQueueItem(
        entity_type=entity_type,
        entity_id=entity_id,
        response_cost=cost,
        budget_period_end=period.end,
        budget_duration=period.duration,
    )


class ReversalBatch(Protocol):
    def execute_raw(self, query: LiteralString, *args: object) -> None: ...


def queue_period_reversals(
    batcher: ReversalBatch,
    field: BudgetPeriodField,
    totals: Mapping[str, float],
    charges: Sequence[BudgetPeriodCharge],
    *,
    rollover_enabled: bool,
    secret: str | None,
) -> None:
    """Runs after the batch's increments, so each reversal only takes back spend this batch just added. Whether a
    charge's period closed is decided by the database's signed reset record alone, never by this proxy's clock."""
    if rollover_enabled or not secret or not charges:
        return
    for charge, boundary in _signed_boundaries(consistent_charges(charges, field, totals)):
        batcher.execute_raw(
            _REVERSAL_SQL[field],
            charge["entity_id"],
            repr(charge["spend"]),
            boundary,
            _record_signature(secret, field, charge["entity_id"], boundary),
        )


def _signed_boundaries(charges: Iterable[BudgetPeriodCharge]) -> Iterator[tuple[BudgetPeriodCharge, str]]:
    return (
        (charge, boundary)
        for charge in charges
        if (boundary := reset_record_boundary(charge["budget_period_end"])) is not None
    )
