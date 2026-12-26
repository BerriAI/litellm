"""
Track guardrail and policy usage for the dashboard: upsert daily metrics and
insert into SpendLogGuardrailIndex when spend logs are written.
"""

import asyncio
import json
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from functools import partial
from itertools import groupby
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, TypeVar

from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    REPLAYED_REASONING_GUARDRAIL_SCOPE,
    SPEND_LOG_WRITE_BATCH_MAX_BYTES,
    SPEND_LOG_WRITE_BATCH_MAX_ROWS,
)
from litellm.cost.shared.guardrail_cost import billed_guardrail_cost_by_unit
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.proxy._types import DB_RETRY_SAFE_ERROR_TYPES
from litellm.proxy.db.spend_log_batching import spend_log_write_batches
from litellm.proxy.utils import PrismaClient
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import (
    DailyGuardrailMetricsRepository,
    DailyGuardrailUsageUnitsRepository,
    SpendLogGuardrailIndexRepository,
)

if TYPE_CHECKING:
    from prisma import types as prisma_types


_UPSERT_RETRY_TIMES: Final = 3
_MAX_PENDING_ROWS: Final = 10_000
_DECODED_METADATA: Final = TypeAdapter(object)
_MAX_TIMED_DURATION_SECONDS: Final = 86_400.0
_LATENCY_COLUMNS: Final = ("total_latency_ms", "latency_count")
_UPSERT_COUNTS_ONLY_SQL: Final = """
INSERT INTO "LiteLLM_DailyGuardrailMetrics"
    ("guardrail_id", "date", "requests_evaluated", "passed_count", "blocked_count", "flagged_count",
     "created_at", "updated_at")
VALUES ($1, $2, $3, $4, $5, $6, NOW(), NOW())
ON CONFLICT ("guardrail_id", "date") DO UPDATE SET
    "requests_evaluated" = "LiteLLM_DailyGuardrailMetrics"."requests_evaluated" + EXCLUDED."requests_evaluated",
    "passed_count" = "LiteLLM_DailyGuardrailMetrics"."passed_count" + EXCLUDED."passed_count",
    "blocked_count" = "LiteLLM_DailyGuardrailMetrics"."blocked_count" + EXCLUDED."blocked_count",
    "flagged_count" = "LiteLLM_DailyGuardrailMetrics"."flagged_count" + EXCLUDED."flagged_count",
    "updated_at" = NOW()
"""

_RowKey = TypeVar("_RowKey")
_RowValue = TypeVar("_RowValue")


class UsageUnitKey(NamedTuple):
    guardrail_id: str
    date: str
    team_id: str
    api_key: str
    usage_unit: str


class UsageUnitIncrement(NamedTuple):
    units: int
    cost: float
    """USD for the priced share of units."""
    untracked_units: int
    """Units recorded with no known price, the share cost leaves out."""


def _usage_unit_key(entry: tuple[UsageUnitKey, UsageUnitIncrement]) -> UsageUnitKey:
    return entry[0]


def _usage_unit_increment(units: int, cost: float | None) -> UsageUnitIncrement:
    if cost is None:
        return UsageUnitIncrement(units=units, cost=0.0, untracked_units=units)
    return UsageUnitIncrement(units=units, cost=cost, untracked_units=0)


class _MetricsKey(NamedTuple):
    guardrail_id: str
    date: str


class _Evaluation(NamedTuple):
    guardrail_id: str
    mode: str
    action: str
    duration: float | None
    replayed_reasoning: bool


_ACTION_SEVERITY: Final = MappingProxyType({"passed": 0, "flagged": 1, "blocked": 2})


class _UsageUnitCompoundKey(TypedDict):
    guardrail_id: ReadOnly[str]
    date: ReadOnly[str]
    team_id: ReadOnly[str]
    api_key: ReadOnly[str]
    usage_unit: ReadOnly[str]


class _UsageUnitWhereUnique(TypedDict):
    guardrail_id_date_team_id_api_key_usage_unit: ReadOnly[_UsageUnitCompoundKey]


class PendingRollups:
    """Rollup rows whose connection-error retries exhausted, held for the next flush."""

    def __init__(self) -> None:
        self.lock: Final = asyncio.Lock()
        self.metrics: Mapping[_MetricsKey, Mapping[str, float]] = MappingProxyType({})
        self.units: Mapping[UsageUnitKey, UsageUnitIncrement] = MappingProxyType({})


_PENDING_ROLLUPS: Final = PendingRollups()

_NO_COUNTERS: Final[Mapping[str, float]] = MappingProxyType({})
_NO_INCREMENT: Final = UsageUnitIncrement(units=0, cost=0.0, untracked_units=0)


def _merged_keys(base: Mapping[_RowKey, object], extra: Mapping[_RowKey, object]) -> tuple[_RowKey, ...]:
    return (*base, *(key for key in extra if key not in base))


def _summed_increments(increments: Iterable[UsageUnitIncrement]) -> UsageUnitIncrement:
    materialized: Final = tuple(increments)
    return UsageUnitIncrement(
        units=sum(i.units for i in materialized),
        cost=sum(i.cost for i in materialized),
        untracked_units=sum(i.untracked_units for i in materialized),
    )


def _merged_unit_rows(
    base: Mapping[UsageUnitKey, UsageUnitIncrement], extra: Mapping[UsageUnitKey, UsageUnitIncrement]
) -> Mapping[UsageUnitKey, UsageUnitIncrement]:
    return MappingProxyType(
        {
            key: _summed_increments((base.get(key, _NO_INCREMENT), extra.get(key, _NO_INCREMENT)))
            for key in _merged_keys(base, extra)
        }
    )


def _merged_metric_rows(
    base: Mapping[_MetricsKey, Mapping[str, float]], extra: Mapping[_MetricsKey, Mapping[str, float]]
) -> Mapping[_MetricsKey, Mapping[str, float]]:
    def merged_counters(key: _MetricsKey) -> Mapping[str, float]:
        base_counters: Final = base.get(key, _NO_COUNTERS)
        extra_counters: Final = extra.get(key, _NO_COUNTERS)
        return MappingProxyType(
            {
                counter: base_counters.get(counter, 0) + extra_counters.get(counter, 0)
                for counter in _merged_keys(base_counters, extra_counters)
            }
        )

    return MappingProxyType({key: merged_counters(key) for key in _merged_keys(base, extra)})


def _capped(rows: Mapping[_RowKey, _RowValue], label: str) -> Mapping[_RowKey, _RowValue]:
    if len(rows) <= _MAX_PENDING_ROWS:
        return rows
    verbose_proxy_logger.warning(
        "Guardrail usage tracking: pending %s requeue exceeds %d rows; dropping the %d oldest (non-fatal)",
        label,
        _MAX_PENDING_ROWS,
        len(rows) - _MAX_PENDING_ROWS,
    )
    return MappingProxyType(dict(tuple(rows.items())[len(rows) - _MAX_PENDING_ROWS :]))


async def _attempt_upsert(
    upsert_row: Callable[[_RowKey, _RowValue], Awaitable[None]], key: _RowKey, value: _RowValue
) -> Exception | None:
    try:
        await upsert_row(key, value)
    except Exception as error:
        return error
    return None


async def _upsert_rows_with_retry(
    rows: Mapping[_RowKey, _RowValue],
    upsert_row: Callable[[_RowKey, _RowValue], Awaitable[None]],
    label: str,
    sleep: Callable[[float], Awaitable[None]],
    retries_left: int = _UPSERT_RETRY_TIMES,
) -> Mapping[_RowKey, _RowValue]:
    """Returns the rows still failing with connection errors once retries exhaust, for requeueing."""
    outcomes: Final = {key: await _attempt_upsert(upsert_row, key, value) for key, value in rows.items()}
    for key, error in outcomes.items():
        if error is not None and not isinstance(error, DB_RETRY_SAFE_ERROR_TYPES):
            verbose_proxy_logger.warning(
                "Guardrail usage tracking: %s upsert failed for %s and is not safe to retry (non-fatal): %s",
                label,
                key,
                error,
            )
    retryable: Final = MappingProxyType(
        {key: rows[key] for key, error in outcomes.items() if isinstance(error, DB_RETRY_SAFE_ERROR_TYPES)}
    )
    if not retryable:
        return MappingProxyType({})
    if retries_left == 0:
        for key in retryable:
            verbose_proxy_logger.warning(
                "Guardrail usage tracking: %s upsert failed for %s after %d retries; requeued for the next flush "
                "(non-fatal): %s",
                label,
                key,
                _UPSERT_RETRY_TIMES,
                outcomes[key],
            )
        return retryable
    await sleep(2.0 ** (_UPSERT_RETRY_TIMES - retries_left))
    return await _upsert_rows_with_retry(retryable, upsert_row, label, sleep, retries_left - 1)


class _GuardrailStatusText(Protocol):
    def lower(self) -> str: ...


def guardrail_status_to_action(status: object) -> str:
    """Map StandardLogging guardrail_status to blocked/passed/flagged/not_run."""
    if not status:
        return "passed"
    s: Final = require_attributes(status, _GuardrailStatusText, "lower").lower()
    if s == "not_run":
        return "not_run"
    if "intervened" in s or "block" in s:
        return "blocked"
    if "flagged" in s or "fail" in s or "error" in s:
        return "flagged"
    return "passed"


def _parse_guardrail_info_from_payload(payload: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    """Extract guardrail_information from spend log payload metadata."""
    meta = payload.get("metadata")
    if not meta:
        return []
    if isinstance(meta, str):
        try:
            meta = _DECODED_METADATA.validate_python(json.loads(meta))
        except (json.JSONDecodeError, TypeError):
            return []
    if not isinstance(meta, dict):
        return []
    info: Final = meta.get("guardrail_information") or meta.get("standard_logging_guardrail_information")
    if not isinstance(info, list):
        return []
    return info


def _entry_guardrail_id(entry: Mapping[str, object], ids_by_name: Mapping[object, object]) -> str | None:
    raw_name: Final = entry.get("guardrail_name")
    guardrail_name: Final = raw_name if isinstance(raw_name, str) else ""
    guardrail_id: Final = entry.get("guardrail_id") or ids_by_name.get(guardrail_name) or guardrail_name
    return guardrail_id if isinstance(guardrail_id, str) and guardrail_id else None


def _timed_duration(entry: Mapping[str, object]) -> float | None:
    duration: Final = entry.get("duration")
    if isinstance(duration, int | float) and 0 <= duration <= _MAX_TIMED_DURATION_SECONDS:
        return float(duration)
    return None


def _evaluation(entry: Mapping[str, object], guardrail_id: str) -> _Evaluation:
    return _Evaluation(
        guardrail_id=guardrail_id,
        mode=json.dumps(entry.get("guardrail_mode"), sort_keys=True, default=str),
        action=guardrail_status_to_action(entry.get("guardrail_status")),
        duration=_timed_duration(entry),
        replayed_reasoning=entry.get("guardrail_scope") == REPLAYED_REASONING_GUARDRAIL_SCOPE,
    )


def _with_reasoning_scan(evaluation: _Evaluation, reasoning_scans: Sequence[_Evaluation]) -> _Evaluation:
    evaluations: Final = (evaluation, *reasoning_scans)
    durations: Final = tuple(scan.duration for scan in evaluations if scan.duration is not None)
    return evaluation._replace(
        action=max((scan.action for scan in evaluations), key=_ACTION_SEVERITY.__getitem__),
        duration=max(durations) if durations else None,
    )


def _evaluation_key(evaluation: _Evaluation) -> tuple[str, str]:
    return evaluation.guardrail_id, evaluation.mode


def _request_evaluations(evaluations: Sequence[_Evaluation]) -> tuple[_Evaluation, ...]:
    """One evaluation per guardrail run on a request: a guardrail's separate replayed reasoning scan
    counts as part of its main run, a block in either scope blocking the request."""
    ran: Final = tuple(evaluation for evaluation in evaluations if evaluation.action != "not_run")
    main: Final = tuple(evaluation for evaluation in ran if not evaluation.replayed_reasoning)
    reasoning: Final = tuple(evaluation for evaluation in ran if evaluation.replayed_reasoning)
    first_main: Final = MappingProxyType(
        {_evaluation_key(evaluation): index for index, evaluation in reversed(tuple(enumerate(main)))}
    )
    return (
        *(
            _with_reasoning_scan(
                evaluation, tuple(scan for scan in reasoning if first_main.get(_evaluation_key(scan)) == index)
            )
            for index, evaluation in enumerate(main)
        ),
        *(scan for scan in reasoning if _evaluation_key(scan) not in first_main),
    )


def _date_str(dt: datetime) -> str:
    """YYYY-MM-DD in UTC."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d")


def _parse_payload_start_time(payload: Mapping[str, object]) -> datetime | None:
    start_time: Final = payload.get("startTime")
    if isinstance(start_time, datetime):
        return start_time
    if not isinstance(start_time, str):
        return None
    try:
        return datetime.fromisoformat(start_time.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def _iter_usage_unit_increments(
    logs_to_process: Sequence[Mapping[str, object]],
) -> Iterator[tuple[UsageUnitKey, UsageUnitIncrement]]:
    for payload in logs_to_process:
        start_time = _parse_payload_start_time(payload)
        if not payload.get("request_id") or start_time is None:
            continue
        date_key = _date_str(start_time)
        team_id = str(payload.get("team_id") or "")
        api_key = str(payload.get("api_key") or "")
        for entry in _parse_guardrail_info_from_payload(payload):
            guardrail_id = str(entry.get("guardrail_id") or entry.get("guardrail_name") or "")
            usage = entry.get("guardrail_usage")
            if not guardrail_id or not isinstance(usage, dict):
                continue
            cost_by_unit = billed_guardrail_cost_by_unit(entry)
            for unit_name, units in usage.items():
                if isinstance(units, int) and not isinstance(units, bool) and units > 0:
                    key = UsageUnitKey(guardrail_id, date_key, team_id, api_key, str(unit_name))
                    cost = cost_by_unit.get(str(unit_name)) if cost_by_unit is not None else None
                    yield key, _usage_unit_increment(units=units, cost=cost)


def _sum_usage_unit_increments(
    logs_to_process: Sequence[Mapping[str, object]],
) -> Mapping[UsageUnitKey, UsageUnitIncrement]:
    ordered: Final = sorted(_iter_usage_unit_increments(logs_to_process), key=_usage_unit_key)
    return MappingProxyType(
        {
            key: _summed_increments(increment for _, increment in group)
            for key, group in groupby(ordered, key=_usage_unit_key)
        }
    )


class GuardrailUsageDatabase(Protocol):
    @property
    def litellm_dailyguardrailusageunits(self) -> TableActions[object]: ...


async def upsert_usage_unit_row(
    prisma_client: PrismaClient,
    key: UsageUnitKey,
    increment: UsageUnitIncrement,
    outer_transaction: GuardrailUsageDatabase | None = None,
) -> None:
    row: Final[prisma_types.LiteLLM_DailyGuardrailUsageUnitsCreateInput] = {
        "guardrail_id": key.guardrail_id,
        "date": key.date,
        "team_id": key.team_id,
        "api_key": key.api_key,
        "usage_unit": key.usage_unit,
        "units": increment.units,
        "cost": increment.cost,
        "untracked_units": increment.untracked_units,
    }
    where: Final[_UsageUnitWhereUnique] = {
        "guardrail_id_date_team_id_api_key_usage_unit": {
            "guardrail_id": key.guardrail_id,
            "date": key.date,
            "team_id": key.team_id,
            "api_key": key.api_key,
            "usage_unit": key.usage_unit,
        }
    }
    # A row written before the cost column has NULL cost, and NULL + x stays NULL, so it keeps reading as unknown
    data: Final[prisma_types.LiteLLM_DailyGuardrailUsageUnitsUpsertInput] = {
        "create": row,
        "update": {
            "units": {"increment": increment.units},
            "cost": {"increment": increment.cost},
            "untracked_units": {"increment": increment.untracked_units},
        },
    }
    table: Final = (
        outer_transaction.litellm_dailyguardrailusageunits
        if outer_transaction is not None
        else DailyGuardrailUsageUnitsRepository(prisma_client).table
    )
    await table.upsert(where=where, data=data)


def latency_columns_are_missing(error: Exception) -> bool:
    """True when the database predates the migration that adds the daily latency columns."""
    message: Final = str(error)
    return "does not exist" in message and any(column in message for column in _LATENCY_COLUMNS)


async def _upsert_metrics_row(prisma_client: PrismaClient, key: _MetricsKey, agg: Mapping[str, float]) -> None:
    try:
        await _upsert_metrics_row_with_latency(prisma_client, key, agg)
    except Exception as e:
        if not latency_columns_are_missing(e):
            raise
        await prisma_client.db.execute_raw(
            _UPSERT_COUNTS_ONLY_SQL,
            key.guardrail_id,
            key.date,
            int(agg["requests_evaluated"]),
            int(agg["passed_count"]),
            int(agg["blocked_count"]),
            int(agg["flagged_count"]),
        )


async def _upsert_metrics_row_with_latency(
    prisma_client: PrismaClient, key: _MetricsKey, agg: Mapping[str, float]
) -> None:
    n: Final = int(agg["requests_evaluated"])
    await DailyGuardrailMetricsRepository(prisma_client).table.upsert(
        where={"guardrail_id_date": {"guardrail_id": key.guardrail_id, "date": key.date}},
        data={
            "create": {
                "guardrail_id": key.guardrail_id,
                "date": key.date,
                "requests_evaluated": n,
                "passed_count": int(agg["passed_count"]),
                "blocked_count": int(agg["blocked_count"]),
                "flagged_count": int(agg["flagged_count"]),
                "total_latency_ms": agg["total_latency_ms"],
                "latency_count": int(agg["latency_count"]),
            },
            "update": {
                "requests_evaluated": {"increment": n},
                "passed_count": {"increment": int(agg["passed_count"])},
                "blocked_count": {"increment": int(agg["blocked_count"])},
                "flagged_count": {"increment": int(agg["flagged_count"])},
                "total_latency_ms": {"increment": agg["total_latency_ms"]},
                "latency_count": {"increment": int(agg["latency_count"])},
            },
        },
    )


async def process_spend_logs_guardrail_usage(
    prisma_client: PrismaClient,
    logs_to_process: Sequence[Mapping[str, object]],
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    pending: PendingRollups = _PENDING_ROLLUPS,
) -> None:
    """
    After spend logs are written: update DailyGuardrailMetrics and insert
    SpendLogGuardrailIndex rows from guardrail_information in each payload.
    """
    if not logs_to_process:
        return
    await _record_guardrail_usage(prisma_client, logs_to_process, sleep, pending)


async def retry_pending_guardrail_usage(
    prisma_client: PrismaClient,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    pending: PendingRollups = _PENDING_ROLLUPS,
) -> None:
    """Retry the daily metrics and usage units a failed rollup left pending, after a spend log pass
    whose written logs carried no guardrail results."""
    await _record_guardrail_usage(prisma_client, (), sleep, pending)


async def _record_guardrail_usage(
    prisma_client: PrismaClient,
    logs_to_process: Sequence[Mapping[str, object]],
    sleep: Callable[[float], Awaitable[None]],
    pending: PendingRollups,
) -> None:
    daily_guardrail: Final[dict[_MetricsKey, dict[str, float]]] = defaultdict(
        lambda: {
            "requests_evaluated": 0,
            "passed_count": 0,
            "blocked_count": 0,
            "flagged_count": 0,
            "total_latency_ms": 0.0,
            "latency_count": 0,
        }
    )
    index_rows_by_key: Final[dict[tuple[str, str], dict[str, object]]] = {}

    for payload in (row for row in logs_to_process if row.get("accounting_log_disabled") is not True):
        request_id = payload.get("request_id")
        start_time = _parse_payload_start_time(payload)
        if not isinstance(request_id, str) or not request_id or start_time is None:
            continue
        date_key = _date_str(start_time)

        entries = _parse_guardrail_info_from_payload(payload)
        ids_by_name = MappingProxyType(
            {
                e["guardrail_name"]: e["guardrail_id"]
                for e in entries
                if e.get("guardrail_id") and isinstance(e.get("guardrail_name"), str) and e["guardrail_name"]
            }
        )
        identified = tuple(
            (entry, guardrail_id)
            for entry in entries
            if (guardrail_id := _entry_guardrail_id(entry, ids_by_name)) is not None
        )
        for evaluation in _request_evaluations(
            tuple(_evaluation(entry, guardrail_id) for entry, guardrail_id in identified)
        ):
            key = _MetricsKey(evaluation.guardrail_id, date_key)
            daily_guardrail[key]["requests_evaluated"] += 1
            if evaluation.action == "passed":
                daily_guardrail[key]["passed_count"] += 1
            elif evaluation.action == "blocked":
                daily_guardrail[key]["blocked_count"] += 1
            else:
                daily_guardrail[key]["flagged_count"] += 1
            if evaluation.duration is not None:
                daily_guardrail[key]["total_latency_ms"] += evaluation.duration * 1000
                daily_guardrail[key]["latency_count"] += 1
        for entry, guardrail_id in identified:
            policy_id = entry.get("policy_id")
            prior = index_rows_by_key.get((request_id, guardrail_id))
            if prior is None or (prior["policy_id"] is None and policy_id is not None):
                index_rows_by_key[(request_id, guardrail_id)] = {
                    "request_id": request_id,
                    "guardrail_id": guardrail_id,
                    "policy_id": policy_id,
                    "start_time": start_time,
                }
    index_rows: Final = tuple(index_rows_by_key.values())

    async with pending.lock:
        pending_metrics: Final = pending.metrics
        pending_units: Final = pending.units
        pending.metrics = MappingProxyType({})
        pending.units = MappingProxyType({})

    evaluated_metrics: Final = MappingProxyType(
        {key: agg for key, agg in daily_guardrail.items() if int(agg["requests_evaluated"]) > 0}
    )
    metrics_rows: Final = _merged_metric_rows(pending_metrics, evaluated_metrics)
    unit_rows: Final = _merged_unit_rows(
        pending_units,
        _sum_usage_unit_increments(tuple(row for row in logs_to_process if "accounting_payload" not in row)),
    )

    if not metrics_rows and not index_rows and not unit_rows:
        return

    try:
        index_table: Final = SpendLogGuardrailIndexRepository(prisma_client).table
        for statement_rows in spend_log_write_batches(
            index_rows, SPEND_LOG_WRITE_BATCH_MAX_BYTES, SPEND_LOG_WRITE_BATCH_MAX_ROWS
        ):
            try:
                await index_table.create_many(data=statement_rows, skip_duplicates=True)
            except Exception as e:
                verbose_proxy_logger.debug("Guardrail usage tracking: index create_many skipped: %s", e)

        failed_metrics: Final = await _upsert_rows_with_retry(
            metrics_rows, partial(_upsert_metrics_row, prisma_client), "daily metrics", sleep
        )
        failed_units: Final = await _upsert_rows_with_retry(
            unit_rows, partial(upsert_usage_unit_row, prisma_client), "usage unit", sleep
        )
        if failed_metrics or failed_units:
            async with pending.lock:
                pending.metrics = _capped(_merged_metric_rows(pending.metrics, failed_metrics), "daily metrics")
                pending.units = _capped(_merged_unit_rows(pending.units, failed_units), "usage unit")
    except Exception as e:
        verbose_proxy_logger.warning("Guardrail usage tracking failed (non-fatal): %s", e)
