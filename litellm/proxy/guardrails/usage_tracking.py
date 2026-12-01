"""
Track guardrail and policy usage for the dashboard: upsert daily metrics and
insert into SpendLogGuardrailIndex when spend logs are written.
"""

import asyncio
import json
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
from itertools import groupby
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, TypeVar

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.constants import SPEND_LOG_WRITE_BATCH_MAX_BYTES, SPEND_LOG_WRITE_BATCH_MAX_ROWS
from litellm.integrations.custom_guardrail import (
    GuardrailEvaluationMatches,
    guardrail_evaluation_identity,
    guardrail_response_matches_annotation,
)
from litellm.litellm_core_utils.core_helpers import as_object_list, require_attributes
from litellm.litellm_core_utils.llm_cost_calc.guardrail_cost import billed_guardrail_cost_by_unit
from litellm.proxy.db.exception_handler import db_write_never_sent, prisma_parser_failed_on_unreachable_database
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

    from litellm.caching import RedisCache


_UPSERT_RETRY_TIMES: Final = 3
_MAX_PENDING_ROWS: Final = 10_000
_DECODED_METADATA: Final = TypeAdapter(object)
_GUARDRAIL_ENTRIES: Final = TypeAdapter(list[Mapping[str, object]])
_EMPTY_EVALUATION_COUNTS: Final = MappingProxyType(
    {"requests_evaluated": 0, "passed_count": 0, "blocked_count": 0, "flagged_count": 0}
)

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


class GuardrailMetricSnapshot(NamedTuple):
    entry: Mapping[str, object]
    action: tuple[str, str]
    rebuild_key: tuple[object, ...]
    response: object


_PARKED_METRICS_KEY: Final = "litellm_guardrail_metrics_buffer"
_PARKED_METRICS_CAP: Final = 100_000
_PARKED_METRICS_BATCH_SIZE: Final = 1_000
_PARKED_METRICS_ROW: Final = TypeAdapter(tuple[_MetricsKey, dict[str, int]])
_POP_PARKED_METRICS: Final = """
local count = tonumber(ARGV[1])
local rows = redis.call('LRANGE', KEYS[1], 0, count - 1)
redis.call('LTRIM', KEYS[1], count, -1)
return rows
"""


class _UsageUnitCompoundKey(TypedDict):
    guardrail_id: ReadOnly[str]
    date: ReadOnly[str]
    team_id: ReadOnly[str]
    api_key: ReadOnly[str]
    usage_unit: ReadOnly[str]


class _UsageUnitWhereUnique(TypedDict):
    guardrail_id_date_team_id_api_key_usage_unit: ReadOnly[_UsageUnitCompoundKey]


class PendingRollups:
    """Guardrail counts without spend logs and rollup rows awaiting retry."""

    def __init__(self) -> None:
        self.lock: Final = asyncio.Lock()
        self.metrics: Mapping[_MetricsKey, Mapping[str, int]] = MappingProxyType({})
        self.units: Mapping[UsageUnitKey, UsageUnitIncrement] = MappingProxyType({})

    def merge_metrics(self, metrics: Mapping[_MetricsKey, Mapping[str, int]]) -> None:
        self.metrics = _capped(_merged_metric_rows(self.metrics, metrics), "daily metrics")

    def take_metrics(self) -> Mapping[_MetricsKey, Mapping[str, int]]:
        rows: Final = self.metrics
        self.metrics = MappingProxyType({})
        return rows

    def merge_units(self, units: Mapping[UsageUnitKey, UsageUnitIncrement]) -> None:
        self.units = _capped(_merged_unit_rows(self.units, units), "usage unit")

    def take_units(self) -> Mapping[UsageUnitKey, UsageUnitIncrement]:
        rows: Final = self.units
        self.units = MappingProxyType({})
        return rows


_PENDING_ROLLUPS: Final = PendingRollups()

_NO_COUNTERS: Final[Mapping[str, int]] = MappingProxyType({})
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
    base: Mapping[_MetricsKey, Mapping[str, int]], extra: Mapping[_MetricsKey, Mapping[str, int]]
) -> Mapping[_MetricsKey, Mapping[str, int]]:
    def merged_counters(key: _MetricsKey) -> Mapping[str, int]:
        base_counters: Final = base.get(key, _NO_COUNTERS)
        extra_counters: Final = extra.get(key, _NO_COUNTERS)
        return MappingProxyType(
            {
                counter: int(base_counters.get(counter, 0)) + int(extra_counters.get(counter, 0))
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


async def _retryable_upsert_outcomes(
    entries: Iterator[tuple[_RowKey, _RowValue]],
    upsert_row: Callable[[_RowKey, _RowValue], Awaitable[None]],
    label: str,
) -> AsyncIterator[tuple[_RowKey, Exception | asyncio.CancelledError]]:
    for key, value in entries:
        try:
            await upsert_row(key, value)
        except asyncio.CancelledError as cancelled:
            yield key, cancelled
            return
        except Exception as error:
            if db_write_never_sent(error) or prisma_parser_failed_on_unreachable_database(error):
                yield key, error
            else:
                verbose_proxy_logger.warning(
                    "Guardrail usage tracking: %s upsert failed for %s and is not safe to retry (non-fatal): %s",
                    label,
                    key,
                    error,
                )


async def _upsert_rows_with_retry(
    rows: Mapping[_RowKey, _RowValue],
    upsert_row: Callable[[_RowKey, _RowValue], Awaitable[None]],
    label: str,
    sleep: Callable[[float], Awaitable[None]],
    retries_left: int = _UPSERT_RETRY_TIMES,
    *,
    requeue_on_cancel: Callable[[Mapping[_RowKey, _RowValue]], Awaitable[None]] | None = None,
) -> Mapping[_RowKey, _RowValue]:
    """Returns the rows still failing with connection errors once retries exhaust, for requeueing."""
    entries: Final = iter(rows.items())
    outcomes: Final = MappingProxyType(
        {key: error async for key, error in _retryable_upsert_outcomes(entries, upsert_row, label)}
    )
    retryable: Final = MappingProxyType(
        {key: rows[key] for key, error in outcomes.items() if isinstance(error, Exception)}
    )
    cancelled: Final = next((error for error in outcomes.values() if isinstance(error, asyncio.CancelledError)), None)
    if cancelled is not None:
        if requeue_on_cancel is not None:
            # The interrupted write may already have committed.
            await requeue_on_cancel(MappingProxyType({**retryable, **dict(entries)}))
        raise cancelled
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
    try:
        await sleep(2.0 ** (_UPSERT_RETRY_TIMES - retries_left))
    except asyncio.CancelledError:
        if requeue_on_cancel is not None:
            await requeue_on_cancel(retryable)
        raise
    return await _upsert_rows_with_retry(
        retryable, upsert_row, label, sleep, retries_left - 1, requeue_on_cancel=requeue_on_cancel
    )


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


async def _upsert_metrics_row(prisma_client: PrismaClient, key: _MetricsKey, agg: Mapping[str, int]) -> None:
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
            },
            "update": {
                "requests_evaluated": {"increment": n},
                "passed_count": {"increment": int(agg["passed_count"])},
                "blocked_count": {"increment": int(agg["blocked_count"])},
                "flagged_count": {"increment": int(agg["flagged_count"])},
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
    if not logs_to_process and not pending.metrics and not pending.units:
        return
    await _record_guardrail_usage(prisma_client, logs_to_process, sleep, pending)


async def retry_pending_guardrail_usage(
    prisma_client: PrismaClient,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    pending: PendingRollups = _PENDING_ROLLUPS,
) -> None:
    """Retry the daily metrics and usage units a failed rollup left pending, after a spend log pass
    whose written logs carried no guardrail results."""
    await process_spend_logs_guardrail_usage(prisma_client, (), sleep, pending)


def pending_guardrail_metrics_count() -> int:
    return len(_PENDING_ROLLUPS.metrics)


async def park_pending_guardrail_metrics(redis: "RedisCache", pending: PendingRollups = _PENDING_ROLLUPS) -> None:
    async with pending.lock:
        rows: Final = pending.take_metrics()
    if not rows:
        return
    try:
        serialized: Final = tuple(
            _PARKED_METRICS_ROW.dump_json((key, dict(counters))).decode() for key, counters in rows.items()
        )
        size: Final = await redis.async_rpush_and_trim(
            key=_PARKED_METRICS_KEY,
            values=serialized,
            max_len=_PARKED_METRICS_CAP,
        )
        if size > _PARKED_METRICS_CAP:
            verbose_proxy_logger.warning(
                "Redis guardrail metrics buffer dropped %d oldest rows", size - _PARKED_METRICS_CAP
            )
    except (Exception, asyncio.CancelledError):
        async with pending.lock:
            pending.merge_metrics(rows)
        raise


def _decoded_parked_guardrail_metrics(entries: Iterable[object]) -> Iterator[tuple[_MetricsKey, Mapping[str, int]]]:
    for row in entries:
        if isinstance(row, (str, bytes)):
            try:
                yield _PARKED_METRICS_ROW.validate_json(row)
            except ValidationError:
                verbose_proxy_logger.warning("Skipped a malformed row in the Redis guardrail metrics buffer")


def _sum_metric_counters(group: Iterable[tuple[_MetricsKey, Mapping[str, int]]]) -> Mapping[str, int]:
    counters: Final = tuple(counts for _, counts in group)
    return MappingProxyType(
        {column: sum(counts.get(column, 0) for counts in counters) for column in _EMPTY_EVALUATION_COUNTS}
    )


async def recover_parked_guardrail_metrics(redis: "RedisCache", pending: PendingRollups = _PENDING_ROLLUPS) -> None:
    async def recover() -> None:
        pop_batch: Final = redis.async_register_script(_POP_PARKED_METRICS)
        encoded: Final = await pop_batch(keys=(_PARKED_METRICS_KEY,), args=(_PARKED_METRICS_BATCH_SIZE,))
        decoded: Final = sorted(
            _decoded_parked_guardrail_metrics(as_object_list(encoded) or ()), key=lambda row: row[0]
        )
        if decoded:
            rows: Final = MappingProxyType(
                {key: _sum_metric_counters(group) for key, group in groupby(decoded, key=lambda row: row[0])}
            )
            async with pending.lock:
                pending.merge_metrics(rows)

    task: Final = asyncio.create_task(recover())
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        # Merge any popped rows before the shutdown drain can park pending counts.
        await task
        raise


def _guardrail_evaluations(
    entries: Sequence[Mapping[str, object]],
) -> Iterator[tuple[Mapping[str, object], str, str, object]]:
    ids_by_name: Final = {
        e["guardrail_name"]: e["guardrail_id"]
        for e in entries
        if e.get("guardrail_id") and isinstance(e.get("guardrail_name"), str) and e["guardrail_name"]
    }
    for entry in entries:
        raw_name = entry.get("guardrail_name")
        guardrail_name = raw_name if isinstance(raw_name, str) else ""
        guardrail_id = entry.get("guardrail_id") or ids_by_name.get(guardrail_name) or guardrail_name
        if isinstance(guardrail_id, str) and guardrail_id:
            yield entry, guardrail_id, guardrail_status_to_action(entry.get("guardrail_status")), entry.get("policy_id")


def _count_evaluation(counters: Mapping[str, int], action: str) -> Mapping[str, int]:
    column: Final = f"{action}_count"
    return {**counters, "requests_evaluated": counters["requests_evaluated"] + 1, column: counters[column] + 1}


def _evaluation_counts(actions: Iterable[str]) -> Mapping[str, int]:
    evaluations: Final = tuple(actions)
    return MappingProxyType(
        {
            "requests_evaluated": len(evaluations),
            "passed_count": evaluations.count("passed"),
            "blocked_count": evaluations.count("blocked"),
            "flagged_count": evaluations.count("flagged"),
        }
    )


async def queue_unlogged_guardrail_metrics(
    guardrail_information: object,
    start_time: datetime,
    pending: PendingRollups = _PENDING_ROLLUPS,
) -> None:
    await queue_guardrail_metric_actions(guardrail_metric_actions(guardrail_information), start_time, pending)


def guardrail_metric_actions(guardrail_information: object) -> tuple[tuple[str, str], ...]:
    if not guardrail_information:
        return ()
    return _guardrail_metric_actions(_GUARDRAIL_ENTRIES.validate_python(guardrail_information))


async def queue_guardrail_metric_actions(
    actions: Iterable[tuple[str, str]],
    start_time: datetime,
    pending: PendingRollups = _PENDING_ROLLUPS,
    *,
    kept_row_evaluations: Iterable[tuple[str, str]] = (),
) -> None:
    date: Final = _date_str(start_time)
    unlogged: Final = Counter(actions) - Counter(kept_row_evaluations)
    counts: Final = MappingProxyType(
        {
            _MetricsKey(guardrail_id, date): _evaluation_counts(action for _, action in group)
            for guardrail_id, group in groupby(sorted(unlogged.elements()), key=lambda evaluation: evaluation[0])
        }
    )
    if counts:
        async with pending.lock:
            pending.merge_metrics(counts)


def spend_log_guardrail_actions(payload: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    return _guardrail_metric_actions(_parse_guardrail_info_from_payload(payload))


def _snapshot_guardrail_response(response: object) -> object:
    try:
        return deepcopy(response)
    except Exception:  # noqa: BLE001  # custom response copy hooks may raise arbitrary exceptions
        return object()


def guardrail_metric_snapshots(
    entries: Sequence[Mapping[str, object]],
) -> tuple[GuardrailMetricSnapshot, ...]:
    return tuple(
        GuardrailMetricSnapshot(
            entry,
            (guardrail_id, action),
            (
                entry.get("guardrail_name"),
                entry.get("guardrail_provider"),
                entry.get("guardrail_mode"),
                entry.get("start_time"),
                entry.get("end_time"),
            ),
            _snapshot_guardrail_response(entry.get("guardrail_response")),
        )
        for entry, guardrail_id, action, _ in _guardrail_evaluations(entries)
        if action != "not_run"
    )


def covered_guardrail_actions(
    payload: Mapping[str, object],
    before: Sequence[GuardrailMetricSnapshot],
    current: Sequence[Mapping[str, object]],
) -> tuple[tuple[str, str], ...]:
    kept: Final = Counter(spend_log_guardrail_actions(payload))
    originals: Final = dict(enumerate(before))
    current_snapshots: Final = guardrail_metric_snapshots(current)
    replaced: Final[list[tuple[str, str]]] = []  # mutable-ok: collect matched occurrences in one pass
    rebuilt: Final[list[GuardrailMetricSnapshot]] = []  # mutable-ok: match stable identities first
    for snapshot in current_snapshots:
        if kept[snapshot.action] <= 0:
            continue
        identity = guardrail_evaluation_identity(snapshot.entry)
        index = next(
            (i for i, original in originals.items() if guardrail_evaluation_identity(original.entry) == identity), None
        )
        if index is not None:
            kept[snapshot.action] -= 1
            replaced.append(originals.pop(index).action)
        elif isinstance(identity, int):
            rebuilt.append(snapshot)
    if not rebuilt or not originals:
        return (*kept.elements(), *replaced)
    same_outcomes: Final = _rebuilt_guardrail_candidates(originals, rebuilt, same_outcome=True)
    matches: Final = GuardrailEvaluationMatches(same_outcomes)
    unmatched: Final[list[int]] = []  # mutable-ok: collect positions for the expanded matching pass
    for position, snapshot in enumerate(rebuilt):
        if kept[snapshot.action] <= 0:
            continue
        if matches.match(position):
            kept[snapshot.action] -= 1
        else:
            unmatched.append(position)
    if unmatched:
        changed_outcomes: Final = _rebuilt_guardrail_candidates(originals, rebuilt, same_outcome=False)
        expanded: Final = tuple(same + changed for same, changed in zip(same_outcomes, changed_outcomes, strict=True))
        for position in unmatched:
            action = rebuilt[position].action
            if kept[action] > 0 and matches.match(position, expanded_candidates=expanded):
                kept[action] -= 1
    replaced.extend(originals[i].action for i in matches.matched_originals)
    return (*kept.elements(), *replaced)


def _rebuilt_guardrail_candidates(
    originals: Mapping[int, GuardrailMetricSnapshot],
    rebuilt: Sequence[GuardrailMetricSnapshot],
    *,
    same_outcome: bool,
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(
            sorted(
                (
                    i
                    for i, original in originals.items()
                    if _rebuilt_guardrail_matches(original, snapshot, same_outcome=same_outcome)
                ),
                key=lambda i: (
                    originals[i].response != snapshot.response,
                    originals[i].action[0] != snapshot.action[0],
                ),
            )
        )
        for snapshot in rebuilt
    )


def _rebuilt_guardrail_matches(
    original: GuardrailMetricSnapshot, snapshot: GuardrailMetricSnapshot, *, same_outcome: bool
) -> bool:
    if original.rebuild_key != snapshot.rebuild_key or (original.action[1] == snapshot.action[1]) != same_outcome:
        return False
    if same_outcome:
        return guardrail_response_matches_annotation(original.response, snapshot.response)
    return original.response == snapshot.response


async def queue_suppressed_spend_log_guardrail_metrics(rows: Sequence[Mapping[str, object]]) -> None:
    for row in rows:
        start_time = _parse_payload_start_time(row)
        if start_time is not None:
            try:
                await queue_guardrail_metric_actions(spend_log_guardrail_actions(row), start_time)
            except (AttributeError, TypeError, ValueError):
                verbose_proxy_logger.warning("Skipped malformed spend-log evaluations for the Guardrails Monitor")


def _guardrail_metric_actions(entries: Sequence[Mapping[str, object]]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (guardrail_id, action) for _, guardrail_id, action, _ in _guardrail_evaluations(entries) if action != "not_run"
    )


async def _record_guardrail_usage(
    prisma_client: PrismaClient,
    logs_to_process: Sequence[Mapping[str, object]],
    sleep: Callable[[float], Awaitable[None]],
    pending: PendingRollups,
) -> None:
    # Aggregate daily metrics by (guardrail_id, date). Latency/score metrics dropped.
    daily_guardrail: Final = dict[_MetricsKey, Mapping[str, int]]()
    index_rows_by_key: Final[dict[tuple[str, str], dict[str, object]]] = {}

    for payload in (row for row in logs_to_process if row.get("accounting_log_disabled") is not True):
        request_id = payload.get("request_id")
        start_time = _parse_payload_start_time(payload)
        if not isinstance(request_id, str) or not request_id or start_time is None:
            continue
        date_key = _date_str(start_time)

        for _, guardrail_id, action, policy_id in _guardrail_evaluations(_parse_guardrail_info_from_payload(payload)):
            if action != "not_run":
                key = _MetricsKey(guardrail_id, date_key)
                daily_guardrail[key] = _count_evaluation(daily_guardrail.get(key, _EMPTY_EVALUATION_COUNTS), action)
            prior = index_rows_by_key.get((request_id, guardrail_id))
            if prior is None or (prior["policy_id"] is None and policy_id is not None):
                index_rows_by_key[(request_id, guardrail_id)] = {
                    "request_id": request_id,
                    "guardrail_id": guardrail_id,
                    "policy_id": policy_id,
                    "start_time": start_time,
                }
    index_rows: Final = tuple(index_rows_by_key.values())

    evaluated_metrics: Final = MappingProxyType(
        {key: agg for key, agg in daily_guardrail.items() if int(agg["requests_evaluated"]) > 0}
    )
    evaluated_units: Final = _sum_usage_unit_increments(
        tuple(row for row in logs_to_process if "accounting_payload" not in row)
    )

    async def requeue_metrics(rows: Mapping[_MetricsKey, Mapping[str, int]]) -> None:
        async with pending.lock:
            pending.merge_metrics(rows)

    async def requeue_units(rows: Mapping[UsageUnitKey, UsageUnitIncrement]) -> None:
        async with pending.lock:
            pending.merge_units(rows)

    try:
        try:
            for statement_rows in spend_log_write_batches(
                index_rows, SPEND_LOG_WRITE_BATCH_MAX_BYTES, SPEND_LOG_WRITE_BATCH_MAX_ROWS
            ):
                try:
                    await SpendLogGuardrailIndexRepository(prisma_client).table.create_many(
                        data=statement_rows, skip_duplicates=True
                    )
                except Exception as e:
                    verbose_proxy_logger.debug("Guardrail usage tracking: index create_many skipped: %s", e)
        except asyncio.CancelledError:
            await requeue_metrics(evaluated_metrics)
            await requeue_units(evaluated_units)
            raise

        async with pending.lock:
            metrics_rows: Final = _merged_metric_rows(pending.take_metrics(), evaluated_metrics)
        try:
            failed_metrics: Final = await _upsert_rows_with_retry(
                metrics_rows,
                partial(_upsert_metrics_row, prisma_client),
                "daily metrics",
                sleep,
                requeue_on_cancel=requeue_metrics,
            )
            if failed_metrics:
                await requeue_metrics(failed_metrics)
        except asyncio.CancelledError:
            await requeue_units(evaluated_units)
            raise

        async with pending.lock:
            unit_rows: Final = _merged_unit_rows(pending.take_units(), evaluated_units)
        failed_units: Final = await _upsert_rows_with_retry(
            unit_rows,
            partial(upsert_usage_unit_row, prisma_client),
            "usage unit",
            sleep,
            requeue_on_cancel=requeue_units,
        )
        if failed_units:
            await requeue_units(failed_units)
    except Exception as e:
        verbose_proxy_logger.warning("Guardrail usage tracking failed (non-fatal): %s", e)
