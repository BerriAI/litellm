import asyncio
import json
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from enum import Enum
from functools import cache
from io import BytesIO
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import TypeAdapter, ValidationError
from typing_extensions import TypeIs

from litellm._logging import verbose_proxy_logger
from litellm.integrations.clickhouse.clickhouse_spend_logger import spend_log_row_from_payload
from litellm.integrations.clickhouse.spend_log_types import SpendLogPayload, SpendLogRecord
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.lens.collection import CollectionDecision, LensSubject
from litellm.integrations.lens.policy import (
    LensLoggingPolicy,
    lens_owner_restrictions,
    lens_policy_for_call,
    managed_collection_active,
    managed_decisions,
)

if TYPE_CHECKING:
    from prometheus_client import Counter as PrometheusCounter

MAX_EVENT_BYTES: Final = 1024 * 1024
MAX_BUFFER_BYTES: Final = 32 * 1024 * 1024
MAX_BUFFER_EVENTS: Final = 1000
MAX_BATCH_BYTES: Final = 4 * 1024 * 1024
SHUTDOWN_SECONDS: Final = 3.0
MANAGED_BATCH_SECONDS: Final = 0.25
_PAYLOAD: Final = TypeAdapter(SpendLogPayload)
_EXPORTED_FIELDS: Final = frozenset(SpendLogPayload.__annotations__) - {"messages", "response"}
_ROW: Final = TypeAdapter(dict[str, object])
_CONTENT_METADATA: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "mcp_tool_call_metadata": frozenset(("arguments", "result")),
        "vector_store_request_metadata": frozenset(("query", "vector_store_search_response")),
    }
)


class ExportFailure(Enum):
    TOO_LARGE = "record exceeds the export budget"
    INVALID = "record cannot be serialized"


def _is_mapping(
    value: object,
) -> TypeIs[Mapping[object, object]]:  # guard-ok: bounds arbitrary callback mappings before validation
    return isinstance(value, Mapping)


def _is_sequence(
    value: object,
) -> TypeIs[Sequence[object]]:  # guard-ok: bounds arbitrary callback sequences before validation
    return isinstance(value, (tuple, list))


def _check_size(value: object, remaining: int, depth: int = 0) -> int | ExportFailure:
    if remaining <= 0 or depth > 32:
        return ExportFailure.TOO_LARGE
    if isinstance(value, str):
        if len(value) > remaining:
            return ExportFailure.TOO_LARGE
        try:
            return remaining - len(value.encode())
        except UnicodeError:
            return ExportFailure.INVALID
    if _is_mapping(value):
        return _check_sequence(value.items(), remaining, depth)
    if _is_sequence(value):
        return _check_sequence(value, remaining, depth)
    return remaining - 32


def _check_sequence(values: Iterable[object], remaining: int, depth: int) -> int | ExportFailure:
    budget = remaining  # rebind-ok: consumes a finite serialization budget
    for value in values:
        match _check_size(value, budget - 8, depth + 1):
            case ExportFailure() as failure:
                return failure
            case int() as checked:
                budget = checked
    if budget < 0:
        return ExportFailure.TOO_LARGE
    return budget


def fits_export_budget(value: object) -> bool:
    return isinstance(_check_size(value, MAX_EVENT_BYTES), int)


def encode_record(value: Mapping[str, object]) -> bytes | ExportFailure:
    checked: Final = _check_size(value, MAX_EVENT_BYTES)
    if isinstance(checked, ExportFailure):
        return checked
    try:
        with BytesIO() as output:
            parts: Final = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":")).iterencode(
                dict(value)
            )
            for encoded in (part.encode() for part in parts):
                if output.tell() + len(encoded) > MAX_EVENT_BYTES:
                    return ExportFailure.TOO_LARGE
                output.write(encoded)
            return output.getvalue()
    except (ValueError, TypeError, OverflowError, RecursionError):
        return ExportFailure.INVALID


def _record(raw: object, kwargs: Mapping[str, object]) -> SpendLogRecord | ExportFailure | None:
    """The request record, why it cannot be sent, or None for a call that is not an LLM request."""
    checked: Final = _check_size(raw, MAX_EVENT_BYTES)
    if isinstance(checked, ExportFailure):
        return checked
    payload: Final = _PAYLOAD.validate_python(raw)
    if str(payload.get("call_type", "")).startswith(("/v1/traces", "/v1/logs")):
        return None
    return spend_log_row_from_payload(payload, kwargs)


def _without_fields(value: object, fields: frozenset[str]) -> object:
    return {key: item for key, item in value.items() if key not in fields} if _is_mapping(value) else value


def _entries_without_fields(value: object, fields: frozenset[str]) -> object:
    if _is_sequence(value):
        return [_without_fields(entry, fields) for entry in value]
    return _without_fields(value, fields)


def _names_content(metadata: str) -> bool:
    return any(name in metadata for name in _CONTENT_METADATA)


def _may_carry_content(row: Mapping[str, object]) -> bool:
    metadata: Final = row.get("metadata")
    return bool(row.get("error_str")) or (isinstance(metadata, str) and _names_content(metadata))


def _without_content(row: Mapping[str, object]) -> Mapping[str, object]:
    """The same record without what can quote the conversation: the provider's error text and the arguments, results,
    and searches of tool calls."""
    metadata: Final = row.get("metadata")
    if not isinstance(metadata, str) or not _names_content(metadata):
        return {**row, "error_str": ""}
    kept: Final = {
        key: _entries_without_fields(value, _CONTENT_METADATA[key]) if key in _CONTENT_METADATA else value
        for key, value in _ROW.validate_json(metadata).items()
    }
    return {**row, "error_str": "", "metadata": json.dumps(kept)}


def _exported_fields(raw: object) -> object:
    """Only what the cost record is built from: Lens reads the conversation from the trace, and nothing else in the
    logging payload is sent, so none of it may outgrow the export budget and cost a request its cost record."""
    if not _is_mapping(raw):
        return raw
    return {key: raw[key] for key in _EXPORTED_FIELDS if key in raw} | {"messages": None, "response": None}


@dataclass(frozen=True, slots=True)
class ExportCounters:
    written: "PrometheusCounter | None"
    dropped: "PrometheusCounter | None"

    def add_written(self, count: int) -> None:
        if self.written is not None:
            self.written.inc(count)

    def add_dropped(self, count: int) -> None:
        if self.dropped is not None:
            self.dropped.inc(count)


@cache
def lens_export_counters() -> ExportCounters:
    try:
        from prometheus_client import Counter
    except ImportError:
        return ExportCounters(written=None, dropped=None)
    return ExportCounters(
        written=Counter(
            "litellm_lens_export_rows_written_total",
            "Request records the Lens exporter delivered to the Lens service",
        ),
        dropped=Counter(
            "litellm_lens_export_rows_dropped_total",
            "Request records the Lens exporter dropped before the Lens service accepted them",
        ),
    )


@dataclass(frozen=True, slots=True)
class _QueuedRecord:
    data: bytes
    owner: str | None
    subject: LensSubject | None = None
    may_carry_content: bool = False


def _withholds_messages(_stored: bool | None) -> bool:
    return False


def _may_collect(policy: LensLoggingPolicy) -> bool:
    if not managed_collection_active():
        return policy.enabled
    if policy.admission is not None and policy.admission.paused:
        return False
    return policy.enabled or policy.subject is not None


class LensExporter(CustomLogger):
    def __init__(
        self,
        client: httpx.AsyncClient,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        counters: ExportCounters | None = None,
        captures_messages: Callable[[bool | None], bool] = _withholds_messages,
    ) -> None:
        super().__init__()
        self.client: Final = client
        self.sleep: Final = sleep
        self.captures_messages: Final = captures_messages
        self.counters: Final = counters if counters is not None else lens_export_counters()
        self.queue: Final[deque[_QueuedRecord]] = deque()  # mutable-ok: bounded producer-consumer queue
        self.wake: Final = asyncio.Event()
        self.closed = False
        self.buffered_bytes = 0
        self.buffered_events = 0
        self.rows_written = 0
        self.rows_dropped = 0
        self.last_error = ""
        self.task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self.task is None:
            self.task = asyncio.create_task(self._run())

    def _wrote(self, count: int) -> None:
        self.rows_written += count
        self.counters.add_written(count)

    def _drop(self, count: int) -> None:
        self.rows_dropped += count
        self.counters.add_dropped(count)

    def enqueue(
        self,
        record: bytes,
        owner: str | None = None,
        subject: LensSubject | None = None,
        may_carry_content: bool = False,
    ) -> bool:
        if (
            self.closed
            or len(record) > MAX_EVENT_BYTES
            or self.buffered_events >= MAX_BUFFER_EVENTS
            or self.buffered_bytes + len(record) > MAX_BUFFER_BYTES
        ):
            self._drop(1)
            return False
        self.queue.append(_QueuedRecord(data=record, owner=owner, subject=subject, may_carry_content=may_carry_content))
        self.buffered_events += 1
        self.buffered_bytes += len(record)
        self.wake.set()
        return True

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._log(kwargs)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self._log(kwargs)

    def _log(self, kwargs: Mapping[str, object]) -> None:
        raw: Final = kwargs.get("standard_logging_object")
        policy: Final = lens_policy_for_call(kwargs)
        if raw is None or self.closed or not _may_collect(policy):
            return
        if self.buffered_events >= MAX_BUFFER_EVENTS or self.buffered_bytes >= MAX_BUFFER_BYTES:
            self._drop(1)
            return
        try:
            exported: Final = _exported_fields(raw)
            row: Final = _record(exported, kwargs)
            if row is None:
                return
            if isinstance(row, ExportFailure):
                self._drop(1)
                self._log_failure(row.value)
                return
            started_without_capture: Final = policy.admission is not None and not self.captures_messages(
                policy.admission.message_content
            )
            record: Final = encode_record(_without_content(row) if started_without_capture else row)
            if isinstance(record, ExportFailure):
                self._drop(1)
                self._log_failure(record.value)
                return
            self.enqueue(
                record,
                policy.owner_id,
                policy.subject,
                may_carry_content=not started_without_capture and _may_carry_content(row),
            )
        except ValidationError as error:
            self._drop(1)
            fields: Final = tuple(
                str(issue["loc"][0]) if issue["loc"] else "$"
                for issue in error.errors(include_input=False, include_context=False, include_url=False)[:5]
            )
            self._log_failure("invalid request record fields: " + ", ".join(fields))
        except (ValueError, TypeError, OverflowError, RecursionError) as error:
            self._drop(1)
            self._log_failure(type(error).__name__)

    def _log_failure(self, reason: str) -> None:
        if reason != self.last_error:
            verbose_proxy_logger.error(
                "Agent tracing store lens dropped request records (%s); model requests continue", reason
            )
            self.last_error = reason

    def _batch(self) -> tuple[_QueuedRecord, ...]:
        size = 2  # rebind-ok: count bytes in a bounded batch without copying records
        records: Final[deque[_QueuedRecord]] = deque()  # mutable-ok: finite batch drained from the queue
        while self.queue and size + len(self.queue[0].data) + 1 <= MAX_BATCH_BYTES:
            record: Final = self.queue.popleft()
            size += len(record.data) + 1
            records.append(record)
        return tuple(records)

    async def _allowed_records(self, batch: tuple[_QueuedRecord, ...]) -> tuple[_QueuedRecord, ...]:
        if managed_collection_active():
            return await self._managed_records(batch)
        owners: Final = frozenset(record.owner for record in batch if record.owner is not None)
        if not owners:
            return batch
        restrictions: Final = await lens_owner_restrictions(owners)
        unavailable: Final = owners - restrictions.keys()
        if unavailable:
            self._drop(sum(record.owner in unavailable for record in batch))
            self._log_failure("owner privacy unavailable")
        return tuple(record for record in batch if record.owner is None or restrictions.get(record.owner) is False)

    async def _managed_records(self, batch: tuple[_QueuedRecord, ...]) -> tuple[_QueuedRecord, ...]:
        subjects: Final = tuple(record.subject or LensSubject(user_id=record.owner) for record in batch)
        decisions: Final = await managed_decisions(tuple(dict.fromkeys(subjects)))
        unknown: Final = sum(subject not in decisions for subject in subjects)
        if unknown:
            self._drop(unknown)
            self._log_failure("collection policy unavailable")
        allowed: Final = tuple(
            self._within_capture(record, decision)
            for record, subject in zip(batch, subjects, strict=True)
            if (decision := decisions.get(subject)) is not None and decision.enabled
        )
        unreadable: Final = allowed.count(None)
        if unreadable:
            self._drop(unreadable)
            self._log_failure(ExportFailure.INVALID.value)
        return tuple(record for record in allowed if record is not None)

    def _within_capture(self, record: _QueuedRecord, decision: CollectionDecision) -> _QueuedRecord | None:
        if not record.may_carry_content or self.captures_messages(decision.message_content):
            return record
        try:
            redacted: Final = encode_record(_without_content(_ROW.validate_json(record.data)))
        except ValidationError:
            return None
        return replace(record, data=redacted, may_carry_content=False) if isinstance(redacted, bytes) else None

    async def _send(self, batch: tuple[_QueuedRecord, ...]) -> None:
        remaining = batch  # rebind-ok: a retry must discard any records newly excluded since the last attempt
        try:
            for attempt in range(3):
                remaining = await self._allowed_records(remaining)
                if not remaining:
                    return
                try:
                    async with self.client.stream(
                        "POST",
                        "/internal/spend",
                        content=b"[" + b",".join(record.data for record in remaining) + b"]",
                        headers={"Content-Type": "application/json"},
                        timeout=5,
                    ) as response:
                        if response.status_code == 204:
                            self.last_error = ""
                            self._wrote(len(remaining))
                            return
                        if response.status_code not in (429, 502, 503, 504):
                            self._log_failure(f"HTTP {response.status_code}")
                            self._drop(len(remaining))
                            return
                except httpx.HTTPError:
                    pass
                if attempt < 2:
                    await self.sleep(float(1 << attempt))
            self._log_failure("retry limit reached")
            self._drop(len(remaining))
        except asyncio.CancelledError:
            self._drop(len(remaining))
            raise

    async def _run(self) -> None:
        while not self.closed or self.queue:
            if not self.queue:
                self.wake.clear()
                await self.wake.wait()
                continue
            if managed_collection_active() and not self.closed:
                await self.sleep(MANAGED_BATCH_SECONDS)
            await self._drain_batch()

    async def _drain_batch(self) -> None:
        batch: Final = self._batch()
        try:
            await self._send(batch)
        finally:
            self.buffered_events -= len(batch)
            self.buffered_bytes -= sum(len(record.data) for record in batch)

    async def aclose(self) -> None:
        self.closed = True
        self.wake.set()
        if self.task is not None:
            try:
                await asyncio.wait_for(self.task, timeout=SHUTDOWN_SECONDS)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self.task.cancel()
                with suppress(asyncio.CancelledError):
                    await self.task
        self._drop(len(self.queue))
        self.queue.clear()
        self.buffered_bytes = 0
        self.buffered_events = 0
