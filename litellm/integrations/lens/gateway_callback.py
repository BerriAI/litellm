"""Export gateway model calls to the connected Lens service."""

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from typing import TYPE_CHECKING, Final

import httpx

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import PROXY_DB_LOOKUP_DEADLINE_SECONDS
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.lens.collection import (
    CollectionDecision,
    CollectionSettings,
    GatewayReceipt,
    LensSubject,
    Writer,
)
from litellm.integrations.lens.exporter import (
    MANAGED_BATCH_SECONDS,
    MAX_BATCH_BYTES,
    MAX_BUFFER_BYTES,
    MAX_BUFFER_EVENTS,
    MAX_EVENT_BYTES,
    SHUTDOWN_SECONDS,
    fits_export_budget,
)
from litellm.integrations.lens.policy import (
    CollectionSnapshot,
    configured_collection,
    lens_policy_for_call,
    managed_decisions,
)
from litellm.integrations.opentelemetry import (
    CAPTURE_MODE_SPAN_AND_EVENT,
    CAPTURE_MODE_SPAN_ONLY,
    explicit_capture_mode,
)
from litellm.integrations.otel.mappers.utils import output_messages, serialize_messages
from litellm.integrations.otel.model.metadata import LLMCallEvent
from litellm.integrations.otel.model.payloads import LLMCallSpanData

if TYPE_CHECKING:
    from opentelemetry.sdk.trace.id_generator import RandomIdGenerator

SERVICE_NAME: Final = "litellm-gateway-lens"
RECEIPT_SECONDS: Final = 5.0
_CONTENT_ATTRIBUTES: Final = frozenset(("gen_ai.input.messages", "gen_ai.output.messages"))


def default_gateway_message_content(settings: Mapping[str, object]) -> bool:
    return settings.get("message_logging") is True and explicit_capture_mode() in (
        None,
        CAPTURE_MODE_SPAN_ONLY,
        CAPTURE_MODE_SPAN_AND_EVENT,
    )


def gateway_content_locked(settings: Mapping[str, object]) -> bool:
    if litellm.turn_off_message_logging or settings.get("turn_off_message_logging") is True:
        return True
    return explicit_capture_mode() not in (None, CAPTURE_MODE_SPAN_ONLY, CAPTURE_MODE_SPAN_AND_EVENT)


def captures_messages(settings: Mapping[str, object], stored: bool | None) -> bool:
    return (default_gateway_message_content(settings) if stored is None else stored) and not (
        gateway_content_locked(settings)
    )


def _timestamp_ns(value: datetime | float | None) -> int:
    if value is None:
        return time.time_ns()
    return int((value.timestamp() if isinstance(value, datetime) else value) * 1_000_000_000)


async def _decide(subjects: tuple[LensSubject, ...]) -> Mapping[LensSubject, CollectionDecision]:
    return await managed_decisions(subjects, automatic=True)


def _attributes(event: LLMCallEvent, call: LLMCallSpanData) -> Mapping[str, str | int]:
    # Lens reconstructs preceding turns for requests with a session ID.
    start: Final = (
        next((i for i in reversed(range(len(call.messages_in))) if call.messages_in[i].get("role") == "user"), 0)
        if call.session_id
        else 0
    )
    attributes: Final = {
        "gen_ai.operation.name": call.operation.value,
        "gen_ai.request.model": call.request_model,
        "gen_ai.response.model": call.response_model,
        "gen_ai.response.id": call.response_id,
        "gen_ai.usage.input_tokens": call.usage.input_tokens,
        "gen_ai.usage.output_tokens": call.usage.output_tokens,
        "gen_ai.provider.name": call.provider,
        "gen_ai.input.messages": None if event.trace.mask_input else serialize_messages(call.messages_in[start:]),
        "gen_ai.output.messages": None if event.trace.mask_output else serialize_messages(output_messages(call)),
        "litellm.call_id": call.identity.call_id,
        "session.id": event.session_id,
    }
    return {key: val for key, val in attributes.items() if val is not None and val != ""}


def _size(attributes: Mapping[str, str | int]) -> int:
    return sum(len(value) * 4 for value in attributes.values() if isinstance(value, str))


def _without_content(attributes: Mapping[str, str | int]) -> Mapping[str, str | int]:
    return {key: value for key, value in attributes.items() if key not in _CONTENT_ATTRIBUTES}


@cache
def _ids() -> "RandomIdGenerator":
    from opentelemetry.sdk.trace.id_generator import RandomIdGenerator

    return RandomIdGenerator()


@dataclass(frozen=True, slots=True)
class _PendingSpan:
    subject: LensSubject
    trace_id: int
    span_id: int
    attributes: Mapping[str, str | int]
    size: int
    start_ns: int
    end_ns: int
    failed: bool
    redact_identity: bool

    def export_attributes(self, decision: CollectionDecision, capture_content: bool) -> Mapping[str, str | int]:
        identity: Final = {
            "litellm.api_key.hash": self.subject.key_id,
            "litellm.team.id": self.subject.team_id,
            "litellm.metadata.user_api_key_user_id": self.subject.user_id,
            "litellm.metadata.user_api_key_org_id": decision.organization_id,
        }
        return {
            **(self.attributes if capture_content else _without_content(self.attributes)),
            **(
                {}
                if self.redact_identity or litellm.redact_user_api_key_info
                else {key: value for key, value in identity.items() if value}
            ),
        }


def _rejected_spans(acknowledgement: bytes) -> int | None:
    from google.protobuf.message import DecodeError
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse

    try:
        return ExportTraceServiceResponse.FromString(acknowledgement).partial_success.rejected_spans
    except DecodeError:
        return None


class GatewayLensLogger(CustomLogger):
    def __init__(
        self,
        client: httpx.AsyncClient,
        writer: Writer,
        settings: Mapping[str, object],
        decide: Callable[[tuple[LensSubject, ...]], Awaitable[Mapping[LensSubject, CollectionDecision]]] = _decide,
        configured: Callable[[], CollectionSettings | None] = configured_collection,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__()
        self.client: Final = client
        self.writer: Final = writer
        self.settings: Final = settings
        self.decide: Final = decide
        self.configured: Final = configured
        self.sleep: Final = sleep
        self.clock: Final = clock
        self.queue: Final[deque[_PendingSpan]] = deque()  # mutable-ok: bounded producer-consumer queue
        self.wake: Final = asyncio.Event()
        self.closed = False
        self.buffered_bytes = 0
        self.spans_sent = 0
        self.spans_dropped = 0
        self.last_error = ""
        self.receipt_at: float | None = None
        self.task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self.task is None:
            self.task = asyncio.create_task(self._run())

    def _drop(self, count: int, reason: str) -> None:
        self.spans_dropped += count
        if reason != self.last_error:
            verbose_proxy_logger.error("Lens dropped gateway traces (%s); model requests continue", reason)
            self.last_error = reason

    def _captures(self, stored: bool | None) -> bool:
        return captures_messages(self.settings, stored)

    def _captured_since_start(self, admission: CollectionSnapshot | None, current: CollectionSettings) -> bool:
        return self._captures(current.message_content) and (
            admission is None or self._captures(admission.message_content)
        )

    def _span_attributes(
        self, kwargs: Mapping[str, object], admission: CollectionSnapshot | None, current: CollectionSettings
    ) -> Mapping[str, str | int] | None:
        event: Final = LLMCallEvent.from_dict(kwargs)
        if event.payload is None or not event.reached_a_provider:
            return None
        capture: Final = self._captured_since_start(admission, current) and fits_export_budget(
            (event.payload.get("messages"), event.payload.get("response"))
        )
        attributes: Final = _attributes(
            event,
            LLMCallSpanData.from_standard_logging_payload(
                event.payload,
                capture_content=capture,
                session_id=event.session_id,
                operation=event.operation,
            ),
        )
        return attributes if _size(attributes) <= MAX_EVENT_BYTES else _without_content(attributes)

    def _enqueue(
        self,
        kwargs: Mapping[str, object],
        start_time: datetime | float | None,
        end_time: datetime | float | None,
        *,
        failed: bool,
    ) -> None:
        current: Final = self.configured()
        policy: Final = lens_policy_for_call(kwargs)
        if current is None or current.mode == "paused" or policy.subject is None:
            return
        if policy.admission is not None and policy.admission.paused:
            return
        if self.closed or len(self.queue) >= MAX_BUFFER_EVENTS or self.buffered_bytes >= MAX_BUFFER_BYTES:
            self._drop(1, "buffer full")
            return
        try:
            attributes: Final = self._span_attributes(kwargs, policy.admission, current)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as error:
            self._drop(1, f"unreadable request record: {type(error).__name__}")
            return
        if attributes is None:
            return
        size: Final = _size(attributes)
        if size > MAX_EVENT_BYTES:
            self._drop(1, "trace exceeds the export budget")
            return
        self.queue.append(
            _PendingSpan(
                policy.subject,
                _ids().generate_trace_id(),
                _ids().generate_span_id(),
                attributes,
                size,
                _timestamp_ns(start_time),
                _timestamp_ns(end_time),
                failed,
                litellm.redact_user_api_key_info is True,
            )
        )
        self.buffered_bytes += size
        self.wake.set()

    def _batch(self) -> tuple[_PendingSpan, ...]:
        size = 0  # rebind-ok: count bytes in a bounded batch without copying spans
        spans: Final[deque[_PendingSpan]] = deque()  # mutable-ok: finite batch drained from the queue
        while self.queue and (not spans or size + self.queue[0].size <= MAX_BATCH_BYTES):
            spans.append(self.queue.popleft())
            size += spans[-1].size
        return tuple(spans)

    async def _allowed(self, batch: tuple[_PendingSpan, ...]) -> tuple[tuple[_PendingSpan, CollectionDecision], ...]:
        decisions: Final = await self.decide(tuple(dict.fromkeys(span.subject for span in batch)))
        unknown: Final = sum(span.subject not in decisions for span in batch)
        if unknown:
            self._drop(unknown, "collection policy unavailable")
        return tuple(
            (span, decision)
            for span in batch
            if (decision := decisions.get(span.subject)) is not None and decision.enabled
        )

    def _payload(self, allowed: tuple[tuple[_PendingSpan, CollectionDecision], ...]) -> tuple[bytes, GatewayReceipt]:
        from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import ReadableSpan
        from opentelemetry.trace import SpanContext, SpanKind, Status, StatusCode, TraceFlags

        resource: Final = Resource({"service.name": SERVICE_NAME})
        spans: Final = tuple(
            ReadableSpan(
                name="litellm_request",
                context=SpanContext(pending.trace_id, pending.span_id, False, TraceFlags(TraceFlags.SAMPLED)),
                resource=resource,
                kind=SpanKind.CLIENT,
                start_time=pending.start_ns,
                end_time=pending.end_ns,
                attributes=pending.export_attributes(decision, self._captures(decision.message_content)),
                status=Status(StatusCode.ERROR if pending.failed else StatusCode.OK),
            )
            for pending, decision in allowed
        )
        latest, _ = max(allowed, key=lambda entry: entry[0].start_ns)
        return encode_spans(spans).SerializeToString(), GatewayReceipt(
            span_id=f"{latest.span_id:016x}", start_ms=latest.start_ns // 1_000_000
        )

    async def _record(self, receipt: GatewayReceipt) -> None:
        now: Final = self.clock()
        if self.receipt_at is not None and now - self.receipt_at < RECEIPT_SECONDS:
            return
        self.receipt_at = now
        try:
            await asyncio.wait_for(receipt.save(self.writer), timeout=PROXY_DB_LOOKUP_DEADLINE_SECONDS)
        except Exception:  # noqa: BLE001  # the receipt only feeds the dashboard's latest-request link
            verbose_proxy_logger.debug("Lens could not save the latest gateway delivery receipt")

    async def _attempt(self, batch: tuple[_PendingSpan, ...]) -> tuple[_PendingSpan, ...]:
        """Send what the policy allows right now and return the spans worth another try."""
        allowed: Final = await self._allowed(batch)
        if not allowed:
            return ()
        spans: Final = tuple(span for span, _ in allowed)
        body, receipt = self._payload(allowed)
        try:
            response: Final = await self.client.post(
                "/v1/traces", content=body, headers={"Content-Type": "application/x-protobuf"}, timeout=5
            )
        except httpx.HTTPError:
            return spans
        if response.status_code in (429, 502, 503, 504):
            return spans
        if response.status_code // 100 != 2:
            self._drop(len(spans), f"HTTP {response.status_code}")
            return ()
        rejected: Final = _rejected_spans(response.content)
        self.spans_sent += len(spans) - (rejected or 0)
        if rejected:
            self._drop(rejected, "Lens rejected spans")
        elif rejected == 0:
            self.last_error = ""
            await self._record(receipt)
        return ()

    async def _send(self, batch: tuple[_PendingSpan, ...]) -> None:
        remaining = batch  # rebind-ok: a retry must discard any spans newly excluded since the last attempt
        try:
            for attempt in range(3):
                remaining = await self._attempt(remaining)
                if not remaining:
                    return
                if attempt < 2:
                    await self.sleep(float(1 << attempt))
            self._drop(len(remaining), "retry limit reached")
        except asyncio.CancelledError:
            self._drop(len(remaining), "shutdown")
            raise

    async def _run(self) -> None:
        while not self.closed or self.queue:
            if not self.queue:
                self.wake.clear()
                await self.wake.wait()
                continue
            if not self.closed:
                await self.sleep(MANAGED_BATCH_SECONDS)
            await self._drain_batch()

    async def _drain_batch(self) -> None:
        batch: Final = self._batch()
        try:
            await self._send(batch)
        finally:
            self.buffered_bytes -= sum(span.size for span in batch)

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
        if self.queue:
            self._drop(len(self.queue), "shutdown")
        self.queue.clear()
        self.buffered_bytes = 0

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime | float | None,
        end_time: datetime | float | None,
    ) -> None:
        self._enqueue(kwargs, start_time, end_time, failed=False)

    async def async_log_failure_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime | float | None,
        end_time: datetime | float | None,
    ) -> None:
        self._enqueue(kwargs, start_time, end_time, failed=True)
