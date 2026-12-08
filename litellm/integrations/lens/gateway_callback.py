"""Export gateway model calls to the connected Lens service."""

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar, Final
from uuid import uuid4

import httpx

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import PROXY_DB_LOOKUP_DEADLINE_SECONDS
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.lens.collection import CollectionDecision, GatewayReceipt, LensSubject, Writer
from litellm.integrations.lens.payload import MAX_EVENT_BYTES, lens_request_payload
from litellm.integrations.lens.policy import lens_policy_for_call, managed_decisions
from litellm.integrations.opentelemetry import (
    CAPTURE_MODE_SPAN_AND_EVENT,
    CAPTURE_MODE_SPAN_ONLY,
    explicit_capture_mode,
)
from litellm.integrations.otel.mappers.utils import output_messages, serialize_messages
from litellm.integrations.otel.model.metadata import LLMCallEvent
from litellm.integrations.otel.model.payloads import LLMCallSpanData
from litellm.litellm_core_utils.logging_utils import is_no_log_call

SERVICE_NAME: Final = "litellm-gateway-lens"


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


def _timestamp_ns(value: datetime | float | None) -> int:
    if value is None:
        return time.time_ns()
    return int((value.timestamp() if isinstance(value, datetime) else value) * 1_000_000_000)


async def _authorize(subject: LensSubject) -> CollectionDecision | None:
    return (await managed_decisions((subject,), automatic=True)).get(subject)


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


_CONTENT_ATTRIBUTES: Final = frozenset(("gen_ai.input.messages", "gen_ai.output.messages"))


def _within_budget(attributes: Mapping[str, str | int]) -> bool:
    return sum(len(v) * 4 for v in attributes.values() if isinstance(v, str)) <= MAX_EVENT_BYTES


@dataclass(frozen=True, slots=True)
class _PendingSpan:
    subject: LensSubject
    attributes: Mapping[str, str | int]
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
            **{k: v for k, v in self.attributes.items() if capture_content or k not in _CONTENT_ATTRIBUTES},
            **(
                {}
                if self.redact_identity or litellm.redact_user_api_key_info
                else {k: v for k, v in identity.items() if v}
            ),
        }


class GatewayLensLogger(CustomLogger):
    runs_on_no_log_requests: ClassVar[bool] = True

    def __init__(
        self,
        client: httpx.AsyncClient,
        writer: Writer,
        settings: Mapping[str, object],
        authorize: Callable[[LensSubject], Awaitable[CollectionDecision | None]] = _authorize,
    ) -> None:
        super().__init__()
        self.client: Final = client
        self.writer: Final = writer
        self.settings: Final = settings
        self.authorize: Final = authorize
        self.slots: Final = asyncio.Semaphore(4)
        self.pending: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: owns bounded delivery tasks through shutdown
        self.closed = False
        self.dropped = 0
        self.unconfirmed = 0
        self.receipt_errors = 0

    def _drop(self) -> None:
        if self.dropped == 0:
            verbose_proxy_logger.warning("Lens could not deliver a gateway trace")
        self.dropped += 1

    def _finished(self, task: asyncio.Task[None]) -> None:
        self.pending.discard(task)
        if task.cancelled() or task.exception() is not None:
            self._drop()

    async def flush(self) -> None:
        if self.pending:
            await asyncio.gather(*tuple(self.pending), return_exceptions=True)

    async def aclose(self) -> None:
        self.closed = True
        if self.pending:
            _, pending = await asyncio.wait(tuple(self.pending), timeout=5)
            for task in pending:
                task.cancel()
            await self.flush()

    def _enqueue(
        self,
        kwargs: Mapping[str, object],
        start_time: datetime | float | None,
        end_time: datetime | float | None,
        *,
        failed: bool,
    ) -> None:
        policy: Final = lens_policy_for_call(kwargs)
        admission: Final = policy.admission
        subject: Final = policy.subject
        if subject is None or admission is None:
            return
        if not admission.enabled or not admission.configured:
            return
        if self.closed or len(self.pending) >= 32:
            self._drop()
            return
        raw: Final = kwargs.get("standard_logging_object")
        payload: Final = lens_request_payload(kwargs, include_response=True)
        event: Final = LLMCallEvent.from_dict(
            kwargs if payload is raw else {**kwargs, "standard_logging_object": payload}
        )
        if event.payload is None:
            return
        default_content: Final = default_gateway_message_content(self.settings)
        content_at_start: Final = default_content if admission.message_content is None else admission.message_content
        locked: Final = gateway_content_locked(self.settings) or is_no_log_call(kwargs)
        call: Final = LLMCallSpanData.from_standard_logging_payload(
            event.payload,
            capture_content=content_at_start and not locked,
            session_id=event.session_id,
            operation=event.operation,
        )
        attributes: Final = _attributes(event, call)
        bounded: Final = (
            attributes
            if _within_budget(attributes)
            else {k: v for k, v in attributes.items() if k not in _CONTENT_ATTRIBUTES}
        )
        if not _within_budget(bounded):
            self._drop()
            return
        span: Final = _PendingSpan(
            subject,
            bounded,
            _timestamp_ns(start_time),
            _timestamp_ns(end_time),
            failed,
            litellm.redact_user_api_key_info is True,
        )
        task: Final = asyncio.create_task(self._deliver(span))
        self.pending.add(task)
        task.add_done_callback(self._finished)

    async def _deliver(self, span: _PendingSpan) -> None:
        async with self.slots:
            decision: Final = await self.authorize(span.subject)
            if decision is None:
                self._drop()
                return
            if decision.enabled:
                await self._send(span, decision)

    async def _send(self, pending: _PendingSpan, decision: CollectionDecision) -> None:
        from google.protobuf.message import DecodeError
        from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import ReadableSpan
        from opentelemetry.trace import SpanContext, SpanKind, Status, StatusCode, TraceFlags

        trace_id: Final = uuid4()
        span_id: Final = int.from_bytes(uuid4().bytes[:8], "big")
        capture: Final = (
            default_gateway_message_content(self.settings)
            if decision.message_content is None
            else decision.message_content
        ) and not gateway_content_locked(self.settings)
        span: Final = ReadableSpan(
            name="litellm_request",
            context=SpanContext(trace_id.int, span_id, False, TraceFlags(TraceFlags.SAMPLED)),
            resource=Resource({"service.name": SERVICE_NAME}),
            kind=SpanKind.CLIENT,
            start_time=pending.start_ns,
            end_time=pending.end_ns,
            attributes=pending.export_attributes(decision, capture),
            status=Status(StatusCode.ERROR if pending.failed else StatusCode.OK),
        )
        response: Final = await self.client.post(
            "/v1/traces",
            content=encode_spans((span,)).SerializeToString(),
            headers={"Content-Type": "application/x-protobuf"},
            timeout=5,
        )
        response.raise_for_status()
        try:
            acknowledgement: Final = ExportTraceServiceResponse.FromString(response.content)
        except DecodeError:
            if self.unconfirmed == 0:
                verbose_proxy_logger.warning("Lens returned an unreadable gateway trace acknowledgement")
            self.unconfirmed += 1
            return
        if acknowledgement.partial_success.rejected_spans:
            self._drop()
            return
        receipt: Final = GatewayReceipt(span_id=f"{span_id:016x}", start_ms=pending.start_ns // 1_000_000)
        for attempt in range(2):
            try:
                await asyncio.wait_for(receipt.save(self.writer), timeout=PROXY_DB_LOOKUP_DEADLINE_SECONDS)
            except asyncio.CancelledError:
                break
            except Exception:  # noqa: BLE001  # An accepted span must never be resent on a database failure.
                if attempt == 1:
                    break
            else:
                return
        if self.receipt_errors == 0:
            verbose_proxy_logger.warning("Lens accepted a gateway trace but its delivery receipt could not be saved")
        self.receipt_errors += 1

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
