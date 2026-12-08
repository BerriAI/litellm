"""Export gateway model calls to the connected Lens service."""

import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import ClassVar, Final
from uuid import uuid4

import httpx

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.lens.collection import CollectionDecision, GatewayReceipt, LensSubject, Writer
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


def _attributes(
    event: LLMCallEvent, call: LLMCallSpanData, subject: LensSubject, organization_id: str | None
) -> Mapping[str, str | int]:
    # Lens reconstructs preceding turns for requests with a session ID.
    start: Final = (
        next((i for i in reversed(range(len(call.messages_in))) if call.messages_in[i].get("role") == "user"), 0)
        if call.session_id
        else 0
    )
    identity: Final[Mapping[str, str | None]] = (
        {}
        if litellm.redact_user_api_key_info is True
        else {
            "litellm.api_key.hash": subject.key_id,
            "litellm.team.id": subject.team_id,
            "litellm.metadata.user_api_key_user_id": subject.user_id,
            "litellm.metadata.user_api_key_org_id": organization_id,
        }
    )
    attributes: Final = {
        **identity,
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

    async def _export(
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
        event: Final = LLMCallEvent.from_dict(kwargs)
        if event.payload is None:
            return
        decision: Final = await self.authorize(subject)
        if decision is None or not decision.enabled:
            return
        default_content: Final = default_gateway_message_content(self.settings)
        content_at_start: Final = default_content if admission.message_content is None else admission.message_content
        content_now: Final = default_content if decision.message_content is None else decision.message_content
        locked: Final = gateway_content_locked(self.settings) or is_no_log_call(kwargs)
        call: Final = LLMCallSpanData.from_standard_logging_payload(
            event.payload,
            capture_content=content_at_start and content_now and not locked,
            session_id=event.session_id,
            operation=event.operation,
        )
        from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
        from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import ReadableSpan
        from opentelemetry.trace import SpanContext, SpanKind, Status, StatusCode, TraceFlags

        trace_id: Final = uuid4()
        span_id: Final = int.from_bytes(uuid4().bytes[:8], "big")
        start_ns: Final = _timestamp_ns(start_time)
        span: Final = ReadableSpan(
            name="litellm_request",
            context=SpanContext(trace_id.int, span_id, False, TraceFlags(TraceFlags.SAMPLED)),
            resource=Resource({"service.name": SERVICE_NAME}),
            kind=SpanKind.CLIENT,
            start_time=start_ns,
            end_time=_timestamp_ns(end_time),
            attributes=_attributes(event, call, subject, decision.organization_id),
            status=Status(StatusCode.ERROR if failed else StatusCode.OK),
        )
        response: Final = await self.client.post(
            "/v1/traces",
            content=encode_spans((span,)).SerializeToString(),
            headers={"Content-Type": "application/x-protobuf"},
            timeout=5,
        )
        response.raise_for_status()
        if ExportTraceServiceResponse.FromString(response.content).partial_success.rejected_spans == 0:
            await GatewayReceipt(span_id=f"{span_id:016x}", start_ms=start_ns // 1_000_000).save(self.writer)

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime | float | None,
        end_time: datetime | float | None,
    ) -> None:
        await self._export(kwargs, start_time, end_time, failed=False)

    async def async_log_failure_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime | float | None,
        end_time: datetime | float | None,
    ) -> None:
        await self._export(kwargs, start_time, end_time, failed=True)
