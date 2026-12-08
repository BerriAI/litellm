"""Export one root per gateway call through Lens's private OTel provider."""

from collections.abc import Mapping
from datetime import datetime
from typing import Final

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.lens.policy import lens_policy_for_call, managed_decisions
from litellm.integrations.lens.remote import LensConnection
from litellm.integrations.lens.sdk_callback import LensLogger
from litellm.integrations.otel.mappers.utils import output_messages, serialize_messages
from litellm.integrations.otel.model.metadata import LLMCallEvent
from litellm.integrations.otel.model.payloads import LLMCallSpanData

SERVICE_NAME: Final = "litellm-gateway-lens"


class GatewayLensLogger(CustomLogger):
    def __init__(self, connection: LensConnection, settings: Mapping[str, object]) -> None:
        super().__init__()
        self.connection: Final = connection
        self.settings: Final = settings
        self._otel: LensLogger | None = None

    @property
    def otel(self) -> LensLogger:
        if self._otel is None:
            self._otel = LensLogger(
                self.connection.url, self.connection.token, self.settings, service_name=SERVICE_NAME
            )
        return self._otel

    def close(self) -> None:
        if self._otel is not None:
            self._otel.close()

    async def _export(
        self,
        kwargs: Mapping[str, object],
        start_time: datetime | float | None,
        end_time: datetime | float | None,
        *,
        failed: bool,
    ) -> None:
        from opentelemetry.context import Context
        from opentelemetry.trace import SpanKind, Status, StatusCode

        event: Final = LLMCallEvent.from_dict(kwargs)
        policy: Final = lens_policy_for_call(kwargs)
        subject: Final = policy.subject
        admission: Final = policy.admission
        if event.payload is None or subject is None or not (admission and admission.enabled and admission.configured):
            return
        decision: Final = (await managed_decisions((subject,), automatic=True)).get(subject)
        if decision is None or not decision.enabled:
            return
        capture_content: Final = (
            not litellm.turn_off_message_logging
            and self.settings.get("turn_off_message_logging") is not True
            and (admission.message_content if admission.message_content is not None else self.otel._capture_in_span())
            and (decision.message_content if decision.message_content is not None else self.otel._capture_in_span())
        )
        # Lens assembles turns from root spans. A parent owned by a different
        # OTel destination may never arrive here, even if it has the same session.
        span: Final = self.otel.tracer.start_span(
            "litellm_request", context=Context(), kind=SpanKind.CLIENT, start_time=self.otel._to_ns(start_time)
        )
        try:
            # Reuse the same normalized request, response and usage as Langfuse
            # across chat completions, Responses and Anthropic Messages.
            call: Final = LLMCallSpanData.from_standard_logging_payload(
                event.payload, capture_content=capture_content, session_id=event.session_id, operation=event.operation
            )
            # The conversation inspector adds past turns from earlier roots.
            # Leave full context on standalone requests, whose history cannot be reconstructed.
            start: Final = (
                next(
                    (i for i in range(len(call.messages_in) - 1, -1, -1) if call.messages_in[i].get("role") == "user"),
                    0,
                )
                if call.session_id
                else 0
            )
            for name, value in (
                ("gen_ai.operation.name", call.operation.value),
                ("gen_ai.request.model", call.request_model),
                ("gen_ai.response.model", call.response_model),
                ("gen_ai.response.id", call.response_id),
                ("gen_ai.usage.input_tokens", call.usage.input_tokens),
                ("gen_ai.usage.output_tokens", call.usage.output_tokens),
                ("gen_ai.provider.name", call.provider),
                (
                    "gen_ai.input.messages",
                    None if event.trace.mask_input else serialize_messages(call.messages_in[start:]),
                ),
                (
                    "gen_ai.output.messages",
                    None if event.trace.mask_output else serialize_messages(output_messages(call)),
                ),
                ("litellm.call_id", call.identity.call_id),
                ("litellm.api_key.hash", subject.key_id),
                ("litellm.team.id", subject.team_id),
                ("litellm.metadata.user_api_key_user_id", subject.user_id),
                ("litellm.metadata.user_api_key_org_id", subject.org_id),
                ("session.id", event.session_id),
            ):
                if isinstance(value, (str, int)) and value != "":
                    span.set_attribute(name, value)
            span.set_status(Status(StatusCode.ERROR if failed else StatusCode.OK))
        finally:
            span.end(end_time=self.otel._to_ns(end_time))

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
