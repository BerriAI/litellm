from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.trace import get_current_span

import litellm
from litellm._logging import verbose_logger
from litellm.constants import REDACTED_BY_LITELLM
from litellm.integrations.otel.emitter import attribute_budget, carried_keys
from litellm.integrations.otel.logger import OpenTelemetryV2
from litellm.integrations.otel.mappers.base import AttributeMap
from litellm.integrations.otel.mappers.langfuse import (
    LANGFUSE_OBSERVATION_INPUT,
    LANGFUSE_OBSERVATION_OUTPUT,
    LANGFUSE_RELEASE,
    LANGFUSE_TRACE_NAME,
    LANGFUSE_VERSION,
    LangfuseMapper,
)
from litellm.integrations.otel.model.metadata import internal_call_origin
from litellm.integrations.otel.model.request_io import request_input, response_output, stream_output
from litellm.integrations.otel.model.trace_controls import caller_trace_controls, trace_controls_from_headers
from litellm.integrations.otel.model.utils import as_str
from litellm.integrations.otel.plumbing.context import mcp_message_transport_span, request_root_span
from litellm.litellm_core_utils import litellm_logging
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.redact_messages import (
    should_redact_message_logging,  # pyright: ignore[reportUnknownVariableType]  # takes an untyped dict
)

if TYPE_CHECKING:
    from opentelemetry.trace import Span

    from litellm.caching.dual_cache import DualCache
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.types.utils import CallTypesLiteral, ModelResponseStream


class LangfuseOpenTelemetryV2(OpenTelemetryV2):
    """Stamps the caller's trace controls (name, user, session, tags) on the request. Langfuse reads them off
    the root observation, and the proxy's root span is still recording when the LLM call starts."""

    async def async_pre_call_hook(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        cache: "DualCache",
        data: dict[str, object],
        call_type: "CallTypesLiteral",
    ) -> dict[str, object]:
        # Through v1.111.0 the proxy's leaf-only override check never ran OpenTelemetryV2's pre-call identity
        # seeding for the Langfuse subclasses. The MRO-aware check that replaced it would, so this no-op keeps them
        # as they were.
        return data

    def stamp_request_trace_controls_from_headers(self, headers: Mapping[str, str] | None) -> None:
        if not headers:
            return
        anchored: Final = request_root_span()
        span: Final = anchored if anchored is not None else get_current_span()
        if not span.is_recording():
            return
        from litellm.proxy.litellm_pre_call_utils import get_session_id_from_headers

        controls: Final = trace_controls_from_headers(headers, session_id=get_session_id_from_headers(headers))
        self._stamp_trace_attributes(span, LangfuseMapper.trace_attributes(controls))

    def log_pre_api_call(self, model: str, messages: object, kwargs: Mapping[str, object]) -> None:
        root: Final = request_root_span()
        if root is not None and root.is_recording():
            stamped: Final = LangfuseMapper.trace_attributes(
                caller_trace_controls(kwargs),
                as_str(kwargs.get("call_type")) if self._derives_trace_name(root, kwargs) else None,
            )
            self._stamp_trace_attributes(root, stamped)
        super().log_pre_api_call(model, messages, kwargs)

    def _emit_mcp_tool_call(
        self,
        kwargs: Mapping[str, object],
        start_time: datetime | float | None,
        end_time: datetime | float | None,
    ) -> bool:
        if not super()._emit_mcp_tool_call(kwargs, start_time, end_time):
            return False
        self._stamp_mcp_transport_trace_controls(kwargs)
        return True

    def _emit_mcp_list_tools(
        self,
        kwargs: Mapping[str, object],
        start_time: datetime | float | None,
        end_time: datetime | float | None,
    ) -> bool:
        if not super()._emit_mcp_list_tools(kwargs, start_time, end_time):
            return False
        self._stamp_mcp_transport_trace_controls(kwargs)
        return True

    def _stamp_mcp_transport_trace_controls(self, kwargs: Mapping[str, object]) -> None:
        transport: Final = mcp_message_transport_span() or request_root_span()
        if transport is not None and transport.is_recording():
            self._stamp_trace_attributes(transport, LangfuseMapper.trace_attributes(caller_trace_controls(kwargs)))

    @staticmethod
    def _stamp_trace_attributes(span: "Span", stamped: AttributeMap) -> None:
        if not stamped:
            return
        room: Final = attribute_budget(span, 0)
        fits: Final = room is None or len(stamped.keys() - carried_keys(span)) <= room
        span.set_attributes(
            stamped
            if fits
            else {key: value for key, value in stamped.items() if key not in (LANGFUSE_RELEASE, LANGFUSE_VERSION)}
        )

    def _derives_trace_name(self, root: "Span", kwargs: Mapping[str, object]) -> bool:
        return (
            internal_call_origin(None, kwargs) is None
            and isinstance(root, ReadableSpan)
            and root.parent is None
            and root.resource is self.tracer_provider.resource
            and LANGFUSE_TRACE_NAME not in (root.attributes or {})
        )


class LangfuseContentOpenTelemetryV2(LangfuseOpenTelemetryV2):
    """Stamps the request's input and output on the root observation while it is still recording.

    Langfuse shows a trace's input and output from its root observation. The proxy's root span ends
    when the response is sent, before the success callback runs, so both stamps come from the
    post-call hooks in the request task: the request as it stands after the pre-call chain and the
    response as it is returned, for the call types whose response renders as a message.
    """

    async def async_post_call_success_hook(
        self,
        data: Mapping[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
        response: object,
    ) -> None:
        self._stamp_root_io(data, lambda: response_output(response))

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        response: "AsyncIterator[ModelResponseStream]",
        request_data: Mapping[str, object],
    ) -> "AsyncGenerator[ModelResponseStream, None]":
        if not self._stamps_root_io(request_data):
            async for chunk in response:
                yield chunk
            return
        masked: Final = caller_trace_controls(_call_details(request_data)).mask_output
        relayed: Final[list[ModelResponseStream]] = []  # mutable-ok: relayed as they arrive, assembled at end of stream
        async for chunk in response:
            if not masked:
                relayed.append(chunk)
            yield chunk
        self._stamp_root_io(
            request_data,
            (lambda: REDACTED_BY_LITELLM) if masked else (lambda: stream_output(tuple(relayed), request_data)),
        )

    def _stamps_root_io(self, data: Mapping[str, object]) -> bool:
        root: Final = request_root_span()
        return (
            root is not None
            and self._logs_message_content(self)
            and self._logs_message_content(self._root_owner(root))
            and not _redacts_messages(data)
        )

    def _root_owner(self, root: "Span") -> OpenTelemetryV2:
        return next(
            (
                logger
                for logger in litellm_logging._in_memory_loggers  # pyright: ignore[reportPrivateUsage]  # the proxy's loggers are held only here
                if isinstance(logger, OpenTelemetryV2)
                and isinstance(root, ReadableSpan)
                and root.resource is logger.tracer_provider.resource
            ),
            self,
        )

    @staticmethod
    def _logs_message_content(logger: OpenTelemetryV2) -> bool:
        return logger._capture_span_content() and logger.message_logging is True and not logger.turn_off_message_logging

    def _stamp_root_io(self, data: Mapping[str, object], render_output: Callable[[], str | None]) -> None:
        if not self._stamps_root_io(data):
            return
        root: Final = request_root_span()
        if root is None or not root.is_recording():
            return
        masks: Final = caller_trace_controls(_call_details(data))
        excluded: Final = frozenset(litellm.standard_logging_payload_excluded_fields or ())
        try:
            output: Final = render_output()
            if output is None:
                return
            if "response" not in excluded:
                root.set_attribute(LANGFUSE_OBSERVATION_OUTPUT, REDACTED_BY_LITELLM if masks.mask_output else output)
            rendered_input: Final = None if "messages" in excluded else request_input(data)
        except Exception:  # noqa: BLE001  # telemetry must never fail the request it describes
            verbose_logger.debug(
                "otel v2 langfuse: could not render the root observation input or output", exc_info=True
            )
            return
        if rendered_input is not None:
            root.set_attribute(LANGFUSE_OBSERVATION_INPUT, REDACTED_BY_LITELLM if masks.mask_input else rendered_input)


def _call_details(data: Mapping[str, object]) -> Mapping[str, object]:
    logging_obj: Final = data.get("litellm_logging_obj")
    return logging_obj.model_call_details if isinstance(logging_obj, Logging) else MappingProxyType({})


def _redacts_messages(data: Mapping[str, object]) -> bool:
    logging_obj: Final = data.get("litellm_logging_obj")
    return should_redact_message_logging(logging_obj.model_call_details if isinstance(logging_obj, Logging) else {})
