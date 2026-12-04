from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

from opentelemetry.sdk.trace import ReadableSpan

import litellm
from litellm._logging import verbose_logger
from litellm.constants import REDACTED_BY_LITELLM
from litellm.integrations.otel.logger import OpenTelemetryV2
from litellm.integrations.otel.model.request_io import request_input, response_output, stream_output
from litellm.integrations.otel.model.semconv import GenAI
from litellm.integrations.otel.model.trace_controls import caller_trace_controls
from litellm.integrations.otel.plumbing.context import request_root_span
from litellm.litellm_core_utils import litellm_logging
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.redact_messages import (
    should_redact_message_logging,  # pyright: ignore[reportUnknownVariableType]  # takes an untyped dict
)

if TYPE_CHECKING:
    from opentelemetry.trace import Span

    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.types.utils import ModelResponseStream


class RootContentOpenTelemetryV2(OpenTelemetryV2):
    _input_attribute: ClassVar[str] = GenAI.INPUT_MESSAGES
    _output_attribute: ClassVar[str] = GenAI.OUTPUT_MESSAGES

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
        if root is None or not root.is_recording() or not self._logs_message_content(self) or _redacts_messages(data):
            return False
        owner: Final = self._root_owner(root)
        if self._input_attribute == GenAI.INPUT_MESSAGES and (
            not owner.config.capture_root_messages
            or not isinstance(root, ReadableSpan)
            or root.resource is not owner.tracer_provider.resource
        ):
            return False
        return self._logs_message_content(owner)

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
                root.set_attribute(self._output_attribute, REDACTED_BY_LITELLM if masks.mask_output else output)
            rendered_input: Final = None if "messages" in excluded else request_input(data)
        except Exception:  # noqa: BLE001  # telemetry must never fail the request it describes
            verbose_logger.debug("otel v2: could not render the root observation input or output", exc_info=True)
            return
        if rendered_input is not None:
            root.set_attribute(self._input_attribute, REDACTED_BY_LITELLM if masks.mask_input else rendered_input)


def _call_details(data: Mapping[str, object]) -> Mapping[str, object]:
    logging_obj: Final = data.get("litellm_logging_obj")
    return logging_obj.model_call_details if isinstance(logging_obj, Logging) else MappingProxyType({})


def _redacts_messages(data: Mapping[str, object]) -> bool:
    logging_obj: Final = data.get("litellm_logging_obj")
    return should_redact_message_logging(logging_obj.model_call_details if isinstance(logging_obj, Logging) else {})
