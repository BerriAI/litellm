import os
from collections.abc import Mapping
from datetime import datetime
from typing import Final

from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.deepeval.api import Api, Endpoints, HttpMethods
from litellm.integrations.deepeval.types import (
    BaseApiSpan,
    SpanApiType,
    TraceApi,
    TraceSpanApiStatus,
)
from litellm.integrations.deepeval.utils import (
    to_zod_compatible_iso,
    validate_environment,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.internal_call_metadata import logged_event_key
from litellm.litellm_core_utils.logging_utils import logged_call_input
from litellm.types.logged_response import (
    LoggedChatResponse,
    LoggedEmbeddingResponse,
    LoggedImageResponse,
    LoggedItemsResponse,
    LoggedOtherResponse,
    LoggedRerankResponse,
    LoggedTextResponse,
    parse_logged_response,
)

_NO_OUTPUT: Final = "NO_OUTPUT"


def _usage_and_completion(response: object) -> tuple[Mapping[str, object], object]:
    """The token usage and first completion text of a logged response; only a chat response carries a completion."""
    match parse_logged_response(response):
        case LoggedChatResponse(choices=(first_choice, *_), usage=usage):
            message: Final = first_choice.message or {}
            return usage or {}, message.get("content", _NO_OUTPUT)
        case LoggedChatResponse(usage=usage) | LoggedEmbeddingResponse(usage=usage) | LoggedImageResponse(usage=usage):
            return usage or {}, _NO_OUTPUT
        case LoggedRerankResponse(extra=extra) | LoggedOtherResponse(extra=extra):
            return as_str_mapping(extra.get("usage")) or {}, _NO_OUTPUT
        case LoggedTextResponse() | LoggedItemsResponse() | None:
            return {}, _NO_OUTPUT


# This file includes the custom callbacks for LiteLLM Proxy
# Once defined, these can be passed in proxy_config.yaml
class DeepEvalLogger(CustomLogger):
    """Logs litellm traces to DeepEval's platform."""

    def __init__(self, *args: bool, **kwargs: object):
        api_key: Final = os.getenv("CONFIDENT_API_KEY")
        self.litellm_environment = os.getenv("LITELM_ENVIRONMENT", "development")
        validate_environment(self.litellm_environment)
        if not api_key:
            raise ValueError("Please set 'CONFIDENT_API_KEY=<>' in your environment variables.")
        self.api = Api(api_key=api_key)
        super().__init__(*args, **kwargs)

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        """Logs a success event to DeepEval's platform."""
        self._sync_event_handler(kwargs, response_obj, start_time, end_time, is_success=True)

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        """Logs a failure event to DeepEval's platform."""
        self._sync_event_handler(kwargs, response_obj, start_time, end_time, is_success=False)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        """Logs a failure event to DeepEval's platform."""
        await self._async_event_handler(kwargs, response_obj, start_time, end_time, is_success=False)

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        """Logs a success event to DeepEval's platform."""
        await self._async_event_handler(kwargs, response_obj, start_time, end_time, is_success=True)

    def _prepare_trace_api(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime,
        end_time: datetime,
        is_success: bool,
    ):
        _start_time: Final = to_zod_compatible_iso(start_time)
        _end_time: Final = to_zod_compatible_iso(end_time)
        _standard_logging_object: Final = as_str_mapping(kwargs.get("standard_logging_object")) or {}
        base_api_span: Final = self._create_base_api_span(
            kwargs,
            standard_logging_object=_standard_logging_object,
            start_time=_start_time,
            end_time=_end_time,
            is_success=is_success,
        )
        trace_api: Final = self._create_trace_api(
            base_api_span,
            standard_logging_object=_standard_logging_object,
            start_time=_start_time,
            end_time=_end_time,
            litellm_environment=self.litellm_environment,
        )

        body = {}

        try:
            body = trace_api.model_dump(by_alias=True, exclude_none=True)
        except AttributeError:
            # Pydantic version below 2.0
            body = trace_api.dict(by_alias=True, exclude_none=True)
        return body

    def _sync_event_handler(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime,
        end_time: datetime,
        is_success: bool,
    ) -> None:
        body: Final = self._prepare_trace_api(kwargs, response_obj, start_time, end_time, is_success)
        try:
            response: Final = self.api.send_request(
                method=HttpMethods.POST,
                endpoint=Endpoints.TRACING_ENDPOINT,
                body=body,
            )
        except Exception as e:
            raise e
        verbose_logger.debug("DeepEvalLogger: sync_log_failure_event: Api response %s", response)

    async def _async_event_handler(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime,
        end_time: datetime,
        is_success: bool,
    ) -> None:
        body: Final = self._prepare_trace_api(kwargs, response_obj, start_time, end_time, is_success)
        response: Final = await self.api.a_send_request(
            method=HttpMethods.POST,
            endpoint=Endpoints.TRACING_ENDPOINT,
            body=body,
        )

        verbose_logger.debug("DeepEvalLogger: async_event_handler: Api response %s", response)

    def _create_base_api_span(
        self,
        kwargs: Mapping[str, object],
        standard_logging_object: Mapping[str, object],
        start_time: str,
        end_time: str,
        is_success: bool,
    ):
        usage, completion = _usage_and_completion(standard_logging_object.get("response", {}))
        if is_success:
            output = completion
        else:
            output = str(standard_logging_object.get("error_string", ""))
        logged_id: Final = standard_logging_object.get("id", uuid.uuid4())
        span_id: Final = logged_event_key(kwargs, logged_id) if isinstance(logged_id, str) else logged_id
        return BaseApiSpan(
            uuid=span_id,
            name=("litellm_success_callback" if is_success else "litellm_failure_callback"),
            status=(TraceSpanApiStatus.SUCCESS if is_success else TraceSpanApiStatus.ERRORED),
            type=SpanApiType.LLM,
            traceUuid=standard_logging_object.get("trace_id", uuid.uuid4()),
            startTime=str(start_time),
            endTime=str(end_time),
            input=logged_call_input(kwargs) if "input" in kwargs else "NO_INPUT",
            output=output,
            model=standard_logging_object.get("model", None),
            inputTokenCount=usage.get("prompt_tokens", None) if is_success else None,
            outputTokenCount=(usage.get("completion_tokens", None) if is_success else None),
        )

    def _create_trace_api(
        self,
        base_api_span: BaseApiSpan,
        standard_logging_object: Mapping[str, object],
        start_time: str,
        end_time: str,
        litellm_environment: str,
    ):
        return TraceApi(
            uuid=standard_logging_object.get("trace_id", uuid.uuid4()),
            baseSpans=[],
            agentSpans=[],
            llmSpans=[base_api_span],
            retrieverSpans=[],
            toolSpans=[],
            startTime=str(start_time),
            endTime=str(end_time),
            environment=litellm_environment,
        )
