import json
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Final, Protocol

from litellm._logging import verbose_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import attribute_or_none, iter_items, require_attributes, require_get
from litellm.litellm_core_utils.logging_utils import logged_request_messages
from litellm.types.utils import CallTypes


class _ChoiceWithMessage(Protocol):
    @property
    def message(self) -> object: ...


class _ExcludeNoneDumpable(Protocol):
    def model_dump(self, *, exclude_none: bool) -> object: ...


def _dumped_choice_message(choice: object) -> object:
    message: Final = require_attributes(choice, _ChoiceWithMessage, "message").message
    return require_attributes(message, _ExcludeNoneDumpable, "model_dump").model_dump(exclude_none=True)


def _output_messages(response_obj: object) -> Sequence[object]:
    choices: Final = attribute_or_none(response_obj, "choices") if hasattr(response_obj, "choices") else ()
    return [_dumped_choice_message(c) for c in iter_items(choices)]


class _HasChoices(Protocol):
    @property
    def choices(self) -> object: ...


class _ChoiceWithDelta(Protocol):
    @property
    def delta(self) -> object: ...


class _HasModelDump(Protocol):
    @property
    def model_dump(self) -> object: ...


class _MlflowSpan(Protocol):
    @property
    def parent_id(self) -> object: ...

    @property
    def request_id(self) -> object: ...

    @property
    def span_id(self) -> object: ...

    def add_event(self, event: object, /) -> object: ...


class _MlflowClient(Protocol):
    def start_span(
        self,
        *,
        name: str,
        trace_id: object,
        parent_id: object,
        span_type: str,
        inputs: object,
        attributes: object,
        start_time_ns: int,
    ) -> _MlflowSpan: ...

    def start_trace(
        self,
        *,
        name: str,
        span_type: str,
        inputs: object,
        attributes: object,
        tags: object,
        start_time_ns: int,
    ) -> _MlflowSpan: ...

    def end_trace(self, request_id: object, /, *, outputs: object, status: object, end_time_ns: int) -> object: ...

    def end_span(
        self, request_id: object, span_id: object, /, *, outputs: object, status: object, end_time_ns: int
    ) -> object: ...


class MlflowLogger(CustomLogger):
    def __init__(self) -> None:
        from mlflow.tracking import MlflowClient

        self._client: _MlflowClient = MlflowClient()

        self._stream_id_to_span: dict[object, _MlflowSpan] = {}
        self._lock = threading.Lock()  # lock for _stream_id_to_span

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self._handle_success(kwargs, response_obj, start_time, end_time)

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self._handle_success(kwargs, response_obj, start_time, end_time)

    def _handle_success(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        """
        Log the success event as an MLflow span.
        Note that this method is called asynchronously in the background thread.
        """
        from mlflow.entities import SpanStatusCode

        try:
            verbose_logger.debug("MLflow logging start for success event")

            if kwargs.get("stream"):
                self._handle_stream_event(kwargs, response_obj, start_time, end_time)
            else:
                span: Final = self._start_span_or_trace(kwargs, start_time)
                end_time_ns: Final = int(end_time.timestamp() * 1e9)
                self._extract_and_set_chat_attributes(span, kwargs, response_obj)
                self._end_span_or_trace(
                    span=span,
                    outputs=response_obj,
                    status=SpanStatusCode.OK,
                    end_time_ns=end_time_ns,
                )
        except Exception:
            verbose_logger.debug("MLflow Logging Error", stack_info=True)

    def _extract_and_set_chat_attributes(
        self, span: _MlflowSpan, kwargs: Mapping[str, object], response_obj: object
    ) -> None:
        try:
            from mlflow.tracing.utils import (
                set_span_chat_messages,
                set_span_chat_tools,
            )
        except ImportError:
            return

        inputs: Final = self._construct_input(kwargs)
        input_messages: Final = inputs.get("messages", [])
        output_messages: Final = _output_messages(response_obj)
        if messages := [*iter_items(input_messages), *output_messages]:
            set_span_chat_messages(span, messages)
        if tools := inputs.get("tools"):
            set_span_chat_tools(span, tools)

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self._handle_failure(kwargs, response_obj, start_time, end_time)

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self._handle_failure(kwargs, response_obj, start_time, end_time)

    def _handle_failure(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        """
        Log the failure event as an MLflow span.
        Note that this method is called *synchronously* unlike the success handler.
        """
        from mlflow.entities import SpanEvent, SpanStatusCode

        try:
            span: Final = self._start_span_or_trace(kwargs, start_time)

            end_time_ns: Final = int(end_time.timestamp() * 1e9)

            # Record exception info as event
            if exception := kwargs.get("exception"):
                span.add_event(SpanEvent.from_exception(exception))

            self._extract_and_set_chat_attributes(span, kwargs, response_obj)
            self._end_span_or_trace(
                span=span,
                outputs=response_obj,
                status=SpanStatusCode.ERROR,
                end_time_ns=end_time_ns,
            )

        except Exception as e:
            verbose_logger.debug("MLflow Logging Error - %s", e, stack_info=True)

    def _handle_stream_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        """
        Handle the success event for a streaming response. For streaming calls,
        log_success_event handle is triggered for every chunk of the stream.
        We create a single span for the entire stream request as follows:

        1. For the first chunk, start a new span and store it in the map.
        2. For subsequent chunks, add the chunk as an event to the span.
        3. For the final chunk, end the span and remove the span from the map.
        """
        from mlflow.entities import SpanStatusCode

        litellm_call_id: Final = kwargs.get("litellm_call_id")

        if litellm_call_id not in self._stream_id_to_span:
            with self._lock:
                # Check again after acquiring lock
                if litellm_call_id not in self._stream_id_to_span:
                    # Start a new span for the first chunk of the stream
                    span = self._start_span_or_trace(kwargs, start_time)
                    self._stream_id_to_span[litellm_call_id] = span

        # Add chunk as event to the span
        span = self._stream_id_to_span[litellm_call_id]
        self._add_chunk_events(span, response_obj)

        # If this is the final chunk, end the span. The final chunk
        # has the assembled streaming response (key differs between sync/async paths).
        final_response = kwargs.get("complete_streaming_response") or kwargs.get("async_complete_streaming_response")
        if final_response:
            end_time_ns: Final = int(end_time.timestamp() * 1e9)

            try:
                self._extract_and_set_chat_attributes(span, kwargs, final_response)
                self._end_span_or_trace(
                    span=span,
                    outputs=final_response,
                    status=SpanStatusCode.OK,
                    end_time_ns=end_time_ns,
                )
            finally:
                with self._lock:
                    self._stream_id_to_span.pop(litellm_call_id, None)

    def _add_chunk_events(self, span: _MlflowSpan, response_obj: object) -> None:
        from mlflow.entities import SpanEvent

        try:
            for choice in iter_items(require_attributes(response_obj, _HasChoices, "choices").choices):
                delta = require_attributes(choice, _ChoiceWithDelta, "delta").delta
                model_dump = require_attributes(delta, _HasModelDump, "model_dump").model_dump
                span.add_event(
                    SpanEvent(
                        name="streaming_chunk",
                        attributes={"delta": json.dumps(model_dump, default=str)},
                    )
                )
        except Exception:
            verbose_logger.debug("Error adding chunk events to span", stack_info=True)

    def _construct_input(self, kwargs: Mapping[str, object]) -> Mapping[str, object]:
        """Construct span inputs with optional parameters"""
        inputs: Final = {"messages": logged_request_messages(kwargs.get("messages"))}
        if tools := kwargs.get("tools"):
            inputs["tools"] = tools

        optional_params: Final = require_get(kwargs.get("optional_params", {}))
        for key in ["functions", "tools", "stream", "tool_choice", "user"]:
            if value := optional_params.get(key, None):
                inputs[key] = value

        if prediction := kwargs.get("prediction"):
            inputs["prediction"] = prediction

        return inputs

    def _extract_attributes(self, kwargs: Mapping[str, object]) -> Mapping[str, object]:
        """
        Extract span attributes from kwargs.

        With the latest version of litellm, the standard_logging_object contains
        canonical information for logging. If it is not present, we extract
        subset of attributes from other kwargs.
        """
        attributes: Final = {
            "litellm_call_id": kwargs.get("litellm_call_id"),
            "call_type": kwargs.get("call_type"),
            "model": kwargs.get("model"),
        }
        standard_obj: Final = kwargs.get("standard_logging_object")
        if standard_obj:
            payload: Final = require_get(standard_obj)
            attributes.update(
                {
                    "api_base": payload.get("api_base"),
                    "cache_hit": payload.get("cache_hit"),
                    "mlflow.chat.tokenUsage": {
                        "input_tokens": payload.get("prompt_tokens"),
                        "output_tokens": payload.get("completion_tokens"),
                        "total_tokens": payload.get("total_tokens"),
                    },
                    "raw_llm_response": payload.get("response"),
                    "response_cost": payload.get("response_cost"),
                    "saved_cache_cost": payload.get("saved_cache_cost"),
                    "request_tags": payload.get("request_tags"),
                }
            )
        else:
            from litellm.litellm_core_utils.litellm_logging import mask_api_base_credentials

            litellm_params: Final = require_get(kwargs.get("litellm_params", {}))
            sent_api_base: Final[object] = litellm_params.get("api_base")
            attributes.update(
                {
                    "model": kwargs.get("model"),
                    "cache_hit": kwargs.get("cache_hit"),
                    "custom_llm_provider": kwargs.get("custom_llm_provider"),
                    "api_base": mask_api_base_credentials(sent_api_base)
                    if isinstance(sent_api_base, str)
                    else sent_api_base,
                    "response_cost": kwargs.get("response_cost"),
                }
            )
        return attributes

    def _get_span_type(self, call_type: object) -> str:
        from mlflow.entities import SpanType

        if call_type in ["completion", "acompletion"]:
            return SpanType.LLM
        elif call_type in [CallTypes.embedding.value, CallTypes.aembedding.value]:
            return SpanType.EMBEDDING
        else:
            return SpanType.LLM

    def _start_span_or_trace(self, kwargs: Mapping[str, object], start_time: datetime) -> _MlflowSpan:
        """
        Start an MLflow span or a trace.

        If there is an active span, we start a new span as a child of
        that span. Otherwise, we start a new trace.
        """
        import mlflow

        call_type: Final = kwargs.get("call_type", "completion")
        span_name: Final = f"litellm-{call_type}"
        span_type: Final = self._get_span_type(call_type)
        start_time_ns: Final = int(start_time.timestamp() * 1e9)

        inputs: Final = self._construct_input(kwargs)
        attributes: Final = self._extract_attributes(kwargs)

        if active_span := mlflow.get_current_active_span():
            return self._client.start_span(
                name=span_name,
                trace_id=active_span.request_id,
                parent_id=active_span.span_id,
                span_type=span_type,
                inputs=inputs,
                attributes=attributes,
                start_time_ns=start_time_ns,
            )
        else:
            return self._client.start_trace(
                name=span_name,
                span_type=span_type,
                inputs=inputs,
                attributes=attributes,
                tags=self._transform_tag_list_to_dict(attributes.get("request_tags", [])),
                start_time_ns=start_time_ns,
            )

    def _transform_tag_list_to_dict(self, tag_list: list[str]) -> dict[str, str]:
        """
        Transform a list of colon-separated tags into a dictionary.
        Tags without colons are stored with empty string as the value.
        """
        tags: Final = {}
        for tag in tag_list:
            if ":" in tag:
                k, v = tag.split(":", 1)
                tags[k.strip()] = v.strip()
            else:
                tags[tag.strip()] = ""
        return tags

    def _end_span_or_trace(self, span: _MlflowSpan, outputs: object, end_time_ns: int, status: object) -> None:
        """End an MLflow span or a trace."""
        if span.parent_id is None:
            self._client.end_trace(
                span.request_id,
                outputs=outputs,
                status=status,
                end_time_ns=end_time_ns,
            )
        else:
            self._client.end_span(
                span.request_id,
                span.span_id,
                outputs=outputs,
                status=status,
                end_time_ns=end_time_ns,
            )
