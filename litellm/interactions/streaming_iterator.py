"""
Streaming iterators for the Interactions API.

This module provides streaming iterators that properly stream SSE responses
from the Google Interactions API, similar to the responses API streaming iterator.
"""

import asyncio
import copy
import json
from collections.abc import Mapping
from datetime import datetime
from typing import Final, Protocol

import httpx
from pydantic import ConfigDict, TypeAdapter

from litellm._logging import verbose_logger
from litellm.constants import STREAM_SSE_DONE_STRING
from litellm.litellm_core_utils.asyncify import run_async_function
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    process_response_headers,
    proxy_request_headers,
    require_attributes,
    stream_cost_injection_requested,
)
from litellm.litellm_core_utils.exception_mapping_utils import with_deployment_debug_info
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.llm_response_utils.get_api_base import get_api_base
from litellm.litellm_core_utils.thread_pool_executor import executor
from litellm.llms.base_llm.interactions.transformation import BaseInteractionsAPIConfig
from litellm.llms.custom_httpx.sse_lines import aiter_sse_lines, iter_sse_lines
from litellm.llms.custom_httpx.stream_close import (
    AsyncStreamCleanup,
    SyncStreamCleanup,
    close_async_stream,
)
from litellm.responses.streaming_iterator import spawn_logging_task
from litellm.types.interactions import (
    InteractionsAPIStreamingResponse,
)
from litellm.utils import CustomStreamWrapper

_INTERACTIONS_STREAMING_CHUNK_ADAPTER: Final = TypeAdapter(
    object, config=ConfigDict(strict=True, hide_input_in_errors=True)
)
_OPAQUE_LITELLM_PARAMS: Final = TypeAdapter(object)


class _SupportsGet(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


class BaseInteractionsAPIStreamingIterator:
    """
    Base class for streaming iterators that process responses from the Interactions API.

    This class contains shared logic for both synchronous and asynchronous iterators.
    """

    def __init__(
        self,
        response: httpx.Response,
        model: str | None,
        interactions_api_config: BaseInteractionsAPIConfig,
        logging_obj: LiteLLMLoggingObj,
        litellm_metadata: Mapping[str, object] | None = None,
        custom_llm_provider: str | None = None,
    ):
        self.response = response
        self.model = model
        self.logging_obj = logging_obj
        self.finished = False
        self.interactions_api_config = interactions_api_config
        self.completed_response: InteractionsAPIStreamingResponse | None = None
        self._audio_steps: frozenset[int | None] = frozenset()
        self.start_time = logging_obj.start_time

        # set request kwargs
        self.litellm_metadata = litellm_metadata
        self.custom_llm_provider = custom_llm_provider

        # set hidden params for response headers
        _api_base: Final = get_api_base(
            model=model or "",
            optional_params=_OPAQUE_LITELLM_PARAMS.validate_python(
                self.logging_obj.model_call_details.get("litellm_params", {})
            ),
        )
        _model_info: Final[object] = litellm_metadata.get("model_info", {}) if litellm_metadata else {}
        self._hidden_params = {
            "model_id": require_attributes(_model_info, _SupportsGet, "get").get("id", None),
            "api_base": _api_base,
        }
        self._hidden_params["additional_headers"] = process_response_headers(self.response.headers or {})

    def _process_chunk(self, chunk: str) -> InteractionsAPIStreamingResponse | None:
        """Process a single chunk of data from the stream."""
        if not chunk:
            return None

        # Handle SSE format (data: {...})
        stripped_chunk: Final = CustomStreamWrapper.strip_sse_data_from_chunk(chunk)
        if stripped_chunk is None:
            return None

        # Handle "[DONE]" marker
        if stripped_chunk == STREAM_SSE_DONE_STRING:
            self.finished = True
            return None

        try:
            # Parse the JSON chunk
            parsed_chunk: Final = _INTERACTIONS_STREAMING_CHUNK_ADAPTER.validate_python(json.loads(stripped_chunk))

            # Format as InteractionsAPIStreamingResponse
            if isinstance(parsed_chunk, dict):
                if self.logging_obj.completion_start_time is None:
                    self.logging_obj.update_completion_start_time(completion_start_time=datetime.now())
                streaming_response: Final = self.interactions_api_config.transform_streaming_response(
                    model=self.model,
                    parsed_chunk=parsed_chunk,
                    logging_obj=self.logging_obj,
                )

                # Store the completed response.
                # Legacy schema signals completion via status="completed".
                # New schema (Api-Revision: 2026-05-20) uses event_type="interaction.completed".
                # Remove the legacy check after June 8, 2026.
                self._remember_streamed_audio(streaming_response)
                if streaming_response and (
                    getattr(streaming_response, "status", None) == "completed"
                    or getattr(streaming_response, "event_type", None) == "interaction.completed"
                ):
                    self.completed_response = streaming_response
                    self._handle_logging_completed_response()
                    return self._with_litellm_cost(streaming_response)

                return streaming_response

            return None
        except json.JSONDecodeError:
            # If we can't parse the chunk, continue
            verbose_logger.debug("Failed to parse streaming chunk: %s...", stripped_chunk[:200])
            return None

    def _remember_streamed_audio(self, event: InteractionsAPIStreamingResponse) -> None:
        delta: Final = event.delta
        if event.event_type == "step.delta" and delta is not None and delta.get("type") == "audio":
            self._audio_steps = self._audio_steps | {event.index}

    def _completed_response_for_logging(self) -> InteractionsAPIStreamingResponse | None:
        """
        A stream delivers audio in ``step.delta`` and its ``interaction.completed`` carries no steps,
        so the logged copy carries the count of steps that streamed audio for cost tracking.
        """
        logging_response: Final = copy.deepcopy(self.completed_response)
        if logging_response is not None and self._audio_steps:
            logging_response.hidden_params = {
                **logging_response.hidden_params,
                "generated_audio_outputs": len(self._audio_steps),
            }
        return logging_response

    def _with_litellm_cost(self, event: InteractionsAPIStreamingResponse) -> InteractionsAPIStreamingResponse:
        """
        A stream's headers are sent before the cost is known, so a caller that opts in with
        ``include_cost_in_streaming_usage`` or its request header reads litellm's bill for the call on the
        terminal event's ``usage.cost``, priced the way the spend row is.
        """
        nested: Final = event.event_type == "interaction.completed" and event.interaction is not None
        usage: Final = event.interaction.get("usage") if nested and event.interaction is not None else event.usage
        if not isinstance(usage, Mapping):
            return event
        try:
            bill: Final = self._litellm_bill()
        except Exception:  # noqa: BLE001  # a pricing failure leaves the client usage as the upstream sent it
            return event
        if bill is None:
            return event
        stamped_usage: Final = {**usage, "cost": bill}
        if nested and event.interaction is not None:
            return event.model_copy(update={"interaction": {**event.interaction, "usage": stamped_usage}})
        return event.model_copy(update={"usage": stamped_usage})

    def _litellm_bill(self) -> float | None:
        request_headers: Final = proxy_request_headers(
            as_str_mapping(self.logging_obj.model_call_details.get("litellm_params"))
        )
        if not stream_cost_injection_requested(request_headers):
            return None
        logged: Final = self._completed_response_for_logging()
        priced: Final = None if logged is None else self.logging_obj.assemble_completed_interaction_response(logged)
        if priced is None:
            return None
        bill: Final = self.logging_obj.response_cost_calculator(result=priced)
        if isinstance(bill, bool) or not isinstance(bill, (int, float)):
            return None
        if bill <= 0 and not self.logging_obj.is_usage_explicitly_free(priced):
            return None
        return float(bill)

    def _handle_logging_completed_response(self):
        """Base implementation - should be overridden by subclasses."""


class InteractionsAPIStreamingIterator(BaseInteractionsAPIStreamingIterator):
    """
    Async iterator for processing streaming responses from the Interactions API.
    """

    def __init__(
        self,
        response: httpx.Response,
        model: str | None,
        interactions_api_config: BaseInteractionsAPIConfig,
        logging_obj: LiteLLMLoggingObj,
        litellm_metadata: Mapping[str, object] | None = None,
        custom_llm_provider: str | None = None,
    ):
        super().__init__(
            response=response,
            model=model,
            interactions_api_config=interactions_api_config,
            logging_obj=logging_obj,
            litellm_metadata=litellm_metadata,
            custom_llm_provider=custom_llm_provider,
        )
        self.stream_iterator = aiter_sse_lines(response.aiter_text())
        self.async_stream_cleanup: Final = AsyncStreamCleanup()

    def __aiter__(self):
        return self

    async def __anext__(self) -> InteractionsAPIStreamingResponse:
        async with self.async_stream_cleanup.close_on_iteration_end(self.aclose):
            return await self._next_event()

    def close(self) -> None:
        close_async_stream(self.aclose)

    async def aclose(self) -> None:
        try:
            await self.response.aclose()
        finally:
            await self.async_stream_cleanup.aclose()

    async def _next_event(self) -> InteractionsAPIStreamingResponse:
        try:
            while True:
                # Get the next chunk from the stream
                try:
                    chunk = await self.stream_iterator.__anext__()
                except StopAsyncIteration:
                    self.finished = True
                    raise StopAsyncIteration

                result = self._process_chunk(chunk)

                if self.finished:
                    raise StopAsyncIteration
                elif result is not None:
                    return result
                # If result is None, continue the loop to get the next chunk

        except StopAsyncIteration:
            raise
        except Exception as error:
            if isinstance(error, httpx.HTTPError):
                self.finished = True
            _ = self._with_deployment_debug_info(error)
            raise

    def _with_deployment_debug_info(self, error: Exception) -> Exception:
        details: Final[Mapping[str, object]] = self.logging_obj.model_call_details
        logged_provider: Final = details.get("custom_llm_provider")
        return with_deployment_debug_info(
            error,
            self.model or self.logging_obj.model or "",
            self.custom_llm_provider or (logged_provider if isinstance(logged_provider, str) else ""),
            details.get("litellm_params"),
        )

    def _handle_logging_completed_response(self):
        """Handle logging for completed responses in async context."""
        logging_response: Final = self._completed_response_for_logging()

        spawn_logging_task(
            asyncio.get_running_loop(),
            self.logging_obj.dispatch_success_handlers(
                logging_response,
                start_time=self.start_time,
                end_time=datetime.now(),
                cache_hit=None,
                prefer_async_handlers=True,
            ),
            task_name="Interactions API stream success logging",
        )


class SyncInteractionsAPIStreamingIterator(BaseInteractionsAPIStreamingIterator):
    """
    Synchronous iterator for processing streaming responses from the Interactions API.
    """

    def __init__(
        self,
        response: httpx.Response,
        model: str | None,
        interactions_api_config: BaseInteractionsAPIConfig,
        logging_obj: LiteLLMLoggingObj,
        litellm_metadata: Mapping[str, object] | None = None,
        custom_llm_provider: str | None = None,
    ):
        super().__init__(
            response=response,
            model=model,
            interactions_api_config=interactions_api_config,
            logging_obj=logging_obj,
            litellm_metadata=litellm_metadata,
            custom_llm_provider=custom_llm_provider,
        )
        self.stream_iterator = iter_sse_lines(response.iter_text())
        self.sync_stream_cleanup: Final = SyncStreamCleanup()

    def __iter__(self):
        return self

    def __next__(self) -> InteractionsAPIStreamingResponse:
        with self.sync_stream_cleanup.close_on_iteration_end(self.close):
            return self._next_event()

    def close(self) -> None:
        try:
            self.response.close()
        finally:
            self.sync_stream_cleanup.close()

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    def _next_event(self) -> InteractionsAPIStreamingResponse:
        try:
            while True:
                # Get the next chunk from the stream
                try:
                    chunk = next(self.stream_iterator)
                except StopIteration:
                    self.finished = True
                    raise StopIteration

                result = self._process_chunk(chunk)

                if self.finished:
                    raise StopIteration
                elif result is not None:
                    return result
                # If result is None, continue the loop to get the next chunk

        except httpx.HTTPError as e:
            # Handle HTTP errors
            self.finished = True
            raise e

    def _handle_logging_completed_response(self):
        """Handle logging for completed responses in sync context."""
        logging_response: Final = self._completed_response_for_logging()

        run_async_function(
            async_function=self.logging_obj.async_success_handler,
            result=logging_response,
            start_time=self.start_time,
            end_time=datetime.now(),
            cache_hit=None,
        )

        executor.submit(
            self.logging_obj.success_handler,
            result=logging_response,
            cache_hit=None,
            start_time=self.start_time,
            end_time=datetime.now(),
        )
