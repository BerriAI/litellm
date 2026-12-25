"""The shared Responses API config contract."""

import asyncio, dataclasses, importlib, itertools, json
from datetime import datetime
from types import MappingProxyType
from collections.abc import AsyncIterator, Callable, Iterator, Mapping

import httpx
import pytest
import respx
from prometheus_client import REGISTRY

import litellm
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.types.router import GenericLiteLLMParams
from litellm import Router
from pydantic import BaseModel, ConfigDict
from litellm.constants import STREAM_SSE_DONE_STRING
from litellm.integrations.clickhouse.clickhouse_spend_logger import spend_log_row_from_payload
from litellm.integrations.clickhouse.spend_log_types import SpendLogRecord
from litellm.caching.caching import Cache
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.prometheus import PrometheusLogger
from litellm.proxy import proxy_server
from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import(
    OutputTextDeltaEvent,
    ResponseAPIUsage,
    ResponseCompletedEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
)
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome
from litellm.types.utils import StandardLoggingPayload
from typing import Any, Final, List, cast
from unittest.mock import AsyncMock, Mock, patch
from mcp.types import Tool as MCPTool


@pytest.mark.asyncio
async def test_default_async_transform_delegates_to_the_sync_transform():
    """A config that overrides only the sync transform gets the same request from the async hook,
    so the async handler can always await the hook."""
    cfg = OpenAIResponsesAPIConfig()
    input_with_cache_marker = [
        {
            "role": "user",
            "content": [{"type": "input_text", "text": "hi", "cache_control": {"type": "ephemeral"}}],
        }
    ]
    sync_body = cfg.transform_responses_api_request(
        model="gpt-5",
        input=input_with_cache_marker,
        response_api_optional_request_params={"max_output_tokens": 64},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    async_body = await cfg.async_transform_responses_api_request(
        model="gpt-5",
        input=input_with_cache_marker,
        response_api_optional_request_params={"max_output_tokens": 64},
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    assert async_body == sync_body
    assert "cache_control" not in async_body["input"][0]["content"][0]


def test_responses_sends_a_caller_extra_body_over_the_request_unchanged(respx_mock, monkeypatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "resp",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": "m",
                "output": [],
            },
        )
    )

    litellm.responses(
        model="openai/gpt-5",
        input="hi",
        api_key="sk-test",
        metadata={"a": "1"},
        extra_body={"foo": 1, "metadata": {"b": "2"}},
    )

    body = json.loads(route.calls.last.request.content)
    assert body["foo"] == 1
    assert body["metadata"] == {"b": "2"}


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)

@pytest.fixture(scope="function")
def setup_and_teardown():
    """
    This fixture reloads litellm before every function. To speed up testing by removing callbacks being chained.
    """
    importlib.reload(litellm)
    loop = asyncio.get_event_loop_policy().new_event_loop()
    asyncio.set_event_loop(loop)
    yield
    loop.close()
    asyncio.set_event_loop(None)

@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestBaseResponsesAPIStreamingIterator:
    """Test cases for BaseResponsesAPIStreamingIterator"""

    @pytest.mark.asyncio
    async def test_responses_streaming_iterator_parses_u2028_in_sse_json(self):
        """
        U+2028 inside JSON must not split the SSE event. httpx aiter_lines uses
        str.splitlines() and drops response.completed; OpenAI SSEDecoder does not.
        """
        from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

        u2028 = "\u2028"
        payload = json.dumps(
            {
                "type": "response.completed",
                "response": {"instructions": f"eligible{u2028}promo"},
            }
        )
        sse_bytes = f"data: {payload}\n\n".encode("utf-8")

        async def mock_aiter_bytes():
            yield sse_bytes

        mock_response = Mock()
        mock_response.headers = {}
        mock_response.aiter_bytes = mock_aiter_bytes

        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.model_call_details = {"litellm_params": {}}
        mock_logging_obj.completion_start_time = None
        mock_config = Mock(spec=BaseResponsesAPIConfig)

        mock_responses_api_response = Mock(spec=ResponsesAPIResponse)
        mock_responses_api_response.id = "resp_u2028"
        mock_responses_api_response.usage = ResponseAPIUsage(input_tokens=3, output_tokens=2, total_tokens=5)
        mock_completed_event = Mock(spec=ResponseCompletedEvent)
        mock_completed_event.type = ResponsesAPIStreamEvents.RESPONSE_COMPLETED
        mock_completed_event.response = mock_responses_api_response
        mock_config.transform_streaming_response.return_value = mock_completed_event

        iterator = ResponsesAPIStreamingIterator(
            response=mock_response,
            model="gpt-5.5",
            responses_api_provider_config=mock_config,
            logging_obj=mock_logging_obj,
            litellm_metadata={"model_info": {"id": "model_123"}},
            custom_llm_provider="openai",
        )

        chunks = []
        with (
            patch("asyncio.create_task"),
            patch("litellm.responses.streaming_iterator.executor"),
        ):
            async for chunk in iterator:
                chunks.append(chunk)

        assert len(chunks) == 1
        assert chunks[0].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
        assert iterator.completed_response is not None

    def test_process_chunk_with_response_completed_event(self):
        """
        Test that _process_chunk correctly processes a ResponseCompletedEvent
        and calls _update_responses_api_response_id_with_model_id for the final chunk.
        """
        # Mock dependencies
        mock_response = Mock()
        mock_response.headers = {}
        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.model_call_details = {"litellm_params": {}}
        mock_logging_obj.completion_start_time = None
        mock_config = Mock(spec=BaseResponsesAPIConfig)

        # Create a mock ResponsesAPIResponse for the completed event
        mock_responses_api_response = Mock(spec=ResponsesAPIResponse)
        mock_responses_api_response.id = "original_response_id"

        # Create a mock ResponseCompletedEvent
        mock_completed_event = Mock(spec=ResponseCompletedEvent)
        mock_completed_event.type = ResponsesAPIStreamEvents.RESPONSE_COMPLETED
        mock_completed_event.response = mock_responses_api_response

        # Set up the mock transform method to return our completed event
        mock_config.transform_streaming_response.return_value = mock_completed_event

        # Mock the update_responses_api_response_id_with_model_id method
        updated_response = Mock(spec=ResponsesAPIResponse)
        updated_response.id = "updated_response_id"
        updated_response.usage = ResponseAPIUsage(input_tokens=3, output_tokens=2, total_tokens=5)

        # Create the iterator instance
        iterator = BaseResponsesAPIStreamingIterator(
            response=mock_response,
            model="gpt-5.5",
            responses_api_provider_config=mock_config,
            logging_obj=mock_logging_obj,
            litellm_metadata={"model_info": {"id": "model_123"}},
            custom_llm_provider="openai",
        )

        # Prepare test chunk data
        test_chunk_data = {
            "type": "response.completed",
            "response": {
                "id": "original_response_id",
                "output": [{"type": "message", "content": [{"text": "Hello World"}]}],
            },
        }

        with patch.object(
            ResponsesAPIRequestUtils,
            "update_responses_api_response_id_with_model_id",
            return_value=updated_response,
        ) as mock_update_id:
            # Process the chunk
            result = iterator._process_chunk(json.dumps(test_chunk_data))

            # Assertions
            assert result is not None
            assert result.type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED

            # Verify that update_responses_api_response_id_with_model_id was called
            mock_update_id.assert_called_once_with(
                responses_api_response=mock_responses_api_response,
                litellm_metadata={"model_info": {"id": "model_123"}},
                custom_llm_provider="openai",
            )

            # Verify the completed response was stored
            assert iterator.completed_response == result

            # Verify the response was updated on the event
            assert result.response == updated_response

    def test_process_chunk_with_delta_event_no_id_update(self):
        """
        Test that _process_chunk correctly processes a delta event
        and does NOT call _update_responses_api_response_id_with_model_id.
        """
        # Mock dependencies
        mock_response = Mock()
        mock_response.headers = {}
        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.model_call_details = {"litellm_params": {}}
        mock_logging_obj.completion_start_time = None
        mock_config = Mock(spec=BaseResponsesAPIConfig)

        # Create a mock OutputTextDeltaEvent (not a completed event)
        mock_delta_event = Mock(spec=OutputTextDeltaEvent)
        mock_delta_event.type = ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA
        mock_delta_event.delta = "Hello"
        # Delta events don't have a response attribute
        (delattr(mock_delta_event, "response") if hasattr(mock_delta_event, "response") else None)

        # Set up the mock transform method to return our delta event
        mock_config.transform_streaming_response.return_value = mock_delta_event

        # Create the iterator instance
        iterator = BaseResponsesAPIStreamingIterator(
            response=mock_response,
            model="gpt-5.5",
            responses_api_provider_config=mock_config,
            logging_obj=mock_logging_obj,
            litellm_metadata={"model_info": {"id": "model_123"}},
            custom_llm_provider="openai",
        )

        # Prepare test chunk data for a delta event
        test_chunk_data = {
            "type": "response.output_text.delta",
            "delta": "Hello",
            "item_id": "item_123",
            "output_index": 0,
            "content_index": 0,
        }

        with patch.object(
            ResponsesAPIRequestUtils, "update_responses_api_response_id_with_model_id"
        ) as mock_update_id:
            # Process the chunk
            result = iterator._process_chunk(json.dumps(test_chunk_data))

            # Assertions
            assert result is not None
            assert result.type == ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA

            # Verify that update_responses_api_response_id_with_model_id was NOT called
            mock_update_id.assert_not_called()

            # Verify no completed response was stored (since this is not a completed event)
            assert iterator.completed_response is None

    def test_process_chunk_handles_invalid_json(self):
        """
        Test that _process_chunk gracefully handles invalid JSON.
        """
        # Mock dependencies
        mock_response = Mock()
        mock_response.headers = {}
        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.model_call_details = {"litellm_params": {}}
        mock_logging_obj.completion_start_time = None
        mock_config = Mock(spec=BaseResponsesAPIConfig)

        # Create the iterator instance
        iterator = BaseResponsesAPIStreamingIterator(
            response=mock_response,
            model="gpt-5.5",
            responses_api_provider_config=mock_config,
            logging_obj=mock_logging_obj,
        )

        # Test with invalid JSON
        result = iterator._process_chunk("invalid json {")

        # Should return None for invalid JSON
        assert result is None
        assert iterator.completed_response is None

    def test_process_chunk_handles_done_marker(self):
        """
        Test that _process_chunk correctly handles the [DONE] marker.
        """
        # Mock dependencies
        mock_response = Mock()
        mock_response.headers = {}
        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.model_call_details = {"litellm_params": {}}
        mock_logging_obj.completion_start_time = None
        mock_config = Mock(spec=BaseResponsesAPIConfig)

        # Create the iterator instance
        iterator = BaseResponsesAPIStreamingIterator(
            response=mock_response,
            model="gpt-5.5",
            responses_api_provider_config=mock_config,
            logging_obj=mock_logging_obj,
        )

        # Test with [DONE] marker
        result = iterator._process_chunk(STREAM_SSE_DONE_STRING)

        # Should return None and set finished flag
        assert result is None
        assert iterator.finished is True

    def test_process_chunk_handles_empty_chunk(self):
        """
        Test that _process_chunk correctly handles empty or None chunks.
        """
        # Mock dependencies
        mock_response = Mock()
        mock_response.headers = {}
        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.model_call_details = {"litellm_params": {}}
        mock_logging_obj.completion_start_time = None
        mock_config = Mock(spec=BaseResponsesAPIConfig)

        # Create the iterator instance
        iterator = BaseResponsesAPIStreamingIterator(
            response=mock_response,
            model="gpt-5.5",
            responses_api_provider_config=mock_config,
            logging_obj=mock_logging_obj,
        )

        # Test with empty chunk
        result = iterator._process_chunk("")
        assert result is None

        # Test with None chunk
        result = iterator._process_chunk(None)
        assert result is None

    def test_handle_logging_completed_response_with_unpickleable_objects(self):
        """
        Test that _handle_logging_completed_response handles responses containing
        objects that cannot be pickled (like Pydantic ValidatorIterator).

        This test verifies the fix for issue #17192 where streaming with tool_choice
        containing allowed_tools would fail with:
        "cannot pickle 'pydantic_core._pydantic_core.ValidatorIterator' object"

        The fix uses model_dump + model_validate instead of copy.deepcopy.
        """
        import asyncio

        from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

        # Mock dependencies
        mock_response = Mock()
        mock_response.headers = {}
        mock_response.aiter_bytes = Mock()
        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.model_call_details = {"litellm_params": {}}
        mock_logging_obj.completion_start_time = None
        mock_logging_obj.async_success_handler = Mock()
        mock_logging_obj.success_handler = Mock()
        mock_config = Mock(spec=BaseResponsesAPIConfig)

        # Create the iterator instance
        iterator = ResponsesAPIStreamingIterator(
            response=mock_response,
            model="gpt-5.5",
            responses_api_provider_config=mock_config,
            logging_obj=mock_logging_obj,
            litellm_metadata={"model_info": {"id": "model_123"}},
            custom_llm_provider="openai",
        )

        # Create a ResponseCompletedEvent with tool_choice that has model_dump
        mock_completed_response = Mock()
        mock_completed_response.model_dump.return_value = {
            "type": "response.completed",
            "response": {
                "id": "resp_123",
                "output": [{"type": "function_call", "name": "search_web"}],
                "tool_choice": {"type": "function", "name": "search_web"},
            },
        }
        # model_validate should return a new mock (the copy)
        type(mock_completed_response).model_validate = Mock(return_value=Mock())

        iterator.completed_response = mock_completed_response

        # This should NOT raise an exception
        # Previously it would fail with: TypeError: cannot pickle 'ValidatorIterator'
        with (
            patch("asyncio.get_running_loop"),
            patch("litellm.responses.streaming_iterator.spawn_logging_task"),
            patch("litellm.responses.streaming_iterator.executor") as mock_executor,
        ):
            try:
                iterator._handle_logging_completed_response()
            except TypeError as e:
                if "pickle" in str(e):
                    pytest.fail(f"_handle_logging_completed_response failed with pickle error: {e}")
                raise

    @staticmethod
    def _config_completing_after_one_delta() -> Mock:
        mock_config = Mock(spec=BaseResponsesAPIConfig)
        completed_response = ResponsesAPIResponse(
            id="resp_123",
            created_at=0,
            status="completed",
            model="gpt-5.5",
            object="response",
            output=[],
            usage=ResponseAPIUsage(input_tokens=1, output_tokens=1, total_tokens=2),
        )

        def _transform(model, parsed_chunk, logging_obj):
            if parsed_chunk.get("type") == "response.completed":
                return ResponseCompletedEvent(
                    type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
                    response=completed_response,
                )
            return OutputTextDeltaEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
                item_id="msg_123",
                output_index=0,
                content_index=0,
                delta=parsed_chunk["delta"],
            )

        mock_config.transform_streaming_response.side_effect = _transform
        return mock_config

    @pytest.mark.asyncio
    async def test_stop_async_iteration_not_logged_as_failure(self):
        """
        Test that StopAsyncIteration is NOT logged as a failure.

        This test verifies that when streaming completes normally with StopAsyncIteration,
        the _handle_failure method is NOT called, preventing false error logs in Langfuse
        and other logging integrations.

        """
        from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

        # Mock dependencies
        mock_response = Mock()
        mock_response.headers = {}

        async def mock_aiter_bytes():
            yield b'data: {"type": "response.output_text.delta", "delta": "test"}\n\n'
            yield b'data: {"type": "response.completed", "response": {"id": "resp_123"}}\n\n'

        mock_response.aiter_bytes = mock_aiter_bytes

        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.model_call_details = {"litellm_params": {}}
        mock_logging_obj.completion_start_time = None
        mock_logging_obj.async_failure_handler = Mock()
        mock_logging_obj.failure_handler = Mock()

        mock_config = self._config_completing_after_one_delta()

        # Create the iterator instance
        iterator = ResponsesAPIStreamingIterator(
            response=mock_response,
            model="gpt-5.5",
            responses_api_provider_config=mock_config,
            logging_obj=mock_logging_obj,
            litellm_metadata={"model_info": {"id": "model_123"}},
            custom_llm_provider="openai",
        )

        # Consume the iterator until StopAsyncIteration
        chunks_received = []
        try:
            async for chunk in iterator:
                chunks_received.append(chunk)
        except StopAsyncIteration:
            pass  # This is expected

        # Verify we got the delta and the terminal event
        assert len(chunks_received) == 2
        assert iterator.completed_response is not None

        # CRITICAL: Verify that failure handlers were NOT called
        # StopAsyncIteration is a normal end of stream, not a failure
        mock_logging_obj.async_failure_handler.assert_not_called()
        mock_logging_obj.failure_handler.assert_not_called()

    def test_stop_iteration_not_logged_as_failure(self):
        """
        Test that StopIteration is NOT logged as a failure in sync iterator.

        This test verifies that when streaming completes normally with StopIteration,
        the _handle_failure method is NOT called, preventing false error logs in Langfuse
        and other logging integrations.

        Regression test for: https://github.com/BerriAI/litellm/issues/XXXXX
        """
        from litellm.responses.streaming_iterator import (
            SyncResponsesAPIStreamingIterator,
        )

        # Mock dependencies
        mock_response = Mock()
        mock_response.headers = {}

        def mock_iter_bytes():
            yield b'data: {"type": "response.output_text.delta", "delta": "test"}\n\n'
            yield b'data: {"type": "response.completed", "response": {"id": "resp_123"}}\n\n'

        mock_response.iter_bytes = mock_iter_bytes

        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.model_call_details = {"litellm_params": {}}
        mock_logging_obj.completion_start_time = None
        mock_logging_obj.async_failure_handler = Mock()
        mock_logging_obj.failure_handler = Mock()

        mock_config = self._config_completing_after_one_delta()

        # Create the iterator instance
        iterator = SyncResponsesAPIStreamingIterator(
            response=mock_response,
            model="gpt-5.5",
            responses_api_provider_config=mock_config,
            logging_obj=mock_logging_obj,
            litellm_metadata={"model_info": {"id": "model_123"}},
            custom_llm_provider="openai",
        )

        # Consume the iterator until StopIteration
        chunks_received = []
        try:
            for chunk in iterator:
                chunks_received.append(chunk)
        except StopIteration:
            pass  # This is expected

        # Verify we got the delta and the terminal event
        assert len(chunks_received) == 2
        assert iterator.completed_response is not None

        # CRITICAL: Verify that failure handlers were NOT called
        # StopIteration is a normal end of stream, not a failure
        mock_logging_obj.async_failure_handler.assert_not_called()
        mock_logging_obj.failure_handler.assert_not_called()

    def test_process_chunk_response_failed_calls_failure_handler(self):
        """
        Test that a RESPONSE_FAILED event routes to failure handlers,
        not success handlers. Failed responses represent genuine LLM-level
        errors and should be logged as failures.
        """
        from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

        mock_response = Mock()
        mock_response.headers = {}
        mock_response.aiter_bytes = Mock()
        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.model_call_details = {"litellm_params": {}}
        mock_logging_obj.completion_start_time = None
        mock_logging_obj.async_failure_handler = Mock()
        mock_logging_obj.failure_handler = Mock()
        mock_logging_obj.async_success_handler = Mock()
        mock_logging_obj.success_handler = Mock()
        mock_config = Mock(spec=BaseResponsesAPIConfig)

        mock_responses_api_response = Mock(spec=ResponsesAPIResponse)
        mock_responses_api_response.id = "resp_failed_123"
        mock_responses_api_response.error = {
            "type": "server_error",
            "message": "The model encountered an error",
        }
        mock_responses_api_response.usage = ResponseAPIUsage(input_tokens=3, output_tokens=2, total_tokens=5)

        mock_failed_event = Mock(spec=ResponseFailedEvent)
        mock_failed_event.type = ResponsesAPIStreamEvents.RESPONSE_FAILED
        mock_failed_event.response = mock_responses_api_response

        mock_config.transform_streaming_response.return_value = mock_failed_event

        iterator = ResponsesAPIStreamingIterator(
            response=mock_response,
            model="gpt-5.5",
            responses_api_provider_config=mock_config,
            logging_obj=mock_logging_obj,
            litellm_metadata={"model_info": {"id": "model_123"}},
            custom_llm_provider="openai",
        )

        test_chunk_data = {
            "type": "response.failed",
            "response": {
                "id": "resp_failed_123",
                "error": {
                    "type": "server_error",
                    "message": "The model encountered an error",
                },
            },
        }

        with (
            patch.object(
                ResponsesAPIRequestUtils,
                "update_responses_api_response_id_with_model_id",
                return_value=mock_responses_api_response,
            ),
            patch("litellm.responses.streaming_iterator.run_async_function") as mock_run_async,
            patch("litellm.responses.streaming_iterator.executor") as mock_executor,
        ):
            result = iterator._process_chunk(json.dumps(test_chunk_data))

            assert result is not None
            assert result.type == ResponsesAPIStreamEvents.RESPONSE_FAILED
            assert iterator.completed_response == result

            # Failure handler should have been called via _handle_failure
            mock_run_async.assert_called_once()
            call_kwargs = mock_run_async.call_args
            assert call_kwargs[1]["async_function"] == mock_logging_obj.async_failure_handler

            mock_executor.submit.assert_called_once()
            submit_args = mock_executor.submit.call_args
            assert submit_args[0][0] == mock_logging_obj.failure_handler

    def test_process_chunk_response_incomplete_calls_success_handler(self):
        """
        Test that a RESPONSE_INCOMPLETE event routes to success handlers.
        Incomplete responses (e.g. max_output_tokens reached) are still valid
        responses with usage data — analogous to finish_reason='length' in chat.
        """
        from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator

        mock_response = Mock()
        mock_response.headers = {}
        mock_response.aiter_bytes = Mock()
        mock_logging_obj = Mock(spec=LiteLLMLoggingObj)
        mock_logging_obj.model_call_details = {"litellm_params": {}}
        mock_logging_obj.completion_start_time = None
        mock_logging_obj.async_failure_handler = Mock()
        mock_logging_obj.failure_handler = Mock()
        mock_logging_obj.async_success_handler = Mock()
        mock_logging_obj.success_handler = Mock()
        mock_config = Mock(spec=BaseResponsesAPIConfig)

        mock_responses_api_response = Mock(spec=ResponsesAPIResponse)
        mock_responses_api_response.id = "resp_incomplete_123"
        mock_responses_api_response.incomplete_details = {"reason": "max_output_tokens"}
        mock_responses_api_response.usage = ResponseAPIUsage(input_tokens=3, output_tokens=2, total_tokens=5)

        mock_incomplete_event = Mock(spec=ResponseIncompleteEvent)
        mock_incomplete_event.type = ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE
        mock_incomplete_event.response = mock_responses_api_response

        mock_config.transform_streaming_response.return_value = mock_incomplete_event

        iterator = ResponsesAPIStreamingIterator(
            response=mock_response,
            model="gpt-5.5",
            responses_api_provider_config=mock_config,
            logging_obj=mock_logging_obj,
            litellm_metadata={"model_info": {"id": "model_123"}},
            custom_llm_provider="openai",
        )

        test_chunk_data = {
            "type": "response.incomplete",
            "response": {
                "id": "resp_incomplete_123",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
        }

        with (
            patch.object(
                ResponsesAPIRequestUtils,
                "update_responses_api_response_id_with_model_id",
                return_value=mock_responses_api_response,
            ),
            patch("asyncio.get_running_loop"),
            patch("litellm.responses.streaming_iterator.spawn_logging_task") as mock_spawn_logging_task,
            patch("litellm.responses.streaming_iterator.executor") as mock_executor,
        ):
            result = iterator._process_chunk(json.dumps(test_chunk_data))

            assert result is not None
            assert result.type == ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE
            assert iterator.completed_response == result

            # Success handlers are dispatched as one async task (via _handle_logging_completed_response);
            # the sync handler must never be submitted to the executor concurrently (LIT-4210)
            spawned_task_names: Final = [call.kwargs["task_name"] for call in mock_spawn_logging_task.call_args_list]
            assert spawned_task_names.count("Responses stream success logging") == 1
            mock_executor.submit.assert_not_called()

            # Failure handlers should NOT have been called
            mock_logging_obj.async_failure_handler.assert_not_called()
            mock_logging_obj.failure_handler.assert_not_called()

def _sse(*events: Mapping[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events),
    )


def _openai_stream_cut_after(partial: str) -> httpx.Response:
    return _sse(
        *(
            ({
                "type": "response.output_text.delta", "sequence_number": 0,
                "item_id": "msg_primary", "output_index": 0, "content_index": 0, "delta": partial,
            },)
            if partial else ()
        ),
        {
            "type": "error", "sequence_number": 1,
            "error": {"type": "server_error", "code": "internal_error", "message": "interrupted"},
        },
    )


def _anthropic_stream(text: str) -> httpx.Response:
    return _sse(
        {"type": "message_start", "message": {
            "id": "msg_fallback", "type": "message", "role": "assistant",
            "model": "claude-fallback", "content": [], "usage": {"input_tokens": 10, "output_tokens": 0},
        }},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    )


def _primary_with_fallback(fallback_model: str) -> Router:
    return Router(
        model_list=[
            {"model_name": "primary", "litellm_params": {"model": "openai/gpt-6-astra", "api_key": "synthetic"}},
            {"model_name": "fallback", "litellm_params": {"model": fallback_model, "api_key": "synthetic"}},
        ],
        fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
    )


def _streamed_text(events: tuple[Any, ...]) -> str:
    return "".join(event.delta for event in events if event.type == ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA)


@pytest.fixture
def claude_with_prefill() -> str:
    model: Final = "anthropic/claude-prefill-capable-test-model"
    litellm.register_model(
        {model: {"litellm_provider": "anthropic", "mode": "chat", "supports_assistant_prefill": True}},
        persist_across_reloads=False,
    )
    litellm.get_model_info.cache_clear()
    return model


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", ["", "1, 2, "])
async def test_responses_fallback_can_continue_on_a_provider_without_prefill(
    partial: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    prompt: Final = "Print the integers 1 through 5, separated by commas."
    primary: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=_openai_stream_cut_after(partial)
    )

    def no_prefill_provider(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        if body["messages"][-1]["role"] != "user":
            return httpx.Response(
                400,
                json={"type": "error", "error": {
                    "type": "invalid_request_error", "message": "The conversation must end with a user message",
                }},
            )
        return _anthropic_stream("3, 4, 5" if partial else "1, 2, 3, 4, 5")

    fallback: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(side_effect=no_prefill_provider)
    router: Final = _primary_with_fallback("anthropic/claude-opus-5-5")
    try:
        stream: Final = await router.aresponses(model="primary", input=prompt, stream=True, max_output_tokens=100)
        events: Final = tuple([event async for event in stream])
        assert _streamed_text(events) == "1, 2, 3, 4, 5"
        assert events[-1].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
        assert primary.call_count == fallback.call_count == 1
        messages: Final = json.loads(fallback.calls.last.request.content)["messages"]
        assert messages[0] == {"role": "user", "content": [{"type": "text", "text": prompt}]}
        if partial:
            assert [message["role"] for message in messages] == ["user", "assistant", "user"]
            assert messages[-2] == {"role": "assistant", "content": [{"type": "text", "text": partial}]}
            assert json.dumps(partial) in messages[-1]["content"][0]["text"]
        else:
            assert len(messages) == 1
    finally:
        router.discard()


@pytest.mark.asyncio
async def test_responses_fallback_continues_a_claude_that_takes_prefill_from_its_own_partial(
    claude_with_prefill: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/responses").mock(return_value=_openai_stream_cut_after("1, 2, "))
    fallback: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_anthropic_stream(" 3, 4, 5")
    )
    router: Final = _primary_with_fallback(claude_with_prefill)
    try:
        stream: Final = await router.aresponses(
            model="primary", input="Print the integers 1 through 5.", stream=True, max_output_tokens=100
        )
        events: Final = tuple([event async for event in stream])
        assert _streamed_text(events) == "1, 2, 3, 4, 5"
        assert events[-1].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
        messages: Final = json.loads(fallback.calls.last.request.content)["messages"]
        assert [message["role"] for message in messages] == ["user", "assistant"]
        assert messages[-1]["content"][0]["text"].startswith("1, 2,")
    finally:
        router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_takes_prefill", [True, False], ids=["prefill", "request_to_continue"])
async def test_responses_fallback_continuation_drops_reasoning_the_fallback_cannot_decrypt(
    fallback_takes_prefill: bool,
    claude_with_prefill: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/responses").mock(return_value=_openai_stream_cut_after("1, 2, "))
    fallback: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_anthropic_stream(" 3, 4, 5")
    )
    router: Final = _primary_with_fallback(claude_with_prefill if fallback_takes_prefill else "anthropic/claude-opus-5-5")
    try:
        stream: Final = await router.aresponses(
            model="primary",
            input=[
                {"role": "user", "content": "Print the integers 1 through 5."},
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "primary-only-ciphertext"},
            ],
            stream=True,
            max_output_tokens=100,
        )
        _ = [event async for event in stream]
        assert fallback.call_count == 1
        assert "primary-only-ciphertext" not in fallback.calls.last.request.content.decode()
    finally:
        router.discard()


class _Numbers(BaseModel):
    model_config = ConfigDict(frozen=True)

    numbers: tuple[int, ...]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "constraint",
    [
        {"text": {"format": {"type": "json_schema", "name": "numbers", "strict": True, "schema": {"type": "object"}}}},
        {"text": {"format": {"type": "json_object"}}},
        {"tool_choice": "required", "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}]},
        {"text_format": _Numbers},
    ],
    ids=["json_schema", "json_object", "required_tool", "sdk_text_format"],
)
async def test_responses_fallback_surfaces_the_primary_error_once_constrained_output_was_streamed(
    constraint: dict[str, object],
    claude_with_prefill: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=_openai_stream_cut_after('{"numbers": [1, 2, ')
    )
    fallback: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_anthropic_stream("3]}")
    )
    router: Final = _primary_with_fallback(claude_with_prefill)
    try:
        stream: Final = await router.aresponses(
            model="primary", input="Numbers 1 to 3 as JSON.", stream=True, max_output_tokens=100, **constraint
        )
        with pytest.raises(litellm.InternalServerError, match="interrupted"):
            [event async for event in stream]
        assert fallback.call_count == 0
    finally:
        router.discard()


@pytest.mark.asyncio
async def test_responses_fallback_continues_within_the_callers_output_ceiling(
    claude_with_prefill: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/responses").mock(return_value=_openai_stream_cut_after("1, 2, "))
    fallback: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_anthropic_stream("3, 4, 5")
    )
    router: Final = _primary_with_fallback(claude_with_prefill)
    try:
        stream: Final = await router.aresponses(model="primary", input="Count to 5.", stream=True, max_output_tokens=100)
        events: Final = tuple([event async for event in stream])
        assert _streamed_text(events) == "1, 2, 3, 4, 5"
        assert json.loads(fallback.calls.last.request.content)["max_tokens"] == 100 - litellm.token_counter(
            text="1, 2, "
        )
    finally:
        router.discard()


@pytest.mark.asyncio
async def test_responses_fallback_surfaces_the_primary_error_once_the_cut_stream_used_the_output_ceiling(
    claude_with_prefill: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/responses").mock(return_value=_openai_stream_cut_after("1, 2, "))
    fallback: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_anthropic_stream("3, 4, 5")
    )
    router: Final = _primary_with_fallback(claude_with_prefill)
    try:
        stream: Final = await router.aresponses(
            model="primary", input="Count to 5.", stream=True, max_output_tokens=litellm.token_counter(text="1, 2, ")
        )
        with pytest.raises(litellm.InternalServerError, match="interrupted"):
            [event async for event in stream]
        assert fallback.call_count == 0
    finally:
        router.discard()


def _openai_stream_cut_mid_tool_call(preamble: str, *, announce_item: bool = True) -> httpx.Response:
    text: Final = {
        "type": "response.output_text.delta", "sequence_number": 0,
        "item_id": "msg_primary", "output_index": 0, "content_index": 0, "delta": preamble,
    }
    item_added: Final = {
        "type": "response.output_item.added", "sequence_number": 1, "output_index": 1,
        "item": {
            "type": "function_call", "id": "fc_primary", "call_id": "call_primary",
            "name": "lookup", "arguments": "", "status": "in_progress",
        },
    }
    arguments: Final = {
        "type": "response.function_call_arguments.delta", "sequence_number": 2,
        "item_id": "fc_primary", "output_index": 1, "delta": '{"city": "Par',
    }
    error: Final = {
        "type": "error", "sequence_number": 3,
        "error": {"type": "server_error", "code": "internal_error", "message": "interrupted"},
    }
    return _sse(*((text,) if preamble else ()), *((item_added,) if announce_item else ()), arguments, error)


def _anthropic_stream_cut_mid_tool_call(preamble: str, tool_block: Mapping[str, object] | None = None) -> httpx.Response:
    return _sse(
        {"type": "message_start", "message": {
            "id": "msg_primary", "type": "message", "role": "assistant",
            "model": "claude-primary", "content": [], "usage": {"input_tokens": 10, "output_tokens": 0},
        }},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": preamble}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": tool_block or {
            "type": "tool_use", "id": "toolu_primary", "name": "lookup", "input": {},
        }},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"city": "Par'}},
        {"type": "error", "error": {"type": "overloaded_error", "message": "interrupted"}},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("announce_item", [True, False], ids=["announced_item", "arguments_only"])
@pytest.mark.parametrize("preamble", ["Let me look that up. ", ""], ids=["after_text", "without_text"])
async def test_responses_fallback_surfaces_the_primary_error_once_the_cut_stream_began_a_tool_call(
    announce_item: bool, preamble: str, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=_openai_stream_cut_mid_tool_call(preamble, announce_item=announce_item)
    )
    fallback: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_anthropic_stream("It is sunny in Paris.")
    )
    router: Final = _primary_with_fallback("anthropic/claude-opus-5-5")
    try:
        stream: Final = await router.aresponses(
            model="primary",
            input="What is the weather in Paris?",
            stream=True,
            tools=[{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
        )
        with pytest.raises(litellm.InternalServerError, match="interrupted"):
            [event async for event in stream]
        assert fallback.call_count == 0
    finally:
        router.discard()


def _openai_stream_cut_after_event(preamble: str, event: Mapping[str, object]) -> httpx.Response:
    return _sse(
        {
            "type": "response.output_text.delta", "sequence_number": 0,
            "item_id": "msg_primary", "output_index": 0, "content_index": 0, "delta": preamble,
        },
        {**event, "sequence_number": 1},
        {
            "type": "error", "sequence_number": 2,
            "error": {"type": "server_error", "code": "internal_error", "message": "interrupted"},
        },
    )


def _openai_stream_cut_after_output_item(preamble: str, item: Mapping[str, object]) -> httpx.Response:
    return _openai_stream_cut_after_event(
        preamble, {"type": "response.output_item.added", "output_index": 1, "item": item}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "item",
    [
        {"type": "shell_call", "id": "sh_1", "call_id": "call_1", "action": {"commands": ["ls"]}, "status": "in_progress"},
        {
            "type": "apply_patch_call", "id": "apc_1", "call_id": "call_1", "status": "in_progress",
            "operation": {"type": "update_file", "path": "a.py", "diff": "@@"},
        },
        {
            "type": "local_shell_call", "id": "lsh_1", "call_id": "call_1", "status": "in_progress",
            "action": {"type": "exec", "command": ["ls"], "env": {}},
        },
        {
            "type": "computer_call", "id": "cu_1", "call_id": "call_1", "status": "in_progress",
            "action": {"type": "screenshot"}, "pending_safety_checks": [],
        },
        {"type": "mcp_approval_request", "id": "mcpr_1", "name": "lookup", "arguments": "{}", "server_label": "docs"},
    ],
    ids=lambda item: item["type"],
)
async def test_responses_fallback_surfaces_the_primary_error_once_the_cut_stream_began_a_client_run_tool_call(
    item: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=_openai_stream_cut_after_output_item("Let me check the repo. ", item)
    )
    fallback: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_anthropic_stream("The repo has two files.")
    )
    router: Final = _primary_with_fallback("anthropic/claude-opus-5-5")
    try:
        stream: Final = await router.aresponses(model="primary", input="What is in the repo?", stream=True)
        with pytest.raises(litellm.InternalServerError, match="interrupted"):
            [event async for event in stream]
        assert fallback.call_count == 0
    finally:
        router.discard()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_run_event",
    [
        {
            "type": "response.output_item.added", "output_index": 1,
            "item": {
                "type": "mcp_call", "id": "mcp_1", "name": "ask_question", "arguments": "{}",
                "server_label": "docs", "status": "in_progress",
            },
        },
        {"type": "response.mcp_call_arguments.delta", "output_index": 1, "item_id": "mcp_1", "delta": '{"question": "set'},
    ],
    ids=["mcp_call_item", "mcp_call_arguments"],
)
async def test_responses_fallback_continues_after_a_server_run_mcp_call(
    server_run_event: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=_openai_stream_cut_after_event("Let me check the docs. ", server_run_event)
    )
    fallback: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_anthropic_stream("The docs cover setup.")
    )
    router: Final = _primary_with_fallback("anthropic/claude-opus-5-5")
    try:
        stream: Final = await router.aresponses(model="primary", input="What do the docs cover?", stream=True)
        events: Final = tuple([event async for event in stream])
        assert _streamed_text(events).endswith("The docs cover setup.")
        assert fallback.call_count == 1
    finally:
        router.discard()


@pytest.mark.asyncio
async def test_responses_fallback_continues_when_allowed_tools_in_auto_mode_leaves_the_reply_open(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    openai: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        side_effect=[
            _openai_stream_cut_after("1, 2, "),
            _sse(
                {
                    "type": "response.output_text.delta", "sequence_number": 0,
                    "item_id": "msg_fallback", "output_index": 0, "content_index": 0, "delta": "3, 4, 5",
                },
                {
                    "type": "response.completed", "sequence_number": 1,
                    "response": {
                        "id": "resp_fallback", "object": "response", "created_at": 0, "status": "completed",
                        "model": "gpt-6.1-terra", "output": [],
                        "usage": {"input_tokens": 5, "output_tokens": 5, "total_tokens": 10},
                    },
                },
            ),
        ]
    )
    router: Final = _primary_with_fallback("openai/gpt-6.1-terra")
    try:
        stream: Final = await router.aresponses(
            model="primary",
            input="Print the integers 1 through 5.",
            stream=True,
            tools=[{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
            tool_choice={"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "lookup"}]},
        )
        events: Final = tuple([event async for event in stream])
        assert _streamed_text(events) == "1, 2, 3, 4, 5"
        assert openai.call_count == 2
        continued_input: Final = json.loads(openai.calls.last.request.content)["input"]
        assert [item["role"] for item in continued_input[-2:]] == ["assistant", "user"]
    finally:
        router.discard()


@pytest.mark.asyncio
async def test_responses_fallback_surfaces_a_content_filter_that_cut_the_stream_mid_answer(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        return_value=_sse(
            {
                "type": "response.output_text.delta", "sequence_number": 0,
                "item_id": "msg_primary", "output_index": 0, "content_index": 0, "delta": "Step one is to obtain the",
            },
            {
                "type": "error", "sequence_number": 1,
                "error": {
                    "type": "invalid_request_error", "code": "content_policy_violation",
                    "message": "The response was halted mid-stream.", "param": None,
                },
            },
        )
    )
    fallback: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_anthropic_stream(" reagents.")
    )
    router: Final = Router(
        model_list=[
            {"model_name": "primary", "litellm_params": {"model": "openai/gpt-6-astra", "api_key": "synthetic"}},
            {"model_name": "fallback", "litellm_params": {"model": "anthropic/claude-opus-5-5", "api_key": "synthetic"}},
        ],
        fallbacks=[{"primary": ["fallback"]}],
        content_policy_fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
    )
    try:
        stream: Final = await router.aresponses(model="primary", input="How do I make it?", stream=True)
        with pytest.raises(litellm.ContentPolicyViolationError, match="halted mid-stream"):
            [event async for event in stream]
        assert fallback.call_count == 0
    finally:
        router.discard()


@pytest.mark.asyncio
async def test_bridged_responses_fallback_surfaces_the_primary_error_once_the_cut_stream_began_a_tool_call(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        side_effect=[
            _anthropic_stream_cut_mid_tool_call("Let me look that up. "),
            _anthropic_stream("It is sunny in Paris."),
        ]
    )
    router: Final = Router(
        model_list=[
            {"model_name": "primary", "litellm_params": {"model": "anthropic/claude-primary", "api_key": "synthetic"}},
            {"model_name": "fallback", "litellm_params": {"model": "anthropic/claude-opus-5-5", "api_key": "synthetic"}},
        ],
        fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
    )
    try:
        stream: Final = await router.aresponses(
            model="primary",
            input="What is the weather in Paris?",
            stream=True,
            tools=[{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
        )
        with pytest.raises(litellm.InternalServerError, match="interrupted"):
            [event async for event in stream]
        assert provider.call_count == 1
    finally:
        router.discard()


@pytest.mark.asyncio
async def test_bridged_responses_fallback_continues_after_a_server_run_tool_search(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        side_effect=[
            _anthropic_stream_cut_mid_tool_call(
                "Let me find the right tool. ",
                {"type": "server_tool_use", "id": "srvtoolu_primary", "name": "tool_search_tool_regex", "input": {}},
            ),
            _anthropic_stream("It is sunny in Paris."),
        ]
    )
    router: Final = Router(
        model_list=[
            {"model_name": "primary", "litellm_params": {"model": "anthropic/claude-primary", "api_key": "synthetic"}},
            {"model_name": "fallback", "litellm_params": {"model": "anthropic/claude-opus-5-5", "api_key": "synthetic"}},
        ],
        fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
    )
    try:
        stream: Final = await router.aresponses(
            model="primary",
            input="What is the weather in Paris?",
            stream=True,
            tools=[
                {"type": "tool_search", "execution": "server"},
                {"type": "function", "name": "lookup", "parameters": {"type": "object"}, "defer_loading": True},
            ],
        )
        events: Final = tuple([event async for event in stream])
        assert _streamed_text(events).endswith("It is sunny in Paris.")
        assert provider.call_count == 2
    finally:
        router.discard()


def _openai_completed(model: str) -> Mapping[str, object]:
    return {
        "type": "response.completed", "sequence_number": 1,
        "response": {
            "id": f"resp_{model}", "object": "response", "created_at": 0, "status": "completed", "model": model,
            "output": [], "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary_fails_pre_stream", "request_level_fallbacks"),
    [(True, False), (False, False), (False, True)],
    ids=["pre_stream_then_hop_stream_failure", "two_mid_stream_failures", "request_level_fallbacks"],
)
async def test_responses_fallback_chain_reaches_the_second_entry_after_a_hop_stream_fails(
    primary_fails_pre_stream: bool,
    request_level_fallbacks: bool,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: fallbacks=[{"primary": ["fb1", "fb2"]}]. fb1 is reached (after the primary failed before or
    during streaming) and then fails mid-stream; fb2 must still be tried, including when the fallbacks list
    came with the request rather than the router."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    calls: Final[list[str]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        model: Final = json.loads(request.content)["model"]
        calls.append(model)
        if model == "primary-model" and primary_fails_pre_stream:
            return httpx.Response(500, json={"error": {"message": "primary down", "type": "server_error"}})
        if model in ("primary-model", "fb1-model"):
            return _openai_stream_cut_after("")
        return _sse(_openai_completed(model))

    respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=upstream)
    fallbacks: Final = [{"primary": ["fb1", "fb2"]}]
    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": f"openai/{name}-model", "api_key": "sk-test"}}
            for name in ("primary", "fb1", "fb2")
        ],
        num_retries=0,
        **({} if request_level_fallbacks else {"fallbacks": fallbacks}),
    )
    try:
        stream: Final = await router.aresponses(
            model="primary", input="hi", stream=True, **({"fallbacks": fallbacks} if request_level_fallbacks else {})
        )
        events: Final = [event async for event in stream]
    finally:
        router.discard()

    assert calls == ["primary-model", "fb1-model", "fb2-model"]
    assert [event.type for event in events] == [ResponsesAPIStreamEvents.RESPONSE_COMPLETED]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "falls_back"),
    [
        ({"type": "tokens", "code": "rate_limit_exceeded", "message": "rate limited"}, True),
        ({"type": "invalid_request_error", "code": "invalid_request_error", "message": "bad request"}, False),
    ],
    ids=["retriable_429_falls_back", "client_400_surfaces"],
)
async def test_responses_in_stream_error_event_falls_back_only_when_retriable(
    error: Mapping[str, object], falls_back: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retriable in-stream error event (429) takes the router's mid-stream fallback path; a 400-mapped one
    surfaces to the caller without invoking a fallback."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    calls: Final[list[str]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        model: Final = json.loads(request.content)["model"]
        calls.append(model)
        if model == "primary-model":
            return _sse({"type": "error", "sequence_number": 0, "error": error})
        return _sse(_openai_completed(model))

    respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=upstream)
    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": f"openai/{name}-model", "api_key": "sk-test"}}
            for name in ("primary", "fallback")
        ],
        fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
    )
    try:
        stream: Final = await router.aresponses(model="primary", input="hi", stream=True)
        if falls_back:
            events: Final = [event async for event in stream]
            assert [event.type for event in events] == [ResponsesAPIStreamEvents.RESPONSE_COMPLETED]
            assert calls == ["primary-model", "fallback-model"]
        else:
            with pytest.raises(litellm.BadRequestError) as exc_info:
                async for _ in stream:
                    pass
            assert exc_info.value.status_code == 400
            assert calls == ["primary-model"]
    finally:
        router.discard()


def _openai_response(model: str, status: str) -> Mapping[str, object]:
    return {
        "id": f"resp_{model}",
        "object": "response",
        "created_at": 0,
        "status": status,
        "model": model,
        "output": [],
    }


def _openai_created(model: str) -> Mapping[str, object]:
    return {"type": "response.created", "sequence_number": 0, "response": _openai_response(model, "in_progress")}


_INTERRUPTED: Final = {"code": "server_error", "message": "interrupted"}
_IN_STREAM_FAILURES: Final = (
    {"type": "error", "error": {"type": "server_error", **_INTERRUPTED}},
    {"type": "response.failed", "response": {**_openai_response("primary-model", "failed"), "error": _INTERRUPTED}},
)
_COMPLETED_TOOL_CALL: Final = {
    "type": "response.output_item.done",
    "output_index": 0,
    "item": {
        "type": "function_call",
        "id": "fc_primary",
        "call_id": "call_primary",
        "name": "shell",
        "arguments": '{"command": "echo run"}',
        "status": "completed",
    },
}
_SHELL_TOOL: Final = {"type": "function", "name": "shell", "parameters": {"type": "object"}}


def _upstream_streaming(*primary_events: Mapping[str, object]) -> Callable[[httpx.Request], httpx.Response]:
    def upstream(request: httpx.Request) -> httpx.Response:
        model: Final = json.loads(request.content)["model"]
        if model == "primary-model":
            return _sse(*({**event, "sequence_number": index} for index, event in enumerate(primary_events)))
        return _sse(_openai_created(model), _openai_completed(model))

    return upstream


def _requested_models(route: respx.Route) -> list[str]:
    return [json.loads(call.request.content)["model"] for call in route.calls]


def _openai_primary_with_fallback() -> Router:
    return Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": f"openai/{name}-model", "api_key": "sk-test"}}
            for name in ("primary", "fallback")
        ],
        fallbacks=[{"primary": ["fallback"]}],
        num_retries=0,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", _IN_STREAM_FAILURES, ids=["error_event", "response_failed"])
async def test_responses_fallback_surfaces_the_primary_error_once_a_completed_tool_call_was_delivered(
    failure: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        side_effect=_upstream_streaming(_openai_created("primary-model"), _COMPLETED_TOOL_CALL, failure)
    )
    router: Final = _openai_primary_with_fallback()
    try:
        stream: Final = await router.aresponses(
            model="primary", input="Run echo run.", stream=True, tools=[_SHELL_TOOL], tool_choice="required"
        )
        assert isinstance(stream, AsyncIterator)
        events: Final = aiter(stream)
        created: Final = await anext(events)
        done: Final = await anext(events)
        with pytest.raises(litellm.InternalServerError, match="interrupted"):
            await anext(events)
    finally:
        router.discard()
    assert created.type == ResponsesAPIStreamEvents.RESPONSE_CREATED
    assert done.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE
    assert getattr(getattr(done, "item"), "call_id") == "call_primary"
    assert _requested_models(route) == ["primary-model"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", _IN_STREAM_FAILURES, ids=["error_event", "response_failed"])
async def test_responses_fallback_takes_over_a_stream_that_failed_before_any_output_item(
    failure: Mapping[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = respx_mock.post("https://api.openai.com/v1/responses").mock(
        side_effect=_upstream_streaming(_openai_created("primary-model"), failure)
    )
    router: Final = _openai_primary_with_fallback()
    try:
        stream: Final = await router.aresponses(
            model="primary", input="Run echo run.", stream=True, tools=[_SHELL_TOOL], tool_choice="required"
        )
        events: Final = [event async for event in stream]
    finally:
        router.discard()
    assert [event.type for event in events] == [
        ResponsesAPIStreamEvents.RESPONSE_CREATED,
        ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
    ]
    assert getattr(getattr(events[0], "response"), "model") == "fallback-model"
    assert _requested_models(route) == ["primary-model", "fallback-model"]


_CUT_PRIMARY_PRICES: Final = (1e-6, 4e-6)
_CUT_MIDDLE_PRICES: Final = (2e-6, 8e-6)
_FALLBACK_PRICES: Final = (3e-6, 12e-6)
_FALLBACK_USAGE: Final = (40, 5)
_CUT_REPORTED_USAGE: Final = (12, 7)


@pytest.fixture
def priced_cut_and_fallback() -> None:
    prices: Final = (
        ("openai/primary-model", _CUT_PRIMARY_PRICES),
        ("openai/middle-model", _CUT_MIDDLE_PRICES),
        ("openai/fallback-model", _FALLBACK_PRICES),
    )
    litellm.register_model(
        {
            model: {
                "litellm_provider": "openai",
                "mode": "responses",
                "input_cost_per_token": input_price,
                "output_cost_per_token": output_price,
            }
            for model, (input_price, output_price) in prices
        },
        persist_across_reloads=False,
    )
    litellm.get_model_info.cache_clear()


class _SuccessPayloads(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.payloads: tuple[StandardLoggingPayload, ...] = ()
        self.logged: Final = asyncio.Event()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.payloads = (*self.payloads, cast(StandardLoggingPayload, kwargs["standard_logging_object"]))
        self.logged.set()


def _cut_failure(model: str, reported_usage: bool) -> Mapping[str, object]:
    usage: Final = (
        {"usage": {
            "input_tokens": _CUT_REPORTED_USAGE[0],
            "output_tokens": _CUT_REPORTED_USAGE[1],
            "total_tokens": sum(_CUT_REPORTED_USAGE),
        }}
        if reported_usage
        else {}
    )
    return {
        "type": "response.failed",
        "response": {**_openai_response(model, "failed"), "error": _INTERRUPTED, **usage},
    }


def _text_delta(text: str) -> Mapping[str, object]:
    return {
        "type": "response.output_text.delta", "item_id": "msg_primary", "output_index": 0, "content_index": 0,
        "delta": text,
    }


def _cut_stream(model: str, reported_usage: bool) -> httpx.Response:
    return _sse(*(
        {**event, "sequence_number": index}
        for index, event in enumerate((
            _openai_created(model),
            _text_delta("Every evening, Mara"),
            _text_delta(" climbed the tower"),
            _cut_failure(model, reported_usage),
        ))
    ))


def _fallback_completed_stream(model: str) -> httpx.Response:
    completed: Final = _openai_completed(model)
    return _sse(_openai_created(model), {
        **completed,
        "response": {**completed["response"], "usage": {
            "input_tokens": _FALLBACK_USAGE[0],
            "output_tokens": _FALLBACK_USAGE[1],
            "total_tokens": sum(_FALLBACK_USAGE),
        }},
    })


def _priced(tokens: tuple[int, int], prices: tuple[float, float]) -> float:
    return tokens[0] * prices[0] + tokens[1] * prices[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("reported_usage", [False, True], ids=["estimated_partial", "provider_reported_partial"])
async def test_responses_fallback_success_bills_the_cut_primary_partial_once(
    reported_usage: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _SuccessPayloads()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    def upstream(request: httpx.Request) -> httpx.Response:
        model: Final = json.loads(request.content)["model"]
        return _cut_stream(model, reported_usage) if model == "primary-model" else _fallback_completed_stream(model)

    respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=upstream)
    router: Final = _openai_primary_with_fallback()
    try:
        stream: Final = await router.aresponses(
            model="primary", input="Write a short story about a lighthouse keeper.", stream=True
        )
        events: Final = [event async for event in stream]
        await asyncio.wait_for(recorder.logged.wait(), timeout=10)
    finally:
        router.retire()

    assert events[-1].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    assert len(recorder.payloads) == 1
    payload: Final = recorder.payloads[0]
    partial_tokens: Final = (
        payload["prompt_tokens"] - _FALLBACK_USAGE[0],
        payload["completion_tokens"] - _FALLBACK_USAGE[1],
    )
    assert partial_tokens == _CUT_REPORTED_USAGE if reported_usage else min(partial_tokens) > 0
    partial_cost: Final = payload["cost_breakdown"]["additional_costs"]["mid_stream_partial_cost"]
    assert partial_cost == pytest.approx(_priced(partial_tokens, _CUT_PRIMARY_PRICES))
    assert payload["response_cost"] == pytest.approx(_priced(_FALLBACK_USAGE, _FALLBACK_PRICES) + partial_cost)


@pytest.mark.asyncio
async def test_responses_fallback_chain_bills_every_cut_partial_once(
    priced_cut_and_fallback: None, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    recorder: Final = _SuccessPayloads()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    def upstream(request: httpx.Request) -> httpx.Response:
        model: Final = json.loads(request.content)["model"]
        return _fallback_completed_stream(model) if model == "fallback-model" else _cut_stream(model, True)

    respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=upstream)
    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": f"openai/{name}-model", "api_key": "<API_KEY>"}}
            for name in ("primary", "middle", "fallback")
        ],
        fallbacks=[{"primary": ["middle", "fallback"]}],
        num_retries=0,
    )
    try:
        stream: Final = await router.aresponses(
            model="primary", input="Write a short story about a lighthouse keeper.", stream=True
        )
        events: Final = [event async for event in stream]
        await asyncio.wait_for(recorder.logged.wait(), timeout=10)
    finally:
        router.retire()

    assert events[-1].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    assert len(recorder.payloads) == 1
    payload: Final = recorder.payloads[0]
    assert (payload["prompt_tokens"], payload["completion_tokens"]) == (
        _FALLBACK_USAGE[0] + 2 * _CUT_REPORTED_USAGE[0],
        _FALLBACK_USAGE[1] + 2 * _CUT_REPORTED_USAGE[1],
    )
    partial_cost: Final = payload["cost_breakdown"]["additional_costs"]["mid_stream_partial_cost"]
    assert partial_cost == pytest.approx(
        _priced(_CUT_REPORTED_USAGE, _CUT_PRIMARY_PRICES) + _priced(_CUT_REPORTED_USAGE, _CUT_MIDDLE_PRICES)
    )
    assert payload["response_cost"] == pytest.approx(_priced(_FALLBACK_USAGE, _FALLBACK_PRICES) + partial_cost)


_CUT_PRE_TEXT_INPUT_TOKENS: Final = 40


@dataclasses.dataclass(frozen=True, slots=True)
class _Exports:
    payloads: tuple[StandardLoggingPayload, ...]
    clickhouse_rows: tuple[SpendLogRecord, ...]

    def failure_costs(self) -> tuple[float, ...]:
        return tuple(payload["response_cost"] for payload in self.payloads if payload["status"] == "failure")


class _ExportedRows(CustomLogger):
    def __init__(self, message_logging: bool = True) -> None:
        super().__init__(message_logging=message_logging)
        self.payloads: tuple[StandardLoggingPayload, ...] = ()
        self.clickhouse_rows: tuple[SpendLogRecord, ...] = ()
        self.logged: Final = asyncio.Event()

    def _export(self, kwargs: Mapping[str, object]) -> None:
        payload: Final = cast(StandardLoggingPayload, kwargs["standard_logging_object"])
        self.payloads = (*self.payloads, payload)
        self.clickhouse_rows = (*self.clickhouse_rows, spend_log_row_from_payload(payload, kwargs))

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self._export(kwargs)
        self.logged.set()

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self._export(kwargs)

    def exports(self) -> _Exports:
        return _Exports(self.payloads, self.clickhouse_rows)


class _RoutingCheckRows(_ExportedRows):
    def exempt_from_message_redaction(self) -> bool:
        return True


def _assert_exports_sum_to(exports: _Exports, cost: float, prompt_tokens: int, completion_tokens: int) -> None:
    expected: Final = (pytest.approx(cost), prompt_tokens, completion_tokens)
    assert (
        sum(payload["response_cost"] for payload in exports.payloads),
        sum(payload["prompt_tokens"] for payload in exports.payloads),
        sum(payload["completion_tokens"] for payload in exports.payloads),
    ) == expected
    assert (
        sum(row["spend"] or 0.0 for row in exports.clickhouse_rows),
        sum(row["prompt_tokens"] for row in exports.clickhouse_rows),
        sum(row["completion_tokens"] for row in exports.clickhouse_rows),
    ) == expected


@dataclasses.dataclass(frozen=True, slots=True)
class _FallbackRun:
    client_usage: ResponseAPIUsage
    billed: StandardLoggingPayload
    exports: _Exports


def _pre_text_cut_stream(model: str) -> httpx.Response:
    return _sse(_openai_created(model), {
        "type": "response.failed",
        "sequence_number": 1,
        "response": {**_openai_response(model, "failed"), "error": _INTERRUPTED, "usage": {
            "input_tokens": _CUT_PRE_TEXT_INPUT_TOKENS, "output_tokens": 0, "total_tokens": _CUT_PRE_TEXT_INPUT_TOKENS,
        }},
    })


def _deepseek_completed_stream(request: httpx.Request) -> httpx.Response:
    chunks: Final = (
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": " and lit the lamp."}}]},
        {
            "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": _FALLBACK_USAGE[0],
                "completion_tokens": _FALLBACK_USAGE[1],
                "total_tokens": sum(_FALLBACK_USAGE),
            },
        },
    )
    envelope: Final = {"id": "chat_fallback", "object": "chat.completion.chunk", "created": 0, "model": "deepseek-chat"}
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(f"data: {json.dumps({**envelope, **chunk})}\n\n" for chunk in chunks)
        + f"data: {STREAM_SSE_DONE_STRING}\n\n",
    )


_REGISTERED_CALLBACK_LISTS: Final = (
    "success_callback", "failure_callback", "input_callback",
    "_async_success_callback", "_async_failure_callback", "_async_input_callback",
)


async def _cut_then_fall_back(
    upstream: Callable[[httpx.Request], httpx.Response],
    groups: Mapping[str, str],
    num_retries: int,
    shares_logging: bool,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    exporter_factory: Callable[[], _ExportedRows] = _ExportedRows,
    observers: tuple[CustomLogger, ...] = (),
    chat_upstream: Callable[[httpx.Request], httpx.Response] = _deepseek_completed_stream,
    cache_responses: bool = False,
) -> _FallbackRun:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    spend_rows: Final = _SuccessPayloads()
    exporter: Final = exporter_factory()
    for registered_callbacks in _REGISTERED_CALLBACK_LISTS:
        monkeypatch.setattr(litellm, registered_callbacks, [])
    monkeypatch.setattr(litellm, "callbacks", [spend_rows, *observers, exporter])
    respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=upstream)
    respx_mock.post("https://deepseek.example/beta/chat/completions").mock(side_effect=chat_upstream)
    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {
                "model": model, "api_key": "<API_KEY>",
                **({"api_base": "https://deepseek.example/beta"} if model.startswith("deepseek/") else {}),
            }}
            for name, model in groups.items()
        ],
        fallbacks=[{"primary": [name for name in groups if name != "primary"]}],
        num_retries=num_retries,
        cache_responses=cache_responses,
    )
    prompt: Final = "Write a short story about a lighthouse keeper."
    shared_logging: Final = (
        {
            "litellm_call_id": "shared-call",
            "litellm_logging_obj": litellm.utils.function_setup(
                original_function="aresponses", rules_obj=litellm.utils.Rules(), start_time=datetime.now(),
                model="primary", input=prompt, stream=True, litellm_call_id="shared-call",
            )[0],
        }
        if shares_logging
        else {}
    )
    try:
        stream: Final = await router.aresponses(model="primary", input=prompt, stream=True, **shared_logging)
        events: Final = [event async for event in stream]
        await asyncio.wait_for(exporter.logged.wait(), timeout=10)
    finally:
        router.retire()
    assert events[-1].type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    assert len(spend_rows.payloads) == 1
    return _FallbackRun(
        client_usage=cast(ResponseAPIUsage, cast(ResponseCompletedEvent, events[-1]).response.usage),
        billed=spend_rows.payloads[0],
        exports=exporter.exports(),
    )


def _cut_openai_upstream(cut_models: frozenset[str], reported_usage: bool) -> Callable[[httpx.Request], httpx.Response]:
    def upstream(request: httpx.Request) -> httpx.Response:
        model: Final = json.loads(request.content)["model"]
        return _cut_stream(model, reported_usage) if model in cut_models else _fallback_completed_stream(model)

    return upstream


_ONE_CUT: Final = frozenset({"primary-model"})
_TWO_CUTS: Final = frozenset({"primary-model", "middle-model"})
_OPENAI_FALLBACK: Final = MappingProxyType({"primary": "openai/primary-model", "fallback": "openai/fallback-model"})
_OPENAI_CHAIN: Final = MappingProxyType({
    "primary": "openai/primary-model", "middle": "openai/middle-model", "fallback": "openai/fallback-model",
})
_BRIDGED_FALLBACK: Final = MappingProxyType({"primary": "openai/primary-model", "fallback": "deepseek/deepseek-chat"})
_CUT_SCENARIOS: Final = (
    pytest.param(_ONE_CUT, False, _OPENAI_FALLBACK, id="estimated_partial"),
    pytest.param(_ONE_CUT, True, _OPENAI_FALLBACK, id="provider_reported_partial"),
    pytest.param(_TWO_CUTS, False, _OPENAI_CHAIN, id="estimated_chain"),
    pytest.param(_ONE_CUT, False, _BRIDGED_FALLBACK, id="chat_bridge_fallback"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
@pytest.mark.parametrize(("cut_models", "reported_usage", "groups"), _CUT_SCENARIOS)
async def test_responses_fallback_client_usage_carries_what_the_row_bills(
    cut_models: frozenset[str],
    reported_usage: bool,
    groups: Mapping[str, str],
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run: Final = await _cut_then_fall_back(
        _cut_openai_upstream(cut_models, reported_usage), groups, 0, shares_logging, respx_mock, monkeypatch
    )

    assert run.billed["prompt_tokens"] > _FALLBACK_USAGE[0]
    assert (
        run.client_usage.input_tokens,
        run.client_usage.output_tokens,
        run.client_usage.total_tokens,
        run.client_usage.cost,
    ) == (
        run.billed["prompt_tokens"],
        run.billed["completion_tokens"],
        run.billed["total_tokens"],
        pytest.approx(run.billed["response_cost"]),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
@pytest.mark.parametrize(("cut_models", "reported_usage", "groups"), _CUT_SCENARIOS)
async def test_responses_fallback_exported_rows_sum_to_the_bill(
    cut_models: frozenset[str],
    reported_usage: bool,
    groups: Mapping[str, str],
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run: Final = await _cut_then_fall_back(
        _cut_openai_upstream(cut_models, reported_usage), groups, 0, shares_logging, respx_mock, monkeypatch
    )

    failure_costs: Final = run.exports.failure_costs()
    assert failure_costs and all(cost > 0 for cost in failure_costs)
    _assert_exports_sum_to(
        run.exports, run.billed["response_cost"], run.billed["prompt_tokens"], run.billed["completion_tokens"]
    )


def _billing_of(payload: StandardLoggingPayload) -> tuple[object, ...]:
    return (
        payload["response_cost"],
        payload["cost_breakdown"],
        payload["prompt_tokens"],
        payload["completion_tokens"],
        payload["total_tokens"],
        payload["metadata"]["usage_object"],
    )


def _success_export(exports: _Exports) -> StandardLoggingPayload:
    return next(payload for payload in exports.payloads if payload["status"] == "success")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cut_models", "reported_usage", "groups", "shares_logging"),
    [
        pytest.param(_ONE_CUT, False, _OPENAI_FALLBACK, False, id="estimated_partial-sdk_logging"),
        pytest.param(_ONE_CUT, False, _OPENAI_FALLBACK, True, id="estimated_partial-proxy_logging"),
        pytest.param(_ONE_CUT, True, _OPENAI_FALLBACK, False, id="provider_reported_partial-sdk_logging"),
        pytest.param(_ONE_CUT, True, _OPENAI_FALLBACK, True, id="provider_reported_partial-proxy_logging"),
        pytest.param(_TWO_CUTS, False, _OPENAI_CHAIN, False, id="estimated_chain-sdk_logging"),
        pytest.param(_ONE_CUT, False, _BRIDGED_FALLBACK, False, id="chat_bridge_fallback-sdk_logging"),
        pytest.param(_ONE_CUT, False, _BRIDGED_FALLBACK, True, id="chat_bridge_fallback-proxy_logging"),
    ],
)
async def test_responses_fallback_success_record_of_a_logger_that_saw_every_cut_matches_an_uncut_answer(
    cut_models: frozenset[str],
    reported_usage: bool,
    groups: Mapping[str, str],
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uncut: Final = await _cut_then_fall_back(
        _cut_openai_upstream(frozenset(), reported_usage), {"primary": groups["fallback"]}, 0, False, respx_mock,
        monkeypatch,
    )
    run: Final = await _cut_then_fall_back(
        _cut_openai_upstream(cut_models, reported_usage), groups, 0, shares_logging, respx_mock, monkeypatch
    )

    assert len(run.exports.failure_costs()) == len(cut_models)
    assert _billing_of(_success_export(run.exports)) == _billing_of(_success_export(uncut.exports))


def _prometheus_counted(metric: str) -> float:
    samples: Final = itertools.chain.from_iterable(collected.samples for collected in REGISTRY.collect())
    return sum(sample.value for sample in samples if sample.name == f"{metric}_total")


@pytest.fixture
def prometheus_logger(monkeypatch: pytest.MonkeyPatch) -> Iterator[PrometheusLogger]:
    def clear_registry() -> None:
        registered: Final = tuple(REGISTRY._collector_to_names)  # pyright: ignore[reportPrivateUsage]  # no public list
        for collector in registered:
            REGISTRY.unregister(collector)

    clear_registry()
    monkeypatch.setattr(proxy_server.proxy_logging_obj.internal_usage_cache, "dual_cache", DualCache())
    monkeypatch.setattr(proxy_server, "premium_user", True)
    yield PrometheusLogger()
    clear_registry()


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
@pytest.mark.parametrize(("cut_models", "reported_usage", "groups"), _CUT_SCENARIOS)
async def test_responses_fallback_prometheus_counts_the_cut_once_alongside_an_exporter_that_logs_failures(
    cut_models: frozenset[str],
    reported_usage: bool,
    groups: Mapping[str, str],
    shares_logging: bool,
    priced_cut_and_fallback: None,
    prometheus_logger: PrometheusLogger,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run: Final = await _cut_then_fall_back(
        _cut_openai_upstream(cut_models, reported_usage), groups, 0, shares_logging, respx_mock, monkeypatch,
        observers=(prometheus_logger,),
    )

    assert run.billed["prompt_tokens"] > _FALLBACK_USAGE[0]
    assert (
        _prometheus_counted("litellm_spend_metric"),
        _prometheus_counted("litellm_input_tokens_metric"),
        _prometheus_counted("litellm_output_tokens_metric"),
        _prometheus_counted("litellm_total_tokens_metric"),
    ) == (
        pytest.approx(run.billed["response_cost"]),
        run.billed["prompt_tokens"],
        run.billed["completion_tokens"],
        run.billed["total_tokens"],
    )
    _assert_exports_sum_to(
        run.exports, run.billed["response_cost"], run.billed["prompt_tokens"], run.billed["completion_tokens"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
@pytest.mark.parametrize(("answering_model", "cut_attempts"), [("primary-model", 1), ("fallback-model", 2)])
async def test_responses_retry_bills_every_cut_attempt_once(
    answering_model: str,
    cut_attempts: int,
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary_calls: Final = itertools.count()

    def upstream(request: httpx.Request) -> httpx.Response:
        model: Final = json.loads(request.content)["model"]
        if model == "primary-model" and next(primary_calls) < cut_attempts:
            return _pre_text_cut_stream(model)
        return _fallback_completed_stream(model)

    run: Final = await _cut_then_fall_back(upstream, _OPENAI_FALLBACK, 1, shares_logging, respx_mock, monkeypatch)

    answer_prices: Final = _CUT_PRIMARY_PRICES if answering_model == "primary-model" else _FALLBACK_PRICES
    cut_input_tokens: Final = cut_attempts * _CUT_PRE_TEXT_INPUT_TOKENS
    assert (run.billed["prompt_tokens"], run.billed["completion_tokens"]) == (
        _FALLBACK_USAGE[0] + cut_input_tokens,
        _FALLBACK_USAGE[1],
    )
    assert run.billed["response_cost"] == pytest.approx(
        _priced(_FALLBACK_USAGE, answer_prices) + _priced((cut_input_tokens, 0), _CUT_PRIMARY_PRICES)
    )
    assert (run.client_usage.input_tokens, run.client_usage.cost) == (
        run.billed["prompt_tokens"],
        pytest.approx(run.billed["response_cost"]),
    )
    _assert_exports_sum_to(
        run.exports, run.billed["response_cost"], run.billed["prompt_tokens"], run.billed["completion_tokens"]
    )



_CLAUDE_CUT_INPUT: Final = MappingProxyType(
    {"input_tokens": 30, "cache_creation_input_tokens": 2000, "cache_read_input_tokens": 5000}
)
_CLAUDE_CUT_PRICES: Final = MappingProxyType({
    "input_cost_per_token": 1e-6,
    "output_cost_per_token": 5e-6,
    "cache_creation_input_token_cost": 1.25e-6,
    "cache_read_input_token_cost": 1e-7,
})
_CLAUDE_CUT_FALLBACK: Final = MappingProxyType(
    {"primary": "anthropic/claude-cut-model", "fallback": "openai/fallback-model"}
)


@pytest.fixture
def priced_claude_cut() -> None:
    litellm.register_model(
        {"anthropic/claude-cut-model": {"litellm_provider": "anthropic", "mode": "chat", **_CLAUDE_CUT_PRICES}},
        persist_across_reloads=False,
    )
    litellm.get_model_info.cache_clear()


class _ClaudeCutAfterText(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in (
            {"type": "message_start", "message": {
                "id": "msg_cut", "type": "message", "role": "assistant", "model": "claude-cut-model", "content": [],
                "usage": {**_CLAUDE_CUT_INPUT, "output_tokens": 1},
            }},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Every evening, Mara"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " climbed the tower"}},
        )).encode()
        raise httpx.ReadError("connection reset mid-stream")


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
async def test_responses_fallback_bills_a_cut_claude_primary_at_its_reported_input_and_cache_split(
    shares_logging: bool,
    priced_cut_and_fallback: None,
    priced_claude_cut: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ClaudeCutAfterText())
    )

    run: Final = await _cut_then_fall_back(
        _cut_openai_upstream(frozenset(), False), _CLAUDE_CUT_FALLBACK, 0, shares_logging, respx_mock, monkeypatch
    )

    cut_completion_tokens: Final = run.billed["completion_tokens"] - _FALLBACK_USAGE[1]
    cut_cost: Final = (
        _CLAUDE_CUT_INPUT["input_tokens"] * _CLAUDE_CUT_PRICES["input_cost_per_token"]
        + _CLAUDE_CUT_INPUT["cache_creation_input_tokens"] * _CLAUDE_CUT_PRICES["cache_creation_input_token_cost"]
        + _CLAUDE_CUT_INPUT["cache_read_input_tokens"] * _CLAUDE_CUT_PRICES["cache_read_input_token_cost"]
        + cut_completion_tokens * _CLAUDE_CUT_PRICES["output_cost_per_token"]
    )
    assert cut_completion_tokens > 0
    assert run.billed["prompt_tokens"] == _FALLBACK_USAGE[0] + sum(_CLAUDE_CUT_INPUT.values())
    assert run.billed["cost_breakdown"]["additional_costs"]["mid_stream_partial_cost"] == pytest.approx(cut_cost)
    assert run.billed["response_cost"] == pytest.approx(_priced(_FALLBACK_USAGE, _FALLBACK_PRICES) + cut_cost)
    client_cache: Final = run.client_usage.input_tokens_details
    assert client_cache is not None
    assert (client_cache.cached_tokens, client_cache.cache_write_tokens) == (
        _CLAUDE_CUT_INPUT["cache_read_input_tokens"],
        _CLAUDE_CUT_INPUT["cache_creation_input_tokens"],
    )


_ECHO_TOOL_ROUND_USAGE: Final = (30, 10)
_DEEPSEEK_API_BASE: Final = "https://deepseek.example/beta"


def _echo_call() -> dict[str, object]:
    return {
        "type": "function_call", "id": "fc_echo", "call_id": "call_echo", "name": "echo",
        "arguments": json.dumps({"value": "PING"}), "status": "completed",
    }


def _echo_tool_round(model: str) -> httpx.Response:
    return _sse(
        _openai_created(model),
        {"type": "response.output_item.done", "sequence_number": 1, "output_index": 0, "item": _echo_call()},
        {"type": "response.completed", "sequence_number": 2, "response": {
            **_openai_response(model, "completed"), "output": [_echo_call()], "usage": {
                "input_tokens": _ECHO_TOOL_ROUND_USAGE[0],
                "output_tokens": _ECHO_TOOL_ROUND_USAGE[1],
                "total_tokens": sum(_ECHO_TOOL_ROUND_USAGE),
            },
        }},
    )


def _cut_after_the_openai_tool_round(request: httpx.Request) -> httpx.Response:
    body: Final = json.loads(request.content)
    model: Final = body["model"]
    if "function_call_output" not in json.dumps(body["input"]):
        return _echo_tool_round(model)
    return _cut_stream(model, False) if model == "primary-model" else _fallback_completed_stream(model)


def _chat_sse(*chunks: Mapping[str, object]) -> str:
    envelope: Final = {"id": "chat_primary", "object": "chat.completion.chunk", "created": 0, "model": "deepseek-chat"}
    return "".join(f"data: {json.dumps({**envelope, **chunk})}\n\n" for chunk in chunks)


class _ChatCutAfterText(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _chat_sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Every evening, Mara"}}]}).encode()
        raise httpx.ReadError("connection reset mid-stream")


def _cut_after_the_deepseek_tool_round(request: httpx.Request) -> httpx.Response:
    if any(message.get("role") == "tool" for message in json.loads(request.content)["messages"]):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChatCutAfterText())
    call: Final = {
        "index": 0, "id": "call_echo", "type": "function",
        "function": {"name": "echo", "arguments": json.dumps({"value": "PING"})},
    }
    usage: Final = {
        "prompt_tokens": _ECHO_TOOL_ROUND_USAGE[0],
        "completion_tokens": _ECHO_TOOL_ROUND_USAGE[1],
        "total_tokens": sum(_ECHO_TOOL_ROUND_USAGE),
    }
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_chat_sse(
        {"choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [call]}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": usage},
    ) + f"data: {STREAM_SSE_DONE_STRING}\n\n")


async def _exported(recorder: _ExportedRows, rows: int) -> None:
    while len(recorder.payloads) < rows:
        await asyncio.sleep(0.01)


@dataclasses.dataclass(frozen=True, slots=True)
class _McpFallbackRun:
    client_usage: ResponseAPIUsage
    success: tuple[StandardLoggingPayload, ...]
    exports: _Exports


_MCP_PROMPT: Final = "Call echo with PING, then write a short story about a lighthouse keeper."


def _mcp_chain_router(groups: Mapping[str, str], num_retries: int) -> Router:
    return Router(
        model_list=[
            {"model_name": name, "litellm_params": {
                "model": model, "api_key": "<API_KEY>",
                **({"api_base": _DEEPSEEK_API_BASE} if model.startswith("deepseek/") else {}),
            }}
            for name, model in groups.items()
        ],
        fallbacks=[{"primary": [name for name in groups if name != "primary"]}],
        num_retries=num_retries,
    )


def _request_logging(shares_logging: bool) -> Mapping[str, object]:
    if not shares_logging:
        return {}
    return {
        "litellm_call_id": "shared-call",
        "litellm_logging_obj": litellm.utils.function_setup(
            original_function="aresponses", rules_obj=litellm.utils.Rules(), start_time=datetime.now(),
            model="primary", input=_MCP_PROMPT, stream=True, litellm_call_id="shared-call",
        )[0],
    }


async def _mcp_chain_events(router: Router, request_logging: Mapping[str, object]) -> list[object]:
    echo_tool: Final = MCPTool.model_validate(
        {"name": "echo", "inputSchema": {"type": "object", "properties": {"value": {"type": "string"}}}}, by_name=False
    )
    with patch.multiple(
        LiteLLM_Proxy_MCP_Handler,
        process_mcp_tools_without_openai_transform=AsyncMock(return_value=([echo_tool], {"echo": "demo"})),
        execute_tool_calls=AsyncMock(return_value=[{"tool_call_id": "call_echo", "result": "PING", "name": "echo"}]),
    ):
        stream: Final = await router.aresponses(
            model="primary", input=_MCP_PROMPT, stream=True, **request_logging,
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
        )
        return [event async for event in stream]


async def _mcp_cut_then_fall_back(
    groups: Mapping[str, str],
    openai_upstream: Callable[[httpx.Request], httpx.Response],
    num_retries: int,
    cuts: int,
    shares_logging: bool,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> _McpFallbackRun:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    spend_rows: Final = _SuccessPayloads()
    exporter: Final = _ExportedRows()
    monkeypatch.setattr(litellm, "callbacks", [spend_rows, exporter])
    respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=openai_upstream)
    respx_mock.post(f"{_DEEPSEEK_API_BASE}/chat/completions").mock(side_effect=_cut_after_the_deepseek_tool_round)
    router: Final = _mcp_chain_router(groups, num_retries)
    try:
        events: Final = await _mcp_chain_events(router, _request_logging(shares_logging))
        await asyncio.wait_for(_exported(exporter, len(groups) + (1 if shares_logging else cuts)), timeout=10)
    finally:
        router.retire()
    assert getattr(events[-1], "type", None) == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    return _McpFallbackRun(
        client_usage=cast(ResponseAPIUsage, cast(ResponseCompletedEvent, events[-1]).response.usage),
        success=spend_rows.payloads,
        exports=exporter.exports(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
@pytest.mark.parametrize("primary", ["openai/primary-model", "deepseek/deepseek-chat"], ids=["native", "chat_bridge"])
async def test_responses_mcp_fallback_after_a_tool_round_bills_the_cut_round_once(
    primary: str,
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run: Final = await _mcp_cut_then_fall_back(
        {"primary": primary, "fallback": "openai/fallback-model"},
        _cut_after_the_openai_tool_round, 0, 1, shares_logging, respx_mock, monkeypatch,
    )

    cut_round_failure: Final = run.exports.failure_costs()[0]
    answered: Final = next(row for row in run.success if row["model"] == "openai/fallback-model")
    fallback_tokens: Final = (
        _ECHO_TOOL_ROUND_USAGE[0] + _FALLBACK_USAGE[0],
        _ECHO_TOOL_ROUND_USAGE[1] + _FALLBACK_USAGE[1],
    )
    partial_cost: Final = answered["cost_breakdown"]["additional_costs"]["mid_stream_partial_cost"]
    assert answered["prompt_tokens"] > fallback_tokens[0] and answered["completion_tokens"] > fallback_tokens[1]
    assert partial_cost == pytest.approx(cut_round_failure)
    assert answered["response_cost"] == pytest.approx(_priced(fallback_tokens, _FALLBACK_PRICES) + partial_cost)
    _assert_client_and_exporters_match_the_spend_rows(run)


def _assert_client_and_exporters_match_the_spend_rows(run: _McpFallbackRun) -> None:
    billed: Final = sum(row["response_cost"] for row in run.success)
    prompt_tokens: Final = sum(row["prompt_tokens"] for row in run.success)
    completion_tokens: Final = sum(row["completion_tokens"] for row in run.success)
    assert (run.client_usage.input_tokens, run.client_usage.output_tokens, run.client_usage.cost) == (
        prompt_tokens,
        completion_tokens,
        pytest.approx(billed),
    )
    _assert_exports_sum_to(run.exports, billed, prompt_tokens, completion_tokens)


def _mcp_upstream_cutting(
    cut_models: frozenset[str], pre_text_cuts: int, tool_rounds: int
) -> Callable[[httpx.Request], httpx.Response]:
    primary_calls: Final = itertools.count()

    def upstream(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        model: Final = body["model"]
        if model == "primary-model" and next(primary_calls) < pre_text_cuts:
            return _pre_text_cut_stream(model)
        if json.dumps(body["input"]).count("function_call_output") < tool_rounds:
            return _echo_tool_round(model)
        return _cut_stream(model, False) if model in cut_models else _fallback_completed_stream(model)

    return upstream


_MCP_CUT_SCENARIOS: Final = (
    pytest.param(_OPENAI_CHAIN, _TWO_CUTS, 0, 1, id="two_hop_chain"),
    pytest.param(_OPENAI_CHAIN, _TWO_CUTS, 0, 2, id="two_tool_rounds_per_hop"),
    pytest.param(_OPENAI_CHAIN, _TWO_CUTS, 1, 1, id="retried_primary_then_two_hop_chain"),
    pytest.param(_OPENAI_FALLBACK, _ONE_CUT, 1, 1, id="retry_then_fallback"),
    pytest.param(
        MappingProxyType({**_OPENAI_CHAIN, "middle": "deepseek/deepseek-chat"}),
        _ONE_CUT | {"deepseek-chat"}, 0, 1, id="chat_bridged_hop",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
@pytest.mark.parametrize(("groups", "cut_models", "pre_text_cuts", "tool_rounds"), _MCP_CUT_SCENARIOS)
async def test_responses_mcp_fallback_chain_bills_every_cut_round_once(
    groups: Mapping[str, str],
    cut_models: frozenset[str],
    pre_text_cuts: int,
    tool_rounds: int,
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run: Final = await _mcp_cut_then_fall_back(
        groups,
        _mcp_upstream_cutting(cut_models, pre_text_cuts, tool_rounds),
        pre_text_cuts,
        len(cut_models) + pre_text_cuts,
        shares_logging,
        respx_mock,
        monkeypatch,
    )

    _assert_client_and_exporters_match_the_spend_rows(run)


_FIXED_MARGIN: Final = 0.01


def _charge_fixed_margins(fixed_margins: Mapping[str, float], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm, "cost_margin_config", {provider: {"fixed_amount": fee} for provider, fee in fixed_margins.items()}
    )


class _ProviderBill:
    def __init__(self) -> None:
        self.cost: float = 0.0
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.tool_rounds: int = 0
        self.failed_rounds: int = 0

    def tool_round(self, model: str, response: httpx.Response) -> httpx.Response:
        self.tool_rounds += 1
        return self.charge(model, _ECHO_TOOL_ROUND_USAGE, response)

    def failed_round(self, model: str, tokens: tuple[int, int], response: httpx.Response) -> httpx.Response:
        self.failed_rounds += 1
        return self.charge(model, tokens, response)

    def charge(self, model: str, tokens: tuple[int, int], response: httpx.Response) -> httpx.Response:
        self.cost += sum(litellm.cost_per_token(model=model, prompt_tokens=tokens[0], completion_tokens=tokens[1]))
        self.prompt_tokens += tokens[0]
        self.completion_tokens += tokens[1]
        return response


def _openai_hops_ending_in_failure(
    bill: _ProviderBill, dead_models: frozenset[str], pre_text_cuts: int
) -> Callable[[httpx.Request], httpx.Response]:
    primary_calls: Final = itertools.count()

    def upstream(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        model: Final = body["model"]
        if model in dead_models or (model == "primary-model" and next(primary_calls) < pre_text_cuts):
            return bill.failed_round(f"openai/{model}", (_CUT_PRE_TEXT_INPUT_TOKENS, 0), _pre_text_cut_stream(model))
        if "function_call_output" not in json.dumps(body["input"]):
            return bill.tool_round(f"openai/{model}", _echo_tool_round(model))
        return bill.failed_round(f"openai/{model}", _CUT_REPORTED_USAGE, _cut_stream(model, True))

    return upstream


class _ChatCutReportingUsage(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _chat_sse({
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Every evening, Mara"}}],
            "usage": {
                "prompt_tokens": _CUT_REPORTED_USAGE[0],
                "completion_tokens": _CUT_REPORTED_USAGE[1],
                "total_tokens": sum(_CUT_REPORTED_USAGE),
            },
        }).encode()
        raise httpx.ReadError("connection reset mid-stream")


def _deepseek_hop_ending_in_failure(bill: _ProviderBill) -> Callable[[httpx.Request], httpx.Response]:
    def upstream(request: httpx.Request) -> httpx.Response:
        if not any(message.get("role") == "tool" for message in json.loads(request.content)["messages"]):
            return bill.tool_round("deepseek/deepseek-chat", _cut_after_the_deepseek_tool_round(request))
        cut: Final = httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChatCutReportingUsage())
        return bill.failed_round("deepseek/deepseek-chat", _CUT_REPORTED_USAGE, cut)

    return upstream


@dataclasses.dataclass(frozen=True, slots=True)
class _FailedMcpChainRun:
    success: tuple[StandardLoggingPayload, ...]
    exports: _Exports
    proxy_failure_row: float | None


def _proxy_failure_row(request_logging: Mapping[str, object]) -> float | None:
    from litellm.proxy.utils import _failure_fields_to_lift

    if "litellm_logging_obj" not in request_logging:
        return None
    lifted_cost: Final = _failure_fields_to_lift(request_logging).get("response_cost")
    return float(lifted_cost) if isinstance(lifted_cost, (int, float)) else 0.0


async def _mcp_chain_ending_in_failure(
    groups: Mapping[str, str],
    bill: _ProviderBill,
    dead_models: frozenset[str],
    pre_text_cuts: int,
    shares_logging: bool,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> _FailedMcpChainRun:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    spend_rows: Final = _SuccessPayloads()
    exporter: Final = _ExportedRows()
    monkeypatch.setattr(litellm, "callbacks", [spend_rows, exporter])
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        side_effect=_openai_hops_ending_in_failure(bill, dead_models, pre_text_cuts)
    )
    respx_mock.post(f"{_DEEPSEEK_API_BASE}/chat/completions").mock(side_effect=_deepseek_hop_ending_in_failure(bill))
    router: Final = _mcp_chain_router(groups, pre_text_cuts)
    request_logging: Final = _request_logging(shares_logging)
    try:
        with pytest.raises((litellm.InternalServerError, litellm.APIConnectionError)):
            await _mcp_chain_events(router, request_logging)
        failure_exports: Final = 1 if shares_logging else bill.failed_rounds
        await asyncio.wait_for(_exported(exporter, bill.tool_rounds + failure_exports), timeout=10)
    finally:
        router.retire()
    return _FailedMcpChainRun(spend_rows.payloads, exporter.exports(), _proxy_failure_row(request_logging))


_DEAD_FALLBACK: Final = frozenset({"fallback-model"})
_MCP_FAILING_SCENARIOS: Final = (
    pytest.param(_OPENAI_FALLBACK, frozenset[str](), 0, id="last_hop_fails"),
    pytest.param(_OPENAI_CHAIN, _DEAD_FALLBACK, 0, id="middle_and_last_fail"),
    pytest.param(_OPENAI_FALLBACK, _DEAD_FALLBACK, 1, id="retry_then_dead_fallback"),
    pytest.param(
        MappingProxyType({**_OPENAI_CHAIN, "middle": "deepseek/deepseek-chat"}),
        _DEAD_FALLBACK, 0, id="bridged_hop_then_dead_fallback",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("fixed_margin", [0.0, _FIXED_MARGIN], ids=["no_margin", "fixed_margin"])
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
@pytest.mark.parametrize(("groups", "dead_models", "pre_text_cuts"), _MCP_FAILING_SCENARIOS)
async def test_responses_mcp_fallback_chain_ending_in_failure_bills_every_cut_round_once(
    groups: Mapping[str, str],
    dead_models: frozenset[str],
    pre_text_cuts: int,
    shares_logging: bool,
    fixed_margin: float,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _charge_fixed_margins(MappingProxyType({"openai": fixed_margin, "deepseek": fixed_margin}), monkeypatch)
    bill: Final = _ProviderBill()
    run: Final = await _mcp_chain_ending_in_failure(
        groups, bill, dead_models, pre_text_cuts, shares_logging, respx_mock, monkeypatch
    )

    charged: Final = bill.cost + fixed_margin
    if run.proxy_failure_row is None:
        _assert_exports_sum_to(run.exports, charged, bill.prompt_tokens, bill.completion_tokens)
    else:
        assert sum(row["response_cost"] for row in run.success) + run.proxy_failure_row == pytest.approx(charged)


def _provider_billed_cuts(
    bill: _ProviderBill, cut_models: frozenset[str], pre_text_cuts: int = 0
) -> Callable[[httpx.Request], httpx.Response]:
    primary_calls: Final = itertools.count()

    def upstream(request: httpx.Request) -> httpx.Response:
        model: Final = json.loads(request.content)["model"]
        if model == "primary-model" and next(primary_calls) < pre_text_cuts:
            return bill.failed_round(f"openai/{model}", (_CUT_PRE_TEXT_INPUT_TOKENS, 0), _pre_text_cut_stream(model))
        if model in cut_models:
            return bill.failed_round(f"openai/{model}", _CUT_REPORTED_USAGE, _cut_stream(model, True))
        return bill.charge(f"openai/{model}", _FALLBACK_USAGE, _fallback_completed_stream(model))

    return upstream


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
@pytest.mark.parametrize(
    ("cut_models", "groups"),
    [pytest.param(_ONE_CUT, _OPENAI_FALLBACK, id="one_cut"), pytest.param(_TWO_CUTS, _OPENAI_CHAIN, id="two_cuts")],
)
@pytest.mark.parametrize(
    "exporter_factory",
    [
        pytest.param(_ExportedRows, id="logs_messages"),
        pytest.param(lambda: _ExportedRows(message_logging=False), id="message_logging_off"),
        pytest.param(_RoutingCheckRows, id="exempt_from_redaction"),
    ],
)
async def test_responses_fallback_failure_and_success_logs_sum_to_the_provider_bill(
    exporter_factory: Callable[[], _ExportedRows],
    cut_models: frozenset[str],
    groups: Mapping[str, str],
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bill: Final = _ProviderBill()
    run: Final = await _cut_then_fall_back(
        _provider_billed_cuts(bill, cut_models), groups, 0, shares_logging, respx_mock, monkeypatch, exporter_factory
    )

    _assert_exports_sum_to(run.exports, bill.cost, bill.prompt_tokens, bill.completion_tokens)
    assert (run.billed["response_cost"], run.billed["prompt_tokens"], run.billed["completion_tokens"]) == (
        pytest.approx(bill.cost),
        bill.prompt_tokens,
        bill.completion_tokens,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class _ProxyRows:
    success: tuple[StandardLoggingPayload, ...]
    failure: float | None


async def _proxy_rows_of_a_cut_chain(
    bill: _ProviderBill,
    cut_models: frozenset[str],
    groups: Mapping[str, str],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> _ProxyRows:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    spend_rows: Final = _SuccessPayloads()
    for registered_callbacks in _REGISTERED_CALLBACK_LISTS:
        monkeypatch.setattr(litellm, registered_callbacks, [])
    monkeypatch.setattr(litellm, "callbacks", [spend_rows])
    respx_mock.post("https://api.openai.com/v1/responses").mock(side_effect=_provider_billed_cuts(bill, cut_models))
    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": model, "api_key": "<API_KEY>"}}
            for name, model in groups.items()
        ],
        fallbacks=[{"primary": [name for name in groups if name != "primary"]}],
    )
    request_logging: Final = _request_logging(shares_logging=True)
    try:
        stream: Final = await router.aresponses(model="primary", input=_MCP_PROMPT, stream=True, **request_logging)
        _ = [event async for event in stream]
        await asyncio.wait_for(spend_rows.logged.wait(), timeout=10)
    except litellm.InternalServerError:
        pass
    finally:
        router.retire()
    return _ProxyRows(spend_rows.payloads, _proxy_failure_row(request_logging))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cut_models", "groups", "answered"),
    [
        pytest.param(_ONE_CUT, _OPENAI_FALLBACK, True, id="fallback_answers"),
        pytest.param(_TWO_CUTS, _OPENAI_CHAIN, True, id="chain_answers"),
        pytest.param(_ONE_CUT | {"fallback-model"}, _OPENAI_FALLBACK, False, id="fallback_dead"),
        pytest.param(_TWO_CUTS | {"fallback-model"}, _OPENAI_CHAIN, False, id="every_fallback_dead"),
    ],
)
@pytest.mark.parametrize("fixed_margin", [0.0, _FIXED_MARGIN], ids=["no_margin", "fixed_margin"])
async def test_responses_fallback_proxy_failure_row_bills_each_cut_once_whether_or_not_a_success_log_billed_it(
    fixed_margin: float,
    cut_models: frozenset[str],
    groups: Mapping[str, str],
    answered: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _charge_fixed_margins(MappingProxyType({"openai": fixed_margin}), monkeypatch)
    bill: Final = _ProviderBill()
    rows: Final = await _proxy_rows_of_a_cut_chain(bill, cut_models, groups, respx_mock, monkeypatch)

    assert len(rows.success) == int(answered)
    assert sum(row["response_cost"] for row in rows.success) + (rows.failure or 0.0) == pytest.approx(
        bill.cost + fixed_margin
    )


def _provider_billed_chat_answer(bill: _ProviderBill) -> Callable[[httpx.Request], httpx.Response]:
    def upstream(request: httpx.Request) -> httpx.Response:
        return bill.charge("deepseek/deepseek-chat", _FALLBACK_USAGE, _deepseek_completed_stream(request))

    return upstream


def _provider_billed_chat_cut(bill: _ProviderBill) -> Callable[[httpx.Request], httpx.Response]:
    def upstream(request: httpx.Request) -> httpx.Response:
        cut: Final = httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChatCutReportingUsage())
        return bill.failed_round("deepseek/deepseek-chat", _CUT_REPORTED_USAGE, cut)

    return upstream


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
@pytest.mark.parametrize(
    ("groups", "cut_models", "pre_text_cuts", "fixed_margins", "chat_upstream"),
    [
        pytest.param(
            _OPENAI_FALLBACK, _ONE_CUT, 0, MappingProxyType({"openai": _FIXED_MARGIN}), _provider_billed_chat_answer,
            id="fallback",
        ),
        pytest.param(
            _OPENAI_FALLBACK, frozenset[str](), 1, MappingProxyType({"openai": _FIXED_MARGIN}),
            _provider_billed_chat_answer, id="same_group_retry",
        ),
        pytest.param(
            _OPENAI_CHAIN, _TWO_CUTS, 0, MappingProxyType({"openai": _FIXED_MARGIN}), _provider_billed_chat_answer,
            id="two_hop_chain",
        ),
        pytest.param(
            MappingProxyType({**_OPENAI_CHAIN, "middle": "deepseek/deepseek-chat"}), _ONE_CUT, 0,
            MappingProxyType({"openai": _FIXED_MARGIN, "deepseek": _FIXED_MARGIN}), _provider_billed_chat_cut,
            id="two_hop_chain_through_a_chat_bridge",
        ),
        pytest.param(
            _BRIDGED_FALLBACK, _ONE_CUT, 0, MappingProxyType({"openai": _FIXED_MARGIN, "deepseek": 2 * _FIXED_MARGIN}),
            _provider_billed_chat_answer, id="larger_fee_on_the_fallback",
        ),
        pytest.param(
            _BRIDGED_FALLBACK, _ONE_CUT, 0, MappingProxyType({"openai": 2 * _FIXED_MARGIN, "deepseek": _FIXED_MARGIN}),
            _provider_billed_chat_answer, id="larger_fee_on_the_cut",
        ),
    ],
)
async def test_responses_fallback_charges_the_fixed_margin_once_per_request(
    groups: Mapping[str, str],
    cut_models: frozenset[str],
    pre_text_cuts: int,
    fixed_margins: Mapping[str, float],
    chat_upstream: Callable[[_ProviderBill], Callable[[httpx.Request], httpx.Response]],
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _charge_fixed_margins(fixed_margins, monkeypatch)
    bill: Final = _ProviderBill()
    run: Final = await _cut_then_fall_back(
        _provider_billed_cuts(bill, cut_models, pre_text_cuts),
        groups,
        pre_text_cuts,
        shares_logging,
        respx_mock,
        monkeypatch,
        chat_upstream=chat_upstream(bill),
    )

    charged: Final = bill.cost + max(fixed_margins.values())
    assert (run.billed["response_cost"], run.billed["cost_breakdown"]["total_cost"], run.client_usage.cost) == (
        pytest.approx(charged),
        pytest.approx(charged),
        pytest.approx(charged),
    )
    _assert_exports_sum_to(run.exports, charged, bill.prompt_tokens, bill.completion_tokens)


def _cut_then_faked_stream_answer(bill: _ProviderBill) -> Callable[[httpx.Request], httpx.Response]:
    def upstream(request: httpx.Request) -> httpx.Response:
        model: Final = json.loads(request.content)["model"]
        if model in _ONE_CUT:
            return bill.failed_round(f"openai/{model}", _CUT_REPORTED_USAGE, _cut_stream(model, True))
        return bill.charge(f"openai/{model}", _FALLBACK_USAGE, httpx.Response(200, json=_fallback_answer(model)))

    return upstream


def _fallback_answer(model: str) -> Mapping[str, object]:
    return {
        **_openai_response(model, "completed"),
        "output": [{
            "type": "message", "id": "msg_fallback", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": "and lit the lamp.", "annotations": []}],
        }],
        "usage": {
            "input_tokens": _FALLBACK_USAGE[0],
            "output_tokens": _FALLBACK_USAGE[1],
            "total_tokens": sum(_FALLBACK_USAGE),
        },
    }


def _cut_then_streamed_answer(request: httpx.Request) -> httpx.Response:
    model: Final = json.loads(request.content)["model"]
    if model in _ONE_CUT:
        return _cut_stream(model, True)
    return _sse(
        _openai_created(model), {"type": "response.completed", "sequence_number": 1, "response": _fallback_answer(model)}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
async def test_responses_fallback_to_a_faked_stream_shows_the_client_the_fixed_margin_once(
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    litellm.register_model(
        {"openai/fallback-model": {
            "litellm_provider": "openai",
            "mode": "responses",
            "input_cost_per_token": _FALLBACK_PRICES[0],
            "output_cost_per_token": _FALLBACK_PRICES[1],
            "supports_native_streaming": False,
        }},
        persist_across_reloads=False,
    )
    litellm.get_model_info.cache_clear()
    _charge_fixed_margins({"openai": _FIXED_MARGIN}, monkeypatch)
    bill: Final = _ProviderBill()
    run: Final = await _cut_then_fall_back(
        _cut_then_faked_stream_answer(bill), _OPENAI_FALLBACK, 0, shares_logging, respx_mock, monkeypatch
    )

    charged: Final = bill.cost + _FIXED_MARGIN
    assert (run.billed["response_cost"], run.client_usage.cost) == (pytest.approx(charged), pytest.approx(charged))


@pytest.mark.asyncio
@pytest.mark.parametrize("native_streaming", [True, False], ids=["native_stream", "faked_stream"])
async def test_a_fallback_answer_after_a_cut_is_cached_with_its_own_fixed_margin(
    native_streaming: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not native_streaming:
        litellm.register_model(
            {"openai/fallback-model": {
                "litellm_provider": "openai",
                "mode": "responses",
                "input_cost_per_token": _FALLBACK_PRICES[0],
                "output_cost_per_token": _FALLBACK_PRICES[1],
                "supports_native_streaming": False,
            }},
            persist_across_reloads=False,
        )
        litellm.get_model_info.cache_clear()
    _charge_fixed_margins({"openai": _FIXED_MARGIN}, monkeypatch)
    cache: Final = Cache(type="local")
    monkeypatch.setattr(litellm, "cache", cache)
    upstream: Final = (
        _cut_then_streamed_answer if native_streaming else _cut_then_faked_stream_answer(_ProviderBill())
    )

    _ = await _cut_then_fall_back(upstream, _OPENAI_FALLBACK, 0, False, respx_mock, monkeypatch, cache_responses=True)

    cached_answers: Final = tuple(
        ResponsesAPIResponse.model_validate_json(cast(Mapping[str, str], entry)["response"])
        for entry in cache.cache.cache_dict.values()
    )
    answer_cost: Final = _priced(_FALLBACK_USAGE, _FALLBACK_PRICES)
    assert [cast(ResponseAPIUsage, answer.usage).cost for answer in cached_answers] == [
        pytest.approx(answer_cost + _FIXED_MARGIN)
    ]


def _pre_text_cut_then_streamed_answer(request: httpx.Request) -> httpx.Response:
    model: Final = json.loads(request.content)["model"]
    if model in _ONE_CUT:
        return _pre_text_cut_stream(model)
    return _sse(
        _openai_created(model), {"type": "response.completed", "sequence_number": 1, "response": _fallback_answer(model)}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("groups", [_OPENAI_FALLBACK, _BRIDGED_FALLBACK], ids=["responses", "chat_bridge"])
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
async def test_a_cut_answered_from_the_cache_logs_cost_breakdowns_that_add_up_to_their_bills(
    groups: Mapping[str, str],
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    litellm.register_model(
        {"deepseek/deepseek-chat": {
            "litellm_provider": "deepseek",
            "mode": "chat",
            "input_cost_per_token": _FALLBACK_PRICES[0],
            "output_cost_per_token": _FALLBACK_PRICES[1],
        }},
        persist_across_reloads=False,
    )
    litellm.get_model_info.cache_clear()
    _charge_fixed_margins({"openai": _FIXED_MARGIN, "deepseek": _FIXED_MARGIN}, monkeypatch)
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    _ = await _cut_then_fall_back(
        _pre_text_cut_then_streamed_answer, groups, 0, shares_logging, respx_mock, monkeypatch, cache_responses=True
    )
    calls_before_replay: Final = respx_mock.calls.call_count

    replay: Final = await _cut_then_fall_back(
        _pre_text_cut_then_streamed_answer, groups, 0, shares_logging, respx_mock, monkeypatch, cache_responses=True
    )

    logged: Final = (replay.billed, *replay.exports.payloads)
    cached_answer_bill: Final = _priced(_FALLBACK_USAGE, _FALLBACK_PRICES) + _FIXED_MARGIN
    assert respx_mock.calls.call_count == calls_before_replay + 1
    assert [(payload.get("cost_breakdown") or {}).get("total_cost") for payload in logged] == [
        pytest.approx(payload["response_cost"]) for payload in logged
    ]
    assert replay.client_usage.cost == pytest.approx(cached_answer_bill + replay.billed["response_cost"])


def _provider_billed_mcp_cuts(bill: _ProviderBill, cut_models: frozenset[str]) -> Callable[[httpx.Request], httpx.Response]:
    def upstream(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        model: Final = body["model"]
        if "function_call_output" not in json.dumps(body["input"]):
            return bill.tool_round(f"openai/{model}", _echo_tool_round(model))
        if model in cut_models:
            return bill.failed_round(f"openai/{model}", _CUT_REPORTED_USAGE, _cut_stream(model, True))
        return bill.charge(f"openai/{model}", _FALLBACK_USAGE, _fallback_completed_stream(model))

    return upstream


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
@pytest.mark.parametrize(
    ("groups", "cut_models"),
    [pytest.param(_OPENAI_FALLBACK, _ONE_CUT, id="fallback"), pytest.param(_OPENAI_CHAIN, _TWO_CUTS, id="two_hop_chain")],
)
async def test_responses_mcp_fallback_charges_the_fixed_margin_once_per_request(
    groups: Mapping[str, str],
    cut_models: frozenset[str],
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _charge_fixed_margins(MappingProxyType({"openai": _FIXED_MARGIN}), monkeypatch)
    bill: Final = _ProviderBill()
    run: Final = await _mcp_cut_then_fall_back(
        groups, _provider_billed_mcp_cuts(bill, cut_models), 0, len(cut_models), shares_logging, respx_mock, monkeypatch
    )

    charged: Final = bill.cost + _FIXED_MARGIN
    assert (sum(row["response_cost"] for row in run.success), run.client_usage.cost) == (
        pytest.approx(charged),
        pytest.approx(charged),
    )
    _assert_exports_sum_to(run.exports, charged, bill.prompt_tokens, bill.completion_tokens)


def _usage_with_details(tokens: tuple[int, int], details: Mapping[str, object]) -> Mapping[str, object]:
    return {"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": sum(tokens), **details}


_CUT_TOKEN_DETAILS: Final = MappingProxyType({
    "input_tokens_details": {
        "cached_tokens": 5,
        "cached_tokens_details": {"text_tokens": 3},
        "cache_write_tokens": 4,
        "audio_tokens": 2,
    },
    "output_tokens_details": {"reasoning_tokens": 3, "audio_tokens": 1},
})


def _cut_and_fallback_with_token_details(
    fallback_details: Mapping[str, object],
) -> Callable[[httpx.Request], httpx.Response]:
    def upstream(request: httpx.Request) -> httpx.Response:
        model: Final = json.loads(request.content)["model"]
        if model != "primary-model":
            completed: Final = _openai_completed(model)
            return _sse(_openai_created(model), {
                **completed,
                "response": {**completed["response"], "usage": _usage_with_details(_FALLBACK_USAGE, fallback_details)},
            })
        return _sse(*(
            {**event, "sequence_number": index}
            for index, event in enumerate((
                _openai_created(model),
                _text_delta("Every evening, Mara"),
                {"type": "response.failed", "response": {
                    **_openai_response(model, "failed"),
                    "error": _INTERRUPTED,
                    "usage": _usage_with_details(_CUT_REPORTED_USAGE, _CUT_TOKEN_DETAILS),
                }},
            ))
        ))

    return upstream


@pytest.mark.asyncio
@pytest.mark.parametrize("shares_logging", [False, True], ids=["sdk_logging", "proxy_logging"])
@pytest.mark.parametrize(
    ("fallback_details", "input_details_sum", "output_details_sum"),
    [
        pytest.param(
            {},
            {
                "cached_tokens": 5,
                "cached_tokens_details": {"text_tokens": 3},
                "cache_write_tokens": 4,
                "audio_tokens": 2,
            },
            {"reasoning_tokens": 3, "audio_tokens": 1},
            id="fallback_without_details",
        ),
        pytest.param(
            {
                "input_tokens_details": {
                    "cached_tokens": 10,
                    "cached_tokens_details": {"text_tokens": 7},
                    "cache_write_tokens": 6,
                    "audio_tokens": 3,
                },
                "output_tokens_details": {"reasoning_tokens": 2, "audio_tokens": 4},
            },
            {
                "cached_tokens": 15,
                "cached_tokens_details": {"text_tokens": 10},
                "cache_write_tokens": 10,
                "audio_tokens": 5,
            },
            {"reasoning_tokens": 5, "audio_tokens": 5},
            id="fallback_with_details",
        ),
    ],
)
async def test_responses_fallback_client_usage_details_add_every_token_detail_the_cut_stream_reported(
    fallback_details: Mapping[str, object],
    input_details_sum: Mapping[str, object],
    output_details_sum: Mapping[str, int],
    shares_logging: bool,
    priced_cut_and_fallback: None,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run: Final = await _cut_then_fall_back(
        _cut_and_fallback_with_token_details(fallback_details), _OPENAI_FALLBACK, 0, shares_logging, respx_mock,
        monkeypatch,
    )

    input_details: Final = run.client_usage.input_tokens_details
    output_details: Final = run.client_usage.output_tokens_details
    assert input_details is not None and output_details is not None
    assert (
        input_details.model_dump(include=set(input_details_sum), exclude_none=True),
        output_details.model_dump(include=set(output_details_sum), exclude_none=True),
    ) == (input_details_sum, output_details_sum)
