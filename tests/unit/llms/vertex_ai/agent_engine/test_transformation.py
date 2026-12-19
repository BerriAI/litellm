"""
Tests for Vertex AI Agent Engine transformation.

Tests the request transformation and streaming chunk parsing without making real API calls.
"""


import json
import traceback
from datetime import datetime
from typing import Final

import httpx
import pytest

from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler, get_async_httpx_client
from litellm.llms.vertex_ai.agent_engine.sse_iterator import (
    VertexAgentEngineResponseIterator,
)
from litellm.llms.vertex_ai.agent_engine.transformation import VertexAgentEngineConfig, VertexAgentEngineError
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import LlmProviders, ModelResponse
from litellm.utils import CustomStreamWrapper


class TestVertexAgentEngineTransformRequest:
    """Tests for transform_request method."""

    def test_transform_request_basic(self):
        """
        Test that transform_request correctly formats messages into Vertex Agent Engine payload.
        """
        config = VertexAgentEngineConfig()

        messages = [{"role": "user", "content": "Hello, what can you do?"}]
        optional_params = {"user_id": "test-user-123"}
        litellm_params = {}

        result = config.transform_request(
            model="agent_engine/123456789",
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers={},
        )

        assert result["class_method"] == "stream_query"
        assert result["input"]["message"] == "Hello, what can you do?"
        assert result["input"]["user_id"] == "test-user-123"
        assert "session_id" not in result["input"]

    def test_transform_request_with_session_id(self):
        """
        Test that transform_request includes session_id when provided.
        """
        config = VertexAgentEngineConfig()

        messages = [{"role": "user", "content": "Follow up question"}]
        optional_params = {
            "user_id": "test-user-123",
            "session_id": "session-abc-456",
        }
        litellm_params = {}

        result = config.transform_request(
            model="agent_engine/123456789",
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers={},
        )

        assert result["class_method"] == "stream_query"
        assert result["input"]["message"] == "Follow up question"
        assert result["input"]["user_id"] == "test-user-123"
        assert result["input"]["session_id"] == "session-abc-456"


class TestVertexAgentEngineChunkParser:
    """Tests for the streaming chunk parser."""

    def test_chunk_parser_with_text_content(self):
        """
        Test that chunk_parser correctly extracts text from Vertex Agent Engine response format.
        """
        iterator = VertexAgentEngineResponseIterator(
            streaming_response=iter([]),
            sync_stream=True,
        )

        chunk = {
            "content": {
                "parts": [{"text": "Hello! I can help you with financial analysis."}],
                "role": "model",
            },
            "finish_reason": "STOP",
            "usage_metadata": {
                "prompt_token_count": 100,
                "candidates_token_count": 50,
                "total_token_count": 150,
            },
        }

        result = iterator.chunk_parser(chunk)

        assert (
            result.choices[0].delta.content
            == "Hello! I can help you with financial analysis."
        )
        assert result.choices[0].delta.role == "assistant"
        assert result.choices[0].finish_reason == "stop"
        assert result.usage["prompt_tokens"] == 100
        assert result.usage["completion_tokens"] == 50
        assert result.usage["total_tokens"] == 150

    def test_chunk_parser_without_finish_reason(self):
        """
        Test that chunk_parser handles chunks without finish_reason (intermediate chunks).
        """
        iterator = VertexAgentEngineResponseIterator(
            streaming_response=iter([]),
            sync_stream=True,
        )

        chunk = {
            "content": {
                "parts": [{"text": "Partial response..."}],
                "role": "model",
            },
        }

        result = iterator.chunk_parser(chunk)

        assert result.choices[0].delta.content == "Partial response..."
        assert result.choices[0].finish_reason is None
        assert result.usage is None


async def test_async_stream_wrapper_without_a_client_posts_through_the_cached_vertex_ai_client():
    api_base: Final = "https://us-central1-aiplatform.googleapis.com/v1/reasoningEngines/123:streamQuery"
    sent_requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent_requests.append(request)
        return httpx.Response(200, text='{"content": {"parts": [{"text": "hi"}], "role": "model"}}')

    cached_client: Final = get_async_httpx_client(llm_provider=LlmProviders.VERTEX_AI, params={})
    cached_client.client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    messages: Final = [{"role": "user", "content": "hi"}]

    wrapper: Final = await VertexAgentEngineConfig().get_async_custom_stream_wrapper(
        model="agent_engine/123",
        custom_llm_provider="vertex_ai",
        logging_obj=Logging(
            model="agent_engine/123",
            messages=messages,
            stream=True,
            call_type="acompletion",
            start_time=datetime(2026, 1, 1),
            litellm_call_id="call-1",
            function_id="fn-1",
        ),
        api_base=api_base,
        headers={},
        data={"class_method": "stream_query"},
        messages=messages,
        litellm_params={},
    )

    assert type(wrapper) is CustomStreamWrapper
    assert [str(request.url) for request in sent_requests] == [api_base]
    assert json.loads(sent_requests[0].content) == {"class_method": "stream_query"}


_LINE_SEPARATED_TEXT: Final = "before\u2028between\u2029after"


def _separated_text_reply(request: httpx.Request) -> httpx.Response:
    chunk: Final = {"content": {"parts": [{"text": _LINE_SEPARATED_TEXT}], "role": "model"}, "finish_reason": "STOP"}
    return httpx.Response(200, stream=httpx.ByteStream(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode()))


async def _streamed_text(sync_stream: bool) -> str:
    messages: Final = [{"role": "user", "content": "hi"}]
    call_args: Final = {
        "model": "agent_engine/123",
        "custom_llm_provider": "vertex_ai",
        "logging_obj": Logging(
            model="agent_engine/123",
            messages=messages,
            stream=True,
            call_type="completion" if sync_stream else "acompletion",
            start_time=datetime(2026, 1, 1),
            litellm_call_id="call-separators",
            function_id="fn-separators",
        ),
        "api_base": "https://us-central1-aiplatform.googleapis.com/v1/reasoningEngines/123:streamQuery",
        "headers": {},
        "data": {"class_method": "stream_query"},
        "messages": messages,
        "litellm_params": {},
    }
    transport: Final = httpx.MockTransport(_separated_text_reply)
    if sync_stream:
        sync_wrapper: Final = VertexAgentEngineConfig().get_sync_custom_stream_wrapper(
            client=HTTPHandler(client=httpx.Client(transport=transport)), **call_args
        )
        return "".join(chunk.choices[0].delta.content or "" for chunk in sync_wrapper)
    async_wrapper: Final = await VertexAgentEngineConfig().get_async_custom_stream_wrapper(
        client=AsyncHTTPHandler(transport=transport), **call_args
    )
    return "".join([chunk.choices[0].delta.content or "" async for chunk in async_wrapper])


@pytest.mark.parametrize("sync_stream", [True, False])
async def test_stream_keeps_unicode_line_separators_inside_the_text(sync_stream: bool) -> None:
    assert await _streamed_text(sync_stream) == _LINE_SEPARATED_TEXT


_SPOKEN_QUESTION: Final = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What does the audio say?"},
            {
                "type": "input_audio",
                "input_audio": {"data": "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA=", "format": "wav"},
            },
        ],
    }
]
_TEXT_ONLY: Final = [{"role": "user", "content": [_SPOKEN_QUESTION[0]["content"][0]]}]


def test_estimated_usage_leaves_out_the_audio_agent_engine_never_sends():
    from litellm.types.utils import ModelResponse

    def prompt_tokens(messages: list[AllMessageValues]) -> int:
        return (
            VertexAgentEngineConfig()
            .transform_response(
                model="vertex_ai/agent_engine/123",
                raw_response=httpx.Response(
                    200, text=json.dumps({"content": {"parts": [{"text": "It asks for Friday."}], "role": "model"}})
                ),
                model_response=ModelResponse(),
                logging_obj=None,
                request_data={},
                messages=messages,
                optional_params={},
                litellm_params={},
                encoding=None,
            )
            .usage.prompt_tokens
        )

    assert prompt_tokens(_SPOKEN_QUESTION) == prompt_tokens(_TEXT_ONLY)


_CANARY: Final = "CANARY-REPLY-TEXT"


def test_transform_response_keeps_a_reply_that_fails_validation_out_of_the_error() -> None:
    reply: Final = httpx.Response(
        200,
        content=json.dumps({"content": {"parts": [{"text": [_CANARY]}], "role": "model"}}).encode(),
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )
    logging_obj: Final = Logging(
        model="agent_engine/123",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="call-id",
        function_id="function-id",
    )

    with pytest.raises(VertexAgentEngineError) as exc_info:
        VertexAgentEngineConfig().transform_response(
            model="agent_engine/123",
            raw_response=reply,
            model_response=ModelResponse(),
            logging_obj=logging_obj,
            request_data={},
            messages=[],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

    assert exc_info.value.status_code == 200
    assert str(exc_info.value) == "Error processing response: ValidationError (string_type at content)"
    assert _CANARY not in "".join(traceback.format_exception(exc_info.value))
