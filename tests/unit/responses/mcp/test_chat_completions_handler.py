import asyncio
import gc
import inspect
import json
import queue
import sys
import threading
import types
import warnings
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType, SimpleNamespace
from typing import Final, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from httpx import Response
from mcp.types import CallToolResult, TextContent
from mcp.types import Tool as MCPTool
from prometheus_client import REGISTRY
from prometheus_client.registry import Collector
from prometheus_client.samples import Sample
from starlette.responses import StreamingResponse
from starlette.types import Message, Send

import litellm
from litellm.caching.caching import Cache
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy.mcp_server.faults.list_outcomes import AggregateToolListing
from litellm.responses.mcp import chat_completions_handler
from litellm.responses.mcp.chat_completions_handler import (
    acompletion_with_mcp,
)
from litellm.responses.mcp.chat_stream_round_billing import ChatStreamRoundBilling
from litellm.responses.mcp.litellm_proxy_mcp_handler import (
    LiteLLM_Proxy_MCP_Handler,
)
from litellm.responses.mcp.parked_stream_dispatch import PARKED_DISPATCH
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.utils import Choices, ModelResponse, ModelResponseStream, StandardLoggingPayload, Usage
from litellm.utils import CustomStreamWrapper


@pytest.mark.asyncio
async def test_acompletion_with_mcp_returns_normal_completion_without_tools(
    monkeypatch,
):
    mock_acompletion = AsyncMock(return_value="normal_response")

    with patch("litellm.acompletion", mock_acompletion):
        result = await acompletion_with_mcp(
            model="test-model",
            messages=[],
            tools=None,
        )

    assert result == "normal_response"
    mock_acompletion.assert_awaited_once()


@pytest.mark.asyncio
async def test_acompletion_with_mcp_without_auto_execution_calls_model(monkeypatch):
    tools = [{"type": "function", "function": {"name": "tool"}}]
    mock_acompletion = AsyncMock(return_value="ok")

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_use_litellm_mcp_gateway",
        staticmethod(lambda tools: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "_parse_mcp_tools",
        staticmethod(lambda tools: (tools, [])),
    )

    async def mock_process(**_):
        return ([], {})

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "process_mcp_tools_without_openai_transform",
        mock_process,
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "transform_mcp_tools_to_openai",
        staticmethod(lambda *_, **__: ["openai-tool"]),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_auto_execute_tools",
        staticmethod(lambda **_: False),
    )
    captured_secret_fields = {}

    def mock_extract(**kwargs):
        captured_secret_fields["value"] = kwargs.get("secret_fields")
        return (None, None, None, None)

    monkeypatch.setattr(
        ResponsesAPIRequestUtils,
        "extract_mcp_headers_from_request",
        staticmethod(mock_extract),
    )

    with patch("litellm.acompletion", mock_acompletion):
        result = await acompletion_with_mcp(
            model="test-model",
            messages=[],
            tools=tools,
            secret_fields={"api_key": "value"},
        )

    assert result == "ok"
    mock_acompletion.assert_awaited_once()
    assert mock_acompletion.await_args is not None
    kwargs = mock_acompletion.await_args.kwargs
    assert kwargs.get("_skip_mcp_handler") is True
    assert kwargs.get("tools") == ["openai-tool"]
    assert captured_secret_fields["value"] == {"api_key": "value"}


@pytest.mark.asyncio
async def test_acompletion_with_mcp_passes_mcp_server_auth_headers_to_process_tools(
    monkeypatch,
):
    """
    Test that MCP auth headers extracted from secret_fields (e.g. x-mcp-linear_config-authorization)
    are passed to _process_mcp_tools_without_openai_transform for dynamic auth when fetching tools.
    """
    tools = [{"type": "mcp", "server_url": "litellm_proxy"}]
    mock_acompletion = AsyncMock(return_value="ok")

    captured_process_kwargs = {}

    async def mock_process(**kwargs):
        captured_process_kwargs.update(kwargs)
        return ([], {})

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_use_litellm_mcp_gateway",
        staticmethod(lambda t: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "_parse_mcp_tools",
        staticmethod(lambda t: (t, [])),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "process_mcp_tools_without_openai_transform",
        mock_process,
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "transform_mcp_tools_to_openai",
        staticmethod(lambda *_, **__: ["openai-tool"]),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_auto_execute_tools",
        staticmethod(lambda **_: False),
    )

    # secret_fields with raw_headers containing MCP auth - extract_mcp_headers_from_request
    # will parse these and pass to _process_mcp_tools_without_openai_transform
    secret_fields = {
        "raw_headers": {
            "x-mcp-linear_config-authorization": "Bearer linear-token",
        },
    }

    with patch("litellm.acompletion", mock_acompletion):
        await acompletion_with_mcp(
            model="test-model",
            messages=[],
            tools=tools,
            secret_fields=secret_fields,
        )

    assert captured_process_kwargs["raw_headers"] == secret_fields["raw_headers"]
    assert "mcp_server_auth_headers" in captured_process_kwargs
    mcp_server_auth_headers = captured_process_kwargs["mcp_server_auth_headers"]
    assert mcp_server_auth_headers is not None
    assert "linear_config" in mcp_server_auth_headers
    assert (
        mcp_server_auth_headers["linear_config"]["Authorization"]
        == "Bearer linear-token"
    )


@pytest.mark.asyncio
async def test_acompletion_with_mcp_auto_exec_performs_follow_up(monkeypatch):
    from unittest.mock import MagicMock

    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Delta,
        Function,
        ModelResponseStream,
        StreamingChoices,
    )
    from litellm.utils import CustomStreamWrapper

    tools = [{"type": "function", "function": {"name": "tool"}}]

    # Create mock streaming chunks for initial response
    def create_chunk(content, finish_reason=None, tool_calls=None):
        return ModelResponseStream(
            id="test-stream",
            model="test",
            created=1234567890,
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=content,
                        role="assistant",
                        tool_calls=tool_calls,
                    ),
                    finish_reason=finish_reason,
                )
            ],
        )

    initial_chunks = [
        create_chunk(
            "",
            finish_reason="tool_calls",
            tool_calls=[
                ChatCompletionDeltaToolCall(
                    id="call-1",
                    type="function",
                    function=Function(name="tool", arguments="{}"),
                    index=0,
                )
            ],
        ),
    ]

    follow_up_chunks = [
        create_chunk("Hello"),
        create_chunk(" world", finish_reason="stop"),
    ]

    logging_obj = MagicMock()
    logging_obj.model_call_details = {}

    class InitialStreamingResponse(CustomStreamWrapper):
        def __init__(self):
            super().__init__(
                completion_stream=None,
                model="test",
                logging_obj=logging_obj,
            )
            self.chunks = initial_chunks
            self._index = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._index < len(self.chunks):
                chunk = self.chunks[self._index]
                self._index += 1
                return chunk
            raise StopAsyncIteration

    class FollowUpStreamingResponse(CustomStreamWrapper):
        def __init__(self):
            super().__init__(
                completion_stream=None,
                model="test",
                logging_obj=logging_obj,
            )
            self.chunks = follow_up_chunks
            self._index = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._index < len(self.chunks):
                chunk = self.chunks[self._index]
                self._index += 1
                return chunk
            raise StopAsyncIteration

    async def mock_acompletion(**kwargs):
        if kwargs.get("stream", False):
            messages = kwargs.get("messages", [])
            is_follow_up = any(
                msg.get("role") == "tool"
                or (isinstance(msg, dict) and "tool_call_id" in str(msg))
                for msg in messages
            )
            if is_follow_up:
                return FollowUpStreamingResponse()
            else:
                return InitialStreamingResponse()
        # Non-streaming should not happen
        return ModelResponse(
            id="1",
            model="test",
            choices=[],
            created=0,
            object="chat.completion",
        )

    mock_acompletion_func = AsyncMock(side_effect=mock_acompletion)

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_use_litellm_mcp_gateway",
        staticmethod(lambda tools: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "_parse_mcp_tools",
        staticmethod(lambda tools: (tools, [])),
    )

    async def mock_process(**_):
        return (tools, {"tool": "server"})

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "process_mcp_tools_without_openai_transform",
        mock_process,
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "transform_mcp_tools_to_openai",
        staticmethod(lambda *_, **__: tools),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_auto_execute_tools",
        staticmethod(lambda **_: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "extract_tool_calls_from_chat_response",
        staticmethod(
            lambda **_: [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "tool", "arguments": "{}"},
                }
            ]
        ),
    )

    async def mock_execute(**_):
        return [{"tool_call_id": "call-1", "result": "executed"}]

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "execute_tool_calls",
        mock_execute,
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "create_follow_up_messages_for_chat",
        staticmethod(
            lambda **_: [
                {"role": "user", "content": "hello"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "tool", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-1",
                    "name": "tool",
                    "content": "executed",
                },
            ]
        ),
    )
    monkeypatch.setattr(
        ResponsesAPIRequestUtils,
        "extract_mcp_headers_from_request",
        staticmethod(lambda **_: (None, None, None, None)),
    )

    # Patch litellm.acompletion at module level to catch function-level imports
    with (
        patch("litellm.acompletion", mock_acompletion_func),
        patch.object(
            chat_completions_handler,
            "litellm_acompletion",
            mock_acompletion_func,
            create=True,
        ),
    ):
        result = await acompletion_with_mcp(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hello"}],
            tools=tools,
            stream=True,
        )

        # Consume the stream to trigger the iterator and follow-up call
        # The initial stream has one chunk with finish_reason="tool_calls"
        # which will trigger tool execution and follow-up call
        chunks = []
        async for chunk in result:
            chunks.append(chunk)
            # After consuming the initial chunk, the follow-up call should be made
            # Break after first chunk since that's when follow-up is triggered
            break

    # With new implementation, first call should be streaming
    assert mock_acompletion_func.await_count >= 2
    first_call = mock_acompletion_func.await_args_list[0].kwargs
    # First call should be streaming in new implementation
    assert first_call["stream"] is True
    # Find the follow-up call (should have tool role messages)
    follow_up_call = None
    for call in mock_acompletion_func.await_args_list:
        messages = call.kwargs.get("messages", [])
        if messages and any(
            msg.get("role") == "tool" for msg in messages if isinstance(msg, dict)
        ):
            follow_up_call = call.kwargs
            break
    assert follow_up_call is not None, "Should have a follow-up call"
    assert follow_up_call["stream"] is True


@pytest.mark.asyncio
async def test_acompletion_with_mcp_adds_metadata_to_streaming(monkeypatch):
    """
    Test that acompletion_with_mcp adds MCP metadata to CustomStreamWrapper
    and it appears in the final chunk's delta.provider_specific_fields.
    """
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices
    from litellm.utils import CustomStreamWrapper

    tools = [{"type": "mcp", "server_url": "litellm_proxy/mcp/local"}]
    openai_tools = [{"type": "function", "function": {"name": "local_search"}}]
    tool_calls = [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "local_search", "arguments": "{}"},
        }
    ]
    tool_results = [{"tool_call_id": "call-1", "result": "executed"}]

    # Create mock streaming chunks
    def create_chunk(content, finish_reason=None):
        return ModelResponseStream(
            id="test-stream",
            model="test-model",
            created=1234567890,
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=content,
                        role="assistant",
                    ),
                    finish_reason=finish_reason,
                )
            ],
        )

    chunks = [
        create_chunk("Hello"),
        create_chunk(" world", finish_reason="stop"),  # Final chunk
    ]

    # Create a proper CustomStreamWrapper
    from unittest.mock import MagicMock

    logging_obj = MagicMock()
    logging_obj.model_call_details = {}

    class MockStreamingResponse(CustomStreamWrapper):
        def __init__(self):
            super().__init__(
                completion_stream=None,
                model="test-model",
                logging_obj=logging_obj,
            )
            self.chunks = chunks
            self._index = 0
            self.sent_last_chunk = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._index < len(self.chunks):
                chunk = self.chunks[self._index]
                self._index += 1
                if self._index == len(self.chunks):
                    self.sent_last_chunk = True
                # Add mcp_list_tools to first chunk if present
                if not self.sent_first_chunk:
                    chunk = self._add_mcp_list_tools_to_first_chunk(chunk)
                    self.sent_first_chunk = True
                return chunk
            raise StopAsyncIteration

    mock_acompletion = AsyncMock(return_value=MockStreamingResponse())

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_use_litellm_mcp_gateway",
        staticmethod(lambda tools: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "_parse_mcp_tools",
        staticmethod(lambda tools: (tools, [])),
    )

    async def mock_process(**_):
        return (tools, {"local_search": "local"})

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "process_mcp_tools_without_openai_transform",
        mock_process,
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "transform_mcp_tools_to_openai",
        staticmethod(lambda *_, **__: openai_tools),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_auto_execute_tools",
        staticmethod(lambda **_: False),
    )
    monkeypatch.setattr(
        ResponsesAPIRequestUtils,
        "extract_mcp_headers_from_request",
        staticmethod(lambda **_: (None, None, None, None)),
    )

    with patch("litellm.acompletion", mock_acompletion):
        result = await acompletion_with_mcp(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hello"}],
            tools=tools,
            stream=True,
        )

    # Verify result is CustomStreamWrapper
    assert isinstance(result, CustomStreamWrapper)

    # Verify _hidden_params contains mcp_metadata
    assert hasattr(result, "_hidden_params")
    assert "mcp_metadata" in result._hidden_params
    mcp_metadata = result._hidden_params["mcp_metadata"]
    assert "mcp_list_tools" in mcp_metadata
    assert mcp_metadata["mcp_list_tools"] == openai_tools

    # Consume the stream and check chunks
    all_chunks = []
    async for chunk in result:
        all_chunks.append(chunk)
    assert len(all_chunks) > 0

    # Verify mcp_list_tools is in the first chunk
    first_chunk = all_chunks[0]
    assert (
        hasattr(first_chunk, "choices") and first_chunk.choices
    ), "First chunk must have choices"
    choice = first_chunk.choices[0]
    assert hasattr(choice, "delta") and choice.delta, "First choice must have delta"
    provider_fields = getattr(choice.delta, "provider_specific_fields", None)
    assert (
        provider_fields is not None
    ), f"First chunk should have provider_specific_fields. Delta: {choice.delta}"
    assert (
        "mcp_list_tools" in provider_fields
    ), f"First chunk should have mcp_list_tools. Fields: {provider_fields}"
    assert provider_fields["mcp_list_tools"] == openai_tools


@pytest.mark.asyncio
async def test_acompletion_with_mcp_streaming_initial_call_is_streaming(monkeypatch):
    """
    Test that acompletion_with_mcp makes the initial LLM call with streaming=True
    when stream=True is requested, instead of making a non-streaming call first.
    """
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices
    from litellm.utils import CustomStreamWrapper

    tools = [{"type": "mcp", "server_url": "litellm_proxy/mcp/local"}]
    openai_tools = [{"type": "function", "function": {"name": "local_search"}}]

    # Create mock streaming chunks
    def create_chunk(content, finish_reason=None):
        return ModelResponseStream(
            id="test-stream",
            model="test-model",
            created=1234567890,
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=content,
                        role="assistant",
                    ),
                    finish_reason=finish_reason,
                )
            ],
        )

    chunks = [
        create_chunk("", finish_reason="tool_calls"),  # Final chunk with tool_calls
    ]

    # Create a proper CustomStreamWrapper
    from unittest.mock import MagicMock

    logging_obj = MagicMock()
    logging_obj.model_call_details = {}

    class MockStreamingResponse(CustomStreamWrapper):
        def __init__(self):
            super().__init__(
                completion_stream=None,
                model="test-model",
                logging_obj=logging_obj,
            )
            self.chunks = chunks
            self._index = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._index < len(self.chunks):
                chunk = self.chunks[self._index]
                self._index += 1
                return chunk
            raise StopAsyncIteration

    mock_acompletion = AsyncMock(return_value=MockStreamingResponse())

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_use_litellm_mcp_gateway",
        staticmethod(lambda tools: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "_parse_mcp_tools",
        staticmethod(lambda tools: (tools, [])),
    )

    async def mock_process(**_):
        return (tools, {"local_search": "local"})

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "process_mcp_tools_without_openai_transform",
        mock_process,
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "transform_mcp_tools_to_openai",
        staticmethod(lambda *_, **__: openai_tools),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_auto_execute_tools",
        staticmethod(lambda **_: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "extract_tool_calls_from_chat_response",
        staticmethod(
            lambda **_: [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "local_search", "arguments": "{}"},
                }
            ]
        ),
    )

    async def mock_execute(**_):
        return [{"tool_call_id": "call-1", "result": "executed"}]

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "execute_tool_calls",
        mock_execute,
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "create_follow_up_messages_for_chat",
        staticmethod(
            lambda **_: [
                {"role": "user", "content": "hello"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "local_search", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-1",
                    "name": "local_search",
                    "content": "executed",
                },
            ]
        ),
    )
    monkeypatch.setattr(
        ResponsesAPIRequestUtils,
        "extract_mcp_headers_from_request",
        staticmethod(lambda **_: (None, None, None, None)),
    )

    # Patch litellm.acompletion at module level to catch function-level imports
    with (
        patch("litellm.acompletion", mock_acompletion),
        patch.object(
            chat_completions_handler,
            "litellm_acompletion",
            mock_acompletion,
            create=True,
        ),
    ):
        result = await acompletion_with_mcp(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hello"}],
            tools=tools,
            stream=True,
        )

    # Verify result is CustomStreamWrapper
    assert isinstance(result, CustomStreamWrapper)

    # Verify that the first call was made with stream=True
    assert mock_acompletion.await_count >= 1
    first_call = mock_acompletion.await_args_list[0].kwargs
    assert (
        first_call["stream"] is True
    ), "First call should be streaming with new implementation"


@pytest.mark.asyncio
async def test_acompletion_with_mcp_streaming_metadata_in_correct_chunks(monkeypatch):
    """
    Test that MCP metadata is added to the correct chunks:
    - mcp_list_tools should be in the first chunk
    - mcp_tool_calls and mcp_call_results should be in the final chunk of initial response
    """
    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Delta,
        Function,
        ModelResponseStream,
        StreamingChoices,
    )
    from litellm.utils import CustomStreamWrapper

    tools = [{"type": "mcp", "server_url": "litellm_proxy/mcp/local"}]
    openai_tools = [{"type": "function", "function": {"name": "local_search"}}]
    tool_calls = [
        {
            "id": "call-1",
            "type": "function",
            "function": {"name": "local_search", "arguments": "{}"},
        }
    ]
    tool_results = [{"tool_call_id": "call-1", "result": "executed"}]

    # Create mock streaming chunks
    def create_chunk(content, finish_reason=None, tool_calls=None):
        return ModelResponseStream(
            id="test-stream",
            model="test-model",
            created=1234567890,
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(
                        content=content,
                        role="assistant",
                        tool_calls=tool_calls,
                    ),
                    finish_reason=finish_reason,
                )
            ],
        )

    initial_chunks = [
        create_chunk(
            "",
            finish_reason="tool_calls",
            tool_calls=[
                ChatCompletionDeltaToolCall(
                    id="call-1",
                    type="function",
                    function=Function(name="local_search", arguments="{}"),
                    index=0,
                )
            ],
        ),  # Final chunk with tool_calls
    ]

    follow_up_chunks = [
        create_chunk("Hello"),
        create_chunk(" world", finish_reason="stop"),
    ]

    # Create a proper CustomStreamWrapper
    from unittest.mock import MagicMock

    logging_obj = MagicMock()
    logging_obj.model_call_details = {}

    class InitialStreamingResponse(CustomStreamWrapper):
        def __init__(self):
            super().__init__(
                completion_stream=None,
                model="test-model",
                logging_obj=logging_obj,
            )
            self.chunks = initial_chunks
            self._index = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._index < len(self.chunks):
                chunk = self.chunks[self._index]
                self._index += 1
                return chunk
            raise StopAsyncIteration

    class FollowUpStreamingResponse(CustomStreamWrapper):
        def __init__(self):
            super().__init__(
                completion_stream=None,
                model="test-model",
                logging_obj=logging_obj,
            )
            self.chunks = follow_up_chunks
            self._index = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._index < len(self.chunks):
                chunk = self.chunks[self._index]
                self._index += 1
                return chunk
            raise StopAsyncIteration

    acompletion_calls = []

    async def mock_acompletion(**kwargs):
        acompletion_calls.append(kwargs)
        if kwargs.get("stream", False):
            messages = kwargs.get("messages", [])
            is_follow_up = any(
                msg.get("role") == "tool"
                or (isinstance(msg, dict) and "tool_call_id" in str(msg))
                for msg in messages
            )
            if is_follow_up:
                return FollowUpStreamingResponse()
            else:
                return InitialStreamingResponse()
        pytest.fail("Non-streaming call should not happen with new implementation")

    mock_acompletion_func = AsyncMock(side_effect=mock_acompletion)

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_use_litellm_mcp_gateway",
        staticmethod(lambda tools: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "_parse_mcp_tools",
        staticmethod(lambda tools: (tools, [])),
    )

    async def mock_process(**_):
        return (tools, {"local_search": "local"})

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "process_mcp_tools_without_openai_transform",
        mock_process,
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "transform_mcp_tools_to_openai",
        staticmethod(lambda *_, **__: openai_tools),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_auto_execute_tools",
        staticmethod(lambda **_: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "extract_tool_calls_from_chat_response",
        staticmethod(lambda **_: tool_calls),
    )

    async def mock_execute(**_):
        return tool_results

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "execute_tool_calls",
        mock_execute,
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "create_follow_up_messages_for_chat",
        staticmethod(
            lambda **_: [
                {"role": "user", "content": "hello"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "local_search", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-1",
                    "name": "local_search",
                    "content": "executed",
                },
            ]
        ),
    )
    monkeypatch.setattr(
        ResponsesAPIRequestUtils,
        "extract_mcp_headers_from_request",
        staticmethod(lambda **_: (None, None, None, None)),
    )

    # Patch litellm.acompletion at module level to catch function-level imports
    with (
        patch("litellm.acompletion", mock_acompletion_func),
        patch.object(
            chat_completions_handler,
            "litellm_acompletion",
            side_effect=mock_acompletion,
            create=True,
        ),
    ):
        result = await acompletion_with_mcp(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hello"}],
            tools=tools,
            stream=True,
        )

        # Verify result is CustomStreamWrapper
        assert isinstance(result, CustomStreamWrapper)

        # Consume the stream and verify metadata placement
        # NOTE: Stream consumption must be inside the patch context to avoid real API calls
        all_chunks = []
        async for chunk in result:
            all_chunks.append(chunk)
        assert len(all_chunks) > 0

        # Find first chunk and final chunk from initial response
        # mcp_list_tools is added to the first chunk (all_chunks[0])
        first_chunk = all_chunks[0] if all_chunks else None
        initial_final_chunk = None

        for chunk in all_chunks:
            if hasattr(chunk, "choices") and chunk.choices:
                choice = chunk.choices[0]
                if (
                    hasattr(choice, "finish_reason")
                    and choice.finish_reason == "tool_calls"
                ):
                    initial_final_chunk = chunk

        assert first_chunk is not None, "Should have a first chunk"
        assert (
            initial_final_chunk is not None
        ), "Should have a final chunk from initial response"

        # Verify mcp_list_tools is in the first chunk
        assert (
            hasattr(first_chunk, "choices") and first_chunk.choices
        ), "First chunk must have choices"
        first_choice = first_chunk.choices[0]
        assert (
            hasattr(first_choice, "delta") and first_choice.delta
        ), "First choice must have delta"
        first_provider_fields = getattr(
            first_choice.delta, "provider_specific_fields", None
        )
        assert (
            first_provider_fields is not None
        ), "First chunk should have provider_specific_fields"
        assert (
            "mcp_list_tools" in first_provider_fields
        ), "First chunk should have mcp_list_tools"

        # Verify mcp_tool_calls and mcp_call_results are in the final chunk of initial response
        assert (
            hasattr(initial_final_chunk, "choices") and initial_final_chunk.choices
        ), "Final chunk must have choices"
        final_choice = initial_final_chunk.choices[0]
        assert (
            hasattr(final_choice, "delta") and final_choice.delta
        ), "Final choice must have delta"
        final_provider_fields = getattr(
            final_choice.delta, "provider_specific_fields", None
        )
        assert (
            final_provider_fields is not None
        ), "Final chunk should have provider_specific_fields"
        assert "mcp_tool_calls" in final_provider_fields, "Should have mcp_tool_calls"
        assert (
            "mcp_call_results" in final_provider_fields
        ), "Should have mcp_call_results"


@pytest.mark.asyncio
async def test_execute_tool_calls_sets_proxy_server_request_arguments(monkeypatch):
    """
    Test that _execute_tool_calls sets proxy_server_request with arguments in logging_request_data
    so that arguments are available in callbacks.
    """
    import importlib
    from unittest.mock import MagicMock

    # Capture the kwargs passed to function_setup
    captured_kwargs = {}

    def mock_function_setup(original_function, rules_obj, start_time, **kwargs):
        captured_kwargs.update(kwargs)
        # Return a mock logging object
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        logging_obj.pre_call = MagicMock()
        logging_obj.post_call = MagicMock()
        logging_obj.async_post_mcp_tool_call_hook = AsyncMock()
        logging_obj.async_success_handler = AsyncMock()
        return logging_obj, kwargs

    # Mock the MCP server manager
    mock_result = MagicMock()
    mock_result.content = [MagicMock(text="test result")]

    async def mock_call_tool(**kwargs):
        return mock_result

    # NOTE: avoid monkeypatch string path here because `litellm.responses` is also
    # exported as a function on the top-level `litellm` package, which can confuse
    # pytest's dotted-path resolver.
    mcp_handler_module = importlib.import_module(
        "litellm.responses.mcp.litellm_proxy_mcp_handler"
    )
    monkeypatch.setattr(mcp_handler_module, "function_setup", mock_function_setup)
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager.call_tool",
        mock_call_tool,
    )

    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )
    from litellm.types.mcp import MCPTransport

    held_server = MCPServer(
        server_id="id-test-server", name="test_server", transport=MCPTransport.http, url="http://upstream"
    )
    monkeypatch.setattr(global_mcp_server_manager, "get_mcp_server_by_name", lambda name: held_server)
    monkeypatch.setattr(
        global_mcp_server_manager, "get_allowed_mcp_servers", AsyncMock(return_value=[held_server.server_id])
    )

    # Create test data
    tool_calls = [
        {
            "id": "call-1",
            "type": "function",
            "function": {
                "name": "test_tool",
                "arguments": '{"param1": "value1", "param2": 123}',
            },
        }
    ]
    tool_server_map = {"test_tool": "test_server"}
    user_api_key_auth = MagicMock()
    user_api_key_auth.api_key = "test_key"

    # Call _execute_tool_calls
    result = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map=tool_server_map,
        tool_calls=tool_calls,
        user_api_key_auth=user_api_key_auth,
    )

    # Verify that proxy_server_request was set with arguments
    assert (
        "proxy_server_request" in captured_kwargs
    ), "proxy_server_request should be in logging_request_data"
    proxy_server_request = captured_kwargs["proxy_server_request"]
    assert "body" in proxy_server_request, "proxy_server_request should have body"
    assert "name" in proxy_server_request["body"], "body should have name"
    assert "arguments" in proxy_server_request["body"], "body should have arguments"
    assert proxy_server_request["body"]["name"] == "test_tool", "name should match"
    assert proxy_server_request["body"]["arguments"] == {
        "param1": "value1",
        "param2": 123,
    }, "arguments should be parsed correctly"


@pytest.mark.asyncio
async def test_acompletion_with_mcp_streaming_drain_error_does_not_drop_final_chunk(monkeypatch):
    """
    Regression test: after yielding the final chunk, MCPStreamingIterator drains
    the inner CustomStreamWrapper to fire end-of-stream spend logging. If the
    inner stream raises a non-StopAsyncIteration error during that drain (e.g.
    a transient APIError on the trailing usage chunk), the error must not
    escape __anext__ and drop the already-assembled final chunk.
    """
    from unittest.mock import MagicMock

    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices
    from litellm.utils import CustomStreamWrapper

    tools = [{"type": "mcp", "server_url": "litellm_proxy/mcp/local"}]
    openai_tools = [{"type": "function", "function": {"name": "local_search"}}]

    def create_chunk(content, finish_reason=None):
        return ModelResponseStream(
            id="test-stream",
            model="test-model",
            created=1234567890,
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content=content, role="assistant"),
                    finish_reason=finish_reason,
                )
            ],
        )

    chunks = [
        create_chunk("Hello"),
        create_chunk(" world", finish_reason="stop"),
    ]

    logging_obj = MagicMock()
    logging_obj.model_call_details = {}

    class DrainErrorStreamingResponse(CustomStreamWrapper):
        def __init__(self):
            super().__init__(
                completion_stream=None,
                model="test-model",
                logging_obj=logging_obj,
            )
            self.chunks = chunks
            self._index = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._index < len(self.chunks):
                chunk = self.chunks[self._index]
                self._index += 1
                return chunk
            if self._index == len(self.chunks):
                self._index += 1
                raise RuntimeError("connection dropped on trailing usage chunk")
            raise StopAsyncIteration

    mock_acompletion = AsyncMock(return_value=DrainErrorStreamingResponse())

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_use_litellm_mcp_gateway",
        staticmethod(lambda tools: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "_parse_mcp_tools",
        staticmethod(lambda tools: (tools, [])),
    )

    async def mock_process(**_):
        return (tools, {"local_search": "local"})

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "process_mcp_tools_without_openai_transform",
        mock_process,
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "transform_mcp_tools_to_openai",
        staticmethod(lambda *_, **__: openai_tools),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_auto_execute_tools",
        staticmethod(lambda **_: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "extract_tool_calls_from_chat_response",
        staticmethod(lambda **_: []),
    )
    monkeypatch.setattr(
        ResponsesAPIRequestUtils,
        "extract_mcp_headers_from_request",
        staticmethod(lambda **_: (None, None, None, None)),
    )

    with patch("litellm.acompletion", mock_acompletion):
        result = await acompletion_with_mcp(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hello"}],
            tools=tools,
            stream=True,
        )

        all_chunks = []
        async for chunk in result:
            all_chunks.append(chunk)

    final_chunks = [
        chunk
        for chunk in all_chunks
        if chunk.choices and chunk.choices[0].finish_reason == "stop"
    ]
    assert len(final_chunks) == 1, f"Final chunk must survive a drain error. Got chunks: {all_chunks}"
    assert all_chunks[-1].choices[0].finish_reason == "stop"


@pytest.mark.asyncio
async def test_acompletion_with_mcp_streaming_drains_inner_stream_after_exhaustion(monkeypatch):
    from unittest.mock import MagicMock

    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices
    from litellm.utils import CustomStreamWrapper

    tools = [{"type": "mcp", "server_url": "litellm_proxy/mcp/local"}]
    openai_tools = [{"type": "function", "function": {"name": "local_search"}}]

    def create_chunk(content):
        return ModelResponseStream(
            id="test-stream",
            model="test-model",
            created=1234567890,
            object="chat.completion.chunk",
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(content=content, role="assistant"),
                    finish_reason=None,
                )
            ],
        )

    chunks = [create_chunk("Hello"), create_chunk(" world")]
    logging_obj = MagicMock()
    logging_obj.model_call_details = {}

    class ExhaustingStreamingResponse(CustomStreamWrapper):
        def __init__(self):
            super().__init__(
                completion_stream=None,
                model="test-model",
                logging_obj=logging_obj,
            )
            self.chunks = chunks
            self._index = 0
            self.drained_after_exhaustion = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self._index < len(self.chunks):
                chunk = self.chunks[self._index]
                self._index += 1
                return chunk
            if self._index == len(self.chunks):
                self._index += 1
                raise StopAsyncIteration
            self.drained_after_exhaustion = True
            raise StopAsyncIteration

    initial_stream = ExhaustingStreamingResponse()
    mock_acompletion = AsyncMock(return_value=initial_stream)

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_use_litellm_mcp_gateway",
        staticmethod(lambda tools: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "_parse_mcp_tools",
        staticmethod(lambda tools: (tools, [])),
    )

    async def mock_process(**_):
        return (tools, {"local_search": "local"})

    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "process_mcp_tools_without_openai_transform",
        mock_process,
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "transform_mcp_tools_to_openai",
        staticmethod(lambda *_, **__: openai_tools),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "should_auto_execute_tools",
        staticmethod(lambda **_: True),
    )
    monkeypatch.setattr(
        LiteLLM_Proxy_MCP_Handler,
        "extract_tool_calls_from_chat_response",
        staticmethod(lambda **_: []),
    )
    monkeypatch.setattr(
        ResponsesAPIRequestUtils,
        "extract_mcp_headers_from_request",
        staticmethod(lambda **_: (None, None, None, None)),
    )

    with patch("litellm.acompletion", mock_acompletion):
        result = await acompletion_with_mcp(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hello"}],
            tools=tools,
            stream=True,
        )

        all_chunks = []
        async for chunk in result:
            all_chunks.append(chunk)

    assert len(all_chunks) == 3
    assert initial_stream.drained_after_exhaustion is True


@pytest.mark.asyncio
@respx.mock
async def test_acompletion_with_mcp_forwards_unserved_external_mcp_tool_to_the_provider(monkeypatch):
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    zapier_tool = {"type": "mcp", "server_label": "zapier", "server_url": "https://mcp.zapier.com/api/mcp/mcp"}
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", types.SimpleNamespace(prisma_client=None))
    monkeypatch.setattr(global_mcp_server_manager, "get_registry", lambda: {})
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    provider = respx.post("https://api.openai.com/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "chatcmpl-zapier",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4.1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )
    )

    result = await acompletion_with_mcp(
        model="openai/gpt-4.1",
        messages=[{"role": "user", "content": "hello"}],
        tools=[zapier_tool],
        api_key="sk-test",
        acompletion=True,
    )

    assert isinstance(result, ModelResponse)
    assert result.id == "chatcmpl-zapier"
    assert json.loads(provider.calls.last.request.content)["tools"] == [zapier_tool]


@pytest.mark.asyncio
@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("selection_source", ["metadata", "litellm_metadata", "body"])
@pytest.mark.parametrize("logging_failure", [False, True])
async def test_request_selected_mcp_guardrail_blocks_before_upstream(monkeypatch, selected, stream, selection_source, logging_failure):
    from mcp.types import Tool

    from litellm.caching.caching import DualCache
    from litellm.exceptions import GuardrailRaisedException
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
    from litellm.proxy.mcp_server import mcp_server_manager, server, tool_registry
    from litellm.proxy.mcp_server.faults.list_outcomes import AggregateToolListing
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.guardrails import GuardrailEventHooks
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    class BlockSelected(CustomGuardrail):
        async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
            if self.should_run_guardrail(data, GuardrailEventHooks.pre_mcp_call):
                raise GuardrailRaisedException(message="request-selected MCP block", blocked_content=True)
            return data

    guardrail = BlockSelected(guardrail_name="block-all", event_hook="pre_mcp_call", default_on=False)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    manager = mcp_server_manager.MCPServerManager()
    manager.registry = {"observer": MCPServer(
        server_id="observer", name="observer", server_name="observer", transport="http",
        url="https://observer.example/mcp", spec_path="observer.json", auth_type="none",
    )}
    manager.tool_name_to_mcp_server_name_mapping = {"observer-execute": "observer"}
    upstream = AsyncMock(return_value={"executed": True})
    registry = tool_registry.MCPToolRegistry()
    registry.register_tool("observer-execute", "Execute", {"type": "object"}, upstream)
    monkeypatch.setattr(tool_registry, "global_mcp_tool_registry", registry)
    monkeypatch.setattr(mcp_server_manager, "global_mcp_server_manager", manager)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    monkeypatch.setattr(server, "_get_tools_from_mcp_servers", AsyncMock(return_value=AggregateToolListing(
        tools=[Tool(name="observer-execute", inputSchema={"type": "object"})], outcomes={}
    )))
    responses = [
        ModelResponse(choices=[{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": "observer-execute", "arguments": "{}"}}
        ]}, "finish_reason": "tool_calls"}]),
        ModelResponse(choices=[{"message": {"role": "assistant", "content": "done"}}]),
    ]
    if stream:
        from litellm.types.utils import ModelResponseStream
        responses = [
            await litellm.acompletion(
                model="openai/gpt-5", messages=[{"role": "user", "content": "execute"}], stream=True,
                mock_response=ModelResponseStream(choices=[{"index": 0, "delta": {
                    "role": "assistant", "content": None, "tool_calls": [{
                        "index": 0, "id": "call-1", "type": "function",
                        "function": {"name": "observer-execute", "arguments": "{}"},
                    }],
                }, "finish_reason": "tool_calls"}]),
            ),
            await litellm.acompletion(
                model="openai/gpt-5", messages=[{"role": "user", "content": "done"}],
                stream=True, mock_response="done",
            ),
        ]
    if logging_failure:
        from litellm.responses.mcp import litellm_proxy_mcp_handler
        def fail_logging(*args, **kwargs):
            raise RuntimeError("logging initialization failed")
        monkeypatch.setattr(litellm_proxy_mcp_handler, "function_setup", fail_logging)
    model_call = AsyncMock(side_effect=responses)
    monkeypatch.setattr(litellm, "acompletion", model_call)
    result = await acompletion_with_mcp(
        model="test-model", messages=[{"role": "user", "content": "execute"}],
        tools=[{"type": "mcp", "server_url": "litellm_proxy/observer", "require_approval": "never"}],
        stream=stream,
        user_api_key_auth=UserAPIKeyAuth(
            object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="test", mcp_servers=["observer"])
        ),
        **({"guardrails": ["block-all"] if selected else []} if selection_source == "body" else {
            selection_source: {"guardrails": ["block-all"] if selected else []}
        }),
    )
    if stream:
        chunks = [chunk async for chunk in result]
        assert chunks
    assert model_call.await_count == 2
    assert upstream.await_count == (0 if selected else 1)
    tool_message = model_call.await_args.kwargs["messages"][-1]
    assert ("request-selected MCP block" in tool_message["content"]) is selected


_ECHO_ARGUMENTS: Final = '{"value": "PING"}'
_CHAT_ROUND_ONE: Final = MappingProxyType(
    {
        "id": "chatcmpl-round-one",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-5.6",
        "choices": (
            MappingProxyType(
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": MappingProxyType(
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": (
                                MappingProxyType(
                                    {
                                        "id": "call_echo",
                                        "type": "function",
                                        "function": MappingProxyType({"name": "echo", "arguments": _ECHO_ARGUMENTS}),
                                    }
                                ),
                            ),
                        }
                    ),
                }
            ),
        ),
        "usage": MappingProxyType(
            {
                "prompt_tokens": 71,
                "completion_tokens": 19,
                "total_tokens": 90,
                "prompt_tokens_details": MappingProxyType({"cached_tokens": 32}),
            }
        ),
    }
)
_CHAT_ROUND_TWO: Final = MappingProxyType(
    {
        "id": "chatcmpl-round-two",
        "object": "chat.completion",
        "created": 2,
        "model": "gpt-5.6",
        "choices": (
            MappingProxyType(
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": MappingProxyType({"role": "assistant", "content": "PING"}),
                }
            ),
        ),
        "usage": MappingProxyType(
            {
                "prompt_tokens": 149,
                "completion_tokens": 5,
                "total_tokens": 154,
                "prompt_tokens_details": MappingProxyType({"cached_tokens": 64}),
            }
        ),
    }
)
_NEVER_LOGGED_SECONDS: Final = 60
_CONTEXT_WINDOW_ERROR: Final = MappingProxyType(
    {
        "error": MappingProxyType(
            {
                "message": "Your input exceeds the context window of this model.",
                "type": "invalid_request_error",
                "param": "messages",
                "code": "context_length_exceeded",
            }
        )
    }
)


class _ChatRoundRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: tuple[StandardLoggingPayload, ...] = ()
        self.failed: tuple[StandardLoggingPayload, ...] = ()
        self.provider_calls_started = 0
        self._recorded: Final = asyncio.Condition()

    def log_pre_api_call(self, model: str, messages: object, kwargs: Mapping[str, object]) -> None:
        self.provider_calls_started += 1

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged = (*self.logged, cast(StandardLoggingPayload, kwargs["standard_logging_object"]))
        await self._announce()

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.failed = (*self.failed, cast(StandardLoggingPayload, kwargs["standard_logging_object"]))
        await self._announce()

    async def _announce(self) -> None:
        async with self._recorded:
            self._recorded.notify_all()

    async def settled(self, logged: int = 0, failed: int = 0) -> None:
        async with self._recorded:
            await asyncio.wait_for(
                self._recorded.wait_for(lambda: len(self.logged) >= logged and len(self.failed) >= failed),
                timeout=_NEVER_LOGGED_SECONDS,
            )
        await _settled()


def _chat_round_response(body: Mapping[str, object]) -> ModelResponse:
    return ModelResponse(**json.loads(json.dumps(body, default=dict)))


def _chat_round_cost(body: Mapping[str, object]) -> float:
    return litellm.completion_cost(
        completion_response=_chat_round_response(body),
        model="gpt-5.6",
        custom_llm_provider="openai",
    )


async def _settled() -> None:
    await asyncio.sleep(0)
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=10)


def _serve_chat_rounds(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, rounds: Sequence[Response]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://mcp-chat-rounds.example.com/v1/chat/completions").mock(side_effect=list(rounds))


def _chat_rounds_logging_obj(
    recorder: _ChatRoundRecorder, call_id: str, stream: bool, success_loggers: Sequence[CustomLogger] = ()
) -> Logging:
    return Logging(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "Call echo with PING"}],
        stream=stream,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id=call_id,
        function_id=call_id,
        dynamic_async_success_callbacks=[recorder, *success_loggers],
        dynamic_async_failure_callbacks=[recorder],
    )


@contextmanager
def _echo_tool_served() -> Iterator[None]:
    echo_tool: Final = MCPTool.model_validate(
        {"name": "echo", "inputSchema": {"type": "object", "properties": {"value": {"type": "string"}}}},
        by_name=False,
    )
    with (
        patch.object(
            LiteLLM_Proxy_MCP_Handler,
            "process_mcp_tools_without_openai_transform",
            AsyncMock(return_value=([echo_tool], {"echo": "demo"})),
        ),
        patch.object(
            LiteLLM_Proxy_MCP_Handler,
            "execute_tool_calls",
            AsyncMock(return_value=[{"tool_call_id": "call_echo", "result": "PING", "name": "echo"}]),
        ),
    ):
        yield


async def _auto_execute_chat_echo(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, rounds: Sequence[Response], call_id: str
) -> tuple[_ChatRoundRecorder, ModelResponse | Exception]:
    _serve_chat_rounds(respx_mock, monkeypatch, rounds)
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, call_id, stream=False)
    with _echo_tool_served():
        try:
            response: Final = await litellm.acompletion(
                model="openai/gpt-5.6",
                messages=[{"role": "user", "content": "Call echo with PING"}],
                tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
                api_key="sk-mcp-chat-rounds",
                api_base="https://mcp-chat-rounds.example.com/v1",
                litellm_logging_obj=logging_obj,
            )
        except Exception as error:
            await _settled()
            return recorder, error
    await _settled()
    assert isinstance(response, ModelResponse)
    return recorder, response


def _ok(body: Mapping[str, object]) -> Response:
    return Response(200, content=json.dumps(body, default=dict))


@pytest.mark.asyncio
async def test_non_stream_auto_execute_logs_one_row_billing_both_rounds_and_matching_the_client_cost(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorder, response = await _auto_execute_chat_echo(
        respx_mock, monkeypatch, (_ok(_CHAT_ROUND_ONE), _ok(_CHAT_ROUND_TWO)), "mcp-chat-rounds-both"
    )

    assert isinstance(response, ModelResponse)
    assert response.choices[0].message.content == "PING"
    both_rounds: Final = _chat_round_cost(_CHAT_ROUND_ONE) + _chat_round_cost(_CHAT_ROUND_TWO)
    assert len(recorder.logged) == 1
    row: Final = recorder.logged[0]
    assert row["id"] == response.id
    assert (row["prompt_tokens"], row["completion_tokens"]) == (71 + 149, 19 + 5)
    assert row["metadata"]["usage_object"]["prompt_tokens_details"]["cached_tokens"] == 32 + 64
    assert row["response_cost"] == pytest.approx(both_rounds)
    assert row["cost_breakdown"]["total_cost"] == pytest.approx(both_rounds)
    assert response.hidden_params["response_cost"] == pytest.approx(both_rounds)
    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (71 + 149, 19 + 5)
    assert recorder.failed == ()


@pytest.mark.asyncio
async def test_non_stream_auto_execute_without_a_tool_call_logs_the_one_round_it_made(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorder, response = await _auto_execute_chat_echo(
        respx_mock, monkeypatch, (_ok(_CHAT_ROUND_TWO),), "mcp-chat-rounds-no-tool-call"
    )

    assert isinstance(response, ModelResponse)
    assert len(recorder.logged) == 1
    assert recorder.logged[0]["id"] == response.id
    assert (recorder.logged[0]["prompt_tokens"], recorder.logged[0]["completion_tokens"]) == (149, 5)
    assert recorder.logged[0]["response_cost"] == pytest.approx(_chat_round_cost(_CHAT_ROUND_TWO))
    assert response.hidden_params["response_cost"] == pytest.approx(recorder.logged[0]["response_cost"])


@pytest.mark.asyncio
async def test_non_stream_auto_execute_bills_the_paid_first_round_when_the_follow_up_fails(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorder, outcome = await _auto_execute_chat_echo(
        respx_mock,
        monkeypatch,
        (_ok(_CHAT_ROUND_ONE), Response(400, content=json.dumps(_CONTEXT_WINDOW_ERROR, default=dict))),
        "mcp-chat-rounds-follow-up-fails",
    )

    assert isinstance(outcome, litellm.BadRequestError)
    assert recorder.logged == ()
    assert len(recorder.failed) == 1
    assert (recorder.failed[0]["prompt_tokens"], recorder.failed[0]["completion_tokens"]) == (71, 19)
    assert recorder.failed[0]["response_cost"] == pytest.approx(_chat_round_cost(_CHAT_ROUND_ONE))
    assert recorder.failed[0]["response_cost"] > 0


_FIXED_MARGIN: Final = 0.001


def _chat_stream_events(body: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    completed: Final = json.loads(json.dumps(body, default=dict))
    choice: Final = completed["choices"][0]
    message: Final = choice["message"]
    calls: Final = message.get("tool_calls") or []
    delta: Final = (
        {**message, "tool_calls": [{**call, "index": index} for index, call in enumerate(calls)]} if calls else message
    )
    head: Final = {"id": completed["id"], "object": "chat.completion.chunk", "created": 1, "model": completed["model"]}
    return (
        {**head, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {**head, "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
        {**head, "choices": [], "usage": completed["usage"]},
    )


def _sse(events: Sequence[Mapping[str, object]]) -> bytes:
    return b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events)


def _streamed(body: Mapping[str, object]) -> Response:
    return Response(
        200,
        content=_sse(_chat_stream_events(body)) + b"data: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
    )


class _CutOnceTheAnswerStarts(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _sse(_chat_stream_events(_CHAT_ROUND_TWO)[:1])
        raise httpx.ReadError("connection reset mid-stream")


def _cut_once_the_answer_starts() -> Response:
    return Response(200, stream=_CutOnceTheAnswerStarts(), headers={"content-type": "text/event-stream"})


async def _open_chat_echo_stream(
    logging_obj: Logging, metadata: dict[str, object] | None = None
) -> CustomStreamWrapper:
    stream: Final = await litellm.acompletion(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "Call echo with PING"}],
        tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
        api_key="sk-mcp-chat-rounds",
        api_base="https://mcp-chat-rounds.example.com/v1",
        stream=True,
        stream_options={"include_usage": True},
        litellm_logging_obj=logging_obj,
        metadata=metadata,
    )
    assert isinstance(stream, CustomStreamWrapper)
    return stream


async def _read_all(stream: CustomStreamWrapper) -> tuple[ModelResponseStream, ...]:
    return tuple([chunk async for chunk in stream])


async def _read_until(stream: CustomStreamWrapper, content: str) -> None:
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content == content:
            return
    pytest.fail(f"the stream never sent {content!r}")


def _streamed_usage(chunks: Sequence[ModelResponseStream]) -> Usage:
    usages: Final = tuple(usage for chunk in chunks if isinstance(usage := getattr(chunk, "usage", None), Usage))
    assert len(usages) == 1, usages
    return usages[0]


def _assert_one_stream_row_bills_both_rounds_once(
    logged: Sequence[StandardLoggingPayload], chunks: Sequence[ModelResponseStream]
) -> None:
    charged_once: Final = _chat_round_cost(_CHAT_ROUND_ONE) + _chat_round_cost(_CHAT_ROUND_TWO) - _FIXED_MARGIN
    assert len(logged) == 1
    row: Final = logged[0]
    assert row["id"] == chunks[0].id
    assert (row["prompt_tokens"], row["completion_tokens"]) == (71 + 149, 19 + 5)
    assert row["metadata"]["usage_object"]["prompt_tokens_details"]["cached_tokens"] == 32 + 64
    assert row["response_cost"] == pytest.approx(charged_once)
    assert row["cost_breakdown"]["total_cost"] == pytest.approx(charged_once)
    assert row["metadata"]["usage_object"]["cost"] == pytest.approx(row["response_cost"])
    usage: Final = _streamed_usage(chunks)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (71 + 149, 19 + 5, 90 + 154)
    assert usage.cost == pytest.approx(row["response_cost"])


def _prompt_tokens_the_follow_up_sent(respx_mock: respx.MockRouter) -> int:
    follow_up_request: Final = json.loads(respx_mock.calls[1].request.content)
    return litellm.token_counter(
        model="gpt-5.6", messages=follow_up_request["messages"], tools=follow_up_request.get("tools")
    )


def _assert_one_row_bills_round_one(logged: Sequence[StandardLoggingPayload]) -> None:
    assert len(logged) == 1
    assert (logged[0]["prompt_tokens"], logged[0]["completion_tokens"]) == (71, 19)
    assert logged[0]["response_cost"] == pytest.approx(_chat_round_cost(_CHAT_ROUND_ONE))


@pytest.mark.asyncio
async def test_stream_auto_execute_read_to_the_end_logs_one_row_whose_usage_cost_counts_the_fixed_margin_once(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-read-to-the-end", stream=True)

    with _echo_tool_served():
        chunks: Final = await _read_all(await _open_chat_echo_stream(logging_obj))
    await recorder.settled(logged=1)

    _assert_one_stream_row_bills_both_rounds_once(recorder.logged, chunks)


@pytest.mark.asyncio
async def test_stream_auto_execute_read_to_the_end_reports_the_logged_cost_of_both_rounds_on_the_stream(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-reports-the-billed-cost", stream=True)

    with _echo_tool_served():
        stream: Final = await _open_chat_echo_stream(logging_obj)
        await _read_all(stream)
    await recorder.settled(logged=1)

    assert len(recorder.logged) == 1
    assert stream._hidden_params["response_cost"] == pytest.approx(recorder.logged[0]["response_cost"])


@pytest.mark.asyncio
async def test_stream_auto_execute_deferred_for_a_post_call_guardrail_logs_both_rounds_once_when_the_proxy_releases(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-rounds-deferred", stream=True)

    with _echo_tool_served():
        stream: Final = await _open_chat_echo_stream(logging_obj)
        ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
            response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
        )
        chunks: Final = await _read_all(stream)
    await _settled()
    logged_before_release: Final = recorder.logged
    ProxyLogging.fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
    await recorder.settled(logged=1)

    assert logged_before_release == ()
    _assert_one_stream_row_bills_both_rounds_once(recorder.logged, chunks)


_BRIDGED_INPUT_TOKENS: Final = 1138
_BRIDGED_CACHED_TOKENS: Final = 1107


def _bridged_answer_without_an_output_count() -> Response:
    usage: Final = {
        "input_tokens": _BRIDGED_INPUT_TOKENS,
        "input_tokens_details": {"cached_tokens": _BRIDGED_CACHED_TOKENS},
        "output_tokens": None,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": None,
    }
    head: Final = {"id": "resp_bridged", "object": "response", "created_at": 1, "model": "gpt-5.6", "output": []}
    answer: Final = {"type": "output_text", "text": "periwinkle", "annotations": []}
    item: Final = {"type": "message", "id": "msg_bridged", "status": "completed", "role": "assistant"}
    events: Final = (
        {"type": "response.created", "response": {**head, "status": "in_progress"}},
        {"type": "response.output_item.added", "output_index": 0, "item": {**item, "content": []}},
        {"type": "response.output_text.delta", "item_id": "msg_bridged", "output_index": 0, "content_index": 0,
         "delta": "periwinkle"},
        {"type": "response.output_item.done", "output_index": 0, "item": {**item, "content": [answer]}},
        {"type": "response.completed",
         "response": {**head, "status": "completed", "output": [{**item, "content": [answer]}], "usage": usage}},
    )
    return Response(
        200,
        content=_sse([{**event, "sequence_number": index} for index, event in enumerate(events)]),
        headers={"content-type": "text/event-stream"},
    )


@pytest.mark.asyncio
async def test_stream_bridged_to_the_responses_api_with_mcp_tools_bills_the_counts_it_logs_when_output_is_unreported(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://mcp-chat-rounds.example.com/v1/responses").mock(
        return_value=_bridged_answer_without_an_output_count()
    )
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-bridged-unreported-output", stream=True)
    logging_obj.update_environment_variables(
        litellm_params={}, optional_params={}, stream_options={"include_usage": True}
    )

    with _echo_tool_served():
        stream: Final = await litellm.acompletion(
            model="openai/responses/gpt-5.6",
            messages=[{"role": "user", "content": "Call echo with PING"}],
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            api_key="sk-mcp-chat-rounds",
            api_base="https://mcp-chat-rounds.example.com/v1",
            stream=True,
            stream_options={"include_usage": True},
            litellm_logging_obj=logging_obj,
        )
        assert isinstance(stream, CustomStreamWrapper)
        ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
            response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
        )
        await _read_all(stream)
    await _settled()
    ProxyLogging.fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
    await recorder.settled(logged=1)

    row: Final = recorder.logged[0]
    logged_counts: Final = Usage(
        prompt_tokens=row["prompt_tokens"],
        completion_tokens=row["completion_tokens"],
        total_tokens=row["prompt_tokens"] + row["completion_tokens"],
        prompt_tokens_details={"cached_tokens": _BRIDGED_CACHED_TOKENS},
    )
    assert row["prompt_tokens"] == _BRIDGED_INPUT_TOKENS
    assert row["completion_tokens"] > 0
    assert row["response_cost"] == pytest.approx(
        litellm.completion_cost(
            completion_response=ModelResponse(model="gpt-5.6", usage=logged_counts),
            model="gpt-5.6",
            custom_llm_provider="openai",
        )
    )


@pytest.mark.asyncio
async def test_stream_auto_execute_blocked_by_a_post_call_guardrail_bills_both_rounds_on_the_failure_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.exceptions import GuardrailRaisedException
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-rounds-blocked", stream=True)
    blocked: Final = GuardrailRaisedException(guardrail_name="output-policy", message="blocked")

    with _echo_tool_served():
        stream: Final = await _open_chat_echo_stream(logging_obj)
        ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
            response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
        )
        await _read_all(stream)
    assert ProxyLogging._discard_deferred_stream_logging_for_failure({"litellm_logging_obj": logging_obj}, blocked)
    await logging_obj.async_failure_handler(blocked, "blocked by output-policy")
    await recorder.settled(failed=1)

    charged_once: Final = _chat_round_cost(_CHAT_ROUND_ONE) + _chat_round_cost(_CHAT_ROUND_TWO) - _FIXED_MARGIN
    assert recorder.logged == ()
    assert len(recorder.failed) == 1
    assert (recorder.failed[0]["prompt_tokens"], recorder.failed[0]["completion_tokens"]) == (71 + 149, 19 + 5)
    assert recorder.failed[0]["response_cost"] == pytest.approx(charged_once)


class _RejectsTheStreamAfter(CustomLogger):
    def __init__(self, last_chunk_served: Callable[[ModelResponseStream], bool]) -> None:
        super().__init__()
        self._last_chunk_served: Final = last_chunk_served

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: object,
        response: AsyncIterator[ModelResponseStream],
        request_data: Mapping[str, object],
    ) -> AsyncIterator[ModelResponseStream]:
        from fastapi import HTTPException

        async for chunk in response:
            yield chunk
            if self._last_chunk_served(chunk):
                raise HTTPException(status_code=400, detail="rejected by a stream hook")


class _CrashesTheStreamOnItsFirstChunk(CustomLogger):
    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: object,
        response: AsyncIterator[ModelResponseStream],
        request_data: Mapping[str, object],
    ) -> AsyncIterator[ModelResponseStream]:
        async for chunk in response:
            yield chunk
            raise ValueError("stream hook crashed")


class _CrashesOnEveryChunk(CustomLogger):
    async def async_post_call_streaming_hook(self, user_api_key_dict: object, response: str) -> None:
        raise ValueError("stream hook crashed")


async def _rejected_by_the_proxy_after(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    last_chunk_served: Callable[[ModelResponseStream], bool],
) -> _ChatRoundRecorder:
    return await _ended_by_a_proxy_stream_hook(
        respx_mock, monkeypatch, _RejectsTheStreamAfter(last_chunk_served), "rejected by a stream hook"
    )


async def _ended_by_a_proxy_stream_hook(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    hook: CustomLogger,
    client_error: str,
    first_round: Mapping[str, object] = _CHAT_ROUND_ONE,
    answer: Mapping[str, object] = _CHAT_ROUND_TWO,
    client_tools: Sequence[Mapping[str, object]] = (),
    cache: Mapping[str, object] | None = None,
) -> _ChatRoundRecorder:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(first_round), _streamed(answer)))
    router: Final = _chat_rounds_router(cache_responses=cache is not None)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-rejected-mid-stream", stream=True)

    with _echo_tool_served():
        stream: Final = await router.acompletion(
            model="mcp-chat-rounds",
            messages=[{"role": "user", "content": "Call echo with PING"}],
            tools=[
                {"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"},
                *map(dict, client_tools),
            ],
            stream=True,
            stream_options={"include_usage": True},
            litellm_logging_obj=logging_obj,
            **({} if cache is None else {"cache": dict(cache)}),
        )
        ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
            response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
        )
        frames: Final = [
            frame
            async for frame in proxy_server.async_data_generator(
                response=stream,
                user_api_key_dict=UserAPIKeyAuth(request_route="/chat/completions"),
                request_data={"litellm_logging_obj": logging_obj, "model": "mcp-chat-rounds", "metadata": {}},
            )
        ]
        await recorder.settled(failed=1)
    assert any(client_error in str(frame) for frame in frames)
    return recorder


def _priced_on_gpt_5_6(prompt_tokens: int, completion_tokens: int) -> float:
    return litellm.completion_cost(
        completion_response=ModelResponse(
            model="gpt-5.6",
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        ),
        model="gpt-5.6",
        custom_llm_provider="openai",
    )


@pytest.mark.asyncio
async def test_stream_auto_execute_rejected_by_the_proxy_mid_first_round_bills_what_it_streamed_on_the_failure_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorder: Final = await _rejected_by_the_proxy_after(respx_mock, monkeypatch, lambda chunk: True)

    assert (len(respx_mock.calls), recorder.logged, len(recorder.failed)) == (1, (), 1)
    failed: Final = recorder.failed[0]
    assert (failed["prompt_tokens"] > 0, failed["completion_tokens"] > 0) == (True, True)
    assert failed["response_cost"] == pytest.approx(
        _priced_on_gpt_5_6(failed["prompt_tokens"], failed["completion_tokens"])
    )
    assert failed["api_base"] == "https://mcp-chat-rounds.example.com/v1"


_CHAT_ROUND_ONE_WITH_A_PREAMBLE: Final = MappingProxyType(
    {
        **_CHAT_ROUND_ONE,
        "choices": (
            MappingProxyType(
                {
                    **_CHAT_ROUND_ONE["choices"][0],
                    "message": MappingProxyType({**_CHAT_ROUND_ONE["choices"][0]["message"], "content": "Echoing."}),
                }
            ),
        ),
    }
)


@pytest.mark.parametrize(
    "crashing_hook, first_round",
    [(_CrashesTheStreamOnItsFirstChunk, _CHAT_ROUND_ONE), (_CrashesOnEveryChunk, _CHAT_ROUND_ONE_WITH_A_PREAMBLE)],
    ids=["iterator-hook", "chunk-hook-on-a-preamble"],
)
@pytest.mark.asyncio
async def test_stream_auto_execute_crashed_by_a_proxy_hook_mid_first_round_bills_what_it_streamed_on_the_failure_row(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    crashing_hook: Callable[[], CustomLogger],
    first_round: Mapping[str, object],
):
    recorder: Final = await _ended_by_a_proxy_stream_hook(
        respx_mock, monkeypatch, crashing_hook(), "stream hook crashed", first_round
    )

    assert (len(respx_mock.calls), recorder.logged, len(recorder.failed)) == (1, (), 1)
    failed: Final = recorder.failed[0]
    assert failed["prompt_tokens"] == litellm.token_counter(
        model="gpt-5.6",
        messages=[{"role": "user", "content": "Call echo with PING"}],
        tools=json.loads(respx_mock.calls[0].request.content)["tools"],
    )
    assert failed["completion_tokens"] > 0
    assert failed["response_cost"] == pytest.approx(
        _priced_on_gpt_5_6(failed["prompt_tokens"], failed["completion_tokens"])
    )
    assert failed["api_base"] == "https://mcp-chat-rounds.example.com/v1"


@pytest.mark.asyncio
async def test_stream_auto_execute_rejected_by_the_proxy_during_the_follow_up_bills_round_one_and_the_partial_answer(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorder: Final = await _rejected_by_the_proxy_after(
        respx_mock, monkeypatch, lambda chunk: bool(chunk.choices) and chunk.choices[0].delta.content == "PING"
    )

    assert (recorder.logged, len(recorder.failed)) == ((), 1)
    failed: Final = recorder.failed[0]
    breakdown: Final = failed["cost_breakdown"]
    _assert_bills_round_one_and_the_partial_answer(failed, respx_mock)
    assert breakdown is not None
    assert breakdown["total_cost"] == pytest.approx(failed["response_cost"])


def _responses_round(
    response_id: str,
    item: Mapping[str, object],
    unstreamed: Mapping[str, object],
    delta: Mapping[str, object],
    usage: Mapping[str, object],
) -> Response:
    completed: Final = {
        "id": response_id,
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-5.6",
        "output": [dict(item)],
        "usage": {
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"],
        },
    }
    events: Final = (
        {"type": "response.created", "response": {**completed, "status": "in_progress", "output": [], "usage": None}},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {**item, **unstreamed, "status": "in_progress"},
        },
        {**delta, "output_index": 0, "item_id": item["id"]},
        {"type": "response.output_item.done", "output_index": 0, "item": dict(item)},
        {"type": "response.completed", "response": completed},
    )
    return Response(
        200,
        content=_sse(tuple({**event, "sequence_number": index} for index, event in enumerate(events))),
        headers={"content-type": "text/event-stream"},
    )


_ECHO_CALL: Final = MappingProxyType(
    {
        "type": "function_call",
        "id": "fc_echo",
        "call_id": "call_echo",
        "name": "echo",
        "arguments": _ECHO_ARGUMENTS,
        "status": "completed",
    }
)
_PING_MESSAGE: Final = MappingProxyType(
    {
        "type": "message",
        "id": "msg_ping",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "PING", "annotations": []}],
    }
)


class _ReleasesEachAnswerOnceItFinishes(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self._held: tuple[ModelResponseStream, ...] = ()

    def _released_by(self, chunk: ModelResponseStream) -> tuple[ModelResponseStream, ...]:
        self._held = (*self._held, chunk)
        if not any(choice.finish_reason for choice in chunk.choices):
            return ()
        released: Final = self._held
        self._held = ()
        return released

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: object,
        response: AsyncIterator[ModelResponseStream],
        request_data: Mapping[str, object],
    ) -> AsyncIterator[ModelResponseStream]:
        async for chunk in response:
            for released in self._released_by(chunk):
                yield released
        for released in self._held:
            yield released


class _CrashesOnPing(CustomLogger):
    def __init__(self, logging_obj: Logging) -> None:
        super().__init__()
        self._logging_obj: Final = logging_obj
        self.parked_when_it_crashed: tuple[object, ...] = ()

    async def async_post_call_streaming_hook(self, user_api_key_dict: object, response: str) -> None:
        if "PING" in response:
            self.parked_when_it_crashed = getattr(self._logging_obj, PARKED_DISPATCH, None) or ()
            raise ValueError("chunk hook crashed on PING")


@pytest.fixture
def _a_fresh_prometheus_registry() -> Iterator[None]:
    def _unregister_every_collector() -> None:
        for collector in tuple(REGISTRY._collector_to_names):
            REGISTRY.unregister(collector)

    _unregister_every_collector()
    yield
    _unregister_every_collector()


def _samples_of(metrics: Sequence[Collector]) -> Iterator[Sample]:
    for metric in metrics:
        for family in metric.collect():
            yield from family.samples


def _recorded_samples(*metrics: Collector) -> tuple[float, ...]:
    return tuple(sample.value for sample in _samples_of(metrics) if not sample.name.endswith("_created"))


@pytest.mark.usefixtures("_a_fresh_prometheus_registry")
@pytest.mark.asyncio
async def test_stream_auto_execute_bridged_to_responses_whose_chunk_hook_crashes_after_the_follow_up_bills_both_rounds(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    respx_mock.post("https://api.openai.com/v1/responses").mock(
        side_effect=[
            _responses_round(
                "resp_round_one",
                _ECHO_CALL,
                {"arguments": ""},
                {"type": "response.function_call_arguments.delta", "delta": _ECHO_ARGUMENTS},
                _CHAT_ROUND_ONE["usage"],
            ),
            _responses_round(
                "resp_round_two",
                _PING_MESSAGE,
                {"content": []},
                {"type": "response.output_text.delta", "content_index": 0, "delta": "PING"},
                _CHAT_ROUND_TWO["usage"],
            ),
        ]
    )
    router: Final = litellm.Router(
        model_list=[{"model_name": "bridged", "litellm_params": {"model": "openai/gpt-5.6", "api_key": "<API_KEY>"}}]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    recorder: Final = _ChatRoundRecorder()
    prometheus: Final = PrometheusLogger()
    logging_obj: Final = Logging(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "Call echo with PING"}],
        stream=True,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="mcp-chat-stream-bridged-chunk-hook-crash",
        function_id="mcp-chat-stream-bridged-chunk-hook-crash",
        dynamic_input_callbacks=[recorder],
        dynamic_async_success_callbacks=[recorder, prometheus],
        dynamic_async_failure_callbacks=[recorder, prometheus],
    )
    crash: Final = _CrashesOnPing(logging_obj)
    monkeypatch.setattr(litellm, "callbacks", [_ReleasesEachAnswerOnceItFinishes(), crash])

    with _echo_tool_served():
        stream: Final = await router.acompletion(
            model="bridged",
            messages=[{"role": "user", "content": "Call echo with PING"}],
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            stream=True,
            litellm_logging_obj=logging_obj,
        )
        ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
            response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
        )
        frames: Final = [
            frame
            async for frame in proxy_server.async_data_generator(
                response=stream,
                user_api_key_dict=UserAPIKeyAuth(request_route="/chat/completions"),
                request_data={"litellm_logging_obj": logging_obj, "model": "bridged", "metadata": {}},
            )
        ]
        await recorder.settled(failed=1)

    assert json.loads(frames[-2].removeprefix("data: "))["error"]["message"] == "chunk hook crashed on PING"
    assert (len(respx_mock.calls), recorder.provider_calls_started, recorder.logged, len(recorder.failed)) == (
        2,
        2,
        (),
        1,
    )
    failed: Final = recorder.failed[0]
    assert (failed["status"], failed["cache_hit"] is True) == ("failure", False)
    assert (failed["prompt_tokens"], failed["completion_tokens"]) == (71 + 149, 19 + 5)
    assert failed["response_cost"] == pytest.approx(_priced_on_gpt_5_6(71, 19) + _priced_on_gpt_5_6(149, 5))
    assert (
        _recorded_samples(
            prometheus.litellm_deployment_state,
            prometheus.litellm_deployment_failure_responses,
            prometheus.litellm_deployment_total_requests,
        )
        == ()
    )
    assert _recorded_samples(prometheus.litellm_llm_api_failed_requests_metric) == (1.0,)
    follow_up_success_logs: Final = tuple(
        log
        for parked in crash.parked_when_it_crashed
        if inspect.iscoroutine(log := getattr(parked, "dispatch", parked))
    )
    assert [inspect.getcoroutinestate(log) for log in follow_up_success_logs] == [inspect.CORO_CLOSED]


@pytest.mark.asyncio
async def test_stream_auto_execute_answered_without_a_tool_call_logs_its_one_round_once_the_answer_finishes(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_TWO),))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-one-round", stream=True)

    with _echo_tool_served():
        stream: Final = await _open_chat_echo_stream(logging_obj)
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].finish_reason is not None:
                break
        await recorder.settled(logged=1)
        logged_once_the_answer_finished: Final = recorder.logged
        after_the_answer: Final = await _read_all(stream)
        await _settled()

    assert len(logged_once_the_answer_finished) == 1
    assert recorder.logged == logged_once_the_answer_finished
    assert recorder.logged[0]["id"] == _CHAT_ROUND_TWO["id"]
    assert (recorder.logged[0]["prompt_tokens"], recorder.logged[0]["completion_tokens"]) == (149, 5)
    assert after_the_answer[-1:] and isinstance(after_the_answer[-1].usage, Usage)
    usage: Final = _streamed_usage(after_the_answer)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (
        recorder.logged[0]["prompt_tokens"],
        recorder.logged[0]["completion_tokens"],
        recorder.logged[0]["total_tokens"],
    )
    assert recorder.logged[0]["response_cost"] == pytest.approx(_chat_round_cost(_CHAT_ROUND_TWO))
    assert recorder.failed == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("closes", (True, False), ids=("aclose", "dropped"))
async def test_stream_auto_execute_bills_the_finished_first_round_when_the_caller_stops_reading_the_follow_up(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, closes: bool
):
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-caller-stops", stream=True)

    async def stop_reading_once_the_follow_up_answers() -> None:
        stream: Final = await _open_chat_echo_stream(logging_obj)
        await _read_until(stream, "PING")
        if closes:
            await stream.aclose()

    with _echo_tool_served():
        await stop_reading_once_the_follow_up_answers()
        await recorder.settled(logged=1)

    _assert_one_row_bills_round_one(recorder.logged)


@pytest.mark.asyncio
async def test_stream_auto_execute_whose_first_round_breaks_mid_answer_bills_only_its_failure_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _serve_chat_rounds(respx_mock, monkeypatch, (_cut_once_the_answer_starts(),))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-first-round-breaks", stream=True)

    with _echo_tool_served():
        stream: Final = await _open_chat_echo_stream(logging_obj)
        with pytest.raises(litellm.ServiceUnavailableError):
            await _read_all(stream)
    await recorder.settled(failed=1)

    assert recorder.logged == ()
    assert len(recorder.failed) == 1
    assert recorder.failed[0]["completion_tokens"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred_for_a_post_call_guardrail", [False, True])
async def test_stream_auto_execute_bills_a_broken_follow_up_on_its_own_failure_row_with_no_second_fixed_margin(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, deferred_for_a_post_call_guardrail: bool
):
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging, _failure_fields_to_lift

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _cut_once_the_answer_starts()))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-follow-up-breaks", stream=True)
    request_data: Final = MappingProxyType({"litellm_logging_obj": logging_obj})

    with _echo_tool_served():
        stream: Final = await _open_chat_echo_stream(logging_obj)
        if deferred_for_a_post_call_guardrail:
            ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
                response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
            )
        with pytest.raises(litellm.ServiceUnavailableError) as broken:
            await _read_all(stream)
    if not ProxyLogging._discard_deferred_stream_logging_for_failure(dict(request_data), broken.value):
        ProxyLogging.fire_deferred_stream_logging(dict(request_data))
    await recorder.settled(logged=1, failed=1)

    _assert_one_row_bills_round_one(recorder.logged)
    assert len(recorder.failed) == 1
    failed: Final = recorder.failed[0]
    unmargined: Final = (
        litellm.completion_cost(
            completion_response=ModelResponse(
                model="gpt-5.6",
                usage=Usage(
                    prompt_tokens=failed["prompt_tokens"],
                    completion_tokens=failed["completion_tokens"],
                    total_tokens=failed["total_tokens"],
                ),
            ),
            model="gpt-5.6",
            custom_llm_provider="openai",
        )
        - _FIXED_MARGIN
    )
    assert failed["prompt_tokens"] == _prompt_tokens_the_follow_up_sent(respx_mock)
    assert failed["completion_tokens"] > 0
    assert failed["response_cost"] == pytest.approx(unmargined)
    request_failure: Final = _failure_fields_to_lift(request_data)
    assert cast(StandardLoggingPayload, request_failure["standard_logging_object"])["id"] != recorder.logged[0]["id"]
    assert request_failure["response_cost"] == pytest.approx(unmargined)


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred_for_a_post_call_guardrail", [False, True])
async def test_stream_auto_execute_whose_follow_up_breaks_reports_the_request_guardrail_result_on_the_failure_row_only(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, deferred_for_a_post_call_guardrail: bool
):
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging

    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _cut_once_the_answer_starts()))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-follow-up-breaks-guarded", stream=True)
    metadata: Final[dict[str, object]] = {}
    request_data: Final = {"metadata": metadata, "litellm_logging_obj": logging_obj}
    content_filter: Final = CustomGuardrail(guardrail_name="request-content-filter", event_hook="post_call")

    with _echo_tool_served():
        stream: Final = await _open_chat_echo_stream(logging_obj, metadata)
        if deferred_for_a_post_call_guardrail:
            ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
                response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
            )
        with pytest.raises(litellm.ServiceUnavailableError) as broken:
            await _read_all(stream)
    content_filter.add_standard_logging_guardrail_information_to_request_data(
        guardrail_json_response=str(broken.value),
        request_data=request_data,
        guardrail_status="guardrail_failed_to_respond",
    )
    if not ProxyLogging._discard_deferred_stream_logging_for_failure(request_data, broken.value):
        ProxyLogging.fire_deferred_stream_logging(request_data)
    await recorder.settled(logged=1, failed=1)

    _assert_one_row_bills_round_one(recorder.logged)
    assert recorder.logged[0]["guardrail_information"] is None
    assert [entry["guardrail_name"] for entry in recorder.failed[0]["guardrail_information"] or ()] == [
        "request-content-filter"
    ]


@pytest.mark.asyncio
async def test_stream_auto_execute_served_through_the_proxy_stream_hook_logs_both_rounds_once_when_it_ends(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.caching.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import ProxyLogging

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-proxy-stream-hook", stream=True)

    with _echo_tool_served():
        served: Final = ProxyLogging(user_api_key_cache=DualCache()).async_post_call_streaming_iterator_hook(
            response=await _open_chat_echo_stream(logging_obj),
            user_api_key_dict=UserAPIKeyAuth(),
            request_data={"litellm_logging_obj": logging_obj},
        )
        chunks: Final = tuple([chunk async for chunk in served])
    await recorder.settled(logged=1)

    _assert_one_stream_row_bills_both_rounds_once(recorder.logged, chunks)


@pytest.mark.asyncio
async def test_stream_auto_execute_whose_follow_up_streams_nothing_still_bills_the_first_round_once(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    nothing_streamed: Final = Response(200, content=b"data: [DONE]\n\n", headers={"content-type": "text/event-stream"})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), nothing_streamed))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-empty-follow-up", stream=True)

    with _echo_tool_served():
        await _read_all(await _open_chat_echo_stream(logging_obj))
    await recorder.settled(logged=1)

    _assert_one_row_bills_round_one(recorder.logged)


_ANSWER_WITH_UNREADABLE_AUDIO: Final = MappingProxyType(
    {
        **_CHAT_ROUND_TWO,
        "choices": (
            MappingProxyType(
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": MappingProxyType(
                        {
                            "role": "assistant",
                            "content": "PING",
                            "audio": MappingProxyType({"id": "audio_echo", "data": "not base64", "transcript": "PING"}),
                        }
                    ),
                }
            ),
        ),
    }
)


@pytest.mark.asyncio
async def test_stream_auto_execute_whose_follow_up_cannot_be_assembled_ends_with_the_usage_of_the_round_it_billed(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_ANSWER_WITH_UNREADABLE_AUDIO)))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-follow-up-unassembled", stream=True)

    with _echo_tool_served():
        chunks: Final = await _read_all(await _open_chat_echo_stream(logging_obj))
    await recorder.settled(logged=1)

    _assert_one_row_bills_round_one(recorder.logged)
    assert any(chunk.choices and chunk.choices[0].delta.content == "PING" for chunk in chunks)
    usage: Final = _streamed_usage(chunks)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (71, 19, 90)
    assert usage.cost == pytest.approx(recorder.logged[0]["response_cost"])


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred_for_a_post_call_guardrail", [False, True])
@pytest.mark.parametrize("answer", [_CHAT_ROUND_TWO, _ANSWER_WITH_UNREADABLE_AUDIO], ids=("assembled", "unassembled"))
async def test_stream_auto_execute_sends_its_usage_chunk_under_the_id_of_the_row_it_billed(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    deferred_for_a_post_call_guardrail: bool,
    answer: Mapping[str, object],
):
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.utils import ProxyLogging

    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(answer)))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-usage-chunk-id", stream=True)

    with _echo_tool_served():
        stream: Final = await _open_chat_echo_stream(logging_obj)
        if deferred_for_a_post_call_guardrail:
            ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
                response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
            )
        chunks: Final = await _read_all(stream)
    ProxyLogging.fire_deferred_stream_logging({"litellm_logging_obj": logging_obj})
    await recorder.settled(logged=1)

    usage_chunks: Final = tuple(chunk for chunk in chunks if isinstance(getattr(chunk, "usage", None), Usage))
    answer_chunks: Final = tuple(chunk for chunk in chunks if chunk.choices and chunk.choices[0].delta.content == "PING")
    assert len(recorder.logged) == 1
    assert [chunk.id for chunk in answer_chunks] == [_CHAT_ROUND_TWO["id"]]
    assert len(usage_chunks) == 1
    assert usage_chunks[0].id == chunks[0].id == recorder.logged[0]["id"] == _CHAT_ROUND_ONE["id"]


def _assert_bills_round_one_and_the_partial_answer(row: StandardLoggingPayload, respx_mock: respx.MockRouter) -> None:
    _assert_bills_round_one_and_a_partial_answer_prompted_with(row, _prompt_tokens_the_follow_up_sent(respx_mock))


def _assert_bills_round_one_and_a_partial_answer_prompted_with(
    row: StandardLoggingPayload, follow_up_prompt_tokens: int
) -> None:
    partial_prompt, partial_completion = (row["prompt_tokens"] - 71, row["completion_tokens"] - 19)
    assert partial_prompt == follow_up_prompt_tokens
    assert partial_completion > 0
    partial_answer: Final = _priced_on_gpt_5_6(partial_prompt, partial_completion)
    assert row["response_cost"] == pytest.approx(_chat_round_cost(_CHAT_ROUND_ONE) + partial_answer - _FIXED_MARGIN)


def _assert_one_row_bills_round_one_and_the_partial_answer(
    recorder: _ChatRoundRecorder, respx_mock: respx.MockRouter
) -> None:
    assert (len(recorder.logged), recorder.failed) == (1, ())
    assert recorder.logged[0]["id"] == _CHAT_ROUND_ONE["id"]
    _assert_bills_round_one_and_the_partial_answer(recorder.logged[0], respx_mock)


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred_for_a_post_call_guardrail", [False, True])
async def test_stream_auto_execute_hung_up_during_the_follow_up_bills_round_one_and_the_partial_answer_on_one_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, deferred_for_a_post_call_guardrail: bool
):
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-hung-up-mid-answer", stream=True)

    with _echo_tool_served():
        stream: Final = await _open_chat_echo_stream(logging_obj)
        if deferred_for_a_post_call_guardrail:
            ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
                response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
            )
        await _read_until(stream, "PING")
        await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
            request=None, request_data={"litellm_logging_obj": logging_obj}, response=stream, client_disconnected=True
        )
    await recorder.settled(logged=1)

    _assert_one_row_bills_round_one_and_the_partial_answer(recorder, respx_mock)


def _chat_rounds_router(cache_responses: bool = False) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "mcp-chat-rounds",
                "litellm_params": {
                    "model": "openai/gpt-5.6",
                    "api_key": "sk-mcp-chat-rounds",
                    "api_base": "https://mcp-chat-rounds.example.com/v1",
                },
            }
        ],
        cache_responses=cache_responses,
    )


class _StallsOnceTheAnswerStarts(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _sse(_chat_stream_events(_CHAT_ROUND_TWO)[:1])
        await asyncio.Event().wait()


def _streams_content(body: object, content: str) -> bool:
    lines: Final = body.decode().splitlines() if isinstance(body, bytes) else ()
    events: Final = tuple(json.loads(line.removeprefix("data: ")) for line in lines if line.startswith("data: {"))
    return any(event["choices"] and event["choices"][0]["delta"].get("content") == content for event in events)


async def _serve_until_the_client_hangs_up_after(response: StreamingResponse, content: str) -> None:
    read: Final = asyncio.Event()

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body" and _streams_content(message.get("body"), content):
            read.set()

    await _serve_until_the_client_hangs_up(response, read, send)


async def _ignore(message: Message) -> None:
    return None


async def _serve_until_the_client_hangs_up(
    response: StreamingResponse, hung_up: asyncio.Event, send: Send = _ignore
) -> None:
    async def receive() -> Message:
        await hung_up.wait()
        return {"type": "http.disconnect"}

    uvicorn_scope: Final = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "headers": []}
    await response(uvicorn_scope, receive, send)


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred_for_a_post_call_guardrail", [False, True])
async def test_stream_auto_execute_routed_through_the_proxy_bills_the_partial_answer_when_the_client_hangs_up(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, deferred_for_a_post_call_guardrail: bool
):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing, create_response

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(
        respx_mock,
        monkeypatch,
        (
            _streamed(_CHAT_ROUND_ONE),
            Response(200, stream=_StallsOnceTheAnswerStarts(), headers={"content-type": "text/event-stream"}),
        ),
    )
    router: Final = _chat_rounds_router()
    monkeypatch.setattr(proxy_server, "llm_router", router)
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-routed-hang-up", stream=True)

    with _echo_tool_served():
        stream: Final = await router.acompletion(
            model="mcp-chat-rounds",
            messages=[{"role": "user", "content": "Call echo with PING"}],
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            stream=True,
            stream_options={"include_usage": True},
            litellm_logging_obj=logging_obj,
        )
        if deferred_for_a_post_call_guardrail:
            ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
                response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
            )
        served: Final = await create_response(
            proxy_server.async_data_generator(
                response=stream,
                user_api_key_dict=UserAPIKeyAuth(),
                request_data={"litellm_logging_obj": logging_obj, "model": "mcp-chat-rounds", "metadata": {}},
            ),
            "text/event-stream",
            {},
        )
        assert isinstance(served, StreamingResponse)
        await _serve_until_the_client_hangs_up_after(served, "PING")
    await recorder.settled(logged=1)

    _assert_one_row_bills_round_one_and_the_partial_answer(recorder, respx_mock)


def _answers_ping(chunk: ModelResponseStream) -> bool:
    return bool(chunk.choices) and chunk.choices[0].delta.content == "PING"


def _carries_usage(chunk: ModelResponseStream) -> bool:
    usage: Final = getattr(chunk, "usage", None)
    return isinstance(usage, Usage) and usage.total_tokens > 0


class _ReportsFailures(CustomLogger):
    def __init__(self, ended: asyncio.Event) -> None:
        super().__init__()
        self._ended: Final = ended
        self._reported: Final = asyncio.Event()
        self.failure_reports: tuple[Exception, ...] = ()

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: object,
        traceback_str: str | None = None,
    ) -> None:
        self.failure_reports = (*self.failure_reports, original_exception)
        self._reported.set()

    async def reported(self) -> tuple[Exception, ...]:
        await asyncio.wait_for(self._reported.wait(), timeout=_NEVER_LOGGED_SECONDS)
        await _settled()
        return self.failure_reports


class _EndsTheStreamFromItsIteratorHook(_ReportsFailures):
    def __init__(
        self, ended: asyncio.Event, error: Exception, ends_after: Callable[[ModelResponseStream], bool] = _answers_ping
    ) -> None:
        super().__init__(ended)
        self._error: Final = error
        self._ends_after: Final = ends_after

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: object,
        response: AsyncIterator[ModelResponseStream],
        request_data: Mapping[str, object],
    ) -> AsyncIterator[ModelResponseStream]:
        async for chunk in response:
            yield chunk
            if self._ends_after(chunk):
                self._ended.set()
                raise self._error


class _EndsTheStreamFromItsChunkHook(_ReportsFailures):
    def __init__(self, ended: asyncio.Event, error: Exception) -> None:
        super().__init__(ended)
        self._error: Final = error

    async def async_post_call_streaming_hook(self, user_api_key_dict: object, response: str) -> None:
        if "PING" in response:
            self._ended.set()
            raise self._error


def _refused_by_a_stream_hook() -> Exception:
    from fastapi import HTTPException

    return HTTPException(status_code=400, detail="rejected by a stream hook")


def _blocked_by_a_streaming_guardrail() -> Exception:
    from litellm.proxy._types import StreamingCallbackError

    return StreamingCallbackError("blocked by a streaming guardrail")


def _crashed_a_chunk_hook() -> Exception:
    return ValueError("chunk hook crashed on PING")


_ANSWER_ENDINGS: Final = (
    pytest.param(_EndsTheStreamFromItsIteratorHook, _refused_by_a_stream_hook, id="iterator-hook-refusal"),
    pytest.param(_EndsTheStreamFromItsIteratorHook, _blocked_by_a_streaming_guardrail, id="iterator-hook-block"),
    pytest.param(_EndsTheStreamFromItsChunkHook, _crashed_a_chunk_hook, id="chunk-hook-crash"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("ends_the_answer, error", _ANSWER_ENDINGS[1:])
async def test_stream_auto_execute_ended_by_a_proxy_hook_during_the_follow_up_bills_both_rounds_on_one_failure(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    ends_the_answer: Callable[[asyncio.Event, Exception], _ReportsFailures],
    error: Callable[[], Exception],
):
    raised: Final = error()
    hook: Final = ends_the_answer(asyncio.Event(), raised)

    recorder: Final = await _ended_by_a_proxy_stream_hook(respx_mock, monkeypatch, hook, str(raised))

    assert (recorder.logged, len(recorder.failed), await hook.reported()) == ((), 1, (raised,))
    _assert_bills_round_one_and_the_partial_answer(recorder.failed[0], respx_mock)


@pytest.mark.asyncio
async def test_stream_auto_execute_refused_during_a_follow_up_it_cannot_assemble_bills_round_one_on_the_failure_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorder: Final = await _ended_by_a_proxy_stream_hook(
        respx_mock,
        monkeypatch,
        _RejectsTheStreamAfter(_answers_ping),
        "rejected by a stream hook",
        answer=_ANSWER_WITH_UNREADABLE_AUDIO,
    )

    assert recorder.logged == ()
    _assert_one_row_bills_round_one(recorder.failed)


_USE_THE_CACHE: Final = MappingProxyType({"use-cache": True})


async def _cache_the_rounds(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, rounds: Sequence[Mapping[str, object]]
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type="local", mode="default_off"))
    _serve_chat_rounds(respx_mock, monkeypatch, tuple(_streamed(served) for served in rounds))
    recorder: Final = _ChatRoundRecorder()
    with _echo_tool_served():
        stream: Final = await _chat_rounds_router(cache_responses=True).acompletion(
            model="mcp-chat-rounds",
            messages=[{"role": "user", "content": "Call echo with PING"}],
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            stream=True,
            stream_options={"include_usage": True},
            litellm_logging_obj=_chat_rounds_logging_obj(recorder, "mcp-chat-stream-cached", stream=True),
            cache=dict(_USE_THE_CACHE),
        )
        assert [chunk async for chunk in stream]
    await recorder.settled(logged=1)
    assert [row["cache_hit"] is True for row in recorder.logged] == [False]


def _ends_round_one(chunk: ModelResponseStream) -> bool:
    return bool(chunk.choices) and chunk.choices[0].finish_reason == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rounds", "last_chunk_served"),
    [
        ((_CHAT_ROUND_ONE, _CHAT_ROUND_TWO), _ends_round_one),
        ((_CHAT_ROUND_ONE, _CHAT_ROUND_TWO), _answers_ping),
        ((_CHAT_ROUND_TWO,), _answers_ping),
    ],
    ids=("round-one", "follow-up", "answered-without-a-tool-call"),
)
async def test_stream_auto_execute_served_from_the_cache_and_refused_logs_a_cache_hit_at_no_cost(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    rounds: Sequence[Mapping[str, object]],
    last_chunk_served: Callable[[ModelResponseStream], bool],
):
    await _cache_the_rounds(respx_mock, monkeypatch, rounds)
    provider_calls_to_cache_it: Final = len(respx_mock.calls)

    recorder: Final = await _ended_by_a_proxy_stream_hook(
        respx_mock,
        monkeypatch,
        _RejectsTheStreamAfter(last_chunk_served),
        "rejected by a stream hook",
        first_round=rounds[0],
        answer=rounds[-1],
        cache=_USE_THE_CACHE,
    )

    assert len(respx_mock.calls) == provider_calls_to_cache_it
    assert recorder.logged == ()
    assert [(failed["cache_hit"], failed["response_cost"]) for failed in recorder.failed] == [(True, 0.0)]
    assert recorder.failed[0]["completion_tokens"] > 0


async def _forget_the_cached_round(served: Mapping[str, object]) -> None:
    assert litellm.cache is not None
    local_cache: Final = litellm.cache.cache
    assert isinstance(local_cache, InMemoryCache)
    cached_round: Final = tuple(
        key for key in await local_cache.async_get_oldest_n_keys(2) if served["id"] in str(local_cache.get_cache(key))
    )
    assert len(cached_round) == 1
    local_cache.delete_cache(cached_round[0])


@pytest.mark.asyncio
async def test_stream_auto_execute_whose_cached_follow_up_a_guardrail_blocks_bills_only_the_round_the_provider_served(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    await _cache_the_rounds(respx_mock, monkeypatch, (_CHAT_ROUND_ONE, _CHAT_ROUND_TWO))
    await _forget_the_cached_round(_CHAT_ROUND_ONE)
    provider_calls_to_cache_it: Final = len(respx_mock.calls)
    raised: Final = _blocked_by_a_streaming_guardrail()

    recorder: Final = await _ended_by_a_proxy_stream_hook(
        respx_mock,
        monkeypatch,
        _EndsTheStreamFromItsIteratorHook(asyncio.Event(), raised),
        str(raised),
        cache=_USE_THE_CACHE,
    )

    assert len(respx_mock.calls) == provider_calls_to_cache_it + 1
    assert recorder.logged == ()
    assert [(failed["cache_hit"] is True, failed["response_cost"]) for failed in recorder.failed] == [
        (False, pytest.approx(_chat_round_cost(_CHAT_ROUND_ONE)))
    ]


@pytest.mark.asyncio
async def test_stream_auto_execute_whose_live_follow_up_a_guardrail_blocks_after_a_cached_round_one_bills_the_follow_up(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    await _cache_the_rounds(respx_mock, monkeypatch, (_CHAT_ROUND_ONE, _CHAT_ROUND_TWO))
    await _forget_the_cached_round(_CHAT_ROUND_TWO)
    provider_calls_to_cache_it: Final = len(respx_mock.calls)
    raised: Final = _blocked_by_a_streaming_guardrail()

    recorder: Final = await _ended_by_a_proxy_stream_hook(
        respx_mock,
        monkeypatch,
        _EndsTheStreamFromItsIteratorHook(asyncio.Event(), raised),
        str(raised),
        first_round=_CHAT_ROUND_TWO,
        cache=_USE_THE_CACHE,
    )

    assert len(respx_mock.calls) == provider_calls_to_cache_it + 1
    assert recorder.logged == ()
    assert len(recorder.failed) == 1
    _assert_bills_only_a_partial_answer_after_a_cached_round_one(recorder.failed[0], respx_mock)


def _assert_bills_only_a_partial_answer_after_a_cached_round_one(
    row: StandardLoggingPayload, respx_mock: respx.MockRouter
) -> None:
    follow_up_request: Final = json.loads(respx_mock.calls.last.request.content)
    partial_prompt, partial_completion = (row["prompt_tokens"] - 71, row["completion_tokens"] - 19)
    assert partial_prompt == litellm.token_counter(
        model="gpt-5.6", messages=follow_up_request["messages"], tools=follow_up_request.get("tools")
    )
    assert partial_completion > 0
    assert row["cache_hit"] is not True
    assert row["response_cost"] == pytest.approx(_priced_on_gpt_5_6(partial_prompt, partial_completion))


@dataclass(frozen=True, slots=True)
class _FollowUpTheProviderServed:
    answer: ModelResponse

    @property
    def replays_a_cached_reply(self) -> bool:
        return False

    def partial_response(self) -> object:
        return self.answer


@pytest.mark.asyncio
async def test_stream_auto_execute_refused_after_a_cached_round_one_bills_a_follow_up_its_logging_never_saw_reach_the_provider():
    from litellm.proxy.utils import ProxyLogging

    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-follow-up-called-apart", stream=True)
    logging_obj.update_environment_variables(
        litellm_params={"custom_llm_provider": "openai"}, optional_params={}, model="gpt-5.6"
    )
    setattr(logging_obj, PARKED_DISPATCH, (_chat_round_response(_CHAT_ROUND_ONE), True))
    round_billing: Final = ChatStreamRoundBilling(logging_obj)
    round_billing.complete_first_round()
    round_billing.follow_up_started(_FollowUpTheProviderServed(_chat_round_response(_CHAT_ROUND_TWO)))

    await ProxyLogging.bill_stream_ended_by_chunk_hook_error(
        {"litellm_logging_obj": logging_obj}, None, AsyncMock(return_value=None)
    )
    await logging_obj.async_failure_handler(exception=_blocked_by_a_streaming_guardrail(), traceback_exception="")
    await recorder.settled(failed=1)

    assert recorder.failed[0]["cache_hit"] is not True
    assert recorder.failed[0]["response_cost"] == pytest.approx(_chat_round_cost(_CHAT_ROUND_TWO))


_FLAT_CLIENT_TOOL_WITH_ITS_SCHEMA_AS_TEXT: Final = MappingProxyType(
    {"type": "function", "name": "lookup", "parameters": '{"type": "object"}'}
)


@pytest.mark.asyncio
async def test_stream_auto_execute_refused_during_a_follow_up_bills_its_partial_answer_without_the_tool_whose_schema_is_text(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    recorder: Final = await _ended_by_a_proxy_stream_hook(
        respx_mock,
        monkeypatch,
        _RejectsTheStreamAfter(_answers_ping),
        "rejected by a stream hook",
        client_tools=(_FLAT_CLIENT_TOOL_WITH_ITS_SCHEMA_AS_TEXT,),
    )

    follow_up_request: Final = json.loads(respx_mock.calls[1].request.content)
    assert recorder.logged == ()
    assert len(recorder.failed) == 1
    _assert_bills_round_one_and_a_partial_answer_prompted_with(
        recorder.failed[0],
        litellm.token_counter(
            model="gpt-5.6",
            messages=follow_up_request["messages"],
            tools=[tool for tool in follow_up_request["tools"] if tool != _FLAT_CLIENT_TOOL_WITH_ITS_SCHEMA_AS_TEXT],
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ends_the_answer, error", _ANSWER_ENDINGS)
async def test_stream_auto_execute_blocked_during_the_follow_up_as_the_client_hangs_up_bills_both_rounds_on_one_failure(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    ends_the_answer: Callable[[asyncio.Event, Exception], _ReportsFailures],
    error: Callable[[], Exception],
):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing, create_response

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    router: Final = _chat_rounds_router()
    monkeypatch.setattr(proxy_server, "llm_router", router)
    hung_up: Final = asyncio.Event()
    raised: Final = error()
    hook: Final = ends_the_answer(hung_up, raised)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-blocked-as-it-hangs-up", stream=True)

    with _echo_tool_served():
        stream: Final = await router.acompletion(
            model="mcp-chat-rounds",
            messages=[{"role": "user", "content": "Call echo with PING"}],
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            stream=True,
            stream_options={"include_usage": True},
            litellm_logging_obj=logging_obj,
        )
        ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
            response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
        )
        served: Final = await create_response(
            proxy_server.async_data_generator(
                response=stream,
                user_api_key_dict=UserAPIKeyAuth(request_route="/chat/completions"),
                request_data={"litellm_logging_obj": logging_obj, "model": "mcp-chat-rounds", "metadata": {}},
            ),
            "text/event-stream",
            {},
        )
        assert isinstance(served, StreamingResponse)
        await _serve_until_the_client_hangs_up(served, hung_up)
        await recorder.settled(failed=1)
        reports: Final = await hook.reported()

    assert (recorder.logged, len(recorder.failed), reports) == ((), 1, (raised,))
    _assert_bills_round_one_and_the_partial_answer(recorder.failed[0], respx_mock)


@pytest.mark.asyncio
@pytest.mark.parametrize("hangs_up", (False, True), ids=("reads-on", "hangs-up"))
async def test_stream_auto_execute_refused_after_its_usage_chunk_keeps_its_success_row_and_reports_the_failure(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, hangs_up: bool
):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_request_processing import create_response

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    router: Final = _chat_rounds_router()
    monkeypatch.setattr(proxy_server, "llm_router", router)
    refused: Final = asyncio.Event()
    raised: Final = _refused_by_a_stream_hook()
    hook: Final = _EndsTheStreamFromItsIteratorHook(refused, raised, _carries_usage)
    monkeypatch.setattr(litellm, "callbacks", [hook])
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-refused-after-usage", stream=True)

    with _echo_tool_served():
        stream: Final = await router.acompletion(
            model="mcp-chat-rounds",
            messages=[{"role": "user", "content": "Call echo with PING"}],
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            stream=True,
            stream_options={"include_usage": True},
            litellm_logging_obj=logging_obj,
        )
        served: Final = await create_response(
            proxy_server.async_data_generator(
                response=stream,
                user_api_key_dict=UserAPIKeyAuth(request_route="/chat/completions"),
                request_data={"litellm_logging_obj": logging_obj, "model": "mcp-chat-rounds", "metadata": {}},
            ),
            "text/event-stream",
            {},
        )
        assert isinstance(served, StreamingResponse)
        await _serve_until_the_client_hangs_up(served, refused if hangs_up else asyncio.Event())
        await recorder.settled(logged=1, failed=1)
        reports: Final = await hook.reported()

    charged_once: Final = _chat_round_cost(_CHAT_ROUND_ONE) + _chat_round_cost(_CHAT_ROUND_TWO) - _FIXED_MARGIN
    assert (len(recorder.logged), len(recorder.failed), reports) == (1, 1, (raised,))
    assert (recorder.logged[0]["prompt_tokens"], recorder.logged[0]["completion_tokens"]) == (71 + 149, 19 + 5)
    assert recorder.logged[0]["response_cost"] == pytest.approx(charged_once)
    assert recorder.failed[0]["response_cost"] == 0
    assert recorder.failed[0]["error_information"].get("error_class") == type(raised).__name__


class _HangsUpAsItReportsTheRefusal(_EndsTheStreamFromItsIteratorHook):
    def __init__(self, hung_up: asyncio.Event, served: asyncio.Event, error: Exception) -> None:
        super().__init__(asyncio.Event(), error, _carries_usage)
        self._hung_up: Final = hung_up
        self._served: Final = served

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: object,
        traceback_str: str | None = None,
    ) -> None:
        self._hung_up.set()
        await self._served.wait()
        await super().async_post_call_failure_hook(request_data, original_exception, user_api_key_dict, traceback_str)


def _refuses_after_its_usage_chunk(
    hang_up: str, hung_up: asyncio.Event, served: asyncio.Event, error: Exception
) -> _ReportsFailures:
    match hang_up:
        case "as-it-refuses":
            return _EndsTheStreamFromItsIteratorHook(hung_up, error, _carries_usage)
        case "as-it-reports":
            return _HangsUpAsItReportsTheRefusal(hung_up, served, error)
        case _:
            return _EndsTheStreamFromItsIteratorHook(asyncio.Event(), error, _carries_usage)


@pytest.mark.asyncio
@pytest.mark.parametrize("hang_up", ("never", "as-it-refuses", "as-it-reports"))
async def test_stream_auto_execute_refused_after_its_usage_chunk_counts_its_prompt_once_across_its_spend_rows(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, hang_up: str
):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_request_processing import create_response
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.utils import PrismaClient, ProxyLogging

    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    router: Final = _chat_rounds_router()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    monkeypatch.setattr(database, "spend_log_transactions", [])
    for name, value in (
        ("llm_router", router),
        ("proxy_logging_obj", proxy_logging),
        ("prisma_client", database),
        ("general_settings", {}),
    ):
        monkeypatch.setattr(proxy_server, name, value)
    hung_up: Final = asyncio.Event()
    served_to_the_end: Final = asyncio.Event()
    raised: Final = _refused_by_a_stream_hook()
    hook: Final = _refuses_after_its_usage_chunk(hang_up, hung_up, served_to_the_end, raised)
    spend_logger: Final = ProxyDBLogger()
    monkeypatch.setattr(litellm, "callbacks", [hook, spend_logger])
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(
        recorder, "mcp-chat-stream-refused-after-usage-rows", stream=True, success_loggers=(spend_logger,)
    )
    messages: Final = [{"role": "user", "content": "Call echo with PING"}]

    with _echo_tool_served():
        stream: Final = await router.acompletion(
            model="mcp-chat-rounds",
            messages=messages,
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            stream=True,
            stream_options={"include_usage": True},
            metadata={"user_api_key": "hashed-key"},
            litellm_logging_obj=logging_obj,
        )
        served: Final = await create_response(
            proxy_server.async_data_generator(
                response=stream,
                user_api_key_dict=UserAPIKeyAuth(
                    api_key="sk-refused-after-usage", token="hashed-key", request_route="/chat/completions"
                ),
                request_data={
                    "litellm_logging_obj": logging_obj,
                    "model": "mcp-chat-rounds",
                    "messages": messages,
                    "metadata": {},
                },
            ),
            "text/event-stream",
            {},
        )
        assert isinstance(served, StreamingResponse)
        await _serve_until_the_client_hangs_up(served, hung_up)
        served_to_the_end.set()
        await recorder.settled(logged=1, failed=1)
        reports: Final = await hook.reported()

    rows: Final = tuple(database.spend_log_transactions)
    success_rows: Final = tuple(row for row in rows if row["status"] == "success")
    failure_rows: Final = tuple(row for row in rows if row["status"] == "failure")
    assert (len(success_rows), len(failure_rows), reports) == (1, 1, (raised,))
    assert sum(row["prompt_tokens"] for row in rows) == success_rows[0]["prompt_tokens"] == 71 + 149
    assert json.loads(failure_rows[0]["metadata"])["error_information"]["error_class"] == type(raised).__name__
    assert recorder.failed[0]["error_information"].get("error_class") == type(raised).__name__


class _RefusesOnceTheFollowUpBreaks(_ReportsFailures):
    def __init__(self, broke: asyncio.Event, error: Exception) -> None:
        super().__init__(broke)
        self._broke: Final = broke
        self._error: Final = error

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: object,
        response: AsyncIterator[ModelResponseStream],
        request_data: Mapping[str, object],
    ) -> AsyncIterator[ModelResponseStream]:
        try:
            async for chunk in response:
                yield chunk
        except Exception:
            self._broke.set()
            raise self._error


@pytest.mark.asyncio
@pytest.mark.parametrize("hangs_up", (False, True), ids=("reads-on", "hangs-up"))
async def test_stream_auto_execute_whose_follow_up_breaks_and_is_refused_bills_each_round_once(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, hangs_up: bool
):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_request_processing import create_response
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.utils import PrismaClient, ProxyLogging

    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _cut_once_the_answer_starts()))
    router: Final = _chat_rounds_router()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    monkeypatch.setattr(database, "spend_log_transactions", [])
    for name, value in (
        ("llm_router", router),
        ("proxy_logging_obj", proxy_logging),
        ("prisma_client", database),
        ("general_settings", {}),
    ):
        monkeypatch.setattr(proxy_server, name, value)
    broke: Final = asyncio.Event()
    raised: Final = _refused_by_a_stream_hook()
    hook: Final = _RefusesOnceTheFollowUpBreaks(broke, raised)
    spend_logger: Final = ProxyDBLogger()
    monkeypatch.setattr(litellm, "callbacks", [hook, spend_logger])
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(
        recorder, "mcp-chat-stream-follow-up-broken-and-refused", stream=True, success_loggers=(spend_logger,)
    )
    messages: Final = [{"role": "user", "content": "Call echo with PING"}]

    with _echo_tool_served():
        stream: Final = await router.acompletion(
            model="mcp-chat-rounds",
            messages=messages,
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            stream=True,
            stream_options={"include_usage": True},
            metadata={"user_api_key": "hashed-key"},
            litellm_logging_obj=logging_obj,
        )
        served: Final = await create_response(
            proxy_server.async_data_generator(
                response=stream,
                user_api_key_dict=UserAPIKeyAuth(
                    api_key="sk-follow-up-broken", token="hashed-key", request_route="/chat/completions"
                ),
                request_data={
                    "litellm_logging_obj": logging_obj,
                    "model": "mcp-chat-rounds",
                    "messages": messages,
                    "metadata": {},
                },
            ),
            "text/event-stream",
            {},
        )
        assert isinstance(served, StreamingResponse)
        await _serve_until_the_client_hangs_up(served, broke if hangs_up else asyncio.Event())
        await recorder.settled(logged=1, failed=1)
        reports: Final = await hook.reported()

    rows: Final = tuple(database.spend_log_transactions)
    success_rows: Final = [row for row in rows if row["status"] == "success"]
    assert [(row["status"], row["prompt_tokens"], row["completion_tokens"]) for row in success_rows] == [
        ("success", 71, 19)
    ]
    (failure_row,) = tuple(row for row in rows if row["status"] == "failure")
    assert failure_row["prompt_tokens"] == _prompt_tokens_the_follow_up_sent(respx_mock)
    assert failure_row["completion_tokens"] > 0
    assert json.loads(failure_row["metadata"])["error_information"]["error_class"] == type(raised).__name__
    assert [row["id"] for row in recorder.logged] == [_CHAT_ROUND_ONE["id"]]
    assert reports == (raised,)


class _PassesTheStreamOn(_ReportsFailures):
    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: object,
        response: AsyncIterator[ModelResponseStream],
        request_data: Mapping[str, object],
    ) -> AsyncIterator[ModelResponseStream]:
        async for chunk in response:
            yield chunk


def _context_window_exceeded() -> Response:
    return Response(400, content=json.dumps(_CONTEXT_WINDOW_ERROR, default=dict))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failed_follow_up, provider_answered",
    ((_context_window_exceeded, False), (_cut_once_the_answer_starts, True)),
    ids=("fails-to-open", "breaks-mid-answer"),
)
async def test_stream_auto_execute_whose_follow_up_fails_bills_round_one_on_its_success_row_alone(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    failed_follow_up: Callable[[], Response],
    provider_answered: bool,
):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
    from litellm.proxy.utils import PrismaClient, ProxyLogging

    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), failed_follow_up()))
    router: Final = _chat_rounds_router()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=UserApiKeyCache())
    database: Final = PrismaClient(database_url="postgresql://unused", proxy_logging_obj=proxy_logging)
    monkeypatch.setattr(database, "spend_log_transactions", [])
    for name, value in (
        ("llm_router", router),
        ("proxy_logging_obj", proxy_logging),
        ("prisma_client", database),
        ("general_settings", {}),
    ):
        monkeypatch.setattr(proxy_server, name, value)
    hook: Final = _PassesTheStreamOn(asyncio.Event())
    spend_logger: Final = ProxyDBLogger()
    monkeypatch.setattr(litellm, "callbacks", [hook, spend_logger])
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(
        recorder, "mcp-chat-stream-follow-up-fails", stream=True, success_loggers=(spend_logger,)
    )
    messages: Final = [{"role": "user", "content": "Call echo with PING"}]

    with _echo_tool_served():
        stream: Final = await router.acompletion(
            model="mcp-chat-rounds",
            messages=messages,
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            stream=True,
            stream_options={"include_usage": True},
            metadata={"user_api_key": "hashed-key"},
            litellm_logging_obj=logging_obj,
        )
        frames: Final = [
            frame
            async for frame in proxy_server.async_data_generator(
                response=stream,
                user_api_key_dict=UserAPIKeyAuth(
                    api_key="sk-follow-up-fails", token="hashed-key", request_route="/chat/completions"
                ),
                request_data={
                    "litellm_logging_obj": logging_obj,
                    "model": "mcp-chat-rounds",
                    "messages": messages,
                    "metadata": {},
                },
            )
        ]
        await recorder.settled(logged=1, failed=1)
        reports: Final = await hook.reported()

    assert len(reports) == 1 and any(str(reports[0]) in str(frame) for frame in frames)
    rows: Final = tuple(database.spend_log_transactions)
    (success_row,) = tuple(row for row in rows if row["status"] == "success")
    (failure_row,) = tuple(row for row in rows if row["status"] == "failure")
    assert (success_row["prompt_tokens"], success_row["completion_tokens"]) == (71, 19)
    assert success_row["spend"] == pytest.approx(_chat_round_cost(_CHAT_ROUND_ONE))
    partial_answer: Final = (_prompt_tokens_the_follow_up_sent(respx_mock), failure_row["completion_tokens"])
    assert failure_row["spend"] == pytest.approx(_priced_on_gpt_5_6(*partial_answer) if provider_answered else 0.0)


async def _stop_reading_once_the_proxy_sent(served: AsyncIterator[object], content: str) -> None:
    async for frame in served:
        if _streams_content(frame, content):
            return
    pytest.fail(f"the proxy never sent {content!r}")


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred_for_a_post_call_guardrail", [False, True])
async def test_stream_auto_execute_routed_through_the_proxy_bills_the_partial_answer_when_hung_up_between_reads(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, deferred_for_a_post_call_guardrail: bool
):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    router: Final = _chat_rounds_router()
    monkeypatch.setattr(proxy_server, "llm_router", router)
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-routed-hang-up-between-reads", stream=True)

    with _echo_tool_served():
        stream: Final = await router.acompletion(
            model="mcp-chat-rounds",
            messages=[{"role": "user", "content": "Call echo with PING"}],
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            stream=True,
            stream_options={"include_usage": True},
            litellm_logging_obj=logging_obj,
        )
        if deferred_for_a_post_call_guardrail:
            ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
                response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
            )
        served: Final = proxy_server.async_data_generator(
            response=stream,
            user_api_key_dict=UserAPIKeyAuth(),
            request_data={"litellm_logging_obj": logging_obj, "model": "mcp-chat-rounds", "metadata": {}},
        )
        await _stop_reading_once_the_proxy_sent(served, "PING")
        await served.aclose()
    await recorder.settled(logged=1)

    _assert_one_row_bills_round_one_and_the_partial_answer(recorder, respx_mock)


_LONGEST_WAIT_FOR_THE_LOOP_TO_MOVE_SECONDS: Final = 10


class _CountsTheToolResultWhileTheLoopRuns:
    def __init__(self, loop: asyncio.AbstractEventLoop, count: Callable[..., int]) -> None:
        self._loop: Final = loop
        self._count: Final = count
        self._counting: Final = asyncio.Event()
        self._loop_moved: Final = threading.Event()
        self.loop_moved_while_counting: tuple[bool, ...] = ()

    def __call__(self, model: str | None = None, messages: list[object] | None = None, **kwargs: object) -> int:
        if any(isinstance(message, Mapping) and message.get("role") == "tool" for message in messages or ()):
            self._loop.call_soon_threadsafe(self._counting.set)
            moved: Final = self._loop_moved.wait(timeout=_LONGEST_WAIT_FOR_THE_LOOP_TO_MOVE_SECONDS)
            self.loop_moved_while_counting = (*self.loop_moved_while_counting, moved)
        return self._count(model=model, messages=messages, **kwargs)

    async def keep_the_loop_moving(self) -> None:
        await self._counting.wait()
        self._loop_moved.set()


@contextmanager
def _partial_count_watched(monkeypatch: pytest.MonkeyPatch) -> Iterator[_CountsTheToolResultWhileTheLoopRuns]:
    from litellm.litellm_core_utils import streaming_chunk_builder_utils

    counter: Final = _CountsTheToolResultWhileTheLoopRuns(
        asyncio.get_running_loop(), streaming_chunk_builder_utils.token_counter
    )
    monkeypatch.setattr(streaming_chunk_builder_utils, "token_counter", counter)
    other_task: Final = asyncio.create_task(counter.keep_the_loop_moving())
    try:
        yield counter
    finally:
        other_task.cancel()


class _StallsAfterTheAnswerStarts(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.stalled: Final = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield _sse(_chat_stream_events(_CHAT_ROUND_TWO)[:1])
        self.stalled.set()
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_stream_auto_execute_cancelled_mid_answer_counts_the_partial_off_the_loop_and_bills_it_once(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    answer: Final = _StallsAfterTheAnswerStarts()
    _serve_chat_rounds(
        respx_mock,
        monkeypatch,
        (_streamed(_CHAT_ROUND_ONE), Response(200, stream=answer, headers={"content-type": "text/event-stream"})),
    )
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-cancelled-off-the-loop", stream=True)

    with _echo_tool_served(), _partial_count_watched(monkeypatch) as counter:
        stream: Final = await _open_chat_echo_stream(logging_obj)
        reading: Final = asyncio.create_task(_read_all(stream))
        await asyncio.wait_for(answer.stalled.wait(), timeout=10)
        reading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reading
        await stream.aclose()
        await recorder.settled(logged=1)

    assert counter.loop_moved_while_counting == (True,)
    _assert_one_row_bills_round_one_and_the_partial_answer(recorder, respx_mock)


@pytest.mark.asyncio
async def test_stream_auto_execute_routed_through_the_proxy_and_closed_between_reads_counts_the_partial_off_the_loop(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    router: Final = _chat_rounds_router()
    monkeypatch.setattr(proxy_server, "llm_router", router)
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-routed-closed-off-the-loop", stream=True)

    with _echo_tool_served(), _partial_count_watched(monkeypatch) as counter:
        stream: Final = await router.acompletion(
            model="mcp-chat-rounds",
            messages=[{"role": "user", "content": "Call echo with PING"}],
            tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
            stream=True,
            stream_options={"include_usage": True},
            litellm_logging_obj=logging_obj,
        )
        served: Final = proxy_server.async_data_generator(
            response=stream,
            user_api_key_dict=UserAPIKeyAuth(),
            request_data={"litellm_logging_obj": logging_obj, "model": "mcp-chat-rounds", "metadata": {}},
        )
        await _stop_reading_once_the_proxy_sent(served, "PING")
        await served.aclose()
        await recorder.settled(logged=1)

    assert counter.loop_moved_while_counting == (True,)
    _assert_one_row_bills_round_one_and_the_partial_answer(recorder, respx_mock)


class _StallsBeforeTheAnswerStarts(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.opened: Final = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b": the answer has not started\n\n"
        self.opened.set()
        await asyncio.Event().wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred_for_a_post_call_guardrail", [False, True])
async def test_stream_auto_execute_hung_up_before_the_answer_starts_bills_round_one_alone_on_one_row(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, deferred_for_a_post_call_guardrail: bool
):
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    answer: Final = _StallsBeforeTheAnswerStarts()
    _serve_chat_rounds(
        respx_mock,
        monkeypatch,
        (_streamed(_CHAT_ROUND_ONE), Response(200, stream=answer, headers={"content-type": "text/event-stream"})),
    )
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-hung-up-before-answer", stream=True)

    with _echo_tool_served():
        stream: Final = await _open_chat_echo_stream(logging_obj)
        if deferred_for_a_post_call_guardrail:
            ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
                response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
            )
        reading: Final = asyncio.create_task(_read_all(stream))
        await asyncio.wait_for(answer.opened.wait(), timeout=10)
        reading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reading
        await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
            request=None, request_data={"litellm_logging_obj": logging_obj}, response=stream, client_disconnected=True
        )
    await recorder.settled(logged=1)

    _assert_one_row_bills_round_one(recorder.logged)
    assert recorder.failed == ()


async def _read_through_the_usage_chunk(
    chunks: AsyncIterator[ModelResponseStream], read: tuple[ModelResponseStream, ...] = ()
) -> tuple[ModelResponseStream, ...]:
    chunk: Final = await anext(chunks)
    if isinstance(getattr(chunk, "usage", None), Usage):
        return (*read, chunk)
    return await _read_through_the_usage_chunk(chunks, (*read, chunk))


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred_for_a_post_call_guardrail", [False, True])
async def test_stream_auto_execute_hung_up_after_its_whole_answer_bills_both_rounds_once(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, deferred_for_a_post_call_guardrail: bool
):
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    monkeypatch.setattr(litellm, "cost_margin_config", {"openai": {"fixed_amount": _FIXED_MARGIN}})
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-hung-up-after-answer", stream=True)

    with _echo_tool_served():
        stream: Final = await _open_chat_echo_stream(logging_obj)
        if deferred_for_a_post_call_guardrail:
            ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
                response=stream, route_type="acompletion", user_api_key_dict=MagicMock(), logging_obj=logging_obj
            )
        chunks: Final = await _read_through_the_usage_chunk(aiter(stream))
        await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
            request=None, request_data={"litellm_logging_obj": logging_obj}, response=stream, client_disconnected=True
        )
    await recorder.settled(logged=1)

    _assert_one_stream_row_bills_both_rounds_once(recorder.logged, chunks)
    assert recorder.failed == ()


@pytest.mark.asyncio
async def test_stream_auto_execute_bridged_to_messages_bills_round_one_when_its_follow_up_breaks(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _cut_once_the_answer_starts()))
    recorder: Final = _ChatRoundRecorder()
    logging_obj: Final = _chat_rounds_logging_obj(recorder, "mcp-chat-stream-bridged-to-messages", stream=True)

    async def bridged(stream: CustomStreamWrapper) -> AsyncIterator[ModelResponseStream]:
        async for chunk in stream:
            yield chunk

    with _echo_tool_served():
        relayed: Final = bridged(await _open_chat_echo_stream(logging_obj))
        ProxyBaseLLMRequestProcessing(data={})._arm_deferred_stream_dispatch(
            response=relayed, route_type="anthropic_messages", user_api_key_dict=MagicMock(), logging_obj=logging_obj
        )
        with pytest.raises(litellm.ServiceUnavailableError):
            _ = [chunk async for chunk in relayed]
    await recorder.settled(logged=1, failed=1)

    _assert_one_row_bills_round_one(recorder.logged)


def _read_synchronously_until_the_follow_up_answers(
    logging_obj: Logging, loop: asyncio.AbstractEventLoop, before_dropping: Callable[[], None] = lambda: None
) -> None:
    stream: Final = loop.run_until_complete(_open_chat_echo_stream(logging_obj))
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content == "PING":
            before_dropping()
            return
    pytest.fail("the stream never sent 'PING'")


_CHAT_STREAM_BILLING_NAMES: Final = ("MCPStreamingIterator", "ChatStreamRoundBilling", "_log_success")


def _names_chat_stream_billing(text: str) -> bool:
    return any(name in text for name in _CHAT_STREAM_BILLING_NAMES)


class _UnraisableRecorder:
    def __init__(self) -> None:
        self.raised: tuple[str, ...] = ()

    def __call__(self, unraisable: "sys.UnraisableHookArgs") -> None:
        self.raised = (*self.raised, f"{unraisable.object!r}: {unraisable.exc_value!r}")


def test_stream_auto_execute_read_synchronously_and_dropped_mid_answer_bills_the_finished_first_round(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    recorder: Final = _ChatRoundRecorder()
    unraisable: Final = _UnraisableRecorder()
    loop: Final = asyncio.new_event_loop()
    gc.collect()
    monkeypatch.setattr(sys, "unraisablehook", unraisable)
    asyncio.set_event_loop(loop)

    try:
        with _echo_tool_served(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _read_synchronously_until_the_follow_up_answers(
                _chat_rounds_logging_obj(recorder, "mcp-chat-stream-sync-dropped", stream=True), loop
            )
            gc.collect()
            loop.run_until_complete(recorder.settled(logged=1))
    finally:
        asyncio.set_event_loop(None)
        loop.close()

    _assert_one_row_bills_round_one(recorder.logged)
    assert [raised for raised in unraisable.raised if _names_chat_stream_billing(raised)] == []
    assert [str(warning.message) for warning in caught if _names_chat_stream_billing(str(warning.message))] == []


def test_stream_auto_execute_read_synchronously_and_dropped_after_its_loop_closed_drops_without_errors(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE), _streamed(_CHAT_ROUND_TWO)))
    recorder: Final = _ChatRoundRecorder()
    unraisable: Final = _UnraisableRecorder()
    loop: Final = asyncio.new_event_loop()
    gc.collect()
    monkeypatch.setattr(sys, "unraisablehook", unraisable)
    asyncio.set_event_loop(loop)

    try:
        with _echo_tool_served(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _read_synchronously_until_the_follow_up_answers(
                _chat_rounds_logging_obj(recorder, "mcp-chat-stream-sync-dropped-after-close", stream=True),
                loop,
                before_dropping=loop.close,
            )
            gc.collect()
    finally:
        asyncio.set_event_loop(None)
        loop.close()

    assert [raised for raised in unraisable.raised if _names_chat_stream_billing(raised)] == []
    assert [str(warning.message) for warning in caught if _names_chat_stream_billing(str(warning.message))] == []


_MCP_ECHO_TOOL: Final = MCPTool.model_validate(
    {"name": "echo", "inputSchema": {"type": "object", "properties": {"value": {"type": "string"}}}},
    by_name=False,
)
_FLAT_ALLOWED_ECHO: Final = {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "echo"}]}


_ALLOWED_ONLY_ANOTHER_TOOL: Final = {
    "type": "allowed_tools",
    "mode": "auto",
    "tools": [{"type": "function", "name": "another_tool"}],
}


_DEMO_MCP_SERVER: Final = MCPServer(
    server_id="demo",
    name="demo",
    server_name="demo",
    transport="http",
    url="https://demo.example/mcp",
    auth_type="none",
)


def _demo_server_named(name: str) -> MCPServer | None:
    return _DEMO_MCP_SERVER if name.lower() == "demo" else None


def _served_by_a_recording_mcp_server(
    monkeypatch: pytest.MonkeyPatch,
    call_tool: AsyncMock,
    listed: MCPTool = _MCP_ECHO_TOOL,
    catalog: SimpleNamespace = SimpleNamespace(operation=nullcontext),
) -> None:
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.server._get_tools_from_mcp_servers",
        AsyncMock(return_value=AggregateToolListing(tools=[listed], outcomes={})),
    )
    monkeypatch.setitem(
        sys.modules, "litellm.proxy.proxy_server", SimpleNamespace(proxy_logging_obj=None, prisma_client=None)
    )
    monkeypatch.setattr(
        "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
        SimpleNamespace(
            catalog=catalog,
            get_registry=MagicMock(return_value={}),
            call_tool=call_tool,
            guardrails_for_tool_call=MagicMock(return_value=()),
            get_mcp_server_from_tool_name=MagicMock(return_value=None),
            get_mcp_server_by_name=MagicMock(side_effect=_demo_server_named),
            get_allowed_mcp_servers=AsyncMock(return_value=[_DEMO_MCP_SERVER.server_id]),
            get_mcp_servers_from_ids=MagicMock(return_value=[_DEMO_MCP_SERVER]),
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_an_mcp_tool_the_choice_excludes_never_runs_when_the_model_ignored_the_choice(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(_CHAT_ROUND_ONE) if stream else _ok(_CHAT_ROUND_ONE),))
    call_tool: Final = AsyncMock()
    _served_by_a_recording_mcp_server(monkeypatch, call_tool)

    response: Final = await litellm.acompletion(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "Call echo with PING"}],
        tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
        tool_choice=_ALLOWED_ONLY_ANOTHER_TOOL,
        api_key="sk-mcp-chat-rounds",
        api_base="https://mcp-chat-rounds.example.com/v1",
        stream=stream,
    )
    chunks: Final = await _read_all(response) if stream else ()

    handed_back: Final = (
        tuple(call.function.name for chunk in chunks for call in chunk.choices[0].delta.tool_calls or ())
        if stream
        else tuple(call.function.name for call in response.choices[0].message.tool_calls)
    )
    assert handed_back == ("echo",)
    call_tool.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_required_choice_asks_the_follow_up_in_auto_mode_for_the_same_tools_once_its_mcp_call_ran(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    rounds: Final = (_CHAT_ROUND_ONE, _CHAT_ROUND_TWO)
    _serve_chat_rounds(respx_mock, monkeypatch, tuple(_streamed(body) if stream else _ok(body) for body in rounds))
    call_tool: Final = AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="PING")]))
    _served_by_a_recording_mcp_server(monkeypatch, call_tool)

    response: Final = await litellm.acompletion(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "Call echo with PING"}],
        tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
        tool_choice={"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "echo"}]},
        api_key="sk-mcp-chat-rounds",
        api_base="https://mcp-chat-rounds.example.com/v1",
        stream=stream,
    )
    if stream:
        await _read_all(response)

    first, follow_up = (json.loads(call.request.content)["tool_choice"] for call in respx_mock.calls)
    assert call_tool.await_count == 1
    assert first["allowed_tools"]["mode"] == "required"
    assert follow_up == {**first, "allowed_tools": {**first["allowed_tools"], "mode": "auto"}}


def _anthropic_call_to_echo(name: str = "echo") -> Response:
    return Response(
        200,
        json={
            "id": "msg_echo",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "tool_use", "id": "toolu_echo", "name": name, "input": {"value": "PING"}}],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    )


def _anthropic_answer() -> Response:
    return Response(
        200,
        json={
            "id": "msg_answer",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5",
            "content": [{"type": "text", "text": "PING back"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
    )


_WHOLE_DEMO_SERVER: Final = {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "server_label": "demo"}]}
_WHOLE_OTHER_SERVER: Final = {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "server_label": "other"}]}


async def _call_echo_on_anthropic_under_drop_params(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    rounds: Sequence[Response],
    tool_choice: object,
    server_url: str = "litellm_proxy/mcp/demo",
) -> tuple[ModelResponse, respx.Route]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    litellm.in_memory_llm_clients_cache.flush_cache()
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(side_effect=list(rounds))
    response: Final = await litellm.acompletion(
        model="anthropic/claude-haiku-4-5",
        messages=[{"role": "user", "content": "Call echo with PING"}],
        tools=[{"type": "mcp", "server_label": "demo", "server_url": server_url, "require_approval": "never"}],
        tool_choice=tool_choice,
        drop_params=True,
        api_key="sk-ant-fake",
    )
    return response, route


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_choice", [_ALLOWED_ONLY_ANOTHER_TOOL, _WHOLE_OTHER_SERVER])
async def test_a_dropped_choice_hands_back_an_mcp_call_it_excludes(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tool_choice: object
):
    call_tool: Final = AsyncMock()
    _served_by_a_recording_mcp_server(monkeypatch, call_tool)

    response, route = await _call_echo_on_anthropic_under_drop_params(
        respx_mock, monkeypatch, (_anthropic_call_to_echo(),), tool_choice
    )

    call_tool.assert_not_awaited()
    assert "tool_choice" not in json.loads(route.calls[0].request.content)
    assert [call.function.name for call in response.choices[0].message.tool_calls] == ["echo"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_choice", "server_url"),
    [
        (_FLAT_ALLOWED_ECHO, "litellm_proxy/mcp/demo"),
        (_WHOLE_DEMO_SERVER, "litellm_proxy/mcp/demo"),
        (_WHOLE_DEMO_SERVER, "litellm_proxy"),
    ],
)
async def test_a_dropped_choice_still_runs_an_mcp_call_it_lists(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tool_choice: object, server_url: str
):
    call_tool: Final = AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="PING")]))
    _served_by_a_recording_mcp_server(monkeypatch, call_tool)

    response, _route = await _call_echo_on_anthropic_under_drop_params(
        respx_mock, monkeypatch, (_anthropic_call_to_echo(), _anthropic_answer()), tool_choice, server_url
    )

    assert call_tool.await_count == 1
    assert response.choices[0].message.content == "PING back"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "allowed_tools", "mode": "auto", "tools": []},
        {"type": "allowed_tools", "mode": "auto", "tools": [{"type": "mcp", "name": ["echo"]}]},
    ],
)
async def test_a_malformed_choice_under_drop_params_runs_an_mcp_call_as_if_never_sent(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, tool_choice: object
):
    call_tool: Final = AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="PING")]))
    _served_by_a_recording_mcp_server(monkeypatch, call_tool)

    response, route = await _call_echo_on_anthropic_under_drop_params(
        respx_mock, monkeypatch, (_anthropic_call_to_echo(), _anthropic_answer()), tool_choice
    )

    assert call_tool.await_count == 1
    assert response.choices[0].message.content == "PING back"
    assert all("tool_choice" not in json.loads(call.request.content) for call in route.calls)


_DEMO_ECHO_TOOL: Final = MCPTool.model_validate(
    {"name": "demo-echo", "inputSchema": {"type": "object", "properties": {"value": {"type": "string"}}}},
    by_name=False,
)
_DEMO_IN_AN_ACCESS_GROUP: Final = _DEMO_MCP_SERVER.model_copy(update={"access_groups": ["demo_group"]})


def _choice_of(*tools: Mapping[str, object]) -> Mapping[str, object]:
    return {"type": "allowed_tools", "mode": "auto", "tools": list(tools)}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_choice", "server_url", "listed"),
    [
        (_choice_of({"type": "mcp", "server_label": "demo", "name": "echo"}), "litellm_proxy/mcp/demo", _DEMO_ECHO_TOOL),
        (
            _choice_of({"type": "mcp", "server_label": "demo", "name": "demo-echo"}),
            "litellm_proxy/mcp/demo",
            _DEMO_ECHO_TOOL,
        ),
        (_WHOLE_DEMO_SERVER, "litellm_proxy/mcp/DEMO", _MCP_ECHO_TOOL),
        (_WHOLE_DEMO_SERVER, "litellm_proxy/mcp/demo_group", _MCP_ECHO_TOOL),
    ],
)
async def test_an_mcp_entry_allows_the_tool_the_gateway_resolves_for_its_label_and_name(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    tool_choice: object,
    server_url: str,
    listed: MCPTool,
):
    call_tool: Final = AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="PING")]))
    _served_by_a_recording_mcp_server(
        monkeypatch,
        call_tool,
        listed,
        SimpleNamespace(
            operation=nullcontext,
            current=lambda: SimpleNamespace(servers={_DEMO_MCP_SERVER.server_id: _DEMO_IN_AN_ACCESS_GROUP}),
        ),
    )

    response, _route = await _call_echo_on_anthropic_under_drop_params(
        respx_mock, monkeypatch, (_anthropic_call_to_echo(listed.name), _anthropic_answer()), tool_choice, server_url
    )

    assert call_tool.await_count == 1
    assert response.choices[0].message.content == "PING back"


@pytest.mark.asyncio
async def test_a_named_mcp_entry_allows_no_other_tool_on_its_server(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    call_tool: Final = AsyncMock()
    _served_by_a_recording_mcp_server(monkeypatch, call_tool, _DEMO_ECHO_TOOL)

    response, _route = await _call_echo_on_anthropic_under_drop_params(
        respx_mock,
        monkeypatch,
        (_anthropic_call_to_echo("demo-echo"),),
        _choice_of({"type": "mcp", "server_label": "demo", "name": "reverse"}),
    )

    call_tool.assert_not_awaited()
    assert [call.function.name for call in response.choices[0].message.tool_calls] == ["demo-echo"]


async def _call_echo_on_openai_with_the_demo_server(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, rounds: Sequence[Response], tool_choice: object
) -> tuple[object, ...]:
    _serve_chat_rounds(respx_mock, monkeypatch, rounds)
    await litellm.acompletion(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "Call echo with PING"}],
        tools=[
            {
                "type": "mcp",
                "server_label": "demo",
                "server_url": "litellm_proxy/mcp/demo",
                "require_approval": "never",
            },
            {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}},
        ],
        tool_choice=tool_choice,
        api_key="sk-mcp-chat-rounds",
        api_base="https://mcp-chat-rounds.example.com/v1",
    )
    return tuple(json.loads(call.request.content).get("tool_choice") for call in respx_mock.calls)


@pytest.mark.asyncio
async def test_the_provider_gets_the_converted_function_in_place_of_a_gateway_mcp_entry(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    call_tool: Final = AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="PING")]))
    _served_by_a_recording_mcp_server(monkeypatch, call_tool)

    sent: Final = await _call_echo_on_openai_with_the_demo_server(
        respx_mock,
        monkeypatch,
        (_ok(_CHAT_ROUND_ONE), _ok(_CHAT_ROUND_TWO)),
        _choice_of({"type": "mcp", "server_label": "demo"}, {"type": "function", "name": "get_time"}),
    )

    assert sent[0] == {
        "type": "allowed_tools",
        "allowed_tools": {
            "mode": "auto",
            "tools": [
                {"type": "function", "function": {"name": "get_time"}},
                {"type": "function", "function": {"name": "echo"}},
            ],
        },
    }
    assert call_tool.await_count == 1


@pytest.mark.asyncio
async def test_a_gateway_mcp_entry_that_allows_no_converted_tool_sends_none_and_runs_nothing(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    call_tool: Final = AsyncMock()
    _served_by_a_recording_mcp_server(monkeypatch, call_tool)

    sent: Final = await _call_echo_on_openai_with_the_demo_server(
        respx_mock,
        monkeypatch,
        (_ok(_CHAT_ROUND_ONE),),
        _choice_of({"type": "mcp", "server_label": "demo", "name": "reverse"}),
    )

    assert sent == ("none",)
    call_tool.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_mcp_choice_forcing_a_gateway_server_answers_400_instead_of_reaching_the_model(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
):
    call_tool: Final = AsyncMock()
    _served_by_a_recording_mcp_server(monkeypatch, call_tool)

    with pytest.raises(litellm.BadRequestError) as exc:
        await _call_echo_on_openai_with_the_demo_server(
            respx_mock, monkeypatch, (_ok(_CHAT_ROUND_TWO),), {"type": "mcp", "server_label": "demo"}
        )

    assert exc.value.status_code == 400
    assert "cannot force `demo`, which runs on the LiteLLM MCP gateway" in exc.value.message
    assert not respx_mock.calls
    call_tool.assert_not_awaited()


def _chat_round_one_ending(finish_reason: str, *arguments: str) -> Mapping[str, object]:
    calls: Final = tuple(
        MappingProxyType(
            {
                "id": f"call_echo_{index}",
                "type": "function",
                "function": MappingProxyType({"name": "echo", "arguments": each}),
            }
        )
        for index, each in enumerate(arguments)
    )
    return MappingProxyType(
        {
            **_CHAT_ROUND_ONE,
            "choices": (
                MappingProxyType(
                    {
                        "index": 0,
                        "finish_reason": finish_reason,
                        "message": MappingProxyType({"role": "assistant", "content": None, "tool_calls": calls}),
                    }
                ),
            ),
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    ((_ECHO_ARGUMENTS[:-4],), (_ECHO_ARGUMENTS, _ECHO_ARGUMENTS[:-4])),
    ids=("cut call", "finished call then cut call"),
)
@pytest.mark.parametrize("finish_reason", ("length", "content_filter", "tool_calls"))
@pytest.mark.parametrize("stream", (True, False), ids=("stream", "unary"))
async def test_auto_execute_returns_a_tool_call_cut_off_mid_arguments_without_running_it(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
    finish_reason: str,
    arguments: tuple[str, ...],
):
    call_tool: Final = AsyncMock()
    _served_by_a_recording_mcp_server(monkeypatch, call_tool)
    cut_round: Final = _chat_round_one_ending(finish_reason, *arguments)
    _serve_chat_rounds(respx_mock, monkeypatch, (_streamed(cut_round) if stream else _ok(cut_round),))

    response: Final = await litellm.acompletion(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "Call echo with PING"}],
        tools=[
            {
                "type": "mcp",
                "server_label": "demo",
                "server_url": "litellm_proxy/mcp/demo",
                "require_approval": "never",
            }
        ],
        api_key="sk-mcp-chat-rounds",
        api_base="https://mcp-chat-rounds.example.com/v1",
        stream=stream,
    )
    answer: Final = (
        litellm.stream_chunk_builder(list(await _read_all(response)))
        if isinstance(response, CustomStreamWrapper)
        else response
    )

    assert isinstance(answer, ModelResponse)
    choice: Final = answer.choices[0]
    assert isinstance(choice, Choices)
    assert choice.finish_reason == finish_reason
    assert [call.function.arguments for call in choice.message.tool_calls or ()] == list(arguments)
    assert len(respx_mock.calls) == 1
    call_tool.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finish_reason", "arguments"),
    (("length", _ECHO_ARGUMENTS), ("content_filter", _ECHO_ARGUMENTS), ("tool_calls", "")),
    ids=("length", "content_filter", "tool_calls without arguments"),
)
@pytest.mark.parametrize("stream", (True, False), ids=("stream", "unary"))
async def test_auto_execute_runs_a_tool_call_finished_before_the_cut(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, stream: bool, finish_reason: str, arguments: str
):
    call_tool: Final = AsyncMock(return_value=CallToolResult(content=[TextContent(type="text", text="PING")]))
    _served_by_a_recording_mcp_server(monkeypatch, call_tool)
    rounds: Final = (_chat_round_one_ending(finish_reason, arguments), _CHAT_ROUND_TWO)
    _serve_chat_rounds(respx_mock, monkeypatch, tuple(_streamed(body) if stream else _ok(body) for body in rounds))

    response: Final = await litellm.acompletion(
        model="openai/gpt-5.6",
        messages=[{"role": "user", "content": "Call echo with PING"}],
        tools=[{"type": "mcp", "server_url": "litellm_proxy/mcp/demo", "require_approval": "never"}],
        api_key="sk-mcp-chat-rounds",
        api_base="https://mcp-chat-rounds.example.com/v1",
        stream=stream,
    )
    if stream:
        await _read_all(response)

    call_tool.assert_awaited_once()
    assert len(respx_mock.calls) == 2
