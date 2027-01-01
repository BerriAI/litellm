
import asyncio
import copy
import json
from collections.abc import Iterator, Mapping
from concurrent.futures import Future
from datetime import datetime
from itertools import chain
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.llms.openrouter.chat.transformation import (
    OpenRouterChatCompletionStreamingHandler,
    OpenrouterConfig,
    OpenRouterException,
)
from litellm.types.utils import Message, ModelResponse


class TestOpenRouterChatCompletionStreamingHandler:
    def test_chunk_parser_successful(self):
        handler = OpenRouterChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        # Test input chunk
        chunk = {
            "id": "test_id",
            "created": 1234567890,
            "model": "test_model",
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            "choices": [
                {"delta": {"content": "test content", "reasoning": "test reasoning"}}
            ],
        }

        # Parse chunk
        result = handler.chunk_parser(chunk)

        # Verify response
        assert result.id == "test_id"
        assert result.object == "chat.completion.chunk"
        assert result.created == 1234567890
        assert result.model == "test_model"
        assert result.usage.prompt_tokens == chunk["usage"]["prompt_tokens"]
        assert result.usage.completion_tokens == chunk["usage"]["completion_tokens"]
        assert result.usage.total_tokens == chunk["usage"]["total_tokens"]
        assert len(result.choices) == 1
        assert result.choices[0]["delta"]["reasoning_content"] == "test reasoning"

    def test_chunk_parser_error_response(self):
        handler = OpenRouterChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        # Test error chunk
        error_chunk = {
            "error": {
                "message": "test error",
                "code": 400,
                "metadata": {"key": "value"},
                "user_id": "test_user",
            }
        }

        # Verify error handling
        with pytest.raises(OpenRouterException) as exc_info:
            handler.chunk_parser(error_chunk)

        assert "Message: test error" in str(exc_info.value)
        assert exc_info.value.status_code == 400

    def test_chunk_parser_key_error(self):
        handler = OpenRouterChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=True
        )

        # Test invalid chunk missing required fields
        invalid_chunk = {"incomplete": "data"}

        # Verify KeyError handling
        with pytest.raises(OpenRouterException) as exc_info:
            handler.chunk_parser(invalid_chunk)

        assert "KeyError" in str(exc_info.value)
        assert exc_info.value.status_code == 400


def test_openrouter_extra_body_transformation():
    transformed_request = OpenrouterConfig().transform_request(
        model="openrouter/deepseek/deepseek-chat",
        messages=[{"role": "user", "content": "Hello, world!"}],
        optional_params={"extra_body": {"provider": {"order": ["DeepSeek"]}}},
        litellm_params={},
        headers={},
    )

    # https://github.com/BerriAI/litellm/issues/8425, validate its not contained in extra_body still
    assert transformed_request["provider"]["order"] == ["DeepSeek"]
    assert transformed_request["messages"] == [
        {"role": "user", "content": "Hello, world!"}
    ]


def test_openrouter_supported_params_include_reasoning_for_unmapped_model():
    supported_params = OpenrouterConfig().get_supported_openai_params(
        "openrouter/unmapped-model"
    )

    assert "reasoning_effort" in supported_params
    assert "thinking" in supported_params


def test_openrouter_cache_control_flag_removal():
    transformed_request = OpenrouterConfig().transform_request(
        model="openrouter/deepseek/deepseek-chat",
        messages=[
            {
                "role": "user",
                "content": "Hello, world!",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )
    assert transformed_request["messages"][0].get("cache_control") is None


def test_openrouter_transform_request_with_cache_control():
    """
    Test transform_request moves cache_control from message level to content blocks (string content).

    Input:
    {
        "role": "user",
        "content": "what are the key terms...",
        "cache_control": {"type": "ephemeral"}
    }

    Expected Output:
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "what are the key terms...",
                "cache_control": {"type": "ephemeral"}
            }
        ]
    }
    """
    import json

    config = OpenrouterConfig()

    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are an AI assistant tasked with analyzing legal documents.",
                },
                {
                    "type": "text",
                    "text": "Here is the full text of a complex legal agreement",
                },
            ],
        },
        {
            "role": "user",
            "content": "what are the key terms and conditions in this agreement?",
            "cache_control": {"type": "ephemeral"},
        },
    ]

    transformed_request = config.transform_request(
        model="openrouter/anthropic/claude-3-5-sonnet-20240620",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    print("\n=== Transformed Request ===")
    print(json.dumps(transformed_request, indent=4, default=str))

    assert "messages" in transformed_request
    assert len(transformed_request["messages"]) == 2

    user_message = transformed_request["messages"][1]
    assert user_message["role"] == "user"
    assert isinstance(user_message["content"], list)
    assert user_message["content"][0]["type"] == "text"
    assert user_message["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_openrouter_transform_request_with_cache_control_list_content():
    """
    Test transform_request moves cache_control only to the last content block when content is already a list.
    This prevents exceeding Anthropic's limit of 4 cache breakpoints.

    Input:
    {
        "role": "system",
        "content": [
            {"type": "text", "text": "You are a historian..."},
            {"type": "text", "text": "HUGE TEXT BODY"}
        ],
        "cache_control": {"type": "ephemeral"}
    }

    Expected Output:
    {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": "You are a historian..."
            },
            {
                "type": "text",
                "text": "HUGE TEXT BODY",
                "cache_control": {"type": "ephemeral"}
            }
        ]
    }
    """
    import json

    config = OpenrouterConfig()

    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a historian studying the fall of the Roman Empire.",
                },
                {"type": "text", "text": "HUGE TEXT BODY"},
            ],
            "cache_control": {"type": "ephemeral"},
        },
        {"role": "user", "content": "What triggered the collapse?"},
    ]

    transformed_request = config.transform_request(
        model="openrouter/anthropic/claude-3-5-sonnet-20240620",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    print("\n=== Transformed Request (List Content) ===")
    print(json.dumps(transformed_request, indent=4, default=str))

    assert "messages" in transformed_request
    assert len(transformed_request["messages"]) == 2

    system_message = transformed_request["messages"][0]
    assert system_message["role"] == "system"
    assert isinstance(system_message["content"], list)
    assert len(system_message["content"]) == 2
    # Only the last content block should have cache_control
    assert "cache_control" not in system_message["content"][0]
    assert system_message["content"][1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in system_message


def test_openrouter_transform_request_with_cache_control_gemini():
    """
    Test transform_request moves cache_control to content blocks for Gemini models.

    Input:
    {
        "role": "user",
        "content": "Analyze this data",
        "cache_control": {"type": "ephemeral"}
    }

    Expected Output:
    {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "Analyze this data",
                "cache_control": {"type": "ephemeral"}
            }
        ]
    }
    """
    import json

    config = OpenrouterConfig()

    messages = [
        {
            "role": "user",
            "content": "Analyze this data",
            "cache_control": {"type": "ephemeral"},
        }
    ]

    transformed_request = config.transform_request(
        model="openrouter/google/gemini-2.0-flash-exp:free",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    print("\n=== Transformed Request (Gemini) ===")
    print(json.dumps(transformed_request, indent=4, default=str))

    assert "messages" in transformed_request
    assert len(transformed_request["messages"]) == 1

    user_message = transformed_request["messages"][0]
    assert user_message["role"] == "user"
    assert isinstance(user_message["content"], list)
    assert user_message["content"][0]["type"] == "text"
    assert user_message["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_openrouter_transform_request_multiple_cache_controls():
    """
    Test that cache_control is only added to the last content block per message.
    This prevents exceeding Anthropic's limit of 4 cache breakpoints.

    When a message has 5 content blocks with cache_control at message level,
    only the 5th block should have cache_control, not all 5 blocks.
    """
    import json

    config = OpenrouterConfig()

    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "Block 1"},
                {"type": "text", "text": "Block 2"},
                {"type": "text", "text": "Block 3"},
                {"type": "text", "text": "Block 4"},
                {"type": "text", "text": "Block 5"},
            ],
            "cache_control": {"type": "ephemeral"},
        }
    ]

    transformed_request = config.transform_request(
        model="openrouter/anthropic/claude-3-5-sonnet-20240620",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    print("\n=== Transformed Request (Multiple Blocks) ===")
    print(json.dumps(transformed_request, indent=4, default=str))

    system_message = transformed_request["messages"][0]
    assert len(system_message["content"]) == 5

    # Only the last block should have cache_control
    for i in range(4):
        assert (
            "cache_control" not in system_message["content"][i]
        ), f"Block {i} should not have cache_control"

    assert system_message["content"][4]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in system_message


def test_openrouter_cost_tracking_non_streaming():
    """
    Test OpenRouter cost tracking for non-streaming completions.

    Verifies:
    1. Request includes usage.include=true to get cost data
    2. Response extracts cost from usage.cost and stores in _hidden_params
    """
    from unittest.mock import Mock, patch
    from litellm.types.utils import ModelResponse, Choices, Message, Usage

    config = OpenrouterConfig()

    # Test request adds usage parameter
    transformed_request = config.transform_request(
        model="openrouter/anthropic/claude-sonnet-4.5",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={},
        litellm_params={},
        headers={},
    )
    assert "usage" in transformed_request
    assert transformed_request["usage"] == {"include": True}

    # Test response extracts cost
    mock_response = Mock(spec=httpx.Response)
    mock_response.json.return_value = {
        "id": "gen-123",
        "model": "openrouter/anthropic/claude-sonnet-4.5",
        "choices": [
            {
                "message": {"role": "assistant", "content": "Hello!"},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
            "cost": 0.00015,
        },
    }
    mock_response.headers = {}

    model_response = ModelResponse(
        id="gen-123",
        choices=[
            Choices(
                finish_reason="stop",
                index=0,
                message=Message(content="Hello!", role="assistant"),
            )
        ],
        created=1234567890,
        model="openrouter/anthropic/claude-sonnet-4.5",
        object="chat.completion",
        usage=Usage(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )

    with patch.object(
        OpenAIGPTConfig, "transform_response", return_value=model_response
    ):
        result = config.transform_response(
            model="openrouter/anthropic/claude-sonnet-4.5",
            raw_response=mock_response,
            model_response=model_response,
            logging_obj=Mock(),
            request_data={},
            messages=[{"role": "user", "content": "Hello"}],
            optional_params={},
            litellm_params={},
            encoding=None,
        )

    assert hasattr(result, "_hidden_params")
    assert (
        "llm_provider-x-litellm-response-cost"
        in result._hidden_params["additional_headers"]
    )
    assert (
        result._hidden_params["additional_headers"][
            "llm_provider-x-litellm-response-cost"
        ]
        == 0.00015
    )



@pytest.mark.parametrize("cost", [float("nan"), float("inf")])
def test_openrouter_chat_leaves_a_non_finite_provider_cost_out_of_the_response_headers(cost: float) -> None:
    body: Final = {
        "id": "gen-123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "openai/gpt-5.6-luna",
        "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "index": 0}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11, "cost": cost},
    }

    result: Final = OpenrouterConfig().transform_response(
        model="openrouter/openai/gpt-5.6-luna",
        raw_response=httpx.Response(
            200, content=json.dumps(body).encode(), headers={"content-type": "application/json"}
        ),
        model_response=litellm.ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "Reply with ok"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert "llm_provider-x-litellm-response-cost" not in result._hidden_params.get("additional_headers", {})

def test_openrouter_cost_tracking_streaming():
    """
    Test OpenRouter cost tracking for streaming completions.

    Verifies:
    1. Request includes usage.include=true (same as non-streaming)
    2. Streaming chunks preserve usage/cost data in the final chunk
    3. Cost field is accessible in the usage object
    """
    config = OpenrouterConfig()

    # Test request adds usage parameter for streaming
    transformed_request = config.transform_request(
        model="openrouter/anthropic/claude-sonnet-4.5",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={},
        litellm_params={},
        headers={},
    )
    assert "usage" in transformed_request
    assert transformed_request["usage"] == {"include": True}

    # Test streaming chunks preserve cost data
    handler = OpenRouterChatCompletionStreamingHandler(
        streaming_response=None, sync_stream=True
    )

    # First chunk - content only
    chunk1 = {
        "id": "gen-stream-456",
        "created": 1234567890,
        "model": "openrouter/anthropic/claude-sonnet-4.5",
        "choices": [{"delta": {"content": "Hello", "reasoning": None}, "index": 0}],
    }

    # Final chunk - usage and cost
    chunk2 = {
        "id": "gen-stream-456",
        "created": 1234567890,
        "model": "openrouter/anthropic/claude-sonnet-4.5",
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 10,
            "total_tokens": 15,
            "cost": 0.0001,
        },
        "choices": [
            {
                "delta": {"content": "", "reasoning": None},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
    }

    result1 = handler.chunk_parser(chunk1)
    result2 = handler.chunk_parser(chunk2)

    # First chunk has content, no usage
    assert result1.choices[0]["delta"]["content"] == "Hello"
    assert result1.usage is None

    # Final chunk has usage with cost preserved
    assert result2.choices[0]["finish_reason"] == "stop"
    assert result2.usage is not None
    assert result2.usage.prompt_tokens == 5
    assert result2.usage.completion_tokens == 10
    assert result2.usage.total_tokens == 15
    # Verify cost field is preserved in the Usage object - this is the key data for cost tracking
    # The chunk_parser converts the dict to a Usage Pydantic model which includes the cost field
    assert result2.usage.cost == 0.0001


def test_openrouter_reasoning_models_allow_reasoning_effort_param():
    """
    OpenRouter reasoning-capable models should accept the reasoning_effort param.
    """
    config = OpenrouterConfig()

    supported_params = config.get_supported_openai_params(
        model="openrouter/deepseek/deepseek-v3.2"
    )

    assert "reasoning_effort" in supported_params
    assert supported_params.count("reasoning_effort") == 1


def test_openrouter_non_reasoning_models_support_reasoning_params():
    config = OpenrouterConfig()

    supported_params = config.get_supported_openai_params(
        model="openrouter/anthropic/claude-3-5-haiku"
    )

    assert "reasoning_effort" in supported_params
    assert "thinking" in supported_params


def test_openrouter_reasoning_effort_max_maps_to_xhigh():
    """
    OpenRouter expects 'xhigh' instead of 'max' for reasoning_effort.
    """
    config = OpenrouterConfig()

    result = config.map_openai_params(
        non_default_params={"reasoning_effort": "max"},
        optional_params={},
        model="openrouter/deepseek/deepseek-r1",
        drop_params=False,
    )

    assert result["reasoning_effort"] == "xhigh"


def test_openrouter_reasoning_effort_max_does_not_mutate_caller_dict():
    """
    map_openai_params must not mutate the caller-supplied non_default_params dict.
    """
    config = OpenrouterConfig()
    original_params = {"reasoning_effort": "max"}

    config.map_openai_params(
        non_default_params=original_params,
        optional_params={},
        model="openrouter/deepseek/deepseek-r1",
        drop_params=False,
    )

    assert original_params["reasoning_effort"] == "max"


def test_openrouter_reasoning_effort_xhigh_passes_through():
    """
    reasoning_effort='xhigh' should be forwarded unchanged.
    """
    config = OpenrouterConfig()

    result = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model="openrouter/deepseek/deepseek-r1",
        drop_params=False,
    )

    assert result["reasoning_effort"] == "xhigh"


def test_openrouter_reasoning_effort_high_passes_through():
    """
    Non-max reasoning_effort values should be forwarded unchanged.
    """
    config = OpenrouterConfig()

    result = config.map_openai_params(
        non_default_params={"reasoning_effort": "high"},
        optional_params={},
        model="openrouter/deepseek/deepseek-r1",
        drop_params=False,
    )

    assert result["reasoning_effort"] == "high"


OPENROUTER_COST_HEADER = "llm_provider-x-litellm-response-cost"


def _complete_with_openrouter_usage(usage):
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "gen-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "openai/gpt-4o",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
                "usage": usage,
            },
        )

    return litellm.completion(
        model="openrouter/openai/gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        api_key="sk-test",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
    )


@pytest.mark.parametrize(
    ("cost", "expected"),
    [
        pytest.param(0.00015, 0.00015, id="float"),
        pytest.param(3, 3.0, id="int"),
        pytest.param(0, 0.0, id="zero"),
        pytest.param("0.5", 0.5, id="numeric-string"),
        pytest.param(" 1.5 ", 1.5, id="padded-numeric-string"),
        pytest.param(True, 1.0, id="bool"),
    ],
)
def test_openrouter_completion_stores_usage_cost_as_float_cost_header(cost, expected):
    response = _complete_with_openrouter_usage(
        {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "cost": cost, "is_byok": False}
    )

    stored = response._hidden_params["additional_headers"][OPENROUTER_COST_HEADER]
    assert type(stored) is float
    assert stored == expected
    assert response._hidden_params["response_cost"] == expected


@pytest.mark.parametrize(
    "usage",
    [
        pytest.param({"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}, id="cost-missing"),
        pytest.param({"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "cost": None}, id="cost-null"),
        pytest.param({"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "cost": "abc"}, id="cost-text"),
        pytest.param({"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "cost": [1]}, id="cost-list"),
        pytest.param(
            {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30, "cost": {"upstream": 1.0}},
            id="cost-object",
        ),
        pytest.param({}, id="usage-empty"),
        pytest.param(None, id="usage-null"),
    ],
)
def test_openrouter_completion_without_usable_cost_returns_response_without_cost_header(usage):
    response = _complete_with_openrouter_usage(usage)

    assert response.choices[0].message.content == "hi"
    assert OPENROUTER_COST_HEADER not in response._hidden_params["additional_headers"]


@pytest.mark.parametrize(
    "usage",
    [
        pytest.param([{"cost": 1.0}], id="usage-list"),
        pytest.param("cost", id="usage-text"),
        pytest.param(5, id="usage-number"),
    ],
)
def test_openrouter_completion_with_non_object_usage_raises_api_connection_error(usage):
    with pytest.raises(litellm.APIConnectionError):
        _complete_with_openrouter_usage(usage)


@respx.mock
@pytest.mark.parametrize("async_stream", [False, True])
@pytest.mark.parametrize("requested_model", ["openrouter/openai/gpt-4o-mini", "openrouter/auto"])
async def test_openrouter_streaming_completion_assembles_text_and_finish_reason(
    async_stream: bool, requested_model: str
) -> None:
    chunks: Final = (
        {
            "id": "gen-stream-model",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "openai/gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        },
        {
            "id": "gen-stream-model",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "openai/gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"content": "The Supreme Court"}, "finish_reason": None}],
        },
        {
            "id": "gen-stream-model",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "openai/gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"content": " hears federal cases."}, "finish_reason": None}],
        },
        {
            "id": "gen-stream-model",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "openai/gpt-4o-mini",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    )
    body: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            text=body,
            headers={"content-type": "text/event-stream"},
        )
    )
    messages: Final = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "How does a case reach the Supreme Court?"},
    ]
    kwargs: Final = dict(
        model=requested_model,
        messages=messages,
        stream=True,
        max_tokens=50,
        api_key="test-openrouter-key",
    )
    client: Final = AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport())
    try:
        stream: Final = await litellm.acompletion(**kwargs, client=client) if async_stream else litellm.completion(**kwargs)
        stream_chunks: Final = tuple([chunk async for chunk in stream]) if async_stream else tuple(stream)
    finally:
        await client.client.aclose()
    assert {chunk.model for chunk in stream_chunks} == {chunks[0]["model"]}
    assert stream_chunks[0].choices[0].delta.role == "assistant"
    assert tuple(
        chunk.choices[0].finish_reason for chunk in stream_chunks if chunk.choices[0].finish_reason is not None
    ) == ("stop",)
    assert "".join(
        chunk.choices[0].delta.content or "" for chunk in stream_chunks if chunk.choices
    ) == "The Supreme Court hears federal cases."
    assembled: Final = litellm.stream_chunk_builder(chunks=list(stream_chunks), messages=messages)
    assert assembled is not None
    assert assembled.model == chunks[0]["model"]
    assert assembled.choices[0].message.content == "The Supreme Court hears federal cases."
    assert assembled.choices[0].finish_reason == "stop"


@respx.mock
def test_openrouter_streaming_reasoning_is_preserved() -> None:
    chunks: Final = (
        {
            "id": "gen-reasoning-stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "anthropic/claude-sonnet-4.5",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "reasoning": "Consider the evidence. "},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "gen-reasoning-stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "anthropic/claude-sonnet-4.5",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "The decision is reasoned.", "reasoning": "Apply the rule."},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "gen-reasoning-stream",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "anthropic/claude-sonnet-4.5",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    )
    body: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    route: Final = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            text=body,
            headers={"content-type": "text/event-stream"},
        )
    )
    parsed_reasoning_chunk: Final = OpenRouterChatCompletionStreamingHandler(
        streaming_response=None, sync_stream=True
    ).chunk_parser(chunks[0])
    assert parsed_reasoning_chunk.choices[0]["delta"]["reasoning_content"] == "Consider the evidence. "
    messages: Final = [{"role": "user", "content": "Explain the decision briefly."}]
    stream: Final = litellm.completion(
        model="openrouter/anthropic/claude-sonnet-4.5",
        messages=messages,
        stream=True,
        reasoning={"effort": "high"},
        drop_params=True,
        api_key="test-openrouter-key",
    )
    stream_chunks: Final = tuple(stream)
    assert json.loads(route.calls.last.request.content)["reasoning"] == {"effort": "high"}
    reasoning_deltas: Final = tuple(
        getattr(chunk.choices[0].delta, "reasoning_content", None)
        for chunk in stream_chunks
        if chunk.choices
    )
    assert reasoning_deltas == ("Consider the evidence. ", "Apply the rule.", None)
    assembled: Final = litellm.stream_chunk_builder(chunks=list(stream_chunks), messages=messages)
    assert assembled is not None
    assert assembled.choices[0].message.reasoning_content == "Consider the evidence. Apply the rule."


def _five_message_level_cache_hints() -> list[dict[str, object]]:
    return [
        {"role": "system", "content": "system prompt", "cache_control": {"type": "ephemeral"}},
        {"role": "user", "content": "turn 1", "cache_control": {"type": "ephemeral"}},
        {"role": "assistant", "content": "answer 1", "cache_control": {"type": "ephemeral"}},
        {"role": "user", "content": "turn 2", "cache_control": {"type": "ephemeral"}},
        {"role": "assistant", "content": "answer 2"},
        {"role": "user", "content": "turn 3", "cache_control": {"type": "ephemeral"}},
    ]


def _cached_texts(node: object) -> Iterator[str]:
    if isinstance(node, dict):
        yield from ((node["text"],) if "cache_control" in node and "text" in node else ())
        yield from chain.from_iterable(map(_cached_texts, node.values()))
    elif isinstance(node, list):
        yield from chain.from_iterable(map(_cached_texts, node))


@pytest.mark.parametrize(
    ("drop_params", "expected_cached_texts"),
    [
        (True, ["answer 1", "turn 1", "turn 2", "turn 3"]),
        ("true", ["answer 1", "turn 1", "turn 2", "turn 3"]),
        (False, ["answer 1", "system prompt", "turn 1", "turn 2", "turn 3"]),
    ],
    ids=[
        "drop_params_keeps_the_newest_four",
        "string_drop_params_keeps_the_newest_four",
        "without_drop_params_all_five_pass_through",
    ],
)
def test_openrouter_claude_request_over_the_cache_control_cap_drops_the_oldest_hints_only_under_drop_params(
    drop_params: bool | str, expected_cached_texts: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = _five_message_level_cache_hints()
    messages_before: Final = copy.deepcopy(messages)

    body: Final = OpenrouterConfig().transform_request(
        model="anthropic/claude-haiku-5.5",
        messages=messages,
        optional_params={},
        litellm_params={"drop_params": drop_params, "custom_llm_provider": "openrouter"},
        headers={},
    )

    assert sorted(_cached_texts(body["messages"])) == expected_cached_texts
    assert json.dumps(body).count('"cache_control"') == len(expected_cached_texts)
    assert messages == messages_before


def _transform_openrouter_response(body: dict[str, object]) -> litellm.ModelResponse:
    return OpenrouterConfig().transform_response(
        model="openrouter/openai/gpt-4o-mini",
        raw_response=httpx.Response(200, json=body),
        model_response=litellm.ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )


def test_openrouter_nonstream_provider_without_usage_is_preserved_regression() -> None:
    response: Final = _transform_openrouter_response(
        {
            "id": "gen-provider-no-usage",
            "object": "chat.completion",
            "created": 1,
            "model": "openai/gpt-4o-mini",
            "provider": "serving-site-a",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop",
                }
            ],
        }
    )

    assert response._hidden_params.get("upstream_provider") == "serving-site-a"


@pytest.mark.parametrize(
    ("provider_fields", "case"),
    [
        pytest.param({}, "missing", id="missing"),
        pytest.param({"provider": None}, "null", id="null"),
        pytest.param({"provider": ""}, "empty", id="empty"),
        pytest.param({"provider": 123}, "non-string", id="non-string"),
    ],
)
def test_openrouter_invalid_provider_keeps_reported_cost_guard(
    provider_fields: dict[str, object], case: str
) -> None:
    response: Final = _transform_openrouter_response(
        {
            "id": f"gen-invalid-provider-{case}",
            "object": "chat.completion",
            "created": 1,
            "model": "openai/gpt-4o-mini",
            **provider_fields,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
                "cost": 0.00015,
            },
        }
    )

    assert response._hidden_params.get("upstream_provider") is None
    assert response._hidden_params["additional_headers"][OPENROUTER_COST_HEADER] == 0.00015


def test_openrouter_streaming_chunk_preserves_provider_regression() -> None:
    chunk: Final = {
        "id": "gen-provider-stream",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "openai/gpt-4o-mini",
        "provider": "serving-site-a",
        "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
    }

    response: Final = OpenRouterChatCompletionStreamingHandler(
        streaming_response=None, sync_stream=True
    ).chunk_parser(chunk)

    assert response._hidden_params.get("upstream_provider") == "serving-site-a"


@pytest.mark.parametrize(
    ("provider_fields", "case"),
    [
        pytest.param({}, "missing", id="missing"),
        pytest.param({"provider": None}, "null", id="null"),
        pytest.param({"provider": ""}, "empty", id="empty"),
        pytest.param({"provider": 123}, "non-string", id="non-string"),
    ],
)
def test_openrouter_streaming_chunk_ignores_invalid_provider_guard(provider_fields: dict[str, object], case: str) -> None:
    chunk: Final = {
        "id": f"gen-invalid-provider-{case}",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "openai/gpt-4o-mini",
        **provider_fields,
        "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
    }

    response: Final = OpenRouterChatCompletionStreamingHandler(
        streaming_response=None, sync_stream=True
    ).chunk_parser(chunk)

    assert response._hidden_params.get("upstream_provider") is None


class _FailureUsageRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.payload: Final[Future[Mapping[str, object]]] = Future()

    def log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.payload.set_result(TypeAdapter(Mapping[str, object]).validate_python(kwargs["standard_logging_object"]))

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.log_failure_event(kwargs, response_obj, start_time, end_time)


@pytest.mark.parametrize("reported_cost", [0.0, 0.001])
@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize(
    ("finish_reason", "error", "expected_status"),
    [
        ("error", {"code": 502, "message": "Provider failed"}, 502),
        ("error", None, 502),
        ("stop", {"code": 429, "message": "Provider failed"}, 429),
        ("error", {"code": "bad", "message": "Provider failed"}, 502),
        ("error", {"code": 200, "message": "Provider failed"}, 502),
    ],
)
@pytest.mark.asyncio
async def test_openrouter_non_streaming_failure_raises(
    async_call: bool, finish_reason: str, error: object, expected_status: int, reported_cost: float
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"retry-after": "3"},
            json={
                "id": "gen-error",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "openai/gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish_reason,
                        "message": {"role": "assistant", "content": "partial answer"},
                        "error": error,
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": reported_cost},
            },
        )

    recorder: Final = _FailureUsageRecorder()
    transport: Final = httpx.MockTransport(respond)

    async def complete() -> None:
        if async_call:
            client: Final = AsyncHTTPHandler(transport=transport)
            try:
                await litellm.acompletion(
                    model="openrouter/openai/gpt-4o",
                    messages=[{"role": "user", "content": "hi"}],
                    api_key="sk-test",
                    client=client,
                    num_retries=0,
                    callbacks=[recorder],
                )
            finally:
                await client.close()
        else:
            with httpx.Client(transport=transport) as sync_client:
                litellm.completion(
                    model="openrouter/openai/gpt-4o",
                    messages=[{"role": "user", "content": "hi"}],
                    api_key="sk-test",
                    client=HTTPHandler(client=sync_client),
                    num_retries=0,
                    callbacks=[recorder],
                )

    with pytest.raises((litellm.APIError, litellm.RateLimitError)) as exc_info:
        await complete()
    assert exc_info.value.status_code == expected_status
    assert "provider failed" in str(exc_info.value).lower()
    payload: Final = await asyncio.wrap_future(recorder.payload)
    assert payload["status"] == "failure"
    assert payload["prompt_tokens"] == 10
    assert payload["completion_tokens"] == 5
    assert payload["total_tokens"] == 15
    assert payload["response_cost"] == pytest.approx(reported_cost)


@pytest.mark.asyncio
async def test_openrouter_documented_failure_body_without_usage_raises() -> None:
    documented_body: Final = {
        "id": "gen-error",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "openai/gpt-4o",
        "choices": [
            {
                "index": 0,
                "finish_reason": "error",
                "message": {"role": "assistant", "content": "partial output..."},
                "error": {
                    "code": 502,
                    "message": "Provider disconnected mid-stream",
                    "metadata": {"error_type": "provider_unavailable"},
                },
            }
        ],
    }
    recorder: Final = _FailureUsageRecorder()
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=documented_body)))
    try:
        with pytest.raises(litellm.APIError) as exc_info:
            await litellm.acompletion(
                model="openrouter/openai/gpt-4o",
                messages=[{"role": "user", "content": "hi"}],
                api_key="sk-test",
                client=client,
                num_retries=0,
                callbacks=[recorder],
            )
    finally:
        await client.close()

    assert exc_info.value.status_code == 502
    assert "provider disconnected mid-stream" in str(exc_info.value).lower()
    payload: Final = await asyncio.wrap_future(recorder.payload)
    assert payload["status"] == "failure"
    assert payload["total_tokens"] == 0
    assert payload["response_cost"] == 0


class _SuccessUsageRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.payload: Final[Future[Mapping[str, object]]] = Future()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.payload.set_result(TypeAdapter(Mapping[str, object]).validate_python(kwargs["standard_logging_object"]))

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.log_success_event(kwargs, response_obj, start_time, end_time)


def _openrouter_body(finish_reason: str, content: str, usage: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "openai/gpt-4o",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
                **({"error": {"code": 502, "message": "Provider failed"}} if finish_reason == "error" else {}),
            }
        ],
        "usage": usage,
    }


@pytest.mark.parametrize(
    ("model_list", "router_settings"),
    [
        (
            [{"model_name": "or", "litellm_params": {"model": "openrouter/openai/gpt-4o", "api_key": "sk-test"}}],
            {"num_retries": 1},
        ),
        (
            [
                {"model_name": "or", "litellm_params": {"model": "openrouter/openai/gpt-4o", "api_key": "sk-test"}},
                {"model_name": "or-backup", "litellm_params": {"model": "openrouter/openai/gpt-4o", "api_key": "sk-test"}},
            ],
            {"num_retries": 0, "fallbacks": [{"or": ["or-backup"]}]},
        ),
    ],
    ids=["retry", "fallback"],
)
@pytest.mark.asyncio
async def test_openrouter_recovered_failure_bills_the_failed_attempt(
    model_list: list[dict[str, object]], router_settings: dict[str, object]
) -> None:
    bodies: Final = iter(
        (
            _openrouter_body(
                "error", "partial answer", {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.001}
            ),
            _openrouter_body(
                "stop", "full answer", {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10, "cost": 0.002}
            ),
        )
    )
    recorder: Final = _SuccessUsageRecorder()
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=next(bodies))))
    messages: Final = [{"role": "user", "content": "hi"}]
    request_logging: Final = LiteLLMLogging(
        model="or",
        messages=messages,
        stream=False,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="recovered-openrouter-failure",
        function_id="recovered-openrouter-failure",
        dynamic_async_success_callbacks=[recorder],
    )
    try:
        response: Final = await litellm.Router(model_list=model_list, **router_settings).acompletion(
            model="or",
            messages=messages,
            client=client,
            litellm_logging_obj=request_logging,
        )
    finally:
        await client.close()

    assert response.choices[0].message.content == "full answer"
    payload: Final = await asyncio.wrap_future(recorder.payload)
    assert payload["status"] == "success"
    assert payload["total_tokens"] == 25
    assert payload["response_cost"] == pytest.approx(0.003)


def _failed_then_recovered_bodies() -> Iterator[Mapping[str, object]]:
    return iter(
        (
            _openrouter_body(
                "error", "partial answer", {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.001}
            ),
            _openrouter_body(
                "stop", "full answer", {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10, "cost": 0.002}
            ),
        )
    )


@pytest.mark.asyncio
async def test_openrouter_sdk_retry_bills_the_failed_attempt() -> None:
    bodies: Final = _failed_then_recovered_bodies()
    recorder: Final = _SuccessUsageRecorder()
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json=next(bodies)))) as sync_client:
        response: Final = litellm.completion(
            model="openrouter/openai/gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
            api_key="sk-test",
            num_retries=1,
            callbacks=[recorder],
            client=HTTPHandler(client=sync_client),
        )

    assert response.choices[0].message.content == "full answer"
    payload: Final = await asyncio.wrap_future(recorder.payload)
    assert payload["status"] == "success"
    assert payload["prompt_tokens"] == 17
    assert payload["completion_tokens"] == 8
    assert payload["response_cost"] == pytest.approx(0.003)


def test_mid_stream_error_chunk_keeps_the_provider_fields() -> None:
    from litellm.litellm_core_utils.exception_mapping_utils import exception_type
    from litellm.proxy.common_utils.openai_error_payload import relayed_provider_specific_fields

    handler: Final = OpenRouterChatCompletionStreamingHandler(streaming_response=None, sync_stream=True)
    with pytest.raises(OpenRouterException) as raised:
        handler.chunk_parser(
            {"error": {"message": "bad", "code": 400, "param": "temperature", "metadata": {"provider_name": "kept"}}}
        )
    with pytest.raises(litellm.BadRequestError) as mapped:
        exception_type(model="qwen", original_exception=raised.value, custom_llm_provider="openrouter")

    assert mapped.value.param == "temperature"
    relayed: Final = relayed_provider_specific_fields(mapped.value)
    assert relayed is not None
    assert relayed["metadata"] == {"provider_name": "kept"}


_STREAMED_REASONING_DETAILS: Final = (
    {"type": "reasoning.text", "text": "Check the ", "format": "anthropic-claude-v1", "index": 0},
    {"type": "reasoning.text", "text": "weather tool.", "format": "anthropic-claude-v1", "index": 0},
    {"type": "reasoning.text", "signature": "sig-from-claude", "format": "anthropic-claude-v1", "index": 0},
)
_WEATHER_CALL: Final = {
    "id": "call_weather",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}


def test_openrouter_request_sends_replayed_reasoning_details_on_assistant_messages() -> None:
    own_details: Final = [{"type": "reasoning.encrypted", "data": "caller-blob", "format": "anthropic-claude-v1"}]
    nested_details: Final = {"reasoning_details": list(_STREAMED_REASONING_DETAILS)}
    messages: Final = [
        {"role": "user", "content": "What is the weather in Lyon?", "provider_specific_fields": nested_details},
        {"role": "assistant", "content": "It is 15C in Lyon."},
        {"role": "user", "content": "And in Nice?"},
        {
            "role": "assistant",
            "content": "It is 20C in Nice.",
            "reasoning_details": own_details,
            "provider_specific_fields": nested_details,
        },
        {"role": "user", "content": "And in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [_WEATHER_CALL], "provider_specific_fields": nested_details},
        {"role": "tool", "tool_call_id": "call_weather", "content": "18C and sunny"},
    ]
    sent_history: Final = copy.deepcopy(messages)

    transformed: Final = OpenrouterConfig().transform_request(
        model="anthropic/claude-sonnet-5.6", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert transformed["messages"] == [
        {"role": "user", "content": "What is the weather in Lyon?"},
        {"role": "assistant", "content": "It is 15C in Lyon."},
        {"role": "user", "content": "And in Nice?"},
        {"role": "assistant", "content": "It is 20C in Nice.", "reasoning_details": own_details},
        {"role": "user", "content": "And in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_WEATHER_CALL],
            "reasoning_details": list(_STREAMED_REASONING_DETAILS),
        },
        {"role": "tool", "tool_call_id": "call_weather", "content": "18C and sunny"},
    ]
    assert messages == sent_history, "the caller's history must not change"


@pytest.mark.parametrize("nested", ["", False, {"type": "reasoning.text"}], ids=["empty-string", "false", "dict"])
def test_openrouter_request_never_sends_a_nested_reasoning_details_that_is_not_a_list(nested: object) -> None:
    transformed: Final = OpenrouterConfig().transform_request(
        model="google/gemini-helium",
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": "18C.", "provider_specific_fields": {"reasoning_details": nested}},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert transformed["messages"][1] == {"role": "assistant", "content": "18C."}


def test_openrouter_request_accepts_a_message_object_from_a_direct_caller() -> None:
    assistant: Final = Message(
        role="assistant",
        content="It is 18C in Paris.",
        provider_specific_fields={"reasoning_details": list(_STREAMED_REASONING_DETAILS)},
    )

    transformed: Final = OpenrouterConfig().transform_request(
        model="anthropic/claude-sonnet-5.6",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}, assistant],  # pyright: ignore[reportArgumentType]  # a direct caller passing the SDK's Message object
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert [message["content"] for message in transformed["messages"]] == [
        "What is the weather in Paris?",
        "It is 18C in Paris.",
    ]


def _streamed_tool_turn() -> str:
    deltas: Final = (
        {"role": "assistant", "content": "", "reasoning": "Check the ", "reasoning_details": [_STREAMED_REASONING_DETAILS[0]]},
        {"reasoning": "weather tool.", "reasoning_details": [_STREAMED_REASONING_DETAILS[1]]},
        {"reasoning_details": [_STREAMED_REASONING_DETAILS[2]]},
        {"tool_calls": [{"index": 0, **_WEATHER_CALL}]},
    )
    chunks: Final = (
        *(
            {
                "id": "gen-tool-turn",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "anthropic/claude-sonnet-5.6",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            for delta in deltas
        ),
        {
            "id": "gen-tool-turn",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "anthropic/claude-sonnet-5.6",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
        },
    )
    return "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"


_REQUEST_BODY: Final = TypeAdapter(dict[str, object])
_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


_TOOL_TURN_REQUEST: Final = {
    "model": "openrouter/anthropic/claude-sonnet-5.6",
    "tools": [_WEATHER_TOOL],
    "reasoning_effort": "medium",
    "api_key": "test-openrouter-key",
}
_PARIS_QUESTION: Final = ({"role": "user", "content": "What is the weather in Paris?"},)
_WEATHER_RESULT: Final = {"role": "tool", "tool_call_id": "call_weather", "content": "18C and sunny"}


def _replay_streamed_tool_turn(transport: httpx.MockTransport) -> Message:
    with httpx.Client(transport=transport) as client:
        stream: Final = litellm.completion(
            **_TOOL_TURN_REQUEST, messages=list(_PARIS_QUESTION), stream=True, client=HTTPHandler(client=client)
        )
        rebuilt: Final = litellm.stream_chunk_builder(chunks=list(stream), messages=list(_PARIS_QUESTION))
        assert isinstance(rebuilt, ModelResponse)
        assistant: Final = rebuilt.choices[0].message
        litellm.completion(
            **_TOOL_TURN_REQUEST,
            messages=[*_PARIS_QUESTION, assistant, _WEATHER_RESULT],
            client=HTTPHandler(client=client),
        )
        return assistant


async def _areplay_streamed_tool_turn(transport: httpx.MockTransport) -> Message:
    client: Final = AsyncHTTPHandler(transport=transport)
    try:
        stream: Final = await litellm.acompletion(
            **_TOOL_TURN_REQUEST, messages=list(_PARIS_QUESTION), stream=True, client=client
        )
        chunks: Final = [chunk async for chunk in stream]
        rebuilt: Final = litellm.stream_chunk_builder(chunks=chunks, messages=list(_PARIS_QUESTION))
        assert isinstance(rebuilt, ModelResponse)
        assistant: Final = rebuilt.choices[0].message
        await litellm.acompletion(
            **_TOOL_TURN_REQUEST, messages=[*_PARIS_QUESTION, assistant, _WEATHER_RESULT], client=client
        )
        return assistant
    finally:
        await client.close()


@pytest.mark.parametrize("async_call", [False, True], ids=["completion", "acompletion"])
async def test_openrouter_streamed_tool_turn_replays_its_signed_reasoning(async_call: bool) -> None:
    replayed_request: Final[Future[dict[str, object]]] = Future()

    def respond(request: httpx.Request) -> httpx.Response:
        body: Final = _REQUEST_BODY.validate_json(request.content)
        if body.get("stream"):
            return httpx.Response(200, text=_streamed_tool_turn(), headers={"content-type": "text/event-stream"})
        replayed_request.set_result(body)
        return httpx.Response(
            200,
            json={
                "id": "gen-answer",
                "object": "chat.completion",
                "created": 2,
                "model": "anthropic/claude-sonnet-5.6",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "18C."}}],
                "usage": {"prompt_tokens": 70, "completion_tokens": 5, "total_tokens": 75},
            },
        )

    transport: Final = httpx.MockTransport(respond)
    assistant: Final = (
        await _areplay_streamed_tool_turn(transport) if async_call else _replay_streamed_tool_turn(transport)
    )

    assert assistant.provider_specific_fields == {"reasoning_details": list(_STREAMED_REASONING_DETAILS)}
    assert replayed_request.result(timeout=0)["messages"] == [
        *_PARIS_QUESTION,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_WEATHER_CALL],
            "reasoning_content": "Check the weather tool.",
            "reasoning_details": list(_STREAMED_REASONING_DETAILS),
        },
        _WEATHER_RESULT,
    ]
