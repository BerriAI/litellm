import asyncio
import copy
import json
import time
from collections.abc import AsyncIterator
from typing import Final
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from httpx import Response

import litellm
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
)
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.hosted_vllm.chat.transformation import HostedVLLMChatConfig
from litellm.types.llms.openai import AllMessageValues
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.types.utils import ModelResponse


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("dependent_options", [False, True])
@pytest.mark.parametrize("tools_state", ["empty", "absent", "nonempty"])
@pytest.mark.asyncio
async def test_hosted_vllm_omits_empty_tools_at_http_edge(
    asynchronous: bool, dependent_options: bool, tools_state: str
) -> None:
    requests: Final[asyncio.Queue[httpx.Request]] = asyncio.Queue()
    tools: Final = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    messages: Final = [
        {"role": "user", "content": "Look up x"},
        {"role": "assistant", "tool_calls": [
            {"id": "call_123", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_123", "content": "OK"},
        {"role": "user", "content": "Say OK"},
    ]
    options: Final = {
        **({} if tools_state == "absent" else {"tools": [] if tools_state == "empty" else tools}),
        **({"tool_choice": "required", "parallel_tool_calls": False} if dependent_options else {}),
    }

    def respond(request: httpx.Request) -> httpx.Response:
        requests.put_nowait(request)
        return httpx.Response(200, json={
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": "test",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
        })

    if asynchronous:
        async_client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
        try:
            await litellm.acompletion(
                model="hosted_vllm/test", api_base="https://upstream.test/v1", api_key="test-key",
                messages=messages, client=async_client, **options,
            )
        finally:
            await async_client.close()
    else:
        with httpx.Client(transport=httpx.MockTransport(respond)) as sync_client:
            litellm.completion(
                model="hosted_vllm/test", api_base="https://upstream.test/v1", api_key="test-key",
                messages=messages, client=HTTPHandler(client=sync_client), **options,
            )
    sent: Final = requests.get_nowait()
    assert str(sent.url) == "https://upstream.test/v1/chat/completions"
    assert json.loads(sent.content) == {
        "model": "test", "messages": messages,
        **({"tools": tools} if tools_state == "nonempty" else {}),
        **({"tool_choice": "required"} if dependent_options and tools_state == "nonempty" else {}),
        **({"parallel_tool_calls": False} if dependent_options and tools_state != "empty" else {}),
    }


def test_hosted_vllm_chat_transformation_file_url():
    config = HostedVLLMChatConfig()
    video_url = "https://example.com/video.mp4"
    video_data = f"data:video/mp4;base64,{video_url}"
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_data": video_data,
                    },
                }
            ],
        }
    ]
    transformed_response = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )
    assert transformed_response["messages"] == [
        {
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": video_data}}],
        }
    ]


def test_hosted_vllm_supports_reasoning_effort():
    config = HostedVLLMChatConfig()
    supported_params = config.get_supported_openai_params(model="hosted_vllm/gpt-oss-120b")
    assert "reasoning_effort" in supported_params
    optional_params = config.map_openai_params(
        non_default_params={"reasoning_effort": "high"},
        optional_params={},
        model="hosted_vllm/gpt-oss-120b",
        drop_params=False,
    )
    assert optional_params["reasoning_effort"] == "high"


def test_hosted_vllm_supports_thinking():
    """
    Test that hosted_vllm supports the 'thinking' parameter.

    Anthropic-style thinking is converted to OpenAI-style reasoning_effort
    since vLLM is OpenAI-compatible.

    Related issue: https://github.com/BerriAI/litellm/issues/19761
    """
    config = HostedVLLMChatConfig()
    supported_params = config.get_supported_openai_params(model="hosted_vllm/GLM-4.6-FP8")
    assert "thinking" in supported_params

    # Test thinking below the low threshold -> "minimal"
    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {
                "type": "enabled",
                "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET - 1,
            }
        },
        optional_params={},
        model="hosted_vllm/GLM-4.6-FP8",
        drop_params=False,
    )
    assert "thinking" not in optional_params  # thinking should NOT be passed
    assert optional_params["reasoning_effort"] == "minimal"

    # Test thinking with high budget_tokens -> "high"
    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {
                "type": "enabled",
                "budget_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
            }
        },
        optional_params={},
        model="hosted_vllm/GLM-4.6-FP8",
        drop_params=False,
    )
    assert optional_params["reasoning_effort"] == "high"

    # Test that existing reasoning_effort is not overwritten
    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {
                "type": "enabled",
                "budget_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
            },
            "reasoning_effort": "low",
        },
        optional_params={},
        model="hosted_vllm/GLM-4.6-FP8",
        drop_params=False,
    )
    assert optional_params["reasoning_effort"] == "low"


def _vllm_chunk(choice: dict[str, object], **top_level: object) -> str:
    return "data: " + json.dumps(
        {"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "m", "choices": [choice], **top_level}
    )


PROMPT_FIELDS: Final = frozenset({"prompt_token_ids", "prompt_text"})


def _hosted_vllm_stream(**prompt_fields: object) -> CustomStreamWrapper:
    sse_lines: Final = (
        _vllm_chunk({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}, **prompt_fields),
        _vllm_chunk({"index": 0, "delta": {"content": "Hi"}, "finish_reason": None, "token_ids": [9707]}),
        _vllm_chunk({"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}),
        "data: [DONE]",
    )
    logging_obj: Final = Logging(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    return CustomStreamWrapper(
        completion_stream=HostedVLLMChatConfig().get_model_response_iterator(
            streaming_response=iter(sse_lines), sync_stream=True, json_mode=False
        ),
        model="m",
        custom_llm_provider="hosted_vllm",
        logging_obj=logging_obj,
    )


def test_hosted_vllm_stream_keeps_prompt_fields_on_the_chunk_vllm_sent_them_on_and_in_the_built_response():
    prompt_fields: Final = {"prompt_token_ids": [151644, 872, 198, 151645], "prompt_text": "<|im_start|>user\nhi<|im_end|>"}

    chunks: Final = list(_hosted_vllm_stream(**prompt_fields))
    built: Final = litellm.stream_chunk_builder(chunks=chunks)

    assert tuple(chunk.model_dump(include=PROMPT_FIELDS) for chunk in chunks) == (prompt_fields, {}, {})
    assert built is not None
    assert built.model_dump(include=PROMPT_FIELDS) == prompt_fields


def test_hosted_vllm_stream_leaves_out_the_null_prompt_fields_vllm_sends_when_they_were_not_asked_for():
    chunks: Final = list(_hosted_vllm_stream(prompt_token_ids=None, prompt_text=None))

    assert tuple(chunk.model_dump(include=PROMPT_FIELDS) for chunk in chunks) == ({}, {}, {})


VLLM_REQUEST_METRICS: Final = {"tokens_per_second": 188.22, "time_to_first_token_ms": 40.09, "queue_time_ms": 0.19}


def _vllm_metrics_sse_lines(metrics: object) -> tuple[str, ...]:
    return (
        _vllm_chunk({"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}),
        _vllm_chunk({"index": 0, "delta": {}, "finish_reason": "stop"}),
        "data: "
        + json.dumps(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "model": "m",
                "choices": [],
                "metrics": metrics,
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }
        ),
        "data: [DONE]",
    )


async def _async_lines(lines: tuple[str, ...]) -> AsyncIterator[str]:
    for line in lines:
        yield line


async def _collected_hosted_vllm_stream_with_request_metrics(
    sync_stream: bool, metrics: object, include_usage: bool
) -> list[litellm.ModelResponseStream]:
    lines: Final = _vllm_metrics_sse_lines(metrics)
    logging_obj: Final = Logging(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="completion",
        start_time=time.time(),
        litellm_call_id="call-1",
        function_id="fn-1",
    )
    stream: Final = CustomStreamWrapper(
        completion_stream=HostedVLLMChatConfig().get_model_response_iterator(
            streaming_response=iter(lines) if sync_stream else _async_lines(lines),
            sync_stream=sync_stream,
            json_mode=False,
        ),
        model="m",
        custom_llm_provider="hosted_vllm",
        logging_obj=logging_obj,
        stream_options={"include_usage": include_usage},
    )
    return list(stream) if sync_stream else [chunk async for chunk in stream]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_stream", [True, False], ids=["sync", "async"])
async def test_hosted_vllm_stream_keeps_the_request_metrics_on_the_final_usage_chunk_and_in_the_built_response(
    sync_stream: bool,
):
    chunks: Final = await _collected_hosted_vllm_stream_with_request_metrics(
        sync_stream, VLLM_REQUEST_METRICS, include_usage=True
    )
    built: Final = litellm.stream_chunk_builder(chunks=chunks)

    assert chunks[-1].usage is not None
    assert [chunk.model_dump().get("metrics") for chunk in chunks] == [None] * (len(chunks) - 1) + [
        VLLM_REQUEST_METRICS
    ]
    assert built is not None
    assert built.model_dump().get("metrics") == VLLM_REQUEST_METRICS


@pytest.mark.asyncio
@pytest.mark.parametrize("sync_stream", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    "metrics, include_usage",
    [(None, True), (VLLM_REQUEST_METRICS, False)],
    ids=["null-metrics", "usage-not-requested"],
)
async def test_hosted_vllm_stream_sends_no_request_metrics_without_a_usage_chunk_or_a_value(
    sync_stream: bool, metrics: object, include_usage: bool
):
    chunks: Final = await _collected_hosted_vllm_stream_with_request_metrics(sync_stream, metrics, include_usage)

    assert [chunk.model_dump().get("metrics") for chunk in chunks] == [None] * len(chunks)


def test_hosted_vllm_reasoning_content_kept_and_thinking_blocks_removed():
    """
    Test that reasoning_content on assistant messages is forwarded to vLLM
    while thinking_blocks are removed and content stays a string.
    """
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "user",
            "content": "Hello",
        },
        {
            "role": "assistant",
            "content": "Here is my answer.",
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Let me reason about this...",
                    "signature": "abc123",
                }
            ],
            "reasoning_content": "Let me reason about this...",
        },
        {
            "role": "user",
            "content": "Follow up question",
        },
    ]
    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )
    assistant_msg = transformed["messages"][1]
    assert assistant_msg["role"] == "assistant"
    assert isinstance(assistant_msg["content"], str)
    assert assistant_msg["content"] == "Here is my answer."
    assert "thinking_blocks" not in assistant_msg
    assert assistant_msg["reasoning_content"] == "Let me reason about this..."


def test_hosted_vllm_sends_empty_content_for_an_assistant_turn_with_only_signed_thinking_blocks() -> None:
    transformed = HostedVLLMChatConfig().transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=[
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": None,
                "thinking_blocks": [{"type": "thinking", "thinking": "", "signature": "abc123"}],
            },
            {"role": "user", "content": "Follow up question"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert transformed["messages"][1] == {"role": "assistant", "content": ""}, transformed["messages"]


@pytest.mark.parametrize(
    ("reasoning_content", "expected"),
    [
        ("step one, then step two", "step one, then step two"),
        ("", ""),
        (None, "absent"),
        (42, "absent"),
        (["step one", "step two"], "absent"),
        ({"text": "step one"}, "absent"),
    ],
)
def test_hosted_vllm_forwards_only_string_reasoning_content(reasoning_content, expected):
    config = HostedVLLMChatConfig()
    transformed = config.transform_request(
        model="hosted_vllm/qwen3",
        messages=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi", "reasoning_content": reasoning_content},
            {"role": "user", "content": "Again"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )
    assistant_msg = transformed["messages"][1]
    assert assistant_msg.get("reasoning_content", "absent") == expected
    assert assistant_msg["content"] == "Hi"


def test_hosted_vllm_thinking_blocks_with_list_content():
    """
    Test thinking_blocks are removed and assistant content list is converted
    to a string.
    """
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Response text"}],
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Step 1 reasoning",
                    "signature": "sig1",
                },
                {
                    "type": "thinking",
                    "thinking": "Step 2 reasoning",
                    "signature": "sig2",
                },
            ],
        },
    ]
    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )
    assistant_msg = transformed["messages"][0]
    assert isinstance(assistant_msg["content"], str)
    assert assistant_msg["content"] == "Response text"
    assert "thinking_blocks" not in assistant_msg


def test_hosted_vllm_assistant_structured_content_is_preserved():
    config = HostedVLLMChatConfig()
    image_block = {
        "type": "image_url",
        "image_url": {"url": "https://example.com/image.png"},
    }
    messages = [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Here is the image"}, image_block],
        },
    ]

    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assistant_msg = transformed["messages"][0]
    assert assistant_msg["content"] == [
        {"type": "text", "text": "Here is the image"},
        image_block,
    ]


def test_hosted_vllm_assistant_tool_use_content_becomes_tool_calls():
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Boston"},
                }
            ],
        },
    ]

    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assistant_msg = transformed["messages"][0]
    assert assistant_msg["content"] == ""
    assert assistant_msg["tool_calls"] == [
        {
            "id": "toolu_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": json.dumps({"city": "Boston"}),
            },
        }
    ]


def test_hosted_vllm_assistant_tool_use_does_not_duplicate_existing_tool_calls():
    config = HostedVLLMChatConfig()
    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "get_weather",
                    "input": {"city": "Boston"},
                }
            ],
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": json.dumps({"city": "Boston"}),
                    },
                }
            ],
        },
    ]

    transformed = config.transform_request(
        model="hosted_vllm/llama-3.1-70b-instruct",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assistant_msg = transformed["messages"][0]
    assert assistant_msg["content"] == ""
    assert assistant_msg["tool_calls"] == [
        {
            "id": "toolu_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": json.dumps({"city": "Boston"}),
            },
        }
    ]


def test_hosted_vllm_transform_request_leaves_the_caller_messages_untouched() -> None:
    video_url: Final = "https://example.com/clip.mp4"
    messages: Final[list[AllMessageValues]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Where was this clip filmed, and what is the weather there?"},
                {"type": "file", "file": {"file_id": video_url, "format": "video/mp4"}},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "It was filmed in Boston. Checking the weather."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Boston"}},
            ],
            "thinking_blocks": [{"type": "thinking", "thinking": "The skyline is Boston.", "signature": "sig1"}],
            "reasoning_content": [{"type": "text", "text": "The skyline is Boston."}],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "Sunny, 21C"},
    ]
    snapshot: Final = copy.deepcopy(messages)

    transformed: Final = HostedVLLMChatConfig().transform_request(
        model="hosted_vllm/qwen3-vl", messages=messages, optional_params={}, litellm_params={}, headers={}
    )

    assert transformed["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Where was this clip filmed, and what is the weather there?"},
                {"type": "video_url", "video_url": {"url": video_url}},
            ],
        },
        {
            "role": "assistant",
            "content": "It was filmed in Boston. Checking the weather.",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": json.dumps({"city": "Boston"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "Sunny, 21C"},
    ]
    assert messages == snapshot


def test_hosted_vllm_custom_tools_are_converted_to_function_tools():
    config = HostedVLLMChatConfig()
    optional_params = config.map_openai_params(
        non_default_params={
            "tools": [
                {
                    "type": "custom",
                    "custom": {
                        "name": "apply_patch",
                        "description": "Apply text patch",
                        "format": {
                            "type": "grammar",
                            "grammar": {"syntax": "lark", "definition": "start: /.*/"},
                        },
                    },
                }
            ]
        },
        optional_params={},
        model="hosted_vllm/gpt-oss-120b",
        drop_params=False,
    )

    tools = optional_params["tools"]
    assert len(tools) == 1
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "apply_patch"
    assert tools[0]["function"]["description"] == "Apply text patch"
    assert tools[0]["function"]["parameters"]["type"] == "object"
    assert "input" in tools[0]["function"]["parameters"]["properties"]


def test_hosted_vllm_custom_tools_use_top_level_input_schema():
    config = HostedVLLMChatConfig()
    input_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    optional_params = config.map_openai_params(
        non_default_params={
            "tools": [
                {
                    "type": "custom",
                    "name": "search",
                    "description": "Search docs",
                    "input_schema": input_schema,
                }
            ]
        },
        optional_params={},
        model="hosted_vllm/gpt-oss-120b",
        drop_params=False,
    )

    tools = optional_params["tools"]
    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "search"
    assert tools[0]["function"]["description"] == "Search docs"
    assert tools[0]["function"]["parameters"] == input_schema


def _transform_vllm_chat_response(choice_extras: dict[str, object]) -> ModelResponse:
    payload: Final = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "glm",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "1, 2, 3, 4"},
                "logprobs": None,
                "finish_reason": "stop",
                **choice_extras,
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }
    raw_response: Final = httpx.Response(
        200, json=payload, request=httpx.Request("POST", "http://vllm.local/v1/chat/completions")
    )
    return HostedVLLMChatConfig().transform_response(
        model="hosted_vllm/glm",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[],
        optional_params={},
        litellm_params={},
        encoding=None,
    )


@pytest.mark.parametrize(
    "choice_extras",
    [
        {"stop_reason": ", 5", "token_ids": [16, 11, 220]},
        {"stop_reason": 128009},
        {"stop_reason": None},
    ],
)
def test_hosted_vllm_keeps_vllm_choice_fields_on_the_choice(choice_extras: dict[str, object]):
    response: Final = _transform_vllm_chat_response(choice_extras)

    dumped_choice: Final[dict[str, dict[str, object]]] = json.loads(response.model_dump_json())["choices"][0]
    for field, value in choice_extras.items():
        assert dumped_choice[field] == value
        assert dumped_choice["provider_specific_fields"][field] == value


def test_hosted_vllm_does_not_invent_vllm_choice_fields():
    response: Final = _transform_vllm_chat_response({})

    dumped_choice: Final[dict[str, object]] = json.loads(response.model_dump_json())["choices"][0]
    assert "stop_reason" not in dumped_choice
    assert "token_ids" not in dumped_choice


def _strict_weather_tool() -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    }


def test_hosted_vllm_tools_are_rewritten_without_touching_the_callers_tool() -> None:
    tools: Final = [_strict_weather_tool()]
    tools_before: Final = copy.deepcopy(tools)

    optional_params: Final = HostedVLLMChatConfig().map_openai_params(
        non_default_params={"tools": tools}, optional_params={}, model="gpt-oss-120b", drop_params=False
    )

    assert optional_params["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    assert tools == tools_before


def _legacy_weather_function() -> dict[str, object]:
    return {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }


def _weather_tool() -> dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }


_VLLM_CHAT_URL: Final = "https://vllm.legacy.test/v1/chat/completions"
_VLLM_CHAT_REPLY: Final = {
    "id": "chatcmpl-legacy",
    "object": "chat.completion",
    "created": 1,
    "model": "glm",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.mark.parametrize(
    "legacy_params",
    [
        {"functions": [_legacy_weather_function()]},
        {"function_call": {"name": "get_weather"}},
        {"functions": [_legacy_weather_function()], "function_call": {"name": "get_weather"}},
        {"functions": [_legacy_weather_function()], "function_call": "auto"},
    ],
)
@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.respx(assert_all_called=False)
def test_hosted_vllm_rejects_legacy_functions_without_calling_the_backend(
    respx_mock: respx.MockRouter, legacy_params: dict[str, object], drop_params: bool
) -> None:
    chat: Final = respx_mock.post(_VLLM_CHAT_URL).mock(return_value=Response(200, json=_VLLM_CHAT_REPLY))

    with pytest.raises(UnsupportedParamsError) as error:
        litellm.completion(
            model="hosted_vllm/glm",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            api_base="https://vllm.legacy.test/v1",
            api_key="fake-key",
            drop_params=drop_params,
            **legacy_params,
        )

    assert error.value.status_code == 400
    assert not chat.called, "a legacy function request must not reach the backend"


@pytest.mark.respx(assert_all_called=True)
def test_hosted_vllm_sends_modern_tools_and_tool_choice_unchanged(respx_mock: respx.MockRouter) -> None:
    chat: Final = respx_mock.post(_VLLM_CHAT_URL).mock(return_value=Response(200, json=_VLLM_CHAT_REPLY))
    tool_choice: Final = {"type": "function", "function": {"name": "get_weather"}}

    litellm.completion(
        model="hosted_vllm/glm",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        api_base="https://vllm.legacy.test/v1",
        api_key="fake-key",
        tools=[_weather_tool()],
        tool_choice=tool_choice,
    )

    sent: Final = json.loads(chat.calls.last.request.content)
    assert sent["tools"] == [_weather_tool()]
    assert sent["tool_choice"] == tool_choice
    assert "functions" not in sent
    assert "function_call" not in sent


@pytest.mark.respx(assert_all_called=True)
def test_hosted_vllm_sends_an_ordinary_request_unchanged(respx_mock: respx.MockRouter) -> None:
    chat: Final = respx_mock.post(_VLLM_CHAT_URL).mock(return_value=Response(200, json=_VLLM_CHAT_REPLY))

    litellm.completion(
        model="hosted_vllm/glm",
        messages=[{"role": "user", "content": "hi"}],
        api_base="https://vllm.legacy.test/v1",
        api_key="fake-key",
    )

    sent: Final = json.loads(chat.calls.last.request.content)
    assert sent["messages"] == [{"role": "user", "content": "hi"}]
    assert "functions" not in sent
    assert "function_call" not in sent
