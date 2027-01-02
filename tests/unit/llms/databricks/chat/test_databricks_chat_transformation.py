import copy
import json
from collections.abc import AsyncIterator, Iterator
from typing import Final, cast
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.types.chat import ChatCompletionChunk, ChatCompletionMessage
from pydantic import TypeAdapter
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

import litellm
from litellm.exceptions import BadRequestError
from litellm.caching.caching import Cache
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.constants import (
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION,
)
from litellm.litellm_core_utils.prompt_templates.image_handling import in_memory_cache
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.databricks.common_utils import DatabricksException
from litellm.llms.databricks.chat.transformation import (
    DatabricksChatResponseIterator,
    DatabricksConfig,
    _sanitize_empty_content,
    _should_replay_reasoning_as_content_block,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ChatCompletionMessageToolCall, Function, ModelResponseStream, StreamingChoices
import asyncio
from unittest.mock import Mock
from litellm._version import version
from litellm.utils import CustomStreamWrapper
from typing import Any, Dict
from typing import List

DATABRICKS_API_BASE: Final = "https://my.workspace.cloud.databricks.com/serving-endpoints"
DATABRICKS_API_KEY: Final = "dapimykey"
DATABRICKS_CHAT_COMPLETIONS_URL: Final = f"{DATABRICKS_API_BASE}/chat/completions"
DATABRICKS_EMBEDDINGS_URL: Final = f"{DATABRICKS_API_BASE}/embeddings"
JSON_SCHEMA_RESPONSE_FORMAT: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "P",
        "strict": True,
        "schema": {
            "$defs": {
                "Person": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                }
            },
            "type": "object",
            "properties": {"p": {"$ref": "#/$defs/Person"}},
            "required": ["p"],
        },
    },
}


@pytest.fixture()
def _use_local_model_cost_map(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))


@pytest.fixture
def _databricks_httpx_transport(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    client_cache: Final = LLMClientCache()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", client_cache)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "force_ipv4", False)
    monkeypatch.setattr(litellm, "sync_transport", None, raising=False)
    yield
    client_cache.flush_cache()


def _databricks_chat_response(model: str, usage: dict[str, object]) -> dict[str, object]:
    return {
        "id": "chatcmpl_3f78f09a-489c-4b8d-a587-f162c7497891",
        "object": "chat.completion",
        "created": 1726285449,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


def _databricks_embedding_response() -> dict[str, object]:
    return {
        "object": "list",
        "model": "bge-large-en-v1.5",
        "data": [
            {
                "index": 0,
                "object": "embedding",
                "embedding": [
                    0.06768798828125,
                    -0.01291656494140625,
                    -0.0501708984375,
                    0.0245361328125,
                    -0.030364990234375,
                ],
            }
        ],
        "usage": {
            "prompt_tokens": 8,
            "total_tokens": 8,
            "completion_tokens": 0,
            "completion_tokens_details": None,
            "prompt_tokens_details": None,
        },
    }


def _databricks_anthropic_cache_response(
    cache_read_input_tokens: int,
    cache_creation_input_tokens: int,
) -> dict[str, object]:
    usage: Final = {
        "completion_tokens": 117,
        "prompt_tokens": 1549,
        "total_tokens": 1666,
        "completion_tokens_details": None,
        "prompt_tokens_details": {
            "cached_tokens": 0,
            "cache_creation_tokens": cache_creation_input_tokens,
        },
        "cache_read_input_tokens": cache_read_input_tokens,
        "cache_creation_input_tokens": cache_creation_input_tokens,
    }
    return _databricks_chat_response("claude-3-7-sonnet", usage)


def _databricks_streaming_chat_chunks() -> tuple[str, ...]:
    return (
        json.dumps(
            {
                "id": "chatcmpl_8a7075d1-956e-4960-b3a6-892cd4649ff3",
                "object": "chat.completion.chunk",
                "created": 1726469651,
                "model": "dbrx-instruct-071224",
                "choices": [{"delta": {"role": "assistant", "content": "Hello"}, "finish_reason": None}],
                "usage": {"prompt_tokens": 230, "completion_tokens": 1, "total_tokens": 231},
            }
        ),
        json.dumps(
            {
                "id": "chatcmpl_8a7075d1-956e-4960-b3a6-892cd4649ff3",
                "object": "chat.completion.chunk",
                "created": 1726469651,
                "model": "dbrx-instruct-071224",
                "choices": [{"delta": {"content": " world"}, "finish_reason": None}],
                "usage": {"prompt_tokens": 230, "completion_tokens": 1, "total_tokens": 231},
            }
        ),
        json.dumps(
            {
                "id": "chatcmpl_8a7075d1-956e-4960-b3a6-892cd4649ff3",
                "object": "chat.completion.chunk",
                "created": 1726469651,
                "model": "dbrx-instruct-071224",
                "choices": [{"delta": {"content": "!"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 230, "completion_tokens": 1, "total_tokens": 231},
            }
        ),
    )


def _assert_databricks_request(request: httpx.Request, expected_url: str, api_key: str) -> None:
    assert request.headers["Content-Type"] == "application/json"
    assert request.headers["Authorization"] == f"Bearer {api_key}"
    assert str(request.url) == expected_url


def test_transform_choices():
    config = DatabricksConfig()
    databricks_choices = [
        {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "reasoning",
                        "summary": [
                            {
                                "type": "summary_text",
                                "text": "i'm thinking.",
                                "signature": "ErcBCkgIAhABGAIiQMadog2CAJc8YJdce2Cmqvk0MFB+gGt4OyaH4c3l9p9v+0TKhYcNGliFkxddhCVkYR8zz8oaO1f3cHaEmYXN5SISDGAaomDR7CaTrhZxURoMbOR7AfFuHcIdVXFSIjC9ZamSyhzMg3maOtq2QHLXr6Z7tv0dut2S0Icdqk4g7MOFTSnCc0jA7lvnJyjI0wMqHR05PoVXEDSQjAV6NcUFkzFzp34z0xVMaK/VatCT",
                            }
                        ],
                    },
                    {"type": "text", "text": "# 5 Question and Answer Pairs"},
                ],
            },
            "index": 0,
            "finish_reason": "stop",
        }
    ]

    choices = config._transform_dbrx_choices(choices=databricks_choices)

    assert len(choices) == 1
    assert choices[0].message.content == "# 5 Question and Answer Pairs"
    assert choices[0].message.reasoning_content == "i'm thinking."
    assert choices[0].message.thinking_blocks is not None
    assert choices[0].message.tool_calls is None


def test_transform_choices_without_signature():
    """
    Test that the transformation works correctly when the signature field is missing
    from the summary, which occurs with new Databricks Foundation Models like
    databricks-gpt-oss-20b and databricks-gpt-oss-120b.
    """
    config = DatabricksConfig()
    databricks_choices = [
        {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "reasoning",
                        "summary": [
                            {
                                "type": "summary_text",
                                "text": "i'm thinking without signature.",
                                # Note: no signature field here
                            }
                        ],
                    },
                    {"type": "text", "text": "Response without signature"},
                ],
            },
            "index": 0,
            "finish_reason": "stop",
        }
    ]

    # This should not raise a KeyError for missing signature
    choices = config._transform_dbrx_choices(choices=databricks_choices)

    assert len(choices) == 1
    assert choices[0].message.content == "Response without signature"
    assert choices[0].message.reasoning_content == "i'm thinking without signature."
    assert choices[0].message.thinking_blocks is not None
    assert len(choices[0].message.thinking_blocks) == 1

    # Verify the thinking block was created successfully without signature
    thinking_block = choices[0].message.thinking_blocks[0]
    assert thinking_block["type"] == "thinking"
    assert thinking_block["thinking"] == "i'm thinking without signature."


def test_convert_anthropic_tool_to_databricks_tool_with_description():
    config = DatabricksConfig()
    anthropic_tool = {
        "name": "test_tool",
        "description": "test description",
        "input_schema": {"type": "object", "properties": {"test": {"type": "string"}}},
    }

    databricks_tool = config.convert_anthropic_tool_to_databricks_tool(anthropic_tool)

    assert databricks_tool is not None
    assert databricks_tool["type"] == "function"
    assert databricks_tool["function"]["description"] == "test description"


def test_convert_anthropic_tool_to_databricks_tool_without_description():
    config = DatabricksConfig()
    anthropic_tool = {
        "name": "test_tool",
        "input_schema": {"type": "object", "properties": {"test": {"type": "string"}}},
    }

    databricks_tool = config.convert_anthropic_tool_to_databricks_tool(anthropic_tool)

    assert databricks_tool is not None
    assert databricks_tool["type"] == "function"
    assert databricks_tool["function"].get("description") is None


def test_transform_choices_with_citations():
    config = DatabricksConfig()
    databricks_choices = [
        {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "Blue",
                        "citations": [
                            {
                                "type": "char_location",
                                "cited_text": "The sky is blue.",
                                "document_index": 0,
                                "document_title": "My Document",
                                "start_char_index": 0,
                                "end_char_index": 50,
                            }
                        ],
                    }
                ],
            },
            "index": 0,
            "finish_reason": "stop",
        }
    ]

    choices = config._transform_dbrx_choices(choices=databricks_choices)

    assert choices[0].message.provider_specific_fields == {
        "citations": [
            [
                {
                    "type": "char_location",
                    "cited_text": "The sky is blue.",
                    "document_index": 0,
                    "document_title": "My Document",
                    "start_char_index": 0,
                    "end_char_index": 50,
                    "supported_text": "Blue",
                }
            ]
        ]
    }


def _databricks_reasoning_chunk(chunk_id: str, summaries: list[dict[str, str]], text: str | None = None) -> dict:
    content: Final = [{"type": "reasoning", "summary": summaries}] + ([{"type": "text", "text": text}] if text else [])
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "databricks-qwen",
        "choices": [{"delta": {"role": "assistant", "content": content}, "index": 0, "finish_reason": None}],
    }


def test_streamed_reasoning_summaries_accumulate_in_the_openai_sdk_stream_state():
    """`client.chat.completions.stream()` runs every delta through the OpenAI SDK's `ChatCompletionStreamState`,
    which raises `RuntimeError: Expected list delta entry to have an \`index\` key` on the second chunk unless each
    streamed `thinking_blocks` entry carries its list position"""
    iterator: Final = DatabricksChatResponseIterator(None, sync_stream=True)
    chunks: Final = (
        _databricks_reasoning_chunk("c1", [{"type": "summary_text", "text": "Step 1. "}]),
        _databricks_reasoning_chunk("c1", [{"type": "summary_text", "text": "Step 2.", "signature": "sig-a"}]),
        _databricks_reasoning_chunk(
            "c1",
            [{"type": "summary_text", "text": "", "signature": ""}, {"type": "summary_text", "text": "Step 3."}],
            text="391",
        ),
    )

    state: Final = ChatCompletionStreamState()
    for chunk in chunks:
        state.handle_chunk(ChatCompletionChunk.model_validate(iterator.chunk_parser(chunk).model_dump()))
    message: Final = state.get_final_completion().choices[0].message.model_dump()

    assert message["content"] == "391"
    assert message["thinking_blocks"] == [
        {"type": "thinking", "thinking": "Step 1. Step 2.", "signature": "sig-a", "index": 0},
        {"type": "thinking", "thinking": "Step 3.", "signature": "", "index": 1},
    ]


def test_chunk_parser_with_citation():
    iterator = DatabricksChatResponseIterator(None, sync_stream=True)
    chunk = {
        "id": "1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test",
        "choices": [
            {
                "delta": {
                    "content": [
                        {
                            "type": "text",
                            "text": "",
                            "citations": [
                                {
                                    "type": "char_location",
                                    "cited_text": "The sky is blue.",
                                    "document_index": 0,
                                    "document_title": "My Document",
                                    "start_char_index": 0,
                                    "end_char_index": 50,
                                }
                            ],
                        }
                    ],
                },
                "index": 0,
                "finish_reason": None,
            }
        ],
    }

    parsed = iterator.chunk_parser(chunk)
    assert parsed.choices[0].delta.provider_specific_fields == {
        "citation": {
            "type": "char_location",
            "cited_text": "The sky is blue.",
            "document_index": 0,
            "document_title": "My Document",
            "start_char_index": 0,
            "end_char_index": 50,
        }
    }


def test_sanitize_empty_content_pops_none():
    message = {"role": "user", "content": None}
    _sanitize_empty_content(message)
    assert "content" not in message


def test_sanitize_empty_content_pops_empty_string():
    message = {"role": "user", "content": ""}
    _sanitize_empty_content(message)
    assert "content" not in message


def test_sanitize_empty_content_pops_single_empty_text_block():
    message = {"role": "user", "content": [{"type": "text", "text": ""}]}
    _sanitize_empty_content(message)
    assert "content" not in message


def test_sanitize_empty_content_filters_empty_blocks_keeps_non_empty():
    message = {
        "role": "user",
        "content": [
            {"type": "text", "text": ""},
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": "  "},
        ],
    }
    _sanitize_empty_content(message)
    assert message["content"] == [{"type": "text", "text": "Hello"}]


def test_transform_messages_sanitizes_empty_content():
    config = DatabricksConfig()
    messages = [
        {"role": "user", "content": [{"type": "text", "text": ""}]},
        {"role": "user", "content": "Hi"},
    ]
    result = config.transform_messages(messages=messages, model="databricks-claude", is_async=False)
    assert "content" not in result[0]
    assert result[1]["content"] == "Hi"


def test_transform_messages_drops_the_prefill_prefix_flag():
    """Databricks rejects unknown message keys, so a continuation prefill reaches Claude without ``prefix``."""
    messages = [
        {"role": "user", "content": "How do transformers work?"},
        {"role": "assistant", "content": "Transformers use", "prefix": True},
    ]

    result = DatabricksConfig().transform_messages(
        messages=messages, model="databricks-claude-sonnet-4-6", is_async=False
    )

    assert result[-1] == {"role": "assistant", "content": "Transformers use"}
    assert messages[-1]["prefix"] is True


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("databricks-claude-sonnet-5-5", id="claude"),
        pytest.param("databricks-meta-llama-3-3-70b-instruct", id="non-claude"),
    ],
)
@pytest.mark.parametrize(
    "function_payload",
    [
        pytest.param({"name": "get_time", "arguments": ""}, id="empty-string"),
        pytest.param({"name": "get_time", "arguments": "   "}, id="whitespace-only"),
        pytest.param({"name": "get_time", "arguments": None}, id="none"),
        pytest.param({"name": "get_time"}, id="omitted"),
    ],
)
def test_transform_messages_normalizes_empty_tool_call_arguments(
    model: str,
    function_payload: dict[str, object],
) -> None:
    messages: Final = [
        {"role": "user", "content": "What time is it?"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": copy.deepcopy(function_payload)},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "12:00 UTC"},
    ]
    original: Final = copy.deepcopy(messages)

    result: Final = DatabricksConfig().transform_messages(messages=messages, model=model, is_async=False)

    assert result == [
        {"role": "user", "content": "What time is it?"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "12:00 UTC"},
    ]
    assert messages == original


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("databricks-claude-sonnet-5-5", id="claude"),
        pytest.param("databricks-meta-llama-3-3-70b-instruct", id="non-claude"),
    ],
)
@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param('{"city": "Madrid"}', id="json-object"),
        pytest.param("{}", id="empty-json-object"),
    ],
)
def test_transform_messages_preserves_non_empty_tool_call_arguments_and_plain_messages(
    model: str,
    arguments: str,
) -> None:
    messages: Final = [
        {"role": "user", "content": "What is the weather in Madrid?"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": arguments}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny in Madrid."},
    ]
    original: Final = copy.deepcopy(messages)

    result: Final = DatabricksConfig().transform_messages(messages=messages, model=model, is_async=False)

    assert result == original
    assert messages == original


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        pytest.param(
            "databricks-claude-sonnet-5-5",
            [
                {"role": "user", "content": "Run both tools"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call_empty", "type": "function", "function": {"name": "ping", "arguments": "{}"}},
                        {
                            "id": "call_param",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"x": 1}'},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "call_empty", "content": "pong"},
                {"role": "tool", "tool_call_id": "call_param", "content": "found"},
            ],
            id="claude",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [
                {"role": "user", "content": "Run both tools"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call_empty", "type": "function", "function": {"name": "ping", "arguments": "{}"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "call_empty", "content": "pong"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_param",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"x": 1}'},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "call_param", "content": "found"},
            ],
            id="non-claude",
        ),
    ],
)
def test_transform_messages_normalizes_only_empty_arguments_in_mixed_parallel_tool_calls(
    model: str,
    expected: list[dict[str, object]],
) -> None:
    messages: Final = [
        {"role": "user", "content": "Run both tools"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_empty", "type": "function", "function": {"name": "ping", "arguments": ""}},
                {"id": "call_param", "type": "function", "function": {"name": "lookup", "arguments": '{"x": 1}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_empty", "content": "pong"},
        {"role": "tool", "tool_call_id": "call_param", "content": "found"},
    ]
    original: Final = copy.deepcopy(messages)

    result: Final = DatabricksConfig().transform_messages(messages=messages, model=model, is_async=False)

    assert result == expected
    assert messages == original


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("databricks-claude-sonnet-5-5", id="claude"),
        pytest.param("databricks-meta-llama-3-3-70b-instruct", id="non-claude"),
    ],
)
def test_transform_messages_normalizes_basemodel_tool_calls_in_dict_message(model: str) -> None:
    tool_call: Final = ChatCompletionMessageToolCall(
        id="call_1",
        type="function",
        function=Function(name="get_time", arguments=""),
    )
    messages: Final = [
        {"role": "user", "content": "What time is it?"},
        {"role": "assistant", "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "12:00 UTC"},
    ]

    result: Final = DatabricksConfig().transform_messages(messages=messages, model=model, is_async=False)

    assert result == [
        {"role": "user", "content": "What time is it?"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "12:00 UTC"},
    ]
    assert tool_call.function.arguments == ""
    assert messages[1]["tool_calls"][0] is tool_call


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("databricks-claude-sonnet-5-5", id="claude"),
        pytest.param("databricks-meta-llama-3-3-70b-instruct", id="non-claude"),
    ],
)
def test_transform_messages_normalizes_tuple_tool_calls(model: str) -> None:
    messages: Final = [
        {"role": "user", "content": "What time is it?"},
        {
            "role": "assistant",
            "tool_calls": ({"id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": ""}},),
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "12:00 UTC"},
    ]
    original: Final = copy.deepcopy(messages)

    result: Final = DatabricksConfig().transform_messages(messages=messages, model=model, is_async=False)

    assert result == [
        {"role": "user", "content": "What time is it?"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "12:00 UTC"},
    ]
    assert messages == original
    assert isinstance(messages[1]["tool_calls"], tuple)


def test_transform_request_preserves_unity_model_service_name():
    config = DatabricksConfig()
    result = config.transform_request(
        model="system.ai.kimi-k3",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert result["model"] == "system.ai.kimi-k3"


@pytest.mark.parametrize(
    "model,messages,optional_params,expected_content",
    [
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [{"role": "user", "content": [{"type": "text", "text": "Reply in JSON"}]}],
            {"response_format": {"type": "json_object"}},
            "Reply in JSON",
            id="user",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [{"role": "system", "content": [{"type": "text", "text": "Reply in JSON"}]}],
            {"response_format": {"type": "json_object"}},
            "Reply in JSON",
            id="system",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [{"role": "assistant", "content": [{"type": "text", "text": "Reply in JSON"}]}],
            {"response_format": {"type": "json_object"}},
            "Reply in JSON",
            id="assistant",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "content": [{"type": "text", "text": "Reply in JSON"}],
                }
            ],
            {"response_format": {"type": "json_object"}},
            "Reply in JSON",
            id="tool",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Reply in JSON", "cache_control": {"type": "ephemeral"}}],
                }
            ],
            {"response_format": {"type": "json_object"}},
            [{"type": "text", "text": "Reply in JSON", "cache_control": {"type": "ephemeral"}}],
            id="cache-control",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Reply in JSON"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
                    ],
                }
            ],
            {"response_format": {"type": "json_object"}},
            [
                {"type": "text", "text": "Reply in JSON"},
                {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
            ],
            id="text-and-image",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [{"role": "user", "content": "Reply in JSON"}],
            {"response_format": {"type": "json_object"}},
            "Reply in JSON",
            id="plain-string",
        ),
        pytest.param(
            "databricks-claude-sonnet-5",
            [{"role": "user", "content": [{"type": "text", "text": "Reply in JSON"}]}],
            {"response_format": {"type": "json_object"}},
            [{"type": "text", "text": "Reply in JSON"}],
            id="claude",
        ),
    ],
)
def test_transform_request_collapses_single_plain_text_block_for_non_claude_models(
    model: str,
    messages: list[AllMessageValues],
    optional_params: dict[str, object],
    expected_content: object,
) -> None:
    config: Final[DatabricksConfig] = DatabricksConfig()
    result: Final[dict[str, object]] = TypeAdapter(dict[str, object]).validate_python(
        config.transform_request(  # pyright: ignore[reportUnknownMemberType]  # inherited hook is untyped
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )
    )
    outgoing_messages: Final[list[dict[str, object]]] = TypeAdapter(list[dict[str, object]]).validate_python(
        result["messages"]
    )

    assert outgoing_messages == [{**messages[0], "content": expected_content}]


_TWO_TEXT_BLOCKS: Final = [{"type": "text", "text": "Reply"}, {"type": "text", "text": " in JSON"}]
_JSON_OBJECT: Final = {"response_format": {"type": "json_object"}}
_IMAGE_BLOCK: Final = {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}
_CACHED_BLOCK: Final = {"type": "text", "text": " in JSON", "cache_control": {"type": "ephemeral"}}


def _outgoing_messages(
    model: str, messages: list[AllMessageValues], optional_params: dict[str, object], drop_params: bool = False
) -> list[dict[str, object]]:
    request: Final = TypeAdapter(dict[str, object]).validate_python(
        DatabricksConfig().transform_request(  # pyright: ignore[reportUnknownMemberType]  # inherited hook is untyped
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params={"drop_params": True} if drop_params else {},
            headers={},
        )
    )
    return TypeAdapter(list[dict[str, object]]).validate_python(request["messages"])


@pytest.mark.parametrize(
    "model,messages,optional_params,expected_content",
    [
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [{"role": "user", "content": _TWO_TEXT_BLOCKS}],
            _JSON_OBJECT,
            "Reply in JSON",
            id="json-object-two-blocks-joined",
        ),
        pytest.param(
            "databricks-qwen35-122b-a10b",
            [{"role": "user", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B json"}] * 2}],
            _JSON_OBJECT,
            "AB jsonAB json",
            id="json-object-four-blocks-joined-as-sent",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [{"role": "user", "content": _TWO_TEXT_BLOCKS}],
            {},
            _TWO_TEXT_BLOCKS,
            id="no-response-format-stays-list",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [{"role": "user", "content": _TWO_TEXT_BLOCKS}],
            {"response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": {"type": "object"}}}},
            _TWO_TEXT_BLOCKS,
            id="json-schema-stays-list",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [{"role": "user", "content": [{"type": "text", "text": "Reply"}, _CACHED_BLOCK]}],
            _JSON_OBJECT,
            [{"type": "text", "text": "Reply"}, _CACHED_BLOCK],
            id="json-object-cache-control-stays-list",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [{"role": "user", "content": "Reply in JSON", "cache_control": {"type": "ephemeral"}}],
            _JSON_OBJECT,
            [{"type": "text", "text": "Reply in JSON", "cache_control": {"type": "ephemeral"}}],
            id="json-object-message-cache-control-stays-block",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            [{"role": "user", "content": [{"type": "text", "text": "Reply in JSON"}, _IMAGE_BLOCK]}],
            _JSON_OBJECT,
            [{"type": "text", "text": "Reply in JSON"}, _IMAGE_BLOCK],
            id="json-object-text-and-image-stays-list",
        ),
        pytest.param(
            "databricks-claude-sonnet-5",
            [{"role": "user", "content": _TWO_TEXT_BLOCKS}],
            _JSON_OBJECT,
            _TWO_TEXT_BLOCKS,
            id="json-object-claude-stays-list",
        ),
        pytest.param(
            "system.ai.deepseek-v4-flash-0731",
            [{"role": "user", "content": _TWO_TEXT_BLOCKS}],
            _JSON_OBJECT,
            "Reply in JSON",
            id="json-object-ai-gateway-model-joined",
        ),
        pytest.param(
            "openai-gpt-external",
            [{"role": "user", "content": _TWO_TEXT_BLOCKS}],
            _JSON_OBJECT,
            _TWO_TEXT_BLOCKS,
            id="json-object-external-endpoint-stays-list",
        ),
    ],
)
def test_transform_request_joins_plain_text_blocks_only_for_hosted_non_claude_json_object(
    model: str,
    messages: list[AllMessageValues],
    optional_params: dict[str, object],
    expected_content: object,
) -> None:
    assert _outgoing_messages(model, messages, optional_params) == [{"role": "user", "content": expected_content}]


@pytest.mark.parametrize("response_format", [None, {"type": "json_object"}], ids=["no-response-format", "json-object"])
def test_transform_request_rejects_a_text_block_whose_text_is_a_truthy_non_string(
    response_format: dict[str, str] | None,
) -> None:
    with pytest.raises(DatabricksException) as error:
        _outgoing_messages(
            "databricks-meta-llama-3-3-70b-instruct",
            [{"role": "user", "content": [{"type": "text", "text": "Reply in JSON"}, {"type": "text", "text": 7}]}],
            {} if response_format is None else {"response_format": response_format},
        )

    assert error.value.status_code == 400


def test_transform_request_accepts_an_openai_message_object_in_history() -> None:
    earlier_answer: Final = ChatCompletionMessage(role="assistant", content="Earlier answer")

    outgoing: Final = _outgoing_messages(
        "databricks-meta-llama-3-3-70b-instruct",
        [
            {"role": "user", "content": "Earlier question"},
            cast(AllMessageValues, earlier_answer),  # cast-ok: SDK callers pass response messages back as history
            {"role": "user", "content": "Next question"},
        ],
        {},
    )

    assert [message.get("content") for message in outgoing] == ["Earlier question", "Earlier answer", "Next question"]


@pytest.mark.parametrize(
    "trailing_turns",
    [
        pytest.param([], id="message-object-is-the-last-message"),
        pytest.param(
            [{"role": "assistant", "content": "", "reasoning_content": "Plan."}],
            id="message-object-is-exposed-by-a-dropped-reasoning-turn",
        ),
    ],
)
def test_transform_request_json_object_accepts_an_openai_message_object_in_history(
    trailing_turns: list[AllMessageValues],
) -> None:
    earlier_answer: Final = ChatCompletionMessage(role="assistant", content="Earlier answer in JSON")

    outgoing: Final = _outgoing_messages(
        "databricks-gpt-oss-120b",
        [
            {"role": "user", "content": "Earlier question"},
            cast(AllMessageValues, earlier_answer),  # cast-ok: SDK callers pass response messages back as history
            *trailing_turns,
        ],
        _JSON_OBJECT,
    )

    assert outgoing == [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer in JSON"},
    ]


def test_transform_request_json_object_keeps_earlier_turns_as_sent() -> None:
    earlier_turn: Final[AllMessageValues] = {
        "role": "user",
        "content": [{"type": "text", "text": "Code: A"}, {"type": "text", "text": "BC"}],
    }
    reply: Final[AllMessageValues] = {"role": "assistant", "content": "Got it."}

    assert _outgoing_messages(
        "databricks-meta-llama-3-3-70b-instruct",
        [earlier_turn, reply, {"role": "user", "content": _TWO_TEXT_BLOCKS}],
        _JSON_OBJECT,
    ) == [earlier_turn, reply, {"role": "user", "content": "Reply in JSON"}]


def test_transform_request_json_object_joins_a_trailing_system_run_and_keeps_its_break() -> None:
    messages: Final[list[AllMessageValues]] = [
        {"role": "user", "content": "Say hi"},
        {"role": "system", "content": [{"type": "text", "text": "Alpha"}, {"type": "text", "text": " rule."}]},
        {"role": "system", "content": _TWO_TEXT_BLOCKS},
    ]

    assert _outgoing_messages("databricks-meta-llama-3-3-70b-instruct", messages, _JSON_OBJECT) == [
        {"role": "user", "content": "Say hi"},
        {"role": "system", "content": "Alpha rule.\n\nReply in JSON"},
    ]


_CACHED_TEXT_AND_IMAGE: Final = [{**_CACHED_BLOCK, "text": "Reply in JSON"}, _IMAGE_BLOCK]


@pytest.mark.parametrize(
    "message,expected",
    [
        pytest.param(
            {"role": "user", "content": [{"type": "text", "text": "Reply"}, _CACHED_BLOCK]},
            {"role": "user", "content": "Reply in JSON"},
            id="block-cache-control-dropped-and-joined",
        ),
        pytest.param(
            {"role": "user", "content": "Reply in JSON", "cache_control": {"type": "ephemeral"}},
            {"role": "user", "content": "Reply in JSON"},
            id="message-cache-control-dropped",
        ),
        pytest.param(
            {"role": "user", "content": _CACHED_TEXT_AND_IMAGE},
            {"role": "user", "content": _CACHED_TEXT_AND_IMAGE},
            id="image-keeps-cache-control",
        ),
    ],
)
def test_transform_request_json_object_drops_last_message_cache_control_under_drop_params(
    message: AllMessageValues, expected: dict[str, object]
) -> None:
    assert _outgoing_messages("databricks-meta-llama-3-3-70b-instruct", [message], _JSON_OBJECT, drop_params=True) == [
        expected
    ]


_THINKING_BLOCK: Final = {"type": "thinking", "thinking": "Plan the reply.", "signature": "sig"}


def _reasoning_summary_block(text: str) -> dict[str, object]:
    return {"type": "reasoning", "summary": [{"type": "summary_text", "text": text}]}


@pytest.mark.parametrize(
    "model,dropped_turn,expected",
    [
        pytest.param(
            "databricks-gemini-2-5-pro",
            {"role": "assistant", "content": "", "thinking_blocks": [_THINKING_BLOCK]},
            [{"role": "user", "content": "Reply in JSON"}],
            id="gemini-still-drops-a-thinking-only-turn",
        ),
        pytest.param(
            "databricks-gpt-5",
            {"role": "assistant", "content": None, "reasoning_content": "Plan."},
            [{"role": "user", "content": "Reply in JSON"}],
            id="gpt-5-still-drops-a-reasoning-only-turn",
        ),
        pytest.param(
            "databricks-meta-llama-3-3-70b-instruct",
            {"role": "assistant", "content": [{"type": "text", "text": " "}]},
            [{"role": "user", "content": "Reply in JSON"}],
            id="blank-text-part-still-dropped",
        ),
        pytest.param(
            "databricks-gpt-oss-120b",
            {"role": "assistant", "content": "", "thinking_blocks": [_THINKING_BLOCK]},
            [{"role": "user", "content": "Reply in JSON"}],
            id="hosted-trailing-thinking-only-turn-is-dropped-not-replayed",
        ),
        pytest.param(
            "databricks-gpt-oss-120b",
            {"role": "assistant", "content": None, "reasoning_content": "Plan."},
            [{"role": "user", "content": "Reply in JSON"}],
            id="hosted-trailing-reasoning-only-turn-is-dropped-not-replayed",
        ),
    ],
)
def test_transform_request_json_object_joins_the_message_before_a_dropped_assistant_turn(
    model: str,
    dropped_turn: AllMessageValues,
    expected: list[dict[str, object]],
) -> None:
    """Databricks reads the json_object "json" check off the last message sent, so a trailing assistant turn
    with nothing but reasoning is dropped for every model and the turn before it carries the instruction."""
    assert (
        _outgoing_messages(
            model,
            [{"role": "user", "content": _TWO_TEXT_BLOCKS}, dropped_turn],
            _JSON_OBJECT,
        )
        == expected
    )


def test_transform_request_json_object_keeps_a_system_run_split_by_a_replayed_assistant_turn() -> None:
    """A thinking-only assistant turn that will be replayed is not predicted as dropped, so the system
    run it sits in stays split (the earlier system message is left untouched) while the trailing system
    message still gets the json instruction."""
    earlier_turn: Final[AllMessageValues] = {
        "role": "user",
        "content": [{"type": "text", "text": "Say"}, {"type": "text", "text": " hi"}],
    }
    system_alpha: Final[AllMessageValues] = {
        "role": "system",
        "content": [{"type": "text", "text": "Alpha"}, {"type": "text", "text": " rule."}],
    }
    messages: Final[list[AllMessageValues]] = [
        earlier_turn,
        system_alpha,
        {"role": "assistant", "content": "", "thinking_blocks": [_THINKING_BLOCK]},
        {"role": "system", "content": _TWO_TEXT_BLOCKS},
    ]

    assert _outgoing_messages("databricks-gpt-oss-120b", messages, _JSON_OBJECT) == [
        earlier_turn,
        system_alpha,
        {"role": "assistant", "content": [_reasoning_summary_block("Plan the reply.")]},
        {"role": "system", "content": "Reply in JSON"},
    ]


def test_transform_request_json_object_still_joins_a_system_run_split_by_a_dropped_assistant_turn() -> None:
    """For a model that drops reasoning (Gemini), the thinking-only turn is still predicted as dropped,
    so the system run around it is joined exactly as before."""
    earlier_turn: Final[AllMessageValues] = {
        "role": "user",
        "content": [{"type": "text", "text": "Say"}, {"type": "text", "text": " hi"}],
    }
    messages: Final[list[AllMessageValues]] = [
        earlier_turn,
        {"role": "system", "content": [{"type": "text", "text": "Alpha"}, {"type": "text", "text": " rule."}]},
        {"role": "assistant", "content": "", "thinking_blocks": [_THINKING_BLOCK]},
        {"role": "system", "content": _TWO_TEXT_BLOCKS},
    ]

    assert _outgoing_messages("databricks-gemini-2-5-pro", messages, _JSON_OBJECT) == [
        earlier_turn,
        {"role": "system", "content": "Alpha rule.\n\nReply in JSON"},
    ]


@pytest.mark.parametrize(
    "content,expected_content",
    [
        pytest.param(
            [{"type": "text", "text": "Reply in JSON"}, {"type": "text", "text": "\n\n"}],
            "Reply in JSON",
            id="one-non-blank-part-goes-out-as-before",
        ),
        pytest.param(
            [{"type": "text", "text": "Reply"}, {"type": "text", "text": " "}, {"type": "text", "text": "in JSON"}],
            "Reply in JSON",
            id="blank-separator-between-parts-kept",
        ),
    ],
)
def test_transform_request_json_object_joins_only_two_or_more_non_blank_parts(
    content: list[object], expected_content: str
) -> None:
    assert _outgoing_messages(
        "databricks-meta-llama-3-3-70b-instruct", [{"role": "user", "content": content}], _JSON_OBJECT
    ) == [{"role": "user", "content": expected_content}]


def test_transform_request_json_object_keeps_message_cache_control_parts_as_sent_without_drop_params() -> None:
    message: Final[AllMessageValues] = {
        "role": "user",
        "content": _TWO_TEXT_BLOCKS,
        "cache_control": {"type": "ephemeral"},
    }

    assert _outgoing_messages("databricks-meta-llama-3-3-70b-instruct", [message], {}) == _outgoing_messages(
        "databricks-meta-llama-3-3-70b-instruct", [message], _JSON_OBJECT
    )


def test_transform_request_json_object_reads_the_global_drop_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)

    assert _outgoing_messages(
        "databricks-meta-llama-3-3-70b-instruct",
        [{"role": "user", "content": [{"type": "text", "text": "Reply"}, _CACHED_BLOCK]}],
        _JSON_OBJECT,
    ) == [{"role": "user", "content": "Reply in JSON"}]


def test_transform_request_strips_thinking_blocks_and_reasoning_content():
    """Regression for LIT-6762: replaying an assistant turn that litellm decorated with
    `thinking_blocks` / `reasoning_content` made Databricks 400 with
    'messages.N.thinking_blocks: Extra inputs are not permitted'."""
    config = DatabricksConfig()
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "Hello! How can I help?",
            "thinking_blocks": [
                {"type": "thinking", "thinking": "greet briefly", "signature": "sig_abc", "cache_control": {}}
            ],
            "reasoning_content": "greet briefly",
            "provider_specific_fields": {"foo": "bar"},
        },
        {"role": "user", "content": "thanks"},
    ]

    result = config.transform_request(
        model="databricks-claude-opus-5",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert result[1] == {"role": "assistant", "content": "Hello! How can I help?"}
    assert not any(
        key in message
        for message in result
        for key in ("thinking_blocks", "reasoning_content", "provider_specific_fields")
    )
    assert "thinking_blocks" in messages[1]


def test_transform_request_drops_thinking_only_assistant_turn_but_keeps_tool_call_turn():
    """A replayed thinking-only assistant turn has nothing left once `thinking_blocks` are stripped, so it must be
    dropped instead of being sent as a bare {"role": "assistant"}. A thinking + tool_use turn keeps its tool_calls."""
    config = DatabricksConfig()
    tool_call = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "thinking_blocks": [{"type": "thinking", "thinking": "hmm", "signature": "sig_1"}],
            "reasoning_content": "hmm",
        },
        {"role": "user", "content": "again"},
        {
            "role": "assistant",
            "content": None,
            "thinking_blocks": [{"type": "thinking", "thinking": "call f", "signature": "sig_2"}],
            "reasoning_content": "call f",
            "tool_calls": [tool_call],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]

    result = config.transform_request(
        model="databricks-claude-opus-5",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert result == [
        {"role": "user", "content": "hi"},
        {"role": "user", "content": "again"},
        {"role": "assistant", "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]


# Hosted FMAPI reasoning models: they accept Databricks's public `reasoning` content block on replay.
_HOSTED_REASONING_MODELS: Final = [
    "system.ai.glm-5-4",
    "databricks-glm-5-4",
    "databricks-kimi-k3-1-pro",
    "databricks-gpt-oss-120b",
]
# Models whose Databricks translator or upstream 400s on unsigned replayed reasoning.
_NO_REPLAY_MODELS: Final = [
    "databricks-claude-opus-5",
    "databricks-gemini-2-5-pro",
    "databricks-gpt-5",
    "databricks-o3",
    "gpt-5-mini",
    "databricks-grok-4-7",
    "system.ai.grok-4-7",
    "grok-latest",
    "databricks-qwen3-next-80b-a3b-instruct",
    "databricks-meta-llama-3-3-70b-instruct",
    "my-custom-serving-endpoint",
]


@pytest.mark.parametrize("model", _HOSTED_REASONING_MODELS)
def test_transform_request_replays_reasoning_content_as_a_reasoning_block_for_hosted_models(model: str) -> None:
    """Hosted FMAPI reasoning models must see prior assistant reasoning replayed as Databricks's public
    `reasoning` content block, or multi-turn conversations lose the earlier reasoning entirely."""
    config: Final = DatabricksConfig()
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "Hello! How can I help?",
            "reasoning_content": "greet briefly",
        },
        {"role": "user", "content": "thanks"},
    ]

    result: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert result[1]["content"] == [
        _reasoning_summary_block("greet briefly"),
        {"type": "text", "text": "Hello! How can I help?"},
    ]
    assert not any(
        key in message
        for message in result
        for key in ("reasoning_content", "thinking_blocks", "provider_specific_fields")
    )


@pytest.mark.parametrize("model", _HOSTED_REASONING_MODELS)
def test_transform_request_prepends_the_reasoning_block_to_existing_content_blocks(model: str) -> None:
    config: Final = DatabricksConfig()
    messages: Final = [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "answer"}],
            "reasoning_content": "why",
        },
        {"role": "user", "content": "ok"},
    ]

    result: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert result[0]["content"] == [
        _reasoning_summary_block("why"),
        {"type": "text", "text": "answer"},
    ]


@pytest.mark.parametrize("model", _HOSTED_REASONING_MODELS)
def test_transform_request_keeps_tool_calls_with_the_replayed_reasoning_block(model: str) -> None:
    config: Final = DatabricksConfig()
    tool_call: Final = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    messages: Final = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call],
            "reasoning_content": "call f",
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]

    result: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert result == [
        {
            "role": "assistant",
            "content": [_reasoning_summary_block("call f")],
            "tool_calls": [tool_call],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]


@pytest.mark.parametrize("model", _HOSTED_REASONING_MODELS)
def test_transform_request_preserves_a_thinking_only_assistant_turn_for_hosted_models(model: str) -> None:
    """A replayed thinking-only assistant turn must survive as a reasoning block for hosted models, not be
    dropped the way it still is for Claude, whose upstream 400s on unsigned thinking."""
    config: Final = DatabricksConfig()
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": "hmm",
            "thinking_blocks": [{"type": "thinking", "thinking": "hmm", "signature": "sig_1"}],
        },
        {"role": "user", "content": "again"},
    ]

    result: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert result == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [_reasoning_summary_block("hmm")]},
        {"role": "user", "content": "again"},
    ]


@pytest.mark.parametrize("model", _HOSTED_REASONING_MODELS)
def test_transform_request_replays_reasoning_from_provider_specific_fields(model: str) -> None:
    config: Final = DatabricksConfig()
    messages: Final = [
        {
            "role": "assistant",
            "content": "answer",
            "provider_specific_fields": {"reasoning_content": "why"},
        }
    ]

    result: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert result[0]["content"] == [
        _reasoning_summary_block("why"),
        {"type": "text", "text": "answer"},
    ]
    assert "provider_specific_fields" not in result[0]


@pytest.mark.parametrize("model", _HOSTED_REASONING_MODELS)
def test_transform_request_replays_reasoning_from_thinking_blocks(model: str) -> None:
    config: Final = DatabricksConfig()
    messages: Final = [
        {
            "role": "assistant",
            "content": "answer",
            "thinking_blocks": [
                {"type": "thinking", "thinking": "part 1", "signature": "sig_1"},
                {"type": "thinking", "thinking": "part 2", "signature": "sig_2"},
            ],
        }
    ]

    result: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert result[0]["content"] == [
        _reasoning_summary_block("part 1\npart 2"),
        {"type": "text", "text": "answer"},
    ]
    assert "thinking_blocks" not in result[0]


@pytest.mark.parametrize("model", _HOSTED_REASONING_MODELS)
def test_transform_request_does_not_duplicate_an_existing_reasoning_block(model: str) -> None:
    config: Final = DatabricksConfig()
    existing_block: Final = _reasoning_summary_block("already there")
    messages: Final = [
        {
            "role": "assistant",
            "content": [existing_block, {"type": "text", "text": "answer"}],
            "reasoning_content": "fresh reasoning",
        }
    ]

    result: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert result[0]["content"] == [existing_block, {"type": "text", "text": "answer"}]


@pytest.mark.parametrize("model", _HOSTED_REASONING_MODELS)
def test_transform_request_skips_an_empty_reasoning_content(model: str) -> None:
    config: Final = DatabricksConfig()
    messages: Final = [
        {"role": "assistant", "content": "answer", "reasoning_content": ""},
        {"role": "assistant", "content": None, "reasoning_content": "   "},
    ]

    result: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    # The first turn keeps its plain content; the second has nothing left to send and is dropped.
    assert result == [{"role": "assistant", "content": "answer"}]


@pytest.mark.parametrize("model", _NO_REPLAY_MODELS)
def test_transform_request_still_strips_replayed_reasoning_for_partner_models(model: str) -> None:
    """Claude and Gemini translators mint empty signatures for unsigned reasoning, and OpenAI partner
    models reject replayed reasoning outright, so these keep the LIT-6762 stripping behavior."""
    config: Final = DatabricksConfig()
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "Hello! How can I help?",
            "reasoning_content": "greet briefly",
            "thinking_blocks": [{"type": "thinking", "thinking": "greet briefly", "signature": "sig_abc"}],
        },
        {"role": "user", "content": "thanks"},
    ]

    result: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert result[1]["content"] == "Hello! How can I help?"
    assert not any(
        key in message
        for message in result
        for key in ("reasoning_content", "thinking_blocks", "provider_specific_fields")
    )
    assert not any(
        isinstance(block, dict) and block.get("type") == "reasoning"
        for message in result
        for block in (message["content"] if isinstance(message["content"], list) else [])
    )


@pytest.mark.parametrize("model", _HOSTED_REASONING_MODELS + _NO_REPLAY_MODELS)
def test_transform_request_strips_reasoning_content_from_user_messages(model: str) -> None:
    config: Final = DatabricksConfig()
    messages: Final = [{"role": "user", "content": "hi", "reasoning_content": "not for user messages"}]

    result: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert result == [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "model,expected",
    [
        ("databricks-glm-5-4", True),
        ("system.ai.kimi-k3-1-pro", True),
        ("databricks-qwen35-122b-a10b", True),
        ("databricks-deepseek-v4-pro-0813", True),
        ("databricks-gpt-oss-120b", True),
        ("system.ai.gpt-oss-120b", True),
        ("gpt-oss-20b", True),
        ("databricks-llama-4-maverick", False),
        ("databricks-qwen3-next-80b-a3b-instruct", False),
        ("databricks-cohere-embed-english", False),
        ("my-custom-serving-endpoint", False),
        ("databricks-claude-opus-5", False),
        ("databricks-gemini-2-5-pro", False),
        ("databricks-gpt-5", False),
        ("system.ai.gpt-5-mini", False),
        ("gpt-5", False),
        ("gpt-4o", False),
        ("databricks-gpt-4-1", False),
        ("databricks-o3", False),
        ("databricks-o4-mini", False),
        ("o1-preview", False),
        ("chatgpt-4o-latest", False),
        ("databricks-grok-4-6", False),
        ("databricks-grok-4-7", False),
        ("system.ai.grok-4-7", False),
        ("grok-latest", False),
    ],
)
def test_should_replay_reasoning_as_content_block_by_model_family(model: str, expected: bool) -> None:
    """Only hosted models known to reason replay it, and `gpt-oss` must not be mistaken for an OpenAI partner model."""
    assert _should_replay_reasoning_as_content_block(model) is expected


def _parallel_tool_calls():
    return [
        {
            "id": "call_A",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
        },
        {
            "id": "call_B",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
        },
    ]


def _assert_every_tool_message_follows_tool_calls(messages):
    for index, message in enumerate(messages):
        if message.get("role") == "tool":
            previous = messages[index - 1] if index > 0 else {}
            assert previous.get("role") == "assistant" and previous.get("tool_calls"), (
                f"tool message at index {index} is not preceded by an assistant message with tool_calls: {messages}"
            )


def _declared_tool_call_ids(messages):
    return sorted(
        call["id"]
        for message in messages
        if message.get("role") == "assistant" and message.get("tool_calls")
        for call in message["tool_calls"]
    )


def test_transform_request_splits_parallel_tool_calls_for_gpt():
    """Regression for LIT-3984: Databricks 400s with 'messages with role tool must
    be a response to a preceeding message with tool_calls' because parallel tool
    calls send consecutive tool messages. Each result must be re-paired with an
    assistant tool_calls message holding only its matching call."""
    config = DatabricksConfig()
    messages = [
        {"role": "user", "content": "weather in SF and NYC?"},
        {"role": "assistant", "content": "checking", "tool_calls": _parallel_tool_calls()},
        {"role": "tool", "tool_call_id": "call_A", "content": "sunny"},
        {"role": "tool", "tool_call_id": "call_B", "content": "rainy"},
    ]

    result = config.transform_request(
        model="gpt-5.4-mini",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    _assert_every_tool_message_follows_tool_calls(result)
    assert _declared_tool_call_ids(result) == ["call_A", "call_B"]
    assistant_tool_call_messages = [m for m in result if m.get("role") == "assistant" and m.get("tool_calls")]
    assert all(len(m["tool_calls"]) == 1 for m in assistant_tool_call_messages), (
        "each split assistant message must declare exactly one tool call"
    )
    tool_messages = [m for m in result if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == ["call_A", "call_B"]
    for tool_message, assistant_message in zip(tool_messages, assistant_tool_call_messages):
        assert assistant_message["tool_calls"][0]["id"] == tool_message["tool_call_id"]


def test_transform_request_pairs_out_of_order_parallel_results():
    config = DatabricksConfig()
    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "checking", "tool_calls": _parallel_tool_calls()},
        {"role": "tool", "tool_call_id": "call_B", "content": "rainy"},
        {"role": "tool", "tool_call_id": "call_A", "content": "sunny"},
    ]

    result = config.transform_request(
        model="gpt-5.4-mini",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    _assert_every_tool_message_follows_tool_calls(result)
    for index, message in enumerate(result):
        if message.get("role") == "tool":
            assert result[index - 1]["tool_calls"][0]["id"] == message["tool_call_id"]


def test_transform_request_leaves_single_tool_call_untouched():
    config = DatabricksConfig()
    messages = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_A",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_A", "content": "sunny"},
    ]

    result = config.transform_request(
        model="gpt-5.4-mini",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert len(result) == 3
    _assert_every_tool_message_follows_tool_calls(result)
    assert _declared_tool_call_ids(result) == ["call_A"]


def test_transform_request_does_not_drop_tool_calls_on_incomplete_results():
    config = DatabricksConfig()
    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "checking", "tool_calls": _parallel_tool_calls()},
        {"role": "tool", "tool_call_id": "call_A", "content": "sunny"},
        {"role": "user", "content": "thanks"},
    ]

    result = config.transform_request(
        model="gpt-5.4-mini",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert _declared_tool_call_ids(result) == ["call_A", "call_B"]


def test_transform_request_keeps_parallel_tool_calls_for_claude():
    config = DatabricksConfig()
    messages = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "checking", "tool_calls": _parallel_tool_calls()},
        {"role": "tool", "tool_call_id": "call_A", "content": "sunny"},
        {"role": "tool", "tool_call_id": "call_B", "content": "rainy"},
    ]

    result = config.transform_request(
        model="databricks-claude-3-7-sonnet",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )["messages"]

    assert len([m for m in result if m.get("role") == "assistant"]) == 1


def test_databricks_config_probes_capabilities_under_databricks_namespace():
    """Inherited AnthropicConfig capability probes read ``self.custom_llm_provider``;
    without this override they probed the ``anthropic`` cost-map namespace and
    ignored the exact ``databricks/databricks-claude-*`` entries."""
    assert DatabricksConfig().custom_llm_provider == "databricks"


@pytest.mark.parametrize(
    "model, expected_thinking, expected_output_config",
    [
        ("databricks-claude-opus-4-8", {"type": "adaptive"}, {"effort": "high"}),
        ("databricks-claude-opus-4-6", {"type": "enabled", "budget_tokens": 4096}, None),
    ],
    ids=["adaptive_only_upgrades_to_adaptive", "legacy_capable_forwards_verbatim"],
)
def test_map_openai_params_upgrades_legacy_thinking_on_adaptive_only_claude(
    model, expected_thinking, expected_output_config
):
    mapped = DatabricksConfig().map_openai_params(
        non_default_params={"thinking": {"type": "enabled", "budget_tokens": 4096}},
        optional_params={},
        model=model,
        drop_params=False,
    )
    assert mapped["thinking"] == expected_thinking
    assert mapped.get("output_config") == expected_output_config


def _map_reasoning_effort(model: str, reasoning_effort: str):
    return DatabricksConfig().map_openai_params(
        non_default_params={"reasoning_effort": reasoning_effort},
        optional_params={},
        model=model,
        drop_params=False,
    )


def test_claude_translates_reasoning_effort_to_thinking(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-claude-3-7-sonnet", "low")
    assert params.get("thinking") == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    }
    assert "reasoning_effort" not in params


def test_adaptive_claude_translates_reasoning_effort_to_output_config(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-claude-opus-4-7", "high")
    assert params.get("thinking") == {"type": "adaptive", "display": "summarized"}
    assert params.get("output_config") == {"effort": "high"}
    assert "reasoning_effort" not in params


def test_unmapped_claude_endpoint_still_translates(_use_local_model_cost_map):
    params = _map_reasoning_effort("my-claude-serving-endpoint", "low")
    assert params.get("thinking") == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    }
    assert "reasoning_effort" not in params


def test_gemini_2_5_low_translates_to_thinking_budget(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-gemini-2-5-flash", "low")
    assert params.get("thinking") == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    }
    assert "reasoning_effort" not in params


def test_gemini_2_5_medium_translates_to_thinking_budget(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-gemini-2-5-flash", "medium")
    assert params.get("thinking") == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    }
    assert "reasoning_effort" not in params


def test_gemini_2_5_high_translates_to_thinking_budget(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-gemini-2-5-flash", "high")
    assert params.get("thinking") == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    }
    assert "reasoning_effort" not in params


def test_gemini_2_5_pro_translates_to_thinking_budget(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-gemini-2-5-pro", "high")
    assert params.get("thinking") == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    }
    assert "reasoning_effort" not in params


def test_gemini_2_5_with_dot_notation_translates(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-gemini-2.5-flash", "low")
    assert params.get("thinking") == {
        "type": "enabled",
        "budget_tokens": DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    }
    assert "reasoning_effort" not in params


def test_gemini_2_0_does_not_match(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-gemini-2-0-flash", "low")
    assert "thinking" not in params
    assert params.get("reasoning_effort") == "low"


def test_gemini_2_5_none_drops_thinking_and_reasoning_effort(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-gemini-2-5-flash", "none")
    assert "thinking" not in params
    assert "reasoning_effort" not in params


def test_gemini_3_passes_reasoning_effort_through(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-gemini-3-1-pro", "low")
    assert params.get("reasoning_effort") == "low"
    assert "thinking" not in params


def test_gpt_5_passes_reasoning_effort_through(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-gpt-5-1", "low")
    assert params.get("reasoning_effort") == "low"
    assert "thinking" not in params


def test_gpt_oss_passes_reasoning_effort_through(_use_local_model_cost_map):
    params = _map_reasoning_effort("databricks-gpt-oss-120b", "high")
    assert params.get("reasoning_effort") == "high"
    assert "thinking" not in params


def _streaming_chunk(usage=None, choices=None):
    base = {
        "id": "chatcmpl-test",
        "created": 1234567890,
        "model": "databricks-claude-sonnet-5",
        "choices": [{"delta": {"content": "hi"}}] if choices is None else choices,
    }
    return base if usage is None else {**base, "usage": usage}


@pytest.mark.parametrize(
    "cache_read, cache_creation, expected_cached, expected_written",
    [
        (12002, 0, 12002, 0),
        (0, 12002, 0, 12002),
    ],
    ids=["warm_cache_read", "cold_cache_write"],
)
def test_chunk_parser_surfaces_prompt_cache_usage(cache_read, cache_creation, expected_cached, expected_written):
    iterator = DatabricksChatResponseIterator(streaming_response=None, sync_stream=True)

    result = iterator.chunk_parser(
        _streaming_chunk(
            usage={
                "prompt_tokens": 12011,
                "completion_tokens": 8,
                "total_tokens": 12019,
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_creation,
            }
        )
    )

    assert result.usage is not None
    assert result.usage.prompt_tokens == 12011
    assert result.usage.completion_tokens == 8
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == expected_cached
    assert result.usage._cache_creation_input_tokens == expected_written


def test_chunk_parser_surfaces_usage_only_final_chunk():
    """stream_options={"include_usage": True} emits a trailing chunk whose choices
    list is empty; usage must still reach the caller."""
    iterator = DatabricksChatResponseIterator(streaming_response=None, sync_stream=True)

    result = iterator.chunk_parser(
        _streaming_chunk(
            usage={
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "total_tokens": 105,
                "cache_read_input_tokens": 90,
            },
            choices=[],
        )
    )

    assert result.choices == []
    assert result.usage is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 90


def test_chunk_parser_without_usage_still_parses_content():
    iterator = DatabricksChatResponseIterator(streaming_response=None, sync_stream=True)

    result = iterator.chunk_parser(_streaming_chunk())

    assert result.id == "chatcmpl-test"
    assert result.model == "databricks-claude-sonnet-5"
    assert result.choices[0]["delta"]["content"] == "hi"


@pytest.mark.parametrize("reasoning_key", ["reasoning_content", "reasoning"])
def test_transform_choices_surfaces_top_level_reasoning_content(reasoning_key: str) -> None:
    config = DatabricksConfig()
    databricks_choices = [
        {
            "message": {
                "role": "assistant",
                "content": "391",
                reasoning_key: "We need answer just number. 17*23=391.",
            },
            "index": 0,
            "finish_reason": "stop",
        }
    ]

    choices = config._transform_dbrx_choices(choices=databricks_choices)

    assert choices[0].message.content == "391"
    assert choices[0].message.reasoning_content == "We need answer just number. 17*23=391."
    assert getattr(choices[0].message, "thinking_blocks", None) is None


def test_transform_choices_parses_think_tags_in_string_content():
    config = DatabricksConfig()
    databricks_choices = [
        {
            "message": {"role": "assistant", "content": "<think>17 times 23</think>391"},
            "index": 0,
            "finish_reason": "stop",
        }
    ]

    choices = config._transform_dbrx_choices(choices=databricks_choices)

    assert choices[0].message.content == "391"
    assert choices[0].message.reasoning_content == "17 times 23"


def test_transform_choices_prefers_reasoning_blocks_over_top_level_field():
    config = DatabricksConfig()
    databricks_choices = [
        {
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "from block"}]},
                    {"type": "text", "text": "391"},
                ],
                "reasoning_content": "from field",
            },
            "index": 0,
            "finish_reason": "stop",
        }
    ]

    choices = config._transform_dbrx_choices(choices=databricks_choices)

    assert choices[0].message.reasoning_content == "from block"
    assert choices[0].message.content == "391"


@pytest.mark.parametrize("reasoning_key", ["reasoning_content", "reasoning"])
def test_chunk_parser_surfaces_top_level_reasoning_delta(reasoning_key: str) -> None:
    iterator = DatabricksChatResponseIterator(None, sync_stream=True)
    chunk = {
        "id": "1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "lit-qa-deepseek-v4-flash",
        "choices": [
            {
                "delta": {"role": "assistant", "content": None, reasoning_key: "We need answer"},
                "index": 0,
                "finish_reason": None,
            }
        ],
    }

    parsed = iterator.chunk_parser(chunk)

    assert parsed.choices[0].delta.reasoning_content == "We need answer"
    assert parsed.choices[0].delta.content is None


def test_completion_merges_leading_system_and_developer_messages_for_chat_template_models(
    respx_mock: respx.MockRouter,
):
    upstream: Final = respx_mock.post("https://example.databricks.test/serving-endpoints/chat/completions").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": "my-custom-model",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Answer"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
            },
        )
    )

    response: Final = litellm.completion(
        model="databricks/my-custom-model",
        messages=[
            {"role": "system", "content": "You are terse."},
            {"role": "developer", "content": "Skills: none."},
            {"role": "user", "content": "Hello"},
        ],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="fake-databricks-api-key",
        num_retries=0,
    )

    assert upstream.call_count == 1
    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body["messages"] == [
        {"role": "system", "content": "You are terse.\n\nSkills: none."},
        {"role": "user", "content": "Hello"},
    ]
    assert response.choices[0].message.content == "Answer"


def test_completion_merges_system_messages_when_one_has_empty_content(respx_mock: respx.MockRouter):
    upstream: Final = respx_mock.post("https://example.databricks.test/serving-endpoints/chat/completions").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": "my-custom-model",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Answer"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
            },
        )
    )

    litellm.completion(
        model="databricks/my-custom-model",
        messages=[
            {"role": "system", "content": "You are terse."},
            {"role": "system", "content": ""},
            {"role": "user", "content": "Hello"},
        ],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="fake-databricks-api-key",
        num_retries=0,
    )

    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body["messages"] == [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Hello"},
    ]


def test_chunk_parser_relays_the_served_service_tier():
    iterator = DatabricksChatResponseIterator(streaming_response=None, sync_stream=True)

    with_tier: Final = iterator.chunk_parser({**_streaming_chunk(), "service_tier": "priority"})
    assert with_tier.model_dump()["service_tier"] == "priority"

    without_tier: Final = iterator.chunk_parser(_streaming_chunk())
    assert getattr(without_tier, "service_tier", None) is None


def test_completions_with_sync_http_handler(monkeypatch):
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    sync_handler = HTTPHandler()
    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_chat_response()

    expected_response_json = {
        **mock_chat_response(),
        **{
            "model": "databricks/dbrx-instruct-071224",
        },
    }

    messages = [{"role": "user", "content": "How are you?"}]

    with patch.object(HTTPHandler, "post", return_value=mock_response) as mock_post:
        response = litellm.completion(
            model="databricks/dbrx-instruct-071224",
            messages=messages,
            client=sync_handler,
            temperature=0.5,
            extraparam="testpassingextraparam",
        )

        assert mock_post.call_args.kwargs["headers"]["Content-Type"] == "application/json"
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == f"Bearer {api_key}"
        assert mock_post.call_args.kwargs["url"] == f"{base_url}/chat/completions"
        assert mock_post.call_args.kwargs["stream"] == False

        actual_data = json.loads(mock_post.call_args.kwargs["data"])  # Deserialize the actual data
        expected_data = {
            "model": "dbrx-instruct-071224",
            "messages": messages,
            "temperature": 0.5,
            "extraparam": "testpassingextraparam",
        }
        assert actual_data == expected_data, f"Unexpected JSON data: {actual_data}"


def test_completions_with_async_http_handler(monkeypatch):
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    async_handler = AsyncHTTPHandler()
    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_chat_response()

    expected_response_json = {
        **mock_chat_response(),
        **{
            "model": "databricks/dbrx-instruct-071224",
        },
    }

    messages = [{"role": "user", "content": "How are you?"}]

    with patch.object(AsyncHTTPHandler, "post", return_value=mock_response) as mock_post:
        response = asyncio.run(
            litellm.acompletion(
                model="databricks/dbrx-instruct-071224",
                messages=messages,
                client=async_handler,
                temperature=0.5,
                extraparam="testpassingextraparam",
            )
        )

        assert mock_post.call_args.kwargs["headers"]["Content-Type"] == "application/json"
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == f"Bearer {api_key}"
        assert mock_post.call_args.kwargs["url"] == f"{base_url}/chat/completions"
        assert mock_post.call_args.kwargs["stream"] == False

        actual_data = json.loads(mock_post.call_args.kwargs["data"])  # Deserialize the actual data
        expected_data = {
            "model": "dbrx-instruct-071224",
            "messages": messages,
            "temperature": 0.5,
            "extraparam": "testpassingextraparam",
        }
        assert actual_data == expected_data, f"Unexpected JSON data: {actual_data}"


def test_completions_streaming_with_sync_http_handler(monkeypatch):
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    sync_handler = HTTPHandler()

    messages = [{"role": "user", "content": "How are you?"}]
    mock_response = mock_http_handler_chat_streaming_response()

    with patch.object(HTTPHandler, "post", return_value=mock_response) as mock_post:
        response_stream: CustomStreamWrapper = litellm.completion(
            model="databricks/dbrx-instruct-071224",
            messages=messages,
            client=sync_handler,
            temperature=0.5,
            extraparam="testpassingextraparam",
            stream=True,
        )
        response = list(response_stream)
        assert "dbrx-instruct-071224" in str(response)
        assert "chatcmpl" in str(response)
        assert len(response) == 4

        assert mock_post.call_args.kwargs["headers"]["Content-Type"] == "application/json"
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == f"Bearer {api_key}"
        assert mock_post.call_args.kwargs["url"] == f"{base_url}/chat/completions"
        assert mock_post.call_args.kwargs["stream"] == True

        actual_data = json.loads(mock_post.call_args.kwargs["data"])  # Deserialize the actual data
        expected_data = {
            "model": "dbrx-instruct-071224",
            "messages": messages,
            "temperature": 0.5,
            "stream": True,
            "extraparam": "testpassingextraparam",
        }
        assert actual_data == expected_data, f"Unexpected JSON data: {actual_data}"


def test_completions_streaming_with_async_http_handler(monkeypatch):
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    async_handler = AsyncHTTPHandler()

    messages = [{"role": "user", "content": "How are you?"}]
    mock_response = mock_http_handler_chat_async_streaming_response()

    with patch.object(AsyncHTTPHandler, "post", return_value=mock_response) as mock_post:
        response_stream: CustomStreamWrapper = asyncio.run(
            litellm.acompletion(
                model="databricks/dbrx-instruct-071224",
                messages=messages,
                client=async_handler,
                temperature=0.5,
                extraparam="testpassingextraparam",
                stream=True,
            )
        )

        # Use async list gathering for the response
        async def gather_responses():
            return [item async for item in response_stream]

        response = asyncio.run(gather_responses())
        assert "dbrx-instruct-071224" in str(response)
        assert "chatcmpl" in str(response)
        assert len(response) == 4

        assert mock_post.call_args.kwargs["headers"]["Content-Type"] == "application/json"
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == f"Bearer {api_key}"
        assert mock_post.call_args.kwargs["url"] == f"{base_url}/chat/completions"
        assert mock_post.call_args.kwargs["stream"] == True

        actual_data = json.loads(mock_post.call_args.kwargs["data"])  # Deserialize the actual data
        expected_data = {
            "model": "dbrx-instruct-071224",
            "messages": messages,
            "temperature": 0.5,
            "stream": True,
            "extraparam": "testpassingextraparam",
        }
        assert actual_data == expected_data, f"Unexpected JSON data: {actual_data}"


def test_embeddings_with_sync_http_handler(monkeypatch):
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    sync_handler = HTTPHandler()
    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_embedding_response()

    inputs = ["Hello", "World"]

    with patch.object(HTTPHandler, "post", return_value=mock_response) as mock_post:
        response = litellm.embedding(
            model="databricks/bge-large-en-v1.5",
            input=inputs,
            client=sync_handler,
            extraparam="testpassingextraparam",
        )
        assert response.to_dict() == mock_embedding_response()

        mock_post.assert_called_once_with(
            f"{base_url}/embeddings",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": f"litellm/{version}",
            },
            data=json.dumps(
                {
                    "model": "bge-large-en-v1.5",
                    "input": inputs,
                    "extraparam": "testpassingextraparam",
                }
            ),
        )


def test_embeddings_with_async_http_handler(monkeypatch):
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    async_handler = AsyncHTTPHandler()
    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_embedding_response()

    inputs = ["Hello", "World"]

    with patch.object(AsyncHTTPHandler, "post", return_value=mock_response) as mock_post:
        response = asyncio.run(
            litellm.aembedding(
                model="databricks/bge-large-en-v1.5",
                input=inputs,
                client=async_handler,
                extraparam="testpassingextraparam",
            )
        )
        assert response.to_dict() == mock_embedding_response()

        mock_post.assert_called_once_with(
            f"{base_url}/embeddings",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": f"litellm/{version}",
            },
            data=json.dumps(
                {
                    "model": "bge-large-en-v1.5",
                    "input": inputs,
                    "extraparam": "testpassingextraparam",
                }
            ),
        )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_databricks_embeddings(sync_mode, monkeypatch):
    """
    Test Databricks embeddings with instruction parameter in both sync and async modes using mocked HTTP responses.
    """
    import openai

    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_embedding_response()

    inputs = ["good morning from litellm"]
    instruction = "Represent this sentence for searching relevant passages:"

    litellm.set_verbose = True
    litellm.drop_params = True

    if sync_mode:
        sync_handler = HTTPHandler()
        with patch.object(HTTPHandler, "post", return_value=mock_response) as mock_post:
            response = litellm.embedding(
                model="databricks/databricks-bge-large-en",
                input=inputs,
                instruction=instruction,
                client=sync_handler,
            )

            openai.types.CreateEmbeddingResponse.model_validate(response.model_dump(), strict=True)

            mock_post.assert_called_once_with(
                f"{base_url}/embeddings",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": f"litellm/{version}",
                },
                data=json.dumps(
                    {
                        "model": "databricks-bge-large-en",
                        "input": inputs,
                        "instruction": instruction,
                    }
                ),
            )
    else:
        async_handler = AsyncHTTPHandler()
        with patch.object(AsyncHTTPHandler, "post", return_value=mock_response) as mock_post:
            response = await litellm.aembedding(
                model="databricks/databricks-bge-large-en",
                input=inputs,
                instruction=instruction,
                client=async_handler,
            )

            openai.types.CreateEmbeddingResponse.model_validate(response.model_dump(), strict=True)

            mock_post.assert_called_once_with(
                f"{base_url}/embeddings",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": f"litellm/{version}",
                },
                data=json.dumps(
                    {
                        "model": "databricks-bge-large-en",
                        "input": inputs,
                        "instruction": instruction,
                    }
                ),
            )


def test_completion_with_prompt_caching_anthropic_model_repeat(monkeypatch):
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    sync_handler = HTTPHandler()
    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_chat_response_anthropic_prompt_caching_repeat()

    mock_text = "example text" * 512
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a helpful assistant that explains the content of the given text.",
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": mock_text,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]

    with patch.object(HTTPHandler, "post", return_value=mock_response) as mock_post:
        response = litellm.completion(
            model="databricks/databricks-claude-3-7-sonnet",
            messages=messages,
            client=sync_handler,
            temperature=0.5,
            extraparam="testpassingextraparam",
        )
        assert mock_post.call_args.kwargs["headers"]["Content-Type"] == "application/json"
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == f"Bearer {api_key}"
        assert mock_post.call_args.kwargs["url"] == f"{base_url}/chat/completions"
        assert mock_post.call_args.kwargs["stream"] == False

        # TODO: add test for entire expected output schema in the future
        # Check the response object returned from litellm.completion()
        assert "claude-3-7-sonnet" in response["model"]
        assert response["usage"]["cache_read_input_tokens"] == 1545
        assert response["usage"]["cache_creation_input_tokens"] == 0
        assert response["usage"]["prompt_tokens"] == 1549
        assert response["usage"]["completion_tokens"] == 117
        assert response["usage"]["total_tokens"] == 1666


def test_completion_with_prompt_caching_nonanthropic_model(monkeypatch):
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    sync_handler = HTTPHandler()
    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_chat_response_nonanthropic_prompt_caching()

    mock_text = "example text" * 512
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a helpful assistant that explains the content of the given text.",
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": mock_text,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]

    with patch.object(HTTPHandler, "post", return_value=mock_response) as mock_post:
        response = litellm.completion(
            model="databricks/databricks-gpt-oss-20b",
            messages=messages,
            client=sync_handler,
            temperature=0.5,
            extraparam="testpassingextraparam",
        )
        assert mock_post.call_args.kwargs["headers"]["Content-Type"] == "application/json"
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == f"Bearer {api_key}"
        assert mock_post.call_args.kwargs["url"] == f"{base_url}/chat/completions"
        assert mock_post.call_args.kwargs["stream"] == False

        # TODO: add test for entire expected output schema in the future
        # Check the response object returned from litellm.completion()
        assert "gpt-oss-20b" in response["model"]
        assert ("cache_read_input_tokens" not in response["usage"]) or response["usage"]["cache_read_input_tokens"] in [
            0,
            None,
        ]
        assert ("cache_creation_input_tokens" not in response["usage"]) or response["usage"][
            "cache_creation_input_tokens"
        ] in [0, None]
        assert response["usage"]["prompt_tokens"] == 1638
        assert response["usage"]["completion_tokens"] == 500
        assert response["usage"]["total_tokens"] == 2138


@pytest.mark.parametrize(
    "model",
    ["databricks/databricks-claude-3-7-sonnet"],
)
def test_databricks_anthropic_function_call_with_no_schema(model, monkeypatch):
    """
    Test function calling with tools that have no parameters schema using mocked HTTP responses.
    Relevant Issue: https://github.com/BerriAI/litellm/issues/6012
    """
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    mock_response_data = {
        "id": "chatcmpl-abc123",
        "object": "chat.completion",
        "created": 1699896916,
        "model": "databricks-claude-3-7-sonnet",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_abc123",
                            "type": "function",
                            "function": {
                                "name": "get_current_weather",
                                "arguments": "{}",
                            },
                        }
                    ],
                },
                "logprobs": None,
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 10,
            "total_tokens": 60,
        },
    }

    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_response_data

    sync_handler = HTTPHandler()

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get the current weather in New York",
            },
        }
    ]
    messages = [{"role": "user", "content": "What is the current temperature in New York?"}]

    with patch.object(HTTPHandler, "post", return_value=mock_response):
        response = litellm.completion(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            client=sync_handler,
        )

        assert response.choices[0].message.tool_calls is not None
        assert len(response.choices[0].message.tool_calls) == 1
        assert response.choices[0].message.tool_calls[0].function.name == "get_current_weather"


def test_databricks_anthropic_user_string_content_cache_injection(monkeypatch):
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    sync_handler = HTTPHandler()
    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_chat_response_anthropic_prompt_caching()

    mock_text = "example text" * 512
    messages = [
        {"role": "system", "content": "You are an expert summarizer."},
        {"role": "user", "content": mock_text},
    ]
    cache_control_injection_points = [{"location": "message", "role": "user"}]

    with patch.object(HTTPHandler, "post", return_value=mock_response) as mock_post:
        response = litellm.completion(
            model="databricks/databricks-claude-3-7-sonnet",
            messages=messages,
            client=sync_handler,
            temperature=0.5,
            cache_control_injection_points=cache_control_injection_points,
            extraparam="testpassingextraparam",
        )
        assert mock_post.call_args.kwargs["headers"]["Content-Type"] == "application/json"
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == f"Bearer {api_key}"
        assert mock_post.call_args.kwargs["url"] == f"{base_url}/chat/completions"
        assert mock_post.call_args.kwargs["stream"] == False

        # TODO: add test for entire expected output schema in the future
        # Check the response object returned from litellm.completion()
        assert "claude-3-7-sonnet" in response["model"]
        assert response["usage"]["cache_read_input_tokens"] == 0
        assert response["usage"]["cache_creation_input_tokens"] == 1545
        assert response["usage"]["prompt_tokens"] == 1549
        assert response["usage"]["completion_tokens"] == 117
        assert response["usage"]["total_tokens"] == 1666


def test_databricks_anthropic_system_string_content_cache_injection(monkeypatch):
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    sync_handler = HTTPHandler()
    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_chat_response_anthropic_prompt_caching()

    mock_text = "example text" * 512
    messages = [
        {"role": "system", "content": mock_text},
        {"role": "user", "content": "You are an expert summarizer."},
    ]
    cache_control_injection_points = [{"location": "message", "role": "system"}]

    with patch.object(HTTPHandler, "post", return_value=mock_response) as mock_post:
        response = litellm.completion(
            model="databricks/databricks-claude-3-7-sonnet",
            messages=messages,
            client=sync_handler,
            temperature=0.5,
            cache_control_injection_points=cache_control_injection_points,
            extraparam="testpassingextraparam",
        )
        assert mock_post.call_args.kwargs["headers"]["Content-Type"] == "application/json"
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == f"Bearer {api_key}"
        assert mock_post.call_args.kwargs["url"] == f"{base_url}/chat/completions"
        assert mock_post.call_args.kwargs["stream"] == False

        # TODO: add test for entire expected output schema in the future
        # Check the response object returned from litellm.completion()
        assert "claude-3-7-sonnet" in response["model"]
        assert response["usage"]["cache_read_input_tokens"] == 0
        assert response["usage"]["cache_creation_input_tokens"] == 1545
        assert response["usage"]["prompt_tokens"] == 1549
        assert response["usage"]["completion_tokens"] == 117
        assert response["usage"]["total_tokens"] == 1666


def test_databricks_anthropic_system_string_content_cache_injection_not_enough_tokens(
    monkeypatch,
):
    base_url = "https://my.workspace.cloud.databricks.com/serving-endpoints"
    api_key = "dapimykey"
    monkeypatch.setenv("DATABRICKS_API_BASE", base_url)
    monkeypatch.setenv("DATABRICKS_API_KEY", api_key)

    sync_handler = HTTPHandler()
    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = mock_chat_response_anthropic_prompt_caching_not_enough_tokens()

    mock_text = "example text" * 512
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant that explains the content of the given text.",
        },
        {"role": "user", "content": mock_text},
    ]
    cache_control_injection_points = [{"location": "message", "role": "system"}]

    with patch.object(HTTPHandler, "post", return_value=mock_response) as mock_post:
        response = litellm.completion(
            model="databricks/databricks-claude-3-7-sonnet",
            messages=messages,
            client=sync_handler,
            temperature=0.5,
            cache_control_injection_points=cache_control_injection_points,
            extraparam="testpassingextraparam",
        )
        assert mock_post.call_args.kwargs["headers"]["Content-Type"] == "application/json"
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == f"Bearer {api_key}"
        assert mock_post.call_args.kwargs["url"] == f"{base_url}/chat/completions"
        assert mock_post.call_args.kwargs["stream"] == False

        # TODO: add test for entire expected output schema in the future
        # Check the response object returned from litellm.completion()
        assert "claude-3-7-sonnet" in response["model"]
        assert response["usage"]["cache_read_input_tokens"] == 0
        assert response["usage"]["cache_creation_input_tokens"] == 0
        assert response["usage"]["prompt_tokens"] == 1549
        assert response["usage"]["completion_tokens"] == 117
        assert response["usage"]["total_tokens"] == 1666


def mock_chat_response() -> Dict[str, Any]:
    return {
        "id": "chatcmpl_3f78f09a-489c-4b8d-a587-f162c7497891",
        "object": "chat.completion",
        "created": 1726285449,
        "model": "dbrx-instruct-071224",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello! I'm an AI assistant. I'm doing well. How can I help?",
                    "function_call": None,
                    "tool_calls": None,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 230,
            "completion_tokens": 38,
            "completion_tokens_details": None,
            "total_tokens": 268,
            "prompt_tokens_details": None,
        },
        "system_fingerprint": None,
    }


def mock_chat_response_anthropic_prompt_caching() -> Dict[str, Any]:
    return {
        "id": "msg_01234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "object": "chat.completion",
        "created": 1761118943,
        "model": "claude-3-7-sonnet",  # Mock model name for testing
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "I notice that you've provided a repetitive text that simply repeats \"example text\" many times rather than actual content to summarize. \n\nTo provide you with a meaningful summary, I would need:\n- Actual substantive text with real information, arguments, or narrative\n- Content that has key points, themes, or conclusions to extract\n- Material with varying ideas or concepts to synthesize\n\nCould you please share the actual text you'd like me to summarize? I'm ready to help once you provide content with real information to work with.",
                    "refusal": None,
                    "function_call": None,
                    "tool_calls": None,
                    "annotations": None,
                    "audio": None,
                },
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {
            "completion_tokens": 117,
            "prompt_tokens": 1549,
            "total_tokens": 1666,
            "completion_tokens_details": None,
            "prompt_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "text_tokens": None,
                "image_tokens": None,
                "cache_creation_tokens": 1545,
            },
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 1545,
        },
        "service_tier": None,
        "system_fingerprint": None,
    }


def mock_chat_response_anthropic_prompt_caching_not_enough_tokens() -> Dict[str, Any]:
    return {
        "id": "msg_01234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "object": "chat.completion",
        "created": 1761118943,
        "model": "claude-3-7-sonnet",  # Mock model name for testing
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "I notice that you've provided a repetitive text that simply repeats \"example text\" many times rather than actual content to summarize. \n\nTo provide you with a meaningful summary, I would need:\n- Actual substantive text with real information, arguments, or narrative\n- Content that has key points, themes, or conclusions to extract\n- Material with varying ideas or concepts to synthesize\n\nCould you please share the actual text you'd like me to summarize? I'm ready to help once you provide content with real information to work with.",
                    "refusal": None,
                    "function_call": None,
                    "tool_calls": None,
                    "annotations": None,
                    "audio": None,
                },
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {
            "completion_tokens": 117,
            "prompt_tokens": 1549,
            "total_tokens": 1666,
            "completion_tokens_details": None,
            "prompt_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "text_tokens": None,
                "image_tokens": None,
                "cache_creation_tokens": 0,
            },
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
        "service_tier": None,
        "system_fingerprint": None,
    }


def mock_chat_response_anthropic_prompt_caching_repeat() -> Dict[str, Any]:
    return {
        "id": "msg_01234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "object": "chat.completion",
        "created": 1761118943,
        "model": "claude-3-7-sonnet",  # Mock model name for testing
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "I notice that you've provided a repetitive text that simply repeats \"example text\" many times rather than actual content to summarize. \n\nTo provide you with a meaningful summary, I would need:\n- Actual substantive text with real information, arguments, or narrative\n- Content that has key points, themes, or conclusions to extract\n- Material with varying ideas or concepts to synthesize\n\nCould you please share the actual text you'd like me to summarize? I'm ready to help once you provide content with real information to work with.",
                    "refusal": None,
                    "function_call": None,
                    "tool_calls": None,
                    "annotations": None,
                    "audio": None,
                },
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {
            "completion_tokens": 117,
            "prompt_tokens": 1549,
            "total_tokens": 1666,
            "completion_tokens_details": None,
            "prompt_tokens_details": {
                "audio_tokens": None,
                "cached_tokens": 0,
                "text_tokens": None,
                "image_tokens": None,
                "cache_creation_tokens": 1545,
            },
            "cache_read_input_tokens": 1545,
            "cache_creation_input_tokens": 0,
        },
        "service_tier": None,
        "system_fingerprint": None,
    }


def mock_chat_response_nonanthropic_prompt_caching() -> Dict[str, Any]:
    return {
        "id": "msg_01234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "object": "chat.completion",
        "created": 1761119150,
        "model": "gpt-oss-20b",  # Mock model nama for testing
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "reasoning",
                            "summary": [
                                {
                                    "type": "summary_text",
                                    "text": "The user just posted a block of text repeated: \"example textexample\" many times. It is unclear what they want. The instruction says: \"You are a helpful assistant that explains the content of the given text.\" So I need to explain the content.\n\nThe content is basically a repeated phrase 'example textexample' many times, possibly a demonstration of repeated words or filler text. Perhaps they test that the assistant enumerates or condenses. Should I explain that it is a repeated phrase used maybe as placeholder text? It looks like a placeholder or filler. Could say that it's essentially nonsense.\n\nExplain that the text consists of the word \"example\" concatenated with \"text\" repeated many times. It's not meaningful content. Might indicate filler text for page layout.\n\nAlternatively, explain why repeated 'example textexample' (without whitespace in some places?) is repeated. This could be a test. The user probably expects a response like: \"It says 'example textexample' several times.\" So I should summarize: The text is a repeated phrase used as filler.\n\nGiven the instruction, let's explain the content. Mention that it's repetitive placeholder, no meaningful content, just repeated phrase. Also note that \"example text\" repeated words. No specific meaning beyond being placeholder.\n\nSo respond: This is basically a placeholder used in design documents: the phrase \"example text\" repeated to fill a space, no distinct meaning beyond placeholder usage. 'text' might be part of the 'example text' phrase or 'textexample' it's concatenated. These might serve to fill text boxes, test fonts, etc.\n\nAlso mention the pattern: Could be used for testing text rendering, typographic layouts, measuring dimensions.\n\nAnswer accordingly.",
                                }
                            ],
                        },
                        {
                            "type": "text",
                            "text": 'The passage you pasted is essentially a block of **placeholder text**.  \nIt repeats the phrase "example textexample" (or "example text" in some places) over and over again.  There isn\'t any hidden message, concept, or argument buried in it – the purpose is purely to fill space, imitate real content, or test something like typography, layout, or rendering.\n\nIn design and copy‑editing, such repeated strings are often used to:\n\n* **Fill a page or template** so the designer can see how multiple lines of content will look.\n* **Test the appearance of fonts, line‑height, paragraph spacing, and other typographic settings.**\n* **Serve as a stand',
                        },
                    ],
                    "refusal": None,
                    "function_call": None,
                    "tool_calls": None,
                    "annotations": None,
                    "audio": None,
                },
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {
            "prompt_tokens": 1638,
            "completion_tokens": 500,
            "total_tokens": 2138,
            "completion_tokens_details": None,
            "prompt_tokens_details": None,
        },
        "service_tier": None,
        "system_fingerprint": None,
    }


def mock_http_handler_chat_streaming_response() -> MagicMock:
    mock_stream_chunks = mock_chat_streaming_response_chunks()

    def mock_iter_text() -> Iterator[str]:
        for chunk in mock_stream_chunks:
            for line in chunk.splitlines():
                yield f"{line}\n"

    mock_response = MagicMock()
    mock_response.iter_text.side_effect = mock_iter_text
    mock_response.status_code = 200

    return mock_response


def mock_http_handler_chat_async_streaming_response() -> MagicMock:
    mock_stream_chunks = mock_chat_streaming_response_chunks()

    async def mock_aiter_text() -> AsyncIterator[str]:
        for chunk in mock_stream_chunks:
            for line in chunk.splitlines():
                yield f"{line}\n"

    mock_response = MagicMock()
    mock_response.aiter_text.return_value = mock_aiter_text()
    mock_response.status_code = 200

    return mock_response


def mock_embedding_response() -> Dict[str, Any]:
    return {
        "object": "list",
        "model": "bge-large-en-v1.5",
        "data": [
            {
                "index": 0,
                "object": "embedding",
                "embedding": [
                    0.06768798828125,
                    -0.01291656494140625,
                    -0.0501708984375,
                    0.0245361328125,
                    -0.030364990234375,
                ],
            }
        ],
        "usage": {
            "prompt_tokens": 8,
            "total_tokens": 8,
            "completion_tokens": 0,
            "completion_tokens_details": None,
            "prompt_tokens_details": None,
        },
    }


def mock_chat_streaming_response_chunks() -> List[str]:
    return [
        json.dumps(
            {
                "id": "chatcmpl_8a7075d1-956e-4960-b3a6-892cd4649ff3",
                "object": "chat.completion.chunk",
                "created": 1726469651,
                "model": "dbrx-instruct-071224",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "Hello"},
                        "finish_reason": None,
                        "logprobs": None,
                    }
                ],
                "usage": {
                    "prompt_tokens": 230,
                    "completion_tokens": 1,
                    "total_tokens": 231,
                },
            }
        ),
        json.dumps(
            {
                "id": "chatcmpl_8a7075d1-956e-4960-b3a6-892cd4649ff3",
                "object": "chat.completion.chunk",
                "created": 1726469651,
                "model": "dbrx-instruct-071224",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": " world"},
                        "finish_reason": None,
                        "logprobs": None,
                    }
                ],
                "usage": {
                    "prompt_tokens": 230,
                    "completion_tokens": 1,
                    "total_tokens": 231,
                },
            }
        ),
        json.dumps(
            {
                "id": "chatcmpl_8a7075d1-956e-4960-b3a6-892cd4649ff3",
                "object": "chat.completion.chunk",
                "created": 1726469651,
                "model": "dbrx-instruct-071224",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "!"},
                        "finish_reason": "stop",
                        "logprobs": None,
                    }
                ],
                "usage": {
                    "prompt_tokens": 230,
                    "completion_tokens": 1,
                    "total_tokens": 231,
                },
            }
        ),
    ]


@pytest.mark.parametrize(
    "model",
    (
        "databricks-meta-llama-3-3-70b-instruct",
        "databricks-qwen35-122b-a10b",
        "databricks-gpt-oss-120b",
        "system.ai.deepseek-v4-1-flash",
    ),
)
def test_databricks_non_claude_json_schema_preserves_refs(model: str) -> None:
    optional_params: Final = litellm.utils.get_optional_params(
        model=model,
        custom_llm_provider="databricks",
        response_format=copy.deepcopy(JSON_SCHEMA_RESPONSE_FORMAT),
    )

    assert optional_params["response_format"] == JSON_SCHEMA_RESPONSE_FORMAT


def test_databricks_claude_json_schema_preserves_refs_in_tool_parameters() -> None:
    optional_params: Final = litellm.utils.get_optional_params(
        model="databricks-claude-haiku-4-5",
        custom_llm_provider="databricks",
        response_format=copy.deepcopy(JSON_SCHEMA_RESPONSE_FORMAT),
    )

    assert "response_format" not in optional_params
    assert optional_params["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "json_tool_call",
                "parameters": JSON_SCHEMA_RESPONSE_FORMAT["json_schema"]["schema"],
            },
        }
    ]


@pytest.mark.parametrize(
    ("model", "thinking_params", "forced"),
    (
        ("databricks-claude-opus-5", {}, False),
        ("databricks-claude-opus-4-8", {"thinking": {"type": "adaptive"}}, False),
        ("databricks-claude-opus-5-5", {}, False),
        ("databricks-claude-opus-4-8", {}, True),
        ("databricks-claude-opus-5", {"thinking": {"type": "disabled"}}, True),
    ),
    ids=(
        "opus-5-default-thinking",
        "opus-4-8-adaptive",
        "opus-5-5-without-forced-tools",
        "opus-4-8-default-off",
        "opus-5-thinking-disabled",
    ),
)
def test_databricks_claude_json_tool_is_forced_only_when_the_model_will_not_think(
    local_model_cost_map: None, model: str, thinking_params: dict[str, object], forced: bool
) -> None:
    optional_params: Final = litellm.utils.get_optional_params(
        model=model,
        custom_llm_provider="databricks",
        response_format=copy.deepcopy(JSON_SCHEMA_RESPONSE_FORMAT),
        **thinking_params,
    )
    request: Final[dict[str, object]] = TypeAdapter(dict[str, object]).validate_python(
        DatabricksConfig().transform_request(  # pyright: ignore[reportUnknownMemberType]  # inherited hook is untyped
            model=model,
            messages=[{"role": "user", "content": "Name the capital of France."}],
            optional_params=dict(optional_params),
            litellm_params={},
            headers={},
        )
    )

    assert (request.get("tool_choice") == {"type": "function", "function": {"name": "json_tool_call"}}) is forced
    assert optional_params["tools"][0]["function"].get("description") == (
        None if forced else RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION
    )


def test_databricks_pydantic_json_schema_preserves_nested_refs() -> None:
    class Person(BaseModel):
        model_config = ConfigDict(frozen=True)

        name: str

    class Order(BaseModel):
        model_config = ConfigDict(frozen=True)

        person: Person

    optional_params: Final = litellm.utils.get_optional_params(
        model="databricks-meta-llama-3-3-70b-instruct",
        custom_llm_provider="databricks",
        response_format=Order,
    )
    schema: Final = optional_params["response_format"]["json_schema"]["schema"]

    assert schema["properties"]["person"] == {"$ref": "#/$defs/Person"}
    assert schema["$defs"]["Person"] == {
        "additionalProperties": False,
        "properties": {"name": {"title": "Name", "type": "string"}},
        "required": ["name"],
        "title": "Person",
        "type": "object",
    }


@pytest.mark.respx(assert_all_called=True)
def test_completion_with_prompt_caching_anthropic_model(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    monkeypatch.setenv("DATABRICKS_API_BASE", DATABRICKS_API_BASE)
    monkeypatch.setenv("DATABRICKS_API_KEY", DATABRICKS_API_KEY)
    route: Final = respx_mock.post(DATABRICKS_CHAT_COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200,
            json=_databricks_anthropic_cache_response(cache_read_input_tokens=0, cache_creation_input_tokens=1545),
        )
    )
    cached_block: Final = {"type": "text", "text": "example text" * 512, "cache_control": {"type": "ephemeral"}}
    messages: Final = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "You are a helpful assistant that explains the content of the given text."}
            ],
        },
        {"role": "user", "content": [cached_block]},
    ]

    response: Final = litellm.completion(
        model="databricks/databricks-claude-3-7-sonnet",
        messages=messages,
        temperature=0.5,
    )

    _assert_databricks_request(route.calls.last.request, DATABRICKS_CHAT_COMPLETIONS_URL, DATABRICKS_API_KEY)
    request_body: Final = json.loads(route.calls.last.request.content)
    assert request_body["model"] == "databricks-claude-3-7-sonnet"
    assert "stream" not in request_body
    assert request_body["messages"][1]["content"] == [cached_block]
    assert response.model == "databricks/claude-3-7-sonnet"
    assert response.usage.prompt_tokens == 1549
    assert response.usage.completion_tokens == 117
    assert response.usage.total_tokens == 1666
    assert response.usage.cache_read_input_tokens == 0
    assert response.usage.cache_creation_input_tokens == 1545


def _cache_write_usage(write_5m: int, write_1h: int, reports_split: bool) -> dict[str, object]:
    split: Final = (
        {"cache_creation": {"ephemeral_5m_input_tokens": write_5m, "ephemeral_1h_input_tokens": write_1h}}
        if reports_split
        else {}
    )
    return {
        "cache_read_input_tokens": 0,
        "completion_tokens": 20,
        "prompt_tokens": 11 + write_5m + write_1h,
        "total_tokens": 31 + write_5m + write_1h,
        "cache_creation_input_tokens": write_5m + write_1h,
        **split,
    }


def _usage_frame(usage: dict[str, object], delta: dict[str, object], finish_reason: str | None) -> bytes:
    chunk: Final = {
        "id": "msg_1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "databricks-claude-haiku-5-5",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        "usage": usage,
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


def _billed_response(respx_mock: respx.MockRouter, usage: dict[str, object], stream: bool) -> litellm.ModelResponse:
    request: Final[dict[str, object]] = {
        "model": "databricks/databricks-claude-haiku-5-5",
        "messages": [
            {
                "role": "system",
                "content": [{"type": "text", "text": "Facts.", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            },
            {"role": "user", "content": "Say hi."},
        ],
        "api_base": DATABRICKS_API_BASE,
        "api_key": DATABRICKS_API_KEY,
    }
    if not stream:
        respx_mock.post(DATABRICKS_CHAT_COMPLETIONS_URL).mock(
            return_value=httpx.Response(200, json=_databricks_chat_response("databricks-claude-haiku-5-5", usage))
        )
        return litellm.completion(**request)
    opening_usage: Final = {**usage, "completion_tokens": None, "total_tokens": None}
    body: Final = b"".join(
        (
            _usage_frame(opening_usage, {"role": "assistant", "content": "Hi"}, None),
            _usage_frame(usage, {"content": ""}, "stop"),
            b"data: [DONE]\n\n",
        )
    )
    respx_mock.post(DATABRICKS_CHAT_COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})
    )
    chunks: Final = list(litellm.completion(**request, stream=True, stream_options={"include_usage": True}))
    return litellm.stream_chunk_builder(chunks)


@pytest.mark.usefixtures("_databricks_httpx_transport", "_use_local_model_cost_map")
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize(("write_5m", "write_1h"), [(0, 24628), (4000, 9000)], ids=["all-1h", "mixed"])
def test_claude_one_hour_cache_writes_bill_at_the_one_hour_rate(
    respx_mock: respx.MockRouter, stream: bool, write_5m: int, write_1h: int
) -> None:
    rates: Final = litellm.get_model_info("databricks/databricks-claude-haiku-5-5")
    split_response: Final = _billed_response(respx_mock, _cache_write_usage(write_5m, write_1h, True), stream)
    unsplit_response: Final = _billed_response(respx_mock, _cache_write_usage(write_5m, write_1h, False), stream)

    split_details: Final = split_response.usage.prompt_tokens_details.cache_creation_token_details
    assert (split_details.ephemeral_5m_input_tokens, split_details.ephemeral_1h_input_tokens) == (write_5m, write_1h)
    assert litellm.completion_cost(split_response) - litellm.completion_cost(unsplit_response) == pytest.approx(
        write_1h * (rates["cache_creation_input_token_cost_above_1hr"] - rates["cache_creation_input_token_cost"])
    )


def test_get_optional_params_keeps_service_tier_for_databricks() -> None:
    optional_params: Final = litellm.utils.get_optional_params(
        model="databricks-claude-opus-5",
        custom_llm_provider="databricks",
        service_tier="priority",
        drop_params=True,
    )

    assert optional_params["service_tier"] == "priority"


@pytest.mark.parametrize("served_tier", ["priority", "default", None])
def test_transform_response_carries_served_service_tier(served_tier: str | None) -> None:
    raw_response: Final = MagicMock()
    raw_response.json.return_value = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "dbrx",
        **({"service_tier": served_tier} if served_tier is not None else {}),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }

    result: Final = DatabricksConfig().transform_response(
        model="databricks/dbrx",
        raw_response=raw_response,
        model_response=litellm.ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert result.to_dict().get("service_tier") == served_tier


_DATABRICKS_TOOLS_WITH_OPENAI_TOOL_SEARCH: Final = [
    {"type": "tool_search", "execution": "server"},
    {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
        "defer_loading": True,
    },
]


def test_databricks_claude_answers_400_for_the_openai_tool_search_tool_without_drop_params(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.utils.UnsupportedParamsError) as raised:
        DatabricksConfig().map_openai_params(
            non_default_params={"tools": _DATABRICKS_TOOLS_WITH_OPENAI_TOOL_SEARCH},
            optional_params={},
            model="databricks-claude-opus-5-5",
            drop_params=False,
        )
    assert raised.value.status_code == 400
    assert "tool_search" in str(raised.value)


def test_databricks_claude_drops_the_openai_tool_search_tool_under_drop_params(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    mapped: Final = DatabricksConfig().map_openai_params(
        non_default_params={"tools": _DATABRICKS_TOOLS_WITH_OPENAI_TOOL_SEARCH},
        optional_params={},
        model="databricks-claude-opus-5-5",
        drop_params=True,
    )
    assert mapped["tools"] == [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}
    ]


@pytest.mark.parametrize("drop_params", [True, False])
def test_databricks_chat_drops_beta_gated_thinking_fields_only_under_drop_params(
    drop_params: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    thinking: Final = {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }
    mapped: Final = DatabricksConfig().map_openai_params(
        non_default_params={"thinking": thinking},
        optional_params={},
        model="databricks-claude-opus-5-5",
        drop_params=drop_params,
    )
    assert mapped["thinking"] == ({"type": "adaptive"} if drop_params else thinking)
    assert thinking == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }


def test_databricks_chat_keeps_ungated_thinking_display_under_drop_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    mapped: Final = DatabricksConfig().map_openai_params(
        non_default_params={"thinking": {"type": "adaptive", "display": "summarized"}},
        optional_params={},
        model="databricks-claude-opus-5-5",
        drop_params=True,
    )
    assert mapped["thinking"] == {"type": "adaptive", "display": "summarized"}


_JSON_TOOL_ARGUMENT_FRAGMENTS: Final = ("", "", '{"name": ', '"Ada"', ', "met', 'a": ', "{}", ', "tags": []}')
_RECORD_RESPONSE_FORMAT: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "Record",
        "schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "meta": {"type": "object"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name", "meta", "tags"],
        },
    },
}


def _json_tool_call_frame(delta: dict[str, object], finish_reason: str | None = None) -> bytes:
    chunk: Final = {
        "id": "msg_1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "databricks-claude-haiku-5-5",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


_GET_WEATHER_ARGUMENTS: Final = '{"city": "Paris"}'
_GET_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
}


def _tool_call_opening(index: int, name: str, arguments: str) -> dict[str, object]:
    tool_call: Final = {"index": index, "id": f"toolu_{index}", "type": "function"}
    return {"tool_calls": [{**tool_call, "function": {"name": name, "arguments": arguments}}]}


def _tool_call_fragment(index: int, fragment: str) -> dict[str, object]:
    return {"tool_calls": [{"index": index, "type": "function", "function": {"arguments": fragment}}]}


def _json_tool_call_deltas(index: int) -> tuple[dict[str, object], ...]:
    fragments: Final = tuple(_tool_call_fragment(index, fragment) for fragment in _JSON_TOOL_ARGUMENT_FRAGMENTS[1:])
    return (_tool_call_opening(index, "json_tool_call", _JSON_TOOL_ARGUMENT_FRAGMENTS[0]), *fragments)


def _sse_stream(deltas: tuple[dict[str, object], ...], finish_reason: str) -> bytes:
    frames: Final = tuple(_json_tool_call_frame(delta) for delta in deltas)
    return b"".join((*frames, _json_tool_call_frame({}, finish_reason=finish_reason), b"data: [DONE]\n\n"))


def _completion(content: str | None, tool_calls: tuple[tuple[str, str], ...], finish_reason: str) -> dict[str, object]:
    message_tool_calls: Final = [
        {"id": f"toolu_{index}", "type": "function", "function": {"name": name, "arguments": arguments}}
        for index, (name, arguments) in enumerate(tool_calls)
    ]
    return {
        "id": "msg_1",
        "object": "chat.completion",
        "created": 0,
        "model": "databricks-claude-haiku-5-5",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, "tool_calls": message_tool_calls or None},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


_JSON_ANSWER: Final = "".join(_JSON_TOOL_ARGUMENT_FRAGMENTS)
_PROSE_FRAGMENTS: Final = ("I picked ", "Ada with empty ", "meta and tags.")
_PROSE_DELTAS: Final = tuple({"content": fragment} for fragment in _PROSE_FRAGMENTS)
_TEXT_ANSWER_DELTAS: Final = tuple({"content": fragment} for fragment in _JSON_TOOL_ARGUMENT_FRAGMENTS)


async def _collect_async_stream(request: dict[str, object]) -> list[ModelResponseStream]:
    return [chunk async for chunk in await litellm.acompletion(**request, stream=True)]


def _stream_chunks(request: dict[str, object], call: str) -> list[ModelResponseStream]:
    if call == "completion":
        return list(litellm.completion(**request, stream=True))
    return asyncio.run(_collect_async_stream(request))


@pytest.mark.usefixtures("_databricks_httpx_transport")
@pytest.mark.parametrize("call", ["completion", "acompletion"])
@pytest.mark.parametrize(
    ("completion", "stream"),
    [
        pytest.param(
            _completion(None, (("json_tool_call", _JSON_ANSWER),), "tool_calls"),
            _sse_stream(_json_tool_call_deltas(0), "tool_calls"),
            id="json-tool-only",
        ),
        pytest.param(
            _completion("".join(_PROSE_FRAGMENTS), (("json_tool_call", _JSON_ANSWER),), "tool_calls"),
            _sse_stream((*_PROSE_DELTAS, *_json_tool_call_deltas(0)), "tool_calls"),
            id="prose-before-json-tool",
        ),
        pytest.param(
            _completion(_JSON_ANSWER, (), "stop"),
            _sse_stream(_TEXT_ANSWER_DELTAS, "stop"),
            id="answer-as-text",
        ),
        pytest.param(
            _completion(_JSON_ANSWER, (("json_tool_call", _JSON_ANSWER),), "tool_calls"),
            _sse_stream((*_TEXT_ANSWER_DELTAS, *_json_tool_call_deltas(0)), "tool_calls"),
            id="answer-as-text-and-json-tool",
        ),
    ],
)
def test_claude_json_schema_stream_returns_the_non_stream_answer(
    respx_mock: respx.MockRouter, call: str, completion: dict[str, object], stream: bytes
) -> None:
    respx_mock.post(DATABRICKS_CHAT_COMPLETIONS_URL).mock(
        side_effect=[
            httpx.Response(200, json=completion),
            httpx.Response(200, content=stream, headers={"content-type": "text/event-stream"}),
        ]
    )
    request: Final[dict[str, object]] = {
        "model": "databricks/databricks-claude-haiku-5-5",
        "messages": [{"role": "user", "content": "Return name Ada, an empty meta object, and empty tags."}],
        "response_format": _RECORD_RESPONSE_FORMAT,
        "api_base": DATABRICKS_API_BASE,
        "api_key": DATABRICKS_API_KEY,
    }

    answer: Final = litellm.completion(**request).choices[0]
    choices: Final = tuple(chunk.choices[0] for chunk in _stream_chunks(request, call) if chunk.choices)

    assert answer.message.content == _JSON_ANSWER
    assert "".join(choice.delta.content or "" for choice in choices) == answer.message.content
    assert [choice.finish_reason for choice in choices if choice.finish_reason] == [answer.finish_reason]
    assert not any(choice.delta.tool_calls for choice in choices)


@pytest.mark.usefixtures("_databricks_httpx_transport")
@pytest.mark.parametrize("call", ["completion", "acompletion"])
@pytest.mark.parametrize("json_tool_first", [False, True], ids=["user-tool-first", "json-tool-first"])
@pytest.mark.parametrize("leading_prose", [(), _PROSE_DELTAS], ids=["no-prose", "prose-first"])
def test_claude_json_schema_stream_keeps_the_user_tool_call_to_run(
    respx_mock: respx.MockRouter, call: str, json_tool_first: bool, leading_prose: tuple[dict[str, object], ...]
) -> None:
    json_index: Final = 0 if json_tool_first else 1
    user_tool_deltas: Final = (
        _tool_call_opening(1 - json_index, "get_weather", ""),
        _tool_call_fragment(1 - json_index, '{"city": '),
        _tool_call_fragment(1 - json_index, '"Paris"}'),
    )
    tool_calls: Final = (("get_weather", _GET_WEATHER_ARGUMENTS), ("json_tool_call", _JSON_ANSWER))
    respx_mock.post(DATABRICKS_CHAT_COMPLETIONS_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json=_completion(
                    "".join(_PROSE_FRAGMENTS) if leading_prose else None,
                    tool_calls[::-1] if json_tool_first else tool_calls,
                    "tool_calls",
                ),
            ),
            httpx.Response(
                200,
                content=_sse_stream(
                    (
                        (*leading_prose, *_json_tool_call_deltas(json_index), *user_tool_deltas)
                        if json_tool_first
                        else (*leading_prose, *user_tool_deltas, *_json_tool_call_deltas(json_index))
                    ),
                    "tool_calls",
                ),
                headers={"content-type": "text/event-stream"},
            ),
        ]
    )
    request: Final[dict[str, object]] = {
        "model": "databricks/databricks-claude-haiku-5-5",
        "messages": [{"role": "user", "content": "Check the weather in Paris, then return the record."}],
        "tools": [_GET_WEATHER_TOOL],
        "response_format": _RECORD_RESPONSE_FORMAT,
        "api_base": DATABRICKS_API_BASE,
        "api_key": DATABRICKS_API_KEY,
    }

    answer: Final = litellm.completion(**request).choices[0]
    state: Final = ChatCompletionStreamState()
    for chunk in _stream_chunks(request, call):
        state.handle_chunk(ChatCompletionChunk.model_validate(chunk.model_dump()))
    streamed: Final = state.get_final_completion().choices[0]

    assert answer.message.content == _JSON_ANSWER
    assert [tool_call.function.name for tool_call in answer.message.tool_calls or ()] == ["get_weather"]
    assert answer.finish_reason == "tool_calls"
    assert streamed.message.content == answer.message.content
    streamed_tool_calls: Final = tuple(
        (tool_call.function.name, tool_call.function.arguments) for tool_call in streamed.message.tool_calls or ()
    )
    assert streamed_tool_calls == (("get_weather", _GET_WEATHER_ARGUMENTS),)
    assert streamed.finish_reason == answer.finish_reason


def _json_schema_stream_choices(respx_mock: respx.MockRouter, call: str, stream: bytes) -> tuple[StreamingChoices, ...]:
    respx_mock.post(DATABRICKS_CHAT_COMPLETIONS_URL).mock(
        return_value=httpx.Response(200, content=stream, headers={"content-type": "text/event-stream"})
    )
    request: Final[dict[str, object]] = {
        "model": "databricks/databricks-claude-haiku-5-5",
        "messages": [{"role": "user", "content": "Check the weather in Paris, then return the record."}],
        "tools": [_GET_WEATHER_TOOL],
        "response_format": _RECORD_RESPONSE_FORMAT,
        "api_base": DATABRICKS_API_BASE,
        "api_key": DATABRICKS_API_KEY,
    }
    return tuple(chunk.choices[0] for chunk in _stream_chunks(request, call) if chunk.choices)


@pytest.mark.usefixtures("_databricks_httpx_transport")
@pytest.mark.parametrize("call", ["completion", "acompletion"])
def test_claude_json_schema_stream_sends_a_text_answer_as_it_arrives(respx_mock: respx.MockRouter, call: str) -> None:
    choices: Final = _json_schema_stream_choices(respx_mock, call, _sse_stream(_TEXT_ANSWER_DELTAS, "stop"))

    assert [choice.delta.content for choice in choices if choice.delta.content] == [
        fragment for fragment in _JSON_TOOL_ARGUMENT_FRAGMENTS if fragment
    ]


@pytest.mark.usefixtures("_databricks_httpx_transport")
@pytest.mark.parametrize("call", ["completion", "acompletion"])
def test_claude_json_schema_stream_sends_prose_before_the_user_tool_call(
    respx_mock: respx.MockRouter, call: str
) -> None:
    user_tool_opening: Final = _tool_call_opening(0, "get_weather", _GET_WEATHER_ARGUMENTS)
    choices: Final = _json_schema_stream_choices(
        respx_mock, call, _sse_stream((*_PROSE_DELTAS, user_tool_opening), "tool_calls")
    )
    first_tool_call_at: Final = next(position for position, choice in enumerate(choices) if choice.delta.tool_calls)

    assert "".join(choice.delta.content or "" for choice in choices[: first_tool_call_at + 1]) == "".join(
        _PROSE_FRAGMENTS
    )
    assert [choice.finish_reason for choice in choices if choice.finish_reason] == ["tool_calls"]


@pytest.mark.usefixtures("_databricks_httpx_transport")
@pytest.mark.parametrize("call", ["completion", "acompletion"])
def test_claude_json_schema_stream_split_across_json_tools_keeps_the_non_stream_finish_reason(
    respx_mock: respx.MockRouter, call: str
) -> None:
    halves: Final = ('{"name": "Ada"}', '{"meta": {}, "tags": []}')
    respx_mock.post(DATABRICKS_CHAT_COMPLETIONS_URL).mock(
        return_value=httpx.Response(
            200, json=_completion(None, tuple(("json_tool_call", half) for half in halves), "tool_calls")
        )
    )
    answer: Final = litellm.completion(
        model="databricks/databricks-claude-haiku-5-5",
        messages=[{"role": "user", "content": "Return name Ada, an empty meta object, and empty tags."}],
        response_format=_RECORD_RESPONSE_FORMAT,
        api_base=DATABRICKS_API_BASE,
        api_key=DATABRICKS_API_KEY,
    ).choices[0]
    split_stream: Final = _sse_stream(
        tuple(_tool_call_opening(index, "json_tool_call", half) for index, half in enumerate(halves)), "tool_calls"
    )
    choices: Final = _json_schema_stream_choices(respx_mock, call, split_stream)

    assert [choice.finish_reason for choice in choices if choice.finish_reason] == [answer.finish_reason]


_HOSTED_MCP_TOOL: Final = {
    "type": "mcp",
    "server_label": "deepwiki",
    "server_url": "https://mcp.deepwiki.com/mcp",
    "require_approval": "never",
}
_WEATHER_FUNCTION_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
}


def test_databricks_claude_answers_400_for_a_hosted_mcp_tool_without_drop_params(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.utils.UnsupportedParamsError) as raised:
        DatabricksConfig().map_openai_params(
            non_default_params={"tools": [_WEATHER_FUNCTION_TOOL, _HOSTED_MCP_TOOL]},
            optional_params={},
            model="databricks-claude-opus-5-5",
            drop_params=False,
        )
    assert raised.value.status_code == 400
    assert "databricks-claude-opus-5-5 on databricks " in str(raised.value)
    assert "`deepwiki`" in str(raised.value)


def test_databricks_claude_drops_a_hosted_mcp_tool_under_drop_params_and_keeps_the_function_tool(monkeypatch, caplog):
    monkeypatch.setattr(litellm, "drop_params", False)
    with caplog.at_level("WARNING"):
        mapped: Final = DatabricksConfig().map_openai_params(
            non_default_params={"tools": [_HOSTED_MCP_TOOL, _WEATHER_FUNCTION_TOOL]},
            optional_params={},
            model="databricks-claude-opus-5-5",
            drop_params=True,
        )
    assert [tool["function"]["name"] for tool in mapped["tools"]] == ["get_weather"]
    assert any(
        "`deepwiki`" in record.getMessage() and " on databricks (" in record.getMessage() for record in caplog.records
    )


def test_databricks_claude_sends_no_tools_when_drop_params_drops_every_hosted_mcp_tool(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    mapped: Final = DatabricksConfig().map_openai_params(
        non_default_params={"tools": [_HOSTED_MCP_TOOL], "tool_choice": "required"},
        optional_params={},
        model="databricks-claude-opus-5-5",
        drop_params=True,
    )
    assert "tools" not in mapped
    assert "tool_choice" not in mapped


def test_databricks_claude_clears_a_tool_choice_naming_the_hosted_mcp_tool_drop_params_dropped(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    mapped: Final = DatabricksConfig().map_openai_params(
        non_default_params={
            "tools": [_HOSTED_MCP_TOOL, _WEATHER_FUNCTION_TOOL],
            "tool_choice": {"type": "function", "function": {"name": "deepwiki"}},
        },
        optional_params={},
        model="databricks-claude-opus-5-5",
        drop_params=True,
    )
    assert [tool["function"]["name"] for tool in mapped["tools"]] == ["get_weather"]
    assert "deepwiki" not in json.dumps(mapped)


def test_databricks_claude_still_sends_max_completion_tokens_as_max_tokens_when_dropping_a_hosted_mcp_tool(
    monkeypatch,
):
    monkeypatch.setattr(litellm, "drop_params", False)
    mapped: Final = DatabricksConfig().map_openai_params(
        non_default_params={"tools": [_HOSTED_MCP_TOOL, _WEATHER_FUNCTION_TOOL], "max_completion_tokens": 64},
        optional_params={},
        model="databricks-claude-opus-5-5",
        drop_params=True,
    )
    assert mapped["max_tokens"] == 64
    assert "max_completion_tokens" not in mapped
    assert [tool["function"]["name"] for tool in mapped["tools"]] == ["get_weather"]


@pytest.mark.parametrize(
    ("model", "base_model"),
    [("databricks-claude-haiku-5-5", None), ("support-bot-endpoint", "databricks/databricks-claude-haiku-5-5")],
    ids=["claude_in_the_endpoint_name", "claude_named_only_by_base_model"],
)
def test_databricks_claude_request_over_the_cache_control_cap_keeps_the_newest_four_hints_under_drop_params(
    model: str, base_model: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    hint: Final = {"type": "ephemeral"}
    messages: Final = [
        {"role": "system", "content": "system prompt", "cache_control": hint},
        {"role": "user", "content": "turn 1", "cache_control": hint},
        {"role": "assistant", "content": "answer 1", "cache_control": hint},
        {"role": "user", "content": "turn 2", "cache_control": hint},
        {"role": "assistant", "content": "answer 2"},
        {"role": "user", "content": "turn 3", "cache_control": hint},
    ]
    messages_before: Final = copy.deepcopy(messages)

    body: Final = DatabricksConfig().transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={"drop_params": True, "custom_llm_provider": "databricks", "base_model": base_model},
        headers={},
    )

    assert "cache_control" not in json.dumps(body["messages"][0])
    assert json.dumps(body["messages"]).count('"cache_control"') == 4
    assert messages == messages_before


@pytest.mark.parametrize(
    "optional_params",
    [{"cache_control": {"type": "ephemeral"}}, {"extra_body": {"cache_control": {"type": "ephemeral"}}}],
    ids=["top_level_cache_control", "extra_body_cache_control"],
)
def test_databricks_claude_cache_control_cap_keeps_room_for_a_top_level_cache_control_under_drop_params(
    optional_params: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    hint: Final = {"type": "ephemeral"}
    messages: Final = [
        {"role": "user", "content": "turn 1", "cache_control": hint},
        {"role": "assistant", "content": "answer 1", "cache_control": hint},
        {"role": "user", "content": "turn 2", "cache_control": hint},
        {"role": "assistant", "content": "answer 2", "cache_control": hint},
        {"role": "user", "content": "turn 3"},
    ]

    body: Final = DatabricksConfig().transform_request(
        model="databricks-claude-haiku-5-5",
        messages=messages,
        optional_params=copy.deepcopy(optional_params),
        litellm_params={"drop_params": True, "custom_llm_provider": "databricks"},
        headers={},
    )

    assert "cache_control" not in json.dumps(body["messages"][0])
    assert json.dumps(body["messages"]).count('"cache_control"') == 3


@pytest.mark.parametrize(
    "model, expected",
    [
        ("databricks-claude-sonnet-5", {"type": "disabled"}),
        ("databricks-claude-haiku-4-5", None),
        ("databricks-claude-sonnet-5-5", {"type": "between_tools"}),
    ],
)
@pytest.mark.parametrize("drop_params", [False, True])
def test_none_disables_only_optional_default_thinking(
    model: str, expected: dict[str, str] | None, drop_params: bool
) -> None:
    params: Final = DatabricksConfig().map_openai_params({"reasoning_effort": "none"}, {}, model, drop_params)
    assert params.get("thinking") == expected
    assert "output_config" not in params
    assert "reasoning_effort" not in params


@pytest.mark.parametrize(
    "model, expected",
    [
        ("databricks-claude-sonnet-5", {"type": "disabled"}),
        ("databricks-claude-sonnet-5-5", {"type": "between_tools"}),
        ("databricks-claude-opus-5-5", None),
        ("databricks-claude-fable-5-1", None),
    ],
)
def test_disabled_thinking_becomes_between_tools_or_is_omitted_on_always_thinking_claude(
    _use_local_model_cost_map, model: str, expected: dict[str, str] | None
) -> None:
    params: Final = DatabricksConfig().map_openai_params({"thinking": {"type": "disabled"}}, {}, model, False)
    assert params.get("thinking") == expected


@pytest.mark.parametrize("drop_params", [False, True])
def test_always_on_none_requires_drop_params(drop_params: bool) -> None:
    if not drop_params:
        with pytest.raises(BadRequestError, match=r"cannot disable thinking.*drop_params") as error:
            DatabricksConfig().map_openai_params(
                {"reasoning_effort": "none"}, {}, "databricks-claude-fable-5-1", drop_params
            )
        assert error.value.status_code == 400
        return
    params: Final = DatabricksConfig().map_openai_params(
        {"reasoning_effort": "none"}, {}, "databricks-claude-fable-5-1", drop_params
    )
    assert "thinking" not in params


def test_completion_sends_extra_body_tools_and_max_tokens_to_databricks_unchanged(respx_mock: respx.MockRouter) -> None:
    upstream: Final = respx_mock.post("https://example.databricks.test/serving-endpoints/chat/completions").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": "databricks-meta-llama-3-3-70b-instruct",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Answer"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
            },
        )
    )
    tools: Final = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]

    litellm.completion(
        model="databricks/databricks-meta-llama-3-3-70b-instruct",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="fake-databricks-api-key",
        max_tokens=5,
        num_retries=0,
        extra_body={"tools": tools, "max_tokens": 60},
    )

    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body["tools"] == tools
    assert request_body["max_tokens"] == 60


def test_completion_keeps_sampling_params_with_thinking_and_extra_body_under_drop_params(
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post("https://example.databricks.test/serving-endpoints/chat/completions").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": "databricks-claude-fable-5-1",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "Answer"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
            },
        )
    )

    litellm.completion(
        model="databricks/databricks-claude-fable-5-1",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="fake-databricks-api-key",
        max_tokens=2048,
        num_retries=0,
        drop_params=True,
        thinking={"type": "enabled", "budget_tokens": 1024},
        temperature=0.2,
        top_p=0.5,
        extra_body={"usage_context": {"team": "search"}},
    )

    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert request_body.get("thinking") is not None
    assert {key: request_body.get(key) for key in ("temperature", "top_p", "usage_context")} == {
        "temperature": 0.2,
        "top_p": 0.5,
        "usage_context": {"team": "search"},
    }


def test_completion_forwards_logprobs_and_returns_the_reported_log_probabilities(respx_mock: respx.MockRouter) -> None:
    reported_logprobs: Final = {
        "content": [
            {
                "token": "Hi",
                "logprob": -0.25,
                "bytes": [72, 105],
                "top_logprobs": [
                    {"token": "Hi", "logprob": -0.25, "bytes": [72, 105]},
                    {"token": "Hello", "logprob": -1.5, "bytes": [72, 101, 108, 108, 111]},
                ],
            }
        ]
    }
    upstream: Final = respx_mock.post("https://example.databricks.test/serving-endpoints/chat/completions").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": "databricks-meta-llama-3-3-70b-instruct",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                        "logprobs": reported_logprobs,
                    }
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
            },
        )
    )

    response: Final = litellm.completion(
        model="databricks/databricks-meta-llama-3-3-70b-instruct",
        messages=[{"role": "user", "content": "Say hi"}],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="<DATABRICKS_API_KEY>",
        num_retries=0,
        logprobs=True,
        top_logprobs=2,
    )

    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert {key: request_body.get(key) for key in ("logprobs", "top_logprobs")} == {"logprobs": True, "top_logprobs": 2}
    assert response.choices[0].logprobs.model_dump(exclude_none=True) == reported_logprobs


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("databricks-claude-sonnet-4-5", id="listed-without-the-logprobs-flag"),
        pytest.param("my-custom-serving-endpoint", id="missing-from-the-cost-map"),
    ],
)
def test_models_that_do_not_report_log_probabilities_still_reject_logprobs(
    respx_mock: respx.MockRouter, model: str
) -> None:
    upstream: Final = respx_mock.post("https://example.databricks.test/serving-endpoints/chat/completions")

    with pytest.raises(litellm.UnsupportedParamsError, match="logprobs"):
        litellm.completion(
            model=f"databricks/{model}",
            messages=[{"role": "user", "content": "Say hi"}],
            api_base="https://example.databricks.test/serving-endpoints",
            api_key="<DATABRICKS_API_KEY>",
            num_retries=0,
            logprobs=True,
            top_logprobs=2,
        )

    assert upstream.call_count == 0


@pytest.mark.parametrize(
    "registration",
    [
        pytest.param({"databricks/my-fine-tuned-endpoint": {"supports_logprobs": True}}, id="provider-prefixed-name"),
        pytest.param(
            {"my-fine-tuned-endpoint": {"litellm_provider": "databricks", "mode": "chat", "supports_logprobs": True}},
            id="bare-name",
        ),
    ],
)
def test_serving_endpoint_registered_with_logprobs_support_forwards_logprobs(
    respx_mock: respx.MockRouter, registration: dict[str, dict[str, object]]
) -> None:
    upstream: Final = respx_mock.post("https://example.databricks.test/serving-endpoints/chat/completions").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": "my-fine-tuned-endpoint",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
            },
        )
    )

    litellm.register_model(registration)

    litellm.completion(
        model="databricks/my-fine-tuned-endpoint",
        messages=[{"role": "user", "content": "Say hi"}],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="<DATABRICKS_API_KEY>",
        num_retries=0,
        logprobs=True,
        top_logprobs=2,
    )

    request_body: Final = json.loads(upstream.calls[0].request.read())
    assert {key: request_body.get(key) for key in ("logprobs", "top_logprobs")} == {
        "logprobs": True,
        "top_logprobs": 2,
    }


def test_text_completion_integer_logprobs_is_never_sent_to_databricks(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    upstream: Final = respx_mock.post("https://example.databricks.test/serving-endpoints/chat/completions").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": "databricks-meta-llama-3-3-70b-instruct",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
            },
        )
    )

    def send(drop_params: bool) -> None:
        litellm.text_completion(
            model="databricks/databricks-meta-llama-3-3-70b-instruct",
            prompt="Say hi",
            api_base="https://example.databricks.test/serving-endpoints",
            api_key="<DATABRICKS_API_KEY>",
            num_retries=0,
            logprobs=2,
            drop_params=drop_params,
        )

    with pytest.raises(litellm.UnsupportedParamsError, match="logprobs"):
        send(drop_params=False)
    assert upstream.call_count == 0

    send(drop_params=True)
    monkeypatch.setattr(litellm, "drop_params", True)
    send(drop_params=False)
    assert ["logprobs" in json.loads(call.request.read()) for call in upstream.calls] == [False, False]


def test_responses_api_keeps_rejecting_top_logprobs_the_chat_bridge_cannot_return(
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = respx_mock.post("https://example.databricks.test/serving-endpoints/chat/completions").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": "databricks-meta-llama-3-3-70b-instruct",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
            },
        )
    )

    def send(drop_params: bool) -> None:
        litellm.responses(
            model="databricks/databricks-meta-llama-3-3-70b-instruct",
            input="Say hi",
            api_base="https://example.databricks.test/serving-endpoints",
            api_key="<DATABRICKS_API_KEY>",
            num_retries=0,
            top_logprobs=2,
            drop_params=drop_params,
        )

    with pytest.raises(litellm.UnsupportedParamsError, match="top_logprobs"):
        send(drop_params=False)
    assert upstream.call_count == 0

    send(drop_params=True)
    assert ["top_logprobs" in json.loads(call.request.read()) for call in upstream.calls] == [False]

    litellm.completion(
        model="databricks/databricks-meta-llama-3-3-70b-instruct",
        messages=[{"role": "user", "content": "Say hi"}],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="<DATABRICKS_API_KEY>",
        num_retries=0,
        logprobs=True,
        top_logprobs=2,
    )
    assert json.loads(upstream.calls[-1].request.read())["top_logprobs"] == 2


def test_completion_returns_the_tool_call_when_databricks_omits_content(respx_mock: respx.MockRouter) -> None:
    tool_call: Final = {
        "id": "call_weather",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }
    respx_mock.post("https://example.databricks.test/serving-endpoints/chat/completions").mock(
        return_value=httpx.Response(
            status_code=200,
            json={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677652288,
                "model": "databricks-meta-llama-3-3-70b-instruct",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "tool_calls": [tool_call]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
            },
        )
    )

    response: Final = litellm.completion(
        model="databricks/databricks-meta-llama-3-3-70b-instruct",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="<API_KEY>",
        num_retries=0,
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
    )

    choice: Final = response.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content is None
    assert [tool.model_dump() for tool in choice.message.tool_calls] == [tool_call]
    usage: Final = response.usage
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (9, 3, 12)


_EXPLICIT_BREAKPOINT: Final = {"mode": "explicit"}
_EPHEMERAL: Final = {"type": "ephemeral"}


def _databricks_body(
    messages: list[dict[str, object]],
    *,
    drop_params: bool = False,
    tools: list[dict[str, object]] | None = None,
    model: str = "databricks-claude-sonnet-4-5",
    base_model: str | None = None,
) -> dict[str, object]:
    return DatabricksConfig().transform_request(
        model=model,
        messages=messages,
        optional_params={"tools": tools} if tools is not None else {},
        litellm_params={"drop_params": drop_params, "custom_llm_provider": "databricks", "base_model": base_model},
        headers={},
    )


def _marked_text(text: str, marker: object = _EXPLICIT_BREAKPOINT) -> dict[str, object]:
    return {"type": "text", "text": text, "prompt_cache_breakpoint": marker}


@pytest.mark.parametrize(
    ("model", "base_model"),
    [("databricks-claude-sonnet-4-5", None), ("support-bot-endpoint", "databricks/databricks-claude-sonnet-4-5")],
    ids=["claude_in_the_endpoint_name", "claude_named_only_by_base_model"],
)
def test_databricks_claude_sends_prompt_cache_breakpoint_as_cache_control_on_the_marked_part(
    model: str, base_model: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = [
        {"role": "system", "content": [_marked_text("You are terse.")]},
        {"role": "user", "content": [_marked_text("Look it up.")]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                    "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT,
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": [_marked_text("Found it.")]},
        {"role": "assistant", "content": [_marked_text("Done.")]},
        {"role": "user", "content": "Thanks.", "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT},
    ]
    messages_before: Final = copy.deepcopy(messages)

    body: Final = _databricks_body(messages, model=model, base_model=base_model)

    assert body["messages"] == [
        {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": _EPHEMERAL}]},
        {"role": "user", "content": [{"type": "text", "text": "Look it up.", "cache_control": _EPHEMERAL}]},
        {
            "role": "assistant",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "text", "text": "Found it.", "cache_control": _EPHEMERAL}],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Done."}]},
        {"role": "user", "content": "Thanks."},
    ]
    assert messages == messages_before


@pytest.mark.parametrize(
    ("marker", "sent_part"),
    [
        ({"mode": "explicit", "ttl": "30m"}, {"type": "text", "text": "Hello", "cache_control": _EPHEMERAL}),
        ({"mode": "explicit", "ttl": "12h"}, {"type": "text", "text": "Hello", "cache_control": _EPHEMERAL}),
        ({"mode": "implicit"}, {"type": "text", "text": "Hello"}),
        ({"mode": "explicit", "ttl": "1h"}, {"type": "text", "text": "Hello"}),
    ],
    ids=["ttl_30m", "ttl_12h", "unknown_mode", "ttl_claude_takes_but_openai_does_not"],
)
def test_databricks_claude_prompt_cache_breakpoint_without_a_claude_equivalent_needs_drop_params(
    marker: dict[str, str], sent_part: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = [{"role": "user", "content": [_marked_text("Hello", marker)]}]

    with pytest.raises(litellm.UnsupportedParamsError, match="drop_params") as error:
        _databricks_body(copy.deepcopy(messages))
    assert error.value.status_code == 400

    body: Final = _databricks_body(messages, drop_params=True)
    assert body["messages"] == [{"role": "user", "content": [sent_part]}]


def test_databricks_claude_keeps_the_first_and_last_prompt_cache_breakpoints_within_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    client_marked_part: Final = {"type": "text", "text": "part 0", "cache_control": _EPHEMERAL}
    messages: Final = [
        {"role": "user", "content": [client_marked_part, *(_marked_text(f"part {index}") for index in range(1, 5))]}
    ]
    tools: Final = [
        {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}},
            "cache_control": _EPHEMERAL,
        }
    ]

    with pytest.raises(litellm.UnsupportedParamsError, match="at most 4 cache breakpoints") as error:
        _databricks_body(copy.deepcopy(messages), tools=copy.deepcopy(tools))
    assert error.value.status_code == 400

    body: Final = _databricks_body(messages, drop_params=True, tools=tools)
    assert [part.get("cache_control") for part in body["messages"][0]["content"]] == [
        _EPHEMERAL,
        _EPHEMERAL,
        None,
        None,
        _EPHEMERAL,
    ]
    assert "prompt_cache_breakpoint" not in json.dumps(body["messages"])
    assert body["tools"] == tools


def test_databricks_claude_drops_a_tool_prompt_cache_breakpoint_without_spending_a_cache_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object"},
                "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT,
            },
            "prompt_cache_breakpoint": _EXPLICIT_BREAKPOINT,
        }
    ]
    messages: Final = [{"role": "user", "content": [_marked_text(f"part {index}") for index in range(4)]}]

    body: Final = _databricks_body(messages, tools=tools)

    assert [part.get("cache_control") for part in body["messages"][0]["content"]] == [_EPHEMERAL] * 4
    assert body["tools"] == [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]


@pytest.mark.parametrize("drop_params", [False, True])
def test_databricks_non_claude_model_keeps_its_prompt_cache_breakpoint_handling(
    drop_params: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    marked_part: Final = _marked_text("Hello")

    body: Final = _databricks_body(
        [{"role": "user", "content": [marked_part, {"type": "text", "text": "Bye"}]}],
        drop_params=drop_params,
        model="databricks-meta-llama-3-3-70b-instruct",
    )

    sent_parts: Final = body["messages"][0]["content"]
    assert sent_parts[0] == ({"type": "text", "text": "Hello"} if drop_params else marked_part)
    assert "cache_control" not in json.dumps(body["messages"])


def _databricks_chat_completion_route(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post("https://example.databricks.test/serving-endpoints/chat/completions").mock(
        return_value=httpx.Response(
            status_code=200,
            json=_databricks_chat_response(
                "databricks-claude-sonnet-4-5", {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10}
            ),
        )
    )


def test_completion_lets_a_message_injection_point_replace_client_prompt_cache_breakpoints_on_databricks_claude(
    respx_mock: respx.MockRouter,
) -> None:
    upstream: Final = _databricks_chat_completion_route(respx_mock)

    litellm.completion(
        model="databricks/databricks-claude-sonnet-4-5",
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "You are terse."}]},
            {"role": "user", "content": [_marked_text("Hello")]},
        ],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="fake-databricks-api-key",
        num_retries=0,
        cache_control_injection_points=[{"location": "message", "role": "system"}],
    )

    assert json.loads(upstream.calls[0].request.read())["messages"] == [
        {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": _EPHEMERAL}]},
        {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
    ]


_DECLARED_CLAUDE_BASE_MODELS: Final = pytest.mark.parametrize(
    "declared_base_model",
    [
        {"base_model": "databricks/databricks-claude-sonnet-4-5"},
        {"model_info": {"base_model": "databricks/databricks-claude-sonnet-4-5"}},
    ],
    ids=["base_model", "model_info_base_model"],
)


@pytest.mark.usefixtures("_databricks_httpx_transport")
@_DECLARED_CLAUDE_BASE_MODELS
async def test_acompletion_sends_prompt_cache_breakpoint_as_cache_control_on_claude_named_only_by_base_model(
    declared_base_model: dict[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    upstream: Final = _databricks_chat_completion_route(respx_mock)

    await litellm.acompletion(
        model="databricks/support-bot-endpoint",
        **declared_base_model,
        messages=[
            {"role": "system", "content": [_marked_text("You are terse.")]},
            {"role": "user", "content": "Hello"},
        ],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="fake-databricks-api-key",
        num_retries=0,
    )

    assert json.loads(upstream.calls[0].request.read())["messages"] == [
        {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": _EPHEMERAL}]},
        {"role": "user", "content": "Hello"},
    ]


@pytest.mark.usefixtures("_databricks_httpx_transport")
@_DECLARED_CLAUDE_BASE_MODELS
async def test_acompletion_lets_a_message_injection_point_replace_client_markers_on_claude_named_only_by_base_model(
    declared_base_model: dict[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    upstream: Final = _databricks_chat_completion_route(respx_mock)

    await litellm.acompletion(
        model="databricks/support-bot-endpoint",
        **declared_base_model,
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "You are terse."}]},
            {"role": "user", "content": [_marked_text("Hello", {"mode": "explicit", "ttl": "30m"})]},
        ],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="fake-databricks-api-key",
        num_retries=0,
        cache_control_injection_points=[{"location": "message", "role": "system"}],
    )

    assert json.loads(upstream.calls[0].request.read())["messages"] == [
        {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": _EPHEMERAL}]},
        {"role": "user", "content": "Hello"},
    ]


@_DECLARED_CLAUDE_BASE_MODELS
def test_completion_lets_a_message_injection_point_replace_client_markers_on_claude_named_only_by_base_model(
    declared_base_model: dict[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    upstream: Final = _databricks_chat_completion_route(respx_mock)

    litellm.completion(
        model="databricks/support-bot-endpoint",
        **declared_base_model,
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "You are terse."}]},
            {"role": "user", "content": [_marked_text("Hello", {"mode": "explicit", "ttl": "30m"})]},
        ],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="fake-databricks-api-key",
        num_retries=0,
        cache_control_injection_points=[{"location": "message", "role": "system"}],
    )

    assert json.loads(upstream.calls[0].request.read())["messages"] == [
        {"role": "system", "content": [{"type": "text", "text": "You are terse.", "cache_control": _EPHEMERAL}]},
        {"role": "user", "content": "Hello"},
    ]


@pytest.mark.usefixtures("_databricks_httpx_transport")
async def test_acompletion_ignores_a_client_sent_base_model_stamp_on_an_injection_point(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    upstream: Final = _databricks_chat_completion_route(respx_mock)
    plain_point: Final = {"location": "message", "role": "system"}

    for point in (plain_point, {**plain_point, "_litellm_base_model": "databricks/databricks-claude-sonnet-4-5"}):
        await litellm.acompletion(
            model="databricks/support-bot-endpoint",
            messages=[
                {"role": "system", "content": [{"type": "text", "text": "You are terse."}]},
                {"role": "user", "content": [_marked_text("Hello", {"mode": "explicit", "ttl": "30m"})]},
            ],
            api_base="https://example.databricks.test/serving-endpoints",
            api_key="fake-databricks-api-key",
            num_retries=0,
            cache_control_injection_points=[point],
        )

    plain_request, stamped_request = (json.loads(call.request.read())["messages"] for call in upstream.calls)
    assert stamped_request == plain_request


@pytest.mark.usefixtures("_databricks_httpx_transport")
@pytest.mark.parametrize(
    "leading_parts",
    [[], [{"type": "file", "file": {"file_id": "https://files.example.test/report.pdf"}}]],
    ids=["text_only", "with_a_pdf_link_fetched_first"],
)
async def test_acompletion_sends_prompt_cache_breakpoint_as_cache_control_on_databricks_claude(
    leading_parts: list[dict[str, object]], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    in_memory_cache.delete_cache("https://files.example.test/report.pdf")
    download: Final = respx_mock.get("https://files.example.test/report.pdf").mock(
        return_value=httpx.Response(200, content=b"%PDF-1.4", headers={"Content-Type": "application/pdf"})
    )
    upstream: Final = _databricks_chat_completion_route(respx_mock)

    await litellm.acompletion(
        model="databricks/databricks-claude-sonnet-4-5",
        messages=[{"role": "user", "content": [*leading_parts, _marked_text("Hello")]}],
        api_base="https://example.databricks.test/serving-endpoints",
        api_key="fake-databricks-api-key",
        num_retries=0,
    )

    sent_parts: Final = json.loads(upstream.calls[0].request.read())["messages"][0]["content"]
    assert download.call_count == len(leading_parts)
    assert sent_parts[-1] == {"type": "text", "text": "Hello", "cache_control": _EPHEMERAL}
    assert "prompt_cache_breakpoint" not in json.dumps(sent_parts)


def _generated_image_block(pixels: str) -> dict[str, object]:
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{pixels}"}}


@pytest.mark.usefixtures("_databricks_httpx_transport")
@pytest.mark.parametrize("call", ["completion", "acompletion"])
def test_gemini_image_model_returns_generated_images_next_to_the_text(respx_mock: respx.MockRouter, call: str) -> None:
    apple: Final = _generated_image_block("YXBwbGU=")
    pear: Final = _generated_image_block("cGVhcg==")
    said: Final = {"type": "text", "text": "Here you go."}
    remote: Final = {"type": "image_url", "image_url": {"url": "https://example.com/not-generated.png"}}
    completion: Final = {
        "id": None,
        "object": "chat.completion",
        "created": 0,
        "model": "databricks-gemini-3-1-flash-image",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": [said, apple, remote, pear]},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }
    respx_mock.post(DATABRICKS_CHAT_COMPLETIONS_URL).mock(
        side_effect=[
            httpx.Response(200, json=completion),
            httpx.Response(
                200,
                content=_sse_stream(
                    (
                        {"content": [{"type": "text", "text": "Here you go."}]},
                        {"content": [apple]},
                        {"content": [pear]},
                    ),
                    "stop",
                ),
                headers={"content-type": "text/event-stream"},
            ),
        ]
    )
    request: Final[dict[str, object]] = {
        "model": "databricks/databricks-gemini-3-1-flash-image",
        "messages": [{"role": "user", "content": "Draw an apple and a pear."}],
        "api_base": DATABRICKS_API_BASE,
        "api_key": DATABRICKS_API_KEY,
    }
    expected_images: Final = [{**apple, "index": 0}, {**pear, "index": 1}]

    response: Final = litellm.completion(**request)
    message: Final = response.choices[0].message
    deltas: Final = tuple(chunk.choices[0].delta for chunk in _stream_chunks(request, call) if chunk.choices)

    assert response.id
    assert message.content == "Here you go."
    assert message.images == expected_images
    assert "".join(delta.content or "" for delta in deltas) == "Here you go."
    assert [image for delta in deltas for image in getattr(delta, "images", None) or ()] == expected_images


@pytest.mark.usefixtures("_databricks_httpx_transport")
def test_completed_response_keeps_the_streamed_message_alongside_generated_images(respx_mock: respx.MockRouter) -> None:
    deltas: Final = (
        {"content": [{"type": "text", "text": "Here you go."}]},
        {"content": [_generated_image_block("YXBwbGU=")]},
        {"content": [_generated_image_block("cGVhcg==")]},
    )
    respx_mock.post(DATABRICKS_CHAT_COMPLETIONS_URL).respond(
        content=_sse_stream(deltas, "stop"), headers={"content-type": "text/event-stream"}
    )

    events: Final = list(
        litellm.responses(
            model="databricks/databricks-gemini-3-1-flash-image",
            input="Draw an apple and a pear.",
            api_base=DATABRICKS_API_BASE,
            api_key=DATABRICKS_API_KEY,
            stream=True,
        )
    )

    delta: Final = next(event for event in events if event.type == "response.output_text.delta")
    output: Final = next(event.response.output for event in events if event.type == "response.completed")
    assert [item.type for item in output] == ["message", "image_generation_call", "image_generation_call"]
    assert output[delta.output_index].id == delta.item_id
    assert output[delta.output_index].content[0].text == delta.delta == "Here you go."
    assert [image.result for image in output[1:]] == ["YXBwbGU=", "cGVhcg=="]


@pytest.mark.usefixtures("_databricks_httpx_transport")
def test_non_streamed_response_keeps_the_message_alongside_generated_images(respx_mock: respx.MockRouter) -> None:
    said: Final = {"type": "text", "text": "Here you go."}
    completion: Final = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "databricks-gemini-3-1-flash-image",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": [said, _generated_image_block("YXBwbGU=")]},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }
    respx_mock.post(DATABRICKS_CHAT_COMPLETIONS_URL).respond(json=completion)

    response: Final = litellm.responses(
        model="databricks/databricks-gemini-3-1-flash-image",
        input="Draw an apple.",
        api_base=DATABRICKS_API_BASE,
        api_key=DATABRICKS_API_KEY,
    )

    message: Final = next(item for item in response.output if item.type == "message")
    images: Final = [item.result for item in response.output if item.type == "image_generation_call"]
    assert ([part.text for part in message.content], images) == (["Here you go."], ["YXBwbGU="])


@pytest.mark.usefixtures("_databricks_httpx_transport")
def test_cached_sync_stream_keeps_the_message_alongside_generated_images(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "cache", Cache(type="local"))
    deltas: Final = (
        {"content": [{"type": "text", "text": "Here you go."}]},
        {"content": [_generated_image_block("YXBwbGU=")]},
    )
    provider: Final = respx_mock.post(DATABRICKS_CHAT_COMPLETIONS_URL).respond(
        content=_sse_stream(deltas, "stop"), headers={"content-type": "text/event-stream"}
    )

    def completed_output() -> list[tuple[str, str]]:
        events: Final = litellm.responses(
            model="databricks/databricks-gemini-3-1-flash-image",
            input="Draw an apple.",
            api_base=DATABRICKS_API_BASE,
            api_key=DATABRICKS_API_KEY,
            stream=True,
            caching=True,
        )
        output: Final = next(event.response.output for event in events if event.type == "response.completed")
        return [(item.type, item.content[0].text if item.type == "message" else item.result) for item in output]

    from_provider: Final = completed_output()
    from_cache: Final = completed_output()

    assert provider.call_count == 1
    assert from_cache == from_provider == [("message", "Here you go."), ("image_generation_call", "YXBwbGU=")]
