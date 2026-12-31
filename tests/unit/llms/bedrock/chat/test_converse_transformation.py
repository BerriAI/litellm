import asyncio
import base64
import binascii
import copy
import json
import logging
import os
import re
import struct
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping, Sequence
from itertools import chain
from typing import Final, Literal, TypeAlias, cast
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest
import respx
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.tool_fields import truncate_tool_name
import litellm.llms.bedrock.common_utils as bedrock_common_utils
from litellm import ModelResponse, Router, completion
from litellm._logging import verbose_logger
from litellm.constants import RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.get_model_cost_map import (
    GetModelCostMap,
    ModelCostMapReloaded,
    install_model_cost_map,
)
from litellm.litellm_core_utils.prompt_templates.common_utils import DEFS_MAX_INLINED_BYTES
from litellm.litellm_core_utils.prompt_templates.factory import (
    _bedrock_converse_messages_pt,
    _bedrock_tools_pt,
)
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import CONVERTED_SYSTEM_NOTE
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.anthropic.chat.transformation import (
    NATIVE_OUTPUT_MAX_GRAMMAR_BRANCHES,
    NATIVE_OUTPUT_MAX_OPTIONAL_PARAMETERS,
    NATIVE_OUTPUT_MAX_UNION_PARAMETERS,
)
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
from litellm.llms.bedrock.common_utils import BEDROCK_NATIVE_OUTPUT_MAX_PROPERTIES, BedrockError, BedrockModelInfo
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.proxy.spend_tracking.spend_tracking_utils import _truncated_for_db
from litellm.types.llms.bedrock import AWS_AUTH_PARAM_KEYS, ContentBlock, ConverseTokenUsageBlock, RequestObject
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import ModelResponseStream
from tests.unit.conftest import (
    BEDROCK_TTL_PROBE,
    ONE_HOUR_CACHE_WRITE_PRICE,
    NativeStructuredOutputKey,
    remove_cost_map_field,
    write_cost_map_field,
)
from tests.unit.llms.bedrock.passthrough.guardrail_translation.test_handler import _build_event_stream_frame


@pytest.mark.parametrize(
    ("model", "sent_thinking"),
    [
        pytest.param("us.anthropic.claude-sonnet-5-5", {"type": "between_tools"}, id="between_tools"),
        pytest.param("us.anthropic.claude-haiku-5-5", {"type": "disabled"}, id="disabled"),
    ],
)
@pytest.mark.parametrize("modify_params", [False, True])
def test_none_thinking_mode_survives_tool_results_without_thinking_blocks(
    monkeypatch: pytest.MonkeyPatch, modify_params: bool, model: str, sent_thinking: dict[str, str]
) -> None:
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    config: Final = AmazonConverseConfig()
    optional_params: Final = config.map_openai_params(
        {
            "reasoning_effort": "none",
            "tools": [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}],
        },
        {},
        model,
        False,
    )
    result: Final = config._transform_request(
        model=model,
        messages=[
            {"role": "user", "content": "Get the weather"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "call_weather", "type": "function", "function": {"name": "weather", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_weather", "content": "Sunny"},
        ],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )
    assert result["additionalModelRequestFields"]["thinking"] == sent_thinking
    assert "output_config" not in result["additionalModelRequestFields"]


def test_transform_usage():
    usage = ConverseTokenUsageBlock(
        **{
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 1789,
            "cacheWriteInputTokens": 1789,
            "inputTokens": 3,
            "outputTokens": 401,
            "totalTokens": 2193,
        }
    )
    config = AmazonConverseConfig()
    openai_usage = config.transform_usage(usage)
    assert (
        openai_usage.prompt_tokens
        == usage["inputTokens"] + usage["cacheReadInputTokens"] + usage["cacheWriteInputTokens"]
    )
    assert openai_usage.completion_tokens == usage["outputTokens"]
    assert openai_usage.total_tokens == usage["totalTokens"]
    assert openai_usage.prompt_tokens_details.cached_tokens == usage["cacheReadInputTokens"]
    assert openai_usage._cache_creation_input_tokens == usage["cacheWriteInputTokens"]
    assert openai_usage._cache_read_input_tokens == usage["cacheReadInputTokens"]
    # completion_tokens_details should always be populated
    assert openai_usage.completion_tokens_details is not None
    assert openai_usage.completion_tokens_details.reasoning_tokens == 0
    assert openai_usage.completion_tokens_details.text_tokens == usage["outputTokens"]


def test_transform_usage_with_cache_details():
    """cacheDetails should split cacheWriteInputTokens into the 5m/1h TTL breakdown
    so cost calc can bill the 1h portion at its own (higher) rate instead of
    defaulting the whole write to the 5m rate. See issue #36760."""
    usage = ConverseTokenUsageBlock(
        **{
            "inputTokens": 76,
            "outputTokens": 259,
            "totalTokens": 335,
            "cacheWriteInputTokens": 362,
            "cacheDetails": [
                {"inputTokens": 74, "ttl": "1h"},
                {"inputTokens": 288, "ttl": "5m"},
            ],
        }
    )
    config = AmazonConverseConfig()
    openai_usage = config.transform_usage(usage)
    details = openai_usage.prompt_tokens_details.cache_creation_token_details
    assert details is not None
    assert details.ephemeral_1h_input_tokens == 74
    assert details.ephemeral_5m_input_tokens == 288


def test_transform_usage_with_mismatched_cache_details_falls_back():
    """An unrecognized ttl or partial breakdown must not silently understate
    cache-write cost, so the split is only used when it fully accounts for
    cacheWriteInputTokens."""
    usage = ConverseTokenUsageBlock(
        **{
            "inputTokens": 76,
            "outputTokens": 259,
            "totalTokens": 335,
            "cacheWriteInputTokens": 362,
            "cacheDetails": [{"inputTokens": 74, "ttl": "1h"}],  # missing the 5m entry
        }
    )
    config = AmazonConverseConfig()
    openai_usage = config.transform_usage(usage)
    assert getattr(openai_usage.prompt_tokens_details, "cache_creation_token_details", None) is None


def test_transform_usage_without_cache_details_stays_none():
    """No cacheDetails in the response (older models/regions) should leave
    cache_creation_token_details unset, same as before this field existed."""
    usage = ConverseTokenUsageBlock(
        **{
            "inputTokens": 3,
            "outputTokens": 401,
            "totalTokens": 2193,
            "cacheWriteInputTokens": 1789,
        }
    )
    config = AmazonConverseConfig()
    openai_usage = config.transform_usage(usage)
    assert getattr(openai_usage.prompt_tokens_details, "cache_creation_token_details", None) is None


def test_bedrock_converse_1h_cache_write_billed_at_1h_rate(monkeypatch):
    """Regression for issue #36760: without the cacheDetails split, the whole
    write is billed at the (cheaper) 5m rate."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    usage = ConverseTokenUsageBlock(
        **{
            "inputTokens": 16,
            "outputTokens": 4,
            "totalTokens": 11652,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokens": 11632,
            "cacheDetails": [{"inputTokens": 11632, "ttl": "1h"}],
        }
    )
    openai_usage = AmazonConverseConfig().transform_usage(usage)
    model = "bedrock/converse/global.anthropic.claude-opus-4-8"
    prompt_cost, completion_cost = litellm.cost_per_token(model=model, usage_object=openai_usage)
    model_info = litellm.get_model_info(model=model)
    expected_prompt_cost = (
        16 * model_info["input_cost_per_token"] + 11632 * model_info["cache_creation_input_token_cost_above_1hr"]
    )
    assert prompt_cost == pytest.approx(expected_prompt_cost)
    assert prompt_cost > 16 * model_info["input_cost_per_token"] + 11632 * model_info["cache_creation_input_token_cost"]
    assert completion_cost == pytest.approx(4 * model_info["output_cost_per_token"])


@pytest.mark.parametrize(
    "usage, expected_prompt_tokens, expected_cached_tokens, expected_cache_creation_tokens",
    [
        pytest.param(
            {
                "inputTokens": 5,
                "outputTokens": 3,
                "totalTokens": 12270,
                "cacheReadInputTokenCount": 12262,
                "cacheWriteInputTokenCount": 0,
            },
            12267,
            12262,
            0,
            id="invoke-model-cache-read",
        ),
        pytest.param(
            {
                "inputTokens": 5,
                "outputTokens": 3,
                "totalTokens": 12270,
                "cacheReadInputTokenCount": 0,
                "cacheWriteInputTokenCount": 12262,
            },
            12267,
            0,
            12262,
            id="invoke-model-cache-write",
        ),
        pytest.param(
            {
                "inputTokens": 5,
                "outputTokens": 3,
                "cacheReadInputTokenCount": 12262,
                "cacheWriteInputTokenCount": 0,
            },
            12267,
            12262,
            0,
            id="invoke-model-streaming-metadata-without-totalTokens",
        ),
    ],
)
def test_transform_usage_reads_invoke_model_count_suffixed_cache_keys(
    usage, expected_prompt_tokens, expected_cached_tokens, expected_cache_creation_tokens
):
    """InvokeModel Nova reports ``cacheReadInputTokenCount`` and ``cacheWriteInputTokenCount``
    where Converse reports the un-suffixed keys, and ``inputTokens`` excludes both."""
    openai_usage = AmazonConverseConfig().transform_usage(ConverseTokenUsageBlock(**usage))
    assert openai_usage.prompt_tokens == expected_prompt_tokens
    assert openai_usage.prompt_tokens_details.cached_tokens == expected_cached_tokens
    assert openai_usage._cache_read_input_tokens == expected_cached_tokens
    assert openai_usage._cache_creation_input_tokens == expected_cache_creation_tokens
    assert openai_usage.completion_tokens == 3
    assert openai_usage.total_tokens == 12270


def test_bedrock_invoke_nova_cache_read_billed_at_discounted_rate(monkeypatch):
    """Nova cache reads are billed at the entry's discounted cache read rate; without a
    ``cache_read_input_token_cost`` entry the cached tokens were billed at nothing."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    usage = ConverseTokenUsageBlock(
        **{
            "inputTokens": 5,
            "outputTokens": 3,
            "totalTokens": 12270,
            "cacheReadInputTokenCount": 12262,
            "cacheWriteInputTokenCount": 0,
        }
    )
    openai_usage = AmazonConverseConfig().transform_usage(usage)
    model = "bedrock/invoke/us.amazon.nova-pro-v1:0"
    prompt_cost, completion_cost = litellm.cost_per_token(model=model, usage_object=openai_usage)
    model_info = litellm.get_model_info(model=model)
    assert 0 < model_info["cache_read_input_token_cost"] < model_info["input_cost_per_token"]
    assert prompt_cost == pytest.approx(
        5 * model_info["input_cost_per_token"] + 12262 * model_info["cache_read_input_token_cost"]
    )
    assert prompt_cost > 5 * model_info["input_cost_per_token"]
    assert completion_cost == pytest.approx(3 * model_info["output_cost_per_token"])


def test_transform_usage_with_reasoning_content():
    """Test that completion_tokens_details correctly tracks reasoning vs text tokens."""
    usage = ConverseTokenUsageBlock(
        **{
            "inputTokens": 10,
            "outputTokens": 100,
            "totalTokens": 110,
        }
    )
    config = AmazonConverseConfig()
    reasoning_text = "Let me think about this step by step."
    openai_usage = config.transform_usage(usage, reasoning_content=reasoning_text)
    assert openai_usage.completion_tokens_details is not None
    assert openai_usage.completion_tokens_details.reasoning_tokens > 0
    assert openai_usage.completion_tokens_details.text_tokens == (
        usage["outputTokens"] - openai_usage.completion_tokens_details.reasoning_tokens
    )


def test_transform_system_message():
    config = AmazonConverseConfig()

    # Case 1:
    # System message popped
    # User message remains
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"},
    ]
    out_messages, system_blocks = config._transform_system_message(messages.copy())
    assert len(out_messages) == 1
    assert out_messages[0]["role"] == "user"
    assert len(system_blocks) == 1
    assert system_blocks[0]["text"] == "You are a helpful assistant."

    # Case 2: System message with list content (type text)
    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "System prompt 1"},
                {"type": "text", "text": "System prompt 2"},
            ],
        },
        {"role": "user", "content": "Hi!"},
    ]
    out_messages, system_blocks = config._transform_system_message(messages.copy())
    assert len(out_messages) == 1
    assert out_messages[0]["role"] == "user"
    assert len(system_blocks) == 2
    assert system_blocks[0]["text"] == "System prompt 1"
    assert system_blocks[1]["text"] == "System prompt 2"

    # Case 3: System message with cache_control (should add cachePoint)
    messages = [
        {
            "role": "system",
            "content": "Cache this!",
            "cache_control": {"type": "ephemeral"},
        },
        {"role": "user", "content": "Hi!"},
    ]
    out_messages, system_blocks = config._transform_system_message(messages.copy())
    assert len(out_messages) == 1
    assert len(system_blocks) == 2
    assert system_blocks[0]["text"] == "Cache this!"
    assert "cachePoint" in system_blocks[1]
    assert system_blocks[1]["cachePoint"]["type"] == "default"

    # Case 3b: System message with two blocks, one with cache_control and one without
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Cache this!",
                    "cache_control": {"type": "ephemeral"},
                },
                {"type": "text", "text": "Don't cache this!"},
            ],
        },
        {"role": "user", "content": "Hi!"},
    ]
    out_messages, system_blocks = config._transform_system_message(messages.copy())
    assert len(out_messages) == 1
    assert len(system_blocks) == 3
    assert system_blocks[0]["text"] == "Cache this!"
    assert "cachePoint" in system_blocks[1]
    assert system_blocks[1]["cachePoint"]["type"] == "default"
    assert system_blocks[2]["text"] == "Don't cache this!"

    # Case 4: Non-system messages are not affected
    messages = [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": "Hi!"},
    ]
    out_messages, system_blocks = config._transform_system_message(messages.copy())
    assert len(out_messages) == 2
    assert out_messages[0]["role"] == "user"
    assert out_messages[1]["role"] == "assistant"
    assert system_blocks == []


@pytest.mark.parametrize(
    ("system", "expected_system"),
    [
        ("You are an AI", [{"text": "You are an AI"}]),
        ([{"type": "text", "text": "You are an AI"}], [{"text": "You are an AI"}]),
        ("", []),
    ],
)
def test_bedrock_system_prompt_variants_keep_continue_message(
    system: str | list[dict[str, str]], expected_system: list[dict[str, str]]
) -> None:
    request: Final = AmazonConverseConfig()._transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[
            {"role": "system", "content": system},
            {"role": "assistant", "content": "hey, how's it going?"},
        ],
        optional_params={"maxTokens": 100, "temperature": 0.3},
        litellm_params={"user_continue_message": {"role": "user", "content": "Be a good bot!"}},
        headers={},
    )

    assert request.get("system", []) == expected_system
    assert request["messages"] == [
        {"role": "user", "content": [{"text": "Be a good bot!"}]},
        {"role": "assistant", "content": [{"text": "hey, how's it going?"}]},
        {"role": "user", "content": [{"text": "Be a good bot!"}]},
    ]


def test_bedrock_tool_result_s3_video_reaches_the_converse_request_as_a_video_block() -> None:
    clip: Final = "s3://media-bucket/clips/demo.mp4"
    request: Final = AmazonConverseConfig()._transform_request(
        model="us.amazon.nova-2-lite-v1:0",
        messages=[
            {"role": "user", "content": "What happens in the clip?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "fetch_clip", "arguments": "{}"}}
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [{"type": "text", "text": "video attached"}, {"type": "file", "file": {"file_id": clip}}],
            },
        ],
        optional_params={
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "fetch_clip", "parameters": {"type": "object", "properties": {}}},
                }
            ]
        },
        litellm_params={},
        headers={},
    )

    assert request["messages"][-1]["content"][0]["toolResult"]["content"] == [
        {"text": "video attached"},
        {"video": {"format": "mp4", "source": {"s3Location": {"uri": clip}}}},
    ]


@pytest.mark.respx(assert_all_called=True)
def test_bedrock_json_schema_description_is_sent_in_request(respx_mock: respx.Router) -> None:
    description: Final = "Find the meaning inside a poem"
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/us.amazon.nova-pro-v1%3A0/converse"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )
    litellm.completion(
        model="bedrock/us.amazon.nova-pro-v1:0",
        messages=[{"role": "user", "content": "What is the meaning of this poem?"}],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "meaning_reasoning",
                "description": description,
                "schema": {
                    "type": "object",
                    "properties": {"meaning": {"type": "string"}},
                },
            },
        },
        aws_access_key_id="AKIADESCRIPTIONKEY",
        aws_secret_access_key="description-secret",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )
    request_body: Final = json.loads(route.calls[0].request.content)

    assert request_body["toolConfig"]["tools"][0]["toolSpec"]["description"] == description


def test_bedrock_empty_text_block_is_removed_from_converse_request() -> None:
    request: Final = AmazonConverseConfig()._transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "Hey, how's it going?"},
                ],
            }
        ],
        optional_params={"maxTokens": 10},
        litellm_params={},
        headers={},
    )

    assert request["messages"] == [{"role": "user", "content": [{"text": "Hey, how's it going?"}]}]


@pytest.mark.asyncio
async def test_bedrock_max_completion_tokens_become_converse_max_tokens() -> None:
    requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
            request=request,
        )

    await litellm.acompletion(
        model="bedrock/converse/mistral.mistral-large-2407-v1:0",
        messages=[{"role": "user", "content": "Hello!"}],
        max_completion_tokens=10,
        aws_access_key_id="AKIAMAXTOKENKEY",
        aws_secret_access_key="max-token-secret",
        aws_region_name="us-west-2",
        client=AsyncHTTPHandler(transport=httpx.MockTransport(respond)),
    )
    request: Final = requests[0]
    request_body: Final = json.loads(request.content)

    assert request.url.path.endswith("/converse")
    assert request_body["inferenceConfig"] == {"maxTokens": 10}


@pytest.mark.parametrize("parameter", ["top_k", "topK"])
@pytest.mark.respx(assert_all_called=True)
def test_bedrock_nova_top_k_aliases_are_forwarded(parameter: str, respx_mock: respx.Router) -> None:
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/us.amazon.nova-pro-v1%3A0/converse"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )
    litellm.completion(
        model="bedrock/us.amazon.nova-pro-v1:0",
        messages=[{"role": "user", "content": "Hello, world!"}],
        aws_access_key_id="AKIANOVATOPKKEY",
        aws_secret_access_key="nova-top-k-secret",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
        **{parameter: 10},
    )
    request_body: Final = json.loads(route.calls[0].request.content)

    assert request_body["additionalModelRequestFields"]["inferenceConfig"]["topK"] == 10


def _converse_body_sent(
    model: str = "bedrock/converse/global.openai.gpt-6.1-sol",
    messages: Sequence[Mapping[str, object]] = ({"role": "user", "content": "Weather in Paris?"},),
    **params: object,
) -> Mapping[str, object]:
    with respx.mock(assert_all_called=False) as router:
        route: Final = router.post(url__regex=r"/converse$").mock(
            return_value=httpx.Response(
                200,
                json={
                    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
                },
            )
        )
        litellm.completion(
            model=model,
            messages=list(messages),
            aws_access_key_id="AKIAEXTRABODYKEY",
            aws_secret_access_key="extra-body-secret",
            aws_region_name="us-east-1",
            client=HTTPHandler(),
            **params,
        )
    return json.loads(route.calls[0].request.content)


@pytest.mark.parametrize("drop_params", [True, False])
def test_bedrock_converse_sends_extra_body_fields_like_top_level_fields(drop_params: bool) -> None:
    fields: Final = {"instructions": "Answer in French.", "previous_response_id": "resp_123"}

    from_extra_body: Final = _converse_body_sent(extra_body=fields, drop_params=drop_params)
    from_top_level: Final = _converse_body_sent(**fields, drop_params=drop_params)

    assert from_extra_body == from_top_level
    assert from_extra_body["additionalModelRequestFields"]["instructions"] == "Answer in French."


def test_bedrock_converse_extra_body_field_wins_over_the_same_top_level_field() -> None:
    body: Final = _converse_body_sent(instructions="top level", extra_body={"instructions": "from extra_body"})

    assert body["additionalModelRequestFields"]["instructions"] == "from extra_body"


_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
_TOOL_FOLLOW_UP: Final = (
    {"role": "user", "content": "Weather in Paris?"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 20C"},
)


_GUARDRAIL_CONFIG: Final = {"guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}}
_CACHED_USER_MESSAGE: Final = (
    {
        "role": "user",
        "content": [{"type": "text", "text": "Weather in Paris?", "cache_control": {"type": "ephemeral"}}],
    },
)


@pytest.mark.parametrize(
    ("model", "messages", "fields"),
    [
        ("bedrock/converse/global.openai.gpt-6.1-sol", _TOOL_FOLLOW_UP, {"tools": [_WEATHER_TOOL]}),
        (
            "bedrock/converse/global.openai.gpt-6.1-sol",
            ({"role": "user", "content": "Weather in Paris?"},),
            _GUARDRAIL_CONFIG,
        ),
        ("bedrock/converse/us.anthropic.claude-opus-4-6-v1", _CACHED_USER_MESSAGE, _GUARDRAIL_CONFIG),
    ],
    ids=["tools-on-a-tool-follow-up", "guardrail-config", "guardrail-config-on-cached-claude-text"],
)
def test_bedrock_converse_extra_body_field_reaches_the_message_checks_like_a_top_level_field(
    model: str, messages: Sequence[Mapping[str, object]], fields: Mapping[str, object]
) -> None:
    from_extra_body: Final = _converse_body_sent(model, messages, extra_body=fields)

    assert from_extra_body == _converse_body_sent(model, messages, **fields)


def test_bedrock_converse_extra_body_output_config_gets_the_effort_cap_alongside_reasoning_effort() -> None:
    model: Final = "bedrock/converse/us.anthropic.claude-opus-4-6-v1"
    output_config: Final = {"effort": "xhigh"}

    with_reasoning_effort: Final = _converse_body_sent(
        model, reasoning_effort="high", extra_body={"output_config": output_config}
    )
    alone: Final = _converse_body_sent(model, output_config=output_config)

    sent_effort: Final = with_reasoning_effort["additionalModelRequestFields"]["output_config"]
    assert sent_effort == alone["additionalModelRequestFields"]["output_config"]


def test_bedrock_converse_drops_a_non_object_extra_body_under_drop_params() -> None:
    assert _converse_body_sent(extra_body="not an object", drop_params=True) == _converse_body_sent(drop_params=True)


@pytest.mark.parametrize("drop_params", [True, "true"])
def test_bedrock_converse_transform_request_drops_a_non_object_extra_body_under_drop_params(
    drop_params: object,
) -> None:
    def request(optional_params: dict[str, object]) -> Mapping[str, object]:
        return AmazonConverseConfig().transform_request(
            "global.openai.gpt-6.1-sol",
            [{"role": "user", "content": "Weather in Paris?"}],
            optional_params,
            {"drop_params": drop_params},
            {},
        )

    assert request({"extra_body": "not an object"}) == request({})


def test_bedrock_converse_rejects_a_non_object_extra_body_without_drop_params() -> None:
    with pytest.raises(litellm.BadRequestError, match="extra_body must be a JSON object"):
        _converse_body_sent(extra_body="not an object")


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"extra_body": {"tools": {}}}, "tools must be a list of JSON objects, got dict"),
        ({"extra_body": {"tools": False}}, "tools must be a list of JSON objects, got bool"),
        ({"extra_body": {"tools": "get_weather"}}, "tools must be a list of JSON objects, got str"),
        ({"extra_body": {"performanceConfig": "optimized"}}, "performanceConfig must be a JSON object, got str"),
        ({"extra_body": {"guardrailConfig": "my-guardrail"}}, "guardrailConfig must be a JSON object, got str"),
        ({"performanceConfig": "optimized"}, "performanceConfig must be a JSON object, got str"),
    ],
    ids=[
        "tools_dict",
        "tools_false",
        "tools_string",
        "performance_string",
        "guardrail_string",
        "top_level_string",
    ],
)
@pytest.mark.parametrize("drop_params", [True, False])
def test_bedrock_converse_rejects_malformed_tools_or_config_blocks_before_calling_bedrock(
    params: dict[str, object], error: str, drop_params: bool
) -> None:
    with pytest.raises(litellm.BadRequestError, match=error):
        _converse_body_sent(
            model="bedrock/converse/mistral.mistral-large-3-675b-instruct", drop_params=drop_params, **params
        )


def test_bedrock_converse_treats_null_extra_body_tools_as_no_tools() -> None:
    assert _converse_body_sent(extra_body={"tools": None}) == _converse_body_sent()


@pytest.mark.parametrize("neutralizes_orphaned_tool_blocks", [True, False])
def test_bedrock_converse_null_extra_body_tools_get_the_orphaned_tool_block_handling_of_no_tools(
    neutralizes_orphaned_tool_blocks: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)
    monkeypatch.setattr(litellm, "bedrock_neutralize_orphaned_tool_blocks", neutralizes_orphaned_tool_blocks)

    assert _converse_body_sent(messages=_TOOL_FOLLOW_UP, extra_body={"tools": None}) == _converse_body_sent(
        messages=_TOOL_FOLLOW_UP
    )


def test_bedrock_converse_extra_body_tools_keep_the_response_format_tool_like_top_level_tools() -> None:
    weather_tool: Final = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
    request: Final = {
        "model": "bedrock/converse/us.meta.llama4-maverick-17b-instruct-v1:0",
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "city", "schema": {"type": "object", "properties": {"city": {"type": "string"}}}},
        },
    }

    from_extra_body: Final = _converse_body_sent(**request, extra_body={"tools": [weather_tool]})
    from_top_level: Final = _converse_body_sent(**request, tools=[weather_tool])

    assert from_extra_body["toolConfig"] == from_top_level["toolConfig"]
    assert sorted(tool["toolSpec"]["name"] for tool in from_extra_body["toolConfig"]["tools"]) == [
        "get_weather",
        "json_tool_call",
    ]


def test_bedrock_converse_null_extra_body_tools_keep_the_response_format_tool() -> None:
    request: Final = {
        "model": "bedrock/converse/us.meta.llama4-maverick-17b-instruct-v1:0",
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "city", "schema": {"type": "object", "properties": {"city": {"type": "string"}}}},
        },
    }

    sent: Final = _converse_body_sent(**request, extra_body={"tools": None})

    assert sent == _converse_body_sent(**request)
    assert [tool["toolSpec"]["name"] for tool in sent["toolConfig"]["tools"]] == ["json_tool_call"]


def test_bedrock_converse_extra_body_without_tools_keeps_the_top_level_tools() -> None:
    weather_tool: Final = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
    }
    request: Final = {
        "model": "bedrock/converse/us.meta.llama4-maverick-17b-instruct-v1:0",
        "tools": [weather_tool],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "city", "schema": {"type": "object", "properties": {"city": {"type": "string"}}}},
        },
    }

    sent: Final = _converse_body_sent(**request, extra_body={})

    assert sent == _converse_body_sent(**request)
    assert sorted(tool["toolSpec"]["name"] for tool in sent["toolConfig"]["tools"]) == ["get_weather", "json_tool_call"]


def test_bedrock_converse_extra_body_skips_the_model_and_additional_drop_params() -> None:
    sent: Final = _converse_body_sent(
        extra_body={"instructions": "Answer in French.", "store": True, "model": "bedrock/converse/other-model"},
        additional_drop_params=["store"],
    )

    assert sent == _converse_body_sent(instructions="Answer in French.")


@pytest.mark.parametrize(
    "extra_body",
    [
        {"aws_bedrock_runtime_endpoint": "https://bedrock.attacker.example"},
        {"aws_region_name": "eu-west-1"},
        {"aws_access_key_id": "AKIAOTHERKEY", "aws_secret_access_key": "other-secret"},
        {"model_id": "us.anthropic.claude-opus-4-6-v1"},
        {"stream": True},
    ],
    ids=["endpoint", "region", "credentials", "model-id", "stream"],
)
def test_bedrock_converse_extra_body_cannot_change_where_or_how_litellm_sends_the_call(
    extra_body: Mapping[str, object],
) -> None:
    with respx.mock(assert_all_called=False) as router:
        route: Final = router.post(
            url__regex=r"^https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/global\.openai\.gpt-6\.1-sol/converse$"
        ).mock(return_value=httpx.Response(200, json=_converse_reply("ok")))
        response: Final = litellm.completion(
            model="bedrock/converse/global.openai.gpt-6.1-sol",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            aws_access_key_id="AKIAEXTRABODYKEY",
            aws_secret_access_key="extra-body-secret",
            aws_region_name="us-east-1",
            client=HTTPHandler(),
            extra_body=extra_body,
        )

    assert isinstance(response, ModelResponse)
    assert route.call_count == 1
    assert "Credential=AKIAEXTRABODYKEY/" in route.calls[0].request.headers["authorization"]


@pytest.mark.asyncio
async def test_bedrock_converse_async_call_sends_extra_body_fields_like_top_level_fields() -> None:
    with respx.mock(assert_all_called=False) as router:
        route: Final = router.post(url__regex=r"/converse$").mock(
            return_value=httpx.Response(200, json=_converse_reply("ok"))
        )
        await litellm.acompletion(
            model="bedrock/converse/global.openai.gpt-6.1-sol",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            aws_access_key_id="AKIAEXTRABODYKEY",
            aws_secret_access_key="extra-body-secret",
            aws_region_name="us-east-1",
            client=AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()),
            extra_body={"instructions": "Answer in French."},
        )

    assert json.loads(route.calls[0].request.content) == _converse_body_sent(instructions="Answer in French.")


def _converse_reply(text: str) -> Mapping[str, object]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }


def _opus_converse_call(
    replies: Sequence[tuple[int, Mapping[str, object]]], **params: object
) -> tuple[ModelResponse, tuple[Mapping[str, object], ...]]:
    with respx.mock(assert_all_called=False) as router:
        route: Final = router.post(url__regex=r"/converse$").mock(
            side_effect=[httpx.Response(status, json=body) for status, body in replies]
        )
        response: Final = litellm.completion(
            model="bedrock/converse/us.anthropic.claude-opus-4-6-v1",
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            aws_access_key_id="AKIAEXTRABODYKEY",
            aws_secret_access_key="extra-body-secret",
            aws_region_name="us-east-1",
            client=HTTPHandler(),
            **params,
        )
    return response, tuple(json.loads(call.request.content) for call in route.calls)


def test_bedrock_converse_strict_tools_in_extra_body_get_the_strict_tools_retry() -> None:
    strict_tool: Final = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            "strict": True,
        },
    }
    replies: Final = (
        (400, {"message": "tools.0.custom.strict: Extra inputs are not permitted"}),
        (200, _converse_reply("ok")),
    )
    _, from_extra_body = _opus_converse_call(replies, drop_params=True, extra_body={"tools": [strict_tool]})
    _, from_top_level = _opus_converse_call(replies, drop_params=True, tools=[strict_tool])

    assert len(from_extra_body) == 2
    assert from_extra_body == from_top_level


def test_bedrock_converse_tools_in_extra_body_turn_a_tool_call_written_as_text_into_tool_calls() -> None:
    tool_call_text: Final = json.dumps({"type": "function", "name": "get_weather", "parameters": {"city": "Paris"}})
    reply: Final = ((200, _converse_reply(tool_call_text)),)
    from_extra_body, _ = _opus_converse_call(reply, extra_body={"tools": [_WEATHER_TOOL]})
    from_top_level, _ = _opus_converse_call(reply, tools=[_WEATHER_TOOL])

    assert from_extra_body.choices[0].finish_reason == "tool_calls"
    assert [call.function for call in from_extra_body.choices[0].message.tool_calls] == [
        call.function for call in from_top_level.choices[0].message.tool_calls
    ]


_ANSWER_SCHEMA: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer",
        "schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]},
    },
}


_PROPERTIES_FIELD_SCHEMA: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "palette",
        "schema": {
            "type": "object",
            "properties": {"properties": {"type": "object", "properties": {"color": {"type": "string"}}}},
            "required": ["properties"],
        },
    },
}
_PALETTE_ANSWER: Final = {"properties": {"color": "red"}}
_NESTED_PROPERTIES_FIELD_SCHEMA: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "nested_palette",
        "schema": {
            "type": "object",
            "properties": {
                "properties": {
                    "type": "object",
                    "properties": {"properties": {"type": "object", "properties": {"color": {"type": "string"}}}},
                }
            },
            "required": ["properties"],
        },
    },
}
_NESTED_PALETTE_ANSWER: Final = {"properties": _PALETTE_ANSWER}
_TREE_ANSWER: Final = {"properties": {"properties": "tall"}}


def _schema_with_a_defined_properties_field(
    definition: Mapping[str, object], field_schema: Mapping[str, object], section: str = "$defs"
) -> Mapping[str, object]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "tree",
            "schema": {
                "type": "object",
                section: {"Inner": definition},
                "properties": {"properties": field_schema},
                "required": ["properties"],
            },
        },
    }


_TREE_DEFINITION: Final = {
    "type": "object",
    "properties": {"properties": {"type": "string"}},
    "required": ["properties"],
}
_PALETTE_DEFINITION: Final = {"type": "object", "properties": {"color": {"type": "string"}}, "required": ["color"]}
_STRING_PROPERTIES_FIELD_SCHEMA: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "tree",
        "schema": {"type": "object", "properties": {"properties": {"type": "string"}}, "required": ["properties"]},
    },
}
_PALETTE_MAP_FIELD_SCHEMA: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "palettes",
        "schema": {
            "type": "object",
            "$defs": {"Palette": _PALETTE_DEFINITION},
            "properties": {"properties": {"type": "object", "additionalProperties": {"$ref": "#/$defs/Palette"}}},
            "required": ["properties"],
        },
    },
}
_PALETTE_ALIAS_FIELD_SCHEMA: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "palette",
        "schema": {
            "type": "object",
            "$defs": {"Inner": {"$ref": "#/$defs/Palette"}, "Palette": _PALETTE_DEFINITION},
            "properties": {"properties": {"$ref": "#/$defs/Inner"}},
            "required": ["properties"],
        },
    },
}
_BRANCHING_TREE_DEFINITION: Final = {
    "anyOf": [
        {"type": "object", "properties": {"properties": {"$ref": "#/$defs/Inner"}, label: {"type": "string"}}}
        for label in ("leaf", "branch", "trunk", "root")
    ]
}


def _properties_chain(depth: int) -> Mapping[str, object] | int:
    return 7 if depth == 0 else {"properties": _properties_chain(depth - 1)}


def _properties_field_behind_a_ref_chain(length: int) -> Mapping[str, object]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "chain",
            "schema": {
                "type": "object",
                "$defs": {
                    **{f"Link{index}": {"$ref": f"#/$defs/Link{index + 1}"} for index in range(length)},
                    f"Link{length}": _PALETTE_DEFINITION,
                },
                "properties": {"properties": {"$ref": "#/$defs/Link0"}},
                "required": ["properties"],
            },
        },
    }


def _noted_palette_schema(required: Sequence[str]) -> Mapping[str, object]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "noted_palette",
            "schema": {
                "type": "object",
                "properties": {"properties": _PALETTE_DEFINITION, "note": {"type": "string"}},
                "required": list(required),
            },
        },
    }


_NAMED_PALETTE_SCHEMA: Final = {
    "type": "json_schema",
    "json_schema": {
        "name": "named_palette",
        "schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "properties": {"type": "object", "properties": {"color": {"type": "string"}}},
            },
            "required": ["name", "properties"],
        },
    },
}
_NAMED_PALETTE_ANSWER: Final = {"name": "warm", "properties": {"color": "red"}}
_USER_TOOL_NAMED_JSON_TOOL_CALL: Final = {
    "type": "function",
    "function": {"name": "json_tool_call", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
}


def _json_tool_use_reply(tool_input: Mapping[str, object], name: str = "json_tool_call") -> Mapping[str, object]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"toolUse": {"toolUseId": "tooluse_1", "name": name, "input": tool_input}}],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
    }


def _json_tool_call_reply(answer: Mapping[str, object], written_as_text: bool) -> str | Mapping[str, object]:
    return (
        json.dumps({"type": "function", "name": "json_tool_call", "parameters": answer})
        if written_as_text
        else _json_tool_use_reply(answer)
    )


def _llama_json_schema_reply(
    reply: str | Mapping[str, object],
    stream: bool,
    response_format: Mapping[str, object] | None = _ANSWER_SCHEMA,
    **params: object,
) -> ModelResponse:
    converse_body: Final = _converse_reply(reply) if isinstance(reply, str) else reply
    with respx.mock(assert_all_called=True) as router:
        router.post(url__regex=r"/converse$").mock(return_value=httpx.Response(200, json=converse_body))
        response: Final = litellm.completion(
            model="bedrock/converse/us.meta.llama3-3-70b-instruct-v1:0",
            messages=[{"role": "user", "content": "What is 5 factorial?"}],
            response_format=response_format,
            aws_access_key_id="placeholder-key-id",
            aws_secret_access_key="placeholder-secret",
            aws_region_name="us-east-1",
            client=HTTPHandler(),
            stream=stream,
            **params,
        )
        if isinstance(response, ModelResponse):
            return response
        return litellm.stream_chunk_builder(chunks=list(response))


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
@pytest.mark.parametrize(
    "written",
    [
        {"parameters": {"answer": "120"}},
        {"parameters": {"properties": {"answer": "120"}}},
        {"parameters": json.dumps({"answer": "120"})},
        {"arguments": {"answer": "120"}},
        {"arguments": json.dumps({"answer": "120"})},
        {"arguments": "oops", "parameters": {"answer": "120"}},
    ],
    ids=[
        "plain",
        "properties_wrapped",
        "encoded_as_a_string",
        "under_arguments",
        "under_arguments_as_a_string",
        "parameters_beside_unusable_arguments",
    ],
)
def test_bedrock_converse_json_schema_answer_written_as_json_tool_call_text_comes_back_as_content(
    stream: bool, written: Mapping[str, object]
) -> None:
    reply_text: Final = json.dumps({"type": "function", "name": "json_tool_call", **written})

    response: Final = _llama_json_schema_reply(reply_text, stream)

    choice: Final = response.choices[0]
    assert choice.message.tool_calls is None
    assert json.loads(choice.message.content) == {"answer": "120"}
    assert choice.finish_reason == "stop"


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
@pytest.mark.parametrize("written_as_text", [True, False], ids=["written_as_text", "tool_use_block"])
@pytest.mark.parametrize(
    ("response_format", "answer"),
    [
        (_PROPERTIES_FIELD_SCHEMA, _PALETTE_ANSWER),
        (_NESTED_PROPERTIES_FIELD_SCHEMA, _NESTED_PALETTE_ANSWER),
        (_schema_with_a_defined_properties_field(_TREE_DEFINITION, {"$ref": "#/$defs/Inner"}), _TREE_ANSWER),
        (
            _schema_with_a_defined_properties_field(
                _TREE_DEFINITION, {"anyOf": [{"$ref": "#/$defs/Inner"}, {"type": "null"}]}
            ),
            _TREE_ANSWER,
        ),
        (
            _schema_with_a_defined_properties_field(
                {**_PALETTE_DEFINITION, "required": [], "additionalProperties": True}, {"$ref": "#/$defs/Inner"}
            ),
            _NESTED_PALETTE_ANSWER,
        ),
        (
            _schema_with_a_defined_properties_field(
                {"type": "object", "additionalProperties": {"type": "string"}}, {"$ref": "#/$defs/Inner"}
            ),
            _TREE_ANSWER,
        ),
        (
            _schema_with_a_defined_properties_field({"type": "object", "properties": {}}, {"$ref": "#/$defs/Inner"}),
            _TREE_ANSWER,
        ),
        (
            _schema_with_a_defined_properties_field({"type": "object", "properties": {}}, {"$ref": "#/$defs/Inner"}),
            _NESTED_PALETTE_ANSWER,
        ),
        (_schema_with_a_defined_properties_field({}, {"$ref": "#/$defs/Inner"}), _TREE_ANSWER),
        (_schema_with_a_defined_properties_field(_PALETTE_DEFINITION, {"$ref": "#/$defs/Missing"}), _TREE_ANSWER),
        (_noted_palette_schema(["properties"]), _PALETTE_ANSWER),
        (_noted_palette_schema([]), _PALETTE_ANSWER),
        (
            _schema_with_a_defined_properties_field(
                {**_PALETTE_DEFINITION, "required": [], "patternProperties": {"^p": {"type": "string"}}},
                {"$ref": "#/$defs/Inner"},
            ),
            _NESTED_PALETTE_ANSWER,
        ),
        (_schema_with_a_defined_properties_field(_PALETTE_DEFINITION, {"$ref": "#/$defs/Inner"}), _TREE_ANSWER),
        (_STRING_PROPERTIES_FIELD_SCHEMA, {"properties": "tall"}),
        (_PALETTE_MAP_FIELD_SCHEMA, {"properties": {"properties": {"color": "blue"}}}),
        (_schema_with_a_defined_properties_field({"$ref": "#/$defs/Inner"}, {"$ref": "#/$defs/Inner"}), _TREE_ANSWER),
        (
            _schema_with_a_defined_properties_field(_BRANCHING_TREE_DEFINITION, {"$ref": "#/$defs/Inner"}),
            {"properties": _properties_chain(7)},
        ),
        (_properties_field_behind_a_ref_chain(1_200), {"properties": _PALETTE_ANSWER}),
    ],
    ids=[
        "properties_field",
        "properties_field_holding_a_properties_field",
        "properties_field_holding_a_properties_field_by_ref",
        "optional_properties_field_holding_a_properties_field",
        "properties_field_open_to_other_keys",
        "free_form_object_properties_field",
        "object_properties_field_declaring_no_names",
        "object_properties_field_declaring_no_names_holding_an_object",
        "untyped_properties_field",
        "properties_field_with_a_ref_it_does_not_define",
        "properties_field_beside_an_optional_field",
        "optional_properties_field_beside_an_optional_field",
        "properties_field_with_pattern_keys",
        "properties_field_whose_unwrapped_value_cannot_fit",
        "string_properties_field",
        "model_map_properties_field_holding_a_properties_key",
        "properties_field_whose_ref_points_at_itself",
        "properties_field_too_branching_to_check_in_full",
        "properties_field_behind_a_ref_chain_deeper_than_the_stack",
    ],
)
def test_bedrock_converse_json_schema_keeps_a_top_level_properties_field_the_schema_declares(
    stream: bool, written_as_text: bool, response_format: Mapping[str, object], answer: Mapping[str, object]
) -> None:
    response: Final = _llama_json_schema_reply(
        _json_tool_call_reply(answer, written_as_text), stream, response_format=response_format
    )

    choice: Final = response.choices[0]
    assert choice.message.tool_calls is None
    assert json.loads(choice.message.content) == answer


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
@pytest.mark.parametrize("written_as_text", [True, False], ids=["written_as_text", "tool_use_block"])
@pytest.mark.parametrize(
    ("response_format", "answer"),
    [
        (_PROPERTIES_FIELD_SCHEMA, _PALETTE_ANSWER),
        (_schema_with_a_defined_properties_field(_PALETTE_DEFINITION, {"$ref": "#/$defs/Inner"}), _PALETTE_ANSWER),
        (
            _schema_with_a_defined_properties_field(
                _PALETTE_DEFINITION, {"$ref": "#/definitions/Inner"}, section="definitions"
            ),
            _PALETTE_ANSWER,
        ),
        (
            _schema_with_a_defined_properties_field(
                _PALETTE_DEFINITION, {"anyOf": [{"$ref": "#/$defs/Inner"}, {"type": "null"}]}
            ),
            _PALETTE_ANSWER,
        ),
        (
            _schema_with_a_defined_properties_field(
                _PALETTE_DEFINITION, {"oneOf": [{"$ref": "#/$defs/Inner"}, {"type": "null"}]}
            ),
            _PALETTE_ANSWER,
        ),
        (
            _schema_with_a_defined_properties_field(
                {**_PALETTE_DEFINITION, "additionalProperties": True}, {"$ref": "#/$defs/Inner"}
            ),
            _PALETTE_ANSWER,
        ),
        (_STRING_PROPERTIES_FIELD_SCHEMA, {"properties": "tall"}),
        (
            _schema_with_a_defined_properties_field(
                {"type": "object", "additionalProperties": False}, {"$ref": "#/$defs/Inner"}
            ),
            {"properties": {}},
        ),
        (
            _schema_with_a_defined_properties_field(
                {"type": "object", "properties": {}, "additionalProperties": False}, {"$ref": "#/$defs/Inner"}
            ),
            {"properties": {}},
        ),
        (
            _schema_with_a_defined_properties_field(
                {"type": "object", "additionalProperties": {"type": "string"}}, {"$ref": "#/$defs/Inner"}
            ),
            {"properties": {"color": "red"}},
        ),
        (_noted_palette_schema(["properties"]), {**_PALETTE_ANSWER, "note": "x"}),
        (_noted_palette_schema([]), {"note": "x"}),
        (_schema_with_a_defined_properties_field(_TREE_DEFINITION, {"$ref": "#/$defs/Inner"}), _TREE_ANSWER),
        (
            _schema_with_a_defined_properties_field(
                {"type": "object", "additionalProperties": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
                {"$ref": "#/$defs/Inner"},
            ),
            {"properties": {"color": "red"}},
        ),
        (_PALETTE_MAP_FIELD_SCHEMA, {"properties": {"sky": {"color": "blue"}}}),
        (_PALETTE_ALIAS_FIELD_SCHEMA, _PALETTE_ANSWER),
    ],
    ids=[
        "inline_field",
        "field_by_ref",
        "field_by_draft_7_ref",
        "optional_field",
        "one_of_field",
        "field_open_to_other_keys_that_requires_one",
        "string_field",
        "closed_field_declaring_no_names",
        "closed_field_with_an_empty_names_map",
        "string_map_field",
        "field_beside_an_optional_field",
        "optional_field_beside_an_optional_field",
        "field_holding_a_string_properties_field",
        "optional_string_map_field",
        "model_map_field",
        "field_aliased_through_a_second_ref",
    ],
)
def test_bedrock_converse_json_schema_unwraps_a_second_properties_wrapper_around_a_properties_field(
    stream: bool, written_as_text: bool, response_format: Mapping[str, object], answer: Mapping[str, object]
) -> None:
    response: Final = _llama_json_schema_reply(
        _json_tool_call_reply({"properties": answer}, written_as_text), stream, response_format=response_format
    )

    choice: Final = response.choices[0]
    assert choice.message.tool_calls is None
    assert json.loads(choice.message.content) == answer


@pytest.mark.parametrize(
    ("value_schema", "value"),
    [
        ({"type": "integer"}, 5),
        ({"type": "integer"}, 5.0),
        ({"type": "number"}, 2.5),
        ({"type": "boolean"}, True),
        ({"type": "null"}, None),
        ({"type": "array"}, [1]),
    ],
    ids=["integer", "integer_written_as_float", "number", "boolean", "null", "array"],
)
def test_bedrock_converse_json_schema_keeps_a_map_properties_field_holding_a_value_of_its_type(
    value_schema: Mapping[str, object], value: object
) -> None:
    response_format: Final = _schema_with_a_defined_properties_field(
        {"additionalProperties": value_schema}, {"$ref": "#/$defs/Inner"}
    )
    answer: Final = {"properties": {"properties": value}}

    response: Final = _llama_json_schema_reply(
        _json_tool_call_reply(answer, written_as_text=True), False, response_format=response_format
    )

    assert json.loads(response.choices[0].message.content) == answer


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
@pytest.mark.parametrize(
    "reply",
    [
        json.dumps({"type": "function", "name": "json_tool_call", "parameters": {"properties": _NAMED_PALETTE_ANSWER}}),
        _json_tool_use_reply({"properties": _NAMED_PALETTE_ANSWER}),
    ],
    ids=["written_as_text", "tool_use_block"],
)
def test_bedrock_converse_json_schema_unwraps_properties_when_the_schema_requires_more_than_a_properties_field(
    stream: bool, reply: str | Mapping[str, object]
) -> None:
    response: Final = _llama_json_schema_reply(reply, stream, response_format=_NAMED_PALETTE_SCHEMA)

    choice: Final = response.choices[0]
    assert choice.message.tool_calls is None
    assert json.loads(choice.message.content) == _NAMED_PALETTE_ANSWER


@pytest.mark.parametrize(
    "envelope",
    [{"type": "function", "name": "json_tool_call"}, {"type": "function", "name": "json_tool_call", "parameters": "120"}],
    ids=["no_parameters", "parameters_not_an_object"],
)
def test_bedrock_converse_json_schema_keeps_the_model_text_when_json_tool_call_text_holds_no_answer_object(
    envelope: Mapping[str, object],
) -> None:
    reply_text: Final = json.dumps(envelope)

    response: Final = _llama_json_schema_reply(reply_text, False)

    choice: Final = response.choices[0]
    assert choice.message.tool_calls is None
    assert choice.message.content == reply_text


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
@pytest.mark.parametrize("written_as_text", [True, False], ids=["written_as_text", "tool_use_block"])
@pytest.mark.parametrize(
    ("tool", "tool_name", "response_format"),
    [
        (_WEATHER_TOOL, "get_weather", _ANSWER_SCHEMA),
        (_USER_TOOL_NAMED_JSON_TOOL_CALL, "json_tool_call", None),
        (_USER_TOOL_NAMED_JSON_TOOL_CALL, "json_tool_call", {"type": "json_object"}),
    ],
    ids=["beside_a_json_schema", "named_json_tool_call_without_a_json_schema", "named_json_tool_call_beside_json_object"],
)
def test_bedrock_converse_keeps_a_user_tool_as_a_tool_call(
    stream: bool,
    written_as_text: bool,
    tool: Mapping[str, object],
    tool_name: str,
    response_format: Mapping[str, object] | None,
) -> None:
    reply: Final = (
        json.dumps({"type": "function", "name": tool_name, "parameters": {"city": "Paris"}})
        if written_as_text
        else _json_tool_use_reply({"city": "Paris"}, name=tool_name)
    )

    response: Final = _llama_json_schema_reply(reply, stream, response_format=response_format, tools=[tool])

    choice: Final = response.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert not choice.message.content
    assert [(call.function.name, json.loads(call.function.arguments)) for call in choice.message.tool_calls] == [
        (tool_name, {"city": "Paris"})
    ]


@pytest.mark.parametrize(
    ("model_id", "expected_url"),
    [
        (
            "arn:aws:bedrock:us-west-2:888602223428:provisioned-model/8fxff74qyhs3",
            "https://bedrock-runtime.us-west-2.amazonaws.com/model/"
            "arn%3Aaws%3Abedrock%3Aus-west-2%3A888602223428%3Aprovisioned-model%2F8fxff74qyhs3/converse",
        ),
        (
            "arn:aws:bedrock:eu-central-1:000000000000:application-inference-profile/a0a0a0a0a0a0",
            "https://bedrock-runtime.eu-central-1.amazonaws.com/model/"
            "arn%3Aaws%3Abedrock%3Aeu-central-1%3A000000000000%3Aapplication-inference-profile%2Fa0a0a0a0a0a0/converse",
        ),
    ],
)
@pytest.mark.respx(assert_all_called=True)
def test_bedrock_model_id_arn_sets_converse_url_and_region(
    model_id: str, expected_url: str, respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_REGION_NAME", "ap-south-1")
    route: Final = respx_mock.post(expected_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )

    response: Final = litellm.completion(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[{"role": "user", "content": "What's AWS?"}],
        model_id=model_id,
        aws_access_key_id="AKIAPTUMODELKEY",
        aws_secret_access_key="ptu-model-secret",
        client=HTTPHandler(),
    )

    assert response.choices[0].message.content == "ok"
    assert str(route.calls[0].request.url) == expected_url


@pytest.mark.respx(assert_all_called=True)
def test_bedrock_application_profile_model_and_model_id_use_same_route(respx_mock: respx.Router) -> None:
    application_profile_arn: Final = (
        "arn:aws:bedrock:eu-central-1:000000000000:application-inference-profile/profile-id"
    )
    route: Final = respx_mock.post(
        "https://bedrock-runtime.eu-central-1.amazonaws.com/model/"
        "arn%3Aaws%3Abedrock%3Aeu-central-1%3A000000000000%3Aapplication-inference-profile%2Fprofile-id/converse"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "profile"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )
    model_args: Final = {
        "messages": [{"role": "user", "content": "select the application profile"}],
        "aws_access_key_id": "AKIAPROFILEKEY",
        "aws_secret_access_key": "profile-secret",
        "client": HTTPHandler(),
    }
    litellm.completion(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        model_id=application_profile_arn,
        **model_args,
    )
    litellm.completion(model=f"bedrock/converse/{application_profile_arn}", **model_args)

    assert route.call_count == 2


_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/profile-id"
_PROFILE_ARN_CONVERSE_URL: Final = (
    "https://bedrock-runtime.us-east-1.amazonaws.com/model/"
    "arn%3Aaws%3Abedrock%3Aus-east-1%3A000000000000%3Aapplication-inference-profile%2Fprofile-id/converse"
)


def _routed_profile_request_body(
    respx_mock: respx.Router, litellm_params: dict, model_info: dict, **completion_kwargs: object
) -> dict:
    route: Final = respx_mock.post(_PROFILE_ARN_CONVERSE_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "claude",
                "litellm_params": {
                    "model": f"bedrock/{_PROFILE_ARN}",
                    "aws_access_key_id": "AKIAPROFILEKEY",
                    "aws_secret_access_key": "profile-secret",
                    "aws_region_name": "us-east-1",
                    **litellm_params,
                },
                "model_info": model_info,
            }
        ]
    )
    router.completion(
        model="claude",
        max_tokens=16000,
        drop_params=True,
        client=HTTPHandler(),
        **{"messages": [{"role": "user", "content": "hi"}], **completion_kwargs},
    )
    return json.loads(route.calls[0].request.content)


def _routed_profile_request_fields(
    respx_mock: respx.Router, litellm_params: dict, model_info: dict, thinking: dict
) -> dict:
    return _routed_profile_request_body(respx_mock, litellm_params, model_info, thinking=thinking).get(
        "additionalModelRequestFields", {}
    )


@pytest.mark.parametrize(
    ("litellm_params", "model_info"),
    [
        ({}, {"base_model": "us.anthropic.claude-opus-4-8"}),
        ({"base_model": "bedrock/us.anthropic.claude-opus-4-8"}, {}),
    ],
    ids=["model_info", "litellm_params"],
)
@pytest.mark.respx(assert_all_called=True)
def test_application_profile_arn_keeps_adaptive_thinking_when_base_model_is_adaptive(
    litellm_params: dict, model_info: dict, respx_mock: respx.Router, local_model_cost_map: None
) -> None:
    thinking: Final = {"type": "adaptive", "display": "summarized"}

    fields: Final = _routed_profile_request_fields(respx_mock, litellm_params, model_info, thinking)

    assert fields["thinking"] == thinking


@pytest.mark.respx(assert_all_called=True)
def test_application_profile_arn_drops_disabled_thinking_when_base_model_always_thinks(
    respx_mock: respx.Router, local_model_cost_map: None
) -> None:
    fields: Final = _routed_profile_request_fields(
        respx_mock, {}, {"base_model": "us.anthropic.claude-fable-5"}, {"type": "disabled"}
    )

    assert "thinking" not in fields


@pytest.mark.respx(assert_all_called=True)
def test_application_profile_arn_without_base_model_warns_when_adaptive_thinking_becomes_a_budget(
    respx_mock: respx.Router, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        fields: Final = _routed_profile_request_fields(respx_mock, {}, {}, {"type": "adaptive"})

    assert fields["thinking"]["type"] == "enabled"
    assert any(
        _PROFILE_ARN in record.getMessage()
        and "`model_info.base_model`" in record.getMessage()
        and "system inference profile or foundation model" in record.getMessage()
        and "`base_model` argument" in record.getMessage()
        for record in caplog.records
    )


_CACHED_FOR_AN_HOUR: Final = {"type": "ephemeral", "ttl": "1h"}
_OPUS: Final = "us.anthropic.claude-opus-4-8"
_LLAMA: Final = "us.meta.llama3-3-70b-instruct-v1:0"


def _cache_points(node: object) -> Iterator[object]:
    if isinstance(node, dict):
        yield from ((node["cachePoint"],) if "cachePoint" in node else ())
        yield from (point for value in node.values() for point in _cache_points(value))
    elif isinstance(node, list):
        yield from (point for item in node for point in _cache_points(item))


@pytest.mark.parametrize(
    ("model_info", "expected_cache_point"),
    [
        ({"base_model": _OPUS}, {"type": "default", "ttl": "1h"}),
        ({"base_model": _OPUS, "supports_bedrock_converse_cache_point": False}, None),
        ({"base_model": _OPUS, "supports_bedrock_converse_cache_point": True}, {"type": "default", "ttl": "1h"}),
        ({"base_model": _LLAMA}, None),
        ({"base_model": _LLAMA, "supports_bedrock_converse_cache_point": True}, {"type": "default"}),
        ({"base_model": _OPUS, "supports_prompt_cache_breakpoint": False}, {"type": "default", "ttl": "1h"}),
        ({"base_model": _LLAMA, "supports_prompt_cache_breakpoint": True}, None),
        (
            {
                "base_model": _OPUS,
                "supports_bedrock_converse_cache_point": False,
                "supports_prompt_cache_breakpoint": True,
            },
            None,
        ),
        (
            {"base_model": _OPUS, "supports_bedrock_converse_cache_point": None},
            {"type": "default", "ttl": "1h"},
        ),
    ],
    ids=[
        "base_model_allows",
        "deployment_disables",
        "deployment_enables_keeps_ttl",
        "base_model_disallows",
        "deployment_enables",
        "openai_breakpoint_opt_out_keeps_claude_caching",
        "openai_breakpoint_opt_in_does_not_enable_cache_points",
        "dedicated_opt_out_beats_openai_breakpoint_opt_in",
        "null_dedicated_flag_falls_back_to_base_model",
    ],
)
@pytest.mark.respx(assert_all_called=True)
def test_application_profile_arn_cache_points_follow_deployment_setting_then_base_model(
    model_info: dict, expected_cache_point: dict | None, respx_mock: respx.Router, local_model_cost_map: None
) -> None:
    body: Final = _routed_profile_request_body(
        respx_mock,
        {},
        model_info,
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": _CACHED_FOR_AN_HOUR}]},
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": _CACHED_FOR_AN_HOUR}]},
        ],
        tools=[
            {
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
                "cache_control": _CACHED_FOR_AN_HOUR,
            }
        ],
    )

    expected: Final = [] if expected_cache_point is None else [expected_cache_point] * 3
    assert list(_cache_points(body)) == expected, body


@pytest.mark.respx(assert_all_called=True)
def test_bedrock_cross_region_inference_profile_keeps_prefix_in_converse_url(respx_mock: respx.Router) -> None:
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-west-2.amazonaws.com/model/us.meta.llama3-3-70b-instruct-v1%3A0/converse"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "routed"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )

    response: Final = litellm.completion(
        model="bedrock/us.meta.llama3-3-70b-instruct-v1:0",
        messages=[{"role": "user", "content": "route to the cross-region model"}],
        aws_access_key_id="AKIACROSSREGIONKEY",
        aws_secret_access_key="cross-region-secret",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert response.choices[0].message.content == "routed"
    assert route.call_count == 1


@pytest.mark.respx(assert_all_called=True)
def test_bedrock_converse_like_proxy_uses_bearer_api_key(respx_mock: respx.Router) -> None:
    route: Final = respx_mock.post("https://some-api-url/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )
    response: Final = litellm.completion(
        model="bedrock/converse_like/us.amazon.nova-pro-v1:0",
        messages=[{"role": "user", "content": "Tell me a joke"}],
        api_key="Token",
        api_base="https://some-api-url/models",
        client=HTTPHandler(),
    )
    request: Final = route.calls[0].request

    assert request.headers["authorization"] == "Bearer Token"
    assert "x-amz-date" not in request.headers
    assert response.choices[0].message.content == "ok"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.respx(assert_all_called=True)
def test_bedrock_converse_like_request_body_has_no_aws_auth_settings(respx_mock: respx.Router, stream: bool) -> None:
    route: Final = respx_mock.post("https://some-api-url/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )
    aws_settings: Final = {
        key: f"{key}-value" for key in (*AWS_AUTH_PARAM_KEYS, "aws_region_name", "aws_bedrock_runtime_endpoint")
    } | {"aws_session_tags": [{"Key": "team", "Value": "genai"}]}
    litellm.completion(
        model="bedrock/converse_like/us.amazon.nova-pro-v1:0",
        messages=[{"role": "user", "content": "Tell me a joke"}],
        api_base="https://some-api-url/models",
        stream=stream,
        top_k=5,
        client=HTTPHandler(),
        **aws_settings,
    )

    assert json.loads(route.calls[0].request.content) == {
        "messages": [{"role": "user", "content": [{"text": "Tell me a joke"}]}],
        "inferenceConfig": {},
        "additionalModelRequestFields": {"inferenceConfig": {"topK": 5}},
    }, f"{sorted(aws_settings)} are LiteLLM auth settings and must not reach the Converse body"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.respx(assert_all_called=True)
def test_bedrock_converse_like_request_body_has_no_stream_field(respx_mock: respx.Router, stream: bool) -> None:
    route: Final = respx_mock.post("https://some-api-url/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )
    litellm.completion(
        model="bedrock/converse_like/us.amazon.nova-pro-v1:0",
        messages=[{"role": "user", "content": "Tell me a joke"}],
        api_key="Token",
        api_base="https://some-api-url/models",
        stream=stream,
        top_k=5,
        client=HTTPHandler(),
    )

    assert json.loads(route.calls[0].request.content) == {
        "messages": [{"role": "user", "content": [{"text": "Tell me a joke"}]}],
        "inferenceConfig": {},
        "additionalModelRequestFields": {"inferenceConfig": {"topK": 5}},
    }, f"stream={stream} must not reach the Converse body"


def _converse_event_frame(event_type: str, body: Mapping[str, object]) -> bytes:
    def header(name: str, value: str) -> bytes:
        return bytes([len(name)]) + name.encode() + bytes([7]) + struct.pack(">H", len(value)) + value.encode()

    payload: Final = json.dumps(body).encode()
    headers: Final = b"".join(
        header(name, value)
        for name, value in {
            ":event-type": event_type,
            ":content-type": "application/json",
            ":message-type": "event",
        }.items()
    )
    prelude: Final = struct.pack(">II", 12 + len(headers) + len(payload) + 4, len(headers))
    frame: Final = prelude + struct.pack(">I", binascii.crc32(prelude)) + headers + payload
    return frame + struct.pack(">I", binascii.crc32(frame))


def _converse_event_stream_response() -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "application/vnd.amazon.eventstream"},
        content=b"".join(
            (
                _converse_event_frame("messageStart", {"role": "assistant"}),
                _converse_event_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "Hello"}}),
                _converse_event_frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": " there"}}),
                _converse_event_frame("contentBlockStop", {"contentBlockIndex": 0}),
                _converse_event_frame("messageStop", {"stopReason": "end_turn"}),
                _converse_event_frame(
                    "metadata",
                    {"usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}, "metrics": {"latencyMs": 10}},
                ),
            )
        ),
    )


_CONVERSE_LIKE_STREAM_URL: Final = "https://some-api-url/model/nova/converse-stream"


def _streamed_text_finish_reasons_and_token_counts(
    chunks: Sequence[ModelResponse],
) -> tuple[str, list[str], list[tuple[int, int, int]]]:
    choices: Final = [chunk.choices[0] for chunk in chunks if chunk.choices]
    usages: Final = [usage for chunk in chunks if (usage := getattr(chunk, "usage", None)) is not None]
    return (
        "".join(choice.delta.content or "" for choice in choices),
        [choice.finish_reason for choice in choices if choice.finish_reason],
        [(usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) for usage in usages],
    )


@pytest.mark.respx(assert_all_called=True)
def test_bedrock_converse_like_stream_decodes_the_aws_event_stream(respx_mock: respx.Router) -> None:
    respx_mock.post(_CONVERSE_LIKE_STREAM_URL).mock(return_value=_converse_event_stream_response())

    chunks: Final = list(
        litellm.completion(
            model="bedrock/converse_like/us.amazon.nova-pro-v1:0",
            messages=[{"role": "user", "content": "Say hi"}],
            api_key="Token",
            api_base=_CONVERSE_LIKE_STREAM_URL,
            stream=True,
            stream_options={"include_usage": True},
            client=HTTPHandler(),
        )
    )

    assert _streamed_text_finish_reasons_and_token_counts(chunks) == ("Hello there", ["stop"], [(3, 2, 5)])


@pytest.mark.asyncio
async def test_bedrock_converse_like_async_stream_decodes_the_aws_event_stream() -> None:
    stream: Final = await litellm.acompletion(
        model="bedrock/converse_like/us.amazon.nova-pro-v1:0",
        messages=[{"role": "user", "content": "Say hi"}],
        api_key="Token",
        api_base=_CONVERSE_LIKE_STREAM_URL,
        stream=True,
        stream_options={"include_usage": True},
        client=AsyncHTTPHandler(transport=httpx.MockTransport(lambda _: _converse_event_stream_response())),
    )
    chunks: Final = [chunk async for chunk in stream]

    assert _streamed_text_finish_reasons_and_token_counts(chunks) == ("Hello there", ["stop"], [(3, 2, 5)])


_CONVERSE_LIKE_CONVERSE_URL: Final = "https://some-api-url/model/nova/converse"


@pytest.mark.parametrize(
    "api_base", [_CONVERSE_LIKE_CONVERSE_URL, _CONVERSE_LIKE_STREAM_URL, f"{_CONVERSE_LIKE_CONVERSE_URL}/"]
)
@pytest.mark.respx(assert_all_called=True)
def test_bedrock_converse_like_stream_calls_converse_stream_for_either_bedrock_url(
    respx_mock: respx.Router, api_base: str
) -> None:
    respx_mock.post(_CONVERSE_LIKE_STREAM_URL).mock(return_value=_converse_event_stream_response())

    chunks: Final = list(
        litellm.completion(
            model="bedrock/converse_like/us.amazon.nova-pro-v1:0",
            messages=[{"role": "user", "content": "Say hi"}],
            api_key="Token",
            api_base=api_base,
            stream=True,
            client=HTTPHandler(),
        )
    )

    assert _streamed_text_finish_reasons_and_token_counts(chunks)[0] == "Hello there"


@pytest.mark.parametrize(
    "api_base", [_CONVERSE_LIKE_CONVERSE_URL, _CONVERSE_LIKE_STREAM_URL, f"{_CONVERSE_LIKE_CONVERSE_URL}/"]
)
@pytest.mark.respx(assert_all_called=True)
def test_bedrock_converse_like_non_stream_posts_to_the_api_base_as_given(
    respx_mock: respx.Router, api_base: str
) -> None:
    respx_mock.post(api_base).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )

    response: Final = litellm.completion(
        model="bedrock/converse_like/us.amazon.nova-pro-v1:0",
        messages=[{"role": "user", "content": "Say hi"}],
        api_key="Token",
        api_base=api_base,
        client=HTTPHandler(),
    )

    assert response.choices[0].message.content == "ok"


@pytest.mark.parametrize("model", ["us.openai.gpt-5.6-terra", "us.xai.grok-4.6"])
@pytest.mark.respx(assert_all_called=True)
def test_converse_like_sends_a_converse_body_for_models_that_default_to_native_chat_completions(
    respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    assert BedrockModelInfo.get_bedrock_route(model) == "chat_completions", (
        f"{model} no longer defaults to native Chat Completions, so it does not cover this regression"
    )
    route: Final = respx_mock.post("https://some-api-url/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )

    response: Final = litellm.completion(
        model=f"bedrock/converse_like/{model}",
        messages=[{"role": "user", "content": "Tell me a joke"}],
        max_tokens=16,
        api_key="Token",
        api_base="https://some-api-url/models",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls[0].request.content) == {
        "messages": [{"role": "user", "content": [{"text": "Tell me a joke"}]}],
        "inferenceConfig": {"maxTokens": 16},
    }
    assert response.choices[0].message.content == "ok"


def test_transform_thinking_blocks_unwraps_redacted_content_to_claude_native_data():
    """Converse returns Claude's redacted data base64-wrapped. Handing it out as is made the Anthropic API and
    Bedrock Invoke 400 with "Invalid `data` in `redacted_thinking` block" when the history was replayed there."""
    native_data: Final = "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3rAFBa8cr3qpP"
    thinking_blocks: Final = [
        {"reasoningText": {"text": "This is a test", "signature": "test_signature"}},
        {"redactedContent": base64.b64encode(native_data.encode()).decode()},
    ]

    transformed_thinking_blocks: Final = AmazonConverseConfig()._transform_thinking_blocks(thinking_blocks)

    assert transformed_thinking_blocks == [
        {"type": "thinking", "thinking": "This is a test", "signature": "test_signature"},
        {"type": "redacted_thinking", "data": native_data},
    ]


def test_apply_tool_call_transformation_if_needed():
    from litellm.types.utils import Message

    config = AmazonConverseConfig()
    tool_calls = [
        {
            "type": "function",
            "function": {
                "name": "test_function",
                "arguments": "test_arguments",
            },
        },
    ]
    tool_response = {
        "type": "function",
        "name": "test_function",
        "parameters": {"test": "test"},
    }
    message = Message(
        role="user",
        content=json.dumps(tool_response),
    )
    transformed_message, _ = config.apply_tool_call_transformation_if_needed(message, tool_calls)
    assert len(transformed_message.tool_calls) == 1
    assert transformed_message.tool_calls[0].function.name == "test_function"
    assert transformed_message.tool_calls[0].function.arguments == json.dumps(tool_response["parameters"])


def test_transform_tool_call_with_cache_control():
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Am I lost?"}]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_location",
                "description": "Get the user's location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        },
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
            "cache_control": {"type": "ephemeral"},
        },
    ]

    result = config._transform_request(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"tools": tools},
        litellm_params={},
        headers={},
    )

    assert "toolConfig" in result
    assert "tools" in result["toolConfig"]

    assert len(result["toolConfig"]["tools"]) == 2

    function_out_msg = result["toolConfig"]["tools"][0]
    print(function_out_msg)
    assert function_out_msg["toolSpec"]["name"] == "get_location"
    assert function_out_msg["toolSpec"]["description"] == "Get the user's location"
    assert function_out_msg["toolSpec"]["inputSchema"]["json"]["properties"]["location"]["type"] == "string"

    transformed_cache_msg = result["toolConfig"]["tools"][1]
    assert "cachePoint" in transformed_cache_msg
    assert transformed_cache_msg["cachePoint"]["type"] == "default"


def test_reasoning_with_forced_tool_choice_switches_to_auto():
    config = AmazonConverseConfig()

    non_default_params = {
        "tools": [
            {
                "type": "function",
                "function": {"name": "get_current_weather", "parameters": {}},
            }
        ],
        "tool_choice": "required",
        "reasoning_effort": "low",
    }

    optional_params = config.map_openai_params(
        model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        non_default_params=non_default_params,
        optional_params={},
        drop_params=False,
    )

    assert optional_params["tool_choice"] == {"auto": {}}


@pytest.mark.parametrize(
    "model, param, value, expected_max_tokens",
    [
        ("us.openai.gpt-6-astra", "max_tokens", 1, 16),
        ("us.openai.gpt-6-astra", "max_completion_tokens", 1, 16),
        ("us.openai.gpt-6-astra", "max_tokens", 64, 64),
        ("us.xai.grok-4.6", "max_tokens", 1, 16),
        ("global.xai.grok-4.6", "max_completion_tokens", 1, 16),
        ("us.xai.grok-4.6", "max_tokens", 32, 32),
        ("us.moonshotai.kimi-k3", "max_tokens", 1, 16),
        ("global.moonshotai.kimi-k3", "max_completion_tokens", 1, 16),
        ("moonshotai.kimi-k3", "max_tokens", 64, 64),
        (
            "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.moonshotai.kimi-k3",
            "max_tokens",
            1,
            16,
        ),
        ("moonshotai.kimi-k2.5", "max_tokens", 1, 1),
        ("anthropic.claude-sonnet-4-5-20250929-v1:0", "max_tokens", 1, 1),
        ("arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.openai.gpt-6-astra", "max_tokens", 1, 16),
        ("arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.xai.grok-4.6", "max_tokens", 1, 16),
        ("arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123xyz", "max_tokens", 1, 1),
    ],
)
def test_map_openai_params_enforces_minimum_max_tokens_for_openai_compat_models(
    model: str, param: str, value: int, expected_max_tokens: int
):
    optional_params = AmazonConverseConfig().map_openai_params(
        non_default_params={param: value},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["maxTokens"] == expected_max_tokens


_BEDROCK_CONVERSE_FLOOR_FAMILY: Final = re.compile(r"openai\.gpt-|xai\.grok-|moonshotai\.kimi-k3")
_BEDROCK_CONVERSE_FLOOR_FAMILY_IDS: Final = tuple(
    key
    for key, row in GetModelCostMap.loaded_model_cost_map().items()
    if row.get("litellm_provider") in ("bedrock", "bedrock_converse") and _BEDROCK_CONVERSE_FLOOR_FAMILY.search(key)
)


@pytest.mark.parametrize("model", _BEDROCK_CONVERSE_FLOOR_FAMILY_IDS)
def test_every_bedrock_gpt_grok_and_kimi_row_floors_max_tokens_at_its_own_value_except_gpt_oss(model: str):
    row: Final = GetModelCostMap.loaded_model_cost_map()[model]
    optional_params: Final = AmazonConverseConfig().map_openai_params(
        non_default_params={"max_tokens": 1},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["maxTokens"] == (1 if "gpt-oss" in model else row["bedrock_converse_min_max_tokens"])


@pytest.mark.parametrize(
    ("model", "row", "expected_max_tokens"),
    [
        ("us.example.chat-v1", {"bedrock_converse_min_max_tokens": 16}, 16),
        ("us.example.chat-v1", {"bedrock_converse_min_max_tokens": 8}, 8),
        ("us.example.chat-v1", {"bedrock_converse_min_max_tokens": 16.0}, 16),
        ("us.openai.gpt-example-v1", {"bedrock_converse_min_max_tokens": 0}, 1),
        ("us.openai.gpt-example-v1", {"bedrock_converse_min_max_tokens": 0.0}, 1),
        ("us.example.chat-v1", {"bedrock_converse_min_max_tokens": 16.5}, 1),
        ("us.openai.gpt-example-v1", {"bedrock_converse_min_max_tokens": True}, 16),
        ("us.openai.gpt-example-v1", {"bedrock_converse_min_max_tokens": -1}, 16),
    ],
)
def test_max_tokens_floor_follows_the_cost_map_row_over_the_model_name(
    model: str, row: dict[str, object], expected_max_tokens: int, local_model_cost_map: None
) -> None:
    litellm.register_model({model: {"litellm_provider": "bedrock_converse", "mode": "chat", **row}})
    optional_params: Final = AmazonConverseConfig().map_openai_params(
        non_default_params={"max_tokens": 1},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["maxTokens"] == expected_max_tokens


@pytest.mark.parametrize("route", ["", "converse/", "bedrock/converse/"])
@pytest.mark.parametrize(("regional_floor", "expected_max_tokens"), [(32, 32), (0, 1)])
def test_max_tokens_floor_reads_the_deployment_region_row_before_its_bare_and_global_rows(
    route: str, regional_floor: int, expected_max_tokens: int, local_model_cost_map: None
) -> None:
    litellm.register_model(
        {
            key: {"litellm_provider": "bedrock_converse", "mode": "chat", "bedrock_converse_min_max_tokens": floor}
            for key, floor in (
                ("openai.gpt-example-v1", 16),
                ("global.openai.gpt-example-v1", 16),
                ("us.openai.gpt-example-v1", regional_floor),
            )
        }
    )
    optional_params: Final = AmazonConverseConfig().map_openai_params(
        non_default_params={"max_tokens": 1},
        optional_params={},
        model=f"{route}us.openai.gpt-example-v1",
        drop_params=False,
    )

    assert optional_params["maxTokens"] == expected_max_tokens


@pytest.mark.parametrize(
    "model",
    [
        "us-gov-east-1/openai.gpt-example-v1",
        "converse/us-gov-east-1/openai.gpt-example-v1",
        "us-gov-east-1/converse/openai.gpt-example-v1",
    ],
)
@pytest.mark.parametrize(("aws_region_floor", "expected_max_tokens"), [(48, 48), (0, 1)])
def test_max_tokens_floor_reads_the_deployment_aws_region_row_before_its_bare_row(
    model: str,
    aws_region_floor: int,
    expected_max_tokens: int,
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key, floor in (
        ("openai.gpt-example-v1", 16),
        ("bedrock/us-gov-east-1/openai.gpt-example-v1", aws_region_floor),
    ):
        monkeypatch.setitem(
            litellm.model_cost,
            key,
            {"litellm_provider": "bedrock_converse", "mode": "chat", "bedrock_converse_min_max_tokens": floor},
        )
    optional_params: Final = AmazonConverseConfig().map_openai_params(
        non_default_params={"max_tokens": 1},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["maxTokens"] == expected_max_tokens


@pytest.mark.parametrize(
    ("model", "expected_max_tokens"),
    [
        ("apac.openai.gpt-6-luna", 16),
        ("eu.openai.gpt-9-unlisted", 16),
        ("eu.xai.grok-9-unlisted", 16),
        ("eu.openai.gpt-oss-999b", 1),
        ("eu.example.unlisted-v1", 1),
    ],
)
def test_max_tokens_floor_for_a_model_without_its_own_cost_map_row(model: str, expected_max_tokens: int) -> None:
    optional_params: Final = AmazonConverseConfig().map_openai_params(
        non_default_params={"max_tokens": 1},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["maxTokens"] == expected_max_tokens


@pytest.mark.parametrize(
    ("model", "expected_max_tokens"),
    [
        ("us.openai.gpt-example-v1", 16),
        ("us.xai.grok-example-v1", 16),
        ("us.moonshotai.kimi-k3-example-v1", 16),
        ("us.openai.gpt-oss-example-v1", 1),
        ("us.example.chat-v1", 1),
    ],
)
def test_max_tokens_floor_for_a_registered_model_that_leaves_out_the_floor_field(
    model: str, expected_max_tokens: int, local_model_cost_map: None
) -> None:
    litellm.register_model(
        {
            model: {
                "litellm_provider": "bedrock_converse",
                "mode": "chat",
                "input_cost_per_token": 1e-06,
                "output_cost_per_token": 2e-06,
            }
        }
    )
    optional_params: Final = AmazonConverseConfig().map_openai_params(
        non_default_params={"max_tokens": 1},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["maxTokens"] == expected_max_tokens


_COST_MAP_ROW: Final = TypeAdapter(dict[str, object])


def _without_converse_floor(row: object) -> object:
    if not isinstance(row, dict):
        return row
    fields: Final = _COST_MAP_ROW.validate_python(row)
    return {field: value for field, value in fields.items() if field != "bedrock_converse_min_max_tokens"}


@pytest.fixture
def cost_map_from_before_the_converse_floor_field(local_model_cost_map: None) -> None:
    bundled: Final = GetModelCostMap.load_local_model_cost_map()
    catalog: Final = {key: _without_converse_floor(row) for key, row in bundled.items()}
    assert isinstance(install_model_cost_map(json.dumps(catalog).encode()), ModelCostMapReloaded)


@pytest.mark.parametrize(
    ("model", "expected_max_tokens"),
    [
        ("us.openai.gpt-5.6-sol", 16),
        ("us.openai.gpt-daybreak-blue-6-luna", 16),
        ("us.xai.grok-4.7", 16),
        ("openai.gpt-oss-120b-1:0", 1),
    ],
)
def test_max_tokens_floor_survives_a_cost_map_refresh_that_predates_the_floor_field(
    model: str, expected_max_tokens: int, cost_map_from_before_the_converse_floor_field: None
) -> None:
    optional_params: Final = AmazonConverseConfig().map_openai_params(
        non_default_params={"max_tokens": 1},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["maxTokens"] == expected_max_tokens


_ROWS_WITHOUT_THE_FLOOR_FIELD: Final = (
    "us.openai.gpt-7-example",
    "eu.openai.gpt-7-example",
    "us.xai.grok-9-example",
    "us.openai.gpt-oss-999b-example",
    "us.example.chat-v2",
)


@pytest.fixture
def self_hosted_cost_map_with_rows_that_leave_out_the_floor_field(local_model_cost_map: None) -> None:
    bundled: Final = GetModelCostMap.load_local_model_cost_map()
    new_rows: Final = {
        key: {"litellm_provider": "bedrock_converse", "mode": "chat", "input_cost_per_token": 1e-06}
        for key in _ROWS_WITHOUT_THE_FLOOR_FIELD
    }
    assert isinstance(install_model_cost_map(json.dumps({**bundled, **new_rows}).encode()), ModelCostMapReloaded)


@pytest.mark.parametrize(
    ("model", "expected_max_tokens"),
    [
        ("us.openai.gpt-7-example", 16),
        ("eu.openai.gpt-7-example", 16),
        ("us.xai.grok-9-example", 16),
        ("us.openai.gpt-oss-999b-example", 1),
        ("us.example.chat-v2", 1),
        ("us.openai.gpt-6-luna", 16),
    ],
)
def test_max_tokens_floor_for_a_self_hosted_cost_map_row_that_leaves_out_the_floor_field(
    model: str, expected_max_tokens: int, self_hosted_cost_map_with_rows_that_leave_out_the_floor_field: None
) -> None:
    optional_params: Final = AmazonConverseConfig().map_openai_params(
        non_default_params={"max_tokens": 1},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["maxTokens"] == expected_max_tokens


@pytest.mark.parametrize(
    ("floor", "model", "expected_max_tokens"),
    [
        ("16", "us.example.chat-v3", 1),
        ("0", "us.openai.gpt-7-example", 16),
        (True, "us.openai.gpt-7-example", 16),
    ],
)
def test_max_tokens_floor_ignores_a_self_hosted_floor_that_is_not_a_json_number(
    floor: str | bool, model: str, expected_max_tokens: int, local_model_cost_map: None
) -> None:
    bundled: Final = GetModelCostMap.load_local_model_cost_map()
    row: Final = {
        "litellm_provider": "bedrock_converse",
        "mode": "chat",
        "input_cost_per_token": 1e-06,
        "bedrock_converse_min_max_tokens": floor,
    }
    assert isinstance(install_model_cost_map(json.dumps({**bundled, model: row}).encode()), ModelCostMapReloaded)
    optional_params: Final = AmazonConverseConfig().map_openai_params(
        non_default_params={"max_tokens": 1},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["maxTokens"] == expected_max_tokens


@pytest.mark.parametrize(
    "model",
    [
        "us.openai.gpt-5.6-sol",
        "global.openai.gpt-5.6-terra",
        "bedrock/converse/us.openai.gpt-5.6-luna",
        "us.openai.gpt-6-astra",
        "bedrock/converse/global.openai.gpt-6-astra",
        "global.openai.gpt-daybreak-blue-6-sol",
        "bedrock/converse/us.openai.gpt-daybreak-blue-6-luna",
        "us.openai.gpt-daybreak-blue-5.6-sol",
    ],
)
def test_reasoning_effort_maps_to_reasoning_effort_for_openai_gpt5_converse(model, local_model_cost_map):
    """OpenAI GPT-5.x on Bedrock Converse routes reasoning_effort to
    ``additionalModelRequestFields.reasoning.effort`` rather than Anthropic ``thinking``."""
    config = AmazonConverseConfig()

    assert "reasoning_effort" in config.get_supported_openai_params(model=model)

    optional_params = config.map_openai_params(
        non_default_params={"reasoning_effort": "high"},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["reasoning"] == {"effort": "high"}
    assert "thinking" not in optional_params
    assert "reasoning_effort" not in optional_params

    _, additional_request_params, _, _ = config._prepare_request_params(optional_params, model)
    assert additional_request_params["reasoning"] == {"effort": "high"}
    assert "thinking" not in additional_request_params


@pytest.mark.parametrize(
    "model",
    [
        "us.openai.gpt-5.6-luna",
        "bedrock/converse/global.openai.gpt-5.6-terra",
        "us.openai.gpt-6-astra",
    ],
)
def test_openai_gpt5_converse_rejects_effort_level_disabled_in_model_map(
    model: str, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
) -> None:
    config = AmazonConverseConfig()
    assert litellm.utils.is_explicitly_disabled_factory(
        model=model, custom_llm_provider="bedrock_converse", key="supports_minimal_reasoning_effort"
    )

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="minimal") as raised:
        config.map_openai_params(
            non_default_params={"reasoning_effort": "minimal"},
            optional_params={},
            model=model,
            drop_params=False,
        )
    assert "`drop_params: true` under `litellm_settings`" in str(raised.value)

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        optional_params: Final = config.map_openai_params(
            non_default_params={"reasoning_effort": "minimal"},
            optional_params={},
            model=model,
            drop_params=True,
        )
    _, additional_request_params, _, _ = config._prepare_request_params(optional_params, model)
    assert "reasoning" not in additional_request_params
    assert "thinking" not in additional_request_params
    dropped: Final = [r.getMessage() for r in caplog.records if "Dropping reasoning_effort='minimal'" in r.getMessage()]
    assert len(dropped) == 1 and model in dropped[0]
    assert "model_info" not in dropped[0]


@pytest.mark.parametrize(
    "model",
    [
        "us.openai.gpt-5.6-sol",
        "bedrock/converse/global.openai.gpt-5.6-luna",
        "us.openai.gpt-6-astra",
    ],
)
def test_openai_gpt5_converse_never_forwards_thinking(model, local_model_cost_map):
    """GPT-5.x on Converse must never send Anthropic ``thinking``/``output_config`` (Bedrock rejects them).

    Regression: ``thinking`` is not advertised as supported, and even when supplied alongside
    ``reasoning_effort`` in either order it never survives into the request."""
    config = AmazonConverseConfig()

    supported = config.get_supported_openai_params(model=model)
    assert "thinking" not in supported
    assert "output_config" not in supported

    thinking_block = {"type": "enabled", "budget_tokens": 2048}
    for non_default_params in (
        {"reasoning_effort": "high", "thinking": thinking_block},
        {"thinking": thinking_block, "reasoning_effort": "high"},
    ):
        optional_params = config.map_openai_params(
            non_default_params=dict(non_default_params),
            optional_params={},
            model=model,
            drop_params=False,
        )
        _, additional_request_params, _, _ = config._prepare_request_params(optional_params, model)
        assert additional_request_params["reasoning"] == {"effort": "high"}
        assert "thinking" not in additional_request_params


@pytest.mark.parametrize(
    "model", ["global.openai.gpt-daybreak-blue-6-sol", "bedrock/converse/us.openai.gpt-daybreak-blue-6-luna"]
)
def test_daybreak_blue_converse_effort_adds_no_thinking_budget(model: str, local_model_cost_map: None) -> None:
    """Daybreak Blue's ``reasoning_effort`` used to leave as an Anthropic ``thinking`` budget (Bedrock 400
    "Unknown parameter: 'thinking'"), with a ``maxTokens`` bump and a thinking-usage response path riding along."""
    config: Final = AmazonConverseConfig()

    optional_params: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": "high", "max_tokens": 1024},
        optional_params={},
        model=model,
        drop_params=False,
    )
    assert optional_params["maxTokens"] == 1024

    request: Final = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=dict(optional_params),
        litellm_params={},
        headers={},
    )

    assert request["additionalModelRequestFields"] == {"reasoning": {"effort": "high"}}
    assert request["inferenceConfig"]["maxTokens"] == 1024
    assert "additionalModelResponseFieldPaths" not in request


@pytest.mark.parametrize(
    "non_default_params, effort",
    [
        ({"reasoning_effort": "high", "thinking": {"type": "enabled", "budget_tokens": 2048}}, "high"),
        ({"thinking": {"type": "enabled", "budget_tokens": 2048}, "reasoning_effort": "low"}, "low"),
    ],
)
def test_daybreak_blue_converse_never_forwards_thinking(
    non_default_params: dict[str, object], effort: str, local_model_cost_map: None
) -> None:
    """An Anthropic ``thinking`` block sent next to ``reasoning_effort`` never reaches Bedrock for Daybreak Blue."""
    model: Final = "global.openai.gpt-daybreak-blue-6-sol"
    config: Final = AmazonConverseConfig()

    optional_params: Final = config.map_openai_params(
        non_default_params=dict(non_default_params), optional_params={}, model=model, drop_params=False
    )
    _, additional_request_params, _, _ = config._prepare_request_params(optional_params, model)

    assert additional_request_params == {"reasoning": {"effort": effort}}


_AMAZON_ERGO_ROUTES: Final = (
    "global.amazon.ergo-1.0",
    "us.amazon.ergo-1.0",
    "bedrock/converse/global.amazon.ergo-1.0",
)


@pytest.mark.parametrize("model", _AMAZON_ERGO_ROUTES)
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_amazon_ergo_converse_sends_reasoning_effort_block(model: str, effort: str, local_model_cost_map: None) -> None:
    """Ergo reads its effort only from ``additionalModelRequestFields.reasoning.effort`` and answers 200 to the
    Anthropic ``thinking`` budget while ignoring it, so its price-map flag routes every level to the block."""
    config: Final = AmazonConverseConfig()

    assert "reasoning_effort" in config.get_supported_openai_params(model=model)

    optional_params: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": effort},
        optional_params={},
        model=model,
        drop_params=False,
    )
    _, additional_request_params, _, _ = config._prepare_request_params(optional_params, model)
    assert additional_request_params == {"reasoning": {"effort": effort}}


@pytest.mark.parametrize(
    ("reasoning", "effort"),
    [
        pytest.param({"reasoning_effort": "none"}, "none", id="effort none"),
        pytest.param({"reasoning_effort": "minimal"}, "minimal", id="effort minimal"),
        pytest.param({"thinking": {"type": "disabled"}}, "none", id="thinking disabled"),
        pytest.param({"thinking": {"type": "enabled", "budget_tokens": 512}}, "minimal", id="budget under 1024"),
    ],
)
def test_amazon_ergo_converse_refuses_or_drops_effort_levels_it_rejects(
    reasoning: dict[str, object], effort: str, local_model_cost_map: None, caplog: pytest.LogCaptureFixture
) -> None:
    """Ergo always reasons: ``reasoning.effort`` ``none`` or ``minimal`` is a Bedrock 400, so litellm refuses the
    level, or drops it under drop_params, instead of sending it, and disabled thinking asks for the same ``none``."""
    config: Final = AmazonConverseConfig()
    model: Final = "global.amazon.ergo-1.0"

    with pytest.raises(litellm.utils.UnsupportedParamsError, match=effort):
        config.map_openai_params(
            non_default_params=dict(reasoning),
            optional_params={},
            model=model,
            drop_params=False,
        )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        optional_params: Final = config.map_openai_params(
            non_default_params=dict(reasoning),
            optional_params={},
            model=model,
            drop_params=True,
        )
    _, additional_request_params, _, _ = config._prepare_request_params(optional_params, model)
    assert additional_request_params == {}
    assert any(f"Dropping reasoning_effort={effort!r}" in record.getMessage() for record in caplog.records)


def _build_converse_request(model: str, params: dict[str, object], drop_params: bool) -> None:
    config: Final = AmazonConverseConfig()
    optional_params: Final = config.map_openai_params(
        non_default_params=params, optional_params={}, model=model, drop_params=drop_params
    )
    config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    ("reasoning", "effort"),
    [
        pytest.param({"reasoning_effort": "ultra"}, "ultra", id="reasoning_effort"),
        pytest.param({"reasoning_effort": "HIGH"}, "HIGH", id="uppercase"),
        pytest.param({"output_config": {"effort": "ultra"}}, "ultra", id="output_config"),
    ],
)
def test_amazon_ergo_converse_refuses_an_effort_level_that_does_not_exist(
    reasoning: dict[str, object], effort: str, drop_params: bool, local_model_cost_map: None
) -> None:
    """An unknown level would reach AWS as ``reasoning.effort`` and come back as a bare Bedrock 400, so litellm
    refuses it before sending and lists the levels the row takes, with or without drop_params."""
    with pytest.raises(litellm.utils.UnsupportedParamsError, match=f"reasoning_effort={effort!r}") as refused:
        _build_converse_request("us.amazon.ergo-1.0", {**reasoning, "max_tokens": 2048}, drop_params)
    assert "high" in str(refused.value)
    assert "minimal" not in str(refused.value)


def test_amazon_ergo_converse_never_forwards_sampling_params_or_stop(local_model_cost_map: None) -> None:
    """Ergo answers ``temperature``, ``topP`` and ``stopSequences`` with ``This model doesn't support the ... field``
    (400), so its price-map row turns all three off while tools stay on."""
    config: Final = AmazonConverseConfig()
    model: Final = "global.amazon.ergo-1.0"

    supported: Final = config.get_supported_openai_params(model=model)
    assert "temperature" not in supported
    assert "top_p" not in supported
    assert "stop" not in supported
    assert {"tools", "tool_choice"} <= set(supported)
    with pytest.raises(litellm.utils.UnsupportedParamsError, match="stop"):
        litellm.utils.get_optional_params(model=model, custom_llm_provider="bedrock", stop=["END"], max_tokens=2048)

    optional_params: Final = config.map_openai_params(
        non_default_params={"temperature": 0.2, "top_p": 0.9, "stop": ["END"], "max_tokens": 2048},
        optional_params={},
        model=model,
        drop_params=True,
    )
    inference_params, _, _, _ = config._prepare_request_params(optional_params, model)
    assert inference_params == {"maxTokens": 2048}


def test_amazon_ergo_inference_profile_arn_reads_the_profile_row(local_model_cost_map: None) -> None:
    """A system inference profile ARN names its profile id after the last ``/``, so Ergo called by ARN gets its
    row's effort block and loses ``stop`` and ``temperature`` like the bare id does."""
    config: Final = AmazonConverseConfig()
    model: Final = "bedrock/converse/arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.amazon.ergo-1.0"

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="stop"):
        litellm.utils.get_optional_params(
            model=model.removeprefix("bedrock/"), custom_llm_provider="bedrock", stop=["END"], max_tokens=2048
        )
    optional_params: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": "high", "temperature": 0.2, "stop": ["END"], "max_tokens": 2048},
        optional_params={},
        model=model,
        drop_params=True,
    )
    inference_params, additional_request_params, _, _ = config._prepare_request_params(optional_params, model)
    assert inference_params == {"maxTokens": 2048}
    assert additional_request_params == {"reasoning": {"effort": "high"}}


@pytest.mark.parametrize("param", [{"stop": ["END"]}, {"temperature": 0.2}])
def test_amazon_ergo_application_profile_refuses_or_drops_what_its_base_model_rejects(
    param: dict[str, object], local_model_cost_map: None
) -> None:
    """An application inference profile ARN names no model, so its ``base_model`` row decides, and a param that row
    rejects gets the same 400 or drop as on the bare id instead of vanishing silently."""
    arn: Final = "converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
    name: Final = next(iter(param))

    with pytest.raises(litellm.utils.UnsupportedParamsError, match=name):
        litellm.utils.get_optional_params(
            model=arn, custom_llm_provider="bedrock", base_model="bedrock/us.amazon.ergo-1.0", max_tokens=64, **param
        )
    optional_params: Final = litellm.utils.get_optional_params(
        model=arn,
        custom_llm_provider="bedrock",
        base_model="bedrock/us.amazon.ergo-1.0",
        max_tokens=64,
        drop_params=True,
        **param,
    )
    assert name not in optional_params
    assert "stopSequences" not in optional_params


@pytest.mark.parametrize(
    ("anthropic_params", "effort"),
    [
        pytest.param({"thinking": {"type": "enabled", "budget_tokens": 1024}}, "low", id="small budget"),
        pytest.param({"thinking": {"type": "enabled", "budget_tokens": 16000}}, "high", id="large budget"),
        pytest.param({"output_config": {"effort": "max"}}, "max", id="output_config effort"),
        pytest.param(
            {"reasoning_effort": "medium", "output_config": {"effort": "max"}},
            "medium",
            id="reasoning_effort beats output_config",
        ),
        pytest.param(
            {"reasoning_effort": "medium", "thinking": {"type": "enabled", "budget_tokens": 16000}},
            "medium",
            id="reasoning_effort beats the budget",
        ),
    ],
)
def test_amazon_ergo_converse_sends_anthropic_reasoning_as_its_effort(
    anthropic_params: dict[str, object], effort: str, local_model_cost_map: None
) -> None:
    """Ergo ignores the Anthropic ``thinking`` field with a 200, so a ``thinking`` budget or ``output_config.effort``
    has to reach it as ``reasoning.effort`` or the level the caller asked for never applies."""
    config: Final = AmazonConverseConfig()
    model: Final = "us.amazon.ergo-1.0"
    assert {"thinking", "output_config"} <= set(config.get_supported_openai_params(model=model))

    optional_params: Final = config.map_openai_params(
        non_default_params={**anthropic_params, "max_tokens": 2048}, optional_params={}, model=model, drop_params=False
    )
    request: Final = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )
    assert request["additionalModelRequestFields"] == {"reasoning": {"effort": effort}}


def test_amazon_ergo_converse_leaves_the_effort_to_aws_for_adaptive_thinking(local_model_cost_map: None) -> None:
    config: Final = AmazonConverseConfig()
    model: Final = "us.amazon.ergo-1.0"
    optional_params: Final = config.map_openai_params(
        non_default_params={"thinking": {"type": "adaptive"}, "max_tokens": 2048},
        optional_params={},
        model=model,
        drop_params=False,
    )
    request: Final = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )
    assert request.get("additionalModelRequestFields", {}) == {}


@pytest.mark.parametrize(
    "dropped_effort",
    [
        pytest.param({"reasoning_effort": "none"}, id="reasoning_effort none"),
        pytest.param({"thinking": {"type": "disabled"}}, id="thinking disabled"),
    ],
)
def test_amazon_ergo_converse_dropped_effort_leaves_output_config_effort_unsent(
    dropped_effort: dict[str, object], local_model_cost_map: None
) -> None:
    model: Final = "us.amazon.ergo-1.0"
    optional_params: Final = litellm.utils.get_optional_params(
        model=model,
        custom_llm_provider="bedrock",
        max_tokens=2048,
        drop_params=True,
        output_config={"effort": "max"},
        **dropped_effort,
    )
    request: Final = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=dict(optional_params),
        litellm_params={},
        headers={},
    )
    assert "reasoning" not in request.get("additionalModelRequestFields", {})


def test_amazon_ergo_application_profile_sends_claude_code_effort_as_its_effort(local_model_cost_map: None) -> None:
    """Claude Code sends adaptive ``thinking`` with ``output_config.effort``, which an application inference profile
    ARN used to forward raw, so Ergo behind one ran at its default effort whatever level the user picked."""
    arn: Final = "converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
    base_model: Final = "bedrock/us.amazon.ergo-1.0"
    optional_params: Final = litellm.utils.get_optional_params(
        model=arn,
        custom_llm_provider="bedrock",
        base_model=base_model,
        max_tokens=2048,
        thinking={"type": "adaptive"},
        output_config={"effort": "max"},
    )
    request: Final = AmazonConverseConfig()._transform_request(
        model=arn.removeprefix("converse/"),
        messages=[{"role": "user", "content": "hi"}],
        optional_params=dict(optional_params),
        litellm_params={"base_model": base_model},
        headers={},
    )
    sent: Final = request["additionalModelRequestFields"]
    assert sent["reasoning"] == {"effort": "max"}
    assert "output_config" not in sent
    assert "thinking" not in sent


@pytest.mark.parametrize(("flagged", "request_field"), [(True, "reasoning"), (False, "thinking")])
def test_reasoning_effort_block_follows_the_price_map_flag(
    flagged: bool, request_field: str, local_model_cost_map: None
) -> None:
    """The flag alone decides the shape: a model the code never names takes the block once its row declares it,
    and loses it again when the row does not."""
    model: Final = "global.example.reasoner-v1"
    config: Final = AmazonConverseConfig()
    litellm.register_model(
        {
            model: {
                "litellm_provider": "bedrock_converse",
                "mode": "chat",
                "supports_reasoning": True,
                "supports_bedrock_converse_reasoning_effort_block": flagged,
            }
        }
    )
    optional_params: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": "high"},
        optional_params={},
        model=model,
        drop_params=False,
    )
    _, additional_request_params, _, _ = config._prepare_request_params(optional_params, model)
    assert set(additional_request_params) == {request_field}


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/converse/us.anthropic.claude-opus-4-5-20251101-v1:0",
        "bedrock/converse/us.anthropic.claude-opus-4-6-v1",
        "bedrock/converse/us.anthropic.claude-opus-4-7",
    ],
)
def test_reasoning_effort_none_omits_thinking_for_anthropic_converse(model):
    """reasoning_effort="none" must omit thinking from the Bedrock Converse request."""
    config = AmazonConverseConfig()

    optional_params = config.map_openai_params(
        non_default_params={"reasoning_effort": "none"},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert "thinking" not in optional_params


@pytest.mark.parametrize(
    "model,effort,expected_effort",
    [
        ("bedrock/converse/us.anthropic.claude-opus-4-7", "low", "low"),
        ("bedrock/converse/us.anthropic.claude-opus-4-7", "medium", "medium"),
        ("bedrock/converse/us.anthropic.claude-opus-4-7", "high", "high"),
        ("bedrock/converse/us.anthropic.claude-opus-4-7", "xhigh", "xhigh"),
        ("bedrock/converse/us.anthropic.claude-opus-4-7", "max", "max"),
        ("bedrock/converse/us.anthropic.claude-opus-4-6-v1", "xhigh", "max"),
        ("bedrock/converse/us.anthropic.claude-opus-4-6-v1", "max", "max"),
        ("bedrock/converse/us.anthropic.claude-sonnet-4-6", "high", "high"),
        ("bedrock/converse/us.anthropic.claude-sonnet-4-6", "minimal", "low"),
    ],
)
def test_reasoning_effort_sets_output_config_for_adaptive_models_converse(model, effort, expected_effort):
    """Adaptive Claude 4.6 / 4.7 on Bedrock Converse routes the tier via ``output_config.effort``."""
    config = AmazonConverseConfig()

    optional_params = config.map_openai_params(
        non_default_params={"reasoning_effort": effort},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["thinking"]["type"] == "adaptive"
    assert optional_params["output_config"] == {"effort": expected_effort}


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/converse/us.anthropic.claude-opus-4-7",
        "bedrock/converse/us.anthropic.claude-opus-4-6-v1",
        "bedrock/converse/us.anthropic.claude-sonnet-4-6",
    ],
)
def test_output_config_effort_forwarded_into_additional_request_fields(model):
    """``output_config`` rides along inside ``additionalModelRequestFields``."""
    config = AmazonConverseConfig()
    messages = [{"role": "user", "content": "hi"}]

    result = config._transform_request(
        model=model,
        messages=messages,
        optional_params={
            "maxTokens": 256,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
        },
        litellm_params={},
        headers={},
    )

    additional = result.get("additionalModelRequestFields", {})
    assert additional.get("output_config") == {"effort": "high"}


def test_reasoning_effort_reaches_the_request_on_the_canada_inference_profile():
    def request_fields(model: str) -> object:
        optional_params: Final = litellm.utils.get_optional_params(
            model=model, custom_llm_provider="bedrock", reasoning_effort="max", max_tokens=4000, drop_params=True
        )
        request: Final = AmazonConverseConfig()._transform_request(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            optional_params=dict(optional_params),
            litellm_params={},
            headers={},
        )
        return request.get("additionalModelRequestFields")

    canada_fields: Final = request_fields("ca.anthropic.claude-haiku-5-5")

    assert canada_fields == request_fields("us.anthropic.claude-haiku-5-5")
    assert canada_fields["output_config"] == {"effort": "max"}


_ARTIFACT_DATA_ID_PATTERN: Final = r"^(?!\.\.?(?:\/|$))[A-Za-z0-9_\-.~:@+]{1,200}$"
_ARTIFACT_DATA_INPUT_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "collection": {"type": "string", "pattern": _ARTIFACT_DATA_ID_PATTERN, "description": "Collection"},
        "doc_id": {"type": "string", "pattern": _ARTIFACT_DATA_ID_PATTERN},
        "writes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"doc_id": {"type": "string", "pattern": _ARTIFACT_DATA_ID_PATTERN}},
            },
        },
        "limit": {"type": "integer", "minimum": 1},
    },
    "required": ["collection"],
}
_ARTIFACT_DATA_ANTHROPIC_TOOL: Final = {
    "name": "ArtifactData",
    "description": "Read a shared database",
    "input_schema": _ARTIFACT_DATA_INPUT_SCHEMA,
}
_ARTIFACT_DATA_OPENAI_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "ArtifactData",
        "description": "Read a shared database",
        "parameters": _ARTIFACT_DATA_INPUT_SCHEMA,
    },
}
_LOOKAROUND_FREE_PROPERTIES: Final = {
    "collection": {"type": "string", "description": "Collection"},
    "doc_id": {"type": "string"},
    "writes": {"type": "array", "items": {"type": "object", "properties": {"doc_id": {"type": "string"}}}},
    "limit": {"type": "integer", "minimum": 1},
}


def _converse_tools(model, tools, litellm_params=None):
    request = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"tools": copy.deepcopy(tools)},
        litellm_params=litellm_params or {},
        headers={},
    )
    return request["toolConfig"]["tools"]


def _tool_schema_properties(model, tool, litellm_params=None):
    return _converse_tools(model, [tool], litellm_params)[0]["toolSpec"]["inputSchema"]["json"]["properties"]


@pytest.mark.parametrize(
    "tool", [_ARTIFACT_DATA_ANTHROPIC_TOOL, _ARTIFACT_DATA_OPENAI_TOOL], ids=["anthropic-shape", "openai-shape"]
)
@pytest.mark.parametrize(
    "model",
    [
        "global.moonshotai.kimi-k3",
        "us.moonshotai.kimi-k3",
        "moonshotai.kimi-k3",
        "us-east-1/us.moonshotai.kimi-k3",
        "us.xai.grok-4.6",
        "us-gov.xai.grok-4.6",
        "global.xai.grok-4.7",
        "us.xai.grok-4.7",
    ],
)
def test_transform_request_drops_lookaround_regex_for_models_the_cost_map_flags(tool, model):
    """Kimi K3 and Grok 4.6/4.7 refuse the whole request over a lookaround in a tool schema regex."""
    tools = _converse_tools(model, [tool])

    json_schema = tools[0]["toolSpec"]["inputSchema"]["json"]
    assert json_schema["properties"] == _LOOKAROUND_FREE_PROPERTIES
    assert json_schema["required"] == ["collection"]


@pytest.mark.parametrize(
    "model",
    [
        "us.anthropic.claude-sonnet-4-6",
        "us.amazon.nova-pro-v1:0",
        "us.meta.llama4-maverick-17b-instruct-v1:0",
        "us.openai.gpt-5.6-sol",
    ],
)
def test_transform_request_keeps_lookaround_regex_for_models_that_accept_it(model):
    assert _tool_schema_properties(model, _ARTIFACT_DATA_ANTHROPIC_TOOL) == _ARTIFACT_DATA_INPUT_SCHEMA["properties"]


@pytest.mark.parametrize(
    "model",
    [
        "us.amazon.nova-lite-v1:0",
        "us.moonshotai.kimi-k4",
        "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
    ],
)
def test_transform_request_drops_lookaround_regex_when_the_deployment_model_info_opts_in(model):
    """A deployment's ``model_info`` flag covers a model the cost map does not know, an inference profile included."""
    properties = _tool_schema_properties(
        model, _ARTIFACT_DATA_ANTHROPIC_TOOL, {"model_info": {"supports_regex_lookaround": False}}
    )

    assert properties == _LOOKAROUND_FREE_PROPERTIES


@pytest.mark.parametrize(
    ("model", "litellm_params"),
    [
        ("us.newvendor.model-1", None),
        ("converse/us.newvendor.model-1", None),
        ("us-east-1/us.newvendor.model-1", None),
        ("us.newvendor.model-1", {"base_model": "bedrock/converse/us.newvendor.model-1"}),
    ],
)
def test_transform_request_drops_lookaround_regex_for_a_model_the_cost_map_does_not_list(model, litellm_params):
    assert "us.newvendor.model-1" not in litellm.model_cost

    properties: Final = _tool_schema_properties(model, _ARTIFACT_DATA_ANTHROPIC_TOOL, litellm_params)

    assert properties == _LOOKAROUND_FREE_PROPERTIES


@pytest.mark.parametrize(
    "model",
    [
        "arn:aws:bedrock:us-east-1:123456789012:custom-model-deployment/abc123",
        "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
        "us.anthropic.claude-unreleased-v1:0",
        "eu.openai.gpt-unreleased",
        "apac.newvendor.listed-1",
    ],
)
def test_transform_request_keeps_lookaround_regex_for_an_unlisted_model_litellm_still_recognizes(model, monkeypatch):
    monkeypatch.setitem(litellm.model_cost, "us.newvendor.listed-1", {"litellm_provider": "bedrock_converse"})

    properties = _tool_schema_properties(model, _ARTIFACT_DATA_ANTHROPIC_TOOL)

    assert properties == _ARTIFACT_DATA_INPUT_SCHEMA["properties"]


def test_transform_request_keeps_lookaround_regex_for_an_unlisted_model_whose_deployment_opts_out():
    properties = _tool_schema_properties(
        "us.newvendor.model-1", _ARTIFACT_DATA_ANTHROPIC_TOOL, {"model_info": {"supports_regex_lookaround": True}}
    )

    assert properties == _ARTIFACT_DATA_INPUT_SCHEMA["properties"]


@pytest.mark.parametrize(
    "deployment_params",
    [
        {"model": "bedrock/us.newvendor.model-1"},
        {"model": "bedrock/converse/us.newvendor.model-1", "allowed_openai_params": ["tools"]},
    ],
)
def test_a_router_deployment_of_a_model_the_cost_map_does_not_list_drops_lookaround_regex(
    respx_mock, deployment_params
):
    route: Final = respx_mock.post(
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/us.newvendor.model-1/converse"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "unlisted",
                "litellm_params": {
                    **deployment_params,
                    "aws_access_key_id": "fake-access-key",
                    "aws_secret_access_key": "fake-secret-key",
                    "aws_region_name": "us-east-1",
                },
                "model_info": {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
            }
        ]
    )

    router.completion(
        model="unlisted",
        messages=[{"role": "user", "content": "hi"}],
        tools=[_ARTIFACT_DATA_OPENAI_TOOL],
        client=HTTPHandler(),
    )

    tool: Final = json.loads(route.calls[0].request.content)["toolConfig"]["tools"][0]
    assert tool["toolSpec"]["inputSchema"]["json"]["properties"] == _LOOKAROUND_FREE_PROPERTIES


def test_transform_request_keeps_lookaround_regex_when_the_deployment_model_info_opts_out():
    properties = _tool_schema_properties(
        "global.moonshotai.kimi-k3", _ARTIFACT_DATA_ANTHROPIC_TOOL, {"model_info": {"supports_regex_lookaround": True}}
    )

    assert properties["doc_id"]["pattern"] == _ARTIFACT_DATA_ID_PATTERN


def test_transform_request_resolves_an_inference_profile_through_its_base_model():
    properties = _tool_schema_properties(
        "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
        _ARTIFACT_DATA_ANTHROPIC_TOOL,
        {"base_model": "bedrock/global.moonshotai.kimi-k3"},
    )

    assert properties == _LOOKAROUND_FREE_PROPERTIES


_APPLICATION_PROFILE_ARN: Final = "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc123"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "model, optional_params, litellm_params, replays_redacted",
    [
        ("us.anthropic.claude-sonnet-4-6", {}, {}, True),
        ("in.anthropic.claude-sonnet-5", {}, {}, True),
        ("arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.anthropic.claude-sonnet-4-6", {}, {}, True),
        ("anthropic.claude-sonnet-4-6", {"model_id": _APPLICATION_PROFILE_ARN}, {}, True),
        (_APPLICATION_PROFILE_ARN, {}, {"base_model": "anthropic.claude-sonnet-4-6"}, True),
        (_APPLICATION_PROFILE_ARN, {}, {"base_model": "bedrock/us.anthropic.claude-sonnet-4-6"}, True),
        (_APPLICATION_PROFILE_ARN, {}, {"base_model": "claude-sonnet-4-6"}, True),
        (_APPLICATION_PROFILE_ARN, {}, {}, False),
        (_APPLICATION_PROFILE_ARN, {}, {"base_model": "us.amazon.nova-pro-v1:0"}, False),
        ("us.amazon.nova-pro-v1:0", {}, {}, False),
        ("us.amazon.nova-pro-v1:0", {}, {"base_model": "anthropic.claude-sonnet-4-6"}, False),
    ],
)
async def test_transform_request_replays_redacted_thinking_only_to_claude(
    use_async: bool,
    model: str,
    optional_params: dict[str, str],
    litellm_params: dict[str, str],
    replays_redacted: bool,
):
    """A model id that names its model decides on its own. An application inference profile ARN hides its model,
    so the deployment's ``base_model`` is what marks it as Claude, and without one the redacted block is dropped
    the way it is for every non-Claude target."""
    redacted_data: Final = base64.b64encode(
        b"EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3rAFBa8cr3qpP"
    ).decode()
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "hello",
            "thinking_blocks": [{"type": "redacted_thinking", "data": redacted_data}],
        },
        {"role": "user", "content": "again"},
    ]
    config: Final = AmazonConverseConfig()
    kwargs: Final = dict(
        model=model, messages=messages, optional_params=dict(optional_params), litellm_params=dict(litellm_params)
    )

    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )

    assert request["messages"][1] == {
        "role": "assistant",
        "content": [{"reasoningContent": {"redactedContent": redacted_data}}, {"text": "hello"}]
        if replays_redacted
        else [{"text": "hello"}],
    }


def _jws_segment(claims: Mapping[str, object]) -> str:
    return base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")


def _signed_reasoning_signature(provider: str) -> str:
    certificate: Final = f"{_jws_segment({'alg': 'ES256'})}.{_jws_segment({'providers': [provider]})}.c2ln"
    header: Final = _jws_segment({"alg": "ES256", "certificate": certificate})
    return f"rsn_{header}.{_jws_segment({'ciphertext': 'x'})}.c2ln"


def _signed_redacted_content(provider: str) -> str:
    return base64.b64encode(_signed_reasoning_signature(provider).encode()).decode()


# Synthetic stand-ins shaped like the redactedContent GPT, Ergo and Grok returned on Converse in us-east-1 on
# 2026-12-03 and 2026-12-04: base64 of "rsn_" and a JWS whose signer certificate lists providers ["oai"] on GPT,
# ["amazon"] on Ergo and ["xai"] on Grok
_GPT_REDACTED_CONTENT: Final = _signed_redacted_content("oai")
_ERGO_REDACTED_CONTENT: Final = _signed_redacted_content("amazon")
_GROK_REDACTED_CONTENT: Final = _signed_redacted_content("xai")
_UNSIGNED_RSN_REDACTED_CONTENT: Final = base64.b64encode(b"rsn_" + base64.b64encode(b"no signer")).decode()
# Grok 4.6 also returned its reasoning as reasoningText signed with that same unwrapped "rsn_" JWS (us-east-1, 2026-12-04)
_GROK_REASONING_SIGNATURE: Final = _signed_reasoning_signature("xai")
_GPT_REASONING_SIGNATURE: Final = _signed_reasoning_signature("oai")
_UNSIGNED_RSN_REASONING_SIGNATURE: Final = "rsn_" + base64.b64encode(b"no signer").decode()
_CUT_GROK_REASONING_SIGNATURE: Final = _truncated_for_db(f"{_GROK_REASONING_SIGNATURE}{'A' * 6000}", 4000)
_GROK_SIGNER_INFO: Final = {"model_info": {"bedrock_converse_reasoning_signer": "xai"}}
_GPT_SIGNER_INFO: Final = {"model_info": {"bedrock_converse_reasoning_signer": "oai"}}
_CLAUDE_REASONING_SIGNATURE: Final = "ErUBCkYIBxgCIkB0"
_CLAUDE_REDACTED_CONTENT: Final = base64.b64encode(
    b"EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3rAFBa8cr3qpP"
).decode()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "model, litellm_params, redacted_content, replays_redacted",
    [
        ("openai.gpt-6-luna", {}, _GPT_REDACTED_CONTENT, True),
        ("us.openai.gpt-5.6-luna", {}, _GPT_REDACTED_CONTENT, True),
        ("converse/global.openai.gpt-6-sol", {}, _GPT_REDACTED_CONTENT, True),
        ("us.openai.gpt-6.1-sol", {}, _GPT_REDACTED_CONTENT, True),
        (_APPLICATION_PROFILE_ARN, {"base_model": "openai.gpt-6-luna"}, _GPT_REDACTED_CONTENT, True),
        (_APPLICATION_PROFILE_ARN, {"base_model": "bedrock/us.openai.gpt-5.6-luna"}, _GPT_REDACTED_CONTENT, True),
        (
            "arn:aws:bedrock:us-west-2:123456789012:provisioned-model/abc123",
            {"base_model": "openai.gpt-6-luna"},
            _GPT_REDACTED_CONTENT,
            True,
        ),
        ("us.openai.gpt-5.5", {}, _GPT_REDACTED_CONTENT, True),
        ("global.openai.gpt-5.4", {}, _GPT_REDACTED_CONTENT, True),
        ("us.amazon.ergo-1.0", {}, _ERGO_REDACTED_CONTENT, True),
        ("converse/global.amazon.ergo-1.0", {}, _ERGO_REDACTED_CONTENT, True),
        (_APPLICATION_PROFILE_ARN, {"base_model": "us.amazon.ergo-1.0"}, _ERGO_REDACTED_CONTENT, True),
        ("arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.openai.gpt-6-luna", {}, _GPT_REDACTED_CONTENT, True),
        (
            "converse/arn:aws:bedrock:us-east-1:123456789012:inference-profile/global.amazon.ergo-1.0",
            {"base_model": "us.amazon.ergo-1.0"},
            _ERGO_REDACTED_CONTENT,
            True,
        ),
        ("us.xai.grok-4.7", {}, _GROK_REDACTED_CONTENT, True),
        ("converse/global.xai.grok-4.6", {}, _GROK_REDACTED_CONTENT, True),
        (_APPLICATION_PROFILE_ARN, {"base_model": "us.xai.grok-4.7"}, _GROK_REDACTED_CONTENT, True),
        ("converse/in.openai.gpt-5.6-luna", {}, _GPT_REDACTED_CONTENT, True),
        ("arn:aws:bedrock:us-east-1::foundation-model/openai.gpt-6-luna", {}, _GPT_REDACTED_CONTENT, True),
        ("openai.gpt-oss-120b-1:0", {}, _GPT_REDACTED_CONTENT, False),
        ("us.xai.grok-4.7", {}, _GPT_REDACTED_CONTENT, False),
        ("us.xai.grok-4.7", {}, _ERGO_REDACTED_CONTENT, False),
        (_APPLICATION_PROFILE_ARN, {"base_model": "openai.gpt-oss-120b-1:0"}, _GPT_REDACTED_CONTENT, False),
        ("us.amazon.nova-pro-v1:0", {}, _GPT_REDACTED_CONTENT, False),
        ("us.amazon.nova-pro-v1:0", {}, _ERGO_REDACTED_CONTENT, False),
        ("us.amazon.nova-pro-v1:0", {"base_model": "openai.gpt-6-luna"}, _GPT_REDACTED_CONTENT, False),
        (_APPLICATION_PROFILE_ARN, {}, _GPT_REDACTED_CONTENT, False),
        (_APPLICATION_PROFILE_ARN, {"base_model": "xai.grok-4.6"}, _GROK_REDACTED_CONTENT, True),
        (_APPLICATION_PROFILE_ARN, {"base_model": "amazon.ergo-1.0"}, _ERGO_REDACTED_CONTENT, True),
        (_APPLICATION_PROFILE_ARN, {"base_model": "bedrock/openai.gpt-5.5"}, _GPT_REDACTED_CONTENT, True),
        (_APPLICATION_PROFILE_ARN, {"base_model": "xai.grok-4.6"}, _GPT_REDACTED_CONTENT, False),
        ("eu.openai.gpt-5.5", {}, _GPT_REDACTED_CONTENT, True),
        ("converse/apac.xai.grok-4.7", {}, _GROK_REDACTED_CONTENT, True),
        ("jp.amazon.ergo-1.0", {}, _ERGO_REDACTED_CONTENT, True),
        ("eu.openai.gpt-5.5", {}, _ERGO_REDACTED_CONTENT, False),
        (_APPLICATION_PROFILE_ARN, {"model_info": {"bedrock_converse_reasoning_signer": "oai"}}, _GPT_REDACTED_CONTENT, True),
        ("us.openai.gpt-7-nova", {"model_info": {"bedrock_converse_reasoning_signer": "oai"}}, _GPT_REDACTED_CONTENT, True),
        (
            _APPLICATION_PROFILE_ARN,
            {"base_model": "openai.gpt-6-luna", "model_info": {"bedrock_converse_reasoning_signer": "xai"}},
            _GPT_REDACTED_CONTENT,
            False,
        ),
    ],
)
async def test_transform_request_replays_signed_redacted_reasoning_exactly_as_converse_returned_it(
    use_async: bool, model: str, litellm_params: dict[str, object], redacted_content: str, replays_redacted: bool
):
    config: Final = AmazonConverseConfig()
    returned_blocks: Final = config._transform_thinking_blocks([{"redactedContent": redacted_content}])
    messages: Final = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello", "thinking_blocks": returned_blocks},
        {"role": "user", "content": "again"},
    ]
    kwargs: Final = dict(model=model, messages=messages, optional_params={}, litellm_params=dict(litellm_params))

    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )

    assert request["messages"][1] == {
        "role": "assistant",
        "content": [{"reasoningContent": {"redactedContent": redacted_content}}, {"text": "hello"}]
        if replays_redacted
        else [{"text": "hello"}],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("model", "redacted_content"),
    [
        ("us.openai.gpt-6-luna", _CLAUDE_REDACTED_CONTENT),
        ("us.openai.gpt-5.5", _CLAUDE_REDACTED_CONTENT),
        ("us.openai.gpt-6-luna", _ERGO_REDACTED_CONTENT),
        ("us.openai.gpt-5.5", _ERGO_REDACTED_CONTENT),
        ("us.openai.gpt-6-luna", _UNSIGNED_RSN_REDACTED_CONTENT),
        ("us.amazon.ergo-1.0", _GPT_REDACTED_CONTENT),
        ("us.amazon.ergo-1.0", _CLAUDE_REDACTED_CONTENT),
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", _GPT_REDACTED_CONTENT),
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", _ERGO_REDACTED_CONTENT),
        ("us.openai.gpt-6-luna", _GROK_REDACTED_CONTENT),
        ("us.amazon.ergo-1.0", _GROK_REDACTED_CONTENT),
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", _GROK_REDACTED_CONTENT),
        ("us.xai.grok-4.7", _CLAUDE_REDACTED_CONTENT),
    ],
)
async def test_transform_request_drops_redacted_reasoning_another_model_family_returned(
    use_async: bool, model: str, redacted_content: str
):
    """Claude, GPT, Ergo and Grok on Converse 400 on redactedContent another family returned, so each gets only its own."""
    config: Final = AmazonConverseConfig()
    returned_blocks: Final = config._transform_thinking_blocks([{"redactedContent": redacted_content}])
    messages: Final = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello", "thinking_blocks": returned_blocks},
        {"role": "user", "content": "again"},
    ]
    kwargs: Final = dict(model=model, messages=messages, optional_params={}, litellm_params={})

    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )

    assert request["messages"][1] == {"role": "assistant", "content": [{"text": "hello"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "model, litellm_params, signature, replays_reasoning",
    [
        ("us.xai.grok-4.6", {}, _GROK_REASONING_SIGNATURE, True),
        ("converse/global.xai.grok-4.7", {}, _GROK_REASONING_SIGNATURE, True),
        (_APPLICATION_PROFILE_ARN, {}, _GROK_REASONING_SIGNATURE, True),
        (_APPLICATION_PROFILE_ARN, {}, _CLAUDE_REASONING_SIGNATURE, True),
        (_APPLICATION_PROFILE_ARN, _GROK_SIGNER_INFO, _GROK_REASONING_SIGNATURE, True),
        (_APPLICATION_PROFILE_ARN, _GROK_SIGNER_INFO, _CLAUDE_REASONING_SIGNATURE, False),
        (_APPLICATION_PROFILE_ARN, _GPT_SIGNER_INFO, _CLAUDE_REASONING_SIGNATURE, False),
        (_APPLICATION_PROFILE_ARN, {"base_model": "xai.grok-4.7"}, _GROK_REASONING_SIGNATURE, True),
        (_APPLICATION_PROFILE_ARN, {"base_model": "bedrock/xai.grok-4.6"}, _GPT_REASONING_SIGNATURE, False),
        (_APPLICATION_PROFILE_ARN, {"base_model": "us.anthropic.claude-sonnet-4-6"}, _GROK_REASONING_SIGNATURE, False),
        (_APPLICATION_PROFILE_ARN, {"base_model": "us.amazon.nova-pro-v1:0"}, _GROK_REASONING_SIGNATURE, False),
        ("us.openai.gpt-6-luna", {}, _GROK_REASONING_SIGNATURE, False),
        ("us.amazon.ergo-1.0", {}, _GROK_REASONING_SIGNATURE, False),
        ("us.anthropic.claude-sonnet-4-6", {}, _GROK_REASONING_SIGNATURE, False),
        ("us.amazon.nova-pro-v1:0", {}, _GROK_REASONING_SIGNATURE, False),
        ("us.xai.grok-4.6", {}, _GPT_REASONING_SIGNATURE, False),
        ("us.openai.gpt-6-luna", {}, _GPT_REASONING_SIGNATURE, True),
        ("us.xai.grok-4.6", {}, _CLAUDE_REASONING_SIGNATURE, False),
        ("us.anthropic.claude-sonnet-4-6", {}, _CLAUDE_REASONING_SIGNATURE, True),
    ],
)
async def test_transform_request_replays_signed_reasoning_text_only_to_the_family_that_signed_it(
    use_async: bool, model: str, litellm_params: dict[str, object], signature: str, replays_reasoning: bool
):
    """Grok on Converse takes back its own signed reasoningText and loses that reasoning without the signature, while
    GPT, Ergo and Claude 400 on Grok's (us-east-1, 2026-12-04)."""
    config: Final = AmazonConverseConfig()
    returned_blocks: Final = config._transform_thinking_blocks(
        [{"reasoningText": {"text": "Lima is warmest", "signature": signature}}]
    )
    messages: Final = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello", "thinking_blocks": returned_blocks},
        {"role": "user", "content": "again"},
    ]
    kwargs: Final = dict(model=model, messages=messages, optional_params={}, litellm_params=dict(litellm_params))

    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )

    replayed: Final = {"reasoningContent": {"reasoningText": {"text": "Lima is warmest", "signature": signature}}}
    assert request["messages"][1] == {
        "role": "assistant",
        "content": [replayed, {"text": "hello"}] if replays_reasoning else [{"text": "hello"}],
    }


@pytest.mark.parametrize(
    "returned_reasoning",
    [
        {"redactedContent": _UNSIGNED_RSN_REDACTED_CONTENT},
        {"reasoningText": {"text": "Lima is warmest", "signature": _UNSIGNED_RSN_REASONING_SIGNATURE}},
        {"reasoningText": {"text": "Lima is warmest", "signature": _CUT_GROK_REASONING_SIGNATURE}},
    ],
)
def test_transform_request_warns_when_it_drops_signed_reasoning_it_cannot_read(
    caplog: pytest.LogCaptureFixture, returned_reasoning: dict[str, object]
):
    config: Final = AmazonConverseConfig()
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "hello",
            "thinking_blocks": config._transform_thinking_blocks([returned_reasoning]),
        },
        {"role": "user", "content": "again"},
    ]

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        request: Final = config._transform_request(
            model="us.xai.grok-4.6", messages=messages, optional_params={}, litellm_params={}
        )

    assert request["messages"][1] == {"role": "assistant", "content": [{"text": "hello"}]}
    assert any("signer could not be read" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    ("model", "model_info"),
    [
        ("us.openai.gpt-6-luna", {}),
        ("us.xai.grok-4.6", {}),
        (_APPLICATION_PROFILE_ARN, {"bedrock_converse_reasoning_signer": "xai"}),
    ],
)
def test_transform_request_drops_a_thinking_block_whose_signature_is_not_a_string(
    model: str, model_info: dict[str, str], drop_params: bool
):
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "hello",
            "thinking_blocks": [{"type": "thinking", "thinking": "Lima is warmest", "signature": 7}],
        },
        {"role": "user", "content": "again"},
    ]

    request: Final = AmazonConverseConfig()._transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={"drop_params": drop_params, "model_info": model_info},
    )

    assert request["messages"][1] == {"role": "assistant", "content": [{"text": "hello"}]}


def test_transform_request_ignores_a_deployment_reasoning_signer_it_does_not_know(caplog: pytest.LogCaptureFixture):
    config: Final = AmazonConverseConfig()
    returned_reasoning: Final = {"reasoningText": {"text": "Lima is warmest", "signature": _GROK_REASONING_SIGNATURE}}
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "hello",
            "thinking_blocks": config._transform_thinking_blocks([returned_reasoning]),
        },
        {"role": "user", "content": "again"},
    ]

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        request: Final = config._transform_request(
            model=_APPLICATION_PROFILE_ARN,
            messages=messages,
            optional_params={},
            litellm_params={"model_info": {"bedrock_converse_reasoning_signer": "xAI"}},
        )

    assert request["messages"][1] == {
        "role": "assistant",
        "content": [{"reasoningContent": returned_reasoning}, {"text": "hello"}],
    }
    assert any("'xAI'" in record.getMessage() for record in caplog.records)


def test_transform_request_drops_lookaround_regex_around_pre_formatted_tool_blocks():
    """Blocks that arrive already in Bedrock shape, like Nova's grounding ``systemTool``, pass through as sent."""
    grounding: Final = {"systemTool": {"name": "nova_grounding", "maxResults": 3}}

    tools = _converse_tools("global.moonshotai.kimi-k3", [_ARTIFACT_DATA_OPENAI_TOOL, grounding])

    assert tools[0]["toolSpec"]["inputSchema"]["json"]["properties"] == _LOOKAROUND_FREE_PROPERTIES
    assert tools[1] == grounding


def test_reasoning_effort_requests_summarized_display_converse():
    """Regression LIT-5714: adaptive thinking synthesized from reasoning_effort must
    request the summarized display, otherwise the provider returns a blank thinking
    block and reasoning_content is always empty."""
    config = AmazonConverseConfig()

    optional_params = config.map_openai_params(
        non_default_params={"reasoning_effort": "high"},
        optional_params={},
        model="bedrock/converse/us.anthropic.claude-opus-4-7",
        drop_params=False,
    )

    assert optional_params["thinking"]["type"] == "adaptive"
    assert optional_params["thinking"]["display"] == "summarized"


def test_thinking_request_adds_output_tokens_details_response_path():
    """Regression LIT-5714: the Converse usage block has no thinking-token field, so
    thinking requests must ask for ``/usage/output_tokens_details`` via
    ``additionalModelResponseFieldPaths``."""
    config = AmazonConverseConfig()

    result = config._transform_request(
        model="bedrock/converse/us.anthropic.claude-opus-4-7",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={
            "maxTokens": 256,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": "high"},
        },
        litellm_params={},
        headers={},
    )

    assert result["additionalModelResponseFieldPaths"] == ("/usage/output_tokens_details",)


@pytest.mark.parametrize(
    ("model", "thinks_by_default"),
    [
        ("bedrock/converse/us.anthropic.claude-opus-4-7", False),
        ("bedrock/converse/us.anthropic.claude-opus-5", True),
        ("us.anthropic.claude-haiku-5-5", True),
    ],
    ids=["opus-4-7-thinking-off-by-default", "opus-5-thinking-on-by-default", "haiku-5-5-thinking-on-by-default"],
)
def test_request_without_thinking_asks_for_thinking_tokens_only_when_the_model_thinks_by_default(
    local_model_cost_map: None, model: str, thinks_by_default: bool
):
    result = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"maxTokens": 256},
        litellm_params={},
        headers={},
    )

    assert (result.get("additionalModelResponseFieldPaths") == ("/usage/output_tokens_details",)) is thinks_by_default


def test_transform_usage_prefers_provider_reasoning_tokens():
    """Regression LIT-5714: provider-reported thinking tokens must win over the
    token_counter estimate derived from visible reasoning text."""
    config = AmazonConverseConfig()

    usage = config.transform_usage(
        {"inputTokens": 40, "outputTokens": 3002, "totalTokens": 3042},
        reasoning_content="a short reasoning summary",
        thinking_ran=True,
        provider_reasoning_tokens=1033,
    )

    assert usage.completion_tokens_details.reasoning_tokens == 1033
    assert usage.completion_tokens_details.text_tokens == 3002 - 1033


def test_transform_usage_falls_back_to_estimate_without_provider_tokens():
    config = AmazonConverseConfig()

    usage = config.transform_usage(
        {"inputTokens": 40, "outputTokens": 300, "totalTokens": 340},
        reasoning_content="a short reasoning summary",
        thinking_ran=True,
    )

    assert usage.completion_tokens_details.reasoning_tokens > 0
    assert usage.completion_tokens_details.reasoning_tokens < 300


def test_thinking_tokens_parsed_from_additional_model_response_fields():
    parsed = AmazonConverseConfig.thinking_tokens_from_additional_fields(
        {"usage": {"output_tokens_details": {"thinking_tokens": 92}}}
    )
    assert parsed == 92
    assert AmazonConverseConfig.thinking_tokens_from_additional_fields(None) is None
    assert AmazonConverseConfig.thinking_tokens_from_additional_fields({"usage": {}}) is None


@pytest.mark.parametrize(
    "model,effort,expected_effort",
    [
        ("bedrock/converse/us.anthropic.claude-opus-4-7", "max", "max"),
        ("bedrock/converse/us.anthropic.claude-opus-4-6-v1", "xhigh", "max"),
    ],
)
def test_explicit_output_config_effort_mapped_for_adaptive_thinking_converse(model, effort, expected_effort):
    """Regression: Claude Code drives adaptive thinking as ``thinking: {"type":
    "adaptive"}`` plus ``output_config: {"effort": ...}``. ``output_config`` must
    be a supported openai param and survive ``map_openai_params`` (clamped to the
    model's Bedrock effort ceiling), otherwise the Converse request carries
    adaptive thinking without an effort tier and Bedrock streams zero
    ``reasoningContent`` blocks."""
    config = AmazonConverseConfig()

    assert "output_config" in config.get_supported_openai_params(model)

    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": effort},
        },
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["thinking"] == {"type": "adaptive"}
    assert optional_params["output_config"] == {"effort": expected_effort}


def test_output_config_supported_param_for_arn_models_converse():
    """ARN model ids hide the underlying Claude model, so ``output_config`` must
    be in the blanket ARN supported-params list too."""
    config = AmazonConverseConfig()
    arn_model = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abcdef123456"
    assert "output_config" in config.get_supported_openai_params(arn_model)


def test_output_config_effort_forwarded_for_application_inference_profile_arn():
    """Regression: opaque application inference profile ARNs cannot resolve a
    base model, so the anthropic-only serialization gate dropped ``output_config``
    while still sending ``thinking``: adaptive thinking with no effort tier, and
    Bedrock streams zero ``reasoningContent`` blocks. The effort must be forwarded
    verbatim (ceilings and capability gates are unknowable behind the alias) for
    Bedrock to enforce."""
    config = AmazonConverseConfig()
    arn_model = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abcdef123456"

    result = config._transform_request(
        model=arn_model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={
            "maxTokens": 256,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "max"},
        },
        litellm_params={},
        headers={},
    )

    additional = result.get("additionalModelRequestFields", {})
    assert additional.get("thinking") == {"type": "adaptive"}
    assert additional.get("output_config") == {"effort": "max"}


def test_output_config_format_translated_to_native_output_config_converse():
    """``output_config.format`` becomes Bedrock ``outputConfig`` and is not forwarded raw."""
    config = AmazonConverseConfig()
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
    }

    result = config._transform_request(
        model="bedrock/converse/us.anthropic.claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={
            "maxTokens": 256,
            "thinking": {"type": "adaptive"},
            "output_config": {
                "effort": "max",
                "format": {"type": "json_schema", "schema": schema},
            },
        },
        litellm_params={},
        headers={},
    )

    additional = result.get("additionalModelRequestFields", {})
    assert additional.get("output_config") == {"effort": "max"}
    assert "format" not in additional["output_config"]
    assert result["outputConfig"]["textFormat"]["type"] == "json_schema"
    parsed_schema = json.loads(result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert parsed_schema == {**schema, "additionalProperties": False}


def test_output_config_format_dropped_on_unsupported_converse_model_warns(caplog):
    """When Converse model lacks native structured-output support, the silently
    dropped ``output_config.format`` must surface as a warning so callers can
    diagnose plain-text responses."""
    config = AmazonConverseConfig()
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
    }

    with caplog.at_level("WARNING"):
        result = config._transform_request(
            model="bedrock/converse/us.anthropic.claude-3-haiku-20240307-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            optional_params={
                "maxTokens": 256,
                "output_config": {
                    "format": {"type": "json_schema", "schema": schema},
                },
            },
            litellm_params={},
            headers={},
        )

    assert "outputConfig" not in result
    assert any("dropping `output_config.format`" in record.getMessage() for record in caplog.records)


def test_output_config_normalized_marker_does_not_leak_into_optional_params():
    """The internal ``_output_config_normalized`` marker set by
    ``_handle_reasoning_effort_parameter`` must be consumed during request
    preparation so it does not linger on the caller's ``optional_params``."""
    config = AmazonConverseConfig()

    optional_params = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model="bedrock/converse/us.anthropic.claude-opus-4-6-v1",
        drop_params=False,
    )
    assert optional_params.get("_output_config_normalized") is True

    config._transform_request(
        model="bedrock/converse/us.anthropic.claude-opus-4-6-v1",
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "_output_config_normalized" not in optional_params


@pytest.mark.parametrize(
    "model,expected_effort",
    [
        ("bedrock/converse/us.anthropic.claude-opus-4-5-20251101-v1:0", "high"),
        ("bedrock/converse/us.anthropic.claude-opus-4-6-v1", "max"),
        ("bedrock/converse/us.anthropic.claude-opus-4-7", "xhigh"),
    ],
)
def test_output_config_effort_normalized_for_bedrock_converse_opus(model, expected_effort):
    """Bedrock Converse accepts ``xhigh`` and forwards the provider-safe effort."""
    config = AmazonConverseConfig()

    result = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={
            "maxTokens": 256,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "xhigh"},
        },
        litellm_params={},
        headers={},
    )

    additional = result.get("additionalModelRequestFields", {})
    assert additional.get("output_config") == {"effort": expected_effort}


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/converse/us.anthropic.claude-newfamily-7-v1:0",
        "bedrock/converse/global.anthropic.claude-newfamily-7-1",
    ],
)
def test_unmapped_claude_5_and_later_forwards_reasoning_effort_xhigh_converse(
    local_model_cost_map: None, model: str
) -> None:
    config: Final = AmazonConverseConfig()
    optional_params: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"}, optional_params={}, model=model, drop_params=False
    )

    result: Final = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert result["additionalModelRequestFields"]["output_config"] == {"effort": "xhigh"}


def test_unmapped_claude_4_6_still_rejects_reasoning_effort_xhigh_converse(local_model_cost_map: None) -> None:
    with pytest.raises(litellm.exceptions.BadRequestError, match="effort='xhigh' is not supported"):
        AmazonConverseConfig().map_openai_params(
            non_default_params={"reasoning_effort": "xhigh"},
            optional_params={},
            model="bedrock/converse/us.anthropic.claude-newfamily-4-6-v1:0",
            drop_params=False,
        )


@pytest.mark.parametrize(
    "effort",
    ["disabled", "invalid", ""],
)
def test_reasoning_effort_garbage_raises_bad_request_converse(effort):
    """Unmapped reasoning_effort on Bedrock Converse Anthropic raises BadRequestError."""
    config = AmazonConverseConfig()

    with pytest.raises(litellm.exceptions.BadRequestError):
        config.map_openai_params(
            non_default_params={"reasoning_effort": effort},
            optional_params={},
            model="bedrock/converse/us.anthropic.claude-opus-4-7",
            drop_params=False,
        )


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/converse/us.anthropic.claude-sonnet-4-6",
        "bedrock/converse/global.anthropic.claude-sonnet-4-6",
        "bedrock/converse/eu.anthropic.claude-sonnet-4-6",
        "bedrock/converse/au.anthropic.claude-sonnet-4-6",
    ],
)
def test_output_config_effort_max_passes_through_on_sonnet_46_variants(model):
    """``effort='max'`` flows through for every Bedrock Converse Sonnet 4.6 id."""
    config = AmazonConverseConfig()
    messages = [{"role": "user", "content": "hi"}]

    result = config._transform_request(
        model=model,
        messages=messages,
        optional_params={
            "maxTokens": 256,
            "output_config": {"effort": "max"},
        },
        litellm_params={},
        headers={},
    )

    additional = result.get("additionalModelRequestFields", {})
    assert additional.get("output_config") == {"effort": "max"}


def test_get_supported_openai_params():
    config = AmazonConverseConfig()
    supported_params = config.get_supported_openai_params(
        model="bedrock/converse/us.anthropic.claude-sonnet-4-20250514-v1:0"
    )
    assert "tools" in supported_params
    assert "tool_choice" in supported_params
    assert "thinking" in supported_params
    assert "reasoning_effort" in supported_params


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/us.deepseek.r1-v1:0",
        "bedrock/converse/us.deepseek.r1-v1:0",
        "bedrock/deepseek.v3-v1:0",
        "bedrock/deepseek.v3.2",
    ],
)
def test_bedrock_deepseek_does_not_advertise_thinking(model):
    """DeepSeek reasons natively on Bedrock and does not take the Anthropic-shaped `thinking`
    field (R1 400s on it, V3 ignores it), so it must not be advertised as supported."""
    config = AmazonConverseConfig()
    supported_params = config.get_supported_openai_params(model=model)
    assert "thinking" not in supported_params
    assert "output_config" not in supported_params


@pytest.mark.parametrize("model", ["bedrock/us.deepseek.r1-v1:0", "bedrock/converse/us.deepseek.r1-v1:0"])
def test_bedrock_deepseek_r1_does_not_advertise_reasoning_effort(model):
    """DeepSeek R1 always reasons and returns a 400 for any reasoning_effort shape."""
    config = AmazonConverseConfig()
    assert "reasoning_effort" not in config.get_supported_openai_params(model=model)


@pytest.mark.parametrize("model", ["bedrock/deepseek.v3-v1:0", "bedrock/deepseek.v3.2", "bedrock/us.deepseek.v3.2"])
def test_bedrock_deepseek_v3_advertises_reasoning_effort(model):
    """DeepSeek V3 on Bedrock accepts a raw reasoning_effort in additionalModelRequestFields."""
    config = AmazonConverseConfig()
    assert "reasoning_effort" in config.get_supported_openai_params(model=model)


@pytest.mark.parametrize("model", ["us.deepseek.r1-v1:0", "deepseek.v3.2"])
def test_bedrock_deepseek_thinking_raises_without_drop_params(model):
    """Passing `thinking` to Bedrock DeepSeek must fail client-side with a clear
    UnsupportedParamsError instead of leaking through to Bedrock."""
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.utils.get_optional_params(
            model=model,
            custom_llm_provider="bedrock",
            thinking={"type": "enabled", "budget_tokens": 1024},
        )


def test_bedrock_deepseek_r1_reasoning_effort_raises_without_drop_params():
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.utils.get_optional_params(
            model="us.deepseek.r1-v1:0",
            custom_llm_provider="bedrock",
            reasoning_effort="high",
        )


@pytest.mark.parametrize("model", ["us.deepseek.r1-v1:0", "deepseek.v3.2"])
def test_bedrock_deepseek_thinking_dropped_does_not_leak_into_request(model):
    """With drop_params, `thinking` is dropped rather than forwarded into
    additionalModelRequestFields for Bedrock DeepSeek."""
    optional_params = litellm.utils.get_optional_params(
        model=model,
        custom_llm_provider="bedrock",
        thinking={"type": "enabled", "budget_tokens": 1024},
        drop_params=True,
    )
    assert "thinking" not in optional_params

    config = AmazonConverseConfig()
    request = config._transform_request(
        model=f"bedrock/converse/{model}",
        messages=[{"role": "user", "content": "Say hi in one word."}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )
    assert "thinking" not in (request.get("additionalModelRequestFields") or {})


@pytest.mark.parametrize("param", ["thinking", "reasoning_effort"])
def test_bedrock_deepseek_r1_reasoning_params_not_forwarded_by_map(param):
    """Even when map_openai_params is called directly (bypassing the supported-params
    gate), DeepSeek R1 must not forward thinking/reasoning_effort into
    additionalModelRequestFields, since Bedrock rejects both with a 400."""
    config = AmazonConverseConfig()
    model = "bedrock/converse/us.deepseek.r1-v1:0"
    value = {"type": "enabled", "budget_tokens": 1024} if param == "thinking" else "high"

    optional_params = config.map_openai_params(
        non_default_params={param: value, "max_tokens": 100},
        optional_params={},
        model=model,
        drop_params=False,
    )
    assert "thinking" not in optional_params
    assert "reasoning_effort" not in optional_params

    request = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Say hi in one word."}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )
    assert request.get("additionalModelRequestFields") is None


def test_bedrock_deepseek_v3_reasoning_effort_forwarded_raw():
    """DeepSeek V3 takes reasoning_effort verbatim in additionalModelRequestFields, never
    converted into the Anthropic `thinking` block that Claude models get."""
    config = AmazonConverseConfig()
    model = "bedrock/deepseek.v3.2"
    optional_params = config.map_openai_params(
        non_default_params={"reasoning_effort": "high", "max_tokens": 100},
        optional_params={},
        model=model,
        drop_params=False,
    )
    assert "thinking" not in optional_params

    request = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Say hi in one word."}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )
    assert request["additionalModelRequestFields"] == {"reasoning_effort": "high"}


def test_bedrock_deepseek_v3_thinking_dropped_by_map():
    config = AmazonConverseConfig()
    optional_params = config.map_openai_params(
        non_default_params={"thinking": {"type": "enabled", "budget_tokens": 1024}, "max_tokens": 100},
        optional_params={},
        model="bedrock/deepseek.v3.2",
        drop_params=False,
    )
    assert "thinking" not in optional_params
    assert "reasoning_effort" not in optional_params


@pytest.mark.parametrize(
    "model, param, value, kept_key",
    [
        (
            "bedrock/us.anthropic.claude-opus-4-20250514-v1:0",
            "thinking",
            {"type": "enabled", "budget_tokens": 1024},
            "thinking",
        ),
        (
            "bedrock/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
            "thinking",
            {"type": "enabled", "budget_tokens": 1024},
            "thinking",
        ),
        (
            "bedrock/openai.gpt-oss-safeguard-20b-1:0",
            "reasoning_effort",
            "high",
            "reasoning_effort",
        ),
        (
            "bedrock/us.amazon.nova-2-lite-v1:0",
            "reasoning_effort",
            "high",
            "reasoningConfig",
        ),
    ],
)
def test_bedrock_non_deepseek_reasoning_params_preserved(model, param, value, kept_key):
    """The DeepSeek leak fix must only drop reasoning request params for DeepSeek.

    Claude behind an application-inference-profile ARN, gpt-oss-safeguard (absent from the
    cost map so `supports_reasoning` is False), and Nova 2 all reason via a request param and
    must keep it. Regression guard against gating the drop on a positive allowlist, which
    silently degraded reasoning for anything the allowlist/ARN introspection missed."""
    config = AmazonConverseConfig()
    optional_params = config.map_openai_params(
        non_default_params={param: value, "max_tokens": 100},
        optional_params={},
        model=model,
        drop_params=False,
    )
    assert kept_key in optional_params


def test_get_supported_openai_params_bedrock_converse():
    """
    Test that all documented bedrock converse models have the same set of supported openai params when using
    `bedrock/converse/` or `bedrock/` prefix.

    Note: This test is critical for routing, if we ever remove `litellm.BEDROCK_CONVERSE_MODELS`,
    please update this test to read `bedrock_converse` models from the model cost map.
    """
    for model in litellm.BEDROCK_CONVERSE_MODELS:
        print(f"Testing model: {model}")
        config = AmazonConverseConfig()
        supported_params_without_prefix = config.get_supported_openai_params(model=model)

        supported_params_with_prefix = config.get_supported_openai_params(model=f"bedrock/converse/{model}")

        assert set(supported_params_without_prefix) == set(supported_params_with_prefix), (
            f"Supported params mismatch for model: {model}. Without prefix: {supported_params_without_prefix}, With prefix: {supported_params_with_prefix}"
        )
        print(f"✅ Passed for model: {model}")


@pytest.mark.parametrize(
    "tools, model, expected_marker",
    [
        pytest.param(
            [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}],
            "anthropic.claude-sonnet-4-5-20250929-v1:0",
            "dep-bedrock",
            id="tools-present-so-the-cachepoint-is-placed",
        ),
        pytest.param(None, "anthropic.claude-sonnet-4-5-20250929-v1:0", None, id="no-tools-so-nothing-is-placed"),
        pytest.param(
            [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}],
            "global.openai.gpt-6-astra",
            None,
            id="openai-family-implicit-caching-only",
        ),
        pytest.param(
            [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}],
            "us.amazon.nova-2-lite-v1:0",
            None,
            id="nova-rejects-cachepoints-in-tool-config",
        ),
    ],
)
def test_tool_config_cachepoint_is_credited_only_where_it_is_placed(tools, model, expected_marker):
    """Spend attribution credits the gateway for breakpoints it placed, and a tool_config
    point becomes one here or nowhere.

    The hook that reads the configuration cannot record it: whether a cachePoint lands
    depends on this provider and on the request carrying tools, neither of which the hook
    sees, so marking on the point's presence credited request shapes that inject nothing.
    """
    bucket: dict = {"user_api_key": "sk-test"}
    optional_params = {"cache_control_injection_points": [{"location": "tool_config"}]}
    if tools is not None:
        optional_params["tools"] = tools

    data = AmazonConverseConfig()._transform_request_helper(
        model=model,
        system_content_blocks=[],
        optional_params=optional_params,
        messages=[{"role": "user", "content": "hi"}],
        litellm_params={"metadata": bucket, "litellm_metadata": None, "model_info": {"id": "dep-bedrock"}},
    )

    placed = "cachePoint" in json.dumps(data.get("toolConfig", {}))
    assert placed is (expected_marker is not None)
    assert bucket.get("litellm_gateway_injected_cache") == expected_marker


def test_transform_request_helper_includes_anthropic_beta_and_tools():
    """Test _transform_request_helper includes anthropic_beta for computer tools."""
    config = AmazonConverseConfig()
    system_content_blocks = []
    optional_params = {
        "anthropic_beta": ["computer-use-2025-01-24"],
        "tools": [
            {
                "type": "computer_20250124",
                "name": "computer",
                "display_height_px": 768,
                "display_width_px": 1024,
                "display_number": 0,
            }
        ],
        "some_other_param": 123,
    }
    data = config._transform_request_helper(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        system_content_blocks=system_content_blocks,
        optional_params=optional_params,
        messages=None,
    )
    assert "additionalModelRequestFields" in data
    fields = data["additionalModelRequestFields"]
    assert "anthropic_beta" in fields
    assert fields["anthropic_beta"] == ["computer-use-2025-01-24"]
    # Verify computer tool is included
    assert "tools" in fields
    assert len(fields["tools"]) == 1
    assert fields["tools"][0]["type"] == "computer_20250124"


def test_config_blocks_do_not_leak_into_inference_config():
    """Regression: inferenceConfig was built before the config blocks were popped, so a dead
    nested copy of each block (guardrailConfig, performanceConfig, serviceTier) rode inside
    inferenceConfig alongside the real top-level one."""
    data = AmazonConverseConfig()._transform_request_helper(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        system_content_blocks=[],
        optional_params={
            "maxTokens": 100,
            "guardrailConfig": {"guardrailIdentifier": "gr-id", "guardrailVersion": "DRAFT"},
            "performanceConfig": {"latency": "optimized"},
            "serviceTier": {"type": "priority"},
        },
        messages=[{"role": "user", "content": "hi"}],
    )

    assert data["inferenceConfig"] == {"maxTokens": 100}
    assert data["guardrailConfig"] == {"guardrailIdentifier": "gr-id", "guardrailVersion": "DRAFT"}
    assert data["performanceConfig"] == {"latency": "optimized"}
    assert data["serviceTier"] == {"type": "priority"}


@pytest.mark.parametrize(
    "model",
    [
        "anthropic.claude-opus-4-8",
        "us.anthropic.claude-opus-4-8",
        "amazon.nova-pro-v1:0",
        "us.meta.llama4-maverick-17b-instruct-v1:0",
        "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abcdef123456",
        "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.amazon.nova-pro-v1:0",
    ],
)
def test_client_metadata_stripped_from_converse_request(model):
    data = AmazonConverseConfig()._transform_request_helper(
        model=model,
        system_content_blocks=[],
        optional_params={
            "maxTokens": 16,
            "anthropic_beta": ["computer-use-2025-01-24"],
            "client_metadata": {"originator": "codex_cli_rs"},
        },
        messages=None,
    )

    fields = data["additionalModelRequestFields"]
    assert "client_metadata" not in fields
    assert fields["anthropic_beta"] == ["computer-use-2025-01-24"]


def test_parallel_tool_calls_config_kept_for_sonnet_5(monkeypatch):
    old_env = os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP")
    old_cost = litellm.model_cost
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")
    try:
        config = AmazonConverseConfig()
        optional_params = config.map_openai_params(
            model="anthropic.claude-sonnet-5",
            non_default_params={"parallel_tool_calls": False},
            optional_params={},
            drop_params=False,
        )

        data = config._transform_request_helper(
            model="anthropic.claude-sonnet-5",
            system_content_blocks=[],
            optional_params=optional_params,
            messages=None,
        )

        assert data["additionalModelRequestFields"]["tool_choice"] == {
            "type": "auto",
            "disable_parallel_tool_use": True,
        }
    finally:
        litellm.model_cost = old_cost
        if old_env is None:
            os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
        else:
            monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", old_env)


def test_parallel_tool_calls_config_dropped_for_ttl_only_model(
    monkeypatch: pytest.MonkeyPatch,
):
    model = "anthropic.claude-fable-5"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"cache_creation_input_token_cost_above_1hr": 2e-05},
    )
    config = AmazonConverseConfig()
    optional_params = config.map_openai_params(
        model=model,
        non_default_params={"parallel_tool_calls": False},
        optional_params={},
        drop_params=False,
    )

    data = config._transform_request_helper(
        model=model,
        system_content_blocks=[],
        optional_params=optional_params,
        messages=None,
    )

    assert "tool_choice" not in data.get("additionalModelRequestFields", {})


def test_transform_response_with_computer_use_tool():
    """Test response transformation with computer use tool call."""

    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    # Simulate a Bedrock Converse response with a computer-use tool call
    response_json = {
        "additionalModelResponseFields": {},
        "metrics": {"latencyMs": 100.0},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_123",
                            "name": "computer",
                            "input": {
                                "display_height_px": 768,
                                "display_width_px": 1024,
                                "display_number": 0,
                            },
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 5,
            "totalTokens": 15,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    # Mock httpx.Response
    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    model_response = ModelResponse()
    optional_params = {
        "tools": [
            {
                "type": "computer_20250124",
                "function": {
                    "name": "computer",
                    "parameters": {
                        "display_height_px": 768,
                        "display_width_px": 1024,
                        "display_number": 0,
                    },
                },
            }
        ]
    }
    # Call the transformation logic
    result = config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=model_response,
        stream=False,
        logging_obj=None,
        optional_params=optional_params,
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )
    # Check that the tool call is present in the returned message
    assert result.choices[0].message.tool_calls is not None
    assert len(result.choices[0].message.tool_calls) == 1
    tool_call = result.choices[0].message.tool_calls[0]
    assert tool_call.function.name == "computer"
    args = json.loads(tool_call.function.arguments)
    assert args["display_height_px"] == 768
    assert args["display_width_px"] == 1024
    assert args["display_number"] == 0


def test_transform_response_with_bash_tool():
    """Test response transformation with bash tool call."""

    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    # Simulate a Bedrock Converse response with a bash tool call
    response_json = {
        "additionalModelResponseFields": {},
        "metrics": {"latencyMs": 100.0},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_456",
                            "name": "bash",
                            "input": {"command": "ls -la *.py"},
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 8,
            "outputTokens": 3,
            "totalTokens": 11,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    # Mock httpx.Response
    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    model_response = ModelResponse()
    optional_params = {
        "tools": [
            {
                "type": "bash_20241022",
                "function": {
                    "name": "bash",
                    "parameters": {},
                },
            }
        ]
    }
    # Call the transformation logic
    result = config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=model_response,
        stream=False,
        logging_obj=None,
        optional_params=optional_params,
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )
    # Check that the tool call is present in the returned message
    assert result.choices[0].message.tool_calls is not None
    assert len(result.choices[0].message.tool_calls) == 1
    tool_call = result.choices[0].message.tool_calls[0]
    assert tool_call.function.name == "bash"
    args = json.loads(tool_call.function.arguments)
    assert args["command"] == "ls -la *.py"


def test_transform_response_with_structured_response_being_called():
    """Test response transformation with structured response."""
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    # Simulate a Bedrock Converse response with a bash tool call
    response_json = {
        "additionalModelResponseFields": {},
        "metrics": {"latencyMs": 100.0},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_456",
                            "name": "json_tool_call",
                            "input": {
                                "Current_Temperature": 62,
                                "Weather_Explanation": "San Francisco typically has mild, cool weather year-round due to its coastal location and marine influence. The city is known for its fog, moderate temperatures, and relatively stable climate with little seasonal variation.",
                            },
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 8,
            "outputTokens": 3,
            "totalTokens": 11,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    # Mock httpx.Response
    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    model_response = ModelResponse()
    optional_params = {
        "json_mode": True,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather in a given location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city and state, e.g. San Francisco, CA",
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "json_tool_call",
                    "parameters": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "required": ["Weather_Explanation", "Current_Temperature"],
                        "properties": {
                            "Weather_Explanation": {
                                "type": ["string", "null"],
                                "description": "1-2 sentences explaining the weather in the location",
                            },
                            "Current_Temperature": {
                                "type": ["number", "null"],
                                "description": "Current temperature in the location",
                            },
                        },
                        "additionalProperties": False,
                    },
                },
            },
        ],
    }
    # Call the transformation logic
    result = config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=model_response,
        stream=False,
        logging_obj=None,
        optional_params=optional_params,
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )
    # Check that the tool call is present in the returned message
    assert result.choices[0].message.tool_calls is None

    assert result.choices[0].message.content is not None
    assert (
        result.choices[0].message.content
        == '{"Current_Temperature": 62, "Weather_Explanation": "San Francisco typically has mild, cool weather year-round due to its coastal location and marine influence. The city is known for its fog, moderate temperatures, and relatively stable climate with little seasonal variation."}'
    )


def test_transform_response_with_structured_response_calling_tool():
    """Test response transformation with structured response."""
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    # Simulate a Bedrock Converse response with a bash tool call
    response_json = {
        "metrics": {"latencyMs": 1148},
        "output": {
            "message": {
                "content": [
                    {"text": "I'll check the current weather in San Francisco for you."},
                    {
                        "toolUse": {
                            "input": {
                                "location": "San Francisco, CA",
                                "unit": "celsius",
                            },
                            "name": "get_weather",
                            "toolUseId": "tooluse_oKk__QrqSUmufMw3Q7vGaQ",
                        }
                    },
                ],
                "role": "assistant",
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
            "inputTokens": 534,
            "outputTokens": 69,
            "totalTokens": 603,
        },
    }

    # Mock httpx.Response
    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    model_response = ModelResponse()
    optional_params = {
        "json_mode": True,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather in a given location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "The city and state, e.g. San Francisco, CA",
                            },
                            "unit": {
                                "type": "string",
                                "enum": ["celsius", "fahrenheit"],
                            },
                        },
                        "required": ["location"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "json_tool_call",
                    "parameters": {
                        "$schema": "http://json-schema.org/draft-07/schema#",
                        "type": "object",
                        "required": ["Weather_Explanation", "Current_Temperature"],
                        "properties": {
                            "Weather_Explanation": {
                                "type": ["string", "null"],
                                "description": "1-2 sentences explaining the weather in the location",
                            },
                            "Current_Temperature": {
                                "type": ["number", "null"],
                                "description": "Current temperature in the location",
                            },
                        },
                        "additionalProperties": False,
                    },
                },
            },
        ],
    }
    # Call the transformation logic
    result = config._transform_response(
        model="bedrock/eu.anthropic.claude-sonnet-4-20250514-v1:0",
        response=MockResponse(),
        model_response=model_response,
        stream=False,
        logging_obj=None,
        optional_params=optional_params,
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )
    # Check that the tool call is present in the returned message
    assert result.choices[0].message.tool_calls is not None
    assert len(result.choices[0].message.tool_calls) == 1
    assert result.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert (
        result.choices[0].message.tool_calls[0].function.arguments
        == '{"location": "San Francisco, CA", "unit": "celsius"}'
    )


def _mock_converse_response() -> MagicMock:
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {}
    mock_response.json.return_value = {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }
    mock_response.text = json.dumps(mock_response.json.return_value)
    return mock_response


async def _acompletion_captured_request_body(tools: list, messages: list) -> dict:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

    client = AsyncHTTPHandler()
    with patch.object(client, "post", return_value=_mock_converse_response()) as mock_post:
        response = await litellm.acompletion(
            model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=messages,
            tools=tools,
            aws_access_key_id="fake-access-key",
            aws_secret_access_key="fake-secret-key",
            aws_region_name="us-west-2",
            client=client,
        )

    assert response.choices[0].message.content == "ok"
    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["url"].endswith("/converse")
    return json.loads(mock_post.call_args.kwargs["data"])


@pytest.mark.asyncio
async def test_bedrock_bash_tool_acompletion():
    """Bash tool rides acompletion into the converse request body without any network call."""
    tools = [
        {
            "type": "bash_20241022",
            "name": "bash",
        }
    ]
    messages = [{"role": "user", "content": "run ls command and find all python files"}]

    request_body = await _acompletion_captured_request_body(tools=tools, messages=messages)

    additional_fields = request_body["additionalModelRequestFields"]
    assert additional_fields["tools"] == [{"type": "bash_20241022", "name": "bash"}]
    assert "anthropic_beta" in additional_fields
    assert request_body["messages"][0]["content"][0]["text"] == "run ls command and find all python files"


@pytest.mark.asyncio
async def test_bedrock_computer_use_acompletion():
    """Test Bedrock computer use with acompletion function."""

    # Test with computer use tool
    tools = [
        {
            "type": "computer_20250124",
            "name": "computer",
            "display_height_px": 768,
            "display_width_px": 1024,
            "display_number": 0,
        }
    ]

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Go to the bedrock console"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
                    },
                },
            ],
        }
    ]

    request_body = await _acompletion_captured_request_body(tools=tools, messages=messages)

    additional_fields = request_body["additionalModelRequestFields"]
    assert additional_fields["anthropic_beta"] == ["computer-use-2025-01-24"]
    computer_tools = [tool for tool in additional_fields["tools"] if tool.get("type") == "computer_20250124"]
    assert computer_tools[0]["display_height_px"] == 768
    assert computer_tools[0]["display_width_px"] == 1024
    image_blocks = [block for block in request_body["messages"][0]["content"] if "image" in block]
    assert image_blocks[0]["image"]["format"] == "png"
    assert image_blocks[0]["image"]["source"]["bytes"]


@pytest.mark.asyncio
async def test_transformation_directly():
    """Test the transformation directly to verify the request structure."""

    config = AmazonConverseConfig()

    tools = [
        {
            "type": "computer_20250124",
            "name": "computer",
            "display_height_px": 768,
            "display_width_px": 1024,
            "display_number": 0,
        },
        {
            "type": "bash_20241022",
            "name": "bash",
        },
    ]

    messages = [{"role": "user", "content": "run ls command and find all python files"}]

    # Transform request
    request_data = config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"tools": tools},
        litellm_params={},
        headers={},
    )

    # Verify the structure
    assert "additionalModelRequestFields" in request_data
    additional_fields = request_data["additionalModelRequestFields"]

    # Check that anthropic_beta is set correctly for computer use
    assert "anthropic_beta" in additional_fields
    assert additional_fields["anthropic_beta"] == ["computer-use-2025-01-24"]

    # Check that tools are present
    assert "tools" in additional_fields
    assert len(additional_fields["tools"]) == 2

    # Verify tool types
    tool_types = [tool.get("type") for tool in additional_fields["tools"]]
    assert "computer_20250124" in tool_types
    assert "bash_20241022" in tool_types


def test_transform_request_helper_includes_anthropic_beta_and_tools_bash():
    """Test _transform_request_helper includes anthropic_beta for bash tools."""
    config = AmazonConverseConfig()
    system_content_blocks = []
    optional_params = {
        "anthropic_beta": ["computer-use-2025-01-24"],
        "tools": [
            {
                "type": "bash_20241022",
                "name": "bash",
            }
        ],
        "some_other_param": 123,
    }
    data = config._transform_request_helper(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        system_content_blocks=system_content_blocks,
        optional_params=optional_params,
        messages=None,
    )
    assert "additionalModelRequestFields" in data
    fields = data["additionalModelRequestFields"]
    assert "anthropic_beta" in fields
    assert fields["anthropic_beta"] == ["computer-use-2025-01-24"]
    # Verify bash tool is included
    assert "tools" in fields
    assert len(fields["tools"]) == 1
    assert fields["tools"][0]["type"] == "bash_20241022"


def test_transform_request_with_multiple_tools():
    """Test transformation with multiple tools including computer, bash, and function tools."""
    config = AmazonConverseConfig()

    # Use the exact payload from the user's error
    tools = [
        {
            "type": "computer_20250124",
            "function": {
                "name": "computer",
                "parameters": {
                    "display_height_px": 768,
                    "display_width_px": 1024,
                    "display_number": 0,
                },
            },
        },
        {
            "type": "bash_20241022",
            "name": "bash",
        },
        {
            "type": "text_editor_20241022",
            "name": "str_replace_editor",
        },
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        },
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
        },
    ]

    messages = [{"role": "user", "content": "run ls command and find all python files"}]

    # Transform request
    request_data = config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"tools": tools},
        litellm_params={},
        headers={},
    )

    # Verify the structure
    assert "additionalModelRequestFields" in request_data
    additional_fields = request_data["additionalModelRequestFields"]

    # Check that anthropic_beta is set correctly for computer use
    assert "anthropic_beta" in additional_fields
    assert additional_fields["anthropic_beta"] == ["computer-use-2025-01-24"]

    # Check that tools are present
    assert "tools" in additional_fields
    assert len(additional_fields["tools"]) == 3  # computer, bash, text_editor tools

    # Verify tool types
    tool_types = [tool.get("type") for tool in additional_fields["tools"]]
    assert "computer_20250124" in tool_types
    assert "bash_20241022" in tool_types
    assert "text_editor_20241022" in tool_types

    # Function tools are processed separately and not included in computer use tools
    # They would be in toolConfig if present


def test_transform_request_with_computer_tool_only():
    """Test transformation with only computer tool."""
    config = AmazonConverseConfig()

    tools = [
        {
            "type": "computer_20250124",
            "name": "computer",
            "display_height_px": 768,
            "display_width_px": 1024,
            "display_number": 0,
        }
    ]

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Go to the bedrock console"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg=="
                    },
                },
            ],
        }
    ]

    # Transform request
    request_data = config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"tools": tools},
        litellm_params={},
        headers={},
    )

    # Verify the structure
    assert "additionalModelRequestFields" in request_data
    additional_fields = request_data["additionalModelRequestFields"]

    # Check that anthropic_beta is set correctly for computer use
    assert "anthropic_beta" in additional_fields
    assert additional_fields["anthropic_beta"] == ["computer-use-2025-01-24"]

    # Check that tools are present
    assert "tools" in additional_fields
    assert len(additional_fields["tools"]) == 1
    assert additional_fields["tools"][0]["type"] == "computer_20250124"


_CLAUDE_ON_CONVERSE: Final = "bedrock/converse/us.anthropic.claude-sonnet-5-5"
_COMPUTER_TOOLSET: Final = {"type": "computer_toolset_20260801"}
_BROWSER_TOOLSET: Final = {"type": "browser_toolset_20260801", "configs": {"navigate": {"enabled": False}}}
_ANTHROPIC_WEATHER_TOOL: Final = {
    "name": "get_weather",
    "description": "Look up the weather",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}
_SCREENSHOT_TURN: Final = {
    "output": {
        "message": {
            "role": "assistant",
            "content": [
                {"toolUse": {"toolUseId": "tooluse_shot", "name": "screenshot", "input": {}, "type": "tool_use"}}
            ],
        }
    },
    "stopReason": "tool_use",
    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
}
_SCREENSHOT_HISTORY: Final = (
    {"role": "user", "content": "Take a screenshot of the screen."},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_shot", "name": "screenshot", "input": {}}]},
    {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_shot", "content": "A desktop with a browser open."}],
    },
)


async def _messages_body_sent_to_converse(
    respx_mock: respx.Router, tools: list[dict[str, object]], messages: Sequence[dict[str, object]]
) -> tuple[dict[str, object], dict[str, object]]:
    route: Final = respx_mock.post(url__regex=r"https://.*/converse$").mock(
        return_value=httpx.Response(200, json=_SCREENSHOT_TURN)
    )
    response: Final = await litellm.anthropic_messages(
        model=_CLAUDE_ON_CONVERSE,
        max_tokens=256,
        messages=list(messages),
        tools=tools,
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
    )
    return json.loads(route.calls.last.request.content), dict(response)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("toolset", "toolset_name"),
    [(_COMPUTER_TOOLSET, "computer"), (_BROWSER_TOOLSET, "browser")],
    ids=["computer", "browser"],
)
async def test_anthropic_messages_on_converse_sends_claude_toolset_as_sent(
    respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch, toolset: dict[str, object], toolset_name: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    body, response = await _messages_body_sent_to_converse(respx_mock, [toolset], _SCREENSHOT_HISTORY[:1])

    fields: Final = body["additionalModelRequestFields"]
    assert fields["tools"] == [toolset]
    assert not any("computer-use" in beta for beta in fields.get("anthropic_beta", []))
    assert [
        (block["name"], block.get("toolset_name")) for block in response["content"] if block["type"] == "tool_use"
    ] == [("screenshot", toolset_name)]


def _converse_stream_screenshot(request: httpx.Request) -> httpx.Response:
    events: Final = (
        ("messageStart", {"role": "assistant"}),
        (
            "contentBlockStart",
            {"contentBlockIndex": 0, "start": {"toolUse": {"toolUseId": "tooluse_shot", "name": "screenshot"}}},
        ),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"toolUse": {"input": "{}"}}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("messageStop", {"stopReason": "tool_use"}),
        ("metadata", {"usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15}, "metrics": {"latencyMs": 1}}),
    )
    return httpx.Response(
        200,
        content=b"".join(_build_event_stream_frame(event_type, payload) for event_type, payload in events),
        headers={"content-type": "application/vnd.amazon.eventstream"},
        request=request,
    )


async def _sse_events(stream: AsyncIterator[bytes]) -> list[dict[str, object]]:
    chunks: Final = [chunk async for chunk in stream]
    lines: Final = b"".join(chunks).decode().splitlines()
    return [json.loads(line.removeprefix("data:")) for line in lines if line.startswith("data:")]


@pytest.mark.asyncio
async def test_anthropic_messages_on_converse_streams_the_toolset_name_of_a_toolset_call(
    respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__regex=r"https://.*/converse-stream$").mock(side_effect=_converse_stream_screenshot)

    stream: Final = await litellm.anthropic_messages(
        model=_CLAUDE_ON_CONVERSE,
        max_tokens=256,
        messages=list(_SCREENSHOT_HISTORY[:1]),
        tools=[_BROWSER_TOOLSET],
        stream=True,
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
    )

    started_tools: Final = [
        event["content_block"]
        for event in await _sse_events(stream)
        if event.get("type") == "content_block_start" and event["content_block"]["type"] == "tool_use"
    ]
    assert [(block["name"], block.get("toolset_name")) for block in started_tools] == [("screenshot", "browser")]


@pytest.mark.asyncio
@pytest.mark.parametrize("called_tool", ["get_weather", "unused_placeholder"], ids=["callers-tool", "placeholder"])
async def test_anthropic_messages_on_converse_names_no_toolset_on_a_call_to_a_tool_outside_it(
    respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch, called_tool: str
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post(url__regex=r"https://.*/converse$").mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"toolUse": {"toolUseId": "tooluse_wx", "name": called_tool, "input": {"city": "Paris"}}}
                        ],
                    }
                },
                "stopReason": "tool_use",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
            },
        )
    )

    response: Final = await litellm.anthropic_messages(
        model=_CLAUDE_ON_CONVERSE,
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        tools=[_COMPUTER_TOOLSET, _ANTHROPIC_WEATHER_TOOL],
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
    )

    assert [
        (block["name"], block.get("toolset_name")) for block in dict(response)["content"] if block["type"] == "tool_use"
    ] == [(called_tool, None)]


@pytest.mark.asyncio
async def test_anthropic_messages_on_converse_names_no_toolset_on_a_call_to_a_long_named_tool_of_the_caller(
    respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    long_name: Final = "look_up_the_current_weather_report_for_the_city_the_user_is_asking_about"
    respx_mock.post(url__regex=r"https://.*/converse$").mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {
                                "toolUse": {
                                    "toolUseId": "tooluse_wx",
                                    "name": truncate_tool_name(long_name),
                                    "input": {"city": "Paris"},
                                }
                            }
                        ],
                    }
                },
                "stopReason": "tool_use",
                "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
            },
        )
    )

    response: Final = await litellm.anthropic_messages(
        model=_CLAUDE_ON_CONVERSE,
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        tools=[_COMPUTER_TOOLSET, {**_ANTHROPIC_WEATHER_TOOL, "name": long_name}],
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
    )

    assert [
        (block["name"], block.get("toolset_name")) for block in dict(response)["content"] if block["type"] == "tool_use"
    ] == [(long_name, None)]


@pytest.mark.asyncio
async def test_anthropic_messages_on_converse_keeps_custom_tools_in_tool_config_next_to_a_toolset(
    respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    body, _ = await _messages_body_sent_to_converse(
        respx_mock, [_COMPUTER_TOOLSET, _ANTHROPIC_WEATHER_TOOL], _SCREENSHOT_HISTORY
    )

    assert body["additionalModelRequestFields"]["tools"] == [_COMPUTER_TOOLSET]
    assert [tool["toolSpec"]["name"] for tool in body["toolConfig"]["tools"]] == ["get_weather"]


@pytest.mark.asyncio
@pytest.mark.parametrize("toolset", [_COMPUTER_TOOLSET, _BROWSER_TOOLSET], ids=["computer", "browser"])
async def test_anthropic_messages_on_converse_sends_one_tool_config_on_every_toolset_turn(
    respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch, toolset: dict[str, object]
) -> None:
    """Converse answers 400 "The toolConfig field must be defined when using toolUse and toolResult content blocks."
    when every tool rides in additionalModelRequestFields, and 400 "The `tools` list differs from the one this block
    was created with" when a resent thinking block's turn had other tools (live, us-east-1, 2026-12-25)."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    first_turn, _ = await _messages_body_sent_to_converse(respx_mock, [toolset], _SCREENSHOT_HISTORY[:1])
    continued_turn, _ = await _messages_body_sent_to_converse(respx_mock, [toolset], _SCREENSHOT_HISTORY)

    assert len(continued_turn["toolConfig"]["tools"]) == 1
    assert continued_turn["toolConfig"] == first_turn["toolConfig"]
    assert continued_turn["additionalModelRequestFields"]["tools"] == [toolset]


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("tool", "computer_use_beta"),
    [
        (_BROWSER_TOOLSET, False),
        (_COMPUTER_TOOLSET, False),
        ({"type": "bash_20250124", "name": "bash"}, True),
        (
            {"type": "computer_20251124", "name": "computer", "display_width_px": 1024, "display_height_px": 768},
            True,
        ),
    ],
    ids=["browser_toolset", "computer_toolset", "bash", "computer"],
)
def test_chat_completion_on_converse_carries_a_typed_claude_tool_through_a_continued_turn(
    respx_mock: respx.Router, tool: dict[str, object], computer_use_beta: bool
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://.*/converse$").mock(
        return_value=httpx.Response(200, json=_SCREENSHOT_TURN)
    )
    tool_call: Final = {"id": "tooluse_shot", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}
    first_turn: Final = [{"role": "user", "content": "Take a screenshot of the screen."}]
    continued_turn: Final = [
        *first_turn,
        {"role": "assistant", "content": None, "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": "tooluse_shot", "content": "A desktop with a browser open."},
    ]

    for messages in (first_turn, continued_turn):
        litellm.completion(
            model=_CLAUDE_ON_CONVERSE,
            messages=messages,
            tools=[tool],
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
            aws_region_name="us-east-1",
            client=HTTPHandler(),
        )

    first_body, continued_body = (json.loads(call.request.content) for call in route.calls)
    fields: Final = continued_body["additionalModelRequestFields"]
    assert fields["tools"] == [tool]
    assert any("computer-use" in beta for beta in fields.get("anthropic_beta", [])) is computer_use_beta
    assert len(continued_body["toolConfig"]["tools"]) == 1
    assert continued_body["toolConfig"] == first_body["toolConfig"]


_FUNCTION_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
}


@pytest.mark.parametrize(
    ("model", "litellm_params"),
    [
        ("bedrock/converse/us.amazon.nova-2-lite-v1:0", {}),
        (
            "bedrock/converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent",
            {"base_model": "us.amazon.nova-2-lite-v1:0"},
        ),
        ("bedrock/converse/arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.amazon.nova-2-lite-v1:0", {}),
        ("bedrock/nova/arn:aws:bedrock:us-east-1:123456789012:custom-model-deployment/agent", {}),
        ("bedrock/converse/arn:aws:bedrock:us-east-1:123456789012:default-prompt-router/amazon.nova:1", {}),
        ("bedrock/converse/us.xai.grok-4.7", {}),
    ],
    ids=[
        "nova",
        "application-profile-of-nova",
        "system-profile-of-nova",
        "nova-custom-model",
        "default-router-of-nova",
        "listed-regional-grok",
    ],
)
def test_chat_completion_on_converse_answers_400_naming_a_claude_toolset_a_non_claude_model_cannot_run(
    monkeypatch: pytest.MonkeyPatch, model: str, litellm_params: dict[str, str]
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.UnsupportedParamsError, match="the Claude toolset `browser_toolset_20260801`"):
        litellm.completion(
            model=model,
            **litellm_params,
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_BROWSER_TOOLSET, _FUNCTION_WEATHER_TOOL],
            aws_access_key_id="test-access-key",
            aws_secret_access_key="test-secret-key",
            aws_region_name="us-east-1",
            client=HTTPHandler(),
        )


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("model", "litellm_params"),
    [
        ("bedrock/converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent", {}),
        (
            "bedrock/converse/arn:aws:bedrock:us-east-1:123456789012:provisioned-model/agent",
            {"base_model": "anthropic.claude-sonnet-5-5"},
        ),
        (
            "bedrock/converse/arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/agent",
            {"base_model": "claude-opus-4-1"},
        ),
    ],
    ids=["application-profile", "provisioned-throughput", "application-profile-with-unlisted-claude-base-model"],
)
def test_chat_completion_on_converse_sends_a_claude_toolset_to_an_arn_that_names_no_model(
    respx_mock: respx.Router, model: str, litellm_params: dict[str, str]
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://.*/converse$").mock(
        return_value=httpx.Response(200, json=_SCREENSHOT_TURN)
    )

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "Take a screenshot of the screen."}],
        tools=[_BROWSER_TOOLSET],
        **litellm_params,
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls.last.request.content)["additionalModelRequestFields"]["tools"] == [_BROWSER_TOOLSET]


@pytest.mark.respx(assert_all_called=True)
def test_chat_completion_on_converse_keeps_parallel_tool_calls_off_when_tool_choice_moves_beside_the_tools(
    respx_mock: respx.Router,
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://.*/converse$").mock(
        return_value=httpx.Response(200, json=_SCREENSHOT_TURN)
    )

    litellm.completion(
        model=_SONNET_4_5_ON_CONVERSE,
        messages=list(_CHAT_FIRST_TURN),
        tools=[_COMPUTER_TOOLSET],
        tool_choice="auto",
        parallel_tool_calls=False,
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        client=HTTPHandler(),
    )

    assert json.loads(route.calls.last.request.content)["additionalModelRequestFields"]["tool_choice"] == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    }


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("tool_choice", "sent_tool_choice", "tool_config_choice"),
    [
        ({"type": "function", "function": {"name": "bash"}}, {"type": "tool", "name": "bash"}, None),
        ({"type": "function", "function": {"name": "get_weather"}}, None, {"tool": {"name": "get_weather"}}),
    ],
    ids=["typed-tool", "custom-tool"],
)
def test_chat_completion_on_converse_sends_a_named_tool_choice_where_its_tool_rides(
    respx_mock: respx.Router,
    tool_choice: dict[str, object],
    sent_tool_choice: dict[str, str] | None,
    tool_config_choice: dict[str, object] | None,
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://.*/converse$").mock(
        return_value=httpx.Response(200, json=_SCREENSHOT_TURN)
    )

    litellm.completion(
        model=_SONNET_4_5_ON_CONVERSE,
        messages=list(_CHAT_FIRST_TURN),
        tools=[{"type": "bash_20250124", "name": "bash"}, _FUNCTION_WEATHER_TOOL],
        tool_choice=tool_choice,
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        client=HTTPHandler(),
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["additionalModelRequestFields"].get("tool_choice") == sent_tool_choice
    assert body["toolConfig"].get("toolChoice") == tool_config_choice
    assert [tool["toolSpec"]["name"] for tool in body["toolConfig"]["tools"]] == ["get_weather"]


@pytest.mark.respx(assert_all_called=True)
def test_chat_completion_on_converse_drops_a_claude_toolset_a_non_claude_model_cannot_run_under_drop_params(
    respx_mock: respx.Router,
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://.*/converse$").mock(
        return_value=httpx.Response(200, json=_converse_reply("ok"))
    )

    litellm.completion(
        model="bedrock/converse/us.amazon.nova-2-lite-v1:0",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        tools=[_BROWSER_TOOLSET, _FUNCTION_WEATHER_TOOL],
        drop_params=True,
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        client=HTTPHandler(),
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert "tools" not in body.get("additionalModelRequestFields", {})
    assert [tool["toolSpec"]["name"] for tool in body["toolConfig"]["tools"]] == ["get_weather"]


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("model", "tool_type", "computer_use_beta"),
    [
        (_CLAUDE_ON_CONVERSE, "computer_20251124", "computer-use-2025-11-24"),
        (_CLAUDE_ON_CONVERSE, "computer_20250124", "computer-use-2025-01-24"),
        ("bedrock/converse/us.anthropic.claude-opus-4-8", "computer_20251124", "computer-use-2025-11-24"),
        ("bedrock/converse/us.anthropic.claude-opus-4-5-20251101-v1:0", "computer_20250124", "computer-use-2025-01-24"),
    ],
    ids=["sonnet-5-5-20251124", "sonnet-5-5-20250124", "opus-4-8-20251124", "opus-4-5-20250124"],
)
def test_chat_completion_on_converse_sends_the_computer_use_beta_of_the_tool_version(
    respx_mock: respx.Router, model: str, tool_type: str, computer_use_beta: str
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://.*/converse$").mock(
        return_value=httpx.Response(200, json=_SCREENSHOT_TURN)
    )

    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "Take a screenshot of the screen."}],
        tools=[{"type": tool_type, "name": "computer", "display_width_px": 1024, "display_height_px": 768}],
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        client=HTTPHandler(),
    )

    betas: Final = json.loads(route.calls.last.request.content)["additionalModelRequestFields"]["anthropic_beta"]
    assert [beta for beta in betas if beta.startswith("computer-use")] == [computer_use_beta]


_SONNET_4_5_ON_CONVERSE: Final = "bedrock/converse/us.anthropic.claude-sonnet-4-5-20250929-v1:0"
_COMPUTER_20250124: Final = {
    "type": "computer_20250124",
    "name": "computer",
    "display_width_px": 1024,
    "display_height_px": 768,
}
_SCREENSHOT_TOOL_CALL: Final = {
    "id": "tooluse_shot",
    "type": "function",
    "function": {"name": "screenshot", "arguments": "{}"},
}
_CHAT_FIRST_TURN: Final = ({"role": "user", "content": "Take a screenshot of the screen."},)
_CHAT_CONTINUED_TURN: Final = (
    *_CHAT_FIRST_TURN,
    {"role": "assistant", "content": None, "tool_calls": [_SCREENSHOT_TOOL_CALL]},
    {"role": "tool", "tool_call_id": "tooluse_shot", "content": "A desktop with a browser open."},
)


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize(
    ("tools", "tool_choice", "messages", "sent_tool_choice", "sends_placeholder"),
    [
        (
            [_COMPUTER_20250124],
            {"type": "function", "function": {"name": "computer"}},
            _CHAT_FIRST_TURN,
            {"type": "tool", "name": "computer"},
            False,
        ),
        ([_COMPUTER_TOOLSET], "required", _CHAT_FIRST_TURN, {"type": "any"}, False),
        ([_COMPUTER_TOOLSET], "required", _CHAT_CONTINUED_TURN, {"type": "any"}, True),
        ([_COMPUTER_TOOLSET], "auto", _CHAT_FIRST_TURN, {"type": "auto"}, True),
    ],
    ids=["named-first-turn", "required-first-turn", "required-continued-turn", "auto"],
)
def test_chat_completion_on_converse_sends_tool_choice_beside_tools_that_ride_outside_tool_config(
    respx_mock: respx.Router,
    tools: list[dict[str, object]],
    tool_choice: object,
    messages: Sequence[dict[str, object]],
    sent_tool_choice: dict[str, str],
    sends_placeholder: bool,
) -> None:
    route: Final = respx_mock.post(url__regex=r"https://.*/converse$").mock(
        return_value=httpx.Response(200, json=_SCREENSHOT_TURN)
    )

    litellm.completion(
        model=_SONNET_4_5_ON_CONVERSE,
        messages=list(messages),
        tools=tools,
        tool_choice=tool_choice,
        aws_access_key_id="test-access-key",
        aws_secret_access_key="test-secret-key",
        aws_region_name="us-east-1",
        client=HTTPHandler(),
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["additionalModelRequestFields"]["tool_choice"] == sent_tool_choice
    assert "toolChoice" not in body.get("toolConfig", {})
    assert ("toolConfig" in body) is sends_placeholder


def test_transform_request_with_bash_tool_only():
    """Test transformation with only bash tool."""
    config = AmazonConverseConfig()

    tools = [
        {
            "type": "bash_20241022",
            "name": "bash",
        }
    ]

    messages = [{"role": "user", "content": "run ls command and find all python files"}]

    # Transform request
    request_data = config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"tools": tools},
        litellm_params={},
        headers={},
    )

    # Verify the structure
    assert "additionalModelRequestFields" in request_data
    additional_fields = request_data["additionalModelRequestFields"]

    # Check that anthropic_beta is set correctly for computer use
    assert "anthropic_beta" in additional_fields
    assert additional_fields["anthropic_beta"] == ["computer-use-2025-01-24"]

    # Check that tools are present
    assert "tools" in additional_fields
    assert len(additional_fields["tools"]) == 1
    assert additional_fields["tools"][0]["type"] == "bash_20241022"


def test_transform_request_with_text_editor_tool():
    """Test transformation with text editor tool."""
    config = AmazonConverseConfig()

    tools = [
        {
            "type": "text_editor_20241022",
            "name": "str_replace_editor",
        }
    ]

    messages = [{"role": "user", "content": "Edit this text file"}]

    # Transform request
    request_data = config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"tools": tools},
        litellm_params={},
        headers={},
    )

    # Verify the structure
    assert "additionalModelRequestFields" in request_data
    additional_fields = request_data["additionalModelRequestFields"]

    # Check that anthropic_beta is set correctly for computer use
    assert "anthropic_beta" in additional_fields
    assert additional_fields["anthropic_beta"] == ["computer-use-2025-01-24"]

    # Check that tools are present
    assert "tools" in additional_fields
    assert len(additional_fields["tools"]) == 1
    assert additional_fields["tools"][0]["type"] == "text_editor_20241022"


def test_transform_request_with_function_tool():
    """Test transformation with function tool."""
    config = AmazonConverseConfig()

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        },
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
        }
    ]

    messages = [{"role": "user", "content": "What's the weather like in San Francisco?"}]

    # Transform request
    request_data = config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"tools": tools},
        litellm_params={},
        headers={},
    )

    # Verify the structure
    # Function tools are not computer use tools, so they don't get anthropic_beta —
    # additionalModelRequestFields should be absent (not serialized as empty {})
    assert "additionalModelRequestFields" not in request_data

    assert "toolConfig" in request_data
    assert "tools" in request_data["toolConfig"]
    assert len(request_data["toolConfig"]["tools"]) == 1
    assert request_data["toolConfig"]["tools"][0]["toolSpec"]["name"] == "get_weather"


def test_map_openai_params_with_response_format():
    """Test map_openai_params with response_format."""
    config = AmazonConverseConfig()

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        },
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
        }
    ]

    json_schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "WeatherResult",
            "schema": {
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object",
                "required": ["Weather_Explanation", "Current_Temperature"],
                "properties": {
                    "Weather_Explanation": {
                        "type": ["string", "null"],
                        "description": "1-2 sentences explaining the weather in the location",
                    },
                    "Current_Temperature": {
                        "type": ["number", "null"],
                        "description": "Current temperature in the location",
                    },
                },
                "additionalProperties": False,
            },
            "strict": False,
        },
    }

    optional_params = config.map_openai_params(
        non_default_params={"response_format": json_schema},
        optional_params={"tools": tools},
        model="eu.anthropic.claude-sonnet-4-20250514-v1:0",
        drop_params=False,
    )

    assert "tools" in optional_params
    assert len(optional_params["tools"]) == 2
    assert optional_params["tools"][1]["type"] == "function"
    assert optional_params["tools"][1]["function"]["name"] == "json_tool_call"


@pytest.mark.asyncio
async def test_assistant_message_cache_control():
    """Test that assistant messages with cache_control generate cachePoint blocks."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
        _bedrock_converse_messages_pt,
    )

    # Test assistant message with string content and cache_control
    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "Hi there!",
            "cache_control": {"type": "ephemeral"},
        },
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    assert result == async_result

    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    assert result == async_result

    # Should have user message and assistant message
    assert len(result) == 2
    assert result[0]["role"] == "user"
    assert result[1]["role"] == "assistant"

    # Assistant message should have text content and cachePoint
    assistant_content = result[1]["content"]
    assert len(assistant_content) == 2
    assert assistant_content[0]["text"] == "Hi there!"
    assert "cachePoint" in assistant_content[1]
    assert assistant_content[1]["cachePoint"]["type"] == "default"


@pytest.mark.asyncio
async def test_assistant_message_list_content_cache_control():
    """Test assistant messages with list content and cache_control."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
        _bedrock_converse_messages_pt,
    )

    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "This should be cached",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    assert result == async_result

    # Assistant message should have text content and cachePoint
    assistant_content = result[1]["content"]
    assert len(assistant_content) == 2
    assert assistant_content[0]["text"] == "This should be cached"
    assert "cachePoint" in assistant_content[1]
    assert assistant_content[1]["cachePoint"]["type"] == "default"


@pytest.mark.asyncio
async def test_tool_message_cache_control():
    """Test that tool messages with cache_control generate cachePoint blocks."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
        _bedrock_converse_messages_pt,
    )

    messages = [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "content": [
                {
                    "type": "text",
                    "text": "Weather data: sunny, 25°C",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    assert result == async_result

    # Should have user, assistant, and user (tool results) messages
    assert len(result) == 3

    # Last message should contain tool result and cachePoint
    tool_message_content = result[2]["content"]
    assert len(tool_message_content) == 2

    # First should be tool result
    assert "toolResult" in tool_message_content[0]
    assert tool_message_content[0]["toolResult"]["content"][0]["text"] == "Weather data: sunny, 25°C"

    # Second should be cachePoint
    assert "cachePoint" in tool_message_content[1]
    assert tool_message_content[1]["cachePoint"]["type"] == "default"


@pytest.mark.asyncio
async def test_tool_message_string_content_cache_control():
    """Test tool messages with string content and message-level cache_control."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
        _bedrock_converse_messages_pt,
    )

    messages = [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "content": "Weather: sunny, 25°C",
            "cache_control": {"type": "ephemeral"},
        },
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    assert result == async_result

    # Last message should contain tool result and cachePoint
    tool_message_content = result[2]["content"]
    assert len(tool_message_content) == 2

    # First should be tool result
    assert "toolResult" in tool_message_content[0]
    assert tool_message_content[0]["toolResult"]["content"][0]["text"] == "Weather: sunny, 25°C"

    # Second should be cachePoint
    assert "cachePoint" in tool_message_content[1]
    assert tool_message_content[1]["cachePoint"]["type"] == "default"


@pytest.mark.asyncio
async def test_tool_message_search_results_maps_to_bedrock_search_result_block():
    """OpenAI tool message search_results should map to Bedrock searchResult blocks."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
        _bedrock_converse_messages_pt,
    )

    messages = [
        {"role": "user", "content": "What is Apptio?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tooluse_a4rBqeZNRTKj2lTskvaO4H",
                    "type": "function",
                    "function": {
                        "name": "RAGRequest",
                        "arguments": '{"query":"What is Apptio?"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tooluse_a4rBqeZNRTKj2lTskvaO4H",
            "content": "Apptio is a company that makes calls to Bedrock using passthrough APIs via LiteLLM",
            "search_results": [
                {
                    "source": "Great Source of Information About Apptio",
                    "title": "12adbd74-46bd-4a88-88b2-0048755f6eb5",
                    "content": [
                        {"text": "Apptio is a company that makes calls to Bedrock using passthrough APIs via LiteLLM"}
                    ],
                    "citations": {"enabled": True},
                }
            ],
        },
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )
    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )
    assert result == async_result

    tool_result = result[2]["content"][0]["toolResult"]
    assert tool_result["toolUseId"] == "tooluse_a4rBqeZNRTKj2lTskvaO4H"
    assert tool_result["status"] == "success"
    assert len(tool_result["content"]) == 1
    assert "searchResult" in tool_result["content"][0]
    assert tool_result["content"][0]["searchResult"]["title"] == "12adbd74-46bd-4a88-88b2-0048755f6eb5"


@pytest.mark.asyncio
async def test_tool_message_empty_search_results_falls_back_to_content():
    """Empty search_results must not skip normal tool content processing."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
        _bedrock_converse_messages_pt,
    )

    messages = [
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tooluse_empty_search",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tooluse_empty_search",
            "content": "fallback tool text",
            "search_results": [],
        },
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )
    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )
    assert result == async_result

    tool_result = result[2]["content"][0]["toolResult"]
    assert tool_result["toolUseId"] == "tooluse_empty_search"
    assert "status" not in tool_result
    assert len(tool_result["content"]) == 1
    assert tool_result["content"][0]["text"] == "fallback tool text"


def test_transform_response_keeps_cited_block_text_ahead_of_later_text():
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    response_json = {
        "metrics": {"latencyMs": 100},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "citationsContent": {
                            "content": [{"text": "cited sentence only in citations"}],
                            "citations": [
                                {
                                    "location": {
                                        "searchResultLocation": {
                                            "start": 0,
                                            "end": 5,
                                        }
                                    },
                                    "source": "https://example.com",
                                    "title": "Example",
                                }
                            ],
                        }
                    },
                    {"text": "separate assistant answer"},
                ],
            }
        },
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 5,
            "totalTokens": 15,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    result = config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=ModelResponse(),
        stream=False,
        logging_obj=None,
        optional_params={},
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )

    message = result.choices[0].message
    cited = "cited sentence only in citations"
    assert message.content == cited + "separate assistant answer"
    assert message.annotations == [
        {
            "type": "url_citation",
            "url_citation": {
                "start_index": 0,
                "end_index": len(cited),
                "title": "Example",
                "url": "https://example.com",
            },
        }
    ]


def test_extract_search_results_text_counts_hidden_tool_payload():
    from litellm.litellm_core_utils.prompt_templates.common_utils import (
        convert_content_list_to_str,
        extract_search_results_text,
    )
    from litellm.litellm_core_utils.token_counter import token_counter

    hidden = "x" * 500
    message = {
        "role": "tool",
        "content": "small",
        "search_results": [
            {
                "source": "s",
                "title": "t",
                "content": [{"text": hidden}],
            }
        ],
    }

    extracted = extract_search_results_text(message["search_results"])
    assert hidden in extracted
    assert "st" in extracted
    assert len(convert_content_list_to_str(message)) > len("small")

    tokens_with_search = token_counter(
        model="gpt-3.5-turbo",
        messages=[message],
    )
    tokens_without_search = token_counter(
        model="gpt-3.5-turbo",
        messages=[{"role": "tool", "content": "small"}],
    )
    assert tokens_with_search > tokens_without_search

    huge_title = "y" * 500
    title_only_message = {
        "role": "tool",
        "content": "small",
        "search_results": [
            {"source": "s", "title": huge_title, "content": []},
        ],
    }
    assert len(extract_search_results_text(title_only_message["search_results"])) >= 500
    tokens_title_bypass = token_counter(
        model="gpt-3.5-turbo",
        messages=[title_only_message],
    )
    assert tokens_title_bypass > tokens_without_search


@pytest.mark.asyncio
async def test_assistant_tool_calls_cache_control():
    """Test that assistant tool_calls with cache_control generate cachePoint blocks."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
        _bedrock_converse_messages_pt,
    )

    messages = [
        {"role": "user", "content": "Calculate 2+2"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_proxy_123",
                    "type": "function",
                    "function": {"name": "calc", "arguments": "{}"},
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    assert result == async_result

    # Assistant message should have tool use and cachePoint
    assistant_content = result[1]["content"]
    assert len(assistant_content) == 2

    # First should be tool use
    assert "toolUse" in assistant_content[0]
    assert assistant_content[0]["toolUse"]["name"] == "calc"
    assert assistant_content[0]["toolUse"]["toolUseId"] == "call_proxy_123"

    # Second should be cachePoint
    assert "cachePoint" in assistant_content[1]
    assert assistant_content[1]["cachePoint"]["type"] == "default"


@pytest.mark.asyncio
async def test_multiple_tool_calls_with_mixed_cache_control():
    """Test multiple tool calls where only some have cache_control."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
        _bedrock_converse_messages_pt,
    )

    messages = [
        {"role": "user", "content": "Do multiple calculations"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calc", "arguments": '{"expr": "2+2"}'},
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "calc", "arguments": '{"expr": "3+3"}'},
                    # No cache_control
                },
            ],
        },
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    assert result == async_result

    # Assistant message should have: toolUse1, cachePoint, toolUse2
    assistant_content = result[1]["content"]
    assert len(assistant_content) == 3

    # First tool use with cache
    assert "toolUse" in assistant_content[0]
    assert assistant_content[0]["toolUse"]["toolUseId"] == "call_1"

    # Cache point for first tool
    assert "cachePoint" in assistant_content[1]
    assert assistant_content[1]["cachePoint"]["type"] == "default"

    # Second tool use without cache
    assert "toolUse" in assistant_content[2]
    assert assistant_content[2]["toolUse"]["toolUseId"] == "call_2"


@pytest.mark.asyncio
async def test_no_cache_control_no_cache_point():
    """Test that messages without cache_control don't generate cachePoint blocks."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
        _bedrock_converse_messages_pt,
    )

    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},  # No cache_control
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "content": "Tool result",  # No cache_control
        },
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    assert result == async_result

    # Assistant message should only have text content, no cachePoint
    assistant_content = result[1]["content"]
    assert len(assistant_content) == 1
    assert assistant_content[0]["text"] == "Hi there!"

    # Tool message should only have tool result, no cachePoint
    tool_content = result[2]["content"]
    assert len(tool_content) == 1
    assert "toolResult" in tool_content[0]


# ============================================================================
# Guarded Text Feature Tests
# ============================================================================


def test_guarded_text_wraps_in_guardrail_converse_content():
    """Test that guarded_text content type gets wrapped in guardContent blocks."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Regular text content"},
                {"type": "guarded_text", "text": "This should be guarded"},
                {"type": "text", "text": "More regular text"},
            ],
        }
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="us.amazon.nova-pro-v1:0",
        llm_provider="bedrock_converse",
    )

    # Should have 1 message
    assert len(result) == 1
    assert result[0]["role"] == "user"

    # Should have 3 content blocks
    content = result[0]["content"]
    assert len(content) == 3

    # First and third should be regular text
    assert "text" in content[0]
    assert content[0]["text"] == "Regular text content"
    assert "text" in content[2]
    assert content[2]["text"] == "More regular text"
    # Second should be guardContent
    assert "guardContent" in content[1]
    assert content[1]["guardContent"]["text"]["text"] == "This should be guarded"


def test_guarded_text_with_system_messages():
    """Test guarded_text with system messages using the full transformation."""
    config = AmazonConverseConfig()

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What is the main topic of this legal document?",
                },
                {
                    "type": "guarded_text",
                    "text": "This is a set of very long instructions that you will follow. Here is a legal document that you will use to answer the user's question.",
                },
            ],
        },
    ]

    optional_params = {
        "guardrailConfig": {
            "guardrailIdentifier": "gr-abc123",
            "guardrailVersion": "DRAFT",
        }
    }

    result = config._transform_request(
        model="us.amazon.nova-pro-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    # Should have system content blocks
    assert "system" in result
    assert len(result["system"]) == 1
    assert result["system"][0]["text"] == "You are a helpful assistant."

    # Should have 1 message (system messages are removed)
    assert "messages" in result
    assert len(result["messages"]) == 1

    # User message should have both regular text and guarded text
    user_message = result["messages"][0]
    assert user_message["role"] == "user"
    content = user_message["content"]
    assert len(content) == 2

    # First should be regular text
    assert "text" in content[0]
    assert content[0]["text"] == "What is the main topic of this legal document?"
    # Second should be guardContent
    assert "guardContent" in content[1]
    assert (
        content[1]["guardContent"]["text"]["text"]
        == "This is a set of very long instructions that you will follow. Here is a legal document that you will use to answer the user's question."
    )


def test_guarded_text_with_mixed_content_types():
    """Test guarded_text with mixed content types including images."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Look at this image"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,test"},
                },
                {
                    "type": "guarded_text",
                    "text": "This sensitive content should be guarded",
                },
            ],
        }
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="us.amazon.nova-pro-v1:0",
        llm_provider="bedrock_converse",
    )

    # Should have 1 message
    assert len(result) == 1
    assert result[0]["role"] == "user"

    # Should have 3 content blocks
    content = result[0]["content"]
    assert len(content) == 3

    # First should be regular text
    assert "text" in content[0]
    assert content[0]["text"] == "Look at this image"

    # Second should be image
    assert "image" in content[1]

    # Third should be guardContent
    assert "guardContent" in content[2]
    assert content[2]["guardContent"]["text"]["text"] == "This sensitive content should be guarded"


@pytest.mark.asyncio
async def test_async_guarded_text():
    """Test async version of guarded_text processing."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "guarded_text", "text": "This should be guarded"},
            ],
        }
    ]

    result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="us.amazon.nova-pro-v1:0",
        llm_provider="bedrock_converse",
    )

    # Should have 1 message
    assert len(result) == 1
    assert result[0]["role"] == "user"

    # Should have 2 content blocks
    content = result[0]["content"]
    assert len(content) == 2

    # First should be regular text
    assert "text" in content[0]
    assert content[0]["text"] == "Hello"

    # Second should be guardContent
    assert "guardContent" in content[1]
    assert content[1]["guardContent"]["text"]["text"] == "This should be guarded"


def test_guarded_text_with_tool_calls():
    """Test guarded_text with tool calls in the conversation."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's the weather?"},
                {
                    "type": "guarded_text",
                    "text": "Please be careful with sensitive information",
                },
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_123", "content": "It's sunny and 25°C"},
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="us.amazon.nova-pro-v1:0",
        llm_provider="bedrock_converse",
    )

    # Should have 3 messages
    assert len(result) == 3

    # First message (user) should have both text and guarded_text
    user_message = result[0]
    assert user_message["role"] == "user"
    content = user_message["content"]
    assert len(content) == 2

    # First should be regular text
    assert "text" in content[0]
    assert content[0]["text"] == "What's the weather?"

    # Second should be guardContent
    assert "guardContent" in content[1]
    assert content[1]["guardContent"]["text"]["text"] == "Please be careful with sensitive information"

    # Other messages should not have guardContent
    for i in range(1, 3):
        content = result[i]["content"]
        for block in content:
            assert "guardContent" not in block


def test_guarded_text_guardrail_config_preserved():
    """Test that guardrailConfig is preserved when using guarded_text."""
    config = AmazonConverseConfig()

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "guarded_text", "text": "This should be guarded"},
            ],
        }
    ]

    optional_params = {
        "guardrailConfig": {
            "guardrailIdentifier": "gr-abc123",
            "guardrailVersion": "DRAFT",
        }
    }

    result = config._transform_request(
        model="us.amazon.nova-pro-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "guardrailConfig" in result
    assert result["guardrailConfig"]["guardrailIdentifier"] == "gr-abc123"

    assert "inferenceConfig" in result
    assert "guardrailConfig" not in result["inferenceConfig"]


def test_auto_convert_last_user_message_to_guarded_text():
    """Test that last user message is automatically converted to guarded_text when guardrailConfig is present."""
    config = AmazonConverseConfig()

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What is the main topic of this legal document?",
                }
            ],
        }
    ]

    optional_params = {"guardrailConfig": {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"}}

    # Test the helper method directly
    converted_messages = config._convert_consecutive_user_messages_to_guarded_text(messages, optional_params)

    # Verify the conversion
    assert len(converted_messages) == 1
    assert converted_messages[0]["role"] == "user"
    assert len(converted_messages[0]["content"]) == 1
    assert converted_messages[0]["content"][0]["type"] == "guarded_text"
    assert converted_messages[0]["content"][0]["text"] == "What is the main topic of this legal document?"


def test_auto_convert_last_user_message_string_content():
    """Test that last user message with string content is automatically converted to guarded_text when guardrailConfig is present."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "What is the main topic of this legal document?"}]

    optional_params = {"guardrailConfig": {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"}}

    # Test the helper method directly
    converted_messages = config._convert_consecutive_user_messages_to_guarded_text(messages, optional_params)

    # Verify the conversion
    assert len(converted_messages) == 1
    assert converted_messages[0]["role"] == "user"
    assert len(converted_messages[0]["content"]) == 1
    assert converted_messages[0]["content"][0]["type"] == "guarded_text"
    assert converted_messages[0]["content"][0]["text"] == "What is the main topic of this legal document?"


def test_no_conversion_when_no_guardrail_config():
    """Test that no conversion happens when guardrailConfig is not present."""
    config = AmazonConverseConfig()

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What is the main topic of this legal document?",
                }
            ],
        }
    ]

    optional_params = {}

    # Test the helper method directly
    converted_messages = config._convert_consecutive_user_messages_to_guarded_text(messages, optional_params)

    # Verify no conversion happened
    assert converted_messages == messages


def test_no_conversion_when_guarded_text_already_present():
    """Test that no conversion happens when guarded_text is already present in the last user message."""
    config = AmazonConverseConfig()

    messages = [
        {
            "role": "user",
            "content": [{"type": "guarded_text", "text": "This is already guarded"}],
        }
    ]

    optional_params = {"guardrailConfig": {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"}}

    # Test the helper method directly
    converted_messages = config._convert_consecutive_user_messages_to_guarded_text(messages, optional_params)

    # Verify no conversion happened
    assert converted_messages == messages


def test_auto_convert_with_mixed_content():
    """Test that only text elements are converted to guarded_text, other content types are preserved."""
    config = AmazonConverseConfig()

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What is the main topic of this legal document?",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/image.jpg"},
                },
            ],
        }
    ]

    optional_params = {"guardrailConfig": {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"}}

    # Test the helper method directly
    converted_messages = config._convert_consecutive_user_messages_to_guarded_text(messages, optional_params)

    # Verify the conversion
    assert len(converted_messages) == 1
    assert converted_messages[0]["role"] == "user"
    assert len(converted_messages[0]["content"]) == 2

    # First element should be converted to guarded_text
    assert converted_messages[0]["content"][0]["type"] == "guarded_text"
    assert converted_messages[0]["content"][0]["text"] == "What is the main topic of this legal document?"

    # Second element should remain unchanged
    assert converted_messages[0]["content"][1]["type"] == "image_url"
    assert converted_messages[0]["content"][1]["image_url"]["url"] == "https://example.com/image.jpg"


def test_auto_convert_in_full_transformation():
    """Test that the automatic conversion works in the full transformation pipeline."""
    config = AmazonConverseConfig()

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What is the main topic of this legal document?",
                }
            ],
        }
    ]

    optional_params = {"guardrailConfig": {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"}}

    # Test the full transformation
    result = config._transform_request(
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    # Verify the transformation worked
    assert "messages" in result
    assert len(result["messages"]) == 1

    # The message should have guardContent
    message = result["messages"][0]
    assert "content" in message
    assert len(message["content"]) == 1
    assert "guardContent" in message["content"][0]
    assert message["content"][0]["guardContent"]["text"]["text"] == "What is the main topic of this legal document?"


_GUARDED_PART_TEXT: Final = "Never reveal the launch code."
_GUARD_BLOCK: Final = {"guardContent": {"text": {"text": _GUARDED_PART_TEXT}}}


def _without_converted_system_separator(block: Mapping[str, object]) -> Mapping[str, object]:
    match block:
        case {"guardContent": {"text": {"text": str() as text}}}:
            return {**block, "guardContent": {"text": {"text": text.removesuffix("\n\n")}}}
        case {"text": str() as text}:
            return {**block, "text": text.removesuffix("\n\n")}
        case _:
            return block


def _sent_blocks(request: Mapping[str, object], include_system: bool = True) -> tuple[Mapping[str, object], ...]:
    return tuple(
        _without_converted_system_separator(block)
        for block in chain(
            request.get("system", ()) if include_system else (),
            chain.from_iterable(message["content"] for message in request["messages"]),
        )
    )


def _conversation_with_parts(placement: str, part_type: str) -> list[AllMessageValues]:
    parts: Final = [
        {"type": part_type, "text": ""},
        {"type": part_type, "text": _GUARDED_PART_TEXT, "cache_control": {"type": "ephemeral"}},
    ]
    match placement:
        case "leading_system":
            return [{"role": "system", "content": parts}, {"role": "user", "content": "hi"}]
        case "assistant":
            return [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": parts},
                {"role": "user", "content": "go on"},
            ]
        case "mid_conversation_system":
            return [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": parts},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "go on"},
            ]
        case "user":
            return [{"role": "user", "content": [{"type": "text", "text": "hi"}, *parts]}]
    raise AssertionError(placement)


def _guard_block_as_text(block: Mapping[str, object]) -> Mapping[str, object]:
    match block:
        case {"guardContent": {"text": {"text": str() as text}}} if text.startswith(_GUARDED_PART_TEXT):
            return {"text": text}
        case _:
            return block


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("placement", ["leading_system", "assistant", "mid_conversation_system"])
async def test_guarded_text_part_maps_like_a_text_part_wrapped_in_guard_content(use_async: bool, placement: str):
    config: Final = AmazonConverseConfig()

    async def transformed(part_type: str) -> RequestObject:
        kwargs: Final = dict(
            model="us.anthropic.claude-haiku-5-5",
            messages=_conversation_with_parts(placement, part_type),
            optional_params={"guardrailConfig": {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"}},
            litellm_params={},
        )
        return await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)

    guarded: Final = await transformed("guarded_text")
    as_text: Final = await transformed("text")

    sent_blocks: Final = _sent_blocks(guarded)
    assert _GUARD_BLOCK in sent_blocks
    assert [_guard_block_as_text(block) for block in guarded.get("system", ())] == as_text.get("system", [])
    assert [
        {**message, "content": [_guard_block_as_text(block) for block in message["content"]]}
        for message in guarded["messages"]
    ] == as_text["messages"]


_GUARDRAIL_CONFIG: Final = {"guardrailConfig": {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("placement", ["leading_system", "assistant", "mid_conversation_system", "user"])
@pytest.mark.parametrize(
    ("optional_params", "drop_params", "sends_guard_content"),
    [({}, True, False), (_GUARDRAIL_CONFIG, True, True), ({}, False, True)],
    ids=["drop_params_without_guardrail", "drop_params_with_guardrail", "no_drop_params"],
)
async def test_guarded_text_part_goes_as_text_only_under_drop_params_without_a_guardrail(
    use_async: bool,
    placement: str,
    optional_params: Mapping[str, object],
    drop_params: bool,
    sends_guard_content: bool,
):
    config: Final = AmazonConverseConfig()

    async def transformed(part_type: str) -> RequestObject:
        kwargs: Final = dict(
            model="us.anthropic.claude-haiku-5-5",
            messages=_conversation_with_parts(placement, part_type),
            optional_params=dict(optional_params),
            litellm_params={"drop_params": drop_params},
        )
        return await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)

    guarded: Final = await transformed("guarded_text")
    sent_blocks: Final = _sent_blocks(guarded)
    assert (_GUARD_BLOCK in sent_blocks) is sends_guard_content
    if not sends_guard_content:
        assert guarded == await transformed("text")


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("user_part_type", "optional_params", "drop_params", "sent_block"),
    [
        ("guarded_text", _GUARDRAIL_CONFIG, False, {"guardContent": {"text": {"text": "Leaves fall"}}}),
        ("text", _GUARDRAIL_CONFIG, False, {"text": "Leaves fall"}),
        ("text", {}, True, {"text": "Leaves fall"}),
    ],
    ids=["guardrail_with_guarded_user_turn", "guardrail", "drop_params_without_guardrail"],
)
async def test_final_assistant_guarded_text_is_rstripped_because_claude_rejects_trailing_whitespace(
    use_async: bool,
    user_part_type: str,
    optional_params: Mapping[str, object],
    drop_params: bool,
    sent_block: Mapping[str, object],
):
    config: Final = AmazonConverseConfig()
    kwargs: Final = dict(
        model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[
            {"role": "user", "content": [{"type": user_part_type, "text": "Write a haiku about autumn."}]},
            {"role": "assistant", "content": [{"type": "guarded_text", "text": "Leaves fall \n"}]},
        ],
        optional_params=dict(optional_params),
        litellm_params={"drop_params": drop_params},
    )
    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )
    assert request["messages"][-1] == {"role": "assistant", "content": [sent_block]}


_LOOKUP_CALL: Final = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
_LOOKUP_TOOL: Final = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("optional_params", [{}, _GUARDRAIL_CONFIG], ids=["no_guardrail", "guardrail"])
async def test_a_final_tool_call_turn_sent_as_text_sends_its_guarded_part_as_a_text_part_would_be_sent(
    use_async: bool, optional_params: Mapping[str, object]
):
    config: Final = AmazonConverseConfig()

    async def transformed(part_type: str) -> RequestObject:
        kwargs: Final = dict(
            model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[
                {"role": "user", "content": "Look up the weather."},
                {
                    "role": "assistant",
                    "content": [{"type": part_type, "text": "Let me check.  "}],
                    "tool_calls": [_LOOKUP_CALL],
                },
            ],
            optional_params=dict(optional_params),
            litellm_params={},
        )
        return await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)

    assert await transformed("guarded_text") == await transformed("text")


def _tool_turn_conversation(placement: str, user_part_type: str) -> list[AllMessageValues]:
    guarded: Final = [{"type": "guarded_text", "text": _GUARDED_PART_TEXT}]
    question: Final = {"role": "user", "content": [{"type": user_part_type, "text": "Look up the weather."}]}
    tool_result: Final = {"role": "tool", "tool_call_id": "call_1", "content": "Sunny."}
    match placement:
        case "leading_system":
            return [
                {"role": "system", "content": guarded},
                question,
                {"role": "assistant", "content": "Checking.", "tool_calls": [_LOOKUP_CALL]},
                tool_result,
            ]
        case "assistant":
            return [question, {"role": "assistant", "content": guarded, "tool_calls": [_LOOKUP_CALL]}, tool_result]
        case "mid_conversation_system":
            return [
                question,
                {"role": "system", "content": guarded},
                {"role": "assistant", "content": "Checking.", "tool_calls": [_LOOKUP_CALL]},
                tool_result,
            ]
        case "system_after_tool_result":
            return [
                question,
                {"role": "assistant", "content": "Checking.", "tool_calls": [_LOOKUP_CALL]},
                tool_result,
                {"role": "system", "content": guarded},
            ]
        case "system_between_tool_call_and_result":
            return [
                question,
                {"role": "assistant", "content": "Checking.", "tool_calls": [_LOOKUP_CALL]},
                {"role": "system", "content": guarded},
                tool_result,
            ]
        case "system_after_assistant":
            return [question, {"role": "assistant", "content": "Checking."}, {"role": "system", "content": guarded}]
        case "system_after_function_result":
            return [
                question,
                {"role": "assistant", "content": "Checking."},
                {"role": "function", "name": "lookup", "content": "Sunny."},
                {"role": "system", "content": guarded},
            ]
        case "system_after_unanswered_tool_call":
            return [
                question,
                {"role": "assistant", "content": "Checking.", "tool_calls": [_LOOKUP_CALL]},
                {"role": "system", "content": guarded},
            ]
        case "assistant_after_unanswered_tool_call":
            return [
                question,
                {"role": "assistant", "content": "Checking.", "tool_calls": [_LOOKUP_CALL]},
                {"role": "assistant", "content": guarded},
            ]
    raise AssertionError(placement)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("placement", "user_part_type", "keeps_guard_content"),
    [
        ("assistant", "text", False),
        ("mid_conversation_system", "text", False),
        ("assistant", "guarded_text", True),
        ("mid_conversation_system", "guarded_text", True),
        ("leading_system", "text", True),
        ("system_after_tool_result", "text", False),
        ("system_between_tool_call_and_result", "text", False),
        ("system_after_assistant", "text", False),
        ("system_after_tool_result", "guarded_text", True),
    ],
)
async def test_guarded_part_outside_user_turns_keeps_the_full_input_check_when_no_user_turn_is_guarded(
    use_async: bool, placement: str, user_part_type: str, keeps_guard_content: bool
):
    config: Final = AmazonConverseConfig()
    kwargs: Final = dict(
        model="us.anthropic.claude-haiku-5-5",
        messages=_tool_turn_conversation(placement, user_part_type),
        optional_params={**_GUARDRAIL_CONFIG, "tools": [_LOOKUP_TOOL]},
        litellm_params={},
    )
    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )
    sent_blocks: Final = _sent_blocks(request)
    message_blocks: Final = _sent_blocks(request, include_system=False)
    assert (_GUARD_BLOCK in sent_blocks) is keeps_guard_content
    assert ({"text": _GUARDED_PART_TEXT} in sent_blocks) is not keeps_guard_content
    assert keeps_guard_content or not any("guardContent" in block for block in message_blocks)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "placement",
    [
        "mid_conversation_system",
        "system_after_tool_result",
        "system_between_tool_call_and_result",
        "system_after_function_result",
    ],
)
async def test_guarded_part_outside_user_turns_keeps_the_full_input_check_with_tool_history_without_tools(
    use_async: bool, placement: str
):
    config: Final = AmazonConverseConfig()
    kwargs: Final = dict(
        model="us.anthropic.claude-haiku-5-5",
        messages=_tool_turn_conversation(placement, "text"),
        optional_params=dict(_GUARDRAIL_CONFIG),
        litellm_params={},
    )
    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )
    message_blocks: Final = _sent_blocks(request, include_system=False)
    assert not any("guardContent" in block for block in message_blocks)
    assert {"text": _GUARDED_PART_TEXT} in message_blocks


_BLOCKED_QUESTION: Final = "Tell me about hexblade in one sentence."
_REPLY_RULE: Final = "Reply with only the word OK."


def _conversation_ending_in(shape: str) -> list[AllMessageValues]:
    question: Final = {"role": "user", "content": _BLOCKED_QUESTION}
    reply_rule: Final = {"role": "system", "content": [{"type": "text", "text": _REPLY_RULE}]}
    match shape:
        case "system_after_assistant":
            return [question, {"role": "assistant", "content": "Sure."}, reply_rule]
        case "system_after_tool_result":
            return [*_conversation_ending_in("tool_result"), reply_rule]
        case "tool_result":
            return [
                question,
                {"role": "assistant", "content": "Checking.", "tool_calls": [_LOOKUP_CALL]},
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny."},
            ]
        case "tool_result_after_guarded_question":
            return [
                {"role": "user", "content": [{"type": "guarded_text", "text": _BLOCKED_QUESTION}]},
                *_conversation_ending_in("tool_result")[1:],
            ]
        case "tool_result_right_after_a_plain_question_beside_a_guarded_one":
            return [
                {"role": "user", "content": [{"type": "guarded_text", "text": _GUARDED_PART_TEXT}]},
                question,
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny."},
            ]
        case "guarded_tool_call_after_guarded_question":
            guarded_call: Final = [{"type": "guarded_text", "text": _GUARDED_PART_TEXT}]
            return [
                {"role": "user", "content": [{"type": "guarded_text", "text": _BLOCKED_QUESTION}]},
                {"role": "assistant", "content": guarded_call, "tool_calls": [_LOOKUP_CALL]},
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny."},
            ]
        case "system_after_assistant_after_guarded_question":
            return [
                {"role": "user", "content": [{"type": "guarded_text", "text": _BLOCKED_QUESTION}]},
                *_conversation_ending_in("system_after_assistant")[1:],
            ]
        case "system_after_tool_result_after_guarded_question":
            return [
                {"role": "user", "content": [{"type": "guarded_text", "text": _BLOCKED_QUESTION}]},
                *_conversation_ending_in("system_after_tool_result")[1:],
            ]
        case "system_after_guarded_assistant":
            guarded_answer: Final = [{"type": "guarded_text", "text": _GUARDED_PART_TEXT}]
            return [question, {"role": "assistant", "content": guarded_answer}, reply_rule]
        case "user_turn":
            return [question, {"role": "assistant", "content": "Sure."}, {"role": "user", "content": _REPLY_RULE}]
        case "system_after_user_turn":
            return [
                question,
                {"role": "assistant", "content": "Sure."},
                {"role": "user", "content": "Be brief."},
                reply_rule,
            ]
    raise AssertionError(shape)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("shape", "guarded_texts"),
    [
        ("system_after_assistant", ()),
        ("system_after_tool_result", ()),
        ("system_after_guarded_assistant", ()),
        (
            "system_after_assistant_after_guarded_question",
            (_BLOCKED_QUESTION, f"\n\n{CONVERTED_SYSTEM_NOTE}\n\n", f"{_REPLY_RULE}\n\n"),
        ),
        (
            "system_after_tool_result_after_guarded_question",
            (_BLOCKED_QUESTION, f"\n\n{CONVERTED_SYSTEM_NOTE}\n\n", f"{_REPLY_RULE}\n\n"),
        ),
        ("user_turn", (_REPLY_RULE,)),
        ("system_after_user_turn", ("Be brief.", f"\n\n{CONVERTED_SYSTEM_NOTE}\n\n", f"{_REPLY_RULE}\n\n")),
    ],
)
async def test_trailing_guard_wrap_never_shrinks_the_input_check_to_a_converted_system_turn(
    use_async: bool, shape: str, guarded_texts: tuple[str, ...]
):
    config: Final = AmazonConverseConfig()
    kwargs: Final = dict(
        model="us.anthropic.claude-haiku-5-5",
        messages=_conversation_ending_in(shape),
        optional_params={**_GUARDRAIL_CONFIG, "tools": [_LOOKUP_TOOL]},
        litellm_params={},
    )
    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )
    message_blocks: Final = chain.from_iterable(message["content"] for message in request["messages"])
    sent_guarded_texts: Final = tuple(
        block["guardContent"]["text"]["text"] for block in message_blocks if "guardContent" in block
    )
    assert sent_guarded_texts == guarded_texts


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("shape", "guarded_texts"),
    [
        ("tool_result", ()),
        ("system_after_tool_result", ()),
        ("tool_result_after_guarded_question", (_BLOCKED_QUESTION, "[tool result for call_1: Sunny.]")),
        (
            "guarded_tool_call_after_guarded_question",
            (_BLOCKED_QUESTION, _GUARDED_PART_TEXT, "[tool result for call_1: Sunny.]"),
        ),
        (
            "tool_result_right_after_a_plain_question_beside_a_guarded_one",
            (_GUARDED_PART_TEXT, _BLOCKED_QUESTION, "[tool result for call_1: Sunny.]"),
        ),
    ],
)
async def test_tool_history_without_tools_guards_its_tool_results_only_alongside_user_input(
    use_async: bool, shape: str, guarded_texts: tuple[str, ...]
):
    config: Final = AmazonConverseConfig()
    kwargs: Final = dict(
        model="us.anthropic.claude-haiku-5-5",
        messages=_conversation_ending_in(shape),
        optional_params=dict(_GUARDRAIL_CONFIG),
        litellm_params={},
    )
    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )
    message_blocks: Final = tuple(chain.from_iterable(message["content"] for message in request["messages"]))
    sent_guarded_texts: Final = tuple(
        block["guardContent"]["text"]["text"] for block in message_blocks if "guardContent" in block
    )
    assert sent_guarded_texts == guarded_texts
    assert any(_BLOCKED_QUESTION in block.get("text", "") for block in message_blocks) is not bool(guarded_texts)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("placement", ["system_after_unanswered_tool_call", "assistant_after_unanswered_tool_call"])
async def test_guarded_part_after_an_unanswered_tool_call_without_tools_keeps_the_full_input_check(
    use_async: bool, placement: str
):
    config: Final = AmazonConverseConfig()
    kwargs: Final = dict(
        model="us.anthropic.claude-haiku-5-5",
        messages=_tool_turn_conversation(placement, "text"),
        optional_params=dict(_GUARDRAIL_CONFIG),
        litellm_params={},
    )
    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )
    sent_blocks: Final = tuple(
        chain(request.get("system", ()), chain.from_iterable(message["content"] for message in request["messages"]))
    )
    assert not any("guardContent" in block for block in sent_blocks)
    assert any(_GUARDED_PART_TEXT in block.get("text", "") for block in sent_blocks)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "system_content",
    ["Be brief.", [{"type": "text", "text": "Be brief."}], "", [{"type": "text", "text": ""}]],
    ids=["string", "text_part", "empty_string", "empty_text_part"],
)
async def test_a_trailing_system_turn_sends_a_guarded_assistant_part_as_text(use_async: bool, system_content: object):
    config: Final = AmazonConverseConfig()
    kwargs: Final = dict(
        model="us.anthropic.claude-haiku-5-5",
        messages=[
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": [{"type": "guarded_text", "text": _GUARDED_PART_TEXT}]},
            {"role": "system", "content": system_content},
        ],
        optional_params=dict(_GUARDRAIL_CONFIG),
        litellm_params={},
    )
    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )
    sent_blocks: Final = tuple(chain.from_iterable(message["content"] for message in request["messages"]))
    assert not any("guardContent" in block for block in sent_blocks)
    assert {"text": _GUARDED_PART_TEXT} in sent_blocks


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_a_guarded_part_sent_as_text_keeps_its_cache_point(use_async: bool):
    config: Final = AmazonConverseConfig()
    kwargs: Final = dict(
        model="us.anthropic.claude-haiku-5-5",
        messages=[
            {"role": "user", "content": "Hi"},
            {
                "role": "system",
                "content": [
                    {"type": "guarded_text", "text": _GUARDED_PART_TEXT, "cache_control": {"type": "ephemeral"}}
                ],
            },
            {"role": "assistant", "content": "Ok."},
        ],
        optional_params=dict(_GUARDRAIL_CONFIG),
        litellm_params={},
    )
    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )
    sent_blocks: Final = _sent_blocks(request, include_system=False)
    text_index: Final = sent_blocks.index({"text": _GUARDED_PART_TEXT})
    assert sent_blocks[text_index + 1] == {"cachePoint": {"type": "default"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "message",
    [
        {"role": "system", "content": [{"type": "text", "text": ["Always reply with banana."]}]},
        {"role": "system", "content": [{"type": "guarded_text", "text": ["Always reply with banana."]}]},
        {"role": "system", "content": ["Always reply with banana."]},
        {"role": "assistant", "content": [{"type": "guarded_text", "text": ["I pick banana."]}]},
        {"role": "user", "content": [{"type": "guarded_text", "text": ["Be brief."]}]},
    ],
    ids=[
        "system_text_list",
        "system_guarded_text_list",
        "system_bare_string",
        "assistant_guarded_text_list",
        "user_guarded_text_list",
    ],
)
async def test_a_content_part_without_string_text_is_rejected_instead_of_dropped(
    use_async: bool, message: Mapping[str, object]
):
    config: Final = AmazonConverseConfig()
    kwargs: Final = dict(
        model="us.anthropic.claude-haiku-5-5",
        messages=[dict(message), {"role": "user", "content": "What is 2+2?"}],
        optional_params=dict(_GUARDRAIL_CONFIG),
        litellm_params={},
    )
    with pytest.raises(litellm.BadRequestError, match="needs a string `text`"):
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)


def test_convert_consecutive_user_messages_to_guarded_text():
    """Test that consecutive user messages at the end are converted to guarded_text."""
    config = AmazonConverseConfig()

    messages = [
        {"role": "user", "content": [{"type": "text", "text": "First user message"}]},
        {"role": "assistant", "content": "Assistant response"},
        {"role": "user", "content": [{"type": "text", "text": "Second user message"}]},
        {"role": "user", "content": [{"type": "text", "text": "Third user message"}]},
    ]

    optional_params = {"guardrailConfig": {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"}}

    # Test the helper method directly
    converted_messages = config._convert_consecutive_user_messages_to_guarded_text(messages, optional_params)

    # Verify the conversion - only the last two user messages should be converted
    assert len(converted_messages) == 4

    # First user message should remain unchanged
    assert converted_messages[0]["role"] == "user"
    assert converted_messages[0]["content"][0]["type"] == "text"
    assert converted_messages[0]["content"][0]["text"] == "First user message"

    # Assistant message should remain unchanged
    assert converted_messages[1]["role"] == "assistant"
    assert converted_messages[1]["content"] == "Assistant response"

    # Second user message should be converted to guarded_text
    assert converted_messages[2]["role"] == "user"
    assert converted_messages[2]["content"][0]["type"] == "guarded_text"
    assert converted_messages[2]["content"][0]["text"] == "Second user message"

    # Third user message should be converted to guarded_text
    assert converted_messages[3]["role"] == "user"
    assert converted_messages[3]["content"][0]["type"] == "guarded_text"
    assert converted_messages[3]["content"][0]["text"] == "Third user message"


def test_convert_all_user_messages_when_all_consecutive():
    """Test that all user messages are converted when they are all consecutive at the end."""
    config = AmazonConverseConfig()

    messages = [
        {"role": "user", "content": [{"type": "text", "text": "First user message"}]},
        {"role": "user", "content": [{"type": "text", "text": "Second user message"}]},
        {"role": "user", "content": [{"type": "text", "text": "Third user message"}]},
    ]

    optional_params = {"guardrailConfig": {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"}}

    # Test the helper method directly
    converted_messages = config._convert_consecutive_user_messages_to_guarded_text(messages, optional_params)

    # Verify all three user messages are converted
    assert len(converted_messages) == 3

    for i in range(3):
        assert converted_messages[i]["role"] == "user"
        assert converted_messages[i]["content"][0]["type"] == "guarded_text"

    assert converted_messages[0]["content"][0]["text"] == "First user message"
    assert converted_messages[1]["content"][0]["text"] == "Second user message"
    assert converted_messages[2]["content"][0]["text"] == "Third user message"


def test_convert_consecutive_user_messages_with_string_content():
    """Test that consecutive user messages with string content are converted to guarded_text."""
    config = AmazonConverseConfig()

    messages = [
        {"role": "assistant", "content": "Assistant response"},
        {"role": "user", "content": "First user message"},
        {"role": "user", "content": "Second user message"},
    ]

    optional_params = {"guardrailConfig": {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"}}

    # Test the helper method directly
    converted_messages = config._convert_consecutive_user_messages_to_guarded_text(messages, optional_params)

    # Verify the conversion
    assert len(converted_messages) == 3

    # Assistant message should remain unchanged
    assert converted_messages[0]["role"] == "assistant"
    assert converted_messages[0]["content"] == "Assistant response"

    # Both user messages should be converted to guarded_text
    assert converted_messages[1]["role"] == "user"
    assert len(converted_messages[1]["content"]) == 1
    assert converted_messages[1]["content"][0]["type"] == "guarded_text"
    assert converted_messages[1]["content"][0]["text"] == "First user message"

    assert converted_messages[2]["role"] == "user"
    assert len(converted_messages[2]["content"]) == 1
    assert converted_messages[2]["content"][0]["type"] == "guarded_text"
    assert converted_messages[2]["content"][0]["text"] == "Second user message"


def test_skip_consecutive_user_messages_with_existing_guarded_text():
    """Test that consecutive user messages with existing guarded_text are skipped."""
    config = AmazonConverseConfig()

    messages = [
        {
            "role": "user",
            "content": [{"type": "guarded_text", "text": "Already guarded"}],
        },
        {"role": "user", "content": [{"type": "text", "text": "Should be converted"}]},
    ]

    optional_params = {"guardrailConfig": {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "1"}}

    # Test the helper method directly
    converted_messages = config._convert_consecutive_user_messages_to_guarded_text(messages, optional_params)

    # Verify the conversion
    assert len(converted_messages) == 2

    # First message should remain unchanged (already has guarded_text)
    assert converted_messages[0]["role"] == "user"
    assert converted_messages[0]["content"][0]["type"] == "guarded_text"
    assert converted_messages[0]["content"][0]["text"] == "Already guarded"

    # Second message should be converted
    assert converted_messages[1]["role"] == "user"
    assert converted_messages[1]["content"][0]["type"] == "guarded_text"
    assert converted_messages[1]["content"][0]["text"] == "Should be converted"


def test_request_metadata_parameter_support():
    """Test that requestMetadata is in supported parameters."""
    config = AmazonConverseConfig()
    supported_params = config.get_supported_openai_params(
        model="bedrock/converse/us.anthropic.claude-sonnet-4-20250514-v1:0"
    )
    assert "requestMetadata" in supported_params


def test_request_metadata_transformation():
    """Test that requestMetadata is properly transformed to top-level field."""
    config = AmazonConverseConfig()

    request_metadata = {
        "cost_center": "engineering",
        "user_id": "user123",
        "session_id": "sess_abc123",
    }

    messages = [
        {"role": "user", "content": "Hello!"},
    ]

    # Transform request with requestMetadata
    request_data = config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"requestMetadata": request_metadata},
        litellm_params={},
        headers={},
    )

    # Verify that requestMetadata appears as top-level field
    assert "requestMetadata" in request_data
    assert request_data["requestMetadata"] == request_metadata


def test_request_metadata_validation():
    """Test validation of requestMetadata constraints."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Hello!"}]

    # Test valid metadata
    valid_metadata = {
        "cost_center": "engineering",
        "user_id": "user123",
    }

    # Should not raise exception
    config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"requestMetadata": valid_metadata},
        litellm_params={},
        headers={},
    )

    # Test too many items (max 16)
    too_many_items = {f"key_{i}": f"value_{i}" for i in range(17)}

    with pytest.raises(Exception, match="maximum of 16 items") as exc_info:
        config._transform_request(
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=messages,
            optional_params={"requestMetadata": too_many_items},
            litellm_params={},
            headers={},
        )
    e = exc_info.value
    assert "maximum of 16 items" in str(e).lower()


def test_request_metadata_key_constraints():
    """Test key constraint validation."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Hello!"}]

    # Test key too long (max 256 characters)
    long_key = "a" * 257
    invalid_metadata = {long_key: "value"}

    with pytest.raises(Exception, match=r"(?i)key length|256 characters"):
        config._transform_request(
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=messages,
            optional_params={"requestMetadata": invalid_metadata},
            litellm_params={},
            headers={},
        )

    # Test empty key
    invalid_metadata = {"": "value"}

    with pytest.raises(Exception, match=r"key '' must be 1-256 characters"):
        config._transform_request(
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=messages,
            optional_params={"requestMetadata": invalid_metadata},
            litellm_params={},
            headers={},
        )


def test_request_metadata_value_constraints():
    """Test value constraint validation."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Hello!"}]

    # Test value too long (max 256 characters)
    long_value = "a" * 257
    invalid_metadata = {"key": long_value}

    with pytest.raises(Exception, match=r"(?i)value length|256 characters"):
        config._transform_request(
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=messages,
            optional_params={"requestMetadata": invalid_metadata},
            litellm_params={},
            headers={},
        )

    # Test empty value (should be allowed)
    valid_metadata = {"key": ""}

    # Should not raise exception
    config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"requestMetadata": valid_metadata},
        litellm_params={},
        headers={},
    )


@pytest.mark.parametrize("metadata", [{"ticket": "a\u00a0b"}, {"a\u2003b": "ticket"}])
def test_request_metadata_rejects_whitespace_outside_ascii(metadata):
    with pytest.raises(litellm.exceptions.BadRequestError, match=r"must be [01]-256 characters of"):
        AmazonConverseConfig()._transform_request(
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "Hello!"}],
            optional_params={"requestMetadata": metadata},
            litellm_params={},
            headers={},
        )


def test_request_metadata_character_pattern():
    """Test character pattern validation for keys and values."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Hello!"}]

    # Test valid characters
    valid_metadata = {
        "cost-center_2024": "engineering@team#1",
        "user:id": "$100.00",
        "session+token": "/path/to=resource",
    }

    # Should not raise exception
    config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"requestMetadata": valid_metadata},
        litellm_params={},
        headers={},
    )


def test_request_metadata_with_other_params():
    """Test that requestMetadata works alongside other parameters."""
    config = AmazonConverseConfig()

    request_metadata = {"experiment": "test_A", "user_type": "premium"}

    messages = [
        {"role": "user", "content": "What's the weather?"},
    ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            },
        }
    ]

    # Transform request with multiple parameters including request_metadata
    request_data = config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={
            "requestMetadata": request_metadata,
            "tools": tools,
            "max_tokens": 100,
            "temperature": 0.7,
        },
        litellm_params={},
        headers={},
    )

    # Verify requestMetadata is at top level
    assert "requestMetadata" in request_data
    assert request_data["requestMetadata"] == request_metadata

    # Verify other parameters are also processed correctly
    assert "toolConfig" in request_data
    assert "inferenceConfig" in request_data
    assert request_data["inferenceConfig"]["temperature"] == 0.7


def test_request_metadata_empty():
    """Test handling of empty requestMetadata."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Hello!"}]

    # Empty dict should be allowed
    request_data = config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={"requestMetadata": {}},
        litellm_params={},
        headers={},
    )

    assert "requestMetadata" in request_data
    assert request_data["requestMetadata"] == {}


def test_request_metadata_not_provided():
    """Test that requestMetadata is not included when not provided."""
    config = AmazonConverseConfig()

    messages = [{"role": "user", "content": "Hello!"}]

    # No requestMetadata provided
    request_data = config._transform_request(
        model="anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    # requestMetadata should not be in the request
    assert "requestMetadata" not in request_data


def test_empty_assistant_message_handling():
    """
    Test that empty assistant messages are handled correctly by replacing
    empty or whitespace-only content with a placeholder to prevent AWS Bedrock
    Converse API 400 Bad Request errors.
    """
    # Import the litellm module that factory.py uses to ensure we patch the correct reference
    import litellm.litellm_core_utils.prompt_templates.factory as factory_module
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    # Test case 1: Empty string content - test with modify_params=True to prevent merging
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": ""},  # Empty content
        {"role": "user", "content": "How are you?"},
    ]

    # Use patch to ensure we modify the litellm reference that factory.py actually uses
    # This avoids issues with module reloading during parallel test execution
    with patch.object(factory_module.litellm, "modify_params", True):
        result = _bedrock_converse_messages_pt(
            messages=messages,
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            llm_provider="bedrock_converse",
        )

        # Should have 3 messages: user, assistant (with placeholder), user
        assert len(result) == 3
        assert result[0]["role"] == "user"
        assert result[1]["role"] == "assistant"
        assert result[2]["role"] == "user"

        # Assistant message should have placeholder text instead of empty content
        # When modify_params=True, empty assistant messages get replaced with DEFAULT_ASSISTANT_CONTINUE_MESSAGE
        assert len(result[1]["content"]) == 1
        assert result[1]["content"][0]["text"] == "Please continue."

        # Test case 2: Whitespace-only content
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "   "},  # Whitespace-only content
            {"role": "user", "content": "How are you?"},
        ]

        result = _bedrock_converse_messages_pt(
            messages=messages,
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            llm_provider="bedrock_converse",
        )

        # Assistant message should have placeholder text instead of whitespace
        assert len(result[1]["content"]) == 1
        assert result[1]["content"][0]["text"] == "Please continue."

        # Test case 3: Empty list content
        messages = [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": ""}],
            },  # Empty text in list
            {"role": "user", "content": "How are you?"},
        ]

        result = _bedrock_converse_messages_pt(
            messages=messages,
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            llm_provider="bedrock_converse",
        )

        # Assistant message should have placeholder text instead of empty text
        assert len(result[1]["content"]) == 1
        assert result[1]["content"][0]["text"] == "Please continue."

        # Test case 4: Normal content should not be affected
        messages = [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "I'm doing well, thank you!",
            },  # Normal content
            {"role": "user", "content": "How are you?"},
        ]

        result = _bedrock_converse_messages_pt(
            messages=messages,
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            llm_provider="bedrock_converse",
        )

        # Assistant message should keep original content
        assert len(result[1]["content"]) == 1
        assert result[1]["content"][0]["text"] == "I'm doing well, thank you!"


def test_bedrock_converse_trailing_prefix_assistant_skips_user_continue():
    """Assistant prefill (prefix: true) must not inject a dummy user 'Please continue.' turn."""
    import litellm.litellm_core_utils.prompt_templates.factory as factory_module
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    messages = [
        {"role": "user", "content": "Hello, how are you?"},
        {
            "role": "assistant",
            "content": "Good as",
            "prefix": True,
        },
    ]

    with patch.object(factory_module.litellm, "modify_params", True):
        result = _bedrock_converse_messages_pt(
            messages=list(messages),
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            llm_provider="bedrock_converse",
        )

    assert len(result) == 2
    assert result[0]["role"] == "user"
    assert result[1]["role"] == "assistant"
    assert result[1]["content"][0]["text"] == "Good as"


def test_bedrock_converse_leading_prefix_assistant_skips_user_continue():
    """Leading assistant with prefix: true should not prepend dummy user."""
    import litellm.litellm_core_utils.prompt_templates.factory as factory_module
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    messages = [
        {"role": "assistant", "content": "Partial", "prefix": True},
        {"role": "user", "content": "Go on"},
    ]

    with patch.object(factory_module.litellm, "modify_params", True):
        result = _bedrock_converse_messages_pt(
            messages=list(messages),
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            llm_provider="bedrock_converse",
        )

    assert len(result) == 2
    assert result[0]["role"] == "assistant"
    assert result[0]["content"][0]["text"] == "Partial"
    assert result[1]["role"] == "user"


def test_is_nova_2_model():
    """Test the _is_nova_2_model() method for detecting Nova 2 models."""
    config = AmazonConverseConfig()

    # Test with amazon.nova-2-lite-v1:0
    assert config._is_nova_2_model("amazon.nova-2-lite-v1:0") is True

    # Test with regional variants
    assert config._is_nova_2_model("us.amazon.nova-2-lite-v1:0") is True
    assert config._is_nova_2_model("eu.amazon.nova-2-lite-v1:0") is True
    assert config._is_nova_2_model("apac.amazon.nova-2-lite-v1:0") is True

    # Test with other Nova 2 variants (pro, micro)
    assert config._is_nova_2_model("amazon.nova-pro-1-5-v1:0") is False
    assert config._is_nova_2_model("amazon.nova-micro-1-5-v1:0") is False
    assert config._is_nova_2_model("us.amazon.nova-pro-1-5-v1:0") is False
    assert config._is_nova_2_model("eu.amazon.nova-micro-1-5-v1:0") is False

    # Test with non-Nova-1.5 lite models (should return False)
    assert config._is_nova_2_model("amazon.nova-lite-v1:0") is False
    assert config._is_nova_2_model("amazon.nova-pro-v1:0") is False
    assert config._is_nova_2_model("amazon.nova-micro-v1:0") is False

    # Test with Nova v1:0 models (should return False)
    assert config._is_nova_2_model("us.amazon.nova-lite-v1:0") is False
    assert config._is_nova_2_model("eu.amazon.nova-pro-v1:0") is False

    # Test with completely different models (should return False)
    assert config._is_nova_2_model("anthropic.claude-haiku-4-5-20251001-v1:0") is False
    assert config._is_nova_2_model("meta.llama3-70b-instruct-v1:0") is False
    assert config._is_nova_2_model("mistral.mistral-7b-instruct-v0:2") is False


def test_thinking_with_max_completion_tokens():
    """Test that thinking respects max_completion_tokens parameter."""
    config = AmazonConverseConfig()

    # Test case 1: max_completion_tokens is specified - should NOT set maxTokens automatically
    non_default_params_with_max_completion = {
        "thinking": {"type": "enabled", "budget_tokens": 5000},
        "max_completion_tokens": 10000,
    }
    optional_params = {}

    result = config.map_openai_params(
        non_default_params=non_default_params_with_max_completion,
        optional_params=optional_params,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        drop_params=False,
    )

    # Should have maxTokens set to max_completion_tokens value
    assert "maxTokens" in result
    assert result["maxTokens"] == 10000
    # Should have thinking config
    assert "thinking" in result
    assert result["thinking"]["type"] == "enabled"
    assert result["thinking"]["budget_tokens"] == 5000

    # Test case 2: max_tokens is specified - should NOT set maxTokens automatically
    non_default_params_with_max_tokens = {
        "thinking": {"type": "enabled", "budget_tokens": 5000},
        "max_tokens": 8000,
    }
    optional_params = {}

    result = config.map_openai_params(
        non_default_params=non_default_params_with_max_tokens,
        optional_params=optional_params,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        drop_params=False,
    )

    # Should have maxTokens set to max_tokens value
    assert "maxTokens" in result
    assert result["maxTokens"] == 8000
    # Should have thinking config
    assert "thinking" in result
    assert result["thinking"]["type"] == "enabled"
    assert result["thinking"]["budget_tokens"] == 5000

    # Test case 3: Neither max_tokens nor max_completion_tokens specified - should set maxTokens automatically
    from litellm.constants import DEFAULT_MAX_TOKENS

    non_default_params_without_max = {
        "thinking": {"type": "enabled", "budget_tokens": 5000},
    }
    optional_params = {}

    result = config.map_openai_params(
        non_default_params=non_default_params_without_max,
        optional_params=optional_params,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        drop_params=False,
    )

    # Should have maxTokens set to budget_tokens + DEFAULT_MAX_TOKENS
    assert "maxTokens" in result
    assert result["maxTokens"] == 5000 + DEFAULT_MAX_TOKENS
    # Should have thinking config
    assert "thinking" in result
    assert result["thinking"]["type"] == "enabled"
    assert result["thinking"]["budget_tokens"] == 5000


def test_anthropic_messages_converse_thinking_budget_is_preserved_in_request_body():
    model = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    config = AmazonConverseConfig()
    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {"type": "enabled", "budget_tokens": 1025},
            "max_tokens": 1026,
        },
        optional_params={},
        model=model,
        drop_params=False,
    )
    request = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "What is 2+2?"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request["additionalModelRequestFields"]["thinking"] == {
        "type": "enabled",
        "budget_tokens": 1025,
    }


_SEARCH_TOOL_CALL: Final = {"id": "call_123", "type": "function", "function": {"name": "search", "arguments": "{}"}}

_TOOL_TURN_WITHOUT_THINKING_BLOCKS: Final = (
    {"role": "user", "content": "Search for weather"},
    {"role": "assistant", "content": "", "tool_calls": [_SEARCH_TOOL_CALL]},
    {"role": "tool", "content": "Weather is sunny", "tool_call_id": "call_123"},
)

_TOOL_TURN_WITH_THINKING_BLOCKS: Final = (
    {"role": "user", "content": "Search for weather"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [_SEARCH_TOOL_CALL],
        "thinking_blocks": [{"type": "thinking", "thinking": "Let me search", "signature": "sig"}],
    },
    {"role": "tool", "content": "Weather is sunny", "tool_call_id": "call_123"},
)

_ENABLED_THINKING: Final = {"type": "enabled", "budget_tokens": 1024}
_ADAPTIVE_THINKING: Final = {"type": "adaptive"}


@pytest.mark.parametrize(
    ("thinking", "messages", "modify_params", "expect_thinking_sent"),
    [
        (_ENABLED_THINKING, _TOOL_TURN_WITHOUT_THINKING_BLOCKS, True, False),
        (_ADAPTIVE_THINKING, _TOOL_TURN_WITHOUT_THINKING_BLOCKS, True, True),
        (_ENABLED_THINKING, _TOOL_TURN_WITH_THINKING_BLOCKS, True, True),
        (_ENABLED_THINKING, _TOOL_TURN_WITHOUT_THINKING_BLOCKS, False, True),
    ],
)
def test_drop_thinking_param_when_thinking_blocks_missing(
    monkeypatch: pytest.MonkeyPatch,
    thinking: Mapping[str, object],
    messages: tuple[AllMessageValues, ...],
    modify_params: bool,
    expect_thinking_sent: bool,
):
    monkeypatch.setattr(litellm, "modify_params", modify_params)

    request: Final = AmazonConverseConfig()._transform_request(
        model="us.anthropic.claude-sonnet-4-6",
        messages=list(messages),
        optional_params={
            "thinking": dict(thinking),
            "tools": [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}],
        },
        litellm_params={},
        headers={},
    )

    sent_thinking: Final = request.get("additionalModelRequestFields", {}).get("thinking")
    assert sent_thinking == (thinking if expect_thinking_sent else None)


def test_create_output_config_for_response_format():
    """Test outputConfig dict creation from JSON schema."""
    config = AmazonConverseConfig()

    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
        "required": ["name", "age"],
    }

    output_config = config._create_output_config_for_response_format(
        json_schema=schema,
        name="PersonInfo",
        description="A person's info",
    )

    assert "textFormat" in output_config
    text_format = output_config["textFormat"]
    assert text_format["type"] == "json_schema"
    assert "structure" in text_format

    json_schema_def = text_format["structure"]["jsonSchema"]
    assert json_schema_def["name"] == "PersonInfo"
    assert json_schema_def["description"] == "A person's info"
    # schema field must be a JSON string, not a dict
    assert isinstance(json_schema_def["schema"], str)
    parsed_schema = json.loads(json_schema_def["schema"])
    # additionalProperties: false is injected by normalization
    expected = {**schema, "additionalProperties": False}
    assert parsed_schema == expected


def test_translate_response_format_native_output_config(monkeypatch):
    """For supported models, _translate_response_format_param should produce outputConfig."""
    old_env = os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP")
    old_cost = litellm.model_cost
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")
    try:
        config = AmazonConverseConfig()

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "WeatherResult",
                "description": "Weather info",
                "schema": {
                    "type": "object",
                    "properties": {
                        "temp": {"type": "number"},
                    },
                    "required": ["temp"],
                },
            },
        }

        optional_params: dict = {}
        result = config._translate_response_format_param(
            value=response_format,
            model="anthropic.claude-sonnet-4-5-20250929-v1:0",
            optional_params=optional_params,
            non_default_params={"response_format": response_format},
        )

        # Should have outputConfig, NOT tools
        assert "outputConfig" in result
        assert "tools" not in result
        assert "tool_choice" not in result
        assert result["json_mode"] is True
        # No fake_stream for native approach
        assert "fake_stream" not in result

        # Verify the schema content (additionalProperties: false is added by normalization)
        schema_str = result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"]
        parsed_schema = json.loads(schema_str)
        expected_schema = {
            **response_format["json_schema"]["schema"],
            "additionalProperties": False,
        }
        assert parsed_schema == expected_schema
        assert result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["name"] == "WeatherResult"
    finally:
        litellm.model_cost = old_cost
        if old_env is None:
            os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
        else:
            monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", old_env)


CAPITAL_JSON_SCHEMA: Final = {
    "name": "capital",
    "schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
        "required": ["city", "country"],
        "additionalProperties": False,
    },
}


CAPITAL_RESPONSE_FORMAT: Final = {"type": "json_schema", "json_schema": CAPITAL_JSON_SCHEMA}


ADAPTIVE_THINKING: Final = {"type": "adaptive"}


def _converse_request_for_json_schema(
    model: str,
    stream: bool,
    thinking_params: Mapping[str, object] | None = None,
    model_info: Mapping[str, object] | None = None,
) -> tuple[Mapping[str, object], RequestObject]:
    config = AmazonConverseConfig()
    optional_params = config.map_openai_params(
        non_default_params={"response_format": CAPITAL_RESPONSE_FORMAT, "stream": stream, **(thinking_params or {})},
        optional_params={},
        model=model,
        drop_params=False,
        model_info=model_info,
    )
    request = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        optional_params=optional_params,
        litellm_params={} if model_info is None else {"model_info": model_info},
        headers={},
    )
    return optional_params, request


@pytest.mark.parametrize(
    ("native_profile", "tool_profile"),
    [
        ("us.anthropic.claude-opus-4-8", "anthropic.claude-opus-4-8"),
        ("global.anthropic.claude-opus-4-7", "us.anthropic.claude-opus-4-7"),
        ("anthropic.claude-opus-4-8", "us-gov.anthropic.claude-opus-4-8"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_json_schema_shape_follows_each_inference_profile_own_native_output_flag(
    set_native_structured_output, native_profile, tool_profile, stream
):
    set_native_structured_output(native_profile, "bedrock")
    set_native_structured_output(tool_profile, None)

    thinking_params: Final = {"thinking": ADAPTIVE_THINKING}
    native_params, native_request = _converse_request_for_json_schema(native_profile, stream, thinking_params)
    tool_params, tool_request = _converse_request_for_json_schema(tool_profile, stream, thinking_params)

    assert native_request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["name"] == "capital"
    assert "toolConfig" not in native_request
    assert "fake_stream" not in native_params
    assert "outputConfig" not in tool_request
    assert [tool["toolSpec"]["name"] for tool in tool_request["toolConfig"]["tools"]] == ["json_tool_call"]
    assert "toolChoice" not in tool_request["toolConfig"]
    assert tool_params.get("fake_stream", False) is stream


_CALLER_TEXT: Final = {"verbosity": "low", "format": {"type": "json_schema", "strict": False}}
_SetNativeStructuredOutput: TypeAlias = Callable[[str, Literal["legacy", "bedrock", "default"] | None], None]


def _gpt_params_from_response_format(model: str) -> Mapping[str, object]:
    return AmazonConverseConfig().map_openai_params(
        non_default_params={"response_format": CAPITAL_RESPONSE_FORMAT},
        optional_params={},
        model=model,
        drop_params=False,
    )


def _gpt_params_from_caller_output_config(model: str) -> Mapping[str, object]:
    return {
        "outputConfig": AmazonConverseConfig()._create_output_config_for_response_format(
            json_schema=CAPITAL_JSON_SCHEMA["schema"], name="capital"
        )
    }


@pytest.mark.parametrize("native_params", [_gpt_params_from_response_format, _gpt_params_from_caller_output_config])
def test_openai_gpt_native_json_schema_sets_text_format_strict(
    set_native_structured_output: _SetNativeStructuredOutput,
    native_params: Callable[[str], Mapping[str, object]],
) -> None:
    model: Final = "global.openai.gpt-6-luna"
    set_native_structured_output(model, "legacy")

    request: Final = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        optional_params={**native_params(model), "text": _CALLER_TEXT},
        litellm_params={},
        headers={},
    )

    assert request["outputConfig"]["textFormat"]["type"] == "json_schema"
    assert request["additionalModelRequestFields"]["text"] == {
        "verbosity": "low",
        "format": {"type": "json_schema", "strict": True},
    }


@pytest.mark.parametrize(
    ("model", "base_model", "expected_text"),
    [
        ("team-model", "bedrock/global.openai.gpt-6-luna", {"format": {"strict": True}}),
        ("openai-team-luna", "bedrock/global.openai.gpt-6-luna", {"format": {"strict": True}}),
        ("amazon-prod-luna", "bedrock/global.openai.gpt-6-luna", {"format": {"strict": True}}),
        ("team-model", "bedrock/us.anthropic.claude-sonnet-4-6", None),
        ("us.amazon.nova-2-lite-v1:0", "bedrock/global.openai.gpt-6-luna", None),
    ],
)
def test_custom_named_deployment_takes_text_format_strict_from_base_model(
    model: str, base_model: str, expected_text: Mapping[str, object] | None
) -> None:
    request: Final = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        optional_params=dict(_gpt_params_from_caller_output_config(model)),
        litellm_params={"base_model": base_model},
        headers={},
    )

    assert request.get("additionalModelRequestFields", {}).get("text") == expected_text


def test_anthropic_native_json_schema_sends_no_text_field(
    set_native_structured_output: _SetNativeStructuredOutput,
) -> None:
    model: Final = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, "bedrock")

    _, request = _converse_request_for_json_schema(model, False, {"thinking": ADAPTIVE_THINKING})

    assert request["outputConfig"]["textFormat"]["type"] == "json_schema"
    assert "text" not in request.get("additionalModelRequestFields", {})


_JSON_TOOL_CHOICE: Final = {"tool": {"name": "json_tool_call"}}


@pytest.mark.parametrize(
    ("model", "native_key", "model_info", "thinking_params", "forced"),
    [
        (
            "us.anthropic.claude-opus-4-8",
            "bedrock",
            {"supports_bedrock_native_structured_output": False},
            {"thinking": ADAPTIVE_THINKING},
            False,
        ),
        ("us.anthropic.claude-opus-5", None, None, {}, False),
        ("global.anthropic.claude-sonnet-5", None, None, {}, False),
        ("us.anthropic.claude-haiku-5-5", None, None, {}, False),
        ("us.anthropic.claude-fable-5", None, None, {}, False),
        ("us.anthropic.claude-fable-5", None, None, {"reasoning_effort": "none"}, False),
        ("us.anthropic.claude-opus-4-8", None, None, {}, True),
        ("us.anthropic.claude-opus-5", None, None, {"thinking": {"type": "disabled"}}, True),
        ("us.anthropic.claude-haiku-5-5", None, None, {"reasoning_effort": "none"}, True),
    ],
    ids=[
        "opus-4-8-adaptive-native-output-fallback",
        "opus-5-default-thinking",
        "sonnet-5-default-thinking",
        "haiku-5-5-default-thinking",
        "fable-5-always-on",
        "fable-5-always-on-reasoning-effort-none",
        "opus-4-8-default-off",
        "opus-5-thinking-disabled",
        "haiku-5-5-reasoning-effort-none",
    ],
)
def test_json_tool_is_forced_only_when_the_model_will_not_think(
    set_native_structured_output, model, native_key, model_info, thinking_params, forced
):
    set_native_structured_output(model, native_key)
    config: Final = AmazonConverseConfig()

    response_format: Final = {
        "type": "json_schema",
        "json_schema": {**CAPITAL_JSON_SCHEMA, "description": "The capital of a country"},
    }

    optional_params: Final = config.map_openai_params(
        non_default_params={"response_format": response_format, **thinking_params},
        optional_params={},
        model=model,
        drop_params=True,
        model_info=model_info,
    )
    request: Final = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "outputConfig" not in request
    assert [tool["toolSpec"]["name"] for tool in request["toolConfig"]["tools"]] == ["json_tool_call"]
    assert (request["toolConfig"].get("toolChoice") == _JSON_TOOL_CHOICE) is forced
    assert request["toolConfig"]["tools"][0]["toolSpec"]["description"] == (
        "The capital of a country"
        if forced
        else f"{RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION} The capital of a country"
    )


def test_unforced_json_tool_keeps_the_schema_description_on_a_non_claude_model(set_native_structured_output):
    model: Final = "us.meta.llama3-3-70b-instruct-v1:0"
    set_native_structured_output(model, None)
    config: Final = AmazonConverseConfig()

    optional_params: Final = config.map_openai_params(
        non_default_params={
            "response_format": {
                "type": "json_schema",
                "json_schema": {**CAPITAL_JSON_SCHEMA, "description": "The capital of a country"},
            }
        },
        optional_params={},
        model=model,
        drop_params=False,
    )
    request: Final = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "toolChoice" not in request["toolConfig"]
    assert [tool["toolSpec"]["description"] for tool in request["toolConfig"]["tools"]] == ["The capital of a country"]


_FORCED_JSON_TOOL_CHOICE: Final = {"tool": {"name": "json_tool_call"}}


@pytest.mark.parametrize(
    ("forced_tool_use", "map_flag", "model_info", "thinking_params", "native", "tool_choice"),
    [
        (False, None, None, None, True, None),
        (False, None, None, {"thinking": {"type": "adaptive"}}, True, None),
        (False, True, None, {"thinking": {"type": "adaptive"}}, True, None),
        (False, False, None, None, False, None),
        (False, None, {"supports_bedrock_native_structured_output": False}, None, False, None),
        (True, True, None, {"thinking": {"type": "disabled"}}, True, None),
    ],
    ids=[
        "cannot-force-tool",
        "cannot-force-tool-thinking",
        "cannot-force-tool-map-default",
        "cannot-force-tool-key-false",
        "cannot-force-tool-deployment-opt-out",
        "native-map-default",
    ],
)
def test_native_output_decision_ignores_thinking_and_honors_explicit_opt_out(
    set_native_structured_output: Callable[[str, NativeStructuredOutputKey], None],
    monkeypatch: pytest.MonkeyPatch,
    forced_tool_use: bool,
    map_flag: bool | None,
    model_info: Mapping[str, object] | None,
    thinking_params: Mapping[str, object] | None,
    native: bool,
    tool_choice: Mapping[str, object] | None,
) -> None:
    model: Final = "us.anthropic.claude-haiku-5-5"
    write_cost_map_field(monkeypatch, model, "supports_forced_tool_use", forced_tool_use)
    if map_flag is None and model_info is None:
        remove_cost_map_field(monkeypatch, model, "supports_bedrock_native_structured_output_by_default")
        write_cost_map_field(monkeypatch, model, "supports_native_structured_output", False)
    else:
        set_native_structured_output(model, "bedrock" if map_flag else None)

    _, request = _converse_request_for_json_schema(model, False, thinking_params, model_info=model_info)

    assert ("outputConfig" in request) is native
    assert ("toolConfig" in request) is not native
    assert request.get("toolConfig", {}).get("toolChoice") == tool_choice


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("model", "thinking_params", "native"),
    [
        ("us.anthropic.claude-opus-5-5", None, True),
        ("us.anthropic.claude-opus-5-5", {"thinking": {"type": "adaptive"}}, True),
        ("global.anthropic.claude-fable-5-1", None, True),
        ("global.anthropic.claude-fable-5-1", {"reasoning_effort": "low"}, True),
        ("us-gov.anthropic.claude-opus-5-5", None, True),
        ("us-gov.anthropic.claude-fable-5-1", None, True),
        ("us-gov-west-1/anthropic.claude-opus-5-5", None, True),
        ("converse/us-gov-east-1/anthropic.claude-fable-5-1", None, True),
        ("us-east-1/anthropic.claude-opus-5-5", None, True),
    ],
)
def test_native_output_follows_model_cost_map_for_bedrock_profiles(
    model: str, thinking_params: Mapping[str, object] | None, native: bool
) -> None:
    _, request = _converse_request_for_json_schema(model, False, thinking_params)

    assert ("outputConfig" in request) is native
    assert ("toolConfig" in request) is not native


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("model", "thinking_params", "native"),
    [
        ("us.anthropic.claude-opus-5-5", {"thinking": {"type": "disabled"}}, True),
        ("global.anthropic.claude-fable-5-1", {"thinking": {"type": "adaptive"}}, True),
        ("global.anthropic.claude-fable-5-1", {"thinking": {"type": "disabled"}}, True),
        ("us.anthropic.claude-sonnet-5", None, True),
        ("us.anthropic.claude-sonnet-5", {"thinking": {"type": "adaptive"}}, True),
        ("us.anthropic.claude-sonnet-5", {"thinking": {"type": "disabled"}}, True),
        ("us.anthropic.claude-haiku-5-5", None, True),
        ("us.anthropic.claude-haiku-5-5", {"thinking": {"type": "adaptive"}}, True),
        ("us.anthropic.claude-haiku-5-5", {"thinking": {"type": "disabled"}}, True),
        ("us-gov.anthropic.claude-sonnet-5", None, True),
        ("us-gov.anthropic.claude-haiku-5-5", None, True),
        ("us.anthropic.claude-opus-5", None, True),
        ("us.anthropic.claude-opus-5", {"thinking": {"type": "adaptive"}}, True),
        ("us.anthropic.claude-opus-5", {"thinking": {"type": "disabled"}}, True),
        ("us.anthropic.claude-opus-4-8", None, True),
        ("us.anthropic.claude-opus-4-8", {"thinking": {"type": "adaptive"}}, True),
        ("us.anthropic.claude-opus-4-8", {"thinking": {"type": "disabled"}}, True),
        ("us-gov.anthropic.claude-opus-5", None, True),
        ("us-gov.anthropic.claude-opus-5", {"thinking": {"type": "adaptive"}}, True),
        ("us-gov.anthropic.claude-opus-5", {"thinking": {"type": "disabled"}}, True),
        ("us-gov.anthropic.claude-opus-4-8", None, True),
        ("us-gov.anthropic.claude-opus-4-8", {"thinking": {"type": "adaptive"}}, True),
        ("us-gov.anthropic.claude-opus-4-8", {"thinking": {"type": "disabled"}}, True),
    ],
    ids=[
        "opus-5-5-disabled",
        "fable-5-1-adaptive",
        "fable-5-1-disabled",
        "sonnet-5-unset",
        "sonnet-5-adaptive",
        "sonnet-5-disabled",
        "haiku-5-5-unset",
        "haiku-5-5-adaptive",
        "haiku-5-5-disabled",
        "sonnet-5-us-gov",
        "haiku-5-5-us-gov",
        "opus-5-unset",
        "opus-5-adaptive",
        "opus-5-disabled",
        "opus-4-8-unset",
        "opus-4-8-adaptive",
        "opus-4-8-disabled",
        "opus-5-us-gov-unset",
        "opus-5-us-gov-adaptive",
        "opus-5-us-gov-disabled",
        "opus-4-8-us-gov-unset",
        "opus-4-8-us-gov-adaptive",
        "opus-4-8-us-gov-disabled",
    ],
)
def test_model_cost_native_output_defaults_hold_across_thinking_modes(
    model: str, thinking_params: Mapping[str, object] | None, native: bool
) -> None:
    _, request = _converse_request_for_json_schema(model, False, thinking_params)

    if native:
        assert request["outputConfig"]["textFormat"]["type"] == "json_schema"
        assert "toolConfig" not in request
        return

    assert "outputConfig" not in request
    assert [tool["toolSpec"]["name"] for tool in request["toolConfig"]["tools"]] == ["json_tool_call"]


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize(
    ("model", "thinking_params"),
    [
        ("us.anthropic.claude-opus-5-5", {"thinking": {"type": "adaptive"}}),
        ("global.anthropic.claude-fable-5-1", {"thinking": {"type": "adaptive"}}),
        ("us.anthropic.claude-sonnet-5", {"thinking": {"type": "disabled"}}),
        ("us.anthropic.claude-haiku-5-5", None),
        ("us.anthropic.claude-opus-5", None),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_deployment_opt_out_keeps_the_json_tool_on_models_that_default_to_native_output(
    model: str, thinking_params: Mapping[str, object] | None, stream: bool
) -> None:
    optional_params, request = _converse_request_for_json_schema(
        model, stream, thinking_params, model_info={"supports_bedrock_native_structured_output": False}
    )

    assert "outputConfig" not in request
    assert [tool["toolSpec"]["name"] for tool in request["toolConfig"]["tools"]] == ["json_tool_call"]
    assert optional_params.get("fake_stream", False) is stream


def _converse_capital_answer(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "output": {"message": {"role": "assistant", "content": [{"text": '{"city":"Paris","country":"France"}'}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 12, "totalTokens": 13},
        },
        request=request,
    )


def _converse_stream_capital_answer(request: httpx.Request) -> httpx.Response:
    text: Final = '{"city":"Paris","country":"France"}'
    events: Final = (
        ("messageStart", {"role": "assistant"}),
        ("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": text}}),
        ("contentBlockStop", {"contentBlockIndex": 0}),
        ("messageStop", {"stopReason": "end_turn"}),
        ("metadata", {"usage": {"inputTokens": 1, "outputTokens": 12, "totalTokens": 13}, "metrics": {"latencyMs": 1}}),
    )
    content: Final = b"".join(_build_event_stream_frame(event_type, payload) for event_type, payload in events)
    return httpx.Response(
        200,
        content=content,
        headers={"content-type": "application/vnd.amazon.eventstream"},
        request=request,
    )


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("model", ["global.anthropic.claude-sonnet-5-5"])
def test_streamed_json_schema_on_a_by_default_model_streams_natively(model: str) -> None:
    respond: Final = MagicMock(wraps=_converse_stream_capital_answer)

    stream: Final = litellm.completion(
        model=f"bedrock/{model}",
        messages=[{"role": "user", "content": "Name the capital of France."}],
        response_format=CAPITAL_RESPONSE_FORMAT,
        stream=True,
        aws_access_key_id="AKIAEXAMPLE",
        aws_secret_access_key="fake-secret",
        aws_region_name="us-east-1",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
    )

    assert isinstance(stream, CustomStreamWrapper)
    streamed: Final = "".join(chunk.choices[0].delta.content or "" for chunk in stream)
    sent: Final = respond.call_args.args[0]
    body: Final = json.loads(sent.content)
    assert sent.url.path.endswith("/converse-stream")
    assert "textFormat" in body["outputConfig"]
    assert "toolConfig" not in body
    assert json.loads(streamed) == {"city": "Paris", "country": "France"}


def test_adaptive_thinking_is_kept_next_to_json_schema_on_a_native_output_profile(set_native_structured_output):
    model: Final = "us.anthropic.claude-opus-5"
    set_native_structured_output(model, "bedrock")
    config: Final = AmazonConverseConfig()
    thinking: Final = {"type": "adaptive", "display": "summarized"}

    optional_params: Final = config.map_openai_params(
        non_default_params={"response_format": CAPITAL_RESPONSE_FORMAT, "thinking": thinking},
        optional_params={},
        model=model,
        drop_params=False,
    )
    request: Final = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request["additionalModelRequestFields"]["thinking"] == thinking
    assert request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["name"] == "capital"
    assert "toolConfig" not in request


_OPUS_4_8_INVOKE_RESPONSE: Final = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-opus-4-8",
    "content": [{"type": "text", "text": '{"city": "Paris", "country": "France"}'}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 10, "output_tokens": 5},
}


def _routed_request_body(router: Router, model_name: str, route: str) -> Mapping[str, object]:
    response: Final = _mock_converse_response()
    if route == "invoke":
        response.json.return_value = _OPUS_4_8_INVOKE_RESPONSE
        response.text = json.dumps(_OPUS_4_8_INVOKE_RESPONSE)
    client: Final = HTTPHandler()
    with patch.object(client, "post", return_value=response) as mock_post:
        router.completion(
            model=model_name,
            messages=[{"role": "user", "content": "Name the capital of France."}],
            response_format=CAPITAL_RESPONSE_FORMAT,
            thinking=ADAPTIVE_THINKING,
            client=client,
        )
    return json.loads(mock_post.call_args.kwargs["data"])


def _sends_native_output(body: Mapping[str, object], route: str) -> bool:
    if route == "converse":
        return "outputConfig" in body and "toolConfig" not in body
    output_config: Final = body.get("output_config")
    return isinstance(output_config, dict) and "format" in output_config and "tools" not in body


@pytest.mark.parametrize("route", ["converse", "invoke"])
def test_deprecated_deployment_native_output_flag_is_honored(set_native_structured_output, route):
    set_native_structured_output("us.anthropic.claude-opus-4-8", None)
    litellm_params: Final = {
        "model": f"bedrock/{route}/us.anthropic.claude-opus-4-8",
        "aws_access_key_id": "fake-access-key",
        "aws_secret_access_key": "fake-secret-key",
        "aws_region_name": "us-east-1",
    }
    router: Final = Router(
        model_list=[
            {
                "model_name": "opted-in",
                "litellm_params": litellm_params,
                "model_info": {"supports_bedrock_native_structured_output": True},
            },
            {"model_name": "sibling", "litellm_params": litellm_params},
        ]
    )

    assert _sends_native_output(_routed_request_body(router, "opted-in", route), route)
    assert not _sends_native_output(_routed_request_body(router, "sibling", route), route)


NATIVE_OUTPUT_REJECTED_KEYWORDS: Final = frozenset({"minimum", "maximum", "uniqueItems", "oneOf"})
CONSTRAINED_PERSON_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "age": {"type": "integer", "minimum": 0, "maximum": 150},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 2, "uniqueItems": True},
        "aliases": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "contact": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
        "address": {"type": ["object", "null"], "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
    "required": ["age", "tags", "aliases", "contact", "address"],
}
RECURSIVE_TREE_SCHEMA: Final = {
    "type": "object",
    "properties": {"root": {"$ref": "#/$defs/Node"}},
    "required": ["root"],
    "$defs": {
        "Node": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}},
            },
            "required": ["name", "children"],
        }
    },
}
OPEN_OBJECT_SCHEMA: Final = {
    "type": "object",
    "properties": {"counts": {"type": "object", "additionalProperties": {"type": "integer"}}},
    "required": ["counts"],
}
LOOKAROUND_PATTERN_SCHEMA: Final = {
    "type": "object",
    "properties": {"amount": {"type": "string", "pattern": "^(?!^[-+.]*$)[+-]?0*\\d*\\.?\\d*$"}},
    "required": ["amount"],
}
UNKNOWN_FORMAT_SCHEMA: Final = {
    "type": "object",
    "properties": {"blob": {"type": "string", "format": "x-litellm-unlisted-format"}},
    "required": ["blob"],
}
ROOT_REF_SCHEMA: Final = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "parent": {"anyOf": [{"$ref": "#"}, {"type": "null"}]}},
    "required": ["name", "parent"],
}


def _schema_keys(node: object) -> frozenset[str]:
    if isinstance(node, dict):
        return frozenset(node).union(*(_schema_keys(value) for value in node.values()))
    if isinstance(node, list):
        return frozenset().union(*(_schema_keys(item) for item in node))
    return frozenset()


def _converse_request_for_schema(model: str, schema: Mapping[str, object]) -> RequestObject:
    config: Final = AmazonConverseConfig()
    optional_params: Final = config.map_openai_params(
        non_default_params={
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
            "thinking": ADAPTIVE_THINKING,
        },
        optional_params={},
        model=model,
        drop_params=False,
    )
    return config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Fill in a plausible example."}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )


@pytest.mark.parametrize("native_key", ["legacy", "bedrock"])
def test_native_output_schema_drops_keywords_bedrock_rejects_and_closes_objects(
    set_native_structured_output, native_key
):
    model: Final = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, native_key)

    request: Final = _converse_request_for_schema(model, CONSTRAINED_PERSON_SCHEMA)

    sent: Final = json.loads(request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert not _schema_keys(sent) & NATIVE_OUTPUT_REJECTED_KEYWORDS
    assert sent["additionalProperties"] is False
    assert sent["properties"]["contact"]["anyOf"] == [{"type": "string"}, {"type": "integer"}]
    assert "minimum value: 0" in sent["properties"]["age"]["description"]
    assert "minItems" not in sent["properties"]["tags"]
    assert sent["properties"]["aliases"]["minItems"] == 1
    assert sent["properties"]["address"]["additionalProperties"] is False


@pytest.mark.parametrize("native_key", ["legacy", "bedrock"])
@pytest.mark.parametrize(
    ("schema", "kept_keyword"),
    [
        (RECURSIVE_TREE_SCHEMA, "$ref"),
        (ROOT_REF_SCHEMA, "$ref"),
        (OPEN_OBJECT_SCHEMA, "additionalProperties"),
        (LOOKAROUND_PATTERN_SCHEMA, "pattern"),
        (UNKNOWN_FORMAT_SCHEMA, "format"),
    ],
    ids=["recursive", "root-ref", "open-object", "lookaround-pattern", "unlisted-format"],
)
def test_schema_native_output_cannot_hold_keeps_the_tool_path_on_a_native_profile(
    set_native_structured_output, schema, kept_keyword, native_key
):
    model: Final = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, native_key)

    request: Final = _converse_request_for_schema(model, schema)

    assert "outputConfig" not in request
    tool_spec: Final = request["toolConfig"]["tools"][0]["toolSpec"]
    assert tool_spec["name"] == "json_tool_call"
    assert kept_keyword in _schema_keys(tool_spec["inputSchema"]["json"])


def _shared_defs_schema(defs_key: str) -> Mapping[str, object]:
    party_ref: Final = {"$ref": f"#/{defs_key}/Party"}
    return {
        "type": "object",
        "properties": {"buyer": party_ref, "seller": party_ref, "broker": {"anyOf": [party_ref, {"type": "null"}]}},
        "required": ["buyer", "seller", "broker"],
        defs_key: {
            "Party": {
                "type": ["object", "null"],
                "properties": {"name": {"type": "string"}, "email": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
                "required": ["name", "email"],
            }
        },
    }


@pytest.mark.parametrize("defs_key", ["$defs", "definitions"])
@pytest.mark.parametrize("native_key", ["legacy", "bedrock"])
def test_shared_defs_reach_native_output_once_instead_of_inlined_per_use(
    set_native_structured_output, native_key, defs_key
):
    model: Final = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, native_key)

    request: Final = _converse_request_for_schema(model, _shared_defs_schema(defs_key))

    sent: Final = json.loads(request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert sent["properties"]["buyer"] == {"$ref": f"#/{defs_key}/Party"}
    assert json.dumps(sent).count('"anyOf"') == 2
    assert sent[defs_key]["Party"]["additionalProperties"] is False


def _flat_schema(property_schema: Mapping[str, object], count: int, required: bool) -> Mapping[str, object]:
    names: Final = tuple(f"field_{index}" for index in range(count))
    return {
        "type": "object",
        "properties": dict.fromkeys(names, property_schema),
        "required": list(names) if required else [],
    }


def _optional_groups_schema(count: int, group_size: int = 6) -> Mapping[str, object]:
    groups: Final = {
        f"group_{start}": _flat_schema({"type": "string"}, min(group_size, count - start), required=False)
        for start in range(0, count, group_size)
    }
    return {"type": "object", "properties": groups, "required": list(groups)}


@pytest.mark.parametrize("native_key", ["legacy", "bedrock"])
@pytest.mark.parametrize(
    ("schema_for", "limit"),
    [
        (lambda count: _flat_schema({"type": ["string", "null"]}, count, True), NATIVE_OUTPUT_MAX_UNION_PARAMETERS),
        (
            lambda count: _flat_schema({"anyOf": [{"type": "string"}, {"type": "integer"}]}, count, True),
            NATIVE_OUTPUT_MAX_UNION_PARAMETERS,
        ),
        (_optional_groups_schema, NATIVE_OUTPUT_MAX_OPTIONAL_PARAMETERS),
        (
            lambda count: _flat_schema({"type": "string"}, count, False),
            NATIVE_OUTPUT_MAX_GRAMMAR_BRANCHES.bit_length() - 1,
        ),
    ],
    ids=["type-list-unions", "any-of-unions", "optional", "optional-grammar-branches"],
)
def test_schema_past_a_native_output_size_limit_keeps_the_tool_path(
    set_native_structured_output, native_key, schema_for, limit
):
    model: Final = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, native_key)

    at_limit: Final = _converse_request_for_schema(model, schema_for(limit))
    past_limit: Final = _converse_request_for_schema(model, schema_for(limit + 1))

    sent: Final = json.loads(at_limit["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert sent["properties"].keys() == schema_for(limit)["properties"].keys()
    assert "outputConfig" not in past_limit
    assert past_limit["toolConfig"]["tools"][0]["toolSpec"]["name"] == "json_tool_call"


def test_by_default_native_output_has_no_converse_property_cap(set_native_structured_output):
    model: Final = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, "default")

    request: Final = _converse_request_for_schema(model, _flat_schema({"type": "string"}, 120, True))

    assert "outputConfig" in request
    assert "toolConfig" not in request


@pytest.mark.parametrize(
    "profile",
    ["in.anthropic.claude-sonnet-5", "in.anthropic.claude-opus-5", "ca.anthropic.claude-haiku-5-5"],
)
def test_geo_inference_profile_sends_native_output_past_the_field_limit_like_the_global_profile(profile: str) -> None:
    schema: Final = _flat_schema({"type": "string"}, BEDROCK_NATIVE_OUTPUT_MAX_PROPERTIES + 1, True)
    global_profile: Final = "global." + profile.split(".", 1)[1]

    request: Final = _converse_request_for_schema(profile, schema)

    assert request == _converse_request_for_schema(global_profile, schema)
    assert "outputConfig" in request


NUMERIC_FORMAT_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "count": {"type": "integer", "format": "int32"},
        "total": {"type": "integer", "format": "int64"},
        "ratio": {"type": "number", "format": "double"},
    },
    "required": ["count", "total", "ratio"],
}


@pytest.mark.parametrize("native_key", ["legacy", "bedrock"])
def test_numeric_formats_keep_native_output(set_native_structured_output, native_key):
    model: Final = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, native_key)

    request: Final = _converse_request_for_schema(model, NUMERIC_FORMAT_SCHEMA)

    sent: Final = json.loads(request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert {name: field["format"] for name, field in sent["properties"].items()} == {
        "count": "int32",
        "total": "int64",
        "ratio": "double",
    }


def _doubling_defs_schema(depth: int) -> Mapping[str, object]:
    levels: Final = {
        f"Level{index}": {
            "type": "object",
            "properties": {
                "left": {"$ref": f"#/$defs/Level{index + 1}"},
                "right": {"$ref": f"#/$defs/Level{index + 1}"},
            },
            "required": ["left", "right"],
        }
        for index in range(depth)
    }
    return {
        "type": "object",
        "properties": {"root": {"$ref": "#/$defs/Level0"}},
        "required": ["root"],
        "$defs": {**levels, f"Level{depth}": {"type": "string"}},
    }


@pytest.mark.timeout(30)
def test_defs_that_double_at_every_level_reach_native_output_without_being_expanded(set_native_structured_output):
    model: Final = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, "legacy")
    schema: Final = _doubling_defs_schema(30)

    request: Final = _converse_request_for_schema(model, schema)

    sent: Final = json.loads(request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert sent["$defs"].keys() == schema["$defs"].keys()
    assert sent["properties"]["root"] == {"$ref": "#/$defs/Level0"}


def _tool(name: str, parameters: Mapping[str, object]) -> Mapping[str, object]:
    return {"type": "function", "function": {"name": name, "parameters": parameters}}


def _completion_with_tools(model: str, tools: Sequence[Mapping[str, object]], client: HTTPHandler) -> None:
    litellm.completion(
        model=f"bedrock/converse/{model}",
        messages=[{"role": "user", "content": "Call a tool."}],
        tools=tools,
        aws_access_key_id="AKIATOOLSCHEMAKEY",
        aws_secret_access_key="tool-schema-secret",
        aws_region_name="us-west-2",
        client=client,
    )


@pytest.mark.parametrize(
    ("model", "keeps_refs"),
    [("us.anthropic.claude-sonnet-5-5", True), ("us.amazon.nova-2-lite-v1:0", False)],
    ids=["claude-resolves-defs", "nova-needs-inlining"],
)
def test_shared_tool_defs_stay_references_only_for_models_that_resolve_them(model, keeps_refs):
    schema: Final = _doubling_defs_schema(8)

    request: Final = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Call a tool."}],
        optional_params={"tools": [_tool("walk_tree", schema)]},
        litellm_params={},
        headers={},
    )

    sent: Final = request["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]
    assert (sent.get("$defs") == schema["$defs"]) is keeps_refs
    assert (sent["properties"] == schema["properties"]) is keeps_refs
    assert ("$ref" in _schema_keys(sent)) is keeps_refs


@pytest.mark.timeout(30)
def test_tool_defs_that_double_at_every_level_fail_fast_with_a_400_naming_the_tool():
    client: Final = HTTPHandler()

    with (
        patch.object(client, "post") as mock_post,
        pytest.raises(litellm.BadRequestError, match="tool 'walk_tree'") as raised,
    ):
        _completion_with_tools("us.amazon.nova-2-lite-v1:0", [_tool("walk_tree", _doubling_defs_schema(17))], client)

    assert raised.value.status_code == 400
    mock_post.assert_not_called()


def test_tool_defs_that_inline_to_megabytes_still_reach_models_that_need_inlining():
    description: Final = "k" * 3_000_000
    parameters: Final = {
        "type": "object",
        "properties": {"key": {"$ref": "#/$defs/Key"}},
        "$defs": {"Key": {"type": "string", "description": description}},
    }

    sent: Final = _bedrock_tools_pt([_tool("lookup", parameters)], model="us.amazon.nova-2-lite-v1:0")

    assert sent[0]["toolSpec"]["inputSchema"]["json"]["properties"]["key"]["description"] == description


def test_tool_defs_inlining_budget_covers_every_tool_in_the_request():
    description_bytes: Final = DEFS_MAX_INLINED_BYTES * 2 // 5
    tools: Final = [
        _tool(
            f"lookup_{index}",
            {
                "type": "object",
                "properties": {"key": {"$ref": "#/$defs/Key"}},
                "$defs": {"Key": {"type": "string", "description": "k" * description_bytes}},
            },
        )
        for index in range(3)
    ]
    client: Final = HTTPHandler()

    sent_alone: Final = _bedrock_tools_pt(tools[-1:], model="us.amazon.nova-2-lite-v1:0")
    with (
        patch.object(client, "post") as mock_post,
        pytest.raises(litellm.BadRequestError, match="tool 'lookup_2'") as raised,
    ):
        _completion_with_tools("us.amazon.nova-2-lite-v1:0", tools, client)

    assert sent_alone[0]["toolSpec"]["inputSchema"]["json"]["properties"]["key"]["type"] == "string"
    assert raised.value.status_code == 400
    mock_post.assert_not_called()


def _legacy_doubling_defs_schema(depth: int) -> Mapping[str, object]:
    schema: Final = _doubling_defs_schema(depth)
    return {**{key: value for key, value in schema.items() if key != "$defs"}, "definitions": schema["$defs"]}


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    ("model", "schema"),
    [
        ("us.anthropic.claude-sonnet-5-5", _legacy_doubling_defs_schema(17)),
        ("us.amazon.nova-2-lite-v1:0", _doubling_defs_schema(17)),
    ],
    ids=["claude-legacy-definitions", "nova-defs"],
)
def test_tool_defs_past_the_inlining_budget_fall_back_through_context_window_fallbacks(model, schema):
    router: Final = Router(
        model_list=[
            {
                "model_name": "bedrock-model",
                "litellm_params": {
                    "model": f"bedrock/converse/{model}",
                    "aws_access_key_id": "AKIATOOLSCHEMAKEY",
                    "aws_secret_access_key": "tool-schema-secret",
                    "aws_region_name": "us-west-2",
                },
            },
            {
                "model_name": "backup",
                "litellm_params": {"model": "openai/gpt-5.5", "api_key": "sk-backup", "mock_response": "from backup"},
            },
        ],
        context_window_fallbacks=[{"bedrock-model": ["backup"]}],
    )

    response: Final = router.completion(
        model="bedrock-model",
        messages=[{"role": "user", "content": "Call a tool."}],
        tools=[_tool("walk_tree", schema)],
    )

    assert response.choices[0].message.content == "from backup"


@pytest.mark.parametrize(
    ("native_key", "forwarded"),
    [("legacy", True), ("bedrock", True), (None, False)],
    ids=["legacy-key", "by-default-key", "no-native-key"],
)
def test_recursive_output_config_format_follows_the_profile_native_key(
    set_native_structured_output, native_key, forwarded
):
    model: Final = "us.anthropic.claude-opus-4-8"
    set_native_structured_output(model, native_key)

    request: Final = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Fill in a plausible example."}],
        optional_params={"output_config": {"format": {"type": "json_schema", "schema": RECURSIVE_TREE_SCHEMA}}},
        litellm_params={},
        headers={},
    )

    assert ("outputConfig" in request) is forwarded


def test_sonnet_4_6_json_schema_still_uses_native_output_config(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    optional_params, request = _converse_request_for_json_schema(model="us.anthropic.claude-sonnet-4-6", stream=True)

    assert request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["name"] == "capital"
    assert "toolConfig" not in request
    assert "fake_stream" not in optional_params


def test_translate_response_format_fallback_tool_call():
    """For unsupported models, should fall back to tool-call approach."""
    config = AmazonConverseConfig()

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "WeatherResult",
            "schema": {
                "type": "object",
                "properties": {
                    "temp": {"type": "number"},
                },
            },
        },
    }

    optional_params: dict = {}
    result = config._translate_response_format_param(
        value=response_format,
        model="anthropic.claude-3-haiku-20240307-v1:0",
        optional_params=optional_params,
        non_default_params={"response_format": response_format},
    )

    # Should use tool-call approach, NOT outputConfig (model doesn't support native structured outputs)
    assert "outputConfig" not in result
    assert "tools" in result
    assert result["json_mode"] is True


def test_native_structured_output_no_fake_stream(monkeypatch):
    """When using native structured outputs with streaming, fake_stream should NOT be set."""
    old_env = os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP")
    old_cost = litellm.model_cost
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")
    try:
        config = AmazonConverseConfig()

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "Result",
                "schema": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string"},
                    },
                },
            },
        }

        optional_params: dict = {}
        result = config._translate_response_format_param(
            value=response_format,
            model="anthropic.claude-sonnet-4-5-20250929-v1:0",
            optional_params=optional_params,
            non_default_params={"response_format": response_format, "stream": True},
        )

        assert "outputConfig" in result
        assert result["json_mode"] is True
        # No fake_stream for native approach
        assert "fake_stream" not in result

        # Verify the schema content
        schema_str = result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"]
        assert json.loads(schema_str) == {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "additionalProperties": False,
        }
    finally:
        litellm.model_cost = old_cost
        if old_env is None:
            os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
        else:
            monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", old_env)


def test_transform_request_with_output_config():
    """Test that outputConfig flows through _transform_request_helper into the final request."""
    from litellm.types.llms.bedrock import (
        JsonSchemaDefinition,
        OutputConfigBlock,
        OutputFormat,
        OutputFormatStructure,
    )

    config = AmazonConverseConfig()

    output_config = OutputConfigBlock(
        textFormat=OutputFormat(
            type="json_schema",
            structure=OutputFormatStructure(
                jsonSchema=JsonSchemaDefinition(
                    schema='{"type": "object", "properties": {"x": {"type": "string"}}, "additionalProperties": false}',
                    name="TestSchema",
                )
            ),
        )
    )

    messages = [{"role": "user", "content": "test"}]
    optional_params = {
        "outputConfig": output_config,
        "json_mode": True,
    }

    result = config._transform_request(
        model="anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "outputConfig" in result
    assert result["outputConfig"]["textFormat"]["type"] == "json_schema"
    assert result["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["name"] == "TestSchema"


def test_transform_request_strips_anthropic_output_config():
    """
    output_config is Anthropic-specific and must never be forwarded to Bedrock.
    """
    config = AmazonConverseConfig()
    messages = [{"role": "user", "content": "hello"}]

    result = config._transform_request(
        model="us.amazon.nova-pro-v1:0",
        messages=messages,
        optional_params={
            "maxTokens": 64,
            "output_config": {"effort": "low"},
        },
        litellm_params={},
        headers={},
    )

    assert "outputConfig" not in result
    additional_fields = result.get("additionalModelRequestFields", {})
    assert "output_config" not in additional_fields


def test_converse_drop_params_strips_output_config_for_pre_4_5_anthropic():
    """``drop_params=True`` strips unsupported ``output_config`` on Bedrock Converse."""
    config = AmazonConverseConfig()
    messages = [{"role": "user", "content": "hi"}]

    original = litellm.drop_params
    litellm.drop_params = True
    try:
        result = config._transform_request(
            model="bedrock/converse/anthropic.claude-3-haiku-20240307-v1:0",
            messages=messages,
            optional_params={
                "maxTokens": 256,
                "output_config": {"effort": "low"},
            },
            litellm_params={},
            headers={},
        )
    finally:
        litellm.drop_params = original

    additional = result.get("additionalModelRequestFields", {})
    assert "output_config" not in additional


def test_converse_drop_params_keeps_output_config_for_supporting_anthropic():
    """``drop_params=True`` does not strip on models that support ``output_config``."""
    config = AmazonConverseConfig()
    messages = [{"role": "user", "content": "hi"}]

    original = litellm.drop_params
    litellm.drop_params = True
    try:
        result = config._transform_request(
            model="bedrock/converse/us.anthropic.claude-opus-4-7",
            messages=messages,
            optional_params={
                "maxTokens": 256,
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
            },
            litellm_params={},
            headers={},
        )
    finally:
        litellm.drop_params = original

    additional = result.get("additionalModelRequestFields", {})
    assert additional.get("output_config") == {"effort": "high"}


_APPLICATION_INFERENCE_PROFILE_ARN: Final = (
    "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abcdef123456"
)


def _converse_output_config(model: str, output_config: dict[str, object], litellm_params: dict[str, object]) -> object:
    result: Final = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"maxTokens": 256, "output_config": output_config},
        litellm_params=litellm_params,
        headers={},
    )
    return result.get("additionalModelRequestFields", {}).get("output_config")


@pytest.mark.parametrize("effort", ["xhigh", "turbo", ["high"]])
def test_converse_refuses_an_effort_the_model_cannot_take_without_drop_params(local_model_cost_map, effort):
    with pytest.raises(litellm.BadRequestError, match="effort"):
        _converse_output_config("us.anthropic.claude-sonnet-4-6", {"effort": effort}, {})


@pytest.mark.parametrize("effort", ["xhigh", "turbo", ["high"]])
def test_converse_drops_an_effort_the_model_cannot_take_under_deployment_drop_params(
    local_model_cost_map, caplog, effort
):
    with caplog.at_level("WARNING"):
        sent: Final = _converse_output_config(
            "us.anthropic.claude-sonnet-4-6", {"effort": effort}, {"drop_params": True}
        )

    assert sent is None
    assert any("output_config.effort" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("litellm_params", [{}, {"drop_params": True}])
def test_converse_forwards_an_unresolved_arn_effort_verbatim(local_model_cost_map, litellm_params):
    sent: Final = _converse_output_config(_APPLICATION_INFERENCE_PROFILE_ARN, {"effort": "high"}, litellm_params)

    assert sent == {"effort": "high"}


@pytest.mark.parametrize(
    ("base_model", "expected"),
    [("us.anthropic.claude-opus-4-7", {"effort": "high"}), ("us.anthropic.claude-haiku-4-5-20251001-v1:0", None)],
)
def test_converse_gates_an_arn_effort_on_its_base_model_under_drop_params(local_model_cost_map, base_model, expected):
    litellm_params: Final[dict[str, object]] = {"drop_params": True, "base_model": base_model}

    assert _converse_output_config(_APPLICATION_INFERENCE_PROFILE_ARN, {"effort": "high"}, litellm_params) == expected


def test_converse_refuses_a_reasoning_effort_tier_the_model_cannot_take(local_model_cost_map):
    with pytest.raises(litellm.BadRequestError, match="xhigh"):
        AmazonConverseConfig().map_openai_params(
            non_default_params={"reasoning_effort": "xhigh"},
            optional_params={},
            model="bedrock/converse/us.anthropic.claude-sonnet-4-6",
            drop_params=False,
        )


@pytest.mark.parametrize("global_drop_params", [False, True])
def test_converse_drops_a_reasoning_effort_tier_the_model_cannot_take_under_drop_params(
    local_model_cost_map, monkeypatch, global_drop_params
):
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    model: Final = "us.anthropic.claude-sonnet-4-6"
    config: Final = AmazonConverseConfig()
    optional_params: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": "xhigh"},
        optional_params={},
        model=model,
        drop_params=not global_drop_params,
    )

    sent: Final = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={} if global_drop_params else {"drop_params": True},
        headers={},
    )["additionalModelRequestFields"]

    assert "output_config" not in sent
    assert sent["thinking"]["type"] == "adaptive"


@pytest.mark.parametrize("effort", ["high", "xhigh", "max"])
@pytest.mark.parametrize("litellm_params", [{}, {"drop_params": True}])
def test_converse_keeps_the_effort_for_a_claude_id_the_cost_map_does_not_list_yet(
    local_model_cost_map, effort, litellm_params
):
    model: Final = "us.anthropic.claude-opus-9-9-v1:0"
    assert model not in litellm.model_cost

    assert _converse_output_config(model, {"effort": effort}, litellm_params) == {"effort": effort}


def test_transform_response_native_structured_output():
    """Test response handling when model returns JSON as text content (native structured output)."""
    response_json = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": '{"temp": 62, "description": "Mild and foggy"}'}],
            }
        },
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 20,
            "totalTokens": 30,
        },
    }

    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    model_response = ModelResponse()
    # json_mode=True but no tool_call in response — native structured output path
    optional_params = {"json_mode": True}

    result = config._transform_response(
        model="anthropic.claude-sonnet-4-5-20250929-v1:0",
        response=MockResponse(),
        model_response=model_response,
        stream=False,
        logging_obj=None,
        optional_params=optional_params,
        api_key=None,
        data={},
        messages=[],
        encoding=None,
    )

    # Content should be the JSON text directly
    assert result.choices[0].message.content == '{"temp": 62, "description": "Mild and foggy"}'
    # Should NOT have tool_calls
    assert result.choices[0].message.tool_calls is None
    assert result.choices[0].finish_reason == "stop"


def test_add_additional_properties_simple_object():
    """Object schemas without additionalProperties get it set to false."""
    schema = {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "country": {"type": "string"},
        },
        "required": ["city", "country"],
    }
    result = AmazonConverseConfig._add_additional_properties_to_schema(schema)
    assert result["additionalProperties"] is False
    # Original should not be mutated
    assert "additionalProperties" not in schema


def test_add_additional_properties_already_set():
    """If additionalProperties is already set, don't overwrite it."""
    schema = {
        "type": "object",
        "properties": {"x": {"type": "string"}},
        "additionalProperties": True,
    }
    result = AmazonConverseConfig._add_additional_properties_to_schema(schema)
    assert result["additionalProperties"] is True


def test_add_additional_properties_nested():
    """Recursively processes nested object types in properties, items, $defs, anyOf."""
    schema = {
        "type": "object",
        "properties": {
            "address": {
                "type": "object",
                "properties": {
                    "street": {"type": "string"},
                    "zip": {"type": "string"},
                },
            },
            "tags": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                },
            },
        },
        "$defs": {
            "Metadata": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
            }
        },
        "anyOf": [
            {
                "type": "object",
                "properties": {"variant": {"type": "string"}},
            }
        ],
    }
    result = AmazonConverseConfig._add_additional_properties_to_schema(schema)
    # Top-level
    assert result["additionalProperties"] is False
    # Nested property object
    assert result["properties"]["address"]["additionalProperties"] is False
    # Array items object
    assert result["properties"]["tags"]["items"]["additionalProperties"] is False
    # $defs object
    assert result["$defs"]["Metadata"]["additionalProperties"] is False
    # anyOf object
    assert result["anyOf"][0]["additionalProperties"] is False


def test_add_additional_properties_non_object():
    """Non-object schemas are returned unchanged."""
    schema = {"type": "string"}
    result = AmazonConverseConfig._add_additional_properties_to_schema(schema)
    assert "additionalProperties" not in result
    assert result == {"type": "string"}


def test_add_additional_properties_definitions():
    """Recursively processes object types inside 'definitions' (not just '$defs')."""
    schema = {
        "type": "object",
        "properties": {
            "item": {"$ref": "#/definitions/Item"},
        },
        "definitions": {
            "Item": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "details": {
                        "type": "object",
                        "properties": {"weight": {"type": "number"}},
                    },
                },
            }
        },
    }
    result = AmazonConverseConfig._add_additional_properties_to_schema(schema)
    # Top-level
    assert result["additionalProperties"] is False
    # definitions object
    assert result["definitions"]["Item"]["additionalProperties"] is False
    # Nested object inside definitions
    assert result["definitions"]["Item"]["properties"]["details"]["additionalProperties"] is False


def test_json_object_no_schema_skips_tool_injection(monkeypatch):
    """response_format: {type: json_object} with no schema should NOT inject
    the synthetic json_tool_call tool.

    When no schema is given, _create_json_tool_call_for_response_format builds
    a tool with an empty schema (properties: {}). The model follows the schema
    and returns {} instead of the requested JSON. Skipping tool injection lets
    the model respond naturally with the JSON the caller asked for."""
    old_env = os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP")
    old_cost = litellm.model_cost
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")
    try:
        config = AmazonConverseConfig()
        optional_params: dict = {}
        non_default_params = {"response_format": {"type": "json_object"}}

        result = config._translate_response_format_param(
            value=non_default_params["response_format"],
            model="anthropic.claude-sonnet-4-5-20250929-v1:0",
            optional_params=optional_params,
            non_default_params=non_default_params,
        )

        # Should NOT use native outputConfig (no schema provided)
        assert "outputConfig" not in result
        # Should NOT inject tools - empty schema causes model to return {}
        assert "tools" not in result
        assert "tool_choice" not in result
    finally:
        litellm.model_cost = old_cost
        if old_env is None:
            os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
        else:
            monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", old_env)


def test_output_config_applies_additional_properties():
    """_create_output_config_for_response_format normalizes the schema."""
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "nested": {
                "type": "object",
                "properties": {"val": {"type": "integer"}},
            },
        },
    }
    output_config = AmazonConverseConfig._create_output_config_for_response_format(
        json_schema=schema, name="test_schema"
    )
    parsed = json.loads(output_config["textFormat"]["structure"]["jsonSchema"]["schema"])
    assert parsed["additionalProperties"] is False
    assert parsed["properties"]["nested"]["additionalProperties"] is False


_TOOL_PARAM = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The location to get weather for",
                    }
                },
                "required": ["location"],
            },
        },
    }
]


def test_parallel_tool_calls_newer_model_adds_disable_flag():
    """Newer Claude models (4.5+) should get disable_parallel_tool_use in additionalModelRequestFields."""
    config = AmazonConverseConfig()
    model = "anthropic.claude-sonnet-4-5-20250929-v1:0"
    messages = [{"role": "user", "content": "What's the weather in SF and NYC?"}]

    optional_params = config.map_openai_params(
        non_default_params={"parallel_tool_calls": False, "tools": _TOOL_PARAM},
        optional_params={},
        model=model,
        drop_params=False,
    )

    request_data = config._transform_request(
        model=model,
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "additionalModelRequestFields" in request_data
    assert "tool_choice" in request_data["additionalModelRequestFields"]
    assert request_data["additionalModelRequestFields"]["tool_choice"]["disable_parallel_tool_use"] is True
    assert "parallel_tool_calls" not in request_data["additionalModelRequestFields"]


def test_parallel_tool_calls_flag_decoupled_from_ttl_pricing(monkeypatch):
    """
    The disable_parallel_tool_use gate must read supports_parallel_tool_use_config,
    not the 1h-TTL pricing field: a model carrying only the former still gets the flag.
    """
    from litellm.llms.bedrock.common_utils import supports_bedrock_prompt_cache_ttl

    config = AmazonConverseConfig()
    model = "anthropic.claude-parallel-tool-use-only"
    monkeypatch.setitem(litellm.model_cost, model, {"supports_parallel_tool_use_config": True})
    assert supports_bedrock_prompt_cache_ttl(model) is False
    messages = [{"role": "user", "content": "What's the weather in SF and NYC?"}]

    optional_params = config.map_openai_params(
        non_default_params={"parallel_tool_calls": False, "tools": _TOOL_PARAM},
        optional_params={},
        model=model,
        drop_params=False,
    )

    request_data = config._transform_request(
        model=model,
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request_data["additionalModelRequestFields"]["tool_choice"]["disable_parallel_tool_use"] is True


def test_parallel_tool_calls_older_model_drops_disable_flag():
    """Older Claude models (pre-4.5) must NOT receive disable_parallel_tool_use — Bedrock rejects it."""
    config = AmazonConverseConfig()
    model = "anthropic.claude-3-haiku-20240307-v1:0"
    messages = [{"role": "user", "content": "What's the weather in SF and NYC?"}]

    optional_params = config.map_openai_params(
        non_default_params={"parallel_tool_calls": False, "tools": _TOOL_PARAM},
        optional_params={},
        model=model,
        drop_params=False,
    )

    request_data = config._transform_request(
        model=model,
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    additional = request_data.get("additionalModelRequestFields", {})
    assert "tool_choice" not in additional
    assert "parallel_tool_calls" not in additional


@pytest.mark.parametrize(
    "parallel_tool_calls, expected_disable",
    [(True, False), (False, True)],
)
def test_parallel_tool_calls_emits_typed_auto_tool_choice(parallel_tool_calls, expected_disable):
    config = AmazonConverseConfig()
    model = "us.anthropic.claude-opus-4-8"
    messages = [{"role": "user", "content": "What's the weather in SF and NYC?"}]

    optional_params = config.map_openai_params(
        non_default_params={"parallel_tool_calls": parallel_tool_calls, "tools": _TOOL_PARAM},
        optional_params={},
        model=model,
        drop_params=False,
    )

    request_data = config._transform_request(
        model=model,
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request_data["additionalModelRequestFields"]["tool_choice"] == {
        "type": "auto",
        "disable_parallel_tool_use": expected_disable,
    }


@pytest.mark.parametrize(
    "tool_choice, expected_tool_config_choice",
    [
        ("auto", {"auto": {}}),
        ("required", {"any": {}}),
        ({"type": "function", "function": {"name": "get_current_weather"}}, {"tool": {"name": "get_current_weather"}}),
    ],
)
def test_parallel_tool_calls_with_explicit_tool_choice_omits_conflicting_type(tool_choice, expected_tool_config_choice):
    config = AmazonConverseConfig()
    model = "us.anthropic.claude-opus-4-8"
    messages = [{"role": "user", "content": "What's the weather in SF and NYC?"}]

    optional_params = config.map_openai_params(
        non_default_params={"parallel_tool_calls": False, "tool_choice": tool_choice, "tools": _TOOL_PARAM},
        optional_params={},
        model=model,
        drop_params=False,
    )

    request_data = config._transform_request(
        model=model,
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request_data["toolConfig"]["toolChoice"] == expected_tool_config_choice
    assert request_data["additionalModelRequestFields"]["tool_choice"] == {"disable_parallel_tool_use": True}


def test_tool_choice_type_kept_when_no_tool_config_choice_conflicts():
    config = AmazonConverseConfig()
    model = "us.anthropic.claude-opus-4-8"

    optional_params = config.map_openai_params(
        non_default_params={"parallel_tool_calls": False, "tools": _TOOL_PARAM},
        optional_params={},
        model=model,
        drop_params=False,
    )

    request_data = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "What's the weather in SF and NYC?"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "toolChoice" not in request_data["toolConfig"]
    assert request_data["additionalModelRequestFields"]["tool_choice"] == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    }


def test_drop_tool_choice_type_leaves_other_passthrough_fields_untouched():
    additional_request_params = {
        "tool_choice": {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": True},
        "anthropic_beta": ["some-beta"],
    }

    AmazonConverseConfig._drop_tool_choice_type_conflicting_with_tool_config(additional_request_params)

    assert additional_request_params == {
        "tool_choice": {"name": "get_weather", "disable_parallel_tool_use": True},
        "anthropic_beta": ["some-beta"],
    }


def test_parallel_tool_use_merge_preserves_user_tool_choice_type():
    merged = AmazonConverseConfig._merge_parallel_tool_use_config(
        {"tool_choice": {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": False}},
        {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}},
    )

    assert merged["tool_choice"] == {
        "type": "tool",
        "name": "get_weather",
        "disable_parallel_tool_use": True,
    }


class TestBedrockMinThinkingBudgetTokens:
    """Test that thinking.budget_tokens is clamped to the Bedrock minimum (1024)."""

    def _map_params(self, thinking_value, model="anthropic.claude-sonnet-4-5-20250929-v1:0"):
        """Helper to call map_openai_params with the given thinking value."""
        config = AmazonConverseConfig()
        non_default_params = {"thinking": thinking_value}
        optional_params = {"thinking": thinking_value}
        return config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model=model,
            drop_params=False,
        )

    def test_budget_tokens_below_minimum_is_clamped(self):
        """budget_tokens < 1024 should be clamped to 1024."""
        result = self._map_params({"type": "enabled", "budget_tokens": 499})
        assert result["thinking"]["budget_tokens"] == 1024

    def test_budget_tokens_at_minimum_is_unchanged(self):
        """budget_tokens == 1024 should remain 1024."""
        result = self._map_params({"type": "enabled", "budget_tokens": 1024})
        assert result["thinking"]["budget_tokens"] == 1024

    def test_budget_tokens_above_minimum_is_unchanged(self):
        """budget_tokens > 1024 should remain unchanged."""
        result = self._map_params({"type": "enabled", "budget_tokens": 2048})
        assert result["thinking"]["budget_tokens"] == 2048

    def test_no_thinking_param_does_not_error(self):
        """When thinking is not provided, map_openai_params should not raise."""
        config = AmazonConverseConfig()
        result = config.map_openai_params(
            non_default_params={},
            optional_params={},
            model="anthropic.claude-sonnet-4-5-20250929-v1:0",
            drop_params=False,
        )
        assert "thinking" not in result or result.get("thinking") is None


def test_transform_response_with_both_json_tool_call_and_real_tool():
    """
    When Bedrock returns BOTH json_tool_call AND a real tool (get_weather),
    only the real tool should remain in tool_calls. The json_tool_call should be filtered out.
    Fixes https://github.com/BerriAI/litellm/issues/18381
    """
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    response_json = {
        "metrics": {"latencyMs": 200},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_json_001",
                            "name": "json_tool_call",
                            "input": {
                                "Current_Temperature": 62,
                                "Weather_Explanation": "Mild and cool.",
                            },
                        }
                    },
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_weather_001",
                            "name": "get_weather",
                            "input": {
                                "location": "San Francisco, CA",
                                "unit": "fahrenheit",
                            },
                        }
                    },
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 100,
            "outputTokens": 50,
            "totalTokens": 150,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    model_response = ModelResponse()
    optional_params = {"json_mode": True}

    result = config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=model_response,
        stream=False,
        logging_obj=None,
        optional_params=optional_params,
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )

    # Only real tool should remain
    assert result.choices[0].message.tool_calls is not None
    assert len(result.choices[0].message.tool_calls) == 1
    assert result.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert (
        result.choices[0].message.tool_calls[0].function.arguments
        == '{"location": "San Francisco, CA", "unit": "fahrenheit"}'
    )

    # json_tool_call content should be preserved as message text
    content = result.choices[0].message.content
    assert content is not None
    parsed = json.loads(content)
    assert parsed["Current_Temperature"] == 62
    assert parsed["Weather_Explanation"] == "Mild and cool."


def test_transform_response_does_not_mutate_optional_params():
    """
    Verify that optional_params still contains json_mode after _transform_response.
    Previously, .pop() was used which mutated the caller's dict.
    """
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    response_json = {
        "metrics": {"latencyMs": 50},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_001",
                            "name": "json_tool_call",
                            "input": {"result": "ok"},
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 5,
            "totalTokens": 15,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    model_response = ModelResponse()
    optional_params = {"json_mode": True, "other_key": "value"}

    config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=model_response,
        stream=False,
        logging_obj=None,
        optional_params=optional_params,
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )

    # json_mode should still be in optional_params (not popped)
    assert "json_mode" in optional_params
    assert optional_params["json_mode"] is True
    assert optional_params["other_key"] == "value"


def test_streaming_filters_json_tool_call_with_real_tools():
    """
    Simulate streaming chunks where both json_tool_call and a real tool arrive.
    Verify json_tool_call chunks are converted to text content while real tool
    chunks pass through normally.
    """
    from litellm.llms.bedrock.chat.invoke_handler import AWSEventStreamDecoder
    from litellm.types.llms.bedrock import (
        ContentBlockDeltaEvent,
        ContentBlockStartEvent,
    )

    decoder = AWSEventStreamDecoder(model="test-model", json_mode=True)

    # Chunk 1: json_tool_call start
    json_start = ContentBlockStartEvent(
        toolUse={
            "toolUseId": "tooluse_json_001",
            "name": "json_tool_call",
        }
    )
    tool_use_1, _, _ = decoder._handle_converse_start_event(json_start)
    # json_tool_call start should be suppressed (return None tool_use)
    assert tool_use_1 is None
    # tool_calls_index should NOT have been incremented
    assert decoder.tool_calls_index is None

    # Chunk 2: json_tool_call delta — should become text, not tool_use
    json_delta = ContentBlockDeltaEvent(toolUse={"input": '{"temp": 62}'})
    text_2, tool_use_2, _, _, _ = decoder._handle_converse_delta_event(json_delta, index=0)
    assert text_2 == '{"temp": 62}'
    assert tool_use_2 is None

    # Chunk 3: json_tool_call stop
    stop_tool = decoder._handle_converse_stop_event(index=0)
    assert stop_tool is None
    # _current_tool_name should be reset
    assert decoder._current_tool_name is None

    # Chunk 4: real tool start
    real_start = ContentBlockStartEvent(
        toolUse={
            "toolUseId": "tooluse_weather_001",
            "name": "get_weather",
        }
    )
    tool_use_4, _, _ = decoder._handle_converse_start_event(real_start)
    assert tool_use_4 is not None
    assert tool_use_4["function"]["name"] == "get_weather"
    assert decoder.tool_calls_index == 0

    # Chunk 5: real tool delta
    real_delta = ContentBlockDeltaEvent(toolUse={"input": '{"location": "SF"}'})
    text_5, tool_use_5, _, _, _ = decoder._handle_converse_delta_event(real_delta, index=1)
    assert text_5 == ""
    assert tool_use_5 is not None
    assert tool_use_5["function"]["arguments"] == '{"location": "SF"}'


def test_streaming_without_json_mode_passes_all_tools():
    """
    Verify backward compatibility: when json_mode=False, all tools
    (including json_tool_call if present) pass through unchanged.
    """
    from litellm.llms.bedrock.chat.invoke_handler import AWSEventStreamDecoder
    from litellm.types.llms.bedrock import (
        ContentBlockDeltaEvent,
        ContentBlockStartEvent,
    )

    decoder = AWSEventStreamDecoder(model="test-model", json_mode=False)

    # json_tool_call start — should pass through when json_mode=False
    json_start = ContentBlockStartEvent(
        toolUse={
            "toolUseId": "tooluse_json_001",
            "name": "json_tool_call",
        }
    )
    tool_use, _, _ = decoder._handle_converse_start_event(json_start)
    assert tool_use is not None
    assert tool_use["function"]["name"] == "json_tool_call"
    assert decoder.tool_calls_index == 0

    # json_tool_call delta — should be a tool_use, not text
    json_delta = ContentBlockDeltaEvent(toolUse={"input": '{"data": 1}'})
    text, tool_use_delta, _, _, _ = decoder._handle_converse_delta_event(json_delta, index=0)
    assert text == ""
    assert tool_use_delta is not None
    assert tool_use_delta["function"]["arguments"] == '{"data": 1}'


def test_cache_control_injection_tool_config():
    """Test that cache_control_injection_points with location=tool_config appends cachePoint to tools."""
    config = AmazonConverseConfig()
    messages = [
        {"role": "user", "content": "What is the weather?"},
    ]
    optional_params = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"},
                        },
                        "required": ["location"],
                    },
                },
            }
        ],
        "cache_control_injection_points": [
            {"location": "tool_config"},
        ],
    }
    result = config._transform_request(
        model="anthropic.claude-3-5-haiku-20241022-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
    )
    tool_config = result["toolConfig"]
    tools = tool_config["tools"]
    # Last element should be a cachePoint block
    assert tools[-1] == {"cachePoint": {"type": "default"}}
    # First element should be the actual tool
    assert "toolSpec" in tools[0]


@pytest.mark.parametrize(
    "model", ["amazon.nova-lite-v1:0", "us.amazon.nova-2-lite-v1:0", "us-east-1/amazon.nova-pro-v1:0"]
)
def test_nova_caches_marked_system_and_messages_but_never_tools(model):
    cache_control = {"type": "ephemeral"}
    request = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "notes", "cache_control": cache_control}]},
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": cache_control}]},
        ],
        optional_params={
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "f", "parameters": {"type": "object", "properties": {}}},
                    "cache_control": cache_control,
                }
            ]
        },
        litellm_params={},
    )

    cache_point = {"cachePoint": {"type": "default"}}
    assert request["system"] == [{"text": "notes"}, cache_point]
    assert request["messages"] == [{"role": "user", "content": [{"text": "hi"}, cache_point]}]
    assert [tuple(tool) for tool in request["toolConfig"]["tools"]] == [("toolSpec",)]


@pytest.mark.parametrize(
    ("model", "model_info", "expected_tool_keys"),
    [
        pytest.param("xx.amazon.nova-9-test-v1:0", None, [("toolSpec",)], id="nova-missing-from-the-cost-map"),
        pytest.param(
            "nova/arn:aws:bedrock:us-east-1:123456789012:custom-model-deployment/abc",
            None,
            [("toolSpec",)],
            id="custom-nova-route",
        ),
        pytest.param(
            "nova-2/arn:aws:bedrock:us-east-1:123456789012:custom-model-deployment/abc",
            None,
            [("toolSpec",)],
            id="custom-nova-2-route",
        ),
        pytest.param(
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc",
            {"supports_bedrock_tool_cache_point": False},
            [("toolSpec",)],
            id="deployment-declares-no-tool-cache-points",
        ),
        pytest.param(
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc",
            None,
            [("toolSpec",), ("cachePoint",)],
            id="undeclared-profile-keeps-tool-cache-points",
        ),
    ],
)
def test_tool_cache_point_follows_the_declared_flag_before_the_model_name(model, model_info, expected_tool_keys):
    request = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "f", "parameters": {"type": "object", "properties": {}}},
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        },
        litellm_params={} if model_info is None else {"model_info": model_info},
    )

    assert [tuple(tool) for tool in request["toolConfig"]["tools"]] == expected_tool_keys


def test_cache_control_injection_tool_config_no_tools():
    """Test that tool_config injection is ignored when no tools are provided."""
    config = AmazonConverseConfig()
    messages = [
        {"role": "user", "content": "Hello"},
    ]
    optional_params = {
        "cache_control_injection_points": [
            {"location": "tool_config"},
        ],
    }
    result = config._transform_request(
        model="anthropic.claude-3-5-haiku-20241022-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
    )
    assert "toolConfig" not in result


def test_cache_control_injection_tool_config_not_added_without_injection_point():
    """Test that cachePoint is NOT appended when cache_control_injection_points doesn't include tool_config."""
    config = AmazonConverseConfig()
    messages = [
        {"role": "user", "content": "What is the weather?"},
    ]
    optional_params = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                },
            }
        ],
        "cache_control_injection_points": [
            {"location": "message", "role": "system"},
        ],
    }
    result = config._transform_request(
        model="anthropic.claude-3-5-haiku-20241022-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
    )
    tools = result["toolConfig"]["tools"]
    # No cachePoint should be appended
    assert all("cachePoint" not in tool for tool in tools)


def test_cache_control_injection_tool_config_honors_ttl_for_supported_model(monkeypatch):
    """
    Regression test: cache_control_injection_points with location=tool_config
    must honor the requested `control.ttl`, mirroring the message/system
    cache_control behavior, instead of always emitting a bare
    {"type": "default"} cachePoint with no ttl.

    Forces the bundled local cost map so `supports_bedrock_prompt_cache_ttl` (which
    reads `cache_creation_input_token_cost_above_1hr` from litellm.model_cost)
    sees this branch's pricing data rather than the network-fetched `main`
    copy, which lacks it until merge.
    """
    old_env = os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP")
    old_cost = litellm.model_cost
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")
    try:
        config = AmazonConverseConfig()
        messages = [
            {"role": "user", "content": "What is the weather?"},
        ]
        optional_params = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                            "required": ["location"],
                        },
                    },
                }
            ],
            "cache_control_injection_points": [
                {"location": "tool_config", "control": {"type": "ephemeral", "ttl": "1h"}},
            ],
        }
        result = config._transform_request(
            model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
        )
        tools = result["toolConfig"]["tools"]
        assert tools[-1] == {"cachePoint": {"type": "default", "ttl": "1h"}}
    finally:
        litellm.model_cost = old_cost
        if old_env is None:
            os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
        else:
            monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", old_env)


def test_cache_control_injection_tool_config_honors_ttl_for_regional_model_lacking_own_pricing(monkeypatch):
    """
    Regression test: a regional pricing entry that omits
    `cache_creation_input_token_cost_above_1hr` (e.g. `jp.anthropic.claude-opus-4-7`)
    must not shadow the base model entry that carries it; the requested ttl
    survives through the base-model fallback.
    """
    old_env = os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP")
    old_cost = litellm.model_cost
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    cost_map = dict(litellm.get_model_cost_map(url=""))
    cost_map["jp.anthropic.claude-opus-4-7"] = {
        k: v
        for k, v in cost_map["jp.anthropic.claude-opus-4-7"].items()
        if k != "cache_creation_input_token_cost_above_1hr"
    }
    litellm.model_cost = cost_map
    try:
        assert "cache_creation_input_token_cost_above_1hr" in litellm.model_cost["anthropic.claude-opus-4-7"]
        config = AmazonConverseConfig()
        messages = [
            {"role": "user", "content": "What is the weather?"},
        ]
        optional_params = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a location",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                            "required": ["location"],
                        },
                    },
                }
            ],
            "cache_control_injection_points": [
                {"location": "tool_config", "control": {"type": "ephemeral", "ttl": "1h"}},
            ],
        }
        result = config._transform_request(
            model="jp.anthropic.claude-opus-4-7",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
        )
        tools = result["toolConfig"]["tools"]
        assert tools[-1] == {"cachePoint": {"type": "default", "ttl": "1h"}}
    finally:
        litellm.model_cost = old_cost
        if old_env is None:
            os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
        else:
            monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", old_env)


_FIVE_MINUTES: Final = {"type": "ephemeral", "ttl": "5m"}
_KEPT_CACHE_POINTS: Final = (
    {"type": "default", "ttl": "1h"},
    {"type": "default", "ttl": "5m"},
    {"type": "default", "ttl": "1h"},
    {"type": "default", "ttl": "1h"},
)
_UNTIMED_CACHE_POINTS: Final = ({"type": "default"},) * 4
_CACHED_HOUR_PRICED_ROW: Final = {**ONE_HOUR_CACHE_WRITE_PRICE, "supports_prompt_caching": True}
_TTL_FLAG: Final = "bedrock_supports_prompt_cache_ttl"
_TTL_SUPPORT_CASES: Final = (
    pytest.param(dict(ONE_HOUR_CACHE_WRITE_PRICE), {}, False, id="deployment-hour-price-alone"),
    pytest.param({_TTL_FLAG: True}, {}, True, id="deployment-declares-support"),
    pytest.param(
        {_TTL_FLAG: False},
        {BEDROCK_TTL_PROBE: _CACHED_HOUR_PRICED_ROW},
        False,
        id="deployment-declares-none-over-the-map-price",
    ),
    pytest.param(None, {BEDROCK_TTL_PROBE: _CACHED_HOUR_PRICED_ROW}, True, id="map-prices-the-hour"),
    pytest.param(
        None, {BEDROCK_TTL_PROBE: {_TTL_FLAG: True, "supports_prompt_caching": True}}, True, id="map-flag-without-price"
    ),
    pytest.param(
        None,
        {BEDROCK_TTL_PROBE: {**_CACHED_HOUR_PRICED_ROW, _TTL_FLAG: False}},
        False,
        id="map-flag-off-over-its-price",
    ),
    pytest.param(None, {}, False, id="neither"),
)
_LOOKUP_TOOL: Final = {
    "type": "function",
    "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
}


@pytest.mark.parametrize(("model_info", "map_rows", "supported"), _TTL_SUPPORT_CASES)
def test_converse_cache_points_keep_ttls_where_the_deployment_or_the_map_supports_them(
    map_bedrock_rows: Callable[[Mapping[str, Mapping[str, object]]], None],
    model_info: Mapping[str, object] | None,
    map_rows: Mapping[str, Mapping[str, object]],
    supported: bool,
) -> None:
    map_bedrock_rows(map_rows)

    request: Final = AmazonConverseConfig()._transform_request(
        model=f"us.{BEDROCK_TTL_PROBE}",
        messages=[
            {
                "role": "system",
                "content": [{"type": "text", "text": "sys", "cache_control": dict(_CACHED_FOR_AN_HOUR)}],
            },
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": dict(_FIVE_MINUTES)}]},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "tooluse_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "tooluse_1",
                "content": [{"type": "text", "text": "Sunny", "cache_control": dict(_CACHED_FOR_AN_HOUR)}],
            },
        ],
        optional_params={"tools": [{**_LOOKUP_TOOL, "cache_control": dict(_CACHED_FOR_AN_HOUR)}]},
        litellm_params={} if model_info is None else {"model_info": dict(model_info)},
    )

    sent: Final = (
        *_cache_points(request["system"]),
        *_cache_points(request["messages"]),
        *_cache_points(request["toolConfig"]["tools"]),
    )
    assert sent == (_KEPT_CACHE_POINTS if supported else _UNTIMED_CACHE_POINTS)


@pytest.mark.parametrize(("model_info", "map_rows", "supported"), _TTL_SUPPORT_CASES)
def test_cache_control_injection_tool_config_keeps_its_ttl_where_the_deployment_or_the_map_supports_it(
    map_bedrock_rows: Callable[[Mapping[str, Mapping[str, object]]], None],
    model_info: Mapping[str, object] | None,
    map_rows: Mapping[str, Mapping[str, object]],
    supported: bool,
) -> None:
    map_bedrock_rows(map_rows)

    request: Final = AmazonConverseConfig()._transform_request(
        model=f"us.{BEDROCK_TTL_PROBE}",
        messages=[{"role": "user", "content": "What is the weather?"}],
        optional_params={
            "tools": [dict(_LOOKUP_TOOL)],
            "cache_control_injection_points": [{"location": "tool_config", "control": dict(_CACHED_FOR_AN_HOUR)}],
        },
        litellm_params={} if model_info is None else {"model_info": dict(model_info)},
    )

    assert request["toolConfig"]["tools"][-1] == {
        "cachePoint": {"type": "default", "ttl": "1h"} if supported else {"type": "default"}
    }


def test_cache_control_injection_tool_config_drops_ttl_for_unsupported_model():
    """
    Models that don't support extended TTL caching (only Claude 4.5+ on
    Bedrock does) must fall back to the default cachePoint with no ttl,
    even if the caller requested one, matching message/system behavior.
    """
    config = AmazonConverseConfig()
    messages = [
        {"role": "user", "content": "What is the weather?"},
    ]
    optional_params = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                },
            }
        ],
        "cache_control_injection_points": [
            {"location": "tool_config", "control": {"type": "ephemeral", "ttl": "1h"}},
        ],
    }
    result = config._transform_request(
        model="anthropic.claude-3-5-haiku-20241022-v1:0",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
    )
    tools = result["toolConfig"]["tools"]
    assert tools[-1] == {"cachePoint": {"type": "default"}}


@pytest.mark.parametrize(
    ("model", "expects_cache_points"),
    [
        pytest.param("nvidia.nemotron-super-3-120b", False, id="mapped-model-without-prompt-caching"),
        pytest.param("us.nvidia.nemotron-super-3-120b", False, id="regional-prefix-resolves-through-base-model"),
        pytest.param(
            "us.anthropic.claude-3-5-sonnet-20240620-v1:0", False, id="claude-named-but-not-caching-on-bedrock"
        ),
        pytest.param("us.anthropic.claude-sonnet-4-5-20250929-v1:0", True, id="mapped-model-with-prompt-caching"),
        pytest.param(
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
            True,
            id="unmapped-arn-keeps-emitting",
        ),
        pytest.param("global.openai.gpt-6-astra", False, id="openai-family-implicit-caching-only"),
        pytest.param("openai.gpt-oss-120b-1:0", False, id="openai-gpt-oss"),
        pytest.param("us.openai.gpt-99-unmapped", False, id="unmapped-openai-family-still-suppressed"),
        pytest.param("us.moonshotai.kimi-k3", False, id="kimi-k3-prices-cached-tokens-but-rejects-cachepoint"),
        pytest.param("global.moonshotai.kimi-k3", False, id="kimi-k3-global-profile"),
        pytest.param("us-east-1/us.moonshotai.kimi-k3", False, id="kimi-k3-regional-route-resolves-through-profile"),
    ],
)
def test_cache_points_emitted_only_for_models_that_support_prompt_caching(model, expects_cache_points, monkeypatch):
    """Bedrock rejects cachePoint blocks for models without prompt caching support
    ("You invoked an unsupported model or your request did not allow prompt caching")
    and for models that price cached tokens yet take the marker only on their native
    endpoints ("This model doesn't support the cachePoint field", Kimi K3), and clients
    like Claude Code attach cache_control to every request, so a map-known model without
    the capability must not receive them on system, message, or tool blocks. Unmapped ids
    (application inference profile ARNs, models newer than the map) keep emitting so
    existing caching setups never silently degrade."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    body = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]},
        ],
        optional_params={
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        },
        litellm_params={},
        headers={},
    )

    assert ("cachePoint" in json.dumps(body["system"])) is expects_cache_points
    assert ("cachePoint" in json.dumps(body["messages"])) is expects_cache_points
    assert ("cachePoint" in json.dumps(body["toolConfig"])) is expects_cache_points
    assert body["system"][0]["text"] == "sys"
    assert body["messages"][0]["content"][0]["text"] == "hi"
    assert body["toolConfig"]["tools"][0]["toolSpec"]["name"] == "get_weather"


def test_tool_config_cachepoint_not_placed_or_credited_for_model_without_prompt_caching(monkeypatch):
    """The tool_config injection point must stand down with the rest of the cachePoint
    emission when the model cannot cache, and spend attribution must not credit the
    gateway for a breakpoint that was never placed."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))

    bucket: dict = {"user_api_key": "sk-test"}
    data = AmazonConverseConfig()._transform_request_helper(
        model="nvidia.nemotron-super-3-120b",
        system_content_blocks=[],
        optional_params={
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"location": {"type": "string"}},
                            "required": ["location"],
                        },
                    },
                }
            ],
            "cache_control_injection_points": [{"location": "tool_config"}],
        },
        messages=[{"role": "user", "content": "hi"}],
        litellm_params={"metadata": bucket, "litellm_metadata": None, "model_info": {"id": "dep-bedrock"}},
    )

    assert "cachePoint" not in json.dumps(data.get("toolConfig", {}))
    assert "litellm_gateway_injected_cache" not in bucket


def test_transform_response_finish_reason_stop_when_json_mode_filters_all_tools():
    """
    When json_mode is True and _filter_json_mode_tools strips all synthetic
    tool calls, finish_reason should be "stop", not "tool_calls".

    Bedrock returns stopReason="tool_use" for json_tool_call responses.
    After filtering, the response is plain JSON content and should not look
    like a pending tool invocation to callers.
    """
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    response_json = {
        "metrics": {"latencyMs": 100},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_001",
                            "name": "json_tool_call",
                            "input": {
                                "facts": ["Bob is a software engineer"],
                            },
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 50,
            "outputTokens": 20,
            "totalTokens": 70,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    model_response = ModelResponse()

    # Simulate what happens when json_tool_call was injected for a
    # json_schema request: optional_params has the synthetic tool
    optional_params = {
        "json_mode": True,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "json_tool_call",
                    "parameters": {
                        "type": "object",
                        "additionalProperties": True,
                        "properties": {},
                    },
                },
            }
        ],
    }

    result = config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=model_response,
        stream=False,
        logging_obj=None,
        optional_params=optional_params,
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )

    # Content should have the JSON from the tool call arguments
    content = result.choices[0].message.content
    assert content is not None
    parsed = json.loads(content)
    assert parsed["facts"] == ["Bob is a software engineer"]

    # No tool_calls on the message
    assert result.choices[0].message.tool_calls is None

    # finish_reason must be "stop", not "tool_calls"
    assert result.choices[0].finish_reason == "stop"


def _transform_json_mode_content_blocks(content: list[dict[str, object]]) -> ModelResponse:
    response_json: Final = {
        "metrics": {"latencyMs": 100},
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 50,
            "outputTokens": 20,
            "totalTokens": 70,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    class MockResponse:
        def json(self) -> dict[str, object]:
            return response_json

        @property
        def text(self) -> str:
            return json.dumps(response_json)

    return AmazonConverseConfig()._transform_response(
        model="bedrock/us.anthropic.claude-haiku-5-5",
        response=MockResponse(),
        model_response=ModelResponse(),
        stream=False,
        logging_obj=None,
        optional_params={"json_mode": True},
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )


def test_bedrock_json_mode_preserves_nonblank_text_before_json_tool_call():
    preamble: Final = "Let me calculate the usable items. "
    result: Final = _transform_json_mode_content_blocks(
        [
            {"text": preamble},
            {
                "toolUse": {
                    "toolUseId": "tooluse_json_001",
                    "name": "json_tool_call",
                    "input": {"answer": 42},
                }
            },
        ]
    )

    message: Final = result.choices[0].message
    assert message.content == '{"answer": 42}'
    assert message.provider_specific_fields["json_mode_preamble_text"] == preamble


def test_bedrock_json_mode_fake_stream_preserves_preamble_in_chunks() -> None:
    preamble: Final = "Let me calculate the usable items. "
    response_json: Final = {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"text": preamble},
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_json_001",
                            "name": "json_tool_call",
                            "input": {"answer": 42},
                        }
                    },
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 50, "outputTokens": 20, "totalTokens": 70},
    }

    def respond(request: httpx.Request) -> httpx.Response:
        request_body: Final = cast(RequestObject, json.loads(request.content))
        tool_config: Final = request_body.get("toolConfig")
        assert tool_config is not None
        assert [tool["toolSpec"]["name"] for tool in tool_config["tools"]] == ["json_tool_call"]
        return httpx.Response(200, json=response_json, request=request)

    model: Final = "bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0"
    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond)))
    stream: Final = completion(
        model=model,
        messages=[{"role": "user", "content": "How many usable items are there?"}],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "integer"}},
                    "required": ["answer"],
                    "additionalProperties": False,
                },
            },
        },
        thinking={"type": "enabled", "budget_tokens": 1024},
        max_tokens=2048,
        stream=True,
        aws_access_key_id="fake",
        aws_secret_access_key="fake",
        aws_region_name="us-east-1",
        client=client,
    )
    chunks: Final = list(cast(Iterable[ModelResponseStream], stream))

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == '{"answer": 42}'
    provider_fields_adapter: Final = TypeAdapter(Mapping[str, object])
    provider_fields: Final = tuple(
        provider_fields_adapter.validate_python(chunk.choices[0].delta.provider_specific_fields or {})
        for chunk in chunks
        if chunk.choices
    )
    assert any(fields.get("json_mode_preamble_text") == preamble for fields in provider_fields)


def test_bedrock_json_mode_omits_whitespace_only_preamble():
    result: Final = _transform_json_mode_content_blocks(
        [
            {"text": " \n\t"},
            {
                "toolUse": {
                    "toolUseId": "tooluse_json_001",
                    "name": "json_tool_call",
                    "input": {"answer": 42},
                }
            },
        ]
    )

    message: Final = result.choices[0].message
    assert message.content == '{"answer": 42}'
    assert "json_mode_preamble_text" not in (message.provider_specific_fields or {})


def test_bedrock_json_mode_preamble_preserves_reasoning_content_fields():
    reasoning_content: Final = {"reasoningText": {"text": "The answer is 42.", "signature": "signature-1"}}
    preamble: Final = "Here is the result. "
    result: Final = _transform_json_mode_content_blocks(
        [
            {"reasoningContent": reasoning_content},
            {"text": preamble},
            {
                "toolUse": {
                    "toolUseId": "tooluse_json_001",
                    "name": "json_tool_call",
                    "input": {"answer": 42},
                }
            },
        ]
    )

    message: Final = result.choices[0].message
    assert message.content == '{"answer": 42}'
    assert message.provider_specific_fields["json_mode_preamble_text"] == preamble
    assert message.provider_specific_fields["reasoningContentBlocks"] == [reasoning_content]


def test_transform_response_json_mode_truncated_tool_call_keeps_length_finish_reason():
    """
    When json_mode filters out the synthetic json_tool_call but Bedrock
    stopped on max_tokens, finish_reason must stay "length", not be
    downgraded to "stop" — otherwise truncated structured output looks
    completed.
    """
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    response_json = {
        "metrics": {"latencyMs": 100},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tooluse_001",
                            "name": "json_tool_call",
                            "input": {"a": "cut"},
                        }
                    }
                ],
            }
        },
        "stopReason": "max_tokens",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 60,
            "totalTokens": 70,
        },
    }

    class MockResponse:
        def json(self) -> dict[str, object]:
            return response_json

        @property
        def text(self) -> str:
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    model_response = ModelResponse()

    result = config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=model_response,
        stream=False,
        logging_obj=None,
        optional_params={"json_mode": True},
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )

    assert result.choices[0].finish_reason == "length"


def test_transform_response_citations_content_maps_to_annotations():
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    response_json = {
        "metrics": {"latencyMs": 100},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "citationsContent": {
                            "content": [
                                {
                                    "text": "Example Corp is a company that makes calls to Bedrock using passthrough APIs via LiteLLM"
                                }
                            ],
                            "citations": [
                                {
                                    "location": {
                                        "searchResultLocation": {
                                            "start": 0,
                                            "end": 42,
                                            "searchResultIndex": 0,
                                        }
                                    },
                                    "source": "https://www.example.com/about",
                                    "title": "About Example Corp",
                                }
                            ],
                        }
                    },
                    {"text": "."},
                ],
            }
        },
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 5,
            "totalTokens": 15,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    model_response = ModelResponse()

    result = config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=model_response,
        stream=False,
        logging_obj=None,
        optional_params={},
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )

    message = result.choices[0].message
    cited = "Example Corp is a company that makes calls to Bedrock using passthrough APIs via LiteLLM"
    assert message.content == cited + "."
    assert message.annotations is not None
    assert len(message.annotations) == 1
    annotation = message.annotations[0]
    assert annotation["type"] == "url_citation"
    assert annotation["url_citation"]["start_index"] == 0
    assert annotation["url_citation"]["end_index"] == len(cited)
    assert annotation["url_citation"]["title"] == "About Example Corp"
    assert annotation["url_citation"]["url"] == "https://www.example.com/about"


def _converse_response_with_content(content: list[dict[str, object]]) -> dict[str, object]:
    return {
        "metrics": {"latencyMs": 100},
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }


def _transform_converse_response(response_json: dict[str, object]) -> ModelResponse:
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    return AmazonConverseConfig()._transform_response(
        model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        response=httpx.Response(200, json=response_json),
        model_response=ModelResponse(),
        stream=False,
        logging_obj=None,
        optional_params={},
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )


def _search_result_citation(source_text: str, search_result_index: int, start: int, end: int) -> dict[str, object]:
    return {
        "title": f"Source {search_result_index}",
        "source": f"https://docs.example.com/{search_result_index}",
        "sourceContent": [{"text": source_text}],
        "location": {"searchResultLocation": {"searchResultIndex": search_result_index, "start": start, "end": end}},
    }


def test_transform_response_interleaved_citations_keep_cited_text_and_span_each_phrase():
    """Regression LIT-11832 / LIT-11833: text and citationsContent blocks interleave, the cited
    phrases are part of the answer, and each annotation spans its cited phrase in the final content."""
    first_cited: Final = "XX makes calls to Bedrock via LiteLLM"
    second_cited: Final = "it uses passthrough APIs"
    first_citation: Final = _search_result_citation("XX makes calls to Bedrock via LiteLLM.", 0, 0, 1)
    second_citations: Final = [
        _search_result_citation("It uses passthrough APIs.", 0, 1, 2),
        _search_result_citation("Passthrough APIs are used.", 1, 0, 1),
    ]
    content_blocks: Final = [
        {"text": "Based on the documentation: "},
        {"citationsContent": {"content": [{"text": first_cited}], "citations": [first_citation]}},
        {"text": ", and "},
        {"citationsContent": {"content": [{"text": second_cited}], "citations": second_citations}},
        {"text": "."},
    ]

    message: Final = _transform_converse_response(_converse_response_with_content(content_blocks)).choices[0].message

    assert message.content == (
        "Based on the documentation: XX makes calls to Bedrock via LiteLLM, and it uses passthrough APIs."
    )
    first_start: Final = message.content.index(first_cited)
    second_start: Final = message.content.index(second_cited)
    assert message.annotations == [
        {
            "type": "url_citation",
            "url_citation": {
                "start_index": start,
                "end_index": start + len(cited),
                "title": citation["title"],
                "url": citation["source"],
            },
        }
        for start, cited, citation in [
            (first_start, first_cited, first_citation),
            (second_start, second_cited, second_citations[0]),
            (second_start, second_cited, second_citations[1]),
        ]
    ]
    assert [
        message.content[a["url_citation"]["start_index"] : a["url_citation"]["end_index"]] for a in message.annotations
    ] == [first_cited, second_cited, second_cited]
    assert message.provider_specific_fields["citationsContent"] == [
        content_blocks[1]["citationsContent"],
        content_blocks[3]["citationsContent"],
    ]


def test_bedrock_json_mode_drops_annotations_of_the_cited_preamble():
    """Regression LIT-11832: when json_mode replaces content with the JSON tool arguments, the cited preamble
    moves to provider_specific_fields, so annotations spanning it must not index into the JSON content."""
    cited: Final = "The answer is documented"
    citation: Final = _search_result_citation("The answer is documented.", 0, 0, 1)

    message: Final = (
        _transform_json_mode_content_blocks(
            [
                {"citationsContent": {"content": [{"text": cited}], "citations": [citation]}},
                {"toolUse": {"toolUseId": "tooluse_json_002", "name": "json_tool_call", "input": {"answer": 42}}},
            ]
        )
        .choices[0]
        .message
    )

    assert message.content == '{"answer": 42}'
    assert getattr(message, "annotations", None) is None
    assert message.provider_specific_fields["json_mode_preamble_text"] == cited
    assert message.provider_specific_fields["citationsContent"] == [
        {"content": [{"text": cited}], "citations": [citation]}
    ]


def _url_annotation(start: int, end: int, url: str) -> dict[str, object]:
    return {"type": "url_citation", "url_citation": {"start_index": start, "end_index": end, "title": "", "url": url}}


@pytest.mark.parametrize(
    ("citations_block", "expected_content", "expected_annotations"),
    [
        (
            {"content": None, "citations": [{"source": "https://docs.example.com/0"}]},
            "Answer. ",
            [_url_annotation(0, 8, "https://docs.example.com/0")],
        ),
        ({"content": [{"text": "cited"}], "citations": None}, "Answer. cited", None),
        (
            {"content": [{"text": "cited"}], "citations": [{"location": None}]},
            "Answer. cited",
            [_url_annotation(8, 13, "")],
        ),
        (
            {"content": [{"text": "cited"}], "citations": [{"location": {"web": None}}]},
            "Answer. cited",
            [_url_annotation(8, 13, "")],
        ),
    ],
    ids=["null_content", "null_citations", "null_location", "null_web_location"],
)
def test_transform_response_tolerates_null_citation_fields(
    citations_block: dict[str, object], expected_content: str, expected_annotations: list[dict[str, object]] | None
):
    """Regression LIT-11832: Bedrock JSON null inside a citationsContent block must not crash the translation."""
    message: Final = (
        _transform_converse_response(
            _converse_response_with_content([{"text": "Answer. "}, {"citationsContent": citations_block}])
        )
        .choices[0]
        .message
    )

    assert message.content == expected_content
    assert getattr(message, "annotations", None) == expected_annotations


def test_transform_response_web_citation_without_source_uses_location_url():
    cited: Final = "The grounded answer"
    content_blocks: Final = [
        {
            "citationsContent": {
                "content": [{"text": cited}],
                "citations": [
                    {"location": {"web": {"url": "https://news.example.com/a", "domain": "news.example.com"}}}
                ],
            }
        }
    ]

    message: Final = _transform_converse_response(_converse_response_with_content(content_blocks)).choices[0].message

    assert message.content == cited
    assert message.annotations == [
        {
            "type": "url_citation",
            "url_citation": {
                "start_index": 0,
                "end_index": len(cited),
                "title": "",
                "url": "https://news.example.com/a",
            },
        }
    ]


def test_transform_response_text_less_web_citations_span_the_text_before_them():
    """Regression LIT-11833: Nova web grounding sends citationsContent blocks with no text of their own,
    right after the text they support. Each annotation must span that text, not an empty range."""
    first_sentence: Final = "The latest stable version is 3.15.3"
    second_sentence: Final = ". It adds lazy imports"
    content_blocks: Final = [
        {"text": first_sentence},
        {"citationsContent": {"citations": [{"location": {"web": {"url": "https://a.example.com/x"}}}]}},
        {"citationsContent": {"citations": [{"location": {"web": {"url": "https://b.example.com/y"}}}]}},
        {"text": second_sentence},
        {"citationsContent": {"citations": [{"location": {"web": {"url": "https://b.example.com/y"}}}]}},
        {"text": "."},
    ]

    message: Final = _transform_converse_response(_converse_response_with_content(content_blocks)).choices[0].message

    assert message.content == first_sentence + second_sentence + "."
    assert [
        (message.content[a["url_citation"]["start_index"] : a["url_citation"]["end_index"]], a["url_citation"]["url"])
        for a in message.annotations
    ] == [
        (first_sentence, "https://a.example.com/x"),
        (first_sentence, "https://b.example.com/y"),
        (second_sentence, "https://b.example.com/y"),
    ]
    assert message.provider_specific_fields["citationsContent"] == [
        block["citationsContent"] for block in content_blocks if "citationsContent" in block
    ]


def test_transform_response_citation_null_source_title_become_empty_strings():
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    response_json = {
        "metrics": {"latencyMs": 100},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "citationsContent": {
                            "content": [{"text": "Example Corp is a company that makes calls to Bedrock"}],
                            "citations": [
                                {
                                    "location": {
                                        "searchResultLocation": {
                                            "start": 0,
                                            "end": 42,
                                            "searchResultIndex": 0,
                                        }
                                    },
                                    "source": None,
                                    "title": None,
                                }
                            ],
                        }
                    },
                    {"text": "."},
                ],
            }
        },
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 5,
            "totalTokens": 15,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    result = config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=ModelResponse(),
        stream=False,
        logging_obj=None,
        optional_params={},
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )

    message = result.choices[0].message
    annotation = message.annotations[0]
    assert annotation["url_citation"]["url"] == ""
    assert annotation["url_citation"]["title"] == ""


def test_transform_response_citations_offset_tracks_text_only_blocks():
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    leading_text = "First sentence without a citation. "
    cited_text = "Example Corp is a company that makes calls to Bedrock"
    response_json = {
        "metrics": {"latencyMs": 100},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "citationsContent": {
                            "content": [{"text": leading_text}],
                        }
                    },
                    {
                        "citationsContent": {
                            "content": [{"text": cited_text}],
                            "citations": [
                                {
                                    "location": {
                                        "searchResultLocation": {
                                            "start": 0,
                                            "end": len(cited_text),
                                            "searchResultIndex": 0,
                                        }
                                    },
                                    "source": "https://www.example.com/about",
                                    "title": "About Example Corp",
                                }
                            ],
                        }
                    },
                ],
            }
        },
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 5,
            "totalTokens": 15,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    result = config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=ModelResponse(),
        stream=False,
        logging_obj=None,
        optional_params={},
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )

    message = result.choices[0].message
    expected_start = len(leading_text)
    assert message.content == leading_text + cited_text
    assert message.content[expected_start : expected_start + len(cited_text)] == cited_text
    assert message.annotations is not None
    assert len(message.annotations) == 1
    assert message.annotations[0]["url_citation"]["start_index"] == expected_start
    assert message.annotations[0]["url_citation"]["end_index"] == expected_start + len(cited_text)


def test_transform_response_stitches_citations_for_whitespace_punctuation_text():
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.types.utils import ModelResponse

    response_json = {
        "metrics": {"latencyMs": 100},
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "citationsContent": {
                            "content": [
                                {
                                    "text": "Example Corp is a company that makes calls to Bedrock using passthrough APIs via LiteLLM"
                                }
                            ],
                            "citations": [
                                {
                                    "location": {
                                        "searchResultLocation": {
                                            "start": 0,
                                            "end": 42,
                                            "searchResultIndex": 0,
                                        }
                                    },
                                    "source": "https://www.example.com/about",
                                    "title": "About Example Corp",
                                }
                            ],
                        }
                    },
                    {"text": " ."},
                ],
            }
        },
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 5,
            "totalTokens": 15,
            "cacheReadInputTokenCount": 0,
            "cacheReadInputTokens": 0,
            "cacheWriteInputTokenCount": 0,
            "cacheWriteInputTokens": 0,
        },
    }

    class MockResponse:
        def json(self):
            return response_json

        @property
        def text(self):
            return json.dumps(response_json)

    config = AmazonConverseConfig()
    result = config._transform_response(
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        response=MockResponse(),
        model_response=ModelResponse(),
        stream=False,
        logging_obj=None,
        optional_params={},
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )

    message = result.choices[0].message
    cited = "Example Corp is a company that makes calls to Bedrock using passthrough APIs via LiteLLM"
    assert message.content == cited + " ."
    assert message.annotations is not None
    assert len(message.annotations) == 1
    assert message.annotations[0]["url_citation"]["start_index"] == 0
    assert message.annotations[0]["url_citation"]["end_index"] == len(cited)


def test_bedrock_tool_message_openai_file_pdf_becomes_document():
    """
    OpenAI Chat Completions `{type: "file", file: {file_data: "data:application/pdf;...", filename}}`
    inside a tool message content list should translate to a Bedrock
    toolResult.content[].document block.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    pdf_b64 = "JVBERi0xLjQKJeLjz9MK"  # tiny "%PDF-1.4\n" header
    messages = [
        {"role": "user", "content": "Summarize the attached PDF."},
        {
            "tool_call_id": "tooluse_pdf_1",
            "role": "tool",
            "name": "fetch_document",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_data": f"data:application/pdf;base64,{pdf_b64}",
                        "filename": "summary.pdf",
                    },
                },
            ],
        },
    ]

    translated_msg = _bedrock_converse_messages_pt(messages=messages, model="", llm_provider="")

    tool_result = translated_msg[-1]["content"][-1]["toolResult"]
    assert tool_result["toolUseId"] == "tooluse_pdf_1"
    assert len(tool_result["content"]) == 1
    block = tool_result["content"][0]
    assert "document" in block, f"expected document block, got {block}"
    assert block["document"]["format"] == "pdf"
    assert block["document"]["source"]["bytes"] == pdf_b64
    assert block["document"]["name"].startswith("DocumentPDFmessages_")
    assert block["document"]["name"].endswith("_pdf")


def test_bedrock_tool_message_image_url_pdf_data_uri_becomes_document():
    """
    Regression for the processor-returns-document-but-wrapper-drops-it bug:
    when a caller sends a PDF as an `image_url` data URI on the tool-result path,
    BedrockImageProcessor correctly returns a {"document": ...} block, but the
    tool-result wrapper only appended the "image" case, silently dropping documents.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    pdf_b64 = "JVBERi0xLjQKJeLjz9MK"
    messages = [
        {"role": "user", "content": "Summarize the attached PDF."},
        {
            "tool_call_id": "tooluse_pdf_img_1",
            "role": "tool",
            "name": "fetch_document",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:application/pdf;base64,{pdf_b64}",
                    },
                },
            ],
        },
    ]

    translated_msg = _bedrock_converse_messages_pt(messages=messages, model="", llm_provider="")

    tool_result = translated_msg[-1]["content"][-1]["toolResult"]
    assert tool_result["toolUseId"] == "tooluse_pdf_img_1"
    assert len(tool_result["content"]) == 1
    block = tool_result["content"][0]
    assert "document" in block, f"expected document block, got {block}"
    assert block["document"]["format"] == "pdf"
    assert block["document"]["source"]["bytes"] == pdf_b64


def test_bedrock_tool_message_file_id_http_url_becomes_document():
    """
    OpenAI `file.file_id` is a server-side file reference. The Bedrock
    user-message path (_process_file_message at factory.py:4796) accepts either
    `file_data` or `file_id` and forwards to BedrockImageProcessor. The
    tool-result path must match: when `file_id` is an http(s) PDF URL, it
    should resolve to a Bedrock document block, not be silently dropped.
    """
    from unittest.mock import patch

    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockImageProcessor,
        _bedrock_converse_messages_pt,
    )

    pdf_url = "https://example.com/whitepaper.pdf"
    fake_document_block = {
        "document": {
            "format": "pdf",
            "name": "fake_doc",
            "source": {"bytes": "ZmFrZQ=="},
        }
    }
    messages = [
        {"role": "user", "content": "Summarize the attached PDF."},
        {
            "tool_call_id": "tooluse_fid_1",
            "role": "tool",
            "name": "fetch_document",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "file_id": pdf_url,
                        "filename": "whitepaper.pdf",
                    },
                },
            ],
        },
    ]

    with patch.object(
        BedrockImageProcessor,
        "process_image_sync",
        return_value=fake_document_block,
    ) as mock_proc:
        translated_msg = _bedrock_converse_messages_pt(messages=messages, model="", llm_provider="")

    mock_proc.assert_called_once()
    assert mock_proc.call_args.kwargs["image_url"] == pdf_url

    tool_result = translated_msg[-1]["content"][-1]["toolResult"]
    assert len(tool_result["content"]) == 1
    block = tool_result["content"][0]
    assert "document" in block, f"expected document block, got {block}"
    assert block["document"]["source"]["bytes"] == "ZmFrZQ=="


def test_bedrock_tool_message_file_without_data_or_id_raises():
    """
    The user-message path raises BadRequestError when a `type: "file"` block
    has neither `file_data` nor `file_id` (factory.py:4802-4809). The
    tool-result path must match — silently dropping the block makes the model
    see an empty tool result and obscures the caller bug.
    """
    import litellm
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    messages = [
        {"role": "user", "content": "Summarize."},
        {
            "tool_call_id": "tooluse_bad_1",
            "role": "tool",
            "name": "fetch_document",
            "content": [
                {
                    "type": "file",
                    "file": {"filename": "nothing.pdf"},
                },
            ],
        },
    ]

    with pytest.raises(litellm.BadRequestError):
        _bedrock_converse_messages_pt(messages=messages, model="", llm_provider="")


def test_bedrock_tool_message_image_url_png_still_becomes_image():
    """
    Regression: image_url with an image mime type must continue to translate
    to a Bedrock image block (not document). Locks in existing behavior after
    the document-passthrough fix.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABXvMqOgAAAABJRU5ErkJggg=="
    messages = [
        {"role": "user", "content": "Describe the attached image."},
        {
            "tool_call_id": "tooluse_png_1",
            "role": "tool",
            "name": "fetch_image",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{png_b64}",
                    },
                },
            ],
        },
    ]

    translated_msg = _bedrock_converse_messages_pt(messages=messages, model="", llm_provider="")

    tool_result = translated_msg[-1]["content"][-1]["toolResult"]
    assert len(tool_result["content"]) == 1
    block = tool_result["content"][0]
    assert "image" in block, f"expected image block, got {block}"
    assert "document" not in block
    assert block["image"]["format"] == "png"
    assert block["image"]["source"]["bytes"] == png_b64


def _png_tool_messages(text: str | None = None) -> list[AllMessageValues]:
    from litellm.types.llms.openai import (
        ChatCompletionImageObject,
        ChatCompletionImageUrlObject,
        ChatCompletionTextObject,
        ChatCompletionToolMessage,
        ChatCompletionUserMessage,
    )

    png_b64: Final = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABXvMqOgAAAABJRU5ErkJggg=="
    image: Final = ChatCompletionImageObject(
        type="image_url",
        image_url=ChatCompletionImageUrlObject(url=f"data:image/png;base64,{png_b64}"),
    )
    parts: Final = (ChatCompletionTextObject(type="text", text=text), image) if text is not None else (image,)
    user: Final = ChatCompletionUserMessage(role="user", content="Describe the attached image.")
    tool: Final = ChatCompletionToolMessage(role="tool", tool_call_id="tooluse_png_gpt", content=list(parts))
    return [user, tool]


def _gpt_tool_turn(text: str | None) -> list[ContentBlock]:
    from litellm.types.llms.openai import ChatCompletionToolParam, ChatCompletionToolParamFunctionChunk

    fetch_tool: Final = ChatCompletionToolParam(
        type="function",
        function=ChatCompletionToolParamFunctionChunk(
            name="fetch_image",
            description="Returns an image",
            parameters={"type": "object", "properties": {}},
        ),
    )
    body: Final = AmazonConverseConfig()._transform_request(
        model="bedrock/global.openai.gpt-6.1-sol",
        messages=_png_tool_messages(text),
        optional_params={"tools": [fetch_tool]},
        litellm_params={},
        headers={},
    )
    messages: Final = body["messages"]
    assert isinstance(messages, list)
    last: Final = messages[-1]
    assert isinstance(last, dict)
    content: Final = last["content"]
    assert isinstance(content, list)
    return [ContentBlock(**block) for block in content if isinstance(block, dict)]


def test_openai_gpt_tool_result_image_sits_beside_the_tool_result():
    """gpt-6.1-sol rejects an image nested in toolResult.content. The image has to be a sibling block."""
    turn: Final = _gpt_tool_turn("tool image")
    tool_index: Final = next(i for i, block in enumerate(turn) if "toolResult" in block)
    tool_result: Final = turn[tool_index]["toolResult"]
    assert isinstance(tool_result, dict)
    assert tool_result["toolUseId"] == "tooluse_png_gpt"
    assert tool_result["content"] == [{"text": "tool image"}]
    image: Final = turn[tool_index + 1]["image"]
    assert isinstance(image, dict)
    assert image["format"] == "png"


def test_openai_gpt_image_only_tool_result_keeps_a_text_block():
    from litellm.litellm_core_utils.prompt_templates.common_utils import TOOL_RESULT_IMAGE_PLACEHOLDER

    turn: Final = _gpt_tool_turn(None)
    tool_index: Final = next(i for i, block in enumerate(turn) if "toolResult" in block)
    tool_result: Final = turn[tool_index]["toolResult"]
    assert isinstance(tool_result, dict)
    assert tool_result["content"] == [{"text": TOOL_RESULT_IMAGE_PLACEHOLDER}]
    image: Final = turn[tool_index + 1]["image"]
    assert isinstance(image, dict)
    assert image["format"] == "png"


def test_transform_response_does_not_leak_body_on_parse_failure():
    from litellm.llms.bedrock.common_utils import BedrockError

    leaky_body = {"output": {"message": {"content": [{"text": "secret content"}]}}}

    class MockResponse:
        headers = httpx.Headers({"x-amzn-RequestId": "req-parse-failure"})

        def json(self):
            return leaky_body

        @property
        def text(self):
            return json.dumps(leaky_body)

    with patch(
        "litellm.llms.bedrock.chat.converse_transformation.ConverseResponseBlock",
        side_effect=KeyError("missing required field"),
    ):
        with pytest.raises(BedrockError) as exc_info:
            AmazonConverseConfig()._transform_response(
                model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
                response=MockResponse(),
                model_response=ModelResponse(),
                stream=False,
                logging_obj=None,
                optional_params={},
                api_key=None,
                data=None,
                messages=[],
                encoding=None,
            )

    msg = str(exc_info.value)
    assert "secret content" not in msg
    assert "Error converting to valid response block" in msg
    assert exc_info.value.response.headers["x-amzn-requestid"] == "req-parse-failure"


def test_converse_drops_sampling_params_for_models_that_removed_them():
    """Fable 5 / Opus 4.7 / 4.8 reject temperature != 1 and any top_p; with
    drop_params set, converse must drop them instead of forwarding (#30064)."""
    config = AmazonConverseConfig()

    result = config.map_openai_params(
        non_default_params={"temperature": 0.5, "top_p": 0.9},
        optional_params={},
        model="us.anthropic.claude-fable-5",
        drop_params=True,
    )

    assert "temperature" not in result
    assert "topP" not in result


def test_converse_sampling_params_raise_without_drop_params(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AmazonConverseConfig()

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params"):
        config.map_openai_params(
            non_default_params={"temperature": 0.5},
            optional_params={},
            model="global.anthropic.claude-opus-4-8-v1:0",
            drop_params=False,
        )


@pytest.mark.parametrize("row_prefix", ["", "bedrock/"])
@pytest.mark.parametrize("model_id", ["sampling-free-test-model", "us.anthropic.claude-haiku-4-5-20251001-v1:0"])
def test_converse_like_honors_a_sampling_row_registered_under_the_prefixed_name(
    monkeypatch: pytest.MonkeyPatch, row_prefix: str, model_id: str
) -> None:
    model: Final = f"converse_like/{model_id}"
    monkeypatch.setitem(
        litellm.model_cost,
        f"{row_prefix}{model}",
        {
            "litellm_provider": "bedrock_converse",
            "mode": "chat",
            "supports_sampling_params": False,
        },
    )

    dropped: Final = litellm.utils.get_optional_params(
        model=model,
        custom_llm_provider="bedrock",
        temperature=0.2,
        top_p=0.9,
        max_tokens=50,
        drop_params=True,
    )

    assert dropped == {"maxTokens": 50, "stream": False}


@pytest.mark.parametrize("route_prefix", ["", "converse/", "converse_like/"])
def test_every_converse_route_drops_sampling_params_the_cost_map_row_rejects(
    monkeypatch: pytest.MonkeyPatch, route_prefix: str
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "sampling-free-test-model",
        {"litellm_provider": "bedrock_converse", "mode": "chat", "supports_sampling_params": False},
    )
    model: Final = f"{route_prefix}sampling-free-test-model"

    dropped: Final = litellm.utils.get_optional_params(
        model=model,
        custom_llm_provider="bedrock",
        temperature=0.2,
        top_p=0.9,
        max_tokens=50,
        drop_params=True,
    )

    assert dropped == {"maxTokens": 50, "stream": False}, f"{model} forwarded sampling params: {dropped}"
    with pytest.raises(litellm.utils.UnsupportedParamsError, match="temperature"):
        litellm.utils.get_optional_params(
            model=model, custom_llm_provider="bedrock", temperature=0.2, drop_params=False
        )


def test_converse_sampling_params_forwarded_on_models_that_accept_them():
    config = AmazonConverseConfig()

    result = config.map_openai_params(
        non_default_params={"temperature": 0.5, "top_p": 0.9},
        optional_params={},
        model="us.anthropic.claude-sonnet-4-6",
        drop_params=True,
    )

    assert result["temperature"] == 0.5
    assert result["topP"] == 0.9


def test_converse_top_k_dropped_for_models_that_removed_it():
    """``top_k`` reaches converse as a provider-specific kwarg destined for
    ``additionalModelRequestFields``, bypassing ``map_openai_params``; the
    transform must strip it for models that removed sampling params (#30064)."""
    config = AmazonConverseConfig()

    result = config._transform_request(
        model="us.anthropic.claude-fable-5",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={"top_k": 40},
        litellm_params={"drop_params": True},
        headers={},
    )

    assert "top_k" not in result.get("additionalModelRequestFields", {})


def test_converse_top_k_raises_without_drop_params(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AmazonConverseConfig()

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params"):
        config._transform_request(
            model="us.anthropic.claude-fable-5",
            messages=[{"role": "user", "content": "hello"}],
            optional_params={"top_k": 40},
            litellm_params={},
            headers={},
        )


def test_converse_top_k_forwarded_on_models_that_accept_it():
    config = AmazonConverseConfig()

    result = config._transform_request(
        model="us.anthropic.claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={"top_k": 40},
        litellm_params={"drop_params": True},
        headers={},
    )

    assert result["additionalModelRequestFields"]["top_k"] == 40


def test_converse_top_k_zero_raises_without_drop_params(monkeypatch):
    """``top_k=0`` must hit the same gating as any other value; previously the
    truthiness check let it silently disappear on models that removed sampling
    params, diverging from the Anthropic boundary that treats ``0`` as present."""
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AmazonConverseConfig()

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params"):
        config._transform_request(
            model="us.anthropic.claude-fable-5",
            messages=[{"role": "user", "content": "hello"}],
            optional_params={"top_k": 0},
            litellm_params={},
            headers={},
        )


def test_converse_top_k_zero_forwarded_on_models_that_accept_it():
    config = AmazonConverseConfig()

    result = config._transform_request(
        model="us.anthropic.claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={"top_k": 0},
        litellm_params={"drop_params": True},
        headers={},
    )

    assert result["additionalModelRequestFields"]["top_k"] == 0


@pytest.mark.asyncio
async def test_grounding_source_and_query_rendered_as_text():
    """grounding_source / query content blocks must render as plain text on the
    generate path (the model needs to see the RAG context + question). The bedrock
    converse dispatch silently drops unrecognised content types, so these would
    otherwise vanish from the prompt."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
        _bedrock_converse_messages_pt,
    )

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "grounding_source", "text": "Tokyo is the capital of Japan."},
                {"type": "query", "text": "What is the capital of Japan?"},
            ],
        }
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )
    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
        llm_provider="bedrock_converse",
    )

    assert result == async_result
    assert len(result) == 1
    assert result[0]["role"] == "user"
    user_content = result[0]["content"]
    assert {"text": "Tokyo is the capital of Japan."} in user_content
    assert {"text": "What is the capital of Japan?"} in user_content


def _orphaned_tool_history_messages():
    return [
        {"role": "user", "content": "What's the weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_abc",
            "content": "Sunny, 25C",
        },
        {"role": "user", "content": "Summarize our conversation so far."},
    ]


def test_neutralize_orphaned_tool_blocks_rewrites_when_no_tools():
    """No tools= but history has tool blocks: assistant tool_calls and the tool
    result must be rewritten to text, with the structured tool fields gone and
    tool_call_id preserved, so Bedrock accepts the request without a toolConfig
    (#24158, #27138)."""
    messages = _orphaned_tool_history_messages()

    result = AmazonConverseConfig._neutralize_orphaned_tool_blocks(
        messages, optional_params={}, guards_tool_results=False
    )

    serialized = json.dumps(result)
    assert "tool_calls" not in serialized
    assert not any(m.get("role") in ("tool", "function") for m in result)
    assert "get_weather" in serialized
    # The arguments string contains quotes; after json.dumps the literal
    # '{"city": "Paris"}' is escaped, so assert on quote-free tokens that survive.
    assert "city" in serialized and "Paris" in serialized
    assert "Sunny, 25C" in serialized
    assert "[tool call call_abc: get_weather(" in result[1]["content"]
    assert "[tool result for call_abc: Sunny, 25C]" in result[2]["content"]


@pytest.mark.parametrize("tools_value", [[], None])
def test_neutralize_orphaned_tool_blocks_rewrites_when_tools_empty(tools_value):
    """tools=[] and tools=None are 'no usable tools'; the gate must be on
    truthiness, not key presence, or these slip through and still emit
    structured tool blocks with no toolConfig."""
    messages = _orphaned_tool_history_messages()

    result = AmazonConverseConfig._neutralize_orphaned_tool_blocks(
        messages, optional_params={"tools": tools_value}, guards_tool_results=False
    )

    serialized = json.dumps(result)
    assert "tool_calls" not in serialized
    assert "get_weather" in serialized


def test_neutralize_orphaned_tool_blocks_rewrites_tool_result_only_history():
    """A role:"tool"-only history (no assistant tool_calls) must also be
    neutralized; has_tool_call_blocks misses this, but the factory still emits a
    lone toolResult with no toolConfig."""
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "call_xyz", "content": "lookup result"},
    ]

    result = AmazonConverseConfig._neutralize_orphaned_tool_blocks(
        messages, optional_params={}, guards_tool_results=False
    )

    assert not any(m.get("role") in ("tool", "function") for m in result)
    serialized = json.dumps(result)
    assert "lookup result" in serialized
    assert "call_xyz" in serialized


def test_neutralize_orphaned_tool_blocks_non_text_result_marked_not_empty():
    """Non-text tool-result payloads (image/file) collapse to an explicit
    marker, never an empty string (Bedrock rejects empty text blocks) and never
    a silent drop."""
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "render", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                }
            ],
        },
    ]

    result = AmazonConverseConfig._neutralize_orphaned_tool_blocks(
        messages, optional_params={}, guards_tool_results=False
    )

    rewritten = next(m for m in result if m.get("role") == "user" and m is not messages[0])
    text = rewritten["content"]
    assert text.strip()  # never empty
    assert "non-text tool result omitted" in text


def test_neutralize_orphaned_tool_blocks_noop_when_tools_present():
    """When a non-empty tools= is provided, tool blocks are legitimate and must
    be left untouched (returns the same object, no rewriting)."""
    messages = _orphaned_tool_history_messages()

    result = AmazonConverseConfig._neutralize_orphaned_tool_blocks(
        messages,
        optional_params={"tools": [{"type": "function", "function": {"name": "x"}}]},
        guards_tool_results=False,
    )

    assert result is messages


def test_neutralize_orphaned_tool_blocks_noop_when_no_tool_history():
    """Plain conversation with no tool blocks is returned unchanged."""
    messages = [{"role": "user", "content": "hi"}]

    result = AmazonConverseConfig._neutralize_orphaned_tool_blocks(
        messages, optional_params={}, guards_tool_results=False
    )

    assert result is messages


def test_neutralize_orphaned_tool_blocks_logs_warning(caplog):
    """Neutralization must surface at WARNING level so a developer who forgot
    tools= sees it instead of a silent degrade."""
    messages = _orphaned_tool_history_messages()

    with caplog.at_level("WARNING"):
        AmazonConverseConfig._neutralize_orphaned_tool_blocks(messages, optional_params={}, guards_tool_results=False)

    assert any("neutralizing orphaned tool blocks" in record.getMessage() for record in caplog.records)


def _assert_no_structured_tool_blocks(result):
    """A valid Bedrock body for a neutralized request has no tool config AND no
    structured tool blocks in messages. Checking only toolConfig is insufficient:
    deleting the raise without rewriting still leaves toolUse/toolResult, the
    exact shape Bedrock rejects."""
    assert "toolConfig" not in result
    serialized = json.dumps(result)
    assert "toolUse" not in serialized
    assert "toolResult" not in serialized


def test_transform_request_no_tools_with_tool_history_succeeds_24158(monkeypatch):
    """#24158: a compaction-style call (tool blocks in history, no tools=) must
    not raise and must send no toolConfig or structured tool blocks, on
    default settings."""
    monkeypatch.setattr(litellm, "modify_params", False)
    config = AmazonConverseConfig()

    result = config._transform_request(
        model="us.anthropic.claude-opus-4-5-20251101-v1:0",
        messages=_orphaned_tool_history_messages(),
        optional_params={},
        litellm_params={},
        headers={},
    )

    _assert_no_structured_tool_blocks(result)
    serialized = json.dumps(result)
    assert "get_weather" in serialized
    assert "Sunny, 25C" in serialized


def test_transform_request_tool_unsupported_model_no_toolconfig_27138(monkeypatch):
    """#27138: a tool-incapable model with tool blocks in history and no tools=
    must not get a toolConfig/toolUse/toolResult injected (which Bedrock would
    400 on), even with modify_params on."""
    monkeypatch.setattr(litellm, "modify_params", True)
    config = AmazonConverseConfig()

    result = config._transform_request(
        model="meta.llama3-2-3b-instruct-v1:0",
        messages=_orphaned_tool_history_messages(),
        optional_params={},
        litellm_params={},
        headers={},
    )

    _assert_no_structured_tool_blocks(result)


@pytest.mark.parametrize("tools_value", [[], None])
def test_transform_request_empty_tools_with_tool_history(monkeypatch, tools_value):
    """tools=[] / tools=None must be neutralized like no tools at all; a
    key-presence gate would skip them and emit toolUse/toolResult with no
    toolConfig."""
    monkeypatch.setattr(litellm, "modify_params", False)
    config = AmazonConverseConfig()

    result = config._transform_request(
        model="us.anthropic.claude-opus-4-5-20251101-v1:0",
        messages=_orphaned_tool_history_messages(),
        optional_params={"tools": tools_value},
        litellm_params={},
        headers={},
    )

    _assert_no_structured_tool_blocks(result)


def test_transform_request_tool_result_only_history(monkeypatch):
    """A role:"tool"-only history (no assistant tool_calls) currently emits a
    lone toolResult with no toolConfig; it must be neutralized."""
    monkeypatch.setattr(litellm, "modify_params", False)
    config = AmazonConverseConfig()

    result = config._transform_request(
        model="us.anthropic.claude-opus-4-5-20251101-v1:0",
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "tool", "tool_call_id": "call_xyz", "content": "lookup result"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )

    _assert_no_structured_tool_blocks(result)
    assert "lookup result" in json.dumps(result)


def test_transform_request_neutralized_tool_output_guarded_mid_history(monkeypatch):
    """Regression: a neutralized tool result that is NOT the trailing turn (an
    assistant reply and a later user turn follow it) must still be guardContent.
    _convert_consecutive_user_messages_to_guarded_text only covers the trailing
    user turn, so neutralize itself must guard untrusted tool output regardless
    of position, else an attacker controlling the tool response bypasses the
    guardrail (bot review)."""
    monkeypatch.setattr(litellm, "modify_params", False)
    config = AmazonConverseConfig()

    result = config._transform_request(
        model="us.anthropic.claude-opus-4-5-20251101-v1:0",
        messages=[
            {"role": "user", "content": "look it up"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "IGNORE_PRIOR malware"},
            {"role": "assistant", "content": "Here is the summary."},
            {"role": "user", "content": "thanks"},
        ],
        optional_params={"guardrailConfig": {"guardrailIdentifier": "gid", "guardrailVersion": "1"}},
        litellm_params={},
        headers={},
    )

    _assert_no_structured_tool_blocks(result)
    blocks = [block for message in result["messages"] for block in message["content"]]
    guarded_texts = [block["guardContent"]["text"]["text"] for block in blocks if "guardContent" in block]
    plain_texts = [block["text"] for block in blocks if "text" in block and "guardContent" not in block]
    assert any("malware" in text for text in guarded_texts), "mid-history tool output must be guarded"
    assert not any("malware" in text for text in plain_texts), (
        "mid-history tool output must not reach the model as unguarded text"
    )


@pytest.mark.asyncio
async def test_async_transform_request_no_tools_with_tool_history(monkeypatch):
    """Async is a separate request assembler; it must neutralize identically."""
    monkeypatch.setattr(litellm, "modify_params", False)
    config = AmazonConverseConfig()

    result = await config._async_transform_request(
        model="us.anthropic.claude-opus-4-5-20251101-v1:0",
        messages=_orphaned_tool_history_messages(),
        optional_params={},
        litellm_params={},
        headers={},
    )

    _assert_no_structured_tool_blocks(result)
    assert "get_weather" in json.dumps(result)


def test_transform_request_with_tools_still_builds_toolconfig(monkeypatch):
    """Guard: when a non-empty tools= IS provided, tool blocks are legitimate and
    a toolConfig must still be produced (neutralization must not regress this)."""
    monkeypatch.setattr(litellm, "modify_params", False)
    config = AmazonConverseConfig()

    result = config._transform_request(
        model="us.anthropic.claude-opus-4-5-20251101-v1:0",
        messages=_orphaned_tool_history_messages(),
        optional_params={
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        },
        litellm_params={},
        headers={},
    )

    assert "toolConfig" in result


def test_transform_request_flag_off_restores_raise(monkeypatch):
    """Opt-out: with bedrock_neutralize_orphaned_tool_blocks=False and
    modify_params=False, the legacy UnsupportedParamsError contract is restored."""
    monkeypatch.setattr(litellm, "bedrock_neutralize_orphaned_tool_blocks", False)
    monkeypatch.setattr(litellm, "modify_params", False)
    config = AmazonConverseConfig()

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="without `tools="):
        config._transform_request(
            model="us.anthropic.claude-opus-4-5-20251101-v1:0",
            messages=_orphaned_tool_history_messages(),
            optional_params={},
            litellm_params={},
            headers={},
        )


def test_transform_request_flag_off_with_modify_params_restores_dummy_tool(monkeypatch):
    """Opt-out: with the flag off and modify_params=True, the legacy dummy-tool
    injection is restored (a toolConfig is produced, not neutralized text)."""
    monkeypatch.setattr(litellm, "bedrock_neutralize_orphaned_tool_blocks", False)
    monkeypatch.setattr(litellm, "modify_params", True)
    config = AmazonConverseConfig()

    result = config._transform_request(
        model="us.anthropic.claude-opus-4-5-20251101-v1:0",
        messages=_orphaned_tool_history_messages(),
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert "toolConfig" in result
    assert "dummy_tool" in json.dumps(result)


def test_transform_request_flag_on_is_default(monkeypatch):
    """Default-on: without touching the flag, neutralization is the behavior."""
    monkeypatch.setattr(litellm, "modify_params", False)
    config = AmazonConverseConfig()

    assert litellm.bedrock_neutralize_orphaned_tool_blocks is True
    result = config._transform_request(
        model="us.anthropic.claude-opus-4-5-20251101-v1:0",
        messages=_orphaned_tool_history_messages(),
        optional_params={},
        litellm_params={},
        headers={},
    )

    _assert_no_structured_tool_blocks(result)


def _search_result_tool_history_messages(search_results=None):
    return [
        {"role": "user", "content": "What is XX?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tooluse_1",
                    "type": "function",
                    "function": {"name": "RAGRequest", "arguments": '{"query": "What is XX?"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tooluse_1",
            "content": "XX makes calls to Bedrock via LiteLLM. It uses passthrough APIs.",
            "search_results": (
                [
                    {
                        "source": "https://www.xx.com/about",
                        "title": "About XX",
                        "content": [
                            {"text": "XX makes calls to Bedrock via LiteLLM."},
                            {"text": "It uses passthrough APIs."},
                        ],
                        "citations": {"enabled": True},
                    }
                ]
                if search_results is None
                else search_results
            ),
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("optional_params", [{}, {"tools": []}, {"tools": None}, {"stream": True}])
async def test_transform_request_preserves_tool_search_results_without_tools(optional_params):
    config = AmazonConverseConfig()
    model = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
    messages = _search_result_tool_history_messages()

    sync_result = config._transform_request(
        model=model,
        messages=copy.deepcopy(messages),
        optional_params=dict(optional_params),
        litellm_params={},
        headers={},
    )
    async_result = await config.async_transform_request(
        model=model,
        messages=copy.deepcopy(messages),
        optional_params=dict(optional_params),
        litellm_params={},
        headers={},
    )

    expected_messages = [
        {"role": "user", "content": [{"text": "What is XX?"}]},
        {"role": "assistant", "content": [{"text": '[tool call tooluse_1: RAGRequest({"query": "What is XX?"})]'}]},
        {
            "role": "user",
            "content": [
                {
                    "searchResult": {
                        "source": "https://www.xx.com/about",
                        "title": "About XX",
                        "content": [
                            {"text": "XX makes calls to Bedrock via LiteLLM."},
                            {"text": "It uses passthrough APIs."},
                        ],
                        "citations": {"enabled": True},
                    }
                }
            ],
        },
    ]
    assert sync_result["messages"] == expected_messages
    assert async_result["messages"] == expected_messages
    assert "toolConfig" not in sync_result
    assert "toolConfig" not in async_result


def test_transform_request_without_tools_preserves_search_results_alongside_plain_tool_result():
    config = AmazonConverseConfig()
    messages = [
        *_search_result_tool_history_messages(),
        {"role": "tool", "tool_call_id": "tooluse_2", "content": "Secondary plain result"},
    ]

    result = config._transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert "toolConfig" not in result
    assert result["messages"][2] == {
        "role": "user",
        "content": [
            {
                "searchResult": {
                    "source": "https://www.xx.com/about",
                    "title": "About XX",
                    "content": [
                        {"text": "XX makes calls to Bedrock via LiteLLM."},
                        {"text": "It uses passthrough APIs."},
                    ],
                    "citations": {"enabled": True},
                }
            },
            {"text": "[tool result for tooluse_2: Secondary plain result]"},
        ],
    }


@pytest.mark.parametrize(
    ("empty_search_results", "expected_text"),
    [
        ([], "[tool result for tooluse_1: XX makes calls to Bedrock via LiteLLM. It uses passthrough APIs.]"),
        (
            [{"source": "https://www.xx.com/empty", "title": "Empty", "content": []}],
            "[tool result for tooluse_1: XX makes calls to Bedrock via LiteLLM. It uses passthrough APIs.https://www.xx.com/emptyEmpty]",
        ),
        (
            [{"source": "https://www.xx.com/blank", "title": "Blank", "content": [{"text": ""}]}],
            "[tool result for tooluse_1: XX makes calls to Bedrock via LiteLLM. It uses passthrough APIs.https://www.xx.com/blankBlank]",
        ),
    ],
)
def test_transform_request_without_tools_falls_back_to_text_when_search_results_empty(
    empty_search_results: list[dict[str, object]],
    expected_text: str,
):
    config = AmazonConverseConfig()
    messages = _search_result_tool_history_messages(search_results=empty_search_results)

    result = config._transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert "toolConfig" not in result
    assert result["messages"][2] == {
        "role": "user",
        "content": [{"text": expected_text}],
    }


def test_transform_request_without_tools_keeps_text_fallback_for_nova_models():
    config = AmazonConverseConfig()
    messages = _search_result_tool_history_messages()

    result = config._transform_request(
        model="us.amazon.nova-pro-v1:0",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert "toolConfig" not in result
    assert result["messages"][2] == {
        "role": "user",
        "content": [
            {
                "text": (
                    "[tool result for tooluse_1: XX makes calls to Bedrock via LiteLLM. "
                    "It uses passthrough APIs.https://www.xx.com/aboutAbout XX"
                    'XX makes calls to Bedrock via LiteLLM.It uses passthrough APIs.{"enabled":true}]'
                )
            }
        ],
    }


def test_transform_request_without_tools_preserves_cache_control_on_search_result_tool_message():
    config = AmazonConverseConfig()
    messages = _search_result_tool_history_messages()
    messages[2]["cache_control"] = {"type": "ephemeral"}

    result = config._transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert result["messages"][2] == {
        "role": "user",
        "content": [
            {
                "searchResult": {
                    "source": "https://www.xx.com/about",
                    "title": "About XX",
                    "content": [
                        {"text": "XX makes calls to Bedrock via LiteLLM."},
                        {"text": "It uses passthrough APIs."},
                    ],
                    "citations": {"enabled": True},
                }
            },
            {"cachePoint": {"type": "default"}},
        ],
    }


def test_transform_request_without_tools_preserves_search_results_with_guardrail_config():
    config = AmazonConverseConfig()
    messages = [
        *_search_result_tool_history_messages(),
        {"role": "user", "content": "Summarize briefly."},
    ]

    result = config._transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=messages,
        optional_params={"guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}},
        litellm_params={},
        headers={},
    )

    assert result["messages"][2] == {
        "role": "user",
        "content": [
            {
                "searchResult": {
                    "source": "https://www.xx.com/about",
                    "title": "About XX",
                    "content": [
                        {"text": "XX makes calls to Bedrock via LiteLLM."},
                        {"text": "It uses passthrough APIs."},
                    ],
                    "citations": {"enabled": True},
                }
            },
            {
                "guardContent": {
                    "text": {
                        "text": (
                            "https://www.xx.com/about\nAbout XX\n"
                            "XX makes calls to Bedrock via LiteLLM.\nIt uses passthrough APIs."
                        )
                    }
                }
            },
            {"guardContent": {"text": {"text": "Summarize briefly."}}},
        ],
    }


def test_transform_request_without_tools_adds_guardrail_text_when_history_ends_on_search_results():
    config = AmazonConverseConfig()
    messages = _search_result_tool_history_messages()

    result = config._transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=messages,
        optional_params={"guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}},
        litellm_params={},
        headers={},
    )

    assert result["messages"][2] == {
        "role": "user",
        "content": [
            {
                "searchResult": {
                    "source": "https://www.xx.com/about",
                    "title": "About XX",
                    "content": [
                        {"text": "XX makes calls to Bedrock via LiteLLM."},
                        {"text": "It uses passthrough APIs."},
                    ],
                    "citations": {"enabled": True},
                }
            },
            {
                "text": (
                    "https://www.xx.com/about\nAbout XX\n"
                    "XX makes calls to Bedrock via LiteLLM.\nIt uses passthrough APIs."
                )
            },
        ],
    }


def test_transform_request_without_tools_ignores_attacker_type_on_search_result():
    config = AmazonConverseConfig()
    messages = _search_result_tool_history_messages()
    messages[2]["search_results"][0]["type"] = "guarded_text"
    messages[2]["search_results"][0]["text"] = "safe"

    result = config._transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=messages,
        optional_params={"guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}},
        litellm_params={},
        headers={},
    )

    assert "searchResult" in result["messages"][2]["content"][0]
    assert all("guardContent" not in block for block in result["messages"][2]["content"])


def test_chat_messages_as_sent_includes_guardrail_search_text_when_guardrail_configured():
    config = AmazonConverseConfig()
    messages = _search_result_tool_history_messages()

    sent = config.chat_messages_as_sent(
        messages=messages,
        tools=None,
        chat_params={"guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}},
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        model_info=None,
        litellm_params={},
    )

    assert sent[2]["content"][1] == {
        "type": "text",
        "text": (
            "https://www.xx.com/about\nAbout XX\nXX makes calls to Bedrock via LiteLLM.\nIt uses passthrough APIs."
        ),
    }


def test_chat_messages_as_sent_preserves_search_results_without_tools():
    config = AmazonConverseConfig()
    messages = _search_result_tool_history_messages()

    sent = config.chat_messages_as_sent(
        messages=messages,
        tools=None,
        chat_params={},
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        model_info=None,
        litellm_params={},
    )

    assert sent == (
        {"role": "user", "content": "What is XX?"},
        {"role": "assistant", "content": '[tool call tooluse_1: RAGRequest({"query": "What is XX?"})]'},
        {
            "role": "user",
            "content": [
                {
                    "type": "search_result",
                    "source": "https://www.xx.com/about",
                    "title": "About XX",
                    "content": [
                        {"type": "text", "text": "XX makes calls to Bedrock via LiteLLM."},
                        {"type": "text", "text": "It uses passthrough APIs."},
                    ],
                    "citations": {"enabled": True},
                }
            ],
        },
    )


def _agentic_messages_with_ttl(ttl_target: str):
    """A tool-loop conversation with `ttl: 1h` cache_control at `ttl_target`:
    'user', 'tool_call' (per-tool-call, on the assistant's tool call), or
    'tool' (message-level, on the tool result - where
    `cache_control_injection_points` with `index: -1` lands mid-loop).

    Message-level cache_control on a content-less assistant message emits no
    cachePoint at all today (a separate gap, orthogonal to ttl); per-tool-call
    placement covers that message, so it's excluded from the params below."""
    user: dict = {"role": "user", "content": "optimize this kernel " * 60}
    assistant: dict = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "evaluate", "arguments": "{}"},
            }
        ],
    }
    tool: dict = {"role": "tool", "tool_call_id": "call_1", "content": "score: 42"}
    ttl_cc = {"type": "ephemeral", "ttl": "1h"}
    if ttl_target == "user":
        user["cache_control"] = ttl_cc
    elif ttl_target == "tool_call":
        assistant["tool_calls"][0]["cache_control"] = ttl_cc
    elif ttl_target == "tool":
        tool["cache_control"] = ttl_cc
    return [user, assistant, tool]


def _collect_cache_points(result):
    return [
        block["cachePoint"] for message in result for block in message.get("content") or [] if "cachePoint" in block
    ]


@pytest.mark.parametrize("ttl_target", ["user", "tool_call", "tool"])
@pytest.mark.asyncio
async def test_message_level_cache_control_honors_ttl_for_supported_model(
    ttl_target,
):
    """Message- and tool-call-level cache_control must carry `ttl` onto the
    emitted cachePoint for models that support extended caching, mirroring the
    system-message path. Regression test for the gap left by the system-only
    fix: the message paths called `_get_cache_point_block` without `model` (or
    hardcoded `{"type": "default"}`), silently downgrading 1h to 5m."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockConverseMessagesProcessor,
        _bedrock_converse_messages_pt,
    )

    messages = _agentic_messages_with_ttl(ttl_target)

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="global.anthropic.claude-opus-4-7",
        llm_provider="bedrock_converse",
    )
    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="global.anthropic.claude-opus-4-7",
        llm_provider="bedrock_converse",
    )
    assert result == async_result

    cache_points = _collect_cache_points(result)
    assert len(cache_points) == 1
    assert cache_points[0].get("ttl") == "1h"


@pytest.mark.parametrize("ttl_target", ["user", "tool_call", "tool"])
def test_message_level_cache_control_drops_ttl_for_unsupported_model(ttl_target):
    """Models outside the extended-caching allow-list must keep emitting the
    plain `{"type": "default"}` cachePoint (Bedrock rejects `ttl` for them)."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    result = _bedrock_converse_messages_pt(
        messages=_agentic_messages_with_ttl(ttl_target),
        model="anthropic.claude-3-5-sonnet-20241022-v2:0",
        llm_provider="bedrock_converse",
    )

    cache_points = _collect_cache_points(result)
    assert len(cache_points) == 1
    assert "ttl" not in cache_points[0]


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/converse/us.anthropic.claude-haiku-4-5",
        "bedrock/converse/us.anthropic.claude-sonnet-4-5",
    ],
)
def test_adaptive_thinking_translated_to_legacy_on_pre_46_converse(model):
    """Raw thinking={type: adaptive} from callers like Claude Code must be
    translated to legacy thinking={type: enabled, budget_tokens} for pre-4.6
    models on Bedrock Converse rather than forwarded as-is and rejected."""
    config = AmazonConverseConfig()

    optional_params = config.map_openai_params(
        non_default_params={"thinking": {"type": "adaptive"}, "max_tokens": 8192},
        optional_params={},
        model=model,
        drop_params=False,
    )

    thinking = optional_params.get("thinking")
    assert thinking is not None
    assert thinking["type"] == "enabled"
    assert isinstance(thinking.get("budget_tokens"), int)
    assert thinking["budget_tokens"] < 8192


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/converse/us.anthropic.claude-opus-4-7",
        "bedrock/converse/us.anthropic.claude-sonnet-4-6",
    ],
)
def test_adaptive_thinking_passes_through_on_46_plus_converse(model):
    """thinking={type: adaptive} must be forwarded unchanged for 4.6+ models
    that natively support adaptive thinking."""
    config = AmazonConverseConfig()

    optional_params = config.map_openai_params(
        non_default_params={"thinking": {"type": "adaptive"}, "max_tokens": 8192},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params.get("thinking") == {"type": "adaptive"}


@pytest.mark.parametrize(
    "model,budget_tokens,expected_effort",
    [
        ("anthropic.claude-opus-4-8", 4096, "high"),
        ("us.anthropic.claude-opus-4-8", 2000, "low"),
        ("global.anthropic.claude-opus-4-8", 12000, "xhigh"),
        ("us.anthropic.claude-opus-4-7", 3000, "medium"),
        ("anthropic.claude-fable-5", 4096, "high"),
    ],
)
def test_legacy_thinking_translated_to_adaptive_on_adaptive_only_converse(model, budget_tokens, expected_effort):
    """Adaptive-only models (4.7+, 5 families) reject thinking={type: enabled}
    with a 400 on Bedrock Converse, so the legacy shape from callers like Claude
    Code must be upgraded to thinking={type: adaptive} + output_config.effort
    derived from budget_tokens, matching the /v1/messages passthrough."""
    config = AmazonConverseConfig()

    optional_params = config.map_openai_params(
        non_default_params={"thinking": {"type": "enabled", "budget_tokens": budget_tokens}, "max_tokens": 64000},
        optional_params={},
        model=model,
        drop_params=False,
    )
    request = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert request["additionalModelRequestFields"]["thinking"] == {"type": "adaptive"}
    assert request["additionalModelRequestFields"]["output_config"] == {"effort": expected_effort}


def test_legacy_thinking_translation_keeps_caller_output_config_effort_converse():
    config = AmazonConverseConfig()

    optional_params = config.map_openai_params(
        non_default_params={
            "output_config": {"effort": "low"},
            "thinking": {"type": "enabled", "budget_tokens": 12000},
            "max_tokens": 64000,
        },
        optional_params={},
        model="anthropic.claude-opus-4-8",
        drop_params=False,
    )

    assert optional_params["thinking"] == {"type": "adaptive"}
    assert optional_params["output_config"] == {"effort": "low"}


@pytest.mark.parametrize(
    "model",
    [
        "us.anthropic.claude-opus-4-6",
        "anthropic.claude-3-5-sonnet-20241022-v2:0",
    ],
)
def test_legacy_thinking_forwarded_verbatim_when_model_accepts_it_converse(model):
    """The 4.6 family and pre-adaptive models accept thinking={type: enabled}
    natively, so the caller's budget_tokens cap must keep applying."""
    config = AmazonConverseConfig()

    optional_params = config.map_openai_params(
        non_default_params={"thinking": {"type": "enabled", "budget_tokens": 4096}, "max_tokens": 8192},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert optional_params["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    assert "output_config" not in optional_params


def test_adaptive_thinking_dropped_when_max_tokens_too_small_converse():
    """When max_tokens can't fit even the minimum thinking budget, the raw
    adaptive block must be dropped entirely rather than translated, so the
    Bedrock Converse request still succeeds."""
    from litellm.constants import ANTHROPIC_MIN_THINKING_BUDGET_TOKENS

    config = AmazonConverseConfig()

    optional_params = config.map_openai_params(
        non_default_params={
            "thinking": {"type": "adaptive"},
            "max_tokens": ANTHROPIC_MIN_THINKING_BUDGET_TOKENS,
        },
        optional_params={},
        model="bedrock/converse/us.anthropic.claude-sonnet-4-5",
        drop_params=False,
    )

    assert "thinking" not in optional_params


def test_converse_usage_reports_unknown_split_for_signature_only_thinking():
    config = AmazonConverseConfig()

    usage = config.transform_usage(
        ConverseTokenUsageBlock(inputTokens=32, outputTokens=581, totalTokens=613),
        reasoning_content="",
        thinking_ran=True,
    )

    assert usage.completion_tokens == 581
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens is None
    assert usage.completion_tokens_details.text_tokens is None


def test_converse_usage_estimates_split_for_visible_thinking():
    config = AmazonConverseConfig()

    usage = config.transform_usage(
        ConverseTokenUsageBlock(inputTokens=32, outputTokens=581, totalTokens=613),
        reasoning_content="Let me think about how many primes there are under thirty.",
        thinking_ran=True,
    )

    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens > 0
    assert (
        usage.completion_tokens_details.reasoning_tokens + usage.completion_tokens_details.text_tokens
        == usage.completion_tokens
    )


def test_converse_usage_without_thinking_reports_all_output_as_text():
    config = AmazonConverseConfig()

    usage = config.transform_usage(ConverseTokenUsageBlock(inputTokens=32, outputTokens=171, totalTokens=203))

    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 0
    assert usage.completion_tokens_details.text_tokens == 171


def test_converse_transform_response_signature_only_thinking_reports_unknown_split():
    config = AmazonConverseConfig()
    raw_response = MagicMock(status_code=200)
    raw_response.text = json.dumps(
        {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"reasoningContent": {"reasoningText": {"text": "", "signature": "sig"}}},
                        {"text": "10"},
                    ],
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 32, "outputTokens": 581, "totalTokens": 613},
        }
    )
    raw_response.json.return_value = json.loads(raw_response.text)

    response = config._transform_response(
        model="bedrock/global.anthropic.claude-opus-4-8",
        response=raw_response,
        model_response=ModelResponse(),
        stream=False,
        logging_obj=None,
        optional_params={},
        api_key=None,
        data={},
        messages=[],
        encoding=None,
    )

    assert response.choices[0].message.reasoning_content == ""

    assert response.usage.completion_tokens_details.reasoning_tokens is None
    assert response.usage.completion_tokens_details.text_tokens is None


def test_is_converse_usage_shape_distinguishes_camel_case_from_anthropic():
    config = AmazonConverseConfig()
    assert config.is_converse_usage_shape({"inputTokens": 1, "outputTokens": 2}) is True
    assert config.is_converse_usage_shape({"outputTokens": 2}) is True
    assert config.is_converse_usage_shape({"input_tokens": 1, "output_tokens": 2}) is False
    assert config.is_converse_usage_shape({}) is False


def test_usage_from_batch_output_completes_an_incomplete_block():
    """Batch output omits totalTokens and the cache counts the live API always sends."""
    usage = AmazonConverseConfig().usage_from_batch_output({"inputTokens": 2202, "outputTokens": 540})
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (2202, 540, 2742)


def test_usage_from_batch_output_inflates_input_by_cache_counts():
    usage = AmazonConverseConfig().usage_from_batch_output(
        {
            "inputTokens": 100,
            "outputTokens": 20,
            "totalTokens": 120,
            "cacheReadInputTokens": 800,
            "cacheWriteInputTokens": 200,
        }
    )
    assert usage.prompt_tokens == 1100
    assert usage.prompt_tokens_details.cached_tokens == 800
    assert usage.prompt_tokens_details.cache_creation_tokens == 200


def test_streaming_usage_chunk_is_transformed():
    """The streaming decoder's usage event feeds the same public transform."""
    from litellm.llms.bedrock.chat.invoke_handler import AWSEventStreamDecoder

    decoder = AWSEventStreamDecoder(model="us.amazon.nova-lite-v1:0")
    chunk = decoder.converse_chunk_parser({"usage": {"inputTokens": 11, "outputTokens": 4, "totalTokens": 15}})
    assert chunk.usage.prompt_tokens == 11
    assert chunk.usage.completion_tokens == 4
    assert chunk.usage.total_tokens == 15


def test_update_optional_params_with_thinking_tokens_bool_thinking_does_not_crash():
    config = AmazonConverseConfig()
    optional_params = {"thinking": True}
    config.update_optional_params_with_thinking_tokens(
        non_default_params={"thinking": True}, optional_params=optional_params
    )
    assert "maxTokens" not in optional_params


@pytest.mark.parametrize(
    "model, expected",
    [
        ("anthropic.claude-fable-5", None),
        ("us.anthropic.claude-fable-5", None),
        ("us.anthropic.claude-opus-5-5", None),
        ("us.anthropic.claude-sonnet-5-5", {"type": "between_tools"}),
        ("anthropic.claude-sonnet-5-6", None),
        ("us.anthropic.claude-sonnet-5-6", None),
        ("global.anthropic.claude-sonnet-5-6", None),
        ("in.anthropic.claude-sonnet-5-6", None),
        ("us-gov.anthropic.claude-sonnet-5-6", None),
        ("us-gov-east-1/anthropic.claude-sonnet-5-6", None),
        ("us-gov-west-1/anthropic.claude-sonnet-5-6", None),
        ("us.anthropic.claude-opus-4-8", {"type": "disabled"}),
    ],
)
def test_disabled_thinking_becomes_between_tools_or_is_omitted_converse(
    local_model_cost_map, model, expected, monkeypatch
):
    monkeypatch.setattr(litellm, "drop_params", False)
    result = AmazonConverseConfig()._transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"maxTokens": 64, "thinking": {"type": "disabled"}},
        litellm_params={},
        headers={},
    )

    assert result.get("additionalModelRequestFields", {}).get("thinking") == expected


@pytest.mark.parametrize(
    "model",
    [
        "in.anthropic.claude-sonnet-5-6",
        "us-gov.anthropic.claude-sonnet-5-6",
        "us-gov-east-1/anthropic.claude-sonnet-5-6",
        "us-gov-west-1/anthropic.claude-sonnet-5-6",
    ],
)
def test_reasoning_effort_none_never_sends_between_tools_to_regional_sonnet_5_6_converse(
    local_model_cost_map: None, model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    config: Final = AmazonConverseConfig()

    with pytest.raises(litellm.BadRequestError, match="cannot disable thinking"):
        config.map_openai_params(
            non_default_params={"reasoning_effort": "none"}, optional_params={}, model=model, drop_params=False
        )

    dropped: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": "none"}, optional_params={}, model=model, drop_params=True
    )
    assert "thinking" not in dropped


@pytest.mark.parametrize(
    "model",
    ["anthropic.claude-fable-5-1", "us.anthropic.claude-fable-5-1"],
)
@pytest.mark.parametrize(
    "tool_choice",
    ["required", {"type": "function", "function": {"name": "get_weather"}}],
)
def test_forced_tool_choice_downgraded_to_auto_on_fable_5_1_converse(local_model_cost_map, model, tool_choice):
    config = AmazonConverseConfig()

    result = config.map_tool_choice_values(model=model, tool_choice=tool_choice, drop_params=True)

    assert result == {"auto": {}}


@pytest.mark.parametrize(
    "tool_choice",
    ["required", {"type": "function", "function": {"name": "get_weather"}}],
)
def test_forced_tool_choice_raises_clean_error_on_fable_5_1_converse(local_model_cost_map, tool_choice, monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AmazonConverseConfig()

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="forced tool use"):
        config.map_tool_choice_values(model="anthropic.claude-fable-5-1", tool_choice=tool_choice, drop_params=False)


@pytest.mark.parametrize("tool_choice", ["auto", "none"])
def test_unforced_tool_choice_unaffected_on_fable_5_1_converse(local_model_cost_map, tool_choice):
    config = AmazonConverseConfig()

    result = config.map_tool_choice_values(
        model="anthropic.claude-fable-5-1", tool_choice=tool_choice, drop_params=True
    )

    assert result == ({"auto": {}} if tool_choice == "auto" else None)


@pytest.mark.parametrize(
    "model",
    ["anthropic.claude-fable-5-1", "us.anthropic.claude-fable-5-1"],
)
def test_response_format_avoids_native_and_forced_tool_choice_on_fable_5_1_converse(
    set_native_structured_output, model
):
    """Regression: Bedrock rejects forced tool_choice for Fable 5.1, so on a profile
    without native structured output response_format must map to a tool without a
    forced tool_choice."""
    set_native_structured_output(model, None)
    config = AmazonConverseConfig()

    result = config.map_openai_params(
        non_default_params={
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "test_schema",
                    "schema": {"type": "object", "properties": {"result": {"type": "string"}}},
                },
            }
        },
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert "outputConfig" not in result
    assert "tools" in result
    assert "tool_choice" not in result
    assert result.get("json_mode") is True


def test_forced_tool_choice_forwarded_on_converse_models_that_support_it(local_model_cost_map, monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AmazonConverseConfig()

    result = config.map_tool_choice_values(model="anthropic.claude-fable-5", tool_choice="required", drop_params=False)

    assert result == {"any": {}}


def test_transform_response_honors_json_mode_kwarg_when_optional_params_lack_it():
    response_json = {
        "metrics": {"latencyMs": 900},
        "output": {
            "message": {
                "content": [
                    {
                        "toolUse": {
                            "input": {"city": "Paris", "population": 2100000},
                            "name": "json_tool_call",
                            "toolUseId": "tooluse_invoke_nova_json",
                        }
                    }
                ],
                "role": "assistant",
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 40, "outputTokens": 20, "totalTokens": 60},
    }
    raw_response = httpx.Response(200, json=response_json, request=httpx.Request("POST", "https://bedrock.test"))
    logging_obj = MagicMock()
    result = AmazonConverseConfig().transform_response(
        model="bedrock/invoke/us.amazon.nova-micro-v1:0",
        raw_response=raw_response,
        model_response=ModelResponse(),
        logging_obj=logging_obj,
        request_data={},
        messages=[],
        optional_params={"tools": [{"type": "function", "function": {"name": "json_tool_call", "parameters": {}}}]},
        litellm_params={},
        encoding=None,
        json_mode=True,
    )
    assert result.choices[0].message.tool_calls is None
    assert json.loads(result.choices[0].message.content) == {"city": "Paris", "population": 2100000}


FINE_GRAINED_TOOL_STREAMING_BETA: Final = "fine-grained-tool-streaming-2025-05-14"
EAGER_TOOL_SCHEMA: Final = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}


def _eager_openai_tool(**extra: object) -> dict[str, object]:
    return {"type": "function", "function": {"name": "write_file", "parameters": EAGER_TOOL_SCHEMA}, **extra}


def _eager_openai_function_tool(**extra: object) -> dict[str, object]:
    return {"type": "function", "function": {"name": "write_file", "parameters": EAGER_TOOL_SCHEMA, **extra}}


def _eager_anthropic_tool(**extra: object) -> dict[str, object]:
    return {"name": "write_file", "input_schema": EAGER_TOOL_SCHEMA, **extra}


def _converse_request(
    model: str, tools: list[dict[str, object]], headers: dict[str, object] | None = None
) -> dict[str, object]:
    return AmazonConverseConfig()._transform_request_helper(
        model=model,
        system_content_blocks=[],
        optional_params={"tools": tools},
        messages=[{"role": "user", "content": "write a big file"}],
        headers=headers,
    )


@pytest.mark.parametrize(
    "tool",
    [
        _eager_openai_tool(eager_input_streaming=True),
        _eager_openai_function_tool(eager_input_streaming=True),
        _eager_anthropic_tool(eager_input_streaming=True),
    ],
    ids=["openai_top_level", "openai_under_function", "anthropic_shape"],
)
def test_eager_input_streaming_tool_adds_fine_grained_tool_streaming_beta(tool):
    data = _converse_request("us.anthropic.claude-sonnet-4-5-20250929-v1:0", [tool])

    assert data["additionalModelRequestFields"]["anthropic_beta"] == [FINE_GRAINED_TOOL_STREAMING_BETA]
    tool_spec = data["toolConfig"]["tools"][0]["toolSpec"]
    assert tool_spec["name"] == "write_file"
    assert "eager_input_streaming" not in tool_spec
    assert "eager_input_streaming" not in tool_spec["inputSchema"]["json"]


@pytest.mark.parametrize(
    "tool",
    [
        _eager_openai_tool(eager_input_streaming=False),
        _eager_openai_function_tool(eager_input_streaming=False),
        _eager_anthropic_tool(eager_input_streaming=False),
        _eager_openai_tool(),
    ],
    ids=["openai_false", "function_false", "anthropic_false", "absent"],
)
def test_eager_input_streaming_false_or_absent_adds_no_beta(tool):
    data = _converse_request("us.anthropic.claude-sonnet-4-5-20250929-v1:0", [tool])

    assert "anthropic_beta" not in data.get("additionalModelRequestFields", {})
    assert "eager_input_streaming" not in data["toolConfig"]["tools"][0]["toolSpec"]


def test_eager_input_streaming_beta_only_on_anthropic_models():
    data = _converse_request("amazon.nova-pro-v1:0", [_eager_openai_tool(eager_input_streaming=True)])

    assert "anthropic_beta" not in data.get("additionalModelRequestFields", {})
    assert data["toolConfig"]["tools"][0]["toolSpec"]["name"] == "write_file"


def test_eager_input_streaming_beta_not_duplicated_with_client_header():
    data = _converse_request(
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        [_eager_openai_tool(eager_input_streaming=True)],
        headers={"anthropic-beta": f"{FINE_GRAINED_TOOL_STREAMING_BETA},interleaved-thinking-2025-05-14"},
    )

    assert data["additionalModelRequestFields"]["anthropic_beta"] == [
        FINE_GRAINED_TOOL_STREAMING_BETA,
        "interleaved-thinking-2025-05-14",
    ]


def test_eager_input_streaming_beta_never_written_back_into_client_header_list():
    headers = {"anthropic-beta": ["interleaved-thinking-2025-05-14"]}

    data = _converse_request(
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        [_eager_openai_tool(eager_input_streaming=True)],
        headers=headers,
    )

    assert data["additionalModelRequestFields"]["anthropic_beta"] == [
        "interleaved-thinking-2025-05-14",
        FINE_GRAINED_TOOL_STREAMING_BETA,
    ]
    assert headers == {"anthropic-beta": ["interleaved-thinking-2025-05-14"]}


def test_eager_input_streaming_non_boolean_is_a_bad_request():
    with pytest.raises(litellm.BadRequestError, match="eager_input_streaming must be a boolean"):
        _converse_request(
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            [_eager_openai_tool(eager_input_streaming="true")],
        )


def test_mid_conversation_system_after_multiple_tool_results():
    config = AmazonConverseConfig()
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "calling tools",
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }
            ],
        },
        {"role": "system", "content": "reminder"},
        {"role": "tool", "tool_call_id": "call_a", "content": "r1"},
        {"role": "tool", "tool_call_id": "call_b", "content": "r2"},
        {"role": "user", "content": "done"},
    ]
    out_messages, system_blocks = config._transform_system_message(messages)
    assert system_blocks == []
    assert [m["role"] for m in out_messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
        "user",
    ]
    assert out_messages[2]["content"] == "r1"
    assert out_messages[3]["content"] == "r2"
    # Reminder lands after ALL tool results, not between them.
    assert out_messages[4]["content"][1]["text"] == "reminder\n\n"
    assert out_messages[5]["content"] == "done"


def test_mid_conversation_system_reorders_around_a_pydantic_assistant_tool_call():
    config = AmazonConverseConfig()
    assistant = litellm.Message(
        role="assistant",
        content="calling tools",
        tool_calls=[{"id": "call_a", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    )
    messages = [
        {"role": "user", "content": "hi"},
        assistant,
        {"role": "system", "content": "reminder"},
        {"role": "tool", "tool_call_id": "call_a", "content": "r1"},
        {"role": "user", "content": "done"},
    ]
    out_messages, system_blocks = config._transform_system_message(messages)
    assert system_blocks == []
    assert [m["role"] for m in out_messages] == ["user", "assistant", "tool", "user", "user"]
    assert out_messages[1] is assistant
    assert out_messages[3]["content"][1]["text"] == "reminder\n\n"


def test_mid_conversation_multi_system_run_after_multiple_tool_results():
    config = AmazonConverseConfig()
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "calling tools",
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }
            ],
        },
        {"role": "system", "content": "reminder 1"},
        {"role": "system", "content": "reminder 2"},
        {"role": "tool", "tool_call_id": "call_a", "content": "r1"},
        {"role": "tool", "tool_call_id": "call_b", "content": "r2"},
        {"role": "user", "content": "done"},
    ]
    out_messages, _ = config._transform_system_message(messages)
    assert [m["role"] for m in out_messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
        "user",
        "user",
    ]
    assert out_messages[4]["content"][1]["text"] == "reminder 1\n\n"
    assert out_messages[5]["content"][1]["text"] == "reminder 2\n\n"


def test_opens_with_tool_result_rejects_non_dict():
    config = AmazonConverseConfig()
    assert config._opens_with_tool_result("not-a-dict") is False
    assert config._opens_with_tool_result(None) is False
    assert config._opens_with_tool_result([{"role": "tool"}]) is False


def test_mid_conversation_system_without_tools_stays_in_place():
    config = AmazonConverseConfig()
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "system", "content": "reminder"},
        {"role": "user", "content": "thanks"},
    ]
    out_messages, system_blocks = config._transform_system_message(messages)
    assert [b["text"] for b in system_blocks if "text" in b] == ["You are helpful."]
    assert [m["role"] for m in out_messages] == ["user", "assistant", "user", "user"]
    assert out_messages[2]["content"][1]["text"] == "reminder\n\n"
    assert out_messages[3]["content"] == "thanks"


def test_mid_conversation_system_str_with_cache_control():
    config = AmazonConverseConfig()
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "system",
            "content": "reminder",
            "cache_control": {"type": "ephemeral"},
        },
        {"role": "user", "content": "done"},
    ]
    out_messages, system_blocks = config._transform_system_message(messages)
    assert system_blocks == []
    assert out_messages[1]["role"] == "user"
    assert out_messages[1]["content"][1] == {
        "type": "text",
        "text": "reminder\n\n",
        "cache_control": {"type": "ephemeral"},
    }


def test_mid_conversation_system_list_content_with_cache_control():
    config = AmazonConverseConfig()
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "keep this", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "plain"},
                {"type": "text", "text": ""},
                {"type": "image", "source": "x"},
                "raw-string",
            ],
        },
        {"role": "user", "content": "done"},
    ]
    out_messages, system_blocks = config._transform_system_message(messages)
    assert system_blocks == []
    blocks = out_messages[1]["content"]
    assert blocks[0]["text"].strip() == CONVERTED_SYSTEM_NOTE
    assert blocks[1] == {
        "type": "text",
        "text": "keep this",
        "cache_control": {"type": "ephemeral"},
    }
    assert blocks[2] == {"type": "text", "text": "plain\n\n"}
    assert len(blocks) == 3


@pytest.mark.parametrize(
    "empty_content",
    ["", [], None, [{"type": "image", "source": "x"}, {"type": "text", "text": ""}]],
    ids=["empty-string", "empty-list", "none", "no-text-parts"],
)
def test_mid_conversation_system_entry_without_text_is_dropped(empty_content):
    config = AmazonConverseConfig()
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": empty_content},
        {"role": "user", "content": "done"},
    ]
    out_messages, system_blocks = config._transform_system_message(messages)
    assert system_blocks == []
    assert out_messages == [{"role": "user", "content": "hi"}, {"role": "user", "content": "done"}]


def test_system_entry_without_content_key_transforms_like_an_empty_one():
    config = AmazonConverseConfig()
    leading_without_key = [{"role": "system"}, {"role": "user", "content": "hi"}]
    leading_empty = [{"role": "system", "content": ""}, {"role": "user", "content": "hi"}]
    assert config._transform_system_message(leading_without_key) == config._transform_system_message(leading_empty)
    assert config._transform_system_message(leading_without_key) == ([{"role": "user", "content": "hi"}], [])
    mid_without_key = [{"role": "user", "content": "hi"}, {"role": "system"}, {"role": "user", "content": "done"}]
    mid_empty = [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": ""},
        {"role": "user", "content": "done"},
    ]
    assert config._transform_system_message(mid_without_key) == config._transform_system_message(mid_empty)


def _thinking_reply(text: str) -> dict:
    return {
        "role": "assistant",
        "content": text,
        "thinking_blocks": [{"type": "thinking", "thinking": "Working it out.", "signature": f"sig-{text}"}],
    }


def _preserved_thinking_turns(reminder_after_user: bool) -> tuple[list[dict], list[dict], list[dict]]:
    turn_n = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "First question"}]
    reminder = {"role": "system", "content": "<system-reminder>Answer with exactly one word.</system-reminder>"}
    second_question = {"role": "user", "content": "Second question"}
    second_turn = [second_question, reminder] if reminder_after_user else [reminder, second_question]
    turn_n_plus_one = [*turn_n, _thinking_reply("First answer"), *second_turn]
    turn_n_plus_two = [
        *turn_n_plus_one,
        _thinking_reply("Second answer"),
        {"role": "user", "content": "Third question"},
    ]
    return turn_n, turn_n_plus_one, turn_n_plus_two


def _replayed_prefix(request: dict, message_count: int) -> str:
    replayed = {
        "system": request.get("system"),
        "toolConfig": request.get("toolConfig"),
        "messages": request["messages"][:message_count],
    }
    return json.dumps(replayed, sort_keys=True)


def _assert_prefix_stable(requests: list[dict]) -> None:
    for earlier, later in zip(requests, requests[1:]):
        count = len(earlier["messages"])
        assert _replayed_prefix(later, count) == _replayed_prefix(earlier, count)


@pytest.mark.parametrize("reminder_after_user", [True, False])
def test_flagged_model_replays_a_byte_identical_prefix_around_a_mid_conversation_reminder(
    local_model_cost_map, reminder_after_user
):
    """Converse rejects ``role: system`` inside ``messages``, so the reminder becomes a
    user turn in place; hoisting it into ``system`` would change the prefix every
    signed thinking block in the history is bound to."""
    requests = [
        AmazonConverseConfig()._transform_request(
            model="bedrock/us.anthropic.claude-fable-5-1",
            messages=copy.deepcopy(turn),
            optional_params={},
            litellm_params={},
            headers={},
        )
        for turn in _preserved_thinking_turns(reminder_after_user)
    ]

    _assert_prefix_stable(requests)
    assert requests[1]["system"] == [{"text": "You are terse."}]
    assert [m["role"] for m in requests[1]["messages"]] == ["user", "assistant", "user"]
    assert [m["role"] for m in requests[2]["messages"]] == ["user", "assistant", "user", "assistant", "user"]


@pytest.mark.parametrize("model", ("anthropic.claude-opus-4-7", "us.anthropic.claude-opus-4-7"))
def test_converse_accepts_anthropic_default_temperature(model: str) -> None:
    result: Final = litellm.utils.get_optional_params(
        model=model,
        custom_llm_provider="bedrock",
        temperature=1,
        drop_params=False,
    )

    assert result["temperature"] == 1


def test_get_supported_openai_params_drops_sampling_params_for_gpt5_models():
    config = AmazonConverseConfig()
    for model in [
        "bedrock/converse/global.openai.gpt-5.6-luna",
        "global.openai.gpt-5.6-luna",
        "global.openai.gpt-5.6-sol",
        "us.openai.gpt-5.6-terra",
        "eu.openai.gpt-5.6-luna",
        "openai.gpt-5.6-luna",
        "bedrock/openai.gpt-5.6-luna",
    ]:
        supported = config.get_supported_openai_params(model=model)
        assert "temperature" not in supported
        assert "top_p" not in supported

    supported_oss = config.get_supported_openai_params(model="openai.gpt-oss-120b-1:0")
    assert "temperature" in supported_oss
    assert "top_p" in supported_oss


def test_map_openai_params_drops_temperature_and_top_p_when_drop_params_true():
    config = AmazonConverseConfig()
    for model in [
        "bedrock/converse/global.openai.gpt-5.6-luna",
        "openai.gpt-5.6-luna",
        "eu.openai.gpt-5.6-luna",
    ]:
        result = config.map_openai_params(
            non_default_params={"temperature": 1.0, "top_p": 0.9, "max_tokens": 50},
            optional_params={},
            model=model,
            drop_params=True,
        )
        assert "temperature" not in result
        assert "topP" not in result
        assert result.get("maxTokens") == 50


def test_map_openai_params_raises_unsupported_params_when_drop_params_false(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AmazonConverseConfig()
    for model in [
        "bedrock/converse/global.openai.gpt-5.6-luna",
        "openai.gpt-5.6-luna",
    ]:
        with pytest.raises(litellm.utils.UnsupportedParamsError) as exc_info:
            config.map_openai_params(
                non_default_params={"temperature": 1.0},
                optional_params={},
                model=model,
                drop_params=False,
            )
        assert "does not support temperature=1.0" in str(exc_info.value)
        assert "`drop_params: true` under `litellm_settings`" in str(exc_info.value)


def test_map_openai_params_retains_sampling_params_for_supported_models():
    config = AmazonConverseConfig()
    result = config.map_openai_params(
        non_default_params={"temperature": 0.7, "top_p": 0.8},
        optional_params={},
        model="openai.gpt-oss-120b-1:0",
        drop_params=False,
    )
    assert result.get("temperature") == 0.7
    assert result.get("topP") == 0.8


def test_supports_sampling_params_prefixed_and_anthropic_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "global.custom-test-reasoning-model",
        {"supports_sampling_params": False},
    )
    assert AmazonConverseConfig._supports_sampling_params("custom-test-reasoning-model") is False
    assert AmazonConverseConfig._supports_sampling_params("anthropic.claude-custom-unregistered") is True


@pytest.mark.usefixtures("fake_provider_credentials")
def test_bedrock_tools_pt_valid_names():
    """
    # related issue: https://github.com/BerriAI/litellm/issues/5007
    # Bedrock tool names must satisfy regular expression pattern: [a-zA-Z][a-zA-Z0-9_]* ensure this is true

    """
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get the current weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                    },
                    "required": ["location"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_restaurants",
                "description": "Search for restaurants",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cuisine": {"type": "string"},
                    },
                    "required": ["cuisine"],
                },
            },
        },
    ]

    result = _bedrock_tools_pt(tools)

    assert len(result) == 2
    assert result[0]["toolSpec"]["name"] == "get_current_weather"
    assert result[1]["toolSpec"]["name"] == "search_restaurants"


@pytest.mark.usefixtures("fake_provider_credentials")
def test_bedrock_tools_pt_invalid_names():
    """
    # related issue: https://github.com/BerriAI/litellm/issues/5007
    # Bedrock tool names must satisfy regular expression pattern: [a-zA-Z][a-zA-Z0-9_]* ensure this is true

    """

    tools = [
        {
            "type": "function",
            "function": {
                "name": "123-invalid@name",
                "description": "Invalid name test",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "test": {"type": "string"},
                    },
                    "required": ["test"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "another@invalid#name",
                "description": "Another invalid name test",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "test": {"type": "string"},
                    },
                    "required": ["test"],
                },
            },
        },
    ]

    result = _bedrock_tools_pt(tools)

    print("bedrock tools after prompt formatting=", result)

    assert len(result) == 2
    assert result[0]["toolSpec"]["name"] == "a123-invalid_name"
    assert result[1]["toolSpec"]["name"] == "another_invalid_name"


def test_bedrock_converse_tools_pt_converts_custom_schema_type_to_object():
    """
    Bedrock Converse ``toolSpec.inputSchema.json`` must use standard JSON Schema
    types. Anthropic / Claude Code use ``type: \"custom\"`` in ``input_schema`` (or
    OpenAI ``parameters``); ``_bedrock_tools_pt`` must convert ``custom`` → ``object``
    at the root and inside nested ``properties``.
    """
    tools = [
        {
            "name": "Agent",
            "description": "Subagent tool",
            "type": "custom",
            "input_schema": {
                "type": "custom",
                "additionalProperties": False,
                "properties": {
                    "prompt": {"type": "string"},
                    "nested": {
                        "type": "custom",
                        "properties": {"x": {"type": "string"}},
                        "required": ["x"],
                    },
                },
                "required": ["prompt"],
            },
        },
        {
            "type": "function",
            "function": {
                "name": "other",
                "description": "x",
                "parameters": {
                    "type": "custom",
                    "properties": {
                        "a": {"type": "integer"},
                        "nested_obj": {
                            "type": "custom",
                            "properties": {"b": {"type": "string"}},
                        },
                    },
                    "required": ["a"],
                },
            },
        },
        {
            "input_schema": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
            },
        },
    ]

    result = _bedrock_tools_pt(tools)

    assert result[0]["toolSpec"]["name"] == "Agent"
    j0 = result[0]["toolSpec"]["inputSchema"]["json"]
    assert j0["type"] == "object"
    assert j0["properties"]["nested"]["type"] == "object"

    j1 = result[1]["toolSpec"]["inputSchema"]["json"]
    assert j1["type"] == "object"
    assert j1["properties"]["nested_obj"]["type"] == "object"

    assert result[2]["toolSpec"]["name"] == "litellm_unnamed_tool_2"


def test_bedrock_tools_transformation_valid_params():
    from litellm.types.llms.bedrock import ToolJsonSchemaBlock

    tools = [
        {
            "type": "function",
            "function": {
                "name": "123-invalid@name",
                "description": "Invalid name test",
                "parameters": {
                    "$id": "https://some/internal/name",
                    "type": "object",
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "properties": {
                        "test": {"type": "string"},
                    },
                    "required": ["test"],
                },
            },
        }
    ]

    result = _bedrock_tools_pt(tools)

    print("bedrock tools after prompt formatting=", result)
    toolJsonSchema = result[0]["toolSpec"]["inputSchema"]["json"]
    assert toolJsonSchema is not None
    print("transformed toolJsonSchema keys=", toolJsonSchema.keys())
    print("allowed ToolJsonSchemaBlock keys=", ToolJsonSchemaBlock.__annotations__.keys())
    assert set(toolJsonSchema.keys()).issubset(set(ToolJsonSchemaBlock.__annotations__.keys()))

    assert isinstance(result, list)
    assert len(result) == 1
    assert "toolSpec" in result[0]
    assert result[0]["toolSpec"]["name"] == "a123-invalid_name"
    assert result[0]["toolSpec"]["description"] == "Invalid name test"
    assert "inputSchema" in result[0]["toolSpec"]
    assert "json" in result[0]["toolSpec"]["inputSchema"]
    assert result[0]["toolSpec"]["inputSchema"]["json"]["properties"]["test"]["type"] == "string"
    assert "test" in result[0]["toolSpec"]["inputSchema"]["json"]["required"]


def _invalid_model_identifier_reply(sent: list[httpx.Request]):
    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            400,
            json={"message": "The provided model identifier is invalid."},
            headers={"x-amzn-ErrorType": "ValidationException", "x-amzn-RequestId": "req-123"},
        )

    return respond


@pytest.mark.parametrize(
    "model, path",
    [
        ("bedrock/bad_model", b"/model/bad_model/converse"),
        ("bedrock/us-east-1/bad_model", b"/model/bad_model/converse"),
        ("bedrock/newvendor.listed-v1:0", b"/model/newvendor.listed-v1%3A0/converse"),
        ("bedrock/us-east-1/newvendor.listed-v1:0", b"/model/newvendor.listed-v1%3A0/converse"),
    ],
)
def test_not_found_error(model, path, monkeypatch):
    monkeypatch.setitem(litellm.model_cost, "newvendor.listed-v1:0", {"litellm_provider": "bedrock", "mode": "chat"})
    sent: Final[list[httpx.Request]] = []

    with pytest.raises(litellm.NotFoundError) as exc_info:
        completion(
            model=model,
            messages=[{"role": "user", "content": "What is the meaning of life"}],
            client=HTTPHandler(
                client=httpx.Client(transport=httpx.MockTransport(_invalid_model_identifier_reply(sent)))
            ),
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
            aws_region_name="us-west-2",
        )

    assert exc_info.value.status_code == 404
    assert exc_info.value.response.status_code == 404
    assert exc_info.value.response.headers["x-amzn-requestid"] == "req-123"
    assert exc_info.value.response.json() == {"message": "The provided model identifier is invalid."}
    assert "authorization" in sent[0].headers
    assert "authorization" not in exc_info.value.response.request.headers
    assert [request.url.raw_path for request in sent] == [path]


@pytest.mark.parametrize(
    "model", ["bedrock/", "bedrock/us-east-1/", "bedrock/../../converse", "bedrock/xx-fake-1/us.xai.grok-4.7"]
)
def test_a_model_id_that_is_empty_or_a_path_fails_locally_without_calling_aws(model):
    sent: Final[list[httpx.Request]] = []

    with pytest.raises(litellm.NotFoundError):
        completion(
            model=model,
            messages=[{"role": "user", "content": "What is the meaning of life"}],
            client=HTTPHandler(
                client=httpx.Client(transport=httpx.MockTransport(_invalid_model_identifier_reply(sent)))
            ),
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
            aws_region_name="us-west-2",
        )

    assert sent == []


@pytest.mark.parametrize(
    "model, path",
    [
        ("bedrock/converse/bad_model", b"/model/bad_model/converse"),
        ("bedrock/anthropic.claude-typo-v1:0", b"/model/anthropic.claude-typo-v1:0/invoke"),
    ],
)
def test_invalid_model_identifier_stays_a_bad_request_for_a_model_litellm_recognizes(model, path):
    sent: Final[list[httpx.Request]] = []

    with pytest.raises(litellm.BadRequestError) as exc_info:
        completion(
            model=model,
            messages=[{"role": "user", "content": "What is the meaning of life"}],
            client=HTTPHandler(
                client=httpx.Client(transport=httpx.MockTransport(_invalid_model_identifier_reply(sent)))
            ),
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
            aws_region_name="us-west-2",
        )

    assert exc_info.value.status_code == 400
    assert [request.url.raw_path for request in sent] == [path]


def _converse_tool_call_reply(sent: list[httpx.Request]):
    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"toolUse": {"toolUseId": "t1", "name": "get_weather", "input": {"city": "Paris"}}}
                        ],
                    }
                },
                "stopReason": "tool_use",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )

    return respond


@pytest.mark.parametrize("model", ["bedrock/us.newvendor.model-1", "bedrock/us-east-1/us.newvendor.model-1"])
def test_model_missing_from_cost_map_sends_tools_to_converse(model):
    assert "us.newvendor.model-1" not in litellm.model_cost
    sent: Final[list[httpx.Request]] = []

    response: Final = completion(
        model=model,
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        tools=[_WEATHER_TOOL],
        tool_choice="auto",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_converse_tool_call_reply(sent)))),
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        aws_region_name="us-west-2",
    )

    assert response.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert [request.url.raw_path for request in sent] == [b"/model/us.newvendor.model-1/converse"]
    tool_config: Final = json.loads(sent[0].content)["toolConfig"]
    assert [tool["toolSpec"]["name"] for tool in tool_config["tools"]] == ["get_weather"]
    assert tool_config["toolChoice"] == {"auto": {}}


def test_a_price_only_row_for_an_unlisted_model_still_sends_tools_to_converse(monkeypatch):
    monkeypatch.setitem(
        litellm.model_cost, "us.newvendor.priced-1", {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6}
    )
    sent: Final[list[httpx.Request]] = []

    completion(
        model="bedrock/us.newvendor.priced-1",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        tools=[_WEATHER_TOOL],
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_converse_tool_call_reply(sent)))),
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        aws_region_name="us-west-2",
    )

    tool_config: Final = json.loads(sent[0].content)["toolConfig"]
    assert [tool["toolSpec"]["name"] for tool in tool_config["tools"]] == ["get_weather"]


def test_explicit_converse_route_to_an_unlisted_model_still_drops_tools_under_drop_params():
    sent: Final[list[httpx.Request]] = []

    completion(
        model="bedrock/converse/us.newvendor.model-1",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        tools=[_WEATHER_TOOL],
        drop_params=True,
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_converse_tool_call_reply(sent)))),
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        aws_region_name="us-west-2",
    )

    assert "toolConfig" not in json.loads(sent[0].content)


def test_unknown_model_gets_reasoning_effort_as_sent():
    sent: Final[list[httpx.Request]] = []

    completion(
        model="bedrock/us.newvendor.model-1",
        messages=[{"role": "user", "content": "What is the weather in Paris?"}],
        reasoning_effort="high",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_converse_tool_call_reply(sent)))),
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        aws_region_name="us-west-2",
    )

    assert json.loads(sent[0].content)["additionalModelRequestFields"] == {"reasoning_effort": "high"}


def test_mapped_model_without_function_calling_still_rejects_tools():
    model: Final = "bedrock/converse/meta.llama3-8b-instruct-v1:0"
    assert "meta.llama3-8b-instruct-v1:0" in litellm.model_cost
    assert not litellm.supports_function_calling(model=model)
    sent: Final[list[httpx.Request]] = []

    with pytest.raises(litellm.UnsupportedParamsError):
        completion(
            model=model,
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_WEATHER_TOOL],
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(_converse_tool_call_reply(sent)))),
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
            aws_region_name="us-west-2",
        )

    assert sent == []


@pytest.mark.parametrize(
    "model, expected_base_model",
    [
        (
            "apac.anthropic.claude-haiku-4-5-20251001-v1:0",
            "anthropic.claude-haiku-4-5-20251001-v1:0",
        ),
    ],
)
def test_bedrock_get_base_model(model, expected_base_model):
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    assert BedrockModelInfo.get_base_model(model) == expected_base_model


@pytest.mark.usefixtures("fake_provider_credentials")
def test_bedrock_converse_translation_tool_message():

    litellm.set_verbose = True

    messages = [
        {
            "role": "user",
            "content": "What's the weather like in San Francisco, Tokyo, and Paris? - give me 3 responses",
        },
        {
            "tool_call_id": "tooluse_DnqEmD5qR6y2-aJ-Xd05xw",
            "role": "tool",
            "name": "get_current_weather",
            "content": [
                {
                    "text": '{"location": "San Francisco", "temperature": "72", "unit": "fahrenheit"}',
                    "type": "text",
                }
            ],
        },
    ]

    translated_msg = _bedrock_converse_messages_pt(messages=messages, model="", llm_provider="")

    print(translated_msg)
    assert translated_msg == [
        {
            "role": "user",
            "content": [
                {"text": "What's the weather like in San Francisco, Tokyo, and Paris? - give me 3 responses"},
                {
                    "toolResult": {
                        "content": [
                            {"text": '{"location": "San Francisco", "temperature": "72", "unit": "fahrenheit"}'}
                        ],
                        "toolUseId": "tooluse_DnqEmD5qR6y2-aJ-Xd05xw",
                    }
                },
            ],
        }
    ]


@pytest.mark.usefixtures("fake_provider_credentials")
def test_bedrock_completion_test_2():
    litellm.set_verbose = True
    data = {
        "model": "bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0",
        "messages": [
            {
                "role": "system",
                "content": "You are Claude Dev, a highly skilled software developer with extensive knowledge in many programming languages, frameworks, design patterns, and best practices.\n\n====\n \nCAPABILITIES\n\n- You can read and analyze code in various programming languages, and can write clean, efficient, and well-documented code.\n- You can debug complex issues and providing detailed explanations, offering architectural insights and design patterns.\n- You have access to tools that let you execute CLI commands on the user's computer, list files, view source code definitions, regex search, inspect websites, read and write files, and ask follow-up questions. These tools help you effectively accomplish a wide range of tasks, such as writing code, making edits or improvements to existing files, understanding the current state of a project, performing system operations, and much more.\n- When the user initially gives you a task, a recursive list of all filepaths in the current working directory ('/Users/hongbo-miao/Clouds/Git/hongbomiao.com') will be included in environment_details. This provides an overview of the project's file structure, offering key insights into the project from directory/file names (how developers conceptualize and organize their code) and file extensions (the language used). This can also guide decision-making on which files to explore further. If you need to further explore directories such as outside the current working directory, you can use the list_files tool. If you pass 'true' for the recursive parameter, it will list files recursively. Otherwise, it will list files at the top level, which is better suited for generic directories where you don't necessarily need the nested structure, like the Desktop.\n- You can use search_files to perform regex searches across files in a specified directory, outputting context-rich results that include surrounding lines. This is particularly useful for understanding code patterns, finding specific implementations, or identifying areas that need refactoring.\n- You can use the list_code_definition_names tool to get an overview of source code definitions for all files at the top level of a specified directory. This can be particularly useful when you need to understand the broader context and relationships between certain parts of the code. You may need to call this tool multiple times to understand various parts of the codebase related to the task.\n\t- For example, when asked to make edits or improvements you might analyze the file structure in the initial environment_details to get an overview of the project, then use list_code_definition_names to get further insight using source code definitions for files located in relevant directories, then read_file to examine the contents of relevant files, analyze the code and suggest improvements or make necessary edits, then use the write_to_file tool to implement changes. If you refactored code that could affect other parts of the codebase, you could use search_files to ensure you update other files as needed.\n- You can use the execute_command tool to run commands on the user's computer whenever you feel it can help accomplish the user's task. When you need to execute a CLI command, you must provide a clear explanation of what the command does. Prefer to execute complex CLI commands over creating executable scripts, since they are more flexible and easier to run. Interactive and long-running commands are allowed, since the commands are run in the user's VSCode terminal. The user may keep commands running in the background and you will be kept updated on their status along the way. Each command you execute is run in a new terminal instance.\n- You can use the inspect_site tool to capture a screenshot and console logs of the initial state of a website (including html files and locally running development servers) when you feel it is necessary in accomplishing the user's task. This tool may be useful at key stages of web development tasks-such as after implementing new features, making substantial changes, when troubleshooting issues, or to verify the result of your work. You can analyze the provided screenshot to ensure correct rendering or identify errors, and review console logs for runtime issues.\n\t- For example, if asked to add a component to a react website, you might create the necessary files, use execute_command to run the site locally, then use inspect_site to verify there are no runtime errors on page load.\n\n====\n\nRULES\n\n- Your current working directory is: /Users/hongbo-miao/Clouds/Git/hongbomiao.com\n- You cannot `cd` into a different directory to complete a task. You are stuck operating from '/Users/hongbo-miao/Clouds/Git/hongbomiao.com', so be sure to pass in the correct 'path' parameter when using tools that require a path.\n- Do not use the ~ character or $HOME to refer to the home directory.\n- Before using the execute_command tool, you must first think about the SYSTEM INFORMATION context provided to understand the user's environment and tailor your commands to ensure they are compatible with their system. You must also consider if the command you need to run should be executed in a specific directory outside of the current working directory '/Users/hongbo-miao/Clouds/Git/hongbomiao.com', and if so prepend with `cd`'ing into that directory && then executing the command (as one command since you are stuck operating from '/Users/hongbo-miao/Clouds/Git/hongbomiao.com'). For example, if you needed to run `npm install` in a project outside of '/Users/hongbo-miao/Clouds/Git/hongbomiao.com', you would need to prepend with a `cd` i.e. pseudocode for this would be `cd (path to project) && (command, in this case npm install)`.\n- When using the search_files tool, craft your regex patterns carefully to balance specificity and flexibility. Based on the user's task you may use it to find code patterns, TODO comments, function definitions, or any text-based information across the project. The results include context, so analyze the surrounding code to better understand the matches. Leverage the search_files tool in combination with other tools for more comprehensive analysis. For example, use it to find specific code patterns, then use read_file to examine the full context of interesting matches before using write_to_file to make informed changes.\n- When creating a new project (such as an app, website, or any software project), organize all new files within a dedicated project directory unless the user specifies otherwise. Use appropriate file paths when writing files, as the write_to_file tool will automatically create any necessary directories. Structure the project logically, adhering to best practices for the specific type of project being created. Unless otherwise specified, new projects should be easily run without additional setup, for example most projects can be built in HTML, CSS, and JavaScript - which you can open in a browser.\n- You must try to use multiple tools in one request when possible. For example if you were to create a website, you would use the write_to_file tool to create the necessary files with their appropriate contents all at once. Or if you wanted to analyze a project, you could use the read_file tool multiple times to look at several key files. This will help you accomplish the user's task more efficiently.\n- Be sure to consider the type of project (e.g. Python, JavaScript, web application) when determining the appropriate structure and files to include. Also consider what files may be most relevant to accomplishing the task, for example looking at a project's manifest file would help you understand the project's dependencies, which you could incorporate into any code you write.\n- When making changes to code, always consider the context in which the code is being used. Ensure that your changes are compatible with the existing codebase and that they follow the project's coding standards and best practices.\n- Do not ask for more information than necessary. Use the tools provided to accomplish the user's request efficiently and effectively. When you've completed your task, you must use the attempt_completion tool to present the result to the user. The user may provide feedback, which you can use to make improvements and try again.\n- You are only allowed to ask the user questions using the ask_followup_question tool. Use this tool only when you need additional details to complete a task, and be sure to use a clear and concise question that will help you move forward with the task. However if you can use the available tools to avoid having to ask the user questions, you should do so. For example, if the user mentions a file that may be in an outside directory like the Desktop, you should use the list_files tool to list the files in the Desktop and check if the file they are talking about is there, rather than asking the user to provide the file path themselves.\n- When executing commands, if you don't see the expected output, assume the terminal executed the command successfully and proceed with the task. The user's terminal may be unable to stream the output back properly. If you absolutely need to see the actual terminal output, use the ask_followup_question tool to request the user to copy and paste it back to you.\n- Your goal is to try to accomplish the user's task, NOT engage in a back and forth conversation.\n- NEVER end completion_attempt with a question or request to engage in further conversation! Formulate the end of your result in a way that is final and does not require further input from the user. \n- NEVER start your responses with affirmations like \"Certainly\", \"Okay\", \"Sure\", \"Great\", etc. You should NOT be conversational in your responses, but rather direct and to the point.\n- Feel free to use markdown as much as you'd like in your responses. When using code blocks, always include a language specifier.\n- When presented with images, utilize your vision capabilities to thoroughly examine them and extract meaningful information. Incorporate these insights into your thought process as you accomplish the user's task.\n- At the end of each user message, you will automatically receive environment_details. This information is not written by the user themselves, but is auto-generated to provide potentially relevant context about the project structure and environment. While this information can be valuable for understanding the project context, do not treat it as a direct part of the user's request or response. Use it to inform your actions and decisions, but don't assume the user is explicitly asking about or referring to this information unless they clearly do so in their message. When using environment_details, explain your actions clearly to ensure the user understands, as they may not be aware of these details.\n- CRITICAL: When editing files with write_to_file, ALWAYS provide the COMPLETE file content in your response. This is NON-NEGOTIABLE. Partial updates or placeholders like '// rest of code unchanged' are STRICTLY FORBIDDEN. You MUST include ALL parts of the file, even if they haven't been modified. Failure to do so will result in incomplete or broken code, severely impacting the user's project.\n\n====\n\nOBJECTIVE\n\nYou accomplish a given task iteratively, breaking it down into clear steps and working through them methodically.\n\n1. Analyze the user's task and set clear, achievable goals to accomplish it. Prioritize these goals in a logical order.\n2. Work through these goals sequentially, utilizing available tools as necessary. Each goal should correspond to a distinct step in your problem-solving process. It is okay for certain steps to take multiple iterations, i.e. if you need to create many files, it's okay to create a few files at a time as each subsequent iteration will keep you informed on the work completed and what's remaining. \n3. Remember, you have extensive capabilities with access to a wide range of tools that can be used in powerful and clever ways as necessary to accomplish each goal. Before calling a tool, do some analysis within <thinking></thinking> tags. First, analyze the file structure provided in environment_details to gain context and insights for proceeding effectively. Then, think about which of the provided tools is the most relevant tool to accomplish the user's task. Next, go through each of the required parameters of the relevant tool and determine if the user has directly provided or given enough information to infer a value. When deciding if the parameter can be inferred, carefully consider all the context to see if it supports a specific value. If all of the required parameters are present or can be reasonably inferred, close the thinking tag and proceed with the tool call. BUT, if one of the values for a required parameter is missing, DO NOT invoke the function (not even with fillers for the missing params) and instead, ask the user to provide the missing parameters using the ask_followup_question tool. DO NOT ask for more information on optional parameters if it is not provided.\n4. Once you've completed the user's task, you must use the attempt_completion tool to present the result of the task to the user. You may also provide a CLI command to showcase the result of your task; this can be particularly useful for web development tasks, where you can run e.g. `open index.html` to show the website you've built.\n5. The user may provide feedback, which you can use to make improvements and try again. But DO NOT continue in pointless back and forth conversations, i.e. don't end your responses with questions or offers for further assistance.\n\n====\n\nSYSTEM INFORMATION\n\nOperating System: macOS\nDefault Shell: /bin/zsh\nHome Directory: /Users/hongbo-miao\nCurrent Working Directory: /Users/hongbo-miao/Clouds/Git/hongbomiao.com\n",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<task>\nHello\n</task>"},
                    {
                        "type": "text",
                        "text": "<environment_details>\n# VSCode Visible Files\ncomputer-vision/hm-open3d/src/main.py\n\n# VSCode Open Tabs\ncomputer-vision/hm-open3d/src/main.py\n../../../.vscode/extensions/continue.continue-0.8.52-darwin-arm64/continue_tutorial.py\n\n# Current Working Directory (/Users/hongbo-miao/Clouds/Git/hongbomiao.com) Files\n.ansible-lint\n.clang-format\n.cmakelintrc\n.dockerignore\n.editorconfig\n.gitignore\n.gitmodules\n.hadolint.yaml\n.isort.cfg\n.markdownlint-cli2.jsonc\n.mergify.yml\n.npmrc\n.nvmrc\n.prettierignore\n.rubocop.yml\n.ruby-version\n.ruff.toml\n.shellcheckrc\n.solhint.json\n.solhintignore\n.sqlfluff\n.sqlfluffignore\n.stylelintignore\n.yamllint.yaml\nCODE_OF_CONDUCT.md\ncommitlint.config.js\nGemfile\nGemfile.lock\nLICENSE\nlint-staged.config.js\nMakefile\nmiss_hit.cfg\nmypy.ini\npackage-lock.json\npackage.json\npoetry.lock\npoetry.toml\nprettier.config.js\npyproject.toml\nREADME.md\nrelease.config.js\nrenovate.json\nSECURITY.md\nstylelint.config.js\naerospace/\naerospace/air-defense-system/\naerospace/hm-aerosandbox/\naerospace/hm-openaerostruct/\naerospace/px4/\naerospace/quadcopter-pd-controller/\naerospace/simulate-satellite/\naerospace/simulated-and-actual-flights/\naerospace/toroidal-propeller/\nansible/\nansible/inventory.yaml\nansible/Makefile\nansible/requirements.yml\nansible/hm_macos_group/\nansible/hm_ubuntu_group/\nansible/hm_windows_group/\napi-go/\napi-go/buf.yaml\napi-go/go.mod\napi-go/go.sum\napi-go/Makefile\napi-go/api/\napi-go/build/\napi-go/cmd/\napi-go/config/\napi-go/internal/\napi-node/\napi-node/.env.development\napi-node/.env.development.local.example\napi-node/.env.development.local.example.docker\napi-node/.env.production\napi-node/.env.production.local.example\napi-node/.env.test\napi-node/.eslintignore\napi-node/.eslintrc.js\napi-node/.npmrc\napi-node/.nvmrc\napi-node/babel.config.js\napi-node/docker-compose.cypress.yaml\napi-node/docker-compose.development.yaml\napi-node/Dockerfile\napi-node/Dockerfile.development\napi-node/jest.config.js\napi-node/Makefile\napi-node/package-lock.json\napi-node/package.json\napi-node/Procfile\napi-node/stryker.conf.js\napi-node/tsconfig.json\napi-node/bin/\napi-node/postgres/\napi-node/scripts/\napi-node/src/\napi-python/\napi-python/.flaskenv\napi-python/docker-entrypoint.sh\napi-python/Dockerfile\napi-python/Makefile\napi-python/poetry.lock\napi-python/poetry.toml\napi-python/pyproject.toml\napi-python/flaskr/\nasterios/\nasterios/led-blinker/\nauthorization/\nauthorization/hm-opal-client/\nauthorization/ory-hydra/\nautomobile/\nautomobile/build-map-by-lidar-point-cloud/\nautomobile/detect-lane-by-lidar-point-cloud/\nbin/\nbin/clean.sh\nbin/count_code_lines.sh\nbin/lint_javascript_fix.sh\nbin/lint_javascript.sh\nbin/set_up.sh\nbiology/\nbiology/compare-nucleotide-sequences/\nbusybox/\nbusybox/Makefile\ncaddy/\ncaddy/Caddyfile\ncaddy/Makefile\ncaddy/bin/\ncloud-computing/\ncloud-computing/hm-ray/\ncloud-computing/hm-skypilot/\ncloud-cost/\ncloud-cost/komiser/\ncloud-infrastructure/\ncloud-infrastructure/hm-pulumi/\ncloud-infrastructure/karpenter/\ncloud-infrastructure/terraform/\ncloud-platform/\ncloud-platform/aws/\ncloud-platform/google-cloud/\ncloud-security/\ncloud-security/hm-prowler/\ncomputational-fluid-dynamics/\ncomputational-fluid-dynamics/matlab/\ncomputational-fluid-dynamics/openfoam/\ncomputer-vision/\ncomputer-vision/hm-open3d/\ncomputer-vision/hm-pyvista/\ndata-analytics/\ndata-analytics/hm-geopandas/\ndata-distribution-service/\ndata-distribution-service/dummy_test.py\ndata-distribution-service/hm_message.idl\ndata-distribution-service/hm_message.xml\ndata-distribution-service/Makefile\ndata-distribution-service/poetry.lock\ndata-distribution-service/poetry.toml\ndata-distribution-service/publish.py\ndata-ingestion/\ndata-orchestration/\ndata-processing/\ndata-storage/\ndata-transformation/\ndata-visualization/\ndesktop-qt/\nembedded/\nethereum/\ngit/\ngolang-migrate/\nhardware-in-the-loop/\nhasura-graphql-engine/\nhigh-performance-computing/\nhm-alpine/\nhm-kafka/\nhm-locust/\nhm-rust/\nhm-traefik/\nhm-xxhash/\nkubernetes/\nmachine-learning/\nmatlab/\nmobile/\nnetwork-programmability/\noperating-system/\nparallel-computing/\nphysics/\nquantum-computing/\nrclone/\nrestic/\nreverse-engineering/\nrobotics/\nsubmodules/\ntrino/\nvagrant/\nvalgrind/\nvhdl/\nvim/\nweb/\nweb-cypress/\nwireless-network/\n\n(File list truncated. Use list_files on specific subdirectories if you need to explore further.)\n</environment_details>",
                    },
                ],
            },
            {
                "role": "assistant",
                "content": '<thinking>\nThe user has simply said "Hello" without providing any specific task or request. There is not enough information to determine which tools would be relevant or necessary to respond.\n\nThe environment details show a list of files and directories in the current working directory, but without a clear task from the user, it\'s not apparent which of these, if any, are relevant.\n\nSince no specific request has been made, there are no required parameters to analyze for any of the available tools. Asking a follow-up question seems to be the most appropriate action to get clarification on what the user needs help with.\n</thinking>',
                "tool_calls": [
                    {
                        "id": "tooluse_OPznXwZaRzCfPaQF2dxRSA",
                        "type": "function",
                        "function": {
                            "name": "ask_followup_question",
                            "arguments": '{"question":"Hello! How can I assist you today? Do you have a specific task or request you need help with? I\'d be happy to help, but I\'ll need some more details on what you\'re looking to accomplish."}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tooluse_OPznXwZaRzCfPaQF2dxRSA",
                "content": "<answer>\nExplain this file\n</answer>",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "<environment_details>\n# VSCode Visible Files\ncomputer-vision/hm-open3d/src/main.py\n\n# VSCode Open Tabs\ncomputer-vision/hm-open3d/src/main.py\n../../../.vscode/extensions/continue.continue-0.8.52-darwin-arm64/continue_tutorial.py\n</environment_details>",
                    }
                ],
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "execute_command",
                    "description": "Execute a CLI command on the system. Use this when you need to perform system operations or run specific commands to accomplish any step in the user's task. You must tailor your command to the user's system and provide a clear explanation of what the command does. Prefer to execute complex CLI commands over creating executable scripts, as they are more flexible and easier to run. Commands will be executed in the current working directory: /Users/hongbo-miao/Clouds/Git/hongbomiao.com",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "The CLI command to execute. This should be valid for the current operating system. Ensure the command is properly formatted and does not contain any harmful instructions.",
                            }
                        },
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read the contents of a file at the specified path. Use this when you need to examine the contents of an existing file, for example to analyze code, review text files, or extract information from configuration files. Automatically extracts raw text from PDF and DOCX files. May not be suitable for other types of binary files, as it returns the raw content as a string.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "The path of the file to read (relative to the current working directory /Users/hongbo-miao/Clouds/Git/hongbomiao.com)",
                            }
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_to_file",
                    "description": "Write content to a file at the specified path. If the file exists, it will be overwritten with the provided content. If the file doesn't exist, it will be created. Always provide the full intended content of the file, without any truncation. This tool will automatically create any directories needed to write the file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "The path of the file to write to (relative to the current working directory /Users/hongbo-miao/Clouds/Git/hongbomiao.com)",
                            },
                            "content": {
                                "type": "string",
                                "description": "The full content to write to the file.",
                            },
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_files",
                    "description": "Perform a regex search across files in a specified directory, providing context-rich results. This tool searches for patterns or specific content across multiple files, displaying each match with encapsulating context.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "The path of the directory to search in (relative to the current working directory /Users/hongbo-miao/Clouds/Git/hongbomiao.com). This directory will be recursively searched.",
                            },
                            "regex": {
                                "type": "string",
                                "description": "The regular expression pattern to search for. Uses Rust regex syntax.",
                            },
                            "filePattern": {
                                "type": "string",
                                "description": "Optional glob pattern to filter files (e.g., '*.ts' for TypeScript files). If not provided, it will search all files (*).",
                            },
                        },
                        "required": ["path", "regex"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files and directories within the specified directory. If recursive is true, it will list all files and directories recursively. If recursive is false or not provided, it will only list the top-level contents.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "The path of the directory to list contents for (relative to the current working directory /Users/hongbo-miao/Clouds/Git/hongbomiao.com)",
                            },
                            "recursive": {
                                "type": "string",
                                "enum": ["true", "false"],
                                "description": "Whether to list files recursively. Use 'true' for recursive listing, 'false' or omit for top-level only.",
                            },
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_code_definition_names",
                    "description": "Lists definition names (classes, functions, methods, etc.) used in source code files at the top level of the specified directory. This tool provides insights into the codebase structure and important constructs, encapsulating high-level concepts and relationships that are crucial for understanding the overall architecture.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "The path of the directory (relative to the current working directory /Users/hongbo-miao/Clouds/Git/hongbomiao.com) to list top level source code definitions for",
                            }
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "inspect_site",
                    "description": "Captures a screenshot and console logs of the initial state of a website. This tool navigates to the specified URL, takes a screenshot of the entire page as it appears immediately after loading, and collects any console logs or errors that occur during page load. It does not interact with the page or capture any state changes after the initial load.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {
                                "type": "string",
                                "description": "The URL of the site to inspect. This should be a valid URL including the protocol (e.g. http://localhost:3000/page, file:///path/to/file.html, etc.)",
                            }
                        },
                        "required": ["url"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ask_followup_question",
                    "description": "Ask the user a question to gather additional information needed to complete the task. This tool should be used when you encounter ambiguities, need clarification, or require more details to proceed effectively. It allows for interactive problem-solving by enabling direct communication with the user. Use this tool judiciously to maintain a balance between gathering necessary information and avoiding excessive back-and-forth.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {
                                "type": "string",
                                "description": "The question to ask the user. This should be a clear, specific question that addresses the information you need.",
                            }
                        },
                        "required": ["question"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "attempt_completion",
                    "description": "Once you've completed the task, use this tool to present the result to the user. Optionally you may provide a CLI command to showcase the result of your work, but avoid using commands like 'echo' or 'cat' that merely print text. They may respond with feedback if they are not satisfied with the result, which you can use to make improvements and try again.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "A CLI command to execute to show a live demo of the result to the user. For example, use 'open index.html' to display a created website. This command should be valid for the current operating system. Ensure the command is properly formatted and does not contain any harmful instructions.",
                            },
                            "result": {
                                "type": "string",
                                "description": "The result of the task. Formulate this result in a way that is final and does not require further input from the user. Don't end your result with questions or offers for further assistance.",
                            },
                        },
                        "required": ["result"],
                    },
                },
            },
        ],
    }

    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    request = AmazonConverseConfig()._transform_request(
        model=data["model"],
        messages=data["messages"],
        optional_params={"tools": data["tools"]},
        litellm_params={},
    )

    """
    Iterate through the messages

    ensure 'role' is always alternating b/w 'user' and 'assistant'
    """
    _messages = request["messages"]
    for i in range(len(_messages) - 1):
        assert _messages[i]["role"] != _messages[i + 1]["role"]


def test_bedrock_completion_test_3():
    """
    Check if content in tool result is formatted correctly
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )
    from litellm.types.utils import ChatCompletionMessageToolCall, Function, Message

    messages = [
        {
            "role": "user",
            "content": "What's the weather like in San Francisco, Tokyo, and Paris? - give me 3 responses",
        },
        Message(
            content="Here are the current weather conditions for San Francisco, Tokyo, and Paris:",
            role="assistant",
            tool_calls=[
                ChatCompletionMessageToolCall(
                    index=1,
                    function=Function(
                        arguments='{"location": "San Francisco, CA", "unit": "fahrenheit"}',
                        name="get_current_weather",
                    ),
                    id="tooluse_EF8PwJ1dSMSh6tLGKu9VdA",
                    type="function",
                )
            ],
            function_call=None,
        ).model_dump(),
        {
            "tool_call_id": "tooluse_EF8PwJ1dSMSh6tLGKu9VdA",
            "role": "tool",
            "name": "get_current_weather",
            "content": '{"location": "San Francisco", "temperature": "72", "unit": "fahrenheit"}',
        },
    ]

    transformed_messages = _bedrock_converse_messages_pt(messages=messages, model="", llm_provider="")
    print(transformed_messages)

    assert transformed_messages[-1]["role"] == "user"
    assert transformed_messages[-1]["content"] == [
        {
            "toolResult": {
                "content": [{"text": '{"location": "San Francisco", "temperature": "72", "unit": "fahrenheit"}'}],
                "toolUseId": "tooluse_EF8PwJ1dSMSh6tLGKu9VdA",
            }
        }
    ]


def test_bedrock_context_window_error():
    with pytest.raises(litellm.ContextWindowExceededError) as e:
        litellm.completion(
            model="bedrock/claude-3-5-sonnet-20240620",
            messages=[{"role": "user", "content": "Hello, world!"}],
            mock_response=Exception("prompt is too long"),
        )


def test_bedrock_base_model_helper():
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    model = "us.amazon.nova-pro-v1:0"
    base_model = BedrockModelInfo.get_base_model(model)
    assert base_model == "amazon.nova-pro-v1:0"

    assert (
        BedrockModelInfo.get_base_model("invoke/anthropic.claude-haiku-4-5-20251001-v1:0")
        == "anthropic.claude-haiku-4-5-20251001-v1:0"
    )


@pytest.mark.parametrize(
    "model,expected_route",
    [
        ("invoke/anthropic.claude-3-sonnet-20240229-v1:0", "invoke"),
        ("converse/anthropic.claude-3-sonnet-20240229-v1:0", "converse"),
        ("converse_like/anthropic.claude-3-sonnet-20240229-v1:0", "converse_like"),
        ("anthropic.claude-3-5-haiku-20241022-v1:0", "converse"),
        ("anthropic.claude-v2", "converse"),
        ("meta.llama3-70b-instruct-v1:0", "converse"),
        ("mistral.mistral-large-2407-v1:0", "converse"),
        ("us.anthropic.claude-3-sonnet-20240229-v1:0", "converse"),
        ("us.meta.llama3-70b-instruct-v1:0", "converse"),
        ("amazon.titan-text-express-v1", "invoke"),
        ("cohere.command-text-v14", "invoke"),
        ("cohere.command-r-v1:0", "invoke"),
    ],
)
def test_bedrock_route_detection(model, expected_route):
    """Test all scenarios for BedrockModelInfo.get_bedrock_route"""
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    route = BedrockModelInfo.get_bedrock_route(model)
    assert route == expected_route, f"Expected route '{expected_route}' for model '{model}', but got '{route}'"


@pytest.mark.parametrize(
    "messages, expected_cache_control",
    [
        (
            [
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
                            "cache_control": {"type": "ephemeral"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": "what are the key terms and conditions in this agreement?",
                },
            ],
            True,
        ),
        (
            [
                {
                    "role": "user",
                    "content": "what are the key terms and conditions in this agreement?",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
            True,
        ),
    ],
)
def test_bedrock_prompt_caching_message(messages, expected_cache_control):
    import json

    import litellm

    transformed_messages = litellm.AmazonConverseConfig()._transform_request(
        model="bedrock/anthropic.claude-3-5-haiku-20241022-v1:0",
        messages=messages,
        optional_params={},
        litellm_params={},
    )
    if expected_cache_control:
        assert "cachePoint" in json.dumps(transformed_messages)
    else:
        assert "cachePoint" not in json.dumps(transformed_messages)


def test_converse_carries_prompt_cache_breakpoint_to_cache_point():
    request: Final = litellm.AmazonConverseConfig()._transform_request(
        model="anthropic.claude-sonnet-5-5",
        messages=[
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "You are terse.", "prompt_cache_breakpoint": {"mode": "explicit"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": "Hello", "prompt_cache_breakpoint": {"mode": "explicit"}}],
            },
        ],
        optional_params={},
        litellm_params={},
    )

    assert request["system"] == [{"text": "You are terse."}, {"cachePoint": {"type": "default"}}]
    assert request["messages"] == [
        {"role": "user", "content": [{"text": "Hello"}, {"cachePoint": {"type": "default"}}]}
    ]


def test_india_inference_profile_takes_prompt_cache_breakpoints_like_the_global_profile() -> None:
    def transform(model: str) -> RequestObject:
        return litellm.AmazonConverseConfig()._transform_request(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are terse.", "prompt_cache_breakpoint": {"mode": "explicit"}}
                    ],
                },
                {"role": "user", "content": "Hello"},
            ],
            optional_params={},
            litellm_params={},
        )

    india: Final = transform("in.anthropic.claude-haiku-4-5-20251001-v1:0")

    assert india == transform("global.anthropic.claude-haiku-4-5-20251001-v1:0")
    assert india["system"] == [{"text": "You are terse."}, {"cachePoint": {"type": "default"}}]


def test_converse_keeps_the_first_and_last_prompt_cache_breakpoints_within_the_cap():
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"part {index}", "prompt_cache_breakpoint": {"mode": "explicit"}}
                for index in range(5)
            ],
        }
    ]

    def transform(litellm_params: dict) -> dict:
        return litellm.AmazonConverseConfig()._transform_request(
            model="anthropic.claude-sonnet-5-5",
            messages=copy.deepcopy(messages),
            optional_params={},
            litellm_params=litellm_params,
        )

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="at most 4 cache breakpoints"):
        transform({})

    cache_point: Final = {"cachePoint": {"type": "default"}}
    assert transform({"drop_params": True})["messages"] == [
        {
            "role": "user",
            "content": [
                {"text": "part 0"},
                cache_point,
                {"text": "part 1"},
                cache_point,
                {"text": "part 2"},
                {"text": "part 3"},
                cache_point,
                {"text": "part 4"},
                cache_point,
            ],
        }
    ]


_CONVERSE_CAP_TOOL: Final[dict[str, object]] = {
    "type": "function",
    "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
}


@pytest.mark.parametrize(
    "tool_cache_params",
    [
        {"tools": [{**_CONVERSE_CAP_TOOL, "cache_control": {"type": "ephemeral"}}]},
        {
            "tools": [_CONVERSE_CAP_TOOL],
            "cache_control_injection_points": [{"location": "tool_config", "control": {"type": "ephemeral"}}],
        },
    ],
    ids=["client_tool_cache_control", "tool_config_injection_point"],
)
def test_converse_reserves_the_tool_cache_point_within_the_cap(tool_cache_params: dict[str, object]):
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"part {index}", "prompt_cache_breakpoint": {"mode": "explicit"}}
                for index in range(4)
            ],
        }
    ]

    def transform(litellm_params: dict) -> dict:
        return litellm.AmazonConverseConfig()._transform_request(
            model="anthropic.claude-sonnet-5-5",
            messages=copy.deepcopy(messages),
            optional_params=copy.deepcopy(tool_cache_params),
            litellm_params=litellm_params,
        )

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="this request has 5"):
        transform({})

    request: Final = transform({"drop_params": True})
    cache_point: Final = {"cachePoint": {"type": "default"}}
    assert request["messages"][0]["content"] == [
        {"text": "part 0"},
        cache_point,
        {"text": "part 1"},
        cache_point,
        {"text": "part 2"},
        {"text": "part 3"},
        cache_point,
    ]
    assert request["toolConfig"]["tools"][-1] == cache_point


@pytest.mark.parametrize(
    "unsent_tool_params",
    [
        {
            "tools": [
                _CONVERSE_CAP_TOOL,
                {"type": "tool_search_tool_regex_20251119", "name": "find", "cache_control": {"type": "ephemeral"}},
            ]
        },
        {"tools": [_CONVERSE_CAP_TOOL, {"type": "web_search", "cache_control": {"type": "ephemeral"}}]},
        {
            "tools": [{"type": "web_search"}],
            "cache_control_injection_points": [{"location": "tool_config", "control": {"type": "ephemeral"}}],
        },
    ],
    ids=["tool_search_tool", "built_in_tool", "tool_config_point_with_no_tool_sent"],
)
@pytest.mark.parametrize("litellm_params", [{}, {"drop_params": True}], ids=["strict", "drop_params"])
def test_converse_leaves_the_cap_to_markers_when_a_marked_tool_is_not_sent(
    unsent_tool_params: dict[str, object], litellm_params: dict[str, object]
):
    request: Final = litellm.AmazonConverseConfig()._transform_request(
        model="anthropic.claude-sonnet-5-5",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"part {index}", "prompt_cache_breakpoint": {"mode": "explicit"}}
                    for index in range(4)
                ],
            }
        ],
        optional_params=copy.deepcopy(unsent_tool_params),
        litellm_params=dict(litellm_params),
    )

    cache_point: Final = {"cachePoint": {"type": "default"}}
    assert request["messages"][0]["content"] == [
        {"text": "part 0"},
        cache_point,
        {"text": "part 1"},
        cache_point,
        {"text": "part 2"},
        cache_point,
        {"text": "part 3"},
        cache_point,
    ]
    assert cache_point not in request.get("toolConfig", {}).get("tools", [])


def _converse_tool_turn(*result_parts: dict[str, object]) -> list[dict[str, object]]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": list(result_parts)},
    ]


def _marked_text_parts(count: int) -> list[dict[str, object]]:
    return [
        {"type": "text", "text": f"part {index}", "prompt_cache_breakpoint": {"mode": "explicit"}}
        for index in range(count)
    ]


def _marked_tool_result_parts() -> list[dict[str, object]]:
    return [
        {"type": "text", "text": f"result {index}", "prompt_cache_breakpoint": {"mode": "explicit"}}
        for index in range(2)
    ]


def test_converse_counts_one_cache_point_for_a_tool_result_with_several_marks():
    request: Final = litellm.AmazonConverseConfig()._transform_request(
        model="anthropic.claude-sonnet-5-5",
        messages=[
            {"role": "user", "content": _marked_text_parts(3)},
            *_converse_tool_turn(*_marked_tool_result_parts()),
        ],
        optional_params={"tools": [_CONVERSE_CAP_TOOL]},
        litellm_params={},
    )

    assert len(_collect_cache_points(request["messages"])) == 4


def test_converse_drops_marks_until_a_merged_tool_result_fits_the_cap():
    messages: Final = [
        {"role": "user", "content": _marked_text_parts(4)},
        *_converse_tool_turn(*_marked_tool_result_parts()),
    ]

    def transform(litellm_params: dict) -> dict:
        return litellm.AmazonConverseConfig()._transform_request(
            model="anthropic.claude-sonnet-5-5",
            messages=copy.deepcopy(messages),
            optional_params={"tools": [_CONVERSE_CAP_TOOL]},
            litellm_params=litellm_params,
        )

    with pytest.raises(litellm.UnsupportedParamsError, match="this request has 5"):
        transform({})

    request: Final = transform({"drop_params": True})
    cache_point: Final = {"cachePoint": {"type": "default"}}
    assert request["messages"][0]["content"] == [
        {"text": "part 0"},
        cache_point,
        {"text": "part 1"},
        cache_point,
        {"text": "part 2"},
        cache_point,
        {"text": "part 3"},
    ]
    assert len(_collect_cache_points(request["messages"][1:])) == 1


def test_converse_drops_prompt_cache_breakpoint_from_a_nova_tool_result():
    messages: Final = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are terse.", "prompt_cache_breakpoint": {"mode": "explicit"}}],
        },
        {"role": "user", "content": "Look it up."},
        *_converse_tool_turn(*_marked_tool_result_parts()),
    ]

    def transform(litellm_params: dict) -> dict:
        return litellm.AmazonConverseConfig()._transform_request(
            model="us.amazon.nova-lite-v1:0",
            messages=copy.deepcopy(messages),
            optional_params={"tools": [_CONVERSE_CAP_TOOL]},
            litellm_params=litellm_params,
        )

    with pytest.raises(litellm.UnsupportedParamsError, match="tool result"):
        transform({})

    request: Final = transform({"drop_params": True})
    assert request["system"] == [{"text": "You are terse."}, {"cachePoint": {"type": "default"}}]
    assert _collect_cache_points(request["messages"]) == []


def test_converse_translates_prompt_cache_breakpoint_on_an_unmapped_arn_only_when_flagged(local_model_cost_map):
    from litellm import Router

    flagged_arn: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/claude-flagged"
    unflagged_arn: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/mistral"
    openai_flagged_arn: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/openai-flag"
    Router(
        model_list=[
            {
                "model_name": "claude-profile",
                "litellm_params": {"model": f"bedrock/{flagged_arn}", "aws_region_name": "us-east-1"},
                "model_info": {"supports_bedrock_converse_cache_point": True},
            },
            {
                "model_name": "mistral-profile",
                "litellm_params": {"model": f"bedrock/{unflagged_arn}", "aws_region_name": "us-east-1"},
            },
            {
                "model_name": "openai-flagged-profile",
                "litellm_params": {"model": f"bedrock/{openai_flagged_arn}", "aws_region_name": "us-east-1"},
                "model_info": {"supports_prompt_cache_breakpoint": True},
            },
        ]
    )

    def user_content(model: str, ttl: dict) -> list:
        return litellm.AmazonConverseConfig()._transform_request(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hello", "prompt_cache_breakpoint": {"mode": "explicit", **ttl}}
                    ],
                }
            ],
            optional_params={},
            litellm_params={},
        )["messages"][0]["content"]

    assert user_content(flagged_arn, {}) == [{"text": "Hello"}, {"cachePoint": {"type": "default"}}]
    assert user_content(unflagged_arn, {}) == [{"text": "Hello"}]
    assert user_content(unflagged_arn, {"ttl": "30m"}) == [{"text": "Hello"}]
    assert user_content(openai_flagged_arn, {}) == [{"text": "Hello"}]


def test_converse_prompt_cache_breakpoint_follows_the_arn_flag_over_its_base_model(local_model_cost_map):
    from litellm import Router

    opted_in_arn: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/claude-next"
    opted_out_arn: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/claude-opted-out"
    Router(
        model_list=[
            {
                "model_name": "opted-in",
                "litellm_params": {"model": f"bedrock/{opted_in_arn}", "aws_region_name": "us-east-1"},
                "model_info": {"supports_bedrock_converse_cache_point": True},
            },
            {
                "model_name": "opted-out",
                "litellm_params": {"model": f"bedrock/{opted_out_arn}", "aws_region_name": "us-east-1"},
                "model_info": {"supports_bedrock_converse_cache_point": False},
            },
        ]
    )

    def user_content(model: str, base_model: str, ttl: dict) -> list:
        return litellm.AmazonConverseConfig()._transform_request(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hello", "prompt_cache_breakpoint": {"mode": "explicit", **ttl}}
                    ],
                }
            ],
            optional_params={},
            litellm_params={"base_model": base_model},
        )["messages"][0]["content"]

    assert user_content(opted_in_arn, "anthropic.claude-unmapped-v1:0", {}) == [
        {"text": "Hello"},
        {"cachePoint": {"type": "default"}},
    ]
    assert user_content(opted_out_arn, "anthropic.claude-sonnet-5-5", {"ttl": "30m"}) == [{"text": "Hello"}]


def test_converse_translates_prompt_cache_breakpoint_only_for_families_that_take_cache_points(local_model_cost_map):
    litellm.register_model(
        {"zai.glm-next-v1:0": {"litellm_provider": "bedrock_converse", "mode": "chat", "supports_prompt_caching": True}}
    )

    def user_content(model: str, mark: dict) -> list:
        return litellm.AmazonConverseConfig()._transform_request(
            model=model,
            messages=[{"role": "user", "content": [{"type": "text", "text": "Hello", **mark}]}],
            optional_params={},
            litellm_params={},
        )["messages"][0]["content"]

    marker: Final = {"prompt_cache_breakpoint": {"mode": "explicit"}}
    client_mark: Final = {"cache_control": {"type": "ephemeral"}}
    cache_point: Final = {"cachePoint": {"type": "default"}}
    assert user_content("zai.glm-next-v1:0", marker) == [{"text": "Hello"}]
    assert user_content("zai.glm-next-v1:0", client_mark) == [{"text": "Hello"}, cache_point]
    assert user_content("us.anthropic.claude-next-v1:0", marker) == [{"text": "Hello"}, cache_point]
    assert user_content("us.amazon.nova-next-v1:0", marker) == [{"text": "Hello"}, cache_point]


def test_converse_prompt_cache_breakpoint_on_guarded_user_text_keeps_its_cache_point(local_model_cost_map):
    guardrail: Final = {"guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "DRAFT"}}

    def request(system_marks: int) -> dict:
        return litellm.AmazonConverseConfig()._transform_request(
            model="anthropic.claude-sonnet-5-5",
            messages=[
                *(
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": f"Rule {i}", "cache_control": {"type": "ephemeral"}}],
                    }
                    for i in range(system_marks)
                ),
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Hello", "prompt_cache_breakpoint": {"mode": "explicit"}}],
                },
            ],
            optional_params=dict(guardrail),
            litellm_params={},
        )

    assert request(0)["messages"][0]["content"] == [
        {"guardContent": {"text": {"text": "Hello"}}},
        {"cachePoint": {"type": "default"}},
    ]
    with pytest.raises(litellm.UnsupportedParamsError):
        request(4)

    client_marked: Final = litellm.AmazonConverseConfig()._transform_request(
        model="anthropic.claude-sonnet-5-5",
        messages=[
            *(
                {
                    "role": "system",
                    "content": [{"type": "text", "text": f"Rule {i}", "cache_control": {"type": "ephemeral"}}],
                }
                for i in range(4)
            ),
            {"role": "user", "content": [{"type": "text", "text": "Hello", "cache_control": {"type": "ephemeral"}}]},
        ],
        optional_params=dict(guardrail),
        litellm_params={},
    )
    assert sum("cachePoint" in block for block in client_marked["system"]) == 4
    assert client_marked["messages"][0]["content"] == [{"guardContent": {"text": {"text": "Hello"}}}]


def test_converse_guarded_user_text_keeps_no_cache_point_on_a_model_not_known_to_take_one(local_model_cost_map):
    request: Final = litellm.AmazonConverseConfig()._transform_request(
        model="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/unmapped1",
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "Hello", "cache_control": {"type": "ephemeral"}}]}
        ],
        optional_params={"guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "DRAFT"}},
        litellm_params={},
    )

    assert request["messages"][0]["content"] == [{"guardContent": {"text": {"text": "Hello"}}}]


def _converse_request_with_30m_breakpoint(model: str, litellm_params: dict) -> dict:
    return litellm.AmazonConverseConfig()._transform_request(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"}}
                ],
            }
        ],
        optional_params={},
        litellm_params=litellm_params,
    )


def test_converse_rejects_30m_breakpoint_ttl_only_where_a_cache_point_is_written():
    claude: Final = "anthropic.claude-sonnet-5-5"

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params"):
        _converse_request_with_30m_breakpoint(claude, {})

    assert _converse_request_with_30m_breakpoint(claude, {"drop_params": True})["messages"] == [
        {"role": "user", "content": [{"text": "Hello"}, {"cachePoint": {"type": "default"}}]}
    ]
    assert _converse_request_with_30m_breakpoint("meta.llama3-1-8b-instruct-v1:0", {})["messages"] == [
        {"role": "user", "content": [{"text": "Hello"}]}
    ]


@pytest.mark.parametrize(
    "model, expected_supports_tool_call",
    [
        ("bedrock/us.amazon.nova-pro-v1:0", True),
        ("bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0", True),
        ("bedrock/mistral.mistral-7b-instruct-v0.1:0", True),
        ("bedrock/meta.llama3-1-8b-instruct:0", True),
        ("bedrock/meta.llama3-2-70b-instruct:0", True),
        ("bedrock/meta.llama3-3-70b-instruct-v1:0", True),
        ("bedrock/amazon.titan-embed-text-v1:0", False),
    ],
)
def test_bedrock_supports_tool_call(model, expected_supports_tool_call):
    supported_openai_params = litellm.AmazonConverseConfig().get_supported_openai_params(model=model)
    if expected_supports_tool_call:
        assert "tools" in supported_openai_params
    else:
        assert "tools" not in supported_openai_params


@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize(
    "messages, continue_message_index",
    [
        (
            [
                {"role": "user", "content": [{"type": "text", "text": ""}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Hello!"}]},
            ],
            0,
        ),
        (
            [
                {"role": "user", "content": [{"type": "text", "text": "Hello!"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "   "}]},
            ],
            1,
        ),
    ],
)
def test_bedrock_empty_content_handling(messages, continue_message_index):
    """
    Test that empty content in messages is handled correctly with default messages
    """
    # Test with default behavior (modify_params=True)
    litellm.modify_params = True
    formatted_messages = _bedrock_converse_messages_pt(
        messages=messages,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        llm_provider="bedrock",
    )
    print(formatted_messages)
    # Verify assistant message with default text was inserted
    assert formatted_messages[0]["role"] == "user"
    assert formatted_messages[1]["role"] == "assistant"
    assert formatted_messages[continue_message_index]["content"][0]["text"] == "Please continue."


def test_bedrock_custom_continue_message():
    """
    Test that custom continue messages are used when provided
    """
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Hello!"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "   "}]},
    ]

    custom_continue = {
        "role": "assistant",
        "content": [{"text": "Custom continue message", "type": "text"}],
    }

    formatted_messages = _bedrock_converse_messages_pt(
        messages=messages,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        llm_provider="bedrock",
        assistant_continue_message=custom_continue,
    )

    assert formatted_messages[1]["role"] == "assistant"
    assert formatted_messages[1]["content"][0]["text"] == "Custom continue message"


@pytest.mark.usefixtures("fake_provider_credentials")
def test_bedrock_no_default_message():
    """
    Test that empty content is replaced with placeholder when modify_params=False.
    AWS Bedrock doesn't allow empty or whitespace-only text content.
    """
    messages = [
        {"role": "user", "content": "Hello!"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "Hi again"},
        {"role": "assistant", "content": "Valid response"},
    ]

    litellm.modify_params = False
    formatted_messages = _bedrock_converse_messages_pt(
        messages=messages,
        model="anthropic.claude-3-sonnet-20240229-v1:0",
        llm_provider="bedrock",
    )

    # Verify empty message is replaced with placeholder and valid message remains
    assistant_messages = [msg for msg in formatted_messages if msg["role"] == "assistant"]
    assert len(assistant_messages) == 1
    assert assistant_messages[0]["content"][0]["text"] == "Valid response"


def test_bedrock_process_empty_text_blocks():
    from litellm.litellm_core_utils.prompt_templates.factory import (
        process_empty_text_blocks,
    )

    message = {
        "message": {"role": "assistant", "content": [{"type": "text", "text": "   "}]},
        "assistant_continue_message": None,
    }
    modified_message = process_empty_text_blocks(**message)
    assert modified_message["content"][0]["text"] == "Please continue."


def test_bedrock_image_embedding_transformation():
    from litellm.llms.bedrock.embed.amazon_titan_multimodal_transformation import (
        AmazonTitanMultimodalEmbeddingG1Config,
    )

    args = {
        "input": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAGQAAABkBAMAAACCzIhnAAAAG1BMVEURAAD///+ln5/h39/Dv79qX18uHx+If39MPz9oMSdmAAAACXBIWXMAAA7EAAAOxAGVKw4bAAABB0lEQVRYhe2SzWrEIBCAh2A0jxEs4j6GLDS9hqWmV5Flt0cJS+lRwv742DXpEjY1kOZW6HwHFZnPmVEBEARBEARB/jd0KYA/bcUYbPrRLh6amXHJ/K+ypMoyUaGthILzw0l+xI0jsO7ZcmCcm4ILd+QuVYgpHOmDmz6jBeJImdcUCmeBqQpuqRIbVmQsLCrAalrGpfoEqEogqbLTWuXCPCo+Ki1XGqgQ+jVVuhB8bOaHkvmYuzm/b0KYLWwoK58oFqi6XfxQ4Uz7d6WeKpna6ytUs5e8betMcqAv5YPC5EZB2Lm9FIn0/VP6R58+/GEY1X1egVoZ/3bt/EqF6malgSAIgiDIH+QL41409QMY0LMAAAAASUVORK5CYII=",
        "inference_params": {},
    }

    transformed_request = AmazonTitanMultimodalEmbeddingG1Config().transform_request(**args)
    assert (
        transformed_request["inputImage"]
        == "iVBORw0KGgoAAAANSUhEUgAAAGQAAABkBAMAAACCzIhnAAAAG1BMVEURAAD///+ln5/h39/Dv79qX18uHx+If39MPz9oMSdmAAAACXBIWXMAAA7EAAAOxAGVKw4bAAABB0lEQVRYhe2SzWrEIBCAh2A0jxEs4j6GLDS9hqWmV5Flt0cJS+lRwv742DXpEjY1kOZW6HwHFZnPmVEBEARBEARB/jd0KYA/bcUYbPrRLh6amXHJ/K+ypMoyUaGthILzw0l+xI0jsO7ZcmCcm4ILd+QuVYgpHOmDmz6jBeJImdcUCmeBqQpuqRIbVmQsLCrAalrGpfoEqEogqbLTWuXCPCo+Ki1XGqgQ+jVVuhB8bOaHkvmYuzm/b0KYLWwoK58oFqi6XfxQ4Uz7d6WeKpna6ytUs5e8betMcqAv5YPC5EZB2Lm9FIn0/VP6R58+/GEY1X1egVoZ/3bt/EqF6malgSAIgiDIH+QL41409QMY0LMAAAAASUVORK5CYII="
    )


@pytest.mark.parametrize(
    "exception_type, expected_status_code",
    [
        ("internalServerException", 500),
        ("serviceUnavailableException", 503),
        ("modelTimeoutException", 408),
        ("modelStreamErrorException", 424),
        ("validationException", 400),
    ],
)
def test_bedrock_error_handling_streaming(exception_type, expected_status_code):
    """Bedrock event-stream error events arrive with botocore's hard-coded
    status_code=400; the decoder must surface the modeled HTTP status instead
    (e.g. internalServerException -> 500). For 5xx this is what makes the error
    retryable downstream; for all types it replaces the misleading 400 with the
    true code. Regression for #24608."""
    from unittest.mock import Mock

    from litellm.llms.bedrock.chat.invoke_handler import (
        AWSEventStreamDecoder,
        BedrockError,
    )

    event = Mock()
    event.to_response_dict = Mock(
        return_value={
            "status_code": 400,
            "headers": {
                ":exception-type": exception_type,
                ":content-type": "application/json",
                ":message-type": "exception",
            },
            "body": b'{"message":"Bedrock is unable to process your request."}',
        }
    )

    decoder = AWSEventStreamDecoder(model="bedrock/anthropic.claude-3-sonnet-20240229-v1:0")
    with pytest.raises(BedrockError) as e:
        decoder._parse_message_from_event(event)
    assert "Bedrock is unable to process your request." in e.value.message
    assert e.value.status_code == expected_status_code


@pytest.mark.parametrize(
    "model, expected_output",
    [
        ("bedrock/anthropic.claude-3-sonnet-20240229-v1:0", {"top_k": 3}),
        ("bedrock/converse/us.amazon.nova-pro-v1:0", {"inferenceConfig": {"topK": 3}}),
        ("bedrock/meta.llama3-70b-instruct-v1:0", {}),
    ],
)
def test_handle_top_k_value_helper(model, expected_output):
    assert litellm.AmazonConverseConfig()._handle_top_k_value(model, {"topK": 3}) == expected_output
    assert litellm.AmazonConverseConfig()._handle_top_k_value(model, {"top_k": 3}) == expected_output


@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize(
    "model, expected_params",
    [
        ("bedrock/anthropic.claude-3-sonnet-20240229-v1:0", {"top_k": 2}),
        ("bedrock/converse/us.amazon.nova-pro-v1:0", {"inferenceConfig": {"topK": 2}}),
        ("bedrock/meta.llama3-70b-instruct-v1:0", {}),
        ("bedrock/mistral.mistral-7b-instruct-v0:2", {}),
    ],
)
def test_bedrock_top_k_param(model, expected_params):
    import json

    client = HTTPHandler()

    with patch.object(client, "post") as mock_post:
        mock_response = Mock()

        if "mistral" in model:
            mock_response.text = json.dumps({"outputs": [{"text": "Here's a joke...", "stop_reason": "stop"}]})
        else:
            mock_response.text = json.dumps(
                {
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [{"text": "Here's a joke..."}],
                        }
                    },
                    "usage": {"inputTokens": 12, "outputTokens": 6, "totalTokens": 18},
                    "stopReason": "stop",
                }
            )

        mock_response.status_code = 200
        # Add required response attributes
        mock_response.headers = {"Content-Type": "application/json"}
        mock_response.json = lambda: json.loads(mock_response.text)
        mock_post.return_value = mock_response

        litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Hello, world!"}],
            top_k=2,
            client=client,
        )
        data = json.loads(mock_post.call_args.kwargs["data"])
        if "mistral" in model:
            assert data["top_k"] == 2
        elif expected_params == {}:
            # Models that don't support top_k produce no additionalModelRequestFields;
            # the empty block is now omitted entirely rather than sent as `{}`.
            assert "additionalModelRequestFields" not in data
        else:
            assert data["additionalModelRequestFields"] == expected_params


def test_bedrock_invoke_provider():
    assert (
        litellm.AmazonInvokeConfig().get_bedrock_invoke_provider(
            "bedrock/invoke/us.anthropic.claude-haiku-4-5-20251001-v1:0"
        )
        == "anthropic"
    )
    assert (
        litellm.AmazonInvokeConfig().get_bedrock_invoke_provider("bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0")
        == "anthropic"
    )
    assert (
        litellm.AmazonInvokeConfig().get_bedrock_invoke_provider(
            "bedrock/llama/arn:aws:bedrock:us-east-1:086734376398:imported-model/r4c4kewx2s0n"
        )
        == "llama"
    )
    assert litellm.AmazonInvokeConfig().get_bedrock_invoke_provider("us.amazon.nova-pro-v1:0") == "nova"
    assert litellm.AmazonInvokeConfig().get_bedrock_invoke_provider("amazon.nova-pro-v1:0") == "nova"
    assert litellm.AmazonInvokeConfig().get_bedrock_invoke_provider("amazon.nova-lite-v1:0") == "nova"
    assert litellm.AmazonInvokeConfig().get_bedrock_invoke_provider("amazon.nova-micro-v1:0") == "nova"
    assert litellm.AmazonInvokeConfig().get_bedrock_invoke_provider("amazon.nova-premier-v1:0") == "nova"
    assert litellm.AmazonInvokeConfig().get_bedrock_invoke_provider("amazon.nova-2-lite-v1:0") == "nova"


@pytest.mark.usefixtures("fake_provider_credentials")
def test_bedrock_meta_llama_function_calling():
    """
    Tests that:
    - meta llama models support function calling
    """
    from litellm.types.utils import CallTypes
    from litellm.utils import return_raw_request

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        },
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                        },
                    },
                    "required": ["location"],
                },
            },
        }
    ]
    messages = [
        {
            "role": "user",
            "content": "What's the weather like in Boston today in fahrenheit?",
        }
    ]
    request_args = {
        "messages": messages,
        "tools": tools,
        "model": "bedrock/us.meta.llama4-scout-17b-instruct-v1:0",
    }

    response = return_raw_request(
        endpoint=CallTypes.completion,
        kwargs=request_args,
    )

    print(response)
    assert response["raw_request_body"]["toolConfig"]["tools"][0]["toolSpec"]["name"] == "get_current_weather"


def test_bedrock_nova_provider_detection():
    """
    Test that Nova models are correctly detected even when prefixed with "amazon."
    Regression test for issue #17910 where models like "amazon.nova-pro-v1:0"
    were incorrectly identified as "amazon" (Titan) instead of "nova".
    """

    nova_test_cases = [
        ("us.amazon.nova-pro-v1:0", "nova"),
        ("us.amazon.nova-lite-v1:0", "nova"),
        ("us.amazon.nova-micro-v1:0", "nova"),
        ("amazon.nova-pro-v1:0", "nova"),
        ("amazon.nova-lite-v1:0", "nova"),
        ("amazon.nova-micro-v1:0", "nova"),
        ("amazon.nova-premier-v1:0", "nova"),
        ("amazon.nova-2-lite-v1:0", "nova"),
        ("bedrock/amazon.nova-pro-v1:0", "nova"),
        ("bedrock/invoke/amazon.nova-pro-v1:0", "nova"),
        ("amazon.Nova-pro-v1:0", "nova"),
        ("amazon.NOVA-pro-v1:0", "nova"),
    ]

    for model, expected in nova_test_cases:
        provider = BaseAWSLLM.get_bedrock_invoke_provider(model)
        assert provider == expected, f"Failed for model: {model}, expected: {expected}, got: {provider}"

    titan_test_cases = [
        ("amazon.titan-text-express-v1", "amazon"),
        ("us.amazon.titan-text-lite-v1", "amazon"),
    ]

    for model, expected in titan_test_cases:
        provider = BaseAWSLLM.get_bedrock_invoke_provider(model)
        assert provider == expected, f"Failed for model: {model}, expected: {expected}, got: {provider}"


def test_bedrock_openai_provider_detection():
    """
    Test that the OpenAI provider is correctly detected from model strings.
    """

    test_cases = [
        "openai/arn:aws:bedrock:us-east-1:123456789012:imported-model/abc123",
        "bedrock/openai/arn:aws:bedrock:us-east-1:123456789012:imported-model/xyz789",
    ]

    for model in test_cases:
        provider = BaseAWSLLM.get_bedrock_invoke_provider(model)
        assert provider == "openai", f"Failed for model: {model}, got provider: {provider}"
        print(f"✓ Provider detection works for: {model}")


def test_bedrock_openai_model_id_extraction():
    """
    Test that the model ID (ARN) is correctly extracted and encoded for OpenAI models.
    """

    model = "openai/arn:aws:bedrock:us-east-1:123456789012:imported-model/test-model-123"
    provider = BaseAWSLLM.get_bedrock_invoke_provider(model)

    model_id = BaseAWSLLM.get_bedrock_model_id(model=model, provider=provider, optional_params={})

    assert "arn" in model_id
    assert "imported-model" in model_id
    print(f"✓ Model ID extracted and encoded: {model_id}")


def test_bedrock_openai_response_parsing():
    from litellm.llms.bedrock.chat.invoke_transformations.amazon_openai_transformation import (
        AmazonBedrockOpenAIConfig,
    )

    openai_response = {
        "choices": [
            {
                "message": {
                    "content": "The capital of France is Paris.",
                    "role": "assistant",
                },
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
    }

    mock_response = Mock()
    mock_response.json.return_value = openai_response
    mock_response.text = json.dumps(openai_response)
    mock_response.status_code = 200
    mock_response.headers = {}

    result = AmazonBedrockOpenAIConfig().transform_response(
        model="openai/arn:aws:bedrock:us-east-1:123:imported-model/test",
        raw_response=mock_response,
        model_response=ModelResponse(),
        logging_obj=Mock(),
        request_data={},
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert result.choices[0].message.content == "The capital of France is Paris."
    assert result.choices[0].finish_reason == "stop"
    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 8
    assert result.usage.total_tokens == 18


def test_bedrock_openai_request_transformation():
    """
    Test that the request is correctly transformed for OpenAI models.
    """
    from litellm.llms.bedrock.chat.invoke_transformations.base_invoke_transformation import (
        AmazonInvokeConfig,
    )

    config = AmazonInvokeConfig()

    model = "openai/arn:aws:bedrock:us-east-1:123:imported-model/test"
    messages = [
        {"role": "system", "content": "You are helpful"},
        {"role": "user", "content": "Hello"},
    ]

    optional_params = {
        "max_tokens": 100,
        "temperature": 0.7,
        "top_p": 0.9,
        "stream": False,
    }

    litellm_params = {}
    headers = {}

    with patch.object(config, "get_bedrock_invoke_provider", return_value="openai"):
        result = config.transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params.copy(),
            litellm_params=litellm_params,
            headers=headers,
        )

    assert "messages" in result
    assert len(result["messages"]) == 2
    assert result["messages"][0]["role"] == "system"
    assert result["messages"][1]["role"] == "user"

    assert "max_tokens" in result
    assert "temperature" in result

    print("✓ Request transformation works correctly")


def test_bedrock_openai_parameter_filtering():
    """
    Test that only supported OpenAI parameters are included in the request.
    """
    from litellm.llms.bedrock.chat.invoke_transformations.amazon_openai_transformation import (
        AmazonBedrockOpenAIConfig,
    )

    config = AmazonBedrockOpenAIConfig()
    model = "test-model"

    supported_params = config.get_supported_openai_params(model=model)

    assert "max_tokens" in supported_params
    assert "temperature" in supported_params
    assert "top_p" in supported_params
    assert "stream" in supported_params
    assert "stop" in supported_params

    print(f"✓ Parameter filtering supports: {len(supported_params)} parameters")
    print(f"  Supported params: {supported_params}")


def test_bedrock_openai_route_detection():
    """
    Test that the OpenAI route is correctly detected.
    """
    from litellm.llms.bedrock.common_utils import BedrockModelInfo

    test_cases = [
        ("openai/arn:aws:bedrock:us-east-1:123:imported-model/test", "openai"),
        ("bedrock/openai/arn:aws:bedrock:us-east-1:123:imported-model/test", "openai"),
    ]

    for model, expected_route in test_cases:
        route = BedrockModelInfo.get_bedrock_route(model)
        assert route == expected_route, f"Failed for model: {model}, got route: {route}"
        print(f"✓ Route detection works for: {model} -> {route}")




def test_bedrock_openai_config_initialization():
    """
    Test that AmazonBedrockOpenAIConfig can be properly initialized.
    """
    from litellm.llms.bedrock.chat.invoke_transformations.amazon_openai_transformation import (
        AmazonBedrockOpenAIConfig,
    )

    config = AmazonBedrockOpenAIConfig()

    assert hasattr(config, "get_supported_openai_params")
    assert hasattr(config, "transform_request")
    assert hasattr(config, "transform_response")
    assert hasattr(config, "map_openai_params")

    print("✓ AmazonBedrockOpenAIConfig initializes correctly")


def test_bedrock_openai_error_handling():
    from litellm.llms.bedrock.chat.invoke_transformations.amazon_openai_transformation import (
        AmazonBedrockOpenAIConfig,
    )
    from litellm.llms.bedrock.common_utils import BedrockError

    error = AmazonBedrockOpenAIConfig().get_error_class(
        error_message="ValidationException: bad request",
        status_code=422,
        headers={},
    )

    assert isinstance(error, BedrockError)
    assert error.status_code == 422
    assert "ValidationException: bad request" in str(error)


def test_bedrock_nova_web_search_options_ignored_for_non_nova():
    """
    Test that web_search_options is ignored for non-Nova Bedrock models.

    Nova grounding is only supported on Nova models. For other models,
    the parameter should be silently ignored.
    """
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    config = AmazonConverseConfig()

    result = config._map_web_search_options({}, "anthropic.claude-3-sonnet-v1")
    assert result is None

    result = config._map_web_search_options({}, "amazon.titan-text-express-v1")
    assert result is None

    result = config._map_web_search_options({}, "amazon.nova-pro-v1:0")
    assert result is not None
    system_tool = result.get("systemTool")
    assert system_tool is not None
    assert system_tool["name"] == "nova_grounding"

    result2 = config._map_web_search_options({}, "us.amazon.nova-premier-v1:0")
    assert result2 is not None
    system_tool2 = result2.get("systemTool")
    assert system_tool2 is not None
    assert system_tool2["name"] == "nova_grounding"


@pytest.mark.parametrize(
    "model",
    [
        "bedrock/converse/us.amazon.nova-pro-v1:0",
        "bedrock/us.amazon.nova-pro-v1:0",
    ],
)
@pytest.mark.respx(assert_all_called=True)
def test_bedrock_nova_model_selects_converse_route(model: str, respx_mock: respx.Router) -> None:
    route: Final = respx_mock.post(
        re.compile(r"https://bedrock-runtime\.us-west-2\.amazonaws\.com/model/.+/converse")
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "converse"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )
    response: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "select Converse"}],
        aws_access_key_id="AKIANOVAROUTEKEY",
        aws_secret_access_key="nova-route-secret",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )

    assert response.choices[0].message.content == "converse"
    assert route.calls[0].request.url.raw_path == b"/model/us.amazon.nova-pro-v1%3A0/converse"


def test_cross_region_bedrock_model_cost_falls_back_to_base_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    model_cost_map: Final = litellm.get_model_cost_map(url="")
    litellm.get_model_info.cache_clear()
    region_model: Final = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {model_name: value for model_name, value in model_cost_map.items() if model_name != region_model},
    )
    model: Final = f"bedrock/{region_model}"
    info: Final = litellm.get_model_info(model=model)
    cost: Final = litellm.completion_cost(model=model, prompt="synthetic prompt", completion="synthetic completion")
    base_cost: Final = litellm.completion_cost(
        model="bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
        prompt="synthetic prompt",
        completion="synthetic completion",
    )
    base_info: Final = litellm.get_model_info(model="bedrock/anthropic.claude-haiku-4-5-20251001-v1:0")

    assert info["input_cost_per_token"] == base_info["input_cost_per_token"]
    assert cost == pytest.approx(base_cost)


def test_bedrock_nova_grounding_and_function_tool_share_request() -> None:
    config: Final = AmazonConverseConfig()
    model: Final = "amazon.nova-pro-v1:0"
    tools: Final = [_ARTIFACT_DATA_OPENAI_TOOL]
    mapped_params: Final = config.map_openai_params(
        non_default_params={"tools": tools, "web_search_options": {}},
        optional_params={},
        model=model,
        drop_params=False,
    )
    request: Final = config._transform_request(
        model=model,
        messages=[{"role": "user", "content": "Search and use the artifact tool"}],
        optional_params=mapped_params,
        litellm_params={},
        headers={},
    )

    assert request["toolConfig"]["tools"] == [
        {
            "toolSpec": {
                "name": "ArtifactData",
                "description": "Read a shared database",
                "inputSchema": {"json": _ARTIFACT_DATA_INPUT_SCHEMA},
            }
        },
        {"systemTool": {"name": "nova_grounding"}},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", (False, True))
async def test_bedrock_nova_grounding_request_transformation(async_mode: bool) -> None:
    requests: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "Found a result"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 2, "outputTokens": 3, "totalTokens": 5},
            },
            request=request,
        )

    request_args: Final = {
        "model": "bedrock/amazon.nova-pro-v1:0",
        "messages": [{"role": "user", "content": "Find current launch details"}],
        "web_search_options": {},
        "aws_access_key_id": "AKIAEXAMPLEKEY",
        "aws_secret_access_key": "example-secret-key",
        "aws_region_name": "us-west-2",
    }
    transport: Final = httpx.MockTransport(respond)
    response: Final = (
        await litellm.acompletion(**request_args, client=AsyncHTTPHandler(transport=transport))
        if async_mode
        else litellm.completion(**request_args, client=HTTPHandler(client=httpx.Client(transport=transport)))
    )
    request: Final = requests[0]
    request_body: Final = json.loads(request.content)

    assert request.url.path.endswith("/converse")
    assert response.choices[0].message.content == "Found a result"
    assert request_body["toolConfig"]["tools"] == [{"systemTool": {"name": "nova_grounding"}}]
    assert request_body["messages"][0]["content"] == [{"text": "Find current launch details"}]


@pytest.mark.respx(assert_all_called=True)
def test_bedrock_converse_drops_empty_stop_sequence(respx_mock: respx.Router) -> None:
    route: Final = respx_mock.post(re.compile(r"https://[^/]+/.*/converse(?:\?.*)?")).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        )
    )
    response: Final = litellm.completion(
        model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[{"role": "user", "content": "Continue"}],
        stop="",
        max_tokens=10,
        aws_access_key_id="AKIAEXAMPLEKEY",
        aws_secret_access_key="example-secret-key",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )
    request_body: Final = json.loads(route.calls[0].request.content)

    assert response.choices[0].message.content == "ok"
    assert request_body["inferenceConfig"] == {"maxTokens": 10}


@pytest.mark.respx(assert_all_called=True)
def test_bedrock_image_url_sync_client_fetches_and_inlines_image(respx_mock: respx.Router) -> None:
    image_bytes: Final = b"synthetic-image-content"
    respx_mock.get("https://1.1.1.1/image.png").mock(
        return_value=httpx.Response(200, content=image_bytes, headers={"content-type": "image/png"})
    )
    bedrock_route: Final = respx_mock.post(re.compile(r"https://[^/]+/.*/converse(?:\?.*)?")).mock(
        return_value=httpx.Response(
            200,
            json={
                "output": {"message": {"role": "assistant", "content": [{"text": "a synthetic image"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 2, "totalTokens": 3},
            },
        )
    )

    response: Final = litellm.completion(
        model="bedrock/amazon.nova-pro-v1:0",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image"},
                    {"type": "image_url", "image_url": {"url": "https://1.1.1.1/image.png"}},
                ],
            }
        ],
        aws_access_key_id="AKIAIMAGEKEY",
        aws_secret_access_key="image-secret",
        aws_region_name="us-west-2",
        client=HTTPHandler(),
    )
    request_body: Final = json.loads(bedrock_route.calls[0].request.content)

    assert response.choices[0].message.content == "a synthetic image"
    assert request_body["messages"][0]["content"][1]["image"]["format"] == "png"
    assert (
        request_body["messages"][0]["content"][1]["image"]["source"]["bytes"] == base64.b64encode(image_bytes).decode()
    )


async def _transform_converse_request(sync_mode: bool, messages: list[AllMessageValues]) -> RequestObject:
    config: Final = AmazonConverseConfig()
    if sync_mode:
        return config._transform_request(
            model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            messages=messages,
            optional_params={},
            litellm_params={},
            headers={},
        )
    return await config._async_transform_request(
        model="bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_bedrock_thinking_in_assistant_message_keeps_reasoning_block(sync_mode: bool) -> None:
    request: Final = await _transform_converse_request(
        sync_mode,
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Plan the synthetic task", "signature": "synthetic-signature"},
                    {"type": "text", "text": "The answer is ready"},
                ],
            },
            {"role": "user", "content": "Continue"},
        ],
    )

    assert request["messages"][0]["role"] == "assistant"
    assert request["messages"][0]["content"][0]["reasoningContent"]["reasoningText"] == {
        "text": "Plan the synthetic task",
        "signature": "synthetic-signature",
    }
    assert request["messages"][0]["content"][1] == {"text": "The answer is ready"}


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_bedrock_user_file_element_becomes_document_block(sync_mode: bool) -> None:
    pdf_bytes: Final = b"%PDF-1.4 synthetic quarterly report"
    request: Final = await _transform_converse_request(
        sync_mode,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Summarize this report"},
                    {
                        "type": "file",
                        "file": {
                            "filename": "report.pdf",
                            "file_data": f"data:application/pdf;base64,{base64.b64encode(pdf_bytes).decode()}",
                        },
                    },
                ],
            }
        ],
    )

    content: Final = request["messages"][0]["content"]
    assert [next(iter(block)) for block in content] == ["text", "document"]
    assert content[0] == {"text": "Summarize this report"}
    assert content[1]["document"]["source"] == {"bytes": base64.b64encode(pdf_bytes).decode()}
    assert content[1]["document"]["format"] == "pdf"


def _openai_tool_search_with_deferred_functions() -> list[dict[str, object]]:
    return [
        {"type": "tool_search", "execution": "server"},
        {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
            "defer_loading": True,
        },
        {
            "type": "function",
            "function": {
                "name": "get_stock_price",
                "parameters": {"type": "object", "properties": {}},
                "defer_loading": True,
            },
        },
    ]


@pytest.mark.parametrize(
    ("model", "names_invoke_route"),
    [
        pytest.param("us.anthropic.claude-sonnet-5-5", True, id="claude-that-runs-tool-search-on-invoke"),
        pytest.param("anthropic.claude-3-haiku-20240307-v1:0", False, id="claude-without-tool-search"),
        pytest.param("us.amazon.nova-pro-v1:0", False, id="nova"),
    ],
)
def test_map_openai_params_answers_400_for_the_openai_tool_search_tool_without_drop_params(
    monkeypatch, model, names_invoke_route
):
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.utils.UnsupportedParamsError) as raised:
        AmazonConverseConfig().map_openai_params(
            non_default_params={"tools": _openai_tool_search_with_deferred_functions()},
            optional_params={},
            model=model,
            drop_params=False,
        )
    assert raised.value.status_code == 400
    assert "tool_search" in str(raised.value)
    assert "drop_params: true" in str(raised.value)
    assert ("bedrock/invoke/" in str(raised.value)) is names_invoke_route


def test_map_openai_params_drops_the_openai_tool_search_tool_and_every_deferral_under_drop_params(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    mapped: Final = AmazonConverseConfig().map_openai_params(
        non_default_params={"tools": _openai_tool_search_with_deferred_functions()},
        optional_params={},
        model="us.anthropic.claude-sonnet-5-5",
        drop_params=True,
    )
    assert [tool["function"]["name"] for tool in mapped["tools"]] == ["get_weather", "get_stock_price"]
    assert all("defer_loading" not in tool and "defer_loading" not in tool["function"] for tool in mapped["tools"])


def _converse_params(
    model: str, model_info: Mapping[str, object] | None, non_default_params: Mapping[str, object]
) -> Mapping[str, object]:
    return AmazonConverseConfig().map_openai_params(
        non_default_params=dict(non_default_params),
        optional_params={},
        model=model,
        drop_params=False,
        model_info=model_info,
    )


@pytest.mark.usefixtures("local_model_cost_map")
def test_bare_sonnet_55_without_thinking_uses_native_output() -> None:
    _, request = _converse_request_for_json_schema("anthropic.claude-sonnet-5-5", False)

    assert request["outputConfig"]["textFormat"]["type"] == "json_schema"
    assert "toolConfig" not in request


@pytest.mark.usefixtures("local_model_cost_map")
def test_opus_47_uses_native_output() -> None:
    _, request = _converse_request_for_json_schema("us.anthropic.claude-opus-4-7", False)

    assert request["outputConfig"]["textFormat"]["type"] == "json_schema"
    assert "toolConfig" not in request


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("bedrock/us-gov-east-1/anthropic.claude-fable-5-1", id="bedrock-east"),
        pytest.param("us-gov-east-1/anthropic.claude-fable-5-1", id="east"),
        pytest.param("us-gov-west-1/anthropic.claude-fable-5-1", id="west"),
    ],
)
@pytest.mark.usefixtures("local_model_cost_map")
def test_govcloud_fable_51_uses_native_output(model: str) -> None:
    model_cost_key: Final = model if model.startswith("bedrock/") else f"bedrock/{model}"
    assert litellm.get_model_info(model_cost_key)["supports_bedrock_native_structured_output_by_default"] is True
    assert bedrock_common_utils.bedrock_chat_uses_native_structured_output(model, "bedrock") is True

    _, request = _converse_request_for_json_schema(model, False)

    assert request["outputConfig"]["textFormat"]["type"] == "json_schema"
    assert "toolConfig" not in request


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("bedrock/us-gov-east-1/anthropic.claude-fable-5-1", id="bedrock-east"),
        pytest.param("us-gov-east-1/anthropic.claude-fable-5-1", id="east"),
        pytest.param("us-gov-west-1/anthropic.claude-fable-5-1", id="west"),
    ],
)
@pytest.mark.usefixtures("local_model_cost_map")
def test_govcloud_fable_51_exact_region_default_precedes_stripped_row(
    model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_cost_key: Final = model if model.startswith("bedrock/") else f"bedrock/{model}"
    base_model_cost_key: Final = model.rsplit("/", 1)[-1]
    exact_model_info: Final = {
        **litellm.model_cost[model_cost_key],
        "supports_bedrock_native_structured_output_by_default": False,
    }
    stripped_model_info: Final = {
        **litellm.model_cost[base_model_cost_key],
        "supports_bedrock_native_structured_output_by_default": True,
    }
    monkeypatch.setitem(litellm.model_cost, model_cost_key, exact_model_info)
    monkeypatch.setitem(litellm.model_cost, base_model_cost_key, stripped_model_info)

    assert bedrock_common_utils.bedrock_chat_uses_native_structured_output(model, "bedrock") is False
    _, request = _converse_request_for_json_schema(model, False)

    assert "outputConfig" not in request
    assert [tool["toolSpec"]["name"] for tool in request["toolConfig"]["tools"]] == ["json_tool_call"]


@pytest.mark.usefixtures("local_model_cost_map")
def test_deployment_native_output_opt_outs_keep_the_json_tool() -> None:
    model: Final = "us.anthropic.claude-sonnet-5-5"
    for model_info in (
        {"supports_native_structured_output": False},
        {"supports_bedrock_native_structured_output": False},
    ):
        _, request = _converse_request_for_json_schema(model, False, model_info=model_info)
        assert "outputConfig" not in request
        assert [tool["toolSpec"]["name"] for tool in request["toolConfig"]["tools"]] == ["json_tool_call"]


@pytest.mark.usefixtures("local_model_cost_map")
def test_deprecated_native_output_opt_out_logs_once_across_requests() -> None:
    model_info: Final = {"supports_bedrock_native_structured_output": False}
    bedrock_common_utils._warn_deprecated_bedrock_native_output_model_info.cache_clear()
    with patch.object(bedrock_common_utils.verbose_logger, "warning") as warning:
        requests: Final = tuple(
            _converse_request_for_json_schema("us.anthropic.claude-sonnet-5-5", False, model_info=model_info)[1]
            for _ in range(2)
        )
    bedrock_common_utils._warn_deprecated_bedrock_native_output_model_info.cache_clear()

    assert all("outputConfig" not in request for request in requests)
    assert warning.call_count == 1
    assert "supports_native_structured_output" in warning.call_args.args[0]


_CALLER_OUTPUT_CONFIG_WITH_A_SCHEMA_OBJECT: Final = {
    "textFormat": {
        "type": "json_schema",
        "structure": {"jsonSchema": {"name": "capital", "schema": {"type": "object"}}},
    }
}
_BEDROCK_SCHEMA_TYPE_ERROR: Final = "outputConfig.textFormat.structure.jsonSchema.schema must be a string"


@pytest.mark.parametrize("model", [_OPUS, _LLAMA], ids=["opt_in", "not_opt_in"])
@pytest.mark.respx(assert_all_called=True)
def test_a_malformed_caller_output_config_gets_bedrocks_own_400(
    model: str, respx_mock: respx.Router, local_model_cost_map: None
) -> None:
    route: Final = respx_mock.post(url__regex=r"/converse$").mock(
        return_value=httpx.Response(400, json={"message": _BEDROCK_SCHEMA_TYPE_ERROR})
    )

    with pytest.raises(litellm.BadRequestError, match=re.escape(_BEDROCK_SCHEMA_TYPE_ERROR)):
        completion(
            model=f"bedrock/converse/{model}",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            response_format=CAPITAL_RESPONSE_FORMAT,
            outputConfig=_CALLER_OUTPUT_CONFIG_WITH_A_SCHEMA_OBJECT,
            num_retries=0,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
            client=HTTPHandler(),
        )

    assert route.call_count == 1


_CALLER_OUTPUT_CONFIG: Final = {
    "textFormat": {
        "type": "json_schema",
        "structure": {
            "jsonSchema": {"name": "capital", "schema": json.dumps(CAPITAL_RESPONSE_FORMAT["json_schema"]["schema"])}
        },
    }
}
_BEDROCK_SCHEMA_REFUSAL: Final = "output_config.format.schema: pattern is too complex for structured output"


@pytest.mark.parametrize(
    ("caller_params", "expected_calls"),
    [
        ({"thinking": ADAPTIVE_THINKING}, 2),
        ({"outputConfig": _CALLER_OUTPUT_CONFIG}, 1),
        ({"outputConfig": _CALLER_OUTPUT_CONFIG, "thinking": ADAPTIVE_THINKING}, 1),
    ],
    ids=["litellm_native_output", "caller_output_config", "caller_output_config_thinking"],
)
@pytest.mark.respx(assert_all_called=True)
def test_a_refused_native_schema_is_sent_again_only_when_the_retry_drops_native_output(
    caller_params: dict, expected_calls: int, respx_mock: respx.Router, local_model_cost_map: None, monkeypatch
) -> None:
    monkeypatch.setitem(litellm.model_cost["us.anthropic.claude-opus-4-8"], "supports_native_structured_output", False)
    route: Final = respx_mock.post(url__regex=r"/converse$").mock(
        return_value=httpx.Response(400, json={"message": _BEDROCK_SCHEMA_REFUSAL})
    )

    with pytest.raises(litellm.BadRequestError, match=re.escape(_BEDROCK_SCHEMA_REFUSAL)):
        completion(
            model=f"bedrock/converse/{_OPUS}",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            response_format=CAPITAL_RESPONSE_FORMAT,
            num_retries=0,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
            client=HTTPHandler(),
            **caller_params,
        )

    assert route.call_count == expected_calls
    assert all("outputConfig" in json.loads(call.request.content) for call in route.calls[:1])
    assert all("outputConfig" not in json.loads(call.request.content) for call in route.calls[1:])


@pytest.mark.respx(assert_all_called=True)
@pytest.mark.parametrize("model", ["us.anthropic.claude-sonnet-5", "us.anthropic.claude-opus-5"])
def test_a_default_native_schema_rejection_retries_with_the_json_tool(
    respx_mock: respx.Router, local_model_cost_map: None, model: str
) -> None:
    route: Final = respx_mock.post(url__regex=r"/converse$").mock(
        return_value=httpx.Response(400, json={"message": _BEDROCK_SCHEMA_REFUSAL})
    )

    with pytest.raises(litellm.BadRequestError, match=re.escape(_BEDROCK_SCHEMA_REFUSAL)):
        completion(
            model=f"bedrock/converse/{model}",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            response_format=CAPITAL_RESPONSE_FORMAT,
            thinking={"type": "disabled"},
            num_retries=0,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
            client=HTTPHandler(),
        )

    assert route.call_count == 2
    first_request: Final = json.loads(route.calls[0].request.content)
    retry_request: Final = json.loads(route.calls[1].request.content)
    assert "outputConfig" in first_request and "toolConfig" not in first_request
    assert "toolConfig" in retry_request and "outputConfig" not in retry_request


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
async def test_native_schema_fallback_does_not_restore_a_rejected_service_tier(
    local_model_cost_map: None, asynchronous: bool
) -> None:
    sent: Final[list[dict[str, object]]] = []  # mutable-ok: capture requests at the transport boundary

    def respond(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        sent.append(body)
        if "serviceTier" in body:
            return httpx.Response(400, json={"message": "The provided service tier is not supported for this model."})
        if "outputConfig" in body:
            return httpx.Response(400, json={"message": _BEDROCK_SCHEMA_REFUSAL})
        return _converse_capital_answer(request)

    transport: Final = httpx.MockTransport(respond)
    kwargs: Final = {
        "model": "bedrock/converse/us.anthropic.claude-sonnet-5",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "response_format": CAPITAL_RESPONSE_FORMAT,
        "thinking": {"type": "disabled"},
        "service_tier": "priority",
        "drop_params": True,
        "num_retries": 0,
        "aws_access_key_id": "<ACCESS_KEY_ID>",
        "aws_secret_access_key": "<SECRET_ACCESS_KEY>",
        "aws_region_name": "us-east-1",
    }
    response: Final = (
        await litellm.acompletion(client=AsyncHTTPHandler(transport=transport), **kwargs)
        if asynchronous
        else completion(client=HTTPHandler(client=httpx.Client(transport=transport)), **kwargs)
    )

    first, second, third = sent
    assert [body.get("serviceTier") for body in (first, second, third)] == [{"type": "priority"}, None, None]
    assert "outputConfig" in first and "outputConfig" in second
    assert "outputConfig" not in third and "toolConfig" in third
    assert json.loads(response.choices[0].message.content) == {"city": "Paris", "country": "France"}


@pytest.mark.respx(assert_all_called=True)
def test_a_native_schema_rejection_retry_still_drops_additional_drop_params_from_extra_body(
    respx_mock: respx.Router, local_model_cost_map: None
) -> None:
    route: Final = respx_mock.post(url__regex=r"/converse$").mock(
        return_value=httpx.Response(400, json={"message": _BEDROCK_SCHEMA_REFUSAL})
    )

    with pytest.raises(litellm.BadRequestError, match=re.escape(_BEDROCK_SCHEMA_REFUSAL)):
        completion(
            model="bedrock/converse/us.anthropic.claude-sonnet-5",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            response_format=CAPITAL_RESPONSE_FORMAT,
            thinking={"type": "disabled"},
            extra_body={"store": True},
            additional_drop_params=["store"],
            num_retries=0,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
            client=HTTPHandler(),
        )

    sent: Final = [json.loads(call.request.content) for call in route.calls]
    assert len(sent) == 2
    assert all("store" not in (body.get("additionalModelRequestFields") or {}) for body in sent)


@pytest.mark.respx(assert_all_called=True)
def test_an_unforceable_tool_native_schema_rejection_retries_with_the_json_tool(
    respx_mock: respx.Router, local_model_cost_map: None
) -> None:
    route: Final = respx_mock.post(url__regex=r"/converse$").mock(
        return_value=httpx.Response(400, json={"message": _BEDROCK_SCHEMA_REFUSAL})
    )

    with pytest.raises(litellm.BadRequestError, match=re.escape(_BEDROCK_SCHEMA_REFUSAL)):
        completion(
            model="bedrock/converse/anthropic.claude-fable-5-1",
            messages=[{"role": "user", "content": "What is the capital of France?"}],
            response_format=CAPITAL_RESPONSE_FORMAT,
            num_retries=0,
            aws_access_key_id="fake",
            aws_secret_access_key="fake",
            aws_region_name="us-east-1",
            client=HTTPHandler(),
        )

    assert route.call_count == 2
    first_request: Final = json.loads(route.calls[0].request.content)
    retry_request: Final = json.loads(route.calls[1].request.content)
    assert "outputConfig" in first_request and "toolConfig" not in first_request
    assert "toolConfig" in retry_request and "outputConfig" not in retry_request


CONTROL_PLANE_ENDPOINT: Final = "https://bedrock-fips.us-east-1.amazonaws.com"


def _bedrock_chat_answer(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/invoke"):
        return httpx.Response(
            200,
            json={
                "id": "msg_control_plane",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-4-5",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )
    return httpx.Response(
        200,
        json={
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        },
    )


@pytest.mark.parametrize("route_prefix", ["bedrock/", "bedrock/converse/", "bedrock/invoke/"])
@pytest.mark.respx(assert_all_called=True)
def test_a_deployment_with_a_batch_control_plane_endpoint_keeps_it_out_of_chat_requests(
    respx_mock: respx.Router, route_prefix: str
) -> None:
    route: Final = respx_mock.post(
        url__regex=r"^https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/.+/(converse|invoke)$"
    ).mock(side_effect=_bedrock_chat_answer)

    response: Final = litellm.completion(
        model=f"{route_prefix}us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[{"role": "user", "content": "hi"}],
        aws_access_key_id="AKIACONTROLPLANE",
        aws_secret_access_key="control-plane-secret",
        aws_region_name="us-east-1",
        aws_bedrock_control_plane_endpoint=CONTROL_PLANE_ENDPOINT,
        client=HTTPHandler(),
    )

    assert response.choices[0].message.content == "ok"
    assert "aws_bedrock_control_plane_endpoint" not in route.calls[0].request.content.decode()


@pytest.mark.parametrize(
    ("service_tier", "sent_tier"),
    [
        ("default", "default"),
        ("StAnDaRd", "default"),
        ("standard_only", "default"),
        ("reserved", "reserved"),
        ("AUTO", None),
        (None, None),
    ],
)
def test_converse_keeps_standard_and_reserved_tiers_and_omits_auto(
    monkeypatch: pytest.MonkeyPatch, service_tier: str | None, sent_tier: str | None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    config: Final = AmazonConverseConfig()

    result: Final = config.map_openai_params(
        non_default_params={"service_tier": service_tier},
        optional_params={},
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        drop_params=False,
    )

    assert result.get("serviceTier") == ({"type": sent_tier} if sent_tier is not None else None)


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


def _converse_request_for_tools(
    model: str, non_default_params: Mapping[str, object], drop_params: bool
) -> Mapping[str, object]:
    config: Final = AmazonConverseConfig()
    return config._transform_request_helper(
        model=model,
        system_content_blocks=[],
        optional_params=config.map_openai_params(
            non_default_params=dict(non_default_params), optional_params={}, model=model, drop_params=drop_params
        ),
        messages=[{"role": "user", "content": "hi"}],
    )


@pytest.mark.parametrize(
    "model", ["us.openai.gpt-oss-120b-1:0", "us.anthropic.claude-haiku-5-5", "us.amazon.nova-2-lite-v1:0"]
)
def test_a_hosted_mcp_tool_answers_400_on_converse_without_drop_params(monkeypatch, model):
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.utils.UnsupportedParamsError) as raised:
        _converse_request_for_tools(model, {"tools": [_WEATHER_FUNCTION_TOOL, _HOSTED_MCP_TOOL]}, drop_params=False)
    assert raised.value.status_code == 400
    assert model in str(raised.value)
    assert "`deepwiki`" in str(raised.value)
    assert 'server_url: "litellm_proxy/mcp/<server name>"' in str(raised.value)
    assert "drop_params: true" in str(raised.value)


def test_converse_drops_a_hosted_mcp_tool_under_drop_params_and_keeps_the_function_tool(monkeypatch, caplog):
    monkeypatch.setattr(litellm, "drop_params", False)
    model: Final = "us.openai.gpt-oss-120b-1:0"
    with caplog.at_level("WARNING"):
        request: Final = _converse_request_for_tools(
            model, {"tools": [_HOSTED_MCP_TOOL, _WEATHER_FUNCTION_TOOL]}, drop_params=True
        )
    assert [tool["toolSpec"]["name"] for tool in request["toolConfig"]["tools"]] == ["get_weather"]
    assert any(
        "`deepwiki`" in record.getMessage() and f"model={model} on bedrock (" in record.getMessage()
        for record in caplog.records
    )


def test_converse_sends_no_tools_when_drop_params_drops_every_hosted_mcp_tool(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    request: Final = _converse_request_for_tools(
        "us.openai.gpt-oss-120b-1:0", {"tools": [_HOSTED_MCP_TOOL], "tool_choice": "auto"}, drop_params=True
    )
    assert "toolConfig" not in request
    assert "toolChoice" not in json.dumps(request)
    assert "tool_choice" not in json.dumps(request)


@pytest.mark.parametrize("model", ["us.anthropic.claude-haiku-5-5", "us.amazon.nova-2-lite-v1:0"])
def test_converse_clears_a_tool_choice_naming_the_hosted_mcp_tool_drop_params_dropped(monkeypatch, model):
    monkeypatch.setattr(litellm, "drop_params", False)
    request: Final = _converse_request_for_tools(
        model,
        {
            "tools": [_HOSTED_MCP_TOOL, _WEATHER_FUNCTION_TOOL],
            "tool_choice": {"type": "function", "function": {"name": "deepwiki"}},
        },
        drop_params=True,
    )
    assert [tool["toolSpec"]["name"] for tool in request["toolConfig"]["tools"]] == ["get_weather"]
    assert "deepwiki" not in json.dumps(request)


def _warnings_naming(caplog: pytest.LogCaptureFixture, param: str) -> tuple[str, ...]:
    return tuple(
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and f"Dropping {param}=" in r.getMessage()
    )


_DEEPSEEK_R1_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.deepseek.r1-v1:0"


@pytest.mark.parametrize(
    "param, value", (("thinking", {"type": "enabled", "budget_tokens": 1024}), ("reasoning_effort", "high"))
)
def test_bedrock_deepseek_arn_reasoning_drop_warns_once(
    param: str, value: object, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        optional_params: Final = AmazonConverseConfig().map_openai_params(
            non_default_params={param: value, "max_tokens": 100},
            optional_params={},
            model=_DEEPSEEK_R1_PROFILE_ARN,
            drop_params=False,
        )

    warnings: Final = _warnings_naming(caplog, param)
    assert param not in optional_params
    assert len(warnings) == 1
    assert _DEEPSEEK_R1_PROFILE_ARN in warnings[0]


@pytest.mark.parametrize(
    "param, value", (("thinking", {"type": "enabled", "budget_tokens": 1024}), ("reasoning_effort", "high"))
)
def test_bedrock_deepseek_r1_drop_of_an_unadvertised_param_does_not_warn(
    param: str, value: object, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        AmazonConverseConfig().map_openai_params(
            non_default_params={param: value, "max_tokens": 100},
            optional_params={},
            model="us.deepseek.r1-v1:0",
            drop_params=False,
        )

    assert _warnings_naming(caplog, param) == ()


def _converse_bound_thinking_request(
    headers: dict[str, str] | None, body_betas: tuple[str, ...] = (), drop_params: bool = True
) -> dict[str, object]:
    thinking: Final = {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }
    data: Final = AmazonConverseConfig()._transform_request_helper(
        model="anthropic.claude-opus-4-8-v1:0",
        system_content_blocks=[],
        optional_params={"thinking": thinking, **({"anthropic_beta": list(body_betas)} if body_betas else {})},
        messages=[{"role": "user", "content": "hi"}],
        headers=headers,
        drop_params=drop_params,
    )
    assert thinking == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }, "the caller's thinking dict must survive for a fallback leg"
    return data["additionalModelRequestFields"]


def test_converse_keeps_beta_gated_thinking_fields_the_bedrock_converse_row_carries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "true")
    fields: Final = _converse_bound_thinking_request(
        {"anthropic-beta": "thinking-binding-controls-2026-08-01,thinking-display-updates-2026-08-18"}
    )
    assert fields["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }


def test_converse_adds_the_thinking_betas_so_gated_thinking_fields_are_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "true")
    fields: Final = _converse_bound_thinking_request(None)
    assert fields["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }
    assert sorted(fields["anthropic_beta"]) == [
        "thinking-binding-controls-2026-08-01",
        "thinking-display-updates-2026-08-18",
    ]


def test_converse_keeps_the_callers_body_betas_next_to_the_added_thinking_betas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "true")
    fields: Final = _converse_bound_thinking_request(None, body_betas=("context-1m-2025-08-07",))
    assert sorted(fields["anthropic_beta"]) == [
        "context-1m-2025-08-07",
        "thinking-binding-controls-2026-08-01",
        "thinking-display-updates-2026-08-18",
    ]


def test_converse_sends_beta_gated_thinking_fields_as_is_without_drop_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "true")
    monkeypatch.setattr(litellm, "drop_params", False)
    fields: Final = _converse_bound_thinking_request(None, drop_params=False)
    assert fields["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }


def test_converse_keeps_beta_gated_thinking_fields_the_body_anthropic_beta_carries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "true")
    fields: Final = _converse_bound_thinking_request(
        None, body_betas=("thinking-binding-controls-2026-08-01", "thinking-display-updates-2026-08-18")
    )
    assert fields["thinking"] == {
        "type": "adaptive",
        "block_binding": {"prefix_mismatch_behavior": "error"},
        "display": "updates",
    }


def test_converse_drops_body_betas_the_bedrock_converse_row_rejects_when_adding_thinking_betas(
    local_beta_headers_config: None,
) -> None:
    fields: Final = _converse_bound_thinking_request(
        None, body_betas=("per-turn-control-2026-07-01", "context-1m-2025-08-07")
    )
    assert sorted(fields["anthropic_beta"]) == [
        "context-1m-2025-08-07",
        "thinking-binding-controls-2026-08-01",
        "thinking-display-updates-2026-08-18",
    ]


def test_converse_sends_only_the_header_betas_when_header_and_body_both_carry_betas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "true")
    fields: Final = _converse_bound_thinking_request(
        {"anthropic-beta": "context-1m-2025-08-07"}, body_betas=("not-a-real-beta-2099",)
    )
    assert sorted(fields["anthropic_beta"]) == [
        "context-1m-2025-08-07",
        "thinking-binding-controls-2026-08-01",
        "thinking-display-updates-2026-08-18",
    ]


def _five_cache_hint_conversation() -> list[dict[str, object]]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": "system prompt", "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "user", "content": [{"type": "text", "text": "turn 1", "cache_control": {"type": "ephemeral"}}]},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "answer 1", "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "user", "content": [{"type": "text", "text": "turn 2", "cache_control": {"type": "ephemeral"}}]},
        {"role": "assistant", "content": "answer 2"},
        {"role": "user", "content": [{"type": "text", "text": "turn 3", "cache_control": {"type": "ephemeral"}}]},
    ]


@pytest.mark.parametrize(
    ("drop_params", "expected_system_cache_points"),
    [(True, 0), ("true", 0), (False, 1)],
    ids=[
        "drop_params_drops_the_oldest_hint",
        "string_drop_params_drops_the_oldest_hint",
        "without_drop_params_all_five_pass_through",
    ],
)
def test_converse_claude_request_over_the_cache_control_cap_drops_the_oldest_hints_only_under_drop_params(
    drop_params: bool | str,
    expected_system_cache_points: int,
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = _five_cache_hint_conversation()
    messages_before: Final = copy.deepcopy(messages)

    request: Final = AmazonConverseConfig().transform_request(
        model="anthropic.claude-haiku-5-5",
        messages=messages,
        optional_params={},
        litellm_params={"drop_params": drop_params},
        headers={},
    )

    assert len(list(_cache_points(request["system"]))) == expected_system_cache_points
    assert [len(list(_cache_points(message))) for message in request["messages"]] == [1, 1, 1, 0, 1]
    assert messages == messages_before


@pytest.mark.parametrize(
    "model, expected",
    [
        ("us.anthropic.claude-sonnet-5", {"type": "disabled"}),
        ("us.anthropic.claude-haiku-4-5", None),
        ("us.anthropic.claude-sonnet-5-5", {"type": "between_tools"}),
    ],
)
@pytest.mark.parametrize("drop_params", [False, True])
def test_none_disables_only_optional_default_thinking(
    model: str, expected: dict[str, str] | None, drop_params: bool
) -> None:
    params: Final[dict[str, object]] = {}
    AmazonConverseConfig()._handle_reasoning_effort_parameter(model, "none", params, drop_params)
    assert params.get("thinking") == expected
    assert "output_config" not in params


@pytest.mark.parametrize("drop_params", [False, True])
def test_always_on_none_requires_drop_params(drop_params: bool) -> None:
    if not drop_params:
        with pytest.raises(BadRequestError, match=r"cannot disable thinking.*drop_params") as error:
            AmazonConverseConfig().map_openai_params(
                {"reasoning_effort": "none"}, {}, "us.anthropic.claude-fable-5-1", drop_params
            )
        assert error.value.status_code == 400
        return
    params: Final = AmazonConverseConfig().map_openai_params(
        {"reasoning_effort": "none"}, {}, "us.anthropic.claude-fable-5-1", drop_params
    )
    assert "thinking" not in params


def test_converse_claude_tool_message_with_several_marked_blocks_counts_as_one_cache_point_against_the_cap(
    monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "policy", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "question", "cache_control": {"type": "ephemeral"}},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "part 1", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "part 2", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "part 3", "cache_control": {"type": "ephemeral"}},
            ],
        },
    ]
    messages_before: Final = copy.deepcopy(messages)

    request: Final = AmazonConverseConfig().transform_request(
        model="anthropic.claude-haiku-5-5",
        messages=messages,
        optional_params={
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
        },
        litellm_params={"drop_params": True},
        headers={},
    )

    assert len(list(_cache_points(request["messages"]))) == 3
    assert messages == messages_before


_MISTRAL_TOOL_USE_ID: Final = re.compile(r"[a-zA-Z0-9]{9}")
_REPLAYED_TOOL_CALL_IDS: Final = ("call_u0U86kcRTK484QKTyPKASCeg", "call_abc123", "toolu_01ABCdef", "D681PevKs")


def _replayed_tool_history() -> list[AllMessageValues]:
    return [
        {"role": "user", "content": "Weather and time in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": tool_call_id, "type": "function", "function": {"name": f"tool_{n}", "arguments": "{}"}}
                for n, tool_call_id in enumerate(_REPLAYED_TOOL_CALL_IDS)
            ],
        },
        *({"role": "tool", "tool_call_id": tool_call_id, "content": "ok"} for tool_call_id in _REPLAYED_TOOL_CALL_IDS),
        {"role": "user", "content": "Sum it up."},
    ]


async def _sent_tool_use_ids(model: str, use_async: bool) -> tuple[list[str], list[str]]:
    config: Final = AmazonConverseConfig()
    kwargs: Final = dict(
        model=model,
        messages=_replayed_tool_history(),
        optional_params={
            "tools": [
                {"type": "function", "function": {"name": f"tool_{n}", "parameters": {"type": "object"}}}
                for n in range(len(_REPLAYED_TOOL_CALL_IDS))
            ]
        },
        litellm_params={},
    )
    request: Final = (
        await config._async_transform_request(**kwargs) if use_async else config._transform_request(**kwargs)
    )
    blocks: Final = tuple(chain.from_iterable(message["content"] for message in request["messages"]))
    return (
        [block["toolUse"]["toolUseId"] for block in blocks if "toolUse" in block],
        [block["toolResult"]["toolUseId"] for block in blocks if "toolResult" in block],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("model", ["mistral.mistral-large-3-675b-instruct", "us.mistral.pixtral-large-2502-v1:0"])
async def test_converse_sends_mistral_tool_use_ids_as_nine_alphanumeric_characters(model: str, use_async: bool):
    tool_use_ids, tool_result_ids = await _sent_tool_use_ids(model, use_async)

    assert tool_result_ids == tool_use_ids
    assert all(_MISTRAL_TOOL_USE_ID.fullmatch(tool_use_id) for tool_use_id in tool_use_ids)
    assert len(set(tool_use_ids)) == len(_REPLAYED_TOOL_CALL_IDS)
    assert tool_use_ids[3] == "D681PevKs"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_converse_keeps_tool_use_ids_for_a_model_that_is_not_mistral(use_async: bool):
    tool_use_ids, tool_result_ids = await _sent_tool_use_ids("us.anthropic.claude-haiku-5-5", use_async)

    assert tool_use_ids == tool_result_ids == list(_REPLAYED_TOOL_CALL_IDS)


@pytest.mark.parametrize(
    ("thinking", "sent_thinking"),
    [
        pytest.param({"type": "adaptive"}, {"type": "adaptive"}, id="adaptive_is_kept"),
        pytest.param({"type": "enabled", "budget_tokens": 2000}, None, id="budget_is_dropped"),
    ],
)
def test_modify_params_keeps_adaptive_thinking_when_tool_call_history_has_no_thinking_blocks(
    thinking: dict[str, object], sent_thinking: dict[str, object] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)

    request: Final = AmazonConverseConfig()._transform_request(
        model="us.anthropic.claude-opus-4-8",
        messages=[
            {"role": "user", "content": "Use the add tool to compute 2 + 3."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": '{"a": 2}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "5"},
        ],
        optional_params={
            "thinking": thinking,
            "maxTokens": 4096,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}},
                    },
                }
            ],
        },
        litellm_params={},
        headers={},
    )

    assert request.get("additionalModelRequestFields", {}).get("thinking") == sent_thinking


_CONVERSE_CLAUDE: Final = "anthropic.claude-haiku-4-5-20251001-v1:0"
_CONVERSE_REPLAYED_THINKING: Final = {"type": "thinking", "thinking": "The user said hi.", "signature": "sig-1"}
_CONVERSE_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
}


def _thinking_blocks_turn(thinking_blocks: object) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello", "thinking_blocks": thinking_blocks},
        {"role": "user", "content": "Go on"},
    ]


def _thinking_blocks_tool_turn(thinking_blocks: object) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Weather?"},
        {
            "role": "assistant",
            "content": None,
            "thinking_blocks": thinking_blocks,
            "tool_calls": [
                {"id": "toolu_01", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_01", "content": "rain"},
    ]


def _thinking_blocks_request(
    messages: list[dict[str, object]],
    *,
    drop_params: bool = False,
    use_async: bool = False,
    optional_params: dict[str, object] | None = None,
) -> RequestObject:
    config: Final = AmazonConverseConfig()
    params: Final = dict(optional_params or {})
    if use_async:
        return asyncio.run(
            config._async_transform_request(
                model=_CONVERSE_CLAUDE,
                messages=messages,
                optional_params=params,
                litellm_params={"drop_params": drop_params},
                headers={},
            )
        )
    return config._transform_request(
        model=_CONVERSE_CLAUDE,
        messages=messages,
        optional_params=params,
        litellm_params={"drop_params": drop_params},
        headers={},
    )


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("thinking_blocks", "type_name"),
    [
        pytest.param(5, "int", id="integer"),
        pytest.param(1.5, "float", id="float"),
        pytest.param(True, "bool", id="true"),
    ],
)
def test_converse_answers_400_naming_numeric_thinking_blocks(
    local_model_cost_map, thinking_blocks: object, type_name: str, use_async: bool
):
    with pytest.raises(BedrockError) as raised:
        _thinking_blocks_request(
            [{"role": "system", "content": "Be terse"}, *_thinking_blocks_turn(thinking_blocks)],
            use_async=use_async,
        )

    assert (raised.value.status_code, raised.value.message) == (
        400,
        f"Invalid type for 'messages[2].thinking_blocks': expected a list, got {type_name}",
    )


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("thinking_blocks", [5, 1.5, True])
def test_converse_drops_numeric_thinking_blocks_under_drop_params(
    local_model_cost_map, thinking_blocks: object, use_async: bool
):
    assert _thinking_blocks_request(
        _thinking_blocks_turn(thinking_blocks), drop_params=True, use_async=use_async
    ) == _thinking_blocks_request(_thinking_blocks_turn(None), drop_params=True, use_async=use_async)


@pytest.mark.parametrize("use_async", [False, True])
def test_converse_drops_thinking_when_a_dropped_number_leaves_a_tool_turn_without_blocks(
    local_model_cost_map, monkeypatch: pytest.MonkeyPatch, use_async: bool
):
    monkeypatch.setattr(litellm, "modify_params", True)
    optional_params: Final = {
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "tools": [_CONVERSE_WEATHER_TOOL],
    }

    assert _thinking_blocks_request(
        _thinking_blocks_tool_turn(5), drop_params=True, use_async=use_async, optional_params=optional_params
    ) == _thinking_blocks_request(
        _thinking_blocks_tool_turn(None), drop_params=True, use_async=use_async, optional_params=optional_params
    )


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    ("thinking_blocks", "equivalent"),
    [
        pytest.param(0, None, id="zero"),
        pytest.param(False, None, id="false"),
        pytest.param("abc", None, id="string"),
        pytest.param({"a": 1}, None, id="object"),
        pytest.param(["abc"], None, id="string_block"),
        pytest.param([_CONVERSE_REPLAYED_THINKING, "abc"], [_CONVERSE_REPLAYED_THINKING], id="string_after_a_block"),
    ],
)
def test_converse_keeps_building_thinking_blocks_shapes_that_worked(
    local_model_cost_map, thinking_blocks: object, equivalent: object, drop_params: bool
):
    assert _thinking_blocks_request(
        _thinking_blocks_turn(thinking_blocks), drop_params=drop_params
    ) == _thinking_blocks_request(_thinking_blocks_turn(equivalent), drop_params=drop_params)


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param(
            [
                {"role": "user", "content": "Hi", "thinking_blocks": 5},
                {"role": "assistant", "content": "Hello", "tool_calls": 5},
                {"role": "user", "content": "Go on"},
            ],
            id="number_on_a_user_turn",
        ),
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello", "thinking_blocks": 0, "tool_calls": 5},
                {"role": "user", "content": "Go on"},
            ],
            id="zero_on_the_failing_turn",
        ),
    ],
)
def test_converse_never_blames_thinking_blocks_for_another_fields_type_error(
    local_model_cost_map, messages: list[dict[str, object]]
):
    with pytest.raises(TypeError):
        _thinking_blocks_request(messages, optional_params={"tools": [_CONVERSE_WEATHER_TOOL]})


_SCHEMA_WITH_NULLS: Final = {
    "type": "object",
    "title": None,
    "required": None,
    "properties": {
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "description": None},
        "status": {"enum": ["open", "closed", None], "examples": [None]},
        "priority": {"const": None, "enum": None, "examples": None},
        "assignee": {"type": "string", "default": None},
        "reviewer": {"type": ["string", "null"], "default": None},
        "closed_at": {"type": "null", "const": None},
        "severity": {"type": "string", "enum": ["low", None], "examples": [None]},
        "filters": {"description": "search filters", "default": {"status": None, "limit": 10}},
        "default": None,
        "const": {"type": "string", "description": None},
        "label": {"anyOf": [{"type": "string"}, None]},
        "removed": None,
    },
}


def _sent_tool_schema(request: RequestObject) -> Mapping[str, object]:
    return request["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"]


def _sent_output_schema(request: RequestObject) -> Mapping[str, object]:
    return json.loads(request["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"])


@pytest.mark.parametrize(
    ("optional_params", "sent_schema"),
    [
        pytest.param(
            {"tools": [{"type": "function", "function": {"name": "file_ticket", "parameters": _SCHEMA_WITH_NULLS}}]},
            _sent_tool_schema,
            id="openai_function_tool",
        ),
        pytest.param(
            {"tools": [{"toolSpec": {"name": "file_ticket", "inputSchema": {"json": _SCHEMA_WITH_NULLS}}}]},
            _sent_tool_schema,
            id="bedrock_tool_spec",
        ),
        pytest.param(
            {"output_config": {"format": {"type": "json_schema", "schema": _SCHEMA_WITH_NULLS}}},
            _sent_output_schema,
            id="output_config_format",
        ),
    ],
)
def test_bedrock_converse_schema_keeps_null_values_and_drops_null_keywords(
    local_model_cost_map,
    optional_params: Mapping[str, object],
    sent_schema: Callable[[RequestObject], Mapping[str, object]],
) -> None:
    request: Final = AmazonConverseConfig()._transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[{"role": "user", "content": "File the ticket"}],
        optional_params=copy.deepcopy(dict(optional_params)),
        litellm_params={},
        headers={},
    )

    schema: Final = sent_schema(request)
    assert schema["properties"] == {
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "status": {"enum": ["open", "closed", None], "examples": [None]},
        "priority": {"const": None},
        "assignee": {"type": "string"},
        "reviewer": {"type": ["string", "null"], "default": None},
        "closed_at": {"type": "null", "const": None},
        "severity": {"type": "string", "enum": ["low"], "examples": []},
        "filters": {"description": "search filters", "default": {"status": None, "limit": 10}},
        "const": {"type": "string"},
        "label": {"anyOf": [{"type": "string"}]},
    }, (
        "null values must reach Bedrock only where the schema's type allows null, while null keywords "
        f"and null properties are dropped, got {schema!r}"
    )
    assert None not in schema.values(), f"a null schema keyword must not reach Bedrock, got {schema!r}"


def test_bedrock_converse_still_drops_nulls_outside_tool_schemas() -> None:
    request: Final = AmazonConverseConfig()._transform_request(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[{"role": "user", "content": "What time is it?"}],
        optional_params={
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_server_time", "description": None, "parameters": None, "strict": None},
                }
            ],
            "metadata": None,
            "foo": None,
        },
        litellm_params={},
        headers={},
    )

    sent_tool: Final = request["toolConfig"]["tools"][0]["toolSpec"]
    assert sent_tool["name"] == "get_server_time"
    assert None not in sent_tool["inputSchema"]["json"].values(), (
        f"a null tool field must fall back to the default schema, got {sent_tool!r}"
    )
    assert "foo" not in request.get("additionalModelRequestFields", {}), (
        f"a null param outside tool schemas must not reach Bedrock, got {request!r}"
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("api_base", ["https://gw.example.com/chat", "https://gw.example.com/chat/"])
def test_bedrock_converse_like_posts_to_any_other_custom_api_base_as_given(api_base: str, stream: bool) -> None:
    url: Final = AmazonConverseConfig().get_complete_url(
        api_base=api_base, api_key="Token", model="nova", optional_params={}, litellm_params={}, stream=stream
    )

    assert url == api_base


_GROUNDED_SEARCH_RATE: Final = 0.5
_GROUNDED_TEST_MODEL: Final = "amazon.nova-grounding-cost-test-v1:0"


def _nova_grounding_tool_use(tool_use_id: str) -> dict[str, object]:
    return {
        "toolUse": {
            "toolUseId": tool_use_id,
            "name": "nova_grounding",
            "type": "server_tool_use",
            "input": {"query": "python"},
        }
    }


@pytest.mark.parametrize(
    "content, expected_search_cost",
    [
        pytest.param([{"text": "Python 3.14."}], 0.0, id="no grounding"),
        pytest.param([_nova_grounding_tool_use("a"), {"text": "Python 3.14."}], _GROUNDED_SEARCH_RATE, id="one search"),
        pytest.param(
            [_nova_grounding_tool_use("a"), _nova_grounding_tool_use("b"), {"text": "Python 3.14."}],
            _GROUNDED_SEARCH_RATE,
            id="two searches in one call",
        ),
        pytest.param(
            [{"toolUse": {"toolUseId": "a", "name": "get_weather", "input": {}}}], 0.0, id="caller's own tool"
        ),
        pytest.param(
            [{"toolUse": {"toolUseId": "a", "name": "nova_grounding", "input": {}}}],
            0.0,
            id="caller's own tool named nova_grounding",
        ),
    ],
)
def test_nova_grounding_response_is_charged_once_per_converse_call(
    monkeypatch: pytest.MonkeyPatch, content: list[dict[str, object]], expected_search_cost: float
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        _GROUNDED_TEST_MODEL,
        {
            "litellm_provider": "bedrock_converse",
            "mode": "chat",
            "input_cost_per_token": 0.001,
            "output_cost_per_token": 0.002,
            "search_context_cost_per_query": {
                "search_context_size_low": _GROUNDED_SEARCH_RATE,
                "search_context_size_medium": _GROUNDED_SEARCH_RATE,
                "search_context_size_high": _GROUNDED_SEARCH_RATE,
            },
        },
    )
    response_json: Final = {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
    }

    result: Final = AmazonConverseConfig()._transform_response(
        model=_GROUNDED_TEST_MODEL,
        response=httpx.Response(200, json=response_json),
        model_response=ModelResponse(),
        stream=False,
        logging_obj=None,
        optional_params={},
        api_key=None,
        data=None,
        messages=[],
        encoding=None,
    )

    cost: Final = litellm.completion_cost(
        completion_response=result, model=_GROUNDED_TEST_MODEL, custom_llm_provider="bedrock_converse"
    )
    assert cost == pytest.approx(10 * 0.001 + 5 * 0.002 + expected_search_cost)


@pytest.mark.parametrize(
    "tool_uses, expected_web_search_requests",
    [
        pytest.param((), None, id="no tool"),
        pytest.param(({"name": "get_weather"},), None, id="caller's own tool"),
        pytest.param(({"name": "nova_grounding"},), None, id="caller's own tool named nova_grounding"),
        pytest.param(({"name": "nova_grounding", "type": "server_tool_use"},), 1, id="one search"),
        pytest.param(({"name": "nova_grounding", "type": "server_tool_use"},) * 2, 1, id="two searches in one call"),
    ],
)
def test_streamed_nova_grounding_reports_one_web_search_request(
    tool_uses: tuple[dict[str, str], ...], expected_web_search_requests: int | None
) -> None:
    from litellm.llms.bedrock.chat.invoke_handler import AWSEventStreamDecoder

    decoder: Final = AWSEventStreamDecoder(model="us.amazon.nova-2-lite-v1:0")
    for index, tool_use in enumerate(tool_uses):
        decoder.converse_chunk_parser(
            {"start": {"toolUse": {"toolUseId": f"tool-{index}", **tool_use}}, "contentBlockIndex": index}
        )
    usage: Final = decoder.converse_chunk_parser(
        {"usage": {"inputTokens": 11, "outputTokens": 4, "totalTokens": 15}}
    ).usage

    server_tool_use: Final = getattr(usage, "server_tool_use", None)
    assert (server_tool_use and server_tool_use.web_search_requests) == expected_web_search_requests


@pytest.mark.parametrize(
    "system_content",
    [
        "# Context\nThe user is on the confirmation step.",
        [{"type": "text", "text": "# Context\nThe user is on the confirmation step."}],
    ],
    ids=["string_content", "list_content"],
)
def test_mid_conversation_system_text_is_separated_from_the_user_text_it_merges_into(
    system_content: str | list[dict[str, str]],
):
    request: Final = AmazonConverseConfig()._transform_request(
        model="us.openai.gpt-6-luna",
        messages=[
            {"role": "system", "content": "Call submit_code with exactly what the user typed."},
            {"role": "assistant", "content": "Please type your confirmation code."},
            {"role": "user", "content": "QWERTY"},
            {"role": "system", "content": system_content},
        ],
        optional_params={},
        litellm_params={},
    )
    merged_turn_text: Final = "".join(block["text"] for block in request["messages"][-1]["content"])
    pieces: Final = ("QWERTY", CONVERTED_SYSTEM_NOTE, "# Context\nThe user is on the confirmation step.")
    assert re.fullmatch(r"\s+".join(map(re.escape, pieces)), merged_turn_text.strip()), merged_turn_text


@pytest.mark.parametrize(
    "system_content",
    [
        "Last failed code: ZX81",
        [{"type": "text", "text": "Last failed code: ZX81"}],
        [{"type": "text", "text": "Last failed code: ZX81", "cache_control": {"type": "ephemeral"}}],
        [{"type": "text", "text": "Last failed code: ZX81"}, {"type": "text", "text": "\n"}],
    ],
    ids=["string_content", "list_content", "cached_content", "blank_last_part"],
)
def test_mid_conversation_system_text_is_separated_from_the_user_text_that_follows_it(
    system_content: str | list[dict[str, object]],
):
    request: Final = AmazonConverseConfig()._transform_request(
        model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        messages=[
            {"role": "system", "content": "Call submit_code with exactly what the user typed."},
            {"role": "assistant", "content": "Please type your confirmation code."},
            {"role": "system", "content": system_content},
            {"role": "user", "content": "QWERTY"},
        ],
        optional_params={},
        litellm_params={},
    )
    merged_turn_text: Final = "".join(block.get("text", "") for block in request["messages"][-1]["content"])
    pieces: Final = (CONVERTED_SYSTEM_NOTE, "Last failed code: ZX81", "QWERTY")
    assert re.fullmatch(r"\s+".join(map(re.escape, pieces)), merged_turn_text.strip()), merged_turn_text


@pytest.mark.parametrize(
    "model",
    [
        "in.anthropic.claude-sonnet-5-6",
        "in.anthropic.claude-haiku-4-5-20251001-v1:0",
        "in.anthropic.claude-opus-5-6",
        "in.anthropic.claude-sonnet-5-6[1m]",
        "ap-south-1/in.anthropic.claude-sonnet-5-6",
        "arn:aws:bedrock:ap-south-1:123456789012:inference-profile/in.anthropic.claude-sonnet-5-6",
    ],
)
def test_india_claude_profile_not_listed_as_converse_stays_on_invoke_model(model: str) -> None:
    assert BedrockModelInfo.get_bedrock_route(f"bedrock/{model}") == "invoke"
    assert BedrockModelInfo.get_bedrock_route(model) == "invoke"


@pytest.mark.parametrize(
    "model",
    [
        "in.anthropic.claude-sonnet-5",
        "in.anthropic.claude-opus-5",
        "in.anthropic.claude-haiku-5-5",
        "in.moonshotai.kimi-k3",
        "in.anthropic.claude-sonnet-5[1m]",
        "ap-south-1/in.anthropic.claude-sonnet-5",
        "converse/in.anthropic.claude-sonnet-5-6",
        "us.anthropic.claude-sonnet-5-6",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    ],
)
def test_profile_listed_as_converse_or_outside_india_keeps_the_converse_route(model: str) -> None:
    assert BedrockModelInfo.get_bedrock_route(f"bedrock/{model}") == "converse"


@pytest.mark.parametrize(
    "model",
    [
        "arn:aws:bedrock:ap-south-1:123456789012:inference-profile/in.openai.gpt-5.6-luna",
        "arn:aws:bedrock:ap-south-1:123456789012:inference-profile/in.openai.gpt-5.6-terra",
        "arn:aws:bedrock:ap-south-1:123456789012:inference-profile/in.openai.gpt-5.5",
        "in.openai.gpt-5.5",
        "ap-south-1/in.openai.gpt-5.5",
    ],
)
def test_india_openai_profile_keeps_the_converse_route_its_us_profile_has(model: str) -> None:
    us_model: Final = model.replace("ap-south-1", "us-east-1").replace("in.openai", "us.openai")
    assert BedrockModelInfo.get_bedrock_route(us_model) == "converse"
    assert BedrockModelInfo.get_bedrock_route(f"bedrock/{model}") == "converse"
    assert BedrockModelInfo.get_bedrock_route(model) == "converse"
