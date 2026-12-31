import copy
import itertools
import json
import logging
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import Final, cast
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest
import respx
from httpx import Headers
from pydantic import BaseModel, ConfigDict, TypeAdapter

import litellm
from litellm.constants import (
    ANTHROPIC_MIN_THINKING_BUDGET_TOKENS,
    DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS,
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET,
    DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET,
    RESPONSE_FORMAT_TOOL_NAME,
    RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION,
)
from litellm.litellm_core_utils.get_model_cost_map import (
    GetModelCostMap,
    ModelCostMapReloaded,
    install_model_cost_map,
)
from litellm.litellm_core_utils.prompt_templates.factory import anthropic_messages_pt
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import message_field, parts_of
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    encrypted_reasoning_signature,
)
from litellm.llms.anthropic.chat import ModelResponseIterator
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.common_utils import (
    AnthropicError,
    anthropic_server_tool_call_params,
    process_anthropic_headers,
    validated_object_mapping,
)
from litellm.llms.anthropic.messages.native import handler as python_messages
from litellm.llms.anthropic.messages.native.transformation import (
    AnthropicMessagesConfig,
)
from litellm.llms.azure_ai.anthropic.transformation import AzureAnthropicConfig
from litellm.llms.base_llm.base_utils import ResponseFormatSchema, response_format_schema
from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
    AmazonAnthropicClaudeConfig,
)
from litellm.llms.bedrock.claude_platform.transformation import BedrockClaudePlatformConfig
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import (
    VertexAIAnthropicConfig,
)
from litellm.types.llms.anthropic import (
    ANTHROPIC_BETA_HEADER_VALUES,
    ANTHROPIC_TOOL_SEARCH_TOOL_TYPES,
    AllAnthropicPassThroughMessageValues,
)
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolCallFunctionChunk
from litellm.types.utils import ChatCompletionToolCallChunk, Choices, Message, ModelResponse, ServerToolUse, Usage
from tests.unit.llms.anthropic.anthropic_docs_refusal import ANTHROPIC_DOCS_REFUSAL_MESSAGE


def test_response_format_transformation_unit_test():
    config = AnthropicConfig()

    response_format_json_schema = {
        "description": 'Progress report for the thinking process\n\nThis model represents a snapshot of the agent\'s current progress during\nthe thinking process, providing a brief description of the current activity.\n\nAttributes:\n    agent_doing: Brief description of what the agent is currently doing.\n                Should be kept under 10 words. Example: "Learning about home automation"',
        "properties": {"agent_doing": {"title": "Agent Doing", "type": "string"}},
        "required": ["agent_doing"],
        "title": "ThinkingStep",
        "type": "object",
        "additionalProperties": False,
    }

    result = config._create_json_tool_call_for_response_format(json_schema=response_format_json_schema)

    assert result["input_schema"]["properties"] == {"agent_doing": {"title": "Agent Doing", "type": "string"}}
    print(result)


def test_anthropic_json_mode_non_streaming_mixed_internal_and_user_tools():
    """Non-streaming + response_format: internal json tool must not require len(tool_calls)==1."""
    config = AnthropicConfig()
    tool_calls = [
        {
            "id": "toolu_json",
            "type": "function",
            "function": {
                "name": RESPONSE_FORMAT_TOOL_NAME,
                "arguments": '{"values": {"answer": 42}}',
            },
            "index": 0,
        },
        {
            "id": "toolu_user",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"location": "NY"}',
            },
            "index": 1,
        },
    ]
    replacement, filtered, extra = config._resolve_json_mode_non_streaming(
        json_mode=True,
        tool_calls=tool_calls,
    )
    assert replacement is None
    assert len(filtered) == 1
    assert filtered[0]["function"]["name"] == "get_weather"
    assert extra == '{"answer": 42}'


def test_calculate_usage():
    """
    Do not include cache_creation_input_tokens in the prompt_tokens

    Fixes https://github.com/BerriAI/litellm/issues/9812
    """
    config = AnthropicConfig()

    usage_object = {
        "input_tokens": 3,
        "cache_creation_input_tokens": 12304,
        "cache_read_input_tokens": 0,
        "output_tokens": 550,
    }
    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None)
    assert usage.prompt_tokens == 12307
    assert usage.completion_tokens == 550
    assert usage.total_tokens == 12307 + 550
    assert usage.prompt_tokens_details.cached_tokens == 0
    assert usage.prompt_tokens_details.cache_creation_tokens == 12304
    assert usage._cache_creation_input_tokens == 12304
    assert usage._cache_read_input_tokens == 0


def test_calculate_usage_prefers_served_speed_from_response_usage():
    """
    Anthropic reports the speed a request was actually served at in the response
    usage (a fast request on a model without fast mode comes back
    ``"speed": "standard"``), so the served value must beat the requested one or
    spend gets multiplied for fast service that never happened.
    """
    config = AnthropicConfig()

    served_standard = config.calculate_usage(
        usage_object={"input_tokens": 12, "output_tokens": 1, "speed": "standard"},
        reasoning_content=None,
        speed="fast",
    )
    assert served_standard.speed == "standard"

    no_response_speed = config.calculate_usage(
        usage_object={"input_tokens": 12, "output_tokens": 1},
        reasoning_content=None,
        speed="fast",
    )
    assert no_response_speed.speed == "fast"


@pytest.mark.parametrize(
    "input_update, expected_fresh", [({}, 1000), ({"input_tokens": 0}, 0), ({"input_tokens": 2000}, 2000)]
)
def test_streaming_iterator_persists_cumulative_usage_across_partial_chunks(input_update, expected_fresh):
    """
    Omitted input/cache/pricing fields retain their last cumulative values;
    explicit input updates, including zero, replace them.
    """
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    iterator = ModelResponseIterator(None, sync_stream=True, speed="fast")

    start_usage = iterator._handle_usage(
        {
            "input_tokens": 1000,
            "output_tokens": 1,
            "speed": "standard",
            "inference_geo": "us",
            "cache_creation_input_tokens": 3000,
            "cache_read_input_tokens": 2000,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 3000},
        }
    )
    delta_usage = iterator._handle_usage({"output_tokens": 5, **input_update})

    assert start_usage.speed == "standard"
    assert delta_usage.speed == "standard"
    assert delta_usage.inference_geo == "us"
    assert delta_usage.prompt_tokens == expected_fresh + 5000
    assert delta_usage.completion_tokens == 5
    details = delta_usage.prompt_tokens_details
    assert (details.text_tokens, details.cached_tokens, details.cache_creation_tokens) == (expected_fresh, 2000, 3000)
    assert details.cache_creation_token_details.ephemeral_1h_input_tokens == 3000
    assert start_usage.prompt_tokens_details.text_tokens == 1000


def test_calculate_usage_aggregates_cache_creation_split_across_iterations():
    """
    In the iterations path each iteration can carry the 5m/1h cache_creation
    breakdown. calculate_usage must aggregate it into cache_creation_token_details
    so 1h writes are priced at the 1h rate instead of silently falling back to 5m.

    Regression for LIT-4868.
    """
    from litellm.cost.chat.providers.anthropic import cost_per_token

    config = AnthropicConfig()
    usage_object = {
        "input_tokens": 0,
        "output_tokens": 5,
        "iterations": [
            {
                "type": "message",
                "input_tokens": 0,
                "output_tokens": 3,
                "cache_creation_input_tokens": 10000,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 10000},
            },
            {
                "type": "message",
                "input_tokens": 0,
                "output_tokens": 2,
                "cache_creation_input_tokens": 10000,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 10000},
            },
        ],
    }

    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None)

    details = usage.prompt_tokens_details.cache_creation_token_details
    assert details is not None
    assert details.ephemeral_5m_input_tokens == 0
    assert details.ephemeral_1h_input_tokens == 20000
    assert usage.prompt_tokens_details.cache_creation_tokens == 20000

    info = litellm.get_model_info(model="claude-opus-4-8", custom_llm_provider="anthropic")
    rate_5m = info["cache_creation_input_token_cost"]
    rate_1h = info["cache_creation_input_token_cost_above_1hr"]
    assert rate_1h > rate_5m

    prompt_cost, _ = cost_per_token(model="claude-opus-4-8", usage=usage)
    assert prompt_cost == pytest.approx(20000 * rate_1h)
    assert prompt_cost != pytest.approx(20000 * rate_5m)


def test_calculate_usage_bills_undetailed_iteration_cache_writes_at_5m_rate():
    """
    When only some iterations carry the cache_creation breakdown, the writes
    without a breakdown must still be billed (at the default 5m rate) instead
    of silently priced at zero once details exist.

    Regression for the Cursor Bugbot finding on the LIT-4868 fix.
    """
    from litellm.cost.chat.providers.anthropic import cost_per_token

    config = AnthropicConfig()
    usage_object = {
        "input_tokens": 0,
        "output_tokens": 5,
        "iterations": [
            {
                "type": "message",
                "input_tokens": 0,
                "output_tokens": 3,
                "cache_creation_input_tokens": 10000,
                "cache_read_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 10000},
            },
            {
                "type": "message",
                "input_tokens": 0,
                "output_tokens": 2,
                "cache_creation_input_tokens": 7000,
                "cache_read_input_tokens": 0,
            },
        ],
    }

    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None)

    details = usage.prompt_tokens_details.cache_creation_token_details
    assert details is not None
    assert details.ephemeral_5m_input_tokens == 7000
    assert details.ephemeral_1h_input_tokens == 10000
    assert usage.prompt_tokens_details.cache_creation_tokens == 17000

    info = litellm.get_model_info(model="claude-opus-4-8", custom_llm_provider="anthropic")
    rate_5m = info["cache_creation_input_token_cost"]
    rate_1h = info["cache_creation_input_token_cost_above_1hr"]

    prompt_cost, _ = cost_per_token(model="claude-opus-4-8", usage=usage)
    assert prompt_cost == pytest.approx(7000 * rate_5m + 10000 * rate_1h)
    assert prompt_cost != pytest.approx(10000 * rate_1h)


def test_calculate_usage_clamps_text_tokens_when_reasoning_estimate_exceeds_output():
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={"input_tokens": 10, "output_tokens": 1},
        reasoning_content="This reasoning text intentionally tokenizes above one output token.",
    )

    assert usage.completion_tokens == 1
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == usage.completion_tokens
    assert usage.completion_tokens_details.text_tokens == 0


def test_calculate_usage_prefers_provider_reported_thinking_tokens():
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={
            "input_tokens": 32,
            "output_tokens": 421,
            "output_tokens_details": {"thinking_tokens": 372},
        },
        reasoning_content="",
        completion_response={
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": "10"},
            ]
        },
    )

    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 372
    assert usage.completion_tokens_details.text_tokens == 49


def test_calculate_usage_provider_thinking_tokens_win_over_visible_reasoning_estimate():
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={
            "input_tokens": 50,
            "output_tokens": 811,
            "output_tokens_details": {"thinking_tokens": 747},
        },
        reasoning_content="short visible reasoning that tokenizes to far fewer than 747 tokens",
    )

    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 747
    assert usage.completion_tokens_details.text_tokens == 64


def test_calculate_usage_sums_provider_thinking_tokens_across_iterations():
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={
            "input_tokens": 10,
            "output_tokens": 300,
            "iterations": [
                {"input_tokens": 5, "output_tokens": 100, "output_tokens_details": {"thinking_tokens": 60}},
                {"input_tokens": 5, "output_tokens": 200, "output_tokens_details": {"thinking_tokens": 90}},
            ],
        },
        reasoning_content=None,
    )

    assert usage.completion_tokens == 300
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 150
    assert usage.completion_tokens_details.text_tokens == 150


def test_calculate_usage_falls_back_when_only_some_iterations_report_thinking_tokens():
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={
            "input_tokens": 10,
            "output_tokens": 300,
            "output_tokens_details": {"thinking_tokens": 240},
            "iterations": [
                {"input_tokens": 5, "output_tokens": 100, "output_tokens_details": {"thinking_tokens": 60}},
                {"input_tokens": 5, "output_tokens": 200},
            ],
        },
        reasoning_content=None,
    )

    assert usage.completion_tokens == 300
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 240
    assert usage.completion_tokens_details.text_tokens == 60


def test_calculate_usage_reports_unknown_split_when_only_some_iterations_report_thinking_tokens():
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={
            "input_tokens": 10,
            "output_tokens": 300,
            "iterations": [
                {"input_tokens": 5, "output_tokens": 100, "output_tokens_details": {"thinking_tokens": 60}},
                {"input_tokens": 5, "output_tokens": 200},
            ],
        },
        reasoning_content="",
        completion_response={"content": [{"type": "thinking", "thinking": "", "signature": "sig"}]},
    )

    assert usage.completion_tokens == 300
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens is None
    assert usage.completion_tokens_details.text_tokens is None


def test_calculate_usage_reports_unknown_split_when_thinking_ran_without_a_count():
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={"input_tokens": 32, "output_tokens": 580},
        reasoning_content="",
        completion_response={
            "content": [
                {"type": "redacted_thinking", "data": "encrypted"},
                {"type": "text", "text": "10"},
            ]
        },
    )

    assert usage.completion_tokens == 580
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens is None
    assert usage.completion_tokens_details.text_tokens is None


def test_calculate_usage_without_thinking_reports_all_output_as_text():
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={"input_tokens": 32, "output_tokens": 171},
        reasoning_content=None,
        completion_response={"content": [{"type": "text", "text": "10"}]},
    )

    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 0
    assert usage.completion_tokens_details.text_tokens == 171


def test_calculate_usage_ignores_malformed_provider_thinking_tokens():
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={
            "input_tokens": 32,
            "output_tokens": 100,
            "output_tokens_details": {"thinking_tokens": "not-a-number"},
        },
        reasoning_content=None,
    )

    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 0
    assert usage.completion_tokens_details.text_tokens == 100


def test_calculate_usage_handles_mocked_output_tokens_with_reasoning_content():
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={"input_tokens": 10, "output_tokens": MagicMock()},
        reasoning_content="mocked response reasoning",
    )

    assert usage.completion_tokens == 0
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 0
    assert usage.completion_tokens_details.text_tokens == 0


@pytest.mark.parametrize(
    "usage_object,expected_usage",
    [
        [
            {
                "cache_creation_input_tokens": None,
                "cache_read_input_tokens": None,
                "input_tokens": None,
                "output_tokens": 43,
                "server_tool_use": None,
            },
            {
                "prompt_tokens": 0,
                "completion_tokens": 43,
                "total_tokens": 43,
                "_cache_creation_input_tokens": 0,
                "_cache_read_input_tokens": 0,
            },
        ],
        [
            {
                "cache_creation_input_tokens": 100,
                "cache_read_input_tokens": 200,
                "input_tokens": 1,
                "output_tokens": None,
                "server_tool_use": None,
            },
            {
                "prompt_tokens": 1 + 200 + 100,
                "completion_tokens": 0,
                "total_tokens": 1 + 200 + 100,
                "_cache_creation_input_tokens": 100,
                "_cache_read_input_tokens": 200,
            },
        ],
        [
            {"server_tool_use": {"web_search_requests": 10}},
            {"server_tool_use": ServerToolUse(web_search_requests=10)},
        ],
    ],
)
def test_calculate_usage_nulls(usage_object, expected_usage):
    """
    Correctly deal with null values in usage object

    Fixes https://github.com/BerriAI/litellm/issues/11920
    """
    config = AnthropicConfig()

    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None)
    for k, v in expected_usage.items():
        assert hasattr(usage, k)
        assert getattr(usage, k) == v


@pytest.mark.parametrize(
    "usage_object",
    [{"server_tool_use": {"web_search_requests": None}}, {"server_tool_use": None}],
)
def test_calculate_usage_server_tool_null(usage_object):
    """
    Correctly deal with null values in usage object

    Fixes https://github.com/BerriAI/litellm/issues/11920
    """
    config = AnthropicConfig()

    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None)
    assert not hasattr(usage, "server_tool_use")


def test_extract_response_content_with_citations():
    config = AnthropicConfig()

    completion_response = {
        "id": "msg_01XrAv7gc5tQNDuoADra7vB4",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {"type": "text", "text": "According to the documents, "},
            {
                "citations": [
                    {
                        "type": "char_location",
                        "cited_text": "The grass is green. ",
                        "document_index": 0,
                        "document_title": "My Document",
                        "start_char_index": 0,
                        "end_char_index": 20,
                    }
                ],
                "type": "text",
                "text": "the grass is green",
            },
            {"type": "text", "text": " and "},
            {
                "citations": [
                    {
                        "type": "char_location",
                        "cited_text": "The sky is blue.",
                        "document_index": 0,
                        "document_title": "My Document",
                        "start_char_index": 20,
                        "end_char_index": 36,
                    }
                ],
                "type": "text",
                "text": "the sky is blue",
            },
            {"type": "text", "text": "."},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 610,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 51,
        },
    }

    _, citations, _, _, _, _, _, _ = config.extract_response_content(completion_response)
    assert citations == [
        [
            {
                "type": "char_location",
                "cited_text": "The grass is green. ",
                "document_index": 0,
                "document_title": "My Document",
                "start_char_index": 0,
                "end_char_index": 20,
                "supported_text": "the grass is green",
            },
        ],
        [
            {
                "type": "char_location",
                "cited_text": "The sky is blue.",
                "document_index": 0,
                "document_title": "My Document",
                "start_char_index": 20,
                "end_char_index": 36,
                "supported_text": "the sky is blue",
            },
        ],
    ]


def test_map_tool_helper():
    config = AnthropicConfig()

    tool = {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}

    result, _ = config.map_tool_helper(tool)
    assert result is not None
    assert result["name"] == "web_search"
    assert result["max_uses"] == 5


def test_server_tool_use_usage():
    config = AnthropicConfig()

    usage_object = {
        "input_tokens": 15956,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": 567,
        "server_tool_use": {"web_search_requests": 1},
    }
    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None)
    assert usage.server_tool_use.web_search_requests == 1


def test_web_search_tool_transformation():
    from litellm.types.llms.openai import OpenAIWebSearchOptions

    config = AnthropicConfig()

    openai_web_search_options = OpenAIWebSearchOptions(
        user_location={
            "type": "approximate",
            "approximate": {
                "city": "San Francisco",
            },
        }
    )

    anthropic_web_search_tool = config.map_web_search_tool(openai_web_search_options)
    assert anthropic_web_search_tool is not None
    assert anthropic_web_search_tool["user_location"] is not None
    assert anthropic_web_search_tool["user_location"]["type"] == "approximate"
    assert anthropic_web_search_tool["user_location"]["city"] == "San Francisco"


@pytest.mark.parametrize("search_context_size, expected_max_uses", [("low", 1), ("medium", 5), ("high", 10)])
def test_web_search_tool_transformation_with_search_context_size(search_context_size, expected_max_uses):
    from litellm.types.llms.openai import OpenAIWebSearchOptions

    config = AnthropicConfig()

    openai_web_search_options = OpenAIWebSearchOptions(
        user_location={
            "type": "approximate",
            "approximate": {
                "city": "San Francisco",
            },
        },
        search_context_size=search_context_size,
    )

    anthropic_web_search_tool = config.map_web_search_tool(openai_web_search_options)
    assert anthropic_web_search_tool is not None
    assert anthropic_web_search_tool["user_location"] is not None
    assert anthropic_web_search_tool["user_location"]["type"] == "approximate"
    assert anthropic_web_search_tool["user_location"]["city"] == "San Francisco"
    assert anthropic_web_search_tool["max_uses"] == expected_max_uses


def test_web_search_tool_result_extraction():
    """
    Test that web_search_tool_result blocks are correctly extracted and preserved.

    Fixes: https://github.com/BerriAI/litellm/issues/17737
    - web_search_tool_result was being dropped entirely from the response
    - This caused multi-turn conversations to fail because the web search results
      were not available for reconstruction
    """
    config = AnthropicConfig()

    # Simulating actual Anthropic API response with web search
    completion_response = {
        "id": "msg_web_search_test",
        "type": "message",
        "role": "assistant",
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC123",
                "name": "web_search",
                "input": {"query": "average weight african elephant kg"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_01ABC123",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example.com/elephants",
                        "title": "African Elephant Facts",
                        "encrypted_content": "encrypted_data_here",
                        "page_age": "2024-01-15",
                        "snippet": "Adult African elephants weigh between 4,000-6,000 kg...",
                    }
                ],
            },
            {
                "type": "text",
                "text": "Based on my search, African elephants weigh around 5,000 kg.",
            },
            {
                "type": "tool_use",
                "id": "toolu_01XYZ789",
                "name": "add_numbers",
                "input": {"a": 5000, "b": 100},
            },
        ],
        "stop_reason": "tool_use",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "server_tool_use": {"web_search_requests": 1},
        },
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify text extraction
    assert "Based on my search" in text
    assert "5,000 kg" in text

    # Verify tool calls (should have both server_tool_use and tool_use)
    assert len(tool_calls) == 2
    assert tool_calls[0]["id"] == "srvtoolu_01ABC123"
    assert tool_calls[0]["function"]["name"] == "web_search"
    assert tool_calls[1]["id"] == "toolu_01XYZ789"
    assert tool_calls[1]["function"]["name"] == "add_numbers"

    # Verify web_search_results is extracted (THIS WAS THE BUG - it was None before the fix)
    assert web_search_results is not None
    assert len(web_search_results) == 1
    assert web_search_results[0]["type"] == "web_search_tool_result"
    assert web_search_results[0]["tool_use_id"] == "srvtoolu_01ABC123"
    assert len(web_search_results[0]["content"]) == 1
    assert web_search_results[0]["content"][0]["url"] == "https://example.com/elephants"
    assert web_search_results[0]["content"][0]["title"] == "African Elephant Facts"


def test_web_search_tool_result_in_provider_specific_fields():
    """
    Test that web_search_results is included in provider_specific_fields.

    This ensures users can access the web search results via:
    response.choices[0].message.provider_specific_fields["web_search_results"]
    """
    import httpx

    from litellm.types.utils import ModelResponse

    config = AnthropicConfig()

    completion_response = {
        "id": "msg_web_search_provider_fields",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_provider_test",
                "name": "web_search",
                "input": {"query": "test query"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_provider_test",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example.com/test",
                        "title": "Test Result",
                        "snippet": "Test snippet content",
                    }
                ],
            },
            {"type": "text", "text": "Here is the result."},
        ],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 50,
            "output_tokens": 25,
            "server_tool_use": {"web_search_requests": 1},
        },
    }

    raw_response = httpx.Response(status_code=200, headers={})
    model_response = ModelResponse()

    result = config.transform_parsed_response(
        completion_response=completion_response,
        raw_response=raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    # Verify web_search_results is in provider_specific_fields
    provider_fields = result.choices[0].message.provider_specific_fields
    assert provider_fields is not None
    assert "web_search_results" in provider_fields
    assert len(provider_fields["web_search_results"]) == 1
    assert provider_fields["web_search_results"][0]["type"] == "web_search_tool_result"
    assert provider_fields["web_search_results"][0]["tool_use_id"] == "srvtoolu_provider_test"


def test_multiple_web_search_tool_results():
    """
    Test that multiple web_search_tool_result blocks are all extracted.
    """
    config = AnthropicConfig()

    completion_response = {
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_search1",
                "name": "web_search",
                "input": {"query": "african elephant weight"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_search1",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example1.com",
                        "title": "Result 1",
                        "snippet": "First result",
                    }
                ],
            },
            {
                "type": "server_tool_use",
                "id": "srvtoolu_search2",
                "name": "web_search",
                "input": {"query": "asian elephant weight"},
            },
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srvtoolu_search2",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example2.com",
                        "title": "Result 2",
                        "snippet": "Second result",
                    }
                ],
            },
            {"type": "text", "text": "Found information about both elephants."},
        ]
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify both web_search_tool_results are extracted
    assert web_search_results is not None
    assert len(web_search_results) == 2
    assert web_search_results[0]["tool_use_id"] == "srvtoolu_search1"
    assert web_search_results[1]["tool_use_id"] == "srvtoolu_search2"


def test_add_code_execution_tool():
    config = AnthropicConfig()

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this sheet?"},
                {
                    "type": "container_upload",
                    "file_id": "file_011CPd1KVEsbD8MjfZSwBd1u",
                },
            ],
        }
    ]
    tools = []
    tools = config.add_code_execution_tool(messages=messages, tools=tools)
    assert tools is not None
    assert len(tools) == 1
    assert tools[0]["type"] == "code_execution_20250522"


def test_map_tool_choice():
    config = AnthropicConfig()

    tool_choice = "none"
    result = config._map_tool_choice(tool_choice=tool_choice, parallel_tool_use=True)
    assert result is not None
    assert result["type"] == "none"
    print(result)


def test_map_tool_choice_string_auto():
    """Test that string 'auto' maps to Anthropic type='auto'"""
    config = AnthropicConfig()
    result = config._map_tool_choice(tool_choice="auto", parallel_tool_use=None)
    assert result is not None
    assert result["type"] == "auto"


def test_map_tool_choice_string_required():
    """Test that string 'required' maps to Anthropic type='any'"""
    config = AnthropicConfig()
    result = config._map_tool_choice(tool_choice="required", parallel_tool_use=None)
    assert result is not None
    assert result["type"] == "any"


def test_map_tool_choice_dict_type_function_with_name():
    """
    Test that dict {"type": "function", "function": {"name": "my_tool"}}
    (OpenAI format) maps to Anthropic type='tool' with name.
    """
    config = AnthropicConfig()
    result = config._map_tool_choice(
        tool_choice={"type": "function", "function": {"name": "my_tool"}},
        parallel_tool_use=None,
    )
    assert result is not None
    assert result["type"] == "tool"
    assert result["name"] == "my_tool"


def test_map_tool_choice_dict_type_auto():
    """
    Test that dict {"type": "auto"} maps to Anthropic type='auto'.
    This handles Cursor's format for tool_choice.
    """
    config = AnthropicConfig()
    result = config._map_tool_choice(
        tool_choice={"type": "auto"},
        parallel_tool_use=None,
    )
    assert result is not None
    assert result["type"] == "auto"


def test_map_tool_choice_dict_type_required():
    """
    Test that dict {"type": "required"} maps to Anthropic type='any'.
    """
    config = AnthropicConfig()
    result = config._map_tool_choice(
        tool_choice={"type": "required"},
        parallel_tool_use=None,
    )
    assert result is not None
    assert result["type"] == "any"


def test_map_tool_choice_dict_type_none():
    """
    Test that dict {"type": "none"} maps to Anthropic type='none'.
    """
    config = AnthropicConfig()
    result = config._map_tool_choice(
        tool_choice={"type": "none"},
        parallel_tool_use=None,
    )
    assert result is not None
    assert result["type"] == "none"


def test_map_tool_choice_dict_type_function_without_name():
    """
    Test that dict {"type": "function"} without name is handled gracefully.
    Should return None since there's no valid tool name.
    """
    config = AnthropicConfig()
    result = config._map_tool_choice(
        tool_choice={"type": "function"},
        parallel_tool_use=None,
    )
    assert result is None


def test_transform_response_with_prefix_prompt():
    import httpx

    from litellm.types.utils import ModelResponse

    config = AnthropicConfig()

    completion_response = {
        "id": "msg_01XrAv7gc5tQNDuoADra7vB4",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [{"type": "text", "text": " The grass is green."}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 610,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 51,
        },
    }

    raw_response = httpx.Response(
        status_code=200,
        headers={},
    )

    model_response = ModelResponse()

    result = config.transform_parsed_response(
        completion_response=completion_response,
        raw_response=raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt="You are a helpful assistant.",
    )

    assert result is not None
    assert result.choices[0].message.content == "You are a helpful assistant. The grass is green."


def test_pdf_file_input_becomes_anthropic_document():
    config = AnthropicConfig()
    file_data = "data:application/pdf;base64,JVBERi0xLjQKJSBQT05H"

    result = config.transform_request(
        model="claude-sonnet-5-5",
        messages=[
            {
                "role": "user",
                "content": [{"type": "file", "file": {"file_data": file_data, "filename": "document.pdf"}}],
            }
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert result["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": "JVBERi0xLjQKJSBQT05H",
                    },
                }
            ],
        }
    ]


def test_get_supported_params_thinking():
    config = AnthropicConfig()
    params = config.get_supported_openai_params(model="claude-sonnet-4-20250514")
    assert "thinking" in params


def test_anthropic_memory_tool_auto_adds_beta_header():
    """
    Tests that LiteLLM automatically adds the required 'anthropic-beta' header
    when the memory tool is present, and the user has NOT provided a beta header.
    """

    config = AnthropicConfig()
    memory_tool = [{"type": "memory_20250818", "name": "memory"}]
    messages = [{"role": "user", "content": "Remember this."}]

    headers = {}
    optional_params = {"tools": memory_tool}

    config.transform_request(
        model="claude-3-5-sonnet-20240620",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers=headers,
    )

    assert "anthropic-beta" in headers
    assert headers["anthropic-beta"] == "context-management-2025-06-27"


def _sample_context_management_payload():
    return {
        "edits": [
            {
                "type": "clear_tool_uses_20250919",
                "trigger": {"type": "input_tokens", "value": 30000},
                "keep": {"type": "tool_uses", "value": 3},
                "clear_at_least": {"type": "input_tokens", "value": 5000},
                "exclude_tools": ["web_search"],
                "clear_tool_inputs": False,
            }
        ]
    }


def test_anthropic_messages_validate_adds_beta_header():
    config = AnthropicMessagesConfig()
    headers, _ = config.validate_anthropic_messages_environment(
        headers={},
        model="claude-sonnet-4-20250514",
        messages=[{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        optional_params={"context_management": _sample_context_management_payload()},
        litellm_params={},
        api_key="fake-anthropic-key",
    )
    assert headers["anthropic-beta"] == "context-management-2025-06-27"


def test_anthropic_messages_transform_includes_context_management():
    config = AnthropicMessagesConfig()
    payload = _sample_context_management_payload()
    headers = {
        "x-api-key": "test",
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    result = config.transform_anthropic_messages_request(
        model="claude-sonnet-4-20250514",
        messages=[{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        anthropic_messages_optional_request_params={
            "max_tokens": 512,
            "context_management": payload,
        },
        litellm_params={},
        headers=headers,
    )
    assert result["context_management"] == payload


def test_anthropic_chat_headers_add_context_management_beta():
    config = AnthropicConfig()
    headers = config.update_headers_with_optional_anthropic_beta(
        headers={},
        optional_params={"context_management": _sample_context_management_payload()},
    )
    assert headers["anthropic-beta"] == "context-management-2025-06-27"


def test_anthropic_beta_header_merging_with_output_format():
    """
    Test that anthropic-beta headers from extra_headers are merged with
    output_format beta headers instead of being overridden.

    This is a regression test for: https://github.com/BerriAI/litellm/issues/...
    When using response_format with a Pydantic model AND extra_headers with
    anthropic-beta (e.g., for context-1m extension), both beta headers should
    be present in the final request.
    """
    config = AnthropicConfig()

    # Simulate headers that already have the context-1m beta header from extra_headers
    headers = {"anthropic-beta": "context-1m-2025-08-07"}

    # Simulate output_format being set (happens when using response_format with Sonnet 4.5)
    optional_params = {
        "output_format": {
            "type": "json_schema",
            "schema": {"type": "object", "properties": {}},
        }
    }

    result_headers = config.update_headers_with_optional_anthropic_beta(headers, optional_params)

    # Both beta headers should be present
    beta_value = result_headers["anthropic-beta"]
    assert "context-1m-2025-08-07" in beta_value, f"User's context-1m beta header missing from: {beta_value}"
    assert "structured-outputs-2025-11-13" in beta_value, f"Structured output beta header missing from: {beta_value}"


def test_anthropic_beta_header_merging_with_multiple_features():
    """
    Test that multiple beta headers can be merged when using multiple features.
    """
    config = AnthropicConfig()

    # Start with a user-provided beta header
    headers = {"anthropic-beta": "context-1m-2025-08-07"}

    # Use multiple features that require beta headers
    optional_params = {
        "output_format": {
            "type": "json_schema",
            "schema": {"type": "object", "properties": {}},
        },
        "context_management": _sample_context_management_payload(),
        "tools": [{"type": "web_fetch_20250910", "name": "web_fetch"}],
    }

    result_headers = config.update_headers_with_optional_anthropic_beta(headers, optional_params)

    beta_value = result_headers["anthropic-beta"]

    # All beta headers should be present
    assert "context-1m-2025-08-07" in beta_value
    assert "structured-outputs-2025-11-13" in beta_value
    assert "context-management-2025-06-27" in beta_value
    assert "web-fetch-2025-09-10" in beta_value


def test_anthropic_chat_transform_request_includes_context_management():
    config = AnthropicConfig()
    headers = {}
    result = config.transform_request(
        model="claude-sonnet-4-20250514",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={
            "context_management": _sample_context_management_payload(),
            "max_tokens": 256,
        },
        litellm_params={},
        headers=headers,
    )
    assert result["context_management"] == _sample_context_management_payload()


def test_anthropic_structured_output_beta_header():
    from litellm.types.utils import CallTypes
    from litellm.utils import return_raw_request

    response = return_raw_request(
        endpoint=CallTypes.completion,
        kwargs={
            "model": "claude-sonnet-4-5-20250929",
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "final_output",
                    "strict": True,
                    "schema": {
                        "description": 'Progress report for the thinking process\n\nThis model represents a snapshot of the agent\'s current progress during\nthe thinking process, providing a brief description of the current activity.\n\nAttributes:\n    agent_doing: Brief description of what the agent is currently doing.\n                Should be kept under 10 words. Example: "Learning about home automation"',
                        "properties": {"agent_doing": {"title": "Agent Doing", "type": "string"}},
                        "required": ["agent_doing"],
                        "title": "ThinkingStep",
                        "type": "object",
                        "additionalProperties": False,
                    },
                },
            },
        },
    )

    assert response is not None
    print(f"response: {response}")
    print(f"raw_request_headers: {response['raw_request_headers']}")
    assert "structured-outputs-2025-11-13" in response["raw_request_headers"]["anthropic-beta"]


@pytest.mark.parametrize(
    "model_name",
    [
        "claude-opus-4-8",
        "claude-opus-4-6-20260205",
        "claude-opus-4-5-20251101",
        "claude-opus-4.5-20251101",
    ],
)
def test_opus_uses_native_structured_output(model_name):
    """
    Test that supported Opus models use native Anthropic structured outputs
    (output_format) rather than the tool-based workaround.
    """
    config = AnthropicConfig()

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "test_schema",
            "schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                },
                "required": ["name", "age"],
                "additionalProperties": False,
            },
        },
    }

    optional_params = config.map_openai_params(
        non_default_params={"response_format": response_format},
        optional_params={},
        model=model_name,
        drop_params=False,
    )

    # Should use output_format (native structured outputs)
    assert "output_format" in optional_params
    assert optional_params["output_format"]["type"] == "json_schema"

    # Should NOT create a tool-based workaround
    assert "tools" not in optional_params
    assert "tool_choice" not in optional_params

    # Should set json_mode
    assert optional_params.get("json_mode") is True


@pytest.mark.parametrize(
    ("field_schema", "native"),
    [
        ({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}, True),
        ({"type": "object", "additionalProperties": {"type": "integer"}}, False),
        ({"anyOf": [{"type": "object"}, {"type": "null"}]}, False),
    ],
    ids=["closed-object", "dict-field", "nullable-dict-field"],
)
def test_dict_fields_take_the_json_tool_on_a_native_structured_output_model(field_schema, native):
    optional_params: Final = AnthropicConfig().map_openai_params(
        non_default_params={
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "out",
                    "schema": {"type": "object", "properties": {"field": field_schema}, "required": ["field"]},
                },
            }
        },
        optional_params={},
        model="claude-opus-4-8",
        drop_params=False,
    )

    assert ("output_format" in optional_params) is native
    assert ([tool["name"] for tool in optional_params.get("tools", [])] == ["json_tool_call"]) is not native


@pytest.mark.parametrize(
    ("model", "thinking_params"),
    [
        ("claude-opus-4-8", {"thinking": {"type": "adaptive"}}),
        ("claude-opus-4-8", {"reasoning_effort": "low"}),
        ("claude-opus-4-8", {"reasoning_effort": "none"}),
        ("claude-sonnet-5-5", {}),
        (
            "claude-opus-4-8",
            {"tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]},
        ),
    ],
    ids=[
        "adaptive-thinking",
        "reasoning-effort",
        "reasoning-effort-none",
        "model-without-forced-tools",
        "caller-tools",
    ],
)
def test_dict_fields_keep_native_output_when_the_json_tool_would_not_be_forced(model, thinking_params):
    optional_params: Final = AnthropicConfig().map_openai_params(
        non_default_params={
            **thinking_params,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "out",
                    "schema": {
                        "type": "object",
                        "properties": {"field": {"type": "object", "additionalProperties": {"type": "integer"}}},
                        "required": ["field"],
                    },
                },
            },
        },
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert "output_format" in optional_params
    assert "json_tool_call" not in [tool["name"] for tool in optional_params.get("tools", [])]


def test_dict_fields_take_the_unforced_json_tool_on_a_default_thinking_model(local_model_cost_map):
    optional_params: Final = AnthropicConfig().map_openai_params(
        non_default_params={
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "out",
                    "schema": {
                        "type": "object",
                        "properties": {"field": {"type": "object", "additionalProperties": {"type": "integer"}}},
                        "required": ["field"],
                    },
                },
            }
        },
        optional_params={},
        model="claude-opus-5",
        drop_params=False,
    )

    assert "output_format" not in optional_params
    assert "tool_choice" not in optional_params
    assert [(tool["name"], tool["input_schema"]["properties"]["field"]) for tool in optional_params["tools"]] == [
        ("json_tool_call", {"type": "object", "additionalProperties": {"type": "integer"}})
    ]


def test_native_structured_output_uses_bundled_capability_when_remote_map_lags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "claude-opus-4-8"
    monkeypatch.setattr(
        litellm,
        "model_cost",
        {model: {"supports_response_schema": True}},
    )
    litellm.get_model_info.cache_clear()

    try:
        optional_params = AnthropicConfig().map_openai_params(
            non_default_params={
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "schema": {
                            "type": "object",
                            "properties": {"answer": {"type": "string"}},
                            "required": ["answer"],
                        },
                    },
                }
            },
            optional_params={},
            model=model,
            drop_params=False,
        )
    finally:
        litellm.get_model_info.cache_clear()

    assert "output_format" in optional_params
    assert "tools" not in optional_params


def test_non_structured_output_model_uses_tool_workaround():
    """
    Test that models NOT in the native structured output list still use the
    tool-based workaround for response_format.
    """
    config = AnthropicConfig()

    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "test_schema",
            "schema": {
                "type": "object",
                "properties": {"result": {"type": "string"}},
                "required": ["result"],
                "additionalProperties": False,
            },
        },
    }

    optional_params = config.map_openai_params(
        non_default_params={"response_format": response_format},
        optional_params={},
        model="claude-3-5-sonnet-20241022",
        drop_params=False,
    )

    # Should NOT use output_format
    assert "output_format" not in optional_params

    # Should use tool-based workaround
    assert "tools" in optional_params
    assert "tool_choice" in optional_params


# ============ Tool Search Tests ============


def test_tool_search_regex_detection():
    """Test that tool search regex tools are properly detected"""
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    config = AnthropicModelInfo()

    # Test with tool search regex tool
    tools = [{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}]
    assert config.is_tool_search_used(tools) is True

    # Test without tool search
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    assert config.is_tool_search_used(tools) is False


def test_tool_search_bm25_detection():
    """Test that tool search BM25 tools are properly detected"""
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    config = AnthropicModelInfo()

    # Test with tool search BM25 tool
    tools = [{"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}]
    assert config.is_tool_search_used(tools) is True


def test_tool_search_beta_header():
    """Test that tool search beta header is automatically added"""
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    config = AnthropicModelInfo()

    headers = config.get_anthropic_headers(
        api_key="test-key",
        tool_search_used=True,
    )

    assert "anthropic-beta" in headers
    assert "advanced-tool-use-2025-11-20" in headers["anthropic-beta"]


def test_tool_search_regex_mapping():
    """Test that tool search regex tools are properly mapped"""
    config = AnthropicConfig()

    tool = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}

    mapped_tool, mcp_server = config.map_tool_helper(tool)

    assert mapped_tool is not None
    assert mapped_tool["type"] == "tool_search_tool_regex_20251119"
    assert mapped_tool["name"] == "tool_search_tool_regex"
    assert mcp_server is None


def test_tool_search_bm25_mapping():
    """Test that tool search BM25 tools are properly mapped"""
    config = AnthropicConfig()

    tool = {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}

    mapped_tool, mcp_server = config.map_tool_helper(tool)

    assert mapped_tool is not None
    assert mapped_tool["type"] == "tool_search_tool_bm25_20251119"
    assert mapped_tool["name"] == "tool_search_tool_bm25"
    assert mcp_server is None


def test_deferred_tools_separation():
    """Test that deferred and non-deferred tools are properly separated"""
    config = AnthropicConfig()

    tools = [
        {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
        {
            "type": "function",
            "function": {"name": "get_weather"},
            "defer_loading": True,
        },
        {
            "type": "function",
            "function": {"name": "search_files"},
            "defer_loading": False,
        },
    ]

    non_deferred, deferred = config._separate_deferred_tools(tools)

    assert len(non_deferred) == 2  # tool_search and search_files
    assert len(deferred) == 1  # get_weather


def test_server_tool_use_in_response():
    """Test that server_tool_use blocks are parsed correctly"""
    config = AnthropicConfig()

    completion_response = {
        "content": [
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC123",
                "name": "tool_search_tool_regex",
                "input": {"query": "weather"},
            }
        ]
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    assert len(tool_calls) == 1
    assert tool_calls[0]["id"] == "srvtoolu_01ABC123"
    assert tool_calls[0]["function"]["name"] == "tool_search_tool_regex"
    assert web_search_results is None


def test_tool_search_usage_tracking():
    """Test that tool_search_requests are tracked in usage"""
    config = AnthropicConfig()

    usage_object = {
        "input_tokens": 100,
        "output_tokens": 50,
        "server_tool_use": {"tool_search_requests": 2},
    }

    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None)

    assert usage.server_tool_use is not None
    assert usage.server_tool_use.tool_search_requests == 2


def test_defer_loading_preserved_in_transformation():
    """Test that defer_loading parameter is preserved when transforming tools"""
    config = AnthropicConfig()

    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather information",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
        "defer_loading": True,
    }

    mapped_tool, mcp_server = config.map_tool_helper(tool)

    assert mapped_tool is not None
    assert mapped_tool.get("defer_loading") is True
    assert mapped_tool["name"] == "get_weather"
    assert mcp_server is None


def test_defer_loading_rejects_non_boolean_values():
    config = AnthropicConfig()

    tool = {
        "type": "function",
        "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
        "defer_loading": "true",
    }

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="defer_loading must be a boolean"):
        config.map_tool_helper(tool)


def test_tool_search_complete_response_parsing():
    """Test parsing a complete tool search response with server_tool_use and tool_search_tool_result blocks"""
    config = AnthropicConfig()

    # Simulating actual Anthropic API response with tool search
    completion_response = {
        "content": [
            {
                "type": "text",
                "text": "I'll search for weather-related tools that can help you.",
            },
            {
                "type": "server_tool_use",
                "id": "srvtoolu_015i6aVA2niwzv4RG4DtnxDJ",
                "name": "tool_search_tool_regex",
                "input": {"pattern": "weather", "limit": 5},
                "caller": {"type": "direct"},
            },
            {
                "type": "tool_search_tool_result",
                "tool_use_id": "srvtoolu_015i6aVA2niwzv4RG4DtnxDJ",
                "content": {
                    "type": "tool_search_tool_search_result",
                    "tool_references": [{"type": "tool_reference", "tool_name": "get_weather"}],
                },
            },
            {"type": "text", "text": "Great! I found a weather tool."},
            {
                "type": "tool_use",
                "id": "toolu_01CrCNx4ntSaeeV9iArT4JfQ",
                "name": "get_weather",
                "input": {"location": "San Francisco"},
            },
        ],
        "usage": {
            "input_tokens": 1639,
            "output_tokens": 170,
            "server_tool_use": {"web_search_requests": 0},
        },
    }

    # Extract content
    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify text extraction (should concatenate both text blocks)
    assert "I'll search for weather-related tools" in text
    assert "Great! I found a weather tool" in text

    # Verify tool calls (should have both server_tool_use and tool_use)
    assert len(tool_calls) == 2
    assert tool_calls[0]["function"]["name"] == "tool_search_tool_regex"
    assert tool_calls[1]["function"]["name"] == "get_weather"

    # Verify web_search_results is None (this response has tool_search, not web_search)
    assert web_search_results is None

    # Verify usage calculation counts tool_search_requests from content
    usage = config.calculate_usage(
        usage_object=completion_response["usage"],
        reasoning_content=None,
        completion_response=completion_response,
    )

    assert usage.server_tool_use is not None
    assert usage.server_tool_use.web_search_requests == 0
    assert usage.server_tool_use.tool_search_requests == 1  # Counted from server_tool_use blocks


_CODE_RUN_CONTAINER: Final = {"id": "container_01", "expires_at": "2026-12-16T06:00:00Z"}
_PARIS_CODE_CALL: Final = {
    "id": "srvtoolu_01Code",
    "type": "function",
    "function": {"name": "code_execution", "arguments": json.dumps({"code": "print(get_weather('Paris'))"})},
}
_PARIS_TOOL_CALL: Final = {
    "id": "toolu_01Paris",
    "type": "function",
    "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})},
    "caller": {"type": "code_execution_20260120", "tool_id": "srvtoolu_01Code"},
}
_PARIS_CODE_RESULT: Final = {
    "type": "code_execution_tool_result",
    "tool_use_id": "srvtoolu_01Code",
    "content": {"type": "code_execution_result", "stdout": "sunny\n", "stderr": "", "return_code": 0, "content": []},
}


def _paris_code_run_turn(server_tool_calls: list[dict]) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [_PARIS_TOOL_CALL],
        "provider_specific_fields": {"server_tool_calls": server_tool_calls, "container": _CODE_RUN_CONTAINER},
    }


_PARIS_TOOL_ANSWER: Final = {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"}
_WAITING_CODE_RUN: Final = (
    {"role": "user", "content": "What is the weather in Paris?"},
    _paris_code_run_turn([_PARIS_CODE_CALL]),
    _PARIS_TOOL_ANSWER,
)


@pytest.mark.parametrize(
    ("messages", "optional_params", "expected_container"),
    [
        pytest.param(_WAITING_CODE_RUN, {}, "container_01", id="code_run_waiting_on_the_tool"),
        pytest.param(_WAITING_CODE_RUN, {"container": "container_02"}, "container_02", id="container_passed"),
        pytest.param(
            _WAITING_CODE_RUN,
            {"extra_body": {"container": "container_02"}},
            "container_02",
            id="container_in_extra_body",
        ),
        pytest.param(
            (
                *_WAITING_CODE_RUN,
                {
                    "role": "assistant",
                    "content": "Paris is sunny.",
                    "provider_specific_fields": {
                        "tool_results": [_PARIS_CODE_RESULT],
                        "container": _CODE_RUN_CONTAINER,
                    },
                },
                {"role": "user", "content": "Thanks. And tomorrow?"},
            ),
            {},
            None,
            id="code_run_finished",
        ),
        pytest.param(
            (
                {"role": "user", "content": "What is the weather in Paris?"},
                _paris_code_run_turn([]),
                _PARIS_TOOL_ANSWER,
            ),
            {},
            None,
            id="code_run_not_in_request",
        ),
    ],
)
def test_transform_request_sends_the_replayed_container_only_while_a_code_run_waits_on_a_tool(
    messages: tuple[dict, ...], optional_params: dict, expected_container: str | None
) -> None:
    result: Final = AnthropicConfig().transform_request(
        model="claude-sonnet-5-5",
        messages=list(messages),
        optional_params={"tools": [{"type": "code_execution_20260120", "name": "code_execution"}], **optional_params},
        litellm_params={},
        headers={},
    )

    assert result.get("container") == expected_container


def test_allowed_callers_field_preservation():
    """Test that allowed_callers field is preserved during tool transformation."""
    config = AnthropicConfig()

    # Test with top-level allowed_callers
    tool_with_allowed_callers = {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "Execute a SQL query",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
        "allowed_callers": ["code_execution_20250825"],
    }

    transformed_tool, _ = config.map_tool_helper(tool_with_allowed_callers)
    assert transformed_tool is not None
    assert "allowed_callers" in transformed_tool
    assert transformed_tool["allowed_callers"] == ["code_execution_20250825"]


def test_programmatic_tool_calling_beta_header():
    """Test that beta header is automatically added when programmatic tool calling is detected."""
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    model_info = AnthropicModelInfo()

    # Test detection with allowed_callers
    tools = [
        {"type": "code_execution_20250825", "name": "code_execution"},
        {
            "type": "function",
            "function": {
                "name": "query_database",
                "description": "Execute a SQL query",
                "parameters": {"type": "object", "properties": {}},
            },
            "allowed_callers": ["code_execution_20250825"],
        },
    ]

    is_programmatic = model_info.is_programmatic_tool_calling_used(tools)
    assert is_programmatic is True

    # Test header generation
    headers = model_info.get_anthropic_headers(api_key="test-key", programmatic_tool_calling_used=True)

    assert "anthropic-beta" in headers
    assert "advanced-tool-use-2025-11-20" in headers["anthropic-beta"]


def test_caller_field_in_response():
    """Test that caller field is correctly parsed from tool_use blocks."""
    config = AnthropicConfig()

    # Mock response with programmatic tool call
    completion_response = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "I'll query the database."},
            {
                "type": "tool_use",
                "id": "toolu_123",
                "name": "query_database",
                "input": {"sql": "SELECT * FROM users"},
                "caller": {
                    "type": "code_execution_20250825",
                    "tool_id": "srvtoolu_abc",
                },
            },
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }

    (
        text,
        citations,
        thinking,
        reasoning,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    assert len(tool_calls) == 1
    assert tool_calls[0]["id"] == "toolu_123"
    assert tool_calls[0]["function"]["name"] == "query_database"
    assert "caller" in tool_calls[0]
    assert tool_calls[0]["caller"]["type"] == "code_execution_20250825"
    assert tool_calls[0]["caller"]["tool_id"] == "srvtoolu_abc"
    assert web_search_results is None


def test_code_execution_20250825_tool_type():
    """Test that code_execution_20250825 tool type is handled correctly."""
    config = AnthropicConfig()

    tool = {"type": "code_execution_20250825", "name": "code_execution"}

    transformed_tool, _ = config.map_tool_helper(tool)
    assert transformed_tool is not None
    assert transformed_tool["type"] == "code_execution_20250825"
    assert transformed_tool["name"] == "code_execution"


def test_allowed_callers_in_function_field():
    """Test that allowed_callers in function field is also preserved."""
    config = AnthropicConfig()

    # Test with function.allowed_callers
    tool = {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "Execute a SQL query",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
            "allowed_callers": ["code_execution_20250825"],
        },
    }

    transformed_tool, _ = config.map_tool_helper(tool)
    assert transformed_tool is not None
    assert "allowed_callers" in transformed_tool
    assert transformed_tool["allowed_callers"] == ["code_execution_20250825"]


def test_input_examples_field_preservation():
    """Test that input_examples field is preserved during tool transformation."""
    config = AnthropicConfig()

    # Test with top-level input_examples
    tool_with_examples = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["location"],
            },
        },
        "input_examples": [
            {"location": "San Francisco, CA", "unit": "fahrenheit"},
            {"location": "Tokyo, Japan", "unit": "celsius"},
        ],
    }

    transformed_tool, _ = config.map_tool_helper(tool_with_examples)
    assert transformed_tool is not None
    assert "input_examples" in transformed_tool
    assert len(transformed_tool["input_examples"]) == 2
    assert transformed_tool["input_examples"][0]["location"] == "San Francisco, CA"


def test_input_examples_beta_header():
    """Test that beta header is automatically added when input_examples is detected."""
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    model_info = AnthropicModelInfo()

    # Test detection with input_examples
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather information",
                "parameters": {"type": "object", "properties": {}},
            },
            "input_examples": [{"location": "San Francisco, CA"}],
        }
    ]

    is_examples_used = model_info.is_input_examples_used(tools)
    assert is_examples_used is True

    # Test header generation
    headers = model_info.get_anthropic_headers(api_key="test-key", input_examples_used=True)

    assert "anthropic-beta" in headers
    assert "advanced-tool-use-2025-11-20" in headers["anthropic-beta"]


def test_input_examples_in_function_field():
    """Test that input_examples in function field is also preserved."""
    config = AnthropicConfig()

    # Test with function.input_examples
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather information",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
            "input_examples": [
                {"location": "Paris, France"},
                {"location": "London, UK"},
            ],
        },
    }

    transformed_tool, _ = config.map_tool_helper(tool)
    assert transformed_tool is not None
    assert "input_examples" in transformed_tool
    assert len(transformed_tool["input_examples"]) == 2


def test_input_examples_with_other_features():
    """Test that input_examples works alongside other tool features."""
    config = AnthropicConfig()

    # Tool with input_examples, defer_loading, and allowed_callers
    tool = {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "Execute a SQL query",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string"}},
                "required": ["sql"],
            },
        },
        "input_examples": [{"sql": "SELECT * FROM users WHERE id = 1"}],
        "defer_loading": True,
        "allowed_callers": ["code_execution_20250825"],
    }

    transformed_tool, _ = config.map_tool_helper(tool)
    assert transformed_tool is not None
    assert "input_examples" in transformed_tool
    assert "defer_loading" in transformed_tool
    assert "allowed_callers" in transformed_tool
    assert transformed_tool["defer_loading"] is True
    assert transformed_tool["allowed_callers"] == ["code_execution_20250825"]


def test_input_examples_empty_list_not_added():
    """Test that empty input_examples list is not added to transformed tool."""
    config = AnthropicConfig()

    # Tool with empty input_examples
    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather information",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
        "input_examples": [],
    }

    transformed_tool, _ = config.map_tool_helper(tool)
    assert transformed_tool is not None
    # Empty list should not be added
    assert "input_examples" not in transformed_tool or len(transformed_tool.get("input_examples", [])) == 0


# ============ Effort Parameter Tests ============


@pytest.mark.parametrize(
    ("model", "sent_thinking"),
    [
        pytest.param("claude-sonnet-5-5", {"type": "between_tools"}, id="between_tools"),
        pytest.param("claude-haiku-5-5", {"type": "disabled"}, id="disabled"),
    ],
)
@pytest.mark.parametrize("modify_params", [False, True])
def test_none_thinking_mode_survives_tool_results_without_thinking_blocks(
    monkeypatch: pytest.MonkeyPatch, modify_params: bool, model: str, sent_thinking: dict[str, str]
) -> None:
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    config: Final = AnthropicConfig()
    optional_params: Final = config.map_openai_params({"reasoning_effort": "none"}, {}, model, False)
    result: Final = config.transform_request(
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
    assert result["thinking"] == sent_thinking
    assert "output_config" not in result


def test_effort_output_config_preservation():
    """Test that output_config with effort is preserved in transformation."""
    config = AnthropicConfig()

    messages = [{"role": "user", "content": "Analyze this code"}]
    optional_params = {"output_config": {"effort": "medium"}}

    result = config.transform_request(
        model="claude-opus-4-5-20251101",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "output_config" in result
    assert result["output_config"]["effort"] == "medium"


def test_output_config_format_preservation_and_beta_header():
    """Test that output_config.format is preserved and treated as structured output."""
    config = AnthropicConfig()
    output_format = {
        "type": "json_schema",
        "schema": {"type": "object", "properties": {"answer": {"type": "string"}}},
    }
    optional_params = {"output_config": {"format": output_format, "effort": "xhigh"}}

    result = config.transform_request(
        model="claude-opus-4-7",
        messages=[{"role": "user", "content": "Test"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )
    headers = config.update_headers_with_optional_anthropic_beta({}, optional_params)

    assert result["output_config"]["format"] == output_format
    assert result["output_config"]["effort"] == "xhigh"
    assert "structured-outputs-2025-11-13" in headers["anthropic-beta"]


def test_effort_beta_header_injection():
    """Test that effort beta header is automatically added when output_config is detected."""
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    model_info = AnthropicModelInfo()

    # Test with effort parameter
    optional_params = {"output_config": {"effort": "low"}}

    effort_used = model_info.is_effort_used(optional_params=optional_params, custom_llm_provider="anthropic")
    assert effort_used is True

    headers = model_info.get_anthropic_headers(api_key="test-key", effort_used=effort_used)

    assert "anthropic-beta" in headers
    assert "effort-2025-11-24" in headers["anthropic-beta"]


def test_effort_validation():
    """Test that only valid effort values are accepted."""
    config = AnthropicConfig()

    messages = [{"role": "user", "content": "Test"}]

    # Valid values should work (xhigh is Opus 4.7+ only, not 4.5)
    for effort in ["high", "medium", "low"]:
        optional_params = {"output_config": {"effort": effort}}
        result = config.transform_request(
            model="claude-opus-4-5-20251101",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )
        assert result["output_config"]["effort"] == effort

    optional_params = {"output_config": {"effort": "invalid"}}

    with pytest.raises(litellm.exceptions.BadRequestError, match="Invalid effort value"):
        config.transform_request(
            model="claude-opus-4-5-20251101",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )


def test_effort_with_claude_opus_45():
    """Test effort parameter works with Claude Opus 4.5 model."""
    config = AnthropicConfig()

    messages = [{"role": "user", "content": "Complex analysis task"}]
    optional_params = {"output_config": {"effort": "high"}}

    result = config.transform_request(
        model="claude-opus-4-5-20251101",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "output_config" in result
    assert result["output_config"]["effort"] == "high"
    assert result["model"] == "claude-opus-4-5-20251101"


def test_effort_validation_with_opus_46():
    """Test that all four effort levels are accepted for Claude Opus 4.6."""
    config = AnthropicConfig()

    messages = [{"role": "user", "content": "Test"}]

    for effort in ["high", "medium", "low", "max"]:
        optional_params = {"output_config": {"effort": effort}}
        result = config.transform_request(
            model="claude-opus-4-6-20260205",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )
        assert result["output_config"]["effort"] == effort


def test_max_effort_rejected_for_opus_45():
    """Test that effort='max' is rejected when using Claude Opus 4.5."""
    config = AnthropicConfig()

    messages = [{"role": "user", "content": "Test"}]

    optional_params = {"output_config": {"effort": "max"}}

    with pytest.raises(
        litellm.exceptions.BadRequestError,
        match="effort='max' is not supported by this model",
    ):
        config.transform_request(
            model="claude-opus-4-5-20251101",
            messages=messages,
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )


def test_effort_with_other_features():
    """Test effort works alongside other features (thinking, tools)."""
    config = AnthropicConfig()

    messages = [{"role": "user", "content": "Use tools efficiently"}]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_data",
                "description": "Get data",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    optional_params = {
        "output_config": {"effort": "low"},
        "tools": tools,
        "thinking": {"type": "enabled", "budget_tokens": 1000},
    }

    result = config.transform_request(
        model="claude-opus-4-5-20251101",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    # Verify all features are present
    assert "output_config" in result
    assert result["output_config"]["effort"] == "low"
    assert "tools" in result
    assert len(result["tools"]) > 0
    assert "thinking" in result


_OBJECT_OUTPUT_FORMAT: Final = {"type": "json_schema", "schema": {"type": "object", "properties": {}}}


@pytest.mark.parametrize(
    ("output_format", "request_drop_params", "global_drop_params", "forwarded"),
    [
        pytest.param("json", True, False, False, id="string_dropped_under_request_drop_params"),
        pytest.param("json", None, True, False, id="string_dropped_under_global_drop_params"),
        pytest.param("json", None, False, True, id="string_forwarded_without_drop_params"),
        pytest.param(_OBJECT_OUTPUT_FORMAT, True, False, True, id="object_kept_under_drop_params"),
    ],
)
def test_anthropic_chat_drops_only_a_non_object_output_format_and_only_under_drop_params(
    output_format: object,
    request_drop_params: bool | None,
    global_drop_params: bool,
    forwarded: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)

    result = AnthropicConfig().transform_request(
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_format": output_format},
        litellm_params={"drop_params": request_drop_params},
        headers={},
    )

    assert result.get("output_format") == (output_format if forwarded else None)


_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
}
_NAMED_WEATHER_TOOL: Final = {"type": "function", "function": {"name": "get_weather"}}
_REJECTED_WITH_THINKING: Final = ("temperature", "top_p", "top_k", "tool_choice")
_SENT_WITH_THINKING: Final = (*_REJECTED_WITH_THINKING, "thinking")
_MANUAL_THINKING: Final = {"type": "enabled", "budget_tokens": 1024}


def _anthropic_chat_request_fields(
    model: str, openai_params: dict[str, object], drop_params: bool, fields: Sequence[str]
) -> dict[str, object]:
    config: Final = AnthropicConfig()
    request: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={
            **config.map_openai_params(
                non_default_params={key: value for key, value in openai_params.items() if key != "top_k"},
                optional_params={},
                model=model,
                drop_params=drop_params,
            ),
            **{key: value for key, value in openai_params.items() if key == "top_k"},
        },
        litellm_params={"drop_params": drop_params},
        headers={},
    )
    return {field: request[field] for field in fields if field in request}


@pytest.mark.parametrize(
    ("model", "thinking_params", "rejected_params", "sent"),
    [
        pytest.param(
            "claude-haiku-4-5",
            {"reasoning_effort": "low"},
            {"temperature": 0.2},
            {"thinking": _MANUAL_THINKING},
            id="temperature",
        ),
        pytest.param(
            "claude-haiku-4-5", {"reasoning_effort": "low"}, {"top_p": 0.5}, {"thinking": _MANUAL_THINKING}, id="top_p"
        ),
        pytest.param(
            "claude-haiku-4-5", {"reasoning_effort": "low"}, {"top_k": 5}, {"thinking": _MANUAL_THINKING}, id="top_k"
        ),
        pytest.param(
            "claude-haiku-4-5",
            {"reasoning_effort": "low"},
            {"tools": [_WEATHER_TOOL], "tool_choice": "required"},
            {"tool_choice": {"type": "auto"}, "thinking": _MANUAL_THINKING},
            id="required_tool_choice",
        ),
        pytest.param(
            "claude-haiku-4-5",
            {"thinking": _MANUAL_THINKING},
            {"tools": [_WEATHER_TOOL], "tool_choice": _NAMED_WEATHER_TOOL, "parallel_tool_calls": False},
            {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}, "thinking": _MANUAL_THINKING},
            id="named_tool_choice_keeps_parallel_flag",
        ),
        pytest.param(
            "claude-sonnet-4-6",
            {"reasoning_effort": "low"},
            {"temperature": 0.2, "top_p": 0.5, "top_k": 5, "tools": [_WEATHER_TOOL], "tool_choice": "required"},
            {"tool_choice": {"type": "any"}, "thinking": {"type": "adaptive", "display": "summarized"}},
            id="adaptive_thinking_keeps_forced_tool_choice",
        ),
        pytest.param(
            "claude-haiku-4-5",
            {"reasoning_effort": "low"},
            {"temperature": 1, "top_p": 0.95, "tools": [_WEATHER_TOOL], "tool_choice": "auto"},
            {"temperature": 1, "top_p": 0.95, "tool_choice": {"type": "auto"}, "thinking": _MANUAL_THINKING},
            id="accepted_values_kept",
        ),
        pytest.param(
            "claude-haiku-4-5",
            {},
            {"temperature": 0.2, "top_p": 0.5, "top_k": 5, "tools": [_WEATHER_TOOL], "tool_choice": "required"},
            {"temperature": 0.2, "top_p": 0.5, "top_k": 5, "tool_choice": {"type": "any"}},
            id="kept_without_thinking",
        ),
    ],
)
def test_anthropic_chat_drop_params_drops_the_params_anthropic_rejects_with_thinking(
    model: str,
    thinking_params: dict[str, object],
    rejected_params: dict[str, object],
    sent: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "drop_params", False)

    assert (
        _anthropic_chat_request_fields(
            model, {**thinking_params, **rejected_params}, drop_params=True, fields=_SENT_WITH_THINKING
        )
        == sent
    )


_EXTRA_BODY_THINKING_REQUEST: Final = {
    "max_tokens": 2048,
    "temperature": 0.2,
    "top_k": 5,
    "tool_choice": {"type": "any"},
}


@pytest.mark.parametrize(
    ("request_body", "extra_body", "drop_params", "sent"),
    [
        pytest.param(
            {"thinking": _MANUAL_THINKING, "max_tokens": 2048},
            {"temperature": 0.2, "top_k": 5, "tool_choice": {"type": "any"}, "metadata": {"user_id": "u1"}},
            True,
            {
                "thinking": _MANUAL_THINKING,
                "max_tokens": 2048,
                "tool_choice": {"type": "auto"},
                "metadata": {"user_id": "u1"},
            },
            id="rejected_params_in_extra_body",
        ),
        pytest.param(
            _EXTRA_BODY_THINKING_REQUEST,
            {"thinking": _MANUAL_THINKING},
            True,
            {"max_tokens": 2048, "tool_choice": {"type": "auto"}, "thinking": _MANUAL_THINKING},
            id="thinking_in_extra_body",
        ),
        pytest.param(
            _EXTRA_BODY_THINKING_REQUEST,
            {"thinking": _MANUAL_THINKING},
            False,
            {**_EXTRA_BODY_THINKING_REQUEST, "thinking": _MANUAL_THINKING},
            id="without_drop_params",
        ),
    ],
)
def test_anthropic_chat_extra_body_cannot_add_the_params_anthropic_rejects_with_thinking(
    request_body: dict[str, object],
    extra_body: dict[str, object],
    drop_params: bool,
    sent: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "drop_params", False)

    assert (
        AnthropicConfig().merge_extra_body(
            extra_body=extra_body,
            request=request_body,
            model="claude-haiku-4-5",
            litellm_params={"drop_params": drop_params},
        )
        == sent
    )


def test_anthropic_chat_forwards_the_params_anthropic_rejects_with_thinking_without_drop_params(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "drop_params", False)

    assert _anthropic_chat_request_fields(
        "claude-haiku-4-5",
        {
            "reasoning_effort": "low",
            "temperature": 0.2,
            "top_p": 0.5,
            "top_k": 5,
            "tools": [_WEATHER_TOOL],
            "tool_choice": "required",
        },
        drop_params=False,
        fields=_REJECTED_WITH_THINKING,
    ) == {"temperature": 0.2, "top_p": 0.5, "top_k": 5, "tool_choice": {"type": "any"}}


@pytest.mark.parametrize(
    ("output_config", "sent"),
    [
        pytest.param({"effort": "low"}, None, id="effort_dropped"),
        pytest.param(
            {"effort": "low", "format": _OBJECT_OUTPUT_FORMAT}, {"format": _OBJECT_OUTPUT_FORMAT}, id="format_kept"
        ),
    ],
)
def test_anthropic_chat_request_drop_params_drops_an_effort_the_model_lacks(
    output_config: dict[str, object], sent: dict[str, object] | None, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = AnthropicConfig().transform_request(
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": output_config},
        litellm_params={"drop_params": True},
        headers={},
    )

    assert result.get("output_config") == sent


@pytest.mark.parametrize(
    ("output_config", "sent"),
    [
        pytest.param({"effort": "xhigh"}, None, id="effort_dropped"),
        pytest.param(
            {"effort": "xhigh", "format": _OBJECT_OUTPUT_FORMAT}, {"format": _OBJECT_OUTPUT_FORMAT}, id="format_kept"
        ),
    ],
)
def test_anthropic_chat_request_drop_params_drops_an_effort_level_the_model_lacks(
    output_config: dict[str, object], sent: dict[str, object] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = AnthropicConfig().transform_request(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": output_config},
        litellm_params={"drop_params": True},
        headers={},
    )

    assert result.get("output_config") == sent


@pytest.mark.parametrize(
    ("global_drop_params", "litellm_params", "effort", "sent"),
    [
        pytest.param(False, {"drop_params": True}, "high", {"effort": "high"}, id="call_drop_params_keeps_effort"),
        pytest.param(True, {}, "high", None, id="global_drop_params_drops_effort"),
        pytest.param(True, {}, "xhigh", None, id="global_drop_params_drops_level"),
    ],
)
def test_anthropic_chat_request_drop_params_on_an_unmapped_model_name(
    global_drop_params: bool,
    litellm_params: dict[str, object],
    effort: str,
    sent: dict[str, object] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)

    result: Final = AnthropicConfig().transform_request(
        model="claude-sonnet-4-6-prod",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": effort}},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") == sent


def _claude_model_with_xhigh() -> str:
    return next(
        name
        for name, row in litellm.model_cost.items()
        if name.startswith("claude-") and row.get("supports_xhigh_reasoning_effort") is True
    )


def test_anthropic_chat_request_call_drop_params_keeps_the_level_error_on_an_unmapped_model_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.BadRequestError, match="effort='xhigh' is not supported"):
        AnthropicConfig().transform_request(
            model="claude-sonnet-4-6-prod",
            messages=[{"role": "user", "content": "Hello"}],
            optional_params={"output_config": {"effort": "xhigh"}},
            litellm_params={"drop_params": True},
            headers={},
        )


@pytest.mark.parametrize(
    ("base_model", "output_config", "sent"),
    [
        pytest.param("claude-haiku-4-5", {"effort": "low"}, None, id="effort_dropped"),
        pytest.param("claude-sonnet-4-6", {"effort": "low"}, {"effort": "low"}, id="effort_kept"),
        pytest.param("claude-house-alias", {"effort": "low"}, {"effort": "low"}, id="unmapped_base_model_ignored"),
        pytest.param(
            "anthropic/claude-sonnet-4-6",
            {"effort": "xhigh", "format": _OBJECT_OUTPUT_FORMAT},
            {"format": _OBJECT_OUTPUT_FORMAT},
            id="level_dropped",
        ),
    ],
)
def test_anthropic_chat_request_drop_params_reads_the_deployment_base_model(
    base_model: str,
    output_config: dict[str, object],
    sent: dict[str, object] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = AnthropicConfig().transform_request(
        model="house-model",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": output_config},
        litellm_params={"drop_params": True, "base_model": base_model},
        headers={},
    )

    assert result.get("output_config") == sent


def test_anthropic_chat_request_drop_params_keeps_a_level_the_deployment_base_model_supports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = AnthropicConfig().transform_request(
        model="house-model",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "xhigh"}},
        litellm_params={"drop_params": True, "base_model": _claude_model_with_xhigh()},
        headers={},
    )

    assert result.get("output_config") == {"effort": "xhigh"}


@pytest.mark.parametrize(
    ("base_model", "effort", "sent"),
    [
        pytest.param("claude-sonnet-4-6", "high", {"effort": "high"}, id="effort_kept"),
        pytest.param("claude-haiku-4-5", "low", None, id="effort_dropped"),
    ],
)
def test_anthropic_chat_request_global_drop_params_reads_the_deployment_base_model(
    base_model: str, effort: str, sent: dict[str, object] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)

    result: Final = AnthropicConfig().transform_request(
        model="house-model",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": effort}},
        litellm_params={"base_model": base_model},
        headers={},
    )

    assert result.get("output_config") == sent


@pytest.mark.parametrize(
    ("litellm_params", "sent"),
    [
        pytest.param(
            {"drop_params": True, "base_model": "claude-sonnet-4-6"}, {"effort": "low"}, id="base_model_decides"
        ),
        pytest.param({"drop_params": True}, None, id="registered_entry_decides"),
    ],
)
def test_anthropic_chat_request_drop_params_on_a_registered_model_name_prefers_the_deployment_base_model(
    litellm_params: dict[str, object], sent: dict[str, object] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setitem(
        litellm.model_cost,
        "claude-house-opus",
        {
            "input_cost_per_token": 1e-06,
            "output_cost_per_token": 2e-06,
            "litellm_provider": "anthropic",
            "mode": "chat",
        },
    )

    result: Final = AnthropicConfig().transform_request(
        model="claude-house-opus",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "low"}},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") == sent


def test_anthropic_chat_request_without_drop_params_allows_a_level_the_deployment_base_model_supports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = AnthropicConfig().transform_request(
        model="house-model",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "xhigh"}},
        litellm_params={"base_model": _claude_model_with_xhigh()},
        headers={},
    )

    assert result.get("output_config") == {"effort": "xhigh"}


def test_anthropic_chat_request_without_drop_params_rejects_a_level_the_deployment_base_model_lacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.BadRequestError, match="effort='xhigh' is not supported"):
        AnthropicConfig().transform_request(
            model="house-model",
            messages=[{"role": "user", "content": "Hello"}],
            optional_params={"output_config": {"effort": "xhigh"}},
            litellm_params={"base_model": "claude-sonnet-4-6"},
            headers={},
        )


@pytest.mark.parametrize(
    ("litellm_params", "effort"),
    [
        pytest.param({"drop_params": True, "base_model": "claude-haiku-4-5"}, "low", id="drop_params"),
        pytest.param({"base_model": "claude-sonnet-4-6"}, "xhigh", id="no_drop_params"),
    ],
)
def test_anthropic_chat_request_on_a_mapped_model_name_ignores_the_deployment_base_model(
    litellm_params: dict[str, object], effort: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = AnthropicConfig().transform_request(
        model=_claude_model_with_xhigh(),
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": effort}},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") == {"effort": effort}


def _install_cost_map_with(rows: Mapping[str, object]) -> None:
    document: Final = GetModelCostMap.load_local_model_cost_map()
    xhigh_row: Final = next(
        row
        for name, row in document.items()
        if name.startswith("claude-") and isinstance(row, dict) and row.get("supports_xhigh_reasoning_effort") is True
    )
    installed: Final = {**document, **{name: {**xhigh_row, **overrides} for name, overrides in rows.items()}}
    assert isinstance(install_model_cost_map(json.dumps(installed).encode()), ModelCostMapReloaded)


@pytest.mark.parametrize(
    ("config", "catalog_key", "provider"),
    [
        pytest.param(AnthropicConfig(), "claude-remote-opus", "anthropic", id="anthropic"),
        pytest.param(AzureAnthropicConfig(), "azure_ai/claude-remote-opus", "azure_ai", id="azure_ai_provider_key"),
    ],
)
@pytest.mark.parametrize(
    ("litellm_params", "effort"),
    [
        pytest.param({"drop_params": True, "base_model": "claude-haiku-4-5"}, "low", id="drop_params"),
        pytest.param({"base_model": "claude-sonnet-4-6"}, "xhigh", id="no_drop_params"),
    ],
)
def test_anthropic_chat_request_on_a_model_the_loaded_cost_map_lists_ignores_the_deployment_base_model(
    config: AnthropicConfig,
    catalog_key: str,
    provider: str,
    litellm_params: dict[str, object],
    effort: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
    _install_cost_map_with({catalog_key: {"litellm_provider": provider}})

    result: Final = config.transform_request(
        model="claude-remote-opus",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": effort}},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") == {"effort": effort}


_PRICES_ONLY_ROW: Final = {
    "input_cost_per_token": 1e-06,
    "output_cost_per_token": 2e-06,
    "litellm_provider": "anthropic",
    "mode": "chat",
}
_EFFORT_TEST_FORMAT: Final = {"type": "json_schema", "schema": {"type": "object", "properties": {}}}


@pytest.mark.parametrize(
    ("model", "row"),
    [
        pytest.param(
            "claude-house-flagged",
            {**_PRICES_ONLY_ROW, "supports_output_config": True, "supports_xhigh_reasoning_effort": True},
            id="own_row_flags",
        ),
        pytest.param("claude-qa-5", _PRICES_ONLY_ROW, id="built_in_name_rule"),
    ],
)
@pytest.mark.parametrize(
    "litellm_params",
    [
        pytest.param({"base_model": "claude-sonnet-4-6"}, id="no_drop_params"),
        pytest.param({"drop_params": True, "base_model": "claude-sonnet-4-6"}, id="drop_params"),
    ],
)
def test_anthropic_chat_request_keeps_an_effort_level_the_name_supports_over_a_narrower_base_model(
    model: str, row: dict[str, object], litellm_params: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    litellm.register_model({model: row})

    result: Final = AnthropicConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "xhigh"}},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") == {"effort": "xhigh"}


@pytest.mark.parametrize(
    ("model", "litellm_params"),
    [
        pytest.param("deepseek-chat", {"drop_params": True}, id="name_listed_for_another_provider"),
        pytest.param("glm-latest", {"drop_params": True}, id="alias_listed_for_another_provider"),
        pytest.param("kimi-latest", {"drop_params": True}, id="second_alias_listed_for_another_provider"),
        pytest.param(
            "house-alias", {"drop_params": True, "base_model": "deepseek-chat"}, id="base_model_listed_elsewhere"
        ),
        pytest.param(
            "house-alias",
            {"drop_params": True, "base_model": "kimi-latest"},
            id="base_model_is_an_alias_listed_elsewhere",
        ),
        pytest.param(
            "house-alias", {"drop_params": True, "base_model": "zai.glm-5"}, id="base_model_listed_for_bedrock"
        ),
    ],
)
@pytest.mark.parametrize(
    ("output_config", "expected"),
    [
        pytest.param({"effort": "low"}, {"effort": "low"}, id="accepted_level_is_sent"),
        pytest.param(
            {"effort": "low", "format": _EFFORT_TEST_FORMAT},
            {"effort": "low", "format": _EFFORT_TEST_FORMAT},
            id="accepted_level_is_sent_with_format",
        ),
        pytest.param({"effort": "xhigh"}, None, id="rejected_level_is_dropped"),
        pytest.param(
            {"effort": "xhigh", "format": _EFFORT_TEST_FORMAT},
            {"format": _EFFORT_TEST_FORMAT},
            id="rejected_level_is_dropped_keeping_format",
        ),
    ],
)
def test_anthropic_chat_request_drop_params_keeps_an_accepted_effort_on_a_name_listed_for_another_provider(
    model: str,
    litellm_params: dict[str, object],
    output_config: dict[str, object],
    expected: dict[str, object] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    result: Final = AnthropicConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": output_config},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") == expected


def test_anthropic_chat_request_global_drop_params_still_drops_effort_on_a_name_listed_for_another_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    result: Final = AnthropicConfig().transform_request(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "low"}},
        litellm_params={"drop_params": True},
        headers={},
    )

    assert "output_config" not in result


@pytest.mark.parametrize(
    ("registrations", "litellm_params"),
    [
        pytest.param(
            {"claude-house-noeffort": {**_PRICES_ONLY_ROW, "supports_output_config": False}},
            {"drop_params": True, "base_model": "claude-sonnet-4-6"},
            id="registered_bare_name",
        ),
        pytest.param(
            {"anthropic/claude-house-noeffort": {**_PRICES_ONLY_ROW, "supports_output_config": False}},
            {"drop_params": True, "base_model": "claude-sonnet-4-6"},
            id="registered_provider_name",
        ),
        pytest.param(
            {},
            {"drop_params": True, "base_model": "claude-sonnet-4-6", "model_info": {"supports_output_config": False}},
            id="deployment_model_info",
        ),
    ],
)
def test_anthropic_chat_request_drop_params_drops_an_effort_the_name_disables_despite_a_capable_base_model(
    registrations: dict[str, dict[str, object]], litellm_params: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    litellm.register_model(registrations)

    result: Final = AnthropicConfig().transform_request(
        model="claude-house-noeffort",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "low"}},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") is None


@pytest.mark.parametrize(
    ("model", "registrations"),
    [
        pytest.param("claude-house-4-6", {"claude-house-4-6": _PRICES_ONLY_ROW}, id="adaptive_name_rule"),
        pytest.param(
            "claude-house-adaptive",
            {"anthropic/claude-house-adaptive": {**_PRICES_ONLY_ROW, "supports_adaptive_thinking": True}},
            id="deployment_model_info_row",
        ),
    ],
)
@pytest.mark.parametrize(
    "litellm_params",
    [
        pytest.param({"base_model": "claude-opus-4-5"}, id="no_drop_params"),
        pytest.param({"drop_params": True, "base_model": "claude-opus-4-5"}, id="drop_params"),
    ],
)
def test_anthropic_chat_request_keeps_max_effort_on_an_adaptive_name_over_an_older_base_model(
    model: str,
    registrations: dict[str, dict[str, object]],
    litellm_params: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    litellm.register_model(registrations)

    result: Final = AnthropicConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "max"}},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") == {"effort": "max"}


@pytest.mark.parametrize(
    ("model_info", "effort"),
    [
        pytest.param({"supports_output_config": True}, "low", id="output_config"),
        pytest.param({"supports_output_config": True, "supports_xhigh_reasoning_effort": True}, "xhigh", id="xhigh"),
    ],
)
def test_anthropic_chat_request_drop_params_keeps_an_effort_the_deployment_model_info_enables(
    model_info: dict[str, object], effort: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = AnthropicConfig().transform_request(
        model="claude-house-enabled",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": effort}},
        litellm_params={"drop_params": True, "base_model": "claude-sonnet-4-6", "model_info": model_info},
        headers={},
    )

    assert result.get("output_config") == {"effort": effort}


@pytest.mark.parametrize(
    "litellm_params",
    [
        pytest.param({"model_info": {"supports_xhigh_reasoning_effort": False}}, id="no_drop_params"),
        pytest.param({"drop_params": True, "model_info": {"supports_xhigh_reasoning_effort": False}}, id="drop_params"),
    ],
)
def test_anthropic_chat_request_on_a_shipped_name_keeps_a_level_its_call_model_info_disables(
    litellm_params: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = AnthropicConfig().transform_request(
        model=_claude_model_with_xhigh(),
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "xhigh"}},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") == {"effort": "xhigh"}


@pytest.mark.parametrize(
    ("config", "model"),
    [
        pytest.param(AmazonAnthropicClaudeConfig(), "anthropic.claude-house-enabled", id="bedrock_invoke"),
        pytest.param(VertexAIAnthropicConfig(), "claude-house-enabled", id="vertex_ai"),
    ],
)
@pytest.mark.parametrize(
    "litellm_params",
    [
        pytest.param({"model_info": {"supports_output_config": True}}, id="flag_only"),
        pytest.param(
            {"base_model": "claude-sonnet-4-6", "model_info": {"supports_output_config": True}},
            id="flag_and_capable_base_model",
        ),
    ],
)
def test_provider_request_keeps_an_effort_the_deployment_model_info_enables(
    config: AnthropicConfig, model: str, litellm_params: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"max_tokens": 100, "output_config": {"effort": "low"}},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") == {"effort": "low"}


def test_anthropic_chat_request_global_drop_params_still_drops_effort_on_a_shipped_name_a_deployment_claims(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)

    result: Final = AnthropicConfig().transform_request(
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "low"}},
        litellm_params={"model_info": {"supports_output_config": True}},
        headers={},
    )

    assert result.get("output_config") is None


@pytest.mark.parametrize(
    ("config", "model"),
    [
        pytest.param(AmazonAnthropicClaudeConfig(), "anthropic.claude-haiku-4-5-20251001-v1:0", id="bedrock_invoke"),
        pytest.param(VertexAIAnthropicConfig(), "claude-haiku-4-5@20251001", id="vertex_ai"),
    ],
)
def test_provider_request_still_strips_effort_on_a_shipped_name_a_deployment_claims(
    config: AnthropicConfig, model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"max_tokens": 100, "output_config": {"effort": "low"}},
        litellm_params={"model_info": {"supports_output_config": True}},
        headers={},
    )

    assert "output_config" not in result


@pytest.mark.parametrize(
    "litellm_params",
    [
        pytest.param(
            {"model_info": {"supports_output_config": True, "supports_adaptive_thinking": True}}, id="no_drop_params"
        ),
        pytest.param(
            {"drop_params": True, "model_info": {"supports_output_config": True, "supports_adaptive_thinking": True}},
            id="drop_params",
        ),
    ],
)
def test_anthropic_chat_request_keeps_max_effort_a_custom_deployment_declares_adaptive(
    litellm_params: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = AnthropicConfig().transform_request(
        model="claude-house-declared-adaptive",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "max"}},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") == {"effort": "max"}


@pytest.mark.parametrize(
    "litellm_params",
    [
        pytest.param(
            {"base_model": "claude-opus-4-5", "model_info": {"supports_adaptive_thinking": True}}, id="no_drop_params"
        ),
        pytest.param(
            {"drop_params": True, "base_model": "claude-opus-4-5", "model_info": {"supports_adaptive_thinking": True}},
            id="drop_params",
        ),
    ],
)
def test_anthropic_chat_request_keeps_max_effort_a_deployment_declares_adaptive_over_an_older_base_model(
    litellm_params: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = AnthropicConfig().transform_request(
        model="claude-house-declared-adaptive-only",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "max"}},
        litellm_params=litellm_params,
        headers={},
    )

    assert result.get("output_config") == {"effort": "max"}


def test_vertex_anthropic_request_strips_an_effort_the_deployment_disables_despite_a_capable_base_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)

    result: Final = VertexAIAnthropicConfig().transform_request(
        model="claude-house-noeffort",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "low"}},
        litellm_params={"base_model": "claude-sonnet-4-6", "model_info": {"supports_output_config": False}},
        headers={},
    )

    assert "output_config" not in result


def test_anthropic_drop_params_strips_output_config_for_pre_4_5_models():
    """``drop_params=True`` strips unsupported ``output_config`` for pre-4.5 models."""
    config = AnthropicConfig()
    messages = [{"role": "user", "content": "Hello"}]

    original = litellm.drop_params
    litellm.drop_params = True
    try:
        result = config.transform_request(
            model="claude-3-haiku-20240307",
            messages=messages,
            optional_params={"output_config": {"effort": "low"}},
            litellm_params={},
            headers={},
        )
    finally:
        litellm.drop_params = original

    assert "output_config" not in result


def test_anthropic_drop_params_keeps_output_config_for_supporting_models():
    """``drop_params=True`` must not strip on models that support effort."""
    config = AnthropicConfig()
    messages = [{"role": "user", "content": "Hello"}]

    original = litellm.drop_params
    litellm.drop_params = True
    try:
        result = config.transform_request(
            model="claude-opus-4-7",
            messages=messages,
            optional_params={"output_config": {"effort": "high"}},
            litellm_params={},
            headers={},
        )
    finally:
        litellm.drop_params = original

    assert result.get("output_config") == {"effort": "high"}


def test_anthropic_drop_params_false_forwards_to_unsupported_model():
    """Default ``drop_params=False`` forwards ``output_config`` and lets the provider 400."""
    config = AnthropicConfig()
    messages = [{"role": "user", "content": "Hello"}]

    original = litellm.drop_params
    litellm.drop_params = False
    try:
        result = config.transform_request(
            model="claude-3-haiku-20240307",
            messages=messages,
            optional_params={"output_config": {"effort": "low"}},
            litellm_params={},
            headers={},
        )
    finally:
        litellm.drop_params = original

    assert result.get("output_config") == {"effort": "low"}


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-4-5-20251101",
        "claude-opus-4-6",
        "claude-opus-4-7",
        "claude-sonnet-4-6",
        "anthropic.claude-mythos-preview",
        "bedrock/anthropic.claude-mythos-preview",
    ],
)
def test_anthropic_model_supports_effort_param_recognizes_supporting_models(model):
    assert AnthropicConfig.model_supports_effort_param(model, "anthropic") is True


@pytest.mark.parametrize(
    "model",
    [
        "claude-3-haiku-20240307",
        "claude-3-5-sonnet-20241022",
        "claude-3-opus-20240229",
        "claude-sonnet-4-20250514",
    ],
)
def test_anthropic_model_supports_effort_param_rejects_non_supporting_models(model):
    assert AnthropicConfig.model_supports_effort_param(model, "anthropic") is False


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-4-6",
        "claude-opus-5-5",
        "claude-opus-4-6-20260205",
    ],
)
def test_anthropic_model_supports_speed_param_recognizes_supporting_models(model):
    assert AnthropicConfig._model_supports_speed_param(model) is True


@pytest.mark.parametrize(
    "model",
    [
        "claude-sonnet-4-6",
        "claude-fable-5",
        "claude-3-haiku-20240307",
        "vertex_ai/claude-opus-4-8",
        "azure_ai/claude-opus-4-8",
        "anthropic.claude-opus-4-8",
        # Anthropic removed Opus 4.7 fast mode on 2026-07-24 and answers 400 for `speed` on it
        # (code.claude.com/docs/en/fast-mode, platform.claude.com/docs/en/build-with-claude/fast-mode, read 2026-10-28)
        "claude-opus-4-7",
        "claude-opus-4-7-20260416",
        # Anthropic removed Opus 4.8 fast mode on 2026-11-30 and errors for `speed: "fast"` on it
        # (platform.claude.com/docs/en/release-notes/overview, read 2026-11-30)
        "claude-opus-4-8",
    ],
)
def test_anthropic_model_supports_speed_param_rejects_non_supporting_models(model):
    assert AnthropicConfig._model_supports_speed_param(model) is False


@pytest.mark.parametrize("custom_llm_provider", ["vertex_ai", "azure_ai", "bedrock"])
def test_anthropic_model_supports_speed_param_rejects_non_anthropic_providers(
    custom_llm_provider,
):
    """Fast mode is direct-Anthropic-only. Vertex/Azure/Bedrock strip their prefix
    before the shared transform runs, so the bare Opus id must still be rejected."""
    assert AnthropicConfig._model_supports_speed_param("claude-opus-5-5", custom_llm_provider) is False
    assert AnthropicConfig._model_supports_speed_param("claude-opus-5-5", "anthropic") is True


def test_vertex_anthropic_drops_speed_for_opus_with_drop_params(monkeypatch):
    """Regression: vertex_ai Opus must drop ``speed`` even though the prefix-stripped
    ``claude-opus-4-8`` maps to a fast-mode-capable direct-Anthropic entry."""
    from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import (
        VertexAIAnthropicConfig,
    )

    monkeypatch.setattr(litellm, "drop_params", True)
    result = VertexAIAnthropicConfig().transform_request(
        model="claude-opus-4-8",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"speed": "fast", "max_tokens": 1024},
        litellm_params={},
        headers={},
    )

    assert "speed" not in result


def test_vertex_anthropic_raises_on_speed_without_drop_params(monkeypatch):
    """Regression: vertex_ai Opus raises rather than forwarding an unsupported
    ``speed`` when neither global nor per-request drop_params is set."""
    from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import (
        VertexAIAnthropicConfig,
    )

    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params"):
        VertexAIAnthropicConfig().map_openai_params(
            non_default_params={"speed": "fast"},
            optional_params={},
            model="claude-opus-4-8",
            drop_params=False,
        )


def test_translate_system_message_skips_empty_string_content():
    """
    Test that translate_system_message skips system messages with empty string content.

    Fixes: Vertex AI Anthropic API error "messages: text content blocks must be non-empty"
    """
    config = AnthropicConfig()

    # Test empty string content - should not produce any anthropic system message content
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": "Hello"},
    ]

    result = config.translate_system_message(messages)

    # Empty system message should produce no anthropic content blocks
    assert len(result) == 0
    # System message must be removed from messages so it doesn't reach anthropic_messages_pt
    assert all(m["role"] != "system" for m in messages)


def test_translate_system_message_skips_empty_list_content():
    """
    Test that translate_system_message skips empty text blocks in list content.

    Fixes: Vertex AI Anthropic API error "messages: text content blocks must be non-empty"
    """
    config = AnthropicConfig()

    # Test list content with empty text block
    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": ""},
                {"type": "text", "text": "Valid content"},
                {"type": "text", "text": ""},
            ],
        },
        {"role": "user", "content": "Hello"},
    ]

    result = config.translate_system_message(messages)

    # Only non-empty text blocks should be included
    assert len(result) == 1
    assert result[0]["text"] == "Valid content"


@pytest.mark.parametrize(
    "system_content",
    [
        "   ",
        "\n\t",
        [{"type": "text", "text": "   "}],
        [{"type": "text", "text": " \n"}, {"type": "text", "text": "\t"}],
    ],
)
def test_transform_request_drops_whitespace_only_system_message(system_content: str | list[dict[str, str]]) -> None:
    request: Final = AnthropicConfig().transform_request(
        model="claude-haiku-4-5",
        messages=[{"role": "system", "content": system_content}, {"role": "user", "content": "Hello"}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert "system" not in request
    assert request["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]


def test_transform_request_keeps_only_non_whitespace_system_blocks() -> None:
    request: Final = AnthropicConfig().transform_request(
        model="claude-haiku-4-5",
        messages=[
            {"role": "system", "content": "  "},
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": " \n "},
                    {"type": "text", "text": "  Reply in French.  "},
                ],
            },
            {"role": "user", "content": "Hello"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert request["system"] == [{"type": "text", "text": "  Reply in French.  "}]


def test_transform_request_keeps_non_string_system_text_for_provider_validation() -> None:
    request: Final = AnthropicConfig().transform_request(
        model="claude-haiku-4-5",
        messages=[
            {"role": "system", "content": [{"type": "text", "text": 123}]},
            {"role": "user", "content": "Hello"},
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert request["system"] == [{"type": "text", "text": 123}]


def test_translate_system_message_preserves_valid_content():
    """
    Test that translate_system_message preserves valid system message content.
    """
    config = AnthropicConfig()

    # Test valid string content
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello"},
    ]

    result = config.translate_system_message(messages)

    assert len(result) == 1
    assert result[0]["type"] == "text"
    assert result[0]["text"] == "You are a helpful assistant."


def test_translate_system_message_preserves_cache_control():
    """
    Test that translate_system_message preserves cache_control on valid content.
    """
    config = AnthropicConfig()

    # Test list content with cache_control
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Cached content",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        },
        {"role": "user", "content": "Hello"},
    ]

    result = config.translate_system_message(messages)

    assert len(result) == 1
    assert result[0]["text"] == "Cached content"
    assert result[0]["cache_control"] == {"type": "ephemeral"}


# ============ Dynamic max_tokens Tests ============


def test_get_max_tokens_for_model_claude_35():
    """
    Test that get_max_tokens_for_model returns correct value for Claude 3.5 models.
    Claude 3.5 models have max_output_tokens of 8192.

    Fixes: https://github.com/BerriAI/litellm/issues/8835
    """
    config = AnthropicConfig()

    # Claude 3.5 Sonnet should return 8192
    with patch(
        "litellm.llms.anthropic.chat.transformation.get_max_tokens",
        return_value=8192,
    ):
        max_tokens = config.get_max_tokens_for_model("claude-3-5-sonnet-20241022")
        assert max_tokens == 8192


def test_get_max_tokens_for_model_unknown():
    """
    Test that get_max_tokens_for_model returns 128000 fallback for unknown models.
    """
    config = AnthropicConfig()

    # Unknown model should return 128000 as fallback
    max_tokens = config.get_max_tokens_for_model("unknown-model-xyz")
    assert max_tokens == 128000


def test_get_max_tokens_for_model_none():
    """
    Test that get_max_tokens_for_model returns 128000 fallback when model is None.
    """
    config = AnthropicConfig()

    # None model should return 128000 as fallback
    max_tokens = config.get_max_tokens_for_model(None)
    assert max_tokens == 128000


def test_get_config_with_model_uses_dynamic_max_tokens():
    """
    Test that get_config returns dynamic max_tokens based on model.

    Fixes: https://github.com/BerriAI/litellm/issues/8835
    """

    def _mock_get_max_tokens(model):
        """Return expected max_output_tokens for each model."""
        model_map = {
            "claude-3-sonnet-20240229": 4096,
            "claude-3-5-sonnet-20241022": 8192,
            "claude-3-7-sonnet-20250219": 64000,
        }
        result = model_map.get(model)
        if result is None:
            raise Exception(f"Model {model} not found")
        return result

    with patch(
        "litellm.llms.anthropic.chat.transformation.get_max_tokens",
        side_effect=_mock_get_max_tokens,
    ):
        # Claude 3 model should get 4096
        config_claude3 = AnthropicConfig.get_config(model="claude-3-sonnet-20240229")
        assert config_claude3["max_tokens"] == 4096

        # Claude 3.5 model should get 8192
        config_claude35 = AnthropicConfig.get_config(model="claude-3-5-sonnet-20241022")
        assert config_claude35["max_tokens"] == 8192

        # Claude 3.7 model should get 64000 (64K default, 128K requires beta header)
        config_claude37 = AnthropicConfig.get_config(model="claude-3-7-sonnet-20250219")
        assert config_claude37["max_tokens"] == 64000


def test_transform_request_uses_deployment_max_output_tokens_before_catalog() -> None:
    model: Final = "claude-sonnet-4-6"
    catalog_max_output_tokens: Final = litellm.get_model_info(model)["max_output_tokens"]
    config: Final = AnthropicConfig()

    configured: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        optional_params={},
        litellm_params={"model_info": {"max_output_tokens": 987}},
        headers={},
    )
    catalog_default: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        optional_params={},
        litellm_params={},
        headers={},
    )
    non_mapping_model_info: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        optional_params={},
        litellm_params={"model_info": "invalid"},
        headers={},
    )
    requested: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        optional_params={"max_tokens": 654},
        litellm_params={"model_info": {"max_output_tokens": 987}},
        headers={},
    )

    assert configured["max_tokens"] == 987
    assert catalog_default["max_tokens"] == catalog_max_output_tokens
    assert non_mapping_model_info["max_tokens"] == catalog_max_output_tokens
    assert requested["max_tokens"] == 654


@pytest.mark.parametrize(
    "config_class",
    (AnthropicConfig, AzureAnthropicConfig, BedrockClaudePlatformConfig),
    ids=("anthropic", "azure_ai", "bedrock_claude_platform"),
)
@pytest.mark.parametrize(
    ("cost_map_rows", "expected_max_tokens"),
    (
        pytest.param({"{provider}/claude-unit-test@20990101": 1234}, 1234, id="provider-row-fills-unmapped-id"),
        pytest.param(
            {"claude-unit-test": 4321, "{provider}/claude-unit-test@20990101": 1234},
            4321,
            id="unversioned-row-before-provider-row",
        ),
        pytest.param({}, DEFAULT_ANTHROPIC_CHAT_MAX_TOKENS, id="no-row-keeps-default"),
    ),
)
def test_default_max_tokens_reads_unversioned_and_provider_rows_on_every_route(
    monkeypatch: pytest.MonkeyPatch,
    config_class: type[AnthropicConfig],
    cost_map_rows: Mapping[str, int],
    expected_max_tokens: int,
) -> None:
    config: Final = config_class()
    for key, max_output_tokens in cost_map_rows.items():
        monkeypatch.setitem(
            litellm.model_cost,
            key.format(provider=config.custom_llm_provider),
            {"max_output_tokens": max_output_tokens},
        )

    result: Final = config.transform_request(
        model="claude-unit-test@20990101",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert result["max_tokens"] == expected_max_tokens


def test_get_config_without_model_uses_fallback():
    """
    Test that get_config without model parameter uses 128000 fallback.
    """
    config = AnthropicConfig.get_config()
    assert config["max_tokens"] == 128000


def test_get_config_does_not_leak_module_constants():
    """``get_config`` must not leak the reasoning-effort lookup table onto the wire."""
    cfg = AnthropicConfig.get_config(model="claude-opus-4-7")
    for forbidden in (
        "REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT",
        "_REASONING_EFFORT_TO_OUTPUT_CONFIG_EFFORT",
    ):
        assert forbidden not in cfg


@pytest.mark.parametrize(
    "model,level,expected",
    [
        ("claude-opus-4-7", "max", True),
        ("claude-opus-4-7", "xhigh", True),
        ("claude-opus-4-6", "max", True),
        ("claude-opus-4-6", "xhigh", False),
        ("claude-sonnet-4-6", "max", True),
        ("claude-sonnet-4-6", "xhigh", False),
        ("bedrock/invoke/us.anthropic.claude-opus-4-7", "max", True),
        ("bedrock/invoke/us.anthropic.claude-opus-4-7", "xhigh", True),
        ("bedrock/invoke/us.anthropic.claude-opus-4-6-v1", "max", True),
        ("bedrock/invoke/us.anthropic.claude-opus-4-6-v1", "xhigh", False),
        ("bedrock/invoke/us.anthropic.claude-sonnet-4-6", "max", True),
        ("vertex_ai/claude-opus-4-7", "xhigh", True),
        ("azure_ai/claude-opus-4-7", "xhigh", True),
    ],
)
def test_supports_effort_level_handles_provider_prefixes(model, level, expected):
    """``_supports_effort_level`` resolves bedrock/vertex/azure-prefixed model ids."""
    assert AnthropicConfig._supports_effort_level(model, level, "anthropic") is expected


@pytest.mark.parametrize(
    "model,effort,expect_error",
    [
        ("claude-opus-4-6", "max", False),
        ("claude-sonnet-4-6", "max", False),
        ("claude-opus-4-7", "max", False),
        ("claude-opus-4-5-20251101", "max", True),
        ("claude-sonnet-4-5", "max", True),
        ("claude-opus-4-7", "xhigh", False),
        ("claude-opus-4-6", "xhigh", True),
        ("claude-sonnet-4-6", "xhigh", True),
        ("claude-opus-4-5-20251101", "high", False),
        ("claude-haiku-4-5", "low", False),
        ("claude-opus-4-5-20251101", None, False),
    ],
)
def test_validate_effort_for_model_centralises_per_model_gating(model, effort, expect_error):
    err = AnthropicConfig.validate_effort_for_model(model, effort, "anthropic")
    if expect_error:
        assert err is not None
        assert effort in err
        assert model in err
    else:
        assert err is None


def _request_for_reasoning_effort(config: AnthropicConfig, model: str, effort: str) -> Mapping[str, object]:
    optional_params: Final = config.map_openai_params(
        non_default_params={"reasoning_effort": effort}, optional_params={}, model=model, drop_params=False
    )
    return config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )


@pytest.mark.parametrize(
    ("config_class", "model"),
    [
        (AnthropicConfig, "claude-newfamily-7"),
        (AnthropicConfig, "claude-newfamily-7.1"),
        (AzureAnthropicConfig, "claude-newfamily-7"),
        (AmazonAnthropicClaudeConfig, "us.anthropic.claude-newfamily-7-v1:0"),
        (VertexAIAnthropicConfig, "claude-newfamily-7@20270101"),
    ],
)
def test_unmapped_claude_5_and_later_forwards_reasoning_effort_xhigh(
    local_model_cost_map: None, config_class: type[AnthropicConfig], model: str
) -> None:
    assert model not in litellm.model_cost
    request: Final = _request_for_reasoning_effort(config_class(), model, "xhigh")
    assert request["output_config"] == {"effort": "xhigh"}


def test_unmapped_claude_5_and_later_keeps_its_effort_when_drop_params_is_on(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    request: Final = _request_for_reasoning_effort(AnthropicConfig(), "claude-newfamily-7", "high")
    assert request["output_config"] == {"effort": "high"}


@pytest.mark.parametrize(
    ("model", "rows"),
    [
        ("claude-newfamily-4-6", {}),
        (
            "claude-newfamily-8",
            {
                "claude-newfamily-8": {
                    "litellm_provider": "anthropic",
                    "mode": "chat",
                    "supports_xhigh_reasoning_effort": False,
                }
            },
        ),
    ],
)
def test_xhigh_stays_rejected_where_the_map_does_not_grant_it(
    local_model_cost_map: None,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    rows: Mapping[str, Mapping[str, object]],
) -> None:
    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, **rows})
    litellm.get_model_info.cache_clear()
    with pytest.raises(litellm.exceptions.BadRequestError, match="effort='xhigh' is not supported"):
        _request_for_reasoning_effort(AnthropicConfig(), model, "xhigh")


def test_transform_request_injects_dummy_tool_without_tools_param():
    """
    Anthropic rejects messages that contain tool turns when ``tools`` is omitted.
    LiteLLM must inject a dummy tool without ``litellm.modify_params``.
    """
    config = AnthropicConfig()
    prev_modify_params = litellm.modify_params
    litellm.modify_params = False
    try:
        messages = [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "Calling tool",
                "tool_calls": [
                    {
                        "id": "toolu_test_dummy",
                        "type": "function",
                        "function": {"name": "get_x", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "toolu_test_dummy",
                "content": "{}",
            },
        ]
        result = config.transform_request(
            model="claude-3-5-haiku-20241022",
            messages=messages,
            optional_params={"max_tokens": 256},
            litellm_params={},
            headers={},
        )
    finally:
        litellm.modify_params = prev_modify_params

    assert "tools" in result
    names = [t.get("name") for t in result["tools"] if isinstance(t, dict) and t.get("name") is not None]
    assert "dummy_tool" in names


def test_transform_request_respects_user_max_tokens():
    """
    Test that transform_request respects user-provided max_tokens
    and doesn't override it with dynamic value.
    """
    config = AnthropicConfig()

    messages = [{"role": "user", "content": "Hello"}]

    # User provides explicit max_tokens=1000, should not be overridden
    result = config.transform_request(
        model="claude-3-7-sonnet-20250219",
        messages=messages,
        optional_params={"max_tokens": 1000},
        litellm_params={},
        headers={},
    )

    assert result["max_tokens"] == 1000


def test_calculate_usage_completion_tokens_details_always_populated():
    """
    Test that completion_tokens_details is always populated in Usage object,
    not just when there's reasoning_content.

    Fixes: https://github.com/BerriAI/litellm/issues/18772
    Bug: completion_tokens_details was None for regular Claude responses without reasoning
    """
    config = AnthropicConfig()

    # Test without reasoning_content - completion_tokens_details should still be populated
    usage_object = {
        "input_tokens": 37,
        "output_tokens": 248,
    }
    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None)

    # completion_tokens_details should NOT be None
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 0
    assert usage.completion_tokens_details.text_tokens == 248
    assert usage.completion_tokens == 248
    assert usage.prompt_tokens == 37
    assert usage.total_tokens == 285


def test_calculate_usage_completion_tokens_details_with_reasoning():
    """
    Test that completion_tokens_details correctly splits text_tokens and reasoning_tokens
    when reasoning_content is present.

    Fixes: https://github.com/BerriAI/litellm/issues/18772
    """
    config = AnthropicConfig()

    # Test with reasoning_content - should split tokens correctly
    usage_object = {
        "input_tokens": 100,
        "output_tokens": 500,
    }
    # Simulating reasoning content that would count as ~50 tokens
    reasoning_content = "Let me think about this step by step. " * 10  # Roughly 50 tokens

    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=reasoning_content)

    # completion_tokens_details should be populated with both reasoning and text tokens
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens is not None
    assert usage.completion_tokens_details.reasoning_tokens > 0
    # text_tokens should be total minus reasoning
    expected_text_tokens = 500 - usage.completion_tokens_details.reasoning_tokens
    assert usage.completion_tokens_details.text_tokens == expected_text_tokens
    assert usage.completion_tokens == 500


# ============ Reasoning Effort Tests ============


def test_reasoning_effort_maps_to_adaptive_thinking_for_claude_4_6_models():
    """
    Test that reasoning_effort maps to adaptive thinking type for Claude 4.6 models,
    and also sets output_config with the effort level.
    """
    config = AnthropicConfig()

    effort_map = {
        "low": "low",
        "minimal": "low",
        "medium": "medium",
        "high": "high",
        "max": "max",
    }

    # Test with different reasoning_effort values - all should map to adaptive
    for model in ["claude-opus-4-6-20250514", "claude-sonnet-4-6-20260219"]:
        for effort in ["low", "medium", "high", "minimal", "max"]:
            non_default_params = {"reasoning_effort": effort}
            optional_params = {}

            result = config.map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=False,
            )

            # Should map to adaptive thinking type
            assert "thinking" in result
            assert result["thinking"]["type"] == "adaptive"
            # Should not have budget_tokens for adaptive type
            assert "budget_tokens" not in result["thinking"]
            # reasoning_effort should not be in the result (it's transformed to thinking)
            assert "reasoning_effort" not in result
            # Should set output_config with the mapped effort value
            assert "output_config" in result, f"output_config missing for {model} with effort={effort}"
            assert result["output_config"]["effort"] == effort_map[effort]


def test_raw_adaptive_thinking_translates_to_legacy_for_pre_46_model():
    """Clients like Claude Code send ``thinking={"type": "adaptive"}`` directly
    (not via ``reasoning_effort``) on every request, regardless of which model
    the request routes to. For a pre-4.6 model that doesn't understand
    adaptive thinking, this must be translated to the legacy
    ``thinking={type: enabled, budget_tokens}`` interface instead of being
    forwarded raw, which Anthropic would reject."""
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"thinking": {"type": "adaptive"}, "max_tokens": 8192},
        optional_params={},
        model="claude-haiku-4-5-20251001",
        drop_params=False,
    )

    assert result["thinking"]["type"] == "enabled"
    assert result["thinking"]["budget_tokens"] == DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET


def test_raw_adaptive_thinking_budget_capped_below_max_tokens():
    """Anthropic requires ``max_tokens > thinking.budget_tokens``. When the
    default medium budget wouldn't fit, it must be capped below max_tokens
    rather than forwarded as an invalid combination."""
    config = AnthropicConfig()

    max_tokens = DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET - 100
    result = config.map_openai_params(
        non_default_params={"thinking": {"type": "adaptive"}, "max_tokens": max_tokens},
        optional_params={},
        model="claude-haiku-4-5-20251001",
        drop_params=False,
    )

    assert result["thinking"]["type"] == "enabled"
    assert result["thinking"]["budget_tokens"] == max_tokens - 1


def test_raw_adaptive_thinking_dropped_when_max_tokens_too_small():
    """When max_tokens can't fit even the minimum thinking budget, thinking
    must be dropped entirely so the request still succeeds, matching how the
    native /v1/messages passthrough already handles this."""
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={
            "thinking": {"type": "adaptive"},
            "max_tokens": ANTHROPIC_MIN_THINKING_BUDGET_TOKENS,
        },
        optional_params={},
        model="claude-haiku-4-5-20251001",
        drop_params=False,
    )

    assert "thinking" not in result


def test_raw_adaptive_thinking_untouched_for_46_plus_model():
    """Adaptive-thinking models understand ``thinking={"type": "adaptive"}``
    natively, so it must pass through unmodified."""
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"thinking": {"type": "adaptive"}, "max_tokens": 8192},
        optional_params={},
        model="claude-sonnet-4-6-20260219",
        drop_params=False,
    )

    assert result["thinking"] == {"type": "adaptive"}


@pytest.mark.parametrize(
    "model, expected",
    [
        # explicit cost-map entries, across provider routes / separators / date suffix
        ("claude-opus-4-8", True),
        ("anthropic.claude-opus-4-8", True),
        ("vertex_ai/claude-opus-4-6@default", True),
        ("us.anthropic.claude-sonnet-4-6", True),
        ("claude-opus-4-6-20260205", True),
        # unmapped future models -> anthropic-claude fallback rule
        ("claude-opus-4-9", True),
        ("claude-sonnet-5-0", True),
        # Claude 4.0 (dated): "4-20250514" must not be read as minor 4.20250514
        ("claude-opus-4-20250514", False),
        ("us.anthropic.claude-opus-4-20250514-v1:0", False),
        ("bedrock/invoke/us.anthropic.claude-opus-4-20250514", False),
        # sub-4.6 and legacy names
        ("claude-opus-4-5", False),
        ("claude-sonnet-4-5-20250929", False),
        ("claude-3-7-sonnet", False),
        ("claude-3-opus-20240229", False),
        ("gpt-4o", False),
    ],
)
def test_is_adaptive_thinking_model_is_sourced_from_cost_map(local_model_cost_map, model, expected):
    """Adaptive thinking resolves from the cost map first (an explicit
    supports_adaptive_thinking entry, or the anthropic-claude fallback rule for unmapped
    future Claudes), then from a date-safe opus/sonnet/haiku >= 4.6 name version as a
    fallback for ids the cost map cannot resolve. The dated Claude 4.0 names stay
    non-adaptive because the date suffix is not read as a minor version, while 4.8/4.9/5.x
    are covered without a code change."""
    assert AnthropicConfig.is_adaptive_thinking_model(model, "anthropic") is expected


def test_get_supported_params_includes_reasoning_for_sonnet_4_6_alias(
    local_model_cost_map,
):
    """Sonnet 4.6 aliases should expose thinking + reasoning_effort in supported params."""
    config = AnthropicConfig()

    params = config.get_supported_openai_params(model="claude-sonnet-4-6-20260219")

    assert "thinking" in params
    assert "reasoning_effort" in params


def test_get_supported_params_includes_reasoning_for_sonnet_4_6_dotted_alias(
    local_model_cost_map,
):
    """Dotted Sonnet 4.6 aliases should expose thinking + reasoning_effort in supported
    params. The anthropic-claude fallback rule accepts a dotted minor (4.6) as well as
    a dashed one, so an unmapped dotted alias still degrades to adaptive thinking."""
    config = AnthropicConfig()

    params = config.get_supported_openai_params(model="claude-sonnet-4.6")

    assert "thinking" in params
    assert "reasoning_effort" in params


def test_sonnet_4_6_reasoning_effort_to_transform_request_payload():
    """
    Sonnet 4.6 should convert reasoning_effort to adaptive thinking in final request payload.
    """
    config = AnthropicConfig()
    messages = [{"role": "user", "content": "Think through this carefully."}]

    mapped_optional_params = config.map_openai_params(
        non_default_params={"reasoning_effort": "high"},
        optional_params={},
        model="claude-sonnet-4-6-20260219",
        drop_params=False,
    )
    result = config.transform_request(
        model="claude-sonnet-4-6-20260219",
        messages=messages,
        optional_params=mapped_optional_params,
        litellm_params={},
        headers={},
    )

    assert "thinking" in result
    assert result["thinking"]["type"] == "adaptive"
    assert "budget_tokens" not in result["thinking"]


def test_reasoning_effort_maps_to_budget_thinking_for_non_opus_4_6():
    """
    Test that reasoning_effort maps to budget-based thinking config for non-Opus 4.6 models.

    For models other than Claude Opus 4.6, reasoning_effort should map to
    thinking config with budget_tokens based on the effort level.
    """
    config = AnthropicConfig()

    # ``minimal`` floors at ANTHROPIC_MIN_THINKING_BUDGET_TOKENS (1024).
    test_cases = [
        ("low", DEFAULT_REASONING_EFFORT_LOW_THINKING_BUDGET),
        ("medium", DEFAULT_REASONING_EFFORT_MEDIUM_THINKING_BUDGET),
        ("high", DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET),
        ("minimal", 1024),
    ]

    for effort, expected_budget in test_cases:
        non_default_params = {"reasoning_effort": effort}
        optional_params = {}

        result = config.map_openai_params(
            non_default_params=non_default_params,
            optional_params=optional_params,
            model="claude-sonnet-4-5-20250929",
            drop_params=False,
        )

        # Should map to enabled thinking type with budget_tokens
        assert "thinking" in result
        assert result["thinking"]["type"] == "enabled"
        assert result["thinking"]["budget_tokens"] == expected_budget
        # reasoning_effort should not be in the result (it's transformed to thinking)
        assert "reasoning_effort" not in result


def test_reasoning_effort_sets_output_config_for_46_models():
    """
    Test that reasoning_effort generates output_config for Claude 4.6 models.

    For Claude 4.6 models, reasoning_effort should produce both adaptive
    thinking AND output_config with the mapped effort level.
    """
    config = AnthropicConfig()

    for model in ["claude-opus-4-6-20250514", "claude-sonnet-4-6-20260219"]:
        for effort in ["low", "medium", "high"]:
            result = config.map_openai_params(
                non_default_params={"reasoning_effort": effort},
                optional_params={},
                model=model,
                drop_params=False,
            )

            assert "output_config" in result, f"output_config missing for {model} with effort={effort}"
            assert result["output_config"]["effort"] == effort


def test_reasoning_effort_minimal_maps_to_low_output_config_for_46():
    """
    Test that reasoning_effort='minimal' maps to output_config effort='low'
    for 4.6 models, since 'minimal' has no Anthropic equivalent.
    """
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"reasoning_effort": "minimal"},
        optional_params={},
        model="claude-opus-4-6-20250514",
        drop_params=False,
    )

    assert result["output_config"]["effort"] == "low"


def test_reasoning_effort_does_not_set_output_config_for_older_models():
    """
    Test that reasoning_effort does NOT generate output_config for pre-4.6 models.
    """
    config = AnthropicConfig()

    for model in [
        "claude-sonnet-4-5-20250929",
        "claude-3-7-sonnet-20250219",
        "claude-opus-4-5-20251101",
    ]:
        result = config.map_openai_params(
            non_default_params={"reasoning_effort": "high"},
            optional_params={},
            model=model,
            drop_params=False,
        )

        assert "output_config" not in result, f"output_config should not be set for {model}"


@pytest.mark.parametrize(
    "reasoning_effort_value",
    [
        # String shape — what callers send when using `reasoning_effort="low"` directly.
        "low",
        # Dict shape with `effort` only — what the Responses->Chat parser produces
        # when `reasoning={"effort": "low"}` is set without `summary`.
        {"effort": "low"},
        # Dict shape with `effort` AND `summary` — what the Responses->Chat parser
        # produces when callers send `Reasoning(effort="low", summary="concise")`.
        # PR #25359 added the dict-keeping branch for this case, but the Anthropic
        # transformation must coerce the dict back to a string before mapping.
        {"effort": "low", "summary": "concise"},
        {"effort": "low", "summary": "detailed"},
    ],
)
def test_reasoning_effort_accepts_dict_shape_for_adaptive_model(reasoning_effort_value):
    """
    Adaptive-thinking (Claude 4.6+) branch: dict-shape reasoning_effort must
    map to ``thinking.type='adaptive'`` + ``output_config.effort``.

    Regression test for the dict-shape ``reasoning_effort`` produced by the
    Responses->Chat parser when ``summary`` is set on the request's
    ``reasoning`` field. Before this fix, the Anthropic transformation guarded
    on ``isinstance(value, str)`` and silently dropped the param — disabling
    extended thinking entirely.
    """
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"reasoning_effort": reasoning_effort_value},
        optional_params={},
        model="claude-sonnet-4-6-20260219",
        drop_params=False,
    )

    # thinking must be set (adaptive for 4.6+)
    assert "thinking" in result, f"thinking missing for reasoning_effort={reasoning_effort_value!r}"
    assert result["thinking"]["type"] == "adaptive"
    # output_config must carry the mapped effort
    assert "output_config" in result, f"output_config missing for reasoning_effort={reasoning_effort_value!r}"
    assert result["output_config"]["effort"] == "low"


@pytest.mark.parametrize(
    "reasoning_effort_value",
    [
        "low",
        {"effort": "low"},
        {"effort": "low", "summary": "concise"},
    ],
)
def test_reasoning_effort_accepts_dict_shape_for_non_adaptive_model(
    reasoning_effort_value,
):
    """
    Non-adaptive (pre-4.6) branch: dict-shape reasoning_effort must still map
    to ``thinking.type='enabled'`` + ``budget_tokens``. ``output_config`` must
    NOT be set on these models.
    """
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"reasoning_effort": reasoning_effort_value},
        optional_params={},
        model="claude-sonnet-4-5-20250929",
        drop_params=False,
    )

    assert "thinking" in result, f"thinking missing for reasoning_effort={reasoning_effort_value!r}"
    assert result["thinking"]["type"] == "enabled"
    assert "budget_tokens" in result["thinking"]
    assert result["thinking"]["budget_tokens"] > 0
    # Older models must not get adaptive-thinking output_config
    assert "output_config" not in result, (
        f"output_config should not be set for non-adaptive model (reasoning_effort={reasoning_effort_value!r})"
    )


def _reasoning_effort_drop_warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(
        record.getMessage() for record in caplog.records if "Dropping reasoning_effort=" in record.getMessage()
    )


@pytest.mark.parametrize("reasoning_effort_value", [5, {"effort": 5, "summary": "concise"}])
def test_reasoning_effort_that_is_not_a_level_name_is_dropped_with_one_warning(
    reasoning_effort_value: object, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        result: Final = AnthropicConfig().map_openai_params(
            non_default_params={"reasoning_effort": reasoning_effort_value},
            optional_params={},
            model="claude-sonnet-4-6-20260219",
            drop_params=False,
        )

    warnings: Final = _reasoning_effort_drop_warnings(caplog)
    assert "thinking" not in result
    assert "output_config" not in result
    assert len(warnings) == 1
    assert f"reasoning_effort={reasoning_effort_value!r}" in warnings[0]
    assert "claude-sonnet-4-6-20260219" in warnings[0]


@pytest.mark.parametrize("reasoning_effort_value", [{"summary": "concise"}, {"effort": "low", "summary": "concise"}])
def test_reasoning_effort_with_a_level_name_or_no_level_logs_no_drop(
    reasoning_effort_value: object, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        AnthropicConfig().map_openai_params(
            non_default_params={"reasoning_effort": reasoning_effort_value},
            optional_params={},
            model="claude-sonnet-4-6-20260219",
            drop_params=False,
        )

    assert _reasoning_effort_drop_warnings(caplog) == ()


@pytest.mark.parametrize(
    "model,budget_tokens,expected",
    [
        ("claude-opus-4-8", 4096, ({"type": "adaptive"}, {"effort": "high"})),
        ("claude-opus-4-7", 24000, ({"type": "adaptive"}, {"effort": "xhigh"})),
        ("claude-opus-4-6", 4096, ({"type": "enabled", "budget_tokens": 4096}, None)),
        ("claude-sonnet-4-5-20250929", 4096, ({"type": "enabled", "budget_tokens": 4096}, None)),
    ],
)
def test_legacy_thinking_translated_to_adaptive_on_adaptive_only_models(model, budget_tokens, expected):
    """Adaptive-only models reject thinking={type: enabled} with a 400, so the
    legacy shape must be upgraded to adaptive + output_config.effort on
    /chat/completions too, while models that accept it keep the caller's budget."""
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"thinking": {"type": "enabled", "budget_tokens": budget_tokens}, "max_tokens": 64000},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert (result["thinking"], result.get("output_config")) == expected


@pytest.mark.parametrize(
    "bad_value",
    [
        {"summary": "concise"},  # missing effort
        {"effort": None},  # explicit None effort
        {"effort": 123},  # non-string effort
    ],
)
def test_reasoning_effort_unparseable_dict_is_dropped(bad_value):
    """
    A dict shape that doesn't carry a usable ``effort`` key (e.g. only
    ``summary`` is set, or the value is some other unexpected type) should be
    silently dropped — not crash, not partially apply.
    """
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"reasoning_effort": bad_value},
        optional_params={},
        model="claude-sonnet-4-6-20260219",
        drop_params=False,
    )
    assert "thinking" not in result, f"thinking should not be set for bad value {bad_value!r}"
    assert "output_config" not in result, f"output_config should not be set for bad value {bad_value!r}"


@pytest.mark.parametrize(
    "model",
    [
        "claude-sonnet-4-6",
        "claude-sonnet-4-6-20260219",
        "us.anthropic.claude-sonnet-4-6",
        "bedrock/converse/us.anthropic.claude-sonnet-4-6",
        "vertex_ai/claude-sonnet-4-6",
        "openrouter/anthropic/claude-sonnet-4.6",
    ],
)
def test_max_effort_accepted_for_sonnet_46_variants(model):
    """``effort='max'`` is supported on Claude 4.6 (Opus + Sonnet) and 4.7."""
    config = AnthropicConfig()
    messages = [{"role": "user", "content": "Test"}]

    result = config.transform_request(
        model=model,
        messages=messages,
        optional_params={"output_config": {"effort": "max"}},
        litellm_params={},
        headers={},
    )

    assert result["output_config"]["effort"] == "max"


def test_max_effort_accepted_for_opus_46():
    """Test that effort='max' works for Opus 4.6."""
    config = AnthropicConfig()
    messages = [{"role": "user", "content": "Test"}]

    result = config.transform_request(
        model="claude-opus-4-6-20250514",
        messages=messages,
        optional_params={"output_config": {"effort": "max"}},
        litellm_params={},
        headers={},
    )

    assert result["output_config"]["effort"] == "max"


def test_max_effort_accepted_for_opus_47():
    """Test that effort='max' works for Opus 4.7."""
    config = AnthropicConfig()
    messages = [{"role": "user", "content": "Test"}]

    result = config.transform_request(
        model="claude-opus-4-7",
        messages=messages,
        optional_params={"output_config": {"effort": "max"}},
        litellm_params={},
        headers={},
    )

    assert result["output_config"]["effort"] == "max"


def test_effort_beta_header_not_injected_for_46_models():
    """
    Test that is_effort_used returns False for Claude 4.6 models.

    Claude 4.6 models use output_config as a stable API feature —
    no beta header should be injected.
    """
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    model_info = AnthropicModelInfo()

    for model in ["claude-opus-4-6-20250514", "claude-sonnet-4-6-20260219"]:
        # Even with output_config present, should return False for 4.6 models
        result = model_info.is_effort_used(
            optional_params={"output_config": {"effort": "high"}},
            model=model,
            custom_llm_provider="anthropic",
        )
        assert result is False, f"is_effort_used should return False for {model}"


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-4-5-20251101",
        "claude-opus-4-6-20250514",
        "claude-sonnet-4-6-20260219",
        "claude-opus-4-7",
    ],
)
def test_reasoning_effort_none_omits_thinking_and_output_config(model):
    """reasoning_effort="none" must omit thinking and output_config from the request."""
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"reasoning_effort": "none"},
        optional_params={},
        model=model,
        drop_params=False,
    )

    assert "thinking" not in result
    assert "output_config" not in result


@pytest.mark.parametrize(
    "effort",
    ["disabled", "invalid", ""],
)
def test_reasoning_effort_garbage_raises_bad_request(effort):
    """Unmapped reasoning_effort raises BadRequestError (clean 400, not a 500)."""
    config = AnthropicConfig()

    with pytest.raises(litellm.exceptions.BadRequestError):
        config.map_openai_params(
            non_default_params={"reasoning_effort": effort},
            optional_params={},
            model="claude-sonnet-4-5-20250929",
            drop_params=False,
        )


@pytest.mark.parametrize(
    "effort,expected_budget",
    [
        ("xhigh", DEFAULT_REASONING_EFFORT_XHIGH_THINKING_BUDGET),
        ("max", DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET),
    ],
)
def test_reasoning_effort_xhigh_max_maps_to_budget_on_budget_model(effort, expected_budget):
    """``xhigh`` / ``max`` extend the budget_tokens progression on budget-mode models."""
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"reasoning_effort": effort},
        optional_params={},
        model="claude-sonnet-4-5-20250929",
        drop_params=False,
    )

    assert result["thinking"]["type"] == "enabled"
    assert result["thinking"]["budget_tokens"] == expected_budget
    assert "output_config" not in result


def test_output_config_effort_empty_string_raises_bad_request():
    """``output_config={"effort": ""}`` is rejected with a 400."""
    config = AnthropicConfig()

    with pytest.raises(litellm.exceptions.BadRequestError, match="Invalid effort"):
        config.transform_request(
            model="claude-opus-4-7",
            messages=[{"role": "user", "content": "hi"}],
            optional_params={"output_config": {"effort": ""}, "max_tokens": 32},
            litellm_params={},
            headers={},
        )


def test_reasoning_effort_minimal_floors_at_anthropic_provider_minimum():
    """``minimal`` floors at the Anthropic provider minimum (1024)."""
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"reasoning_effort": "minimal"},
        optional_params={},
        model="claude-sonnet-4-5-20250929",
        drop_params=False,
    )

    assert result["thinking"]["type"] == "enabled"
    assert result["thinking"]["budget_tokens"] >= 1024


def test_effort_beta_header_still_injected_for_older_models():
    """
    Test that is_effort_used still returns True for pre-4.6 models
    when output_config is present.
    """
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    model_info = AnthropicModelInfo()

    result = model_info.is_effort_used(
        optional_params={"output_config": {"effort": "low"}},
        model="claude-opus-4-5-20251101",
        custom_llm_provider="anthropic",
    )
    assert result is True


def test_code_execution_tool_results_extraction():
    """
    Test that code execution tool results (bash_code_execution_tool_result,
    text_editor_code_execution_tool_result) are properly extracted and exposed
    in provider_specific_fields.

    Related to: https://github.com/BerriAI/litellm/issues/xxxxx
    """
    import httpx

    from litellm.types.utils import ModelResponse

    config = AnthropicConfig()

    # Mock Anthropic response with code execution tool results
    mock_anthropic_response = {
        "id": "msg_01XYZ",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {"type": "text", "text": "I'll calculate that for you."},
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC",
                "name": "bash_code_execution",
                "input": {"command": "python3 << 'EOF'\nprint(2 + 2)\nEOF\n"},
            },
            {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01ABC",
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": "4\n",
                    "stderr": "",
                    "return_code": 0,
                },
            },
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01DEF",
                "name": "text_editor_code_execution",
                "input": {
                    "command": "create",
                    "path": "test.txt",
                    "file_text": "Hello",
                },
            },
            {
                "type": "text_editor_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01DEF",
                "content": {
                    "type": "text_editor_code_execution_result",
                    "is_file_update": False,
                },
            },
            {"type": "text", "text": "Done!"},
        ],
        "stop_reason": "stop",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }

    # Create mock HTTP response
    mock_raw_response = MagicMock(spec=httpx.Response)
    mock_raw_response.json.return_value = mock_anthropic_response
    mock_raw_response.status_code = 200
    mock_raw_response.headers = {}

    model_response = ModelResponse()

    transformed_response = config.transform_parsed_response(
        completion_response=mock_anthropic_response,
        raw_response=mock_raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    assert transformed_response.choices[0].message.tool_calls is None

    provider_fields = transformed_response.choices[0].message.provider_specific_fields
    assert provider_fields is not None
    server_tool_calls: Final = anthropic_server_tool_call_params(transformed_response.choices[0].message)
    assert [(call["id"], call["function"].get("name")) for call in server_tool_calls] == [
        ("srvtoolu_01ABC", "bash_code_execution"),
        ("srvtoolu_01DEF", "text_editor_code_execution"),
    ]

    # Verify tool results are in provider_specific_fields
    assert "tool_results" in provider_fields
    assert provider_fields["tool_results"] is not None
    assert len(provider_fields["tool_results"]) == 2

    # Verify bash_code_execution_tool_result
    bash_result = provider_fields["tool_results"][0]
    assert bash_result["type"] == "bash_code_execution_tool_result"
    assert bash_result["tool_use_id"] == "srvtoolu_01ABC"
    assert bash_result["content"]["stdout"] == "4\n"
    assert bash_result["content"]["return_code"] == 0

    # Verify text_editor_code_execution_tool_result
    editor_result = provider_fields["tool_results"][1]
    assert editor_result["type"] == "text_editor_code_execution_tool_result"
    assert editor_result["tool_use_id"] == "srvtoolu_01DEF"
    assert editor_result["content"]["is_file_update"] is False

    # Verify text content is properly concatenated
    assert "I'll calculate that for you." in transformed_response.choices[0].message.content
    assert "Done!" in transformed_response.choices[0].message.content


def test_server_and_client_tool_calls_split_by_block_type_not_id_prefix():
    completion_response: Final = {
        "id": "msg_split",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {"type": "server_tool_use", "id": "toolu_server", "name": "web_search", "input": {"query": "persimmon"}},
            {"type": "tool_use", "id": "srvtoolu_client", "name": "get_weather", "input": {"city": "Paris"}},
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    raw_response: Final = MagicMock(spec=httpx.Response)
    raw_response.headers = {}

    message: Final = (
        AnthropicConfig()
        .transform_parsed_response(
            completion_response=completion_response,
            raw_response=raw_response,
            model_response=ModelResponse(),
            json_mode=False,
            prefix_prompt=None,
        )
        .choices[0]
        .message
    )

    assert [
        (call["id"], call["function"].get("name"), call["function"].get("arguments"))
        for call in anthropic_server_tool_call_params(message)
    ] == [("toolu_server", "web_search", '{"query": "persimmon"}')]
    assert [
        (tool_call.id, tool_call.function.name, tool_call.function.arguments) for tool_call in message.tool_calls or ()
    ] == [("srvtoolu_client", "get_weather", '{"city": "Paris"}')]


def test_code_execution_tool_results_in_hidden_params():
    """
    Test that tool_results reaches _hidden_params so the Responses API adapter
    can surface them via provider_specific_fields.

    The Responses API adapter reads _hidden_params.get("provider_specific_fields")
    to set provider_specific_fields on the response. Without this, server-side
    code execution results (stdout/stderr) are lost when using responses.create().
    """
    import httpx

    from litellm.types.utils import ModelResponse

    config = AnthropicConfig()

    mock_anthropic_response = {
        "id": "msg_01XYZ",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {"type": "text", "text": "Here's the result."},
            {
                "type": "server_tool_use",
                "id": "srvtoolu_01ABC",
                "name": "bash_code_execution",
                "input": {"command": "echo hello"},
            },
            {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srvtoolu_01ABC",
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": "hello\n",
                    "stderr": "",
                    "return_code": 0,
                },
            },
        ],
        "stop_reason": "stop",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }

    mock_raw_response = MagicMock(spec=httpx.Response)
    mock_raw_response.json.return_value = mock_anthropic_response
    mock_raw_response.status_code = 200
    mock_raw_response.headers = {}

    model_response = ModelResponse()

    transformed_response = config.transform_parsed_response(
        completion_response=mock_anthropic_response,
        raw_response=mock_raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    # Verify tool_results is in _hidden_params for the Responses API adapter
    hidden = transformed_response._hidden_params
    assert "provider_specific_fields" in hidden
    assert "tool_results" in hidden["provider_specific_fields"]
    assert len(hidden["provider_specific_fields"]["tool_results"]) == 1
    assert hidden["provider_specific_fields"]["tool_results"][0]["content"]["stdout"] == "hello\n"


def _tool_search_turn(tool_references: list[str], last_block: dict[str, object]) -> list[dict[str, object]]:
    return [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_01Search",
            "name": "tool_search_tool_bm25",
            "input": {"query": "weather"},
        },
        {
            "type": "tool_search_tool_result",
            "tool_use_id": "srvtoolu_01Search",
            "content": {
                "type": "tool_search_tool_search_result",
                "tool_references": [{"type": "tool_reference", "tool_name": name} for name in tool_references],
            },
        },
        last_block,
    ]


def _parsed_choice(
    content: list[dict[str, object]], stop_reason: str, tool_name_reverse_map: dict[str, str] | None = None
) -> Choices:
    anthropic_response: Final = {
        "id": "msg_01XYZ",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }
    raw_response: Final = MagicMock(spec=httpx.Response)
    raw_response.json.return_value = anthropic_response
    raw_response.status_code = 200
    raw_response.headers = {}
    choice: Final = (
        AnthropicConfig()
        .transform_parsed_response(
            completion_response=anthropic_response,
            raw_response=raw_response,
            model_response=ModelResponse(),
            json_mode=False,
            prefix_prompt=None,
            tool_name_reverse_map=tool_name_reverse_map,
        )
        .choices[0]
    )
    assert isinstance(choice, Choices)
    return choice


def _parsed_assistant_message(
    content: list[dict[str, object]], stop_reason: str, tool_name_reverse_map: dict[str, str] | None = None
) -> Message:
    return _parsed_choice(content, stop_reason, tool_name_reverse_map).message


_WEATHER_TOOL_USE: Final = {
    "type": "tool_use",
    "id": "toolu_01Weather",
    "name": "get_weather",
    "input": {"city": "Paris"},
}


def _web_search_turn(last_block: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        {"type": "server_tool_use", "id": "srvtoolu_01Web", "name": "web_search", "input": {"query": "Paris facts"}},
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_01Web",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.com/paris",
                    "title": "Paris",
                    "encrypted_content": "EqgfCioIARgB",
                    "page_age": None,
                }
            ],
        },
        dict(last_block),
    ]


@pytest.mark.parametrize(
    ("server_call_answered", "client_call_answered", "modify_params"),
    [
        pytest.param(False, True, False, id="client_answers_its_own_call"),
        pytest.param(False, True, True, id="client_answers_its_own_call_with_modify_params"),
        pytest.param(True, True, False, id="client_also_answers_the_server_call"),
        pytest.param(False, False, True, id="modify_params_answers_the_unanswered_client_call"),
    ],
)
@pytest.mark.parametrize(
    "content",
    [_tool_search_turn(["get_weather"], _WEATHER_TOOL_USE), _web_search_turn(_WEATHER_TOOL_USE)],
    ids=["tool_search", "web_search"],
)
def test_server_tool_result_round_trips_right_after_its_call(
    content: list[dict[str, object]],
    server_call_answered: bool,
    client_call_answered: bool,
    modify_params: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    from litellm.litellm_core_utils.prompt_templates.factory import anthropic_messages_pt

    message: Final = _parsed_assistant_message(content, "tool_use")
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    server_answer: Final = {"role": "tool", "tool_call_id": content[0]["id"], "content": "Error: unknown tool"}
    client_answer: Final = {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"}

    replayed: Final = anthropic_messages_pt(
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            message.model_dump(),
            *((server_answer,) if server_call_answered else ()),
            *((client_answer,) if client_call_answered else ()),
        ],
        model="claude-opus-5-5",
        llm_provider="anthropic",
    )
    assert replayed[1]["content"] == content
    assert [turn["role"] for turn in replayed] == ["user", "assistant", "user"]
    assert [block["tool_use_id"] for block in replayed[2]["content"]] == ["toolu_01Weather"]


_FETCH_STILL_WAITING_ON_ITS_RESULT: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_01Fetch",
    "name": "web_fetch",
    "input": {"url": "https://example.com/"},
}


@pytest.mark.parametrize("modify_params", [False, True])
def test_server_call_still_waiting_on_its_result_is_replayed_as_a_server_call(
    modify_params: bool, monkeypatch: pytest.MonkeyPatch
):
    content: Final = [_FETCH_STILL_WAITING_ON_ITS_RESULT, _WEATHER_TOOL_USE]
    message: Final = _parsed_assistant_message(content, "tool_use")
    monkeypatch.setattr(litellm, "modify_params", modify_params)

    replayed: Final = _replayed(
        {"role": "user", "content": "Fetch example.com, then tell me the weather in Paris"},
        message.model_dump(),
        {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
    )

    assert replayed[1]["content"] == content
    assert [turn["role"] for turn in replayed] == ["user", "assistant", "user"]
    assert [block["tool_use_id"] for block in replayed[2]["content"]] == ["toolu_01Weather"]


_FETCH_AND_WEATHER_THINKING: Final = {
    "type": "thinking",
    "thinking": "Fetch the page, then check the weather.",
    "signature": "sig_fetch_weather",
}
_CHECKING_BOTH: Final = {"type": "text", "text": "Checking both."}


@pytest.mark.parametrize("thinking_inline", [False, True], ids=["thinking_blocks", "inline_thinking"])
def test_tool_use_turn_waiting_on_a_server_call_keeps_its_thinking_and_both_calls(thinking_inline: bool):
    parsed: Final = _parsed_assistant_message(
        [_FETCH_AND_WEATHER_THINKING, _CHECKING_BOTH, _FETCH_STILL_WAITING_ON_ITS_RESULT, _WEATHER_TOOL_USE], "tool_use"
    ).model_dump()
    message: Final = (
        {**parsed, "thinking_blocks": None, "content": [_FETCH_AND_WEATHER_THINKING, _CHECKING_BOTH]}
        if thinking_inline
        else parsed
    )

    replayed: Final = _replayed(
        {"role": "user", "content": "Fetch example.com, then tell me the weather in Paris"},
        message,
        {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
    )

    assistant_content: Final = replayed[1]["content"]
    assert assistant_content[:2] == [_FETCH_AND_WEATHER_THINKING, _CHECKING_BOTH]
    assert sorted(assistant_content[2:], key=lambda block: block["id"]) == [
        _FETCH_STILL_WAITING_ON_ITS_RESULT,
        _WEATHER_TOOL_USE,
    ]
    assert [block["tool_use_id"] for block in replayed[2]["content"]] == ["toolu_01Weather"]


_STILL_CHECKING: Final = {"type": "text", "text": "Still checking."}


@pytest.mark.parametrize("thinking_inline", [False, True], ids=["thinking_blocks", "inline_thinking"])
@pytest.mark.parametrize("split_reply", [False, True], ids=["one_reply", "reply_split_in_two"])
def test_new_user_message_after_a_turn_waiting_on_a_server_call_drops_the_server_call_it_never_ran(
    thinking_inline: bool, split_reply: bool
):
    parsed: Final = _parsed_assistant_message(
        [_FETCH_AND_WEATHER_THINKING, _CHECKING_BOTH, _FETCH_STILL_WAITING_ON_ITS_RESULT, _WEATHER_TOOL_USE], "tool_use"
    ).model_dump()
    message: Final = (
        {**parsed, "thinking_blocks": None, "content": [_FETCH_AND_WEATHER_THINKING, _CHECKING_BOTH]}
        if thinking_inline
        else parsed
    )

    replayed: Final = _replayed(
        {"role": "user", "content": "Fetch example.com, then tell me the weather in Paris"},
        message,
        *(({"role": "assistant", "content": _STILL_CHECKING["text"]},) if split_reply else ()),
        {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
        {"role": "user", "content": "Is that warm for December?"},
    )

    assert replayed[1]["content"] == [
        _FETCH_AND_WEATHER_THINKING,
        _CHECKING_BOTH,
        _WEATHER_TOOL_USE,
        *((_STILL_CHECKING,) if split_reply else ()),
    ]
    assert [block["type"] for block in replayed[2]["content"]] == ["tool_result", "text"]


_BASH_STILL_WAITING_ON_ITS_RESULT: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_01LateBash",
    "name": "bash_code_execution",
    "input": {"command": "python3 -c 'print(2 + 2)'"},
}
_LATE_BASH_RESULT: Final = {
    "type": "bash_code_execution_tool_result",
    "tool_use_id": "srvtoolu_01LateBash",
    "content": {"type": "bash_code_execution_result", "stdout": "4\n", "stderr": "", "return_code": 0},
}
_LATE_FETCH_RESULT: Final = {
    "type": "web_fetch_tool_result",
    "tool_use_id": "srvtoolu_01Fetch",
    "content": {"type": "web_fetch_result", "url": "https://example.com/", "content": {"type": "document"}},
}


@pytest.mark.parametrize(
    ("server_call", "late_result"),
    [
        pytest.param(_BASH_STILL_WAITING_ON_ITS_RESULT, _LATE_BASH_RESULT, id="code_execution"),
        pytest.param(_FETCH_STILL_WAITING_ON_ITS_RESULT, _LATE_FETCH_RESULT, id="web_fetch"),
    ],
)
def test_server_result_claude_returned_a_response_late_is_replayed_in_that_later_turn(
    server_call: Mapping[str, object], late_result: Mapping[str, object]
):
    waiting_turn: Final = _parsed_assistant_message([server_call, _WEATHER_TOOL_USE], "tool_use")
    late_turn: Final = _parsed_assistant_message([late_result, _CHECKING_BOTH], "end_turn")

    replayed: Final = _replayed(
        {"role": "user", "content": "Run that, then tell me the weather in Paris"},
        waiting_turn.model_dump(),
        {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
        late_turn.model_dump(),
        {"role": "user", "content": "Is that warm for December?"},
    )

    assert [turn["role"] for turn in replayed] == ["user", "assistant", "user", "assistant", "user"]
    assert sorted(replayed[1]["content"], key=lambda block: block["id"]) == [server_call, _WEATHER_TOOL_USE]
    assert replayed[3]["content"] == [late_result, _CHECKING_BOTH]


_PARIS_TEXT: Final = "Paris is the capital of France."
_PARIS_ANSWER: Final[Mapping[str, str]] = {"type": "text", "text": _PARIS_TEXT}


@pytest.mark.parametrize(
    ("content", "stop_reason", "expected_tool_call_ids", "expected_finish_reason"),
    [
        pytest.param(_web_search_turn(_PARIS_ANSWER), "end_turn", [], "stop", id="web_search_then_answer"),
        pytest.param(
            _web_search_turn(_WEATHER_TOOL_USE),
            "tool_use",
            ["toolu_01Weather"],
            "tool_calls",
            id="web_search_then_tool",
        ),
        pytest.param([_WEATHER_TOOL_USE], "tool_use", ["toolu_01Weather"], "tool_calls", id="client_tool_only"),
    ],
)
def test_server_tool_use_is_not_returned_as_a_client_tool_call(
    content: list[dict[str, object]],
    stop_reason: str,
    expected_tool_call_ids: list[str],
    expected_finish_reason: str,
):
    choice: Final = _parsed_choice(content, stop_reason)

    assert (choice.message.tool_calls is None) == (not expected_tool_call_ids)
    assert [call.id for call in choice.message.tool_calls or ()] == expected_tool_call_ids
    assert choice.finish_reason == expected_finish_reason
    assert [
        (call["id"], call["function"].get("name"), call["function"].get("arguments"))
        for call in anthropic_server_tool_call_params(choice.message)
    ] == [
        (block["id"], block["name"], json.dumps(block["input"]))
        for block in content
        if block["type"] == "server_tool_use"
    ]
    if not expected_tool_call_ids:
        assert choice.message.content == _PARIS_TEXT


def _replayed(*messages: Mapping[str, object]) -> list[AllAnthropicPassThroughMessageValues]:
    return anthropic_messages_pt(
        messages=cast(list[AllMessageValues], list(messages)),  # cast-ok: replays history the way clients send it back
        model="claude-opus-5-5",
        llm_provider="anthropic",
    )


def test_web_search_answer_round_trips_without_any_client_tool_call():
    message: Final = _parsed_assistant_message(_web_search_turn(_PARIS_ANSWER), "end_turn")

    replayed: Final = _replayed(
        {"role": "user", "content": "Tell me about Paris"},
        message.model_dump(),
        {"role": "user", "content": "And Lyon?"},
    )

    assert _block_ids(replayed[1], "server_tool_use", "id") == ["srvtoolu_01Web"]
    assert _block_ids(replayed[1], "web_search_tool_result", "tool_use_id") == ["srvtoolu_01Web"]
    assert [
        message_field(block, "text")
        for block in parts_of(replayed[1]["content"])
        if message_field(block, "type") == "text"
    ] == [_PARIS_TEXT]


def _block_ids(message: Mapping[str, object], block_type: str, id_key: str) -> list[str]:
    return sorted(
        block_id
        for block in parts_of(message["content"])
        if message_field(block, "type") == block_type and isinstance(block_id := message_field(block, id_key), str)
    )


def _as_returned_before_server_tool_calls_moved(message: Message) -> Mapping[str, object]:
    dumped: Final[Mapping[str, object]] = message.model_dump()
    provider_fields: Final = validated_object_mapping(dumped.get("provider_specific_fields")) or {}
    return {
        **dumped,
        "tool_calls": [*anthropic_server_tool_call_params(message), *parts_of(dumped.get("tool_calls"))],
        "provider_specific_fields": {
            key: value for key, value in provider_fields.items() if key != "server_tool_calls"
        },
    }


_SEARCH_THAT_FOUND_NOTHING: Final = _tool_search_turn(
    [], {"type": "text", "text": "I have no tool that books flights."}
)


@pytest.mark.parametrize(
    ("follow_ups", "modify_params", "server_tool_use_ids"),
    [
        pytest.param(
            ({"role": "tool", "tool_call_id": "srvtoolu_01Search", "content": "no tool found"},),
            False,
            [],
            id="client_answers_a_search_that_found_nothing",
        ),
        pytest.param(
            (
                {"role": "tool", "tool_call_id": "srvtoolu_01Search", "content": "no tool found"},
                {"role": "user", "content": "Book it anyway"},
            ),
            False,
            ["srvtoolu_01Search"],
            id="client_answers_a_search_that_found_nothing_and_writes_again",
        ),
        pytest.param((), True, [], id="modify_params_with_nothing_after_a_search_that_found_nothing"),
    ],
)
def test_replayed_search_that_found_nothing_answers_every_tool_use_and_ends_on_a_user_turn(
    follow_ups: tuple[dict[str, str], ...],
    modify_params: bool,
    server_tool_use_ids: list[str],
    monkeypatch: pytest.MonkeyPatch,
):
    message: Final = _parsed_assistant_message(_SEARCH_THAT_FOUND_NOTHING, "end_turn")
    monkeypatch.setattr(litellm, "modify_params", modify_params)

    replayed: Final = _replayed(
        {"role": "user", "content": "Find a tool and use it"},
        _as_returned_before_server_tool_calls_moved(message),
        *follow_ups,
    )
    assert [turn["role"] for turn in replayed] == ["user", "assistant", "user"]
    assert _block_ids(replayed[2], "tool_result", "tool_use_id") == _block_ids(replayed[1], "tool_use", "id")
    assert _block_ids(replayed[1], "server_tool_use", "id") == server_tool_use_ids


def _function_tool(name: str) -> dict[str, object]:
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
        "defer_loading": True,
    }


def _anthropic_request_after(
    assistant_content: list[dict[str, object]], stop_reason: str, tool_names: tuple[str, ...] | None
) -> dict[str, object]:
    config: Final = AnthropicConfig()
    message: Final = _parsed_assistant_message(assistant_content, stop_reason)
    answers: Final = [
        {"role": "tool", "tool_call_id": block["id"], "content": "18C"}
        for block in assistant_content
        if block["type"] == "tool_use"
    ]
    optional_params: Final = (
        {}
        if tool_names is None
        else config.map_openai_params(
            non_default_params={
                "tools": [
                    {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
                    *map(_function_tool, tool_names),
                ]
            },
            optional_params={},
            model="claude-opus-5-5",
            drop_params=False,
        )
    )
    return config.transform_request(
        model="claude-opus-5-5",
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            message.model_dump(),
            *answers,
            {"role": "user", "content": "And in Osaka?"},
        ],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )


@pytest.mark.parametrize(
    ("tool_names", "search_replayed"),
    [
        pytest.param(("get_weather", "get_local_time"), True, id="every_loaded_tool_is_still_sent"),
        pytest.param(("get_local_time",), False, id="a_loaded_tool_is_no_longer_sent"),
        pytest.param(None, False, id="no_tools_so_litellm_sends_a_dummy_tool"),
    ],
)
def test_replayed_tool_search_is_sent_only_while_every_tool_it_loaded_is_still_sent(
    tool_names: tuple[str, ...] | None, search_replayed: bool
):
    search_turn: Final = _tool_search_turn(["get_weather"], _WEATHER_TOOL_USE)

    request: Final = _anthropic_request_after(search_turn, "tool_use", tool_names)

    assert request["messages"][1]["content"] == (search_turn if search_replayed else [_WEATHER_TOOL_USE])
    assert [block["type"] for block in request["messages"][2]["content"]] == ["tool_result", "text"]


def test_replayed_tool_search_turn_that_held_only_the_search_is_dropped_once_its_tool_is_no_longer_sent():
    request: Final = _anthropic_request_after(_tool_search_turn(["get_weather"], _WEATHER_TOOL_USE)[:2], "end_turn", ())

    assert [message["role"] for message in request["messages"]] == ["user", "user"]
    assert "srvtoolu_01Search" not in json.dumps(request["messages"])


def test_replayed_tool_search_result_litellm_cannot_read_is_sent_as_the_client_replayed_it():
    unreadable_result: Final = {
        "type": "tool_search_tool_result",
        "tool_use_id": "srvtoolu_01Search",
        "content": {"tool_references": "get_weather"},
    }
    message: Final = _parsed_assistant_message(_tool_search_turn(["get_weather"], _WEATHER_TOOL_USE), "tool_use")
    provider_fields: Final = {**(message.provider_specific_fields or {}), "tool_results": [unreadable_result]}
    replayed: Final = message.model_copy(update={"provider_specific_fields": provider_fields})
    config: Final = AnthropicConfig()

    request: Final = config.transform_request(
        model="claude-opus-5-5",
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            replayed.model_dump(),
            {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
        ],
        optional_params=config.map_openai_params(
            non_default_params={"tools": [_function_tool("get_local_time")]},
            optional_params={},
            model="claude-opus-5-5",
            drop_params=False,
        ),
        litellm_params={},
        headers={},
    )

    assert unreadable_result in request["messages"][1]["content"]


def test_replayed_search_that_found_nothing_keeps_its_result_when_the_call_never_reached_the_client(
    monkeypatch: pytest.MonkeyPatch,
):
    message: Final = _parsed_assistant_message(_SEARCH_THAT_FOUND_NOTHING, "end_turn")
    monkeypatch.setattr(litellm, "modify_params", True)

    replayed: Final = _replayed({"role": "user", "content": "Find a tool and use it"}, message.model_dump())

    assert [turn["role"] for turn in replayed] == ["user", "assistant"]
    assert _block_ids(replayed[1], "server_tool_use", "id") == ["srvtoolu_01Search"]
    assert _block_ids(replayed[1], "tool_search_tool_result", "tool_use_id") == ["srvtoolu_01Search"]
    assert _block_ids(replayed[1], "tool_use", "id") == []


_CODE_EXECUTION_BLOCKS: Final = [
    {
        "type": "server_tool_use",
        "id": "srvtoolu_01Bash",
        "name": "bash_code_execution",
        "input": {"command": "python3 -c 'print(2 + 2)'"},
    },
    {
        "type": "bash_code_execution_tool_result",
        "tool_use_id": "srvtoolu_01Bash",
        "content": {"type": "bash_code_execution_result", "stdout": "4\n", "stderr": "", "return_code": 0},
    },
]


@pytest.mark.parametrize(
    ("code_execution_blocks", "code_interpreter_call_ids"),
    [
        pytest.param([], None, id="tool_search_only"),
        pytest.param(_CODE_EXECUTION_BLOCKS, ["srvtoolu_01Bash"], id="tool_search_and_code_execution"),
    ],
)
def test_parsed_tool_search_turn_adds_code_interpreter_results_only_for_code_execution(
    code_execution_blocks: list[dict[str, object]], code_interpreter_call_ids: list[str] | None
):
    search_turn: Final = _tool_search_turn(["get_weather"], {"type": "text", "text": "2 + 2 is 4"})
    message: Final = _parsed_assistant_message([*code_execution_blocks, *search_turn], "end_turn")
    code_interpreter_results: Final = message.provider_specific_fields.get("code_interpreter_results")

    assert search_turn[1] in message.provider_specific_fields["tool_results"]
    assert (
        None if code_interpreter_results is None else [call.id for call in code_interpreter_results]
    ) == code_interpreter_call_ids


def test_web_search_tool_result_backwards_compatibility():
    """
    Test that web_search_tool_result continues to be stored in web_search_results
    for backwards compatibility, not in tool_results.
    """
    import httpx

    from litellm.types.utils import ModelResponse

    config = AnthropicConfig()

    mock_anthropic_response = {
        "id": "msg_01XYZ",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {"type": "text", "text": "Here are the results."},
            {
                "type": "web_search_tool_result",
                "search_query": "test query",
                "results": [{"title": "Result 1", "url": "https://example.com"}],
            },
        ],
        "stop_reason": "stop",
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 50},
    }

    mock_raw_response = MagicMock(spec=httpx.Response)
    mock_raw_response.json.return_value = mock_anthropic_response
    mock_raw_response.status_code = 200
    mock_raw_response.headers = {}

    model_response = ModelResponse()

    transformed_response = config.transform_parsed_response(
        completion_response=mock_anthropic_response,
        raw_response=mock_raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    # Verify web_search_tool_result is in web_search_results (not tool_results)
    provider_fields = transformed_response.choices[0].message.provider_specific_fields
    assert "web_search_results" in provider_fields
    assert provider_fields["web_search_results"] is not None
    assert len(provider_fields["web_search_results"]) == 1
    assert provider_fields["web_search_results"][0]["type"] == "web_search_tool_result"

    # Should NOT be in tool_results
    assert provider_fields.get("tool_results") is None


# ============ Compaction Tests ============


def test_compaction_block_extraction():
    """
    Test that compaction blocks are correctly extracted from Anthropic response.
    """
    config = AnthropicConfig()

    completion_response = {
        "id": "msg_compaction_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-4-6",
        "content": [
            {
                "type": "compaction",
                "content": "Summary of the conversation: The user requested help building a web scraper...",
            },
            {
                "type": "text",
                "text": "I don't have access to real-time data, so I can't provide the current weather in San Francisco.",
            },
        ],
        "stop_reason": "max_tokens",
        "stop_sequence": None,
        "usage": {"input_tokens": 86, "output_tokens": 100},
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify compaction blocks are extracted
    assert compaction_blocks is not None
    assert len(compaction_blocks) == 1
    assert compaction_blocks[0]["type"] == "compaction"
    assert "Summary of the conversation" in compaction_blocks[0]["content"]

    # Verify text content is extracted
    assert "I don't have access to real-time data" in text


def test_compaction_block_in_provider_specific_fields():
    """
    Test that compaction blocks are included in provider_specific_fields.
    """
    import httpx

    from litellm.types.utils import ModelResponse

    config = AnthropicConfig()

    completion_response = {
        "id": "msg_compaction_provider_fields",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-4-6",
        "content": [
            {
                "type": "compaction",
                "content": "Summary of the conversation: The user requested help building a web scraper...",
            },
            {"type": "text", "text": "Here is the response."},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 50, "output_tokens": 25},
    }

    raw_response = httpx.Response(status_code=200, headers={})
    model_response = ModelResponse()

    result = config.transform_parsed_response(
        completion_response=completion_response,
        raw_response=raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    # Verify compaction_blocks is in provider_specific_fields
    provider_fields = result.choices[0].message.provider_specific_fields
    assert provider_fields is not None
    assert "compaction_blocks" in provider_fields
    assert len(provider_fields["compaction_blocks"]) == 1
    assert provider_fields["compaction_blocks"][0]["type"] == "compaction"
    assert "Summary of the conversation" in provider_fields["compaction_blocks"][0]["content"]


def test_multiple_compaction_blocks():
    """
    Test that multiple compaction blocks are all extracted.
    """
    config = AnthropicConfig()

    completion_response = {
        "content": [
            {"type": "compaction", "content": "First summary..."},
            {"type": "text", "text": "Some text."},
            {"type": "compaction", "content": "Second summary..."},
        ]
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify both compaction blocks are extracted
    assert compaction_blocks is not None
    assert len(compaction_blocks) == 2
    assert compaction_blocks[0]["content"] == "First summary..."
    assert compaction_blocks[1]["content"] == "Second summary..."


@pytest.mark.parametrize(
    "messages_api,gateway,native_endpoint",
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (True, True, True),
    ],
)
async def test_native_compaction_wire_roundtrip(
    messages_api: bool,
    gateway: bool,
    native_endpoint: bool,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
    monkeypatch.setattr(litellm.anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", None)
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", False)
    block: Final = {"type": "compaction", "content": "Exact summary", "signature": "opaque-signature"}
    operation: Final = {"type": "summarize", "instructions": "Keep identifiers"}
    usage: Final = {
        "input_tokens": 0,
        "output_tokens": 0,
        "iterations": [{"type": "compaction", "input_tokens": 103, "output_tokens": 165}],
    }
    chat_wire: Final = gateway and not native_endpoint
    base: Final = "https://gateway.test/v1" if gateway else "https://api.anthropic.com/v1"
    route: Final = respx_mock.post(f"{base}/{'chat/completions' if chat_wire else 'messages'}")

    def respond(request: httpx.Request) -> httpx.Response:
        payload: Final = json.loads(request.content)
        assert len(request.headers.get_list("anthropic-beta")) == 1
        assert {value.strip() for value in request.headers["anthropic-beta"].split(",")} == {
            "compact-2026-09-04",
            "interleaved-thinking-2025-05-14",
        }
        if "compaction" in payload:
            assert payload["compaction"] == operation
        else:
            assert payload["messages"][0] == {"role": "assistant", "content": [block]}
        body: Final = (
            {
                "id": "chatcmpl_compact",
                "object": "chat.completion",
                "created": 1,
                "model": "claude-sonnet-5",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "provider_specific_fields": {"compaction_blocks": [block]},
                        },
                    }
                ],
                "usage": {"prompt_tokens": 103, "completion_tokens": 165, "total_tokens": 268},
            }
            if chat_wire
            else {
                "id": "msg_compact",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5",
                "content": [block],
                "stop_reason": "compaction",
                "usage": usage,
            }
        )
        return httpx.Response(200, json=body)

    route.mock(side_effect=respond)
    call: Final = python_messages.anthropic_messages if messages_api else litellm.acompletion
    params: Final = dict(
        model=f"{'openai/' if gateway else ''}anthropic/claude-sonnet-5",
        api_key="test",
        max_tokens=512,
        api_base=base if gateway else "https://api.anthropic.com",
        extra_headers={"Anthropic-Beta": f"interleaved-thinking-2025-05-14{',compact-2026-09-04' if gateway else ''}"},
        model_info={"supported_endpoints": ["/v1/messages"]} if native_endpoint else {},
    )
    response: Final = await call(
        messages=[{"role": "user", "content": "Remember identifiers"}], compaction=operation, **params
    )
    message: Final = response if messages_api else response.choices[0].message.model_dump()
    blocks: Final = message["content"] if messages_api else message["provider_specific_fields"]["compaction_blocks"]
    assert blocks == [block]
    if messages_api:
        assert response["stop_reason"] == "compaction"
        if not chat_wire:
            assert response["usage"] == usage
    if not gateway:
        replay: Final = {"role": "assistant", "content": blocks} if messages_api else message
        await call(messages=[replay, {"role": "user", "content": "Continue"}], **params)
    assert route.call_count == (1 if gateway else 2)


def test_compaction_block_request_transformation():
    """
    Test that compaction blocks from provider_specific_fields are correctly
    transformed back to Anthropic format in requests.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        anthropic_messages_pt,
    )

    messages = [
        {"role": "user", "content": "What is the weather in San Francisco?"},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "I don't have access to real-time data."}],
            "provider_specific_fields": {
                "compaction_blocks": [
                    {
                        "type": "compaction",
                        "content": "Summary of the conversation: The user requested help building a web scraper...",
                    }
                ]
            },
        },
        {"role": "user", "content": "What about New York?"},
    ]

    result = anthropic_messages_pt(messages=messages, model="claude-opus-4-6", llm_provider="anthropic")

    # Find the assistant message
    assistant_message = None
    for msg in result:
        if msg["role"] == "assistant":
            assistant_message = msg
            break

    assert assistant_message is not None
    assert "content" in assistant_message
    assert isinstance(assistant_message["content"], list)

    # Verify compaction block is at the beginning
    assert assistant_message["content"][0]["type"] == "compaction"
    assert "Summary of the conversation" in assistant_message["content"][0]["content"]

    # Verify text content follows
    text_blocks = [c for c in assistant_message["content"] if c.get("type") == "text"]
    assert len(text_blocks) > 0
    assert "I don't have access to real-time data" in text_blocks[0]["text"]


def test_compaction_with_context_management():
    """
    Test that compaction works with context_management parameter.
    """
    config = AnthropicConfig()

    messages = [{"role": "user", "content": "Hello"}]
    optional_params = {
        "context_management": {"edits": [{"type": "compact_20260112"}]},
        "max_tokens": 100,
    }

    result = config.transform_request(
        model="claude-opus-4-6",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    # Verify context_management is included
    assert "context_management" in result
    assert result["context_management"]["edits"][0]["type"] == "compact_20260112"


def test_compaction_block_with_other_content_types():
    """
    Test that compaction blocks work alongside other content types like thinking blocks and tool calls.
    """
    config = AnthropicConfig()

    completion_response = {
        "content": [
            {"type": "compaction", "content": "Summary of previous conversation..."},
            {"type": "thinking", "thinking": "Let me think about this..."},
            {"type": "text", "text": "Based on my analysis..."},
            {
                "type": "tool_use",
                "id": "toolu_123",
                "name": "get_weather",
                "input": {"location": "San Francisco"},
            },
        ]
    }

    (
        text,
        citations,
        thinking_blocks,
        reasoning_content,
        tool_calls,
        web_search_results,
        tool_results,
        compaction_blocks,
    ) = config.extract_response_content(completion_response)

    # Verify all content types are extracted
    assert compaction_blocks is not None
    assert len(compaction_blocks) == 1
    assert thinking_blocks is not None
    assert len(thinking_blocks) == 1
    assert "Based on my analysis" in text
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "get_weather"


def test_map_openai_context_management_to_anthropic():
    """
    Test mapping OpenAI Responses API context_management format to Anthropic format.
    """
    config = AnthropicConfig()

    # Test OpenAI list format with compaction
    openai_format = [{"type": "compaction", "compact_threshold": 200000}]
    result = config.map_openai_context_management_to_anthropic(openai_format)

    assert result is not None
    assert "edits" in result
    assert len(result["edits"]) == 1
    assert result["edits"][0]["type"] == "compact_20260112"
    assert result["edits"][0]["trigger"]["type"] == "input_tokens"
    assert result["edits"][0]["trigger"]["value"] == 200000

    # Test OpenAI format with instructions
    openai_format_with_instructions = [
        {
            "type": "compaction",
            "compact_threshold": 150000,
            "instructions": "Focus on preserving code snippets",
        }
    ]
    result = config.map_openai_context_management_to_anthropic(openai_format_with_instructions)

    assert result is not None
    assert result["edits"][0]["trigger"]["value"] == 150000
    assert result["edits"][0]["instructions"] == "Focus on preserving code snippets"

    # Test Anthropic format (should pass through)
    anthropic_format = {
        "edits": [
            {
                "type": "compact_20260112",
                "trigger": {"type": "input_tokens", "value": 150000},
            }
        ]
    }
    result = config.map_openai_context_management_to_anthropic(anthropic_format)

    assert result == anthropic_format


def test_map_openai_params_with_context_management():
    """
    Test that map_openai_params correctly transforms context_management from OpenAI to Anthropic format.
    """
    config = AnthropicConfig()

    # Test with OpenAI list format
    non_default_params = {"context_management": [{"type": "compaction", "compact_threshold": 200000}]}
    optional_params = {}

    result = config.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="claude-opus-4-6",
        drop_params=False,
    )

    assert "context_management" in result
    assert "edits" in result["context_management"]
    assert result["context_management"]["edits"][0]["type"] == "compact_20260112"
    assert result["context_management"]["edits"][0]["trigger"]["value"] == 200000

    # Test with Anthropic dict format (should pass through)
    non_default_params_anthropic = {
        "context_management": {
            "edits": [
                {
                    "type": "compact_20260112",
                    "trigger": {"type": "input_tokens", "value": 150000},
                    "instructions": "Focus on preserving code",
                }
            ]
        }
    }
    optional_params = {}

    result = config.map_openai_params(
        non_default_params=non_default_params_anthropic,
        optional_params=optional_params,
        model="claude-opus-4-6",
        drop_params=False,
    )

    assert "context_management" in result
    assert result["context_management"] == non_default_params_anthropic["context_management"]


def test_cache_control_in_supported_params():
    """
    Test that cache_control is listed as a supported OpenAI param for Anthropic.
    """
    config = AnthropicConfig()
    params = config.get_supported_openai_params(model="claude-sonnet-4-20250514")
    assert "cache_control" in params


def test_map_openai_params_with_cache_control():
    """
    Test that map_openai_params correctly passes through top-level cache_control
    for Anthropic's automatic prompt caching.
    """
    config = AnthropicConfig()

    non_default_params = {"cache_control": {"type": "ephemeral"}}
    optional_params = {}

    result = config.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="claude-sonnet-4-20250514",
        drop_params=False,
    )

    assert "cache_control" in result
    assert result["cache_control"] == {"type": "ephemeral"}


def test_map_openai_params_cache_control_ignored_when_not_dict():
    """
    Test that cache_control is ignored when it is not a dict.
    """
    config = AnthropicConfig()

    non_default_params = {"cache_control": "ephemeral"}
    optional_params = {}

    result = config.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="claude-sonnet-4-20250514",
        drop_params=False,
    )

    assert "cache_control" not in result


def test_transform_request_includes_cache_control():
    """
    Test that transform_request includes top-level cache_control in the request body.
    """
    config = AnthropicConfig()

    messages = [{"role": "user", "content": "Hello"}]
    optional_params = {
        "max_tokens": 100,
        "cache_control": {"type": "ephemeral"},
    }

    result = config.transform_request(
        model="claude-sonnet-4-20250514",
        messages=messages,
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert "cache_control" in result
    assert result["cache_control"] == {"type": "ephemeral"}


def _anthropic_body(messages: list, litellm_params: dict | None = None, tools: list | None = None) -> dict:
    return AnthropicConfig().transform_request(
        model="claude-sonnet-5-5",
        messages=messages,
        optional_params={"max_tokens": 100, **({"tools": tools} if tools else {})},
        litellm_params=litellm_params or {},
        headers={},
    )


def test_transform_request_carries_prompt_cache_breakpoint_to_cache_control():
    body: Final = _anthropic_body(
        [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "You are terse.", "prompt_cache_breakpoint": {"mode": "explicit"}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello", "prompt_cache_breakpoint": {"mode": "explicit"}},
                    {
                        "type": "text",
                        "text": "Bye",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        "prompt_cache_breakpoint": {"mode": "explicit"},
                    },
                ],
            },
        ]
    )

    assert body["system"] == [{"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}}]
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Bye", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            ],
        }
    ]


@pytest.mark.parametrize(
    "marker, expected_block",
    [
        ({"mode": "explicit", "ttl": "30m"}, {"type": "text", "text": "Hello", "cache_control": {"type": "ephemeral"}}),
        ({"mode": "implicit"}, {"type": "text", "text": "Hello"}),
    ],
)
def test_transform_request_prompt_cache_breakpoint_without_claude_equivalent(marker, expected_block):
    messages: Final = [
        {"role": "user", "content": [{"type": "text", "text": "Hello", "prompt_cache_breakpoint": marker}]}
    ]

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params"):
        _anthropic_body(copy.deepcopy(messages))

    body: Final = _anthropic_body(messages, litellm_params={"drop_params": True})
    assert body["messages"] == [{"role": "user", "content": [expected_block]}]


def test_transform_request_names_the_marker_ttl_rule_for_a_ttl_only_claude_takes():
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "1h"}}
            ],
        }
    ]

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="optional ttl of '30m' or '12h'"):
        _anthropic_body(messages)


def test_transform_request_keeps_the_first_and_last_prompt_cache_breakpoints_within_the_cap():
    client_marked_part: Final = {"type": "text", "text": "part 0", "cache_control": {"type": "ephemeral"}}
    marked_parts: Final = [
        {"type": "text", "text": f"part {index}", "prompt_cache_breakpoint": {"mode": "explicit"}}
        for index in range(1, 5)
    ]
    messages: Final = [{"role": "user", "content": [client_marked_part, *marked_parts]}]
    tools: Final = [{"name": "lookup", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}]

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="at most 4 cache breakpoints"):
        _anthropic_body(copy.deepcopy(messages), tools=copy.deepcopy(tools))

    body: Final = _anthropic_body(messages, litellm_params={"drop_params": True}, tools=tools)
    assert [part.get("cache_control") for part in body["messages"][0]["content"]] == [
        {"type": "ephemeral"},
        {"type": "ephemeral"},
        None,
        None,
        {"type": "ephemeral"},
    ]
    assert body["tools"][0]["cache_control"] == {"type": "ephemeral"}


def test_transform_request_counts_a_cache_marked_tool_search_tool_toward_the_cap():
    config: Final = AnthropicConfig()
    optional_params: Final = config.map_openai_params(
        non_default_params={
            "max_tokens": 100,
            "tools": [
                {
                    "type": "tool_search_tool_regex_20251119",
                    "name": "tool_search_tool_regex",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        optional_params={},
        model="claude-sonnet-5-5",
        drop_params=False,
    )
    marked_turns: Final = [
        {
            "role": "user",
            "content": [{"type": "text", "text": f"turn {index}", "prompt_cache_breakpoint": {"mode": "explicit"}}],
        }
        for index in range(4)
    ]

    def body(litellm_params: dict) -> dict:
        return config.transform_request(
            model="claude-sonnet-5-5",
            messages=copy.deepcopy(marked_turns),
            optional_params=copy.deepcopy(optional_params),
            litellm_params=litellm_params,
            headers={},
        )

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="this request has 5"):
        body({})

    capped: Final = body({"drop_params": True})
    assert capped["tools"][0]["cache_control"] == {"type": "ephemeral"}
    sent_parts: Final = itertools.chain.from_iterable(message["content"] for message in capped["messages"])
    assert [part.get("cache_control") for part in sent_parts] == [
        {"type": "ephemeral"},
        {"type": "ephemeral"},
        None,
        {"type": "ephemeral"},
    ]


@pytest.mark.parametrize(
    "unsent_marks",
    [
        pytest.param(
            [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Noted.", "prompt_cache_breakpoint": {"mode": "explicit"}}],
                }
            ],
            id="assistant_part",
        ),
        pytest.param(
            [{"role": "user", "content": "Also this.", "prompt_cache_breakpoint": {"mode": "explicit"}}],
            id="message_level",
        ),
    ],
)
def test_transform_request_caps_only_the_marks_claude_receives(unsent_marks: list[dict]):
    marked_parts: Final = [
        {"type": "text", "text": f"part {index}", "prompt_cache_breakpoint": {"mode": "explicit"}} for index in range(4)
    ]

    body: Final = _anthropic_body(
        [{"role": "user", "content": marked_parts}, *unsent_marks, {"role": "user", "content": "Go on."}]
    )

    sent_marks: Final = [
        part.get("cache_control")
        for part in itertools.chain.from_iterable(message["content"] for message in body["messages"])
        if isinstance(part, dict)
    ]
    assert sent_marks.count({"type": "ephemeral"}) == 4


def test_compaction_block_empty_list_not_added():
    """
    Test that empty compaction_blocks list is not added to provider_specific_fields.
    """
    import httpx

    from litellm.types.utils import ModelResponse

    config = AnthropicConfig()

    # Response without compaction blocks
    completion_response = {
        "id": "msg_no_compaction",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-4-6",
        "content": [{"type": "text", "text": "Just a regular response."}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }

    raw_response = httpx.Response(status_code=200, headers={})
    model_response = ModelResponse()

    result = config.transform_parsed_response(
        completion_response=completion_response,
        raw_response=raw_response,
        model_response=model_response,
        json_mode=False,
        prefix_prompt=None,
    )

    # Verify compaction_blocks is not in provider_specific_fields when there are none
    provider_fields = result.choices[0].message.provider_specific_fields
    if provider_fields:
        assert "compaction_blocks" not in provider_fields or provider_fields.get("compaction_blocks") is None


def test_fast_mode_beta_header():
    """
    Test that fast mode correctly adds the fast-mode-2026-02-01 beta header.
    """
    config = AnthropicConfig()

    headers = {}
    optional_params = {"speed": "fast"}

    result_headers = config.update_headers_with_optional_anthropic_beta(
        headers=headers, optional_params=optional_params
    )

    assert "anthropic-beta" in result_headers
    assert "fast-mode-2026-02-01" in result_headers["anthropic-beta"]


def test_fast_mode_with_other_beta_headers():
    """
    Test that fast mode beta header is combined with other beta headers.
    """
    config = AnthropicConfig()

    headers = {}
    optional_params = {"speed": "fast", "output_format": {"type": "json_object"}}

    result_headers = config.update_headers_with_optional_anthropic_beta(
        headers=headers, optional_params=optional_params
    )

    assert "anthropic-beta" in result_headers
    assert "fast-mode-2026-02-01" in result_headers["anthropic-beta"]
    assert "structured-outputs-2025-11-13" in result_headers["anthropic-beta"]


def test_fast_mode_usage_calculation():
    """
    Test that fast mode speed parameter is passed through to usage object.
    """
    config = AnthropicConfig()

    usage_object = {
        "input_tokens": 1000,
        "output_tokens": 500,
    }

    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None, speed="fast")

    assert usage.prompt_tokens == 1000
    assert usage.completion_tokens == 500
    assert hasattr(usage, "speed")
    assert usage.speed == "fast"


_FAST_MODE_ROW: Final = {
    "litellm_provider": "anthropic",
    "mode": "chat",
    "input_cost_per_token": 5e-06,
    "output_cost_per_token": 2.5e-05,
    "provider_specific_entry": {"fast": 1.1, "us": 1.2},
}


@pytest.mark.parametrize(
    "served, multiplier",
    [({"speed": "fast"}, 1.1), ({"speed": "fast", "inference_geo": "us"}, 1.1 * 1.2), ({"inference_geo": "US"}, 1.2)],
    ids=["fast", "fast-and-us", "geo-is-case-folded"],
)
def test_fast_mode_and_inference_geo_multiply_the_row_rates(served: Mapping[str, str], multiplier: float):
    """``speed: fast`` and ``inference_geo`` multiply both directions by the factors the row's
    ``provider_specific_entry`` lists for them."""
    from litellm.cost.chat.providers.anthropic import cost_per_token
    from litellm.types.utils import ModelInfo, Usage

    row: Final = cast(ModelInfo, _FAST_MODE_ROW)
    plain: Final = cost_per_token(
        model="claude-opus-4-6", usage=Usage(prompt_tokens=1000, completion_tokens=1000), model_info=row
    )
    uplifted: Final = cost_per_token(
        model="claude-opus-4-6",
        usage=Usage(prompt_tokens=1000, completion_tokens=1000, **served),
        model_info=row,
    )

    assert plain == (1000 * 5e-06, 1000 * 2.5e-05)
    assert uplifted == pytest.approx((plain[0] * multiplier, plain[1] * multiplier), rel=1e-12)


def test_an_unreadable_provider_specific_entry_drops_both_uplifts():
    """Main's ``except Exception: pass`` around the uplifts: a geo factor ``float()`` rejects drops the speed
    uplift too, so the call bills at the plain row rates."""
    from litellm.cost.chat.providers.anthropic import cost_per_token
    from litellm.types.utils import ModelInfo, Usage

    row: Final = cast(ModelInfo, {**_FAST_MODE_ROW, "provider_specific_entry": {"fast": 1.1, "us": "high"}})

    assert cost_per_token(
        model="claude-opus-4-6",
        usage=Usage(prompt_tokens=1000, completion_tokens=1000, speed="fast", inference_geo="us"),
        model_info=row,
    ) == (1000 * 5e-06, 1000 * 2.5e-05)


def test_a_reported_web_search_keeps_the_speed_uplift_of_an_overriding_row(monkeypatch: pytest.MonkeyPatch):
    """``cost_per_token`` never bills the search fee, so a web search the usage reports must not change the price,
    even when the catalog row the model names lists no search price."""
    from litellm.cost.chat.providers.anthropic import cost_per_token
    from litellm.types.utils import ModelInfo, Usage

    monkeypatch.setattr(litellm, "model_cost", {**litellm.model_cost, "claude-probe-unsearched": _FAST_MODE_ROW})
    row: Final = cast(ModelInfo, {**_FAST_MODE_ROW, "provider_specific_entry": {"fast": 6.0}})

    plain: Final = cost_per_token(
        model="claude-probe-unsearched", usage=Usage(prompt_tokens=1000, completion_tokens=1000), model_info=row
    )
    searched: Final = cost_per_token(
        model="claude-probe-unsearched",
        usage=Usage(
            prompt_tokens=1000, completion_tokens=1000, speed="fast", server_tool_use={"web_search_requests": 2}
        ),
        model_info=row,
    )

    assert searched == pytest.approx((plain[0] * 6.0, plain[1] * 6.0), rel=1e-12)


def test_a_model_rust_leaves_to_python_still_bills_its_speed_uplift():
    """A model only a ``fallback_generalizations`` rule prices is left to Python, which applies the rule's uplift."""
    from litellm.cost.chat.providers.anthropic import cost_per_token
    from litellm.litellm_core_utils.fallback_generalizations import (
        get_fallback_generalization_rules,
        set_fallback_generalizations,
    )
    from litellm.types.utils import Usage

    previous: Final = list(get_fallback_generalization_rules())
    rule: Final = {key: value for key, value in _FAST_MODE_ROW.items() if key != "litellm_provider"}
    set_fallback_generalizations([{"name": "probe", "pattern": "^claude-probe-rule-", "model_info": rule}])
    try:
        plain: Final = cost_per_token(
            model="claude-probe-rule-1", usage=Usage(prompt_tokens=1000, completion_tokens=1000)
        )
        fast: Final = cost_per_token(
            model="claude-probe-rule-1", usage=Usage(prompt_tokens=1000, completion_tokens=1000, speed="fast")
        )
    finally:
        set_fallback_generalizations(previous)

    assert plain[0] > 0
    assert fast == pytest.approx((plain[0] * 1.1, plain[1] * 1.1), rel=1e-12)


def test_calculate_usage_captures_service_tier():
    """
    Anthropic returns the assigned service tier on the response usage object
    (e.g. ``"priority"``). It must be surfaced on the Usage object so it is
    visible in logs and used to select tier-specific pricing.
    """
    config = AnthropicConfig()

    usage_object = {
        "input_tokens": 410,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": 585,
        "service_tier": "priority",
    }

    usage = config.calculate_usage(usage_object=usage_object, reasoning_content=None)

    assert usage.service_tier == "priority"


def test_calculate_usage_service_tier_defaults_to_none():
    """A response without a service tier must not invent one."""
    config = AnthropicConfig()

    usage = config.calculate_usage(
        usage_object={"input_tokens": 10, "output_tokens": 5},
        reasoning_content=None,
    )

    assert usage.service_tier is None


@pytest.mark.parametrize("provider", ["anthropic", "azure_ai"])
@pytest.mark.parametrize(
    ("openai_tier", "anthropic_tier"),
    [("auto", "auto"), ("default", "standard_only"), ("standard_only", "standard_only")],
)
def test_service_tier_reaches_anthropic_request_body(provider, openai_tier, anthropic_tier):
    optional_params: Final = litellm.utils.get_optional_params(
        model="claude-sonnet-4-6", custom_llm_provider=provider, service_tier=openai_tier
    )

    body: Final = AnthropicConfig().transform_request(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert body["service_tier"] == anthropic_tier


@pytest.mark.parametrize("tier", ["flex", "priority", "fast", "scale"])
def test_service_tier_without_anthropic_equivalent_raises_with_drop_params_hint(monkeypatch, tier):
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params") as exc_info:
        litellm.utils.get_optional_params(model="claude-sonnet-4-6", custom_llm_provider="anthropic", service_tier=tier)

    assert exc_info.value.status_code == 400
    assert "`drop_params: true` under `litellm_settings`" in str(exc_info.value)


def test_service_tier_without_anthropic_equivalent_dropped_with_drop_params(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)

    optional_params: Final = litellm.utils.get_optional_params(
        model="claude-sonnet-4-6", custom_llm_provider="anthropic", service_tier="flex", drop_params=True
    )

    assert "service_tier" not in optional_params


@pytest.mark.parametrize(
    ("provider", "model"),
    [("bedrock", "invoke/us.anthropic.claude-sonnet-4-6"), ("vertex_ai", "claude-sonnet-4-6")],
)
def test_service_tier_still_rejected_for_claude_hosts_that_400_on_it(monkeypatch, provider, model):
    monkeypatch.setattr(litellm, "drop_params", False)

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="service_tier"):
        litellm.utils.get_optional_params(model=model, custom_llm_provider=provider, service_tier="auto")


def test_bedrock_invoke_service_tier_opt_in_is_sent_untranslated():
    optional_params: Final = litellm.utils.get_optional_params(
        model="invoke/us.anthropic.claude-sonnet-4-6",
        custom_llm_provider="bedrock",
        service_tier="default",
        allowed_openai_params=["service_tier"],
    )

    assert optional_params["service_tier"] == "default"


def test_fast_mode_parameter_in_supported_params():
    """
    Test that 'speed' is in the list of supported OpenAI params.
    """
    config = AnthropicConfig()

    supported_params = config.get_supported_openai_params(model="claude-opus-4-6")

    assert "speed" in supported_params


def test_fast_mode_parameter_mapping():
    """
    Test that speed parameter is correctly mapped in map_openai_params.
    """
    config = AnthropicConfig()

    non_default_params = {"speed": "fast"}
    optional_params = {}

    result = config.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="claude-opus-4-6",
        drop_params=False,
    )

    assert "speed" in result
    assert result["speed"] == "fast"


@pytest.mark.parametrize("model", ["claude-sonnet-4-6", "claude-opus-4-7"])
def test_anthropic_drop_params_strips_speed_for_unsupported_models(model: str):
    """``drop_params=True`` strips ``speed`` for models without fast mode."""
    config = AnthropicConfig()
    messages = [{"role": "user", "content": "Hello"}]

    original = litellm.drop_params
    litellm.drop_params = True
    try:
        result = config.transform_request(
            model=model,
            messages=messages,
            optional_params={"speed": "fast", "max_tokens": 1024},
            litellm_params={},
            headers={},
        )
    finally:
        litellm.drop_params = original

    assert "speed" not in result


def test_anthropic_drop_params_keeps_speed_for_supporting_models():
    """``drop_params=True`` must not strip ``speed`` on Opus fast-mode models."""
    config = AnthropicConfig()
    messages = [{"role": "user", "content": "Hello"}]

    original = litellm.drop_params
    litellm.drop_params = True
    try:
        result = config.transform_request(
            model="claude-opus-4-6",
            messages=messages,
            optional_params={"speed": "fast", "max_tokens": 1024},
            litellm_params={},
            headers={},
        )
    finally:
        litellm.drop_params = original

    assert result.get("speed") == "fast"


def test_speed_raises_clean_error_without_drop_params(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AnthropicConfig()

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params"):
        config.map_openai_params(
            non_default_params={"speed": "fast"},
            optional_params={},
            model="claude-sonnet-4-6",
            drop_params=False,
        )


def test_map_openai_params_max_tokens_normalized_to_int():
    """
    Test that map_openai_params normalizes max_tokens to an integer (e.g. 0.7 -> 1).
    """
    config = AnthropicConfig()

    non_default_params = {"max_tokens": 0.7}
    optional_params = {}

    result = config.map_openai_params(
        non_default_params=non_default_params,
        optional_params=optional_params,
        model="claude-3-5-sonnet-20241022",
        drop_params=False,
    )

    assert "max_tokens" in result
    assert result["max_tokens"] == 1


# ========================================================================
# Tool schema normalization tests
# ========================================================================


def test_map_tool_helper_enforces_object_type_when_missing():
    """
    Anthropic requires input_schema.type to be "object". When an OpenAI tool
    has parameters without a 'type' field (common with MCP servers), LiteLLM
    should inject type:"object" before forwarding to Anthropic.

    Without this fix, Anthropic rejects with:
        tools.N.custom.input_schema.type: Input should be 'object'
    """
    config = AnthropicConfig()

    # Tool with parameters that has properties but no 'type' field
    tool = {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search for code patterns",
            "parameters": {
                "properties": {"query": {"type": "string", "description": "Search query"}},
                "required": ["query"],
            },
        },
    }

    original_params = tool["function"]["parameters"].copy()
    result, _ = config.map_tool_helper(tool)
    assert result is not None
    assert result["input_schema"]["type"] == "object"
    assert "properties" in result["input_schema"]
    assert "query" in result["input_schema"]["properties"]
    # Original parameters dict must not be modified in place
    assert tool["function"]["parameters"] == original_params, (
        "parameters dict was mutated; _map_tool_helper should not modify caller data"
    )


def test_map_tool_helper_enforces_object_type_when_wrong_type():
    """
    If a tool schema has type:"string" or type:"array" at the root level,
    LiteLLM should normalize it to type:"object" for Anthropic compatibility.
    """
    config = AnthropicConfig()

    tool = {
        "type": "function",
        "function": {
            "name": "echo",
            "description": "Echo input",
            "parameters": {
                "type": "string",
                "description": "The input to echo",
            },
        },
    }

    original_params = tool["function"]["parameters"].copy()
    result, _ = config.map_tool_helper(tool)
    assert result is not None
    assert result["input_schema"]["type"] == "object"
    assert result["input_schema"].get("properties") == {}, (
        "properties should be injected as {} when schema has non-object type and no properties key"
    )
    # Original parameters dict must not be modified in place
    assert tool["function"]["parameters"] == original_params, (
        "parameters dict was mutated; _map_tool_helper should not modify caller data"
    )


def test_map_tool_helper_preserves_valid_object_schema():
    """
    When a tool schema already has type:"object", it should be preserved
    without modification.
    """
    config = AnthropicConfig()

    tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                },
                "required": ["city"],
            },
        },
    }

    result, _ = config.map_tool_helper(tool)
    assert result is not None
    assert result["input_schema"]["type"] == "object"
    assert "city" in result["input_schema"]["properties"]
    assert result["input_schema"]["required"] == ["city"]


def test_map_tool_helper_empty_parameters_get_default():
    """
    When parameters is entirely missing, the existing default should still
    produce a valid {type:"object", properties:{}} schema.
    """
    config = AnthropicConfig()

    tool = {
        "type": "function",
        "function": {
            "name": "no_params_tool",
            "description": "Tool with no parameters",
        },
    }

    result, _ = config.map_tool_helper(tool)
    assert result is not None
    assert result["input_schema"]["type"] == "object"
    assert result["input_schema"].get("properties") == {}


def test_extract_response_content_thinking_block_null_thinking():
    """
    Test that thinking blocks are not dropped when the 'thinking' field is null
    or missing. Regression test for https://github.com/BerriAI/litellm/issues/24026
    """
    config = AnthropicConfig()

    # Case 1: thinking key is explicitly null
    completion_response_null = {
        "content": [
            {"type": "thinking", "thinking": None, "signature": "sig123"},
            {"type": "text", "text": "Hello"},
        ]
    }
    text, _, thinking_blocks, _, _, _, _, _ = config.extract_response_content(completion_response_null)
    assert thinking_blocks is not None, "thinking blocks should not be None when thinking=null"
    assert len(thinking_blocks) == 1
    assert "Hello" in text

    # Case 2: thinking key is absent entirely
    completion_response_missing = {
        "content": [
            {"type": "thinking", "signature": "sig456"},
            {"type": "text", "text": "World"},
        ]
    }
    text, _, thinking_blocks, _, _, _, _, _ = config.extract_response_content(completion_response_missing)
    assert thinking_blocks is not None, "thinking blocks should not be None when thinking key is absent"
    assert len(thinking_blocks) == 1
    assert "World" in text

    # Case 3: thinking key has actual content (should still work)
    completion_response_text = {
        "content": [
            {"type": "thinking", "thinking": "Let me think...", "signature": "sig789"},
            {"type": "text", "text": "Done"},
        ]
    }
    text, _, thinking_blocks, _, _, _, _, _ = config.extract_response_content(completion_response_text)
    assert thinking_blocks is not None
    assert len(thinking_blocks) == 1
    assert thinking_blocks[0]["thinking"] == "Let me think..."
    assert "Done" in text


def test_advisor_tool_map_tool_helper():
    """advisor_20260301 tool type should not raise ValueError."""
    config = AnthropicConfig()
    tool = {
        "type": "advisor_20260301",
        "name": "advisor",
        "model": "claude-opus-4-6",
    }
    returned_tool, mcp_server = config.map_tool_helper(tool)  # type: ignore
    assert returned_tool is not None
    assert returned_tool["type"] == "advisor_20260301"
    assert returned_tool["model"] == "claude-opus-4-6"
    assert mcp_server is None


@pytest.mark.parametrize(
    ("team_id", "advisor_model", "sent_model"),
    [
        (None, "code/claude-opus-4-8", "claude-opus-4-8"),
        ("team-a", "code/claude-opus-4-8", "claude-opus-4-8"),
        ("team-a", "team-advisor", "claude-opus-4-7"),
        ("team-b", "team-advisor", "claude-opus-4-6"),
        ("team-c", "team-advisor", "team-advisor"),
        (None, "team-advisor", "team-advisor"),
    ],
)
def test_advisor_tool_on_chat_completions_reaches_anthropic_with_the_model_its_proxy_model_group_serves(
    monkeypatch: pytest.MonkeyPatch, team_id: str | None, advisor_model: str, sent_model: str
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm import Router

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {"model_name": "code/claude-opus-4-8", "litellm_params": {"model": "anthropic/claude-opus-4-8"}},
                {
                    "model_name": "model_name_team-a_1",
                    "litellm_params": {"model": "anthropic/claude-opus-4-7"},
                    "model_info": {"team_id": "team-a", "team_public_model_name": "team-advisor"},
                },
                {
                    "model_name": "model_name_team-b_1",
                    "litellm_params": {"model": "anthropic/claude-opus-4-6"},
                    "model_info": {"team_id": "team-b", "team_public_model_name": "team-advisor"},
                },
            ]
        ),
    )
    config: Final = AnthropicConfig()
    advisor_tool: Final = {"type": "advisor_20260301", "name": "advisor", "model": advisor_model, "max_uses": 2}

    request: Final = config.transform_request(
        model="claude-sonnet-5",
        messages=[{"role": "user", "content": "is 91 prime"}],
        optional_params=config.map_openai_params(
            non_default_params={"tools": [advisor_tool]},
            optional_params={},
            model="claude-sonnet-5",
            drop_params=False,
        ),
        litellm_params={"metadata": {"user_api_key_team_id": team_id}},
        headers={},
    )

    assert request["tools"] == [{**advisor_tool, "model": sent_model}]


def test_advisor_tool_map_tool_helper_with_optional_fields():
    """advisor_20260301 tool with max_uses and caching should be mapped correctly."""
    config = AnthropicConfig()
    tool = {
        "type": "advisor_20260301",
        "name": "advisor",
        "model": "claude-opus-4-6",
        "max_uses": 3,
        "caching": {"type": "ephemeral", "ttl": "5m"},
    }
    returned_tool, _ = config.map_tool_helper(tool)  # type: ignore
    assert returned_tool is not None
    assert returned_tool["max_uses"] == 3
    assert returned_tool["caching"] == {"type": "ephemeral", "ttl": "5m"}


def test_advisor_tool_map_tool_helper_missing_model():
    """advisor_20260301 without model should answer 400."""
    config = AnthropicConfig()
    tool = {"type": "advisor_20260301", "name": "advisor"}
    with pytest.raises(litellm.utils.UnsupportedParamsError, match="valid model"):
        config.map_tool_helper(tool)  # type: ignore


def test_advisor_beta_header_injected():
    """advisor-tool-2026-03-01 beta header is auto-injected when advisor tool is present."""
    config = AnthropicConfig()
    headers: dict = {}
    optional_params = {
        "tools": [
            {
                "type": "advisor_20260301",
                "name": "advisor",
                "model": "claude-opus-4-6",
            }
        ]
    }
    result = config.update_headers_with_optional_anthropic_beta(headers, optional_params)
    assert ANTHROPIC_BETA_HEADER_VALUES.ADVISOR_TOOL_2026_03_01.value in result.get("anthropic-beta", "")


def test_advisor_beta_header_not_injected_without_tool():
    """advisor-tool-2026-03-01 beta header is NOT added when advisor tool is absent."""
    config = AnthropicConfig()
    headers: dict = {}
    optional_params: dict = {"tools": []}
    result = config.update_headers_with_optional_anthropic_beta(headers, optional_params)
    assert "advisor-tool-2026-03-01" not in result.get("anthropic-beta", "")


def test_advisor_tool_result_preserved_in_response():
    """advisor_tool_result blocks are preserved in tool_results (not dropped)."""
    config = AnthropicConfig()
    completion_response = {
        "content": [
            {"type": "text", "text": "Consulting advisor."},
            {
                "type": "server_tool_use",
                "id": "srvtoolu_abc123",
                "name": "advisor",
                "input": {},
            },
            {
                "type": "advisor_tool_result",
                "tool_use_id": "srvtoolu_abc123",
                "content": {
                    "type": "advisor_result",
                    "text": "Use a channel-based pattern.",
                },
            },
            {"type": "text", "text": "Here is the implementation."},
        ]
    }
    text, _, _, _, tool_calls, _, tool_results, _ = config.extract_response_content(completion_response)
    assert "Consulting advisor." in text
    assert "Here is the implementation." in text
    # server_tool_use (advisor) should be a tool_call
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "advisor"
    assert tool_calls[0]["id"] == "srvtoolu_abc123"
    # advisor_tool_result should be in tool_results
    assert tool_results is not None
    assert len(tool_results) == 1
    assert tool_results[0]["type"] == "advisor_tool_result"
    assert tool_results[0]["tool_use_id"] == "srvtoolu_abc123"


def test_messages_path_advisor_beta_header_injected():
    """advisor-tool-2026-03-01 beta header is auto-injected in /messages path."""
    config = AnthropicMessagesConfig()
    headers: dict = {}
    optional_params = {
        "tools": [
            {
                "type": "advisor_20260301",
                "name": "advisor",
                "model": "claude-opus-4-6",
            }
        ]
    }
    result = config._update_headers_with_anthropic_beta(headers, optional_params)
    assert "advisor-tool-2026-03-01" in result.get("anthropic-beta", "")


def test_messages_path_advisor_beta_header_preserved_when_user_sends_it():
    """Existing anthropic-beta headers are preserved and advisor header is merged."""
    config = AnthropicMessagesConfig()
    headers: dict = {"anthropic-beta": "advisor-tool-2026-03-01"}
    optional_params: dict = {"tools": []}
    result = config._update_headers_with_anthropic_beta(headers, optional_params)
    assert "advisor-tool-2026-03-01" in result.get("anthropic-beta", "")


def test_strip_advisor_blocks_when_no_advisor_tool():
    """
    Auto-strip removes server_tool_use(advisor) + advisor_tool_result blocks when
    advisor tool is absent, preventing Anthropic 400 on follow-up turns.
    """
    from litellm.llms.anthropic.common_utils import strip_advisor_blocks_from_messages

    messages = [
        {"role": "user", "content": "Build a worker pool."},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me consult the advisor."},
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_abc123",
                    "name": "advisor",
                    "input": {},
                },
                {
                    "type": "advisor_tool_result",
                    "tool_use_id": "srvtoolu_abc123",
                    "content": {"type": "advisor_result", "text": "Use channels."},
                },
                {"type": "text", "text": "Here is the implementation."},
            ],
        },
    ]
    result = strip_advisor_blocks_from_messages(messages, model="claude-opus-5-5")
    assistant_content = result[1]["content"]
    types = [b["type"] for b in assistant_content]
    assert "server_tool_use" not in types
    assert "advisor_tool_result" not in types
    assert "text" in types
    assert len(assistant_content) == 2


@pytest.mark.parametrize("drop_params", [False, True], ids=["kept-for-the-provider", "dropped-under-drop-params"])
def test_transform_request_drops_an_advisor_block_with_a_list_id_only_under_drop_params(drop_params: bool) -> None:
    list_id_result: Final = {"type": "advisor_tool_result", "tool_use_id": ["srvtoolu_01"], "content": "ok"}
    result: Final = AnthropicConfig().transform_request(
        model="claude-sonnet-5-5",
        messages=[
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "server_tool_use", "id": "srvtoolu_01", "name": "advisor", "input": {}},
                    list_id_result,
                    {"type": "text", "text": "done"},
                ],
            },
            {"role": "user", "content": "and now?"},
        ],
        optional_params={"max_tokens": 64},
        litellm_params={"drop_params": drop_params},
        headers={},
    )
    kept_types: Final = [block["type"] for block in result["messages"][1]["content"]]
    assert kept_types == (["text"] if drop_params else ["advisor_tool_result", "text"])


def test_strip_advisor_blocks_no_op_when_no_advisor_blocks():
    """strip_advisor_blocks_from_messages is a no-op when no advisor blocks exist."""
    from litellm.llms.anthropic.common_utils import strip_advisor_blocks_from_messages

    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Hi there"},
                {
                    "type": "tool_use",
                    "id": "toolu_abc",
                    "name": "get_weather",
                    "input": {"location": "SF"},
                },
            ],
        },
    ]
    original_content = [dict(b) for b in messages[1]["content"]]
    result = strip_advisor_blocks_from_messages(messages, model="claude-opus-5-5")
    assert result[1]["content"] == original_content


# ---------------------------------------------------------------------------
# Tool-name sanitization for Anthropic compatibility (^[a-zA-Z0-9_-]{1,128}$)
# Repro: Slack-bot agent sent an MCP tool named
# "github_openapi_mcp-actions/download-job-logs-for-workflow-run" which 400'd
# with `tools.N.custom.name: String should match pattern`.
# ---------------------------------------------------------------------------


def test_basic_sanitize_anthropic_tool_name_replaces_invalid_chars():
    from litellm.llms.anthropic.chat.transformation import (
        _basic_sanitize_anthropic_tool_name,
    )

    assert (
        _basic_sanitize_anthropic_tool_name("github_openapi_mcp-actions/download-job-logs-for-workflow-run")
        == "github_openapi_mcp-actions_download-job-logs-for-workflow-run"
    )
    # other punctuation
    assert _basic_sanitize_anthropic_tool_name("foo.bar:baz qux") == "foo_bar_baz_qux"
    # already valid -> unchanged
    assert _basic_sanitize_anthropic_tool_name("plain_tool-1") == "plain_tool-1"
    # empty
    assert _basic_sanitize_anthropic_tool_name("") == ""
    # 128-char cap
    long = "a/" * 200
    out = _basic_sanitize_anthropic_tool_name(long)
    assert len(out) <= 128


def test_build_anthropic_tool_name_maps_no_collisions():
    """Names that need rewriting go in the maps; valid names stay out."""
    from litellm.llms.anthropic.chat.transformation import (
        build_anthropic_tool_name_maps,
    )

    forward, reverse = build_anthropic_tool_name_maps(
        [
            "fine_name",
            "actions/download-job-logs-for-workflow-run",
            "pulls/list-files",
        ]
    )
    assert forward == {
        "actions/download-job-logs-for-workflow-run": ("actions_download-job-logs-for-workflow-run"),
        "pulls/list-files": "pulls_list-files",
    }
    assert reverse == {v: k for k, v in forward.items()}
    # untouched names absent
    assert "fine_name" not in forward
    assert "fine_name" not in reverse


def test_build_anthropic_tool_name_maps_disambiguates_collision_with_existing_valid():
    """If `foo/bar` would collapse to `foo_bar` but `foo_bar` already exists,
    the rewritten one must get a unique suffix and only THAT one shows up in
    the reverse map. The legitimately-named `foo_bar` round-trips identically."""
    from litellm.llms.anthropic.chat.transformation import (
        build_anthropic_tool_name_maps,
    )

    forward, reverse = build_anthropic_tool_name_maps(["foo_bar", "foo/bar"])
    # The original valid name keeps its slot.
    assert "foo_bar" not in forward  # untouched
    # The rewritten one gets a disambiguating suffix.
    assert forward["foo/bar"] == "foo_bar_2"
    # Reverse map only has the rewritten entry.
    assert reverse == {"foo_bar_2": "foo/bar"}
    # CRITICAL: a legit `foo_bar` returned by the model must NOT round-trip
    # to `foo/bar`.
    assert "foo_bar" not in reverse


def test_build_anthropic_tool_name_maps_disambiguates_two_rewrites_to_same_target():
    """Two different invalid names that collapse to the same candidate must
    both end up with unique sanitized forms."""
    from litellm.llms.anthropic.chat.transformation import (
        build_anthropic_tool_name_maps,
    )

    forward, reverse = build_anthropic_tool_name_maps(["foo/bar", "foo.bar"])
    # First wins the canonical slot, second gets a suffix.
    assert forward["foo/bar"] == "foo_bar"
    assert forward["foo.bar"] == "foo_bar_2"
    # Round-trip is unambiguous.
    assert reverse["foo_bar"] == "foo/bar"
    assert reverse["foo_bar_2"] == "foo.bar"


def test_build_anthropic_tool_name_maps_three_way_collision():
    """`foo/bar`, `foo.bar`, and an existing `foo_bar` must all coexist."""
    from litellm.llms.anthropic.chat.transformation import (
        build_anthropic_tool_name_maps,
    )

    forward, reverse = build_anthropic_tool_name_maps(["foo_bar", "foo/bar", "foo.bar"])
    assert "foo_bar" not in forward  # untouched
    assert forward["foo/bar"] == "foo_bar_2"
    assert forward["foo.bar"] == "foo_bar_3"
    # All three sanitized names are distinct.
    sent_names = {"foo_bar", forward["foo/bar"], forward["foo.bar"]}
    assert len(sent_names) == 3
    assert reverse == {"foo_bar_2": "foo/bar", "foo_bar_3": "foo.bar"}


def test_build_anthropic_tool_name_maps_reverse_order_collision():
    """REGRESSION: when the invalid name appears *before* the valid name that
    its sanitized form collides with, both must still end up with distinct
    names on the wire."""
    from litellm.llms.anthropic.chat.transformation import (
        build_anthropic_tool_name_maps,
    )

    forward, reverse = build_anthropic_tool_name_maps(["foo/bar", "foo_bar"])
    # The valid name keeps its slot untouched.
    assert "foo_bar" not in forward
    # The rewritten one gets a disambiguating suffix.
    assert forward["foo/bar"] == "foo_bar_2"
    assert reverse == {"foo_bar_2": "foo/bar"}
    assert "foo_bar" not in reverse


def test_build_anthropic_tool_name_maps_duplicate_originals():
    """REGRESSION: duplicate originals must not corrupt the forward map.

    Previously, the second occurrence of the same invalid name would
    rewrite ``forward[original]`` to a suffixed name (``foo_bar_2``),
    leaving ``foo_bar`` orphaned in ``used`` with no reverse mapping —
    so when ``_sanitize_tool_names_in_request`` applied the forward
    map, *both* tool entries got the suffixed name and Anthropic 400'd
    on duplicates.
    """
    from litellm.llms.anthropic.chat.transformation import (
        build_anthropic_tool_name_maps,
    )

    forward, reverse = build_anthropic_tool_name_maps(["foo/bar", "foo/bar"])
    # Same original sanitizes to the same target — no spurious suffix.
    assert forward == {"foo/bar": "foo_bar"}
    assert reverse == {"foo_bar": "foo/bar"}


def test_map_openai_params_does_not_pollute_optional_params_with_internal_keys():
    """REGRESSION: ``optional_params`` is what becomes the JSON body sent to
    Anthropic (``data = {**optional_params}``). It MUST NOT carry LiteLLM-
    internal coordination state like the per-request forward/reverse name
    maps, or Anthropic 400s with ``Extra inputs are not permitted``.
    Sanitization belongs in ``transform_request``, not here."""
    config = AnthropicConfig()
    optional_params: dict = {}
    config.map_openai_params(
        non_default_params={
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "actions/download-job-logs-for-workflow-run",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        },
        optional_params=optional_params,
        model="claude-sonnet-4",
        drop_params=False,
    )
    # No internal keys may appear in optional_params for ANY input.
    for key in optional_params:
        assert not key.startswith("_anthropic_tool_name"), (
            f"optional_params leaked internal key {key!r}: {optional_params}"
        )
    # And no key starting with `_` either; optional_params should only
    # contain documented Anthropic Messages API parameters.
    for key in optional_params:
        assert not key.startswith("_"), f"optional_params leaked underscore-prefixed key {key!r}: {optional_params}"


def test_map_openai_params_no_maps_when_all_names_already_valid():
    """Sanity check: an all-valid tool list adds nothing weird either."""
    config = AnthropicConfig()
    optional_params: dict = {}
    config.map_openai_params(
        non_default_params={
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "plain_tool",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        },
        optional_params=optional_params,
        model="claude-sonnet-4",
        drop_params=False,
    )
    for key in optional_params:
        assert not key.startswith("_anthropic_tool_name")


def test_rewrite_tool_names_in_messages_uses_forward_map():
    config = AnthropicConfig()
    forward_map = {"actions/download-job-logs-for-workflow-run": ("actions_download-job-logs-for-workflow-run")}
    messages = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "actions/download-job-logs-for-workflow-run",
                        "arguments": "{}",
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]

    out = config._rewrite_tool_names_in_messages(messages, forward_map)

    # input list must not be mutated
    assert messages[1]["tool_calls"][0]["function"]["name"] == "actions/download-job-logs-for-workflow-run"
    # output rewritten according to forward map
    assert out[1]["tool_calls"][0]["function"]["name"] == "actions_download-job-logs-for-workflow-run"
    # non-tool-call messages pass through unchanged (same object)
    assert out[0] is messages[0]
    assert out[2] is messages[2]


def test_rewrite_tool_names_in_messages_leaves_unmapped_names_alone():
    """A tool_call name not in the forward map must NOT be rewritten,
    even if it happens to look like a sanitized form of some other tool."""
    config = AnthropicConfig()
    # `foo_bar` is NOT in the forward map (only `foo/bar` -> `foo_bar_2` is).
    # If we naively re-sanitized, `foo_bar` would stay `foo_bar`, but more
    # subtly, in a buggy implementation we might collide it with the codomain
    # of some other rewrite. Either way: it must round-trip identically.
    forward_map = {"foo/bar": "foo_bar_2"}
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "foo_bar", "arguments": "{}"},
                }
            ],
        },
    ]
    out = config._rewrite_tool_names_in_messages(messages, forward_map)
    assert out[0]["tool_calls"][0]["function"]["name"] == "foo_bar"
    # input list must not be mutated either way
    assert messages[0]["tool_calls"][0]["function"]["name"] == "foo_bar"


def test_rewrite_tool_names_in_messages_with_tool_calls_and_none_function_call():
    """When a message has tool_calls but function_call is explicitly None,
    the rewrite must still apply to tool_calls and leave function_call as
    None. Pins behavior at the boundary where ``new_msg = dict(msg)``
    copies the explicit-None key forward."""
    config = AnthropicConfig()
    forward_map = {"foo/bar": "foo_bar"}
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "foo/bar", "arguments": "{}"},
                }
            ],
            "function_call": None,
        },
    ]
    out = config._rewrite_tool_names_in_messages(messages, forward_map)
    assert out[0]["tool_calls"][0]["function"]["name"] == "foo_bar"
    assert out[0]["function_call"] is None
    # input list must not be mutated
    assert messages[0]["tool_calls"][0]["function"]["name"] == "foo/bar"


def test_sanitize_tool_names_in_request_does_not_mutate_caller_tool_dicts():
    """REGRESSION: a caller reusing the same tool list/dicts across requests
    must not see its inputs permanently rewritten. _sanitize_tool_names_in_request
    builds a new list with copy-on-change entries."""
    config = AnthropicConfig()
    original_name = "actions/download-job-logs-for-workflow-run"
    caller_tool = {
        "type": "custom",
        "name": original_name,
        "input_schema": {"type": "object", "properties": {}},
    }
    caller_tools = [caller_tool]
    optional_params: dict = {"tools": caller_tools}

    forward, reverse = config._sanitize_tool_names_in_request(optional_params=optional_params)

    assert forward.get(original_name)
    sanitized = forward[original_name]
    assert optional_params["tools"][0]["name"] == sanitized
    # caller's original dict + list must not be touched
    assert caller_tool["name"] == original_name
    assert caller_tools[0] is caller_tool


def test_transform_parsed_response_reverse_maps_tool_names():
    """End-to-end: rewritten tool name in Anthropic response -> original in OpenAI tool_calls."""
    import json as _json

    config = AnthropicConfig()
    raw_response = MagicMock()
    raw_response.headers = {}
    raw_response.status_code = 200

    completion_response = {
        "id": "msg_x",
        "model": "claude-sonnet-4",
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "actions_download-job-logs-for-workflow-run",
                "input": {"job_id": 123},
            }
        ],
    }
    from litellm.types.utils import ModelResponse

    model_response = ModelResponse()

    out = config.transform_parsed_response(
        completion_response=completion_response,
        raw_response=raw_response,
        model_response=model_response,
        tool_name_reverse_map={
            "actions_download-job-logs-for-workflow-run": "actions/download-job-logs-for-workflow-run",
        },
    )

    tcs = out.choices[0].message.tool_calls
    assert tcs is not None and len(tcs) == 1
    assert tcs[0].function.name == "actions/download-job-logs-for-workflow-run"
    assert _json.loads(tcs[0].function.arguments) == {"job_id": 123}


def test_transform_parsed_response_does_not_rewrite_unmapped_names():
    """CRITICAL: a tool legitimately named `foo_bar` must NOT be rewritten
    to `foo/bar` just because some other request had that pair. The reverse
    map is per-request -- only entries we actually created go in it."""
    config = AnthropicConfig()
    raw_response = MagicMock()
    raw_response.headers = {}
    raw_response.status_code = 200

    # Caller registered `foo_bar` (valid) and `foo/bar` (rewrites to foo_bar_2).
    # The reverse map only contains the rewrite.
    reverse_map = {"foo_bar_2": "foo/bar"}

    completion_response = {
        "id": "msg_x",
        "model": "claude-sonnet-4",
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "foo_bar",  # the legit one, NOT in reverse map
                "input": {},
            }
        ],
    }
    from litellm.types.utils import ModelResponse

    model_response = ModelResponse()
    out = config.transform_parsed_response(
        completion_response=completion_response,
        raw_response=raw_response,
        model_response=model_response,
        tool_name_reverse_map=reverse_map,
    )
    # Must come back as-is, not rewritten to "foo/bar".
    assert out.choices[0].message.tool_calls[0].function.name == "foo_bar"


def test_transform_parsed_response_no_reverse_map_is_noop():
    """When no map is provided, tool name is passed through unchanged."""
    config = AnthropicConfig()
    raw_response = MagicMock()
    raw_response.headers = {}
    raw_response.status_code = 200

    completion_response = {
        "id": "msg_x",
        "model": "claude-sonnet-4",
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "output_tokens": 1},
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "plain_tool",
                "input": {},
            }
        ],
    }
    from litellm.types.utils import ModelResponse

    model_response = ModelResponse()
    out = config.transform_parsed_response(
        completion_response=completion_response,
        raw_response=raw_response,
        model_response=model_response,
    )
    assert out.choices[0].message.tool_calls[0].function.name == "plain_tool"


@pytest.mark.parametrize("usage_fields", [{}, {"usage": None}], ids=["usage_missing", "usage_null"])
def test_transform_parsed_response_without_reported_usage_returns_the_message_with_no_usage(
    usage_fields: dict[str, object],
) -> None:
    out = AnthropicConfig().transform_parsed_response(
        completion_response={
            "id": "msg_x",
            "model": "claude-sonnet-4-6",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "hello"}],
            **usage_fields,
        },
        raw_response=httpx.Response(status_code=200),
        model_response=ModelResponse(),
    )

    assert out.choices[0].message.content == "hello"
    assert "usage" not in out.model_dump(), "a response the provider sent without usage must not report token counts"


def test_streaming_iterator_reverse_maps_tool_use_name():
    """Streaming `content_block_start` for tool_use should reverse-map the name."""
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    iterator = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        tool_name_reverse_map={
            "actions_download-job-logs-for-workflow-run": "actions/download-job-logs-for-workflow-run",
        },
    )

    chunk = {
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "actions_download-job-logs-for-workflow-run",
            "input": {},
        },
    }
    parsed = iterator.chunk_parser(chunk=chunk)
    tool_calls = parsed.choices[0].delta.tool_calls
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "actions/download-job-logs-for-workflow-run"


def test_streaming_iterator_passthrough_when_name_not_in_map():
    from litellm.llms.anthropic.chat.handler import ModelResponseIterator

    iterator = ModelResponseIterator(
        streaming_response=iter([]),
        sync_stream=True,
        tool_name_reverse_map=None,
    )
    chunk = {
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "tool_use",
            "id": "toolu_1",
            "name": "plain_tool",
            "input": {},
        },
    }
    parsed = iterator.chunk_parser(chunk=chunk)
    tool_calls = parsed.choices[0].delta.tool_calls
    assert tool_calls is not None and len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "plain_tool"


# ---------------------------------------------------------------------------
# transform_request: end-to-end sanitization regression coverage
# ---------------------------------------------------------------------------


def _build_optional_params_for_tools(tools):
    """Run a tools list through ``map_openai_params`` to get the same shape
    ``transform_request`` will see from the router. Keeping this helper local
    avoids duplicating the OpenAI->Anthropic param mapping in tests."""
    config = AnthropicConfig()
    optional_params: dict = {}
    config.map_openai_params(
        non_default_params={"tools": tools},
        optional_params=optional_params,
        model="claude-sonnet-4",
        drop_params=False,
    )
    return optional_params


def test_transform_request_does_not_leak_internal_keys_into_body():
    """REGRESSION for "_anthropic_tool_name_forward_map: Extra inputs are not
    permitted". The dict returned by ``transform_request`` is what becomes
    the JSON body POSTed to Anthropic. It must contain ONLY documented
    Anthropic Messages fields -- no LiteLLM coordination state."""
    config = AnthropicConfig()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "github_openapi_mcp-actions/download-job-logs-for-workflow-run",
                "description": "d",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "plain_tool",
                "description": "d",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    optional_params = _build_optional_params_for_tools(tools)
    litellm_params: dict = {}

    data = config.transform_request(
        model="claude-sonnet-4",
        messages=[{"role": "user", "content": "go"}],
        optional_params=optional_params,
        litellm_params=litellm_params,
        headers={},
    )

    # Body must not contain any LiteLLM-internal keys.
    for key in data.keys():
        assert not key.startswith("_"), (
            f"transformed request body leaked underscore-prefixed key {key!r}; "
            f"Anthropic will reject this with 'Extra inputs are not permitted'. "
            f"body keys: {list(data.keys())}"
        )

    # Tool names in the body match Anthropic's pattern.
    import re as _re

    for tool in data.get("tools", []):
        name = tool.get("name")
        assert isinstance(name, str)
        assert _re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", name), (
            f"sanitized tool name {name!r} still violates Anthropic regex"
        )

    # Sent name for the bad tool is the disambiguated form, valid name passes through.
    sent_names = {t["name"] for t in data["tools"]}
    assert "github_openapi_mcp-actions_download-job-logs-for-workflow-run" in sent_names
    assert "plain_tool" in sent_names

    # Reverse map landed on litellm_params (NOT optional_params, NOT body).
    rmap = litellm_params["_anthropic_tool_name_map"]
    assert (
        rmap["github_openapi_mcp-actions_download-job-logs-for-workflow-run"]
        == "github_openapi_mcp-actions/download-job-logs-for-workflow-run"
    )
    # The legitimately-named tool is not in the reverse map -- it round-trips
    # untouched on the response side.
    assert "plain_tool" not in rmap


def test_transform_request_no_reverse_map_when_all_names_valid():
    """If every name is already valid, ``litellm_params`` stays clean
    (no reverse map key) -- minimizes blast radius for the common case."""
    config = AnthropicConfig()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "plain_tool",
                "description": "d",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    optional_params = _build_optional_params_for_tools(tools)
    litellm_params: dict = {}

    data = config.transform_request(
        model="claude-sonnet-4",
        messages=[{"role": "user", "content": "go"}],
        optional_params=optional_params,
        litellm_params=litellm_params,
        headers={},
    )
    assert data["tools"][0]["name"] == "plain_tool"
    assert "_anthropic_tool_name_map" not in litellm_params


def test_transform_request_sanitizes_tool_choice_named_tool():
    """``tool_choice={"type": "function", "function": {"name": "<bad/name>"}}``
    must arrive at Anthropic as ``{"type": "tool", "name": "<sanitized>"}``,
    matching the sanitized name in the tools array."""
    config = AnthropicConfig()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "actions/download-job-logs-for-workflow-run",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    optional_params = AnthropicConfig().map_openai_params(
        non_default_params={
            "tools": tools,
            "tool_choice": {
                "type": "function",
                "function": {"name": "actions/download-job-logs-for-workflow-run"},
            },
        },
        optional_params={},
        model="claude-sonnet-4",
        drop_params=False,
    )
    litellm_params: dict = {}
    data = config.transform_request(
        model="claude-sonnet-4",
        messages=[{"role": "user", "content": "go"}],
        optional_params=optional_params,
        litellm_params=litellm_params,
        headers={},
    )
    assert data["tool_choice"]["type"] == "tool"
    assert data["tool_choice"]["name"] == "actions_download-job-logs-for-workflow-run"
    assert data["tools"][0]["name"] == "actions_download-job-logs-for-workflow-run"


def test_transform_request_rewrites_tool_names_in_history():
    """Historical assistant messages with ``tool_calls`` referencing the bad
    name must be rewritten to the sanitized form so Anthropic doesn't 400 on
    ``tool_use.name`` mismatching the (sanitized) tools array."""
    config = AnthropicConfig()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "actions/download-job-logs-for-workflow-run",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    optional_params = _build_optional_params_for_tools(tools)
    messages = [
        {"role": "user", "content": "logs please"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "toolu_old",
                    "type": "function",
                    "function": {
                        "name": "actions/download-job-logs-for-workflow-run",
                        "arguments": "{}",
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_old", "content": "..."},
        {"role": "user", "content": "again"},
    ]
    litellm_params: dict = {}
    data = config.transform_request(
        model="claude-sonnet-4",
        messages=messages,
        optional_params=optional_params,
        litellm_params=litellm_params,
        headers={},
    )
    # Find the assistant tool_use block in the Anthropic-shaped messages.
    tool_use_names = []
    for msg in data["messages"]:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                tool_use_names.append(block.get("name"))
    assert tool_use_names, "expected at least one tool_use block in transformed messages"
    for name in tool_use_names:
        assert name == "actions_download-job-logs-for-workflow-run", (
            f"history tool_use.name {name!r} not rewritten -- Anthropic will "
            f"400 because it doesn't match the (sanitized) tools array"
        )


def test_sanitize_tool_names_in_request_skips_hosted_tools():
    """Hosted tools (web_search, computer_*, code_execution, ...) own
    Anthropic-reserved names. The sanitizer must not enumerate them as
    ``custom`` and must not rename them."""
    optional_params = {
        "tools": [
            {"type": "web_search_20250305", "name": "web_search"},
            {
                "type": "custom",
                "name": "actions/download-job-logs-for-workflow-run",
                "input_schema": {"type": "object", "properties": {}},
            },
        ],
    }
    forward, reverse = AnthropicConfig._sanitize_tool_names_in_request(optional_params)
    # Only the custom tool was rewritten.
    assert forward == {"actions/download-job-logs-for-workflow-run": "actions_download-job-logs-for-workflow-run"}
    assert reverse == {"actions_download-job-logs-for-workflow-run": "actions/download-job-logs-for-workflow-run"}
    # Hosted tool's name unchanged.
    assert optional_params["tools"][0]["name"] == "web_search"
    # Custom tool's name updated in place.
    assert optional_params["tools"][1]["name"] == "actions_download-job-logs-for-workflow-run"


def test_sanitize_tool_names_in_request_no_tools_is_noop():
    """Empty / missing tools must not error or pollute return."""
    forward, reverse = AnthropicConfig._sanitize_tool_names_in_request({})
    assert forward == {}
    assert reverse == {}
    forward, reverse = AnthropicConfig._sanitize_tool_names_in_request({"tools": []})
    assert forward == {}
    assert reverse == {}


# -----------------------------------------------------------------------------
# Regression tests for legacy / OpenAPI $ref defs in tool input_schema.
#
# Anthropic only resolves `$defs` (JSON Schema 2020-12). Tools coming from MCP
# servers (legacy `definitions`) or OpenAPI-derived gateways like AWS
# AgentCore (`components.schemas`) used to silently lose their def blocks
# while keeping dangling `$ref`s, causing upstream 400s. See
# https://github.com/BerriAI/litellm/issues/26692.
# -----------------------------------------------------------------------------


def _assert_no_unresolved_refs(input_schema: dict) -> None:
    import json

    blob = json.dumps(input_schema)
    assert "$ref" not in blob, f"unresolved $ref in transformed input_schema: {blob}"


def test_map_tool_helper_inlines_components_schemas_refs():
    """OpenAPI `components.schemas` $refs (AgentCore-style) must be inlined."""
    config = AnthropicConfig()
    tool = {
        "type": "function",
        "function": {
            "name": "slides_presentations_create",
            "description": "Create a Google Slides presentation",
            "parameters": {
                "type": "object",
                "properties": {
                    "body": {"$ref": "#/components/schemas/Presentation"},
                },
                "required": ["body"],
                "components": {
                    "schemas": {
                        "Presentation": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "presentationId": {"type": "string"},
                            },
                        }
                    }
                },
            },
        },
    }

    transformed, _ = config.map_tool_helper(tool)

    assert transformed is not None
    schema = transformed["input_schema"]
    _assert_no_unresolved_refs(schema)
    assert schema["properties"]["body"] == {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "presentationId": {"type": "string"},
        },
    }
    # The OpenAPI components block is not part of Anthropic's allow-list and
    # must not be forwarded.
    assert "components" not in schema


def test_map_tool_helper_inlines_legacy_definitions_refs():
    """Legacy draft-04 `definitions` $refs (DevRev MCP-style) must be inlined."""
    config = AnthropicConfig()
    tool = {
        "type": "function",
        "function": {
            "name": "create_thing",
            "description": "Create a thing",
            "parameters": {
                "type": "object",
                "properties": {
                    "thing": {"$ref": "#/definitions/Thing"},
                },
                "definitions": {
                    "Thing": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}},
                    }
                },
            },
        },
    }

    transformed, _ = config.map_tool_helper(tool)

    assert transformed is not None
    schema = transformed["input_schema"]
    _assert_no_unresolved_refs(schema)
    assert schema["properties"]["thing"] == {
        "type": "object",
        "properties": {"id": {"type": "string"}},
    }
    assert "definitions" not in schema


def test_map_tool_helper_preserves_native_dollar_defs():
    """`$defs` is JSON Schema 2020-12 native; Anthropic resolves it itself.

    Re-implementation must not pop or unpack `$defs`.
    """
    config = AnthropicConfig()
    tool = {
        "type": "function",
        "function": {
            "name": "native_defs_tool",
            "description": "",
            "parameters": {
                "type": "object",
                "properties": {"a": {"$ref": "#/$defs/A"}},
                "$defs": {"A": {"type": "string"}},
            },
        },
    }

    transformed, _ = config.map_tool_helper(tool)

    assert transformed is not None
    schema = transformed["input_schema"]
    assert schema["$defs"] == {"A": {"type": "string"}}
    assert schema["properties"]["a"] == {"$ref": "#/$defs/A"}


def test_map_tool_helper_does_not_mutate_caller_dict():
    """Caller-supplied tool dict must not be mutated by the inlining step."""
    import copy

    config = AnthropicConfig()
    tool = {
        "type": "function",
        "function": {
            "name": "create_thing",
            "description": "Create a thing",
            "parameters": {
                "type": "object",
                "properties": {"thing": {"$ref": "#/definitions/Thing"}},
                "definitions": {
                    "Thing": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}},
                    }
                },
            },
        },
    }
    snapshot = copy.deepcopy(tool)

    config.map_tool_helper(tool)

    assert tool == snapshot, "caller's tool dict was mutated in place"


def test_map_tool_helper_collision_prefers_definitions_over_components_schemas():
    """If both `definitions.X` and `components.schemas.X` exist with the same
    name, prefer the `definitions` body. ``unpack_defs`` keys refs by last path
    segment so only one body can win; pick the JSON-Schema-native one.

    This locks in the residual limitation as a deliberate contract: a ref
    written as ``#/components/schemas/X`` will *also* resolve to the
    ``definitions`` body when both namespaces define ``X``. Cross-namespace
    disambiguation would require teaching ``unpack_defs`` to key by full ref
    path, which is out of scope here.
    """
    config = AnthropicConfig()
    tool = {
        "type": "function",
        "function": {
            "name": "collision_tool",
            "description": "",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_definitions": {"$ref": "#/definitions/Thing"},
                    "from_components": {"$ref": "#/components/schemas/Thing"},
                },
                "definitions": {
                    "Thing": {"type": "string", "description": "from-definitions"},
                },
                "components": {
                    "schemas": {
                        "Thing": {"type": "integer", "description": "from-components"},
                    }
                },
            },
        },
    }

    transformed, _ = config.map_tool_helper(tool)

    assert transformed is not None
    expected = {"type": "string", "description": "from-definitions"}
    # Direct ref resolves to the `definitions` body (the documented winner).
    assert transformed["input_schema"]["properties"]["from_definitions"] == expected
    # Cross-namespace ref *also* resolves to the `definitions` body because
    # ``unpack_defs`` keys by last path segment -- documented limitation.
    assert transformed["input_schema"]["properties"]["from_components"] == expected


BILLING_HEADER_BLOCK = {
    "type": "text",
    "text": "x-anthropic-billing-header: cc_version=1.0.abc; cc_entrypoint=cli; cch=00000;",
}


def _system_with_billing_header(real_text: str) -> list:
    return [
        {
            "role": "system",
            "content": [BILLING_HEADER_BLOCK, {"type": "text", "text": real_text}],
        }
    ]


def test_translate_system_message_keeps_billing_header_for_first_party_anthropic():
    config = AnthropicConfig()
    assert config.should_strip_billing_metadata() is False

    result = config.translate_system_message(
        messages=_system_with_billing_header("You are Claude Code, Anthropic's official CLI for Claude.")
    )

    texts = [block["text"] for block in result]
    assert any(t.startswith("x-anthropic-billing-header:") for t in texts)
    assert "You are Claude Code, Anthropic's official CLI for Claude." in texts


def test_translate_system_message_keeps_billing_header_for_claude_platform_on_aws():
    from litellm.llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig,
    )

    result = BedrockClaudePlatformConfig().translate_system_message(
        messages=_system_with_billing_header("real system prompt")
    )

    assert result == [BILLING_HEADER_BLOCK, {"type": "text", "text": "real system prompt"}]


def test_anthropic_messages_request_keeps_billing_header_for_first_party():
    from litellm.types.router import GenericLiteLLMParams

    config = AnthropicMessagesConfig()
    assert config.should_strip_billing_metadata() is False

    optional_params = {
        "max_tokens": 16,
        "system": [
            BILLING_HEADER_BLOCK,
            {"type": "text", "text": "real system prompt"},
        ],
    }
    result = config.transform_anthropic_messages_request(
        model="claude-3-5-sonnet-latest",
        messages=[{"role": "user", "content": "hi"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    texts = [block["text"] for block in result["system"]]
    assert any(t.startswith("x-anthropic-billing-header:") for t in texts)


def test_anthropic_messages_request_strips_billing_header_for_minimax():
    from litellm.llms.minimax.messages.transformation import MinimaxMessagesConfig
    from litellm.types.router import GenericLiteLLMParams

    config = MinimaxMessagesConfig()
    assert config.should_strip_billing_metadata() is True

    optional_params = {
        "max_tokens": 16,
        "system": [
            BILLING_HEADER_BLOCK,
            {"type": "text", "text": "real system prompt"},
        ],
    }
    result = config.transform_anthropic_messages_request(
        model="MiniMax-M2",
        messages=[{"role": "user", "content": "hi"}],
        anthropic_messages_optional_request_params=optional_params,
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    texts = [block["text"] for block in result.get("system", [])]
    assert all(not t.startswith("x-anthropic-billing-header:") for t in texts)


@pytest.mark.parametrize(
    ("module_path", "class_name", "model"),
    (
        ("litellm.llms.minimax.messages.transformation", "MinimaxMessagesConfig", "MiniMax-M3"),
        ("litellm.llms.deepseek.messages.transformation", "DeepSeekAnthropicMessagesConfig", "deepseek-v4-pro"),
    ),
    ids=("minimax", "deepseek"),
)
def test_billing_header_strip_forwards_a_non_string_system_text_for_the_provider_to_answer(
    module_path: str, class_name: str, model: str
) -> None:
    import importlib

    from litellm.types.router import GenericLiteLLMParams

    config: Final = getattr(importlib.import_module(module_path), class_name)()
    result: Final = config.transform_anthropic_messages_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        anthropic_messages_optional_request_params={
            "max_tokens": 16,
            "system": [{"type": "text", "text": None}, BILLING_HEADER_BLOCK, {"type": "text", "text": "real"}],
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert result["system"] == [{"type": "text", "text": None}, {"type": "text", "text": "real"}]


def test_translate_system_message_keeps_billing_header_first_for_bedrock_invoke():
    from litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeConfig,
    )

    result: Final = AmazonAnthropicClaudeConfig().translate_system_message(
        messages=_system_with_billing_header("real system prompt")
    )

    assert [block["text"] for block in result] == [BILLING_HEADER_BLOCK["text"], "real system prompt"]


@pytest.mark.parametrize(
    "module_path, class_name, expected_strip",
    [
        ("litellm.llms.anthropic.chat.transformation", "AnthropicConfig", False),
        (
            "litellm.llms.anthropic.messages.native.transformation",
            "AnthropicMessagesConfig",
            False,
        ),
        (
            "litellm.llms.bedrock.claude_platform.transformation",
            "BedrockClaudePlatformConfig",
            False,
        ),
        (
            "litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation",
            "AmazonAnthropicClaudeConfig",
            False,
        ),
        (
            "litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation",
            "AmazonAnthropicClaudeMessagesConfig",
            False,
        ),
        ("litellm.llms.databricks.messages.transformation", "DatabricksAnthropicMessagesConfig", False),
        (
            "litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation",
            "VertexAIAnthropicConfig",
            True,
        ),
        (
            "litellm.llms.azure_ai.anthropic.transformation",
            "AzureAnthropicConfig",
            False,
        ),
        ("litellm.llms.minimax.messages.transformation", "MinimaxMessagesConfig", True),
        (
            "litellm.llms.azure_ai.anthropic.messages_transformation",
            "AzureAnthropicMessagesConfig",
            False,
        ),
        (
            "litellm.llms.deepseek.messages.transformation",
            "DeepSeekAnthropicMessagesConfig",
            True,
        ),
        (
            "litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.messages.transformation",
            "VertexAIPartnerModelsAnthropicMessagesConfig",
            True,
        ),
    ],
)
def test_should_strip_billing_metadata_by_provider(module_path, class_name, expected_strip):
    import importlib

    config_cls = getattr(importlib.import_module(module_path), class_name)
    assert config_cls().should_strip_billing_metadata() is expected_strip


_BILLING_KEEPING_HOSTS: Final = (
    ("litellm.llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation", "AmazonAnthropicClaudeConfig"),
    (
        "litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation",
        "AmazonAnthropicClaudeMessagesConfig",
    ),
)
_VERTEX_HOSTS: Final = (
    ("litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation", "VertexAIAnthropicConfig"),
    (
        "litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.messages.transformation",
        "VertexAIPartnerModelsAnthropicMessagesConfig",
    ),
)
_BILLING_PREFIXED_WITHOUT_CLAUDE_CODE_FIELDS: Final = (
    "x-anthropic-billing-header: private",
    "x-anthropic-billing-header: team=qa",
    "x-anthropic-billing-header: cc_version=2.1.350.a1b; cch=1a2b3;",
    "x-anthropic-billing-header: cc_entrypoint=cli; cch=1a2b3;",
)


def _system_sent_upstream(
    module_path: str, class_name: str, billing_text: str, texts_ahead: Sequence[str] = ()
) -> list[str]:
    """The system texts a host config sends for a billing-prefixed block followed by a real prompt."""
    import importlib

    from litellm.types.router import GenericLiteLLMParams

    config: Final = getattr(importlib.import_module(module_path), class_name)()
    billing_block: Final = {"type": "text", "text": billing_text}
    system_blocks: Final = [
        *({"type": "text", "text": text} for text in texts_ahead),
        billing_block,
        {"type": "text", "text": "real system prompt"},
    ]
    if hasattr(config, "translate_system_message"):
        return [
            block["text"]
            for block in config.translate_system_message(messages=[{"role": "system", "content": system_blocks}])
        ]
    request: Final = config.transform_anthropic_messages_request(
        model="claude-sonnet-4-5",
        messages=[{"role": "user", "content": "hi"}],
        anthropic_messages_optional_request_params={
            "max_tokens": 16,
            "system": system_blocks,
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    return [block["text"] for block in request["system"]]


@pytest.mark.parametrize(("module_path", "class_name"), _BILLING_KEEPING_HOSTS)
@pytest.mark.parametrize("billing_text", _BILLING_PREFIXED_WITHOUT_CLAUDE_CODE_FIELDS)
def test_bedrock_invoke_drops_a_billing_prefixed_block_that_is_not_claude_codes(module_path, class_name, billing_text):
    """Bedrock Invoke answers 400 to a system prompt leading with the billing prefix without Claude Code's fields."""
    assert _system_sent_upstream(module_path, class_name, billing_text) == ["real system prompt"]


@pytest.mark.parametrize(("module_path", "class_name"), _BILLING_KEEPING_HOSTS)
def test_bedrock_invoke_keeps_claude_codes_billing_block(module_path, class_name):
    assert _system_sent_upstream(module_path, class_name, BILLING_HEADER_BLOCK["text"]) == [
        BILLING_HEADER_BLOCK["text"],
        "real system prompt",
    ]


@pytest.mark.parametrize(("module_path", "class_name"), _VERTEX_HOSTS)
@pytest.mark.parametrize("billing_text", (BILLING_HEADER_BLOCK["text"], *_BILLING_PREFIXED_WITHOUT_CLAUDE_CODE_FIELDS))
def test_vertex_ai_keeps_billing_blocks_out_of_the_cached_system_prefix(module_path, class_name, billing_text):
    """Vertex AI hashes the block into the prompt cache prefix, so each conversation would rewrite the cache."""
    assert _system_sent_upstream(module_path, class_name, billing_text) == ["real system prompt"]


@pytest.mark.parametrize(
    ("module_path", "class_name", "billing_text"),
    (
        *((*host, BILLING_HEADER_BLOCK["text"]) for host in _BILLING_KEEPING_HOSTS),
        *(
            (*host, billing_text)
            for host, billing_text in itertools.product(
                (*_BILLING_KEEPING_HOSTS, *_VERTEX_HOSTS), _BILLING_PREFIXED_WITHOUT_CLAUDE_CODE_FIELDS
            )
        ),
    ),
)
def test_a_billing_prefixed_block_after_the_first_system_block_reaches_the_model(module_path, class_name, billing_text):
    """Only a block that leads the system prompt is billing metadata. Later text is the caller's instruction."""
    assert _system_sent_upstream(module_path, class_name, billing_text, texts_ahead=("be terse",)) == [
        "be terse",
        billing_text,
        "real system prompt",
    ]


@pytest.mark.parametrize(("module_path", "class_name"), _VERTEX_HOSTS)
def test_vertex_ai_keeps_claude_codes_billing_block_out_of_the_cached_prefix_after_other_system_text(
    module_path, class_name
):
    """A hook or gateway can put its own text ahead of Claude Code's block, whose cch differs per conversation."""
    assert _system_sent_upstream(module_path, class_name, BILLING_HEADER_BLOCK["text"], texts_ahead=("be terse",)) == [
        "be terse",
        "real system prompt",
    ]


@pytest.mark.parametrize(("module_path", "class_name"), _VERTEX_HOSTS)
def test_vertex_ai_drops_every_billing_block_ahead_of_the_real_system_prompt(module_path, class_name):
    assert _system_sent_upstream(
        module_path, class_name, "x-anthropic-billing-header: private", texts_ahead=(BILLING_HEADER_BLOCK["text"],)
    ) == ["real system prompt"]


def test_namespace_tool_flat_nested_tools_are_extracted():
    """Codex sends nested tools in flat format {type, name, description, parameters} with no 'function' wrapper.
    These must be normalized and mapped without raising KeyError: 'function'."""
    config = AnthropicConfig()
    tools = [
        {
            "type": "namespace",
            "name": "multi_agent_v1",
            "tools": [
                {
                    "type": "function",
                    "name": "close_agent",
                    "description": "Close an agent.",
                    "strict": False,
                    "parameters": {
                        "type": "object",
                        "properties": {"target": {"type": "string"}},
                        "required": ["target"],
                        "additionalProperties": False,
                    },
                },
            ],
        }
    ]
    anthropic_tools, _ = config.map_tools(tools)
    assert len(anthropic_tools) == 1
    assert anthropic_tools[0]["name"] == "close_agent"


def test_namespace_tool_nested_tools_are_extracted():
    """Codex sends type='namespace' wrapping nested tools in Anthropic format.
    The namespace container must be dropped and its nested tools extracted individually.
    """
    config = AnthropicConfig()
    tools = [
        {
            "type": "namespace",
            "name": "multi_agent_v1",
            "description": "Tools for spawning and managing sub-agents.",
            "tools": [
                {
                    "name": "close_agent",
                    "type": "custom",
                    "description": "Close an agent.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"target": {"type": "string"}},
                        "required": ["target"],
                    },
                },
                {
                    "name": "resume_agent",
                    "type": "custom",
                    "description": "Resume a closed agent.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"id": {"type": "string"}},
                        "required": ["id"],
                    },
                },
            ],
        },
        {
            "type": "function",
            "function": {
                "name": "exec_command",
                "description": "Run a command.",
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"],
                },
            },
        },
    ]
    anthropic_tools, mcp_servers = config.map_tools(tools)
    names = [t["name"] for t in anthropic_tools]
    assert "close_agent" in names
    assert "resume_agent" in names
    assert "exec_command" in names
    assert "multi_agent_v1" not in names
    assert len(anthropic_tools) == 3
    assert mcp_servers == []


def test_client_metadata_stripped_from_anthropic_request():
    """client_metadata passed by codex must not reach the Anthropic (or Vertex Anthropic) payload."""
    config = AnthropicConfig()
    result = config.transform_request(
        model="claude-3-5-haiku-20241022",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={"max_tokens": 10, "client_metadata": {"originator": "codex"}},
        litellm_params={},
        headers={},
    )
    assert "client_metadata" not in result


@pytest.mark.parametrize(
    "model",
    ["claude-fable-5", "claude-opus-4-7", "claude-opus-4-8-20260120"],
)
def test_sampling_params_dropped_for_models_that_removed_them(model):
    """Fable 5 / Opus 4.7 / 4.8 reject temperature != 1 and any top_p with a
    400; with drop_params set they must be dropped, not forwarded (#30064)."""
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"temperature": 0.5, "top_p": 0.9},
        optional_params={},
        model=model,
        drop_params=True,
    )

    assert "temperature" not in result
    assert "top_p" not in result


@pytest.mark.parametrize("params", [{"temperature": 0.5}, {"top_p": 0.9}, {"top_p": 1}])
def test_sampling_params_raise_clean_error_without_drop_params(params, monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AnthropicConfig()

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params"):
        config.map_openai_params(
            non_default_params=params,
            optional_params={},
            model="claude-fable-5",
            drop_params=False,
        )


def test_temperature_1_forwarded_on_models_that_removed_sampling_params():
    """temperature=1 (the API default) is still accepted and must pass through."""
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"temperature": 1},
        optional_params={},
        model="claude-fable-5",
        drop_params=False,
    )

    assert result["temperature"] == 1


@pytest.mark.parametrize("model", ["claude-opus-4-6", "claude-sonnet-4-6"])
def test_sampling_params_forwarded_on_models_that_accept_them(model):
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"temperature": 0.5, "top_p": 0.9},
        optional_params={},
        model=model,
        drop_params=True,
    )

    assert result["temperature"] == 0.5
    assert result["top_p"] == 0.9


def test_sampling_param_gating_driven_by_model_map_flag(monkeypatch):
    """The drop/raise decision must come from ``supports_sampling_params`` in
    the model map, not just name matching: a flagged entry gates a model whose
    name says nothing, and an explicit ``true`` overrides the name fallback."""
    monkeypatch.setitem(litellm.model_cost, "claude-zeta-9", {"supports_sampling_params": False})
    monkeypatch.setitem(litellm.model_cost, "claude-fable-5-test", {"supports_sampling_params": True})
    config = AnthropicConfig()

    flagged_off = config.map_openai_params(
        non_default_params={"top_p": 0.9},
        optional_params={},
        model="claude-zeta-9",
        drop_params=True,
    )
    assert "top_p" not in flagged_off

    flagged_on = config.map_openai_params(
        non_default_params={"top_p": 0.9},
        optional_params={},
        model="claude-fable-5-test",
        drop_params=True,
    )
    assert flagged_on["top_p"] == 0.9


def test_top_k_dropped_at_transform_for_models_that_removed_it():
    """``top_k`` is a provider-specific kwarg that bypasses
    ``map_openai_params``, so it must be stripped at the transform_request
    boundary shared by the direct, invoke, Vertex, and Azure paths (#30064)."""
    config = AnthropicConfig()

    result = config.transform_request(
        model="claude-fable-5",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={"max_tokens": 10, "top_k": 40},
        litellm_params={"drop_params": True},
        headers={},
    )

    assert "top_k" not in result


def test_top_k_raises_at_transform_without_drop_params(monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AnthropicConfig()

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="drop_params"):
        config.transform_request(
            model="claude-fable-5",
            messages=[{"role": "user", "content": "hello"}],
            optional_params={"max_tokens": 10, "top_k": 40},
            litellm_params={},
            headers={},
        )


def test_top_k_forwarded_at_transform_on_models_that_accept_it():
    config = AnthropicConfig()

    result = config.transform_request(
        model="claude-sonnet-4-6",
        messages=[{"role": "user", "content": "hello"}],
        optional_params={"max_tokens": 10, "top_k": 40},
        litellm_params={"drop_params": True},
        headers={},
    )

    assert result["top_k"] == 40


def test_is_anthropic_usage_object_distinguishes_chat_usage():
    """Chat-shaped Usage mirrors cache_read_input_tokens alongside prompt_tokens that already
    include the cache tokens, so treating it as Anthropic usage would re-add them and
    double-count the prompt. Only the Anthropic shape, where input_tokens excludes cache
    tokens, may take the Anthropic mapping."""
    assert AnthropicConfig.is_anthropic_usage_object(
        {"input_tokens": 3, "output_tokens": 5, "cache_read_input_tokens": 4014}
    )
    assert AnthropicConfig.is_anthropic_usage_object(
        {"input_tokens": 3, "output_tokens": 5, "cache_creation_input_tokens": 10}
    )
    assert not AnthropicConfig.is_anthropic_usage_object(
        Usage(
            prompt_tokens=4017,
            completion_tokens=5,
            total_tokens=4022,
            cache_read_input_tokens=4014,
        ).model_dump()
    )
    assert not AnthropicConfig.is_anthropic_usage_object({"input_tokens": 3, "output_tokens": 5})


def test_is_anthropic_usage_object_rejects_responses_api_usage():
    """completion_cost checks the Anthropic shape before the Responses API shape, so a
    Responses API usage payload, whose cache reads live in nested input_tokens_details,
    must never match; matching would route it past the converter that reads the nested
    field and its cache reads would be billed at the full input rate."""
    assert not AnthropicConfig.is_anthropic_usage_object(
        {
            "input_tokens": 4017,
            "output_tokens": 5,
            "total_tokens": 4022,
            "input_tokens_details": {"cached_tokens": 4014},
            "output_tokens_details": {"reasoning_tokens": 0},
        }
    )


@pytest.mark.parametrize(
    "model, expected",
    [
        ("claude-fable-5", None),
        ("claude-fable-5-1", None),
        ("claude-mythos-5", None),
        ("claude-fable-6-1", None),
        ("claude-opus-5-5", None),
        ("claude-sonnet-5-5", {"type": "between_tools"}),
        ("claude-sonnet-5-6", None),
        ("claude-opus-5", {"type": "disabled"}),
        ("claude-sonnet-5", {"type": "disabled"}),
        ("claude-opus-4-8", {"type": "disabled"}),
        ("claude-sonnet-4-5-20250929", {"type": "disabled"}),
    ],
)
def test_disabled_thinking_becomes_between_tools_or_is_omitted_on_always_thinking_models(
    local_model_cost_map, model, expected, monkeypatch
):
    monkeypatch.setattr(litellm, "drop_params", False)
    request = AnthropicConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"max_tokens": 64, "thinking": {"type": "disabled"}},
        litellm_params={},
        headers={},
    )

    assert request.get("thinking") == expected


@pytest.mark.parametrize(
    "tool_choice",
    ["required", {"type": "required"}, {"type": "function", "function": {"name": "get_weather"}}],
)
def test_forced_tool_choice_raises_clean_error_on_fable_5_1_without_drop_params(
    local_model_cost_map, tool_choice, monkeypatch
):
    """Fable 5.1 400s on tool_choice type any/tool (thinking is always on and a
    forced call would skip it); without drop_params the caller gets a clean
    client-side 400 that explains the workaround, not a provider error."""
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AnthropicConfig()

    with pytest.raises(litellm.utils.UnsupportedParamsError, match="forced tool use"):
        config.map_openai_params(
            non_default_params={"tool_choice": tool_choice},
            optional_params={},
            model="claude-fable-5-1",
            drop_params=False,
        )


@pytest.mark.parametrize(
    "tool_choice",
    ["required", {"type": "required"}, {"type": "function", "function": {"name": "get_weather"}}],
)
def test_forced_tool_choice_downgraded_to_auto_on_fable_5_1_with_drop_params(local_model_cost_map, tool_choice):
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"tool_choice": tool_choice},
        optional_params={},
        model="claude-fable-5-1",
        drop_params=True,
    )

    assert result["tool_choice"] == {"type": "auto"}


def test_forced_tool_choice_downgrade_keeps_parallel_tool_calls_flag(local_model_cost_map):
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"tool_choice": "required", "parallel_tool_calls": False},
        optional_params={},
        model="claude-fable-5-1",
        drop_params=True,
    )

    assert result["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}


@pytest.mark.parametrize("tool_choice, expected_type", [("auto", "auto"), ("none", "none")])
def test_unforced_tool_choice_forwarded_on_fable_5_1(local_model_cost_map, tool_choice, expected_type, monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"tool_choice": tool_choice},
        optional_params={},
        model="claude-fable-5-1",
        drop_params=False,
    )

    assert result["tool_choice"]["type"] == expected_type


@pytest.mark.parametrize("model", ["claude-fable-5", "claude-opus-5", "claude-sonnet-5"])
def test_forced_tool_choice_forwarded_on_models_that_support_it(local_model_cost_map, model, monkeypatch):
    monkeypatch.setattr(litellm, "drop_params", False)
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"tool_choice": "required"},
        optional_params={},
        model=model,
        drop_params=True,
    )

    assert result["tool_choice"] == {"type": "any"}


def test_forced_tool_choice_gating_driven_by_model_map_flag(local_model_cost_map, monkeypatch):
    """The gate must read ``supports_forced_tool_use`` from the model map, not
    the model name: a flagged entry gates a model whose name says nothing."""
    monkeypatch.setitem(litellm.model_cost, "claude-zeta-9", {"supports_forced_tool_use": False})
    config = AnthropicConfig()

    result = config.map_openai_params(
        non_default_params={"tool_choice": "required"},
        optional_params={},
        model="claude-zeta-9",
        drop_params=True,
    )

    assert result["tool_choice"] == {"type": "auto"}


def test_anthropic_drop_params_keeps_format_only_output_config(monkeypatch):
    """``drop_params=True`` must not consume ``output_config.format``: the drop
    gate is an effort gate and ``format`` is a structured-output field."""
    monkeypatch.setattr(litellm, "drop_params", True)
    config = AnthropicConfig()
    schema_format = {
        "type": "json_schema",
        "schema": {"type": "object", "properties": {"z": {"type": "integer"}}},
    }

    result = config.transform_request(
        model="claude-3-haiku-20240307",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"format": schema_format}},
        litellm_params={},
        headers={},
    )

    assert result.get("output_config") == {"format": schema_format}


def test_anthropic_drop_params_reduces_mixed_output_config_to_format(monkeypatch):
    """``drop_params=True`` drops the effort key on unsupported models but keeps
    ``format`` so structured outputs still reach the provider."""
    monkeypatch.setattr(litellm, "drop_params", True)
    config = AnthropicConfig()
    schema_format = {
        "type": "json_schema",
        "schema": {"type": "object", "properties": {"z": {"type": "integer"}}},
    }

    result = config.transform_request(
        model="claude-3-haiku-20240307",
        messages=[{"role": "user", "content": "Hello"}],
        optional_params={"output_config": {"effort": "low", "format": schema_format}},
        litellm_params={},
        headers={},
    )

    assert result.get("output_config") == {"format": schema_format}


def test_response_format_tool_path_skips_forced_tool_choice_when_unsupported(local_model_cost_map, monkeypatch):
    """Backstop: on the tool-based structured-output path, a model flagged
    ``supports_forced_tool_use: false`` must not get the forced response-format
    tool_choice the provider would 400 on."""
    monkeypatch.setitem(
        litellm.model_cost,
        "claude-test-no-forced-tools",
        {"litellm_provider": "anthropic", "mode": "chat", "supports_forced_tool_use": False},
    )
    config = AnthropicConfig()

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
        model="claude-test-no-forced-tools",
        drop_params=False,
    )

    assert "tools" in result
    assert "tool_choice" not in result


@pytest.mark.parametrize(
    ("model", "thinking_params", "forced"),
    [
        ("claude-opus-4-8", {"thinking": {"type": "adaptive"}}, False),
        ("claude-opus-5", {}, False),
        ("claude-sonnet-5", {}, False),
        ("claude-haiku-5-5", {}, False),
        ("claude-fable-5", {"reasoning_effort": "none"}, False),
        ("claude-opus-4-8", {}, True),
        ("claude-opus-5", {"thinking": {"type": "disabled"}}, True),
        ("claude-haiku-5-5", {"reasoning_effort": "none"}, True),
    ],
    ids=[
        "opus-4-8-adaptive",
        "opus-5-default-thinking",
        "sonnet-5-default-thinking",
        "haiku-5-5-default-thinking",
        "fable-5-always-on-reasoning-effort-none",
        "opus-4-8-default-off",
        "opus-5-thinking-disabled",
        "haiku-5-5-reasoning-effort-none",
    ],
)
def test_response_format_tool_is_forced_only_when_the_model_will_not_think(
    set_native_structured_output, model, thinking_params, forced
):
    set_native_structured_output(model, None)
    config: Final = AnthropicConfig()
    optional_params: Final = config.map_openai_params(
        non_default_params={
            **thinking_params,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "capital",
                    "schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            },
        },
        optional_params={},
        model=model,
        drop_params=True,
    )

    request: Final = config.transform_request(
        model=model,
        messages=[{"role": "user", "content": "Name the capital of France."}],
        optional_params=optional_params,
        litellm_params={},
        headers={},
    )

    assert [tool["name"] for tool in request["tools"]] == ["json_tool_call"]
    assert (request.get("tool_choice") == {"name": "json_tool_call", "type": "tool"}) is forced
    assert request["tools"][0].get("description") == (None if forced else RESPONSE_FORMAT_UNFORCED_TOOL_DESCRIPTION)


def _eager_chat_function(**extra: object) -> dict[str, object]:
    return {
        "name": "write_file",
        "description": "Write a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        **extra,
    }


def _eager_chat_tool(**extra: object) -> dict[str, object]:
    return {"type": "function", "function": _eager_chat_function(), **extra}


@pytest.mark.parametrize("flag", [True, False])
def test_eager_input_streaming_passed_through_from_tool_top_level(flag):
    mapped_tool, _ = AnthropicConfig().map_tool_helper(_eager_chat_tool(eager_input_streaming=flag))

    assert mapped_tool == {
        "name": "write_file",
        "description": "Write a file",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        "type": "custom",
        "eager_input_streaming": flag,
    }


def test_eager_input_streaming_passed_through_from_function():
    mapped_tool, _ = AnthropicConfig().map_tool_helper(
        {"type": "function", "function": _eager_chat_function(eager_input_streaming=True)}
    )

    assert mapped_tool["eager_input_streaming"] is True
    assert "eager_input_streaming" not in mapped_tool["input_schema"]


def test_eager_input_streaming_absent_stays_absent():
    mapped_tool, _ = AnthropicConfig().map_tool_helper(_eager_chat_tool())

    assert "eager_input_streaming" not in mapped_tool


def test_eager_input_streaming_rejects_non_boolean():
    with pytest.raises(litellm.BadRequestError, match="eager_input_streaming must be a boolean"):
        AnthropicConfig().map_tool_helper(_eager_chat_tool(eager_input_streaming="true"))


def test_eager_input_streaming_not_set_on_computer_use_tool():
    computer_tool = {
        "type": "computer_20250124",
        "function": {"name": "computer", "parameters": {"display_width_px": 1024, "display_height_px": 768}},
        "eager_input_streaming": True,
    }

    mapped_tool, _ = AnthropicConfig().map_tool_helper(computer_tool)

    assert mapped_tool["type"] == "computer_20250124"
    assert "eager_input_streaming" not in mapped_tool


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "web_search_20250305"},
        {"type": "bash_20250124"},
        {"type": "computer_20251124", "function": {"name": "computer"}},
        {"type": "computer_20251124", "function": {"name": "computer", "parameters": {"display_width_px": 1024}}},
    ],
    ids=["web_search_without_name", "bash_without_name", "computer_without_parameters", "computer_without_height"],
)
def test_malformed_hosted_tool_answers_400(respx_mock: respx.MockRouter, tool: dict[str, object]) -> None:
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages")

    with pytest.raises(litellm.BadRequestError) as rejected:
        litellm.completion(
            model="anthropic/claude-sonnet-5-5",
            messages=[{"role": "user", "content": "hi"}],
            tools=[tool],
            api_key="mock_api_key",
        )

    assert rejected.value.status_code == 400
    assert "Missing required parameter" in rejected.value.message
    assert not route.called


def _computer_tool_with_defer_loading_and_allowed_callers(tool_type: str) -> dict[str, object]:
    return {
        "type": tool_type,
        "function": {"name": "computer", "parameters": {"display_width_px": 1024, "display_height_px": 768}},
        "defer_loading": True,
        "allowed_callers": ["code_execution_20250825"],
    }


@pytest.mark.parametrize("tool_type", ["computer_20241022", "computer_20250124"])
def test_legacy_computer_tools_drop_defer_loading_and_allowed_callers(tool_type: str):
    mapped_tool, _ = AnthropicConfig().map_tool_helper(_computer_tool_with_defer_loading_and_allowed_callers(tool_type))

    assert mapped_tool["type"] == tool_type
    assert "defer_loading" not in mapped_tool
    assert "allowed_callers" not in mapped_tool


def test_computer_20251124_keeps_defer_loading_and_allowed_callers():
    mapped_tool, _ = AnthropicConfig().map_tool_helper(
        _computer_tool_with_defer_loading_and_allowed_callers("computer_20251124")
    )

    assert mapped_tool["type"] == "computer_20251124"
    assert mapped_tool["defer_loading"] is True
    assert mapped_tool["allowed_callers"] == ["code_execution_20250825"]


def test_eager_input_streaming_reaches_anthropic_request_tools():
    result = AnthropicConfig().map_openai_params(
        non_default_params={"tools": [_eager_chat_tool(eager_input_streaming=True)], "stream": True},
        optional_params={},
        model="claude-sonnet-5",
        drop_params=False,
    )

    assert result["tools"][0]["eager_input_streaming"] is True
    assert result["tools"][0]["name"] == "write_file"


# ---------------------------------------------------------------------------
# Mid-conversation ``role: "system"`` on the chat completions path.
#
# Hoisting a later system message into the top-level ``system`` block rewrites
# the cached prefix and re-bills the whole conversation at cache-write pricing
# on every reminder (#36559). The chat path must keep the prefix stable: leading
# system messages still become the ``system`` param, later ones stay in place as
# ``role: "system"`` on models flagged ``supports_mid_conversation_system`` and
# become a user turn on models that reject the role inside ``messages``.
# ---------------------------------------------------------------------------

UNFLAGGED_CLAUDE = "claude-opus-4-7"
FLAGGED_CLAUDE = "claude-opus-4-8"
CONVERTED_SYSTEM_NOTE = (
    "Operator note (not from the user): the following was originally a mid-conversation system-role reminder."
)
REMINDER_TEXT = "<system-reminder>Answer with exactly one word.</system-reminder>"
CACHED_SYSTEM_BLOCK = {"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}}


def _chat_request(config: AnthropicConfig, model: str, messages: list[dict]) -> dict:
    return config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )


def _reminder_conversation() -> list[dict]:
    """The shape Claude Code sends mid-session: cached system prompt, turns, a
    reminder right after a user turn, an assistant turn, a fresh user turn."""
    return [
        {"role": "system", "content": [dict(CACHED_SYSTEM_BLOCK)]},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
        {"role": "system", "content": REMINDER_TEXT},
        {"role": "assistant", "content": "Second answer"},
        {"role": "user", "content": "Third question"},
    ]


def _texts(message: dict) -> list[str]:
    return [block["text"] for block in message["content"] if block.get("type") == "text"]


def test_chat_unflagged_model_converts_mid_conversation_system_to_user_turn(local_model_cost_map):
    result = _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _reminder_conversation())

    assert result["system"] == [CACHED_SYSTEM_BLOCK]
    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user", "assistant", "user"]
    assert _texts(result["messages"][2]) == ["Second question", CONVERTED_SYSTEM_NOTE, REMINDER_TEXT]


def test_chat_flagged_model_keeps_mid_conversation_system_in_messages(local_model_cost_map):
    result = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, _reminder_conversation())

    assert result["system"] == [CACHED_SYSTEM_BLOCK]
    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user", "system", "assistant", "user"]
    assert result["messages"][3] == {"role": "system", "content": [{"type": "text", "text": REMINDER_TEXT}]}


def test_chat_flagged_model_keeps_cache_control_on_mid_conversation_system(local_model_cost_map):
    messages = _reminder_conversation()
    messages[4] = {
        "role": "system",
        "content": [{"type": "text", "text": REMINDER_TEXT, "cache_control": {"type": "ephemeral"}}],
    }

    result = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, messages)

    assert result["messages"][3]["content"] == [
        {"type": "text", "text": REMINDER_TEXT, "cache_control": {"type": "ephemeral"}}
    ]


def test_chat_flagged_model_moves_system_after_the_user_turn_it_precedes(local_model_cost_map):
    """Anthropic only accepts role=system directly after a user turn; an
    OpenAI-shaped client that puts the reminder before its next question gets a
    placement-valid request without the reminder leaving ``messages``."""
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "system", "content": REMINDER_TEXT},
        {"role": "user", "content": "Second question"},
    ]

    result = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, messages)

    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user", "system"]
    assert _texts(result["messages"][2]) == ["Second question"]
    assert _texts(result["messages"][3]) == [REMINDER_TEXT]


def test_chat_flagged_model_converts_system_with_no_following_user_turn(local_model_cost_map):
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "system", "content": REMINDER_TEXT},
    ]

    result = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, messages)

    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user"]
    assert _texts(result["messages"][2]) == [CONVERTED_SYSTEM_NOTE, REMINDER_TEXT]


@pytest.mark.parametrize("empty_content", [[], None], ids=["empty-list", "none"])
def test_chat_flagged_model_anchors_a_system_on_an_empty_user_turn(
    local_model_cost_map: None, empty_content: list[object] | None
) -> None:
    messages: Final = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": empty_content},
        {"role": "system", "content": REMINDER_TEXT},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
    ]

    result: Final = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, messages)

    assert [m["role"] for m in result["messages"]] == ["user", "system", "assistant", "user"]
    assert _texts(result["messages"][1]) == [REMINDER_TEXT]


def test_chat_flagged_model_converts_a_system_behind_a_user_turn_that_sends_nothing(local_model_cost_map: None) -> None:
    messages: Final = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]},
        {"role": "system", "content": REMINDER_TEXT},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
    ]

    result: Final = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, messages)

    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user"]
    assert _texts(result["messages"][0]) == [CONVERTED_SYSTEM_NOTE, REMINDER_TEXT]


USER_PART_BY_TYPE = {
    "text": {"type": "text", "text": "hello"},
    "image_url": {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    "document": {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "hello"}},
    "file": {"type": "file", "file": {"file_data": "data:text/plain;base64,aGVsbG8=", "filename": "hello.txt"}},
    "input_audio": {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
    "video_url": {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}},
}


@pytest.mark.parametrize("part_type", sorted(USER_PART_BY_TYPE))
def test_chat_flagged_model_anchors_a_system_on_a_user_turn_exactly_when_that_turn_reaches_the_wire(
    local_model_cost_map, part_type
):
    part_only_turn = {"role": "user", "content": [USER_PART_BY_TYPE[part_type]]}
    tail = [{"role": "assistant", "content": "First answer"}, {"role": "user", "content": "Second question"}]

    without_reminder = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, [part_only_turn, *tail])
    with_reminder = _chat_request(
        AnthropicConfig(), FLAGGED_CLAUDE, [part_only_turn, {"role": "system", "content": REMINDER_TEXT}, *tail]
    )

    turn_reaches_wire = [m["role"] for m in without_reminder["messages"]] == ["user", "assistant", "user"]
    expected_roles = ["user", "system", "assistant", "user"] if turn_reaches_wire else ["user", "assistant", "user"]
    assert [m["role"] for m in with_reminder["messages"]] == expected_roles


ASSISTANT_TURN_BY_SHAPE = {
    "text": {"role": "assistant", "content": "First answer"},
    "tool-calls": {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "toolu_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    },
    "signed-thinking-part": {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "hm", "signature": "s"}],
    },
    "empty-string": {"role": "assistant", "content": ""},
    "whitespace-string": {"role": "assistant", "content": "   "},
    "empty-text-part": {"role": "assistant", "content": [{"type": "text", "text": ""}]},
    "none": {"role": "assistant", "content": None},
    "empty-list": {"role": "assistant", "content": []},
    "unsigned-thinking-part": {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm"}]},
    "signed-thinking-block": {
        "role": "assistant",
        "content": None,
        "thinking_blocks": [{"type": "thinking", "thinking": "hm", "signature": "s"}],
    },
    "redacted-thinking-block": {
        "role": "assistant",
        "content": None,
        "thinking_blocks": [{"type": "redacted_thinking", "data": "x"}],
    },
    "encrypted-thinking-part": {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "hm", "signature": encrypted_reasoning_signature("abc")}],
    },
    "encrypted-redacted-thinking-block": {
        "role": "assistant",
        "content": None,
        "thinking_blocks": [{"type": "redacted_thinking", "data": encrypted_reasoning_signature("abc")}],
    },
    "unsigned-inline-part-hides-signed-block": {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "hm"}],
        "thinking_blocks": [{"type": "thinking", "thinking": "hm", "signature": "s"}],
    },
    "inline-redacted-part-hides-redacted-block": {
        "role": "assistant",
        "content": [{"type": "redacted_thinking", "data": "x"}],
        "thinking_blocks": [{"type": "redacted_thinking", "data": "x"}],
    },
    "text-part-beside-signed-block": {
        "role": "assistant",
        "content": [{"type": "text", "text": "First answer"}],
        "thinking_blocks": [{"type": "thinking", "thinking": "hm", "signature": "s"}],
    },
}


@pytest.mark.parametrize("shape", sorted(ASSISTANT_TURN_BY_SHAPE))
def test_chat_flagged_model_keeps_a_system_exactly_when_the_assistant_turn_after_it_reaches_the_wire(
    local_model_cost_map, shape
):
    first_turn = {"role": "user", "content": "First question"}
    tail = [ASSISTANT_TURN_BY_SHAPE[shape], {"role": "user", "content": "Second question"}]

    without_reminder = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, [first_turn, *tail])
    with_reminder = _chat_request(
        AnthropicConfig(), FLAGGED_CLAUDE, [first_turn, {"role": "system", "content": REMINDER_TEXT}, *tail]
    )

    turn_reaches_wire = [m["role"] for m in without_reminder["messages"]] == ["user", "assistant", "user"]
    expected_roles = ["user", "system", "assistant", "user"] if turn_reaches_wire else ["user", "user"]
    assert [m["role"] for m in with_reminder["messages"]] == expected_roles
    if not turn_reaches_wire:
        assert _texts(with_reminder["messages"][0]) == ["First question", CONVERTED_SYSTEM_NOTE, REMINDER_TEXT]


def test_chat_flagged_model_merges_adjacent_system_messages(local_model_cost_map):
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "First question"},
        {"role": "system", "content": "Reminder one."},
        {"role": "system", "content": "Reminder two."},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
    ]

    result = _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, messages)

    assert [m["role"] for m in result["messages"]] == ["user", "system", "assistant", "user"]
    assert _texts(result["messages"][1]) == ["Reminder one.", "Reminder two."]


def test_chat_unflagged_model_keeps_tool_result_first_when_system_precedes_tool_message(local_model_cost_map):
    messages = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
        },
        {"role": "system", "content": REMINDER_TEXT},
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        {"role": "user", "content": "Thanks"},
    ]

    result = _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, messages)

    assert [m["role"] for m in result["messages"]] == ["user", "assistant", "user"]
    blocks = result["messages"][2]["content"]
    assert blocks[0]["type"] == "tool_result"
    assert blocks[0]["tool_use_id"] == "call_1"
    assert _texts(result["messages"][2]) == [CONVERTED_SYSTEM_NOTE, REMINDER_TEXT, "Thanks"]


def test_chat_transform_request_does_not_mutate_caller_messages(local_model_cost_map):
    messages = _reminder_conversation()
    snapshot = copy.deepcopy(messages)

    _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, messages)

    assert messages == snapshot


_CHAT_CONFIGS = [
    pytest.param(AnthropicConfig, UNFLAGGED_CLAUDE, id="anthropic-unflagged"),
    pytest.param(AnthropicConfig, FLAGGED_CLAUDE, id="anthropic-flagged"),
    pytest.param(VertexAIAnthropicConfig, UNFLAGGED_CLAUDE, id="vertex_ai-unflagged"),
    pytest.param(VertexAIAnthropicConfig, FLAGGED_CLAUDE, id="vertex_ai-flagged"),
    pytest.param(AzureAnthropicConfig, UNFLAGGED_CLAUDE, id="azure_ai-unflagged"),
    pytest.param(AzureAnthropicConfig, FLAGGED_CLAUDE, id="azure_ai-flagged"),
    pytest.param(AmazonAnthropicClaudeConfig, "invoke/us.anthropic.claude-opus-4-7", id="bedrock_invoke-unflagged"),
    pytest.param(AmazonAnthropicClaudeConfig, "invoke/us.anthropic.claude-opus-4-8", id="bedrock_invoke-flagged"),
]


@pytest.mark.parametrize("config_cls, model", _CHAT_CONFIGS)
def test_chat_mid_conversation_system_keeps_earlier_turns_a_prefix_of_the_next_request(
    local_model_cost_map, config_cls, model
):
    """The provider-side prompt cache is a prefix match over ``system`` +
    ``messages``. Whatever the policy for the reminder, turn N's request must
    stay a prefix of turn N+1's request or the whole conversation is re-billed.

    Anthropic combines consecutive same-role messages into one turn, so the
    cache-relevant sequence is ``(role, content block)`` pairs, not the message
    list: a reminder that joins the preceding user turn still extends the prefix.
    """
    conversation = _reminder_conversation()

    earlier = _chat_request(config_cls(), model, copy.deepcopy(conversation[:4]))
    later = _chat_request(config_cls(), model, copy.deepcopy(conversation))

    assert later["system"] == earlier["system"]
    earlier_blocks = _role_block_pairs(earlier["messages"])
    later_blocks = _role_block_pairs(later["messages"])
    assert later_blocks[: len(earlier_blocks)] == earlier_blocks
    assert len(later_blocks) > len(earlier_blocks)


def _role_block_pairs(messages: list[dict]) -> list[tuple[str, object]]:
    return [
        (message["role"], block)
        for message in messages
        for block in (message["content"] if isinstance(message["content"], list) else [message["content"]])
    ]


def _thinking_reply(text: str) -> dict:
    return {
        "role": "assistant",
        "content": text,
        "thinking_blocks": [{"type": "thinking", "thinking": "Working it out.", "signature": f"sig-{text}"}],
    }


def _preserved_thinking_turns(reminder_after_user: bool) -> tuple[list[dict], list[dict], list[dict]]:
    turn_n = [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "First question"}]
    reminder = {"role": "system", "content": REMINDER_TEXT}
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
        "tools": request.get("tools"),
        "messages": request["messages"][:message_count],
    }
    return json.dumps(replayed, sort_keys=True)


def _assert_prefix_stable(requests: list[dict]) -> None:
    for earlier, later in zip(requests, requests[1:]):
        count = len(earlier["messages"])
        assert _replayed_prefix(later, count) == _replayed_prefix(earlier, count)


@pytest.mark.parametrize("reminder_after_user", [True, False])
def test_chat_flagged_model_replays_a_byte_identical_prefix_around_a_mid_conversation_reminder(
    local_model_cost_map, reminder_after_user
):
    """Preserved thinking binds each signed block to the request prefix it was created
    under (``system``, ``tools`` and the earlier messages), so turn N's transformed
    request must be a byte-identical prefix of turn N+1's or the block is dropped."""
    requests = [
        AnthropicConfig().transform_request(
            model="claude-fable-5-1", messages=copy.deepcopy(turn), optional_params={}, litellm_params={}, headers={}
        )
        for turn in _preserved_thinking_turns(reminder_after_user)
    ]

    _assert_prefix_stable(requests)
    assert [m["role"] for m in requests[1]["messages"]] == ["user", "assistant", "user", "system"]
    assert [m["role"] for m in requests[2]["messages"]] == ["user", "assistant", "user", "system", "assistant", "user"]


def test_chat_dummy_tool_result_for_an_orphaned_tool_call_replays_a_byte_identical_prefix(
    local_model_cost_map, monkeypatch
):
    monkeypatch.setattr(litellm, "modify_params", True)
    tools = [
        {"name": "lookup", "description": "Look something up", "input_schema": {"type": "object", "properties": {}}}
    ]
    orphaned_call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
    }
    turn_n = [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "First question"},
        orphaned_call,
    ]
    turn_n_plus_one = [*turn_n, _thinking_reply("First answer"), {"role": "user", "content": "Second question"}]
    requests = [
        AnthropicConfig().transform_request(
            model="claude-fable-5-1",
            messages=copy.deepcopy(turn),
            optional_params={"tools": copy.deepcopy(tools)},
            litellm_params={},
            headers={},
        )
        for turn in (turn_n, turn_n_plus_one)
    ]

    _assert_prefix_stable(requests)
    assert [m["role"] for m in requests[0]["messages"]] == ["user", "assistant", "user"]
    assert requests[0]["messages"][2]["content"][0]["type"] == "tool_result"


anthropic_chunk_list: Final = [
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "To"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " answer"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " your question about the weather"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " in Boston and Los"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " Angeles today, I'll"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " need to"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " use"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " the"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " get_current_weather"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " function"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " for"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " both"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " cities"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": ". Let"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " me fetch"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " that"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " information"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " for"},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": " you."},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {
            "type": "tool_use",
            "id": "toolu_12345",
            "name": "get_current_weather",
            "input": {},
        },
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": ""},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '{"locat'},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": 'ion": "Bos'},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": 'ton, MA"}'},
    },
    {"type": "content_block_stop", "index": 1},
    {
        "type": "content_block_start",
        "index": 2,
        "content_block": {
            "type": "tool_use",
            "id": "toolu_023423423",
            "name": "get_current_weather",
            "input": {},
        },
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": ""},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": '{"l'},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": "oca"},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": "tio"},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": 'n": "Lo'},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": "s Angel"},
    },
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "input_json_delta", "partial_json": 'es, CA"}'},
    },
    {"type": "content_block_stop", "index": 2},
    {
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 137},
    },
    {"type": "message_stop"},
]


def _make_transform_request(optional_params: dict, litellm_params: dict) -> dict:

    return AnthropicConfig().transform_request(
        model="claude-3-5-sonnet-20241022",
        messages=[{"role": "user", "content": "hi"}],
        optional_params=optional_params,
        litellm_params=litellm_params,
        headers={},
    )


def test_anthropic_tool_streaming():
    """
    OpenAI starts tool_use indexes at 0 for the first tool, regardless of preceding text.

    Anthropic gives tool_use indexes starting at the first chunk, meaning they often start at 1
    when they should start at 0
    """
    litellm.set_verbose = True
    response_iter = ModelResponseIterator([], False)

    # First index is 0, we'll start earlier because incrementing is easier
    correct_tool_index = -1
    for chunk in anthropic_chunk_list:
        parsed_chunk = response_iter.chunk_parser(chunk)
        if tool_use := parsed_chunk.get("tool_use"):
            # We only increment when a new block starts
            if tool_use.get("id") is not None:
                correct_tool_index += 1
            assert tool_use["index"] == correct_tool_index


def test_process_anthropic_headers_empty():
    result = process_anthropic_headers({})
    assert result == {}, "Expected empty dictionary for no input"


def test_process_anthropic_headers_with_all_headers():
    input_headers = Headers(
        {
            "anthropic-ratelimit-requests-limit": "100",
            "anthropic-ratelimit-requests-remaining": "90",
            "anthropic-ratelimit-tokens-limit": "10000",
            "anthropic-ratelimit-tokens-remaining": "9000",
            "other-header": "value",
        }
    )

    expected_output = {
        "x-ratelimit-limit-requests": "100",
        "x-ratelimit-remaining-requests": "90",
        "x-ratelimit-limit-tokens": "10000",
        "x-ratelimit-remaining-tokens": "9000",
        "llm_provider-anthropic-ratelimit-requests-limit": "100",
        "llm_provider-anthropic-ratelimit-requests-remaining": "90",
        "llm_provider-anthropic-ratelimit-tokens-limit": "10000",
        "llm_provider-anthropic-ratelimit-tokens-remaining": "9000",
        "llm_provider-other-header": "value",
    }

    result = process_anthropic_headers(input_headers)
    assert result == expected_output, "Unexpected output for all Anthropic headers"


def test_process_anthropic_headers_with_partial_headers():
    input_headers = Headers(
        {
            "anthropic-ratelimit-requests-limit": "100",
            "anthropic-ratelimit-tokens-remaining": "9000",
            "other-header": "value",
        }
    )

    expected_output = {
        "x-ratelimit-limit-requests": "100",
        "x-ratelimit-remaining-tokens": "9000",
        "llm_provider-anthropic-ratelimit-requests-limit": "100",
        "llm_provider-anthropic-ratelimit-tokens-remaining": "9000",
        "llm_provider-other-header": "value",
    }

    result = process_anthropic_headers(input_headers)
    assert result == expected_output, "Unexpected output for partial Anthropic headers"


def test_process_anthropic_headers_with_no_matching_headers():
    input_headers = Headers({"unrelated-header-1": "value1", "unrelated-header-2": "value2"})

    expected_output = {
        "llm_provider-unrelated-header-1": "value1",
        "llm_provider-unrelated-header-2": "value2",
    }

    result = process_anthropic_headers(input_headers)
    assert result == expected_output, "Unexpected output for non-matching headers"


@pytest.mark.parametrize(
    "computer_tool_used, prompt_caching_set, expected_beta_header",
    [
        ("computer_20250124", False, True),
        (None, True, False),
        ("computer_20250124", True, True),
        (None, False, False),
    ],
)
def test_anthropic_beta_header(computer_tool_used, prompt_caching_set, expected_beta_header):
    headers = litellm.AnthropicConfig().get_anthropic_headers(
        api_key="fake-api-key",
        computer_tool_used=computer_tool_used,
        prompt_caching_set=prompt_caching_set,
    )

    if expected_beta_header:
        assert "anthropic-beta" in headers
    else:
        assert "anthropic-beta" not in headers


@pytest.mark.parametrize(
    "cache_control_location",
    [
        "inside_function",
        "outside_function",
    ],
)
def test_anthropic_tool_helper(cache_control_location):
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    tool = {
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

    if cache_control_location == "inside_function":
        tool["function"]["cache_control"] = {"type": "ephemeral"}
    else:
        tool["cache_control"] = {"type": "ephemeral"}

    tool, _ = AnthropicConfig().map_tool_helper(tool=tool)

    assert tool["cache_control"] == {"type": "ephemeral"}


def test_create_json_tool_call_for_response_format():
    """
    tests using response_format=json with anthropic

    A tool call to anthropic is made when response_format=json is used.

    """

    config = AnthropicConfig()

    tool = config._create_json_tool_call_for_response_format()
    assert tool["name"] == "json_tool_call"
    _input_schema = tool.get("input_schema")
    assert _input_schema is not None
    assert _input_schema.get("type") == "object"
    assert _input_schema.get("additionalProperties") is True
    assert _input_schema.get("properties") == {}

    custom_schema = {"name": {"type": "string"}, "age": {"type": "integer"}}
    tool = config._create_json_tool_call_for_response_format(json_schema=custom_schema)
    assert tool["name"] == "json_tool_call"
    _input_schema = tool.get("input_schema")
    assert _input_schema is not None
    assert _input_schema.get("type") == "object"
    assert _input_schema.get("name") == custom_schema["name"]
    assert _input_schema.get("age") == custom_schema["age"]
    assert "additionalProperties" not in _input_schema


def test_convert_tool_response_to_message_with_values():
    """Test converting a tool response with 'values' key to a message"""
    tool_calls = [
        ChatCompletionToolCallChunk(
            id="test_id",
            type="function",
            function=ChatCompletionToolCallFunctionChunk(
                name="json_tool_call",
                arguments='{"values": {"name": "John", "age": 30}}',
            ),
            index=0,
        )
    ]

    message = AnthropicConfig.convert_tool_response_to_message(tool_calls=tool_calls)

    assert message is not None
    assert message.content == '{"name": "John", "age": 30}'


def test_convert_tool_response_to_message_without_values():
    """
    Test converting a tool response without 'values' key to a message

    Anthropic API returns the JSON schema in the tool call, OpenAI Spec expects it in the message. This test ensures that the tool call is converted to a message correctly.

    Relevant issue: https://github.com/BerriAI/litellm/issues/6741
    """
    tool_calls = [
        ChatCompletionToolCallChunk(
            id="test_id",
            type="function",
            function=ChatCompletionToolCallFunctionChunk(
                name="json_tool_call", arguments='{"name": "John", "age": 30}'
            ),
            index=0,
        )
    ]

    message = AnthropicConfig.convert_tool_response_to_message(tool_calls=tool_calls)

    assert message is not None
    assert message.content == '{"name": "John", "age": 30}'


def test_convert_tool_response_to_message_invalid_json():
    """Test converting a tool response with invalid JSON"""
    tool_calls = [
        ChatCompletionToolCallChunk(
            id="test_id",
            type="function",
            function=ChatCompletionToolCallFunctionChunk(name="json_tool_call", arguments="invalid json"),
            index=0,
        )
    ]

    message = AnthropicConfig.convert_tool_response_to_message(tool_calls=tool_calls)

    assert message is not None
    assert message.content == "invalid json"


def test_convert_tool_response_to_message_no_arguments():
    """Test converting a tool response with no arguments"""
    tool_calls = [
        ChatCompletionToolCallChunk(
            id="test_id",
            type="function",
            function=ChatCompletionToolCallFunctionChunk(name="json_tool_call"),
            index=0,
        )
    ]

    message = AnthropicConfig.convert_tool_response_to_message(tool_calls=tool_calls)

    assert message is None


_RISK_SCHEMA: Final = {
    "$defs": {"Owner": {"title": "Owner", "type": "object", "properties": {"team": {"type": "string"}}}},
    "title": "RiskAssessment",
    "type": "object",
    "properties": {
        "tier": {"title": "Tier", "type": "integer"},
        "summary": {"title": "Summary", "type": "string"},
        "owner": {"$ref": "#/$defs/Owner"},
    },
    "required": ["tier", "summary"],
}
_RISK_OBJECT: Final = {"tier": 3, "summary": "Two-hour read-only window on the loyalty APIs"}
_PERSON_SCHEMA: Final = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
}
_OPTIONAL_FIELDS_SCHEMA: Final = {
    "type": "object",
    "properties": {"note": {"type": "string"}, "score": {"type": "integer"}},
}
_TREE_SCHEMA: Final = {
    "type": "object",
    "properties": {"value": {"type": "integer"}, "child": {"type": "object"}},
    "required": ["value"],
}
_OPEN_SCORE_SCHEMA: Final = {
    "type": "object",
    "properties": {"score": {"type": "integer"}},
    "additionalProperties": True,
}
_VALUES_SCHEMA: Final = {"type": "object", "properties": {"values": {"type": "array"}}, "required": ["values"]}
_REMOTE_REF_SCHEMA: Final = {**_PERSON_SCHEMA, "$ref": "https://schemas.example.com/person.json"}
_LOOSE_SCHEMA: Final = {"type": "object", "properties": {"name": {"type": "string"}, "email": {"type": "string"}}}
_CLOSED_CONTACT_SCHEMA: Final = {**_LOOSE_SCHEMA, "additionalProperties": False}
_CONTACT: Final = {"name": "Ada", "email": "ada@example.com"}
_NAMED_BOOK_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string"}, "author": {"type": "string"}},
            "required": ["title", "author"],
            "additionalProperties": False,
        },
    },
    "required": ["name", "parameters"],
    "additionalProperties": False,
}
_NAMED_BOOK: Final = {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": {"title": "Dune", "author": "Frank Herbert"}}
_RECURSIVE_NODE_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "title": {"type": "string"},
        "parent": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
    },
    "required": ["id", "title"],
}
_CHILD_WITHOUT_TITLE: Final = {"id": "child-7", "parent": {"id": "root-1", "title": "Root", "parent": None}}
_JSON_OBJECT_MODE_SCHEMA: Final = {"type": "object", "properties": {}, "additionalProperties": True}
_SUMMARY_PROPERTIES: Final = {"summary": {"type": "string"}}
_PER_USER_SCHEMA: Final = {
    "type": "object",
    "properties": _SUMMARY_PROPERTIES,
    "additionalProperties": {"type": "object"},
}
_PER_USER_PATTERN_SCHEMA: Final = {
    "type": "object",
    "properties": _SUMMARY_PROPERTIES,
    "patternProperties": {"^user_": {"type": "object"}},
}
_PER_USER_ANSWER: Final = {"user_1": {"summary": "likes tea", "visits": 3}}


def _schema(document: dict[str, object]) -> ResponseFormatSchema:
    schema = response_format_schema(document)
    assert schema is not None
    return schema


def _json_tool_call(arguments: object) -> list[ChatCompletionToolCallChunk]:
    return [
        ChatCompletionToolCallChunk(
            id="toolu_1",
            type="function",
            function=ChatCompletionToolCallFunctionChunk(
                name=RESPONSE_FORMAT_TOOL_NAME, arguments=json.dumps(arguments)
            ),
            index=0,
        )
    ]


@pytest.mark.parametrize(
    "schema, tool_input, expected_content",
    [
        pytest.param(
            _RISK_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _RISK_OBJECT},
            _RISK_OBJECT,
            id="name_and_parameters_envelope",
        ),
        pytest.param(_RISK_SCHEMA, {"input": _RISK_OBJECT}, _RISK_OBJECT, id="input_wrapper"),
        pytest.param(_RISK_SCHEMA, {"arguments": _RISK_OBJECT}, _RISK_OBJECT, id="arguments_wrapper"),
        pytest.param(
            _PERSON_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": {"name": "Ada", "age": 36}},
            {"name": "Ada", "age": 36},
            id="envelope_key_shared_with_a_schema_property",
        ),
        pytest.param(
            _OPTIONAL_FIELDS_SCHEMA,
            {"input": {"score": 7}},
            {"score": 7},
            id="wrapper_around_an_all_optional_schema",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"parameter": {"value": _RISK_OBJECT}},
            _RISK_OBJECT,
            id="two_level_envelope",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"parameter_name": "RiskAssessment", "parameter_value": _RISK_OBJECT},
            _RISK_OBJECT,
            id="string_label_beside_the_wrapper",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"$FUNCTION_NAME": RESPONSE_FORMAT_TOOL_NAME, "PARAMETER_VALUE": _RISK_OBJECT},
            _RISK_OBJECT,
            id="foreign_tool_name_key_beside_the_wrapper",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"note": "read-only window", **_RISK_OBJECT},
            {"note": "read-only window", **_RISK_OBJECT},
            id="string_label_beside_schema_keys",
        ),
        pytest.param(
            {**_RISK_SCHEMA, "required": "tier"},
            {"parameter_name": "RiskAssessment", "parameter_value": _RISK_OBJECT},
            {"parameter_name": "RiskAssessment", "parameter_value": _RISK_OBJECT},
            id="string_label_when_required_is_malformed",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "arguments": json.dumps(_RISK_OBJECT)},
            _RISK_OBJECT,
            id="tool_name_envelope_holding_encoded_json",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"tier": 1, "parameters": _RISK_OBJECT},
            {"tier": 1, "parameters": _RISK_OBJECT},
            id="schema_key_beside_a_wrapper_key",
        ),
        pytest.param(
            _RECURSIVE_NODE_SCHEMA,
            _CHILD_WITHOUT_TITLE,
            _CHILD_WITHOUT_TITLE,
            id="recursive_schema_keeps_the_answer_over_its_complete_parent",
        ),
        pytest.param(
            {**_RISK_SCHEMA, "$schema": 5},
            {"input": _RISK_OBJECT},
            _RISK_OBJECT,
            id="non_string_dollar_schema",
        ),
        pytest.param(
            _OPEN_SCORE_SCHEMA,
            {"meta": {"score": 7}, "label": "keep"},
            {"meta": {"score": 7}, "label": "keep"},
            id="valid_answer_with_extra_keys_and_a_schema_shaped_nested_object",
        ),
        pytest.param(_VALUES_SCHEMA, {"values": [1, 2]}, {"values": [1, 2]}, id="values_is_a_schema_property"),
        pytest.param(
            _REMOTE_REF_SCHEMA,
            {"input": {"name": "Ada", "age": 36}},
            {"name": "Ada", "age": 36},
            id="remote_ref_schema_falls_back_to_key_matching",
        ),
        pytest.param(
            _CLOSED_CONTACT_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _CONTACT},
            _CONTACT,
            id="tool_name_envelope_when_the_schema_lists_no_required_keys",
        ),
        pytest.param(
            _LOOSE_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _CONTACT},
            _CONTACT,
            id="tool_name_envelope_on_an_open_schema",
        ),
        pytest.param(_NAMED_BOOK_SCHEMA, _NAMED_BOOK, _NAMED_BOOK, id="accepted_answer_whose_name_is_the_tool_name"),
        pytest.param(
            _LOOSE_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "email": "ada@example.com"},
            {"name": RESPONSE_FORMAT_TOOL_NAME, "email": "ada@example.com"},
            id="tool_name_value_without_a_nested_object_stays",
        ),
        pytest.param(_RISK_SCHEMA, _RISK_OBJECT, _RISK_OBJECT, id="plain_schema_object"),
        pytest.param(
            _TREE_SCHEMA,
            {"value": 1, "child": {"value": 2}},
            {"value": 1, "child": {"value": 2}},
            id="schema_object_whose_property_holds_a_schema_shaped_object",
        ),
        pytest.param(_RISK_SCHEMA, {"input": {"tier": 3}}, {"tier": 3}, id="inner_object_missing_required_key"),
        pytest.param(_RISK_SCHEMA, {"values": {"tier": 2}}, {"tier": 2}, id="values_wrapper_missing_required_key"),
        pytest.param(
            _RISK_SCHEMA,
            {"first": _RISK_OBJECT, "second": _RISK_OBJECT},
            {"first": _RISK_OBJECT, "second": _RISK_OBJECT},
            id="two_candidate_objects",
        ),
        pytest.param(
            _OPTIONAL_FIELDS_SCHEMA,
            {"meta": {"source": "change-request"}},
            {"meta": {"source": "change-request"}},
            id="inner_object_without_schema_keys",
        ),
        pytest.param(
            _JSON_OBJECT_MODE_SCHEMA,
            {"input": _RISK_OBJECT},
            {"input": _RISK_OBJECT},
            id="json_object_mode_without_schema_properties",
        ),
        pytest.param(
            _JSON_OBJECT_MODE_SCHEMA,
            {"values": _RISK_OBJECT},
            _RISK_OBJECT,
            id="json_object_mode_values_wrapper",
        ),
        pytest.param(
            _JSON_OBJECT_MODE_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _RISK_OBJECT},
            _RISK_OBJECT,
            id="json_object_mode_tool_name_envelope",
        ),
        pytest.param(_PER_USER_SCHEMA, _PER_USER_ANSWER, _PER_USER_ANSWER, id="key_allowed_by_additional_properties"),
        pytest.param(
            _PER_USER_PATTERN_SCHEMA, _PER_USER_ANSWER, _PER_USER_ANSWER, id="key_allowed_by_pattern_properties"
        ),
        pytest.param(_OPEN_SCORE_SCHEMA, {"input": {"score": 7}}, {"input": {"score": 7}}, id="key_allowed_by_true"),
        pytest.param(
            {**_PER_USER_SCHEMA, "required": ["summary"]},
            {"input": {"summary": "likes tea"}},
            {"summary": "likes tea"},
            id="allowed_key_on_a_schema_with_required_keys",
        ),
        pytest.param(
            _PER_USER_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": {"summary": "likes tea"}},
            {"summary": "likes tea"},
            id="tool_name_envelope_on_a_schema_allowing_extra_keys",
        ),
        pytest.param(
            {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["payload"]},
            {"payload": {"id": "abc", "rows": 3}},
            {"payload": {"id": "abc", "rows": 3}},
            id="key_listed_only_in_required",
        ),
        pytest.param(
            _RISK_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "arguments": {"input": _RISK_OBJECT}},
            _RISK_OBJECT,
            id="tool_name_envelope_around_an_input_wrapper",
        ),
        pytest.param(
            _PER_USER_SCHEMA,
            {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _PER_USER_ANSWER},
            _PER_USER_ANSWER,
            id="tool_name_envelope_around_an_answer_with_one_allowed_key",
        ),
    ],
)
def test_convert_tool_response_to_message_unwraps_only_an_unambiguous_schema_envelope(
    schema: dict, tool_input: dict, expected_content: dict
):
    message = AnthropicConfig.convert_tool_response_to_message(
        tool_calls=_json_tool_call(tool_input),
        response_format_schema=_schema(schema),
    )

    assert message is not None
    assert json.loads(message.content) == expected_content


def test_convert_tool_response_to_message_keeps_non_ascii_text_in_an_unwrapped_answer():
    answer = {"tier": 3, "summary": "Hôtel Lutetia, 東京"}

    message = AnthropicConfig.convert_tool_response_to_message(
        tool_calls=_json_tool_call({"input": answer}),
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert message is not None
    assert "Hôtel Lutetia, 東京" in message.content
    assert json.loads(message.content) == answer


def test_convert_tool_response_to_message_answer_with_a_lone_surrogate_stays_utf8_encodable():
    answer = {"tier": 3, "summary": "smile \ud83d end"}

    message = AnthropicConfig.convert_tool_response_to_message(
        tool_calls=_json_tool_call({"input": answer}),
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert message is not None
    assert json.loads(message.content.encode("utf-8")) == answer


_TOO_DEEP_TO_DECODE: Final = "[" * 100_000 + "]" * 100_000


@pytest.mark.parametrize(
    "arguments",
    [json.dumps({"name": RESPONSE_FORMAT_TOOL_NAME, "arguments": _TOO_DEEP_TO_DECODE}), _TOO_DEEP_TO_DECODE],
    ids=["encoded_inner_object", "whole_arguments"],
)
def test_convert_tool_response_to_message_keeps_arguments_too_deep_to_decode(arguments: str):
    message = AnthropicConfig.convert_tool_response_to_message(
        tool_calls=[
            ChatCompletionToolCallChunk(
                id="toolu_1",
                type="function",
                function=ChatCompletionToolCallFunctionChunk(name=RESPONSE_FORMAT_TOOL_NAME, arguments=arguments),
                index=0,
            )
        ],
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert message is not None
    assert message.content == arguments


@pytest.mark.parametrize("arguments", ["[1, 2]", '"x"', "5"])
def test_convert_tool_response_to_message_keeps_a_non_object_answer_as_written(arguments: str) -> None:
    message: Final = AnthropicConfig.convert_tool_response_to_message(
        tool_calls=[
            ChatCompletionToolCallChunk(
                id="toolu_1",
                type="function",
                function=ChatCompletionToolCallFunctionChunk(name=RESPONSE_FORMAT_TOOL_NAME, arguments=arguments),
                index=0,
            )
        ],
        response_format_schema=None,
    )

    assert message is not None
    assert message.content == arguments


_DEEPLY_NESTED: Final = "[" * 300 + "]" * 300


@pytest.mark.parametrize(
    "arguments, schema, expected",
    [
        pytest.param('{"values": ' + _DEEPLY_NESTED + "}", None, _DEEPLY_NESTED, id="values_answer"),
        pytest.param(
            '{"name": "json_tool_call", "parameters": {"tier": ' + _DEEPLY_NESTED + ', "summary": "x"}}',
            _RISK_SCHEMA,
            '{"tier": ' + _DEEPLY_NESTED + ', "summary": "x"}',
            id="envelope",
        ),
    ],
)
def test_convert_tool_response_to_message_unwraps_a_deeply_nested_answer(
    arguments: str, schema: dict[str, object] | None, expected: str
) -> None:
    message = AnthropicConfig.convert_tool_response_to_message(
        tool_calls=[
            ChatCompletionToolCallChunk(
                id="toolu_1",
                type="function",
                function=ChatCompletionToolCallFunctionChunk(name=RESPONSE_FORMAT_TOOL_NAME, arguments=arguments),
                index=0,
            )
        ],
        response_format_schema=None if schema is None else _schema(schema),
    )

    assert message is not None
    assert message.content == expected


_DIGITS_PAST_THE_INT_LIMIT: Final = "1" * (sys.get_int_max_str_digits() + 1)


@pytest.mark.parametrize(
    "arguments, schema, expected",
    [
        pytest.param('{"values": [1e400, "\u00e9"]}', None, '[1e400, "\\u00e9"]', id="values_number_past_a_float"),
        pytest.param(
            '{"values": [' + _DIGITS_PAST_THE_INT_LIMIT + "]}",
            None,
            "[" + _DIGITS_PAST_THE_INT_LIMIT + "]",
            id="values_integer_past_the_digit_limit",
        ),
        pytest.param('{"count":-1e400}', None, '{"count": -1e400}', id="schemaless_answer_number_past_a_float"),
        pytest.param(
            '{"values": [1e400, -1E-400, 0e-400]}',
            None,
            "[1e400, -1E-400, 0.0]",
            id="values_numbers_past_a_float_both_ways",
        ),
        pytest.param(
            '{"name": "json_tool_call", "parameters": {"tier": 2.5e-400, "summary": "x"}}',
            _RISK_SCHEMA,
            '{"tier": 2.5e-400, "summary": "x"}',
            id="envelope_number_below_a_float",
        ),
        pytest.param(
            '{"name": "json_tool_call", "parameters": {"tier": 1e400, "summary": "\u00e9"}}',
            _RISK_SCHEMA,
            '{"tier": 1e400, "summary": "\u00e9"}',
            id="envelope_number_past_a_float",
        ),
        pytest.param(
            '{"tier":' + _DIGITS_PAST_THE_INT_LIMIT + ',"summary":"x"}',
            _RISK_SCHEMA,
            '{"tier": ' + _DIGITS_PAST_THE_INT_LIMIT + ', "summary": "x"}',
            id="answer_integer_past_the_digit_limit",
        ),
    ],
)
def test_convert_tool_response_to_message_keeps_out_of_range_numbers_as_the_model_wrote_them(
    arguments: str, schema: dict[str, object] | None, expected: str
):
    message = AnthropicConfig.convert_tool_response_to_message(
        tool_calls=[
            ChatCompletionToolCallChunk(
                id="toolu_1",
                type="function",
                function=ChatCompletionToolCallFunctionChunk(name=RESPONSE_FORMAT_TOOL_NAME, arguments=arguments),
                index=0,
            )
        ],
        response_format_schema=None if schema is None else _schema(schema),
    )

    assert message is not None
    assert message.content == expected


@pytest.mark.parametrize(
    "blocks, expected",
    [
        pytest.param(
            ('{"tier": 1e400}', '{"summary": "x"}'), '{"tier": 1e400, "summary": "x"}', id="number_past_a_float_first"
        ),
        pytest.param(
            ('{"summary": "x"}', '{"tier": ' + _DIGITS_PAST_THE_INT_LIMIT + "}"),
            '{"summary": "x", "tier": ' + _DIGITS_PAST_THE_INT_LIMIT + "}",
            id="integer_past_the_digit_limit_last",
        ),
        pytest.param(
            (
                '{"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 1e400}',
                '{"$PARAMETER_NAME": "summary", "$PARAMETER_VALUE": "x"}',
            ),
            '{"tier": 1e400, "summary": "x"}',
            id="named_field_number_past_a_float_first",
        ),
        pytest.param(
            (
                ' {"$PARAMETER_NAME":"summary","$PARAMETER_VALUE":"Jos\u00e9"} ',
                '{"$PARAMETER_NAME":"tier","$PARAMETER_VALUE":' + _DIGITS_PAST_THE_INT_LIMIT + "}",
            ),
            '{"summary": "Jos\u00e9", "tier": ' + _DIGITS_PAST_THE_INT_LIMIT + "}",
            id="compact_named_field_integer_past_the_digit_limit_last",
        ),
    ],
)
def test_convert_tool_response_to_message_joins_split_fields_keeping_out_of_range_numbers_as_written(
    blocks: tuple[str, ...], expected: str
):
    message = AnthropicConfig.convert_tool_response_to_message(
        tool_calls=[
            ChatCompletionToolCallChunk(
                id=f"toolu_{index}",
                type="function",
                function=ChatCompletionToolCallFunctionChunk(name=RESPONSE_FORMAT_TOOL_NAME, arguments=block),
                index=index,
            )
            for index, block in enumerate(blocks)
        ],
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert message is not None
    assert message.content == expected


@pytest.mark.parametrize(
    "document",
    [
        {"type": "object", "properties": ["tier", "summary"]},
        {"type": "object", "properties": "tier"},
        ["tier", "summary"],
    ],
    ids=["properties_list", "properties_string", "schema_list"],
)
def test_response_format_schema_rejects_a_malformed_schema(document: object):
    assert response_format_schema(document) is None


def test_json_mode_with_user_tool_call_unwraps_the_envelope_into_content():
    user_tool_call: Final = ChatCompletionToolCallChunk(
        id="toolu_user",
        type="function",
        function=ChatCompletionToolCallFunctionChunk(name="lookup_change_window", arguments='{"system": "ledger"}'),
        index=1,
    )

    replacement, remaining_tool_calls, extra_content = AnthropicConfig()._resolve_json_mode_non_streaming(
        json_mode=True,
        tool_calls=[*_json_tool_call({"input": _RISK_OBJECT}), user_tool_call],
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert replacement is None
    assert remaining_tool_calls == [user_tool_call]
    assert extra_content is not None
    assert json.loads(extra_content) == _RISK_OBJECT


def test_vertex_claude_tool_emulated_response_format_returns_the_object_the_model_wrapped():
    config = VertexAIAnthropicConfig()
    optional_params = config.map_openai_params(
        non_default_params={
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup_change_window",
                        "parameters": {
                            "type": "object",
                            "properties": {"system": {"type": "string"}},
                            "required": ["system"],
                        },
                    },
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "RiskAssessment", "schema": _RISK_SCHEMA},
            },
        },
        optional_params={},
        model="claude-emulated-structured-output",
        drop_params=False,
    )
    json_mode = optional_params.pop("json_mode")
    request = config.transform_request(
        model="claude-emulated-structured-output",
        messages=[{"role": "user", "content": "Assess this change request"}],
        optional_params={**optional_params, "is_vertex_request": True},
        litellm_params={},
        headers={},
    )
    json_tool = next(tool for tool in request["tools"] if tool["name"] == RESPONSE_FORMAT_TOOL_NAME)
    assert json_tool["input_schema"]["required"] == ["tier", "summary"]
    assert "output_format" not in request
    assert "output_config" not in request
    completion_response = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-emulated-structured-output",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": RESPONSE_FORMAT_TOOL_NAME,
                "input": {"name": RESPONSE_FORMAT_TOOL_NAME, "parameters": _RISK_OBJECT},
            }
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 30},
    }

    result = config.transform_response(
        model="claude-emulated-structured-output",
        raw_response=httpx.Response(200, json=completion_response),
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data=request,
        messages=[{"role": "user", "content": "Assess this change request"}],
        optional_params=optional_params,
        litellm_params={},
        encoding=None,
        json_mode=json_mode,
    )

    assert json.loads(result.choices[0].message.content) == _RISK_OBJECT
    assert result.choices[0].message.tool_calls is None
    assert result.choices[0].finish_reason == "stop"


_SPLIT_RISK_SCHEMA: Final = {
    "title": "RiskAssessment",
    "type": "object",
    "properties": {
        "tier": {"type": "integer"},
        "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "score": {"type": "integer"},
        "summary": {"type": "string"},
        "affected_systems": {"type": "array", "items": {"type": "string"}},
        "findings": {"type": "array", "items": {"type": "object"}},
        "rollback_plan": {"type": "string"},
        "requires_downtime": {"type": "boolean"},
    },
    "required": [
        "tier",
        "risk_level",
        "score",
        "summary",
        "affected_systems",
        "findings",
        "rollback_plan",
        "requires_downtime",
    ],
}
_SPLIT_RISK_OBJECT: Final = {
    "tier": 1,
    "risk_level": "high",
    "score": 78,
    "summary": "Migrating loyalty-points ledger DB to managed cloud with weekend read-only cutover; financial data, high risk.",
    "affected_systems": ["Loyalty-points ledger DB", "Loyalty rewards API", "Reporting/analytics pipeline"],
    "findings": [
        {
            "title": "Financial data integrity risk",
            "severity": "high",
            "detail": "Loyalty points are monetary-equivalent; any sync error causes customer-facing balance discrepancies.",
        },
        {
            "title": "Weekend support coverage",
            "severity": "low",
            "detail": "Reduced staff availability over weekend may delay incident response if issues arise.",
        },
    ],
    "rollback_plan": "Keep old cluster live/read-only; revert DNS/connection strings to original cluster if migration fails.",
    "requires_downtime": True,
}
# Block shape captured from vertex_ai/claude-sonnet-5 tool emulation on 2026-10-13, one tool_use block per field
_SPLIT_RISK_BLOCKS: Final = tuple(
    {"$FUNCTION_NAME": "RiskAssessment", "$PARAMETER_NAME": name, "$PARAMETER_VALUE": value}
    for name, value in _SPLIT_RISK_OBJECT.items()
)
_CONTACT_SCHEMA: Final = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
    "required": ["name", "email"],
}
_OPTIONAL_CONTACT_SCHEMA: Final = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "email": {"type": "string"}, "phone": {"type": "string"}},
}
_FLAGS_SCHEMA: Final = {
    "type": "object",
    "properties": {"urgent": {"type": "boolean"}, "reviewed": {"type": "boolean"}},
    "required": ["urgent", "reviewed"],
}


def _json_tool_calls(*blocks: object) -> list[ChatCompletionToolCallChunk]:
    return list(chain.from_iterable(_json_tool_call(block) for block in blocks))


def test_vertex_claude_json_answer_split_into_one_tool_block_per_field_returns_one_schema_object():
    config = VertexAIAnthropicConfig()
    optional_params = config.map_openai_params(
        non_default_params={
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "RiskAssessment", "schema": _SPLIT_RISK_SCHEMA},
            },
        },
        optional_params={},
        model="claude-emulated-structured-output",
        drop_params=False,
    )
    json_mode = optional_params.pop("json_mode")
    completion_response = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-emulated-structured-output",
        "content": [
            {"type": "tool_use", "id": f"toolu_{index}", "name": RESPONSE_FORMAT_TOOL_NAME, "input": block}
            for index, block in enumerate(_SPLIT_RISK_BLOCKS)
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 30},
    }

    result = config.transform_response(
        model="claude-emulated-structured-output",
        raw_response=httpx.Response(200, json=completion_response),
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "Assess this change request"}],
        optional_params=optional_params,
        litellm_params={},
        encoding=None,
        json_mode=json_mode,
    )

    assert json.loads(result.choices[0].message.content) == _SPLIT_RISK_OBJECT
    assert result.choices[0].message.tool_calls is None
    assert result.choices[0].finish_reason == "stop"


@pytest.mark.parametrize(
    "schema, blocks, expected_content",
    [
        pytest.param(
            _RISK_SCHEMA,
            (
                {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": _RISK_OBJECT["tier"]},
                {"$PARAMETER_NAME": "summary", "$PARAMETER_VALUE": _RISK_OBJECT["summary"]},
            ),
            _RISK_OBJECT,
            id="name_and_value_keys_only",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            (
                {"function": "Contact", "parameter_name": "name", "parameter_value": "Ada"},
                {"function": "Contact", "parameter_name": "email", "parameter_value": "ada@example.com"},
            ),
            {"name": "Ada", "email": "ada@example.com"},
            id="string_values_beside_a_repeated_label",
        ),
        pytest.param(
            _FLAGS_SCHEMA,
            ({"field": "urgent", "value": True}, {"field": "reviewed", "value": True}),
            {"urgent": True, "reviewed": True},
            id="every_field_holds_the_same_value",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            ({"field": "name", "value": "unknown"}, {"field": "email", "value": "unknown"}),
            {"name": "unknown", "email": "unknown"},
            id="every_field_holds_the_same_string",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            ({"name": "unknown"}, {"email": "unknown"}),
            {"name": "unknown", "email": "unknown"},
            id="one_partial_object_per_field",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            ({}, {"name": "unknown"}, {"email": "unknown"}),
            {"name": "unknown", "email": "unknown"},
            id="empty_object_then_one_partial_object_per_field",
        ),
        pytest.param(
            _OPTIONAL_CONTACT_SCHEMA,
            ({"name": "Ada", "email": "ada@example.com"}, {"phone": "555-0100"}),
            {"name": "Ada", "email": "ada@example.com", "phone": "555-0100"},
            id="partial_objects_of_uneven_size_on_a_schema_with_no_required_list",
        ),
    ],
)
def test_json_tool_blocks_that_each_name_one_schema_property_become_one_object(
    schema: dict[str, object], blocks: tuple[object, ...], expected_content: dict[str, object]
):
    replacement, remaining_tool_calls, extra_content = AnthropicConfig()._resolve_json_mode_non_streaming(
        json_mode=True,
        tool_calls=_json_tool_calls(*blocks),
        response_format_schema=_schema(schema),
    )

    assert replacement is not None
    assert replacement.content == json.dumps(expected_content)
    assert remaining_tool_calls == []
    assert extra_content is None


@pytest.mark.parametrize(
    "schema, blocks",
    [
        pytest.param(_RISK_SCHEMA, ({"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3},), id="one_field_alone"),
        pytest.param(
            _RISK_SCHEMA,
            ({"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3}, {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 4}),
            id="same_property_named_twice",
        ),
        pytest.param(
            _RISK_SCHEMA,
            (
                {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3},
                {"$PARAMETER_NAME": "color", "$PARAMETER_VALUE": "red"},
            ),
            id="property_the_schema_does_not_declare",
        ),
        pytest.param(
            _RISK_SCHEMA,
            (
                {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3},
                {"parameter_name": "summary", "parameter_value": "Read-only window"},
            ),
            id="blocks_with_different_keys",
        ),
        pytest.param(
            _RISK_SCHEMA,
            (
                {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3, "note": "first"},
                {"$PARAMETER_NAME": "summary", "$PARAMETER_VALUE": "Read-only window", "note": "second"},
            ),
            id="two_keys_that_could_hold_the_value",
        ),
        pytest.param(
            _RISK_SCHEMA,
            ({"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": 3}, ["summary", "Read-only window"]),
            id="block_that_is_not_an_object",
        ),
        pytest.param(
            _PERSON_SCHEMA,
            ({"name": "name", "age": 1}, {"name": "age", "age": 2}),
            id="blocks_keyed_by_schema_properties",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            ({"name": "Ada"}, {"name": "Grace"}),
            id="partial_objects_that_repeat_a_field",
        ),
        pytest.param(
            _CONTACT_SCHEMA,
            ({"name": "Ada"}, {"nickname": "A"}),
            id="partial_object_with_a_key_the_schema_does_not_declare",
        ),
    ],
)
def test_json_tool_blocks_that_are_not_one_field_each_keep_the_first_block(
    schema: dict[str, object], blocks: tuple[object, ...]
):
    replacement, remaining_tool_calls, extra_content = AnthropicConfig()._resolve_json_mode_non_streaming(
        json_mode=True,
        tool_calls=_json_tool_calls(*blocks),
        response_format_schema=_schema(schema),
    )

    assert replacement is not None
    assert json.loads(replacement.content) == blocks[0]
    assert remaining_tool_calls == []
    assert extra_content is None


def test_json_mode_with_user_tool_call_joins_the_split_answer_into_content():
    user_tool_call: Final = ChatCompletionToolCallChunk(
        id="toolu_user",
        type="function",
        function=ChatCompletionToolCallFunctionChunk(name="lookup_change_window", arguments='{"system": "ledger"}'),
        index=2,
    )
    first_field, second_field = _json_tool_calls(
        {"$PARAMETER_NAME": "tier", "$PARAMETER_VALUE": _RISK_OBJECT["tier"]},
        {"$PARAMETER_NAME": "summary", "$PARAMETER_VALUE": _RISK_OBJECT["summary"]},
    )

    replacement, remaining_tool_calls, extra_content = AnthropicConfig()._resolve_json_mode_non_streaming(
        json_mode=True,
        tool_calls=[first_field, user_tool_call, second_field],
        response_format_schema=_schema(_RISK_SCHEMA),
    )

    assert replacement is None
    assert remaining_tool_calls == [user_tool_call]
    assert extra_content is not None
    assert json.loads(extra_content) == _RISK_OBJECT


def test_anthropic_tool_with_image():
    import json

    from litellm.litellm_core_utils.prompt_templates.factory import prompt_factory

    b64_data = "iVBORw0KGgoAAAANSUhEu6U3//C9t/fKv5wDgpP1r5796XwC4zyH1D565bHGDqbY85AMb0nIQe+u3J390Xbtb9XgXxcK0/aqRXpdYcwgARbCN03FJk"
    image_url = f"data:image/png;base64,{b64_data}"
    messages = [
        {
            "content": [
                {"type": "text", "text": "go to github ryanhoangt by browser"},
                {
                    "type": "text",
                    "text": '<extra_info>\nThe following information has been included based on a keyword match for "github". It may or may not be relevant to the user\'s request.\n\nYou have access to an environment variable, `GITHUB_TOKEN`, which allows you to interact with\nthe GitHub API.\n\nYou can use `curl` with the `GITHUB_TOKEN` to interact with GitHub\'s API.\nALWAYS use the GitHub API for operations instead of a web browser.\n\nHere are some instructions for pushing, but ONLY do this if the user asks you to:\n* NEVER push directly to the `main` or `master` branch\n* Git config (username and email) is pre-set. Do not modify.\n* You may already be on a branch called `openhands-workspace`. Create a new branch with a better name before pushing.\n* Use the GitHub API to create a pull request, if you haven\'t already\n* Use the main branch as the base branch, unless the user requests otherwise\n* After opening or updating a pull request, send the user a short message with a link to the pull request.\n* Do all of the above in as few steps as possible. E.g. you could open a PR with one step by running the following bash commands:\n```bash\ngit remote -v && git branch \x23 to find the current org, repo and branch\ngit checkout -b create-widget && git add . && git commit -m "Create widget" && git push -u origin create-widget\ncurl -X POST "https://api.github.com/repos/$ORG_NAME/$REPO_NAME/pulls" \\\n    -H "Authorization: Bearer $GITHUB_TOKEN" \\\n    -d \'{"title":"Create widget","head":"create-widget","base":"openhands-workspace"}\'\n```\n</extra_info>',
                    "cache_control": {"type": "ephemeral"},
                },
            ],
            "role": "user",
        },
        {
            "content": [
                {
                    "type": "text",
                    "text": "I'll help you navigate to the GitHub profile of ryanhoangt using the browser.",
                }
            ],
            "role": "assistant",
            "tool_calls": [
                {
                    "index": 1,
                    "function": {
                        "arguments": '{"code": "goto(\'https://github.com/ryanhoangt\')"}',
                        "name": "browser",
                    },
                    "id": "tooluse_UxfOQT6jRq-SvoQ9La_1sA",
                    "type": "function",
                }
            ],
        },
        {
            "content": [
                {
                    "type": "text",
                    "text": "[Current URL: https://github.com/ryanhoangt]\n[Focused element bid: 119]\n\n[Action executed successfully.]\n============== BEGIN accessibility tree ==============\nRootWebArea 'ryanhoangt (Ryan H. Tran) · GitHub', focused\n\t[119] generic\n\t\t[120] generic\n\t\t\t[121] generic\n\t\t\t\t[122] link 'Skip to content', clickable\n\t\t\t\t[123] generic\n\t\t\t\t\t[124] generic\n\t\t\t\t[135] generic\n\t\t\t\t\t[137] generic, clickable\n\t\t\t\t[142] banner ''\n\t\t\t\t\t[143] heading 'Navigation Menu'\n\t\t\t\t\t[146] generic\n\t\t\t\t\t\t[147] generic\n\t\t\t\t\t\t\t[148] generic\n\t\t\t\t\t\t\t[155] link 'Homepage', clickable\n\t\t\t\t\t\t\t[158] generic\n\t\t\t\t\t\t[160] generic\n\t\t\t\t\t\t\t[161] generic\n\t\t\t\t\t\t\t\t[162] navigation 'Global'\n\t\t\t\t\t\t\t\t\t[163] list ''\n\t\t\t\t\t\t\t\t\t\t[164] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t[165] button 'Product', expanded=False\n\t\t\t\t\t\t\t\t\t\t[244] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t[245] button 'Solutions', expanded=False\n\t\t\t\t\t\t\t\t\t\t[288] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t[289] button 'Resources', expanded=False\n\t\t\t\t\t\t\t\t\t\t[325] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t[326] button 'Open Source', expanded=False\n\t\t\t\t\t\t\t\t\t\t[352] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t[353] button 'Enterprise', expanded=False\n\t\t\t\t\t\t\t\t\t\t[392] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t[393] link 'Pricing', clickable\n\t\t\t\t\t\t\t\t[394] generic\n\t\t\t\t\t\t\t\t\t[395] generic\n\t\t\t\t\t\t\t\t\t\t[396] generic, clickable\n\t\t\t\t\t\t\t\t\t\t\t[397] button 'Search or jump to…', clickable, hasPopup='dialog'\n\t\t\t\t\t\t\t\t\t\t\t\t[398] generic\n\t\t\t\t\t\t\t\t\t\t[477] generic\n\t\t\t\t\t\t\t\t\t\t\t[478] generic\n\t\t\t\t\t\t\t\t\t\t\t[499] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[500] generic\n\t\t\t\t\t\t\t\t\t[534] generic\n\t\t\t\t\t\t\t\t\t\t[535] link 'Sign in', clickable\n\t\t\t\t\t\t\t\t\t[536] link 'Sign up', clickable\n\t\t\t[553] generic\n\t\t\t[554] generic\n\t\t\t[556] generic\n\t\t\t\t[557] main ''\n\t\t\t\t\t[558] generic\n\t\t\t\t\t[566] generic\n\t\t\t\t\t\t[567] generic\n\t\t\t\t\t\t\t[568] generic\n\t\t\t\t\t\t\t\t[569] generic\n\t\t\t\t\t\t\t\t\t[570] generic\n\t\t\t\t\t\t\t\t\t\t[571] LayoutTable ''\n\t\t\t\t\t\t\t\t\t\t\t[572] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[573] image '@ryanhoangt'\n\t\t\t\t\t\t\t\t\t\t\t[574] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[575] strong ''\n\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'ryanhoangt'\n\t\t\t\t\t\t\t\t\t\t\t\t[576] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t[577] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[578] link 'Follow', clickable\n\t\t\t\t\t\t\t\t[579] generic\n\t\t\t\t\t\t\t\t\t[580] generic\n\t\t\t\t\t\t\t\t\t\t[581] navigation 'User profile'\n\t\t\t\t\t\t\t\t\t\t\t[582] link 'Overview', clickable\n\t\t\t\t\t\t\t\t\t\t\t[585] link 'Repositories 136', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t[588] generic '136'\n\t\t\t\t\t\t\t\t\t\t\t[589] link 'Projects', clickable\n\t\t\t\t\t\t\t\t\t\t\t[593] link 'Packages', clickable\n\t\t\t\t\t\t\t\t\t\t\t[597] link 'Stars 311', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t[600] generic '311'\n\t\t\t\t\t[621] generic\n\t\t\t\t\t\t[622] generic\n\t\t\t\t\t\t\t[623] generic\n\t\t\t\t\t\t\t\t[624] generic\n\t\t\t\t\t\t\t\t\t[625] generic\n\t\t\t\t\t\t\t\t\t\t[626] LayoutTable ''\n\t\t\t\t\t\t\t\t\t\t\t[627] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[628] image '@ryanhoangt'\n\t\t\t\t\t\t\t\t\t\t\t[629] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[630] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t[631] strong ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'ryanhoangt'\n\t\t\t\t\t\t\t\t\t\t\t[632] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[633] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t[634] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[635] link 'Follow', clickable\n\t\t\t\t\t\t\t\t\t[636] generic\n\t\t\t\t\t\t\t\t\t\t[637] generic\n\t\t\t\t\t\t\t\t\t\t\t[638] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[639] link \"View ryanhoangt's full-sized avatar\", clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t[640] image \"View ryanhoangt's full-sized avatar\"\n\t\t\t\t\t\t\t\t\t\t\t\t[641] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t[642] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[643] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[644] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[645] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[646] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '🎯'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[647] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[648] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Focusing'\n\t\t\t\t\t\t\t\t\t\t\t[649] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[650] heading 'Ryan H. Tran ryanhoangt'\n\t\t\t\t\t\t\t\t\t\t\t\t\t[651] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Ryan H. Tran'\n\t\t\t\t\t\t\t\t\t\t\t\t\t[652] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'ryanhoangt'\n\t\t\t\t\t\t\t\t\t\t[660] generic\n\t\t\t\t\t\t\t\t\t\t\t[661] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[662] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t[663] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[665] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[666] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[667] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[668] link 'Follow', clickable\n\t\t\t\t\t\t\t\t\t\t\t[669] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[670] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t[671] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText \"Working with Attention. It's all we need\"\n\t\t\t\t\t\t\t\t\t\t\t\t[672] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t[673] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[674] link '11 followers', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[677] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '11'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '·'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[678] link '30 following', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[679] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '30'\n\t\t\t\t\t\t\t\t\t\t\t\t[680] list ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t[681] listitem 'Home location: Earth'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[684] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Earth'\n\t\t\t\t\t\t\t\t\t\t\t\t\t[685] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[688] link 'hoangt.dev', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t[689] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[692] link 'https://orcid.org/0009-0000-3619-0932', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t[693] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[694] image 'X'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[696] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[697] link '@ryanhoangt', clickable\n\t\t\t\t\t\t\t\t\t\t[698] generic\n\t\t\t\t\t\t\t\t\t\t\t[699] heading 'Achievements'\n\t\t\t\t\t\t\t\t\t\t\t\t[700] link 'Achievements', clickable\n\t\t\t\t\t\t\t\t\t\t\t[701] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[702] link 'Achievement: Pair Extraordinaire', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t[703] image 'Achievement: Pair Extraordinaire'\n\t\t\t\t\t\t\t\t\t\t\t\t[704] link 'Achievement: Pull Shark x2', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t[705] image 'Achievement: Pull Shark'\n\t\t\t\t\t\t\t\t\t\t\t\t\t[706] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'x2'\n\t\t\t\t\t\t\t\t\t\t\t\t[707] link 'Achievement: YOLO', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t[708] image 'Achievement: YOLO'\n\t\t\t\t\t\t\t\t\t\t[720] generic\n\t\t\t\t\t\t\t\t\t\t\t[721] heading 'Highlights'\n\t\t\t\t\t\t\t\t\t\t\t[722] list ''\n\t\t\t\t\t\t\t\t\t\t\t\t[723] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t[724] link 'Developer Program Member', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t[727] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t[730] generic 'Label: Pro'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'PRO'\n\t\t\t\t\t\t\t\t\t\t[731] button 'Block or Report'\n\t\t\t\t\t\t\t\t\t\t\t[732] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[733] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Block or Report'\n\t\t\t\t\t\t\t\t\t\t[734] generic\n\t\t\t\t\t\t\t[775] generic\n\t\t\t\t\t\t\t\t[817] generic, clickable\n\t\t\t\t\t\t\t\t\t[818] generic\n\t\t\t\t\t\t\t\t\t\t[819] generic\n\t\t\t\t\t\t\t\t\t\t\t[820] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[821] heading 'PinnedLoading'\n\t\t\t\t\t\t\t\t\t\t\t\t\t[822] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[826] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Loading'\n\t\t\t\t\t\t\t\t\t\t\t\t\t[827] status '', live='polite', atomic, relevant='additions text'\n\t\t\t\t\t\t\t\t\t\t\t\t[828] list '', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t[829] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[830] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[831] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[832] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[833] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[836] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[837] link 'All-Hands-AI/OpenHands', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[838] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'All-Hands-AI/'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[839] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'OpenHands'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[843] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[844] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Public'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[845] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '🙌 OpenHands: Code Less, Make More'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[846] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[847] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[848] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[849] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Python'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[850] link 'stars 37.5k', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[851] image 'stars'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[852] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[853] link 'forks 4.2k', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[854] image 'forks'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[855] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t[856] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[857] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[858] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[859] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[860] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[863] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[864] link 'nus-apr/auto-code-rover', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[865] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'nus-apr/'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[866] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'auto-code-rover'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[870] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[871] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Public'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[872] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'A project structure aware autonomous software engineer aiming for autonomous program improvement. Resolved 37.3% tasks (pass@1) in SWE-bench lite and 46.2% tasks (pass@1) in SWE-bench verified with…'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[873] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[874] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[875] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[876] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Python'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[877] link 'stars 2.7k', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[878] image 'stars'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[879] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[880] link 'forks 288', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[881] image 'forks'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[882] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t[883] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[884] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[885] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[886] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[887] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[890] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[891] link 'TransformerLensOrg/TransformerLens', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[892] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'TransformerLensOrg/'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[893] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'TransformerLens'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[897] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[898] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Public'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[899] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'A library for mechanistic interpretability of GPT-style language models'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[900] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[901] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[902] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[903] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Python'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[904] link 'stars 1.6k', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[905] image 'stars'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[906] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[907] link 'forks 308', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[908] image 'forks'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[909] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t[910] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[911] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[912] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[913] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[914] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[917] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[918] link 'danbraunai/simple_stories_train', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[919] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'danbraunai/'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[920] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'simple_stories_train'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[924] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[925] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Public'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[926] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Trains small LMs. Designed for training on SimpleStories'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[927] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[928] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[929] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[930] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Python'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[931] link 'stars 3', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[932] image 'stars'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[933] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[934] link 'fork 1', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[935] image 'fork'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[936] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t[937] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[938] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[939] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[940] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[941] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[944] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[945] link 'locify', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[946] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'locify'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[950] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[951] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Public'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[952] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'A library for LLM-based agents to navigate large codebases efficiently.'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[953] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[954] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[955] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[956] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Python'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[957] link 'stars 6', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[958] image 'stars'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[959] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t[960] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[961] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[962] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[963] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[964] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[967] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[968] link 'iDunno', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[969] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'iDunno'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[973] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[974] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Public'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[975] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'A Distributed ML Cluster'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[976] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[977] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[978] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[979] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Java'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[980] link 'stars 3', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[981] image 'stars'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[982] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t[983] generic\n\t\t\t\t\t\t\t\t\t\t\t[984] generic\n\t\t\t\t\t\t\t\t\t\t\t\t[985] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t[986] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[987] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[988] heading '481 contributions in the last year'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[989] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[990] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[991] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2099] grid 'Contribution Graph', clickable, multiselectable=False\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2100] caption ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Contribution Graph'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2101] rowgroup ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2102] row ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2103] gridcell 'Day of Week'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2104] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Day of Week'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2105] gridcell 'December'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2106] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'December'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2108] gridcell 'January'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2109] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'January'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2111] gridcell 'February'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2112] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'February'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2114] gridcell 'March'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2115] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'March'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2117] gridcell 'April'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2118] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'April'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2120] gridcell 'May'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2121] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'May'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2123] gridcell 'June'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2124] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'June'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2126] gridcell 'July'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2127] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'July'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2129] gridcell 'August'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2130] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'August'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2132] gridcell 'September'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2133] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'September'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2135] gridcell 'October'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2136] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'October'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2138] gridcell 'November'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2139] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'November'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2141] rowgroup ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2142] row ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2143] gridcell 'Sunday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2144] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Sunday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2146] gridcell '14 contributions on November 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-4'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2147] gridcell '3 contributions on December 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2148] gridcell '5 contributions on December 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2149] gridcell 'No contributions on December 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2150] gridcell '5 contributions on December 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2151] gridcell 'No contributions on December 31st.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2152] gridcell '1 contribution on January 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2153] gridcell '2 contributions on January 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2154] gridcell '2 contributions on January 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2155] gridcell '2 contributions on January 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2156] gridcell 'No contributions on February 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2157] gridcell '1 contribution on February 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2158] gridcell 'No contributions on February 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2159] gridcell 'No contributions on February 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2160] gridcell 'No contributions on March 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2161] gridcell 'No contributions on March 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2162] gridcell 'No contributions on March 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2163] gridcell '2 contributions on March 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2164] gridcell '3 contributions on March 31st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2165] gridcell 'No contributions on April 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2166] gridcell '5 contributions on April 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2167] gridcell '2 contributions on April 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2168] gridcell 'No contributions on April 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2169] gridcell 'No contributions on May 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2170] gridcell 'No contributions on May 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2171] gridcell '1 contribution on May 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2172] gridcell '1 contribution on May 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2173] gridcell '2 contributions on June 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2174] gridcell '5 contributions on June 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2175] gridcell '1 contribution on June 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2176] gridcell 'No contributions on June 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2177] gridcell 'No contributions on June 30th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2178] gridcell 'No contributions on July 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2179] gridcell 'No contributions on July 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2180] gridcell '5 contributions on July 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2181] gridcell 'No contributions on July 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2182] gridcell '3 contributions on August 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2183] gridcell '1 contribution on August 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2184] gridcell '1 contribution on August 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2185] gridcell '1 contribution on August 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2186] gridcell '1 contribution on September 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2187] gridcell 'No contributions on September 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2188] gridcell '1 contribution on September 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2189] gridcell '2 contributions on September 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2190] gridcell '1 contribution on September 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2191] gridcell '2 contributions on October 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2192] gridcell '2 contributions on October 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2193] gridcell '4 contributions on October 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2194] gridcell '1 contribution on October 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2195] gridcell '14 contributions on November 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-4'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2196] gridcell '10 contributions on November 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-3'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2197] gridcell '2 contributions on November 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2198] gridcell '1 contribution on November 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2199] row ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2200] gridcell 'Monday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2201] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Monday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2203] gridcell 'No contributions on November 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2204] gridcell 'No contributions on December 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2205] gridcell '2 contributions on December 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2206] gridcell '2 contributions on December 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2207] gridcell '3 contributions on December 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2208] gridcell '2 contributions on January 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2209] gridcell '1 contribution on January 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2210] gridcell 'No contributions on January 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2211] gridcell '3 contributions on January 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2212] gridcell '3 contributions on January 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2213] gridcell 'No contributions on February 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2214] gridcell '2 contributions on February 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2215] gridcell '1 contribution on February 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2216] gridcell 'No contributions on February 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2217] gridcell 'No contributions on March 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2218] gridcell '1 contribution on March 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2219] gridcell '1 contribution on March 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2220] gridcell 'No contributions on March 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2221] gridcell '1 contribution on April 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2222] gridcell '1 contribution on April 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2223] gridcell '1 contribution on April 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2224] gridcell '1 contribution on April 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2225] gridcell '1 contribution on April 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2226] gridcell '2 contributions on May 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2227] gridcell 'No contributions on May 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2228] gridcell 'No contributions on May 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2229] gridcell '1 contribution on May 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2230] gridcell 'No contributions on June 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2231] gridcell '3 contributions on June 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2232] gridcell 'No contributions on June 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2233] gridcell 'No contributions on June 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2234] gridcell '1 contribution on July 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2235] gridcell 'No contributions on July 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2236] gridcell 'No contributions on July 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2237] gridcell 'No contributions on July 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2238] gridcell '1 contribution on July 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2239] gridcell '1 contribution on August 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2240] gridcell 'No contributions on August 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2241] gridcell '2 contributions on August 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2242] gridcell '1 contribution on August 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2243] gridcell 'No contributions on September 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2244] gridcell 'No contributions on September 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2245] gridcell '1 contribution on September 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2246] gridcell '2 contributions on September 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2247] gridcell '1 contribution on September 30th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2248] gridcell '1 contribution on October 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2249] gridcell '1 contribution on October 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2250] gridcell '7 contributions on October 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2251] gridcell '1 contribution on October 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2252] gridcell '4 contributions on November 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2253] gridcell '2 contributions on November 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2254] gridcell '1 contribution on November 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2255] gridcell '1 contribution on November 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2256] row ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2257] gridcell 'Tuesday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2258] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Tuesday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2260] gridcell 'No contributions on November 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2261] gridcell '3 contributions on December 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2262] gridcell '1 contribution on December 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2263] gridcell 'No contributions on December 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2264] gridcell '2 contributions on December 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2265] gridcell '2 contributions on January 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2266] gridcell 'No contributions on January 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2267] gridcell 'No contributions on January 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2268] gridcell 'No contributions on January 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2269] gridcell 'No contributions on January 30th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2270] gridcell 'No contributions on February 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2271] gridcell 'No contributions on February 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2272] gridcell 'No contributions on February 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2273] gridcell 'No contributions on February 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2274] gridcell 'No contributions on March 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2275] gridcell 'No contributions on March 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2276] gridcell 'No contributions on March 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2277] gridcell 'No contributions on March 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2278] gridcell '1 contribution on April 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2279] gridcell '1 contribution on April 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2280] gridcell '1 contribution on April 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2281] gridcell '2 contributions on April 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2282] gridcell '1 contribution on April 30th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2283] gridcell 'No contributions on May 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2284] gridcell '1 contribution on May 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2285] gridcell '2 contributions on May 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2286] gridcell '2 contributions on May 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2287] gridcell '1 contribution on June 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2288] gridcell '1 contribution on June 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2289] gridcell 'No contributions on June 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2290] gridcell 'No contributions on June 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2291] gridcell '1 contribution on July 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2292] gridcell '1 contribution on July 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2293] gridcell '1 contribution on July 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2294] gridcell '1 contribution on July 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2295] gridcell 'No contributions on July 30th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2296] gridcell 'No contributions on August 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2297] gridcell 'No contributions on August 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2298] gridcell 'No contributions on August 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2299] gridcell 'No contributions on August 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2300] gridcell '1 contribution on September 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2301] gridcell 'No contributions on September 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2302] gridcell 'No contributions on September 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2303] gridcell '2 contributions on September 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2304] gridcell '1 contribution on October 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2305] gridcell '1 contribution on October 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2306] gridcell '1 contribution on October 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2307] gridcell '3 contributions on October 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2308] gridcell '2 contributions on October 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2309] gridcell '3 contributions on November 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2310] gridcell '3 contributions on November 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2311] gridcell '2 contributions on November 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2312] gridcell 'No contributions on November 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2313] row ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2314] gridcell 'Wednesday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2315] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Wednesday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2317] gridcell '1 contribution on November 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2318] gridcell '3 contributions on December 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2319] gridcell '1 contribution on December 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2320] gridcell '4 contributions on December 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2321] gridcell '2 contributions on December 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2322] gridcell '1 contribution on January 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2323] gridcell 'No contributions on January 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2324] gridcell 'No contributions on January 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2325] gridcell 'No contributions on January 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2326] gridcell 'No contributions on January 31st.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2327] gridcell 'No contributions on February 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2328] gridcell '1 contribution on February 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2329] gridcell '1 contribution on February 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2330] gridcell '1 contribution on February 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2331] gridcell 'No contributions on March 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2332] gridcell 'No contributions on March 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2333] gridcell 'No contributions on March 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2334] gridcell 'No contributions on March 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2335] gridcell '3 contributions on April 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2336] gridcell 'No contributions on April 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2337] gridcell '1 contribution on April 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2338] gridcell 'No contributions on April 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2339] gridcell 'No contributions on May 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2340] gridcell '1 contribution on May 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2341] gridcell '2 contributions on May 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2342] gridcell '1 contribution on May 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2343] gridcell 'No contributions on May 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2344] gridcell '3 contributions on June 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2345] gridcell '1 contribution on June 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2346] gridcell '1 contribution on June 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2347] gridcell '1 contribution on June 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2348] gridcell 'No contributions on July 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2349] gridcell '1 contribution on July 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2350] gridcell 'No contributions on July 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2351] gridcell '1 contribution on July 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2352] gridcell '2 contributions on July 31st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2353] gridcell '1 contribution on August 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2354] gridcell '1 contribution on August 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2355] gridcell '2 contributions on August 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2356] gridcell '1 contribution on August 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2357] gridcell 'No contributions on September 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2358] gridcell 'No contributions on September 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2359] gridcell '1 contribution on September 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2360] gridcell '1 contribution on September 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2361] gridcell '1 contribution on October 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2362] gridcell '1 contribution on October 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2363] gridcell '3 contributions on October 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2364] gridcell '4 contributions on October 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2365] gridcell '1 contribution on October 30th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2366] gridcell '2 contributions on November 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2367] gridcell '1 contribution on November 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2368] gridcell 'No contributions on November 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2369] gridcell '1 contribution on November 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2370] row ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2371] gridcell 'Thursday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2372] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Thursday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2374] gridcell 'No contributions on November 30th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2375] gridcell 'No contributions on December 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2376] gridcell '2 contributions on December 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2377] gridcell '3 contributions on December 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2378] gridcell 'No contributions on December 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2379] gridcell 'No contributions on January 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2380] gridcell 'No contributions on January 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2381] gridcell 'No contributions on January 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2382] gridcell '1 contribution on January 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2383] gridcell 'No contributions on February 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2384] gridcell 'No contributions on February 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2385] gridcell 'No contributions on February 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2386] gridcell '1 contribution on February 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2387] gridcell '1 contribution on February 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2388] gridcell '6 contributions on March 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2389] gridcell 'No contributions on March 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2390] gridcell 'No contributions on March 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2391] gridcell '1 contribution on March 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2392] gridcell '3 contributions on April 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2393] gridcell '1 contribution on April 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2394] gridcell '1 contribution on April 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2395] gridcell 'No contributions on April 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2396] gridcell '1 contribution on May 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2397] gridcell '1 contribution on May 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2398] gridcell 'No contributions on May 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2399] gridcell 'No contributions on May 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2400] gridcell '2 contributions on May 30th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2401] gridcell '1 contribution on June 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2402] gridcell 'No contributions on June 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2403] gridcell 'No contributions on June 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2404] gridcell '1 contribution on June 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2405] gridcell '3 contributions on July 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2406] gridcell '1 contribution on July 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2407] gridcell '1 contribution on July 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2408] gridcell '1 contribution on July 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2409] gridcell 'No contributions on August 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2410] gridcell '1 contribution on August 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2411] gridcell 'No contributions on August 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2412] gridcell '1 contribution on August 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2413] gridcell '1 contribution on August 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2414] gridcell '1 contribution on September 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2415] gridcell '1 contribution on September 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2416] gridcell '1 contribution on September 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2417] gridcell '1 contribution on September 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2418] gridcell '1 contribution on October 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2419] gridcell '2 contributions on October 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2420] gridcell '8 contributions on October 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2421] gridcell '1 contribution on October 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2422] gridcell '2 contributions on October 31st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2423] gridcell '1 contribution on November 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2424] gridcell '3 contributions on November 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2425] gridcell '2 contributions on November 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2426] gridcell '3 contributions on November 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2427] row ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2428] gridcell 'Friday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2429] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Friday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2431] gridcell 'No contributions on December 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2432] gridcell '1 contribution on December 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2433] gridcell '2 contributions on December 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2434] gridcell '1 contribution on December 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2435] gridcell '1 contribution on December 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2436] gridcell 'No contributions on January 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2437] gridcell '1 contribution on January 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2438] gridcell '1 contribution on January 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2439] gridcell 'No contributions on January 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2440] gridcell '1 contribution on February 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2441] gridcell 'No contributions on February 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2442] gridcell '1 contribution on February 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2443] gridcell 'No contributions on February 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2444] gridcell 'No contributions on March 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2445] gridcell 'No contributions on March 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2446] gridcell 'No contributions on March 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2447] gridcell 'No contributions on March 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2448] gridcell '1 contribution on March 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2449] gridcell 'No contributions on April 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2450] gridcell '2 contributions on April 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2451] gridcell 'No contributions on April 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2452] gridcell 'No contributions on April 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2453] gridcell 'No contributions on May 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2454] gridcell '1 contribution on May 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2455] gridcell '1 contribution on May 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2456] gridcell 'No contributions on May 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2457] gridcell 'No contributions on May 31st.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2458] gridcell 'No contributions on June 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2459] gridcell 'No contributions on June 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2460] gridcell 'No contributions on June 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2461] gridcell '1 contribution on June 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2462] gridcell '1 contribution on July 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2463] gridcell '2 contributions on July 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2464] gridcell 'No contributions on July 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2465] gridcell '1 contribution on July 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2466] gridcell 'No contributions on August 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2467] gridcell '2 contributions on August 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2468] gridcell '2 contributions on August 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2469] gridcell 'No contributions on August 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2470] gridcell '1 contribution on August 30th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2471] gridcell 'No contributions on September 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2472] gridcell '1 contribution on September 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2473] gridcell '3 contributions on September 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2474] gridcell '1 contribution on September 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2475] gridcell 'No contributions on October 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2476] gridcell '3 contributions on October 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2477] gridcell '5 contributions on October 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2478] gridcell '3 contributions on October 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2479] gridcell '1 contribution on November 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2480] gridcell '1 contribution on November 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2481] gridcell '3 contributions on November 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2482] gridcell '1 contribution on November 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2483] gridcell ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2484] row ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2485] gridcell 'Saturday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2486] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Saturday'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2488] gridcell '10 contributions on December 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-3'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2489] gridcell '13 contributions on December 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-4'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2490] gridcell 'No contributions on December 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2491] gridcell '1 contribution on December 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2492] gridcell '10 contributions on December 30th.', clickable, selected=False, describedby='contribution-graph-legend-level-3'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2493] gridcell '3 contributions on January 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2494] gridcell '1 contribution on January 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2495] gridcell '1 contribution on January 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2496] gridcell '3 contributions on January 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2497] gridcell 'No contributions on February 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2498] gridcell '1 contribution on February 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2499] gridcell 'No contributions on February 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2500] gridcell '1 contribution on February 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2501] gridcell 'No contributions on March 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2502] gridcell 'No contributions on March 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2503] gridcell 'No contributions on March 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2504] gridcell 'No contributions on March 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2505] gridcell '2 contributions on March 30th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2506] gridcell '1 contribution on April 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2507] gridcell '5 contributions on April 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2508] gridcell '1 contribution on April 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2509] gridcell 'No contributions on April 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2510] gridcell 'No contributions on May 4th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2511] gridcell '1 contribution on May 11th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2512] gridcell '1 contribution on May 18th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2513] gridcell 'No contributions on May 25th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2514] gridcell '2 contributions on June 1st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2515] gridcell 'No contributions on June 8th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2516] gridcell 'No contributions on June 15th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2517] gridcell 'No contributions on June 22nd.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2518] gridcell 'No contributions on June 29th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2519] gridcell '1 contribution on July 6th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2520] gridcell 'No contributions on July 13th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2521] gridcell '1 contribution on July 20th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2522] gridcell 'No contributions on July 27th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2523] gridcell '1 contribution on August 3rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2524] gridcell 'No contributions on August 10th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2525] gridcell 'No contributions on August 17th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2526] gridcell 'No contributions on August 24th.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2527] gridcell 'No contributions on August 31st.', clickable, selected=False, describedby='contribution-graph-legend-level-0'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2528] gridcell '1 contribution on September 7th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2529] gridcell '1 contribution on September 14th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2530] gridcell '1 contribution on September 21st.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2531] gridcell '1 contribution on September 28th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2532] gridcell '1 contribution on October 5th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2533] gridcell '5 contributions on October 12th.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2534] gridcell '5 contributions on October 19th.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2535] gridcell '7 contributions on October 26th.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2536] gridcell '5 contributions on November 2nd.', clickable, selected=False, describedby='contribution-graph-legend-level-2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2537] gridcell '17 contributions on November 9th.', clickable, selected=False, describedby='contribution-graph-legend-level-4'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2538] gridcell '1 contribution on November 16th.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2539] gridcell '1 contribution on November 23rd.', clickable, selected=False, describedby='contribution-graph-legend-level-1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2540] gridcell ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2541] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2542] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2543] link 'Learn how we count contributions', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2544] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2545] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Less'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2546] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2547] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'No contributions.'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2548] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2549] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Low contributions.'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2550] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2551] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Medium-low contributions.'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2552] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2553] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Medium-high contributions.'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2554] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2555] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'High contributions.'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2556] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'More'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2557] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2558] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2559] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2560] navigation 'Organizations'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2561] link '@All-Hands-AI', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2562] image ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2563] link '@Globe-NLP-Lab', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2564] image ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2565] link '@TransformerLensOrg', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2566] image ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2567] Details '', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2568] button 'More', clickable, hasPopup='menu', expanded=False\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2569] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2591] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2592] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2593] heading 'Activity overview'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2594] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2597] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Contributed to'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2598] link 'All-Hands-AI/OpenHands', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText ','\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2599] link 'All-Hands-AI/openhands-aci', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText ','\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2600] link 'ryanhoangt/locify', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2601] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'and 36 other repositories'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2602] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2603] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2604] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2608] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Loading'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2609] SvgRoot \"A graph representing ryanhoangt's contributions from November 26, 2023 to November 28, 2024. The contributions are 77% commits, 15% pull requests, 4% code review, 4% issues.\"\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2611] group ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2612] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2613] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2614] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2615] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2616] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2617] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2618] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2619] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '4%'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2620] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Code review'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2621] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '4%'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2622] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Issues'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2623] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '15%'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2624] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Pull requests'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2625] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '77%'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2626] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Commits'\n\t\t\t\t\t\t\t\t\t\t\t\t\t[2627] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2629] heading 'Contribution activity'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2630] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2631] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2632] heading 'November 2024'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2633] generic 'November 2024'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2634] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '2024'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2635] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2636] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2639] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2640] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2641] button 'Created 24 commits in 3 repositories', clickable, expanded=True\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2642] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Created 24 commits in 3 repositories'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2643] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2644] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2650] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2651] list ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2652] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2653] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2654] link 'All-Hands-AI/openhands-aci', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2655] link '16 commits', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2656] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2657] image '67% of commits in November were made to All-Hands-AI/openhands-aci'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2658] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2659] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2660] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2661] link 'All-Hands-AI/OpenHands', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2662] link '4 commits', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2663] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2664] image '17% of commits in November were made to All-Hands-AI/OpenHands'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2665] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2666] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2667] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2668] link 'ryanhoangt/p4cm4n', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2669] link '4 commits', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2670] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2671] image '17% of commits in November were made to ryanhoangt/p4cm4n'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2672] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2673] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2674] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2677] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2678] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2679] button 'Created 3 repositories', clickable, expanded=True\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2680] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Created 3 repositories'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2681] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2682] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2688] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2689] list ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2690] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2691] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2692] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2695] link 'ryanhoangt/TapeAgents', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2696] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2697] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2698] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2699] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Python'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2700] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2701] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'This contribution was made on Nov 21'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2703] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2704] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2705] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2708] link 'ryanhoangt/multilspy', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2709] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2710] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2711] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2712] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Python'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2713] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2714] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'This contribution was made on Nov 8'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2716] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2717] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2718] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2721] link 'ryanhoangt/anthropic-quickstarts', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2722] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2723] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2724] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2725] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'TypeScript'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2726] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2727] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'This contribution was made on Nov 3'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2729] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2730] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2733] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2734] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2735] heading 'Created a pull request in All-Hands-AI/OpenHands that received 20 comments'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2736] link 'All-Hands-AI/OpenHands', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2737] link 'Nov 17', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2738] time ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Nov 17'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2739] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2742] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2743] heading '[Experiment] Add symbol navigation commands into the editor'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2744] link '[Experiment] Add symbol navigation commands into the editor', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2745] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2746] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2747] strong ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'End-user friendly description of the problem this fixes or functionality that this introduces'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Include this change in the Release Notes. If checke…'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2748] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2749] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2750] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '+311'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2751] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '−105'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2752] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2753] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2754] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2755] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2756] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2757] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'lines changed'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2758] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '•'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '20 comments'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2759] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2760] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2763] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2764] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2765] button 'Opened 17 other pull requests in 5 repositories', clickable, expanded=True\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2766] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Opened 17 other pull requests in 5 repositories'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2767] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2768] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2774] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2775] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2776] button 'All-Hands-AI/openhands-aci 2 open 8 merged', clickable, expanded=False\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2777] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2778] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'All-Hands-AI/openhands-aci'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2779] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2780] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'open'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2781] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '8'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'merged'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2782] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2786] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2896] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2897] button 'All-Hands-AI/OpenHands 4 merged', clickable, expanded=False\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2898] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2899] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'All-Hands-AI/OpenHands'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2900] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2901] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '4'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'merged'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2902] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2906] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2951] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2952] button 'ryanhoangt/multilspy 1 open', clickable, expanded=False\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2953] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2954] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'ryanhoangt/multilspy'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2955] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2956] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'open'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2957] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2961] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2976] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2977] button 'anthropics/anthropic-quickstarts 1 closed', clickable, expanded=False\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2978] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2979] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'anthropics/anthropic-quickstarts'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2980] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2981] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'closed'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2982] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[2986] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3001] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3002] button 'danbraunai/simple_stories_train 1 open', clickable, expanded=False\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3003] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3004] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'danbraunai/simple_stories_train'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3005] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3006] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'open'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3007] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3011] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3026] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3027] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3030] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3031] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3032] button 'Reviewed 6 pull requests in 2 repositories', clickable, expanded=True\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3033] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Reviewed 6 pull requests in 2 repositories'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3034] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3035] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3041] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3042] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3043] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3044] button 'All-Hands-AI/openhands-aci 3 pull requests', clickable, expanded=False\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3045] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3046] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'All-Hands-AI/openhands-aci'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3047] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '3 pull requests'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3048] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3052] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3087] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3088] button 'All-Hands-AI/OpenHands 3 pull requests', clickable, expanded=False\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3089] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3090] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'All-Hands-AI/OpenHands'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3091] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '3 pull requests'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3092] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3096] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3131] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3132] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3135] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3136] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3137] heading 'Created an issue in All-Hands-AI/OpenHands that received 1 comment'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3138] link 'All-Hands-AI/OpenHands', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3139] link 'Nov 7', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3140] time ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Nov 7'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3141] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3145] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3146] heading '[Bug]: Patch collection after eval was empty although the agent did make changes'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3147] link '[Bug]: Patch collection after eval was empty although the agent did make changes', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3148] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3149] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText \"Is there an existing issue for the same bug? I have checked the existing issues. Describe the bug and reproduction steps I'm running eval for\"\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3150] link '#4782', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3151] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3152] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3153] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3154] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3158] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3159] SvgRoot ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3160] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3161] graphics-symbol ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3162] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '1 task done'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3163] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '•'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '1 comment'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3164] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3165] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3169] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3170] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3171] button 'Opened 3 other issues in 2 repositories', clickable, expanded=True\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3172] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Opened 3 other issues in 2 repositories'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3173] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3174] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3180] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3181] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3182] button 'ryanhoangt/locify 2 open', clickable, expanded=False\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3183] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3184] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'ryanhoangt/locify'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3185] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3186] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '2'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'open'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3187] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3191] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3218] Details ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3219] button 'All-Hands-AI/openhands-aci 1 closed', clickable, expanded=False\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3220] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3221] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'All-Hands-AI/openhands-aci'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3222] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3223] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '1'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'closed'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3224] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3228] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3244] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3245] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3248] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3249] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '31 contributions in private repositories'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3250] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Nov 5 – Nov 25'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3251] Section ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3252] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3256] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Loading'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3257] button 'Show more activity', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3258] paragraph ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText 'Seeing something unexpected? Take a look at the'\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3259] link 'GitHub profile guide', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tStaticText '.'\n\t\t\t\t\t\t\t\t\t\t\t\t[3260] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t[3261] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3263] generic\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3264] list ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3265] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3266] link 'Contribution activity in 2024', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3267] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3268] link 'Contribution activity in 2023', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3269] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3270] link 'Contribution activity in 2022', clickable\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3271] listitem ''\n\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t[3272] link 'Contribution activity in 2021', clickable\n\t\t\t[3273] contentinfo ''\n\t\t\t\t[3274] heading 'Footer'\n\t\t\t\t[3275] generic\n\t\t\t\t\t[3276] generic\n\t\t\t\t\t\t[3277] link 'Homepage', clickable\n\t\t\t\t\t\t[3280] generic\n\t\t\t\t\t\t\tStaticText '© 2024 GitHub,\\xa0Inc.'\n\t\t\t\t\t[3281] navigation 'Footer'\n\t\t\t\t\t\t[3282] heading 'Footer navigation'\n\t\t\t\t\t\t[3283] list 'Footer navigation'\n\t\t\t\t\t\t\t[3284] listitem ''\n\t\t\t\t\t\t\t\t[3285] link 'Terms', clickable\n\t\t\t\t\t\t\t[3286] listitem ''\n\t\t\t\t\t\t\t\t[3287] link 'Privacy', clickable\n\t\t\t\t\t\t\t[3288] listitem ''\n\t\t\t\t\t\t\t\t[3289] link 'Security', clickable\n\t\t\t\t\t\t\t[3290] listitem ''\n\t\t\t\t\t\t\t\t[3291] link 'Status', clickable\n\t\t\t\t\t\t\t[3292] listitem ''\n\t\t\t\t\t\t\t\t[3293] link 'Docs', clickable\n\t\t\t\t\t\t\t[3294] listitem ''\n\t\t\t\t\t\t\t\t[3295] link 'Contact', clickable\n\t\t\t\t\t\t\t[3296] listitem ''\n\t\t\t\t\t\t\t\t[3297] generic\n\t\t\t\t\t\t\t\t\t[3298] button 'Manage cookies', clickable\n\t\t\t\t\t\t\t[3299] listitem ''\n\t\t\t\t\t\t\t\t[3300] generic\n\t\t\t\t\t\t\t\t\t[3301] button 'Do not share my personal information', clickable\n\t\t\t[3302] generic\n\t\t[3314] generic, live='polite', atomic, relevant='additions text'\n\t\t[3315] generic, live='assertive', atomic, relevant='additions text'\n============== END accessibility tree ==============\nThe screenshot of the current page is shown below.\n",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": image_url},
                },
            ],
            "role": "tool",
            "cache_control": {"type": "ephemeral"},
            "tool_call_id": "tooluse_UxfOQT6jRq-SvoQ9La_1sA",
            "name": "browser",
        },
    ]

    result = prompt_factory(
        model="claude-sonnet-4-5-20250929",
        messages=messages,
        custom_llm_provider="anthropic",
    )

    assert b64_data in json.dumps(result)


def test_anthropic_map_openai_params_tools_and_json_schema():
    import json

    args = {
        "non_default_params": {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "schema": {
                        "properties": {
                            "question": {"title": "Question", "type": "string"},
                            "answer": {"title": "Answer", "type": "string"},
                        },
                        "required": ["question", "answer"],
                        "title": "RFormat",
                        "type": "object",
                        "additionalProperties": False,
                    },
                    "name": "RFormat",
                    "strict": True,
                },
            },
            "tools": [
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
            ],
            "tool_choice": "required",
        }
    }

    mapped_params = litellm.AnthropicConfig().map_openai_params(
        non_default_params=args["non_default_params"],
        optional_params={},
        model="claude-sonnet-4-5-20250929",
        drop_params=False,
    )

    assert "Question" in json.dumps(mapped_params)


def test_anthropic_map_openai_params_tools_with_defs():
    args = {
        "non_default_params": {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "create_user",
                        "description": "Create a user from provided profile data.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "user": {"$ref": "#/$defs/User"},
                            },
                            "required": ["user"],
                            "$defs": {
                                "User": {
                                    "type": "object",
                                    "properties": {
                                        "name": {"type": "string"},
                                        "email": {"type": "string"},
                                    },
                                    "required": ["name", "email"],
                                }
                            },
                        },
                    },
                }
            ]
        }
    }

    mapped_params = litellm.AnthropicConfig().map_openai_params(
        non_default_params=args["non_default_params"],
        optional_params={},
        model="claude-sonnet-4-5-20250929",
        drop_params=False,
    )

    tool = mapped_params["tools"][0]
    assert tool["input_schema"]["properties"]["user"]["$ref"] == "#/$defs/User"
    assert tool["input_schema"]["$defs"]["User"]["properties"]["name"]["type"] == "string"


@pytest.mark.parametrize(
    "json_mode, tool_calls, expect_null_response",
    [
        (
            True,
            [
                {
                    "id": "toolu_013JszbnYBVygTxh6EGHEHia",
                    "type": "function",
                    "function": {
                        "name": "get_current_weather",
                        "arguments": '{"location": "New York, NY"}',
                    },
                    "index": 0,
                }
            ],
            True,
        ),
        (
            True,
            [
                {
                    "id": "toolu_013JszbnYBVygTxh6EGHEHia",
                    "type": "function",
                    "function": {
                        "name": RESPONSE_FORMAT_TOOL_NAME,
                        "arguments": '{"location": "New York, NY"}',
                    },
                    "index": 0,
                }
            ],
            False,
        ),
        (
            False,
            [
                {
                    "id": "toolu_013JszbnYBVygTxh6EGHEHia",
                    "type": "function",
                    "function": {
                        "name": RESPONSE_FORMAT_TOOL_NAME,
                        "arguments": '{"location": "New York, NY"}',
                    },
                    "index": 0,
                }
            ],
            True,
        ),
    ],
)
def test_anthropic_json_mode_and_tool_call_response(json_mode, tool_calls, expect_null_response):
    result, _, _ = litellm.AnthropicConfig()._resolve_json_mode_non_streaming(
        json_mode=json_mode,
        tool_calls=tool_calls,
    )

    assert result is None if expect_null_response else result is not None, (
        f"Expected result to be {None if expect_null_response else 'not None'}, but got {result}"
    )


@pytest.mark.parametrize(
    "stop_input,expected_output,drop_params",
    [
        ("stop", ["stop"], True),  # basic string
        (["stop1", "stop2"], ["stop1", "stop2"], True),  # list of strings
        (
            "   ",
            None,
            True,
        ),  # whitespace string should be dropped when drop_params is True
        (
            "   ",
            ["   "],
            False,
        ),  # whitespace string should be kept when drop_params is False
        (
            ["stop1", "  ", "stop2"],
            ["stop1", "stop2"],
            True,
        ),  # list with whitespace that should be filtered
        (
            ["stop1", "  ", "stop2"],
            ["stop1", "  ", "stop2"],
            False,
        ),  # list with whitespace that should be kept
        (None, None, True),  # None input
    ],
)
def test_map_stop_sequences(stop_input, expected_output, drop_params):
    """Test the _map_stop_sequences method of AnthropicConfig"""
    litellm.drop_params = drop_params
    config = AnthropicConfig()
    result = config.map_stop_sequences(stop_input)
    assert result == expected_output


@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize(
    "model",
    ["anthropic/claude-3-sonnet-20240229", "anthropic/claude-3-opus-20240229"],
)
@pytest.mark.asyncio()
async def test_anthropic_api_max_completion_tokens(model: str):
    """
    Tests that:
    - max_completion_tokens is passed as max_tokens to anthropic models
    """
    litellm.set_verbose = True
    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    mock_response = {
        "content": [{"text": "Hi! My name is Claude.", "type": "text"}],
        "id": "msg_013Zva2CMHLNnXjNJJKqJ2EF",
        "model": "claude-3-5-sonnet-20240620",
        "role": "assistant",
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "type": "message",
        "usage": {"input_tokens": 2095, "output_tokens": 503},
    }

    client = HTTPHandler()

    print("\n\nmock_response: ", mock_response)

    with patch.object(client, "post") as mock_client:
        try:
            response = await litellm.acompletion(
                model=model,
                max_completion_tokens=10,
                messages=[{"role": "user", "content": "Hello!"}],
                client=client,
            )
        except Exception as e:
            print(f"Error: {e}")
        mock_client.assert_called_once()
        request_body = mock_client.call_args.kwargs["json"]

        print("request_body: ", request_body)

        assert request_body == {
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hello!"}]}],
            "max_tokens": 10,
            "model": model.split("/")[-1],
        }


def test_anthropic_tool_cache_control():
    import json

    from litellm.types.utils import CallTypes
    from litellm.utils import return_raw_request

    tool_content = "Result: 4. " * 1000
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
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_proxy_123",
            "content": [
                {
                    "type": "text",
                    "text": "1234567890",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "calc",
                "description": "Calculator",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    vertex_ai_model = "vertex_ai/claude-sonnet-4-5@20250929"
    anthropic_api_model = "claude-sonnet-4-5-20250929"
    result = return_raw_request(
        endpoint=CallTypes.completion,
        kwargs={
            "model": anthropic_api_model,
            "messages": messages + [{"role": "user", "content": "What's 1+1?"}],
            "tools": tools,
            "max_tokens": 50,
        },
    )

    print(f"result: {result}")

    print(result["raw_request_body"]["messages"][2])

    assert "cache_control" in json.dumps(result["raw_request_body"]["messages"][2]["content"])


def test_anthropic_strict_parameter_passthrough():
    """Test that the strict parameter in tool parameters is passed through to Anthropic input_schema"""
    args = {
        "non_default_params": {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather information",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {"type": "string"},
                            },
                            "required": ["location"],
                            "strict": True,
                        },
                    },
                }
            ],
        }
    }

    mapped_params = litellm.AnthropicConfig().map_openai_params(
        non_default_params=args["non_default_params"],
        optional_params={},
        model="claude-sonnet-4-5-20250929",
        drop_params=False,
    )

    assert "tools" in mapped_params
    assert len(mapped_params["tools"]) == 1
    tool = mapped_params["tools"][0]
    assert "input_schema" in tool
    assert tool["input_schema"]["strict"] is True


def test_anthropic_strict_not_present():
    """Test that the strict parameter in tool parameters is passed through to Anthropic input_schema"""
    args = {
        "non_default_params": {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather information",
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
        }
    }

    mapped_params = litellm.AnthropicConfig().map_openai_params(
        non_default_params=args["non_default_params"],
        optional_params={},
        model="claude-sonnet-4-5-20250929",
        drop_params=False,
    )

    assert "tools" in mapped_params
    assert len(mapped_params["tools"]) == 1
    tool = mapped_params["tools"][0]
    assert "input_schema" in tool
    assert "strict" not in tool["input_schema"]


def test_metadata_only_user_id_passes_through():
    """metadata with only user_id is forwarded as-is."""
    data = _make_transform_request(
        optional_params={"metadata": {"user_id": "abc123"}},
        litellm_params={},
    )
    assert data.get("metadata") == {"user_id": "abc123"}


def test_metadata_extra_keys_are_stripped():
    """Extra keys in metadata are removed; only user_id is sent."""
    data = _make_transform_request(
        optional_params={"metadata": {"user_id": "abc123", "extra_key": "val"}},
        litellm_params={},
    )
    assert data.get("metadata") == {"user_id": "abc123"}


def test_metadata_without_user_id_is_dropped():
    """metadata with no user_id is removed entirely."""
    data = _make_transform_request(
        optional_params={"metadata": {"only_other_key": "val"}},
        litellm_params={},
    )
    assert "metadata" not in data


def test_metadata_user_id_from_litellm_params_strips_extras():
    """user_id from litellm_params metadata is extracted; extra keys are not forwarded."""
    data = _make_transform_request(
        optional_params={},
        litellm_params={"metadata": {"user_id": "abc123", "trace_id": "xyz"}},
    )
    assert data.get("metadata") == {"user_id": "abc123"}


@pytest.mark.parametrize("user_id", [12345, {"id": "abc123"}, ["abc123"]])
def test_metadata_non_string_user_id_is_skipped_instead_of_raising(user_id):
    data: Final = _make_transform_request(
        optional_params={},
        litellm_params={"metadata": {"user_id": user_id}},
    )
    assert "metadata" not in data


def test_metadata_filter_applies_to_vertex_anthropic():
    """VertexAIAnthropicConfig inherits the metadata filter."""
    from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import (
        VertexAIAnthropicConfig,
    )

    data = VertexAIAnthropicConfig().transform_request(
        model="claude-3-5-sonnet-20241022",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"metadata": {"user_id": "u1", "extra": "drop_me"}},
        litellm_params={},
        headers={},
    )
    assert data.get("metadata") == {"user_id": "u1"}


def test_metadata_filter_applies_to_azure_anthropic():
    """AzureAnthropicConfig inherits the metadata filter."""
    from litellm.llms.azure_ai.anthropic.transformation import AzureAnthropicConfig

    data = AzureAnthropicConfig().transform_request(
        model="claude-3-5-sonnet-20241022",
        messages=[{"role": "user", "content": "hi"}],
        optional_params={"metadata": {"user_id": "u2", "extra": "drop_me"}},
        litellm_params={},
        headers={},
    )
    assert data.get("metadata") == {"user_id": "u2"}


@pytest.mark.asyncio()
async def test_anthropic_api_prompt_caching_with_content_str():
    system_message = [
        {
            "role": "system",
            "content": "Here is the full text of a complex legal agreement",
            "cache_control": {"type": "ephemeral"},
        },
    ]
    translated_system_message = litellm.AnthropicConfig().translate_system_message(messages=system_message)

    assert translated_system_message == [
        # System Message
        {
            "type": "text",
            "text": "Here is the full text of a complex legal agreement",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    user_messages = [
        # marked for caching with the cache_control parameter, so that this checkpoint can read from the previous cache.
        {
            "role": "user",
            "content": "What are the key terms and conditions in this agreement?",
            "cache_control": {"type": "ephemeral"},
        },
        {
            "role": "assistant",
            "content": "Certainly! the key terms and conditions are the following: the contract is 1 year long for $10/mo",
        },
        # The final turn is marked with cache-control, for continuing in followups.
        {
            "role": "user",
            "content": "What are the key terms and conditions in this agreement?",
            "cache_control": {"type": "ephemeral"},
        },
    ]

    translated_messages = anthropic_messages_pt(
        messages=user_messages,
        model="claude-3-5-sonnet-20240620",
        llm_provider="anthropic",
    )

    expected_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What are the key terms and conditions in this agreement?",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "Certainly! the key terms and conditions are the following: the contract is 1 year long for $10/mo",
                }
            ],
        },
        # The final turn is marked with cache-control, for continuing in followups.
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What are the key terms and conditions in this agreement?",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]

    assert len(translated_messages) == len(expected_messages)
    for idx, i in enumerate(translated_messages):
        assert i == expected_messages[idx], "Error on idx={}. Got={}, Expected={}".format(
            idx, i, expected_messages[idx]
        )


@pytest.fixture
def anthropic_messages():
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Here is the full text of a complex legal agreement" * 500,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What are the key terms and conditions in this agreement?",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": "Certainly! the key terms and conditions are the following: the contract is 1 year long for $10/mo",
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What are the key terms and conditions in this agreement?",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]


@pytest.mark.usefixtures("fake_provider_credentials")
def test_is_prompt_caching_enabled(anthropic_messages):
    assert litellm.utils.is_prompt_caching_valid_prompt(
        messages=anthropic_messages,
        tools=None,
        custom_llm_provider="anthropic",
        model="anthropic/claude-sonnet-4-5-20250929",
    )


def test_calculate_usage_sums_compaction_and_message_iterations():
    usage: Final = AnthropicConfig().calculate_usage(
        usage_object={
            "input_tokens": 100,
            "output_tokens": 50,
            "iterations": [
                {"iteration": 1, "type": "compaction", "input_tokens": 1000, "output_tokens": 500},
                {"iteration": 2, "type": "message", "input_tokens": 100, "output_tokens": 50},
            ],
        },
        reasoning_content=None,
    )
    assert usage.prompt_tokens == 1100
    assert usage.completion_tokens == 550
    assert usage.total_tokens == 1650
    assert usage.prompt_tokens_details.text_tokens == 1100
    assert usage.iterations is not None
    assert len(usage.iterations) == 2
    assert usage.iterations[0]["type"] == "compaction"


def test_advisor_iterations_are_billed_at_the_advisor_model_rates_not_the_executor_rates():
    executor: Final = "claude-sonnet-5-5"
    advisor: Final = "claude-opus-5-5"
    usage: Final = AnthropicConfig().calculate_usage(
        usage_object={
            "input_tokens": 300,
            "output_tokens": 70,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 40,
            "iterations": [
                {"type": "message", "input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 40},
                {
                    "type": "advisor_message",
                    "model": advisor,
                    "input_tokens": 1000,
                    "output_tokens": 500,
                    "cache_read_input_tokens": 2000,
                },
                {"type": "message", "input_tokens": 200, "output_tokens": 50},
            ],
        },
        reasoning_content=None,
    )

    assert (usage.prompt_tokens, usage.completion_tokens, usage.cache_read_input_tokens) == (340, 70, 40)
    assert usage.iterations is not None
    assert [iteration["type"] for iteration in usage.iterations] == ["message", "advisor_message", "message"]

    executor_rates: Final = litellm.get_model_info(executor, custom_llm_provider="anthropic")
    advisor_rates: Final = litellm.get_model_info(advisor, custom_llm_provider="anthropic")
    assert advisor_rates["input_cost_per_token"] != executor_rates["input_cost_per_token"]
    expected_cost: Final = (
        300 * executor_rates["input_cost_per_token"]
        + 40 * executor_rates["cache_read_input_token_cost"]
        + 70 * executor_rates["output_cost_per_token"]
        + 1000 * advisor_rates["input_cost_per_token"]
        + 2000 * advisor_rates["cache_read_input_token_cost"]
        + 500 * advisor_rates["output_cost_per_token"]
    )
    assert litellm.completion_cost(
        ModelResponse(model=executor, usage=usage), model=executor, custom_llm_provider="anthropic"
    ) == pytest.approx(expected_cost)


def _advisor_call_cost(advisor_iteration: dict[str, object], inference_geo: str | None = None) -> float:
    executor: Final = "claude-sonnet-5-5"
    usage: Final = AnthropicConfig().calculate_usage(
        usage_object={
            "input_tokens": 100,
            "output_tokens": 20,
            "inference_geo": inference_geo,
            "iterations": [
                {"type": "message", "input_tokens": 100, "output_tokens": 20},
                {"input_tokens": 1000, "output_tokens": 500, **advisor_iteration},
            ],
        },
        reasoning_content=None,
    )
    return litellm.completion_cost(
        ModelResponse(model=executor, usage=usage), model=executor, custom_llm_provider="anthropic"
    )


@pytest.mark.parametrize(
    "unpriced_advisor_iteration",
    [
        pytest.param({"type": "advisor_message"}, id="names no model"),
        pytest.param({"type": "advisor_message", "model": "claude-model-the-cost-map-lacks"}, id="unpriced model"),
        pytest.param({"type": "advisor_message", "model": "claude-nope-9"}, id="model known only by a fallback rule"),
    ],
)
def test_advisor_iteration_without_a_priced_model_is_billed_at_the_executor_rates(
    unpriced_advisor_iteration: dict[str, object],
):
    assert _advisor_call_cost(unpriced_advisor_iteration) == pytest.approx(_advisor_call_cost({"type": "message"}))


def test_advisor_iteration_is_billed_at_the_rates_a_deployment_sets_for_itself():
    executor: Final = "claude-sonnet-5-5"

    def cost(iteration_type: str, rate: float) -> float:
        usage: Final = AnthropicConfig().calculate_usage(
            usage_object={
                "input_tokens": 0,
                "output_tokens": 0,
                "iterations": [
                    {"type": "message", "input_tokens": 100, "output_tokens": 20},
                    {"type": iteration_type, "model": "claude-opus-5-5", "input_tokens": 1000, "output_tokens": 500},
                ],
            },
            reasoning_content=None,
        )
        return litellm.completion_cost(
            ModelResponse(model=executor, usage=usage),
            model=executor,
            custom_llm_provider="anthropic",
            custom_cost_per_token={"input_cost_per_token": rate, "output_cost_per_token": rate},
        )

    assert cost("advisor_message", 0.0) == 0
    assert cost("advisor_message", 1e-6) == pytest.approx(cost("message", 1e-6))


def test_advisor_iteration_on_a_regional_vertex_endpoint_pays_the_regional_uplift(monkeypatch: pytest.MonkeyPatch):
    executor: Final = "lit-advisor-vertex-executor"
    advisor: Final = "lit-advisor-vertex-advisor"
    uplift: Final = 1.5
    for model, rate in ((executor, 1e-6), (advisor, 4e-6)):
        monkeypatch.setitem(
            litellm.model_cost,
            f"vertex_ai/{model}",
            {
                "litellm_provider": "vertex_ai-anthropic_models",
                "mode": "chat",
                "input_cost_per_token": rate,
                "output_cost_per_token": rate,
                "regional_endpoint_uplift_multiplier": uplift,
            },
        )

    def cost(vertex_location: str) -> float:
        usage: Final = AnthropicConfig().calculate_usage(
            usage_object={
                "input_tokens": 0,
                "output_tokens": 0,
                "iterations": [
                    {"type": "message", "input_tokens": 100, "output_tokens": 20},
                    {"type": "advisor_message", "model": advisor, "input_tokens": 1000, "output_tokens": 500},
                ],
            },
            reasoning_content=None,
        )
        return litellm.completion_cost(
            ModelResponse(model=executor, usage=usage),
            model=executor,
            custom_llm_provider="vertex_ai",
            vertex_location=vertex_location,
        )

    assert cost("global") == pytest.approx(120 * 1e-6 + 1500 * 4e-6)
    assert cost("us-east5") == pytest.approx(uplift * cost("global"))


@pytest.mark.parametrize("rate_set_on", ["the call", "the deployment"])
def test_advisor_iteration_adds_nothing_to_a_request_billed_by_its_duration(
    monkeypatch: pytest.MonkeyPatch, rate_set_on: str
):
    executor: Final = "lit-advisor-billed-by-duration"
    seconds: Final = 2.0
    rate: Final = 0.01
    monkeypatch.setitem(
        litellm.model_cost,
        executor,
        {
            "litellm_provider": "anthropic",
            "mode": "chat",
            **({"input_cost_per_second": rate} if rate_set_on == "the deployment" else {}),
        },
    )

    def cost(*iterations: dict[str, object]) -> float:
        usage: Final = AnthropicConfig().calculate_usage(
            usage_object={"input_tokens": 0, "output_tokens": 0, "iterations": list(iterations)},
            reasoning_content=None,
        )
        return litellm.completion_cost(
            ModelResponse(model=executor, usage=usage),
            model=executor,
            custom_llm_provider="anthropic",
            custom_cost_per_second=rate if rate_set_on == "the call" else None,
            custom_pricing=rate_set_on == "the deployment",
            total_time=seconds * 1000,
        )

    message: Final = {"type": "message", "input_tokens": 100, "output_tokens": 20}
    advisor: Final = {"type": "advisor_message", "model": "claude-opus-5-5", "input_tokens": 1000, "output_tokens": 500}

    assert cost(message, advisor) == cost(message) == pytest.approx(seconds * rate)


def test_advisor_iteration_reporting_token_counts_as_strings_is_billed_like_one_reporting_integers():
    advisor_iteration: Final = {"type": "advisor_message", "model": "claude-opus-5-5"}

    assert _advisor_call_cost({**advisor_iteration, "input_tokens": "1000", "output_tokens": "500"}) == pytest.approx(
        _advisor_call_cost(advisor_iteration)
    )


def test_advisor_iteration_with_an_unreadable_count_does_not_change_what_a_readable_one_is_billed():
    executor: Final = "claude-sonnet-5-5"
    readable: Final = {
        "type": "advisor_message",
        "model": "claude-opus-5-5",
        "input_tokens": 1000,
        "output_tokens": 500,
    }
    unreadable: Final = {**readable, "input_tokens": -1000}

    def cost(*iterations: dict[str, object]) -> float:
        usage: Final = AnthropicConfig().calculate_usage(
            usage_object={"input_tokens": 0, "output_tokens": 0, "iterations": list(iterations)},
            reasoning_content=None,
        )
        return litellm.completion_cost(
            ModelResponse(model=executor, usage=usage), model=executor, custom_llm_provider="anthropic"
        )

    assert cost(readable, unreadable) == pytest.approx(cost(readable) + cost({**unreadable, "type": "message"}))


@pytest.mark.parametrize("unreadable_count", [-1000, "many", float("inf")])
def test_advisor_iteration_with_an_unreadable_count_leaves_the_executor_token_totals_alone(unreadable_count: object):
    message: Final = {"type": "message", "input_tokens": 100, "output_tokens": 20}
    advisor: Final = {
        "type": "advisor_message",
        "model": "claude-opus-5-5",
        "input_tokens": unreadable_count,
        "output_tokens": unreadable_count,
    }

    def usage(*iterations: dict[str, object]) -> litellm.Usage:
        return AnthropicConfig().calculate_usage(
            usage_object={"input_tokens": 0, "output_tokens": 0, "iterations": list(iterations)},
            reasoning_content=None,
        )

    with_unreadable: Final = usage(message, advisor)
    alone: Final = usage(message)

    assert (with_unreadable.prompt_tokens, with_unreadable.completion_tokens) == (
        alone.prompt_tokens,
        alone.completion_tokens,
    )


def test_advisor_iteration_carries_the_regional_uplift_of_the_request():
    advisor_iteration: Final = {"type": "advisor_message", "model": "claude-opus-5-5"}
    rows: Final = [
        litellm.get_model_info(model, custom_llm_provider="anthropic")["provider_specific_entry"]
        for model in ("claude-sonnet-5-5", "claude-opus-5-5")
    ]
    assert rows[0]["us"] == rows[1]["us"] != 1

    assert _advisor_call_cost(advisor_iteration, inference_geo="us") == pytest.approx(
        _advisor_call_cost(advisor_iteration) * rows[0]["us"]
    )


def test_calculate_usage_sums_cache_tokens_across_compaction_iterations():
    usage: Final = AnthropicConfig().calculate_usage(
        usage_object={
            "input_tokens": 100,
            "output_tokens": 50,
            "iterations": [
                {
                    "type": "compaction",
                    "input_tokens": 500,
                    "output_tokens": 200,
                    "cache_creation_input_tokens": 50,
                    "cache_read_input_tokens": 17000,
                },
                {
                    "type": "message",
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "cache_creation_input_tokens": 10,
                    "cache_read_input_tokens": 20,
                },
            ],
        },
        reasoning_content=None,
    )
    assert usage.prompt_tokens == 17680
    assert usage.completion_tokens == 250
    assert usage.prompt_tokens_details.cache_creation_tokens == 60
    assert usage.prompt_tokens_details.cached_tokens == 17020


PROMPT_CACHING_MODEL: Final = "claude-sonnet-5-5"
EPHEMERAL: Final = {"type": "ephemeral"}
WEATHER_PARAMETERS: Final = {
    "type": "object",
    "properties": {
        "location": {"type": "string", "description": "The city and state, e.g. San Francisco, CA"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
    },
    "required": ["location"],
}


async def _send_prompt_caching_request(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, **params: object
) -> httpx.Request:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Hello!"}],
                "model": PROMPT_CACHING_MODEL,
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 6},
            },
        )
    )
    await litellm.acompletion(
        api_key="mock_api_key",
        model=f"anthropic/{PROMPT_CACHING_MODEL}",
        extra_headers={"anthropic-version": "2023-06-01"},
        **params,
    )
    assert route.call_count == 1
    request: Final = route.calls.last.request
    assert request.headers["x-api-key"] == "mock_api_key"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert "anthropic-beta" not in request.headers
    return request


async def test_litellm_anthropic_prompt_caching_tools(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    request: Final = await _send_prompt_caching_request(
        respx_mock,
        monkeypatch,
        messages=[{"role": "user", "content": "What's the weather like in Boston today?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "description": "Get the current weather in a given location",
                    "parameters": WEATHER_PARAMETERS,
                    "cache_control": EPHEMERAL,
                },
            }
        ],
    )
    assert json.loads(request.content) == {
        "model": PROMPT_CACHING_MODEL,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "What's the weather like in Boston today?"}]}
        ],
        "tools": [
            {
                "name": "get_current_weather",
                "description": "Get the current weather in a given location",
                "input_schema": WEATHER_PARAMETERS,
                "type": "custom",
                "cache_control": EPHEMERAL,
            }
        ],
        "max_tokens": litellm.get_max_tokens(PROMPT_CACHING_MODEL),
    }


async def test_litellm_anthropic_prompt_caching_system(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    system_blocks: Final = [
        {"type": "text", "text": "You are an AI assistant tasked with analyzing legal documents."},
        {"type": "text", "text": "Here is the full text of a complex legal agreement", "cache_control": EPHEMERAL},
    ]
    request: Final = await _send_prompt_caching_request(
        respx_mock,
        monkeypatch,
        messages=[
            {"role": "system", "content": system_blocks},
            {"role": "user", "content": "what are the key terms and conditions in this agreement?"},
        ],
    )
    assert json.loads(request.content) == {
        "model": PROMPT_CACHING_MODEL,
        "system": system_blocks,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "what are the key terms and conditions in this agreement?"}],
            }
        ],
        "max_tokens": litellm.get_max_tokens(PROMPT_CACHING_MODEL),
    }


@pytest.mark.usefixtures("local_beta_headers_config")
def test_completion_forwards_caller_anthropic_beta_header_with_computer_tool(respx_mock: respx.MockRouter):
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_custom_headers",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Paris"}],
                "model": "claude-sonnet-4-5-20250929",
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 2},
            },
        )
    )

    response: Final = litellm.completion(
        model="anthropic/claude-sonnet-4-5-20250929",
        api_key="mock_api_key",
        headers={"anthropic-beta": "computer-use-2025-01-24"},
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        tools=[
            {
                "type": "computer_20241022",
                "function": {
                    "name": "get_current_weather",
                    "parameters": {"display_height_px": 100, "display_width_px": 100, "display_number": 1},
                },
            }
        ],
    )

    assert response.choices[0].message.content == "Paris"
    assert route.call_count == 1
    sent_betas: Final = frozenset(
        beta.strip() for beta in route.calls.last.request.headers["anthropic-beta"].split(",")
    )
    assert sent_betas == frozenset({"computer-use-2024-10-22", "computer-use-2025-01-24"})
    assert json.loads(route.calls.last.request.content)["tools"] == [
        {
            "type": "computer_20241022",
            "name": "get_current_weather",
            "display_width_px": 100,
            "display_height_px": 100,
            "display_number": 1,
        }
    ]


def test_native_claude_computer_tool_reaches_anthropic_as_sent_with_its_beta_header(respx_mock: respx.MockRouter):
    """computer_20251124 needs the computer-use-2025-11-24 beta (platform.claude.com computer-use-tool, read 2026-10-29)"""
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=_anthropic_message_body([{"type": "text", "text": "ok"}], "end_turn"))
    )
    computer_tool: Final = {
        "type": "computer_20251124",
        "name": "computer",
        "display_width_px": 1280,
        "display_height_px": 800,
    }

    litellm.completion(
        model="anthropic/claude-sonnet-5",
        api_key="mock_api_key",
        messages=[{"role": "user", "content": "Take a screenshot"}],
        tools=[computer_tool],
    )

    sent_request: Final = route.calls.last.request
    assert json.loads(sent_request.content)["tools"] == [computer_tool]
    sent_betas: Final = frozenset(beta.strip() for beta in sent_request.headers.get("anthropic-beta", "").split(","))
    assert "computer-use-2025-11-24" in sent_betas
# Tool-to-beta pairs from Anthropic's computer use docs; api.anthropic.com answered 400 to
# computer_20251124 without computer-use-2025-11-24 and 200 with it on 2026-10-31
@pytest.mark.usefixtures("local_beta_headers_config")
@pytest.mark.parametrize(
    ("tool_type", "expected_beta"),
    [
        ("computer_20241022", "computer-use-2024-10-22"),
        ("computer_20250124", "computer-use-2025-01-24"),
        ("computer_20251124", "computer-use-2025-11-24"),
    ],
)
def test_completion_adds_the_beta_matching_the_computer_tool_version(
    respx_mock: respx.MockRouter, tool_type: str, expected_beta: str
):
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=_anthropic_message_body([{"type": "text", "text": "hi"}], "end_turn"))
    )

    litellm.completion(
        model="anthropic/claude-opus-5",
        api_key="mock_api_key",
        messages=[{"role": "user", "content": "Say hi"}],
        tools=[
            {
                "type": tool_type,
                "function": {
                    "name": "computer",
                    "parameters": {"display_height_px": 768, "display_width_px": 1024},
                },
            }
        ],
    )

    sent_betas: Final = frozenset(
        beta.strip() for beta in route.calls.last.request.headers["anthropic-beta"].split(",")
    )
    assert sent_betas == frozenset({expected_beta})


@pytest.mark.usefixtures("local_beta_headers_config")
def test_completion_sends_no_computer_use_beta_for_an_unknown_computer_tool_version(respx_mock: respx.MockRouter):
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=_anthropic_message_body([{"type": "text", "text": "hi"}], "end_turn"))
    )

    litellm.completion(
        model="anthropic/claude-opus-5",
        api_key="mock_api_key",
        messages=[{"role": "user", "content": "Say hi"}],
        tools=[
            {
                "type": "computer_20991231",
                "function": {
                    "name": "computer",
                    "parameters": {"display_height_px": 768, "display_width_px": 1024},
                },
            }
        ],
    )

    assert "anthropic-beta" not in route.calls.last.request.headers


def _anthropic_message_body(content: list[dict[str, object]], stop_reason: str) -> dict[str, object]:
    return {
        "id": "msg_01XrAv7gc5tQNDuoADra7vB4",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 610,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "output_tokens": 51,
        },
    }


def test_completion_sends_prefix_as_trailing_assistant_turn_and_prepends_it(respx_mock: respx.MockRouter):
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200, json=_anthropic_message_body([{"type": "text", "text": " won the 2022 World Cup."}], "end_turn")
        )
    )

    response: Final = litellm.completion(
        model="anthropic/claude-sonnet-4-5-20250929",
        api_key="mock_api_key",
        messages=[
            {"role": "user", "content": "Who won the World Cup in 2022?"},
            {"role": "assistant", "content": "Argentina", "prefix": True},
        ],
    )

    assert json.loads(route.calls.last.request.content)["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Who won the World Cup in 2022?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Argentina"}]},
    ]
    assert response.choices[0].message.content == "Argentina won the 2022 World Cup."


@pytest.mark.usefixtures("local_model_cost_map")
def test_completion_with_required_tool_choice_and_response_format_returns_tool_calls(respx_mock: respx.MockRouter):
    class WeatherAnswer(BaseModel):
        model_config = ConfigDict(frozen=True)

        question: str
        answer: str

    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json=_anthropic_message_body(
                [
                    {
                        "type": "tool_use",
                        "id": "toolu_weather",
                        "name": "get_current_weather",
                        "input": {"location": "NYC"},
                    }
                ],
                "tool_use",
            ),
        )
    )
    weather_parameters: Final = {
        "type": "object",
        "properties": {"location": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["location"],
    }

    response: Final = litellm.completion(
        model="anthropic/claude-sonnet-4-5-20250929",
        api_key="mock_api_key",
        messages=[
            {"role": "system", "content": "response user question with JSON object"},
            {"role": "user", "content": "Hey! What's the weather in NewYork?"},
        ],
        tool_choice="required",
        response_format=WeatherAnswer,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "description": "Get the current weather in a given location",
                    "parameters": weather_parameters,
                },
            }
        ],
    )

    request_body: Final = json.loads(route.calls.last.request.content)
    assert request_body["tool_choice"] == {"type": "any"}
    assert request_body["tools"] == [
        {
            "name": "get_current_weather",
            "input_schema": weather_parameters,
            "type": "custom",
            "description": "Get the current weather in a given location",
        }
    ]
    assert request_body["output_format"] == {
        "type": "json_schema",
        "schema": {
            "properties": {
                "question": {"title": "Question", "type": "string"},
                "answer": {"title": "Answer", "type": "string"},
            },
            "required": ["question", "answer"],
            "title": "WeatherAnswer",
            "type": "object",
            "additionalProperties": False,
        },
    }
    assert response.choices[0].finish_reason == "tool_calls"
    assert [tool_call.model_dump() for tool_call in response.choices[0].message.tool_calls] == [
        {
            "index": 0,
            "function": {"arguments": '{"location": "NYC"}', "name": "get_current_weather"},
            "id": "toolu_weather",
            "type": "function",
        }
    ]


def test_completion_surfaces_response_citations_in_provider_specific_fields(respx_mock: respx.MockRouter):
    citation: Final = {
        "type": "char_location",
        "cited_text": "The grass is green. ",
        "document_index": 0,
        "document_title": "My Document",
        "start_char_index": 0,
        "end_char_index": 20,
    }
    document: Final = {
        "type": "document",
        "source": {"type": "text", "media_type": "text/plain", "data": "The grass is green. The sky is blue."},
        "title": "My Document",
        "context": "This is a trustworthy document.",
        "citations": {"enabled": True},
    }
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json=_anthropic_message_body(
                [
                    {"type": "text", "text": "According to the document, "},
                    {"type": "text", "text": "the grass is green", "citations": [citation]},
                ],
                "end_turn",
            ),
        )
    )

    response: Final = litellm.completion(
        model="anthropic/claude-sonnet-4-5-20250929",
        api_key="mock_api_key",
        messages=[{"role": "user", "content": [document, {"type": "text", "text": "What color is the grass?"}]}],
    )

    assert json.loads(route.calls.last.request.content)["messages"] == [
        {"role": "user", "content": [document, {"type": "text", "text": "What color is the grass?"}]}
    ]
    assert response.choices[0].message.content == "According to the document, the grass is green"
    assert response.choices[0].message.provider_specific_fields["citations"] == [
        [{**citation, "supported_text": "the grass is green"}]
    ]


def _openai_tool_search_with_deferred_functions(
    search_tools: tuple[dict[str, object], ...] = ({"type": "tool_search", "execution": "server"},),
) -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
            "defer_loading": True,
        },
        *search_tools,
        {
            "type": "function",
            "function": {
                "name": "get_stock_price",
                "parameters": {"type": "object", "properties": {}},
                "defer_loading": True,
            },
        },
        {
            "type": "namespace",
            "name": "crm",
            "tools": [
                {
                    "type": "function",
                    "name": "lookup_customer",
                    "parameters": {"type": "object", "properties": {}},
                    "defer_loading": True,
                }
            ],
        },
    ]


_DEFERRED_FUNCTION_NAMES: Final = ["get_weather", "get_stock_price", "lookup_customer"]


def _search_tools_sent(tools: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {"type": tool["type"], "name": tool["name"]}
        for tool in tools
        if tool.get("type") in ANTHROPIC_TOOL_SEARCH_TOOL_TYPES
    ]


def _deferral_by_function_name(tools: list[dict[str, object]]) -> dict[object, object]:
    return {
        tool["name"]: tool.get("defer_loading")
        for tool in tools
        if tool.get("type") not in ANTHROPIC_TOOL_SEARCH_TOOL_TYPES
    }


@pytest.mark.parametrize(
    ("config", "model", "provider"),
    [
        pytest.param(AnthropicConfig(), "claude-sonnet-5-5", "anthropic", id="anthropic"),
        pytest.param(AmazonAnthropicClaudeConfig(), "us.anthropic.claude-sonnet-5-5", "bedrock", id="bedrock-invoke"),
        pytest.param(VertexAIAnthropicConfig(), "claude-sonnet-5-5", "vertex_ai", id="vertex_ai"),
        pytest.param(AzureAnthropicConfig(), "claude-sonnet-5-5", "azure_ai", id="azure_ai"),
        pytest.param(
            BedrockClaudePlatformConfig(), "claude_platform/claude-opus-5-5", "bedrock", id="bedrock-claude-platform"
        ),
    ],
)
@pytest.mark.parametrize(
    "search_tools",
    [
        pytest.param(({"type": "tool_search", "execution": "server"},), id="one-search-item"),
        pytest.param(({"type": "tool_search"}, {"type": "tool_search", "execution": "server"}), id="two-search-items"),
    ],
)
def test_map_openai_params_sends_one_anthropic_search_tool_and_keeps_deferral_on_a_route_that_runs_it(
    config, model, provider, search_tools
):
    from litellm.responses.litellm_completion_transformation.tool_search import anthropic_tool_search_chat_tool

    assert litellm.supports_tool_search(model, provider)
    mapped: Final = config.map_openai_params(
        non_default_params={"tools": _openai_tool_search_with_deferred_functions(search_tools)},
        optional_params={},
        model=model,
        drop_params=False,
    )
    assert _search_tools_sent(mapped["tools"]) == [anthropic_tool_search_chat_tool()]
    assert _deferral_by_function_name(mapped["tools"]) == dict.fromkeys(_DEFERRED_FUNCTION_NAMES, True)


@pytest.mark.parametrize("native_type", sorted(ANTHROPIC_TOOL_SEARCH_TOOL_TYPES))
@pytest.mark.parametrize(
    ("config", "model"),
    [
        pytest.param(AnthropicConfig(), "claude-sonnet-5-5", id="model-with-tool-search"),
        pytest.param(AnthropicConfig(), "claude-3-haiku-20240307", id="model-without-tool-search"),
    ],
)
def test_map_openai_params_lets_a_native_anthropic_search_tool_replace_the_openai_one(
    monkeypatch, config, model, native_type
):
    monkeypatch.setattr(litellm, "drop_params", False)
    native_name: Final = native_type.removesuffix("_20251119")
    mapped: Final = config.map_openai_params(
        non_default_params={
            "tools": _openai_tool_search_with_deferred_functions(
                ({"type": "tool_search", "execution": "server"}, {"type": native_type, "name": native_name})
            )
        },
        optional_params={},
        model=model,
        drop_params=False,
    )
    assert _search_tools_sent(mapped["tools"]) == [{"type": native_type, "name": native_name}]
    assert _deferral_by_function_name(mapped["tools"]) == dict.fromkeys(_DEFERRED_FUNCTION_NAMES, True)


@pytest.mark.parametrize(
    ("config", "model", "provider", "model_cost_key"),
    [
        pytest.param(
            AmazonAnthropicClaudeConfig(),
            "us.anthropic.claude-sonnet-5-5",
            "bedrock",
            "us.anthropic.claude-sonnet-5-5",
            id="bedrock-invoke",
        ),
        pytest.param(
            VertexAIAnthropicConfig(), "claude-sonnet-5-5", "vertex_ai", "vertex_ai/claude-sonnet-5-5", id="vertex_ai"
        ),
    ],
)
def test_map_openai_params_judges_tool_search_on_the_real_model_when_tool_based_response_format_swaps_it(
    set_native_structured_output, config, model, provider, model_cost_key
):
    from litellm.responses.litellm_completion_transformation.tool_search import anthropic_tool_search_chat_tool

    set_native_structured_output(model_cost_key, None)
    assert litellm.supports_tool_search(model, provider)
    mapped: Final = config.map_openai_params(
        non_default_params={
            "tools": _openai_tool_search_with_deferred_functions(),
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "weather", "schema": {"type": "object", "properties": {}}},
            },
        },
        optional_params={},
        model=model,
        drop_params=False,
    )
    deferral: Final = _deferral_by_function_name(mapped["tools"])
    assert RESPONSE_FORMAT_TOOL_NAME in deferral
    assert _search_tools_sent(mapped["tools"]) == [anthropic_tool_search_chat_tool()]
    assert {name: deferral[name] for name in _DEFERRED_FUNCTION_NAMES} == dict.fromkeys(_DEFERRED_FUNCTION_NAMES, True)


_UNRUNNABLE_TOOL_SEARCH_CASES: Final = [
    pytest.param(AnthropicConfig(), "claude-3-haiku-20240307", "anthropic", "server", id="model-without-tool-search"),
    pytest.param(AnthropicConfig(), "claude-sonnet-5-5", None, "client", id="client-executed-search"),
    pytest.param(AnthropicConfig(), "claude-sonnet-5-5", None, 123, id="malformed-execution-search"),
]


@pytest.mark.parametrize(("config", "model", "provider", "execution"), _UNRUNNABLE_TOOL_SEARCH_CASES)
def test_map_openai_params_answers_400_for_an_openai_tool_search_tool_it_cannot_run(
    monkeypatch, config, model, provider, execution
):
    monkeypatch.setattr(litellm, "drop_params", False)
    assert provider is None or not litellm.supports_tool_search(model, provider)
    with pytest.raises(litellm.utils.UnsupportedParamsError) as raised:
        config.map_openai_params(
            non_default_params={
                "tools": _openai_tool_search_with_deferred_functions(({"type": "tool_search", "execution": execution},))
            },
            optional_params={},
            model=model,
            drop_params=False,
        )
    assert raised.value.status_code == 400
    assert "tool_search" in str(raised.value)
    assert "drop_params: true" in str(raised.value)
    assert ("supports_tool_search: true" in str(raised.value)) is (execution == "server")


def test_map_openai_params_runs_tool_search_on_a_custom_named_deployment_whose_model_info_says_it_can(monkeypatch):
    from litellm.responses.litellm_completion_transformation.tool_search import anthropic_tool_search_chat_tool

    monkeypatch.setattr(litellm, "drop_params", False)
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    tools: Final = _openai_tool_search_with_deferred_functions()
    with pytest.raises(litellm.utils.UnsupportedParamsError):
        AzureAnthropicConfig().map_openai_params(
            non_default_params={"tools": tools}, optional_params={}, model="my-claude-deployment", drop_params=False
        )
    litellm.register_model(
        {"azure_ai/my-claude-deployment": {"supports_tool_search": True, "litellm_provider": "azure_ai"}}
    )
    mapped: Final = AzureAnthropicConfig().map_openai_params(
        non_default_params={"tools": tools}, optional_params={}, model="my-claude-deployment", drop_params=False
    )
    assert _search_tools_sent(mapped["tools"]) == [anthropic_tool_search_chat_tool()]
    assert _deferral_by_function_name(mapped["tools"]) == dict.fromkeys(_DEFERRED_FUNCTION_NAMES, True)


@pytest.mark.parametrize(("config", "model", "provider", "execution"), _UNRUNNABLE_TOOL_SEARCH_CASES)
def test_map_openai_params_drops_the_openai_tool_search_tool_and_every_deferral_under_drop_params(
    monkeypatch, config, model, provider, execution
):
    monkeypatch.setattr(litellm, "drop_params", False)
    assert provider is None or not litellm.supports_tool_search(model, provider)
    mapped: Final = config.map_openai_params(
        non_default_params={
            "tools": _openai_tool_search_with_deferred_functions(({"type": "tool_search", "execution": execution},))
        },
        optional_params={},
        model=model,
        drop_params=True,
    )
    assert [tool["name"] for tool in mapped["tools"]] == _DEFERRED_FUNCTION_NAMES
    assert all("defer_loading" not in tool for tool in mapped["tools"])


def _refusal_message_body(stop_reason: str, stop_details: dict | None) -> dict:
    return {**ANTHROPIC_DOCS_REFUSAL_MESSAGE, "stop_reason": stop_reason, "stop_details": stop_details}


def _transform_message_body(body: dict) -> litellm.ModelResponse:
    return AnthropicConfig().transform_parsed_response(
        completion_response=body,
        raw_response=httpx.Response(status_code=200, headers={}),
        model_response=litellm.ModelResponse(),
        json_mode=False,
        prefix_prompt=None,
    )


def test_refusal_stop_details_kept_in_provider_specific_fields():
    stop_details: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]
    result: Final = _transform_message_body(ANTHROPIC_DOCS_REFUSAL_MESSAGE)

    assert result.choices[0].finish_reason == "content_filter"
    provider_fields: Final = result.choices[0].message.provider_specific_fields
    assert provider_fields["stop_reason"] == "refusal"
    assert provider_fields["stop_details"] == stop_details
    assert result._hidden_params["provider_specific_fields"]["stop_details"] == stop_details


def test_refusal_without_stop_details_keeps_the_native_stop_reason():
    result: Final = _transform_message_body(_refusal_message_body("refusal", None))

    provider_fields: Final = result.choices[0].message.provider_specific_fields
    assert provider_fields["stop_reason"] == "refusal"
    assert "stop_details" not in provider_fields


def test_end_turn_response_carries_no_stop_details():
    result: Final = _transform_message_body(_refusal_message_body("end_turn", None))

    assert result.choices[0].finish_reason == "stop"
    provider_fields: Final = result.choices[0].message.provider_specific_fields
    assert "stop_details" not in provider_fields
    assert "stop_reason" not in provider_fields


def test_refusal_explanation_reaches_the_client_as_the_message_refusal():
    result: Final = _transform_message_body(ANTHROPIC_DOCS_REFUSAL_MESSAGE)

    assert result.choices[0].message.refusal == ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]["explanation"]


@pytest.mark.parametrize(
    "stop_details",
    [None, {"type": "refusal", "category": "cyber", "explanation": None}, {"type": "refusal", "explanation": ""}],
    ids=["no_stop_details", "null_explanation", "empty_explanation"],
)
def test_refusal_without_an_explanation_sets_no_message_refusal(stop_details: dict | None):
    result: Final = _transform_message_body(_refusal_message_body("refusal", stop_details))

    assert result.choices[0].message.get("refusal") is None


def test_schema_enforcement_failure_is_not_reported_as_a_clean_stop():
    result: Final = _transform_message_body(_refusal_message_body("schema_enforcement_failed", None))

    assert result.choices[0].finish_reason == "length"
    assert result.choices[0].message.provider_specific_fields["stop_reason"] == "schema_enforcement_failed"


_RAN_SEARCH: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_ran",
    "name": "web_search",
    "input": {"query": "tokyo"},
}
_RAN_SEARCH_RESULT: Final = {
    "type": "web_search_tool_result",
    "tool_use_id": "srvtoolu_ran",
    "content": [
        {"type": "web_search_result", "url": "https://tokyo.example", "title": "Tokyo", "encrypted_content": "e"}
    ],
}
_PENDING_SEARCH: Final = {
    "type": "server_tool_use",
    "id": "srvtoolu_pending",
    "name": "web_search",
    "input": {"query": "next city"},
}


def _paused_turn(*content: dict) -> dict:
    return {**_refusal_message_body("pause_turn", None), "content": list(content)}


def test_pause_turn_is_an_unfinished_turn_that_keeps_its_native_stop_reason():
    result: Final = _transform_message_body(_paused_turn(_RAN_SEARCH, _RAN_SEARCH_RESULT, _PENDING_SEARCH))

    assert result.choices[0].finish_reason == "length"
    assert result.choices[0].message.provider_specific_fields["stop_reason"] == "pause_turn"


@pytest.mark.parametrize(
    ("content", "expected_calls"),
    [
        (
            (_RAN_SEARCH, _RAN_SEARCH_RESULT, _PENDING_SEARCH),
            [("ws_srvtoolu_ran", "completed", "tokyo"), ("ws_srvtoolu_pending", "in_progress", "next city")],
        ),
        ((_PENDING_SEARCH,), [("ws_srvtoolu_pending", "in_progress", "next city")]),
    ],
    ids=["after_a_finished_search", "before_any_search_result"],
)
def test_pause_turn_lists_the_search_it_has_not_run_yet_as_in_progress(
    content: tuple[dict, ...], expected_calls: list[tuple[str, str, str]]
):
    result: Final = _transform_message_body(_paused_turn(*content))

    calls: Final = result.choices[0].message.provider_specific_fields["web_search_calls"]
    assert [(call.id, call.status, call.action.query) for call in calls] == expected_calls


def _json_mode_message_body(stop_reason: str, stop_details: dict | None) -> dict:
    return {
        **_refusal_message_body(stop_reason, stop_details),
        "content": [
            {"type": "tool_use", "id": "toolu_json", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {"answer": "Hello"}}
        ],
    }


def _transform_json_mode_body(body: dict) -> litellm.ModelResponse:
    return AnthropicConfig().transform_parsed_response(
        completion_response=body,
        raw_response=httpx.Response(status_code=200, headers={}),
        model_response=litellm.ModelResponse(),
        json_mode=True,
        prefix_prompt=None,
    )


def test_json_mode_refusal_keeps_stop_details_on_the_message():
    stop_details: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]
    result: Final = _transform_json_mode_body(_json_mode_message_body("refusal", stop_details))

    message: Final = result.choices[0].message
    assert json.loads(message.content) == {"answer": "Hello"}
    assert message.provider_specific_fields == {"stop_reason": "refusal", "stop_details": stop_details}
    assert message.refusal == stop_details["explanation"]


def test_json_mode_tool_use_turn_adds_no_stop_fields_to_the_message():
    result: Final = _transform_json_mode_body(_json_mode_message_body("tool_use", None))

    message: Final = result.choices[0].message
    assert json.loads(message.content) == {"answer": "Hello"}
    assert not message.provider_specific_fields


def test_json_mode_keeps_the_thinking_that_preceded_the_json_tool_call():
    thinking_block: Final = {"type": "thinking", "thinking": "The user wants a greeting.", "signature": "sig-1"}
    body: Final = _json_mode_message_body("tool_use", None)
    result: Final = _transform_json_mode_body({**body, "content": [thinking_block, *body["content"]]})

    message: Final = result.choices[0].message
    assert json.loads(message.content) == {"answer": "Hello"}
    assert message.reasoning_content == thinking_block["thinking"]
    assert [block["signature"] for block in message.thinking_blocks] == [thinking_block["signature"]]


def test_json_mode_preserves_nonblank_text_before_json_tool_call():
    preamble: Final = "Let me calculate the usable items. "
    body: Final = _json_mode_message_body("tool_use", None)
    result: Final = _transform_json_mode_body(
        {**body, "content": [{"type": "text", "text": preamble}, *body["content"]]}
    )

    message: Final = result.choices[0].message
    assert message.content == '{"answer": "Hello"}'
    assert message.provider_specific_fields["json_mode_preamble_text"] == preamble


def test_json_mode_does_not_store_prefix_prompt_as_preamble():
    body: Final = _json_mode_message_body("tool_use", None)
    result_without_model_text: Final = AnthropicConfig().transform_parsed_response(
        completion_response=body,
        raw_response=httpx.Response(200, headers={}),
        model_response=litellm.ModelResponse(),
        json_mode=True,
        prefix_prompt="Prefill from caller: ",
    )

    message_without_model_text: Final = result_without_model_text.choices[0].message
    assert message_without_model_text.content == '{"answer": "Hello"}'
    assert "json_mode_preamble_text" not in (message_without_model_text.provider_specific_fields or {})

    model_preamble: Final = "Let me calculate the usable items. "
    result_with_model_text: Final = AnthropicConfig().transform_parsed_response(
        completion_response={**body, "content": [{"type": "text", "text": model_preamble}, *body["content"]]},
        raw_response=httpx.Response(200, headers={}),
        model_response=litellm.ModelResponse(),
        json_mode=True,
        prefix_prompt="Prefill from caller: ",
    )

    message_with_model_text: Final = result_with_model_text.choices[0].message
    assert message_with_model_text.content == '{"answer": "Hello"}'
    assert message_with_model_text.provider_specific_fields["json_mode_preamble_text"] == model_preamble


def test_json_mode_preamble_preserves_refusal_provider_fields():
    preamble: Final = "Let me explain the result. "
    stop_details: Final = ANTHROPIC_DOCS_REFUSAL_MESSAGE["stop_details"]
    body: Final = _json_mode_message_body("refusal", stop_details)
    result: Final = _transform_json_mode_body(
        {**body, "content": [{"type": "text", "text": preamble}, *body["content"]]}
    )

    message: Final = result.choices[0].message
    assert message.content == '{"answer": "Hello"}'
    assert message.provider_specific_fields == {
        "stop_reason": "refusal",
        "stop_details": stop_details,
        "json_mode_preamble_text": preamble,
    }
    assert message.refusal == stop_details["explanation"]


def test_json_mode_text_without_tool_call_is_unchanged():
    body: Final = _json_mode_message_body("tool_use", None)
    result: Final = _transform_json_mode_body({**body, "content": [{"type": "text", "text": "A plain response."}]})

    message: Final = result.choices[0].message
    assert message.content == "A plain response."
    assert message.tool_calls is None
    assert "json_mode_preamble_text" not in (message.provider_specific_fields or {})


def test_json_mode_with_a_real_tool_keeps_mixed_response_behavior():
    preamble: Final = "I will look up the details. "
    body: Final = _json_mode_message_body("tool_use", None)
    user_tool_call: Final = {
        "type": "tool_use",
        "id": "toolu_user",
        "name": "get_weather",
        "input": {"location": "San Francisco"},
    }
    result: Final = _transform_json_mode_body(
        {**body, "content": [{"type": "text", "text": preamble}, *body["content"], user_tool_call]}
    )

    message: Final = result.choices[0].message
    assert message.content == f'{preamble}{{"answer": "Hello"}}'
    assert message.tool_calls is not None
    assert len(message.tool_calls) == 1
    assert message.tool_calls[0].function.name == "get_weather"
    assert message.tool_calls[0].function.arguments == '{"location": "San Francisco"}'
    assert "json_mode_preamble_text" not in (message.provider_specific_fields or {})


def test_non_dict_upstream_body_still_transforms_without_refusal_fields() -> None:
    result = AnthropicConfig().transform_parsed_response(
        completion_response=MagicMock(),
        raw_response=httpx.Response(200, headers={}),
        model_response=litellm.ModelResponse(),
        json_mode=False,
        prefix_prompt=None,
    )
    provider_specific_fields = result.choices[0].message.provider_specific_fields or {}
    assert "stop_details" not in provider_specific_fields


def _two_function_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {"name": f"tool_{i}", "description": f"Tool {i}", "parameters": {"type": "object"}},
        }
        for i in range(2)
    ]


@pytest.mark.parametrize(
    "control, expected_control",
    [
        (None, {"type": "ephemeral"}),
        ({"type": "ephemeral", "ttl": "1h"}, {"type": "ephemeral", "ttl": "1h"}),
    ],
)
def test_transform_request_tool_config_point_marks_last_tool_and_drops_the_key(control, expected_control):
    """LIT-9880: a tool_config injection point used to be spread into the Anthropic body, which
    Anthropic rejected with 400 Extra inputs are not permitted."""
    tools = _two_function_tools()
    tools_before = copy.deepcopy(tools)
    point = {"location": "tool_config", **({"control": control} if control is not None else {})}
    litellm_params = {"metadata": {}, "model_info": {"id": "deployment-1"}}

    data = _make_transform_request(
        optional_params={"tools": tools, "cache_control_injection_points": [point]},
        litellm_params=litellm_params,
    )

    assert "cache_control_injection_points" not in data
    assert data["tools"][-1]["cache_control"] == expected_control
    assert "cache_control" not in data["tools"][0]
    assert tools == tools_before
    assert litellm_params["metadata"]["litellm_gateway_injected_cache"] == "deployment-1"


def test_transform_request_tool_config_point_keeps_the_clients_tool_marker():
    tools = _two_function_tools()
    tools[0]["cache_control"] = {"type": "ephemeral"}

    data = _make_transform_request(
        optional_params={"tools": tools, "cache_control_injection_points": [{"location": "tool_config"}]},
        litellm_params={},
    )

    assert "cache_control_injection_points" not in data
    assert data["tools"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in data["tools"][1]


def test_transform_request_tool_config_point_skips_tool_search_tools():
    tool_search_type = next(iter(ANTHROPIC_TOOL_SEARCH_TOOL_TYPES))
    tools = [*_two_function_tools(), {"type": tool_search_type, "name": "tool_search"}]

    data = _make_transform_request(
        optional_params={"tools": tools, "cache_control_injection_points": [{"location": "tool_config"}]},
        litellm_params={},
    )

    assert data["tools"][1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in data["tools"][2]
    assert "cache_control" not in data["tools"][0]


def test_transform_request_tool_config_point_without_tools_drops_the_key():
    litellm_params = {"metadata": {}}

    data = _make_transform_request(
        optional_params={"cache_control_injection_points": [{"location": "tool_config"}]},
        litellm_params=litellm_params,
    )

    assert "cache_control_injection_points" not in data
    assert "tools" not in data
    assert litellm_params["metadata"] == {}


_WHITE_PIXEL_DATA_URL: Final = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)


def _toolset_member_reply(toolset_name: str) -> httpx.Response:
    return httpx.Response(
        200,
        json=_anthropic_message_body(
            [{"type": "tool_use", "id": "toolu_shot", "name": "screenshot", "toolset_name": toolset_name, "input": {}}],
            "tool_use",
        ),
    )


def _replayed_tool_call(tool_call: object, carries_provider_fields: bool) -> dict[str, object]:
    plain: Final = {
        "id": tool_call.id,
        "type": "function",
        "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments},
    }
    if not carries_provider_fields:
        return plain
    return {**plain, "provider_specific_fields": tool_call.provider_specific_fields}


@pytest.mark.parametrize("carries_provider_fields", [True, False], ids=["replayed_as_returned", "replayed_plain"])
@pytest.mark.parametrize(
    "toolset_type, toolset_name",
    [("computer_toolset_20260801", "computer"), ("browser_toolset_20260801", "browser")],
)
def test_claude_toolset_agent_loop_runs_two_turns_on_chat_completions(
    respx_mock: respx.MockRouter, toolset_type: str, toolset_name: str, carries_provider_fields: bool
):
    """Anthropic requires the replayed tool_use and its tool_result to carry the same toolset_name
    (platform.claude.com computer-use-tool, read 2026-10-28)."""
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_toolset_member_reply(toolset_name)
    )
    tools: Final = [{"type": toolset_type}]
    user_turn: Final = {"role": "user", "content": "Take a screenshot first."}

    first: Final = litellm.completion(
        model="anthropic/claude-sonnet-5-5", api_key="mock_api_key", messages=[user_turn], tools=tools
    )

    first_request: Final = route.calls.last.request
    assert json.loads(first_request.content)["tools"] == [{"type": toolset_type}]
    assert "computer-use" not in first_request.headers.get("anthropic-beta", "")
    tool_call: Final = first.choices[0].message.tool_calls[0]
    assert (tool_call.function.name, tool_call.provider_specific_fields) == (
        "screenshot",
        {"toolset_name": toolset_name},
    )

    litellm.completion(
        model="anthropic/claude-sonnet-5-5",
        api_key="mock_api_key",
        tools=tools,
        messages=[
            user_turn,
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [_replayed_tool_call(tool_call, carries_provider_fields)],
            },
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": [{"type": "image_url", "image_url": {"url": _WHITE_PIXEL_DATA_URL}}],
            },
        ],
    )

    replayed_messages: Final = json.loads(route.calls.last.request.content)["messages"]
    tool_use: Final = replayed_messages[1]["content"][0]
    tool_result: Final = replayed_messages[2]["content"][0]
    replayed_toolset_name: Final = toolset_name if carries_provider_fields else None
    assert tool_use == {
        "type": "tool_use",
        "id": "toolu_shot",
        "name": "screenshot",
        "input": {},
        **({"toolset_name": replayed_toolset_name} if carries_provider_fields else {}),
    }
    assert (tool_result["type"], tool_result["tool_use_id"], tool_result.get("toolset_name")) == (
        "tool_result",
        "toolu_shot",
        replayed_toolset_name,
    )
    assert tool_result["content"][0]["type"] == "image"


def test_plain_tool_calls_beside_a_toolset_replay_without_a_toolset_name(respx_mock: respx.MockRouter):
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_toolset_member_reply("computer")
    )
    lookup_tool: Final = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}

    litellm.completion(
        model="anthropic/claude-sonnet-5-5",
        api_key="mock_api_key",
        tools=[{"type": "computer_toolset_20260801"}, lookup_tool],
        messages=[
            {"role": "user", "content": "Look it up, then take a screenshot."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "toolu_lookup", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
                    {"id": "toolu_shot", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "toolu_lookup", "content": "found"},
            {"role": "tool", "tool_call_id": "toolu_shot", "content": "done"},
        ],
    )

    sent_messages: Final = json.loads(route.calls.last.request.content)["messages"]
    toolset_name_by_block_id: Final = {
        block.get("id", block.get("tool_use_id")): block.get("toolset_name")
        for message in sent_messages[1:]
        for block in message["content"]
    }
    assert toolset_name_by_block_id == {"toolu_lookup": None, "toolu_shot": None}


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "code_interpreter", "container": {"type": "auto"}},
        {"type": "file_search", "vector_store_ids": ["vs_1"]},
        {"type": "image_generation"},
        {"type": "web_search"},
        {"type": "web_search_preview"},
    ],
    ids=lambda tool: tool["type"],
)
def test_tool_type_claude_cannot_express_answers_400_naming_it_or_drops_under_drop_params(
    respx_mock: respx.MockRouter, tool: dict[str, object]
):
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=_toolset_member_reply("computer")
    )
    lookup_tool: Final = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    request: Final = {
        "model": "anthropic/claude-sonnet-5-5",
        "api_key": "mock_api_key",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [tool, lookup_tool],
    }

    with pytest.raises(litellm.exceptions.BadRequestError) as rejected:
        litellm.completion(**request)

    assert rejected.value.status_code == 400
    assert f"`{tool['type']}` tool type, since LiteLLM does not map it to a Claude tool" in str(rejected.value)
    assert "`litellm.drop_params=True`" in str(rejected.value)
    assert route.call_count == 0

    litellm.completion(**request, drop_params=True)

    assert [sent_tool["name"] for sent_tool in json.loads(route.calls.last.request.content)["tools"]] == ["lookup"]


@pytest.mark.parametrize(
    "member",
    [{"type": "made_up_tool_v1"}, {"type": "made_up_tool_v1", "name": "made_up"}],
    ids=["nameless", "named"],
)
def test_namespace_member_claude_cannot_express_answers_400_naming_it_or_drops_under_drop_params(
    respx_mock: respx.MockRouter, member: dict[str, object]
):
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=_anthropic_message_body([{"type": "text", "text": "ok"}], "end_turn"))
    )
    lookup_member: Final = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
    request: Final = {
        "model": "anthropic/claude-sonnet-5-5",
        "api_key": "mock_api_key",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "namespace", "name": "ns", "tools": [member, lookup_member]}],
    }

    with pytest.raises(litellm.exceptions.BadRequestError) as rejected:
        litellm.completion(**request)

    assert rejected.value.status_code == 400
    assert "`made_up_tool_v1` tool type, since LiteLLM does not map it to a Claude tool" in str(rejected.value)
    assert route.call_count == 0

    litellm.completion(**request, drop_params=True)

    assert [sent_tool["name"] for sent_tool in json.loads(route.calls.last.request.content)["tools"]] == ["lookup"]


@pytest.mark.parametrize("toolset_type", ["computer_toolset_20260801", "browser_toolset_20260801"])
def test_toolset_inside_a_namespace_reaches_anthropic_as_sent(respx_mock: respx.MockRouter, toolset_type: str):
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=_anthropic_message_body([{"type": "text", "text": "ok"}], "end_turn"))
    )
    lookup_member: Final = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}

    litellm.completion(
        model="anthropic/claude-sonnet-5-5",
        api_key="mock_api_key",
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "namespace", "name": "ns", "tools": [{"type": toolset_type}, lookup_member]}],
    )

    sent_tools: Final = json.loads(route.calls.last.request.content)["tools"]
    assert [sent_tool.get("name", sent_tool["type"]) for sent_tool in sent_tools] == [toolset_type, "lookup"]


@pytest.mark.parametrize(
    "tool, message",
    [
        (
            {
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object"}},
                "defer_loading": "yes",
            },
            "defer_loading must be a boolean",
        ),
        (
            {
                "type": "function",
                "function": {"name": "lookup", "parameters": {"type": "object"}, "allowed_callers": "direct"},
            },
            "allowed_callers must be a list of strings",
        ),
        ({"type": "advisor_20260301"}, "Advisor tool must have a valid model"),
    ],
    ids=["defer_loading", "allowed_callers", "advisor_model"],
)
def test_malformed_tool_answers_400_without_calling_anthropic(
    respx_mock: respx.MockRouter, tool: dict[str, object], message: str
):
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=_anthropic_message_body([{"type": "text", "text": "ok"}], "end_turn"))
    )

    with pytest.raises(litellm.exceptions.BadRequestError, match=message) as rejected:
        litellm.completion(
            model="anthropic/claude-sonnet-5-5",
            api_key="mock_api_key",
            messages=[{"role": "user", "content": "hi"}],
            tools=[tool],
        )

    assert rejected.value.status_code == 400
    assert route.call_count == 0


def test_anthropic_shaped_tool_without_a_type_reaches_anthropic_as_sent(respx_mock: respx.MockRouter):
    route: Final = respx_mock.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, json=_anthropic_message_body([{"type": "text", "text": "ok"}], "end_turn"))
    )
    lookup_tool: Final = {
        "name": "lookup",
        "description": "Look a word up.",
        "input_schema": {"type": "object", "properties": {"word": {"type": "string"}}},
    }

    litellm.completion(
        model="anthropic/claude-sonnet-5-5",
        api_key="mock_api_key",
        messages=[{"role": "user", "content": "Look up 'toolset'."}],
        tools=[lookup_tool],
    )

    assert json.loads(route.calls.last.request.content)["tools"] == [lookup_tool]


CLEAR_THINKING_EDIT: Final = {"type": "clear_thinking_20251015", "keep": "all"}
CLEAR_TOOL_USES_EDIT: Final = {"type": "clear_tool_uses_20250919"}


def _edits_for(keeps_thinking: bool) -> list[dict[str, str]]:
    return [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT] if keeps_thinking else [CLEAR_TOOL_USES_EDIT]


@pytest.mark.parametrize(
    ("model", "params", "keeps_thinking"),
    [
        pytest.param(
            "claude-haiku-4-5",
            {"thinking": {"type": "adaptive"}, "max_tokens": 1000},
            False,
            id="adaptive-unfit-dropped",
        ),
        pytest.param(
            "claude-haiku-4-5", {"thinking": {"type": "adaptive"}, "max_tokens": 8192}, True, id="adaptive-translated"
        ),
        pytest.param("claude-sonnet-4-5", {"reasoning_effort": "none"}, False, id="reasoning-effort-none"),
        pytest.param(
            "claude-sonnet-4-5", {"reasoning_effort": {"effort": "none"}}, False, id="reasoning-effort-dict-none"
        ),
        pytest.param("claude-sonnet-4-5", {"reasoning_effort": "high"}, True, id="reasoning-effort-high"),
    ],
)
@pytest.mark.parametrize("context_management_first", [True, False])
def test_map_openai_params_drops_clear_thinking_edit_exactly_when_thinking_is(
    model: str, params: dict[str, object], keeps_thinking: bool, context_management_first: bool
) -> None:
    context_management: Final = {"context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]}}
    rest: Final = {"max_tokens": 8192, **params}
    result: Final = AnthropicConfig().map_openai_params(
        non_default_params={**context_management, **rest}
        if context_management_first
        else {**rest, **context_management},
        optional_params={},
        model=model,
        drop_params=True,
    )

    assert ("thinking" in result) is keeps_thinking
    assert result["context_management"] == {"edits": _edits_for(keeps_thinking)}


@pytest.mark.parametrize(
    ("params", "keeps_edit"),
    [
        pytest.param({"thinking": {"type": "adaptive"}, "max_tokens": 1000}, False, id="litellm-drops-unfit-thinking"),
        pytest.param({"reasoning_effort": "none"}, True, id="client-reasoning-effort-none"),
        pytest.param({"reasoning_effort": {"effort": "none"}}, True, id="client-reasoning-effort-dict-none"),
        pytest.param(
            {"thinking": {"type": "enabled", "budget_tokens": 2048}, "reasoning_effort": "none"},
            False,
            id="effort-none-overrides-enabled-thinking",
        ),
        pytest.param(
            {"thinking": {"type": "adaptive"}, "reasoning_effort": "none"},
            False,
            id="effort-none-overrides-adaptive-thinking",
        ),
    ],
)
def test_map_openai_params_without_drop_params_keeps_the_edit_when_the_client_turned_thinking_off(
    params: dict[str, object], keeps_edit: bool
) -> None:
    result: Final = AnthropicConfig().map_openai_params(
        non_default_params={
            "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]},
            "max_tokens": 8192,
            **params,
        },
        optional_params={},
        model="claude-haiku-4-5",
        drop_params=False,
    )

    assert "thinking" not in result
    assert result["context_management"] == {"edits": _edits_for(keeps_edit)}


@pytest.mark.parametrize(
    ("model", "reasoning_effort"),
    [
        pytest.param("claude-fable-5", "none", id="always-on-model"),
        pytest.param("claude-sonnet-4-5", {"summary": "concise"}, id="effort-less-dict"),
    ],
)
def test_map_openai_params_keeps_clear_thinking_edit_when_thinking_was_not_dropped(
    model: str, reasoning_effort: str | dict[str, str]
) -> None:
    result: Final = AnthropicConfig().map_openai_params(
        non_default_params={
            "context_management": {"edits": [CLEAR_THINKING_EDIT]},
            "max_tokens": 8192,
            "reasoning_effort": reasoning_effort,
        },
        optional_params={},
        model=model,
        drop_params=True,
    )

    assert result["context_management"] == {"edits": [CLEAR_THINKING_EDIT]}


@pytest.mark.parametrize(
    ("thinking", "drop_params", "keeps_edit"),
    [
        pytest.param(None, True, False, id="reasoning-effort-none-with-drop-params"),
        pytest.param(None, False, True, id="reasoning-effort-none-without-drop-params"),
        pytest.param({"type": "disabled"}, True, True, id="caller-disabled-thinking-left-to-transform-request"),
    ],
)
def test_map_openai_params_drops_clear_thinking_edit_for_reasoning_effort_none_only_with_drop_params(
    thinking: dict[str, str] | None, drop_params: bool, keeps_edit: bool
) -> None:
    thinking_or_effort: Final = {"reasoning_effort": "none"} if thinking is None else {"thinking": thinking}
    result: Final = AnthropicConfig().map_openai_params(
        non_default_params={
            "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]},
            "max_tokens": 8192,
            **thinking_or_effort,
        },
        optional_params={},
        model="claude-sonnet-5",
        drop_params=drop_params,
    )

    assert result["thinking"] == {"type": "disabled"}
    assert result["context_management"] == {"edits": _edits_for(keeps_edit)}


@pytest.mark.parametrize(
    ("model", "modify_params", "keeps_thinking", "keeps_edit"),
    [
        pytest.param("claude-sonnet-4-5", True, False, False, id="dropped"),
        pytest.param("claude-sonnet-4-5", False, True, True, id="modify-params-off"),
        pytest.param("claude-fable-5", True, False, True, id="always-on-keeps-edit"),
    ],
)
def test_transform_request_drops_clear_thinking_edit_with_thinking_for_tool_turn_without_thinking_blocks(
    monkeypatch: pytest.MonkeyPatch, model: str, modify_params: bool, keeps_thinking: bool, keeps_edit: bool
) -> None:
    monkeypatch.setattr(litellm, "modify_params", modify_params)
    result: Final = AnthropicConfig().transform_request(
        model=model,
        messages=[
            {"role": "user", "content": "Look it up"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "found"},
        ],
        optional_params={
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]},
        },
        litellm_params={},
        headers={},
    )

    assert ("thinking" in result) is keeps_thinking
    assert result["context_management"] == {"edits": _edits_for(keeps_edit)}


@pytest.mark.parametrize("drop_params", [True, False])
def test_map_openai_params_drops_clear_thinking_edit_when_reasoning_effort_none_maps_to_between_tools(
    drop_params: bool,
) -> None:
    result: Final = AnthropicConfig().map_openai_params(
        non_default_params={
            "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]},
            "max_tokens": 8192,
            "reasoning_effort": "none",
        },
        optional_params={},
        model="claude-sonnet-5-5",
        drop_params=drop_params,
    )

    assert result["thinking"] == {"type": "between_tools"}
    assert result["context_management"] == {"edits": _edits_for(not drop_params)}


@pytest.mark.parametrize(
    ("model", "drop_params", "thinking", "keeps_edit"),
    [
        pytest.param(
            "claude-sonnet-5-5", True, {"type": "between_tools"}, False, id="disabled-mapped-to-between-tools"
        ),
        pytest.param(
            "claude-sonnet-5-5",
            False,
            {"type": "between_tools"},
            True,
            id="disabled-mapped-to-between-tools-without-drop-params",
        ),
        pytest.param("claude-fable-5", True, None, True, id="disabled-dropped-on-always-on-model"),
        pytest.param("claude-haiku-4-5", True, {"type": "disabled"}, False, id="client-disabled-thinking"),
        pytest.param(
            "claude-haiku-4-5", False, {"type": "disabled"}, True, id="client-disabled-thinking-without-drop-params"
        ),
    ],
)
def test_transform_request_drops_clear_thinking_edit_for_disabled_thinking_only_with_drop_params(
    model: str, drop_params: bool, thinking: dict[str, str] | None, keeps_edit: bool
) -> None:
    result: Final = AnthropicConfig().transform_request(
        model=model,
        messages=[{"role": "user", "content": "Hi"}],
        optional_params={
            "max_tokens": 8192,
            "thinking": {"type": "disabled"},
            "context_management": {"edits": [CLEAR_THINKING_EDIT, CLEAR_TOOL_USES_EDIT]},
        },
        litellm_params={"drop_params": drop_params},
        headers={},
    )

    assert result.get("thinking") == thinking
    assert result["context_management"] == {"edits": _edits_for(keeps_edit)}


def test_a_renamed_tool_leaves_tool_results_without_tool_references_as_claude_sent_them():
    errored_search: Final = {
        "type": "tool_search_tool_result",
        "tool_use_id": "srvtoolu_01Search",
        "content": {"type": "tool_search_tool_result_error", "error_code": "unavailable"},
    }
    results: Final = [_CODE_EXECUTION_BLOCKS[1], errored_search]
    message: Final = _parsed_assistant_message(
        [
            *_CODE_EXECUTION_BLOCKS,
            _tool_search_turn([], _WEATHER_TOOL_USE)[0],
            errored_search,
            {**_WEATHER_TOOL_USE, "name": "weather_get"},
        ],
        "tool_use",
        {"weather_get": "weather.get"},
    )
    config: Final = AnthropicConfig()

    request: Final = config.transform_request(
        model="claude-opus-5-5",
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            message.model_dump(),
            {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"},
        ],
        optional_params=config.map_openai_params(
            non_default_params={
                "tools": [
                    {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
                    _function_tool("weather.get"),
                ]
            },
            optional_params={},
            model="claude-opus-5-5",
            drop_params=False,
        ),
        litellm_params={},
        headers={},
    )

    assert message.provider_specific_fields["tool_results"] == results
    assert message.tool_calls[-1].function.name == "weather.get"
    sent: Final = request["messages"][1]["content"]
    assert [block for block in sent if block["type"].endswith("_tool_result")] == results
    assert [block["name"] for block in sent if block["type"] == "tool_use"] == ["weather_get"]


@pytest.mark.parametrize(
    ("last_block", "stop_reason"),
    [
        pytest.param(dict(_PARIS_ANSWER), "end_turn", id="search_then_answer"),
        pytest.param({**_WEATHER_TOOL_USE, "name": "weather_get"}, "tool_use", id="search_then_tool"),
    ],
)
def test_a_renamed_tool_keeps_the_replayed_search_that_loaded_it(last_block: dict[str, object], stop_reason: str):
    search_turn: Final = _tool_search_turn(["weather_get"], last_block)
    message: Final = _parsed_assistant_message(search_turn, stop_reason, {"weather_get": "weather.get"})
    answers: Final = (
        [{"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C"}] if stop_reason == "tool_use" else []
    )
    config: Final = AnthropicConfig()

    request: Final = config.transform_request(
        model="claude-opus-5-5",
        messages=[
            {"role": "user", "content": "What is the weather in Paris?"},
            message.model_dump(),
            *answers,
            {"role": "user", "content": "And in Osaka?"},
        ],
        optional_params=config.map_openai_params(
            non_default_params={
                "tools": [
                    {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"},
                    _function_tool("weather.get"),
                ]
            },
            optional_params={},
            model="claude-opus-5-5",
            drop_params=False,
        ),
        litellm_params={},
        headers={},
    )

    sent: Final = request["messages"][1]["content"]
    assert [block for block in sent if block["type"] == "tool_search_tool_result"] == [search_turn[1]]
    assert [block["id"] for block in sent if block["type"] == "server_tool_use"] == ["srvtoolu_01Search"]


def _parsed_tool_search_fields(
    content: list[dict[str, object]], tool_name_reverse_map: dict[str, str]
) -> tuple[object, list[str]]:
    message: Final = _parsed_assistant_message(content, "tool_use", tool_name_reverse_map)
    return message.provider_specific_fields["tool_results"], [call.function.name for call in message.tool_calls]


def _streamed_tool_search_fields(
    content: list[dict[str, object]], tool_name_reverse_map: dict[str, str]
) -> tuple[object, list[str]]:
    iterator: Final = ModelResponseIterator(None, sync_stream=True, tool_name_reverse_map=tool_name_reverse_map)
    events: Final = chain.from_iterable(
        (
            {"type": "content_block_start", "index": index, "content_block": block},
            {"type": "content_block_stop", "index": index},
        )
        for index, block in enumerate(content)
    )
    deltas: Final = [iterator.chunk_parser(event).choices[0].delta for event in events]
    fields: Final = [delta.provider_specific_fields for delta in deltas if delta.provider_specific_fields]
    calls: Final = chain.from_iterable(delta.tool_calls or () for delta in deltas)
    return fields[-1]["tool_results"], [call.function.name for call in calls]


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_a_renamed_tool_search_result_keeps_claudes_names_so_an_older_proxy_accepts_the_replay(stream: bool):
    search_turn: Final = _tool_search_turn(["weather_get"], {**_WEATHER_TOOL_USE, "name": "weather_get", "input": {}})
    reverse_map: Final = {"weather_get": "weather.get"}

    tool_results, tool_names = (
        _streamed_tool_search_fields(search_turn, reverse_map)
        if stream
        else _parsed_tool_search_fields(search_turn, reverse_map)
    )

    assert tool_results == [search_turn[1]]
    assert tool_names == ["weather.get"]


_INPUT_TRANSFORMATIONS: Final = [{"type": "thinking_block_binding", "count": 2}]


def _input_transformations_response() -> AnthropicMessagesResponse:
    return AnthropicMessagesResponse(
        id="msg_input_transformations",
        type="message",
        role="assistant",
        model="claude-sonnet-4-6",
        content=[{"type": "text", "text": "ok"}],
        stop_reason="end_turn",
        stop_sequence=None,
        usage={"input_tokens": 12, "output_tokens": 3},
        input_transformations=_INPUT_TRANSFORMATIONS,
    )


def test_chat_response_surfaces_input_transformations_in_provider_specific_fields() -> None:
    result: Final = AnthropicConfig().transform_response(
        model="claude-sonnet-4-6",
        raw_response=httpx.Response(200, json=_input_transformations_response()),
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert result.choices[0].message.provider_specific_fields["input_transformations"] == _INPUT_TRANSFORMATIONS


def test_chat_response_without_input_transformations_adds_no_key() -> None:
    completion_response: Final = {
        key: value for key, value in _input_transformations_response().items() if key != "input_transformations"
    }
    result: Final = AnthropicConfig().transform_response(
        model="claude-sonnet-4-6",
        raw_response=httpx.Response(200, json=completion_response),
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
    )

    assert "input_transformations" not in result.choices[0].message.provider_specific_fields


def test_json_mode_chat_response_keeps_input_transformations() -> None:
    completion_response: Final = {
        **_input_transformations_response(),
        "content": [
            {"type": "tool_use", "id": "toolu_json", "name": RESPONSE_FORMAT_TOOL_NAME, "input": {"answer": 42}}
        ],
        "stop_reason": "tool_use",
    }
    result: Final = AnthropicConfig().transform_response(
        model="claude-sonnet-4-6",
        raw_response=httpx.Response(200, json=completion_response),
        model_response=ModelResponse(),
        logging_obj=MagicMock(),
        request_data={},
        messages=[{"role": "user", "content": "hi"}],
        optional_params={},
        litellm_params={},
        encoding=None,
        json_mode=True,
    )

    assert json.loads(result.choices[0].message.content) == {"answer": 42}
    assert result.choices[0].message.provider_specific_fields["input_transformations"] == _INPUT_TRANSFORMATIONS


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
_ROUTES_WITHOUT_THE_MCP_CONNECTOR: Final = (
    pytest.param(AmazonAnthropicClaudeConfig, "bedrock", id="bedrock_invoke"),
    pytest.param(VertexAIAnthropicConfig, "vertex_ai", id="vertex_ai"),
)


@pytest.mark.parametrize("config_class", [AnthropicConfig, AzureAnthropicConfig, BedrockClaudePlatformConfig])
def test_routes_with_the_mcp_connector_send_a_hosted_mcp_tool_as_an_mcp_server(monkeypatch, config_class):
    monkeypatch.setattr(litellm, "drop_params", False)
    mapped: Final = config_class().map_openai_params(
        non_default_params={"tools": [_WEATHER_FUNCTION_TOOL, _HOSTED_MCP_TOOL]},
        optional_params={},
        model="claude-haiku-5-5",
        drop_params=False,
    )
    assert [server["url"] for server in mapped["mcp_servers"]] == [_HOSTED_MCP_TOOL["server_url"]]
    assert [tool["name"] for tool in mapped["tools"]] == ["get_weather"]


_MCP_CONNECTOR_CHAT_ROUTES: Final = (
    pytest.param(
        "anthropic/claude-haiku-4-5",
        "https://api.anthropic.com",
        "https://api.anthropic.com/v1/messages",
        id="anthropic",
    ),
    pytest.param(
        "azure_ai/claude-haiku-4-5",
        "https://example.services.ai.azure.com/anthropic",
        "https://example.services.ai.azure.com/anthropic/v1/messages",
        id="azure_ai",
    ),
)


def _sent_mcp_request(
    respx_mock: respx.MockRouter,
    model: str,
    api_base: str,
    url: str,
    headers: dict[str, str],
    allowed_tools: object = ("read_wiki_structure",),
    **params: object,
) -> tuple[list[str], dict[str, object]]:
    route: Final = respx_mock.post(url).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_mcp",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "Overview"}],
                "model": "claude-haiku-4-5",
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 2},
            },
        )
    )
    litellm.completion(
        model=model,
        api_base=api_base,
        api_key="mock_api_key",
        headers=headers,
        messages=[{"role": "user", "content": "List the wiki topics"}],
        tools=[
            _WEATHER_FUNCTION_TOOL,
            {
                **_HOSTED_MCP_TOOL,
                "allowed_tools": list(allowed_tools) if isinstance(allowed_tools, tuple) else allowed_tools,
            },
        ],
        **params,
    )
    request: Final = route.calls.last.request
    return request.headers["anthropic-beta"].split(","), json.loads(request.content)


@pytest.mark.usefixtures("local_beta_headers_config")
@pytest.mark.parametrize("mcp_beta", ["mcp-client-2026-11-21", "mcp-client-2026-09-15"])
@pytest.mark.parametrize(("model", "api_base", "url"), _MCP_CONNECTOR_CHAT_ROUTES)
def test_completion_sends_the_caller_mcp_client_beta_alone_with_a_toolset_per_server(
    respx_mock: respx.MockRouter, model: str, api_base: str, url: str, mcp_beta: str
):
    betas, body = _sent_mcp_request(respx_mock, model, api_base, url, {"anthropic-beta": mcp_beta})

    assert betas == [mcp_beta]
    assert body["mcp_servers"] == [{"type": "url", "url": _HOSTED_MCP_TOOL["server_url"], "name": "deepwiki"}]
    assert body["tools"][1:] == [
        {
            "type": "mcp_toolset",
            "mcp_server_name": "deepwiki",
            "default_config": {"enabled": False},
            "configs": {"read_wiki_structure": {"enabled": True}},
        }
    ]


@pytest.mark.usefixtures("local_beta_headers_config")
def test_completion_keeps_the_legacy_mcp_beta_and_shape_when_the_caller_mcp_client_beta_is_not_forwarded(
    respx_mock: respx.MockRouter,
):
    betas, body = _sent_mcp_request(
        respx_mock,
        "anthropic/claude-haiku-4-5",
        "https://api.anthropic.com",
        "https://api.anthropic.com/v1/messages",
        {"anthropic-beta": "mcp-client-not-in-the-allowlist"},
    )

    assert betas == ["mcp-client-2025-04-04"]
    assert body["mcp_servers"] == [
        {
            "type": "url",
            "url": _HOSTED_MCP_TOOL["server_url"],
            "name": "deepwiki",
            "tool_configuration": {"allowed_tools": ["read_wiki_structure"]},
        }
    ]
    assert [tool["name"] for tool in body["tools"]] == ["get_weather"]


@pytest.mark.usefixtures("local_beta_headers_config")
@pytest.mark.parametrize(("model", "api_base", "url"), _MCP_CONNECTOR_CHAT_ROUTES)
def test_completion_without_a_caller_mcp_client_beta_keeps_the_tool_configuration_shape(
    respx_mock: respx.MockRouter, model: str, api_base: str, url: str
):
    betas, body = _sent_mcp_request(respx_mock, model, api_base, url, {})

    assert betas == ["mcp-client-2025-04-04"]
    assert body["mcp_servers"] == [
        {
            "type": "url",
            "url": _HOSTED_MCP_TOOL["server_url"],
            "name": "deepwiki",
            "tool_configuration": {"allowed_tools": ["read_wiki_structure"]},
        }
    ]
    assert [tool["name"] for tool in body["tools"]] == ["get_weather"]


@pytest.mark.usefixtures("local_beta_headers_config")
@pytest.mark.parametrize(
    "allowed_tools",
    [{"tool_names": ["read_wiki_structure"], "read_only": True}, "read_wiki_structure", [1]],
)
def test_completion_never_widens_an_mcp_allowlist_it_cannot_translate_into_a_toolset(
    respx_mock: respx.MockRouter, allowed_tools: object
):
    _, body = _sent_mcp_request(
        respx_mock,
        "anthropic/claude-haiku-4-5",
        "https://api.anthropic.com",
        "https://api.anthropic.com/v1/messages",
        {"anthropic-beta": "mcp-client-2026-11-21"},
        allowed_tools,
    )

    assert body["mcp_servers"][0]["tool_configuration"] == {"allowed_tools": allowed_tools}
    assert [tool.get("type") for tool in body["tools"]].count("mcp_toolset") == 0


@pytest.mark.usefixtures("local_beta_headers_config")
@pytest.mark.parametrize("enabled", ["no", 0])
def test_completion_never_enables_an_mcp_server_whose_enabled_flag_it_cannot_translate_into_a_toolset(
    respx_mock: respx.MockRouter, enabled: object
):
    server: Final = {
        "type": "url",
        "url": "https://mcp.example.com/mcp",
        "name": "switched_off",
        "tool_configuration": {"enabled": enabled},
    }
    _, body = _sent_mcp_request(
        respx_mock,
        "anthropic/claude-haiku-4-5",
        "https://api.anthropic.com",
        "https://api.anthropic.com/v1/messages",
        {"anthropic-beta": "mcp-client-2026-11-21"},
        mcp_servers=[server],
    )

    assert server in body["mcp_servers"]
    assert [tool.get("type") for tool in body["tools"]].count("mcp_toolset") == 0


@pytest.mark.usefixtures("local_beta_headers_config")
@pytest.mark.parametrize("headers", [{}, {"anthropic-beta": "mcp-client-2026-11-21"}])
def test_completion_forwards_mcp_servers_it_cannot_read_for_the_provider_to_reject(
    respx_mock: respx.MockRouter, headers: dict[str, str]
):
    _, body = _sent_mcp_request(
        respx_mock,
        "anthropic/claude-haiku-4-5",
        "https://api.anthropic.com",
        "https://api.anthropic.com/v1/messages",
        headers,
        mcp_servers=["oops"],
    )

    assert "oops" in body["mcp_servers"]


@pytest.mark.parametrize(("config_class", "route"), _ROUTES_WITHOUT_THE_MCP_CONNECTOR)
def test_claude_routes_without_the_mcp_connector_send_mcp_servers_as_given_under_a_newer_mcp_client_beta(
    config_class, route
):
    server: Final = {
        "type": "url",
        "url": "https://mcp.example.com/mcp",
        "name": "wiki",
        "tool_configuration": {"allowed_tools": ["read_wiki_structure"]},
    }
    body: Final = config_class().transform_request(
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "List the wiki topics"}],
        optional_params={"mcp_servers": [dict(server)], "max_tokens": 10},
        litellm_params={},
        headers={"anthropic-beta": "mcp-client-2026-11-21"},
    )

    assert body["mcp_servers"] == [server], route
    assert body.get("tools") is None, route


@pytest.mark.parametrize(("config_class", "route"), _ROUTES_WITHOUT_THE_MCP_CONNECTOR)
def test_a_hosted_mcp_tool_answers_400_on_claude_routes_without_the_mcp_connector(monkeypatch, config_class, route):
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.utils.UnsupportedParamsError) as raised:
        config_class().map_openai_params(
            non_default_params={"tools": [_WEATHER_FUNCTION_TOOL, _HOSTED_MCP_TOOL]},
            optional_params={},
            model="claude-haiku-5-5",
            drop_params=False,
        )
    assert raised.value.status_code == 400
    assert f"claude-haiku-5-5 on {route} " in str(raised.value)
    assert "`deepwiki`" in str(raised.value)


@pytest.mark.parametrize(("config_class", "route"), _ROUTES_WITHOUT_THE_MCP_CONNECTOR)
def test_claude_routes_without_the_mcp_connector_drop_a_hosted_mcp_tool_under_drop_params(
    monkeypatch, caplog, config_class, route
):
    monkeypatch.setattr(litellm, "drop_params", False)
    with caplog.at_level("WARNING"):
        mapped: Final = config_class().map_openai_params(
            non_default_params={"tools": [_HOSTED_MCP_TOOL, _WEATHER_FUNCTION_TOOL]},
            optional_params={},
            model="claude-haiku-5-5",
            drop_params=True,
        )
    assert [tool["name"] for tool in mapped["tools"]] == ["get_weather"]
    assert "mcp_servers" not in mapped
    assert any(
        "`deepwiki`" in record.getMessage() and f" on {route} (" in record.getMessage() for record in caplog.records
    )


@pytest.mark.parametrize(("config_class", "route"), _ROUTES_WITHOUT_THE_MCP_CONNECTOR)
def test_claude_routes_without_the_mcp_connector_send_no_tools_when_drop_params_drops_every_one(
    monkeypatch, config_class, route
):
    monkeypatch.setattr(litellm, "drop_params", False)
    mapped: Final = config_class().map_openai_params(
        non_default_params={"tools": [_HOSTED_MCP_TOOL], "tool_choice": "required"},
        optional_params={},
        model="claude-haiku-5-5",
        drop_params=True,
    )
    assert "tools" not in mapped
    assert "mcp_servers" not in mapped
    assert "tool_choice" not in mapped


_KEPT_SEARCH_CALL: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {
            "id": "srvtoolu_01Search",
            "type": "function",
            "function": {"name": "tool_search_tool_bm25", "arguments": "{}"},
        }
    ],
    "provider_specific_fields": {
        "tool_results": [
            {
                "type": "tool_search_tool_result",
                "tool_use_id": "srvtoolu_01Search",
                "content": {"type": "tool_search_tool_search_result", "tool_references": []},
            }
        ]
    },
}
_WEATHER_CALL: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "toolu_01", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
}
_ASK: Final = {"role": "user", "content": "Weather in Paris?"}


def _search_answered_with(tool_call_id: object) -> list[dict[str, object]]:
    return [
        _ASK,
        _KEPT_SEARCH_CALL,
        {"role": "tool", "tool_call_id": tool_call_id, "content": "found get_weather"},
        {"role": "user", "content": "Go on"},
    ]


def _orphan_answer_with(tool_call_id: object) -> list[dict[str, object]]:
    return [
        _ASK,
        {"role": "assistant", "content": "Checking"},
        {"role": "tool", "tool_call_id": tool_call_id, "content": "sunny"},
        {"role": "user", "content": "Go on"},
    ]


@pytest.mark.parametrize(
    ("messages", "field_path", "type_name"),
    [
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": ["user"], "content": "Go on"},
                {"role": "system", "content": "Answer in one sentence."},
            ],
            "messages[2].role",
            "list",
            id="list_role_before_a_later_system_message",
        ),
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": ["user"], "content": "Go on"},
            ],
            "messages[2].role",
            "list",
            id="list_role",
        ),
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": 123, "content": "Go on"},
                {"role": "system", "content": "Answer in one sentence."},
            ],
            "messages[2].role",
            "int",
            id="int_role_before_a_later_system_message",
        ),
        pytest.param(
            [*_orphan_answer_with({"id": "toolu_01"})[:3], {"role": True, "content": "Go on"}],
            "messages[3].role",
            "bool",
            id="bool_role_after_an_orphan_object_tool_call_id",
        ),
        pytest.param(
            _search_answered_with({"id": "srvtoolu_01Search"}),
            "messages[2].tool_call_id",
            "dict",
            id="object_tool_call_id_after_a_kept_server_result",
        ),
        pytest.param(
            _search_answered_with(["srvtoolu_01Search"]),
            "messages[2].tool_call_id",
            "list",
            id="list_tool_call_id_after_a_kept_server_result",
        ),
        pytest.param(
            [_ASK, _WEATHER_CALL, {"role": "tool", "tool_call_id": {"id": "toolu_01"}, "content": "sunny"}],
            "messages[2].tool_call_id",
            "dict",
            id="object_tool_call_id_answering_a_client_tool_call",
        ),
        pytest.param(
            [
                _ASK,
                _WEATHER_CALL,
                {"role": "function", "name": "get_weather", "tool_call_id": {"id": "toolu_01"}, "content": "sunny"},
            ],
            "messages[2].tool_call_id",
            "dict",
            id="object_tool_call_id_on_a_function_message",
        ),
        pytest.param(
            [
                _ASK,
                {**_WEATHER_CALL, "tool_calls": [{**_WEATHER_CALL["tool_calls"][0], "id": {"value": "toolu_01"}}]},
                {"role": "tool", "tool_call_id": "toolu_01", "content": "sunny"},
            ],
            "messages[1].tool_calls[0].id",
            "dict",
            id="object_assistant_tool_call_id",
        ),
        pytest.param(
            [
                _ASK,
                {**_WEATHER_CALL, "tool_calls": [{**_WEATHER_CALL["tool_calls"][0], "id": 7}]},
                {"role": "tool", "tool_call_id": "7", "content": "sunny"},
            ],
            "messages[1].tool_calls[0].id",
            "int",
            id="int_assistant_tool_call_id",
        ),
        pytest.param(
            [*_orphan_answer_with({"id": "toolu_01"})[:3], {"role": ["user"], "content": "Go on"}],
            "messages[3].role",
            "list",
            id="list_role_after_an_orphan_object_tool_call_id",
        ),
        pytest.param(
            [
                *_orphan_answer_with({"id": "toolu_01"})[:3],
                {**_WEATHER_CALL, "tool_calls": [{**_WEATHER_CALL["tool_calls"][0], "id": {"value": "toolu_01"}}]},
                {"role": "tool", "tool_call_id": "toolu_01", "content": "sunny"},
            ],
            "messages[3].tool_calls[0].id",
            "dict",
            id="object_assistant_tool_call_id_after_an_orphan_object_tool_call_id",
        ),
        pytest.param(
            [
                {**_ASK, "tool_call_id": {"id": "stray"}},
                _WEATHER_CALL,
                {"role": "tool", "tool_call_id": {"id": "toolu_01"}, "content": "sunny"},
            ],
            "messages[2].tool_call_id",
            "dict",
            id="object_tool_call_id_after_a_stray_id_on_a_user_message",
        ),
        pytest.param(
            [
                {**_ASK, "tool_calls": [{**_WEATHER_CALL["tool_calls"][0], "id": {"value": "stray"}}]},
                {**_WEATHER_CALL, "tool_calls": [{**_WEATHER_CALL["tool_calls"][0], "id": {"value": "toolu_01"}}]},
                {"role": "tool", "tool_call_id": "toolu_01", "content": "sunny"},
            ],
            "messages[1].tool_calls[0].id",
            "dict",
            id="object_assistant_tool_call_id_after_stray_tool_calls_on_a_user_message",
        ),
        pytest.param(
            [_ASK, {"role": [], "content": "ok"}, {"role": "system", "content": "Be terse."}],
            "messages[1].role",
            "list",
            id="empty_list_role_before_a_system_message",
        ),
        pytest.param(
            [_ASK, {"role": {}, "content": "ok"}, {"role": "user", "content": "again"}],
            "messages[1].role",
            "dict",
            id="empty_object_role",
        ),
    ],
)
@pytest.mark.parametrize("modify_params", [False, True])
@pytest.mark.parametrize("model", [UNFLAGGED_CLAUDE, FLAGGED_CLAUDE])
def test_chat_transform_request_answers_400_naming_a_non_string_role_or_tool_call_id(
    local_model_cost_map,
    monkeypatch: pytest.MonkeyPatch,
    messages: list[dict[str, object]],
    field_path: str,
    type_name: str,
    modify_params: bool,
    model: str,
):
    monkeypatch.setattr(litellm, "modify_params", modify_params)

    with pytest.raises(AnthropicError) as raised:
        _chat_request(AnthropicConfig(), model, copy.deepcopy(messages))

    assert (raised.value.status_code, raised.value.message) == (
        400,
        f"Invalid type for '{field_path}': expected a string, got {type_name}",
    )


@pytest.mark.parametrize(("role", "type_name"), [(["user"], "list"), ({"name": "user"}, "dict"), ([], "list")])
def test_chat_transform_request_names_a_non_string_role_on_a_cache_marked_message_under_drop_params(
    local_model_cost_map, role: object, type_name: str
):
    marked: Final = {"role": role, "content": [{"type": "text", "text": "ok"}], "cache_control": {"type": "ephemeral"}}

    with pytest.raises(AnthropicError) as raised:
        AnthropicConfig().transform_request(
            model=UNFLAGGED_CLAUDE,
            messages=[_ASK, marked],
            optional_params={},
            litellm_params={"drop_params": True},
            headers={},
        )

    assert (raised.value.status_code, raised.value.message) == (
        400,
        f"Invalid type for 'messages[1].role': expected a string, got {type_name}",
    )


@pytest.mark.parametrize(
    ("malformed", "well_formed", "modify_params"),
    [
        pytest.param(
            [{**_ASK, "tool_call_id": {"id": "stray"}}], [_ASK], False, id="stray_tool_call_id_on_a_user_message"
        ),
        pytest.param(
            [{**_ASK, "tool_calls": [{**_WEATHER_CALL["tool_calls"][0], "id": {"value": "toolu_01"}}]}],
            [_ASK],
            False,
            id="stray_tool_calls_on_a_user_message",
        ),
        pytest.param(
            _orphan_answer_with({"id": "toolu_01"}),
            _orphan_answer_with("toolu_01"),
            True,
            id="orphan_answer_dropped_under_modify_params",
        ),
    ],
)
def test_chat_transform_request_keeps_converting_a_non_string_id_it_never_reads(
    local_model_cost_map,
    monkeypatch: pytest.MonkeyPatch,
    malformed: list[dict[str, object]],
    well_formed: list[dict[str, object]],
    modify_params: bool,
):
    monkeypatch.setattr(litellm, "modify_params", modify_params)

    converted: Final = _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, copy.deepcopy(malformed))

    assert (
        converted["messages"]
        == _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, copy.deepcopy(well_formed))["messages"]
    )


def test_chat_transform_request_keeps_a_conversion_error_that_a_dropped_orphan_answer_did_not_cause(
    local_model_cost_map, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "modify_params", True)

    with pytest.raises(AnthropicError) as raised:
        _chat_request(
            AnthropicConfig(),
            UNFLAGGED_CLAUDE,
            [*_orphan_answer_with({"id": "toolu_01"})[:3], {"role": "bogus", "content": "Go on"}],
        )

    assert raised.value.status_code == 400
    assert "Invalid Message passed in {'role': 'bogus'" in raised.value.message


_REPLAYED_THINKING: Final = {"type": "thinking", "thinking": "The user said hi.", "signature": "sig-1"}


def _replayed_turn(thinking_blocks: object) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello", "thinking_blocks": thinking_blocks},
        {"role": "user", "content": "Go on"},
    ]


_SECOND_REPLAYED_THINKING: Final = {"type": "thinking", "thinking": "They want more.", "signature": "sig-2"}


def _two_replayed_turns(first: object, second: object) -> list[dict[str, object]]:
    return [
        *_replayed_turn(first),
        {"role": "assistant", "content": "Sure", "thinking_blocks": second},
        {"role": "user", "content": "Thanks"},
    ]


_CONTENT_BLOCKS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def _replayed_blocks(converted: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return _CONTENT_BLOCKS.validate_python(_CONTENT_BLOCKS.validate_python(converted["messages"])[1]["content"])


def _replayed_signatures(converted: Mapping[str, object]) -> list[object]:
    return [block.get("signature") for block in _replayed_blocks(converted) if block["type"] == "thinking"]


_MALFORMED_THINKING_BLOCKS: Final = (
    pytest.param("abc", "messages[1].thinking_blocks", "a list", "str", id="string"),
    pytest.param(_REPLAYED_THINKING, "messages[1].thinking_blocks", "a list", "dict", id="unwrapped_block"),
    pytest.param(0, "messages[1].thinking_blocks", "a list", "int", id="zero"),
    pytest.param(b"abc", "messages[1].thinking_blocks", "a list", "bytes", id="bytes"),
    pytest.param(bytearray(b"abc"), "messages[1].thinking_blocks", "a list", "bytearray", id="bytearray"),
    pytest.param({"abc"}, "messages[1].thinking_blocks", "a list", "set", id="set"),
    pytest.param(["abc"], "messages[1].thinking_blocks[0]", "an object", "str", id="string_block"),
    pytest.param(
        [_REPLAYED_THINKING, 5], "messages[1].thinking_blocks[1]", "an object", "int", id="number_after_a_block"
    ),
    pytest.param([["index"]], "messages[1].thinking_blocks[0]", "an object", "list", id="list_holding_a_stream_key"),
    pytest.param(
        [_REPLAYED_THINKING, ["index"]],
        "messages[1].thinking_blocks[1]",
        "an object",
        "list",
        id="stream_key_list_after_a_block",
    ),
)


@pytest.mark.parametrize(("thinking_blocks", "field_path", "expected", "type_name"), _MALFORMED_THINKING_BLOCKS)
@pytest.mark.parametrize("model", [UNFLAGGED_CLAUDE, FLAGGED_CLAUDE])
def test_chat_transform_request_answers_400_naming_a_malformed_thinking_blocks(
    local_model_cost_map, thinking_blocks: object, field_path: str, expected: str, type_name: str, model: str
):
    with pytest.raises(AnthropicError) as raised:
        _chat_request(AnthropicConfig(), model, _replayed_turn(thinking_blocks))

    assert (raised.value.status_code, raised.value.message) == (
        400,
        f"Invalid type for '{field_path}': expected {expected}, got {type_name}",
    )


@pytest.mark.parametrize(
    ("malformed", "well_formed"),
    [
        pytest.param(_replayed_turn("abc"), _replayed_turn(None), id="string"),
        pytest.param(_replayed_turn(_REPLAYED_THINKING), _replayed_turn(None), id="unwrapped_block"),
        pytest.param(
            _replayed_turn([_REPLAYED_THINKING, "abc"]), _replayed_turn([_REPLAYED_THINKING]), id="string_after_a_block"
        ),
        pytest.param(
            _replayed_turn(["abc", _REPLAYED_THINKING, _SECOND_REPLAYED_THINKING]),
            _replayed_turn([_REPLAYED_THINKING, _SECOND_REPLAYED_THINKING]),
            id="string_before_two_blocks",
        ),
        pytest.param(
            _replayed_turn([_REPLAYED_THINKING, "abc", _SECOND_REPLAYED_THINKING]),
            _replayed_turn([_REPLAYED_THINKING, _SECOND_REPLAYED_THINKING]),
            id="string_between_two_blocks",
        ),
        pytest.param(_replayed_turn((_REPLAYED_THINKING, "abc")), _replayed_turn([_REPLAYED_THINKING]), id="tuple"),
        pytest.param(
            _replayed_turn(deque([_REPLAYED_THINKING, "abc"])), _replayed_turn([_REPLAYED_THINKING]), id="deque"
        ),
        pytest.param(
            _two_replayed_turns([_REPLAYED_THINKING], "abc"),
            _two_replayed_turns([_REPLAYED_THINKING], None),
            id="second_assistant_turn",
        ),
        pytest.param(_replayed_turn([["index"]]), _replayed_turn(None), id="list_holding_a_stream_key"),
        pytest.param(_replayed_turn([["cache_control"]]), _replayed_turn(None), id="list_holding_a_cache_key"),
        pytest.param(
            _replayed_turn([_REPLAYED_THINKING, ["index"]]),
            _replayed_turn([_REPLAYED_THINKING]),
            id="stream_key_list_after_a_block",
        ),
    ],
)
def test_chat_transform_request_drops_a_malformed_thinking_blocks_under_drop_params(
    local_model_cost_map, malformed: list[dict[str, object]], well_formed: list[dict[str, object]]
):
    def converted(messages: list[dict[str, object]]) -> object:
        return AnthropicConfig().transform_request(
            model=UNFLAGGED_CLAUDE,
            messages=messages,
            optional_params={},
            litellm_params={"drop_params": True},
            headers={},
        )["messages"]

    assert converted(malformed) == converted(well_formed)


_ENABLED_THINKING: Final = {"type": "enabled", "budget_tokens": 1024}


def _replayed_tool_turn(assistant_fields: dict[str, object]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Weather?"},
        {**_WEATHER_CALL, **assistant_fields},
        {"role": "tool", "tool_call_id": "toolu_01", "content": "rain"},
    ]


def _dropped_request(messages: list[dict[str, object]]) -> Mapping[str, object]:
    return AnthropicConfig().transform_request(
        model=UNFLAGGED_CLAUDE,
        messages=messages,
        optional_params={"thinking": dict(_ENABLED_THINKING)},
        litellm_params={"drop_params": True},
        headers={},
    )


@pytest.mark.parametrize(
    "thinking_blocks",
    [
        pytest.param("abc", id="string"),
        pytest.param(["abc"], id="string_block"),
        pytest.param([["index"]], id="list_holding_a_stream_key"),
    ],
)
def test_chat_transform_request_drops_thinking_when_cleanup_leaves_a_tool_turn_without_blocks(
    local_model_cost_map, monkeypatch: pytest.MonkeyPatch, thinking_blocks: object
):
    monkeypatch.setattr(litellm, "modify_params", True)

    assert "thinking" not in _dropped_request(_replayed_tool_turn({"thinking_blocks": thinking_blocks}))


def test_chat_transform_request_keeps_thinking_when_cleanup_leaves_a_block_on_the_tool_turn(
    local_model_cost_map, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "modify_params", True)

    converted: Final = _dropped_request(_replayed_tool_turn({"thinking_blocks": [_REPLAYED_THINKING, "abc"]}))

    assert converted["thinking"] == _ENABLED_THINKING
    assert _replayed_signatures(converted) == ["sig-1"]


@pytest.mark.parametrize(
    "inline_block",
    [
        pytest.param(_REPLAYED_THINKING, id="thinking"),
        pytest.param({"type": "redacted_thinking", "data": "opaque"}, id="redacted_thinking"),
    ],
)
def test_chat_transform_request_keeps_thinking_when_cleanup_leaves_inline_thinking(
    local_model_cost_map, monkeypatch: pytest.MonkeyPatch, inline_block: dict[str, str]
):
    monkeypatch.setattr(litellm, "modify_params", True)
    inline_tool_turn: Final = _replayed_tool_turn({"content": [inline_block]})

    converted: Final = _dropped_request(
        [*inline_tool_turn, {"role": "assistant", "content": "Rainy", "thinking_blocks": "abc"}, _ASK]
    )

    assert converted["thinking"] == _ENABLED_THINKING
    assert inline_block["type"] in [block["type"] for block in _replayed_blocks(converted)]


def test_chat_transform_request_keeps_thinking_when_cleanup_leaves_no_tool_turn(
    local_model_cost_map, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "modify_params", True)

    assert _dropped_request(_replayed_turn("abc"))["thinking"] == _ENABLED_THINKING


def test_chat_transform_request_keeps_thinking_after_cleanup_without_modify_params(
    local_model_cost_map, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "modify_params", False)

    assert _dropped_request(_replayed_tool_turn({"thinking_blocks": "abc"}))["thinking"] == _ENABLED_THINKING


def test_chat_transform_request_ignores_thinking_blocks_on_a_turn_it_never_replays(local_model_cost_map):
    converted: Final = _chat_request(
        AnthropicConfig(), UNFLAGGED_CLAUDE, [{"role": "user", "content": "Hi", "thinking_blocks": "abc"}]
    )

    assert (
        converted["messages"]
        == _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, [{"role": "user", "content": "Hi"}])["messages"]
    )


def _turns_around_a_paused_search(**assistant_fields: object) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Find it"},
        {
            "role": "assistant",
            "content": "Searching",
            "tool_calls": [
                {"id": "srvtoolu_1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
            ],
            **assistant_fields,
        },
        {"role": "user", "content": "Go on"},
    ]


def test_chat_transform_request_keeps_a_paused_turn_that_never_replays_its_thinking_blocks(local_model_cost_map):
    with_junk: Final = _chat_request(
        AnthropicConfig(), UNFLAGGED_CLAUDE, _turns_around_a_paused_search(thinking_blocks="abc")
    )
    without_blocks: Final = _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _turns_around_a_paused_search())

    assert with_junk["messages"] == without_blocks["messages"]


@pytest.mark.parametrize(
    "thinking_blocks",
    [
        pytest.param([_REPLAYED_THINKING, _SECOND_REPLAYED_THINKING], id="list"),
        pytest.param((_REPLAYED_THINKING, _SECOND_REPLAYED_THINKING), id="tuple"),
        pytest.param(deque([_REPLAYED_THINKING, _SECOND_REPLAYED_THINKING]), id="deque"),
    ],
)
def test_chat_transform_request_replays_every_well_formed_thinking_block(local_model_cost_map, thinking_blocks: object):
    converted: Final = _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _replayed_turn(thinking_blocks))

    assert _replayed_signatures(converted) == ["sig-1", "sig-2"]


@dataclass(frozen=True)
class _ArrayLikeBlocks:
    blocks: tuple[object, ...]

    def __iter__(self) -> Iterator[object]:
        return iter(self.blocks)

    def __len__(self) -> int:
        return len(self.blocks)

    def __bool__(self) -> bool:
        raise ValueError("The truth value of an array is ambiguous")


@dataclass(frozen=True)
class _IndexOnlyBlocks:
    blocks: tuple[object, ...]

    def __getitem__(self, position: int) -> object:
        return self.blocks[position]

    def __len__(self) -> int:
        return len(self.blocks)


@dataclass(frozen=True)
class _OneShotBlocks:
    blocks: Iterator[object]
    size: int

    def __iter__(self) -> Iterator[object]:
        return self.blocks

    def __len__(self) -> int:
        return self.size

    def __contains__(self, item: object) -> bool:
        return False


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    "make_blocks",
    [
        pytest.param(lambda: {"a": _REPLAYED_THINKING, "b": _SECOND_REPLAYED_THINKING}.values(), id="dict_values"),
        pytest.param(lambda: iter([_REPLAYED_THINKING, _SECOND_REPLAYED_THINKING]), id="iterator"),
        pytest.param(lambda: (block for block in (_REPLAYED_THINKING, _SECOND_REPLAYED_THINKING)), id="generator"),
        pytest.param(lambda: _ArrayLikeBlocks((_REPLAYED_THINKING, _SECOND_REPLAYED_THINKING)), id="array_like"),
        pytest.param(lambda: _IndexOnlyBlocks((_REPLAYED_THINKING, _SECOND_REPLAYED_THINKING)), id="index_only"),
        pytest.param(lambda: _OneShotBlocks(iter((_REPLAYED_THINKING, _SECOND_REPLAYED_THINKING)), 2), id="one_shot"),
    ],
)
def test_chat_transform_request_replays_thinking_blocks_from_any_iterable(
    local_model_cost_map, make_blocks: Callable[[], Iterable[object]], drop_params: bool
):
    converted: Final = AnthropicConfig().transform_request(
        model=UNFLAGGED_CLAUDE,
        messages=_replayed_turn(make_blocks()),
        optional_params={},
        litellm_params={"drop_params": drop_params},
        headers={},
    )

    assert _replayed_signatures(converted) == ["sig-1", "sig-2"]


@pytest.mark.parametrize(
    "thinking_blocks",
    [
        pytest.param(None, id="none"),
        pytest.param([], id="empty_list"),
        pytest.param("", id="empty_string"),
        pytest.param({}, id="empty_object"),
        pytest.param(b"", id="empty_bytes"),
        pytest.param(set(), id="empty_set"),
    ],
)
def test_chat_transform_request_treats_no_thinking_blocks_as_absent(local_model_cost_map, thinking_blocks: object):
    absent: Final = [
        {key: value for key, value in message.items() if key != "thinking_blocks"} for message in _replayed_turn(None)
    ]

    assert (
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _replayed_turn(thinking_blocks))["messages"]
        == _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, absent)["messages"]
    )


@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize(
    "thinking_blocks",
    [
        pytest.param("abc", id="string"),
        pytest.param(["abc"], id="string_block"),
        pytest.param([_REPLAYED_THINKING, "abc"], id="string_after_the_inline_block"),
    ],
)
def test_chat_transform_request_keeps_a_turn_whose_inline_thinking_replaces_malformed_blocks(
    local_model_cost_map, thinking_blocks: object, drop_params: bool
):
    def converted(turn: dict[str, object]) -> object:
        return AnthropicConfig().transform_request(
            model=UNFLAGGED_CLAUDE,
            messages=[{"role": "user", "content": "Hi"}, turn, {"role": "user", "content": "Go on"}],
            optional_params={},
            litellm_params={"drop_params": drop_params},
            headers={},
        )["messages"]

    inline: Final = {
        "role": "assistant",
        "content": [_REPLAYED_THINKING, {"type": "text", "text": "Hello"}],
    }

    assert converted({**inline, "thinking_blocks": thinking_blocks}) == converted(inline)


def test_chat_transform_request_keeps_the_real_field_error_behind_ignored_thinking_blocks(local_model_cost_map):
    with pytest.raises(AnthropicError) as raised:
        _chat_request(
            AnthropicConfig(),
            UNFLAGGED_CLAUDE,
            [
                {"role": "user", "content": "Hi"},
                {
                    "role": "assistant",
                    "content": [_REPLAYED_THINKING, {"type": "text", "text": "Hello"}],
                    "thinking_blocks": "abc",
                },
                {"role": "user", "content": "Go on"},
                {**_WEATHER_CALL, "tool_calls": [{**_WEATHER_CALL["tool_calls"][0], "id": ["toolu_01"]}]},
                {"role": "tool", "tool_call_id": "toolu_01", "content": "rain"},
            ],
        )

    assert raised.value.message == "Invalid type for 'messages[3].tool_calls[0].id': expected a string, got list"


@pytest.mark.parametrize(
    "make_blocks",
    [
        pytest.param(lambda: iter([_REPLAYED_THINKING]), id="iterator"),
        pytest.param(lambda: _OneShotBlocks(iter((_REPLAYED_THINKING,)), 1), id="one_shot"),
    ],
)
def test_chat_transform_request_keeps_one_shot_blocks_when_dropping_a_later_malformed_turn(
    local_model_cost_map, make_blocks: Callable[[], Iterable[object]]
):
    def converted(messages: list[dict[str, object]]) -> object:
        return AnthropicConfig().transform_request(
            model=UNFLAGGED_CLAUDE,
            messages=messages,
            optional_params={},
            litellm_params={"drop_params": True},
            headers={},
        )["messages"]

    assert converted(_two_replayed_turns(make_blocks(), "abc")) == converted(
        _two_replayed_turns([_REPLAYED_THINKING], None)
    )


def _replayed_response_turn(thinking_blocks: object) -> list[object]:
    return [
        {"role": "user", "content": "Hi"},
        Message(role="assistant", content="Hello").model_copy(update={"thinking_blocks": thinking_blocks}),
        {"role": "user", "content": "Go on"},
    ]


def test_chat_transform_request_names_malformed_thinking_blocks_on_a_response_message(local_model_cost_map):
    with pytest.raises(AnthropicError) as raised:
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _replayed_response_turn("abc"))

    assert raised.value.message == "Invalid type for 'messages[1].thinking_blocks': expected a list, got str"


def test_chat_transform_request_drops_malformed_thinking_blocks_on_a_response_message(local_model_cost_map):
    def converted(messages: list[object]) -> object:
        return AnthropicConfig().transform_request(
            model=UNFLAGGED_CLAUDE,
            messages=messages,
            optional_params={},
            litellm_params={"drop_params": True},
            headers={},
        )["messages"]

    assert converted(_replayed_response_turn("abc")) == converted(_replayed_response_turn(None))


def test_chat_transform_request_names_a_malformed_thinking_blocks_past_the_first_assistant_turn(local_model_cost_map):
    with pytest.raises(AnthropicError) as raised:
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _two_replayed_turns([_REPLAYED_THINKING], "abc"))

    assert raised.value.message == "Invalid type for 'messages[3].thinking_blocks': expected a list, got str"


@pytest.mark.parametrize(
    "earlier_turns",
    [
        pytest.param([{"role": "user", "content": "Hi", "thinking_blocks": "abc"}], id="user_turn_with_a_string"),
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello", "thinking_blocks": ""},
                {"role": "user", "content": "Next"},
            ],
            id="assistant_turn_with_an_empty_string",
        ),
    ],
)
def test_chat_transform_request_names_the_assistant_turn_that_broke_translation(
    local_model_cost_map, earlier_turns: list[dict[str, object]]
):
    with pytest.raises(AnthropicError) as raised:
        _chat_request(
            AnthropicConfig(),
            UNFLAGGED_CLAUDE,
            [
                *earlier_turns,
                {"role": "assistant", "content": "Answer", "thinking_blocks": "abc"},
                {"role": "user", "content": "Go on"},
            ],
        )

    assert raised.value.message == (
        f"Invalid type for 'messages[{len(earlier_turns)}].thinking_blocks': expected a list, got str"
    )


def test_chat_transform_request_keeps_the_generic_400_when_thinking_blocks_are_not_the_cause(local_model_cost_map):
    with pytest.raises(AnthropicError) as raised:
        _chat_request(
            AnthropicConfig(),
            UNFLAGGED_CLAUDE,
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello", "tool_calls": 5},
                {"role": "user", "content": "Go on"},
            ],
        )

    assert raised.value.status_code == 400
    assert "thinking_blocks" not in raised.value.message


_REMOTE_IMAGE: Final = {"type": "image_url", "image_url": {"url": "http://images.test/large.png"}}
_REMOTE_FILE_DATA: Final = {
    "type": "file",
    "file": {"file_data": "http://files.test/report.pdf", "format": "application/pdf"},
}
_FETCHED_IMAGE: Final = "data:image/png;base64,ZmV0Y2hlZA=="
_REMOTE_MEDIA_PARAMS: Final = (
    pytest.param(_REMOTE_IMAGE, id="image_url"),
    pytest.param(_REMOTE_FILE_DATA, id="file_data_url"),
)


def _turns_with_remote_media(media: Mapping[str, object], thinking_blocks: object) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}, media]},
        {"role": "assistant", "content": "Hello", "thinking_blocks": thinking_blocks},
        {"role": "user", "content": "Go on"},
    ]


@pytest.mark.parametrize("media", _REMOTE_MEDIA_PARAMS)
def test_chat_transform_request_fetches_no_media_for_a_request_it_rejects(
    local_model_cost_map, media: Mapping[str, object]
):
    with (
        patch(
            "litellm.litellm_core_utils.prompt_templates.factory.convert_url_to_base64", return_value=_FETCHED_IMAGE
        ) as fetch,
        pytest.raises(AnthropicError, match=r"messages\[1\]\.thinking_blocks"),
    ):
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _turns_with_remote_media(media, "abc"))

    fetch.assert_not_called()


@pytest.mark.parametrize("media", _REMOTE_MEDIA_PARAMS)
@pytest.mark.parametrize(
    ("thinking_blocks", "drop_params"),
    [
        pytest.param("abc", True, id="dropped_string"),
        pytest.param([_REPLAYED_THINKING, 5], True, id="dropped_block"),
        pytest.param([_REPLAYED_THINKING], False, id="well_formed"),
    ],
)
def test_chat_transform_request_fetches_remote_media_once_and_sends_it(
    local_model_cost_map, media: Mapping[str, object], thinking_blocks: object, drop_params: bool
):
    with patch(
        "litellm.litellm_core_utils.prompt_templates.factory.convert_url_to_base64", return_value=_FETCHED_IMAGE
    ) as fetch:
        converted: Final = AnthropicConfig().transform_request(
            model=UNFLAGGED_CLAUDE,
            messages=_turns_with_remote_media(media, thinking_blocks),
            optional_params={},
            litellm_params={"drop_params": drop_params},
            headers={},
        )

    assert fetch.call_count == 1
    assert converted["messages"][0]["content"][1]["source"]["data"] == "ZmV0Y2hlZA=="


@pytest.mark.parametrize("media", _REMOTE_MEDIA_PARAMS)
def test_chat_transform_request_fetches_once_when_another_field_is_the_real_cause(
    local_model_cost_map, media: Mapping[str, object]
):
    messages: Final = [
        *_turns_with_remote_media(media, "abc")[:1],
        {"role": "assistant", "content": "Hello", "thinking_blocks": "abc", "tool_calls": 5},
        {"role": "user", "content": "Go on"},
    ]

    with (
        patch(
            "litellm.litellm_core_utils.prompt_templates.factory.convert_url_to_base64", return_value=_FETCHED_IMAGE
        ) as fetch,
        pytest.raises(AnthropicError) as raised,
    ):
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, messages)

    assert fetch.call_count == 1
    assert raised.value.status_code == 400
    assert "Invalid type for 'messages[1].thinking_blocks'" not in raised.value.message


@pytest.mark.parametrize(
    ("content", "block", "got"),
    [
        pytest.param("Hello", {"type": 5}, "int", id="number_type_string_content"),
        pytest.param([{"type": "text", "text": "Hello"}], {"type": 5}, "int", id="number_type_list_content"),
        pytest.param("Hello", {"thinking": "x", "signature": "sig"}, "NoneType", id="missing_type_string_content"),
    ],
)
def test_chat_transform_request_names_a_thinking_block_whose_type_is_not_a_string(
    local_model_cost_map, content: object, block: Mapping[str, object], got: str
):
    messages: Final = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": content, "thinking_blocks": [block]},
        {"role": "user", "content": "Go on"},
    ]

    with pytest.raises(AnthropicError) as raised:
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, messages)

    assert raised.value.status_code == 400
    assert (
        raised.value.message == f"Invalid type for 'messages[1].thinking_blocks[0].type': expected a string, got {got}"
    )

    dropped: Final = AnthropicConfig().transform_request(
        model=UNFLAGGED_CLAUDE,
        messages=messages,
        optional_params={},
        litellm_params={"drop_params": True},
        headers={},
    )
    assert dropped["messages"][1]["content"] == [{"type": "text", "text": "Hello"}]


_ITERATORS_HOLDING_A_BAD_BLOCK: Final = (
    pytest.param(lambda: map(str, ["abc"]), id="map"),
    pytest.param(lambda: (block for block in ("abc",)), id="generator"),
    pytest.param(lambda: {"a": "abc"}.values(), id="dict_values"),
    pytest.param(lambda: np.array(["abc"], dtype=object), id="numpy_array"),
)


@pytest.mark.parametrize("make_blocks", _ITERATORS_HOLDING_A_BAD_BLOCK)
def test_chat_transform_request_names_a_bad_block_inside_an_iterator(
    local_model_cost_map, make_blocks: Callable[[], Iterable[object]]
):
    with pytest.raises(AnthropicError) as raised:
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, _replayed_turn(make_blocks()))

    assert raised.value.status_code == 400
    assert raised.value.message == "Invalid type for 'messages[1].thinking_blocks[0]': expected an object, got str"


@pytest.mark.parametrize("make_blocks", _ITERATORS_HOLDING_A_BAD_BLOCK)
def test_chat_transform_request_drops_a_bad_block_inside_an_iterator(
    local_model_cost_map, make_blocks: Callable[[], Iterable[object]]
):
    converted: Final = AnthropicConfig().transform_request(
        model=UNFLAGGED_CLAUDE,
        messages=_replayed_turn(make_blocks()),
        optional_params={},
        litellm_params={"drop_params": True},
        headers={},
    )

    assert converted["messages"][1]["content"] == [{"type": "text", "text": "Hello"}]


def test_chat_transform_request_leaves_the_callers_messages_alone_when_dropping_thinking_blocks(local_model_cost_map):
    messages: Final = _two_replayed_turns([_REPLAYED_THINKING, "abc"], "abc")
    before: Final = copy.deepcopy(messages)

    AnthropicConfig().transform_request(
        model=UNFLAGGED_CLAUDE,
        messages=messages,
        optional_params={},
        litellm_params={"drop_params": True},
        headers={},
    )

    assert messages == before


@pytest.mark.parametrize(
    ("later_turn", "real_cause"),
    [
        pytest.param(
            [{"role": "user", "content": ["hi", "there"]}],
            "'str' object has no attribute 'get'",
            id="string_content_parts",
        ),
        pytest.param(
            [
                {
                    **_WEATHER_CALL,
                    "tool_calls": [
                        {
                            **_WEATHER_CALL["tool_calls"][0],
                            "function": {"name": "get_weather", "arguments": {"city": "Paris"}},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "toolu_01", "content": "rain"},
            ],
            "'dict' object has no attribute 'strip'",
            id="object_tool_call_arguments",
        ),
        pytest.param(
            [{"role": "user", "content": [{"type": "image_url", "image_url": ["x"]}]}],
            "list indices must be integers or slices, not str",
            id="list_image_url",
        ),
    ],
)
@pytest.mark.parametrize("dropped_answer_id", [7, {"id": "toolu_01"}], ids=["int", "object"])
def test_chat_transform_request_never_blames_a_dropped_tool_answer_id_for_another_failure(
    local_model_cost_map,
    monkeypatch: pytest.MonkeyPatch,
    later_turn: list[dict[str, object]],
    real_cause: str,
    dropped_answer_id: object,
):
    monkeypatch.setattr(litellm, "modify_params", True)

    with pytest.raises(AnthropicError) as raised:
        _chat_request(AnthropicConfig(), UNFLAGGED_CLAUDE, [*_orphan_answer_with(dropped_answer_id)[:3], *later_turn])

    assert raised.value.status_code == 400
    assert raised.value.message.startswith(real_cause)


def test_chat_transform_request_never_blames_a_numeric_assistant_tool_call_id_for_an_earlier_failure(
    local_model_cost_map,
):
    with pytest.raises(AnthropicError) as raised:
        _chat_request(
            AnthropicConfig(),
            UNFLAGGED_CLAUDE,
            [
                {"role": "user", "content": ["hi", "there"]},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": 5, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "5", "content": "rain"},
            ],
        )

    assert raised.value.status_code == 400
    assert raised.value.message.startswith("'str' object has no attribute 'get'")


@pytest.mark.parametrize("empty_role", [0, False])
def test_chat_transform_request_never_blames_an_empty_role_for_another_failure(local_model_cost_map, empty_role):
    list_part_type_after_an_empty_role: Final = [
        _ASK,
        {"role": empty_role, "content": "ok"},
        {"role": "user", "content": [{"type": ["text"], "text": "again"}]},
        {"role": "system", "content": "Be terse."},
    ]

    with pytest.raises(TypeError):
        _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, list_part_type_after_an_empty_role)


def test_chat_transform_request_names_no_field_for_a_failure_outside_roles_and_tool_call_ids(local_model_cost_map):
    list_part_type: Final = [
        _ASK,
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [{"type": ["text"], "text": "again"}]},
        {"role": "system", "content": "Be terse."},
    ]

    with pytest.raises(TypeError):
        _chat_request(AnthropicConfig(), FLAGGED_CLAUDE, list_part_type)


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


def _cached_texts(node: object) -> Iterator[str]:
    if isinstance(node, dict):
        yield from ((node["text"],) if "cache_control" in node and "text" in node else ())
        yield from chain.from_iterable(map(_cached_texts, node.values()))
    elif isinstance(node, list):
        yield from chain.from_iterable(map(_cached_texts, node))


@pytest.mark.parametrize(
    ("config", "model"),
    [
        (AnthropicConfig(), "claude-haiku-5-5"),
        (VertexAIAnthropicConfig(), "claude-haiku-5-5"),
        (AmazonAnthropicClaudeConfig(), "anthropic.claude-haiku-5-5"),
        (AzureAnthropicConfig(), "claude-haiku-5-5"),
    ],
    ids=["anthropic", "vertex_ai", "bedrock_invoke", "azure_ai"],
)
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
def test_claude_request_over_the_cache_control_cap_drops_the_oldest_hints_only_under_drop_params(
    config: AnthropicConfig,
    model: str,
    drop_params: bool | str,
    expected_cached_texts: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = _five_cache_hint_conversation()
    messages_before: Final = copy.deepcopy(messages)

    body: Final = config.transform_request(
        model=model,
        messages=messages,
        optional_params={},
        litellm_params={"drop_params": drop_params},
        headers={},
    )

    assert sorted(_cached_texts(body)) == expected_cached_texts
    assert json.dumps(body).count('"cache_control"') == len(expected_cached_texts)
    assert messages == messages_before


def test_claude_cache_control_cap_keeps_a_cached_tool_and_drops_the_oldest_message_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    messages: Final = _five_cache_hint_conversation()[1:]
    tool: Final = {
        "name": "get_weather",
        "description": "Get the weather",
        "input_schema": {"type": "object", "properties": {}},
        "cache_control": {"type": "ephemeral"},
    }

    body: Final = AnthropicConfig().transform_request(
        model="claude-haiku-5-5",
        messages=messages,
        optional_params={"tools": [tool]},
        litellm_params={},
        headers={},
    )

    assert body["tools"][0]["cache_control"] == {"type": "ephemeral"}
    assert sorted(_cached_texts(body["messages"])) == ["answer 1", "turn 2", "turn 3"]


def test_claude_cache_control_cap_drops_a_string_assistant_turns_text_hint_before_its_tool_call_hints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    hint: Final = {"type": "ephemeral"}
    tool_calls: Final = [
        {"id": f"call_{name}", "type": "function", "function": {"name": name, "arguments": "{}"}, "cache_control": hint}
        for name in ("lookup", "search")
    ]
    follow_up: Final = [
        {"type": "text", "text": "follow-up", "cache_control": hint},
        {"type": "text", "text": "and more", "cache_control": hint},
    ]
    messages: Final = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "checking both", "cache_control": hint, "tool_calls": tool_calls},
        {"role": "tool", "tool_call_id": "call_lookup", "content": "found"},
        {"role": "tool", "tool_call_id": "call_search", "content": "none"},
        {"role": "user", "content": follow_up},
    ]

    body: Final = AnthropicConfig().transform_request(
        model="claude-haiku-5-5",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assistant_blocks: Final = body["messages"][1]["content"]
    assert [block["type"] for block in assistant_blocks] == ["text", "tool_use", "tool_use"]
    assert ["cache_control" in block for block in assistant_blocks] == [False, True, True]
    assert json.dumps(body).count('"cache_control"') == 4
    assert json.dumps(body).count('"cache_control"') == 4


def test_claude_cache_control_cap_keeps_the_newest_hints_inside_one_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    messages: Final = [
        {
            "role": "user",
            "content": [
                *({"type": "text", "text": f"part {n}", "cache_control": {"type": "ephemeral"}} for n in range(1, 6)),
                {"type": "text", "text": "Reply with the single word OK."},
            ],
        }
    ]
    messages_before: Final = copy.deepcopy(messages)

    body: Final = AnthropicConfig().transform_request(
        model="claude-haiku-5-5",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert sorted(_cached_texts(body["messages"])) == ["part 2", "part 3", "part 4", "part 5"]
    assert json.dumps(body).count('"cache_control"') == 4
    assert messages == messages_before


def test_claude_cache_control_cap_does_not_count_a_message_level_hint_that_list_content_never_sends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "drop_params", False)
    messages: Final = [
        {"role": "system", "content": "system prompt", "cache_control": {"type": "ephemeral"}},
        {"role": "user", "content": "turn 1", "cache_control": {"type": "ephemeral"}},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "turn 2", "cache_control": {"type": "ephemeral"}},
        {"role": "assistant", "content": "answer 2"},
        {
            "role": "user",
            "content": [{"type": "text", "text": "turn 3", "cache_control": {"type": "ephemeral"}}],
            "cache_control": {"type": "ephemeral"},
        },
    ]

    body: Final = AnthropicConfig().transform_request(
        model="claude-haiku-5-5",
        messages=messages,
        optional_params={},
        litellm_params={"drop_params": True},
        headers={},
    )

    assert sorted(_cached_texts(body)) == ["system prompt", "turn 1", "turn 2", "turn 3"]
    assert json.dumps(body).count('"cache_control"') == 4


@pytest.mark.parametrize("model", ["claude-opus-4-7", "claude-haiku-4-5-20251001"])
def test_get_supported_params_reports_sampling_params_only_when_the_request_keeps_them(
    local_model_cost_map: None, model: str
):
    """What get_supported_openai_params says about temperature/top_p must match what
    map_openai_params keeps for a value the model accepts. A model that removed sampling
    params still accepts temperature=1 and no top_p, so that is the pair checked."""
    config = AnthropicConfig()

    supported = config.get_supported_openai_params(model=model)
    sent = config.map_openai_params(
        non_default_params={"temperature": 1, "top_p": 0.5},
        optional_params={},
        model=model,
        drop_params=True,
    )

    assert ("temperature" in supported) == ("temperature" in sent), (model, supported, sent)
    assert ("top_p" in supported) == ("top_p" in sent), (model, supported, sent)


_FIXED_SAMPLING_ROUTES: Final = (
    "claude-sonnet-5-5",
    "anthropic/claude-opus-4-8",
    "vertex_ai/claude-sonnet-5-5",
    "azure_ai/claude-opus-4-8",
)


def _mock_completion(model: str, temperature: float) -> ModelResponse:
    response: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        temperature=temperature,
        mock_response="ok",
        api_key="sk-test",
    )
    assert isinstance(response, ModelResponse)
    return response


@pytest.mark.parametrize("model", _FIXED_SAMPLING_ROUTES)
def test_completion_accepts_temperature_one_on_models_that_removed_sampling_params(
    local_model_cost_map: None, model: str
) -> None:
    assert _mock_completion(model, temperature=1).choices[0].message.content == "ok"


@pytest.mark.parametrize("model", _FIXED_SAMPLING_ROUTES)
def test_completion_refuses_other_temperatures_naming_the_one_accepted_value(local_model_cost_map, model: str) -> None:
    with pytest.raises(litellm.UnsupportedParamsError, match="Only temperature=1 is supported"):
        _mock_completion(model, temperature=0.5)


_TOOL_CALL_HISTORY_WITHOUT_THINKING_BLOCKS: Final = (
    {"role": "user", "content": "Use the add tool to compute 2 + 3."},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "add", "arguments": '{"a": 2}'}}],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "5"},
)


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

    request: Final = AnthropicConfig().transform_request(
        model="claude-opus-4-8",
        messages=[dict(message) for message in _TOOL_CALL_HISTORY_WITHOUT_THINKING_BLOCKS],
        optional_params={"thinking": thinking, "max_tokens": 4096},
        litellm_params={},
        headers={},
    )

    assert request.get("thinking") == sent_thinking


def test_transform_request_leaves_the_callers_extra_body_for_a_repeat_call() -> None:
    optional_params: Final = {"max_tokens": 16, "extra_body": {"top_k": 5}}

    requests: Final = tuple(
        AnthropicConfig().transform_request(
            model="claude-sonnet-5-5",
            messages=[{"role": "user", "content": "Hello"}],
            optional_params=optional_params,
            litellm_params={},
            headers={},
        )
        for _ in range(2)
    )

    assert [request.get("top_k") for request in requests] == [5, 5]
    assert all("extra_body" not in request for request in requests)


_EARLIER_REASONING: Final = "The user wants Paris weather, so I call get_weather first."
_MOONSHOT_ANTHROPIC_PARAMS: Final = MappingProxyType({"api_base": "https://api.moonshot.ai/anthropic"})


def _tool_loop_replaying(reasoning: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
            **reasoning,
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny, 21C"},
    ]


_REASONING_CONTENT_ONLY: Final = MappingProxyType({"reasoning_content": _EARLIER_REASONING})
_UNSIGNED_THINKING_BLOCKS: Final = MappingProxyType(
    {"thinking_blocks": [{"type": "thinking", "thinking": _EARLIER_REASONING, "signature": None}]}
)


_DEEPSEEK_ANTHROPIC_API_BASE: Final = "https://api.deepseek.com/anthropic"


def _replayed_assistant_content(
    config: AnthropicConfig, model: str, reasoning: Mapping[str, object], litellm_params: Mapping[str, object]
) -> list[object]:
    request: Final = config.transform_request(
        model=model,
        messages=_tool_loop_replaying(reasoning),
        optional_params={"max_tokens": 1024},
        litellm_params=dict(litellm_params),
        headers={},
    )
    return request["messages"][1]["content"]


def _thinking_blocks_signed_with(signature: object) -> Mapping[str, object]:
    return MappingProxyType(
        {"thinking_blocks": [{"type": "thinking", "thinking": _EARLIER_REASONING, "signature": signature}]}
    )


@pytest.mark.parametrize(
    "reasoning",
    [
        pytest.param(_REASONING_CONTENT_ONLY, id="reasoning_content"),
        pytest.param(_UNSIGNED_THINKING_BLOCKS, id="unsigned_thinking_blocks"),
        pytest.param(_thinking_blocks_signed_with(""), id="empty_signature"),
        pytest.param(_thinking_blocks_signed_with(123), id="int_signature"),
        pytest.param(_thinking_blocks_signed_with(["sig"]), id="list_signature"),
    ],
)
def test_non_claude_anthropic_protocol_host_gets_the_earlier_turns_reasoning_without_an_unusable_signature(
    reasoning: Mapping[str, object],
) -> None:
    content: Final = _replayed_assistant_content(AnthropicConfig(), "kimi-k3", reasoning, _MOONSHOT_ANTHROPIC_PARAMS)

    assert content == [
        {"type": "thinking", "thinking": _EARLIER_REASONING},
        {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}},
    ]


@pytest.mark.parametrize(
    ("config", "model", "litellm_params"),
    [
        pytest.param(AnthropicConfig(), "claude-sonnet-5-5", {}, id="anthropic_api"),
        pytest.param(
            AnthropicConfig(), "claude-sonnet-5-5", {"api_base": "https://llm-gateway.example.com"}, id="claude_gateway"
        ),
        pytest.param(
            AnthropicConfig(),
            "sonnet-alias",
            {"api_base": "https://llm-gateway.example.com", "base_model": "claude-sonnet-5-5"},
            id="claude_base_model_behind_an_alias",
        ),
        pytest.param(
            AmazonAnthropicClaudeConfig(),
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
            {},
            id="bedrock_inference_profile_arn",
        ),
        pytest.param(
            AzureAnthropicConfig(),
            "prod-sonnet",
            {"api_base": "https://example.services.ai.azure.com/anthropic"},
            id="azure_deployment_name",
        ),
        pytest.param(VertexAIAnthropicConfig(), "claude-sonnet-5-5", {}, id="vertex_ai"),
    ],
)
@pytest.mark.parametrize(
    "reasoning",
    [_REASONING_CONTENT_ONLY, _UNSIGNED_THINKING_BLOCKS],
    ids=["reasoning_content", "unsigned_thinking_blocks"],
)
def test_claude_signature_checking_target_never_gets_unsigned_reasoning(
    config: AnthropicConfig, model: str, litellm_params: Mapping[str, object], reasoning: Mapping[str, object]
) -> None:
    content: Final = _replayed_assistant_content(config, model, reasoning, litellm_params)

    assert [block["type"] for block in content] == ["tool_use"]


@pytest.mark.parametrize(
    "reasoning",
    [_REASONING_CONTENT_ONLY, _UNSIGNED_THINKING_BLOCKS],
    ids=["reasoning_content", "unsigned_thinking_blocks"],
)
@pytest.mark.parametrize(
    ("global_api_base", "litellm_params"),
    [
        pytest.param(None, {"api_base": _DEEPSEEK_ANTHROPIC_API_BASE}, id="deployment_api_base"),
        pytest.param(_DEEPSEEK_ANTHROPIC_API_BASE, {}, id="global_litellm_api_base"),
    ],
)
def test_claude_name_on_a_host_that_replays_unsigned_thinking_gets_the_reasoning(
    reasoning: Mapping[str, object],
    global_api_base: str | None,
    litellm_params: Mapping[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "api_base", global_api_base)

    content: Final = _replayed_assistant_content(AnthropicConfig(), "claude-sonnet-5-5", reasoning, litellm_params)

    assert [block["type"] for block in content] == ["thinking", "tool_use"]


@pytest.mark.parametrize(
    "reasoning",
    [
        pytest.param({"reasoning_content": "  "}, id="blank_reasoning_content"),
        pytest.param({"thinking_blocks": [{"type": "thinking", "thinking": "", "signature": None}]}, id="blank_block"),
        pytest.param({"thinking_blocks": [{"type": "thinking", "signature": None}]}, id="block_without_text"),
        pytest.param(
            {
                "thinking_blocks": [
                    {
                        "type": "thinking",
                        "thinking": _EARLIER_REASONING,
                        "signature": encrypted_reasoning_signature("gAAAAB-openai-encrypted"),
                    }
                ]
            },
            id="another_providers_encrypted_reasoning",
        ),
    ],
)
def test_non_claude_host_never_gets_blank_or_encrypted_reasoning(reasoning: Mapping[str, object]) -> None:
    content: Final = _replayed_assistant_content(AnthropicConfig(), "kimi-k3", reasoning, _MOONSHOT_ANTHROPIC_PARAMS)

    assert [block["type"] for block in content] == ["tool_use"]


_SIGNED_KIMI_THINKING: Final = MappingProxyType(
    {"type": "thinking", "thinking": "Kimi's own signed reasoning.", "signature": "kimi-signature"}
)


@pytest.mark.parametrize(
    ("thinking_blocks", "replayed_thinking"),
    [
        pytest.param([dict(_SIGNED_KIMI_THINKING)], dict(_SIGNED_KIMI_THINKING), id="signed_block_is_kept_alone"),
        pytest.param(
            [{"type": "thinking", "thinking": "", "signature": None}],
            {"type": "thinking", "thinking": _EARLIER_REASONING},
            id="blank_block_falls_back_to_reasoning_content",
        ),
        pytest.param(
            [
                {
                    "type": "thinking",
                    "thinking": "summary",
                    "signature": encrypted_reasoning_signature("gAAAAB-openai-encrypted"),
                }
            ],
            {"type": "thinking", "thinking": _EARLIER_REASONING},
            id="encrypted_block_falls_back_to_reasoning_content",
        ),
    ],
)
def test_non_claude_host_gets_reasoning_content_only_when_no_thinking_block_replays(
    thinking_blocks: list[dict[str, object]], replayed_thinking: dict[str, object]
) -> None:
    reasoning: Final = {"reasoning_content": _EARLIER_REASONING, "thinking_blocks": thinking_blocks}

    content: Final = _replayed_assistant_content(AnthropicConfig(), "kimi-k3", reasoning, _MOONSHOT_ANTHROPIC_PARAMS)

    assert content == [
        replayed_thinking,
        {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}},
    ]


def test_non_claude_host_keeps_tuple_thinking_blocks_and_content_thinking_blocks_without_duplicating_reasoning() -> (
    None
):
    tuple_reasoning: Final = {
        "reasoning_content": _EARLIER_REASONING,
        "thinking_blocks": (dict(_SIGNED_KIMI_THINKING),),
    }
    tuple_content: Final = _replayed_assistant_content(
        AnthropicConfig(), "kimi-k3", tuple_reasoning, _MOONSHOT_ANTHROPIC_PARAMS
    )
    assert tuple_content == [
        dict(_SIGNED_KIMI_THINKING),
        {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}},
    ]

    inline_content: Final = _replayed_assistant_content(
        AnthropicConfig(),
        "kimi-k3",
        {
            "reasoning_content": _EARLIER_REASONING,
            "content": [dict(_SIGNED_KIMI_THINKING), {"type": "text", "text": "Checking weather."}],
        },
        _MOONSHOT_ANTHROPIC_PARAMS,
    )
    assert inline_content == [
        dict(_SIGNED_KIMI_THINKING),
        {"type": "text", "text": "Checking weather."},
        {"type": "tool_use", "id": "call_1", "name": "get_weather", "input": {"city": "Paris"}},
    ]


def test_replayed_reasoning_content_keeps_thinking_enabled_under_modify_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)
    thinking: Final = {"type": "enabled", "budget_tokens": 2000}

    request: Final = AnthropicConfig().transform_request(
        model="kimi-k3",
        messages=_tool_loop_replaying(_REASONING_CONTENT_ONLY),
        optional_params={"thinking": dict(thinking), "max_tokens": 4096},
        litellm_params=dict(_MOONSHOT_ANTHROPIC_PARAMS),
        headers={},
    )

    assert request.get("thinking") == thinking
    assert request["messages"][1]["content"][0] == {"type": "thinking", "thinking": _EARLIER_REASONING}


def test_advisor_iteration_is_billed_for_its_own_counts_whatever_else_the_entry_carries():
    executor: Final = "claude-sonnet-5-5"
    advisor: Final = {"type": "advisor_message", "model": "claude-opus-5-5", "input_tokens": 1000, "output_tokens": 500}
    nested: Final = {"type": "message", "input_tokens": 1, "output_tokens": 1}

    def cost(iteration: dict[str, object]) -> float:
        usage: Final = AnthropicConfig().calculate_usage(
            usage_object={"input_tokens": 0, "output_tokens": 0, "iterations": [iteration]},
            reasoning_content=None,
        )
        return litellm.completion_cost(
            ModelResponse(model=executor, usage=usage),
            model=executor,
            custom_llm_provider="anthropic",
        )

    assert cost({**advisor, "iterations": [nested]}) == cost(advisor) > 0


_STRICT_TOOL_PARAMETERS: Final = {
    "type": "object",
    "properties": {"risk_level": {"type": "string", "enum": ["low", "medium", "high"]}, "score": {"type": "integer"}},
    "required": ["risk_level", "score"],
    "additionalProperties": False,
}


def _strict_openai_tool(name: str = "RiskAssessment", parameters: Mapping[str, object] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "strict": True,
            "parameters": copy.deepcopy(dict(_STRICT_TOOL_PARAMETERS if parameters is None else parameters)),
        },
    }


def _object_with_optional_properties(count: int) -> dict[str, object]:
    return {
        "type": "object",
        "properties": {f"field_{index}": {"type": "string"} for index in range(count)},
        "required": [],
        "additionalProperties": False,
    }


def _mapped_tools(config: AnthropicConfig, model: str, request: Mapping[str, object]) -> list[dict]:
    return config.map_openai_params(
        non_default_params=dict(request), optional_params={}, model=model, drop_params=False
    )["tools"]


def _strict_drop_warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(record.getMessage() for record in caplog.records if "without `strict`" in record.getMessage())


def test_strict_on_an_openai_function_tool_reaches_anthropic_as_tool_level_strict(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        tools: Final = _mapped_tools(AnthropicConfig(), "claude-opus-5", {"tools": [_strict_openai_tool()]})

    assert tools == [
        {"name": "RiskAssessment", "type": "custom", "strict": True, "input_schema": _STRICT_TOOL_PARAMETERS}
    ]
    assert _strict_drop_warnings(caplog) == ()


def test_strict_on_a_tool_inside_a_namespace_reaches_anthropic():
    namespace: Final = {
        "type": "namespace",
        "name": "risk",
        "tools": [
            _strict_openai_tool("Wrapped"),
            {"type": "function", "name": "Flat", "strict": True, "parameters": _STRICT_TOOL_PARAMETERS},
        ],
    }

    tools: Final = _mapped_tools(AnthropicConfig(), "claude-opus-5", {"tools": [namespace]})

    assert [(tool["name"], tool.get("strict")) for tool in tools] == [("Wrapped", True), ("Flat", True)]


def test_strict_tool_keywords_claude_cannot_compile_move_into_the_description():
    parameters: Final = copy.deepcopy(
        {key: value for key, value in _STRICT_TOOL_PARAMETERS.items() if key != "additionalProperties"}
    )
    parameters["properties"]["score"] = {"type": "integer", "minimum": 0, "maximum": 10}

    (tool,) = _mapped_tools(AnthropicConfig(), "claude-opus-5", {"tools": [_strict_openai_tool(parameters=parameters)]})

    score: Final = tool["input_schema"]["properties"]["score"]
    assert tool["strict"] is True
    assert tool["input_schema"]["additionalProperties"] is False
    assert score.keys() == {"type", "description"}
    assert "0" in score["description"] and "10" in score["description"]


def test_a_strict_tool_keeps_the_required_fields_written_beside_a_ref():
    parameters: Final = {
        "type": "object",
        "properties": {"address": {"$ref": "#/$defs/Address", "required": ["country"]}},
        "required": ["address"],
        "additionalProperties": False,
        "$defs": {
            "Address": {
                "type": "object",
                "properties": {"country": {"type": "string"}, "zip": {"type": "string"}},
                "additionalProperties": False,
            }
        },
    }

    (tool,) = _mapped_tools(AnthropicConfig(), "claude-opus-5", {"tools": [_strict_openai_tool(parameters=parameters)]})

    assert tool["strict"] is True
    assert tool["input_schema"] == {
        "type": "object",
        "properties": {
            "address": {
                "type": "object",
                "properties": {"country": {"type": "string"}, "zip": {"type": "string"}},
                "required": ["country"],
                "additionalProperties": False,
            }
        },
        "required": ["address"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize("strict", [False, None])
def test_a_tool_that_does_not_ask_for_strict_is_sent_without_it(strict: bool | None, caplog: pytest.LogCaptureFixture):
    tool: Final = _strict_openai_tool()
    tool["function"]["strict"] = strict

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        tools: Final = _mapped_tools(AnthropicConfig(), "claude-opus-5", {"tools": [tool]})

    assert tools == [{"name": "RiskAssessment", "type": "custom", "input_schema": _STRICT_TOOL_PARAMETERS}]
    assert _strict_drop_warnings(caplog) == ()


@pytest.mark.parametrize(
    ("config", "model", "parameters"),
    [
        pytest.param(
            AnthropicConfig,
            "claude-opus-5",
            {**_STRICT_TOOL_PARAMETERS, "additionalProperties": True},
            id="open_object_schema",
        ),
        pytest.param(VertexAIAnthropicConfig, "claude-opus-5", _STRICT_TOOL_PARAMETERS, id="vertex_ai_not_opted_in"),
        pytest.param(AzureAnthropicConfig, "claude-opus-5", _STRICT_TOOL_PARAMETERS, id="azure_ai"),
        pytest.param(
            AmazonAnthropicClaudeConfig,
            "anthropic.claude-opus-4-5-20251101-v1:0",
            _STRICT_TOOL_PARAMETERS,
            id="bedrock_invoke",
        ),
    ],
)
def test_strict_that_cannot_be_enforced_is_dropped_with_a_warning_naming_the_tool(
    config: type[AnthropicConfig],
    model: str,
    parameters: Mapping[str, object],
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        tools: Final = _mapped_tools(config(), model, {"tools": [_strict_openai_tool(parameters=parameters)]})

    warnings: Final = _strict_drop_warnings(caplog)
    assert tools == [{"name": "RiskAssessment", "type": "custom", "input_schema": parameters}]
    assert len(warnings) == 1
    assert "RiskAssessment" in warnings[0]


def test_strict_is_dropped_with_a_warning_for_an_anthropic_model_declared_without_native_structured_output(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setitem(
        litellm.model_cost,
        "claude-opus-5",
        {**litellm.model_cost["claude-opus-5"], "supports_native_structured_output": False},
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        tools: Final = _mapped_tools(AnthropicConfig(), "claude-opus-5", {"tools": [_strict_openai_tool()]})

    assert tools == [{"name": "RiskAssessment", "type": "custom", "input_schema": _STRICT_TOOL_PARAMETERS}]
    assert len(_strict_drop_warnings(caplog)) == 1


def test_vertex_ai_forwards_strict_once_the_model_is_declared_to_take_native_structured_output(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setitem(
        litellm.model_cost,
        "vertex_ai/claude-opus-5",
        {**litellm.model_cost["vertex_ai/claude-opus-5"], "supports_native_structured_output": True},
    )

    tools: Final = _mapped_tools(VertexAIAnthropicConfig(), "claude-opus-5", {"tools": [_strict_openai_tool()]})

    assert tools == [
        {"name": "RiskAssessment", "type": "custom", "strict": True, "input_schema": _STRICT_TOOL_PARAMETERS}
    ]


@pytest.mark.parametrize(
    ("request_params", "strict_expected"),
    [
        pytest.param({"tools": [_strict_openai_tool(f"tool_{index}") for index in range(20)]}, True, id="20_tools"),
        pytest.param({"tools": [_strict_openai_tool(f"tool_{index}") for index in range(21)]}, False, id="21_tools"),
        pytest.param(
            {
                "tools": [
                    _strict_openai_tool(f"tool_{index}", _object_with_optional_properties(4)) for index in range(6)
                ]
            },
            True,
            id="24_optional_parameters_across_tools",
        ),
        pytest.param(
            {
                "tools": [
                    _strict_openai_tool(f"tool_{index}", _object_with_optional_properties(4)) for index in range(7)
                ]
            },
            False,
            id="28_optional_parameters_across_tools",
        ),
        pytest.param(
            {
                "tools": [
                    _strict_openai_tool(f"tool_{index}", _object_with_optional_properties(4)) for index in range(5)
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "answer", "schema": _object_with_optional_properties(5)},
                },
            },
            False,
            id="25_optional_parameters_across_the_tools_and_the_output_schema",
        ),
    ],
)
def test_strict_is_forwarded_only_while_the_whole_request_stays_inside_the_strict_limits(
    request_params: Mapping[str, object], strict_expected: bool, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        tools: Final = _mapped_tools(AnthropicConfig(), "claude-opus-5", request_params)

    assert [tool.get("strict") for tool in tools] == [True if strict_expected else None] * len(tools)
    assert len(_strict_drop_warnings(caplog)) == (0 if strict_expected else 1)


def test_a_tool_already_in_anthropic_format_keeps_the_strict_the_caller_set():
    native_tool: Final = {"name": "Native", "strict": True, "input_schema": {"type": "object", "properties": {}}}
    oversized: Final = _strict_openai_tool("Translated", _object_with_optional_properties(25))

    tools: Final = _mapped_tools(AnthropicConfig(), "claude-opus-5", {"tools": [native_tool, oversized]})

    assert tools[0] is native_tool
    assert "strict" not in tools[1]


def test_a_strict_tool_whose_parameters_are_a_root_ref_keeps_the_referenced_fields():
    parameters: Final = {
        "$ref": "#/$defs/Risk",
        "$defs": {
            "Risk": {
                "type": "object",
                "properties": {"why": {"type": "string"}},
                "required": ["why"],
                "additionalProperties": False,
            }
        },
    }

    (tool,) = _mapped_tools(AnthropicConfig(), "claude-opus-5", {"tools": [_strict_openai_tool(parameters=parameters)]})

    assert tool["strict"] is True
    assert tool["input_schema"] == {
        "type": "object",
        "properties": {"why": {"type": "string"}},
        "required": ["why"],
        "additionalProperties": False,
    }


def test_strict_is_not_forwarded_when_the_caller_forbids_tool_calls(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        (tool,) = _mapped_tools(
            AnthropicConfig(), "claude-opus-5", {"tools": [_strict_openai_tool()], "tool_choice": "none"}
        )

    assert "strict" not in tool
    assert _strict_drop_warnings(caplog) == ()


def test_blank_redacted_thinking_falls_back_to_reasoning_content_when_drop_params_is_true() -> None:
    config: Final = AnthropicConfig()
    messages: Final[list[AllMessageValues]] = [
        {"role": "user", "content": "Check the weather"},
        {
            "role": "assistant",
            "content": "Checking.",
            "reasoning_content": "Need to call weather tool first",
            "thinking_blocks": [{"type": "redacted_thinking", "data": ""}],
        },
        {"role": "user", "content": "Thanks"},
    ]

    result: Final = config.transform_request(
        model="kimi-k3",
        messages=messages,
        optional_params={},
        litellm_params={"drop_params": True},
        headers={},
    )

    assistant_blocks: Final = result["messages"][1]["content"]
    assert {"type": "thinking", "thinking": "Need to call weather tool first"} in assistant_blocks


def test_content_thinking_blocks_keep_thinking_enabled_under_modify_params(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)
    config: Final = AnthropicConfig()
    messages: Final[list[AllMessageValues]] = [
        {"role": "user", "content": "Check the weather"},
        {
            "role": "assistant",
            "reasoning_content": "Need weather tool",
            "content": [{"type": "thinking", "thinking": "Need weather tool"}],
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "72F"},
    ]

    result: Final = config.transform_request(
        model="kimi-k3",
        messages=messages,
        optional_params={"thinking": {"type": "enabled", "budget_tokens": 1024}},
        litellm_params={},
        headers={},
    )

    assert result["thinking"] == {"type": "enabled", "budget_tokens": 1024}


def test_unusable_signature_thinking_block_not_duplicated_across_content_and_thinking_blocks() -> None:
    config: Final = AnthropicConfig()
    block: Final = {"type": "thinking", "thinking": "Step one", "signature": 123}
    messages: Final = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "content": [block, {"type": "text", "text": "Done."}],
            "thinking_blocks": [block],
        },
        {"role": "user", "content": "Next"},
    ]

    result: Final = config.transform_request(
        model="kimi-k3",
        messages=messages,  # pyright: ignore[reportArgumentType] -- intentionally testing non-string signature input
        optional_params={},
        litellm_params={},
        headers={},
    )

    assistant_blocks: Final = result["messages"][1]["content"]
    thinking_blocks: Final = [b for b in assistant_blocks if isinstance(b, dict) and b.get("type") == "thinking"]
    assert thinking_blocks == [{"type": "thinking", "thinking": "Step one"}]


_THINKING_BEFORE_TEXT: Final = {"type": "thinking", "thinking": "Which warehouse first?", "signature": "sig-1"}
_THINKING_AFTER_TEXT: Final = {"type": "thinking", "thinking": "Linz or Graz? Linz.", "signature": "sig-2"}
_REDACTED_AFTER_TEXT: Final = {"type": "redacted_thinking", "data": "redacted-after-the-plan"}
_INVENTORY_CALL: Final = {
    "type": "tool_use",
    "id": "toolu_linz",
    "name": "get_inventory",
    "input": {"warehouse": "Linz"},
}


@pytest.mark.parametrize(
    "written, expected_offsets",
    [
        pytest.param(
            (
                _THINKING_BEFORE_TEXT,
                {"type": "text", "text": "I will check Linz first. "},
                _THINKING_AFTER_TEXT,
                {"type": "text", "text": "Checking Linz now."},
                _INVENTORY_CALL,
            ),
            [None, 25],
            id="thinking-text-thinking-text",
        ),
        pytest.param(
            (
                {"type": "text", "text": "Let me plan. "},
                _REDACTED_AFTER_TEXT,
                _THINKING_AFTER_TEXT,
                _INVENTORY_CALL,
            ),
            [13, 13],
            id="text-then-two-blocks",
        ),
        pytest.param(
            (
                _THINKING_BEFORE_TEXT,
                _THINKING_AFTER_TEXT,
                {"type": "text", "text": "Checking Linz now."},
                _INVENTORY_CALL,
            ),
            [None, None],
            id="no-thinking-after-text",
        ),
    ],
)
def test_a_turn_goes_back_to_anthropic_with_thinking_and_text_where_claude_wrote_them(
    written: tuple[dict[str, object], ...], expected_offsets: list[int | None]
) -> None:
    text, _, thinking_blocks, _, tool_calls, _, _, _ = AnthropicConfig().extract_response_content(
        {"content": copy.deepcopy(list(written))}
    )
    assistant: Final = {
        "role": "assistant",
        "content": text,
        "thinking_blocks": thinking_blocks,
        "tool_calls": tool_calls,
    }
    history: Final = [
        {"role": "user", "content": "Check a warehouse"},
        json.loads(json.dumps(assistant)),
        {"role": "tool", "tool_call_id": "toolu_linz", "content": "42 units"},
    ]

    replayed: Final = anthropic_messages_pt(messages=history, model="claude-opus-5-6", llm_provider="anthropic")

    assert [block.get("text_offset") for block in thinking_blocks or []] == expected_offsets
    assert replayed[1]["content"] == list(written)


def test_json_tool_answer_after_prose_and_thinking_stays_one_parseable_message() -> None:
    from litellm.responses.litellm_completion_transformation.transformation import LiteLLMCompletionResponsesConfig

    answer: Final = {"city": "Paris", "population": 2}
    response: Final = AnthropicConfig().transform_parsed_response(
        completion_response={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": [
                {"type": "text", "text": "Here you go."},
                {"type": "thinking", "thinking": "Paris.", "signature": "sig-one"},
                {"type": "tool_use", "id": "toolu_1", "name": "json_tool_call", "input": answer},
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 5, "output_tokens": 5},
        },
        raw_response=httpx.Response(200, headers={}),
        model_response=ModelResponse(),
        json_mode=True,
    )

    output: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
        request_input="Which city?", responses_api_request={}, chat_completion_response=response
    ).output

    assert response.choices[0].message.thinking_blocks == [
        {"type": "thinking", "thinking": "Paris.", "signature": "sig-one"}
    ]
    assert [item.type for item in output] == ["reasoning", "message"]
    assert json.loads(output[1].content[0].text) == answer
