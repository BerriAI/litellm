"""
Unit tests for Compression Interception Handler.
"""

import copy
from collections.abc import Iterator, Mapping
from itertools import chain
from typing import Final
from unittest.mock import MagicMock

import pytest
from pydantic import TypeAdapter

from litellm import Router
from litellm.compression import compress
from litellm.compression.message_stubbing import UNREADABLE_TOOL_RESULT_STUB
from litellm.integrations.compression_interception.handler import (
    CompressionInterceptionLogger,
)
from litellm.litellm_core_utils.token_counter import token_counter
from litellm.types.integrations.compression_interception import CompressionSavingsMetadata
from litellm.types.utils import CallTypes
from tests.unit.conftest import write_cost_map_field


def test_initialize_from_proxy_config():
    """Test initialization from proxy config with litellm_settings."""
    litellm_settings = {
        "compression_interception_params": {
            "enabled": True,
            "compression_trigger": 1234,
            "compression_target": 789,
        }
    }

    logger = CompressionInterceptionLogger.initialize_from_proxy_config(
        litellm_settings=litellm_settings,
        callback_specific_params={},
    )

    assert logger.enabled is True
    assert logger.compression_trigger == 1234
    assert logger.compression_target == 789


def test_initialize_from_proxy_config_ignores_non_dict_callback_specific_params():
    """Regression (#29590): a non-dict value under
    callback_settings.compression_interception must not crash initialization.

    Forwarding callback_settings as callback_specific_params activates this
    branch; without the isinstance(dict) guard a non-dict value reached
    from_config_yaml(...).get(...) and raised AttributeError at proxy startup.
    The value is ignored and the logger falls back to defaults.
    """
    logger = CompressionInterceptionLogger.initialize_from_proxy_config(
        litellm_settings={},
        callback_specific_params={"compression_interception": True},
    )

    assert logger.enabled is True
    assert logger.compression_trigger == 200_000


def test_initialize_from_proxy_config_honors_dict_callback_specific_params():
    """A valid dict under callback_settings.compression_interception is applied."""
    logger = CompressionInterceptionLogger.initialize_from_proxy_config(
        litellm_settings={},
        callback_specific_params={
            "compression_interception": {
                "enabled": False,
                "compression_trigger": 12345,
            }
        },
    )

    assert logger.enabled is False
    assert logger.compression_trigger == 12345


@pytest.mark.asyncio
async def test_pre_call_hook_compresses_messages_and_injects_tool(monkeypatch):
    """Test pre-call hook compresses and stores per-call cache."""
    logger = CompressionInterceptionLogger()
    compressed_result = {
        "messages": [{"role": "user", "content": "stubbed"}],
        "original_tokens": 12000,
        "compressed_tokens": 5000,
        "compression_ratio": 0.58,
        "cache": {"auth.py": "full file content"},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "litellm_content_retrieve",
                    "parameters": {
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                    },
                },
            }
        ],
    }

    def _fake_compress(**kwargs):
        return compressed_result

    # The handler does ``from litellm.compression import compress`` at module
    # scope, so we must patch the binding on the handler module — patching
    # ``litellm.compress`` has no effect on the already-bound reference.
    monkeypatch.setattr(
        "litellm.integrations.compression_interception.handler.compress",
        _fake_compress,
    )

    kwargs = {
        "model": "bedrock/us.anthropic.claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "very large context"}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "existing_tool", "parameters": {"type": "object"}},
            }
        ],
    }

    result = await logger.async_pre_call_deployment_hook(
        kwargs=kwargs, call_type=CallTypes.anthropic_messages
    )

    assert result is not None
    assert result["messages"] == compressed_result["messages"]
    tool_names = [t.get("function", {}).get("name") for t in result["tools"]]
    assert "existing_tool" in tool_names
    assert "litellm_content_retrieve" in tool_names
    assert result["litellm_call_id"] in logger._compression_cache_by_call_id


@pytest.mark.asyncio
async def test_pre_call_hook_below_trigger_does_not_inject_empty_tools(monkeypatch):
    """
    When compression is a no-op (below trigger / invalid tool sequence), the
    hook must NOT replace ``messages`` or inject an empty ``tools: []`` onto
    a request that originally had no tools — Anthropic Messages rejects
    ``tools: []``.
    """
    logger = CompressionInterceptionLogger()
    original_messages = [{"role": "user", "content": "short prompt"}]

    def _fake_compress_noop(**kwargs):
        return {
            "messages": original_messages,
            "original_tokens": 42,
            "compressed_tokens": 42,
            "compression_ratio": 0.0,
            "cache": {},
            "tools": [],
            "compression_skipped_reason": "below_trigger",
        }

    monkeypatch.setattr(
        "litellm.integrations.compression_interception.handler.compress",
        _fake_compress_noop,
    )

    kwargs = {
        "model": "bedrock/us.anthropic.claude-sonnet-4-5",
        "messages": original_messages,
    }

    result = await logger.async_pre_call_deployment_hook(
        kwargs=kwargs, call_type=CallTypes.anthropic_messages
    )

    assert result is not None
    # Original request had no ``tools`` — skipped compression must leave it that way.
    assert "tools" not in result
    # Cache must not be populated for a no-op.
    assert result.get("litellm_call_id") not in logger._compression_cache_by_call_id


@pytest.mark.asyncio
async def test_should_run_agentic_loop_detects_retrieval_tool_use():
    """Test should-run hook returns tool calls for retrieval tool_use blocks."""
    logger = CompressionInterceptionLogger()
    response = {
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_123",
                "name": "litellm_content_retrieve",
                "input": {"key": "auth.py"},
            }
        ]
    }

    should_run, tools_dict = await logger.async_should_run_agentic_loop(
        response=response,
        model="bedrock/claude",
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "litellm_content_retrieve",
                    "parameters": {"type": "object"},
                },
            }
        ],
        stream=False,
        custom_llm_provider="bedrock",
        kwargs={},
    )

    assert should_run is True
    assert len(tools_dict["tool_calls"]) == 1
    assert tools_dict["tool_calls"][0]["input"]["key"] == "auth.py"


@pytest.mark.asyncio
async def test_build_agentic_loop_plan_returns_request_patch():
    """Callback should return typed patch with tool_result content."""
    logger = CompressionInterceptionLogger()
    call_id = "call_123"
    logger._compression_cache_by_call_id[call_id] = (
        {"auth.py": "full auth file"},
        9999999999.0,
    )

    logging_obj = MagicMock()
    logging_obj.litellm_call_id = call_id
    logging_obj.model_call_details = {
        "agentic_loop_params": {"model": "bedrock/invoke/claude-3-5-sonnet"}
    }

    plan = await logger.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {
                    "id": "toolu_abc",
                    "type": "tool_use",
                    "name": "litellm_content_retrieve",
                    "input": {"key": "auth.py"},
                }
            ]
        },
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "read auth.py"}],
        response=None,
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={
            "max_tokens": 1024,
            "tools": [{"name": "litellm_content_retrieve"}],
        },
        logging_obj=logging_obj,
        stream=False,
        kwargs={
            "temperature": 0.1,
            "_compression_interception_internal": True,
            "litellm_logging_obj": object(),
        },
    )

    assert plan.run_agentic_loop is True
    assert plan.request_patch is not None
    assert plan.request_patch.model == "bedrock/invoke/claude-3-5-sonnet"
    assert plan.request_patch.max_tokens == 1024
    assert plan.request_patch.messages is not None
    assert len(plan.request_patch.messages) == 3
    tool_result_content = plan.request_patch.messages[-1]["content"][0]["content"]
    assert tool_result_content == "full auth file"
    assert "_compression_interception_internal" not in plan.request_patch.kwargs
    assert "litellm_logging_obj" not in plan.request_patch.kwargs
    assert plan.request_patch.kwargs["temperature"] == 0.1
    assert "max_tokens" not in plan.request_patch.optional_params


@pytest.mark.asyncio
async def test_should_run_agentic_loop_with_custom_type_tools():
    """Test that async_should_run_agentic_loop returns True when tools contain
    litellm_content_retrieve as a custom-typed tool (e.g. Claude Code tool list)
    and the model response includes a matching tool_use block."""
    logger = CompressionInterceptionLogger()

    # Exact tools payload produced by Claude Code – litellm_content_retrieve is
    # the final entry and uses type="custom" (not type="function").
    tools = [
        {
            "name": "Agent",
            "description": "Launch a new agent to handle complex, multi-step tasks.",
            "input_schema": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "prompt": {"type": "string"},
                },
                "required": ["description", "prompt"],
                "additionalProperties": False,
            },
        },
        {
            "name": "AskUserQuestion",
            "description": "Use this tool when you need to ask the user questions.",
            "input_schema": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {
                    "questions": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["questions"],
                "additionalProperties": False,
            },
        },
        {
            "name": "Bash",
            "description": "Executes a given bash command and returns its output.",
            "input_schema": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
                "additionalProperties": False,
            },
        },
        {
            "name": "litellm_content_retrieve",
            "description": "Retrieve the full content of a file or message that was compressed to save tokens.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string",
                        "description": "The identifier of the content to retrieve",
                        "enum": [
                            "message_0",
                            "HA_UPTIME_ROUTER_SPEC.md",
                            "message_159",
                            "message_160",
                        ],
                    }
                },
                "required": ["key"],
            },
            "type": "custom",
        },
    ]

    response = {
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_abc",
                "name": "litellm_content_retrieve",
                "input": {"key": "message_0"},
            }
        ]
    }

    should_run, tools_dict = await logger.async_should_run_agentic_loop(
        response=response,
        model="claude-3-5-sonnet",
        messages=[],
        tools=tools,
        stream=False,
        custom_llm_provider="anthropic",
        kwargs={},
    )

    assert should_run is True
    assert tools_dict["tool_type"] == "compression_retrieval"
    assert len(tools_dict["tool_calls"]) == 1
    assert tools_dict["tool_calls"][0]["input"]["key"] == "message_0"


@pytest.mark.asyncio
async def test_build_agentic_loop_plan_missing_key_fallback():
    """Missing cache keys should produce deterministic fallback content."""
    logger = CompressionInterceptionLogger()

    logging_obj = MagicMock()
    logging_obj.litellm_call_id = "missing_call"
    logging_obj.model_call_details = {"agentic_loop_params": {}}

    plan = await logger.async_build_agentic_loop_plan(
        tools={
            "tool_calls": [
                {
                    "id": "toolu_missing",
                    "type": "tool_use",
                    "name": "litellm_content_retrieve",
                    "input": {"key": "not_found.py"},
                }
            ]
        },
        model="claude-3-5-sonnet",
        messages=[{"role": "user", "content": "read file"}],
        response=None,
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params={},
        logging_obj=logging_obj,
        stream=False,
        kwargs={},
    )

    assert plan.request_patch is not None
    assert (
        plan.request_patch.messages[-1]["content"][0]["content"]
        == "[compressed content key 'not_found.py' not found]"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stream", "text_the_client_saw"),
    [(True, [{"type": "text", "text": "I'll fetch your tides notes."}]), (False, [])],
    ids=["streamed", "not_streamed"],
)
async def test_build_agentic_loop_plan_keeps_only_the_text_the_client_already_received(stream, text_the_client_saw):
    logger = CompressionInterceptionLogger()
    logger._compression_cache_by_call_id["call_text"] = ({"message_3": "tides notes"}, 9999999999.0)
    logging_obj = MagicMock()
    logging_obj.litellm_call_id = "call_text"
    logging_obj.model_call_details = {"agentic_loop_params": {}}
    thinking = {"type": "thinking", "thinking": "", "signature": "sig"}
    tool_use = {"type": "tool_use", "id": "toolu_1", "name": "litellm_content_retrieve", "input": {"key": "message_3"}}
    response = {
        "role": "assistant",
        "content": [
            thinking,
            {"type": "text", "text": "I'll fetch your tides notes."},
            tool_use,
            {"type": "text", "text": "Held back behind the call."},
        ],
    }
    request_params = {"tools": [{"type": "custom", "name": "litellm_content_retrieve"}]}

    should_run, tools = await logger.async_should_run_agentic_loop(
        response=response,
        model="claude-sonnet",
        messages=[{"role": "user", "content": "quote my tides notes"}],
        tools=request_params["tools"],
        stream=stream,
        custom_llm_provider="anthropic",
        kwargs={},
    )
    plan = await logger.async_build_agentic_loop_plan(
        tools=tools,
        model="claude-sonnet",
        messages=[{"role": "user", "content": "quote my tides notes"}],
        response=response,
        anthropic_messages_provider_config=None,
        anthropic_messages_optional_request_params=request_params,
        logging_obj=logging_obj,
        stream=stream,
        kwargs={},
    )

    assert should_run is True
    assert plan.request_patch is not None
    assert plan.request_patch.messages[-2]["content"] == [thinking, *text_the_client_saw, tool_use]


def _stub_compress_result(original_tokens, compressed_tokens, cache):
    return {
        "messages": [{"role": "user", "content": "stubbed"}],
        "original_tokens": original_tokens,
        "compressed_tokens": compressed_tokens,
        "compression_ratio": 0.5,
        "cache": cache,
        "tools": [],
    }


@pytest.mark.asyncio
async def test_pre_call_hook_records_compression_savings_in_litellm_metadata(monkeypatch):
    """
    When compression fires, the hook must record tokens_before/after/saved into
    the request's litellm_metadata IN PLACE (the proxy and logging object hold
    references to the same dict), so the savings land in the SpendLog row's
    metadata JSON under ``compression_savings``.
    """
    logger = CompressionInterceptionLogger()
    monkeypatch.setattr(
        "litellm.integrations.compression_interception.handler.compress",
        lambda **kwargs: _stub_compress_result(12000, 5000, {"auth.py": "content"}),
    )

    litellm_metadata = {"user_api_key": "hashed-key", "user_api_key_user_id": "u1"}
    kwargs = {
        "model": "claude-sonnet-5",
        "messages": [{"role": "user", "content": "very large context"}],
        "litellm_metadata": litellm_metadata,
    }

    result = await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.anthropic_messages)

    assert result is not None
    assert result["litellm_metadata"] is litellm_metadata
    assert litellm_metadata["compression_savings"] == {
        "tokens_before": 12000,
        "tokens_after": 5000,
        "tokens_saved": 7000,
        "source": "compression_interception",
    }
    assert litellm_metadata["user_api_key"] == "hashed-key"


@pytest.mark.asyncio
async def test_pre_call_hook_creates_litellm_metadata_when_absent(monkeypatch):
    """SDK-direct calls have no litellm_metadata dict yet; the hook creates it."""
    logger = CompressionInterceptionLogger()
    monkeypatch.setattr(
        "litellm.integrations.compression_interception.handler.compress",
        lambda **kwargs: _stub_compress_result(300, 100, {"k": "v"}),
    )

    kwargs = {
        "model": "claude-sonnet-5",
        "messages": [{"role": "user", "content": "ctx"}],
    }

    result = await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.anthropic_messages)

    assert result is not None
    assert result["litellm_metadata"]["compression_savings"]["tokens_saved"] == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "original_tokens,compressed_tokens",
    [
        (None, 5000),
        (12000, None),
        ("12000", 5000),
        (12000, "5000"),
        (True, 5000),
        (5000, 12000),
        (12000, -1),
    ],
)
async def test_pre_call_hook_invalid_token_counts_fail_open(monkeypatch, original_tokens, compressed_tokens):
    """Invalid token counts must never crash the request; savings simply are not recorded."""
    logger = CompressionInterceptionLogger()
    monkeypatch.setattr(
        "litellm.integrations.compression_interception.handler.compress",
        lambda **kwargs: _stub_compress_result(original_tokens, compressed_tokens, {"k": "v"}),
    )

    litellm_metadata = {"user_api_key": "hashed-key"}
    kwargs = {
        "model": "claude-sonnet-5",
        "messages": [{"role": "user", "content": "ctx"}],
        "litellm_metadata": litellm_metadata,
    }

    result = await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.anthropic_messages)

    assert result is not None
    assert "compression_savings" not in litellm_metadata


@pytest.mark.asyncio
async def test_pre_call_hook_no_compression_records_no_savings(monkeypatch):
    """When compression is a no-op (empty cache) nothing is recorded."""
    logger = CompressionInterceptionLogger()
    monkeypatch.setattr(
        "litellm.integrations.compression_interception.handler.compress",
        lambda **kwargs: {
            "messages": [],
            "original_tokens": 100,
            "compressed_tokens": 100,
            "cache": {},
            "tools": [],
            "compression_skipped_reason": "below_trigger",
        },
    )

    litellm_metadata = {"user_api_key": "hashed-key"}
    kwargs = {
        "model": "claude-sonnet-5",
        "messages": [{"role": "user", "content": "small"}],
        "litellm_metadata": litellm_metadata,
    }

    await logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.anthropic_messages)

    assert "compression_savings" not in litellm_metadata


@pytest.mark.asyncio
async def test_pre_call_hook_counts_tokens_off_the_event_loop():
    from tests.unit.litellm_core_utils.event_loop_lag import (
        assert_loop_stayed_free,
        timed_with_loop_lags,
        uncounted_text,
        warm_tokenizer,
    )

    model = "anthropic/claude-fable-5"
    warm_tokenizer(model)
    logger = CompressionInterceptionLogger(compression_trigger=10_000_000)
    messages = [{"role": "user", "content": uncounted_text()}]
    kwargs = {"model": model, "messages": messages}

    result, took, lags = await timed_with_loop_lags(
        lambda: logger.async_pre_call_deployment_hook(kwargs=kwargs, call_type=CallTypes.anthropic_messages)
    )

    assert result is not None
    assert result["messages"] is messages
    assert "tools" not in result
    assert_loop_stayed_free(took, lags)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_choice", "retrieval_entry"),
    [
        (
            {"type": "allowed_tools", "mode": "required", "tools": [{"type": "function", "name": "existing_tool"}]},
            {"type": "function", "name": "litellm_content_retrieve"},
        ),
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {"mode": "auto", "tools": [{"type": "function", "function": {"name": "existing_tool"}}]},
            },
            {"type": "function", "function": {"name": "litellm_content_retrieve"}},
        ),
    ],
)
async def test_pre_call_hook_lets_an_allowed_tools_choice_allow_the_retrieval_tool_it_adds(
    monkeypatch, tool_choice, retrieval_entry
):
    monkeypatch.setattr(
        "litellm.integrations.compression_interception.handler.compress",
        lambda **_: {
            "messages": [{"role": "user", "content": "stubbed"}],
            "original_tokens": 12000,
            "compressed_tokens": 5000,
            "cache": {"auth.py": "full file content"},
            "tools": [{"type": "function", "function": {"name": "litellm_content_retrieve", "parameters": {}}}],
        },
    )

    result = await CompressionInterceptionLogger().async_pre_call_deployment_hook(
        kwargs={
            "model": "anthropic/claude-sonnet-4-5",
            "messages": [{"role": "user", "content": "very large context"}],
            "tools": [{"type": "function", "function": {"name": "existing_tool", "parameters": {"type": "object"}}}],
            "tool_choice": tool_choice,
        },
        call_type=CallTypes.anthropic_messages,
    )

    assert result is not None
    entries = result["tool_choice"].get("tools") or result["tool_choice"]["allowed_tools"]["tools"]
    assert entries[-1] == retrieval_entry
    assert entries[:-1] == (tool_choice.get("tools") or tool_choice["allowed_tools"]["tools"])


def _route_that_answers_retrieval(model: str, kwargs: Mapping[str, object]) -> bool:
    return True


def _notes(topic: str, sentence: str) -> dict[str, object]:
    return {"role": "user", "content": f"Notes on {topic}: " + sentence * 60}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("binding_row", "deployment_params"),
    [
        ("gpt-4o", {"model": "gpt-4o"}),
        ("azure/gpt-4o", {"model": "gpt-4o", "custom_llm_provider": "azure"}),
        ("azure/gpt-4o", {"model": "azure/my-deployment", "base_model": "azure/gpt-4o"}),
        ("azure/gpt-4o", {"model": "azure/my-deployment", "model_info": {"base_model": "azure/gpt-4o"}}),
        ("azure/gpt-4o", {"model": "gpt-4o", "model_info": {"supports_thinking_block_binding": True}}),
    ],
)
async def test_follow_up_resends_the_compressed_history_its_replayed_thinking_was_generated_after(
    monkeypatch: pytest.MonkeyPatch, binding_row: str, deployment_params: dict[str, object]
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", False)
    write_cost_map_field(monkeypatch, binding_row, "supports_thinking_block_binding", True)
    logger: Final = CompressionInterceptionLogger(
        compression_trigger=2000, compression_target=1000, route_answers_retrieval=_route_that_answers_retrieval
    )
    client_tools: Final = [
        {"name": "get_weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}
    ]
    turn_one: Final = [
        _notes("gardening", "Tomatoes need six hours of sun and deep watering twice a week. "),
        {"role": "assistant", "content": "Noted the gardening notes."},
        _notes("medieval history", "The Hanseatic League tied Baltic trading towns together. "),
        {"role": "assistant", "content": "Noted the history notes."},
        _notes("astronomy", "Jupiter's Great Red Spot is a storm wider than Earth. "),
        {"role": "assistant", "content": "Noted the astronomy notes."},
        {"role": "user", "content": "Think about which city I mean, the capital of France, then call get_weather."},
    ]
    model_turn: Final = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "The capital of France is Paris.", "signature": "sig-bound-to-turn-one"},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
        ],
    }
    tool_result: Final = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Sunny"}],
    }
    answer: Final = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "It is sunny in Paris.", "signature": "sig-bound-to-turn-two"},
            {"type": "text", "text": "Paris is sunny."},
        ],
    }
    question: Final = {"role": "user", "content": "And what did my astronomy notes say?"}

    sent_turn_one: Final = await logger.async_pre_call_deployment_hook(
        kwargs={**deployment_params, "messages": list(turn_one), "tools": list(client_tools)},
        call_type=CallTypes.anthropic_messages,
    )
    sent_turn_two: Final = await logger.async_pre_call_deployment_hook(
        kwargs={**deployment_params, "messages": [*turn_one, model_turn, tool_result], "tools": list(client_tools)},
        call_type=CallTypes.anthropic_messages,
    )
    sent_turn_three: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            **deployment_params,
            "messages": [*turn_one, model_turn, tool_result, answer, question],
            "tools": list(client_tools),
        },
        call_type=CallTypes.anthropic_messages,
    )

    assert sent_turn_one is not None and sent_turn_two is not None and sent_turn_three is not None
    assert sent_turn_one["messages"] != turn_one
    assert sent_turn_two["messages"] == [*sent_turn_one["messages"], model_turn, tool_result]
    assert sent_turn_three["messages"] == [*sent_turn_two["messages"], answer, question]
    assert sent_turn_two["tools"] == sent_turn_one["tools"]
    assert sent_turn_three["tools"] == sent_turn_one["tools"]


_MESSAGES: Final = TypeAdapter(list[dict[str, object]])
_MODEL_INFO: Final = TypeAdapter(dict[str, object])
_SAVINGS_METADATA: Final = TypeAdapter(dict[str, CompressionSavingsMetadata])


def _reported_tokens_after(request: Mapping[str, object]) -> int | None:
    metadata: Final = request.get("litellm_metadata")
    if metadata is None:
        return None
    return _SAVINGS_METADATA.validate_python(metadata)["compression_savings"]["tokens_after"]


def _quote_round(turn: int, words: int, thinking: bool = True) -> tuple[dict[str, object], dict[str, object]]:
    thought: Final = {"type": "thinking", "thinking": f"Fetch quote {turn}.", "signature": f"sig-{turn}"}
    tool_use: Final = {"type": "tool_use", "id": f"toolu_{turn}", "name": "get_quote", "input": {"lane": turn}}
    return (
        {"role": "assistant", "content": [thought, tool_use] if thinking else [tool_use]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": f"toolu_{turn}", "content": f"Lane {turn} pallet quote. " * words}
            ],
        },
    )


def _replayed_signatures(messages: list[dict[str, object]]) -> Iterator[tuple[int, object]]:
    for index, message in enumerate(messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in _MESSAGES.validate_python(content):
            if block.get("type") == "thinking":
                yield index, block.get("signature")


def _replays_against_another_history(
    request: tuple[list[dict[str, object]], object], produced_after: Mapping[object, tuple[list[dict[str, object]], object]]
) -> bool:
    messages, tools = request
    return any((messages[:index], tools) != produced_after[signature] for index, signature in _replayed_signatures(messages))


@pytest.mark.asyncio
async def test_session_whose_thinking_was_dropped_never_replays_it_against_another_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)
    logger: Final = CompressionInterceptionLogger(
        compression_trigger=3000, compression_target=1500, route_answers_retrieval=_route_that_answers_retrieval
    )
    client_tools: Final = [
        {"name": "get_quote", "input_schema": {"type": "object", "properties": {"lane": {"type": "integer"}}}}
    ]
    task: Final = {"role": "user", "content": "Collect a freight quote for every lane, one tool call at a time."}
    session: Final = [task, *_quote_round(1, 450), *_quote_round(2, 450), *_quote_round(3, 15)]

    requests: Final = [
        await logger.async_pre_call_deployment_hook(
            kwargs={"model": "gpt-4o", "messages": session[:length], "tools": list(client_tools)},
            call_type=CallTypes.anthropic_messages,
        )
        for length in (1, 3, 5, 7)
    ]
    sent: Final = [(_MESSAGES.validate_python(request["messages"]), request["tools"]) for request in requests if request]
    produced_after: Final = {f"sig-{turn}": sent[turn - 1] for turn in (1, 2, 3)}

    assert len(sent) == 4
    assert sent[2][0] != session[:5]
    assert [message for message in sent[3][0] if message["role"] == "assistant"] == [
        _quote_round(turn, words, thinking=False)[0] for turn, words in ((1, 450), (2, 450), (3, 15))
    ]
    assert sent[3][0][-1] == _quote_round(3, 15)[1]
    assert not any(_replays_against_another_history(request, produced_after) for request in sent)
    assert [_reported_tokens_after(request) for request in requests if request][2:] == [
        token_counter(model="gpt-4o", messages=messages) for messages, _ in sent[2:]
    ]


@pytest.mark.asyncio
async def test_a_deployment_that_turns_thinking_binding_off_compresses_its_follow_up_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_cost_map_field(monkeypatch, "gpt-4o", "supports_thinking_block_binding", True)
    logger: Final = CompressionInterceptionLogger(
        compression_trigger=2000, compression_target=1000, route_answers_retrieval=_route_that_answers_retrieval
    )
    model_turn: Final = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "The capital of France is Paris.", "signature": "sig"},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
        ],
    }
    tool_result: Final = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Rainy all week in Paris. " * 300}],
    }

    notes: Final = _notes("gardening", "Tomatoes need six hours of sun and deep watering twice a week. ")

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "gpt-4o",
            "model_info": {"supports_thinking_block_binding": False},
            "messages": [
                notes,
                {"role": "assistant", "content": "Noted the gardening notes."},
                {"role": "user", "content": "Think about the capital of France, then call get_weather."},
                model_turn,
                tool_result,
            ],
        },
        call_type=CallTypes.anthropic_messages,
    )

    assert sent is not None
    assert notes not in _MESSAGES.validate_python(sent["messages"])
    assert model_turn in _MESSAGES.validate_python(sent["messages"])


_WEATHER_REPORT: Final = "Wind gusts reach 47 km/h from the north-northwest.\n" * 150
_LONG_SESSION: Final = (
    {"role": "user", "content": "Check the weather in Paris."},
    {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}],
    },
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": _WEATHER_REPORT}]},
    {"role": "assistant", "content": "Bring a jacket."},
    {"role": "user", "content": "History notes:\n" + "The Hanseatic League tied Baltic trading towns together.\n" * 200},
    {"role": "assistant", "content": "Noted the history notes."},
    {"role": "user", "content": "Which month should I book the plumber for?"},
)


async def _left_out_weather_result(deployment: Mapping[str, object]) -> tuple[object, bool, bool]:
    logger: Final = CompressionInterceptionLogger(compression_trigger=1000, compression_target=500)
    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={**deployment, "messages": list(_LONG_SESSION)},
        call_type=CallTypes.anthropic_messages,
    )
    if sent is None:
        return _WEATHER_REPORT, False, True
    forwarded: Final = _MESSAGES.validate_python(sent["messages"])
    offered_tools: Final = _MESSAGES.validate_python(sent.get("tools", []))
    assert forwarded[1] == _LONG_SESSION[1]
    sent_result: Final = _MESSAGES.validate_python(forwarded[2]["content"])[0]["content"]
    offers_retrieval: Final = any(tool.get("name") == "litellm_content_retrieve" for tool in offered_tools)
    return sent_result, offers_retrieval, forwarded == list(_LONG_SESSION)


_KNOWN_WINDOW: Final = {"max_input_tokens": 1_000_000}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "retrieval_offered", "results_stubbed"),
    [
        ({"model": "anthropic/claude-haiku-5-5"}, True, True),
        ({"model": "bedrock/us.anthropic.claude-sonnet-4-5"}, True, True),
        (
            {"model": "openai/gpt-5.5", "model_info": {**_KNOWN_WINDOW, "supported_endpoints": ["/v1/messages"]}},
            True,
            True,
        ),
        ({"model": "openai/gpt-5.5", "model_info": _KNOWN_WINDOW}, False, False),
        ({"model": "gemini/gemini-3-pro", "model_info": _KNOWN_WINDOW}, False, False),
        ({"model": "openai/my-company-finetune"}, False, False),
        ({"model": "anthropic/claude-haiku-5-5", "model_info": {"supports_thinking_block_binding": True}}, False, False),
        (
            {
                "model": "anthropic/claude-haiku-5-5",
                "thinking": {"type": "disabled"},
                "model_info": {"supports_thinking_block_binding": True},
            },
            True,
            True,
        ),
        ({"model": "anthropic/claude-haiku-5-5", "stream": True}, False, False),
        (
            {"model": "anthropic/claude-haiku-5-5", "stream": True, "thinking": {"type": "enabled", "budget_tokens": 2048}},
            False,
            False,
        ),
        ({"model": "anthropic/claude-haiku-5-5", "stream": True, "thinking": {"type": "disabled"}}, True, True),
    ],
)
async def test_a_left_out_tool_result_is_stubbed_only_where_the_proxy_can_safely_read_it_back(
    deployment: dict[str, object], retrieval_offered: bool, results_stubbed: bool
) -> None:
    sent_result, offers_retrieval, sent_unchanged = await _left_out_weather_result(deployment)

    assert offers_retrieval is retrieval_offered
    assert (sent_result != _WEATHER_REPORT) is results_stubbed
    assert sent_unchanged is not retrieval_offered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_params",
    [
        {},
        {"stream": True},
        {"stream": True, "thinking": {"type": "enabled", "budget_tokens": 2048}},
    ],
)
async def test_a_github_copilot_request_keeps_its_tool_result_whole_and_is_offered_no_retrieval_tool(
    request_params: dict[str, object],
) -> None:
    request: Final = {
        "model": "github_copilot/claude-sonnet-4-5",
        "litellm_credential_name": "copilot-team",
        "github_copilot_auth_type": "per_user_oauth",
        **request_params,
        "messages": list(_LONG_SESSION),
    }
    logger: Final = CompressionInterceptionLogger(compression_trigger=1000, compression_target=500)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={**request, "messages": list(_LONG_SESSION)}, call_type=CallTypes.anthropic_messages
    )

    assert sent == request


_ONE_LINE_EXPORT: Final = "".join(f"record {i} shipped; " for i in range(6_000))


def _listing(topic: str) -> str:
    return "\n".join(f"{topic} alpha bravo charlie delta echo foxtrot golf hotel {line}" for line in range(400))


def _tool_exchange(tool_use_id: str, result: str) -> tuple[dict[str, object], ...]:
    return (
        {"role": "assistant", "content": [{"type": "tool_use", "id": tool_use_id, "name": "search", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": result}]},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_input_tokens", "chit_chat_turns", "cut_by_characters"),
    [(48_000, 3, False), (20_000, 3, True), (20_000, 0, True)],
    ids=["request_past_half_the_window_but_fits_it", "request_past_the_window", "lone_paste_past_the_window"],
)
async def test_a_github_copilot_request_cuts_a_long_line_by_characters_only_when_it_would_overflow(
    max_input_tokens: int, chit_chat_turns: int, cut_by_characters: bool
) -> None:
    chit_chat: Final = tuple(
        {"role": "user", "content": f"chit chat about weather number {i} " * 200} for i in range(chit_chat_turns)
    )
    logger: Final = CompressionInterceptionLogger(compression_trigger=5000, compression_target=2000)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "github_copilot/claude-sonnet-4-5",
            "litellm_credential_name": "copilot-team",
            "github_copilot_auth_type": "per_user_oauth",
            "model_info": {"max_input_tokens": max_input_tokens},
            "messages": [
                *chit_chat,
                *(({"role": "assistant", "content": "ok"},) if chit_chat else ()),
                {"role": "user", "content": _ONE_LINE_EXPORT},
                {"role": "assistant", "content": "got it"},
                {"role": "user", "content": "which record shipped"},
            ],
        },
        call_type=CallTypes.anthropic_messages,
    )

    assert sent is not None
    sent_texts: Final = [str(message.get("content")) for message in _MESSAGES.validate_python(sent["messages"])]
    assert (_ONE_LINE_EXPORT not in sent_texts) is cut_by_characters


_ONE_LINE_EXPORT_PAST_THE_ASSUMED_WINDOW: Final = "".join(f"record {i} shipped; " for i in range(40_000))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "cut_by_characters"),
    [
        ({"model": "openai/my-company-finetune"}, False),
        ({"model": "openrouter/anthropic/claude-sonnet-99"}, False),
        ({"model": "openai/ft:gpt-4o-mini-2024-07-18:my-company::abc123"}, True),
        ({"model": "openai/my-company-finetune", "model_info": {"max_input_tokens": 128_000}}, True),
        (
            {
                "model": "github_copilot/my-company-model",
                "litellm_credential_name": "copilot-team",
                "github_copilot_auth_type": "per_user_oauth",
            },
            False,
        ),
        ({"model": "openai/claude-haiku-5-5"}, False),
        ({"model": "hosted_vllm/claude-haiku-5-5"}, False),
        ({"model": "hosted_vllm/my-company-model", "model_info": {"base_model": "gpt-4o"}}, True),
    ],
    ids=[
        "unmapped_model",
        "unmapped_model_with_a_family_default_window",
        "fine_tune_of_a_mapped_model",
        "declared_window",
        "unmapped_github_copilot_model",
        "openai_compatible_model_named_like_another_providers_model",
        "self_hosted_model_named_like_another_providers_model",
        "base_model_with_a_mapped_window",
    ],
)
async def test_a_route_that_cannot_read_a_cut_back_cuts_a_long_line_only_past_a_known_window(
    deployment: dict[str, object], cut_by_characters: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_cost_map_field(monkeypatch, "ft:gpt-4o-mini-2024-07-18", "max_input_tokens", 128_000)
    write_cost_map_field(monkeypatch, "gpt-4o", "max_input_tokens", 128_000)
    write_cost_map_field(monkeypatch, "claude-haiku-5-5", "max_input_tokens", 1_000_000)
    Router(
        model_list=[
            {
                "model_name": "deployment-under-test",
                "litellm_params": {"model": str(deployment["model"])},
                "model_info": _MODEL_INFO.validate_python(deployment.get("model_info", {})),
            }
        ]
    )
    logger: Final = CompressionInterceptionLogger(compression_trigger=5000, compression_target=2000)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            **deployment,
            "messages": [
                {"role": "user", "content": _ONE_LINE_EXPORT_PAST_THE_ASSUMED_WINDOW},
                {"role": "assistant", "content": "got it"},
                {"role": "user", "content": "which record shipped"},
            ],
        },
        call_type=CallTypes.anthropic_messages,
    )

    sent_texts: Final = (
        [str(message.get("content")) for message in _MESSAGES.validate_python(sent["messages"])] if sent else []
    )
    assert (_ONE_LINE_EXPORT_PAST_THE_ASSUMED_WINDOW not in sent_texts) is cut_by_characters


_COPILOT_SCREENSHOT: Final = {
    "type": "image",
    "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
}


@pytest.mark.asyncio
async def test_a_github_copilot_request_past_an_assumed_window_is_sent_as_before() -> None:
    messages: Final = [
        {
            "role": "user",
            "content": [{"type": "text", "text": _ONE_LINE_EXPORT_PAST_THE_ASSUMED_WINDOW}, _COPILOT_SCREENSHOT],
        },
        {"role": "assistant", "content": "got it"},
        {"role": "user", "content": "which record shipped"},
    ]
    logger: Final = CompressionInterceptionLogger(compression_trigger=5000, compression_target=2000)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "github_copilot/my-company-model",
            "litellm_credential_name": "copilot-team",
            "github_copilot_auth_type": "per_user_oauth",
            "messages": copy.deepcopy(messages),
        },
        call_type=CallTypes.anthropic_messages,
    )

    assert sent is not None
    assert sent["messages"] == messages


def _write_file_exchange(index: int, functions: int = 1_250, narrated: bool = False) -> tuple[dict[str, object], ...]:
    source: Final = "\n".join(f"def function_{index}_{line}():\n    return {line}" for line in range(functions))
    tool_use_id: Final = f"toolu_write_{index}"
    return (
        {
            "role": "assistant",
            "content": [
                *([{"type": "text", "text": f"Writing module {index}."}] if narrated else []),
                {
                    "type": "tool_use",
                    "id": tool_use_id,
                    "name": "write_file",
                    "input": {"path": f"module_{index}.py", "content": source},
                },
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": "written"}]},
    )


@pytest.mark.asyncio
async def test_a_request_whose_old_tool_calls_alone_overflow_the_window_is_sent_within_it() -> None:
    window: Final = 60_000
    logger: Final = CompressionInterceptionLogger(compression_trigger=5000, compression_target=2000)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "anthropic/claude-haiku-5-5",
            "model_info": {"max_input_tokens": window},
            "messages": [
                {"role": "user", "content": "write the project modules"},
                *(message for index in range(6) for message in _write_file_exchange(index)),
                {"role": "user", "content": _ONE_LINE_EXPORT},
                {"role": "assistant", "content": "got it"},
                {"role": "user", "content": "which record shipped"},
            ],
        },
        call_type=CallTypes.anthropic_messages,
    )

    assert sent is not None
    assert token_counter(model="anthropic/claude-haiku-5-5", messages=sent["messages"]) <= window


@pytest.mark.asyncio
async def test_a_github_copilot_session_below_its_window_keeps_its_old_tool_calls() -> None:
    chatter: Final = chain.from_iterable(
        (
            {"role": "user", "content": f"chit chat about the weather on day {day}\n" * 200},
            {"role": "assistant", "content": "ok"},
        )
        for day in range(6)
    )
    messages: Final = [
        *chatter,
        {"role": "user", "content": "write the project modules"},
        *chain.from_iterable(_write_file_exchange(index, functions=120, narrated=True) for index in range(30)),
        {"role": "user", "content": "which module defines function_3_7"},
    ]
    logger: Final = CompressionInterceptionLogger(compression_trigger=20_000, compression_target=14_000)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "github_copilot/my-company-model",
            "model_info": {"max_input_tokens": 900_000},
            "messages": copy.deepcopy(messages),
        },
        call_type=CallTypes.anthropic_messages,
    )

    blocks: Final = chain.from_iterable(
        _MESSAGES.validate_python(message["content"])
        for message in _MESSAGES.validate_python(sent["messages"] if sent else messages)
        if isinstance(message.get("content"), list)
    )
    tool_call_ids: Final = [block.get("id") for block in blocks if block.get("type") == "tool_use"]
    assert tool_call_ids == [f"toolu_write_{index}" for index in range(30)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "request_sent_whole"),
    [("anthropic/claude-haiku-5-5", True), ("github_copilot/claude-sonnet-4-5", False)],
    ids=["anthropic", "github copilot compressed as before"],
)
async def test_the_users_request_is_kept_whole_past_tool_results_on_every_route_but_github_copilot(
    model: str, request_sent_whole: bool
) -> None:
    request: Final = "Fix the billing invoice ledger. Do not touch the production database."
    messages: Final = [
        {"role": "user", "content": request},
        *_tool_exchange("toolu_1", _listing("old listing")),
        *_tool_exchange("toolu_2", _listing("new listing")),
    ]
    half_a_listing: Final = token_counter(model="gpt-4o", text=_listing("new listing")) // 2
    logger: Final = CompressionInterceptionLogger(compression_trigger=half_a_listing, compression_target=half_a_listing)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={"model": model, "messages": messages}, call_type=CallTypes.anthropic_messages
    )

    assert sent is not None
    sent_messages: Final = TypeAdapter(list[dict[str, object]]).validate_python(sent["messages"])
    assert sent_messages != messages
    assert (sent_messages[0]["content"] == request) is request_sent_whole


@pytest.mark.asyncio
async def test_an_opencode_subagent_report_is_not_taken_for_the_users_request() -> None:
    ask: Final = "Fix the rounding in the billing ledger. Never edit the production database."
    report: Final = "\n".join(("<task_result>", _listing("subagent report"), "</task_result>"))
    messages: Final = [
        {"role": "user", "content": ask},
        {"role": "assistant", "content": "I asked a subagent to look into it."},
        {"role": "user", "content": report},
        *_tool_exchange("toolu_1", "billing ledger rounding"),
    ]
    half_a_report: Final = token_counter(model="gpt-4o", text=report) // 2
    logger: Final = CompressionInterceptionLogger(compression_trigger=half_a_report, compression_target=half_a_report)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "anthropic/claude-haiku-5-5",
            "messages": messages,
            "litellm_metadata": {"user_agent": "opencode/1.2.0"},
        },
        call_type=CallTypes.anthropic_messages,
    )

    assert sent is not None
    sent_messages: Final = TypeAdapter(list[dict[str, object]]).validate_python(sent["messages"])
    assert sent_messages[0]["content"] == ask
    assert sent_messages[2]["content"] != report


@pytest.mark.asyncio
@pytest.mark.parametrize("thinks_by_default", [False, True])
async def test_a_streamed_request_reads_stubs_back_unless_its_model_thinks_by_default(
    monkeypatch: pytest.MonkeyPatch, thinks_by_default: bool
) -> None:
    write_cost_map_field(monkeypatch, "claude-haiku-4-5", "thinking_on_by_default", thinks_by_default)

    sent_result, offers_retrieval, _sent_unchanged = await _left_out_weather_result(
        {"model": "anthropic/claude-haiku-4-5", "stream": True}
    )

    assert offers_retrieval is not thinks_by_default
    assert (sent_result != _WEATHER_REPORT) is not thinks_by_default


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("custom_deployment", "catalog_deployment"),
    [
        ({"model": "azure/my-gpt-prod", "model_info": {"base_model": "azure/gpt-5.5"}}, {"model": "azure/gpt-5.5"}),
        (
            {"model": "anthropic/house-model", "stream": True, "model_info": {"base_model": "claude-haiku-4-5"}},
            {"model": "anthropic/claude-haiku-4-5", "stream": True},
        ),
    ],
)
async def test_a_custom_named_deployment_is_compressed_like_the_base_model_it_names(
    monkeypatch: pytest.MonkeyPatch, custom_deployment: dict[str, object], catalog_deployment: dict[str, object]
) -> None:
    write_cost_map_field(monkeypatch, "azure/gpt-5.5", "max_input_tokens", 1_000_000)
    write_cost_map_field(monkeypatch, "claude-haiku-4-5", "thinking_on_by_default", True)

    catalog_outcome: Final = await _left_out_weather_result(catalog_deployment)

    assert catalog_outcome == (_WEATHER_REPORT, False, True)
    assert await _left_out_weather_result(custom_deployment) == catalog_outcome


@pytest.mark.asyncio
async def test_an_unmapped_native_model_keeps_a_left_out_image_until_a_typical_window_could_overflow() -> None:
    floor_plan: Final = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Here is the floor plan.\n" + "The hallway carpet is beige wool.\n" * 200},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo" * 400}},
        ],
    }
    logger: Final = CompressionInterceptionLogger(compression_trigger=1000, compression_target=500)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={"model": "anthropic/house-model", "messages": [floor_plan, *_LONG_SESSION[1:]]},
        call_type=CallTypes.anthropic_messages,
    )

    assert sent is not None
    forwarded: Final = _MESSAGES.validate_python(sent["messages"])
    assert forwarded[4] != _LONG_SESSION[4]
    assert forwarded[0] == floor_plan


@pytest.mark.asyncio
async def test_a_session_of_only_screenshots_past_the_window_share_goes_out_with_them_stubbed() -> None:
    screenshot: Final = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo" * 4000},
    }
    session: Final = [
        {"role": "user", "content": "Take a screenshot of each page."},
        *(
            turn
            for page in range(6)
            for turn in (
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": f"toolu_{page}", "name": "screenshot", "input": {"page": page}}
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": f"toolu_{page}", "content": [screenshot]}],
                },
            )
        ),
        {"role": "assistant", "content": "I took six screenshots."},
        {"role": "user", "content": "Which month should I book the plumber for?"},
    ]
    logger: Final = CompressionInterceptionLogger(compression_trigger=1000, compression_target=500)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={
            "model": "anthropic/claude-haiku-4-5",
            "model_info": {"max_input_tokens": 4000},
            "messages": list(session),
        },
        call_type=CallTypes.anthropic_messages,
    )

    assert sent is not None
    forwarded: Final = _MESSAGES.validate_python(sent["messages"])
    assert forwarded[1] == session[1]
    assert forwarded[2] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_0",
                "content": [{"type": "text", "text": UNREADABLE_TOOL_RESULT_STUB}],
            }
        ],
    }
    assert "tools" not in sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [
        {"model": "openai/gpt-5.5"},
        {"model": "anthropic/claude-haiku-4-5", "stream": True, "thinking": {"type": "enabled", "budget_tokens": 1024}},
    ],
)
async def test_a_route_left_whole_is_still_compressed_once_its_request_overflows_the_window(
    deployment: dict[str, object],
) -> None:
    fits: Final = await _left_out_weather_result({**deployment, "model_info": {"max_input_tokens": 1_000_000}})
    overflowing: Final = CompressionInterceptionLogger(compression_trigger=1000, compression_target=500)

    sent: Final = await overflowing.async_pre_call_deployment_hook(
        kwargs={**deployment, "model_info": {"max_input_tokens": 3000}, "messages": list(_LONG_SESSION)},
        call_type=CallTypes.anthropic_messages,
    )

    assert fits == (_WEATHER_REPORT, False, True)
    assert sent is not None
    forwarded: Final = _MESSAGES.validate_python(sent["messages"])
    assert _LONG_SESSION[2] not in forwarded, "the long tool result was sent whole"
    assert token_counter(model="gpt-4o", messages=forwarded) < 2000


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [
        {"model": "openai/gpt-5.5"},
        {"model": "anthropic/claude-haiku-4-5", "stream": True, "thinking": {"type": "enabled", "budget_tokens": 1024}},
    ],
)
async def test_a_route_left_whole_is_not_offered_the_retrieval_tool_when_its_overflowing_request_is_compressed(
    deployment: dict[str, object],
) -> None:
    session: Final = [
        _notes("gardening", "Tomatoes need six hours of sun and deep watering twice a week. "),
        {"role": "assistant", "content": "Noted the gardening notes."},
        _notes("medieval history", "The Hanseatic League tied Baltic trading towns together. "),
        {"role": "assistant", "content": "Noted the history notes."},
        _notes("astronomy", "Jupiter's Great Red Spot is a storm wider than Earth. "),
        {"role": "assistant", "content": "Noted the astronomy notes."},
        {"role": "user", "content": "Which month should I book the plumber for?"},
    ]
    logger: Final = CompressionInterceptionLogger(compression_trigger=1000, compression_target=500)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={**deployment, "model_info": {"max_input_tokens": 1500}, "messages": list(session)},
        call_type=CallTypes.anthropic_messages,
    )

    assert sent is not None
    assert token_counter(model="gpt-4o", messages=_MESSAGES.validate_python(sent["messages"])) < 1000
    assert "tools" not in sent


@pytest.mark.asyncio
async def test_kept_tool_calls_that_alone_overflow_the_window_are_dropped_as_before() -> None:
    edit_call: Final = {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_edit",
                "name": "edit_file",
                "input": {"new_content": "The Hanseatic League tied Baltic trading towns together.\n" * 300},
            }
        ],
    }
    session: Final = [
        {"role": "user", "content": "Rewrite the history page."},
        edit_call,
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_edit", "content": "Applied the edit to one line.\n" * 120}
            ],
        },
        {"role": "assistant", "content": "Rewritten."},
        {"role": "user", "content": "History notes:\n" + "Lübeck led the league for three centuries.\n" * 200},
        {"role": "assistant", "content": "Noted the history notes."},
        {"role": "user", "content": "Which month should I book the plumber for?"},
    ]
    logger: Final = CompressionInterceptionLogger(compression_trigger=1000, compression_target=500)

    sent: Final = await logger.async_pre_call_deployment_hook(
        kwargs={"model": "anthropic/claude-haiku-4-5", "model_info": {"max_input_tokens": 3000}, "messages": session},
        call_type=CallTypes.anthropic_messages,
    )

    assert sent is not None
    forwarded: Final = _MESSAGES.validate_python(sent["messages"])
    assert edit_call not in forwarded, "the oversized tool call was sent whole"
    assert token_counter(model="gpt-4o", messages=forwarded) < 2000
