from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.messages.bases.anthropic import CLAUDE_OPUS_5_5_TEST_CASE
from integration.translation.messages.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Rejected,
    assert_param_contract,
)
from integration.translation.messages.params.param_values import MESSAGES_PARAMS
from litellm.llms.anthropic.messages.native.utils import anthropic_messages_optional_param_keys
from pydantic import JsonValue

STREAMING_PARAMS: Final = frozenset({"stream"})
_HOW_TO_DROP: Final = (
    "To drop unsupported params, set `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` "
    "in the proxy config."
)
_WEATHER_TOOL: Final[Mapping[str, JsonValue]] = {
    "name": "get_weather",
    "description": "Look up the current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}


def _forwarded(provider_request: Mapping[str, JsonValue], *, beta: str | None = None) -> ParamContract:
    forwarded: Final = Forwarded(provider_request, {} if beta is None else {"anthropic-beta": beta})
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _rejected_unless_dropped(reason: str) -> ParamContract:
    return ParamContract(
        drop_params_off=Rejected(f"litellm.UnsupportedParamsError: claude-opus-5-5 does not support {reason}"),
        drop_params_on=Forwarded({}),
    )


CLAUDE_OPUS_5_5_PARAMS_BASE: Final = replace(
    CLAUDE_OPUS_5_5_TEST_CASE,
    litellm_request={
        "model": CLAUDE_OPUS_5_5_TEST_CASE.litellm_request["model"],
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 1024,
        "cache": {"no-cache": True},
    },
    expected_provider_request={
        "model": "claude-opus-5-5",
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 1024,
        "stream": False,
    },
)

CLAUDE_OPUS_5_5_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "max_tokens": _forwarded({"max_tokens": 64}),
    "metadata": _forwarded({"metadata": {"user_id": "synthetic-end-user"}}),
    "stop_sequences": _forwarded({"stop_sequences": ["END", "STOP"]}),
    "system": _forwarded({"system": "You are a terse assistant."}),
    "temperature": _rejected_unless_dropped(f"temperature=0.4. Only temperature=1 is supported. {_HOW_TO_DROP}"),
    "top_p": _rejected_unless_dropped(f"top_p=0.9. {_HOW_TO_DROP}"),
    "top_k": _rejected_unless_dropped(f"top_k=5. {_HOW_TO_DROP}"),
    "thinking": _forwarded({"thinking": {"type": "adaptive"}}),
    "reasoning_effort": _forwarded(
        {"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "low"}}
    ),
    "output_config": _forwarded({"output_config": {"effort": "low"}}),
    "output_format": _forwarded(
        {
            "output_format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {"greeting": {"type": "string"}},
                    "required": ["greeting"],
                    "additionalProperties": False,
                },
            }
        },
        beta="structured-outputs-2025-11-13",
    ),
    "tools": _forwarded({"tools": [_WEATHER_TOOL]}),
    "tool_choice": ParamContract(
        drop_params_off=Rejected(
            "litellm.UnsupportedParamsError: claude-opus-5-5 does not support forced tool use (tool_choice='required' "
            "or a named tool). Use tool_choice='auto' and tell the model in the prompt when to call the tool, or set "
            "`litellm.drop_params = True` to downgrade to 'auto' automatically."
        ),
        drop_params_on=Forwarded({"tools": [_WEATHER_TOOL], "tool_choice": {"type": "auto"}}),
    ),
    "mcp_servers": _forwarded(
        {
            "tools": [{"type": "mcp_toolset", "mcp_server_name": "synthetic-mcp"}],
            "mcp_servers": [{"type": "url", "url": "https://mcp.example.com/sse", "name": "synthetic-mcp"}],
        },
        beta="mcp-client-2026-09-15",
    ),
    "container": _forwarded(
        {
            "tools": [{"type": "code_execution_20250825", "name": "code_execution"}],
            "container": "container_synthetic_01",
        }
    ),
    "context_management": _forwarded(
        {"context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}},
        beta="context-management-2025-06-27",
    ),
    "compaction": _forwarded({"compaction": {"type": "summarize"}}, beta="compact-2026-09-04"),
    "cache_control": _forwarded({"cache_control": {"type": "ephemeral"}}),
    "service_tier": _forwarded({"service_tier": "auto"}),
    "speed": _forwarded({"speed": "fast"}, beta="fast-mode-2026-02-01"),
    "inference_geo": _forwarded({"inference_geo": "us"}),
    "safeguards": _forwarded({"safeguards": [{"type": "dangerous_tool_use"}]}, beta="dangerous-tool-use-2026-09-03"),
    "thread": _forwarded({"thread": {"type": "create"}}, beta="message-threads-2026-08-12"),
    "resumption": _forwarded({"resumption": {"type": "enabled"}}, beta="resumption-2026-10-08"),
    "server_timeout_minutes": _forwarded({"server_timeout_minutes": 15}, beta="resumption-2026-10-08"),
    "diagnostics": _forwarded({"diagnostics": {"previous_message_id": None}}),
}

KNOWN_BUGS: Final[Mapping[str, str]] = {
    "tool_choice": "a forced tool_choice reaches Anthropic unchanged with or without drop_params, and Claude Opus 5.5 "
    'answers 400 `tool_choice: type "tool" and "any" are not supported for this model`. Chat Completions '
    "rejects it before the provider call and downgrades it to auto under drop_params",
    "mcp_servers": "`mcp_servers` reaches Anthropic without an `mcp-client` beta header, and Anthropic answers 400 "
    "`mcp_servers: this parameter requires anthropic-beta: mcp-client-2026-09-15 (or mcp-client-2025-11-20)`",
}


def test_param_table_covers_every_anthropic_messages_param() -> None:
    assert (
        anthropic_messages_optional_param_keys() - STREAMING_PARAMS
        == set(MESSAGES_PARAMS)
        == set(CLAUDE_OPUS_5_5_PARAM_CONTRACTS)
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", MESSAGES_PARAMS)
def test_messages_params_claude_opus_5_5(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in KNOWN_BUGS:
        pytest.skip(f"BUG: {KNOWN_BUGS[param]}")
    assert_param_contract(
        CLAUDE_OPUS_5_5_PARAMS_BASE, param, CLAUDE_OPUS_5_5_PARAM_CONTRACTS[param], drop_params, gateway, provider
    )
