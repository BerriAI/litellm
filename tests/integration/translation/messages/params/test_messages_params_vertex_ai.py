from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.messages.bases.vertex_ai import CLAUDE_OPUS_5_5_TEST_CASE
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


def _rejected_unless_dropped(error_message: str) -> ParamContract:
    return ParamContract(
        drop_params_off=Rejected(f"litellm.UnsupportedParamsError: {error_message}"), drop_params_on=Forwarded({})
    )


def _unsupported_by_model(reason: str) -> ParamContract:
    return _rejected_unless_dropped(f"claude-opus-5-5@default does not support {reason} {_HOW_TO_DROP}")


def _unsupported_by_vertex(param: str) -> ParamContract:
    return _rejected_unless_dropped(
        f"{param} is not supported for provider vertex_ai. Send the request without {param}, or set drop_params to "
        "drop it"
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
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 1024,
        "stream": False,
        "anthropic_version": "vertex-2023-10-16",
    },
)

CLAUDE_OPUS_5_5_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "max_tokens": _forwarded({"max_tokens": 64}),
    "metadata": _forwarded({"metadata": {"user_id": "synthetic-end-user"}}),
    "stop_sequences": _forwarded({"stop_sequences": ["END", "STOP"]}),
    "system": _forwarded({"system": [{"type": "text", "text": "You are a terse assistant."}]}),
    "temperature": _unsupported_by_model("temperature=0.4. Only temperature=1 is supported."),
    "top_p": _unsupported_by_model("top_p=0.9."),
    "top_k": _unsupported_by_model("top_k=5."),
    "thinking": _forwarded({"thinking": {"type": "adaptive"}}),
    "reasoning_effort": _forwarded(
        {"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "low"}}
    ),
    "output_config": _forwarded({"output_config": {"effort": "low"}}),
    "output_format": _forwarded(
        {
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {"greeting": {"type": "string"}},
                        "required": ["greeting"],
                        "additionalProperties": False,
                    },
                }
            }
        }
    ),
    "tools": _forwarded({"tools": [_WEATHER_TOOL]}),
    "tool_choice": ParamContract(
        drop_params_off=Rejected(
            "litellm.UnsupportedParamsError: claude-opus-5-5@default does not support forced tool use "
            "(tool_choice='required' or a named tool). Use tool_choice='auto' and tell the model in the prompt when "
            "to call the tool, or set `litellm.drop_params = True` to downgrade to 'auto' automatically."
        ),
        drop_params_on=Forwarded({"tools": [_WEATHER_TOOL], "tool_choice": {"type": "auto"}}),
    ),
    "mcp_servers": _unsupported_by_vertex("mcp_servers"),
    "container": ParamContract(
        drop_params_off=Rejected(
            "litellm.UnsupportedParamsError: container is not supported for provider vertex_ai. Send the request "
            "without container, or set drop_params to drop it"
        ),
        drop_params_on=Forwarded({"tools": [{"type": "code_execution_20250825", "name": "code_execution"}]}),
    ),
    "context_management": _forwarded(
        {"context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}},
        beta="context-management-2025-06-27",
    ),
    "compaction": _forwarded({"compaction": {"type": "summarize"}}, beta="compact-2026-09-04"),
    "cache_control": _forwarded({"cache_control": {"type": "ephemeral"}}),
    "service_tier": _unsupported_by_model("service_tier='auto'."),
    "speed": _unsupported_by_model("speed='fast'."),
    "inference_geo": _unsupported_by_vertex("inference_geo"),
    "safeguards": _forwarded({"safeguards": [{"type": "dangerous_tool_use"}]}, beta="dangerous-tool-use-2026-09-03"),
    "thread": ParamContract(
        drop_params_off=Rejected(
            "litellm.BadRequestError: message threads are not supported for provider vertex_ai. Send the request "
            "without thread, or set drop_params to serve it without a server-side thread",
            {"error_code": "thread_unsupported_request"},
        ),
        drop_params_on=Forwarded({}),
    ),
    "resumption": _unsupported_by_vertex("resumption"),
    "server_timeout_minutes": _unsupported_by_vertex("server_timeout_minutes"),
    "diagnostics": _unsupported_by_vertex("diagnostics"),
}

KNOWN_BUGS: Final[Mapping[str, str]] = {
    "tool_choice": "a forced tool_choice reaches Vertex unchanged with or without drop_params, and Claude Opus 5.5 "
    'answers 400 `tool_choice: type "tool" and "any" are not supported for this model.` Chat Completions '
    "rejects it before the provider call and downgrades it to auto under drop_params",
    "mcp_servers": "`mcp_servers` reaches Vertex unchanged with or without drop_params, and Vertex answers 400 "
    "`mcp_servers: Extra inputs are not permitted`",
    "container": "`container` reaches Vertex unchanged with or without drop_params, and Vertex answers 400 "
    "`container: Extra inputs are not permitted`",
    "inference_geo": "`inference_geo` reaches Vertex unchanged with or without drop_params, and Vertex answers 400 "
    "`inference_geo: Extra inputs are not permitted`",
}

_SILENTLY_DROPPED: Final = "is removed from the Vertex request without drop_params, and the caller gets a 200"
KNOWN_BUGS_UNLESS_DROPPED: Final[Mapping[str, str]] = {
    "service_tier": f"`service_tier` {_SILENTLY_DROPPED}",
    "resumption": f"`resumption` {_SILENTLY_DROPPED}",
    "server_timeout_minutes": f"`server_timeout_minutes` {_SILENTLY_DROPPED}",
    "thread": "`thread` is rejected before the provider call, but the 400 message is a serialized error envelope "
    "prefixed with `litellm.BadRequestError: Vertex_aiException BadRequestError - ` nested inside the caller's "
    "error envelope",
}


def test_param_table_covers_every_anthropic_messages_param() -> None:
    assert (
        anthropic_messages_optional_param_keys() - STREAMING_PARAMS
        == set(MESSAGES_PARAMS)
        == set(CLAUDE_OPUS_5_5_PARAM_CONTRACTS)
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", MESSAGES_PARAMS)
def test_messages_params_vertex_ai_claude_opus_5_5(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in KNOWN_BUGS:
        pytest.skip(f"BUG: {KNOWN_BUGS[param]}")
    if not drop_params and param in KNOWN_BUGS_UNLESS_DROPPED:
        pytest.skip(f"BUG: {KNOWN_BUGS_UNLESS_DROPPED[param]}")
    assert_param_contract(
        CLAUDE_OPUS_5_5_PARAMS_BASE, param, CLAUDE_OPUS_5_5_PARAM_CONTRACTS[param], drop_params, gateway, provider
    )
