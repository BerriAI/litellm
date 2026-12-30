from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.messages.bases.vertex_ai import GEMINI_4_ARGON_TEST_CASE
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
_WEATHER_TOOL_SENT_TO_GEMINI: Final[Mapping[str, JsonValue]] = {
    "tools": [
        {
            "function_declarations": [
                {
                    "name": "get_weather",
                    "description": "Look up the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }
            ]
        }
    ]
}


def _translated(provider_request: Mapping[str, JsonValue]) -> ParamContract:
    forwarded: Final = Forwarded(provider_request)
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _generation_config(**settings: JsonValue) -> ParamContract:
    return _translated({"generationConfig": {"max_output_tokens": 1024, **settings}})


def _rejected_unless_dropped(rejected: Rejected) -> ParamContract:
    return ParamContract(drop_params_off=rejected, drop_params_on=Forwarded({}))


NOT_SENT_TO_GEMINI: Final = _translated({})

GEMINI_4_ARGON_PARAMS_BASE: Final = replace(
    GEMINI_4_ARGON_TEST_CASE,
    litellm_request={
        "model": GEMINI_4_ARGON_TEST_CASE.litellm_request["model"],
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 1024,
        "cache": {"no-cache": True},
    },
    expected_provider_request={
        "contents": [{"role": "user", "parts": [{"text": "Say hello."}]}],
        "generationConfig": {"max_output_tokens": 1024},
    },
)

GEMINI_4_ARGON_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "max_tokens": _generation_config(max_output_tokens=64),
    "metadata": _translated({"labels": {"user_id": "synthetic-end-user"}}),
    "stop_sequences": _generation_config(stop_sequences=["END", "STOP"]),
    "system": _translated({"system_instruction": {"parts": [{"text": "You are a terse assistant."}]}}),
    "temperature": _generation_config(temperature=0.4),
    "top_p": _generation_config(top_p=0.9),
    "top_k": _generation_config(top_k=5),
    "thinking": _generation_config(thinkingConfig={"thinkingLevel": "high", "includeThoughts": True}),
    "reasoning_effort": _generation_config(thinkingConfig={"thinkingLevel": "low", "includeThoughts": True}),
    "output_config": _generation_config(thinkingConfig={"thinkingLevel": "low", "includeThoughts": False}),
    "output_format": _generation_config(
        response_mime_type="application/json",
        response_json_schema={
            "type": "object",
            "properties": {"greeting": {"type": "string"}},
            "required": ["greeting"],
            "additionalProperties": False,
        },
    ),
    "tools": _translated(_WEATHER_TOOL_SENT_TO_GEMINI),
    "tool_choice": _translated(
        {
            **_WEATHER_TOOL_SENT_TO_GEMINI,
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowed_function_names": ["get_weather"]}},
        }
    ),
    "mcp_servers": _rejected_unless_dropped(
        Rejected(
            "litellm.UnsupportedParamsError: LiteLLM cannot pass `mcp_servers` to vertex_ai/gemini-4-argon on "
            "vertex_ai, so the MCP server `synthetic-mcp` would not run. To have LiteLLM run it for this model, "
            'register it on the LiteLLM MCP gateway and send a `type: "mcp"` tool with `server_url: '
            '"litellm_proxy/mcp/<server name>"`. To drop `mcp_servers` instead, set `litellm.drop_params=True` or '
            "for proxy:\n\n`litellm_settings:\n drop_params: true`\n"
        )
    ),
    "thread": _rejected_unless_dropped(
        Rejected(
            'litellm.BadRequestError: Vertex_aiException BadRequestError - {"type": "error", "error": {"type": '
            '"invalid_request_error", "message": "message threads are not supported for provider vertex_ai. Send '
            'the request without thread, or set drop_params to serve it without a server-side thread", "details": '
            '{"error_code": "thread_unsupported_request"}}}',
            error_details={"error_code": "thread_unsupported_request"},
        )
    ),
    "context_management": NOT_SENT_TO_GEMINI,
    "cache_control": NOT_SENT_TO_GEMINI,
    "service_tier": NOT_SENT_TO_GEMINI,
    "safeguards": NOT_SENT_TO_GEMINI,
}

_SILENTLY_IGNORED: Final = "Gemini never receives it and the caller gets a 200 with or without drop_params"
KNOWN_BUGS: Final[Mapping[str, str]] = {
    "container": "the `code_execution` server tool is declared to Gemini as a client function with no parameters "
    f"instead of Gemini's own `codeExecution` tool. `container` is silently ignored, {_SILENTLY_IGNORED}",
    "compaction": f"`compaction` is silently ignored, {_SILENTLY_IGNORED}",
    "speed": f"`speed=fast` is silently ignored, {_SILENTLY_IGNORED}",
    "inference_geo": f"`inference_geo=us` is silently ignored, {_SILENTLY_IGNORED}",
    "resumption": f"`resumption` is silently ignored, {_SILENTLY_IGNORED}",
    "server_timeout_minutes": f"`server_timeout_minutes` is silently ignored, {_SILENTLY_IGNORED}",
    "diagnostics": f"`diagnostics` is silently ignored, {_SILENTLY_IGNORED}",
}


def test_param_table_covers_every_anthropic_messages_param() -> None:
    assert not set(GEMINI_4_ARGON_PARAM_CONTRACTS) & set(KNOWN_BUGS)
    assert (
        anthropic_messages_optional_param_keys() - STREAMING_PARAMS
        == set(MESSAGES_PARAMS)
        == set(GEMINI_4_ARGON_PARAM_CONTRACTS) | set(KNOWN_BUGS)
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", MESSAGES_PARAMS)
def test_messages_params_gemini_4_argon(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in KNOWN_BUGS:
        pytest.skip(f"BUG: {KNOWN_BUGS[param]}")
    assert_param_contract(
        GEMINI_4_ARGON_PARAMS_BASE, param, GEMINI_4_ARGON_PARAM_CONTRACTS[param], drop_params, gateway, provider
    )
