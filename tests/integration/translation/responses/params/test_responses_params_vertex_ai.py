from collections.abc import Mapping
from dataclasses import replace
from typing import Final, get_type_hints

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.responses.bases.vertex_ai import CLAUDE_OPUS_5_5_TEST_CASE
from integration.translation.responses.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Refused,
    assert_param_contract,
)
from integration.translation.responses.params.param_values import RESPONSES_PARAMS
from pydantic import JsonValue

from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

STREAMING_PARAMS: Final = frozenset({"stream", "stream_options"})
_BRIDGE_CANNOT_TRANSLATE: Final = " The Responses API to chat completions bridge cannot translate them."
_GREETING_SCHEMA: Final[Mapping[str, JsonValue]] = {
    "type": "object",
    "properties": {"greeting": {"type": "string"}},
    "required": ["greeting"],
    "additionalProperties": False,
}
_CITY_SCHEMA: Final[Mapping[str, JsonValue]] = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}
_PROVIDER_WEATHER_TOOL: Final[Mapping[str, JsonValue]] = {
    "name": "get_weather",
    "input_schema": _CITY_SCHEMA,
    "type": "custom",
    "description": "Look up the current weather for a city.",
    "strict": True,
}
_ECHOED_WEATHER_TOOL: Final[Mapping[str, JsonValue]] = {
    "name": "get_weather",
    "parameters": _CITY_SCHEMA,
    "strict": True,
    "type": "function",
    "defer_loading": None,
    "description": "Look up the current weather for a city.",
}


def _translated(provider_request: Mapping[str, JsonValue]) -> ParamContract:
    forwarded: Final = Forwarded(provider_request)
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _refused(reason: str) -> Refused:
    return Refused(
        {
            "error": {
                "message": f"litellm.UnsupportedParamsError: {reason}\n\nLiteLLM: model group "
                "'vertex_ai/claude-opus-5-5@default' failed with the error above. No fallback was attempted.",
                "type": "invalid_request_error",
                "param": None,
                "code": "400",
            }
        }
    )


def _unsupported(param: str, *, bridge: bool = False) -> Refused:
    return _refused(
        f"vertex_ai does not support parameters: ['{param}'], for model=claude-opus-5-5@default."
        f"{_BRIDGE_CANNOT_TRANSLATE if bridge else ''} To drop these, set `litellm.drop_params=True` or for "
        "proxy:\n\n`litellm_settings:\n drop_params: true`\n. \n If you want to use these params dynamically send "
        f"allowed_openai_params=['{param}'] in your request."
    )


def _refused_unless_dropped(param: str, *, bridge: bool = False) -> ParamContract:
    return ParamContract(drop_params_off=_unsupported(param, bridge=bridge), drop_params_on=Forwarded({}))


CLAUDE_OPUS_5_5_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "include": _translated({}),
    "instructions": _translated({"system": [{"type": "text", "text": "Answer in one short sentence."}]}),
    "max_output_tokens": _translated({"max_tokens": 48}),
    "metadata": _refused_unless_dropped("metadata"),
    "parallel_tool_calls": _translated(
        {"tools": [_PROVIDER_WEATHER_TOOL], "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}
    ),
    "conversation": _refused_unless_dropped("conversation"),
    "previous_response_id": _translated({}),
    "reasoning": _translated({"output_config": {"effort": "low"}}),
    "store": _translated({}),
    "storage_routing": _refused_unless_dropped("storage_routing", bridge=True),
    "background": _refused_unless_dropped("background", bridge=True),
    "background_options": _refused_unless_dropped("background_options", bridge=True),
    "temperature": ParamContract(
        drop_params_off=_refused(
            "claude-opus-5-5@default does not support temperature=0.4. Only temperature=1 is supported. To drop "
            "unsupported params, set `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` "
            "in the proxy config."
        ),
        drop_params_on=Forwarded({}),
    ),
    "text": ParamContract(
        drop_params_off=_unsupported("verbosity"),
        drop_params_on=Forwarded(
            {"output_config": {"effort": "high", "format": {"type": "json_schema", "schema": _GREETING_SCHEMA}}}
        ),
    ),
    "tool_choice": ParamContract(
        drop_params_off=_refused(
            "claude-opus-5-5@default does not support forced tool use (tool_choice='required' or a named tool). Use "
            "tool_choice='auto' and tell the model in the prompt when to call the tool, or set "
            "`litellm.drop_params = True` to downgrade to 'auto' automatically."
        ),
        drop_params_on=Forwarded({"tools": [_PROVIDER_WEATHER_TOOL], "tool_choice": {"type": "auto"}}),
    ),
    "tools": _translated({"tools": [_PROVIDER_WEATHER_TOOL]}),
    "top_p": _refused_unless_dropped("top_p"),
    "truncation": _translated({}),
    "user": _translated({"metadata": {"user_id": "synthetic-end-user"}}),
    "service_tier": _refused_unless_dropped("service_tier"),
    "safety_identifier": _refused_unless_dropped("safety_identifier"),
    "prompt": _refused_unless_dropped("prompt", bridge=True),
    "max_tool_calls": ParamContract(
        drop_params_off=_unsupported("max_tool_calls", bridge=True),
        drop_params_on=Forwarded({"tools": [_PROVIDER_WEATHER_TOOL]}),
    ),
    "prompt_cache_key": _refused_unless_dropped("prompt_cache_key"),
    "prompt_cache_retention": _refused_unless_dropped("prompt_cache_retention"),
    "prompt_cache_options": _refused_unless_dropped("prompt_cache_options", bridge=True),
    "moderation": _refused_unless_dropped("moderation", bridge=True),
    "top_logprobs": _refused_unless_dropped("top_logprobs"),
    "partial_images": _refused_unless_dropped("partial_images", bridge=True),
    "context_management": _translated(
        {
            "context_management": {
                "edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 200000}}]
            },
            "anthropic_beta": ["compact-2026-01-12"],
        }
    ),
}

PROVIDER_HEADERS: Final[Mapping[str, Mapping[str, str]]] = {
    "context_management": {"anthropic-beta": "compact-2026-01-12"},
}

ECHOED_IN_LITELLM_RESPONSE: Final[Mapping[str, Mapping[str, JsonValue]]] = {
    "instructions": RESPONSES_PARAMS["instructions"],
    "max_output_tokens": RESPONSES_PARAMS["max_output_tokens"],
    "metadata": RESPONSES_PARAMS["metadata"],
    "parallel_tool_calls": {"tools": [_ECHOED_WEATHER_TOOL]},
    "previous_response_id": RESPONSES_PARAMS["previous_response_id"],
    "reasoning": RESPONSES_PARAMS["reasoning"],
    "store": RESPONSES_PARAMS["store"],
    "temperature": RESPONSES_PARAMS["temperature"],
    "text": {
        "text": {
            "format": {"name": "greeting", "schema": _GREETING_SCHEMA, "type": "json_schema", "strict": True},
            "verbosity": "low",
        }
    },
    "tool_choice": {"tools": [_ECHOED_WEATHER_TOOL], "tool_choice": {"name": "get_weather", "type": "function"}},
    "tools": {"tools": [_ECHOED_WEATHER_TOOL]},
    "top_p": RESPONSES_PARAMS["top_p"],
    "truncation": RESPONSES_PARAMS["truncation"],
    "user": RESPONSES_PARAMS["user"],
    "max_tool_calls": {"tools": [_ECHOED_WEATHER_TOOL]},
}

FORWARDED_UNTRANSLATED: Final[Mapping[str, str]] = {
    "conversation": "`conversation` on Vertex Claude is copied into the Anthropic request body as an unknown top-level "
    "field with or without drop_params, instead of being refused or dropped",
}

SILENTLY_IGNORED: Final[Mapping[str, str]] = {
    "metadata": "the proxy consumes `metadata` as LiteLLM metadata, so Vertex Claude never receives it and the caller "
    "gets a 200",
    "background": "`background: true` on Vertex Claude is ignored, so the caller gets a finished response instead of "
    "a queued one",
    "background_options": "`background_options` on Vertex Claude is ignored together with `background`, so the "
    "caller gets a finished response instead of a queued one",
    "prompt": "a stored `prompt` reference on Vertex Claude is ignored, so the template never reaches the model and "
    "the caller gets a 200",
}


def test_param_table_covers_every_responses_api_param() -> None:
    assert (
        set(get_type_hints(ResponsesAPIOptionalRequestParams)) - STREAMING_PARAMS
        <= set(RESPONSES_PARAMS)
        == set(CLAUDE_OPUS_5_5_PARAM_CONTRACTS)
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", RESPONSES_PARAMS)
def test_responses_params_vertex_ai_claude_opus_5_5(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in FORWARDED_UNTRANSLATED:
        pytest.skip(f"BUG: {FORWARDED_UNTRANSLATED[param]}")
    if param in SILENTLY_IGNORED and not drop_params:
        pytest.skip(f"BUG: {SILENTLY_IGNORED[param]}")
    assert_param_contract(
        replace(
            CLAUDE_OPUS_5_5_TEST_CASE,
            expected_provider_headers={
                **CLAUDE_OPUS_5_5_TEST_CASE.expected_provider_headers,
                **PROVIDER_HEADERS.get(param, {}),
            },
            expected_litellm_response={
                **CLAUDE_OPUS_5_5_TEST_CASE.expected_litellm_response,
                **ECHOED_IN_LITELLM_RESPONSE.get(param, {}),
            },
        ),
        param,
        CLAUDE_OPUS_5_5_PARAM_CONTRACTS[param],
        drop_params,
        gateway,
        provider,
    )
