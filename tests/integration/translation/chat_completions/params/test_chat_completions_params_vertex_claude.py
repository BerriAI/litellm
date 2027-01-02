from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.chat_completions.bases.vertex_ai import CLAUDE_OPUS_5_5_TEST_CASE
from integration.translation.chat_completions.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Rejected,
    assert_param_contract,
)
from integration.translation.chat_completions.params.param_values import CHAT_COMPLETIONS_PARAMS
from integration.translation.runner import assert_translation
from integration.translation.templates.vertex_ai import VERTEX_AI_ANTHROPIC_MESSAGES_REQUEST
from pydantic import JsonValue

CLAUDE_OPUS_5_5_PARAMS_BASE: Final = replace(
    CLAUDE_OPUS_5_5_TEST_CASE,
    litellm_request={
        "model": "vertex_ai/claude-opus-5-5@default",
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "cache": {"no-cache": True},
    },
    expected_provider_request={
        "anthropic_version": VERTEX_AI_ANTHROPIC_MESSAGES_REQUEST["anthropic_version"],
        "system": [{"type": "text", "text": "You are a terse assistant."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}],
        "max_tokens": 128000,
    },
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
    "type": "custom",
}


def _forwarded_as(provider_request: Mapping[str, JsonValue]) -> ParamContract:
    forwarded: Final = Forwarded(provider_request)
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _rejected_unless_dropped(*unsupported_params: str) -> ParamContract:
    return ParamContract(drop_params_off=Rejected(unsupported_params), drop_params_on=Forwarded({}))


_ADAPTIVE_LOW_EFFORT: Final[Mapping[str, JsonValue]] = {"output_config": {"effort": "low"}}

CLAUDE_OPUS_5_5_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "top_p": _rejected_unless_dropped("top_p"),
    "n": _rejected_unless_dropped("n"),
    "stop": _forwarded_as({"stop_sequences": ["END", "STOP"]}),
    "max_tokens": _forwarded_as({"max_tokens": 64}),
    "max_completion_tokens": _forwarded_as({"max_tokens": 64}),
    "presence_penalty": _rejected_unless_dropped("presence_penalty"),
    "frequency_penalty": _rejected_unless_dropped("frequency_penalty"),
    "logit_bias": _rejected_unless_dropped("logit_bias"),
    "logprobs": _rejected_unless_dropped("logprobs"),
    "top_logprobs": _rejected_unless_dropped("logprobs", "top_logprobs"),
    "seed": _rejected_unless_dropped("seed"),
    "user": _forwarded_as({"metadata": {"user_id": "synthetic-end-user"}}),
    "safety_identifier": _rejected_unless_dropped("safety_identifier"),
    "store": _rejected_unless_dropped("store"),
    "service_tier": _rejected_unless_dropped("service_tier"),
    "prompt_cache_key": _rejected_unless_dropped("prompt_cache_key"),
    "prompt_cache_retention": _rejected_unless_dropped("prompt_cache_retention"),
    "reasoning_effort": _forwarded_as(
        {"thinking": {"type": "adaptive", "display": "summarized"}, **_ADAPTIVE_LOW_EFFORT}
    ),
    "verbosity": _rejected_unless_dropped("verbosity"),
    "response_format": _forwarded_as(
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
    "tools": _forwarded_as({"tools": [_WEATHER_TOOL]}),
    "parallel_tool_calls": _forwarded_as(
        {"tools": [_WEATHER_TOOL], "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}
    ),
    "functions": _rejected_unless_dropped("functions"),
    "function_call": _rejected_unless_dropped("functions", "function_call"),
    "modalities": _rejected_unless_dropped("modalities"),
    "audio": _rejected_unless_dropped("modalities", "audio"),
    "prediction": _rejected_unless_dropped("prediction"),
    "web_search_options": _forwarded_as(
        {"tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 1}]}
    ),
    "include_server_side_tool_invocations": _rejected_unless_dropped("include_server_side_tool_invocations"),
    "thinking": _forwarded_as({"thinking": {"type": "adaptive"}, **_ADAPTIVE_LOW_EFFORT}),
}

EXTRA_PROVIDER_HEADERS: Final[Mapping[str, Mapping[str, str]]] = {
    "web_search_options": {"anthropic-beta": "web-search-2025-03-05"},
}

UNSUPPORTED_VALUE_ERRORS: Final[Mapping[str, str]] = {
    "temperature": "claude-opus-5-5@default does not support temperature=0.4. Only temperature=1 is supported. "
    "To drop unsupported params, set `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` "
    "in the proxy config.",
    "tool_choice": "claude-opus-5-5@default does not support forced tool use (tool_choice='required' or a named "
    "tool). Use tool_choice='auto' and tell the model in the prompt when to call the tool, or set "
    "`litellm.drop_params = True` to downgrade to 'auto' automatically.",
}

UNSUPPORTED_VALUE_FALLBACKS: Final[Mapping[str, Forwarded]] = {
    "temperature": Forwarded({}),
    "tool_choice": Forwarded({"tools": [_WEATHER_TOOL], "tool_choice": {"type": "auto"}}),
}

_OPENAI_WEATHER_TOOL: Final = CHAT_COMPLETIONS_PARAMS["tools"]["tools"]

ACCEPTED_VALUES: Final[Mapping[str, tuple[Mapping[str, JsonValue], Mapping[str, JsonValue]]]] = {
    "temperature-1": ({"temperature": 1}, {"temperature": 1}),
    "tool_choice-auto": (
        {"tools": _OPENAI_WEATHER_TOOL, "tool_choice": "auto"},
        {"tools": [_WEATHER_TOOL], "tool_choice": {"type": "auto"}},
    ),
    "tool_choice-none": (
        {"tools": _OPENAI_WEATHER_TOOL, "tool_choice": "none"},
        {"tools": [_WEATHER_TOOL], "tool_choice": {"type": "none"}},
    ),
}

SILENTLY_DROPPED: Final = {
    "metadata": "the proxy consumes `metadata` as LiteLLM metadata, so Vertex receives only its `user_id` key and the "
    "caller gets a 200 for every other key with or without drop_params",
}


def _unsupported_params_error(unsupported_params: tuple[str, ...]) -> str:
    unsupported: Final = list(unsupported_params)
    return (
        f"vertex_ai does not support parameters: {unsupported}, for model=claude-opus-5-5@default. To drop these, set "
        "`litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n. \n If you want to "
        f"use these params dynamically send allowed_openai_params={unsupported} in your request."
    )


def _assert_refused_before_vertex(
    param: str, drop_params: bool | None, error: str, gateway: Gateway, provider: SharedProvider
) -> None:
    response: Final = gateway.request(
        "POST",
        CLAUDE_OPUS_5_5_PARAMS_BASE.litellm_endpoint,
        {
            **CLAUDE_OPUS_5_5_PARAMS_BASE.litellm_request,
            **CHAT_COMPLETIONS_PARAMS[param],
            **({} if drop_params is None else {"drop_params": drop_params}),
        },
    )
    assert provider.received() == ()
    assert (response.status_code, response.json()) == (
        400,
        {
            "error": {
                "message": f"litellm.UnsupportedParamsError: {error}\n\nLiteLLM: model group "
                "'vertex_ai/claude-opus-5-5@default' failed with the error above. No fallback was attempted.",
                "type": "invalid_request_error",
                "param": None,
                "code": "400",
            }
        },
    )


def test_param_tables_cover_every_shared_chat_completions_param() -> None:
    assert set(CLAUDE_OPUS_5_5_PARAM_CONTRACTS).isdisjoint(UNSUPPORTED_VALUE_ERRORS)
    assert set(UNSUPPORTED_VALUE_ERRORS) == set(UNSUPPORTED_VALUE_FALLBACKS)
    assert set(CLAUDE_OPUS_5_5_PARAM_CONTRACTS).isdisjoint(SILENTLY_DROPPED)
    assert set(CLAUDE_OPUS_5_5_PARAM_CONTRACTS) | set(UNSUPPORTED_VALUE_ERRORS) | set(SILENTLY_DROPPED) == set(
        CHAT_COMPLETIONS_PARAMS
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", (*CLAUDE_OPUS_5_5_PARAM_CONTRACTS, *SILENTLY_DROPPED))
def test_chat_completions_params_vertex_claude(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in SILENTLY_DROPPED:
        pytest.skip(f"BUG: {SILENTLY_DROPPED[param]}")
    contract: Final = CLAUDE_OPUS_5_5_PARAM_CONTRACTS[param]
    if not drop_params and isinstance(contract.drop_params_off, Rejected):
        error: Final = _unsupported_params_error(contract.drop_params_off.unsupported_params)
        _assert_refused_before_vertex(param, drop_params, error, gateway, provider)
        return
    base: Final = replace(
        CLAUDE_OPUS_5_5_PARAMS_BASE,
        expected_provider_headers={
            **CLAUDE_OPUS_5_5_PARAMS_BASE.expected_provider_headers,
            **EXTRA_PROVIDER_HEADERS.get(param, {}),
        },
    )
    assert_param_contract(base, "vertex_ai", param, contract, drop_params, gateway, provider)


@pytest.mark.parametrize("drop_params", (None, False), ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", UNSUPPORTED_VALUE_ERRORS)
def test_vertex_claude_rejects_values_the_model_cannot_take(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    _assert_refused_before_vertex(param, drop_params, UNSUPPORTED_VALUE_ERRORS[param], gateway, provider)


@pytest.mark.parametrize("param", UNSUPPORTED_VALUE_FALLBACKS)
def test_vertex_claude_drop_params_falls_back_for_values_the_model_cannot_take(
    param: str, gateway: Gateway, provider: SharedProvider
) -> None:
    fallback: Final = UNSUPPORTED_VALUE_FALLBACKS[param]
    assert_param_contract(
        CLAUDE_OPUS_5_5_PARAMS_BASE,
        "vertex_ai",
        param,
        ParamContract(drop_params_off=fallback, drop_params_on=fallback),
        True,
        gateway,
        provider,
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("value", ACCEPTED_VALUES)
def test_vertex_claude_forwards_values_the_model_can_take(
    value: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    litellm_fragment, provider_fragment = ACCEPTED_VALUES[value]
    assert_translation(
        replace(
            CLAUDE_OPUS_5_5_PARAMS_BASE,
            scenario=f"{value}-drop_params-{drop_params}",
            litellm_request={
                **CLAUDE_OPUS_5_5_PARAMS_BASE.litellm_request,
                **litellm_fragment,
                **({} if drop_params is None else {"drop_params": drop_params}),
            },
            expected_provider_request={**CLAUDE_OPUS_5_5_PARAMS_BASE.expected_provider_request, **provider_fragment},
        ),
        gateway,
        provider,
    )
