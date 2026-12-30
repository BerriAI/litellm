from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.chat_completions.bases.openai_responses import GPT_6_1_SOL_TEST_CASE
from integration.translation.chat_completions.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Rejected,
    assert_param_contract,
)
from integration.translation.chat_completions.params.param_values import CHAT_COMPLETIONS_PARAMS
from pydantic import JsonValue

GPT_6_1_SOL_PARAMS_BASE: Final = replace(
    GPT_6_1_SOL_TEST_CASE,
    litellm_request={
        "model": "openai/responses/gpt-6.1-sol",
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "cache": {"no-cache": True},
    },
    expected_provider_request={
        "model": "gpt-6.1-sol",
        "input": [
            {
                "type": "message",
                "role": "system",
                "content": [{"type": "input_text", "text": "You are a terse assistant."}],
            },
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hello."}]},
        ],
        "stream": False,
    },
)

_RESPONSES_WEATHER_TOOL: Final[Mapping[str, JsonValue]] = {
    "type": "function",
    "name": "get_weather",
    "description": "Look up the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
    "strict": None,
}


def _translated(provider_request: Mapping[str, JsonValue]) -> ParamContract:
    forwarded: Final = Forwarded(provider_request)
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _passes_through(param: str) -> ParamContract:
    return _translated(CHAT_COMPLETIONS_PARAMS[param])


def _rejected_unless_dropped(*unsupported_params: str) -> ParamContract:
    return ParamContract(drop_params_off=Rejected(unsupported_params), drop_params_on=Forwarded({}))


GPT_6_1_SOL_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "top_p": _rejected_unless_dropped("top_p"),
    "stop": _rejected_unless_dropped("stop"),
    "max_tokens": _translated({"max_output_tokens": 64}),
    "max_completion_tokens": _translated({"max_output_tokens": 64}),
    "presence_penalty": _rejected_unless_dropped("presence_penalty"),
    "frequency_penalty": _rejected_unless_dropped("frequency_penalty"),
    "logit_bias": _rejected_unless_dropped("logit_bias"),
    "logprobs": _rejected_unless_dropped("logprobs"),
    "top_logprobs": _rejected_unless_dropped("logprobs", "top_logprobs"),
    "user": _passes_through("user"),
    "safety_identifier": _passes_through("safety_identifier"),
    "store": _passes_through("store"),
    "service_tier": _passes_through("service_tier"),
    "prompt_cache_key": _passes_through("prompt_cache_key"),
    "prompt_cache_retention": _passes_through("prompt_cache_retention"),
    "reasoning_effort": _translated({"reasoning": {"effort": "low"}}),
    "verbosity": _translated({"text": {"verbosity": "low"}}),
    "response_format": _translated(
        {
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "greeting",
                    "schema": {
                        "type": "object",
                        "properties": {"greeting": {"type": "string"}},
                        "required": ["greeting"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                }
            }
        }
    ),
    "tools": _translated({"tools": [_RESPONSES_WEATHER_TOOL]}),
    "tool_choice": _translated(
        {"tools": [_RESPONSES_WEATHER_TOOL], "tool_choice": {"type": "function", "name": "get_weather"}}
    ),
    "parallel_tool_calls": _translated({"tools": [_RESPONSES_WEATHER_TOOL], "parallel_tool_calls": False}),
    "modalities": _rejected_unless_dropped("modalities"),
    "audio": _rejected_unless_dropped("modalities", "audio"),
    "prediction": _rejected_unless_dropped("prediction"),
    "web_search_options": _translated({"tools": [{"type": "web_search", "search_context_size": "low"}]}),
    "include_server_side_tool_invocations": _rejected_unless_dropped("include_server_side_tool_invocations"),
    "thinking": _rejected_unless_dropped("thinking"),
    "n": _rejected_unless_dropped("n"),
    "seed": _rejected_unless_dropped("seed"),
    "functions": _rejected_unless_dropped("functions"),
    "function_call": _rejected_unless_dropped("functions", "function_call"),
    "metadata": _passes_through("metadata"),
}

_ACCEPTED_BUT_NEVER_SENT: Final = (
    "the Responses bridge accepts `{param}`, never sends it to OpenAI, and the caller gets a 200 with or without "
    "drop_params"
)

SILENTLY_DROPPED: Final = {
    "n": _ACCEPTED_BUT_NEVER_SENT.format(param="n"),
    "seed": _ACCEPTED_BUT_NEVER_SENT.format(param="seed"),
    "functions": _ACCEPTED_BUT_NEVER_SENT.format(param="functions"),
    "function_call": _ACCEPTED_BUT_NEVER_SENT.format(param="function_call"),
    "metadata": "the proxy consumes `metadata` as LiteLLM metadata, so OpenAI never receives it and the caller gets "
    "a 200 with or without drop_params",
}

REASONING_TEMPERATURE: Final = "temperature"


def test_param_table_covers_every_shared_chat_completions_param() -> None:
    assert sorted([*GPT_6_1_SOL_PARAM_CONTRACTS, REASONING_TEMPERATURE]) == sorted(CHAT_COMPLETIONS_PARAMS)


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", GPT_6_1_SOL_PARAM_CONTRACTS)
def test_chat_completions_params_openai_responses(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in SILENTLY_DROPPED:
        pytest.skip(f"BUG: {SILENTLY_DROPPED[param]}")
    assert_param_contract(
        GPT_6_1_SOL_PARAMS_BASE, "openai", param, GPT_6_1_SOL_PARAM_CONTRACTS[param], drop_params, gateway, provider
    )


@pytest.mark.parametrize("drop_params", (None, False), ids=lambda value: f"drop_params-{value}")
def test_non_default_temperature_is_rejected_while_reasoning_is_active(
    drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    response: Final = gateway.request(
        "POST",
        GPT_6_1_SOL_PARAMS_BASE.litellm_endpoint,
        {
            **GPT_6_1_SOL_PARAMS_BASE.litellm_request,
            **CHAT_COMPLETIONS_PARAMS[REASONING_TEMPERATURE],
            **({} if drop_params is None else {"drop_params": drop_params}),
        },
    )
    assert provider.received() == ()
    assert (response.status_code, response.json()) == (
        400,
        {
            "error": {
                "message": "litellm.UnsupportedParamsError: gpt-6.1-sol doesn't support temperature=0.4 while "
                "reasoning is active. Only temperature=1 is supported unless reasoning_effort resolves to 'none', "
                "either set explicitly on the request or declared as the model's default_reasoning_effort. To drop "
                "unsupported params set `litellm.drop_params = True`\n\nLiteLLM: model group "
                "'openai/responses/gpt-6.1-sol' failed with the error above. No fallback was attempted.",
                "type": "invalid_request_error",
                "param": None,
                "code": "400",
            }
        },
    )


def test_non_default_temperature_is_dropped_with_drop_params_on(gateway: Gateway, provider: SharedProvider) -> None:
    assert_param_contract(
        GPT_6_1_SOL_PARAMS_BASE,
        "openai",
        REASONING_TEMPERATURE,
        ParamContract(drop_params_off=Forwarded({}), drop_params_on=Forwarded({})),
        True,
        gateway,
        provider,
    )
