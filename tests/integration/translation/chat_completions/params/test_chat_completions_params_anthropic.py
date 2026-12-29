from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.chat_completions.bases.anthropic import (
    CLAUDE_OPUS_5_5_TEST_CASE,
    CLAUDE_SONNET_4_6_TEST_CASE,
)
from integration.translation.chat_completions.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Rejected,
    RejectedBecause,
    assert_param_contract,
)
from integration.translation.chat_completions.params.param_values import CHAT_COMPLETIONS_PARAMS
from pydantic import JsonValue

_HOW_TO_DROP: Final = (
    "To drop unsupported params, set `litellm.drop_params = True`, or `drop_params: true` under `litellm_settings` "
    "in the proxy config."
)
_WEATHER_TOOL: Final[Mapping[str, JsonValue]] = {
    "name": "get_weather",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
    "type": "custom",
    "description": "Look up the current weather for a city.",
}


def _params_base(base: TranslationTestCase, max_tokens: int) -> TranslationTestCase:
    return replace(
        base,
        litellm_request={
            "model": base.litellm_request["model"],
            "messages": [
                {"role": "system", "content": "You are a terse assistant."},
                {"role": "user", "content": "Say hello."},
            ],
            "cache": {"no-cache": True},
        },
        expected_provider_request={
            "model": base.expected_provider_request["model"],
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Say hello."}]}],
            "system": [{"type": "text", "text": "You are a terse assistant."}],
            "max_tokens": max_tokens,
        },
    )


def _translated(provider_request: Mapping[str, JsonValue]) -> ParamContract:
    forwarded: Final = Forwarded(provider_request)
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _rejected_unless_dropped(*unsupported_params: str) -> ParamContract:
    return ParamContract(drop_params_off=Rejected(unsupported_params), drop_params_on=Forwarded({}))


def _service_tier_rejected_unless_dropped(model: str) -> ParamContract:
    return ParamContract(
        drop_params_off=RejectedBecause(
            f"{model} does not support service_tier='flex'. Anthropic accepts 'auto', 'standard_only', or OpenAI's "
            f"'default' (sent as 'standard_only'). {_HOW_TO_DROP}"
        ),
        drop_params_on=Forwarded({}),
    )


CLAUDE_OPUS_5_5_PARAMS_BASE: Final = _params_base(CLAUDE_OPUS_5_5_TEST_CASE, max_tokens=128000)
CLAUDE_SONNET_4_6_PARAMS_BASE: Final = _params_base(CLAUDE_SONNET_4_6_TEST_CASE, max_tokens=128000)

CLAUDE_OPUS_5_5_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "temperature": ParamContract(
        drop_params_off=RejectedBecause(
            f"claude-opus-5-5 does not support temperature=0.4. Only temperature=1 is supported. {_HOW_TO_DROP}"
        ),
        drop_params_on=Forwarded({}),
    ),
    "top_p": _rejected_unless_dropped("top_p"),
    "n": _rejected_unless_dropped("n"),
    "stop": _translated({"stop_sequences": ["END", "STOP"]}),
    "max_tokens": _translated({"max_tokens": 64}),
    "max_completion_tokens": _translated({"max_tokens": 64}),
    "presence_penalty": _rejected_unless_dropped("presence_penalty"),
    "frequency_penalty": _rejected_unless_dropped("frequency_penalty"),
    "logit_bias": _rejected_unless_dropped("logit_bias"),
    "logprobs": _rejected_unless_dropped("logprobs"),
    "top_logprobs": _rejected_unless_dropped("logprobs", "top_logprobs"),
    "seed": _rejected_unless_dropped("seed"),
    "user": _translated({"metadata": {"user_id": "synthetic-end-user"}}),
    "safety_identifier": _rejected_unless_dropped("safety_identifier"),
    "metadata": _rejected_unless_dropped("metadata"),
    "store": _rejected_unless_dropped("store"),
    "service_tier": _service_tier_rejected_unless_dropped("claude-opus-5-5"),
    "prompt_cache_key": _rejected_unless_dropped("prompt_cache_key"),
    "prompt_cache_retention": _rejected_unless_dropped("prompt_cache_retention"),
    "reasoning_effort": _translated(
        {"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "low"}}
    ),
    "verbosity": _rejected_unless_dropped("verbosity"),
    "response_format": _translated(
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
        }
    ),
    "tools": _translated({"tools": [_WEATHER_TOOL]}),
    "tool_choice": ParamContract(
        drop_params_off=RejectedBecause(
            "claude-opus-5-5 does not support forced tool use (tool_choice='required' or a named tool). Use "
            "tool_choice='auto' and tell the model in the prompt when to call the tool, or set "
            "`litellm.drop_params = True` to downgrade to 'auto' automatically."
        ),
        drop_params_on=Forwarded({"tools": [_WEATHER_TOOL], "tool_choice": {"type": "auto"}}),
    ),
    "parallel_tool_calls": _translated(
        {"tools": [_WEATHER_TOOL], "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}
    ),
    "functions": _rejected_unless_dropped("functions"),
    "function_call": _rejected_unless_dropped("functions", "function_call"),
    "modalities": _rejected_unless_dropped("modalities"),
    "audio": _rejected_unless_dropped("modalities", "audio"),
    "prediction": _rejected_unless_dropped("prediction"),
    "web_search_options": _translated({"tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 1}]}),
    "include_server_side_tool_invocations": _rejected_unless_dropped("include_server_side_tool_invocations"),
    "thinking": _translated({"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}),
}

CLAUDE_SONNET_4_6_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    **CLAUDE_OPUS_5_5_PARAM_CONTRACTS,
    "temperature": _translated({"temperature": 0.4}),
    "top_p": _translated({"top_p": 0.9}),
    "service_tier": _service_tier_rejected_unless_dropped("claude-sonnet-4-6"),
    "tool_choice": _translated({"tools": [_WEATHER_TOOL], "tool_choice": {"type": "tool", "name": "get_weather"}}),
    "thinking": _translated({"thinking": {"type": "enabled", "budget_tokens": 1024}, "max_tokens": 5120}),
}

ANTHROPIC_PARAM_SUITES: Final[Mapping[str, tuple[TranslationTestCase, Mapping[str, ParamContract]]]] = {
    "claude-opus-5-5": (CLAUDE_OPUS_5_5_PARAMS_BASE, CLAUDE_OPUS_5_5_PARAM_CONTRACTS),
    "claude-sonnet-4-6": (CLAUDE_SONNET_4_6_PARAMS_BASE, CLAUDE_SONNET_4_6_PARAM_CONTRACTS),
}

PROVIDER_HEADERS: Final[Mapping[str, Mapping[str, str]]] = {
    "response_format": {"anthropic-beta": "structured-outputs-2025-11-13"},
}

SILENTLY_DROPPED: Final = {
    "metadata": "the proxy consumes `metadata` as LiteLLM metadata, so Anthropic never receives it and the caller "
    "gets a 200 with or without drop_params",
}


@pytest.mark.parametrize("model", ANTHROPIC_PARAM_SUITES)
def test_param_contracts_cover_every_shared_chat_completion_param(model: str) -> None:
    assert set(ANTHROPIC_PARAM_SUITES[model][1]) == set(CHAT_COMPLETIONS_PARAMS)


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", CHAT_COMPLETIONS_PARAMS)
@pytest.mark.parametrize("model", ANTHROPIC_PARAM_SUITES)
def test_chat_completions_params_anthropic(
    model: str, param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in SILENTLY_DROPPED:
        pytest.skip(f"BUG: {SILENTLY_DROPPED[param]}")
    base, contracts = ANTHROPIC_PARAM_SUITES[model]
    assert_param_contract(
        replace(
            base, expected_provider_headers={**base.expected_provider_headers, **PROVIDER_HEADERS.get(param, {})}
        ),
        "anthropic",
        param,
        contracts[param],
        drop_params,
        gateway,
        provider,
    )
