import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.messages.bases.openai import (
    GPT_5_6_LUNA_TEST_CASE,
    GPT_5_6_SOL_TEST_CASE,
    GPT_6_1_SOL_TEST_CASE,
)
from integration.translation.messages.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Rejected,
    assert_param_contract,
)
from integration.translation.messages.params.param_values import MESSAGES_PARAMS
from pydantic import JsonValue

_USER_MESSAGE: Final[Mapping[str, JsonValue]] = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "Say hello."}],
}
_WEATHER_FUNCTION: Final[Mapping[str, JsonValue]] = {
    "type": "function",
    "name": "get_weather",
    "strict": False,
    "description": "Look up the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}
_THREAD_REFUSAL: Final = (
    "message threads are not supported for provider openai. Send the request without thread, or set drop_params "
    "to serve it without a server-side thread"
)
_THREAD_ERROR_DETAILS: Final[Mapping[str, JsonValue]] = {"error_code": "thread_unsupported_request"}
_THREAD_PROVIDER_ERROR: Final[Mapping[str, JsonValue]] = {
    "type": "error",
    "error": {"type": "invalid_request_error", "message": _THREAD_REFUSAL, "details": _THREAD_ERROR_DETAILS},
}


def _params_base(base: TranslationTestCase) -> TranslationTestCase:
    return replace(
        base,
        litellm_request={
            "model": base.litellm_request["model"],
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 1024,
            "cache": {"no-cache": True},
        },
        expected_provider_request={
            "model": base.expected_provider_request["model"],
            "input": [_USER_MESSAGE],
            "include": ["reasoning.encrypted_content"],
            "max_output_tokens": 1024,
        },
    )


def _chat_completions_base(
    base: TranslationTestCase, *, completion_id: str, created: int, text: str, completion_tokens: int
) -> TranslationTestCase:
    provider_model: Final = base.expected_provider_request["model"]
    return replace(
        base,
        expected_provider_endpoint="/chat/completions",
        expected_provider_request={
            "model": provider_model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_completion_tokens": 1024,
        },
        mock_provider_response={
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": provider_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text, "refusal": None, "annotations": []},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 9,
                "completion_tokens": completion_tokens,
                "total_tokens": 9 + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0, "audio_tokens": 0},
                "completion_tokens_details": {
                    "reasoning_tokens": 0,
                    "audio_tokens": 0,
                    "accepted_prediction_tokens": 0,
                    "rejected_prediction_tokens": 0,
                },
            },
            "service_tier": "default",
            "system_fingerprint": None,
        },
        expected_litellm_response={
            "id": completion_id,
            "type": "message",
            "role": "assistant",
            "model": base.litellm_request["model"],
            "stop_sequence": None,
            "usage": {"input_tokens": 9, "output_tokens": completion_tokens},
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_details": None,
        },
    )


def _forwarded(provider_request: Mapping[str, JsonValue]) -> ParamContract:
    forwarded: Final = Forwarded(provider_request)
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _rejected_unless_dropped(error_message: str, dropped: Mapping[str, JsonValue] | None = None) -> ParamContract:
    return ParamContract(drop_params_off=Rejected(error_message), drop_params_on=Forwarded(dropped or {}))


def _no_responses_equivalent(litellm_model: str, param: str) -> str:
    return (
        f"litellm.UnsupportedParamsError: {litellm_model} is served through the OpenAI Responses API, which has no "
        f"equivalent for {param}. To drop it, set `litellm.drop_params=True`, or `drop_params: true` in the model's "
        "`litellm_params` or under `litellm_settings` on the proxy"
    )


def _param_contracts(base: TranslationTestCase) -> Mapping[str, ParamContract]:
    litellm_model: Final = base.litellm_request["model"]
    provider_model: Final = base.expected_provider_request["model"]
    assert isinstance(litellm_model, str)
    assert isinstance(provider_model, str)
    return {
        "max_tokens": _forwarded({"max_output_tokens": 64}),
        "metadata": _forwarded({"user": "synthetic-end-user"}),
        "stop_sequences": _rejected_unless_dropped(
            f"litellm.UnsupportedParamsError: openai does not support parameters: ['stop'], for model="
            f"{provider_model}. To drop these, set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n "
            "drop_params: true`\n. \n If you want to use these params dynamically send allowed_openai_params=['stop'] "
            "in your request."
        ),
        "system": _forwarded(
            {
                "input": [
                    {
                        "type": "message",
                        "role": "developer",
                        "content": [{"type": "input_text", "text": "You are a terse assistant."}],
                    },
                    _USER_MESSAGE,
                ]
            }
        ),
        "temperature": _rejected_unless_dropped(
            f"litellm.UnsupportedParamsError: {provider_model} doesn't support temperature=0.4 while reasoning is "
            "active. Only temperature=1 is supported unless reasoning.effort resolves to 'none', either set "
            "explicitly on the request or declared as the model's default_reasoning_effort. To drop unsupported "
            "params set `litellm.drop_params = True`"
        ),
        "top_p": _rejected_unless_dropped(
            f"litellm.UnsupportedParamsError: {provider_model} only supports top_p when reasoning.effort resolves to "
            "'none', either set explicitly on the request or declared as the model's default_reasoning_effort. To "
            "drop unsupported params set `litellm.drop_params = True`"
        ),
        "top_k": _rejected_unless_dropped(_no_responses_equivalent(litellm_model, "top_k")),
        "thinking": _forwarded({"reasoning": {"effort": "high"}}),
        "reasoning_effort": _forwarded({"reasoning": {"effort": "low"}}),
        "output_config": _forwarded({"reasoning": {"effort": "low"}}),
        "output_format": _forwarded(
            {
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "structured_output",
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
        "tools": _forwarded({"tools": [_WEATHER_FUNCTION]}),
        "tool_choice": _forwarded(
            {"tools": [_WEATHER_FUNCTION], "tool_choice": {"type": "function", "name": "get_weather"}}
        ),
        "mcp_servers": _forwarded(
            {
                "tools": [
                    {
                        "type": "mcp",
                        "server_label": "synthetic-mcp",
                        "server_url": "https://mcp.example.com/sse",
                        "require_approval": "never",
                    }
                ]
            }
        ),
        "container": _rejected_unless_dropped(_no_responses_equivalent(litellm_model, "container")),
        "context_management": _forwarded({}),
        "compaction": _rejected_unless_dropped(_no_responses_equivalent(litellm_model, "compaction")),
        "cache_control": _forwarded({}),
        "service_tier": _forwarded({"service_tier": "auto"}),
        "speed": _forwarded({"service_tier": "priority"}),
        "inference_geo": _rejected_unless_dropped(_no_responses_equivalent(litellm_model, "inference_geo")),
        "safeguards": _forwarded({}),
        "thread": ParamContract(
            drop_params_off=Rejected(
                f"litellm.BadRequestError: OpenAIException - {json.dumps(_THREAD_PROVIDER_ERROR)}",
                _THREAD_ERROR_DETAILS,
            ),
            drop_params_on=Forwarded({}),
        ),
        "resumption": _rejected_unless_dropped(_no_responses_equivalent(litellm_model, "resumption")),
        "server_timeout_minutes": _rejected_unless_dropped(
            _no_responses_equivalent(litellm_model, "server_timeout_minutes")
        ),
        "diagnostics": _rejected_unless_dropped(_no_responses_equivalent(litellm_model, "diagnostics")),
    }


GPT_5_6_SOL_PARAMS_BASE: Final = _params_base(GPT_5_6_SOL_TEST_CASE)
GPT_5_6_LUNA_PARAMS_BASE: Final = _params_base(GPT_5_6_LUNA_TEST_CASE)
GPT_6_1_SOL_PARAMS_BASE: Final = _params_base(GPT_6_1_SOL_TEST_CASE)

GPT_5_6_SOL_CHAT_COMPLETIONS_PARAMS_BASE: Final = _chat_completions_base(
    GPT_5_6_SOL_PARAMS_BASE,
    completion_id="chatcmpl-F0clps1r7dcOlxJlTArPKqSd51D3m",
    created=1798594077,
    text="Hello!",
    completion_tokens=5,
)
GPT_5_6_LUNA_CHAT_COMPLETIONS_PARAMS_BASE: Final = _chat_completions_base(
    GPT_5_6_LUNA_PARAMS_BASE,
    completion_id="chatcmpl-F0clqL3eHmQaDhU8wF74NHHB4ZbYV",
    created=1798594078,
    text="Hello! How can I help you today?",
    completion_tokens=12,
)
GPT_6_1_SOL_CHAT_COMPLETIONS_PARAMS_BASE: Final = _chat_completions_base(
    GPT_6_1_SOL_PARAMS_BASE,
    completion_id="chatcmpl-F0clrRkzWtnm82SHYHL6VPS3Zv8cQ",
    created=1798594079,
    text="Hello!",
    completion_tokens=5,
)

PARAMS_BASES: Final[Mapping[str, TranslationTestCase]] = {
    "gpt-5.6-sol": GPT_5_6_SOL_PARAMS_BASE,
    "gpt-5.6-luna": GPT_5_6_LUNA_PARAMS_BASE,
    "gpt-6.1-sol": GPT_6_1_SOL_PARAMS_BASE,
}
CHAT_COMPLETIONS_PARAMS_BASES: Final[Mapping[str, TranslationTestCase]] = {
    "gpt-5.6-sol": GPT_5_6_SOL_CHAT_COMPLETIONS_PARAMS_BASE,
    "gpt-5.6-luna": GPT_5_6_LUNA_CHAT_COMPLETIONS_PARAMS_BASE,
    "gpt-6.1-sol": GPT_6_1_SOL_CHAT_COMPLETIONS_PARAMS_BASE,
}
PARAM_CONTRACTS: Final[Mapping[str, Mapping[str, ParamContract]]] = {
    model: _param_contracts(base) for model, base in PARAMS_BASES.items()
}
ROUTED_TO_CHAT_COMPLETIONS: Final = frozenset({"stop_sequences"})

_SILENTLY_DROPPED: Final = (
    "is accepted and silently dropped with drop_params off, while `top_k`, `inference_geo`, and `container`, which "
    "have no OpenAI Responses equivalent either, are rejected until drop_params is set"
)
KNOWN_BUGS: Final[Mapping[str, str]] = {
    "compaction": "`compaction` moves the request off the Responses API and reaches OpenAI `/chat/completions` "
    "unchanged with or without drop_params, and OpenAI answers 400 `Unknown parameter: 'compaction'.`",
    "resumption": f"`resumption` {_SILENTLY_DROPPED}",
    "server_timeout_minutes": f"`server_timeout_minutes` {_SILENTLY_DROPPED}",
    "diagnostics": f"`diagnostics` {_SILENTLY_DROPPED}",
}
KNOWN_BUGS_WHEN_DROPPED: Final[Mapping[str, str]] = {
    "container": "with drop_params on, `container` is removed but the `code_execution` server tool it belongs to "
    "reaches OpenAI as a function tool with no parameters, which nothing can answer",
}


@pytest.mark.parametrize("model", PARAMS_BASES)
def test_param_table_covers_every_shared_messages_param(model: str) -> None:
    assert set(PARAM_CONTRACTS[model]) == set(MESSAGES_PARAMS)
    assert set(KNOWN_BUGS) | set(KNOWN_BUGS_WHEN_DROPPED) | ROUTED_TO_CHAT_COMPLETIONS <= set(MESSAGES_PARAMS)


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", MESSAGES_PARAMS)
@pytest.mark.parametrize("model", PARAMS_BASES)
def test_messages_params_openai(
    model: str, param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in KNOWN_BUGS:
        pytest.skip(f"BUG: {KNOWN_BUGS[param]}")
    if drop_params and param in KNOWN_BUGS_WHEN_DROPPED:
        pytest.skip(f"BUG: {KNOWN_BUGS_WHEN_DROPPED[param]}")
    base: Final = (CHAT_COMPLETIONS_PARAMS_BASES if param in ROUTED_TO_CHAT_COMPLETIONS else PARAMS_BASES)[model]
    assert_param_contract(base, param, PARAM_CONTRACTS[model][param], drop_params, gateway, provider)
