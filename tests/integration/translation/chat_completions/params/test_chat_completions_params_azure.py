from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.chat_completions.bases.azure import GPT_5_6_SOL_TEST_CASE, GPT_6_1_SOL_TEST_CASE
from integration.translation.chat_completions.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Rejected,
    assert_param_contract,
)
from integration.translation.chat_completions.params.param_values import CHAT_COMPLETIONS_PARAMS
from pydantic import JsonValue

AZURE_MODEL: Final = "gpt-6.1-sol"

_LITELLM_REQUEST: Final[Mapping[str, JsonValue]] = {
    "model": f"azure/{AZURE_MODEL}",
    "messages": [
        {"role": "system", "content": "You are a terse assistant."},
        {"role": "user", "content": "Say hello."},
    ],
    "cache": {"no-cache": True},
}

CHAT_BASE: Final = replace(
    GPT_5_6_SOL_TEST_CASE,
    litellm_request=_LITELLM_REQUEST,
    expected_provider_endpoint=f"/openai/deployments/{AZURE_MODEL}/chat/completions?api-version=2025-04-01-preview",
    expected_provider_request={"messages": _LITELLM_REQUEST["messages"], "model": AZURE_MODEL, "stream": False},
    mock_provider_response={**GPT_5_6_SOL_TEST_CASE.mock_provider_response, "model": AZURE_MODEL},
    expected_litellm_response={**GPT_5_6_SOL_TEST_CASE.expected_litellm_response, "model": f"azure/{AZURE_MODEL}"},
)

RESPONSES_BASE: Final = replace(
    GPT_6_1_SOL_TEST_CASE,
    litellm_request=_LITELLM_REQUEST,
    expected_provider_request={
        "input": [
            {
                "type": "message",
                "role": "system",
                "content": [{"type": "input_text", "text": "You are a terse assistant."}],
            },
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hello."}]},
        ],
        "model": AZURE_MODEL,
        "stream": False,
    },
)

_RESPONSES_TOOLS: Final[Mapping[str, JsonValue]] = {
    "tools": [
        {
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
    ]
}
_RESPONSES_TOOL_CHOICE: Final[Mapping[str, JsonValue]] = {
    **_RESPONSES_TOOLS,
    "tool_choice": {"type": "function", "name": "get_weather"},
}


def _forwarded_as(provider_request: Mapping[str, JsonValue]) -> ParamContract:
    forwarded: Final = Forwarded(provider_request)
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _passes_through(param: str) -> ParamContract:
    return _forwarded_as(CHAT_COMPLETIONS_PARAMS[param])


def _rejected_unless_dropped(*unsupported_params: str) -> ParamContract:
    return ParamContract(drop_params_off=Rejected(unsupported_params), drop_params_on=Forwarded({}))


CHAT_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "top_p": _rejected_unless_dropped("top_p"),
    "n": _passes_through("n"),
    "stop": _rejected_unless_dropped("stop"),
    "max_tokens": _forwarded_as({"max_completion_tokens": 64}),
    "max_completion_tokens": _passes_through("max_completion_tokens"),
    "presence_penalty": _rejected_unless_dropped("presence_penalty"),
    "frequency_penalty": _rejected_unless_dropped("frequency_penalty"),
    "logit_bias": _rejected_unless_dropped("logit_bias"),
    "logprobs": _rejected_unless_dropped("logprobs"),
    "top_logprobs": _rejected_unless_dropped("logprobs", "top_logprobs"),
    "seed": _passes_through("seed"),
    "user": _passes_through("user"),
    "safety_identifier": _passes_through("safety_identifier"),
    "metadata": _passes_through("metadata"),
    "store": _passes_through("store"),
    "service_tier": _passes_through("service_tier"),
    "prompt_cache_key": _passes_through("prompt_cache_key"),
    "prompt_cache_retention": _passes_through("prompt_cache_retention"),
    "reasoning_effort": _passes_through("reasoning_effort"),
    "verbosity": _passes_through("verbosity"),
    "response_format": _passes_through("response_format"),
    "modalities": _rejected_unless_dropped("modalities"),
    "audio": _rejected_unless_dropped("modalities", "audio"),
    "prediction": _rejected_unless_dropped("prediction"),
    "web_search_options": _rejected_unless_dropped("web_search_options"),
    "include_server_side_tool_invocations": _rejected_unless_dropped("include_server_side_tool_invocations"),
    "thinking": _rejected_unless_dropped("thinking"),
}

RESPONSES_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "tools": _forwarded_as(_RESPONSES_TOOLS),
    "tool_choice": _forwarded_as(_RESPONSES_TOOL_CHOICE),
    "parallel_tool_calls": _forwarded_as({**_RESPONSES_TOOLS, "parallel_tool_calls": False}),
    "functions": _forwarded_as(_RESPONSES_TOOLS),
    "function_call": _forwarded_as(_RESPONSES_TOOL_CHOICE),
}

_FUNCTIONS_BUG: Final = (
    "Azure gpt-6.1-sol only takes functions on the Responses API. LiteLLM routes `tools` there but sends `functions` "
    "to chat completions, so Azure returns a 400 with or without drop_params"
)

KNOWN_BUGS: Final = {
    "metadata": "the proxy consumes `metadata` as LiteLLM metadata, so Azure never receives it and the caller gets "
    "a 200 with or without drop_params",
    "functions": _FUNCTIONS_BUG,
    "function_call": _FUNCTIONS_BUG,
}


def test_azure_contracts_cover_every_shared_param() -> None:
    assert {"temperature", *CHAT_PARAM_CONTRACTS, *RESPONSES_PARAM_CONTRACTS} == set(CHAT_COMPLETIONS_PARAMS)


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize(
    ("base", "param", "contract"),
    [
        pytest.param(base, param, contract, id=param)
        for base, contracts in ((CHAT_BASE, CHAT_PARAM_CONTRACTS), (RESPONSES_BASE, RESPONSES_PARAM_CONTRACTS))
        for param, contract in contracts.items()
    ],
)
def test_chat_completions_params_azure(
    base: TranslationTestCase,
    param: str,
    contract: ParamContract,
    drop_params: bool | None,
    gateway: Gateway,
    provider: SharedProvider,
) -> None:
    if param in KNOWN_BUGS:
        pytest.skip(f"BUG: {KNOWN_BUGS[param]}")
    assert_param_contract(base, "azure", param, contract, drop_params, gateway, provider)


@pytest.mark.parametrize("drop_params", (None, False), ids=lambda value: f"drop_params-{value}")
def test_temperature_is_rejected_on_azure_while_reasoning(
    drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    response: Final = gateway.request(
        "POST",
        CHAT_BASE.litellm_endpoint,
        {
            **CHAT_BASE.litellm_request,
            **CHAT_COMPLETIONS_PARAMS["temperature"],
            **({} if drop_params is None else {"drop_params": drop_params}),
        },
    )
    assert provider.received() == ()
    assert (response.status_code, response.json()) == (
        400,
        {
            "error": {
                "message": f"litellm.UnsupportedParamsError: {AZURE_MODEL} doesn't support temperature=0.4 while "
                "reasoning is active. Only temperature=1 is supported unless reasoning_effort resolves to 'none', "
                "either set explicitly on the request or declared as the model's default_reasoning_effort. To drop "
                "unsupported params set `litellm.drop_params = True`\n\n"
                f"LiteLLM: model group 'azure/{AZURE_MODEL}' failed with the error above. No fallback was attempted.",
                "type": "invalid_request_error",
                "param": None,
                "code": "400",
            }
        },
    )


def test_temperature_is_dropped_on_azure_with_drop_params(gateway: Gateway, provider: SharedProvider) -> None:
    dropped: Final = _forwarded_as({})
    assert_param_contract(CHAT_BASE, "azure", "temperature", dropped, True, gateway, provider)
