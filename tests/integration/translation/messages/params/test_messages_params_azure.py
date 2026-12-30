from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.messages.bases.azure import GPT_5_6_SOL_TEST_CASE, GPT_6_1_SOL_TEST_CASE
from integration.translation.messages.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Rejected,
    assert_param_contract,
)
from integration.translation.messages.params.param_values import MESSAGES_PARAMS
from pydantic import JsonValue

AZURE_MODEL: Final = "gpt-6.1-sol"

_LITELLM_REQUEST: Final[Mapping[str, JsonValue]] = {
    "model": f"azure/{AZURE_MODEL}",
    "messages": [{"role": "user", "content": "Say hello."}],
    "max_tokens": 1024,
    "cache": {"no-cache": True},
}

CHAT_BASE: Final = replace(
    GPT_5_6_SOL_TEST_CASE,
    litellm_request=_LITELLM_REQUEST,
    expected_provider_endpoint=f"/openai/deployments/{AZURE_MODEL}/chat/completions?api-version=2025-04-01-preview",
    expected_provider_request={
        "messages": [{"role": "user", "content": "Say hello."}],
        "model": AZURE_MODEL,
        "max_completion_tokens": 1024,
    },
    mock_provider_response={**GPT_5_6_SOL_TEST_CASE.mock_provider_response, "model": AZURE_MODEL},
    expected_litellm_response={**GPT_5_6_SOL_TEST_CASE.expected_litellm_response, "model": f"azure/{AZURE_MODEL}"},
)

RESPONSES_BASE: Final = replace(
    GPT_6_1_SOL_TEST_CASE,
    litellm_request=_LITELLM_REQUEST,
    expected_provider_request={
        "model": AZURE_MODEL,
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Say hello."}]}],
        "max_output_tokens": 1024,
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


def _forwarded_as(provider_request: Mapping[str, JsonValue]) -> ParamContract:
    forwarded: Final = Forwarded(provider_request)
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _rejected_unless_dropped(*unsupported_params: str) -> ParamContract:
    unsupported: Final = list(unsupported_params)
    return ParamContract(
        drop_params_off=Rejected(
            f"litellm.UnsupportedParamsError: azure does not support parameters: {unsupported}, for "
            f"model={AZURE_MODEL}. To drop these, set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n "
            "drop_params: true`\n. \n If you want to use these params dynamically send "
            f"allowed_openai_params={unsupported} in your request."
        ),
        drop_params_on=Forwarded({}),
    )


CHAT_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "max_tokens": _forwarded_as({"max_completion_tokens": 64}),
    "metadata": _forwarded_as({"user": "synthetic-end-user"}),
    "stop_sequences": _rejected_unless_dropped("stop"),
    "system": _forwarded_as(
        {
            "messages": [
                {"role": "system", "content": "You are a terse assistant."},
                {"role": "user", "content": "Say hello."},
            ]
        }
    ),
    "temperature": ParamContract(
        drop_params_off=Rejected(
            f"litellm.UnsupportedParamsError: {AZURE_MODEL} doesn't support temperature=0.4 while reasoning is "
            "active. Only temperature=1 is supported unless reasoning_effort resolves to 'none', either set "
            "explicitly on the request or declared as the model's default_reasoning_effort. To drop unsupported "
            "params set `litellm.drop_params = True`"
        ),
        drop_params_on=Forwarded({}),
    ),
    "top_p": _rejected_unless_dropped("top_p"),
    "top_k": _rejected_unless_dropped("top_k"),
    "thinking": _forwarded_as({"reasoning_effort": "high"}),
    "reasoning_effort": _forwarded_as({"reasoning_effort": "low"}),
    "output_config": _forwarded_as({"reasoning_effort": "low"}),
    "output_format": _forwarded_as(
        {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": {
                        "type": "object",
                        "properties": {"greeting": {"type": "string"}},
                        "required": ["greeting"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                },
            }
        }
    ),
    "mcp_servers": _rejected_unless_dropped("mcp_servers"),
    "container": _rejected_unless_dropped("container"),
    "context_management": _forwarded_as({}),
    "compaction": _rejected_unless_dropped("compaction"),
    "cache_control": _rejected_unless_dropped("cache_control"),
    "service_tier": _forwarded_as({"service_tier": "auto"}),
    "speed": _rejected_unless_dropped("speed"),
    "inference_geo": _rejected_unless_dropped("inference_geo"),
    "safeguards": _forwarded_as({}),
    "resumption": _rejected_unless_dropped("resumption"),
    "server_timeout_minutes": _rejected_unless_dropped("server_timeout_minutes"),
    "diagnostics": _rejected_unless_dropped("diagnostics"),
}

RESPONSES_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "tools": _forwarded_as(_RESPONSES_TOOLS),
    "tool_choice": _forwarded_as({**_RESPONSES_TOOLS, "tool_choice": {"type": "function", "name": "get_weather"}}),
}


def _reaches_azure(param: str, azure_error: str) -> str:
    return (
        f"`{param}` reaches Azure chat completions unchanged with or without drop_params, and Azure answers 400 "
        f"`{azure_error}`"
    )


KNOWN_BUGS: Final[Mapping[str, str]] = {
    "top_k": _reaches_azure("top_k", "Unknown parameter: 'top_k'. Did you mean 'top_p'?"),
    "mcp_servers": _reaches_azure("mcp_servers", "Unknown parameter: 'mcp_servers'."),
    "container": "the Anthropic `code_execution_20250825` tool sent with `container` reaches Azure chat completions "
    "unchanged with or without drop_params, and Azure answers 400 `Invalid value: 'code_execution_20250825'. "
    "Supported values are: 'function' and 'custom'.`",
    "compaction": _reaches_azure("compaction", "Unknown parameter: 'compaction'."),
    "cache_control": _reaches_azure("cache_control", "Unknown parameter: 'cache_control'."),
    "speed": "`speed` reaches Azure chat completions unchanged unless drop_params is on, and Azure answers 400 "
    "`Unknown parameter: 'speed'. Did you mean 'seed'?`",
    "inference_geo": _reaches_azure("inference_geo", "Unknown parameter: 'inference_geo'."),
    "resumption": _reaches_azure("resumption", "Unknown parameter: 'resumption'."),
    "server_timeout_minutes": _reaches_azure("server_timeout_minutes", "Unknown parameter: 'server_timeout_minutes'."),
    "diagnostics": _reaches_azure("diagnostics", "Unknown parameter: 'diagnostics'."),
}

DROPPED_BY_DROP_PARAMS: Final = frozenset({"speed"})


def test_azure_contracts_cover_every_shared_param() -> None:
    assert {"thread", *CHAT_PARAM_CONTRACTS, *RESPONSES_PARAM_CONTRACTS} == set(MESSAGES_PARAMS)


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", (*CHAT_PARAM_CONTRACTS, *RESPONSES_PARAM_CONTRACTS))
def test_messages_params_azure(param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider) -> None:
    if param in KNOWN_BUGS and not (drop_params and param in DROPPED_BY_DROP_PARAMS):
        pytest.skip(f"BUG: {KNOWN_BUGS[param]}")
    base, contracts = (
        (RESPONSES_BASE, RESPONSES_PARAM_CONTRACTS)
        if param in RESPONSES_PARAM_CONTRACTS
        else (CHAT_BASE, CHAT_PARAM_CONTRACTS)
    )
    assert_param_contract(base, param, contracts[param], drop_params, gateway, provider)


@pytest.mark.parametrize("drop_params", (None, False), ids=lambda value: f"drop_params-{value}")
def test_thread_is_rejected_on_azure(drop_params: bool | None, gateway: Gateway, provider: SharedProvider) -> None:
    response: Final = gateway.request(
        "POST",
        CHAT_BASE.litellm_endpoint,
        {
            **CHAT_BASE.litellm_request,
            **MESSAGES_PARAMS["thread"],
            **({} if drop_params is None else {"drop_params": drop_params}),
        },
    )
    assert provider.received() == ()
    assert (response.status_code, response.json()) == (
        400,
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": 'litellm.BadRequestError: AzureException BadRequestError - {"type": "error", "error": '
                '{"type": "invalid_request_error", "message": "message threads are not supported for provider azure. '
                "Send the request without thread, or set drop_params to serve it without a server-side thread\", "
                '"details": {"error_code": "thread_unsupported_request"}}}\n\n'
                f"LiteLLM: model group 'azure/{AZURE_MODEL}' failed with the error above. No fallback was attempted.",
                "details": {"error_code": "thread_unsupported_request"},
            },
        },
    )


def test_thread_is_dropped_on_azure_with_drop_params(gateway: Gateway, provider: SharedProvider) -> None:
    assert_param_contract(CHAT_BASE, "thread", _forwarded_as({}), True, gateway, provider)
