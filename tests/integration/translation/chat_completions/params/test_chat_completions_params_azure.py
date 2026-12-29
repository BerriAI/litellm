from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.chat_completions.bases.azure import GPT_5_4_TEST_CASE
from integration.translation.chat_completions.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Rejected,
    assert_param_contract,
)
from integration.translation.chat_completions.params.param_values import CHAT_COMPLETIONS_PARAMS

GPT_5_4_PARAMS_BASE: Final = replace(
    GPT_5_4_TEST_CASE,
    litellm_request={
        "model": "azure/gpt-5.4",
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "cache": {"no-cache": True},
    },
    expected_provider_request={
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Say hello."},
        ],
        "model": "gpt-5.4",
        "stream": False,
    },
)


def _passes_through(param: str) -> ParamContract:
    forwarded: Final = Forwarded(CHAT_COMPLETIONS_PARAMS[param])
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _rejected_unless_dropped(*unsupported_params: str) -> ParamContract:
    return ParamContract(drop_params_off=Rejected(unsupported_params), drop_params_on=Forwarded({}))


_MAX_COMPLETION_TOKENS: Final = Forwarded({"max_completion_tokens": 64})

GPT_5_4_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "temperature": _passes_through("temperature"),
    "top_p": _passes_through("top_p"),
    "n": _passes_through("n"),
    "stop": _rejected_unless_dropped("stop"),
    "max_tokens": ParamContract(drop_params_off=_MAX_COMPLETION_TOKENS, drop_params_on=_MAX_COMPLETION_TOKENS),
    "max_completion_tokens": _passes_through("max_completion_tokens"),
    "presence_penalty": _passes_through("presence_penalty"),
    "frequency_penalty": _passes_through("frequency_penalty"),
    "logit_bias": _rejected_unless_dropped("logit_bias"),
    "logprobs": _passes_through("logprobs"),
    "top_logprobs": _passes_through("top_logprobs"),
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
    "tools": _passes_through("tools"),
    "tool_choice": _passes_through("tool_choice"),
    "parallel_tool_calls": _passes_through("parallel_tool_calls"),
    "functions": _passes_through("functions"),
    "function_call": _passes_through("function_call"),
    "modalities": _rejected_unless_dropped("modalities"),
    "audio": _rejected_unless_dropped("modalities", "audio"),
    "prediction": _rejected_unless_dropped("prediction"),
    "web_search_options": _rejected_unless_dropped("web_search_options"),
    "include_server_side_tool_invocations": _rejected_unless_dropped("include_server_side_tool_invocations"),
    "thinking": _rejected_unless_dropped("thinking"),
}

_PENALTY_BUG: Final = (
    "Azure gpt-5.4 accepts this at its default reasoning effort, but LiteLLM returns a 400 with drop_params off and "
    "removes it with drop_params on"
)

KNOWN_BUGS: Final = {
    "metadata": "the proxy consumes `metadata` as LiteLLM metadata, so Azure never receives it and the caller gets "
    "a 200 with or without drop_params",
    "presence_penalty": _PENALTY_BUG,
    "frequency_penalty": _PENALTY_BUG,
}


def test_azure_contracts_cover_every_shared_param() -> None:
    assert set(GPT_5_4_PARAM_CONTRACTS) == set(CHAT_COMPLETIONS_PARAMS)


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize("param", GPT_5_4_PARAM_CONTRACTS)
def test_chat_completions_params_azure(
    param: str, drop_params: bool | None, gateway: Gateway, provider: SharedProvider
) -> None:
    if param in KNOWN_BUGS:
        pytest.skip(f"BUG: {KNOWN_BUGS[param]}")
    assert_param_contract(
        GPT_5_4_PARAMS_BASE, "azure", param, GPT_5_4_PARAM_CONTRACTS[param], drop_params, gateway, provider
    )
