from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import chain
from typing import Final

import pytest
from _pytest.mark.structures import ParameterSet
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.chat_completions.bases.openai import (
    GPT_5_4_TEST_CASE,
    GPT_5_6_LUNA_TEST_CASE,
    GPT_5_6_SOL_TEST_CASE,
    GPT_6_1_SOL_TEST_CASE,
)
from integration.translation.chat_completions.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Rejected,
    assert_param_contract,
)
from integration.translation.chat_completions.params.param_values import CHAT_COMPLETIONS_PARAMS
from litellm.constants import OPENAI_CHAT_COMPLETION_PARAMS, OPENAI_CHAT_COMPLETION_TRANSPORT_PARAMS

STREAMING_PARAMS: Final = frozenset({"stream", "stream_options"})

_MESSAGES: Final = [
    {"role": "system", "content": "You are a terse assistant."},
    {"role": "user", "content": "Say hello."},
]


def _params_base(case: TranslationTestCase) -> TranslationTestCase:
    deployment: Final = case.litellm_request["model"]
    assert isinstance(deployment, str)
    return replace(
        case,
        litellm_request={"model": deployment, "messages": _MESSAGES, "cache": {"no-cache": True}},
        expected_provider_request={"messages": _MESSAGES, "model": deployment.removeprefix("openai/")},
    )


GPT_5_4_PARAMS_BASE: Final = _params_base(GPT_5_4_TEST_CASE)
GPT_5_6_SOL_PARAMS_BASE: Final = _params_base(GPT_5_6_SOL_TEST_CASE)
GPT_5_6_LUNA_PARAMS_BASE: Final = _params_base(GPT_5_6_LUNA_TEST_CASE)
GPT_6_1_SOL_PARAMS_BASE: Final = _params_base(
    replace(
        GPT_6_1_SOL_TEST_CASE,
        expected_provider_endpoint="/chat/completions",
        mock_provider_response={**GPT_5_6_SOL_TEST_CASE.mock_provider_response, "model": "gpt-6.1-sol"},
        expected_litellm_response={**GPT_5_6_SOL_TEST_CASE.expected_litellm_response, "model": "openai/gpt-6.1-sol"},
    )
)


@dataclass(frozen=True, slots=True)
class RefusedWhileReasoning:
    """A param LiteLLM refuses with its own message because the model reasons by default. `refusal` is that message
    after the model name."""

    refusal: str


def _passes_through(param: str) -> ParamContract:
    forwarded: Final = Forwarded(CHAT_COMPLETIONS_PARAMS[param])
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _rejected_unless_dropped(*unsupported_params: str) -> ParamContract:
    return ParamContract(drop_params_off=Rejected(unsupported_params), drop_params_on=Forwarded({}))


_REFUSES_SAMPLING_PARAMS: Final = RefusedWhileReasoning(
    "only supports logprobs, top_p, top_logprobs when reasoning_effort resolves to 'none', either set explicitly on "
    "the request or declared as the model's default_reasoning_effort. Current reasoning_effort=None. To drop "
    "unsupported params set `litellm.drop_params = True`"
)
_REFUSES_TEMPERATURE: Final = RefusedWhileReasoning(
    "doesn't support temperature=0.4 while reasoning is active. Only temperature=1 is supported unless "
    "reasoning_effort resolves to 'none', either set explicitly on the request or declared as the model's "
    "default_reasoning_effort. To drop unsupported params set `litellm.drop_params = True`"
)

_MAX_COMPLETION_TOKENS: Final = Forwarded({"max_completion_tokens": 64})

GPT_5_4_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    "temperature": _passes_through("temperature"),
    "top_p": _passes_through("top_p"),
    "n": _passes_through("n"),
    "stop": _rejected_unless_dropped("stop"),
    "max_tokens": ParamContract(drop_params_off=_MAX_COMPLETION_TOKENS, drop_params_on=_MAX_COMPLETION_TOKENS),
    "max_completion_tokens": _passes_through("max_completion_tokens"),
    "presence_penalty": _rejected_unless_dropped("presence_penalty"),
    "frequency_penalty": _rejected_unless_dropped("frequency_penalty"),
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

GPT_5_6_PARAM_CONTRACTS: Final[Mapping[str, ParamContract | RefusedWhileReasoning]] = {
    **GPT_5_4_PARAM_CONTRACTS,
    "temperature": _REFUSES_TEMPERATURE,
    "top_p": _REFUSES_SAMPLING_PARAMS,
    "logprobs": _REFUSES_SAMPLING_PARAMS,
    "top_logprobs": _REFUSES_SAMPLING_PARAMS,
}

GPT_6_1_PARAM_CONTRACTS: Final[Mapping[str, ParamContract | RefusedWhileReasoning]] = {
    **GPT_5_4_PARAM_CONTRACTS,
    "temperature": _REFUSES_TEMPERATURE,
    "top_p": _rejected_unless_dropped("top_p"),
    "logprobs": _rejected_unless_dropped("logprobs"),
    "top_logprobs": _rejected_unless_dropped("logprobs", "top_logprobs"),
}

MODEL_PARAM_CONTRACTS: Final[
    tuple[tuple[TranslationTestCase, Mapping[str, ParamContract | RefusedWhileReasoning]], ...]
] = (
    (GPT_5_4_PARAMS_BASE, GPT_5_4_PARAM_CONTRACTS),
    (GPT_5_6_SOL_PARAMS_BASE, GPT_5_6_PARAM_CONTRACTS),
    (GPT_5_6_LUNA_PARAMS_BASE, GPT_5_6_PARAM_CONTRACTS),
    (GPT_6_1_SOL_PARAMS_BASE, GPT_6_1_PARAM_CONTRACTS),
)


def _param_cases(
    base: TranslationTestCase, contracts: Mapping[str, ParamContract | RefusedWhileReasoning]
) -> tuple[ParameterSet, ...]:
    return tuple(
        pytest.param(base, param, contract, id=f"{base.litellm_request['model']}-{param}")
        for param, contract in contracts.items()
    )


SILENTLY_DROPPED: Final = {
    "metadata": "the proxy consumes `metadata` as LiteLLM metadata, so OpenAI never receives it and the caller gets "
    "a 200 with or without drop_params",
}


@pytest.mark.parametrize(
    "contracts",
    [contracts for _, contracts in MODEL_PARAM_CONTRACTS],
    ids=[base.id for base, _ in MODEL_PARAM_CONTRACTS],
)
def test_param_table_covers_every_openai_chat_completion_param(
    contracts: Mapping[str, ParamContract | RefusedWhileReasoning],
) -> None:
    assert (
        set(OPENAI_CHAT_COMPLETION_PARAMS) - OPENAI_CHAT_COMPLETION_TRANSPORT_PARAMS - STREAMING_PARAMS
        <= set(CHAT_COMPLETIONS_PARAMS)
        == set(contracts)
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize(
    ("base", "param", "contract"),
    tuple(chain.from_iterable(_param_cases(base, contracts) for base, contracts in MODEL_PARAM_CONTRACTS)),
)
def test_chat_completions_params_openai(
    base: TranslationTestCase,
    param: str,
    contract: ParamContract | RefusedWhileReasoning,
    drop_params: bool | None,
    gateway: Gateway,
    provider: SharedProvider,
) -> None:
    if param in SILENTLY_DROPPED:
        pytest.skip(f"BUG: {SILENTLY_DROPPED[param]}")
    if isinstance(contract, ParamContract):
        assert_param_contract(base, "openai", param, contract, drop_params, gateway, provider)
        return
    if drop_params:
        assert_param_contract(
            base,
            "openai",
            param,
            ParamContract(drop_params_off=Forwarded({}), drop_params_on=Forwarded({})),
            drop_params,
            gateway,
            provider,
        )
        return
    response: Final = gateway.request(
        "POST",
        base.litellm_endpoint,
        {
            **base.litellm_request,
            **CHAT_COMPLETIONS_PARAMS[param],
            **({} if drop_params is None else {"drop_params": drop_params}),
        },
    )
    assert provider.received() == ()
    assert (response.status_code, response.json()) == (
        400,
        {
            "error": {
                "message": f"litellm.UnsupportedParamsError: {base.expected_provider_request['model']} "
                f"{contract.refusal}\n\nLiteLLM: model group '{base.litellm_request['model']}' failed with the error "
                "above. No fallback was attempted.",
                "type": "invalid_request_error",
                "param": None,
                "code": "400",
            }
        },
    )
