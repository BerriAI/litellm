from collections.abc import Mapping
from itertools import chain
from typing import Final, get_type_hints

import pytest
from _pytest.mark.structures import ParameterSet
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.responses.bases.openai import (
    GPT_5_6_LUNA_TEST_CASE,
    GPT_5_6_SOL_TEST_CASE,
    GPT_6_1_SOL_TEST_CASE,
)
from integration.translation.responses.params.harness import (
    DROP_PARAMS_SETTINGS,
    Forwarded,
    ParamContract,
    Refused,
    assert_param_contract,
)
from integration.translation.responses.params.param_values import RESPONSES_PARAMS

from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams

STREAMING_PARAMS: Final = frozenset({"stream", "stream_options"})


def _passes_through(param: str) -> ParamContract:
    forwarded: Final = Forwarded(RESPONSES_PARAMS[param])
    return ParamContract(drop_params_off=forwarded, drop_params_on=forwarded)


def _refused_unless_dropped(message: str, deployment: str) -> ParamContract:
    return ParamContract(
        drop_params_off=Refused(
            {
                "error": {
                    "message": f"litellm.UnsupportedParamsError: {message} To drop unsupported params set "
                    f"`litellm.drop_params = True`\n\nLiteLLM: model group '{deployment}' failed with the error "
                    "above. No fallback was attempted.",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "400",
                }
            }
        ),
        drop_params_on=Forwarded({}),
    )


def _reasoning_model_contracts(model: str) -> Mapping[str, ParamContract]:
    return {
        **{param: _passes_through(param) for param in RESPONSES_PARAMS},
        "temperature": _refused_unless_dropped(
            f"{model} doesn't support temperature=0.4 while reasoning is active. Only temperature=1 is supported "
            "unless reasoning.effort resolves to 'none', either set explicitly on the request or declared as the "
            "model's default_reasoning_effort.",
            f"openai/{model}",
        ),
        "top_p": _refused_unless_dropped(
            f"{model} only supports top_p when reasoning.effort resolves to 'none', either set explicitly on the "
            "request or declared as the model's default_reasoning_effort.",
            f"openai/{model}",
        ),
    }


_GPT_6_1_SOL_PROVIDER_INPUT: Final = GPT_6_1_SOL_TEST_CASE.expected_provider_request["input"]
assert isinstance(_GPT_6_1_SOL_PROVIDER_INPUT, list)
_GPT_6_1_SOL_EXPLICIT_CACHE_BREAKPOINT_FORWARDED: Final = Forwarded(
    {
        **RESPONSES_PARAMS["prompt_cache_options"],
        "input": [
            *_GPT_6_1_SOL_PROVIDER_INPUT[:-1],
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Read the validation file first so we can understand how zero and "
                        "negative quantities are handled.",
                        "prompt_cache_breakpoint": {"mode": "explicit"},
                    }
                ],
            },
        ],
    }
)
_GPT_6_1_SOL_PROMPT_CACHE_OPTIONS_CONTRACT: Final = ParamContract(
    drop_params_off=_GPT_6_1_SOL_EXPLICIT_CACHE_BREAKPOINT_FORWARDED,
    drop_params_on=_GPT_6_1_SOL_EXPLICIT_CACHE_BREAKPOINT_FORWARDED,
)

MODEL_PARAM_CONTRACTS: Final[tuple[tuple[TranslationTestCase, Mapping[str, ParamContract]], ...]] = (
    (GPT_5_6_SOL_TEST_CASE, _reasoning_model_contracts("gpt-5.6-sol")),
    (GPT_5_6_LUNA_TEST_CASE, _reasoning_model_contracts("gpt-5.6-luna")),
    (
        GPT_6_1_SOL_TEST_CASE,
        {
            **_reasoning_model_contracts("gpt-6.1-sol"),
            "prompt_cache_options": _GPT_6_1_SOL_PROMPT_CACHE_OPTIONS_CONTRACT,
        },
    ),
)


SILENTLY_DROPPED: Final = {
    "conversation": "LiteLLM drops `conversation` before the OpenAI request, so the response is not attached to it",
}


def _param_cases(base: TranslationTestCase, contracts: Mapping[str, ParamContract]) -> tuple[ParameterSet, ...]:
    return tuple(
        pytest.param(base, param, contract, id=f"{base.litellm_request['model']}-{param}")
        for param, contract in contracts.items()
    )


@pytest.mark.parametrize(
    "contracts",
    [contracts for _, contracts in MODEL_PARAM_CONTRACTS],
    ids=[base.id for base, _ in MODEL_PARAM_CONTRACTS],
)
def test_param_table_covers_every_responses_api_param(contracts: Mapping[str, ParamContract]) -> None:
    assert (
        set(get_type_hints(ResponsesAPIOptionalRequestParams)) - STREAMING_PARAMS
        <= set(RESPONSES_PARAMS)
        == set(contracts)
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize(
    ("base", "param", "contract"),
    tuple(chain.from_iterable(_param_cases(base, contracts) for base, contracts in MODEL_PARAM_CONTRACTS)),
)
def test_responses_params_openai(
    base: TranslationTestCase,
    param: str,
    contract: ParamContract,
    drop_params: bool | None,
    gateway: Gateway,
    provider: SharedProvider,
) -> None:
    if param in SILENTLY_DROPPED:
        pytest.skip(f"BUG: {SILENTLY_DROPPED[param]}")
    assert_param_contract(base, param, contract, drop_params, gateway, provider)
