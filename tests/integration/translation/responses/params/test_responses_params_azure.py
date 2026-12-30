from collections.abc import Mapping
from typing import Final, get_type_hints

import pytest
from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.responses.bases.azure import GPT_6_1_SOL_TEST_CASE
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


def _refused_unless_dropped(message: str) -> ParamContract:
    return ParamContract(
        drop_params_off=Refused(
            {
                "error": {
                    "message": f"litellm.UnsupportedParamsError: {message}\n\nLiteLLM: model group "
                    "'azure/gpt-6.1-sol' failed with the error above. No fallback was attempted.",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "400",
                }
            }
        ),
        drop_params_on=Forwarded({}),
    )


GPT_6_1_SOL_PARAM_CONTRACTS: Final[Mapping[str, ParamContract]] = {
    **{param: _passes_through(param) for param in RESPONSES_PARAMS},
    "temperature": _refused_unless_dropped(
        "gpt-6.1-sol doesn't support temperature=0.4 while reasoning is active. Only temperature=1 is supported "
        "unless reasoning.effort resolves to 'none', either set explicitly on the request or declared as the "
        "model's default_reasoning_effort. To drop unsupported params set `litellm.drop_params = True`"
    ),
    "top_p": _refused_unless_dropped(
        "gpt-6.1-sol only supports top_p when reasoning.effort resolves to 'none', either set explicitly on the "
        "request or declared as the model's default_reasoning_effort. To drop unsupported params set "
        "`litellm.drop_params = True`"
    ),
    "context_management": _refused_unless_dropped(
        "LlmProviders.AZURE does not support parameters: {'context_management': [{'type': 'compaction', "
        "'compact_threshold': 200000}]}, for model=gpt-6.1-sol. To drop these, set `litellm.drop_params=True` or "
        "for proxy:\n\n`litellm_settings:\n drop_params: true`\n"
    ),
}

FORWARDED_DESPITE_DROP_PARAMS: Final = {
    "context_management": "Azure refuses `context_management` as unsupported, yet `drop_params=True` forwards it "
    "to Azure instead of dropping it",
}


def test_param_table_covers_every_responses_api_param() -> None:
    assert (
        set(get_type_hints(ResponsesAPIOptionalRequestParams)) - STREAMING_PARAMS
        <= set(RESPONSES_PARAMS)
        == set(GPT_6_1_SOL_PARAM_CONTRACTS)
    )


@pytest.mark.parametrize("drop_params", DROP_PARAMS_SETTINGS, ids=lambda value: f"drop_params-{value}")
@pytest.mark.parametrize(("param", "contract"), tuple(GPT_6_1_SOL_PARAM_CONTRACTS.items()))
def test_responses_params_azure_gpt_6_1_sol(
    param: str,
    contract: ParamContract,
    drop_params: bool | None,
    gateway: Gateway,
    provider: SharedProvider,
) -> None:
    if drop_params and param in FORWARDED_DESPITE_DROP_PARAMS:
        pytest.skip(f"BUG: {FORWARDED_DESPITE_DROP_PARAMS[param]}")
    assert_param_contract(GPT_6_1_SOL_TEST_CASE, param, contract, drop_params, gateway, provider)
