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


def _forwarded_unless_dropped(param: str) -> ParamContract:
    return ParamContract(drop_params_off=Forwarded(RESPONSES_PARAMS[param]), drop_params_on=Forwarded({}))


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
    "top_logprobs": _forwarded_unless_dropped("top_logprobs"),
    "partial_images": _forwarded_unless_dropped("partial_images"),
}

REFUSED_DESPITE_AZURE_SUPPORT: Final = {
    "context_management": "Azure accepts `context_management` on gpt-6.1-sol (live check 2026-12-30), yet LiteLLM "
    "refuses it as unsupported unless `drop_params=True`, which forwards it",
}

FORWARDED_DESPITE_DROP_PARAMS: Final = {
    "top_logprobs": "Azure refuses `top_logprobs` on gpt-6.1-sol as a reasoning model (live check 2026-12-30), yet "
    "`drop_params=True` forwards it instead of dropping it",
    "partial_images": "Azure refuses `partial_images` on gpt-6.1-sol as an unknown parameter (live check 2026-12-30), "
    "yet `drop_params=True` forwards it instead of dropping it",
}

SILENTLY_DROPPED: Final = {
    "conversation": "LiteLLM drops `conversation` before the Azure request, so the response is not attached to it",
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
    if param in SILENTLY_DROPPED:
        pytest.skip(f"BUG: {SILENTLY_DROPPED[param]}")
    if not drop_params and param in REFUSED_DESPITE_AZURE_SUPPORT:
        pytest.skip(f"BUG: {REFUSED_DESPITE_AZURE_SUPPORT[param]}")
    if drop_params and param in FORWARDED_DESPITE_DROP_PARAMS:
        pytest.skip(f"BUG: {FORWARDED_DESPITE_DROP_PARAMS[param]}")
    assert_param_contract(GPT_6_1_SOL_TEST_CASE, param, contract, drop_params, gateway, provider)
