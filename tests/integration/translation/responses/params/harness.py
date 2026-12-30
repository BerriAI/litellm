from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final

from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.responses.params.param_values import RESPONSES_PARAMS
from integration.translation.runner import assert_translation
from pydantic import JsonValue

DROP_PARAMS_SETTINGS: Final[tuple[bool | None, ...]] = (None, False, True)


@dataclass(frozen=True, slots=True)
class Forwarded:
    """The provider receives the base request with these top-level keys set."""

    provider_request: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class Refused:
    """LiteLLM answers with this exact body and status before any provider call."""

    litellm_response: Mapping[str, JsonValue]
    status_code: int = 400


@dataclass(frozen=True, slots=True, kw_only=True)
class ParamContract:
    drop_params_off: Forwarded | Refused
    drop_params_on: Forwarded | Refused


def assert_param_contract(
    base: TranslationTestCase,
    param: str,
    contract: ParamContract,
    drop_params: bool | None,
    gateway: Gateway,
    provider: SharedProvider,
) -> None:
    outcome: Final = contract.drop_params_on if drop_params else contract.drop_params_off
    litellm_request: Final[Mapping[str, JsonValue]] = {
        **base.litellm_request,
        **RESPONSES_PARAMS[param],
        **({} if drop_params is None else {"drop_params": drop_params}),
    }
    if isinstance(outcome, Forwarded):
        assert_translation(
            replace(
                base,
                scenario=f"{param}-drop_params-{drop_params}",
                litellm_request=litellm_request,
                expected_provider_request={**base.expected_provider_request, **outcome.provider_request},
            ),
            gateway,
            provider,
        )
        return
    response: Final = gateway.request("POST", base.litellm_endpoint, litellm_request)
    assert provider.received() == ()
    assert (response.status_code, response.json()) == (outcome.status_code, outcome.litellm_response)
