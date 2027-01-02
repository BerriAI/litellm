from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Final

from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.messages.params.param_values import MESSAGES_PARAMS
from integration.translation.runner import assert_translation
from pydantic import JsonValue

DROP_PARAMS_SETTINGS: Final[tuple[bool | None, ...]] = (None, False, True)


@dataclass(frozen=True, slots=True)
class Forwarded:
    provider_request: Mapping[str, JsonValue]
    provider_headers: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Rejected:
    error_message: str
    error_details: Mapping[str, JsonValue] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ParamContract:
    drop_params_off: Forwarded | Rejected
    drop_params_on: Forwarded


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
        **MESSAGES_PARAMS[param],
        **({} if drop_params is None else {"drop_params": drop_params}),
    }
    if isinstance(outcome, Forwarded):
        assert_translation(
            replace(
                base,
                scenario=f"{param}-drop_params-{drop_params}",
                litellm_request=litellm_request,
                expected_provider_headers={**base.expected_provider_headers, **outcome.provider_headers},
                expected_provider_request={**base.expected_provider_request, **outcome.provider_request},
            ),
            gateway,
            provider,
        )
        return
    response: Final = gateway.request("POST", base.litellm_endpoint, litellm_request)
    assert provider.received() == ()
    assert (response.status_code, response.json()) == (
        400,
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": f"{outcome.error_message}\n\nLiteLLM: model group '{base.litellm_request['model']}' "
                "failed with the error above. No fallback was attempted.",
                **({} if outcome.error_details is None else {"details": outcome.error_details}),
            },
        },
    )
