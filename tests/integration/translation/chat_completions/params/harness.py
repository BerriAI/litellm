from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final

from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration.translation.case import TranslationTestCase
from integration.translation.chat_completions.params.param_values import CHAT_COMPLETIONS_PARAMS
from integration.translation.runner import assert_translation
from pydantic import JsonValue

DROP_PARAMS_SETTINGS: Final[tuple[bool | None, ...]] = (None, False, True)


@dataclass(frozen=True, slots=True)
class Forwarded:
    provider_request: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class Rejected:
    unsupported_params: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RejectedBecause:
    reason: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ParamContract:
    drop_params_off: Forwarded | Rejected | RejectedBecause
    drop_params_on: Forwarded


def assert_param_contract(
    base: TranslationTestCase,
    litellm_provider: str,
    param: str,
    contract: ParamContract,
    drop_params: bool | None,
    gateway: Gateway,
    provider: SharedProvider,
) -> None:
    outcome: Final = contract.drop_params_on if drop_params else contract.drop_params_off
    litellm_request: Final[Mapping[str, JsonValue]] = {
        **base.litellm_request,
        **CHAT_COMPLETIONS_PARAMS[param],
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
    reason: Final = (
        outcome.reason
        if isinstance(outcome, RejectedBecause)
        else _unsupported_params_reason(litellm_provider, base, list(outcome.unsupported_params))
    )
    assert (response.status_code, response.json()) == (
        400,
        {
            "error": {
                "message": f"litellm.UnsupportedParamsError: {reason}\n\n"
                f"LiteLLM: model group '{base.litellm_request['model']}' failed with the error above. "
                "No fallback was attempted.",
                "type": "invalid_request_error",
                "param": None,
                "code": "400",
            }
        },
    )


def _unsupported_params_reason(litellm_provider: str, base: TranslationTestCase, unsupported: list[str]) -> str:
    return (
        f"{litellm_provider} does not support parameters: {unsupported}, for "
        f"model={str(base.litellm_request['model']).removeprefix(f'{litellm_provider}/')}. "
        "To drop these, set `litellm.drop_params=True` or for "
        "proxy:\n\n`litellm_settings:\n drop_params: true`\n. \n If you want to use these params dynamically send "
        f"allowed_openai_params={unsupported} in your request."
    )
