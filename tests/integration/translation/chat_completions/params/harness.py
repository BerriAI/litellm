import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final

from integration._support.client import Gateway
from integration._support.provider import SharedProvider
from integration._support.wire import Reply
from integration.translation.case import TranslationTestCase
from integration.translation.chat_completions.params.table import CHAT_COMPLETIONS_PARAMS
from integration.translation.runner import assert_translation
from pydantic import JsonValue

DROP_PARAMS_SETTINGS: Final[tuple[bool | None, ...]] = (None, False, True)


@dataclass(frozen=True, slots=True)
class Forwarded:
    provider_request: Mapping[str, JsonValue]


@dataclass(frozen=True, slots=True)
class Rejected:
    unsupported_params: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class ParamContract:
    drop_params_off: Forwarded | Rejected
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
    provider.expect(Reply(body=json.dumps(base.mock_provider_response).encode()))
    try:
        response: Final = gateway.request("POST", base.litellm_endpoint, litellm_request)
        assert provider.received() == ()
    finally:
        provider.replies.clear()
    unsupported: Final = list(outcome.unsupported_params)
    assert (response.status_code, response.json()) == (
        400,
        {
            "error": {
                "message": f"litellm.UnsupportedParamsError: {litellm_provider} does not support parameters: "
                f"{unsupported}, for model={base.expected_provider_request['model']}. To drop these, set "
                "`litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n. \n If you "
                f"want to use these params dynamically send allowed_openai_params={unsupported} in your request.\n\n"
                f"LiteLLM: model group '{base.litellm_request['model']}' failed with the error above. "
                "No fallback was attempted.",
                "type": "invalid_request_error",
                "param": None,
                "code": "400",
            }
        },
    )
