from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal

from litellm.exceptions import GuardrailRaisedException
from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api.generic_guardrail_api import (
    HEADER_PRESENT_PLACEHOLDER,
    GenericGuardrailAPI,
)
from litellm.types.guardrails import Mode
from litellm.types.llms.openai import AllMessageValues
from litellm.types.proxy.guardrails.guardrail_hooks.generic_guardrail_api import GenericGuardrailAPIRequest
from litellm.types.proxy.guardrails.guardrail_hooks.realmlabs import (
    RealmLabsGuardrailConfigModel,
)

APP_ID_PARAM: Final = "realm_app_id"
APP_ID_HEADER: Final = "x-realm-appid"


def _names_an_app(guardrail_request: GenericGuardrailAPIRequest) -> bool:
    if (guardrail_request.additional_provider_specific_params or {}).get(APP_ID_PARAM):
        return True
    forwarded: Final = (guardrail_request.request_headers or {}).items()
    return any(
        name.lower() == APP_ID_HEADER and value not in ("", HEADER_PRESENT_PLACEHOLDER) for name, value in forwarded
    )


class RealmLabsGuardrail(GenericGuardrailAPI):
    """Realm Labs guardrail via the LiteLLM Generic Guardrail API contract."""

    def __init__(
        self,
        api_base: str,
        api_key: str | None = None,
        additional_provider_specific_params: Mapping[str, object] | None = None,
        unreachable_fallback: Literal["fail_closed", "fail_open"] = "fail_closed",
        fail_on_error: bool | None = True,
        extra_headers: Sequence[str] | None = None,
        guardrail_name: str | None = None,
        event_hook: str | Sequence[str] | Mode | None = None,
        default_on: bool | None = False,
        timeout: float | None = None,
        streaming_transform_mode: Literal["block_only", "incremental_diff"] | None = None,
        streaming_buffer_until_moderated: bool | None = None,
        streaming_end_of_stream_only: bool | None = None,
        streaming_sampling_rate: int | None = None,
    ) -> None:
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # parent takes untyped **kwargs
            api_base=api_base,
            api_key=api_key,
            additional_provider_specific_params=additional_provider_specific_params,
            unreachable_fallback=unreachable_fallback,
            fail_on_error=fail_on_error,
            extra_headers=extra_headers,
            guardrail_name=guardrail_name,
            event_hook=event_hook,
            default_on=default_on,
            timeout=timeout,
            streaming_transform_mode=streaming_transform_mode,
            streaming_buffer_until_moderated=streaming_buffer_until_moderated,
            streaming_end_of_stream_only=streaming_end_of_stream_only,
            streaming_sampling_rate=streaming_sampling_rate,
        )

    def get_guardrail_dynamic_request_body_params(
        self,
        request_data: dict[str, object],  # mutable-ok: the parent's parameter type
    ) -> dict[str, object]:  # mutable-ok: the parent's return type
        requested: Final = MappingProxyType[str, object](
            super().get_guardrail_dynamic_request_body_params(request_data)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # the base helper returns an untyped dict
            or {}
        )
        set_in_config: Final = self.additional_provider_specific_params
        return {key: value for key, value in requested.items() if key not in set_in_config}

    def _request_body(
        self,
        guardrail_request: GenericGuardrailAPIRequest,
        structured_messages: Sequence[AllMessageValues] | None,
    ) -> Mapping[str, object]:
        if not _names_an_app(guardrail_request):
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                message=(
                    f"Guardrail '{self.guardrail_name}' has no {APP_ID_PARAM} for this request. Set {APP_ID_PARAM} "
                    f"under additional_provider_specific_params in the guardrail config, or forward an {APP_ID_HEADER} "
                    "header by listing it in extra_headers"
                ),
                should_wrap_with_default_message=False,
            )
        return super()._request_body(guardrail_request, structured_messages)

    @staticmethod
    def get_config_model() -> type[RealmLabsGuardrailConfigModel] | None:
        return RealmLabsGuardrailConfigModel
