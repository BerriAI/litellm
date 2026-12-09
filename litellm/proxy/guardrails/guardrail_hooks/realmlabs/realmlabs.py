from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, Literal

from litellm.proxy.guardrails.guardrail_hooks.generic_guardrail_api.generic_guardrail_api import (
    GenericGuardrailAPI,
)
from litellm.types.guardrails import Mode
from litellm.types.proxy.guardrails.guardrail_hooks.realmlabs import (
    RealmLabsGuardrailConfigModel,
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
        )

    def get_guardrail_dynamic_request_body_params(
        self,
        request_data: dict[str, object],  # mutable-ok: the parent's parameter type
    ) -> dict[str, object]:  # mutable-ok: the parent's return type
        requested: Final = MappingProxyType[str, object](
            super().get_guardrail_dynamic_request_body_params(request_data)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]  # the base helper returns an untyped dict
        )
        set_in_config: Final = self.additional_provider_specific_params
        return {key: value for key, value in requested.items() if key not in set_in_config}

    @staticmethod
    def get_config_model() -> type[RealmLabsGuardrailConfigModel] | None:
        return RealmLabsGuardrailConfigModel
