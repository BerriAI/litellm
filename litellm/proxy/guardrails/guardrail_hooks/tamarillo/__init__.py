from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast

from litellm.integrations.custom_guardrail import GuardrailSetupError
from litellm.types.guardrails import SupportedGuardrailIntegrations
from litellm.types.proxy.guardrails.guardrail_hooks.tamarillo import (
    TamarilloGuardrailConfigModelOptionalParams,
)

from .tamarillo import TamarilloGuardrail

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.guardrails import Guardrail, LitellmParams

_NO_EXTRAS: Final[Mapping[str, object]] = MappingProxyType({})
_ALLOWED_SETTINGS: Final[frozenset[str]] = frozenset(TamarilloGuardrailConfigModelOptionalParams.model_fields)


def _extract_settings(litellm_params: LitellmParams) -> dict[str, object]:
    raw: dict[str, object] = {}
    nested: Final = litellm_params.optional_params
    if nested is not None:
        raw_nested: Final = cast(Mapping[str, object], nested.model_dump())
        for key in _ALLOWED_SETTINGS:
            value = raw_nested.get(key)
            if value is not None:
                raw[key] = value
    extras: Final = litellm_params.model_extra or _NO_EXTRAS
    for key in _ALLOWED_SETTINGS:
        value = extras.get(key)
        if value is not None:
            raw[key] = value
    validated: Final = TamarilloGuardrailConfigModelOptionalParams.model_validate(raw)
    return cast(dict[str, object], validated.model_dump(exclude_none=True))


def initialize_guardrail(
    litellm_params: LitellmParams,
    guardrail: Guardrail,
    guardrail_cls: Callable[..., CustomGuardrail] = TamarilloGuardrail,
) -> CustomGuardrail:
    import litellm

    try:
        settings: Final = _extract_settings(litellm_params)
        _callback: Final = guardrail_cls(
            **{
                **settings,
                "guardrail_name": guardrail["guardrail_name"],
                "event_hook": litellm_params.mode,
                "default_on": litellm_params.default_on,
                "stream_scope": litellm_params.stream_scope,
            }
        )
    except Exception as setup_error:
        raise GuardrailSetupError(str(setup_error)) from setup_error
    litellm.logging_callback_manager.add_litellm_callback(_callback)
    return _callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.TAMARILLO.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.TAMARILLO.value: TamarilloGuardrail,
}
