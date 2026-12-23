from __future__ import annotations

from typing import TYPE_CHECKING, Final

from litellm.types.guardrails import (
    GuardrailEventHooks,
    Mode,
    SupportedGuardrailIntegrations,
)

from .headroom import HeadroomGuardrail

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


def _coerce_event_hook(
    mode: str | list[str] | Mode,
) -> GuardrailEventHooks | list[GuardrailEventHooks] | Mode:
    if isinstance(mode, Mode):
        return mode
    if isinstance(mode, list):
        return [GuardrailEventHooks(item) for item in mode]
    return GuardrailEventHooks(mode)


def _guardrail_id(guardrail: Guardrail) -> str | None:
    match guardrail:
        case {"guardrail_id": str(guardrail_id)}:
            return guardrail_id
        case _:
            return None


def initialize_guardrail(litellm_params: LitellmParams, guardrail: Guardrail) -> HeadroomGuardrail:
    import litellm

    _callback: Final = HeadroomGuardrail(
        api_base=litellm_params.api_base,
        api_key=litellm_params.api_key,
        model=litellm_params.model,
        guardrail_name=guardrail["guardrail_name"],
        guardrail_id=_guardrail_id(guardrail),
        event_hook=_coerce_event_hook(litellm_params.mode),
        default_on=litellm_params.default_on or False,
        unreachable_fallback=litellm_params.unreachable_fallback,
        timeout=litellm_params.timeout,
        ccr_retrieval=litellm_params.ccr_retrieval,
        gateway_turn=litellm_params.gateway_turn,
        compression_mode=litellm_params.compression_mode,
        gateway_turn_request_fields=frozenset(litellm_params.gateway_turn_request_fields or ()),
    )
    litellm.logging_callback_manager.add_litellm_callback(  # pyright: ignore[reportUnknownMemberType]
        _callback
    )
    return _callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.HEADROOM.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.HEADROOM.value: HeadroomGuardrail,
}
