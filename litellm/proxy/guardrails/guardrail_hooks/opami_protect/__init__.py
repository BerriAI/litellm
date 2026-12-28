from typing import TYPE_CHECKING, Final

from litellm.types.guardrails import SupportedGuardrailIntegrations

from .opami_protect import OpamiProtectGuardrail

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


def initialize_guardrail(litellm_params: "LitellmParams", guardrail: "Guardrail") -> OpamiProtectGuardrail:
    import litellm

    opami_model: Final[object] = getattr(litellm_params, "opami_model", None)
    callback: Final = OpamiProtectGuardrail(
        api_key=litellm_params.api_key,
        api_base=litellm_params.api_base,
        opami_model=opami_model if isinstance(opami_model, str) else None,
        guardrail_name=guardrail["guardrail_name"],
        event_hook=litellm_params.mode,  # pyright: ignore[reportArgumentType]  # the parent validates the names
        default_on=bool(litellm_params.default_on),
        timeout=litellm_params.timeout,
        restore_system_values=str(getattr(litellm_params, "restore_system_values", None)).lower() != "false",
    )
    litellm.logging_callback_manager.add_litellm_callback(callback)
    return callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.OPAMI_PROTECT.value: initialize_guardrail,
}


guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.OPAMI_PROTECT.value: OpamiProtectGuardrail,
}
