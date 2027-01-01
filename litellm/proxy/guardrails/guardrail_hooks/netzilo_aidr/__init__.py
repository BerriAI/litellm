from typing import TYPE_CHECKING, Final

from litellm.types.guardrails import SupportedGuardrailIntegrations

from .netzilo_aidr import NetziloAIDRHandler, optional_params_from_litellm_params

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


def initialize_guardrail(litellm_params: "LitellmParams", guardrail: "Guardrail") -> NetziloAIDRHandler:
    import litellm

    guardrail_name: Final[object] = guardrail.get("guardrail_name")  # pyright: ignore[reportUnknownMemberType]  # Guardrail is an untyped TypedDict upstream
    if not guardrail_name:
        raise ValueError("Netzilo AIDR guardrail name is required")

    optional_params: Final = optional_params_from_litellm_params(litellm_params)
    _netzilo_aidr_callback: Final = NetziloAIDRHandler(
        guardrail_name=guardrail_name,
        api_base=litellm_params.api_base,
        api_key=litellm_params.api_key,
        event_hook=litellm_params.mode,
        default_on=litellm_params.default_on,
        fail_on_error=litellm_params.fail_on_error,
        assert_team_as_group=optional_params.assert_team_as_group,
        groups=optional_params.groups,
        detect_only=optional_params.detect_only,
        timeout=litellm_params.timeout,
    )
    litellm.logging_callback_manager.add_litellm_callback(_netzilo_aidr_callback)

    return _netzilo_aidr_callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.NETZILO_AIDR.value: initialize_guardrail,
}


guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.NETZILO_AIDR.value: NetziloAIDRHandler,
}
