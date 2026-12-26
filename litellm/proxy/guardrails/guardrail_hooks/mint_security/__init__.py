from typing import TYPE_CHECKING, Final

from litellm.types.guardrails import SupportedGuardrailIntegrations

from .mint_security import MintSecurityGuardrail

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


def initialize_guardrail(litellm_params: "LitellmParams", guardrail: "Guardrail") -> MintSecurityGuardrail:
    import litellm

    _mint_callback: Final = MintSecurityGuardrail(
        api_key=litellm_params.api_key,
        api_base=litellm_params.api_base,
        mint_region=litellm_params.mint_region,
        mint_gateway_name=litellm_params.mint_gateway_name,
        unreachable_fallback=litellm_params.unreachable_fallback,
        fail_on_error=litellm_params.fail_on_error,
        extra_headers=litellm_params.extra_headers,
        headers=getattr(litellm_params, "headers", None),
        additional_provider_specific_params=getattr(litellm_params, "additional_provider_specific_params", None),
        streaming_end_of_stream_only=getattr(litellm_params, "streaming_end_of_stream_only", None),
        streaming_sampling_rate=getattr(litellm_params, "streaming_sampling_rate", None),
        streaming_buffer_until_moderated=getattr(litellm_params, "streaming_buffer_until_moderated", None),
        num_retries=litellm_params.num_retries,
        guardrail_name=guardrail["guardrail_name"],
        event_hook=litellm_params.mode,
        default_on=litellm_params.default_on,
        timeout=litellm_params.timeout,
    )
    litellm.logging_callback_manager.add_litellm_callback(_mint_callback)
    return _mint_callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.MINT_SECURITY.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.MINT_SECURITY.value: MintSecurityGuardrail,
}
