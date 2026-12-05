from typing import TYPE_CHECKING, Final

from litellm.proxy.guardrails.guardrail_hooks.trendai.trendai import TrendAIGuardrail
from litellm.types.guardrails import SupportedGuardrailIntegrations

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


def initialize_guardrail(litellm_params: "LitellmParams", guardrail: "Guardrail") -> TrendAIGuardrail:
    import litellm

    app_name: Final[object] = (litellm_params.model_extra or {}).get("app_name")
    _trendai_callback: Final = TrendAIGuardrail(
        api_base=litellm_params.api_base,
        api_key=litellm_params.api_key,
        app_name=app_name if isinstance(app_name, str) else None,
        unreachable_fallback=litellm_params.unreachable_fallback,
        experimental_use_latest_role_message_only=litellm_params.experimental_use_latest_role_message_only,
        timeout=litellm_params.timeout,
        guardrail_name=guardrail["guardrail_name"],
        event_hook=litellm_params.mode,
        default_on=litellm_params.default_on,
    )
    litellm.logging_callback_manager.add_litellm_callback(_trendai_callback)

    return _trendai_callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.TRENDAI.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.TRENDAI.value: TrendAIGuardrail,
}
