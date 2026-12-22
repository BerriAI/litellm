from typing import TYPE_CHECKING, Final

from litellm.types.guardrails import SupportedGuardrailIntegrations
from litellm.types.proxy.guardrails.guardrail_hooks.zscaler_ai_guard import ZscalerAIGuardStreamingParams

from .zscaler_ai_guard import ZscalerAIGuard

if TYPE_CHECKING:
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.types.guardrails import Guardrail, LitellmParams


def initialize_guardrail(
    litellm_params: "LitellmParams", guardrail: "Guardrail", async_handler: "AsyncHTTPHandler | None" = None
):
    import litellm

    guardrail_name: Final = guardrail.get("guardrail_name", "")
    validation_context: Final = {"guardrail_name": guardrail_name}
    nested: Final = litellm_params.optional_params
    nested_settings: Final = ZscalerAIGuardStreamingParams.model_validate(
        {} if nested is None else nested.model_dump(exclude_unset=True), context=validation_context
    )
    flat_settings: Final = ZscalerAIGuardStreamingParams.model_validate(
        litellm_params.model_extra or {}, context=validation_context
    )
    _zscaler_ai_guard_callback: Final = ZscalerAIGuard(
        api_base=litellm_params.api_base,
        api_key=litellm_params.api_key,
        policy_id=litellm_params.policy_id,
        send_user_api_key_alias=litellm_params.send_user_api_key_alias,
        send_user_api_key_user_id=litellm_params.send_user_api_key_user_id,
        send_user_api_key_team_id=litellm_params.send_user_api_key_team_id,
        timeout=litellm_params.timeout,
        streaming=nested_settings.model_copy(update=flat_settings.model_dump(exclude_none=True)),
        async_handler=async_handler,
        guardrail_name=guardrail_name,
        event_hook=litellm_params.mode,
        default_on=litellm_params.default_on,
    )
    litellm.logging_callback_manager.add_litellm_callback(_zscaler_ai_guard_callback)

    return _zscaler_ai_guard_callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.ZSCALER_AI_GUARD.value: initialize_guardrail,
}


guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.ZSCALER_AI_GUARD.value: ZscalerAIGuard,
}
