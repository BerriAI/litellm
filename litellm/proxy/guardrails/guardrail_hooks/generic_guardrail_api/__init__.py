from typing import TYPE_CHECKING, Any, Final

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.guardrails import SupportedGuardrailIntegrations

from .generic_guardrail_api import GenericGuardrailAPI

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


def _get_config_value(litellm_params: "LitellmParams", optional_params: object, attribute_name: str) -> Any | None:
    if optional_params is not None:
        value: Final = (
            optional_params.get(attribute_name)
            if isinstance(optional_params, dict)
            else getattr(optional_params, attribute_name, None)
        )
        if value is not None:
            return value
    return getattr(litellm_params, attribute_name, None)


def initialize_guardrail(
    litellm_params: "LitellmParams", guardrail: "Guardrail", *, async_handler: AsyncHTTPHandler | None = None
):
    import litellm

    optional_params: Final = getattr(litellm_params, "optional_params", None)

    _generic_guardrail_api_callback: Final = GenericGuardrailAPI(
        api_base=litellm_params.api_base,
        api_key=litellm_params.api_key,
        headers=getattr(litellm_params, "headers", None),
        additional_provider_specific_params=getattr(litellm_params, "additional_provider_specific_params", {}),
        unreachable_fallback=getattr(litellm_params, "unreachable_fallback", "fail_closed"),
        fail_on_error=getattr(litellm_params, "fail_on_error", True),
        forward_messages_as_sent=litellm_params.forward_messages_as_sent,
        extra_headers=getattr(litellm_params, "extra_headers", None),
        guardrail_name=guardrail.get("guardrail_name", ""),
        event_hook=litellm_params.mode,
        default_on=litellm_params.default_on,
        async_handler=async_handler,
        streaming_end_of_stream_only=_get_config_value(litellm_params, optional_params, "streaming_end_of_stream_only"),
        streaming_sampling_rate=_get_config_value(litellm_params, optional_params, "streaming_sampling_rate"),
        streaming_transform_mode=_get_config_value(litellm_params, optional_params, "streaming_transform_mode"),
        streaming_buffer_until_moderated=_get_config_value(
            litellm_params, optional_params, "streaming_buffer_until_moderated"
        ),
        timeout=litellm_params.timeout,
        num_retries=litellm_params.num_retries,
        send_images=_get_config_value(litellm_params, optional_params, "send_images"),
        exclude_payload_fields=_get_config_value(litellm_params, optional_params, "exclude_payload_fields"),
        max_messages=_get_config_value(litellm_params, optional_params, "max_messages"),
        max_text_chars=_get_config_value(litellm_params, optional_params, "max_text_chars"),
        strip_patterns=_get_config_value(litellm_params, optional_params, "strip_patterns"),
    )

    litellm.logging_callback_manager.add_litellm_callback(_generic_guardrail_api_callback)
    return _generic_guardrail_api_callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.GENERIC_GUARDRAIL_API.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.GENERIC_GUARDRAIL_API.value: GenericGuardrailAPI,
}
