from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

from litellm.types.guardrails import SupportedGuardrailIntegrations
from litellm.types.proxy.guardrails.guardrail_hooks.realmlabs import RealmLabsGuardrailConfigModelOptionalParams

from .realmlabs import RealmLabsGuardrail

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


def streaming_params_from_litellm_params(litellm_params: LitellmParams) -> RealmLabsGuardrailConfigModelOptionalParams:
    extras: Final[Mapping[str, object]] = litellm_params.model_extra or {}
    nested: Final = litellm_params.optional_params
    optional_params: Final[Mapping[str, object]] = {} if nested is None else nested.model_dump()
    return RealmLabsGuardrailConfigModelOptionalParams.model_validate(
        {
            name: value
            for name in RealmLabsGuardrailConfigModelOptionalParams.model_fields
            if (value := optional_params.get(name, extras.get(name))) is not None
        }
    )


def initialize_guardrail(
    litellm_params: LitellmParams,
    guardrail: Guardrail,
) -> RealmLabsGuardrail:
    import litellm

    api_base: Final = litellm_params.api_base
    if not api_base:
        raise ValueError(
            f"Guardrail '{guardrail['guardrail_name']}' needs api_base, the URL of the Realm Labs service to check with"
        )

    streaming: Final = streaming_params_from_litellm_params(litellm_params)
    _realmlabs_callback: Final = RealmLabsGuardrail(
        api_base=api_base,
        api_key=litellm_params.api_key,
        additional_provider_specific_params=litellm_params.additional_provider_specific_params,
        unreachable_fallback=litellm_params.unreachable_fallback or "fail_closed",
        fail_on_error=litellm_params.fail_on_error,
        extra_headers=litellm_params.extra_headers,
        guardrail_name=guardrail["guardrail_name"],
        event_hook=litellm_params.mode,
        default_on=litellm_params.default_on,
        timeout=litellm_params.timeout,
        streaming_transform_mode=streaming.streaming_transform_mode,
        streaming_buffer_until_moderated=streaming.streaming_buffer_until_moderated,
        streaming_end_of_stream_only=streaming.streaming_end_of_stream_only,
        streaming_sampling_rate=streaming.streaming_sampling_rate,
    )

    litellm.logging_callback_manager.add_litellm_callback(_realmlabs_callback)
    return _realmlabs_callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.REALMLABS.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.REALMLABS.value: RealmLabsGuardrail,
}
