from typing import TYPE_CHECKING, Final

import httpx2 as httpx

import litellm
from litellm.types.guardrails import GuardrailEventHooks, Mode, SupportedGuardrailIntegrations

from ._models import TrendAISettings
from .trendai import TrendAIGuardrail

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


def _normalize_event_hook(
    mode: str | list[str] | Mode,  # mutable-ok: guardrail configuration accepts lists of modes
) -> GuardrailEventHooks | list[GuardrailEventHooks] | Mode:  # mutable-ok: guardrail event hooks require a list
    if isinstance(mode, str):
        return GuardrailEventHooks(mode)
    if isinstance(mode, list):
        return [GuardrailEventHooks(item) for item in mode]
    return mode


def initialize_guardrail(
    litellm_params: "LitellmParams", guardrail: "Guardrail", *, async_handler: httpx.AsyncClient | None = None
) -> TrendAIGuardrail:
    settings: Final = TrendAISettings.model_validate(litellm_params.model_dump(mode="python", exclude_none=True))
    guardrail_name: Final = guardrail["guardrail_name"]
    callback: Final = TrendAIGuardrail(
        api_key=litellm_params.api_key,
        api_base=litellm_params.api_base,
        app_name=settings.app_name,
        unreachable_fallback=settings.unreachable_fallback,
        timeout=settings.timeout,
        stream_overlap_size=settings.stream_overlap_size,
        response_content_chunk_size_bytes=settings.response_content_chunk_size_bytes,
        request_content_chunk_size_bytes=settings.request_content_chunk_size_bytes,
        streaming_buffer_until_moderated=settings.streaming_buffer_until_moderated,
        async_handler=async_handler,
        guardrail_name=guardrail_name,
        event_hook=_normalize_event_hook(litellm_params.mode),
        default_on=litellm_params.default_on is True,
    )
    litellm.logging_callback_manager.add_litellm_callback(callback)
    return callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.TRENDAI.value: initialize_guardrail,
}
guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.TRENDAI.value: TrendAIGuardrail,
}

__all__ = ("TrendAIGuardrail",)
