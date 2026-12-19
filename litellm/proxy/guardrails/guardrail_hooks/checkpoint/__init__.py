from __future__ import annotations

from typing import TYPE_CHECKING, Final

from litellm.types.guardrails import SupportedGuardrailIntegrations

from .checkpoint import CheckPointGuardrail

if TYPE_CHECKING:
    from litellm.types.guardrails import Guardrail, LitellmParams


def initialize_guardrail(litellm_params: LitellmParams, guardrail: Guardrail) -> CheckPointGuardrail:
    import litellm

    callback: Final = CheckPointGuardrail(guardrail_name=guardrail["guardrail_name"], litellm_params=litellm_params)
    litellm.logging_callback_manager.add_litellm_callback(callback)
    return callback


guardrail_initializer_registry: Final = {SupportedGuardrailIntegrations.CHECKPOINT.value: initialize_guardrail}
guardrail_class_registry: Final = {SupportedGuardrailIntegrations.CHECKPOINT.value: CheckPointGuardrail}
