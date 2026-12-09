from typing import Final

import litellm
from litellm.proxy.guardrails.guardrail_hooks.tool_policy.tool_policy_guardrail import (
    ToolPolicyGuardrail,
)
from litellm.types.guardrails import Guardrail, LitellmParams, SupportedGuardrailIntegrations


def initialize_guardrail(litellm_params: LitellmParams, guardrail: Guardrail):
    _callback: Final = ToolPolicyGuardrail(
        guardrail_name=guardrail.get("guardrail_name", "tool_policy"),
        event_hook=litellm_params.mode,
        default_on=litellm_params.default_on,
    )
    litellm.logging_callback_manager.add_litellm_callback(_callback)
    return _callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.TOOL_POLICY.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.TOOL_POLICY.value: ToolPolicyGuardrail,
}
