from typing import Final

import litellm
from litellm.types.guardrails import Guardrail, LitellmParams, SupportedGuardrailIntegrations

from .guardrail import MCPDataProtection
from .policy import MCPDataProtectionConfig


def initialize_guardrail(litellm_params: LitellmParams, guardrail: Guardrail) -> MCPDataProtection:
    params: Final = litellm_params.model_dump(include=set(MCPDataProtectionConfig.model_fields), exclude_none=True)
    callback: Final = MCPDataProtection(
        config=MCPDataProtectionConfig.model_validate(params),
        event_hook=litellm_params.mode,
        guardrail_name=guardrail["guardrail_name"],
        default_on=litellm_params.default_on is True,
    )
    litellm.logging_callback_manager.add_litellm_callback(callback)
    return callback


guardrail_initializer_registry: Final = {
    SupportedGuardrailIntegrations.MCP_DATA_PROTECTION.value: initialize_guardrail,
}

guardrail_class_registry: Final = {
    SupportedGuardrailIntegrations.MCP_DATA_PROTECTION.value: MCPDataProtection,
}
