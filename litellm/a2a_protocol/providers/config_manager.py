"""
A2A Provider Config Manager.

Manages provider-specific configurations for A2A protocol.
"""

from litellm.a2a_protocol.providers.base import BaseA2AProviderConfig
from litellm.litellm_core_utils.core_helpers import json_contains


def is_bedrock_agentcore(custom_llm_provider: object, model: object) -> bool:
    return custom_llm_provider == "bedrock" and bool(model) and json_contains(model, "agentcore")


class A2AProviderConfigManager:
    """
    Manager for A2A provider configurations.

    Similar to ProviderConfigManager in litellm.utils but specifically for A2A providers.
    """

    @staticmethod
    def get_provider_config(
        custom_llm_provider: object,
        model: object = None,
    ) -> BaseA2AProviderConfig | None:
        """
        Get the provider configuration for a given custom_llm_provider.

        Args:
            custom_llm_provider: The provider identifier (e.g., "pydantic_ai_agents")
            model: The model string (used to distinguish sub-providers, e.g. agentcore vs other bedrock)

        Returns:
            Provider configuration instance or None if not found
        """
        if custom_llm_provider is None:
            return None

        if custom_llm_provider == "pydantic_ai_agents":
            from litellm.a2a_protocol.providers.pydantic_ai_agents.config import (
                PydanticAIProviderConfig,
            )

            return PydanticAIProviderConfig()

        if is_bedrock_agentcore(custom_llm_provider, model):
            from litellm.a2a_protocol.providers.bedrock_agentcore.config import (
                BedrockAgentCoreA2AConfig,
            )

            return BedrockAgentCoreA2AConfig()

        if custom_llm_provider == "vertex_ai" and model and model.startswith("agent_engine/"):
            from litellm.a2a_protocol.providers.vertex_agent_engine.config import (
                VertexAgentEngineA2AConfig,
            )

            return VertexAgentEngineA2AConfig()

        if custom_llm_provider == "langflow":
            from litellm.a2a_protocol.providers.langflow.config import LangFlowA2AConfig

            return LangFlowA2AConfig()

        if custom_llm_provider == "watsonx_orchestrate":
            from litellm.a2a_protocol.providers.watsonx_orchestrate.config import (
                WatsonxOrchestrateA2AConfig,
            )

            return WatsonxOrchestrateA2AConfig()

        return None
