"""Bring your own LLM: the Voice Agent runs the conversation on the deployment's OpenAI or Anthropic account.

https://developers.zoom.us/docs/ai-services/voice-agent/live-mode/#bring-your-own-key
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, SecretStr

# The deployment's litellm_params that select the LLM
_BYOL_PARAMS: Final = MappingProxyType({"provider": "byol_provider", "model": "byol_model", "api_key": "byol_api_key"})


class ZoomAIVoiceAgentLLM(BaseModel):
    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)

    provider: Literal["openai", "anthropic"]
    model: str
    api_key: SecretStr

    def think_provider(self) -> Mapping[str, object]:
        """The `think.provider` of the session's first update. Zoom never echoes the key back."""
        return MappingProxyType(
            {
                "type": self.provider,
                "model": self.model,
                "headers": MappingProxyType({"X-Api-Key": self.api_key.get_secret_value()}),
            }
        )


def zoom_ai_voice_agent_llm(litellm_params: Mapping[str, object]) -> ZoomAIVoiceAgentLLM | None:
    """The deployment's own LLM, or None to let the Voice Agent run its built-in one."""
    if all(litellm_params.get(param) is None for param in _BYOL_PARAMS.values()):
        return None
    return ZoomAIVoiceAgentLLM.model_validate(
        {field: litellm_params.get(param) for field, param in _BYOL_PARAMS.items()}
    )
