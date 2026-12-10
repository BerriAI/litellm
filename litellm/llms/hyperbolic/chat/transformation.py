"""
Translate from OpenAI's `/v1/chat/completions` to Hyperbolic's `/v1/chat/completions`
"""

from typing import Final

from litellm.secret_managers.main import get_secret_str

from ...openai_like.chat.transformation import OpenAILikeChatConfig


class HyperbolicChatConfig(OpenAILikeChatConfig):
    """
    Hyperbolic is OpenAI-compatible with standard endpoints
    """

    @property
    def custom_llm_provider(self) -> str | None:
        return "hyperbolic"

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        # Hyperbolic is openai compatible, we just need to set the api_base
        resolved_api_base: Final = (
            api_base or get_secret_str("HYPERBOLIC_API_BASE") or "https://api.hyperbolic.ai/inference/v1"
        )
        dynamic_api_key: Final = api_key or get_secret_str("HYPERBOLIC_API_KEY")
        return resolved_api_base, dynamic_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Hyperbolic supports standard OpenAI parameters
        Reference: https://hyperbolic.ai/docs/inference/text-apis.md
        """
        return [
            "messages",  # Required
            "model",  # Required
            "stream",  # Optional
            "stream_options",  # Optional, {"include_usage": true} adds usage to the last chunk
            "temperature",  # Optional
            "top_p",  # Optional
            "max_tokens",  # Optional
            "max_completion_tokens",  # Sent as max_tokens by OpenAILikeChatConfig.map_openai_params
            "frequency_penalty",  # Optional
            "presence_penalty",  # Optional
            "stop",  # Optional
            "n",  # Optional
            "tools",  # Optional
            "tool_choice",  # Optional
            "response_format",  # Optional
            "seed",  # Optional
            "user",  # Optional
        ]
