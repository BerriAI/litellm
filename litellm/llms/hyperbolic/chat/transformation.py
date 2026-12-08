"""
Translate from OpenAI's `/v1/chat/completions` to Hyperbolic's `/v1/chat/completions`
"""

from typing import Final
from urllib.parse import urlparse

from litellm.secret_managers.main import get_secret_str

from ...openai_like.chat.transformation import OpenAILikeChatConfig

_HYPERBOLIC_API_BASES: Final = ("https://api.hyperbolic.ai/inference/v1", "https://api.hyperbolic.xyz/v1")
_HYPERBOLIC_HOSTS: Final = frozenset(urlparse(base).hostname for base in _HYPERBOLIC_API_BASES)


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
        api_base = (
            api_base
            or get_secret_str("HYPERBOLIC_API_BASE")
            or "https://api.hyperbolic.ai/inference/v1"  # Default Hyperbolic API base URL
        )
        parsed: Final = urlparse(api_base if "://" in api_base else f"https://{api_base}")
        if (parsed.hostname or "").lower() in _HYPERBOLIC_HOSTS:
            if parsed.scheme.lower() != "https":
                raise ValueError("Hyperbolic api_base must use https")
            # the stored key only goes to the exact inference base, so a caller-chosen port or path cannot redirect it
            if not api_key and api_base.rstrip("/") not in _HYPERBOLIC_API_BASES:
                raise ValueError("A non-default Hyperbolic api_base requires an explicit api_key")
        dynamic_api_key: Final = api_key or get_secret_str("HYPERBOLIC_API_KEY")
        return api_base, dynamic_api_key

    def get_openai_compatible_provider_info(
        self,
        api_base: str | None,
        api_key: str | None,
    ) -> tuple[str | None, str | None]:
        return self._get_openai_compatible_provider_info(api_base, api_key)

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Hyperbolic supports standard OpenAI parameters
        Reference: https://hyperbolic.ai/docs/inference/text-apis
        """
        return [
            "messages",  # Required
            "model",  # Required
            "stream",  # Optional
            "temperature",  # Optional
            "top_p",  # Optional
            "max_tokens",  # Optional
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
