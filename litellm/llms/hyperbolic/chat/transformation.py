"""
Translate from OpenAI's `/v1/chat/completions` to Hyperbolic's `/v1/chat/completions`
"""

from typing import Final
from urllib.parse import unquote, urlparse

from litellm.secret_managers.main import get_secret_str

from ...openai_like.chat.transformation import OpenAILikeChatConfig

_HYPERBOLIC_INFERENCE_PATHS: Final = {"api.hyperbolic.ai": "/inference/v1", "api.hyperbolic.xyz": "/v1"}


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
        env_api_base: Final = get_secret_str("HYPERBOLIC_API_BASE")
        api_base = (
            api_base or env_api_base or "https://api.hyperbolic.ai/inference/v1"  # Default Hyperbolic API base URL
        )
        parsed: Final = urlparse(api_base if "://" in api_base else f"https://{api_base}")
        inference_path: Final = _HYPERBOLIC_INFERENCE_PATHS.get(unquote(parsed.hostname or "").lower().rstrip("."))
        if inference_path is not None and parsed.scheme.lower() != "https":
            raise ValueError("Hyperbolic api_base must use https")
        # the stored key only goes to the exact inference base or the operator's HYPERBOLIC_API_BASE, so a caller-chosen host, port or path cannot redirect it
        is_inference_base: Final = (
            inference_path is not None
            and parsed.hostname in _HYPERBOLIC_INFERENCE_PATHS
            and parsed.port in (None, 443)
            and parsed.path.rstrip("/") == inference_path
            and not any(char in api_base for char in "?#@;\\")
        )
        if not api_key and not is_inference_base and api_base != env_api_base:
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
