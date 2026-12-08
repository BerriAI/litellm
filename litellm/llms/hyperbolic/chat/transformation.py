"""
Translate from OpenAI's `/v1/chat/completions` to Hyperbolic's `/v1/chat/completions`
"""

from typing import Final
from urllib.parse import unquote, urlparse

from litellm.secret_managers.main import get_secret_str

from ...openai_like.chat.transformation import OpenAILikeChatConfig

_HYPERBOLIC_INFERENCE_PATHS: Final = {"api.hyperbolic.ai": "/inference/v1", "api.hyperbolic.xyz": "/v1"}


def _resolve_api_base_and_key(api_base: str | None, api_key: str | None) -> tuple[str, str | None] | ValueError:
    # Hyperbolic is openai compatible, we just need to set the api_base
    env_api_base: Final = get_secret_str("HYPERBOLIC_API_BASE")
    given_api_base: Final = (
        api_base or env_api_base or "https://api.hyperbolic.ai/inference/v1"  # Default Hyperbolic API base URL
    )
    parsed: Final = urlparse(given_api_base if "://" in given_api_base else f"https://{given_api_base}")
    inference_path: Final = _HYPERBOLIC_INFERENCE_PATHS.get(unquote(parsed.hostname or "").lower().rstrip("."))
    if inference_path is not None and parsed.scheme.lower() != "https":
        return ValueError("Hyperbolic api_base must use https")
    # a scheme-less Hyperbolic base is sent as the https URL that was validated, so a client base_url cannot re-resolve it
    resolved_api_base: Final = (
        f"https://{given_api_base}" if inference_path is not None and "://" not in given_api_base else given_api_base
    )
    uses_stored_key: Final = _is_trusted_api_base(
        resolved_api_base, env_api_base, parsed.hostname, parsed.port, parsed.path, inference_path
    )
    return resolved_api_base, api_key or (get_secret_str("HYPERBOLIC_API_KEY") if uses_stored_key else None)


def _is_trusted_api_base(
    api_base: str,
    env_api_base: str | None,
    hostname: str | None,
    port: int | None,
    path: str,
    inference_path: str | None,
) -> bool:
    # a stored key only goes to the exact inference base or the operator's HYPERBOLIC_API_BASE, so a caller-chosen host, port or path cannot redirect it
    return api_base == env_api_base or (
        hostname in _HYPERBOLIC_INFERENCE_PATHS
        and port in (None, 443)
        and path.rstrip("/") == inference_path
        and not any(char in api_base for char in "?#@;\\")
    )


def hyperbolic_api_base_accepts_stored_key(api_base: str | None) -> bool:
    env_api_base: Final = get_secret_str("HYPERBOLIC_API_BASE")
    if not api_base:
        return True
    parsed: Final = urlparse(api_base if "://" in api_base else f"https://{api_base}")
    return _is_trusted_api_base(
        api_base,
        env_api_base,
        parsed.hostname,
        parsed.port,
        parsed.path,
        _HYPERBOLIC_INFERENCE_PATHS.get(unquote(parsed.hostname or "").lower().rstrip(".")),
    )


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
        resolved: Final = _resolve_api_base_and_key(api_base, api_key)
        if isinstance(resolved, ValueError):
            raise resolved
        return resolved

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
