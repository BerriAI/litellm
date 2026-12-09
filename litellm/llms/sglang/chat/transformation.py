"""
Translate from OpenAI's `/v1/chat/completions` to SGLang's `/v1/chat/completions`
"""

from typing import Final

from litellm.secret_managers.main import get_secret_str

from ...hosted_vllm.chat.transformation import HostedVLLMChatConfig


class SGLangChatConfig(HostedVLLMChatConfig):
    """
    SGLang serves the same OpenAI-compatible chat API as a hosted vLLM server, so requests and
    responses are translated the same way. Only the credential environment variables differ.
    """

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        resolved_api_base: Final = api_base or get_secret_str("SGLANG_API_BASE")
        # SGLang does not require an API key unless the server was started with one
        dynamic_api_key: Final = api_key or get_secret_str("SGLANG_API_KEY") or "fake-api-key"
        return resolved_api_base, dynamic_api_key
