"""Native Anthropic Messages passthrough to an upstream LiteLLM proxy."""

from collections.abc import Sequence

from litellm.secret_managers.main import get_secret_str
from litellm.types.utils import LlmProviders

from ...openai_like.messages.transformation import OpenAILikeAnthropicMessagesConfig


class LiteLLMProxyAnthropicMessagesConfig(OpenAILikeAnthropicMessagesConfig):
    """
    Forwards Anthropic /v1/messages requests to an upstream LiteLLM proxy that
    natively serves the Anthropic Messages API, with no translation. api_base and
    api_key fall back to LITELLM_PROXY_API_BASE and LITELLM_PROXY_API_KEY.
    """

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.LITELLM_PROXY

    def should_strip_billing_metadata(self) -> bool:
        return True

    def supports_safeguards(self) -> bool:
        return False

    def validate_anthropic_messages_environment(
        self,
        headers: dict[str, str],  # mutable-ok: matches dict-typed base signature
        model: str,
        messages: Sequence[object],
        optional_params: dict[str, object],  # mutable-ok: matches dict-typed base signature
        litellm_params: dict[str, object],  # mutable-ok: matches dict-typed base signature
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict[str, str], str | None]:  # mutable-ok: matches dict-typed base signature
        return super().validate_anthropic_messages_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=api_key or get_secret_str("LITELLM_PROXY_API_KEY"),
            api_base=api_base,
        )

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict[str, object],  # mutable-ok: matches dict-typed base signature
        litellm_params: dict[str, object],  # mutable-ok: matches dict-typed base signature
        stream: bool | None = None,
    ) -> str:
        return super().get_complete_url(
            api_base=api_base or get_secret_str("LITELLM_PROXY_API_BASE"),
            api_key=api_key,
            model=model,
            optional_params=optional_params,
            litellm_params=litellm_params,
            stream=stream,
        )
