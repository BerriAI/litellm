"""
Translate from OpenAI's `/v1/chat/completions` to Amazon Nova's `/v1/chat/completions`
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import Final

import litellm
from litellm.secret_managers.main import get_secret_str

from ...base_llm.chat.transformation import ChatCallTarget
from ...openai_like.chat.handler_call import OpenAILikeHandlerCall
from ...openai_like.chat.transformation import OpenAILikeChatConfig


class AmazonNovaChatConfig(OpenAILikeHandlerCall, OpenAILikeChatConfig):
    _handler_provider = "amazon_nova"

    max_completion_tokens: int | None = None
    max_tokens: int | None = None
    metadata: int | None = None
    temperature: int | None = None
    top_p: int | None = None
    tools: list | None = None
    reasoning_effort: list | None = None

    def __init__(
        self,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: int | None = None,
        top_p: int | None = None,
        tools: Sequence[object] | None = None,
        reasoning_effort: Sequence[object] | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = MappingProxyType(locals().copy())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @property
    def custom_llm_provider(self) -> str | None:
        return "amazon_nova"

    @classmethod
    def get_config(cls):
        return super().get_config()

    def _get_openai_compatible_provider_info(
        self, api_base: str | None, api_key: str | None
    ) -> tuple[str | None, str | None]:
        # Amazon Nova is openai compatible, we just need to set this to custom_openai and have the api_base be Nova's endpoint
        api_base = api_base or get_secret_str("AMAZON_NOVA_API_BASE") or "https://api.nova.amazon.com/v1"

        # Get API key from multiple sources
        key: Final = api_key or litellm.amazon_nova_api_key or get_secret_str("AMAZON_NOVA_API_KEY") or litellm.api_key
        return api_base, key

    def get_supported_openai_params(self, model: str) -> list[str]:
        return [
            "top_p",
            "temperature",
            "max_tokens",
            "max_completion_tokens",
            "metadata",
            "stop",
            "stream",
            "stream_options",
            "tools",
            "tool_choice",
            "reasoning_effort",
        ]

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        return replace(
            target,
            api_key=target.api_key
            or litellm.amazon_nova_api_key
            or get_secret_str("AMAZON_NOVA_API_KEY")
            or litellm.api_key,
            api_base=target.api_base
            or litellm.api_base
            or get_secret_str("AMAZON_NOVA_API_BASE")
            or "https://api.nova.amazon.com/v1",
        )
