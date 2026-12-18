"""
Translate from OpenAI's `/v1/chat/completions` to Friendliai's `/v1/chat/completions`
"""

from collections.abc import Coroutine
from typing import Final, Literal, overload

from litellm.litellm_core_utils.prompt_templates.common_utils import strip_litellm_response_only_fields
from litellm.types.llms.openai import AllMessageValues

from ...openai_like.chat.handler import OpenAILikeChatConfig

_UNSUPPORTED_OPENAI_PARAMS: Final = frozenset({"web_search_options", "prompt_cache_key"})


class FriendliaiChatConfig(OpenAILikeChatConfig):
    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: inherited contract
        supported: Final = [
            param for param in super().get_supported_openai_params(model) if param not in _UNSUPPORTED_OPENAI_PARAMS
        ]
        if "reasoning_effort" not in supported:
            supported.append("reasoning_effort")
        return supported

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: inherited contract
        model: str,
        is_async: Literal[True],
    ) -> Coroutine[object, object, list[AllMessageValues]]: ...  # mutable-ok: inherited contract

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: inherited contract
        model: str,
        is_async: Literal[False] = False,
    ) -> list[AllMessageValues]: ...  # mutable-ok: inherited contract

    def _transform_messages(
        self,
        messages: list[AllMessageValues],  # mutable-ok: inherited contract
        model: str,
        is_async: bool = False,
    ) -> list[AllMessageValues] | Coroutine[object, object, list[AllMessageValues]]:  # mutable-ok: inherited contract
        return super()._transform_messages(
            messages=[strip_litellm_response_only_fields(message) for message in messages],
            model=model,
            is_async=is_async,
        )
