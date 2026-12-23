from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Final

from httpx._models import Headers

import litellm
from litellm.llms.base_llm.chat.transformation import BaseLLMException, ChatCallTarget
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.llms.openai_like.chat.handler_call import OpenAILikeHandlerCall
from litellm.secret_managers.main import get_secret


class MaritalkError(BaseLLMException):
    def __init__(
        self,
        status_code: int,
        message: str,
        headers: dict | Headers | None = None,
    ):
        super().__init__(status_code=status_code, message=message, headers=headers)


class MaritalkConfig(OpenAILikeHandlerCall, OpenAIGPTConfig):
    _handler_provider = "maritalk"

    def __init__(
        self,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        n: int | None = None,
        stop: list[str] | None = None,
        stream: bool | None = None,
        stream_options: Mapping[str, object] | None = None,
        tools: Sequence[Mapping[str, object]] | None = None,
        tool_choice: str | Mapping[str, object] | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_supported_openai_params(self, model: str) -> list[str]:
        return [
            "frequency_penalty",
            "presence_penalty",
            "top_p",
            "top_k",
            "temperature",
            "max_tokens",
            "n",
            "stop",
            "stream",
            "stream_options",
            "tools",
            "tool_choice",
        ]

    def resolve_chat_call_target(self, target: ChatCallTarget) -> ChatCallTarget:
        api_key: Final = target.api_key or litellm.maritalk_key or get_secret("MARITALK_API_KEY") or litellm.api_key
        api_base: Final = (
            target.api_base or litellm.api_base or get_secret("MARITALK_API_BASE") or "https://chat.maritaca.ai/api"
        )
        # FIXME: a key or base that is not a string (`MARITALK_API_KEY=true` reads as a bool) is sent as its `str()`
        return replace(target, api_key=api_key, api_base=api_base)  # pyright: ignore[reportArgumentType]  # the dispatch function passed them on untyped
