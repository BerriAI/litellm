"""
Cerebras Chat Completions API

this is OpenAI compatible - no translation needed / occurs
"""

from collections.abc import Coroutine, Mapping
from typing import Final, Literal, overload

from litellm.litellm_core_utils.prompt_templates.common_utils import strip_litellm_response_only_fields
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.types.llms.openai import AllMessageValues
from litellm.utils import supports_reasoning


def _without_litellm_response_only_fields(message: AllMessageValues) -> AllMessageValues:
    if message["role"] != "assistant":
        return message
    return strip_litellm_response_only_fields(message)


class CerebrasConfig(OpenAIGPTConfig):
    """
    Reference: https://inference-docs.cerebras.ai/api-reference/chat-completions

    Below are the parameters:
    """

    max_tokens: int | None = None
    response_format: dict | None = None
    seed: int | None = None
    stream: bool | None = None
    top_p: int | None = None
    tool_choice: str | None = None
    tools: list | None = None
    user: str | None = None
    reasoning_effort: str | None = None

    def __init__(
        self,
        max_tokens: int | None = None,
        response_format: Mapping[str, object] | None = None,
        seed: int | None = None,
        stop: str | None = None,
        stream: bool | None = None,
        temperature: float | None = None,
        top_p: int | None = None,
        tool_choice: str | None = None,
        tools: list | None = None,
        user: str | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        return super().get_config()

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
        stripped: Final = [_without_litellm_response_only_fields(message) for message in messages]
        if is_async:
            return super()._transform_messages(stripped, model, is_async=True)
        return super()._transform_messages(stripped, model, is_async=False)

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Get the supported OpenAI params for the given model

        """

        supported_params: Final = [
            "max_tokens",
            "max_completion_tokens",
            "response_format",
            "seed",
            "stop",
            "stream",
            "temperature",
            "top_p",
            "tool_choice",
            "tools",
            "user",
            "max_retries",
            "extra_headers",
        ]

        # Only add reasoning_effort for models that support it
        if supports_reasoning(model=model, custom_llm_provider="cerebras"):
            supported_params.append("reasoning_effort")

        return supported_params

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        supported_openai_params: Final = self.get_supported_openai_params(model=model)
        for param, value in non_default_params.items():
            if param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            elif param in supported_openai_params:
                optional_params[param] = value
        return optional_params
