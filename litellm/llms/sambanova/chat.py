"""
Sambanova Chat Completions API

this is OpenAI compatible - no translation needed / occurs
"""

import re
from collections.abc import Coroutine, Mapping, Sequence
from typing import Final, Literal, cast, overload

import litellm
from litellm.exceptions import UnsupportedParamsError
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    handle_messages_with_content_list_to_str_conversion,
)
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.types.llms.openai import AllMessageValues
from litellm.utils import supports_vision

_ACCEPTED_IMAGE_URL: Final = re.compile(r"data:image/(jpeg|jpg|png|webp);base64,", re.IGNORECASE)


def _is_text_or_accepted_image(part: object) -> bool:
    match part:
        case {"type": "text", "text": str()}:
            return True
        case {"type": "image_url", "image_url": str() as url} | {
            "type": "image_url",
            "image_url": {"url": str() as url},
        }:
            return _ACCEPTED_IMAGE_URL.match(url) is not None
        case _:
            return False


class SambanovaConfig(OpenAIGPTConfig):
    """
    Reference: https://docs.sambanova.ai/cloud/api-reference/

    Below are the parameters:
    """

    max_tokens: int | None = None
    temperature: int | None = None
    top_p: int | None = None
    top_k: int | None = None
    stop: str | list | None = None
    stream: bool | None = None
    stream_options: dict | None = None
    tool_choice: str | None = None
    response_format: dict | None = None
    tools: list | None = None

    def _flattens_content_lists(self) -> bool:
        return True

    def __init__(
        self,
        max_tokens: int | None = None,
        response_format: Mapping[str, object] | None = None,
        stop: str | None = None,
        stream: bool | None = None,
        stream_options: Mapping[str, object] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        tool_choice: str | None = None,
        tools: Sequence[object] | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = dict(locals())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        return super().get_config()

    def get_supported_openai_params(self, model: str) -> list[str]:
        """
        Get the supported OpenAI params for the given model

        """
        from litellm.utils import supports_function_calling

        params: Final = [
            "max_completion_tokens",
            "max_tokens",
            "response_format",
            "stop",
            "stream",
            "stream_options",
            "temperature",
            "top_p",
            "top_k",
        ]

        if supports_function_calling(model, custom_llm_provider="sambanova"):
            params.append("tools")
            params.append("tool_choice")
            params.append("parallel_tool_calls")

        return params

    def map_openai_params(
        self,
        non_default_params: Mapping[str, object],
        optional_params: dict[str, object],
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:
        """
        map max_completion_tokens param to max_tokens
        """
        supported_openai_params: Final = self.get_supported_openai_params(model=model)
        for param, value in non_default_params.items():
            if param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            elif param in supported_openai_params:
                optional_params[param] = value
        return optional_params

    @overload
    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: Literal[True]
    ) -> Coroutine[object, object, list[AllMessageValues]]: ...

    @overload
    def _transform_messages(
        self,
        messages: list[AllMessageValues],
        model: str,
        is_async: Literal[False] = False,
    ) -> list[AllMessageValues]: ...

    def _transform_messages(
        self, messages: list[AllMessageValues], model: str, is_async: bool = False
    ) -> list[AllMessageValues] | Coroutine[object, object, list[AllMessageValues]]:
        flattened_messages: Final = handle_messages_with_content_list_to_str_conversion(messages)
        text_and_image_messages: Final = (
            [
                self._with_image_parts_kept(message, flattened, model)
                for message, flattened in zip(messages, flattened_messages, strict=True)
            ]
            if supports_vision(model=model, custom_llm_provider="sambanova")
            else flattened_messages
        )

        async def _async_transform():
            return text_and_image_messages

        if is_async:
            return _async_transform()
        return text_and_image_messages

    def _with_image_parts_kept(
        self, message: AllMessageValues, flattened: AllMessageValues, model: str
    ) -> AllMessageValues:
        parts: Final = self._user_content_parts(message) or ()
        image_parts: Final = tuple(part for part in parts if part.get("type") == "image_url")
        if not image_parts:
            return flattened
        unaccepted: Final = tuple(part for part in image_parts if not _is_text_or_accepted_image(part))
        if unaccepted and litellm.drop_params is not True:
            raise UnsupportedParamsError(
                message=(
                    "SambaNova only accepts base64 data:image/ URLs for jpeg, jpg, png, and webp images. "
                    "Convert each image to one of those formats or remove it. "
                    "To drop unsupported images instead, set litellm.drop_params=True."
                ),
                llm_provider="sambanova",
                model=model,
            )
        other_parts: Final = tuple(part for part in parts if part.get("type") != "image_url")
        if not all(_is_text_or_accepted_image(part) for part in other_parts):
            return flattened
        kept_parts: Final = tuple(part for part in parts if _is_text_or_accepted_image(part))
        if not any(part.get("type") == "image_url" for part in kept_parts):
            return flattened
        if unaccepted:
            litellm.verbose_logger.warning(
                "Dropping %s image(s) SambaNova does not accept because litellm.drop_params is True.",
                len(unaccepted),
            )
        if len(kept_parts) == len(parts):
            return self._user_message_for_openai(message)
        return self._user_message_for_openai(
            cast(AllMessageValues, {**message, "content": list(kept_parts)})  # cast-ok: same user message, fewer parts
        )
