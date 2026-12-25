"""
Sambanova Chat Completions API

this is OpenAI compatible - no translation needed / occurs
"""

import re
from collections.abc import Coroutine, Mapping, Sequence
from typing import Final, Literal, overload

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    handle_messages_with_content_list_to_str_conversion,
)
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionUserMessage,
    OpenAIMessageContentListBlock,
)
from litellm.utils import supports_vision

_ACCEPTED_IMAGES: Final = "SambaNova only accepts base64 data:image/ URLs for jpeg, jpg, png, and webp images"
_ACCEPTED_IMAGE_URL: Final = re.compile(r"data:image/(?i:jpeg|jpg|png|webp);base64,")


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


def _latest_turn(messages: Sequence[AllMessageValues]) -> Sequence[AllMessageValues]:
    assistant_positions: Final = [
        position for position, message in enumerate(messages) if message["role"] == "assistant"
    ]
    return messages[assistant_positions[-1] + 1 :] if assistant_positions else messages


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
                self._with_image_parts_kept(message, flattened)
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

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: overrides the parent signature
        optional_params: dict[str, object],  # mutable-ok: overrides the parent signature
        litellm_params: dict[str, object],  # mutable-ok: overrides the parent signature
        headers: dict[str, object],  # mutable-ok: overrides the parent signature
    ) -> dict[str, object]:  # mutable-ok: overrides the parent signature
        unaccepted_image_count: Final = (
            sum(len(self._unaccepted_images_next_to_accepted_ones(message)) for message in _latest_turn(messages))
            if supports_vision(model=model, custom_llm_provider="sambanova")
            else 0
        )
        if unaccepted_image_count and not drops_unsupported_params(litellm_params.get("drop_params")):
            raise litellm.BadRequestError(
                message=(
                    f"{_ACCEPTED_IMAGES}, and {unaccepted_image_count} other image(s) were sent next to accepted ones. "
                    "Convert or remove them, or set drop_params=True to send the request without them"
                ),
                model=model,
                llm_provider="sambanova",
            )
        return super().transform_request(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the parent returns a bare dict
            model, messages, optional_params, litellm_params, headers
        )

    def _unaccepted_images_next_to_accepted_ones(
        self, message: AllMessageValues
    ) -> Sequence[OpenAIMessageContentListBlock]:
        parts: Final = self._user_content_parts(message) or ()
        unaccepted_images: Final = [
            part for part in parts if part.get("type") == "image_url" and not _is_text_or_accepted_image(part)
        ]
        rest: Final = [part for part in parts if part not in unaccepted_images]
        has_accepted_image: Final = any(part.get("type") == "image_url" for part in rest)
        return unaccepted_images if has_accepted_image and all(map(_is_text_or_accepted_image, rest)) else ()

    def _with_image_parts_kept(self, message: AllMessageValues, flattened: AllMessageValues) -> AllMessageValues:
        parts: Final = self._user_content_parts(message) or ()
        if not any(part.get("type") == "image_url" and _is_text_or_accepted_image(part) for part in parts):
            return flattened
        unaccepted_images: Final = self._unaccepted_images_next_to_accepted_ones(message)
        kept_parts: Final = [part for part in parts if part not in unaccepted_images]
        if not all(map(_is_text_or_accepted_image, kept_parts)):
            return flattened
        if not unaccepted_images or message["role"] != "user":
            return self._user_message_for_openai(message)
        verbose_logger.warning(
            "%s. Dropping %d other image part(s) from a user message and sending the accepted ones.",
            _ACCEPTED_IMAGES,
            len(unaccepted_images),
        )
        message_with_accepted_parts: Final[ChatCompletionUserMessage] = {**message, "content": kept_parts}
        return self._user_message_for_openai(message_with_accepted_parts)
