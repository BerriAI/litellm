"""
OpenAI Image Generation Handler for Unified Guardrails

This module provides guardrail translation support for OpenAI's image generation endpoint.
The handler processes the 'prompt' parameter for guardrails.
"""

from collections.abc import Iterator, Mapping
from itertools import chain
from typing import TYPE_CHECKING, ClassVar, Final

from pydantic import JsonValue, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.prompt_templates.common_utils import get_str_from_messages
from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.utils import ImageResponse

_PROMPT_MESSAGES: Final = TypeAdapter(list[AllMessageValues] | None)
_OPTIONS: Final = TypeAdapter(dict[str, JsonValue])


class OpenAIImageGenerationHandler(BaseTranslation):
    """
    Handler for processing OpenAI image generation requests with guardrails.

    This class provides methods to:
    1. Process input prompt (pre-call hook)
    2. Process output response (post-call hook) - typically not needed for images

    The handler specifically processes the 'prompt' parameter which contains
    the text description for image generation.
    """

    prompt_is_mirrored_in_messages: ClassVar[bool] = True

    async def process_input_messages(
        self,
        data: dict[str, object],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> Mapping[str, object]:
        """
        Process input prompt by applying guardrails to text content.

        Args:
            data: Request data dictionary containing 'prompt' parameter
            guardrail_to_apply: The guardrail instance to apply

        Returns:
            Modified data with guardrails applied to prompt
        """
        prompt: Final = data.get("prompt")
        if prompt is None:
            verbose_proxy_logger.debug("OpenAI Image Generation: No prompt found in request data")
            return data

        if isinstance(prompt, str):
            messages: Final = (
                _PROMPT_MESSAGES.validate_python(data.get("messages")) if self.prompt_is_mirrored_in_messages else None
            )
            text: Final = get_str_from_messages(messages) if messages else prompt
            inputs: Final = GenericGuardrailAPIInputs(texts=[text])
            model: Final = data.get("model")
            if isinstance(model, str) and model:
                inputs["model"] = model
            guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
                inputs=inputs,
                request_data=data,
                input_type="request",
                logging_obj=litellm_logging_obj,
            )
            guardrailed_texts: Final = guardrailed_inputs.get("texts", [])
            guardrailed_prompt: Final = guardrailed_texts[0] if guardrailed_texts else text
            mirrored_messages: Final = (
                {"messages": [{"role": "user", "content": guardrailed_prompt}]} if messages else {}
            )

            verbose_proxy_logger.debug(
                "OpenAI Image Generation: Applied guardrail to prompt. Original length: %d, New length: %d",
                len(text),
                len(guardrailed_prompt),
            )
            return {**data, "prompt": guardrailed_prompt, **mirrored_messages}

        verbose_proxy_logger.debug(
            "OpenAI Image Generation: Unexpected prompt type: %s. Expected string.",
            type(prompt),
        )
        return data

    async def process_output_response(
        self,
        response: "ImageResponse",
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: Mapping[str, object] | None = None,
    ) -> "ImageResponse":
        """
        Process output response - typically not needed for image generation.

        Image responses don't contain text to apply guardrails to, so this
        method returns the response unchanged. This is provided for completeness
        and can be overridden if needed for custom image metadata processing.

        Args:
            response: Image generation response object
            guardrail_to_apply: The guardrail instance to apply
            litellm_logging_obj: Optional logging object (unused)
            user_api_key_dict: User API key metadata (unused)

        Returns:
            Unmodified response (images don't need text guardrails)
        """
        verbose_proxy_logger.debug("OpenAI Image Generation: Output processing not needed for image responses")
        return response


def _provider_options(value: object) -> dict[str, JsonValue] | None:  # mutable-ok: JsonValue objects are dicts
    try:
        return _OPTIONS.validate_python(value)
    except ValidationError:
        return None


def _option_texts(value: JsonValue) -> tuple[str, ...]:
    match value:
        case str():
            return (value,)
        case dict():
            return tuple(chain.from_iterable(map(_option_texts, value.values())))
        case list():
            return tuple(chain.from_iterable(map(_option_texts, value)))
        case _:
            return ()


def _with_option_texts(value: JsonValue, texts: Iterator[str]) -> JsonValue:
    match value:
        case str():
            return next(texts, value)
        case dict():
            return {key: _with_option_texts(item, texts) for key, item in value.items()}
        case list():
            return [_with_option_texts(item, texts) for item in value]
        case _:
            return value


class ImageTo3DGuardrailHandler(BaseTranslation):
    """Provider options reach the upstream command text, so their strings are scanned and rewritten like the prompt."""

    async def process_input_messages(
        self,
        data: dict[str, object],  # mutable-ok: the translation and guardrail interfaces accept a dict
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> Mapping[str, object]:
        prompt: Final = data.get("prompt")
        image: Final = data.get("image")
        model: Final = data.get("model")
        options: Final = _provider_options(data.get("extra_body"))
        prompts: Final = (prompt,) if isinstance(prompt, str) else ()
        guarded: Final = await guardrail_to_apply.apply_guardrail(
            inputs=GenericGuardrailAPIInputs(
                texts=[*prompts, *(_option_texts(options) if options is not None else ())],
                images=[image] if isinstance(image, str) else [],
                model=model if isinstance(model, str) else None,
            ),
            request_data=data,
            input_type="request",
            logging_obj=litellm_logging_obj,
        )
        texts: Final = guarded.get("texts")
        images: Final = guarded.get("images")
        return {
            **data,
            **({"prompt": texts[0]} if texts and prompts else {}),
            **(
                {"extra_body": _with_option_texts(options, iter(texts[len(prompts) :]))}
                if texts and options is not None
                else {}
            ),
            **({"image": images[0]} if images and isinstance(image, str) else {}),
        }

    async def process_output_response(
        self,
        response: object,
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: Mapping[str, object] | None = None,
    ) -> object:
        return response


class OpenAIImageEditHandler(OpenAIImageGenerationHandler):
    """
    Image edits carry `messages` straight from the caller, so only `prompt` is scanned.
    """

    prompt_is_mirrored_in_messages: ClassVar[bool] = False
