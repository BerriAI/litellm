"""
OpenAI Image Generation Handler for Unified Guardrails

This module provides guardrail translation support for OpenAI's image generation endpoint.
The handler processes the 'prompt' parameter for guardrails.
"""

from collections.abc import Mapping, Sequence
from enum import Enum
from typing import TYPE_CHECKING, ClassVar, Final

from litellm._logging import verbose_proxy_logger
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.prompt_templates.common_utils import convert_content_list_to_str
from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.utils import ImageResponse


_ROLES: Final = ("assistant", "developer", "function", "system", "tool", "user")


def _role(message: AllMessageValues) -> str | None:
    match dict(message).get("role"):
        case Enum(value=str() as role) | role:
            return next((name for name in _ROLES if name == role), None)


def _text_messages(messages: Sequence[AllMessageValues]) -> Sequence[Mapping[str, str]]:
    texts: Final = map(convert_content_list_to_str, messages)
    roles_and_texts: Final = [(_role(message), text) for message, text in zip(messages, texts) if text]
    placed: Final = [{"role": role, "content": text} for role, text in roles_and_texts if role is not None]
    if len(placed) == len(roles_and_texts):
        return placed
    return [{"role": "user", "content": "".join(text for _, text in roles_and_texts)}]


def _invalid_prompt(model: str | None) -> BadRequestError:
    return BadRequestError(
        message="Invalid prompt: send a string or a list of text parts whose text is a string",
        model=model,
        llm_provider=None,
    )


def _readable_text_messages(
    prompt: object, rebuilt_from: Sequence[AllMessageValues] | None, model: str | None
) -> Sequence[Mapping[str, str]]:
    if not isinstance(prompt, (str, list)):
        raise _invalid_prompt(model)
    try:
        return _text_messages(rebuilt_from if rebuilt_from is not None else [{"role": "user", "content": prompt}])  # pyright: ignore[reportArgumentType]  # untyped request fields, read the way the endpoint rebuilds its prompt
    except (AttributeError, TypeError) as error:
        raise _invalid_prompt(model) from error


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

        messages: Final = data.get("messages")
        prompt_is_rebuilt_from_messages: Final = (
            self.prompt_is_mirrored_in_messages and isinstance(messages, list) and messages != []
        )
        prompt_is_sent_beside_messages: Final = messages is not None and not prompt_is_rebuilt_from_messages
        model: Final = data.get("model")
        guarded_messages: Final = _readable_text_messages(
            prompt,
            messages if prompt_is_rebuilt_from_messages else None,  # pyright: ignore[reportArgumentType]  # same untyped hook output the endpoint rebuilds its prompt from
            model if isinstance(model, str) else None,
        )
        text: Final = "".join(message["content"] for message in guarded_messages)
        request_is_plain_text: Final = (
            isinstance(prompt, str)
            and not prompt_is_sent_beside_messages
            and (not prompt_is_rebuilt_from_messages or guarded_messages == messages)
        )
        guarded_request: Final = (
            data
            if request_is_plain_text
            else {
                **data,
                "prompt": text,
                **({"messages": guarded_messages} if messages is not None else {}),
            }
        )
        request_before: Final = dict(guarded_request)
        inputs: Final = GenericGuardrailAPIInputs(texts=[text])
        if isinstance(model, str) and model:
            inputs["model"] = model
        try:
            guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
                inputs=inputs,
                request_data=guarded_request,
                input_type="request",
                logging_obj=litellm_logging_obj,
            )
        finally:
            if guarded_request is not data:
                data.update(
                    {
                        key: value
                        for key, value in guarded_request.items()
                        if key != "messages" and (key not in request_before or request_before[key] is not value)
                    }
                )
        guardrailed_texts: Final = guardrailed_inputs.get("texts", [])
        guardrailed_prompt: Final = guardrailed_texts[0] if guardrailed_texts else text
        messages_for_endpoint: Final = (
            {"messages": [{"role": "user", "content": guardrailed_prompt}]}
            if prompt_is_rebuilt_from_messages
            else {"messages": data["messages"]}
            if prompt_is_sent_beside_messages
            else {}
        )

        verbose_proxy_logger.debug(
            "OpenAI Image Generation: Applied guardrail to prompt. Original length: %d, New length: %d",
            len(text),
            len(guardrailed_prompt),
        )
        return {**guarded_request, "prompt": guardrailed_prompt, **messages_for_endpoint}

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


class OpenAIImageEditHandler(OpenAIImageGenerationHandler):
    """
    Image edits carry `messages` straight from the caller, so only `prompt` is scanned.
    """

    prompt_is_mirrored_in_messages: ClassVar[bool] = False
