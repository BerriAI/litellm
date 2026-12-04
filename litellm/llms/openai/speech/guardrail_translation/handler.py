"""
OpenAI Text-to-Speech Handler for Unified Guardrails

This module provides guardrail translation support for OpenAI's text-to-speech endpoint.
The handler processes the 'input' and 'instructions' text parameters (output is audio, so no text to guardrail).
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_proxy_logger
from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
from litellm.llms.base_llm.guardrail_translation.utils import unappliable_request_rewrite
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.llms.openai import HttpxBinaryResponseContent
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth


class OpenAITextToSpeechHandler(BaseTranslation):
    """
    Handler for processing OpenAI text-to-speech requests with guardrails.

    This class provides methods to:
    1. Process input text (pre-call hook)

    Note: Output processing is not applicable since the output is audio (binary),
    not text. Only the input text is processed.
    """

    async def process_input_messages(
        self,
        data: dict[str, object],  # mutable-ok: BaseTranslation contract passes the proxy's request dict through
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> Mapping[str, object]:
        """
        Process input text by applying guardrails.

        Args:
            data: Request data dictionary containing 'input' parameter
            guardrail_to_apply: The guardrail instance to apply

        Returns:
            Modified data with guardrails applied to input text
        """
        input_text: Final = data.get("input")
        if input_text is None:
            verbose_proxy_logger.debug("OpenAI Text-to-Speech: No input text found in request data")
            return data

        if not isinstance(input_text, str):
            verbose_proxy_logger.debug(
                "OpenAI Text-to-Speech: Unexpected input type: %s. Expected string.",
                type(input_text),
            )
            return data

        instructions: Final = data.get("instructions")
        texts_by_key: Final = MappingProxyType(
            {"input": input_text, "instructions": instructions}
            if isinstance(instructions, str)
            else {"input": input_text}
        )
        inputs: Final = GenericGuardrailAPIInputs(texts=list(texts_by_key.values()))
        model: Final = data.get("model")
        if model and isinstance(model, str):
            inputs["model"] = model
        guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
            inputs=inputs,
            request_data=data,
            input_type="request",
            logging_obj=litellm_logging_obj,
        )
        guardrailed_texts: Final = guardrailed_inputs.get("texts") or list(texts_by_key.values())
        if len(guardrailed_texts) != len(texts_by_key):
            raise unappliable_request_rewrite(guardrail_to_apply.guardrail_name)
        data.update(zip(texts_by_key, guardrailed_texts, strict=True))

        verbose_proxy_logger.debug(
            "OpenAI Text-to-Speech: Applied guardrail to input text. Original length: %d, New length: %d",
            len(input_text),
            len(guardrailed_texts[0]),
        )

        return data

    async def process_output_response(
        self,
        response: "HttpxBinaryResponseContent",
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: Mapping[str, object] | None = None,
    ) -> "HttpxBinaryResponseContent":
        """
        Process output - not applicable for text-to-speech.

        The output is audio (binary data), not text, so there's nothing to apply
        guardrails to. This method returns the response unchanged.

        Args:
            response: Binary audio response
            guardrail_to_apply: The guardrail instance (unused)
            litellm_logging_obj: Optional logging object (unused)
            user_api_key_dict: User API key metadata (unused)

        Returns:
            Unmodified response (audio data doesn't need text guardrails)
        """
        verbose_proxy_logger.debug(
            "OpenAI Text-to-Speech: Output processing not applicable (output is audio data, not text)"
        )
        return response
