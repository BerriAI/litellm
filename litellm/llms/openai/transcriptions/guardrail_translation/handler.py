"""
OpenAI Audio Transcription Handler for Unified Guardrails

This module provides guardrail translation support for OpenAI's audio transcription endpoint.
The handler processes the output transcribed text (input is audio, so no text to guardrail).
"""

from collections.abc import Iterator, Mapping
from difflib import SequenceMatcher
from itertools import chain
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
    from litellm.utils import TranscriptionResponse


_TRANSCRIPT_ENTRIES: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_ENTRY_TEXT_KEYS: Final = (("segments", "text"), ("words", "word"))
_ENTRY_SEPARATOR: Final = "\n"


def _transcript_entries(response: "TranscriptionResponse", field: str) -> tuple[Mapping[str, object], ...]:
    try:
        return _TRANSCRIPT_ENTRIES.validate_python(getattr(response, field, None) or ())
    except ValidationError:
        return ()


def _field_texts(response: "TranscriptionResponse", field: str, key: str) -> tuple[str, ...]:
    return tuple(text for entry in _transcript_entries(response, field) if isinstance(text := entry.get(key), str))


def _joined_entry_texts(response: "TranscriptionResponse") -> Iterator[str]:
    return (
        _ENTRY_SEPARATOR.join(texts) for field, key in _ENTRY_TEXT_KEYS if (texts := _field_texts(response, field, key))
    )


def _replaced_texts(originals: tuple[str, ...], replacements: tuple[str, ...]) -> tuple[str, ...]:
    if len(replacements) == len(originals):
        return replacements
    merged: Final = " ".join(replacements)
    return tuple(merged for _ in originals)


def _aligned_texts(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> tuple[str, ...]:
    if len(guardrailed) == len(originals):
        return guardrailed
    opcodes: Final = SequenceMatcher(a=originals, b=guardrailed, autojunk=False).get_opcodes()
    return tuple(
        chain.from_iterable(_replaced_texts(originals[i1:i2], guardrailed[j1:j2]) for _, i1, i2, j1, j2 in opcodes)
    )


def _polished_text(response: "TranscriptionResponse") -> tuple[str, ...]:
    polished: Final = getattr(response, "polished_text", None)
    return (polished,) if isinstance(polished, str) else ()


def _guardrailed_entry(entry: Mapping[str, object], key: str, guardrailed: Iterator[str]) -> Mapping[str, object]:
    original: Final = entry.get(key)
    return {**entry, key: next(guardrailed, original)} if isinstance(original, str) else entry


def _guardrailed_entries(
    response: "TranscriptionResponse", field: str, key: str, guardrailed: Iterator[str]
) -> tuple[tuple[str, object], ...]:
    texts: Final = _field_texts(response, field, key)
    joined: Final = next(guardrailed, None) if texts else None
    if joined is None:
        return ()
    replacements: Final = iter(_aligned_texts(texts, tuple(joined.split(_ENTRY_SEPARATOR))))
    entries: Final = _transcript_entries(response, field)
    return ((field, [_guardrailed_entry(entry, key, replacements) for entry in entries]),)


def _guardrailed_fields(
    response: "TranscriptionResponse", original_text: str, guardrailed: Iterator[str]
) -> tuple[tuple[str, object], ...]:
    polished: Final = _polished_text(response)
    text: Final = (("text", next(guardrailed, original_text)),)
    polished_field: Final = (("polished_text", next(guardrailed, polished[0])),) if polished else ()
    entry_fields: Final = tuple(
        chain.from_iterable(_guardrailed_entries(response, field, key, guardrailed) for field, key in _ENTRY_TEXT_KEYS)
    )
    return (*text, *polished_field, *entry_fields)


class OpenAIAudioTranscriptionHandler(BaseTranslation):
    """
    Handler for processing OpenAI audio transcription responses with guardrails.

    This class provides methods to:
    1. Process output transcription text (post-call hook)

    Note: Input processing is not applicable since the input is an audio file,
    not text. Only the transcribed text output is processed.
    """

    async def process_input_messages(
        self,
        data: Mapping[str, object],
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
    ) -> Mapping[str, object]:
        """
        Process input - not applicable for audio transcription.

        The input is an audio file, not text, so there's nothing to apply
        guardrails to. This method returns the data unchanged.

        Args:
            data: Request data dictionary containing audio file
            guardrail_to_apply: The guardrail instance (unused)

        Returns:
            Unmodified data (audio files don't need text guardrails)
        """
        verbose_proxy_logger.debug(
            "OpenAI Audio Transcription: Input processing not applicable (input is audio file, not text)"
        )
        return data

    async def process_output_response(
        self,
        response: "TranscriptionResponse",
        guardrail_to_apply: "CustomGuardrail",
        litellm_logging_obj: "LiteLLMLoggingObj | None" = None,
        user_api_key_dict: "UserAPIKeyAuth | None" = None,
        request_data: dict[str, object] | None = None,
    ) -> "TranscriptionResponse":
        """
        Process output transcription by applying guardrails to transcribed text.

        Args:
            response: Transcription response object containing transcribed text
            guardrail_to_apply: The guardrail instance to apply
            litellm_logging_obj: Optional logging object
            user_api_key_dict: User API key metadata to pass to guardrails

        Returns:
            Modified response with guardrails applied to transcribed text
        """
        if not hasattr(response, "text") or response.text is None:
            verbose_proxy_logger.debug("OpenAI Audio Transcription: No text in response to process")
            return response

        if isinstance(response.text, str):
            original_text: Final = response.text
            # Use the real request_data if provided (proxy path), otherwise
            # create a standalone dict (SDK / direct-call path).
            if request_data is None:
                request_data = {"response": response}
            else:
                if "response" not in request_data:
                    request_data["response"] = response

            # Add user API key metadata with prefixed keys
            if "litellm_metadata" not in request_data:
                user_metadata: Final = self.transform_user_api_key_dict_to_metadata(user_api_key_dict)
                if user_metadata:
                    request_data["litellm_metadata"] = user_metadata

            inputs: Final = GenericGuardrailAPIInputs(
                texts=[original_text, *_polished_text(response), *_joined_entry_texts(response)]
            )
            # Include model information from the response if available
            if hasattr(response, "model") and response.model:
                inputs["model"] = response.model
            guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
                inputs=inputs,
                request_data=request_data,
                input_type="response",
                logging_obj=litellm_logging_obj,
            )
            guardrailed_texts: Final = guardrailed_inputs.get("texts", [])
            for field, value in _guardrailed_fields(response, original_text, iter(guardrailed_texts)):
                response[field] = value

            verbose_proxy_logger.debug(
                "OpenAI Audio Transcription: Applied guardrail to transcribed text. "
                "Original length: %d, New length: %d",
                len(original_text),
                len(response.text),
            )
        else:
            verbose_proxy_logger.debug(
                "OpenAI Audio Transcription: Unexpected text type: %s. Expected string.",
                type(response.text),
            )

        return response
