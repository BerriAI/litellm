"""
OpenAI Audio Transcription Handler for Unified Guardrails

This module provides guardrail translation support for OpenAI's audio transcription endpoint.
The handler processes the output transcribed text (input is audio, so no text to guardrail).
"""

from collections import Counter
from collections.abc import Iterator, Mapping
from itertools import accumulate, chain
from types import MappingProxyType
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
_ENTRY_TEXT_KEYS: Final = (("segments", "text", "\n"), ("words", "word", " "))


def _entries(value: object) -> tuple[Mapping[str, object], ...]:
    try:
        return _TRANSCRIPT_ENTRIES.validate_python(value or ())
    except ValidationError:
        return ()


def _transcript_entries(response: "TranscriptionResponse", field: str) -> tuple[Mapping[str, object], ...]:
    return _entries(getattr(response, field, None))


def _field_texts(response: "TranscriptionResponse", field: str, key: str) -> tuple[str, ...]:
    return tuple(text for entry in _transcript_entries(response, field) if isinstance(text := entry.get(key), str))


def _joined_entry_texts(response: "TranscriptionResponse") -> Iterator[str]:
    return (
        separator.join(texts)
        for field, key, separator in _ENTRY_TEXT_KEYS
        if (texts := _field_texts(response, field, key))
    )


def _common_prefix_length(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> int:
    return next(
        (index for index, (original, text) in enumerate(zip(originals, guardrailed)) if original != text),
        min(len(originals), len(guardrailed)),
    )


def _merged_into_first(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(" ".join(guardrailed) if index == 0 else "" for index in range(len(originals)))


def _unique_anchors(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    original_counts: Final = Counter(originals)
    guardrailed_counts: Final = Counter(guardrailed)
    guardrailed_positions: Final = MappingProxyType(
        {text: index for index, text in enumerate(guardrailed) if guardrailed_counts[text] == 1}
    )
    return tuple(
        (index, guardrailed_positions[text])
        for index, text in enumerate(originals)
        if original_counts[text] == 1 and text in guardrailed_positions
    )


def _anchored_texts(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> tuple[str, ...]:
    anchors: Final = _unique_anchors(originals, guardrailed)
    if not anchors:
        return _merged_into_first(originals, guardrailed)
    original_index, guardrailed_index = anchors[len(anchors) // 2]
    return (
        *_aligned_texts(originals[:original_index], guardrailed[:guardrailed_index]),
        guardrailed[guardrailed_index],
        *_aligned_texts(originals[original_index + 1 :], guardrailed[guardrailed_index + 1 :]),
    )


def _aligned_texts(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> tuple[str, ...]:
    if len(guardrailed) == len(originals):
        return guardrailed
    prefix: Final = _common_prefix_length(originals, guardrailed)
    suffix: Final = _common_prefix_length(originals[prefix:][::-1], guardrailed[prefix:][::-1])
    return (
        *guardrailed[:prefix],
        *_anchored_texts(originals[prefix : len(originals) - suffix], guardrailed[prefix : len(guardrailed) - suffix]),
        *guardrailed[len(guardrailed) - suffix :],
    )


def _applied_texts(sent_texts: tuple[str, ...], returned_texts: tuple[str, ...]) -> tuple[str, ...]:
    if returned_texts == sent_texts[: len(returned_texts)]:
        return sent_texts
    return _aligned_texts(sent_texts, returned_texts)


def _entry_line_spans(texts: tuple[str, ...], separator: str) -> tuple[tuple[int, int], ...]:
    ends: Final = tuple(accumulate(text.count(separator) + 1 for text in texts))
    return tuple(zip((0, *ends[:-1]), ends))


def _regrouped_entry_texts(texts: tuple[str, ...], joined: str, separator: str) -> Iterator[str]:
    original_lines: Final = tuple(separator.join(texts).split(separator))
    aligned_lines: Final = _aligned_texts(original_lines, tuple(joined.split(separator)))
    return (separator.join(aligned_lines[start:end]) for start, end in _entry_line_spans(texts, separator))


def _polished_text(response: "TranscriptionResponse") -> tuple[str, ...]:
    polished: Final = getattr(response, "polished_text", None)
    return (polished,) if isinstance(polished, str) else ()


def _guardrailed_entry(entry: Mapping[str, object], key: str, guardrailed: Iterator[str]) -> Mapping[str, object]:
    original: Final = entry.get(key)
    return {**entry, key: next(guardrailed, original)} if isinstance(original, str) else entry


def _guardrailed_entries(
    response: "TranscriptionResponse", field: str, key: str, separator: str, guardrailed: Iterator[str]
) -> tuple[tuple[str, object], ...]:
    texts: Final = _field_texts(response, field, key)
    joined: Final = next(guardrailed, None) if texts else None
    if joined is None:
        return ()
    replacements: Final = _regrouped_entry_texts(texts, joined, separator)
    entries: Final = _transcript_entries(response, field)
    return ((field, [_guardrailed_entry(entry, key, replacements) for entry in entries]),)


def _guardrailed_fields(
    response: "TranscriptionResponse", original_text: str, guardrailed: Iterator[str]
) -> tuple[tuple[str, object], ...]:
    polished: Final = _polished_text(response)
    text: Final = (("text", next(guardrailed, original_text)),)
    polished_field: Final = (("polished_text", next(guardrailed, polished[0])),) if polished else ()
    entry_fields: Final = tuple(
        chain.from_iterable(
            _guardrailed_entries(response, field, key, separator, guardrailed)
            for field, key, separator in _ENTRY_TEXT_KEYS
        )
    )
    return (*text, *polished_field, *entry_fields)


# ElevenLabs use_multi_channel answers with an empty top-level text and one transcript per
# channel; each channel's text and spoken words go through the same guardrail call.
# Channel words keep ElevenLabs' shape (``text``, with ``spacing`` entries between words).
def _is_spoken_word(entry: Mapping[str, object]) -> bool:
    return entry.get("type", "word") == "word" and isinstance(entry.get("text"), str)


def _channel_word_texts(channel: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(str(entry["text"]) for entry in _entries(channel.get("words")) if _is_spoken_word(entry))


def _channel_texts(channel: Mapping[str, object]) -> tuple[str, ...]:
    text: Final = channel.get("text")
    word_texts: Final = _channel_word_texts(channel)
    return (*((text,) if isinstance(text, str) else ()), *((" ".join(word_texts),) if word_texts else ()))


# A channel the guardrail changed keeps only what was screened and timing metadata: per-character
# text (timestamps_granularity=character), entities and additional formats would still spell out
# what was masked.
_SCREENED_CHANNEL_KEYS: Final = frozenset(
    {"channel_index", "language_code", "language_probability", "text", "words", "transcription_id"}
)
_SCREENED_WORD_KEYS: Final = frozenset({"text", "start", "end", "type", "speaker_id", "logprob"})


def _screened_fields(entry: Mapping[str, object], keys: frozenset[str]) -> Mapping[str, object]:
    return {key: value for key, value in entry.items() if key in keys}


def _guardrailed_channel(channel: Mapping[str, object], guardrailed: Iterator[str]) -> Mapping[str, object]:
    screened: Final = _screened_channel(channel, guardrailed)
    if screened == channel:
        return channel
    return {
        **_screened_fields(screened, _SCREENED_CHANNEL_KEYS),
        **(
            {"words": [_screened_fields(word, _SCREENED_WORD_KEYS) for word in _entries(screened.get("words"))]}
            if "words" in screened
            else {}
        ),
    }


def _screened_channel(channel: Mapping[str, object], guardrailed: Iterator[str]) -> Mapping[str, object]:
    text: Final = channel.get("text")
    screened: Final = {**channel, "text": next(guardrailed, text)} if isinstance(text, str) else {**channel}
    word_texts: Final = _channel_word_texts(channel)
    joined: Final = next(guardrailed, None) if word_texts else None
    if joined is None:
        return screened
    replacements: Final = _regrouped_entry_texts(word_texts, joined, " ")
    return {
        **screened,
        "words": [
            {**entry, "text": next(replacements, entry["text"])} if _is_spoken_word(entry) else entry
            for entry in _entries(channel.get("words"))
        ],
    }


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

            channels: Final = _transcript_entries(response, "transcripts")
            sent_texts: Final = (
                original_text,
                *_polished_text(response),
                *_joined_entry_texts(response),
                *chain.from_iterable(map(_channel_texts, channels)),
            )
            inputs: Final = GenericGuardrailAPIInputs(texts=list(sent_texts))
            # Include model information from the response if available
            if hasattr(response, "model") and response.model:
                inputs["model"] = response.model
            guardrailed_inputs: Final = await guardrail_to_apply.apply_guardrail(
                inputs=inputs,
                request_data=request_data,
                input_type="response",
                logging_obj=litellm_logging_obj,
            )
            returned_texts: Final = tuple(guardrailed_inputs.get("texts") or ())
            guardrailed: Final = iter(_applied_texts(sent_texts, returned_texts))
            for field, value in _guardrailed_fields(response, original_text, guardrailed):
                response[field] = value
            if channels:
                response["transcripts"] = [  # rebind-ok: the guardrail rewrites the provider response in place
                    _guardrailed_channel(channel, guardrailed) for channel in channels
                ]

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
