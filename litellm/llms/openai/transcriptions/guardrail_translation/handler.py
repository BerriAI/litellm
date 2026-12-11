"""
OpenAI Audio Transcription Handler for Unified Guardrails

This module provides guardrail translation support for OpenAI's audio transcription endpoint.
The handler processes the output transcribed text (input is audio, so no text to guardrail).
"""

import asyncio
import re
import string
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator, Mapping
from difflib import SequenceMatcher
from itertools import accumulate, chain, groupby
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
_LINE_SEPARATOR: Final = "\n"
_ENTRY_TEXT_KEYS: Final = (("segments", "text", _LINE_SEPARATOR), ("words", "word", " "))
_SENTENCE_ENDS: Final = ".,;:!?"


def _transcript_entries(response: "TranscriptionResponse", field: str) -> tuple[Mapping[str, object], ...]:
    try:
        return _TRANSCRIPT_ENTRIES.validate_python(getattr(response, field, None) or ())
    except ValidationError:
        return ()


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
        return guardrailed if len(guardrailed) == len(originals) else _merged_into_first(originals, guardrailed)
    original_index, guardrailed_index = anchors[len(anchors) // 2]
    return (
        *_aligned_texts(originals[:original_index], guardrailed[:guardrailed_index]),
        guardrailed[guardrailed_index],
        *_aligned_texts(originals[original_index + 1 :], guardrailed[guardrailed_index + 1 :]),
    )


def _aligned_texts(originals: tuple[str, ...], guardrailed: tuple[str, ...]) -> tuple[str, ...]:
    prefix: Final = _common_prefix_length(originals, guardrailed)
    suffix: Final = _common_prefix_length(originals[prefix:][::-1], guardrailed[prefix:][::-1])
    return (
        *guardrailed[:prefix],
        *_anchored_texts(originals[prefix : len(originals) - suffix], guardrailed[prefix : len(guardrailed) - suffix]),
        *guardrailed[len(guardrailed) - suffix :],
    )


def _with_tokens(text: str, tokens: Iterator[str]) -> str:
    return "".join("".join(run) if is_space else next(tokens) for is_space, run in groupby(text, key=str.isspace))


def _normalized(tokens: tuple[str, ...]) -> tuple[str, ...]:
    return tuple((token.strip(string.punctuation) or token).casefold() for token in tokens)


def _punctuation_around(token: str) -> tuple[str, str]:
    start: Final = len(token) - len(token.lstrip(string.punctuation))
    end: Final = start + len(token.strip(string.punctuation))
    return token[:start], token[end:]


def _carried_token(copy: str, original: str, change: str) -> str:
    if _normalized((original,)) == _normalized((change,)):
        return copy
    if copy == original:
        return change
    copy_lead, copy_trail = _punctuation_around(copy)
    original_lead, original_trail = _punctuation_around(original)
    return copy_lead + change.removeprefix(original_lead).removesuffix(original_trail) + copy_trail


def _letters_and_digits(tokens: tuple[str, ...]) -> str:
    return "".join(filter(str.isalnum, "".join(tokens))).casefold()


def _spelled_alike(copies: tuple[str, ...], originals: tuple[str, ...]) -> bool:
    return _letters_and_digits(copies) == _letters_and_digits(originals)


def _letter_spans(tokens: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    ends: Final = tuple(accumulate(len(_letters_and_digits((token,))) for token in tokens))
    return tuple(zip((0, *ends[:-1]), ends))


def _overlaps_any(spans: tuple[tuple[int, int], ...], span_ends: tuple[int, ...], start: int, end: int) -> bool:
    index: Final = bisect_right(span_ends, start)
    return index < len(spans) and spans[index][0] < end


def _resplit_span(copies: tuple[str, ...], originals: tuple[str, ...], changes: tuple[str, ...]) -> tuple[str, ...]:
    changed: Final = tuple(
        span
        for span, original, change in zip(_letter_spans(originals), originals, changes)
        if _normalized((original,)) != _normalized((change,))
    )
    if any(start == end for start, end in changed):
        return tuple("" for _ in copies)
    changed_ends: Final = tuple(end for _, end in changed)
    return tuple(
        "" if _overlaps_any(changed, changed_ends, start, end) else copy
        for copy, (start, end) in zip(copies, _letter_spans(copies))
    )


def _carried_span(
    tag: str, copies: tuple[str, ...], originals: tuple[str, ...], changes: tuple[str, ...]
) -> tuple[str, ...]:
    if originals == changes and (tag == "equal" or _spelled_alike(copies, originals)):
        return copies
    if tag == "equal":
        return tuple(_carried_token(*token) for token in zip(copies, originals, changes))
    if _spelled_alike(copies, originals):
        return _resplit_span(copies, originals, changes)
    return _merged_into_first(copies, tuple(change for change in changes if change))


def _copy_opcodes(copies: tuple[str, ...], originals: tuple[str, ...]) -> Iterator[tuple[str, int, int, int, int]]:
    normalized_copies: Final = _normalized(copies)
    normalized_originals: Final = _normalized(originals)
    if normalized_copies == normalized_originals:
        return iter((("equal", 0, len(copies), 0, len(originals)),))
    return iter(SequenceMatcher(None, normalized_copies, normalized_originals).get_opcodes())


def _carried_text(copy: str, originals: tuple[str, ...], changes: tuple[str, ...]) -> str:
    copies: Final = tuple(copy.split())
    carried: Final = chain.from_iterable(
        _carried_span(tag, copies[i1:i2], originals[j1:j2], changes[j1:j2])
        for tag, i1, i2, j1, j2 in _copy_opcodes(copies, originals)
    )
    return _with_tokens(copy, iter(carried))


def _mostly_kept(originals: tuple[str, ...], changes: tuple[str, ...], returned: tuple[str, ...]) -> bool:
    kept: Final = sum(original == change for original, change in zip(_normalized(originals), _normalized(changes)))
    return 2 * kept >= min(len(originals), len(returned))


def _applied_texts(sent_texts: tuple[str, ...], returned_texts: tuple[str, ...]) -> tuple[str, ...]:
    if returned_texts == sent_texts[: len(returned_texts)]:
        return sent_texts
    if len(returned_texts) == len(sent_texts):
        return returned_texts
    if len(returned_texts) > len(sent_texts):
        return _aligned_texts(sent_texts, returned_texts)
    originals: Final = tuple(sent_texts[0].split())
    returned: Final = tuple(returned_texts[0].split())
    changes: Final = _aligned_texts(originals, returned)
    unreturned: Final = sent_texts[len(returned_texts) :]
    if not _mostly_kept(originals, changes, returned):
        return (*returned_texts, *("" for _ in unreturned))
    return (*returned_texts, *(_carried_text(copy, originals, changes) for copy in unreturned))


def _entry_line_spans(texts: tuple[str, ...], separator: str) -> tuple[tuple[int, int], ...]:
    ends: Final = tuple(accumulate(text.count(separator) + 1 for text in texts))
    return tuple(zip((0, *ends[:-1]), ends))


def _lines_kept(texts: tuple[str, ...], joined: str, separator: str) -> bool:
    return separator == _LINE_SEPARATOR and joined.count(separator) == separator.join(texts).count(separator)


def _regrouped_entry_texts(texts: tuple[str, ...], joined: str, separator: str) -> Iterator[str]:
    if not _lines_kept(texts, joined, separator):
        tokens: Final = iter(_aligned_texts(tuple(separator.join(texts).split()), tuple(joined.split())))
        return (_with_tokens(text, tokens) for text in texts)
    lines: Final = tuple(joined.split(separator))
    return (separator.join(lines[start:end]) for start, end in _entry_line_spans(texts, separator))


def _polished_text(response: "TranscriptionResponse") -> tuple[str, ...]:
    polished: Final = getattr(response, "polished_text", None)
    return (polished,) if isinstance(polished, str) else ()


def _tidied(original: str, text: str, punctuated: bool) -> str:
    if text == original or not original.strip():
        return text
    spaced: Final = re.sub(r" +(?=[,.](?:\s|$))", "", re.sub(" {2,}", " ", text))
    trimmed: Final = spaced if original[-1].isspace() else spaced.rstrip()
    return trimmed if punctuated or original.rstrip()[-1] in _SENTENCE_ENDS else trimmed.rstrip(_SENTENCE_ENDS)


def _guardrailed_entry(entry: Mapping[str, object], key: str, guardrailed: Iterator[str]) -> Mapping[str, object]:
    original: Final = entry.get(key)
    return {**entry, key: next(guardrailed, original)} if isinstance(original, str) else entry


def _entry_replacements(texts: tuple[str, ...], joined: str, separator: str, derived: bool) -> Iterator[str]:
    replacements: Final = _regrouped_entry_texts(texts, joined, separator)
    if not derived and _lines_kept(texts, joined, separator):
        return replacements
    punctuated: Final = not derived or any(text.rstrip().endswith(tuple(_SENTENCE_ENDS)) for text in texts)
    return (_tidied(text, replacement, punctuated) for text, replacement in zip(texts, replacements))


def _guardrailed_entries(
    response: "TranscriptionResponse", field: str, key: str, separator: str, guardrailed: Iterator[tuple[str, bool]]
) -> tuple[tuple[str, object], ...]:
    texts: Final = _field_texts(response, field, key)
    applied: Final = next(guardrailed, None) if texts else None
    if applied is None:
        return ()
    joined, derived = applied
    replacements: Final = _entry_replacements(texts, joined, separator, derived)
    entries: Final = _transcript_entries(response, field)
    return ((field, [_guardrailed_entry(entry, key, replacements) for entry in entries]),)


def _guardrailed_polished(polished: str, guardrailed: Iterator[tuple[str, bool]]) -> str:
    text, derived = next(guardrailed, (polished, False))
    return _tidied(polished, text, punctuated=False) if derived else text


def _guardrailed_fields(
    response: "TranscriptionResponse", original_text: str, guardrailed: Iterator[tuple[str, bool]]
) -> tuple[tuple[str, object], ...]:
    polished: Final = _polished_text(response)
    text: Final = (("text", next(guardrailed, (original_text, False))[0]),)
    polished_field: Final = (("polished_text", _guardrailed_polished(polished[0], guardrailed)),) if polished else ()
    entry_fields: Final = tuple(
        chain.from_iterable(
            _guardrailed_entries(response, field, key, separator, guardrailed)
            for field, key, separator in _ENTRY_TEXT_KEYS
        )
    )
    return (*text, *polished_field, *entry_fields)


def _guardrailed_response_fields(
    response: "TranscriptionResponse", sent_texts: tuple[str, ...], returned_texts: tuple[str, ...]
) -> tuple[tuple[str, object], ...]:
    applied: Final = _applied_texts(sent_texts, returned_texts)
    derived: Final = (index >= len(returned_texts) for index in range(len(applied)))
    return _guardrailed_fields(response, sent_texts[0], zip(applied, derived))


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

            sent_texts: Final = (original_text, *_polished_text(response), *_joined_entry_texts(response))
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
            fields: Final = await asyncio.to_thread(_guardrailed_response_fields, response, sent_texts, returned_texts)
            for field, value in fields:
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
