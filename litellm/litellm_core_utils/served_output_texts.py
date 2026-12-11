"""Assistant text the caller received, per choice, so the logging payload stores the response a
post-call guardrail rewrote rather than the provider response the proxy assembled before it ran."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import chain
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.llms.base_llm.guardrail_translation.utils import stream_item_field
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.utils import ModelResponse, ModelResponseStream, TextCompletionResponse

SERVED_OUTPUT_TEXTS_KEY: Final = "served_output_texts"
SERVED_OUTPUT_COMMENTARY_KEY: Final = "served_output_commentary"
SERVED_OUTPUT_KEYS: Final = (SERVED_OUTPUT_TEXTS_KEY, SERVED_OUTPUT_COMMENTARY_KEY)

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON_LIST: Final = TypeAdapter(list[object])
_TEXTS: Final = TypeAdapter(tuple[str | None, ...])

ServedTexts = tuple[str | None, ...]


class _TextBlock(LiteLLMBaseModel):
    type: str
    text: str | None = None


class _AnthropicMessage(LiteLLMBaseModel):
    type: Literal["message"]
    content: list[_TextBlock]


class _ResponsesOutputItem(LiteLLMBaseModel):
    type: str
    content: list[_TextBlock] = Field(default=[])


class _ResponsesResponse(LiteLLMBaseModel):
    object: Literal["response"]
    output: list[_ResponsesOutputItem]


class _ChatChoices(LiteLLMBaseModel):
    choices: list[object]


class _TextCompletionChoice(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    index: int | None = None
    text: str | None = None


class _TextCompletionChunk(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    choices: tuple[_TextCompletionChoice, ...]


def _as_json_object(response: object) -> dict[str, object] | None:
    candidate: Final = response.model_dump() if isinstance(response, BaseModel) else response
    try:
        return _JSON_OBJECT.validate_python(candidate)
    except ValidationError:
        return None


def _joined_block_texts(blocks: Sequence[_TextBlock], *, text_type: str) -> str | None:
    texts: Final = tuple(block.text for block in blocks if block.type == text_type and block.text is not None)
    return "".join(texts) if texts else None


def _chat_texts(response: ModelResponse) -> ServedTexts | None:
    texts: Final = tuple(
        choice.message.content if isinstance(choice.message.content, str) else None for choice in response.choices
    )
    return texts if any(text is not None for text in texts) else None


def _anthropic_message_text(response: dict[str, object]) -> str | None:
    try:
        message: Final = _AnthropicMessage.model_validate(response)
    except ValidationError:
        return None
    return _joined_block_texts(message.content, text_type="text")


def _responses_api_text(response: dict[str, object]) -> str | None:
    try:
        parsed: Final = _ResponsesResponse.model_validate(response)
    except ValidationError:
        return None
    texts: Final = tuple(
        text
        for item in parsed.output
        if item.type == "message" and (text := _joined_block_texts(item.content, text_type="output_text")) is not None
    )
    return "".join(texts) if texts else None


def _chat_dict_response(response: Mapping[str, object]) -> ModelResponse | None:
    try:
        _ChatChoices.model_validate(response)
        return ModelResponse(**response)
    except (ValidationError, TypeError, ValueError):
        return None


def _chat_dict_texts(response: Mapping[str, object]) -> ServedTexts | None:
    chat_response: Final = _chat_dict_response(response)
    return _chat_texts(chat_response) if chat_response is not None else None


def _served_note(message: object) -> str | None:
    note: Final = stream_item_field(stream_item_field(message, "provider_specific_fields"), "commentary")
    return note if isinstance(note, str) else None


def _chat_commentary(response: ModelResponse) -> ServedTexts | None:
    notes: Final = tuple(_served_note(choice.message) for choice in response.choices)
    return notes if any(note is not None for note in notes) else None


def served_output_texts(response: object) -> ServedTexts | None:
    if isinstance(response, ModelResponse):
        return _chat_texts(response)
    mapping: Final = _as_json_object(response)
    if mapping is None:
        return None
    chat_texts: Final = _chat_dict_texts(mapping)
    if chat_texts is not None:
        return chat_texts
    anthropic_text: Final = _anthropic_message_text(mapping)
    text: Final = anthropic_text if anthropic_text is not None else _responses_api_text(mapping)
    return (text,) if text is not None else None


def served_output_commentary(response: object) -> ServedTexts | None:
    if isinstance(response, ModelResponse):
        return _chat_commentary(response)
    mapping: Final = _as_json_object(response)
    chat_response: Final = _chat_dict_response(mapping) if mapping is not None else None
    return _chat_commentary(chat_response) if chat_response is not None else None


def served_stream_output_texts(chunks: Sequence[object]) -> ServedTexts | None:
    chat_chunks: Final = tuple(chunk for chunk in chunks if isinstance(chunk, ModelResponseStream))
    if chunks and len(chat_chunks) == len(chunks):
        return _indexed_texts_by_choice(tuple(chain.from_iterable(_chat_chunk_texts(chunk) for chunk in chat_chunks)))
    if chunks and all(isinstance(chunk, TextCompletionResponse) for chunk in chunks):
        return _indexed_texts_by_choice(
            tuple(chain.from_iterable(_text_completion_chunk_texts(chunk) for chunk in chunks))
        )
    from litellm.llms.anthropic.messages.stream_assembly import (
        assemble_anthropic_sse_stream,
        is_anthropic_sse_stream,
    )

    if not is_anthropic_sse_stream(chunks):
        return None
    assembled: Final = assemble_anthropic_sse_stream(chunks)
    return _chat_texts(assembled) if assembled is not None else None


def _chat_chunk_texts(chunk: ModelResponseStream) -> tuple[tuple[int, str | None], ...]:
    return tuple(
        (choice.index or 0, content if isinstance(content := choice.delta.content, str) else None)
        for choice in chunk.choices
    )


def served_stream_output_commentary(chunks: Sequence[object]) -> ServedTexts | None:
    notes: Final = (_chat_chunk_commentary(chunk) for chunk in chunks if isinstance(chunk, ModelResponseStream))
    return _indexed_texts_by_choice(tuple(chain.from_iterable(notes)), separator="\n\n")


def _chat_chunk_commentary(chunk: ModelResponseStream) -> tuple[tuple[int, str | None], ...]:
    return tuple((choice.index or 0, _served_note(choice.delta)) for choice in chunk.choices)


def _text_completion_chunk_texts(chunk: object) -> tuple[tuple[int, str | None], ...]:
    parsed: Final = _TextCompletionChunk.model_validate(_as_json_object(chunk))
    return tuple((choice.index or 0, choice.text) for choice in parsed.choices)


def _joined_choice_text(indexed_texts: Sequence[tuple[int, str | None]], index: int, separator: str) -> str | None:
    texts: Final = tuple(text for text_index, text in indexed_texts if text_index == index and text is not None)
    return separator.join(text for text in texts if text) if texts else None


def _indexed_texts_by_choice(
    indexed_texts: Sequence[tuple[int, str | None]], separator: str = ""
) -> ServedTexts | None:
    choice_count: Final = max((index + 1 for index, _ in indexed_texts), default=0)
    texts: Final = tuple(_joined_choice_text(indexed_texts, index, separator) for index in range(choice_count))
    return texts if any(text is not None for text in texts) else None


def record_served_output_texts(
    model_call_details: dict[str, object], texts: ServedTexts | None, commentary: ServedTexts | None = None
) -> None:
    if texts is not None:
        model_call_details[SERVED_OUTPUT_TEXTS_KEY] = texts  # rebind-ok: model_call_details is the shared kwargs bag
    if commentary is not None:
        model_call_details[SERVED_OUTPUT_COMMENTARY_KEY] = commentary  # rebind-ok: the same shared kwargs bag


LoggedResponse: TypeAlias = dict[str, object] | str | list[object] | None


def _overlay_choices(
    response_obj: LoggedResponse, served: object, overlay_choice: Callable[[object, str | None], object]
) -> LoggedResponse:
    if not isinstance(response_obj, dict):
        return response_obj
    logged: Final = _as_json_object(response_obj)
    if logged is None:
        return response_obj
    try:
        texts: Final = _TEXTS.validate_python(served)
        choices: Final = _JSON_LIST.validate_python(logged.get("choices"))
    except ValidationError:
        return response_obj
    return {
        **logged,
        "choices": [
            overlay_choice(choice, texts[index]) if index < len(texts) else choice
            for index, choice in enumerate(choices)
        ],
    }


def overlay_served_output_texts(response_obj: LoggedResponse, served_texts: object) -> LoggedResponse:
    return _overlay_choices(response_obj, served_texts, _choice_with_text)


def overlay_served_output_commentary(response_obj: LoggedResponse, served_commentary: object) -> LoggedResponse:
    return _overlay_choices(response_obj, served_commentary, _choice_with_commentary)


def _without_token_data(holder: Mapping[str, object]) -> Mapping[str, object]:
    fields: Final = _as_json_object(holder.get("provider_specific_fields"))
    dropped: Final = {
        **holder,
        **{key: None for key in ("token_ids", "logprobs") if holder.get(key) is not None},
    }
    if fields is None or fields.get("token_ids") is None:
        return dropped
    return {**dropped, "provider_specific_fields": {**fields, "token_ids": None}}


def keeps_original_output(original: object, served: object) -> bool:
    return original == served or (isinstance(original, str) and isinstance(served, str) and served.startswith(original))


def _choice_with_text(choice: object, text: str | None) -> object:
    choice_obj: Final = _as_json_object(choice)
    if choice_obj is None or text is None:
        return choice
    message: Final = _as_json_object(choice_obj.get("message"))
    if message is not None:
        if message.get("content") == text:
            return choice
        served_message: Final = {**message, "content": text}
        if keeps_original_output(message.get("content"), text):
            return {**choice_obj, "message": served_message}
        return _without_token_data({**choice_obj, "message": _without_token_data(served_message)})
    if isinstance(choice_obj.get("text"), str):
        if choice_obj.get("text") == text:
            return choice
        served_choice: Final = {**choice_obj, "text": text}
        return (
            served_choice if keeps_original_output(choice_obj.get("text"), text) else _without_token_data(served_choice)
        )
    return choice


def _choice_with_commentary(choice: object, commentary: str | None) -> object:
    choice_obj: Final = _as_json_object(choice)
    message: Final = _as_json_object(choice_obj.get("message")) if choice_obj is not None else None
    fields: Final = _as_json_object(message.get("provider_specific_fields")) if message is not None else None
    if choice_obj is None or message is None or fields is None:
        return choice
    if commentary is None or fields.get("commentary") == commentary:
        return choice
    served_fields: Final = {key: value for key, value in fields.items() if key != "commentary_annotations"}
    return {
        **choice_obj,
        "message": {**message, "provider_specific_fields": {**served_fields, "commentary": commentary}},
    }
