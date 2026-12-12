"""Assistant text and refusal the caller received, per choice, so the logging payload stores the response a
post-call guardrail rewrote rather than the provider response the proxy assembled before it ran."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.utils import Message, ModelResponse, ModelResponseStream, StreamingChoices, TextCompletionResponse

SERVED_OUTPUT_TEXTS_KEY: Final = "served_output_texts"

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON_LIST: Final = TypeAdapter(list[object])


class ServedRefusal(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    content: str | None
    refusal: str


ServedText: TypeAlias = str | ServedRefusal | None
ServedTexts: TypeAlias = tuple[ServedText, ...]

_TEXTS: Final = TypeAdapter(ServedTexts)


@dataclass(frozen=True, slots=True)
class _ChoiceDelta:
    index: int
    content: str | None
    refusal: str | None = None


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


def _served_message_text(message: Message) -> ServedText:
    content: Final = message.content if isinstance(message.content, str) else None
    refusal: Final[object] = getattr(message, "refusal", None)
    return ServedRefusal(content=content, refusal=refusal) if isinstance(refusal, str) else content


def _chat_texts(response: ModelResponse) -> ServedTexts | None:
    texts: Final = tuple(_served_message_text(choice.message) for choice in response.choices)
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


def _chat_dict_texts(response: dict[str, object]) -> ServedTexts | None:
    try:
        _ChatChoices.model_validate(response)
        return _chat_texts(ModelResponse(**response))
    except (ValidationError, TypeError, ValueError):
        return None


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


def served_stream_output_texts(chunks: Sequence[object]) -> ServedTexts | None:
    chat_chunks: Final = tuple(chunk for chunk in chunks if isinstance(chunk, ModelResponseStream))
    if chunks and len(chat_chunks) == len(chunks):
        return _served_texts_by_choice(tuple(chain.from_iterable(_chat_chunk_deltas(chunk) for chunk in chat_chunks)))
    if chunks and all(isinstance(chunk, TextCompletionResponse) for chunk in chunks):
        return _served_texts_by_choice(
            tuple(chain.from_iterable(_text_completion_chunk_deltas(chunk) for chunk in chunks))
        )
    from litellm.llms.anthropic.messages.stream_assembly import (
        assemble_anthropic_sse_stream,
        is_anthropic_sse_stream,
    )

    if not is_anthropic_sse_stream(chunks):
        return None
    assembled: Final = assemble_anthropic_sse_stream(chunks)
    return _chat_texts(assembled) if assembled is not None else None


def _streaming_choice_delta(choice: StreamingChoices) -> _ChoiceDelta:
    content: Final = choice.delta.content
    refusal: Final[object] = getattr(choice.delta, "refusal", None)
    return _ChoiceDelta(
        index=choice.index or 0,
        content=content if isinstance(content, str) else None,
        refusal=refusal if isinstance(refusal, str) else None,
    )


def _chat_chunk_deltas(chunk: ModelResponseStream) -> tuple[_ChoiceDelta, ...]:
    return tuple(_streaming_choice_delta(choice) for choice in chunk.choices)


def _text_completion_chunk_deltas(chunk: object) -> tuple[_ChoiceDelta, ...]:
    parsed: Final = _TextCompletionChunk.model_validate(_as_json_object(chunk))
    return tuple(_ChoiceDelta(index=choice.index or 0, content=choice.text) for choice in parsed.choices)


def _joined(texts: Iterable[str | None]) -> str | None:
    present: Final = tuple(text for text in texts if text is not None)
    return "".join(present) if present else None


def _served_choice_text(deltas: Sequence[_ChoiceDelta], index: int) -> ServedText:
    choice_deltas: Final = tuple(delta for delta in deltas if delta.index == index)
    content: Final = _joined(delta.content for delta in choice_deltas)
    refusal: Final = _joined(delta.refusal for delta in choice_deltas)
    return ServedRefusal(content=content, refusal=refusal) if refusal else content


def _served_texts_by_choice(deltas: Sequence[_ChoiceDelta]) -> ServedTexts | None:
    choice_count: Final = max((delta.index + 1 for delta in deltas), default=0)
    texts: Final = tuple(_served_choice_text(deltas, index) for index in range(choice_count))
    return texts if any(text is not None for text in texts) else None


def record_served_output_texts(model_call_details: dict[str, object], texts: ServedTexts | None) -> None:
    if texts is None:
        return
    model_call_details[SERVED_OUTPUT_TEXTS_KEY] = texts  # rebind-ok: model_call_details is the shared kwargs bag


def overlay_served_output_texts(
    response_obj: dict[str, object] | str | list[object] | None, served_texts: object
) -> dict[str, object] | str | list[object] | None:
    if not isinstance(response_obj, dict):
        return response_obj
    logged: Final = _as_json_object(response_obj)
    if logged is None:
        return response_obj
    try:
        texts: Final = _TEXTS.validate_python(served_texts)
        choices: Final = _JSON_LIST.validate_python(logged.get("choices"))
    except ValidationError:
        return response_obj
    return {
        **logged,
        "choices": [
            _choice_with_served(choice, texts[index]) if index < len(texts) else choice
            for index, choice in enumerate(choices)
        ],
    }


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


def _choice_with_served(choice: object, served: ServedText) -> object:
    match served:
        case ServedRefusal(content=content, refusal=refusal):
            return _choice_with_text(_choice_with_text(choice, content), refusal, field="refusal")
        case _:
            return _choice_with_text(choice, served)


def _choice_with_text(choice: object, text: str | None, field: Literal["content", "refusal"] = "content") -> object:
    choice_obj: Final = _as_json_object(choice)
    if choice_obj is None or text is None:
        return choice
    message: Final = _as_json_object(choice_obj.get("message"))
    if message is not None:
        if message.get(field) == text:
            return choice
        served_message: Final = {**message, field: text}
        if keeps_original_output(message.get(field), text):
            return {**choice_obj, "message": served_message}
        return _without_token_data({**choice_obj, "message": _without_token_data(served_message)})
    if field == "content" and isinstance(choice_obj.get("text"), str):
        if choice_obj.get("text") == text:
            return choice
        served_choice: Final = {**choice_obj, "text": text}
        return (
            served_choice if keeps_original_output(choice_obj.get("text"), text) else _without_token_data(served_choice)
        )
    return choice
