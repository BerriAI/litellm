"""Assistant text and, on a chat stream, the tool calls and finish reason the caller received, per choice, so the
logging payload stores the response a post-call guardrail rewrote rather than the provider response the proxy
assembled before it ran."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import chain
from typing import Final, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.utils import (
    Delta,
    EmbeddingResponse,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    TextCompletionResponse,
)

SERVED_OUTPUT_TEXTS_KEY: Final = "served_output_texts"

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON_LIST: Final = TypeAdapter(list[object])


class ServedChoiceText(NamedTuple):
    content: str | None
    refusal: str | None = None
    tool_calls: tuple[Mapping[str, object], ...] | None = None
    finish_reason: str | None = None


ServedTexts = tuple[ServedChoiceText, ...]
_TEXTS: Final = TypeAdapter(ServedTexts)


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


def _text_or_none(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _carries_output(served: ServedChoiceText) -> bool:
    return (
        served.content is not None
        or served.refusal is not None
        or bool(served.tool_calls)
        or served.finish_reason is not None
    )


def _payload_texts(payload: object) -> ServedChoiceText:
    return ServedChoiceText(
        _text_or_none(attribute_or_none(payload, "content")), _text_or_none(attribute_or_none(payload, "refusal"))
    )


def _served_or_none(texts: ServedTexts) -> ServedTexts | None:
    return texts if any(_carries_output(text) for text in texts) else None


def _chat_texts(response: ModelResponse) -> ServedTexts | None:
    return _served_or_none(tuple(_payload_texts(choice.message) for choice in response.choices))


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
    if isinstance(response, EmbeddingResponse):
        return None
    mapping: Final = _as_json_object(response)
    if mapping is None:
        return None
    chat_texts: Final = _chat_dict_texts(mapping)
    if chat_texts is not None:
        return chat_texts
    anthropic_text: Final = _anthropic_message_text(mapping)
    text: Final = anthropic_text if anthropic_text is not None else _responses_api_text(mapping)
    return (ServedChoiceText(text),) if text is not None else None


def served_stream_output_texts(chunks: Sequence[object]) -> ServedTexts | None:
    chat_chunks: Final = tuple(chunk for chunk in chunks if isinstance(chunk, ModelResponseStream))
    if chunks and len(chat_chunks) == len(chunks):
        return _chat_stream_texts(chat_chunks)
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


def _chat_stream_texts(chunks: Sequence[ModelResponseStream]) -> ServedTexts | None:
    from litellm.litellm_core_utils.streaming_chunk_builder_utils import (  # noqa: PLC0415  # import cycle
        combined_tool_calls_by_choice,
    )

    indexed_texts: Final = tuple(chain.from_iterable(_chat_chunk_texts(chunk) for chunk in chunks))
    choice_count: Final = max((index + 1 for index, _ in indexed_texts), default=0)
    return _served_or_none(
        tuple(
            _joined_choice_text(indexed_texts, index)._replace(
                tool_calls=tuple(
                    call.model_dump()
                    for call in combined_tool_calls_by_choice(_final_round(chunks, index)).get(index, ())
                ),
                finish_reason=_last_finish_reason(chunks, index),
            )
            for index in range(choice_count)
        )
    )


def _choice_deltas(chunk: ModelResponseStream, index: int) -> tuple[StreamingChoices, ...]:
    return tuple(choice for choice in chunk.choices if (choice.index or 0) == index)


def _delta_carries_output(delta: Delta) -> bool:
    texts: Final = _payload_texts(delta)
    return bool(texts.content or texts.refusal or delta.tool_calls)


def _carries_round_output(chunk: ModelResponseStream, index: int) -> bool:
    return any(_delta_carries_output(choice.delta) for choice in _choice_deltas(chunk, index))


def _finishes_round(chunk: ModelResponseStream, index: int) -> bool:
    return any(choice.finish_reason is not None for choice in _choice_deltas(chunk, index))


def _final_round(chunks: Sequence[ModelResponseStream], index: int) -> Sequence[ModelResponseStream]:
    """A proxy that runs a tool itself (MCP auto-execution) streams each model call as its own round ending in a
    finish reason, while the logged reply holds only the last call, so tool calls come from the last round alone."""
    last_output: Final = max(
        (position for position, chunk in enumerate(chunks) if _carries_round_output(chunk, index)), default=-1
    )
    start: Final = max(
        (
            position + 1
            for position, chunk in enumerate(chunks)
            if position < last_output and _finishes_round(chunk, index)
        ),
        default=0,
    )
    return chunks[start:]


def _last_finish_reason(chunks: Sequence[ModelResponseStream], index: int) -> str | None:
    reasons: Final = tuple(
        choice.finish_reason
        for choice in chain.from_iterable(_choice_deltas(chunk, index) for chunk in chunks)
        if choice.finish_reason is not None
    )
    return reasons[-1] if reasons else None


def _chat_chunk_texts(chunk: ModelResponseStream) -> tuple[tuple[int, ServedChoiceText], ...]:
    return tuple((choice.index or 0, _payload_texts(choice.delta)) for choice in chunk.choices)


def _text_completion_chunk_texts(chunk: object) -> tuple[tuple[int, ServedChoiceText], ...]:
    parsed: Final = _TextCompletionChunk.model_validate(_as_json_object(chunk))
    return tuple((choice.index or 0, ServedChoiceText(choice.text)) for choice in parsed.choices)


def _joined_text(parts: Sequence[str | None]) -> str | None:
    texts: Final = tuple(part for part in parts if part is not None)
    return "".join(texts) if texts else None


def _joined_choice_text(indexed_texts: Sequence[tuple[int, ServedChoiceText]], index: int) -> ServedChoiceText:
    pieces: Final = tuple(text for text_index, text in indexed_texts if text_index == index)
    return ServedChoiceText(
        _joined_text(tuple(piece.content for piece in pieces)), _joined_text(tuple(piece.refusal for piece in pieces))
    )


def _indexed_texts_by_choice(indexed_texts: Sequence[tuple[int, ServedChoiceText]]) -> ServedTexts | None:
    choice_count: Final = max((index + 1 for index, _ in indexed_texts), default=0)
    return _served_or_none(tuple(_joined_choice_text(indexed_texts, index) for index in range(choice_count)))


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
            _choice_with_text(choice, texts[index]) if index < len(texts) else choice
            for index, choice in enumerate(choices)
        ],
    }


def with_served_output_texts(response: object, served_texts: object) -> object:
    if served_texts is None or not isinstance(response, ModelResponse):
        return response
    logged: Final = _as_json_object(response)
    served: Final = overlay_served_output_texts(logged, served_texts)
    if not isinstance(served, dict) or served == logged:
        return response
    return response.model_copy(
        update={"choices": ModelResponse(choices=_JSON_LIST.validate_python(served["choices"])).choices}
    )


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


def _changed_message_texts(message: Mapping[str, object], served: ServedChoiceText) -> Mapping[str, str]:
    served_refusal: Final = served.refusal if message.get("refusal") is not None else None
    return {
        field: text
        for field, text in (("content", served.content), ("refusal", served_refusal))
        if text is not None and (message.get(field) or "") != text
    }


def _visible_call(call: object) -> tuple[object, ...]:
    fields: Final = _as_json_object(call) or {}
    function: Final = _as_json_object(fields.get("function")) or {}
    custom: Final = _as_json_object(fields.get("custom")) or {}
    return (fields.get("id"), function.get("name"), function.get("arguments"), custom.get("name"), custom.get("input"))


def _served_tool_calls(
    message: Mapping[str, object], served_calls: tuple[Mapping[str, object], ...] | None
) -> Mapping[str, object]:
    if served_calls is None:
        return {}
    try:
        logged_calls: Final = _JSON_LIST.validate_python(message.get("tool_calls") or [])
    except ValidationError:
        return {}
    if tuple(map(_visible_call, logged_calls)) == tuple(map(_visible_call, served_calls)):
        return {}
    logged_by_id: Final = {_visible_call(call)[0]: _as_json_object(call) or {} for call in logged_calls}
    return {"tool_calls": [{**logged_by_id.get(call.get("id"), {}), **call} for call in served_calls] or None}


def _served_finish_reason(choice_obj: Mapping[str, object], served: ServedChoiceText) -> Mapping[str, object]:
    if served.finish_reason is None or choice_obj.get("finish_reason") == served.finish_reason:
        return {}
    return {"finish_reason": served.finish_reason}


def _choice_with_message_texts(
    choice: object, choice_obj: Mapping[str, object], message: Mapping[str, object], served: ServedChoiceText
) -> object:
    changed: Final = _changed_message_texts(message, served)
    served_calls: Final = _served_tool_calls(message, served.tool_calls)
    served_finish: Final = _served_finish_reason(choice_obj, served)
    if not changed and not served_calls and not served_finish:
        return choice
    served_choice: Final = {**choice_obj, **served_finish}
    served_message: Final = {**message, **served_calls, **changed}
    if not served_calls and all(keeps_original_output(message.get(field), text) for field, text in changed.items()):
        return {**served_choice, "message": served_message}
    return _without_token_data({**served_choice, "message": _without_token_data(served_message)})


def _choice_with_text(choice: object, served: ServedChoiceText) -> object:
    choice_obj: Final = _as_json_object(choice)
    if choice_obj is None:
        return choice
    message: Final = _as_json_object(choice_obj.get("message"))
    if message is not None:
        return _choice_with_message_texts(choice, choice_obj, message, served)
    text: Final = served.content
    if text is not None and isinstance(choice_obj.get("text"), str):
        if choice_obj.get("text") == text:
            return choice
        served_choice: Final = {**choice_obj, "text": text}
        return (
            served_choice if keeps_original_output(choice_obj.get("text"), text) else _without_token_data(served_choice)
        )
    return choice
