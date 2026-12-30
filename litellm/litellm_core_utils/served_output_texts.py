"""Assistant text and, on a chat stream, the tool calls and finish reason the caller received, per choice, so the
logging payload stores the response a post-call guardrail rewrote rather than the provider response the proxy
assembled before it ran."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from functools import partial
from itertools import accumulate, chain, repeat, takewhile
from typing import Final, Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.utils import (
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    EmbeddingResponse,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    TextCompletionResponse,
)

SERVED_OUTPUT_TEXTS_KEY: Final = "served_output_texts"

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON_LIST: Final = TypeAdapter(list[object])
_JSON_DECODER: Final = json.JSONDecoder()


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
    indexed_texts: Final = tuple(chain.from_iterable(_chat_chunk_texts(chunk) for chunk in chunks))
    choice_count: Final = max((index + 1 for index, _ in indexed_texts), default=0)
    streamed: Final = tuple(chain.from_iterable(chunk.choices for chunk in chunks))
    return _served_or_none(
        tuple(
            _with_served_tool_calls(_joined_choice_text(indexed_texts, index), _choices_at(streamed, index))
            for index in range(choice_count)
        )
    )


def _choices_at(streamed: Sequence[StreamingChoices], index: int) -> tuple[StreamingChoices, ...]:
    return tuple(choice for choice in streamed if (choice.index or 0) == index)


def _with_served_tool_calls(served: ServedChoiceText, choices: Sequence[StreamingChoices]) -> ServedChoiceText:
    from litellm.litellm_core_utils.streaming_chunk_builder_utils import (  # noqa: PLC0415  # import cycle
        combined_stream_tool_calls,
    )

    return served._replace(
        tool_calls=tuple(_served_call(call) for call in combined_stream_tool_calls(choices)),
        finish_reason=next(
            (choice.finish_reason for choice in reversed(choices) if choice.finish_reason is not None), None
        ),
    )


def _served_call(call: ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall) -> Mapping[str, object]:
    if not isinstance(call, ChatCompletionMessageToolCall):
        return call.model_dump()
    arguments: Final = _last_json_value(call.function.arguments)
    if arguments == call.function.arguments:
        return call.model_dump()
    return call.model_copy(update={"function": call.function.model_copy(update={"arguments": arguments})}).model_dump()


def _last_json_value(arguments: str) -> str:
    """A guardrail that replays a streamed MCP auto-run as one chunk joins every round's arguments for a call index, so
    when the arguments are several JSON values back to back, this call's are the last one."""
    ends: Final = tuple(
        takewhile(_is_position, accumulate(repeat(None), partial(_next_json_value_end, arguments), initial=0))
    )
    if len(ends) < 3 or arguments[ends[-1] :].strip():
        return arguments
    return arguments[ends[-2] : ends[-1]].strip()


def _is_position(position: int | None) -> bool:
    return position is not None


def _next_json_value_end(text: str, position: int | None, _: None) -> int | None:
    if position is None:
        return None
    rest: Final = text[position:]
    start: Final = position + len(rest) - len(rest.lstrip())
    if start >= len(text):
        return None
    try:
        return _JSON_DECODER.raw_decode(text, start)[1]
    except ValueError:
        return None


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


def _served_tool_calls(message: Mapping[str, object], served: ServedChoiceText) -> Mapping[str, object]:
    """The logged reply is the last model call, so only its call ids count: a streamed MCP auto-run also serves the
    calls of the rounds the proxy ran, and a call the client never received drops."""
    if served.tool_calls is None:
        return {}
    try:
        logged_calls: Final = _JSON_LIST.validate_python(message.get("tool_calls") or [])
    except ValidationError:
        return {}
    logged_by_id: Final = {_visible_call(call)[0]: _as_json_object(call) or {} for call in logged_calls}
    served_calls: Final = tuple(call for call in served.tool_calls if call.get("id") in logged_by_id)
    if tuple(map(_visible_call, logged_calls)) == tuple(map(_visible_call, served_calls)):
        return {}
    return {"tool_calls": [{**logged_by_id.get(call.get("id"), {}), **call} for call in served_calls] or None}


def _served_finish_reason(choice_obj: Mapping[str, object], served: ServedChoiceText) -> Mapping[str, object]:
    if served.finish_reason is None or choice_obj.get("finish_reason") == served.finish_reason:
        return {}
    return {"finish_reason": served.finish_reason}


def _choice_with_message_texts(
    choice: object, choice_obj: Mapping[str, object], message: Mapping[str, object], served: ServedChoiceText
) -> object:
    changed: Final = _changed_message_texts(message, served)
    served_calls: Final = _served_tool_calls(message, served)
    served_finish: Final[Mapping[str, object]] = _served_finish_reason(choice_obj, served) if served_calls else {}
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
