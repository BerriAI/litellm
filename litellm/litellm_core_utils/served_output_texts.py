"""Assistant output the caller received, per chat choice or Responses output item, so the logging payload stores
the response a post-call guardrail rewrote rather than the provider response the proxy assembled before it ran."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import chain
from types import MappingProxyType
from typing import Annotated, Final, Literal, NamedTuple, TypeAlias, TypeVar

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.responses.litellm_completion_transformation.reasoning_items import minted_thinking_blocks
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import (
    ResponseCompletedEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponsesAPIResponse,
)
from litellm.types.utils import EmbeddingResponse, ModelResponse, ModelResponseStream, TextCompletionResponse

SERVED_OUTPUT_TEXTS_KEY: Final = "served_output_texts"

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON_LIST: Final = TypeAdapter(list[object])
_OUTPUT_ITEMS: Final = TypeAdapter(tuple[object, ...])
_Response = TypeVar("_Response")


class ServedChoiceText(NamedTuple):
    content: str | None
    refusal: str | None = None


ServedTexts = tuple[ServedChoiceText, ...]
_TEXTS: Final = TypeAdapter(ServedTexts)


@dataclass(frozen=True, slots=True)
class ServedResponsesOutput:
    items: tuple[object, ...]


ServedOutput: TypeAlias = ServedTexts | ServedResponsesOutput
_RESPONSES_TERMINAL_EVENTS: Final = (ResponseCompletedEvent, ResponseIncompleteEvent, ResponseFailedEvent)
_OUTPUT_ITEM_IDENTITY: Final = ("type", "id")


class _TextBlock(LiteLLMBaseModel):
    type: str
    text: str | None = None


class _AnthropicMessage(LiteLLMBaseModel):
    type: Literal["message"]
    content: list[_TextBlock]


class _ResponsesContentPart(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    text: str | None = None
    refusal: str | None = None


class _ResponsesMessage(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["message"]
    content: tuple[_ResponsesContentPart, ...] = ()


class _ResponsesResponse(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    object: Literal["response"]
    output: tuple[object, ...]


class _ResponsesFunctionCall(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["function_call"]
    call_id: str
    arguments: str


class _ResponsesCustomToolCall(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["custom_tool_call"]
    call_id: str
    input: str


_ServedCallItem: TypeAlias = _ResponsesFunctionCall | _ResponsesCustomToolCall
_SERVED_CALL_ITEM: Final = TypeAdapter[_ServedCallItem](Annotated[_ServedCallItem, Field(discriminator="type")])


class _ServedCall(NamedTuple):
    arguments: str
    is_custom_input: bool


class _ServedMessageParts(NamedTuple):
    arguments: Mapping[str, _ServedCall]
    thinking_by_signature: Mapping[str, str]


class _ThinkingRewrite(NamedTuple):
    block: object
    logged: str
    served: str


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


def _carries_text(served: ServedChoiceText) -> bool:
    return served.content is not None or served.refusal is not None


def _payload_texts(payload: object) -> ServedChoiceText:
    return ServedChoiceText(
        _text_or_none(attribute_or_none(payload, "content")), _text_or_none(attribute_or_none(payload, "refusal"))
    )


def _served_or_none(texts: ServedTexts) -> ServedTexts | None:
    return texts if any(_carries_text(text) for text in texts) else None


def _chat_texts(response: ModelResponse) -> ServedTexts | None:
    return _served_or_none(tuple(_payload_texts(choice.message) for choice in response.choices))


def _anthropic_message_text(response: dict[str, object]) -> str | None:
    try:
        message: Final = _AnthropicMessage.model_validate(response)
    except ValidationError:
        return None
    return _joined_block_texts(message.content, text_type="text")


def _responses_api_output(response: Mapping[str, object]) -> ServedResponsesOutput | None:
    try:
        return ServedResponsesOutput(_ResponsesResponse.model_validate(response).output)
    except ValidationError:
        return None


def _message_parts(item: object) -> tuple[_ResponsesContentPart, ...]:
    try:
        return _ResponsesMessage.model_validate(_as_json_object(item)).content
    except ValidationError:
        return ()


def _responses_chat_texts(served: ServedResponsesOutput) -> ServedTexts | None:
    parts: Final = tuple(chain.from_iterable(_message_parts(item) for item in served.items))
    return _served_or_none(
        (
            ServedChoiceText(
                _joined_text(tuple(part.text for part in parts if part.type == "output_text")),
                _joined_text(tuple(part.refusal for part in parts if part.type == "refusal")),
            ),
        )
    )


def _chat_dict_texts(response: dict[str, object]) -> ServedTexts | None:
    try:
        _ChatChoices.model_validate(response)
        return _chat_texts(ModelResponse(**response))
    except (ValidationError, TypeError, ValueError):
        return None


def served_output_texts(response: object) -> ServedOutput | None:
    if isinstance(response, ModelResponse):
        return _chat_texts(response)
    if isinstance(response, ResponsesAPIResponse):
        return ServedResponsesOutput(_output_items(response))
    if isinstance(response, EmbeddingResponse):
        return None
    mapping: Final = _as_json_object(response)
    if mapping is None:
        return None
    chat_texts: Final = _chat_dict_texts(mapping)
    if chat_texts is not None:
        return chat_texts
    anthropic_text: Final = _anthropic_message_text(mapping)
    if anthropic_text is not None:
        return (ServedChoiceText(anthropic_text),)
    return _responses_api_output(mapping)


def _output_items(response: object) -> tuple[object, ...]:
    try:
        return _OUTPUT_ITEMS.validate_python(attribute_or_none(response, "output"))
    except ValidationError:
        return ()


def _responses_stream_output(chunks: Sequence[object]) -> ServedResponsesOutput | None:
    terminal: Final = next((chunk for chunk in reversed(chunks) if isinstance(chunk, _RESPONSES_TERMINAL_EVENTS)), None)
    return ServedResponsesOutput(_output_items(terminal.response)) if terminal is not None else None


def served_stream_output_texts(chunks: Sequence[object]) -> ServedOutput | None:
    chat_chunks: Final = tuple(chunk for chunk in chunks if isinstance(chunk, ModelResponseStream))
    if chunks and len(chat_chunks) == len(chunks):
        return _indexed_texts_by_choice(tuple(chain.from_iterable(_chat_chunk_texts(chunk) for chunk in chat_chunks)))
    if chunks and all(isinstance(chunk, TextCompletionResponse) for chunk in chunks):
        return _indexed_texts_by_choice(
            tuple(chain.from_iterable(_text_completion_chunk_texts(chunk) for chunk in chunks))
        )
    responses_output: Final = _responses_stream_output(chunks)
    if responses_output is not None:
        return responses_output
    from litellm.llms.anthropic.messages.stream_assembly import (
        assemble_anthropic_sse_stream,
        is_anthropic_sse_stream,
    )

    if not is_anthropic_sse_stream(chunks):
        return None
    assembled: Final = assemble_anthropic_sse_stream(chunks)
    return _chat_texts(assembled) if assembled is not None else None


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


def record_served_output_texts(model_call_details: dict[str, object], texts: ServedOutput | None) -> None:
    if texts is None:
        return
    model_call_details[SERVED_OUTPUT_TEXTS_KEY] = texts  # rebind-ok: model_call_details is the shared kwargs bag


def _corresponds(logged_item: object, served_item: object) -> bool:
    logged: Final = _as_json_object(logged_item)
    served: Final = _as_json_object(served_item)
    return (
        logged is not None
        and served is not None
        and all(logged.get(key) == served.get(key) for key in _OUTPUT_ITEM_IDENTITY)
    )


def _item_id(item: object) -> str | None:
    fields: Final = _as_json_object(item)
    item_id: Final = fields.get("id") if fields is not None else None
    return item_id if isinstance(item_id, str) else None


def _field(source: object, name: str) -> object:
    if isinstance(source, BaseModel):
        return attribute_or_none(source, name)
    fields: Final = _as_json_object(source)
    return fields.get(name) if fields is not None else None


def _with_field(source: object, name: str, value: object) -> object:
    if isinstance(source, BaseModel):
        return source.model_copy(update={name: value})
    fields: Final = _as_json_object(source)
    return source if fields is None else {**fields, name: value}


def _without_logprobs(item: object) -> object:
    try:
        parts: Final = _JSON_LIST.validate_python(_field(item, "content"))
    except ValidationError:
        return item
    cleared: Final = [_with_field(part, "logprobs", []) if _field(part, "logprobs") else part for part in parts]
    return (
        item
        if all(new is old for new, old in zip(cleared, parts, strict=True))
        else _with_field(item, "content", cleared)
    )


def _served_counterpart(
    logged_item: object, index: int, served: ServedResponsesOutput, served_by_id: Mapping[str, object]
) -> object:
    item_id: Final = _item_id(logged_item)
    by_position: Final = served.items[index] if index < len(served.items) else None
    candidate: Final = served_by_id.get(item_id) if item_id is not None else by_position
    if candidate is None or not _corresponds(logged_item, candidate):
        return logged_item
    return logged_item if _as_json_object(candidate) == _as_json_object(logged_item) else _without_logprobs(candidate)


def _served_output_items(logged_items: Sequence[object], served: ServedResponsesOutput) -> tuple[object, ...]:
    ids: Final = tuple(_item_id(item) for item in served.items)
    served_by_id: Final = MappingProxyType(
        {item_id: item for item_id, item in zip(ids, served.items, strict=True) if item_id is not None}
    )
    return tuple(_served_counterpart(item, index, served, served_by_id) for index, item in enumerate(logged_items))


def _overlaid_output(logged: Mapping[str, object], served: ServedResponsesOutput) -> Mapping[str, object] | None:
    try:
        output: Final = _JSON_LIST.validate_python(logged.get("output"))
    except ValidationError:
        return _overlaid_chat_log(logged, served)
    return {"output": [_as_json_object(item) or item for item in _served_output_items(output, served)]}


def _overlaid_chat_log(logged: Mapping[str, object], served: ServedResponsesOutput) -> Mapping[str, object] | None:
    chat_texts: Final = _responses_chat_texts(served)
    with_texts: Final = _overlaid_choices(logged, chat_texts) if chat_texts is not None else None
    choices: Final = (with_texts or logged).get("choices")
    with_parts: Final = _choices_with_served_parts(choices, _served_message_parts(served))
    return {"choices": with_parts} if with_parts is not None else with_texts


def _served_message_parts(served: ServedResponsesOutput) -> _ServedMessageParts:
    calls: Final = tuple(_served_call_or_none(item) for item in served.items)
    return _ServedMessageParts(
        arguments=MappingProxyType(dict(call for call in calls if call is not None)),
        thinking_by_signature=_served_thinking_by_signature(served),
    )


def _served_thinking_by_signature(served: ServedResponsesOutput) -> Mapping[str, str]:
    reasoning_items: Final = (item for item in served.items if _field(item, "type") == "reasoning")
    blocks: Final = chain.from_iterable(
        minted_thinking_blocks(_field(item, "encrypted_content")) for item in reasoning_items
    )
    return MappingProxyType(
        {
            signature: text
            for signature, text in ((block.get("signature"), block.get("thinking")) for block in blocks)
            if isinstance(signature, str) and isinstance(text, str)
        }
    )


def _served_call_or_none(item: object) -> tuple[str, _ServedCall] | None:
    try:
        call: Final = _SERVED_CALL_ITEM.validate_python(_as_json_object(item))
    except ValidationError:
        return None
    match call:
        case _ResponsesFunctionCall():
            return call.call_id, _ServedCall(call.arguments, is_custom_input=False)
        case _ResponsesCustomToolCall():
            return call.call_id, _ServedCall(call.input, is_custom_input=True)


def _choices_with_served_parts(choices: object, parts: _ServedMessageParts) -> list[object] | None:
    if not parts.arguments and not parts.thinking_by_signature:
        return None
    try:
        logged_choices: Final = _JSON_LIST.validate_python(choices)
    except ValidationError:
        return None
    served_choices: Final = [_choice_with_served_parts(choice, parts) for choice in logged_choices]
    return None if served_choices == logged_choices else served_choices


def _choice_with_served_parts(choice: object, parts: _ServedMessageParts) -> object:
    choice_obj: Final = _as_json_object(choice)
    message: Final = _as_json_object(choice_obj.get("message")) if choice_obj is not None else None
    if choice_obj is None or message is None:
        return choice
    served_message: Final = _message_with_served_thinking(
        _message_with_served_arguments(message, parts.arguments), parts.thinking_by_signature
    )
    return choice if served_message == message else {**choice_obj, "message": served_message}


def _message_with_served_arguments(
    message: Mapping[str, object], arguments: Mapping[str, _ServedCall]
) -> Mapping[str, object]:
    try:
        tool_calls: Final = _JSON_LIST.validate_python(message.get("tool_calls"))
    except ValidationError:
        return message
    served_calls: Final = [_tool_call_with_served_arguments(call, arguments) for call in tool_calls]
    return message if served_calls == tool_calls else {**message, "tool_calls": served_calls}


def _message_with_served_thinking(
    message: Mapping[str, object], thinking_by_signature: Mapping[str, str]
) -> Mapping[str, object]:
    try:
        blocks: Final = _JSON_LIST.validate_python(message.get("thinking_blocks"))
    except ValidationError:
        return message
    rewrites: Final = tuple(_thinking_rewrite(block, thinking_by_signature) for block in blocks)
    changed: Final = tuple(rewrite for rewrite in rewrites if rewrite is not None)
    if not changed:
        return message
    served_blocks: Final = [
        rewrite.block if rewrite is not None else block for block, rewrite in zip(blocks, rewrites, strict=True)
    ]
    reasoning: Final = message.get("reasoning_content")
    return {
        **message,
        "thinking_blocks": served_blocks,
        **({"reasoning_content": _served_reasoning(reasoning, changed)} if isinstance(reasoning, str) else {}),
    }


def _thinking_rewrite(block: object, thinking_by_signature: Mapping[str, str]) -> _ThinkingRewrite | None:
    fields: Final = _as_json_object(block)
    if fields is None:
        return None
    signature: Final = fields.get("signature")
    logged: Final = fields.get("thinking")
    served: Final = thinking_by_signature.get(signature) if isinstance(signature, str) else None
    if not isinstance(logged, str) or served is None or served == logged:
        return None
    return _ThinkingRewrite({**fields, "thinking": served}, logged, served)


def _served_reasoning(reasoning: str, rewrites: Sequence[_ThinkingRewrite]) -> str:
    return reduce(lambda text, rewrite: text.replace(rewrite.logged, rewrite.served), rewrites, reasoning)


def _tool_call_with_served_arguments(tool_call: object, arguments: Mapping[str, _ServedCall]) -> object:
    call: Final = _as_json_object(tool_call)
    function: Final = _as_json_object(call.get("function")) if call is not None else None
    call_id: Final = call.get("id") if call is not None else None
    served: Final = arguments.get(call_id) if isinstance(call_id, str) else None
    if call is None or function is None or served is None:
        return tool_call
    logged_arguments: Final = function.get("arguments")
    served_arguments: Final = (
        _custom_tool_arguments(logged_arguments, served.arguments) if served.is_custom_input else served.arguments
    )
    if logged_arguments == served_arguments:
        return tool_call
    return {**call, "function": {**function, "arguments": served_arguments}}


def _custom_tool_arguments(logged_arguments: object, served_input: str) -> str:
    """The chat bridge sends a custom tool as a function whose arguments wrap its input in ``content``, and serves the
    unwrapped input, so the served input goes back inside the same wrapper."""
    if not isinstance(logged_arguments, str):
        return served_input
    try:
        wrapped: Final = _JSON_OBJECT.validate_json(logged_arguments)
    except ValidationError:
        return served_input
    logged_input: Final = wrapped.get("content")
    if not isinstance(logged_input, str):
        return served_input
    if logged_input == served_input:
        return logged_arguments
    return json.dumps({**wrapped, "content": served_input}, ensure_ascii=False)


def _overlaid_choices(logged: Mapping[str, object], served_texts: object) -> Mapping[str, object] | None:
    try:
        texts: Final = _TEXTS.validate_python(served_texts)
        choices: Final = _JSON_LIST.validate_python(logged.get("choices"))
    except ValidationError:
        return None
    return {
        "choices": [
            _choice_with_text(choice, texts[index]) if index < len(texts) else choice
            for index, choice in enumerate(choices)
        ]
    }


def overlay_served_output_texts(
    response_obj: dict[str, object] | str | list[object] | None, served_texts: object
) -> dict[str, object] | str | list[object] | None:
    if not isinstance(response_obj, dict):
        return response_obj
    logged: Final = _as_json_object(response_obj)
    if logged is None:
        return response_obj
    overlaid: Final = (
        _overlaid_output(logged, served_texts)
        if isinstance(served_texts, ServedResponsesOutput)
        else _overlaid_choices(logged, served_texts)
    )
    return response_obj if overlaid is None else {**logged, **overlaid}


def _with_served_responses_output(
    response: ResponsesAPIResponse, served_output: ServedResponsesOutput
) -> ResponsesAPIResponse:
    logged_items: Final = _output_items(response)
    output: Final = _served_output_items(logged_items, served_output)
    if all(served is logged for served, logged in zip(output, logged_items, strict=True)):
        return response
    return response.model_copy(update={"output": list(output)})


def with_served_output_texts(response: _Response, served_texts: object) -> _Response:
    if isinstance(response, _RESPONSES_TERMINAL_EVENTS) and isinstance(served_texts, ServedResponsesOutput):
        served_reply: Final = _with_served_responses_output(response.response, served_texts)
        return response if served_reply is response.response else response.model_copy(update={"response": served_reply})
    if isinstance(response, ResponsesAPIResponse) and isinstance(served_texts, ServedResponsesOutput):
        return _with_served_responses_output(response, served_texts)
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


def _choice_with_message_texts(
    choice: object, choice_obj: Mapping[str, object], message: Mapping[str, object], served: ServedChoiceText
) -> object:
    changed: Final = _changed_message_texts(message, served)
    if not changed:
        return choice
    served_message: Final = {**message, **changed}
    if all(keeps_original_output(message.get(field), text) for field, text in changed.items()):
        return {**choice_obj, "message": served_message}
    return _without_token_data({**choice_obj, "message": _without_token_data(served_message)})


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
