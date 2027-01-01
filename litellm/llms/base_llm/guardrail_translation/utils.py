from __future__ import annotations

import copy
import json
import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain
from types import MappingProxyType
from typing import (
    Final,
    Literal,
    TypeAlias,
    TypeVar,
    cast,  # noqa: TID251  # a rebuilt chat row has no typed constructor across roles
)

from openai.types.responses import ResponseFunctionToolCall, ResponseFunctionWebSearch
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.llms.custom_httpx.sse_lines import split_sse_lines
from litellm.types.llms.anthropic import ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicUsage
from litellm.types.llms.gemini import GEMINI_SEARCH_TOOL_ID_PREFIX
from litellm.types.llms.openai import AllMessageValues, ResponseAPIUsage
from litellm.types.responses.main import (
    GenericResponseOutputItem,
    OutputText,
    hosted_web_tool_call,
    web_search_call_tool_id,
    with_hosted_web_tool_arguments,
)
from litellm.types.utils import ChatCompletionMessageToolCall, Function

_DECODED_JSON: Final = TypeAdapter(object)
_SCANNED_HOSTED_SEARCH_TOOL_ID_PREFIXES: Final = (ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX, GEMINI_SEARCH_TOOL_ID_PREFIX)


def _dict_or_none(value: object) -> Mapping[object, object] | None:
    return value if isinstance(value, dict) else None


def _list_or_none(value: object) -> Sequence[object] | None:
    return value if isinstance(value, list) else None


def _mapping_or_none(value: object) -> Mapping[object, object] | None:
    return value if isinstance(value, Mapping) else None


def _anthropic_stream_chunk_events(item: object) -> list[dict]:
    if isinstance(item, dict):
        return [item]
    if isinstance(item, bytes):
        chunk = item.decode("utf-8", errors="replace")
    elif isinstance(item, str):
        chunk = item
    else:
        return []

    events: Final[list[dict]] = []
    for block in chunk.split("\n\n"):
        for line in split_sse_lines(block):
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            payload = stripped[len("data:") :].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                parsed = _DECODED_JSON.validate_python(json.loads(payload))
            except (ValueError, RecursionError):
                continue
            if isinstance(parsed, dict):
                events.append(parsed)
    return events


def _usage_from_anthropic_stream_chunks(original_response: Sequence[object]) -> AnthropicUsage | None:
    input_tokens = 0
    output_tokens = 0
    found_usage = False

    for item in original_response:
        for event in _anthropic_stream_chunk_events(item):
            event_type = event.get("type")
            if event_type == "message_start":
                message = event.get("message") or {}
                usage_obj = message.get("usage") or {}
            elif event_type == "message_delta":
                usage_obj = event.get("usage") or {}
            else:
                usage_obj = {}
            if not isinstance(usage_obj, dict):
                continue
            if usage_obj.get("input_tokens") is not None:
                input_tokens = int(usage_obj.get("input_tokens") or 0)
                found_usage = True
            if usage_obj.get("output_tokens") is not None:
                output_tokens = int(usage_obj.get("output_tokens") or 0)
                found_usage = True

    if not found_usage:
        return None
    return AnthropicUsage(input_tokens=input_tokens, output_tokens=output_tokens)


def _blocked_usage_obj(original_response: object) -> object:
    fields: Final = _dict_or_none(original_response)
    if fields is not None:
        return fields.get("usage")
    if original_response is not None and not isinstance(original_response, list):
        return getattr(original_response, "usage", None)
    return None


def _usage_tokens(usage_obj: object, key: str, fallback_key: str) -> int:
    if isinstance(usage_obj, dict):
        return int(usage_obj.get(key, usage_obj.get(fallback_key, 0)) or 0)
    return int(getattr(usage_obj, key, getattr(usage_obj, fallback_key, 0)) or 0)


def blocked_response_usage(original_response: object) -> AnthropicUsage:
    """
    Token usage for a synthetic guardrail-blocked response.

    A post-call block replaces the LLM's response with the violation message,
    but the upstream call already consumed tokens -- report that real usage
    (carried on ``ModifyResponseException.original_response``) rather than
    discarding it. Pre-call blocks never invoked the LLM (no original_response),
    so usage is zero.
    """
    chunks: Final = _list_or_none(original_response)
    if chunks is not None:
        stream_usage: Final = _usage_from_anthropic_stream_chunks(chunks)
        if stream_usage is not None:
            return stream_usage

    usage_obj: Final = _blocked_usage_obj(original_response)
    return AnthropicUsage(
        input_tokens=_usage_tokens(usage_obj, "input_tokens", "prompt_tokens"),
        output_tokens=_usage_tokens(usage_obj, "output_tokens", "completion_tokens"),
    )


def blocked_responses_api_usage(original_response: object) -> ResponseAPIUsage:
    """
    Token usage for a synthetic guardrail-blocked /v1/responses reply.

    Same contract as ``blocked_response_usage`` in Responses API shape: a
    native ``ResponsesAPIResponse`` usage passes through unchanged, a bridged
    chat ``ModelResponse`` usage maps prompt/completion tokens to input/output
    tokens, and a pre-call block (no original_response) reports zeros.
    """
    usage_obj: Final = _blocked_usage_obj(original_response)
    if isinstance(usage_obj, ResponseAPIUsage):
        return usage_obj

    input_tokens: Final = _usage_tokens(usage_obj, "input_tokens", "prompt_tokens")
    output_tokens: Final = _usage_tokens(usage_obj, "output_tokens", "completion_tokens")
    total_tokens: Final = _usage_tokens(usage_obj, "total_tokens", "total_tokens")
    return ResponseAPIUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens or input_tokens + output_tokens,
    )


def stream_item_field(item: object, field: str) -> object | None:
    fields: Final = _dict_or_none(item)
    if fields is not None:
        return fields.get(field)
    return getattr(item, field, None)


MessageTextSlot: TypeAlias = tuple[int, int | None] | tuple[int, int, Literal["style"]]


def _content_items(message: object) -> Sequence[object]:
    return _list_or_none(stream_item_field(message, "content")) or ()


def _speech_metadata(content_item: object) -> Mapping[object, object] | None:
    fields: Final = _dict_or_none(content_item)
    return _dict_or_none(fields.get("speech_metadata")) if fields is not None else None


def speech_style(content_item: object) -> str | None:
    style: Final = (_speech_metadata(content_item) or {}).get("style")
    return style if isinstance(style, str) and style else None


def message_speech_styles(message: object) -> tuple[tuple[int, str], ...]:
    styles: Final = ((content_idx, speech_style(item)) for content_idx, item in enumerate(_content_items(message)))
    return tuple((content_idx, style) for content_idx, style in styles if style is not None)


def _restyled_metadata(content_item: object, style: str) -> Mapping[object, object]:
    return {**(_speech_metadata(content_item) or {}), "style": style}


def with_speech_style(message: object, content_idx: int, style: str) -> Mapping[object, object]:
    return _restyled_metadata(_content_items(message)[content_idx], style)


def part_with_speech_style(part: Mapping[str, object], style: str) -> Mapping[str, object]:
    return {**part, "speech_metadata": _restyled_metadata(part, style)}


def _part_without_speech_metadata(part: object) -> object:
    fields: Final = _dict_or_none(part)
    return part if fields is None else {key: value for key, value in fields.items() if key != "speech_metadata"}


def message_without_speech_metadata(message: AllMessageValues) -> AllMessageValues:
    parts: Final = _list_or_none(_row_field(message, "content"))
    if parts is None:
        return message
    unstyled: Final = {**message, "content": [_part_without_speech_metadata(part) for part in parts]}
    return cast("AllMessageValues", unstyled)  # cast-ok: the same row without speech_metadata on its parts


def message_with_speech_styles_as_texts(message: AllMessageValues) -> AllMessageValues:
    """Put each speech style in a text part ahead of the message's other parts, the order the chat
    translation handler lists them in ``texts``, for guardrails that read only text parts."""
    styles: Final = message_speech_styles(message)
    if not styles:
        return message
    style_parts: Final = [{"type": "text", "text": style} for _, style in styles]
    unstyled: Final = message_without_speech_metadata(message)
    styled: Final = {**unstyled, "content": [*style_parts, *_content_items(unstyled)]}
    return cast("AllMessageValues", styled)  # cast-ok: the same row with its speech styles as text parts


def web_search_call(item: object) -> ResponseFunctionWebSearch | None:
    if isinstance(item, ResponseFunctionWebSearch):
        return item
    if stream_item_field(item, "type") != "web_search_call":
        return None
    try:
        return ResponseFunctionWebSearch.model_validate(item.model_dump() if isinstance(item, BaseModel) else item)
    except ValidationError:
        return None


def scanned_hosted_web_tool_call(item: object) -> tuple[str, str, str] | None:
    search: Final = web_search_call(item)
    tool_id: Final = None if search is None else web_search_call_tool_id(search.id)
    if search is None or tool_id is None or not tool_id.startswith(_SCANNED_HOSTED_SEARCH_TOOL_ID_PREFIXES):
        return None
    hosted_call: Final = hosted_web_tool_call(search.action)
    return None if hosted_call is None else (tool_id, *hosted_call)


def hosted_web_tool_arguments(item: object) -> str | None:
    hosted_call: Final = scanned_hosted_web_tool_call(item)
    return None if hosted_call is None else hosted_call[2]


def with_web_search_call_arguments(item: object, arguments: str) -> object:
    search: Final = web_search_call(item)
    if search is None:
        return item
    action: Final = with_hosted_web_tool_arguments(search.action, arguments)
    if isinstance(item, ResponseFunctionWebSearch):
        return item.model_copy(update={"action": action})
    if isinstance(item, BaseModel):
        return item.model_copy(update={"action": action.model_dump()})
    fields: Final = cast("Mapping[str, object]", item)  # cast-ok: a validated web_search_call dict is str-keyed JSON
    return {**fields, "action": action.model_dump()}


def choice_payload(choice: object) -> object | None:
    delta: Final = stream_item_field(choice, "delta")
    return delta if delta is not None else stream_item_field(choice, "message")


def choice_refusal(choice: object) -> str | None:
    refusal: Final = stream_item_field(choice_payload(choice), "refusal")
    return refusal if isinstance(refusal, str) and refusal else None


def stream_item_fingerprint(item: object) -> str:
    plain: Final = item.model_dump() if isinstance(item, BaseModel) else item
    return json.dumps(plain, sort_keys=True, default=str)


def stream_item_items(item: object, field: str) -> tuple[object, ...]:
    value: Final = stream_item_field(item, field)
    return tuple(value) if isinstance(value, (list, tuple)) else ()


_INCOMPLETE_BLOCK_TEXT_FIELDS: Final = ("text", "partial_json")


@dataclass(frozen=True, slots=True)
class IncompleteTextPosition:
    block_index: int
    field: str


def _incomplete_block_texts(
    block_index: int, block: object, fields: tuple[str, ...]
) -> Iterator[tuple[IncompleteTextPosition, str]]:
    block_fields: Final = _dict_or_none(block)
    if block_fields is None:
        return
    for field in fields:
        if isinstance(text := block_fields.get(field), str) and text:
            yield IncompleteTextPosition(block_index, field), text


def incomplete_texts(
    holder: object, fields: tuple[str, ...] = _INCOMPLETE_BLOCK_TEXT_FIELDS
) -> tuple[tuple[IncompleteTextPosition, str], ...]:
    blocks: Final = enumerate(stream_item_items(holder, "incomplete_content"))
    return tuple(
        chain.from_iterable(_incomplete_block_texts(block_index, block, fields) for block_index, block in blocks)
    )


def write_incomplete_text(holder: object, position: IncompleteTextPosition, text: str) -> None:
    block: Final = stream_item_items(holder, "incomplete_content")[position.block_index]
    if isinstance(block, dict):
        block[position.field] = text


_Fold: TypeAlias = Callable[[object, Mapping[object, object]], Mapping[str, object]]
_PROVIDER_FIELDS: Final = "provider_specific_fields"
_ABSENT: Final = object()


def _cut_off_blocks(fields: Mapping[object, object], block_type: str) -> tuple[Mapping[object, object], ...]:
    blocks: Final = map(_dict_or_none, stream_item_items(fields, "incomplete_content"))
    return tuple(block for block in blocks if block is not None and block.get("type") == block_type)


def _joined(blocks: tuple[Mapping[object, object], ...], field: str) -> str:
    return "".join(text for text in (block.get(field) for block in blocks) if isinstance(text, str))


def _with_appended_text(holder: object, field: str, addition: str) -> Mapping[str, object]:
    current: Final = stream_item_field(holder, field)
    if not addition or not (current is None or isinstance(current, str)):
        return {}
    return {field: (current or "") + addition}


def _str_or_empty(value: object) -> str:
    return value if isinstance(value, str) else ""


def _cut_off_tool_call(block: Mapping[object, object], as_object: bool) -> object:
    call_id: Final = _str_or_empty(block.get("tool_use_id")) or None
    name: Final = _str_or_empty(block.get("name"))
    arguments: Final = _str_or_empty(block.get("partial_json"))
    if as_object:
        return ChatCompletionMessageToolCall(
            function=Function(name=name, arguments=arguments), id=call_id, type="function"
        )
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _with_cut_off_tool_calls(holder: object, blocks: tuple[Mapping[object, object], ...]) -> Mapping[str, object]:
    if not blocks:
        return {}
    added: Final = tuple(_cut_off_tool_call(block, as_object=not isinstance(holder, dict)) for block in blocks)
    return {"tool_calls": list(chain(stream_item_items(holder, "tool_calls"), added))}


def _message_with_cut_off_blocks(holder: object, fields: Mapping[object, object]) -> Mapping[str, object]:
    return {
        **_with_appended_text(holder, "content", _joined(_cut_off_blocks(fields, "incomplete_text"), "text")),
        **_with_appended_text(
            holder, "reasoning_content", _joined(_cut_off_blocks(fields, "incomplete_thinking"), "thinking")
        ),
        **_with_cut_off_tool_calls(holder, _cut_off_blocks(fields, "incomplete_tool_use")),
    }


def _cut_off_output_text_item(item_type: str, item_id: str, text: str) -> GenericResponseOutputItem:
    return GenericResponseOutputItem(
        type=item_type,
        id=item_id,
        status="incomplete",
        role="assistant",
        content=[OutputText(type="output_text", text=text, annotations=[])],
    )


def _cut_off_function_call(block: Mapping[object, object]) -> ResponseFunctionToolCall:
    from litellm.responses.litellm_completion_transformation.custom_tools import openai_shaped_tool_call_item_id

    call_id: Final = _str_or_empty(block.get("tool_use_id"))
    return ResponseFunctionToolCall(
        type="function_call",
        name=_str_or_empty(block.get("name")),
        arguments=_str_or_empty(block.get("partial_json")),
        call_id=call_id,
        id=openai_shaped_tool_call_item_id("function_call", call_id),
        status="incomplete",
    )


def _cut_off_output_items(fields: Mapping[object, object]) -> Iterator[BaseModel]:
    from litellm.responses.litellm_completion_transformation.reasoning_items import mint_reasoning_item_id

    thinking: Final = _joined(_cut_off_blocks(fields, "incomplete_thinking"), "thinking")
    if thinking:
        yield _cut_off_output_text_item("reasoning", mint_reasoning_item_id(), thinking)
    text: Final = _joined(_cut_off_blocks(fields, "incomplete_text"), "text")
    if text:
        yield _cut_off_output_text_item("message", f"msg_{uuid.uuid4()}", text)
    yield from map(_cut_off_function_call, _cut_off_blocks(fields, "incomplete_tool_use"))


def _response_with_cut_off_blocks(holder: object, fields: Mapping[object, object]) -> Mapping[str, object]:
    if not _has_field(holder, "output"):
        return {}
    added: Final = tuple(_cut_off_output_items(fields))
    return {"output": list(chain(stream_item_items(holder, "output"), added))} if added else {}


_PARTIAL_TOOL_INPUT: Final = TypeAdapter(dict[str, object])


def _partial_tool_input(block: Mapping[object, object]) -> Mapping[str, object]:
    try:
        return _PARTIAL_TOOL_INPUT.validate_json(
            _str_or_empty(block.get("partial_json")), experimental_allow_partial="trailing-strings"
        )
    except ValidationError:
        return {}


def _cut_off_tool_use_block(block_type: str, block: Mapping[object, object]) -> Mapping[str, object]:
    caller: Final = block.get("caller")
    return {
        "type": block_type,
        "id": _str_or_empty(block.get("tool_use_id")),
        "name": _str_or_empty(block.get("name")),
        "input": _partial_tool_input(block),
        **({"caller": caller} if caller is not None else {}),
    }


def _cut_off_message_block(block: Mapping[object, object]) -> Mapping[str, object] | None:
    match block.get("type"):
        case "incomplete_text":
            return {"type": "text", "text": _str_or_empty(block.get("text"))}
        case "incomplete_tool_use":
            return _cut_off_tool_use_block("tool_use", block)
        case "incomplete_server_tool_use":
            return _cut_off_tool_use_block("server_tool_use", block)
        case _:
            return None


def _messages_response_with_cut_off_blocks(holder: object, fields: Mapping[object, object]) -> Mapping[str, object]:
    blocks: Final = filter(None, map(_dict_or_none, stream_item_items(fields, "incomplete_content")))
    added: Final = tuple(filter(None, map(_cut_off_message_block, blocks)))
    return {"content": list(chain(stream_item_items(holder, "content"), added))} if added else {}


@dataclass(frozen=True, slots=True)
class _AnswerShape:
    answer_fields: tuple[str, ...]
    moved_blocks: frozenset[str]
    fold: _Fold
    paused_fields_at: str | None


_CHAT_MESSAGE: Final = _AnswerShape(
    ("content", "reasoning_content", "tool_calls"),
    frozenset({"incomplete_text", "incomplete_thinking", "incomplete_tool_use"}),
    _message_with_cut_off_blocks,
    _PROVIDER_FIELDS,
)
_RESPONSES_RESPONSE: Final = _AnswerShape(
    ("output",),
    frozenset({"incomplete_text", "incomplete_thinking", "incomplete_tool_use"}),
    _response_with_cut_off_blocks,
    _PROVIDER_FIELDS,
)
_MESSAGES_RESPONSE: Final = _AnswerShape(
    ("content",),
    frozenset({"incomplete_text", "incomplete_tool_use", "incomplete_server_tool_use"}),
    _messages_response_with_cut_off_blocks,
    None,
)


def _chat_messages(response: object) -> tuple[object, ...]:
    return tuple(stream_item_field(choice, "message") for choice in stream_item_items(response, "choices"))


def _answer_holders(response: object) -> tuple[tuple[object, _AnswerShape], ...]:
    messages: Final = tuple((message, _CHAT_MESSAGE) for message in _chat_messages(response))
    top: Final = _MESSAGES_RESPONSE if stream_item_field(response, "type") == "message" else _RESPONSES_RESPONSE
    return (*messages, (response, top))


def _paused_fields_of(holder: object, shape: _AnswerShape) -> Mapping[object, object] | None:
    return _dict_or_none(
        holder if shape.paused_fields_at is None else stream_item_field(holder, shape.paused_fields_at)
    )


def _resumable(fields: Mapping[object, object]) -> bool:
    stop_details: Final = _dict_or_none(fields.get("stop_details"))
    resumption: Final = _dict_or_none(stop_details.get("resumption")) if stop_details is not None else None
    return resumption is not None and resumption.get("type") != "unavailable"


def _cut_off_fields(holder: object, shape: _AnswerShape) -> Mapping[object, object] | None:
    fields: Final = _paused_fields_of(holder, shape)
    return fields if fields is not None and (fields.get("incomplete_content") or _resumable(fields)) else None


def _is_paused_answer(response: object) -> bool:
    return any(_cut_off_fields(holder, shape) is not None for holder, shape in _answer_holders(response))


def cut_off_texts(response: object) -> tuple[str, ...]:
    holder_texts: Final = (
        incomplete_texts(_paused_fields_of(holder, shape)) for holder, shape in _answer_holders(response)
    )
    return tuple(text for _, text in chain.from_iterable(holder_texts))


def _unresumable(fields: Mapping[object, object]) -> Mapping[str, object]:
    stop_details: Final = _dict_or_none(fields.get("stop_details"))
    if stop_details is None or "resumption" not in stop_details:
        return {}
    return {"stop_details": {**stop_details, "resumption": {"type": "unavailable"}}}


def _fields_without_cut_off_content(
    fields: Mapping[object, object], moved_blocks: frozenset[str]
) -> Mapping[object, object]:
    unmoved: Final = tuple(
        block
        for block in stream_item_items(fields, "incomplete_content")
        if stream_item_field(block, "type") not in moved_blocks
    )
    kept: Final = {"incomplete_content": list(unmoved)} if unmoved else {}
    others: Final = {key: value for key, value in fields.items() if key != "incomplete_content"}
    return {**others, **kept, **_unresumable(fields)}


def _paused_field_values(
    shape: _AnswerShape, fields: Mapping[object, object], replacement: Mapping[object, object]
) -> Mapping[str, object]:
    if shape.paused_fields_at is not None:
        return {shape.paused_fields_at: dict(replacement)}
    return {str(key): replacement.get(key, _ABSENT) for key in ("incomplete_content", "stop_details") if key in fields}


def _ordinary_cut_off_fields(holder: object, shape: _AnswerShape) -> Mapping[str, object]:
    fields: Final = _cut_off_fields(holder, shape)
    if fields is None:
        return {}
    replacement: Final = _fields_without_cut_off_content(fields, shape.moved_blocks)
    return {**shape.fold(holder, fields), **_paused_field_values(shape, fields, replacement)}


_T = TypeVar("_T")
_Write: TypeAlias = tuple[object, str, object]


def _with_writes(response: _T, writes: Callable[[object], Iterator[_Write]]) -> _T:
    written: Final = copy.deepcopy(response)
    for holder, field, value in writes(written):
        if isinstance(holder, dict) and value is _ABSENT and field in holder:
            del holder[field]
        elif isinstance(holder, dict) and value is not _ABSENT:
            holder[field] = value
        elif not isinstance(holder, dict) and value is _ABSENT and hasattr(holder, field):
            delattr(holder, field)
        elif not isinstance(holder, dict) and value is not _ABSENT:
            setattr(holder, field, value)
    return written


def _holder_writes(
    response: object, writes: Callable[[object, _AnswerShape], Mapping[str, object]]
) -> Iterator[_Write]:
    for holder, shape in _answer_holders(response):
        for field, value in writes(holder, shape).items():
            yield holder, field, value


def _as_ordinary_cut_off_answer(response: _T) -> _T:
    return _with_writes(response, partial(_holder_writes, writes=_ordinary_cut_off_fields))


def _unresumable_fields(holder: object, shape: _AnswerShape) -> Mapping[str, object]:
    fields: Final = _cut_off_fields(holder, shape)
    if fields is None:
        return {}
    return _paused_field_values(shape, fields, {**fields, **_unresumable(fields)})


def _as_unresumable(response: _T) -> _T:
    return _with_writes(response, partial(_holder_writes, writes=_unresumable_fields))


def _without_empty_cut_off_content(holder: object, shape: _AnswerShape) -> Mapping[str, object]:
    fields: Final = _paused_fields_of(holder, shape)
    if fields is None or fields.get("incomplete_content") != []:
        return {}
    remaining: Final = {key: value for key, value in fields.items() if key != "incomplete_content"}
    return _paused_field_values(shape, fields, remaining)


def answer_without_pause_state(response: _T) -> _T:
    folded: Final = _as_ordinary_cut_off_answer(response) if _is_paused_answer(response) else response
    if not any(_without_empty_cut_off_content(holder, shape) for holder, shape in _answer_holders(folded)):
        return folded
    return _with_writes(folded, partial(_holder_writes, writes=_without_empty_cut_off_content))


def _json_default(value: object) -> object:
    return value.model_dump() if isinstance(value, BaseModel) else str(value)


def _holder_answer(holder: object, shape: _AnswerShape) -> tuple[object, ...]:
    return tuple(stream_item_field(holder, field) for field in shape.answer_fields)


def _finished_answer_fingerprint(response: object) -> str:
    answer: Final = tuple(_holder_answer(holder, shape) for holder, shape in _answer_holders(response))
    return json.dumps(answer, sort_keys=True, default=_json_default)


def _holder_answer_with_cut_off_blocks(holder: object, shape: _AnswerShape) -> tuple[object, ...]:
    return (*_holder_answer(holder, shape), stream_item_field(_paused_fields_of(holder, shape), "incomplete_content"))


def _answer_fingerprint(response: object) -> str:
    answer: Final = tuple(
        _holder_answer_with_cut_off_blocks(holder, shape) for holder, shape in _answer_holders(response)
    )
    return json.dumps(answer, sort_keys=True, default=_json_default)


@dataclass(frozen=True, slots=True)
class _PausedField:
    name: str
    value: object


def _has_field(holder: object, field: str) -> bool:
    return field in holder if isinstance(holder, dict) else hasattr(holder, field)


def _resumable_fields(
    checked_fields: Mapping[object, object], paused_fields: Mapping[object, object]
) -> Mapping[str, object]:
    paused_stop_details: Final = _dict_or_none(paused_fields.get("stop_details"))
    checked_stop_details: Final = _dict_or_none(checked_fields.get("stop_details")) or paused_stop_details
    resumption: Final = (
        {"stop_details": {**checked_stop_details, "resumption": copy.deepcopy(paused_stop_details["resumption"])}}
        if paused_stop_details is not None and checked_stop_details is not None and "resumption" in paused_stop_details
        else {}
    )
    content: Final = (
        {"incomplete_content": copy.deepcopy(paused_fields["incomplete_content"])}
        if "incomplete_content" in paused_fields
        else {}
    )
    return {**content, **resumption}


def _paused_fields(checked: object, paused: object, shape: _AnswerShape) -> tuple[_PausedField, ...]:
    fields: Final = _cut_off_fields(paused, shape)
    if fields is None:
        return ()
    answer: Final = tuple(
        _PausedField(field, copy.deepcopy(stream_item_field(paused, field)) if _has_field(paused, field) else _ABSENT)
        for field in shape.fold(paused, fields)
    )
    checked_fields: Final = _paused_fields_of(checked, shape) or {}
    resumable: Final = _resumable_fields(checked_fields, fields)
    provider_fields: Final = (
        (_PausedField(shape.paused_fields_at, {**checked_fields, **resumable}),)
        if shape.paused_fields_at is not None
        else tuple(_PausedField(field, value) for field, value in resumable.items())
    )
    return (*answer, *provider_fields)


def _paused_field_writes(restored: object, paused: object) -> Iterator[_Write]:
    for (holder, shape), (paused_holder, _) in zip(_answer_holders(restored), _answer_holders(paused), strict=False):
        for field in _paused_fields(holder, paused_holder, shape):
            yield holder, field.name, field.value


def _with_paused_answer_restored(checked: _T, paused: object, checked_answer: str) -> _T:
    if _answer_fingerprint(checked) != checked_answer:
        return checked
    return _with_writes(checked, partial(_paused_field_writes, paused=paused))


async def checked_paused_answer(
    response: _T, hooks_read_outside_apply_guardrail: Callable[[], bool], hooks: Callable[[_T], Awaitable[_T]]
) -> _T:
    if not _is_paused_answer(response):
        return await hooks(response)
    if not hooks_read_outside_apply_guardrail():
        finished_answer: Final = _finished_answer_fingerprint(response)
        checked: Final = await hooks(response)
        return checked if _finished_answer_fingerprint(checked) == finished_answer else _as_unresumable(checked)
    folded: Final = _as_ordinary_cut_off_answer(response)
    checked_answer: Final = _answer_fingerprint(folded)
    return _with_paused_answer_restored(await hooks(folded), response, checked_answer)


def blocked_chat_stream_usage(original_response: object) -> tuple[int, int]:
    """
    ``(prompt_tokens, completion_tokens)`` for a synthetic guardrail-blocked
    chat completions stream.

    A mid-stream block carries the chunks received so far as a list; real usage
    rides on the final chunk when the upstream sent one
    (``stream_options.include_usage``). Non-list originals defer to
    ``blocked_response_usage``.
    """
    chunks: Final = _list_or_none(original_response)
    if chunks is None:
        usage: Final = blocked_response_usage(original_response)
        return usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    usage_obj: Final = next(
        (chunk_usage for item in reversed(chunks) if (chunk_usage := stream_item_field(item, "usage")) is not None),
        None,
    )
    return (
        _usage_tokens(usage_obj, "prompt_tokens", "input_tokens"),
        _usage_tokens(usage_obj, "completion_tokens", "output_tokens"),
    )


def blocked_responses_stream_usage(original_response: object) -> ResponseAPIUsage:
    """
    ``ResponseAPIUsage`` for a synthetic guardrail-blocked /v1/responses stream.

    A mid-stream block carries the events received so far as a list; real usage
    rides on the ``response.completed`` or ``response.incomplete`` event's
    response when the upstream sent one. Non-list originals defer to
    ``blocked_responses_api_usage``.
    """
    events: Final = _list_or_none(original_response)
    if events is None:
        return blocked_responses_api_usage(original_response)
    completed: Final = next(
        (
            response
            for item in reversed(events)
            if stream_item_field(item, "type") in ("response.completed", "response.incomplete")
            and (response := stream_item_field(item, "response")) is not None
        ),
        None,
    )
    return blocked_responses_api_usage(completed)


def effective_skip_system_message_for_guardrail(guardrail_to_apply: object) -> bool:
    per: Final[object] = getattr(guardrail_to_apply, "skip_system_message_in_guardrail", None)
    if per is not None:
        return bool(per)
    import litellm

    return bool(getattr(litellm, "skip_system_message_in_guardrail", False))


def effective_skip_tool_message_for_guardrail(guardrail_to_apply: object) -> bool:
    per: Final[object] = getattr(guardrail_to_apply, "skip_tool_message_in_guardrail", None)
    if per is not None:
        return bool(per)
    import litellm

    return bool(getattr(litellm, "skip_tool_message_in_guardrail", False))


def _row_field(row: Mapping[str, object], key: str) -> object:
    return row.get(key)


def _message_role(message: AllMessageValues) -> str:
    return str(_row_field(message or {}, "role") or "").lower()


def openai_messages_without_system(
    messages: Sequence[AllMessageValues],
) -> tuple[AllMessageValues, ...]:
    return tuple(m for m in messages if _message_role(m) != "system")


def openai_messages_without_tool(
    messages: Sequence[AllMessageValues],
) -> tuple[AllMessageValues, ...]:
    return tuple(m for m in messages if _message_role(m) != "tool")


def filter_messages_by_skip_flags(
    guardrail_to_apply: object, messages: Sequence[AllMessageValues]
) -> tuple[tuple[AllMessageValues, ...], bool]:
    system_filtered = (
        openai_messages_without_system(messages)
        if effective_skip_system_message_for_guardrail(guardrail_to_apply)
        else tuple(messages)
    )
    fully_filtered = (
        openai_messages_without_tool(system_filtered)
        if effective_skip_tool_message_for_guardrail(guardrail_to_apply)
        else system_filtered
    )
    return fully_filtered, len(fully_filtered) != len(messages)


def effective_scan_only_tool_results_for_guardrail(guardrail_to_apply: object) -> bool:
    return getattr(guardrail_to_apply, "scan_only_tool_results", None) is True


def effective_scan_tool_calls_as_text_for_guardrail(guardrail_to_apply: object) -> bool:
    return getattr(guardrail_to_apply, "scan_tool_calls_as_text", None) is True


def tool_calls_in_guardrail_scope(guardrail_to_apply: object) -> bool:
    return not effective_scan_only_tool_results_for_guardrail(
        guardrail_to_apply
    ) or effective_scan_tool_calls_as_text_for_guardrail(guardrail_to_apply)


def role_out_of_guardrail_scope(
    role: str,
    *,
    skip_system_message: bool,
    skip_tool_message: bool,
    scan_only_tool_results: bool = False,
) -> bool:
    if skip_system_message and role == "system":
        return True
    if skip_tool_message and role == "tool":
        return True
    return scan_only_tool_results and role not in ("tool", "function")


def scoped_structured_message_indices(
    messages: Sequence[AllMessageValues],
    *,
    scan_only_tool_results: bool,
    skip_system: bool,
    skip_tool: bool,
) -> tuple[int, ...]:
    return tuple(
        index
        for index, message in enumerate(messages)
        if not role_out_of_guardrail_scope(
            _message_role(message),
            skip_system_message=skip_system,
            skip_tool_message=skip_tool,
            scan_only_tool_results=scan_only_tool_results,
        )
    )


ToolT = TypeVar("ToolT")


def openai_tool_name(tool: object) -> str | None:
    fields: Final = _dict_or_none(tool)
    if fields is None:
        return None
    function: Final = _dict_or_none(fields.get("function"))
    if function is not None:
        function_name: Final = function.get("name")
        return function_name if isinstance(function_name, str) else None
    flat_name: Final = fields.get("name")
    return flat_name if isinstance(flat_name, str) else None


_FIELDS: Final = TypeAdapter(Mapping[object, object], config=ConfigDict(strict=True))
_ITEMS: Final = TypeAdapter(Sequence[object], config=ConfigDict(strict=True))


def list_field(data: object, key: str) -> Sequence[object]:
    try:
        return _ITEMS.validate_python(_FIELDS.validate_python(data).get(key))
    except ValidationError:
        return ()


def anthropic_tool_names(tool: object) -> tuple[str, ...]:
    """Every name a /v1/messages tool dict can act under: the flat Anthropic ``name`` plus
    ``function.name`` for OpenAI-format tools the bridge forwards verbatim. Allowlist checks
    must see both, or a decoy flat name could smuggle a disallowed ``function.name`` through."""
    fields: Final = _dict_or_none(tool)
    if fields is None:
        return ()
    function: Final = _dict_or_none(fields.get("function")) if fields.get("type") == "function" else None
    function_name: Final = function.get("name") if function is not None else None
    return tuple(name for name in (fields.get("name"), function_name) if isinstance(name, str) and name)


def _inline_tool_definition(block: object) -> object | None:
    fields: Final = _dict_or_none(block)
    if fields is None or fields.get("type") != "tool_addition":
        return None
    tool: Final = _dict_or_none(fields.get("tool"))
    if tool is None or tool.get("type") != "tool_definition":
        return None
    return tool.get("definition")


def anthropic_inline_tool_definitions(data: object) -> tuple[object, ...]:
    """Tools defined by value in ``tool_addition`` blocks, callable like ``tools[]`` entries."""
    blocks: Final = chain.from_iterable(list_field(message, "content") for message in list_field(data, "messages"))
    return tuple(definition for definition in map(_inline_tool_definition, blocks) if definition is not None)


def anthropic_mcp_server_name(server: object) -> str | None:
    fields: Final = _dict_or_none(server)
    name: Final = fields.get("name") if fields is not None else None
    return name if isinstance(name, str) and name else None


def anthropic_tool_name(tool: object) -> str | None:
    names: Final = anthropic_tool_names(tool)
    return names[0] if names else None


def merge_returned_tools_into_request_tools(
    request_tools: Sequence[ToolT] | None,
    returned_tools: Sequence[ToolT],
    tool_name: Callable[[ToolT], str | None],
) -> list[ToolT]:
    """Union of the request's tools and guardrail-returned tools, keyed by name.

    Under ``scan_only_tool_results`` the guardrail never saw the request's
    tools, so a returned list can neither replace them (it would drop every
    user-defined function) nor be discarded (it may carry a tool the guardrail
    synthesized and told the model to call, like Compresr's retrieve tool).
    Keep every request tool and append only returned tools whose names aren't
    already taken by a request tool or an earlier returned tool.
    """
    originals: Final = tuple(request_tools or ())
    taken_names: Final = frozenset(name for tool in originals if (name := tool_name(tool)) is not None)
    additions: Final = tuple(
        tool
        for index, tool in enumerate(returned_tools)
        if (name := tool_name(tool)) not in taken_names
        and (name is None or all(tool_name(earlier) != name for earlier in returned_tools[:index]))
    )
    return [*originals, *additions]


def merge_guardrailed_scoped_messages(
    full_messages: Sequence[AllMessageValues],
    scoped_indices: Sequence[int],
    guardrailed_scoped: Sequence[AllMessageValues],
) -> list[AllMessageValues]:
    """Substitute guardrail-returned messages back into the full conversation.

    Guardrails only ever see the scoped subset of messages, so a replacement
    list they hand back describes that subset, not the whole request. Writing
    it over ``data["messages"]`` wholesale would silently drop every
    out-of-scope message (system prompt, prior turns). Instead, swap each
    returned message into the position its scoped original came from; extra
    returned messages land after the last scoped position, and scoped
    originals without a counterpart are treated as removed by the guardrail.
    When nothing was filtered out this degenerates to the returned list
    itself, preserving wholesale-replacement behavior for unscoped guardrails.
    """
    replacements: Final = dict(zip(scoped_indices, guardrailed_scoped))
    removed: Final = frozenset(scoped_indices[len(guardrailed_scoped) :])
    appended: Final = tuple(guardrailed_scoped[len(scoped_indices) :])
    last_scoped_index: Final = scoped_indices[-1] if scoped_indices else None

    def _merged() -> Iterator[AllMessageValues]:
        for index, message in enumerate(full_messages):
            if index in removed:
                continue
            yield replacements.get(index, message)
            if index == last_scoped_index:
                yield from appended

    return list(_merged())


def _content_part_text(part: object) -> str | None:
    fields: Final = _mapping_or_none(part)
    if fields is None:
        return None
    text: Final = fields.get("text")
    return text if isinstance(text, str) else None


def message_slot_texts(message: Mapping[str, object]) -> tuple[str, ...]:
    content: Final = message.get("content")
    if isinstance(content, str):
        return (content,)
    parts: Final = _list_or_none(content)
    if parts is None:
        return ()
    styles: Final = tuple(style for _, style in message_speech_styles(message))
    return (*styles, *(text for part in parts if (text := _content_part_text(part)) is not None))


def message_text_slot_count(message: AllMessageValues) -> int:
    return len(message_slot_texts(message))


def _part_with_text(part: object, text: str) -> object:
    fields: Final = _mapping_or_none(part)
    if fields is None:
        return part
    return {**fields, "text": text}


def _part_with_slot_texts(part: object, style: str | None, remaining_texts: Iterator[str]) -> object:
    fields: Final = _mapping_or_none(part)
    styled: Final = (
        part if style is None or fields is None else {**fields, "speech_metadata": _restyled_metadata(part, style)}
    )
    return _part_with_text(styled, next(remaining_texts)) if _content_part_text(part) is not None else styled


def _content_with_slot_texts(message: object, content: Sequence[object], texts: Sequence[str]) -> Sequence[object]:
    styled_indices: Final = tuple(content_idx for content_idx, _ in message_speech_styles(message))
    styles: Final = MappingProxyType(dict(zip(styled_indices, texts)))
    remaining_texts: Final = iter(texts[len(styled_indices) :])
    return [
        _part_with_slot_texts(part, styles.get(content_idx), remaining_texts)
        for content_idx, part in enumerate(content)
    ]


def message_with_slot_texts(message: AllMessageValues, texts: Sequence[str]) -> AllMessageValues | None:
    """Swap one rewritten text into each text slot of a chat row, in order.

    A slot is a string ``content``, a list part's speech style, or one list part carrying a
    string ``text``, styles first; images and other parts ride along untouched. Returns None unless the counts
    line up exactly, so a rewrite never lands on the wrong slot.
    """
    if message_text_slot_count(message) != len(texts):
        return None
    content: Final = _row_field(message, "content")
    parts: Final = _list_or_none(content)
    if not isinstance(content, str) and parts is None:
        return message
    rewritten_content: Final = texts[0] if parts is None else _content_with_slot_texts(message, parts, texts)
    rewritten: Final = {**message, "content": rewritten_content}
    return cast("AllMessageValues", rewritten)  # cast-ok: the same row with only its text slots swapped


class UnappliableRequestRewrite(Exception):
    def __init__(self, guardrail_name: str) -> None:
        super().__init__(
            f"Guardrail '{guardrail_name}' rewrote the request in a way this endpoint cannot apply, "
            "so the request was rejected rather than sent unrewritten"
        )
        self.guardrail_name: Final = guardrail_name


def unappliable_request_rewrite(guardrail_name: str | None) -> UnappliableRequestRewrite:
    return UnappliableRequestRewrite(guardrail_name or "unknown")
