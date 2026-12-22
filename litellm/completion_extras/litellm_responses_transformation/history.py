import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise
from types import MappingProxyType
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from litellm.litellm_core_utils.reasoning_effort_utils import (
    PersistentReasoningItemType,
    persistent_reasoning_items,
)

REPLAY_FIELD: Final = "openai_responses_replay"
PERSISTENT_REASONING_ITEMS_FIELD: Final = "persistent_reasoning_items"
PHASE_FIELD: Final = "phase"

Phase: TypeAlias = Literal["commentary", "final_answer"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class _OutputText(_Frozen):
    type: Literal["output_text"]
    text: str
    annotations: tuple[Mapping[str, object], ...] = ()


class _OutputMessage(_Frozen):
    type: Literal["message"]
    role: Literal["assistant"]
    content: tuple[_OutputText, ...]
    phase: Phase | None = None


class _OutputReasoning(_Frozen):
    type: Literal["reasoning"]
    id: str


class _OutputToolCall(_Frozen):
    type: Literal["function_call", "custom_tool_call"]
    call_id: str
    id: str | None = None


class _OutputToolSearch(_Frozen):
    type: Literal["tool_search_call", "tool_search_output"]


class _OutputPersistentReasoning(_Frozen):
    type: PersistentReasoningItemType


_OutputItem: TypeAlias = Annotated[
    _OutputMessage | _OutputReasoning | _OutputToolCall | _OutputToolSearch | _OutputPersistentReasoning,
    Field(discriminator="type"),
]
_OUTPUT_ITEM: Final[TypeAdapter[_OutputItem]] = TypeAdapter(_OutputItem)


class _AnyMessage(_Frozen):
    type: Literal["message"]


class _MessageEntry(_Frozen):
    type: Literal["message"]
    parts: tuple[Annotated[int, Field(ge=0)], ...]
    phase: Phase | None = None


class _IndexedEntry(_Frozen):
    type: Literal["reasoning", "function_call", "custom_tool_call", "tool_search_call", "tool_search_output"]
    index: Annotated[int, Field(ge=0)]


class _PersistentReasoningEntry(_Frozen):
    type: PersistentReasoningItemType
    index: Annotated[int, Field(ge=0)]


_Entry: TypeAlias = Annotated[_MessageEntry | _IndexedEntry | _PersistentReasoningEntry, Field(discriminator="type")]
_AnyEntry: TypeAlias = _MessageEntry | _IndexedEntry | _PersistentReasoningEntry


class _Replay(_Frozen):
    version: Literal[1]
    items: tuple[_Entry, ...]
    checksum: str


class _Namespaced(_Frozen):
    namespace: str | None = None


class _ToolFunction(_Frozen):
    name: str = ""
    arguments: str = ""
    provider_specific_fields: _Namespaced | None = None


class _ToolCall(_Frozen):
    id: str
    function: _ToolFunction
    provider_specific_fields: _Namespaced | None = None


class _SummaryText(_Frozen):
    type: str = "summary_text"
    text: str = ""


class _Reasoning(_Frozen):
    id: str | None = None
    encrypted_content: str | None = None
    summary: tuple[_SummaryText, ...] | None = None


class _ProviderFields(_Frozen):
    commentary: str | None = None
    phase: Phase | None = None
    tool_search_items: tuple[Mapping[str, object], ...] | None = None
    persistent_reasoning_items: tuple[Mapping[str, object], ...] | None = None
    openai_responses_replay: object = None


class _ChatMessage(_Frozen):
    role: str | None = None
    content: str | None = None
    tool_calls: tuple[_ToolCall, ...] | None = None
    reasoning_items: tuple[_Reasoning, ...] | None = None
    phase: Phase | None = None
    provider_specific_fields: _ProviderFields | None = None


class _PhaseFields(_Frozen):
    phase: Phase | None = None


class _RequestedPhaseFields(_Frozen):
    phase: object = None


class _RequestedPhase(_Frozen):
    phase: object = None
    provider_specific_fields: _RequestedPhaseFields | None = None


@dataclass(frozen=True, slots=True)
class UnknownPhase:
    value: object


_PHASE: Final[TypeAdapter[Phase]] = TypeAdapter(Phase)


class _RetainedFields(_PhaseFields):
    commentary: str | None = None
    openai_responses_replay: object = None


@dataclass(frozen=True, slots=True)
class ReplayedTurn:
    items: tuple[Mapping[str, object], ...]
    custom_call_ids: frozenset[str]


def _as_json(value: object) -> object:
    return value.model_dump() if isinstance(value, BaseModel) else value


def _parsed_output_item(item: object) -> _OutputItem | None:
    try:
        return _OUTPUT_ITEM.validate_python(_as_json(item))
    except ValidationError:
        return None


def message_item_phase(item: object) -> Phase | None:
    parsed: Final = _parsed_output_item(item)
    return parsed.phase if isinstance(parsed, _OutputMessage) else None


def _is_message(item: object) -> bool:
    try:
        _AnyMessage.model_validate(_as_json(item))
    except ValidationError:
        return False
    return True


def _chat_message(message: object) -> _ChatMessage | None:
    try:
        return _ChatMessage.model_validate(_as_json(message))
    except ValidationError:
        return None


def requested_phase(message: object) -> Phase | UnknownPhase | None:
    try:
        requested: Final = _RequestedPhase.model_validate(_as_json(message))
    except ValidationError:
        return None
    fields: Final = requested.provider_specific_fields
    value: Final = requested.phase or (fields.phase if fields else None)
    if value is None:
        return None
    try:
        return _PHASE.validate_python(value)
    except ValidationError:
        return UnknownPhase(value)


def reasoning_input_item(
    item_id: str | None, summary: Sequence[object] | None, encrypted_content: str | None
) -> Mapping[str, object]:
    return {
        "type": "reasoning",
        **({"id": item_id} if item_id else {}),
        "summary": list(summary or ()),
        **({"encrypted_content": encrypted_content} if encrypted_content else {}),
    }


def retained_replay_fields(provider_specific_fields: object) -> Mapping[str, object] | None:
    try:
        retained: Final = _RetainedFields.model_validate(provider_specific_fields)
    except ValidationError:
        return None
    return retained.model_dump(exclude_none=True) or None


def _answers(messages: Sequence[_OutputItem | None]) -> tuple[_OutputMessage, ...]:
    return tuple(
        item
        for item in messages
        if isinstance(item, _OutputMessage) and item.phase != "commentary" and any(part.text for part in item.content)
    )


def output_message_text(
    output_items: Sequence[object], *, first_message_only: bool, notes_in_content: bool = False
) -> str:
    parsed: Final = map(_parsed_output_item, output_items)
    messages: Final = tuple(item for item in parsed if isinstance(item, _OutputMessage))
    answers: Final = _answers(messages)
    if first_message_only and answers:
        return "".join(_texts(answers[:1]))
    visible: Final = tuple(item for item in messages if any(part.text for part in item.content))
    kept: Final = (
        visible if notes_in_content else tuple(item for item in visible if not answers or item.phase != "commentary")
    )
    return "".join(
        ("\n\n" if index and item.phase == "commentary" else "") + "".join(part.text for part in item.content)
        for index, item in enumerate(kept)
    )


def output_commentary(output_items: Sequence[object]) -> str:
    parsed: Final = tuple(map(_parsed_output_item, output_items))
    messages: Final = tuple(item for item in parsed if isinstance(item, _OutputMessage))
    if not _answers(messages):
        return ""
    notes: Final = ("".join(part.text for part in item.content) for item in messages if item.phase == "commentary")
    return "\n\n".join(filter(None, notes))


def output_commentary_annotations(output_items: Sequence[object]) -> tuple[Mapping[str, object], ...]:
    parsed: Final = map(_parsed_output_item, output_items)
    notes: Final = tuple(
        item
        for item in parsed
        if isinstance(item, _OutputMessage) and item.phase == "commentary" and any(part.text for part in item.content)
    )
    starts: Final = accumulate((sum(len(part.text) for part in item.content) + 2 for item in notes), initial=0)
    return tuple(_commentary_annotations_at_offsets(notes, starts))


def _commentary_annotations_at_offsets(
    notes: Sequence[_OutputMessage], starts: Iterator[int]
) -> Iterator[Mapping[str, object]]:
    for item, start in zip(notes, starts):
        for part, offset in zip(item.content, accumulate((len(part.text) for part in item.content), initial=start)):
            for annotation in part.annotations:
                yield {
                    key: value + offset if key in ("start_index", "end_index") and isinstance(value, int) else value
                    for key, value in annotation.items()
                }


def _tool_search_entries(message: _ChatMessage) -> tuple[Mapping[str, object], ...]:
    fields: Final = message.provider_specific_fields
    items: Final = (fields.tool_search_items if fields else None) or ()
    return tuple(item for item in items if item.get("type") in ("tool_search_call", "tool_search_output"))


def _persistent_entries(message: _ChatMessage) -> tuple[Mapping[str, object], ...]:
    fields: Final = message.provider_specific_fields
    return persistent_reasoning_items((fields.persistent_reasoning_items if fields else None) or ())


def persistent_reasoning_fields(output_items: Sequence[object]) -> Mapping[str, object]:
    carried: Final = tuple(dict(item) for item in persistent_reasoning_items(map(_as_json, output_items)))
    return MappingProxyType({PERSISTENT_REASONING_ITEMS_FIELD: list(carried)} if carried else {})


def _checksum(message: _ChatMessage, entries: Sequence[_AnyEntry]) -> str:
    fields: Final = message.provider_specific_fields
    persistent: Final = _persistent_entries(message)
    bound: Final = {
        "content": message.content or "",
        "tool_calls": [[call.id, call.function.name, call.function.arguments] for call in message.tool_calls or ()],
        "reasoning": [
            [item.id, item.encrypted_content, [part.text for part in item.summary or ()]]
            for item in message.reasoning_items or ()
        ],
        "tool_search_items": list((fields.tool_search_items if fields else None) or ()),
        "phase": message.phase or (fields.phase if fields else None),
        **({"commentary": fields.commentary} if fields and fields.commentary is not None else {}),
        "items": [entry.model_dump(mode="json", exclude_none=True) for entry in entries],
        **({PERSISTENT_REASONING_ITEMS_FIELD: [dict(item) for item in persistent]} if persistent else {}),
    }
    encoded: Final = json.dumps(bound, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8", "surrogatepass")).hexdigest()


def _kind(item: _OutputItem) -> str:
    match item:
        case _OutputToolCall():
            return "tool_call"
        case _OutputToolSearch():
            return "tool_search"
        case _OutputPersistentReasoning():
            return "persistent_reasoning"
        case _OutputMessage() | _OutputReasoning():
            return item.type


def _entry(items: Sequence[_OutputItem], position: int) -> _AnyEntry:
    item: Final = items[position]
    if isinstance(item, _OutputMessage):
        return _MessageEntry(type="message", parts=tuple(len(part.text) for part in item.content), phase=item.phase)
    ordinal: Final = sum(1 for earlier in items[:position] if _kind(earlier) == _kind(item))
    if isinstance(item, _OutputPersistentReasoning):
        return _PersistentReasoningEntry(type=item.type, index=ordinal)
    return _IndexedEntry(type=item.type, index=ordinal)


def _texts(items: Sequence[_OutputItem]) -> Iterator[str]:
    for item in items:
        if isinstance(item, _OutputMessage):
            yield from (part.text for part in item.content)


def _matches(items: Sequence[_OutputItem], message: _ChatMessage) -> bool:
    reasoning_ids: Final = tuple(item.id for item in items if isinstance(item, _OutputReasoning))
    calls: Final = tuple(item for item in items if isinstance(item, _OutputToolCall))
    tool_calls: Final = message.tool_calls or ()
    searches: Final = sum(1 for item in items if isinstance(item, _OutputToolSearch))
    persistent: Final = sum(1 for item in items if isinstance(item, _OutputPersistentReasoning))
    commentary: Final = (message.provider_specific_fields.commentary or "") if message.provider_specific_fields else ""
    texts: Final = (
        (output_message_text(items, first_message_only=False), output_commentary(items)),
        (output_message_text(items, first_message_only=False, notes_in_content=True), ""),
    )
    return (
        (message.content or "", commentary) in texts
        and reasoning_ids == tuple(item.id for item in message.reasoning_items or ())
        and len(calls) == len(tool_calls)
        and all(chat.id in (call.call_id, call.id) for call, chat in zip(calls, tool_calls))
        and searches == len(_tool_search_entries(message))
        and persistent == len(_persistent_entries(message))
    )


def _content_phase(
    output_items: Sequence[object], parsed: Sequence[_OutputItem | None], *, first_message_only: bool
) -> Phase | None:
    messages: Final = tuple(item for raw, item in zip(output_items, parsed) if _is_message(raw))
    if not messages:
        return None
    answers: Final = _answers(messages)
    kept: Final = (
        tuple(item for item in messages if not isinstance(item, _OutputMessage) or item.phase != "commentary")
        if answers
        else messages
    )
    content_message: Final = answers[0] if first_message_only and answers else kept[-1]
    return content_message.phase if isinstance(content_message, _OutputMessage) else None


def _with_phase(message: _ChatMessage, phase: Phase | None) -> _ChatMessage:
    if phase is None:
        return message
    fields: Final = (message.provider_specific_fields or _ProviderFields()).model_copy(update={PHASE_FIELD: phase})
    return message.model_copy(update={"provider_specific_fields": fields})


def replay_fields(
    output_items: Sequence[object], message: object, *, completed: bool, first_message_only: bool
) -> Mapping[str, object]:
    parsed: Final = tuple(map(_parsed_output_item, output_items))
    phase: Final = _content_phase(output_items, parsed, first_message_only=first_message_only)
    phase_fields: Final[Mapping[str, object]] = MappingProxyType({PHASE_FIELD: phase} if phase else {})
    items: Final = tuple(item for item in parsed if item is not None)
    parsed_message: Final = _chat_message(message)
    chat: Final = _with_phase(parsed_message, phase) if parsed_message is not None else None
    if not completed or not items or len(items) != len(parsed) or chat is None or not _matches(items, chat):
        return phase_fields
    entries: Final = tuple(_entry(items, position) for position in range(len(items)))
    replay: Final = _Replay(version=1, items=entries, checksum=_checksum(chat, entries))
    return MappingProxyType({**phase_fields, REPLAY_FIELD: replay.model_dump(mode="json", exclude_none=True)})


def _stored_replay(message: _ChatMessage) -> _Replay | None:
    fields: Final = message.provider_specific_fields
    if fields is None or fields.openai_responses_replay is None:
        return None
    try:
        return _Replay.model_validate(fields.openai_responses_replay)
    except ValidationError:
        return None


def _message_segments(entries: Sequence[_MessageEntry], content: str) -> tuple[str, ...]:
    lengths: Final = tuple(sum(entry.parts) for entry in entries)
    raw_bounds: Final = tuple(accumulate(lengths, initial=0))
    if raw_bounds[-1] == len(content):
        return tuple(content[start:end] for start, end in pairwise(raw_bounds))
    separators: Final = tuple(
        2 if start and length and entry.phase == "commentary" else 0
        for start, length, entry in zip(raw_bounds, lengths, entries)
    )
    widths: Final = (
        separators
        if raw_bounds[-1] + sum(separators) == len(content)
        else tuple(2 if index and entry.phase == "commentary" else 0 for index, entry in enumerate(entries))
    )
    bounds: Final = tuple(accumulate((length + width for length, width in zip(lengths, widths)), initial=0))
    if bounds[-1] != len(content):
        return ()
    return tuple(content[start:end] for start, end in pairwise(bounds))


def _replay_message_texts(entries: Sequence[_MessageEntry], message: _ChatMessage) -> tuple[tuple[str, ...], ...]:
    commentary: Final = message.provider_specific_fields.commentary if message.provider_specific_fields else None
    visible: Final = tuple(entry for entry in entries if commentary is None or entry.phase != "commentary")
    notes: Final = tuple(entry for entry in entries if entry.phase == "commentary")
    content_segments: Final = _message_segments(visible, message.content or "")
    note_segments: Final = _message_segments(notes, commentary) if commentary is not None else ()
    if len(content_segments) != len(visible) or (commentary is not None and len(note_segments) != len(notes)):
        return ()
    content_iter: Final = iter(content_segments)
    note_iter: Final = iter(note_segments)
    return tuple(
        _entry_texts(entry, next(note_iter if commentary is not None and entry.phase == "commentary" else content_iter))
        for entry in entries
    )


def _entry_texts(entry: _MessageEntry, segment: str) -> tuple[str, ...]:
    bounds: Final = accumulate(entry.parts, initial=len(segment) - sum(entry.parts))
    return tuple(segment[start:end] for start, end in pairwise(bounds))


class _StoredReplay(_Frozen):
    commentary: str | None = None
    openai_responses_replay: _Replay


def phased_message_texts(provider_specific_fields: object, content: str) -> tuple[tuple[str, Phase | None], ...]:
    try:
        stored: Final = _StoredReplay.model_validate(provider_specific_fields)
    except ValidationError:
        return ()
    entries: Final = tuple(entry for entry in stored.openai_responses_replay.items if isinstance(entry, _MessageEntry))
    visible: Final = tuple(entry for entry in entries if stored.commentary is None or entry.phase != "commentary")
    if all(entry.phase is None for entry in visible):
        return ()
    segments: Final = _message_segments(visible, content)
    return tuple((segment, entry.phase) for segment, entry in zip(segments, visible))


def _message_item(texts: Sequence[str], phase: Phase | None) -> Mapping[str, object]:
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text} for text in texts],
        **({PHASE_FIELD: phase} if phase else {}),
    }


def _function_call_item(call: _ToolCall) -> Mapping[str, object]:
    namespaced: Final = call.provider_specific_fields or call.function.provider_specific_fields
    namespace: Final = namespaced.namespace if namespaced else None
    return {
        "type": "function_call",
        "call_id": call.id,
        "name": call.function.name,
        "arguments": call.function.arguments,
        **({"namespace": namespace} if namespace else {}),
    }


def _custom_tool_call_item(call: _ToolCall) -> Mapping[str, object]:
    return {
        "type": "custom_tool_call",
        "call_id": call.id,
        "name": call.function.name,
        "input": call.function.arguments,
    }


def _reasoning_item(item: _Reasoning) -> Mapping[str, object]:
    summary: Final = tuple(part.model_dump() for part in item.summary or ())
    return reasoning_input_item(item.id, summary, item.encrypted_content)


@dataclass(frozen=True, slots=True)
class _Resolved:
    message: _ChatMessage
    texts: Mapping[int, tuple[str, ...]]
    tool_searches: tuple[Mapping[str, object], ...]
    persistent_reasoning: tuple[Mapping[str, object], ...]


def _input_item(resolved: _Resolved, position: int, entry: _AnyEntry) -> Mapping[str, object]:
    if isinstance(entry, _MessageEntry):
        return _message_item(resolved.texts[position], entry.phase)
    if isinstance(entry, _PersistentReasoningEntry):
        return dict(resolved.persistent_reasoning[entry.index])
    tool_calls: Final = resolved.message.tool_calls or ()
    match entry.type:
        case "reasoning":
            return _reasoning_item((resolved.message.reasoning_items or ())[entry.index])
        case "function_call":
            return _function_call_item(tool_calls[entry.index])
        case "custom_tool_call":
            return _custom_tool_call_item(tool_calls[entry.index])
        case "tool_search_call" | "tool_search_output":
            return dict(resolved.tool_searches[entry.index])


def _indices_fit(message: _ChatMessage, entries: Sequence[_AnyEntry]) -> bool:
    tool_calls: Final = len(message.tool_calls or ())
    tool_searches: Final = len(_tool_search_entries(message))
    sizes: Final = MappingProxyType(
        {
            "reasoning": len(message.reasoning_items or ()),
            "function_call": tool_calls,
            "custom_tool_call": tool_calls,
            "tool_search_call": tool_searches,
            "tool_search_output": tool_searches,
        }
    )
    indexed: Final = (entry for entry in entries if isinstance(entry, _IndexedEntry))
    persistent: Final = len(_persistent_entries(message))
    return all(entry.index < sizes[entry.type] for entry in indexed) and all(
        entry.index < persistent for entry in entries if isinstance(entry, _PersistentReasoningEntry)
    )


def _resolve(message: _ChatMessage, entries: Sequence[_AnyEntry], replay_tool_search: bool) -> ReplayedTurn | None:
    indexed: Final = tuple(entry for entry in entries if isinstance(entry, _IndexedEntry))
    if not replay_tool_search and any(entry.type in ("tool_search_call", "tool_search_output") for entry in indexed):
        return None
    messages: Final = tuple(entry for entry in entries if isinstance(entry, _MessageEntry))
    calls: Final = tuple(entry for entry in indexed if entry.type in ("function_call", "custom_tool_call"))
    texts: Final = _replay_message_texts(messages, message)
    if len(texts) != len(messages):
        return None
    positions: Final = tuple(position for position, entry in enumerate(entries) if isinstance(entry, _MessageEntry))
    resolved: Final = _Resolved(
        message=message,
        texts=MappingProxyType(dict(zip(positions, texts, strict=True))),
        tool_searches=_tool_search_entries(message),
        persistent_reasoning=_persistent_entries(message),
    )
    tool_calls: Final = message.tool_calls or ()
    return ReplayedTurn(
        items=tuple(_input_item(resolved, position, entry) for position, entry in enumerate(entries)),
        custom_call_ids=frozenset(tool_calls[entry.index].id for entry in calls if entry.type == "custom_tool_call"),
    )


def replay_items(message: object, *, replay_tool_search: bool) -> ReplayedTurn | None:
    chat: Final = _chat_message(message)
    stored: Final = _stored_replay(chat) if chat is not None and chat.role == "assistant" else None
    if chat is None or stored is None or stored.checksum != _checksum(chat, stored.items):
        return None
    if not _indices_fit(chat, stored.items):
        return None
    return _resolve(chat, stored.items, replay_tool_search)
