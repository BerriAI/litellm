from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import accumulate, chain, pairwise
from typing import Annotated, Final, Literal, TypeAlias

from pydantic import Field, NonNegativeInt, TypeAdapter, ValidationError

from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_items,
    attribute_or_none,
    iter_items,
)
from litellm.litellm_core_utils.hidden_params import get_or_create_hidden_params
from litellm.types.llms.anthropic import ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX
from litellm.types.utils import ChatCompletionMessageCustomToolCall, ChatCompletionMessageToolCall, Message

THINKING_TEXT_LAYOUT_KEY: Final = "thinking_text_layout"

_WEB_SEARCH_CALLS_KEY: Final = "web_search_calls"
_WEB_SEARCH_RESULTS_KEY: Final = "web_search_results"
_TOOL_RESULTS_KEY: Final = "tool_results"
_HOSTED_RESULT_KEYS: Final = (_WEB_SEARCH_RESULTS_KEY, _TOOL_RESULTS_KEY)


@dataclass(frozen=True, slots=True)
class ThinkingRun:
    blocks: NonNegativeInt
    chars: NonNegativeInt
    type: Literal["thinking"] = "thinking"


@dataclass(frozen=True, slots=True)
class TextRun:
    chars: NonNegativeInt
    type: Literal["text"] = "text"


@dataclass(frozen=True, slots=True)
class SearchRun:
    call_id: str
    type: Literal["search"] = "search"


@dataclass(frozen=True, slots=True)
class ToolCallRun:
    call_id: str
    type: Literal["tool_call"] = "tool_call"


LayoutRun: TypeAlias = ThinkingRun | TextRun | SearchRun | ToolCallRun
ThinkingTextLayout: TypeAlias = tuple[LayoutRun, ...]


def call_run(call_id: str) -> SearchRun | ToolCallRun:
    if call_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX):
        return SearchRun(call_id=call_id)
    return ToolCallRun(call_id=call_id)


_LAYOUT_ADAPTER: Final = TypeAdapter(tuple[Annotated[LayoutRun, Field(discriminator="type")], ...])


def _is_empty(run: LayoutRun) -> bool:
    match run:
        case ThinkingRun(blocks=blocks, chars=chars):
            return blocks == 0 and chars == 0
        case TextRun(chars=chars):
            return chars == 0
        case SearchRun() | ToolCallRun():
            return False


def _merged(first: LayoutRun, second: LayoutRun) -> LayoutRun | None:
    match first, second:
        case ThinkingRun(), ThinkingRun():
            return ThinkingRun(blocks=first.blocks + second.blocks, chars=first.chars + second.chars)
        case TextRun(), TextRun():
            return TextRun(chars=first.chars + second.chars)
        case _:
            return None


def extend_layout(layout: ThinkingTextLayout, run: LayoutRun) -> ThinkingTextLayout:
    if _is_empty(run):
        return layout
    merged: Final = _merged(layout[-1], run) if layout else None
    if merged is None:
        return (*layout, run)
    return (*layout[:-1], merged)


def _text_follows_a_tool_call(layout: ThinkingTextLayout) -> bool:
    return any(isinstance(run, ToolCallRun) and isinstance(after, TextRun) for run, after in pairwise(layout))


def interleaved_layout(runs: Iterable[LayoutRun]) -> ThinkingTextLayout | None:
    layout: Final[ThinkingTextLayout] = reduce(extend_layout, runs, ())
    if _text_follows_a_tool_call(layout):
        return layout
    first_thinking: Final = next((index for index, run in enumerate(layout) if isinstance(run, ThinkingRun)), None)
    if first_thinking is None:
        return layout if any(isinstance(run, SearchRun) for run in layout) else None
    if first_thinking == 0 and not any(isinstance(run, ThinkingRun | SearchRun) for run in layout[1:]):
        return None
    return layout


def _merged_replay_position(run: LayoutRun, web_search_ids: frozenset[str]) -> int:
    match run:
        case SearchRun(call_id=call_id) if call_id in web_search_ids:
            return 0
        case TextRun():
            return 1
        case _:
            return 2


def merged_replay_keeps_order(fields: Mapping[str, object] | None) -> bool:
    layout: Final = read_thinking_text_layout(fields)
    if layout is None:
        return True
    if any(isinstance(run, ThinkingRun) for run in layout):
        return False
    choices: Final = as_object_list(_field(fields, "choices")) or ()
    web_search_ids: Final = frozenset(
        chain.from_iterable(_web_search_call_ids(_field(choice, "message")) for choice in choices)
    )
    positions: Final = tuple(_merged_replay_position(run, web_search_ids) for run in layout)
    return all(before <= after for before, after in pairwise(positions))


def _run_json(run: LayoutRun) -> Mapping[str, str | int]:
    match run:
        case ThinkingRun(blocks=blocks, chars=chars):
            return {"type": run.type, "blocks": blocks, "chars": chars}
        case TextRun(chars=chars):
            return {"type": run.type, "chars": chars}
        case SearchRun(call_id=call_id) | ToolCallRun(call_id=call_id):
            return {"type": run.type, "call_id": call_id}


def layout_hidden_param(layout: ThinkingTextLayout) -> tuple[Mapping[str, str | int], ...]:
    return tuple(map(_run_json, layout))


def read_thinking_text_layout(fields: Mapping[str, object] | None) -> ThinkingTextLayout | None:
    if fields is None or THINKING_TEXT_LAYOUT_KEY not in fields:
        return None
    try:
        validated: Final = _LAYOUT_ADAPTER.validate_python(fields[THINKING_TEXT_LAYOUT_KEY])
    except ValidationError:
        return None
    return interleaved_layout(validated)


def _field(source: object, name: str) -> object:
    fields: Final = as_str_mapping(source)
    return fields.get(name) if fields is not None else attribute_or_none(source, name)


def _is_whole_thinking_block(block: object) -> bool:
    fields: Final = as_str_mapping(block)
    return fields is not None and bool(fields.get("signature") or fields.get("data"))


def delta_thinking_run(delta: object) -> ThinkingRun:
    blocks: Final = _field(delta, "thinking_blocks")
    reasoning: Final = _field(delta, "reasoning_content")
    return ThinkingRun(
        blocks=sum(map(_is_whole_thinking_block, iter_items(blocks) if blocks else ())),
        chars=len(reasoning) if isinstance(reasoning, str) else 0,
    )


def _started_tool_call_ids(delta: object, searched: frozenset[str]) -> tuple[str, ...]:
    call_ids: Final = (_field(call, "id") for call in _tool_calls(delta))
    return tuple(call_id for call_id in call_ids if isinstance(call_id, str) and call_id and call_id not in searched)


def _delta_runs(delta: object, started_searches: Sequence[str], searched: frozenset[str]) -> tuple[LayoutRun, ...]:
    content: Final = _field(delta, "content")
    return (
        delta_thinking_run(delta),
        TextRun(chars=len(content) if isinstance(content, str) else 0),
        *map(SearchRun, started_searches),
        *map(ToolCallRun, _started_tool_call_ids(delta, searched)),
    )


def _provider_fields(delta: object) -> Mapping[str, object]:
    return as_str_mapping(_field(delta, "provider_specific_fields")) or {}


def _web_search_call_ids(delta: object) -> tuple[str, ...]:
    return tuple(as_str_mapping(_provider_fields(delta).get(_WEB_SEARCH_CALLS_KEY)) or ())


def _tool_calls(delta: object) -> Sequence[object]:
    return as_object_list(_field(delta, "tool_calls")) or ()


def _server_tool_call_ids(delta: object) -> tuple[str, ...]:
    call_ids: Final = (_field(call, "id") for call in _tool_calls(delta))
    return tuple(
        call_id
        for call_id in call_ids
        if isinstance(call_id, str) and call_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX)
    )


def _hosted_tool_call_ids(delta: object) -> tuple[str, ...]:
    web_search_ids: Final = _web_search_call_ids(delta)
    return (*web_search_ids, *(call_id for call_id in _server_tool_call_ids(delta) if call_id not in web_search_ids))


def _started_searches(seen: frozenset[str], call_ids: Sequence[str]) -> tuple[str, ...]:
    return tuple(call_id for call_id in call_ids if call_id not in seen)


def _with_searches(seen: frozenset[str], call_ids: Sequence[str]) -> frozenset[str]:
    return seen.union(call_ids)


def _first_choice_delta(chunk: object) -> object:
    choices: Final = as_object_list(_field(chunk, "choices"))
    return _field(choices[0], "delta") if choices else None


def streamed_layout(chunks: Iterable[object]) -> ThinkingTextLayout | None:
    deltas: Final = tuple(delta for delta in map(_first_choice_delta, chunks) if delta is not None)
    search_ids: Final = tuple(map(_hosted_tool_call_ids, deltas))
    seen_before: Final = tuple(accumulate(search_ids, _with_searches, initial=frozenset[str]()))
    searched: Final = seen_before[-1]
    started: Final = tuple(map(_started_searches, seen_before, search_ids))
    return interleaved_layout(
        chain.from_iterable(_delta_runs(delta, starts, searched) for delta, starts in zip(deltas, started, strict=True))
    )


def _delta_text(chunk: object) -> str:
    content: Final = _field(_first_choice_delta(chunk), "content")
    return content if isinstance(content, str) else ""


def streamed_text(chunks: Iterable[object]) -> str:
    return "".join(map(_delta_text, chunks))


def _assembled_message_may_split(response: object) -> bool:
    choices: Final = as_object_list(_field(response, "choices"))
    message: Final = _field(choices[0], "message") if choices else None
    return bool(
        _field(message, "reasoning_content")
        or _field(message, "thinking_blocks")
        or _hosted_tool_call_ids(message)
        or (_field(message, "tool_calls") and _field(message, "content"))
    )


def record_streamed_layout(response: object, chunks: Iterable[object]) -> None:
    layout: Final = streamed_layout(chunks) if _assembled_message_may_split(response) else None
    if layout is not None:
        get_or_create_hidden_params(response)[THINKING_TEXT_LAYOUT_KEY] = layout_hidden_param(layout)


def logged_with_layout(logged: object, hidden_params: Mapping[str, object] | None) -> object:
    layout: Final = read_thinking_text_layout(hidden_params)
    fields: Final = as_str_mapping(logged)
    if layout is None or fields is None:
        return logged
    choices: Final = as_object_list(fields.get("choices"))
    choice: Final = as_str_mapping(choices[0]) if choices is not None and len(choices) == 1 else None
    message: Final = as_str_mapping(choice.get("message")) if choice is not None else None
    if choice is None or message is None:
        return logged
    provider_fields: Final = as_str_mapping(message.get("provider_specific_fields")) or {}
    logged_layout: Final = [dict(run) for run in layout_hidden_param(layout)]
    return {
        **fields,
        "choices": [
            {
                **choice,
                "message": {
                    **message,
                    "provider_specific_fields": {**provider_fields, THINKING_TEXT_LAYOUT_KEY: logged_layout},
                },
            }
        ],
    }


_RunSizes: TypeAlias = tuple[int, int, int, int]


def _run_sizes(run: LayoutRun) -> _RunSizes:
    match run:
        case ThinkingRun(blocks=blocks, chars=chars):
            return blocks, chars, 0, 0
        case TextRun(chars=chars):
            return 0, 0, chars, 0
        case SearchRun():
            return 0, 0, 0, 0
        case ToolCallRun():
            return 0, 0, 0, 1


def _summed(first: _RunSizes, second: _RunSizes) -> _RunSizes:
    return first[0] + second[0], first[1] + second[1], first[2] + second[2], first[3] + second[3]


def _thinking_text(blocks: Sequence[Mapping[str, object]]) -> str:
    return "".join(text for text in (block.get("thinking") for block in blocks) if isinstance(text, str))


@dataclass(frozen=True, slots=True)
class _MessageParts:
    thinking_blocks: tuple[Mapping[str, object], ...]
    reasoning: str
    content: str
    tool_calls: tuple[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall, ...]

    def sizes(self) -> _RunSizes:
        return len(self.thinking_blocks), len(self.reasoning), len(self.content), len(self.tool_calls)


def _message_parts(message: Message, searched: frozenset[str]) -> _MessageParts | None:
    content: Final = message.content or ""
    reasoning: Final = attribute_or_none(message, "reasoning_content") or ""
    blocks: Final = tuple(map(as_str_mapping, attribute_items(message, "thinking_blocks")))
    thinking_blocks: Final = tuple(block for block in blocks if block is not None)
    return (
        _MessageParts(
            thinking_blocks=thinking_blocks,
            reasoning=reasoning,
            content=content,
            tool_calls=tuple(call for call in message.tool_calls or () if call.id not in searched),
        )
        if isinstance(reasoning, str) and len(thinking_blocks) == len(blocks)
        else None
    )


def _run_message(message: Message, parts: _MessageParts, run: LayoutRun, end: _RunSizes) -> Message | None:
    blocks_end, reasoning_end, content_end, tool_calls_end = end
    match run:
        case ThinkingRun(blocks=blocks, chars=chars):
            run_blocks: Final = parts.thinking_blocks[blocks_end - blocks : blocks_end]
            run_reasoning: Final = parts.reasoning[reasoning_end - chars : reasoning_end]
            if blocks and _thinking_text(run_blocks) != run_reasoning:
                return None
            return message.model_copy(update={"thinking_blocks": list(run_blocks), "reasoning_content": run_reasoning})
        case TextRun(chars=chars):
            return message.model_copy(update={"content": parts.content[content_end - chars : content_end]})
        case SearchRun():
            return message
        case ToolCallRun(call_id=call_id):
            tool_call: Final = parts.tool_calls[tool_calls_end - 1]
            return message.model_copy(update={"tool_calls": [tool_call]}) if tool_call.id == call_id else None


def split_message_by_layout(
    message: Message, layout: ThinkingTextLayout
) -> tuple[tuple[LayoutRun, Message], ...] | None:
    parts: Final = _message_parts(message, _search_ids(layout))
    ends: Final = tuple(accumulate((_run_sizes(run) for run in layout), _summed))
    if parts is None or not ends or ends[-1] != parts.sizes():
        return None
    run_messages: Final = tuple(_run_message(message, parts, run, end) for run, end in zip(layout, ends, strict=True))
    split: Final = tuple(
        (run, run_message) for run, run_message in zip(layout, run_messages, strict=True) if run_message is not None
    )
    return split if len(split) == len(layout) else None


def _search_ids(runs: Iterable[LayoutRun]) -> frozenset[str]:
    return frozenset(run.call_id for run in runs if isinstance(run, SearchRun))


def _search_results(fields: Mapping[str, object], name: str, call_ids: frozenset[str]) -> tuple[object, ...]:
    results: Final = as_object_list(fields.get(name)) or ()
    return tuple(result for result in results if _field(result, "tool_use_id") in call_ids)


def _turn_message(message: Message, turn: Sequence[tuple[LayoutRun, Message]], is_last: bool) -> Message:
    thinking: Final = next((run_message for run, run_message in turn if isinstance(run, ThinkingRun)), None)
    text: Final = next((run_message for run, run_message in turn if isinstance(run, TextRun)), None)
    thinking_blocks: Final = thinking.thinking_blocks if thinking is not None else None
    reasoning: Final = thinking.reasoning_content if thinking is not None else None
    content: Final = text.content if text is not None else None
    fields: Final = as_str_mapping(attribute_or_none(message, "provider_specific_fields")) or {}
    call_ids: Final = _search_ids(run for run, _ in turn)
    found: Final = {name: list(_search_results(fields, name, call_ids)) for name in _HOSTED_RESULT_KEYS}
    results: Final = {name: items for name, items in found.items() if items}
    searches: Final = (call for call in message.tool_calls or () if call.id in call_ids)
    client_calls: Final = (run_message.tool_calls or () for run, run_message in turn if isinstance(run, ToolCallRun))
    tool_calls: Final = list(chain(searches, chain.from_iterable(client_calls)))
    if not is_last:
        return Message(
            content=content,
            thinking_blocks=thinking_blocks,
            reasoning_content=reasoning,
            tool_calls=tool_calls,
            provider_specific_fields=results or None,
        )
    return message.model_copy(
        update={
            "thinking_blocks": thinking_blocks,
            "reasoning_content": reasoning,
            "content": content,
            "tool_calls": tool_calls or None,
            "provider_specific_fields": {
                **{name: value for name, value in fields.items() if name not in _HOSTED_RESULT_KEYS},
                **results,
            },
        }
    )


def _starts_turn(previous: LayoutRun | None, run: LayoutRun) -> bool:
    return (
        previous is None
        or isinstance(run, ThinkingRun | SearchRun)
        or isinstance(previous, SearchRun)
        or (isinstance(run, TextRun) and isinstance(previous, ToolCallRun))
    )


def replay_messages(message: Message) -> tuple[Message, ...]:
    layout: Final = read_thinking_text_layout(as_str_mapping(attribute_or_none(message, "provider_specific_fields")))
    run_messages: Final = split_message_by_layout(message, layout) if layout is not None else None
    if layout is None or run_messages is None:
        return (message,)
    starts: Final = tuple(
        index for index, (previous, run) in enumerate(zip((None, *layout), layout)) if _starts_turn(previous, run)
    )
    turns: Final = tuple(run_messages[start:end] for start, end in pairwise((*starts, len(run_messages))))
    return tuple(_turn_message(message, turn, index == len(turns) - 1) for index, turn in enumerate(turns))
