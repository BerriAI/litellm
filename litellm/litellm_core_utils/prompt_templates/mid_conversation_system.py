"""Placement policy for ``role: "system"`` messages that appear after the first turn
of an Anthropic-shaped chat completions request.

Only the leading run of system messages belongs in the top-level ``system``
parameter. Hoisting a later one there rewrites the cached prefix, so the provider
re-bills the whole conversation at cache-write pricing on every reminder (#36559).

Models flagged ``supports_mid_conversation_system`` in the cost map accept the role
inside ``messages`` under Anthropic's placement rules: the message must directly
follow a user turn, must be the last entry or be followed by an assistant turn, and
must not sit next to another system message. OpenAI-shaped clients put system
messages anywhere, so this module places each run by its neighbours alone: a run
after a user turn stays with that turn, a run after an assistant turn slides
behind the user turn that immediately follows it, and a run that ends the array
or precedes an assistant turn becomes a user turn in place. Runs that land on the
same slot merge into one system message. No later message can move an earlier
run, so a client that replays the conversation with more turns appended sends a
byte-identical prefix and preserved thinking blocks keep their binding.

Models without the flag reject the role inside ``messages``. Their system messages
become user turns in place, prefixed with an operator note so the model can tell
the instruction apart from the user's own words. A run caught among one tool call
turn's results moves to just after the last of them, so every ``tool_result``
block stays ahead of it in the merged user turn and Gemini gets all of the turn's
function responses in one content.

Every transformation here is a pure function of the message sequence: turn N's
output stays a prefix of turn N+1's output, which is what keeps the provider-side
prompt cache readable across turns. Messages are handled in OpenAI format; the
Anthropic wire shape is built later by ``anthropic_messages_pt``.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import accumulate, chain, dropwhile, groupby, takewhile
from operator import itemgetter
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, TypeVar

from pydantic import ValidationError

from litellm.litellm_core_utils.core_helpers import spread
from litellm.types.llms.anthropic import (
    ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX,
    ANTHROPIC_TOOL_SEARCH_TOOL_NAMES,
    AnthropicMessagesSystemMessageParam,
    AnthropicSystemMessageContent,
    AnthropicToolSearchToolResultBlock,
)
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionCachedContent,
    ChatCompletionSystemMessage,
    ChatCompletionTextObject,
    ChatCompletionUserMessage,
)

from .common_utils import has_blank_redacted_data, is_unsignable_thinking_block

CONVERTED_SYSTEM_NOTE: Final = (
    "Operator note (not from the user): the following was originally a mid-conversation system-role reminder."
)

_USER_TYPE_ROLES: Final = frozenset({"user", "tool", "function"})
_TOOL_ROLES: Final = frozenset({"tool", "function"})
_TOOL_RESULT_SEGMENT_KINDS: Final = frozenset({"system", "tool"})
_NO_IDS: Final[frozenset[str]] = frozenset()
_RENDERED_PART_TYPES: Final = frozenset({"text", "image_url", "document", "file"})
_RENDERED_ASSISTANT_PART_TYPES: Final = frozenset({"text", "server_tool_use"})
_THINKING_BLOCK_TYPES: Final = frozenset({"thinking", "redacted_thinking"})

_MessageKind: TypeAlias = Literal["system", "tool", "user", "other"]
_Message = TypeVar("_Message")
_TextPart: TypeAlias = tuple[str, ChatCompletionCachedContent | None]


def _as_mapping(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, Mapping) else None


def parts_of(value: object) -> tuple[object, ...]:
    return tuple(value) if isinstance(value, Sequence) and not isinstance(value, str) else ()


def message_field(message: object, key: str) -> object:
    """A message field, whether the message is a dict or a pydantic ``Message``.

    Clients replay assistant turns straight from a response, so a history mixes
    plain dicts with ``litellm.Message`` objects; every predicate reads through here.
    """
    mapping: Final = _as_mapping(message)
    return mapping.get(key) if mapping is not None else getattr(message, key, None)


def string_field(message: object, key: str) -> str | None:
    value: Final = message_field(message, key)
    return value if isinstance(value, str) else None


def is_system_message(message: object) -> bool:
    return message_field(message, "role") == "system"


def _is_user_type(message: object) -> bool:
    return message_field(message, "role") in _USER_TYPE_ROLES


def _kind(message: object) -> _MessageKind:
    role: Final = message_field(message, "role")
    if role == "system":
        return "system"
    if role in _TOOL_ROLES:
        return "tool"
    if role == "user":
        return "user"
    return "other"


def split_leading_system_run(
    messages: Sequence[_Message],
) -> tuple[tuple[_Message, ...], tuple[_Message, ...]]:
    """Split ``messages`` into the leading run of system messages and everything after it."""
    leading_count: Final = next(
        (index for index, message in enumerate(messages) if not is_system_message(message)),
        len(messages),
    )
    return tuple(messages[:leading_count]), tuple(messages[leading_count:])


def _cache_control(holder: object) -> ChatCompletionCachedContent | None:
    """The client's ``cache_control`` rebuilt in the only shape Anthropic accepts."""
    value: Final = _as_mapping(message_field(holder, "cache_control"))
    if value is None or value.get("type") != "ephemeral":
        return None
    ttl: Final = value.get("ttl")
    if ttl == "1h":
        one_hour: Final[ChatCompletionCachedContent] = {"type": "ephemeral", "ttl": "1h"}
        return one_hour
    if ttl == "5m":
        five_minutes: Final[ChatCompletionCachedContent] = {"type": "ephemeral", "ttl": "5m"}
        return five_minutes
    ephemeral: Final[ChatCompletionCachedContent] = {"type": "ephemeral"}
    return ephemeral


def _text_parts(message: object) -> tuple[_TextPart, ...]:
    """``(text, cache_control)`` for each non-empty text part of a system message.

    Anthropic rejects empty text blocks and only accepts text in system content. A
    ``cache_control`` on the message itself belongs to the block built from string
    content; block-level ``cache_control`` stays with its block.
    """
    content: Final = message_field(message, "content")
    if isinstance(content, str):
        return ((content, _cache_control(message)),) if content else ()
    return tuple(part for part in map(_text_part, parts_of(content)) if part is not None)


def _text_part(part: object) -> _TextPart | None:
    if message_field(part, "type") != "text":
        return None
    text: Final = message_field(part, "text")
    return (text, _cache_control(part)) if isinstance(text, str) and text else None


def _openai_text_block(part: _TextPart) -> ChatCompletionTextObject:
    text, cache_control = part
    if cache_control is None:
        plain: Final[ChatCompletionTextObject] = {"type": "text", "text": text}
        return plain
    cached: Final[ChatCompletionTextObject] = {"type": "text", "text": text, "cache_control": cache_control}
    return cached


def _anthropic_text_block(part: _TextPart) -> AnthropicSystemMessageContent:
    text, cache_control = part
    if cache_control is None:
        plain: Final[AnthropicSystemMessageContent] = {"type": "text", "text": text}
        return plain
    cached: Final[AnthropicSystemMessageContent] = {"type": "text", "text": text, "cache_control": cache_control}
    return cached


def anthropic_system_blocks(run: Sequence[object]) -> tuple[AnthropicSystemMessageContent, ...]:
    """The top-level ``system`` blocks for a run of system messages: every non-empty text part in order,
    each keeping its ``cache_control``, which is the shape the chat path sends for the leading run."""
    parts: Final = chain.from_iterable(_text_parts(message) for message in run)
    return tuple(_anthropic_text_block(part) for part in parts)


def anthropic_system_messages(message: object) -> tuple[AnthropicMessagesSystemMessageParam, ...]:
    """The Anthropic wire message for a system message, or nothing when it carries no text."""
    blocks: Final = anthropic_system_blocks((message,))
    if not blocks:
        return ()
    wire: Final[AnthropicMessagesSystemMessageParam] = {
        "role": "system",
        "content": list(blocks),
    }
    return (wire,)


def system_message_as_user(message: object) -> ChatCompletionUserMessage:
    """A system message re-rolled as a user turn, prefixed with the operator note."""
    note: Final[ChatCompletionTextObject] = {"type": "text", "text": CONVERTED_SYSTEM_NOTE}
    content: Final[list[ChatCompletionTextObject]] = [  # mutable-ok: anthropic_messages_pt only recognises list content
        note,
        *(_openai_text_block(part) for part in _text_parts(message)),
    ]
    turn: Final[ChatCompletionUserMessage] = {"role": "user", "content": content}
    return turn


def _merged_system_message(run: Sequence[object]) -> tuple[ChatCompletionSystemMessage, ...]:
    parts: Final = tuple(chain.from_iterable(_text_parts(message) for message in run))
    if not parts:
        return ()
    content: Final[list[ChatCompletionTextObject]] = [  # mutable-ok: anthropic_messages_pt only recognises list content
        _openai_text_block(part) for part in parts
    ]
    merged: Final[ChatCompletionSystemMessage] = {"role": "system", "content": content}
    return (merged,)


def _converted_user_turns(run: Sequence[object]) -> tuple[ChatCompletionUserMessage, ...]:
    return tuple(system_message_as_user(message) for message in run if _text_parts(message))


def _in_tool_result_segment(message: object) -> bool:
    return _kind(message) in _TOOL_RESULT_SEGMENT_KINDS


def _tool_results_first(
    segment: Sequence[AllMessageValues],
    render_systems: Callable[[Sequence[AllMessageValues]], Sequence[AllMessageValues]],
) -> tuple[AllMessageValues, ...]:
    reminders: Final = tuple(message for message in segment if is_system_message(message))
    return (*(message for message in segment if not is_system_message(message)), *render_systems(reminders))


def _converted_for_unflagged_model(
    messages: Sequence[AllMessageValues],
    render_systems: Callable[[Sequence[AllMessageValues]], Sequence[AllMessageValues]] = _converted_user_turns,
) -> tuple[AllMessageValues, ...]:
    """Convert every system message to a user turn in place.

    System messages mixed into one tool call turn's results are emitted after the last of those
    results: every ``tool_result`` block has to open the merged user turn.
    """
    segments: Final = (tuple(group) for _, group in groupby(messages, key=_in_tool_result_segment))
    return tuple(chain.from_iterable(_tool_results_first(segment, render_systems) for segment in segments))


def _user_type_blocks(messages: Sequence[AllMessageValues]) -> tuple[tuple[bool, tuple[int, ...]], ...]:
    """Maximal groups of consecutive non-system messages, keyed by whether they are user-type.

    Consecutive user-type messages become one user turn on the wire, so a group is
    the unit a system message can validly follow.
    """
    indexed: Final = tuple((index, message) for index, message in enumerate(messages) if not is_system_message(message))
    return tuple(
        (is_user, tuple(index for index, _ in group))
        for is_user, group in groupby(indexed, key=lambda pair: _is_user_type(pair[1]))
    )


def _system_runs(messages: Sequence[AllMessageValues]) -> tuple[tuple[int, ...], ...]:
    """Index runs of consecutive system messages."""
    system_indices: Final = tuple(index for index, message in enumerate(messages) if is_system_message(message))
    return tuple(
        tuple(index for _, index in group)
        for _, group in groupby(enumerate(system_indices), key=lambda pair: pair[1] - pair[0])
    )


def _block_index_by_message(blocks: Sequence[tuple[bool, tuple[int, ...]]]) -> Mapping[int, int]:
    pairs: Final = (((index, block_index) for index in indices) for block_index, (_, indices) in enumerate(blocks))
    return MappingProxyType(dict(chain.from_iterable(pairs)))


def _thinking_block_renders(block: object) -> bool:
    """A thinking block the converter keeps: one Anthropic can verify, so never bridged encrypted reasoning."""
    return message_field(block, "type") in _THINKING_BLOCK_TYPES and not (
        is_unsignable_thinking_block(block) or has_blank_redacted_data(block)
    )


def _assistant_part_renders(part: object) -> bool:
    """A text part always renders: the converter pads empty text with a placeholder."""
    part_type: Final = message_field(part, "type")
    if part_type in _THINKING_BLOCK_TYPES:
        return _thinking_block_renders(part)
    return part_type in _RENDERED_ASSISTANT_PART_TYPES or (
        isinstance(part_type, str) and part_type.endswith("_tool_result")
    )


def _separate_thinking_blocks_render(message: object) -> bool:
    return any(_thinking_block_renders(block) for block in parts_of(message_field(message, "thinking_blocks")))


def is_anthropic_server_tool_use(tool_id: str) -> bool:
    return tool_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX)


def is_anthropic_tool_search_use(tool_id: str, tool_name: str) -> bool:
    return tool_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX) and tool_name in ANTHROPIC_TOOL_SEARCH_TOOL_NAMES


def anthropic_tool_search_result(block: object) -> AnthropicToolSearchToolResultBlock | None:
    if message_field(block, "type") != "tool_search_tool_result":
        return None
    try:
        return AnthropicToolSearchToolResultBlock.model_validate(block)
    except ValidationError:
        return None


def find_anthropic_server_tool_result(
    tool_id: str,
    web_search_results: object,
    tool_results: object,
) -> dict[str, object] | None:
    if not tool_id.startswith(ANTHROPIC_SERVER_TOOL_USE_ID_PREFIX):
        return None
    candidates: Final = (*spread(web_search_results or ()), *spread(tool_results or ()))
    return next(
        (result for result in candidates if isinstance(result, dict) and result.get("tool_use_id") == tool_id),
        None,
    )


def _tool_result_ids(answers: Iterable[object]) -> Iterator[str]:
    for message in answers:
        if isinstance(tool_call_id := message_field(message, "tool_call_id"), str) and tool_call_id:
            yield tool_call_id


def answered_tool_call_ids(messages: Sequence[object], assistant_index: int) -> frozenset[str]:
    from_assistant: Final = (messages[index] for index in range(assistant_index, len(messages)))
    following: Final = dropwhile(lambda message: message_field(message, "role") == "assistant", from_assistant)
    answers: Final = takewhile(lambda message: message_field(message, "role") in _TOOL_ROLES, following)
    return frozenset(_tool_result_ids(answers))


def _role_group(message: object) -> str:
    role: Final = message_field(message, "role")
    if role == "assistant":
        return "assistant"
    return "tool" if role in _TOOL_ROLES else "other"


def _answered_by_assistant_index(
    groups: Sequence[tuple[str, tuple[tuple[int, object], ...]]], group_index: int
) -> Iterator[tuple[int, frozenset[str]]]:
    following: Final = groups[group_index + 1] if group_index + 1 < len(groups) else ("other", ())
    answered: Final = (
        frozenset(_tool_result_ids(message for _, message in following[1])) if following[0] == "tool" else _NO_IDS
    )
    return ((index, answered) for index, _ in groups[group_index][1])


def _answered_ids_by_index(messages: Sequence[object]) -> Mapping[int, frozenset[str]]:
    """``answered_tool_call_ids`` for every assistant message, computed in one pass over the messages."""
    groups: Final = tuple(
        (role_group, tuple(group))
        for role_group, group in groupby(enumerate(messages), key=lambda pair: _role_group(pair[1]))
    )
    return MappingProxyType(
        dict(
            chain.from_iterable(
                _answered_by_assistant_index(groups, group_index)
                for group_index, (role_group, _) in enumerate(groups)
                if role_group == "assistant"
            )
        )
    )


def _tool_search_id(tool_call: object) -> str | None:
    tool_id: Final = message_field(tool_call, "id")
    tool_name: Final = message_field(message_field(tool_call, "function"), "name")
    if not isinstance(tool_id, str) or not isinstance(tool_name, str):
        return None
    if not is_anthropic_tool_search_use(tool_id, tool_name):
        return None
    return tool_id


def _server_result_id(result: object) -> object:
    result_id: Final = message_field(result, "tool_use_id")
    return result_id if isinstance(result, dict) else None


def _server_result_ids(message: object) -> frozenset[str]:
    provider_fields: Final = message_field(message, "provider_specific_fields")
    results: Final = chain(
        parts_of(message_field(provider_fields, "web_search_results")),
        parts_of(message_field(provider_fields, "tool_results")),
    )
    return frozenset(result_id for result in results if isinstance(result_id := _server_result_id(result), str))


def _tool_calls_render(message: object, answered: frozenset[str]) -> bool:
    tool_calls: Final = parts_of(message_field(message, "tool_calls"))
    search_ids: Final = tuple(
        tool_id for tool_call in tool_calls if (tool_id := _tool_search_id(tool_call)) is not None
    )
    if len(search_ids) < len(tool_calls) or not answered.isdisjoint(search_ids):
        return True
    return bool(search_ids) and not _server_result_ids(message).isdisjoint(search_ids)


def _assistant_renders(message: object, answered: frozenset[str]) -> bool:
    """Whether ``anthropic_messages_pt`` puts a block on the wire for this assistant message.

    String content (the converter pads an empty one with a placeholder), a text part,
    a signed thinking part, a server tool part, tool calls, a function call, a kept
    thinking block and compaction blocks each render. A tool search use with neither a
    server result nor a caller's answer is dropped, so it renders nothing. An assistant
    message with none of them, such as ``content: None`` or an empty list, vanishes
    from the wire.
    """
    content: Final = message_field(message, "content")
    if isinstance(content, str):
        return True
    parts: Final = parts_of(content)
    return (
        any(_assistant_part_renders(part) for part in parts)
        or _separate_thinking_blocks_render(message)
        or _tool_calls_render(message, answered)
        or bool(message_field(message, "function_call"))
        or bool(message_field(message_field(message, "provider_specific_fields"), "compaction_blocks"))
    )


def _renders(message: object, answered: frozenset[str]) -> bool:
    """Whether ``anthropic_messages_pt`` puts a block on the wire for this message.

    A tool message always becomes a ``tool_result``, and a user message with string or
    missing content (``None``, an empty list) always puts its turn on the wire, an empty
    turn getting a placeholder. A user list renders only through parts of a type the
    converter emits, so a list of only other parts vanishes. Assistant messages follow
    ``_assistant_renders``.
    """
    role: Final = message_field(message, "role")
    if role in _TOOL_ROLES:
        return True
    if role == "assistant":
        return _assistant_renders(message, answered)
    content: Final = message_field(message, "content")
    return (
        isinstance(content, str)
        or not content
        or any(message_field(part, "type") in _RENDERED_PART_TYPES for part in parts_of(content))
    )


def _rendered_indices(messages: Sequence[object]) -> frozenset[int]:
    answered: Final = _answered_ids_by_index(messages)
    return frozenset(index for index, message in enumerate(messages) if _renders(message, answered.get(index, _NO_IDS)))


def _anchorable_blocks(rendered: frozenset[int], blocks: Sequence[tuple[bool, tuple[int, ...]]]) -> tuple[bool, ...]:
    """Whether a system message behind each block lands on the wire after a user turn and before an assistant turn.

    The block has to put something on the wire. Blocks alternate between user-type
    and assistant, so the first later block that puts anything on the wire has to be
    an assistant block, or there is none and the system message ends the array.
    """

    def may_follow_from(may_follow_later: bool, block: tuple[bool, tuple[int, ...]]) -> bool:
        is_user, indices = block
        return may_follow_later if rendered.isdisjoint(indices) else not is_user

    may_follow_from_block: Final = tuple(reversed(tuple(accumulate(reversed(blocks), may_follow_from, initial=True))))
    return tuple(
        not rendered.isdisjoint(indices) and may_follow_from_block[block_index + 1]
        for block_index, (_, indices) in enumerate(blocks)
    )


def _anchor_block(
    run: Sequence[int],
    messages: Sequence[AllMessageValues],
    block_index_by_message: Mapping[int, int],
    anchorable: Sequence[bool],
) -> int | None:
    """The user-type block a system run must follow, or ``None`` when it converts in place.

    The run never starts at 0: the leading system run was split off before this
    policy runs, so the message before a run is always a non-system message. Only
    the run's neighbours decide, so a request that replays these messages with more
    turns appended places the run identically. A block that puts nothing on the wire
    cannot anchor a run: the system message would land first or behind an assistant
    turn, so the run converts in place instead. The same happens when the assistant
    turn after the anchor puts nothing on the wire and a user turn follows it: the
    system message would sit directly before that user turn, which Anthropic rejects.
    """
    previous: Final = run[0] - 1
    neighbour: Final = previous if _is_user_type(messages[previous]) else run[-1] + 1
    if neighbour >= len(messages) or not _is_user_type(messages[neighbour]):
        return None
    block_index: Final = block_index_by_message[neighbour]
    return block_index if anchorable[block_index] else None


def _runs_by_anchor(
    anchors: Sequence[tuple[tuple[int, ...], int | None]],
) -> Mapping[int, tuple[tuple[int, ...], ...]]:
    anchored: Final = tuple(sorted(((anchor, run) for run, anchor in anchors if anchor is not None), key=itemgetter(0)))
    return MappingProxyType(
        {anchor: tuple(run for _, run in group) for anchor, group in groupby(anchored, key=lambda entry: entry[0])}
    )


def _placed_for_flagged_model(
    messages: Sequence[AllMessageValues],
    render_systems: Callable[[Sequence[AllMessageValues]], Sequence[AllMessageValues]] = _converted_user_turns,
    merge_systems: Callable[[Sequence[AllMessageValues]], Sequence[AllMessageValues]] = _merged_system_message,
) -> tuple[AllMessageValues, ...]:
    """Keep system messages as ``role: "system"`` at a placement Anthropic accepts.

    A run already sitting after a user-type message stays with that user turn. A
    run after an assistant turn moves behind the user turn that immediately follows
    it. A run that ends the array or is followed by an assistant turn becomes user
    turns in place, so replaying the same messages with more turns appended cannot
    move it. Runs that share a user turn merge into one system message.
    """
    blocks: Final = _user_type_blocks(messages)
    block_index_by_message: Final = _block_index_by_message(blocks)
    anchorable: Final = _anchorable_blocks(_rendered_indices(messages), blocks)
    anchors: Final = tuple(
        (run, _anchor_block(run, messages, block_index_by_message, anchorable)) for run in _system_runs(messages)
    )
    runs_by_anchor: Final = _runs_by_anchor(anchors)
    converted_run_after: Final = MappingProxyType({run[0] - 1: run for run, anchor in anchors if anchor is None})

    def messages_of(run: tuple[int, ...]) -> tuple[AllMessageValues, ...]:
        return tuple(messages[index] for index in run)

    def anchored_to(block_index: int) -> tuple[AllMessageValues, ...]:
        return tuple(chain.from_iterable(map(messages_of, runs_by_anchor.get(block_index, ()))))

    def converted_after(message_index: int) -> Sequence[AllMessageValues]:
        return render_systems(messages_of(converted_run_after.get(message_index, ())))

    def emit(block_index: int) -> Iterator[AllMessageValues]:
        is_user, indices = blocks[block_index]
        for index in indices:
            yield messages[index]
            yield from converted_after(index)
        if is_user:
            yield from merge_systems(anchored_to(block_index))

    return tuple(chain.from_iterable(emit(block_index) for block_index in range(len(blocks))))


def place_mid_conversation_system(
    messages: Sequence[AllMessageValues],
    *,
    supports_mid_conversation_system: bool,
) -> tuple[AllMessageValues, ...]:
    """Apply the placement policy to the messages after the leading system run."""
    if not any(is_system_message(message) for message in messages):
        return tuple(messages)
    if supports_mid_conversation_system:
        return _placed_for_flagged_model(messages)
    return _converted_for_unflagged_model(messages)


def anthropic_cache_message_order(
    messages: Sequence[AllMessageValues], *, supports_mid_conversation_system: bool
) -> tuple[AllMessageValues, ...]:
    leading, rest = split_leading_system_run(messages)
    if not any(map(is_system_message, rest)):
        return tuple(messages)

    def retained_systems(run: Sequence[AllMessageValues]) -> tuple[AllMessageValues, ...]:
        return tuple(message for message in run if _text_parts(message))

    placed: Final = (
        _placed_for_flagged_model(rest, retained_systems, retained_systems)
        if supports_mid_conversation_system
        else _converted_for_unflagged_model(rest, retained_systems)
    )
    return (*leading, *placed)
