"""Conversations whose history was written somewhere else: by an older release, by another model, or on a socket.

Clients keep a conversation across gateway upgrades and router fallbacks, so the history LiteLLM replays to the launch
model can hold turns in a shape the current release no longer writes, or turns another model wrote."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain, groupby
from typing import Final, Protocol, cast

import anthropic
import openai
from anthropic.types import MessageParam
from e2e_metadata import STEPS, step
from model_launch.launch_models import LAUNCH_MODELS, LaunchRoute, Switch
from model_launch.launch_params import GatewayRelease, KnownFailure
from model_launch.conversations import (
    MAX_OUTPUT_TOKENS,
    MAX_REQUESTS_PER_TURN,
    NO_CHAT_TURN,
    NO_MESSAGES_TURN,
    NO_RESPONSES_TURN,
    RESPONSES_REASONING,
    RESPONSES_TOOL,
    USER_TURNS,
    ShapeNotProduced,
    ChatTurn,
    Conversation,
    ConversationStalled,
    MessagesTurn,
    ModelRefused,
    ResponsesTurn,
    chat_turn,
    fresh_units,
    messages_turn,
    refused,
    responses_turn,
    retry_model_choice,
    tool_result,
)
from openai.resources.responses.responses import ResponsesConnection
from openai.types.chat import ChatCompletionMessageParam
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseInputItemParam,
)
from pydantic import TypeAdapter

TOOL_AGAIN_TURN: Final = (
    "Call get_inventory for the first warehouse you checked once more, then tell me in one sentence whether the "
    "number of units changed."
)
UPGRADE_TURN: Final = 3
SWITCH_TURN: Final = 2

_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON_OBJECTS: Final = TypeAdapter(tuple[dict[str, object], ...])
_OUTPUT_ITEM_TYPES: Final = frozenset({"reasoning", "message", "function_call"})
_THINKING_BLOCK_TYPES: Final = frozenset({"thinking", "redacted_thinking"})


class _Turn(Protocol):
    @property
    def tool_calls(self) -> int: ...

    @property
    def text(self) -> str: ...


class _HttpTurn(_Turn, Protocol):
    @property
    def recovered_provider_errors(self) -> int: ...


def _without_text_offset(block: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in block.items() if key != "text_offset"}


def _chat_message_before_text_offsets(message: ChatCompletionMessageParam) -> ChatCompletionMessageParam:
    fields: Final = _JSON_OBJECT.validate_python(message)
    if "thinking_blocks" not in fields:
        return message
    blocks: Final = _JSON_OBJECTS.validate_python(fields["thinking_blocks"])
    return cast(ChatCompletionMessageParam, {**fields, "thinking_blocks": [_without_text_offset(b) for b in blocks]})


def chat_history_before_text_offsets(
    history: Sequence[ChatCompletionMessageParam],
) -> tuple[ChatCompletionMessageParam, ...]:
    """Releases before #60994 wrote no `text_offset` on a thinking block, so every block replayed ahead of the text."""
    return tuple(_chat_message_before_text_offsets(message) for message in history)


def chat_history_rewrites_a_tool_turn(history: Sequence[ChatCompletionMessageParam]) -> bool:
    """A binding Claude model rejects a misplaced block on a turn that calls a tool, while a text answer can lose it."""
    return any(
        _chat_message_before_text_offsets(message) != message
        for message in history
        if "tool_calls" in _JSON_OBJECT.validate_python(message)
    )


def _thinking_first(message: MessageParam) -> MessageParam:
    fields: Final = _JSON_OBJECT.validate_python(message)
    content: Final = fields.get("content")
    if fields.get("role") != "assistant" or isinstance(content, str):
        return message
    blocks: Final = _JSON_OBJECTS.validate_python(content)
    thinking: Final = tuple(block for block in blocks if block.get("type") in _THINKING_BLOCK_TYPES)
    rest: Final = tuple(block for block in blocks if block.get("type") not in _THINKING_BLOCK_TYPES)
    return cast(MessageParam, {**fields, "content": [*thinking, *rest]})


def messages_history_before_written_order(history: Sequence[MessageParam]) -> tuple[MessageParam, ...]:
    """Releases before #61118 answered a Bedrock Claude turn on /v1/messages with every thinking block ahead of its
    text, wherever Claude wrote the block."""
    return tuple(map(_thinking_first, history))


def _calls_a_messages_tool(message: MessageParam) -> bool:
    content: Final = _JSON_OBJECT.validate_python(message).get("content")
    return not isinstance(content, str) and any(
        block.get("type") == "tool_use" for block in _JSON_OBJECTS.validate_python(content)
    )


def messages_history_rewrites_a_tool_turn(history: Sequence[MessageParam]) -> bool:
    return any(_thinking_first(message) != message for message in history if _calls_a_messages_tool(message))


def _is_output_item(item: ResponseInputItemParam) -> bool:
    fields: Final = _JSON_OBJECT.validate_python(item)
    return fields.get("type") in _OUTPUT_ITEM_TYPES and fields.get("role") != "user"


def _signed_blocks(reasoning: Mapping[str, object]) -> tuple[dict[str, object], ...] | None:
    """The blocks LiteLLM keeps as a JSON array in `encrypted_content`, or None for an OpenAI item it cannot read."""
    content: Final = reasoning.get("encrypted_content")
    if content is None:
        return ()
    try:
        return _JSON_OBJECTS.validate_json(str(content))
    except ValueError:
        return None


def _summary_parts(reasoning: Mapping[str, object]) -> tuple[dict[str, object], ...]:
    return _JSON_OBJECTS.validate_python(reasoning.get("summary", ()))


def _message_text(message: Mapping[str, object]) -> str:
    return "".join(str(part.get("text", "")) for part in _JSON_OBJECTS.validate_python(message.get("content", ())))


def _needs_merging(fields: Sequence[Mapping[str, object]], blocks: Sequence[Mapping[str, object]]) -> bool:
    kinds: Final = tuple(str(item.get("type")) for item in fields)
    reasoning_after_text: Final = "message" in kinds and "reasoning" in kinds[kinds.index("message") :]
    return (
        kinds.count("reasoning") > 1
        or kinds.count("message") > 1
        or reasoning_after_text
        or any("text_offset" in block for block in blocks)
    )


def _merged_output(items: Sequence[ResponseInputItemParam]) -> tuple[ResponseInputItemParam, ...]:
    fields: Final = tuple(_JSON_OBJECT.validate_python(item) for item in items)
    reasoning: Final = tuple(item for item in fields if item.get("type") == "reasoning")
    messages: Final = tuple(item for item in fields if item.get("type") == "message")
    calls: Final = tuple(item for item in fields if item.get("type") == "function_call")
    signed: Final = tuple(_signed_blocks(item) for item in reasoning)
    readable: Final = tuple(blocks for blocks in signed if blocks is not None)
    blocks: Final = tuple(chain.from_iterable(readable))
    if len(readable) < len(signed) or not _needs_merging(fields, blocks):
        return tuple(items)
    merged_reasoning: Final = tuple(
        {
            **reasoning[0],
            "summary": list(chain.from_iterable(map(_summary_parts, reasoning))),
            **(
                {"encrypted_content": json.dumps([_without_text_offset(b) for b in blocks], separators=(",", ":"))}
                if blocks
                else {}
            ),
        }
        for _ in reasoning[:1]
    )
    merged_message: Final = tuple(
        {
            **messages[0],
            "content": [
                {
                    **_JSON_OBJECTS.validate_python(messages[0].get("content", ()))[0],
                    "text": "".join(map(_message_text, messages)),
                }
            ],
        }
        for _ in messages[:1]
    )
    return tuple(cast(ResponseInputItemParam, item) for item in (*merged_reasoning, *merged_message, *calls))


def responses_history_before_split_reasoning(
    history: Sequence[ResponseInputItemParam],
) -> tuple[ResponseInputItemParam, ...]:
    """Releases before #60994 answered each request with one reasoning item holding every thinking block, then one
    message with all of the text, then the calls, and wrote no `text_offset` on a block. OpenAI's own reasoning items
    are opaque, so a response holding one is left as it is."""
    return tuple(
        chain.from_iterable(
            _merged_output(tuple(items)) if is_output else tuple(items)
            for is_output, items in groupby(history, key=_is_output_item)
        )
    )


def _calls_a_tool(items: Sequence[ResponseInputItemParam]) -> bool:
    return any(_JSON_OBJECT.validate_python(item).get("type") == "function_call" for item in items)


def responses_history_rewrites_a_tool_turn(history: Sequence[ResponseInputItemParam]) -> bool:
    runs: Final = (tuple(items) for is_output, items in groupby(history, key=_is_output_item) if is_output)
    return any(_merged_output(run) != run for run in runs if _calls_a_tool(run))


@dataclass(frozen=True, slots=True)
class UpgradedConversation:
    """Turns 1 to 3 rewritten the way the previous release wrote them, then turns 4 and 5 on this gateway."""

    rewrote_a_tool_turn: bool
    tool_calls_before_upgrade: int
    recall: str
    tool_calls_after_upgrade: int
    units: int


def _hold_turns[T: _Turn](start: T, prompts: Iterable[str], send: Callable[[str, T], T]) -> T:
    turn = start  # rebind-ok: each user turn continues the one before it
    for prompt in prompts:
        turn = send(prompt, turn)
    return turn


@step(
    "Hold three turns with {model} on /v1/responses, rewrite them the way the previous release wrote them, and hold "
    "two more turns, stream: {stream}, previous_response_id on the last turn: {chain_last_turn}"
)
def continue_responses_conversation_from_previous_release(
    client: openai.OpenAI, model: str, *, stream: bool, chain_last_turn: bool
) -> UpgradedConversation:
    units: Final = fresh_units()

    def resend(prompt: str, before: ResponsesTurn) -> ResponsesTurn:
        return responses_turn(client, model, prompt, units, before, stream=stream, resend_history=True)

    written: Final = _hold_turns(NO_RESPONSES_TURN, USER_TURNS[:UPGRADE_TURN], resend)
    upgraded: Final = replace(written, history=responses_history_before_split_reasoning(written.history))
    recalled: Final = resend(USER_TURNS[UPGRADE_TURN], upgraded)
    called: Final = responses_turn(
        client, model, TOOL_AGAIN_TURN, units, recalled, stream=stream, resend_history=not chain_last_turn
    )
    return UpgradedConversation(
        responses_history_rewrites_a_tool_turn(written.history),
        written.tool_calls,
        recalled.text,
        called.tool_calls - recalled.tool_calls,
        units,
    )


@step(
    "Hold three turns with {model} on /v1/chat/completions, rewrite them the way the previous release wrote them, "
    "and hold two more turns, stream: {stream}"
)
def continue_chat_conversation_from_previous_release(
    client: openai.OpenAI, model: str, *, stream: bool
) -> UpgradedConversation:
    units: Final = fresh_units()

    def send(prompt: str, before: ChatTurn) -> ChatTurn:
        return chat_turn(client, model, prompt, units, before, stream=stream)

    written: Final = _hold_turns(NO_CHAT_TURN, USER_TURNS[:UPGRADE_TURN], send)
    upgraded: Final = replace(written, history=chat_history_before_text_offsets(written.history))
    recalled: Final = send(USER_TURNS[UPGRADE_TURN], upgraded)
    called: Final = send(TOOL_AGAIN_TURN, recalled)
    return UpgradedConversation(
        chat_history_rewrites_a_tool_turn(written.history),
        written.tool_calls,
        recalled.text,
        called.tool_calls - recalled.tool_calls,
        units,
    )


@step(
    "Hold three turns with {model} on /v1/messages, put each turn's thinking ahead of its text the way the previous "
    "release returned a Bedrock turn, and hold two more turns"
)
def continue_messages_conversation_from_previous_release(
    client: anthropic.Anthropic, model: str
) -> UpgradedConversation:
    units: Final = fresh_units()

    def send(prompt: str, before: MessagesTurn) -> MessagesTurn:
        return messages_turn(client, model, prompt, units, before)

    written: Final = _hold_turns(NO_MESSAGES_TURN, USER_TURNS[:UPGRADE_TURN], send)
    upgraded: Final = replace(written, history=messages_history_before_written_order(written.history))
    recalled: Final = send(USER_TURNS[UPGRADE_TURN], upgraded)
    called: Final = send(TOOL_AGAIN_TURN, recalled)
    return UpgradedConversation(
        messages_history_rewrites_a_tool_turn(written.history),
        written.tool_calls,
        recalled.text,
        called.tool_calls - recalled.tool_calls,
        units,
    )


REPLAYS_CLAUDE_HISTORY_ACROSS_DEPLOYMENTS: Final[GatewayRelease] = (1, 116)


def older_release_claude_gap(model: str) -> KnownFailure | None:
    return (
        KnownFailure(
            "a release before 1.116 sometimes rejects the thinking of a Claude turn it replays, as bound to a different "
            "conversation",
            (openai.BadRequestError, anthropic.BadRequestError),
            "bound to a different conversation",
            fixed_in=REPLAYS_CLAUDE_HISTORY_ACROSS_DEPLOYMENTS,
            intermittent=True,
        )
        if LAUNCH_MODELS.is_claude(model)
        else None
    )


def misplaced_thinking_gap(
    model: str, raises: type[Exception], since: GatewayRelease | None = None
) -> KnownFailure | None:
    if model not in LAUNCH_MODELS.thinks_after_text:
        return older_release_claude_gap(model)
    return KnownFailure(
        "a turn the previous release wrote puts thinking back ahead of the text it followed, so a Claude model that "
        "binds thinking blocks answers 400",
        raises,
        "bound to a different conversation",
        since=since,
    )


def older_release_switch_gap(switch: Switch) -> KnownFailure | None:
    thinks_after_text: Final = LAUNCH_MODELS.thinks_after_text & {switch.writer, switch.reader}
    return older_release_claude_gap(switch.reader) if thinks_after_text else None


GEMINI_ROUTES: Final = frozenset[LaunchRoute]({"gemini", "vertex_ai"})


def unsigned_thinking_refusal_gap(switch: Switch) -> KnownFailure | None:
    gemini_writer: Final = switch.writer_route in GEMINI_ROUTES and not LAUNCH_MODELS.is_claude(switch.writer)
    if not gemini_writer or switch.reader_route != "bedrock" or not LAUNCH_MODELS.is_claude(switch.reader):
        return older_release_switch_gap(switch)
    return KnownFailure(
        "Bedrock sends Gemini's unsigned thinking to Claude as Claude's own text, so Claude refuses most runs of the turn",
        ModelRefused,
        "content_filter",
        intermittent=True,
    )


def assert_upgraded_conversation_continues(
    hold_conversation: Callable[[], UpgradedConversation], *, needs_rewrite: bool
) -> None:
    """A history whose tool turns the previous release wrote no differently proves nothing for a model that writes
    thinking after text, so that run is held again, while a history from any other model is a control."""
    conversation: Final = retry_model_choice(
        hold_conversation,
        lambda held: (
            held.tool_calls_before_upgrade > 0
            and held.tool_calls_after_upgrade > 0
            and (held.rewrote_a_tool_turn or not needs_rewrite)
        ),
    )
    if needs_rewrite and not conversation.rewrote_a_tool_turn:
        raise ShapeNotProduced(
            "the model wrote no thinking after text on a turn that called the tool in any of the attempts, so no tool "
            "turn held anything the previous release wrote differently"
        )
    assert conversation.tool_calls_before_upgrade, "the model never called the tool before the upgrade"
    assert str(conversation.units) in conversation.recall, (
        f"the tool returned {conversation.units} units in the first turn, and the first answer after the upgrade does "
        f"not repeat it, so the replayed history lost the tool result: {conversation.recall!r}"
    )
    assert conversation.tool_calls_after_upgrade, "the model did not call the tool again on the turn after the upgrade"


@dataclass(frozen=True, slots=True)
class SwitchedConversation:
    written_tool_calls: int
    last_answer: str
    units: int
    recovered_provider_errors: int


def _switched[T: _HttpTurn](
    start: T, writer: str, reader: str, units: int, send: Callable[[str, str, T], T]
) -> SwitchedConversation:
    written: Final = _hold_turns(start, USER_TURNS[:SWITCH_TURN], lambda prompt, before: send(writer, prompt, before))
    read: Final = _hold_turns(written, USER_TURNS[SWITCH_TURN:], lambda prompt, before: send(reader, prompt, before))
    return SwitchedConversation(
        written.tool_calls, read.text, units, read.recovered_provider_errors - written.recovered_provider_errors
    )


@step(
    "Hold two turns with {writer} and two more with {reader} on /v1/responses, stream: {stream}, resending the history"
)
def hold_switched_responses_conversation(
    client: openai.OpenAI, writer: str, reader: str, *, stream: bool
) -> SwitchedConversation:
    units: Final = fresh_units()

    def send(model: str, prompt: str, before: ResponsesTurn) -> ResponsesTurn:
        return responses_turn(client, model, prompt, units, before, stream=stream, resend_history=True)

    return _switched(NO_RESPONSES_TURN, writer, reader, units, send)


@step("Hold two turns with {writer} and two more with {reader} on /v1/chat/completions, stream: {stream}")
def hold_switched_chat_conversation(
    client: openai.OpenAI, writer: str, reader: str, *, stream: bool
) -> SwitchedConversation:
    units: Final = fresh_units()

    def send(model: str, prompt: str, before: ChatTurn) -> ChatTurn:
        return chat_turn(client, model, prompt, units, before, stream=stream)

    return _switched(NO_CHAT_TURN, writer, reader, units, send)


@step("Hold two turns with {writer} and two more with {reader} on /v1/messages, streamed")
def hold_switched_messages_conversation(client: anthropic.Anthropic, writer: str, reader: str) -> SwitchedConversation:
    units: Final = fresh_units()

    def send(model: str, prompt: str, before: MessagesTurn) -> MessagesTurn:
        return messages_turn(client, model, prompt, units, before)

    return _switched(NO_MESSAGES_TURN, writer, reader, units, send)


def assert_switched_conversation_continues(hold_conversation: Callable[[], SwitchedConversation]) -> None:
    """The writer must call the tool, else the reader replays no foreign tool turn, so only that run is held again."""
    conversation: Final = retry_model_choice(hold_conversation, lambda held: held.written_tool_calls > 0)
    STEPS.record(
        f"The gateway sent {conversation.recovered_provider_errors} requests again after the provider rejected the "
        "switched history, per x-litellm-recovered-provider-errors"
    )
    if not conversation.written_tool_calls:
        raise ShapeNotProduced(
            "the model that wrote the first two turns never called the tool, so no tool turn it wrote was replayed to "
            "the other model"
        )
    assert str(conversation.units) in conversation.last_answer, (
        f"the tool returned {conversation.units} units in the first turn, and the model that took over does not "
        f"repeat it, so it lost the tool result the other model received: {conversation.last_answer!r}"
    )


class SocketTurnRejected(AssertionError):
    """The gateway answered a WebSocket turn with an error event instead of a response."""


def _socket_reply(
    connection: ResponsesConnection,
    model: str,
    items: Sequence[ResponseInputItemParam],
    previous_response_id: str | None,
) -> Response:
    connection.response.create(
        model=model,
        input=list(items),
        previous_response_id=previous_response_id,
        tools=[RESPONSES_TOOL],
        reasoning=RESPONSES_REASONING,
        include=["reasoning.encrypted_content"],
        max_output_tokens=MAX_OUTPUT_TOKENS,
    )
    for event in connection:
        if isinstance(event, (ResponseCompletedEvent, ResponseIncompleteEvent)):
            return event.response
        if event.type in ("error", "response.failed"):
            raise SocketTurnRejected(f"the socket answered the turn with {event!r}")
    raise AssertionError("the gateway closed the socket before the response completed")


@dataclass(frozen=True, slots=True)
class _SocketTurn:
    history: tuple[ResponseInputItemParam, ...]
    response_id: str | None
    tool_calls: int
    text: str


NO_SOCKET_TURN: Final = _SocketTurn(history=(), response_id=None, tool_calls=0, text="")


def _socket_turn(
    connection: ResponsesConnection, model: str, prompt: str, units: int, before: _SocketTurn
) -> _SocketTurn:
    """Chains the turn to the one before it by previous_response_id, or resends the whole history to a fresh socket."""
    history = before.history  # rebind-ok: the conversation grows by one request at a time
    previous = before.response_id  # rebind-ok: each request points at the response before it
    tool_calls = 0  # rebind-ok: a count kept across the requests of the turn
    pending: tuple[ResponseInputItemParam, ...] = ({"role": "user", "content": prompt},)  # rebind-ok: tool outputs
    for _ in range(MAX_REQUESTS_PER_TURN):
        response = _socket_reply(connection, model, pending if previous else (*history, *pending), previous)
        if refused(response):
            raise ModelRefused(repr(response.output))
        assert response.status == "completed", f"response did not complete: {response!r}"
        calls = tuple(item for item in response.output if isinstance(item, ResponseFunctionToolCall))
        history = (
            *history,
            *pending,
            *(cast(ResponseInputItemParam, item.model_dump(exclude_none=True)) for item in response.output),
        )
        previous = response.id
        tool_calls += len(calls)
        if not calls:
            return _SocketTurn(history, previous, before.tool_calls + tool_calls, response.output_text)
        pending = tuple(
            {"type": "function_call_output", "call_id": call.call_id, "output": tool_result(units)} for call in calls
        )
    raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")


def _hold_socket_turns(
    connection: ResponsesConnection, model: str, prompts: Sequence[str], units: int, before: _SocketTurn
) -> _SocketTurn:
    return _hold_turns(before, prompts, lambda prompt, turn: _socket_turn(connection, model, prompt, units, turn))


@step("Hold a tool-calling conversation with {model} over one /v1/responses WebSocket, chained by previous_response_id")
def hold_responses_websocket_conversation(client: openai.OpenAI, model: str) -> Conversation:
    units: Final = fresh_units()
    with client.responses.connect() as connection:
        held: Final = _hold_socket_turns(connection, model, USER_TURNS, units, NO_SOCKET_TURN)
    return Conversation(held.tool_calls, held.text, units)


@step(
    "Hold two turns with {writer} over a /v1/responses WebSocket, then two with {reader} over a new socket that gets "
    "the whole history in its first request"
)
def hold_responses_websocket_conversation_on_a_new_socket(
    client: openai.OpenAI, writer: str, reader: str
) -> Conversation:
    units: Final = fresh_units()
    with client.responses.connect() as connection:
        written: Final = _hold_socket_turns(connection, writer, USER_TURNS[:SWITCH_TURN], units, NO_SOCKET_TURN)
    with client.responses.connect() as connection:
        read: Final = _hold_socket_turns(
            connection, reader, USER_TURNS[SWITCH_TURN:], units, replace(written, response_id=None)
        )
    return Conversation(read.tool_calls, read.text, units)


@step(
    "Hold two turns with {writer} and two with {reader} over one /v1/responses WebSocket, chained by previous_response_id"
)
def hold_responses_websocket_conversation_on_the_same_socket(
    client: openai.OpenAI, writer: str, reader: str
) -> Conversation:
    units: Final = fresh_units()
    with client.responses.connect() as connection:
        written: Final = _hold_socket_turns(connection, writer, USER_TURNS[:SWITCH_TURN], units, NO_SOCKET_TURN)
        read: Final = _hold_socket_turns(connection, reader, USER_TURNS[SWITCH_TURN:], units, written)
    return Conversation(read.tool_calls, read.text, units)
