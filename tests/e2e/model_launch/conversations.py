"""Agent conversations that send the whole history back on every request, the way Open WebUI, Codex and Claude Code do.

Each user turn asks the model to think, write a sentence, think again and then call a tool, so the history carries
whatever order of thinking, text and tool calls the model writes. A provider that rejects the replayed history raises
the SDK's own error out of the conversation."""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

import anthropic
import openai
from e2e_metadata import step
from anthropic.types import MessageParam, ToolParam
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.shared_params import Reasoning
from openai.types.responses import (
    FunctionToolParam,
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseInputItemParam,
    ResponseOutputMessage,
)
from llm_translation.sdk_clients import NO_PROXY_CACHE, response_header

TOOL_NAME: Final = "get_inventory"
TOOL_DESCRIPTION: Final = "Look up the units in stock for one warehouse."
TOOL_SCHEMA: Final[dict[str, object]] = {
    "type": "object",
    "properties": {"warehouse": {"type": "string"}},
    "required": ["warehouse"],
}
RESPONSES_TOOL: Final[FunctionToolParam] = {
    "type": "function",
    "name": TOOL_NAME,
    "description": TOOL_DESCRIPTION,
    "parameters": TOOL_SCHEMA,
    "strict": False,
}
RESPONSES_REASONING: Final[Reasoning] = {"effort": "high", "summary": "auto"}
MAX_REQUESTS_PER_TURN: Final = 6
RECOVERED_PROVIDER_ERRORS_HEADER: Final = "x-litellm-recovered-provider-errors"
MAX_OUTPUT_TOKENS: Final = 16000

USER_TURNS: Final = (
    (
        "Think about which warehouse to check first. Then write one sentence telling me your plan, and keep going after "
        "it: think again about whether Linz or Graz is the better first choice and call get_inventory for it. I can only "
        "read your sentence once the get_inventory call has been made, so never end the reply on the sentence."
    ),
    (
        "Think about which warehouse to check next. Then write one sentence telling me your plan, and keep going after "
        "it: think again about whether Wels or Steyr is the better choice and call get_inventory for it. I can only "
        "read your sentence once the get_inventory call has been made, so never end the reply on the sentence."
    ),
    (
        "Do not call any tool in this turn. Think about which of these cities suits a new warehouse. Then write one "
        "sentence with your first impression. Then think again about transport links and labour cost. Then write "
        "your final answer in two sentences."
    ),
    "Thanks. Now tell me only the number of units get_inventory reported for the first warehouse you checked.",
)


@dataclass(frozen=True, slots=True)
class Conversation:
    tool_calls: int
    last_answer: str
    units: int


def fresh_units() -> int:
    return 100 + secrets.randbelow(900)


def tool_result(units: int) -> str:
    return json.dumps({"units": units})


MODEL_CHOICE_ATTEMPTS: Final = 3


class ConversationStalled(AssertionError):
    pass


class ShapeNotProduced(AssertionError):
    """No attempt wrote the shape the case needs, so the case never reached what it tests."""


class ModelRefused(AssertionError):
    """The model's own safety filter declined the prompt, which says nothing about the history LiteLLM replayed."""


def refused(response: Response) -> bool:
    filtered: Final = response.incomplete_details is not None and response.incomplete_details.reason == "content_filter"
    messages: Final = tuple(item for item in response.output if isinstance(item, ResponseOutputMessage))
    return filtered or any(_has_refusal(message) for message in messages)


def _has_refusal(message: ResponseOutputMessage) -> bool:
    return any(part.type == "refusal" for part in message.content)


def recovered_provider_errors(headers: Mapping[str, str]) -> int:
    """How many provider errors the gateway answered by changing the request and sending it again."""
    return int(response_header(headers, RECOVERED_PROVIDER_ERRORS_HEADER) or 0)


def _responses_reply(
    client: openai.OpenAI,
    model: str,
    items: Sequence[ResponseInputItemParam],
    previous_response_id: str | None,
    *,
    stream: bool,
) -> tuple[Response, int]:
    if not stream:
        reply: Final = client.responses.with_raw_response.create(
            model=model,
            input=list(items),
            previous_response_id=previous_response_id,
            tools=[RESPONSES_TOOL],
            reasoning=RESPONSES_REASONING,
            include=["reasoning.encrypted_content"],
            max_output_tokens=MAX_OUTPUT_TOKENS,
            extra_body=NO_PROXY_CACHE,
        )
        return reply.parse(), recovered_provider_errors(reply.headers)
    streamed: Final = client.responses.with_raw_response.create(
        model=model,
        input=list(items),
        previous_response_id=previous_response_id,
        tools=[RESPONSES_TOOL],
        reasoning=RESPONSES_REASONING,
        include=["reasoning.encrypted_content"],
        max_output_tokens=MAX_OUTPUT_TOKENS,
        stream=True,
        extra_body=NO_PROXY_CACHE,
    )
    with streamed.parse() as stream_events:
        events: Final = tuple(stream_events)
    last: Final = events[-1] if events else None
    assert isinstance(last, (ResponseCompletedEvent, ResponseIncompleteEvent)), (
        f"responses stream did not complete: {events[-3:]!r}"
    )
    return last.response, recovered_provider_errors(streamed.headers)


@dataclass(frozen=True, slots=True)
class ResponsesTurn:
    history: tuple[ResponseInputItemParam, ...]
    response_id: str | None
    tool_calls: int
    text: str
    recovered_provider_errors: int = 0


NO_RESPONSES_TURN: Final = ResponsesTurn(history=(), response_id=None, tool_calls=0, text="")


@step(
    "Send a user turn to {model} on /v1/responses and answer its tool calls, stream: {stream}, resend history: "
    "{resend_history}"
)
def responses_turn(
    client: openai.OpenAI,
    model: str,
    prompt: str,
    units: int,
    before: ResponsesTurn,
    *,
    stream: bool,
    resend_history: bool,
) -> ResponsesTurn:
    """Sends one user turn and answers every tool call until the model writes a reply without one."""
    history = before.history  # rebind-ok: the conversation grows by one request at a time
    previous = before.response_id  # rebind-ok: each request points at the response before it
    tool_calls = 0  # rebind-ok: a count kept across the requests of the turn
    recovered = before.recovered_provider_errors  # rebind-ok: a count kept across the requests of the conversation
    pending: tuple[ResponseInputItemParam, ...] = ({"role": "user", "content": prompt},)  # rebind-ok: tool outputs
    for _ in range(MAX_REQUESTS_PER_TURN):
        response, recovered_now = _responses_reply(
            client,
            model,
            (*history, *pending) if resend_history else pending,
            None if resend_history else previous,
            stream=stream,
        )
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
        recovered += recovered_now
        if not calls:
            return ResponsesTurn(history, previous, before.tool_calls + tool_calls, response.output_text, recovered)
        pending = tuple(
            {"type": "function_call_output", "call_id": call.call_id, "output": tool_result(units)} for call in calls
        )
    raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")


@step(
    "Hold a tool-calling conversation with {model} on /v1/responses, stream: {stream}, resend history: {resend_history}"
)
def hold_responses_conversation(
    client: openai.OpenAI, model: str, *, stream: bool, resend_history: bool
) -> Conversation:
    units: Final = fresh_units()
    turn = NO_RESPONSES_TURN  # rebind-ok: each user turn continues the one before it
    for prompt in USER_TURNS:
        turn = responses_turn(client, model, prompt, units, turn, stream=stream, resend_history=resend_history)
    return Conversation(turn.tool_calls, turn.text, units)


def _chat_reply(
    client: openai.OpenAI, model: str, messages: Sequence[ChatCompletionMessageParam], *, stream: bool
) -> tuple[ChatCompletionMessage, int]:
    tool: Final[ChatCompletionToolParam] = {
        "type": "function",
        "function": {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "parameters": TOOL_SCHEMA},
    }
    if not stream:
        reply: Final = client.chat.completions.with_raw_response.create(
            model=model,
            messages=list(messages),
            tools=[tool],
            reasoning_effort="high",
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            extra_body=NO_PROXY_CACHE,
        )
        choice: Final = reply.parse().choices[0]
        if choice.finish_reason == "content_filter":
            raise ModelRefused(repr(choice))
        return choice.message, recovered_provider_errors(reply.headers)
    streamed: Final = client.chat.completions.with_raw_response.create(
        model=model,
        messages=list(messages),
        tools=[tool],
        reasoning_effort="high",
        max_completion_tokens=MAX_OUTPUT_TOKENS,
        stream=True,
        extra_body=NO_PROXY_CACHE,
    )
    state: Final = ChatCompletionStreamState()
    with streamed.parse() as chunks:
        for chunk in chunks:
            _ = state.handle_chunk(chunk)
    try:
        return state.get_final_completion().choices[0].message, recovered_provider_errors(streamed.headers)
    except openai.ContentFilterFinishReasonError as refusal:
        raise ModelRefused(str(refusal)) from refusal


@dataclass(frozen=True, slots=True)
class ChatTurn:
    history: tuple[ChatCompletionMessageParam, ...]
    tool_calls: int
    text: str
    recovered_provider_errors: int = 0


NO_CHAT_TURN: Final = ChatTurn(history=(), tool_calls=0, text="")


@step("Send a user turn to {model} on /v1/chat/completions and answer its tool calls, stream: {stream}")
def chat_turn(
    client: openai.OpenAI, model: str, prompt: str, units: int, before: ChatTurn, *, stream: bool
) -> ChatTurn:
    """Sends one user turn and answers every tool call until the model writes a reply without one."""
    history: tuple[ChatCompletionMessageParam, ...] = (  # rebind-ok: the conversation grows by one request at a time
        *before.history,
        {"role": "user", "content": prompt},
    )
    tool_calls = 0  # rebind-ok: a count kept across the requests of the turn
    recovered = before.recovered_provider_errors  # rebind-ok: a count kept across the requests of the conversation
    for _ in range(MAX_REQUESTS_PER_TURN):
        message, recovered_now = _chat_reply(client, model, history, stream=stream)
        calls = tuple(message.tool_calls or ())
        history = (
            *history,
            cast(ChatCompletionMessageParam, message.model_dump(exclude_none=True, exclude={"parsed"})),
            *(
                cast(
                    ChatCompletionMessageParam,
                    {"role": "tool", "tool_call_id": call.id, "content": tool_result(units)},
                )
                for call in calls
            ),
        )
        tool_calls += len(calls)
        recovered += recovered_now
        if not calls:
            return ChatTurn(history, before.tool_calls + tool_calls, message.content or "", recovered)
    raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")


@step("Hold a tool-calling conversation with {model} on /v1/chat/completions, stream: {stream}")
def hold_chat_conversation(client: openai.OpenAI, model: str, *, stream: bool) -> Conversation:
    units: Final = fresh_units()
    turn = NO_CHAT_TURN  # rebind-ok: each user turn continues the one before it
    for prompt in USER_TURNS:
        turn = chat_turn(client, model, prompt, units, turn, stream=stream)
    return Conversation(turn.tool_calls, turn.text, units)


@dataclass(frozen=True, slots=True)
class MessagesTurn:
    history: tuple[MessageParam, ...]
    tool_calls: int
    text: str
    recovered_provider_errors: int = 0


NO_MESSAGES_TURN: Final = MessagesTurn(history=(), tool_calls=0, text="")


@step("Stream a user turn to {model} on /v1/messages and answer its tool calls")
def messages_turn(
    client: anthropic.Anthropic, model: str, prompt: str, units: int, before: MessagesTurn
) -> MessagesTurn:
    """Streams one user turn and answers every tool call until the model writes a reply without one."""
    tool: Final[ToolParam] = {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": TOOL_SCHEMA}
    history: tuple[MessageParam, ...] = (  # rebind-ok: the conversation grows by one request at a time
        *before.history,
        {"role": "user", "content": prompt},
    )
    tool_calls = 0  # rebind-ok: a count kept across the requests of the turn
    recovered = before.recovered_provider_errors  # rebind-ok: a count kept across the requests of the conversation
    for _ in range(MAX_REQUESTS_PER_TURN):
        with client.messages.stream(
            model=model,
            messages=list(history),
            tools=[tool],
            max_tokens=MAX_OUTPUT_TOKENS,
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
            extra_body=NO_PROXY_CACHE,
        ) as events:
            message = events.get_final_message()
            recovered += recovered_provider_errors(events.response.headers)
        if message.stop_reason == "refusal":
            raise ModelRefused(repr(message))
        calls = tuple(block for block in message.content if block.type == "tool_use")
        history = (
            *history,
            cast(
                MessageParam,
                {"role": "assistant", "content": [block.model_dump(exclude_none=True) for block in message.content]},
            ),
        )
        tool_calls += len(calls)
        if not calls:
            text = "".join(block.text for block in message.content if block.type == "text")
            return MessagesTurn(history, before.tool_calls + tool_calls, text, recovered)
        history = (
            *history,
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": call.id, "content": tool_result(units)} for call in calls
                ],
            },
        )
    raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")


@step("Hold a streamed tool-calling conversation with {model} on /v1/messages")
def hold_messages_conversation(client: anthropic.Anthropic, model: str) -> Conversation:
    units: Final = fresh_units()
    turn = NO_MESSAGES_TURN  # rebind-ok: each user turn continues the one before it
    for prompt in USER_TURNS:
        turn = messages_turn(client, model, prompt, units, turn)
    return Conversation(turn.tool_calls, turn.text, units)


def retry_model_choice[T](hold: Callable[[], T], accepted: Callable[[T], bool]) -> T:
    """Holds the conversation again when the model refused or chose not to write the shape a case needs."""
    return _retry_model_choice(hold, accepted, MODEL_CHOICE_ATTEMPTS)


def _retry_model_choice[T](hold: Callable[[], T], accepted: Callable[[T], bool], attempts: int) -> T:
    try:
        held: Final = hold()
    except ModelRefused:
        if attempts == 1:
            raise
    else:
        if accepted(held) or attempts == 1:
            return held
    return _retry_model_choice(hold, accepted, attempts - 1)


def assert_agent_finishes(hold_conversation: Callable[[], Conversation]) -> None:
    """A refusal or an answer with no tool call is the model's choice on that run, so only those are tried again."""
    conversation: Final = retry_model_choice(hold_conversation, lambda held: held.tool_calls > 0)
    assert conversation.tool_calls, (
        f"the model never called the tool in {MODEL_CHOICE_ATTEMPTS} conversations, so no tool turn was replayed: "
        f"{conversation.last_answer!r}"
    )
    assert str(conversation.units) in conversation.last_answer, (
        f"the tool returned {conversation.units} units in the first turn, and the last answer does not repeat it, so "
        f"the model lost the tool result or the earlier turns: {conversation.last_answer!r}"
    )
