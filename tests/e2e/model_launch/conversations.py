"""Agent conversations that send the whole history back on every request, the way Open WebUI, Codex and Claude Code do.

Each user turn asks the model to think, write a sentence, think again and then call a tool, so the history carries
whatever order of thinking, text and tool calls the model writes. A provider that rejects the replayed history raises
the SDK's own error out of the conversation."""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, cast

import anthropic
import openai
from e2e_metadata import step
from anthropic.types import MessageParam, ToolParam
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.responses import (
    FunctionToolParam,
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseInputItemParam,
    ResponseOutputMessage,
)
from llm_translation.sdk_clients import NO_PROXY_CACHE

TOOL_NAME: Final = "get_inventory"
TOOL_DESCRIPTION: Final = "Look up the units in stock for one warehouse."
TOOL_SCHEMA: Final[dict[str, object]] = {
    "type": "object",
    "properties": {"warehouse": {"type": "string"}},
    "required": ["warehouse"],
}
MAX_REQUESTS_PER_TURN: Final = 6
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


def _fresh_units() -> int:
    return 100 + secrets.randbelow(900)


def _tool_result(units: int) -> str:
    return json.dumps({"units": units})


MODEL_CHOICE_ATTEMPTS: Final = 3


class ConversationStalled(AssertionError):
    pass


class ModelRefused(AssertionError):
    """The model's own safety filter declined the prompt, which says nothing about the history LiteLLM replayed."""


def _refused(response: Response) -> bool:
    filtered: Final = response.incomplete_details is not None and response.incomplete_details.reason == "content_filter"
    messages: Final = tuple(item for item in response.output if isinstance(item, ResponseOutputMessage))
    return filtered or any(_has_refusal(message) for message in messages)


def _has_refusal(message: ResponseOutputMessage) -> bool:
    return any(part.type == "refusal" for part in message.content)


def _responses_reply(
    client: openai.OpenAI,
    model: str,
    items: Sequence[ResponseInputItemParam],
    previous_response_id: str | None,
    *,
    stream: bool,
) -> Response:
    tool: Final[FunctionToolParam] = {
        "type": "function",
        "name": TOOL_NAME,
        "description": TOOL_DESCRIPTION,
        "parameters": TOOL_SCHEMA,
        "strict": False,
    }
    if not stream:
        return client.responses.create(
            model=model,
            input=list(items),
            previous_response_id=previous_response_id,
            tools=[tool],
            reasoning={"effort": "high", "summary": "auto"},
            include=["reasoning.encrypted_content"],
            max_output_tokens=MAX_OUTPUT_TOKENS,
            extra_body=NO_PROXY_CACHE,
        )
    events: Final = tuple(
        client.responses.create(
            model=model,
            input=list(items),
            previous_response_id=previous_response_id,
            tools=[tool],
            reasoning={"effort": "high", "summary": "auto"},
            include=["reasoning.encrypted_content"],
            max_output_tokens=MAX_OUTPUT_TOKENS,
            stream=True,
            extra_body=NO_PROXY_CACHE,
        )
    )
    last: Final = events[-1] if events else None
    assert isinstance(last, (ResponseCompletedEvent, ResponseIncompleteEvent)), (
        f"responses stream did not complete: {events[-3:]!r}"
    )
    return last.response


@step(
    "Hold a tool-calling conversation with {model} on /v1/responses, stream: {stream}, resend history: {resend_history}"
)
def hold_responses_conversation(
    client: openai.OpenAI, model: str, *, stream: bool, resend_history: bool
) -> Conversation:
    history: tuple[ResponseInputItemParam, ...] = ()  # rebind-ok: the conversation grows by one turn per request
    previous: str | None = None  # rebind-ok: each request points at the response before it
    units: Final = _fresh_units()
    tool_calls = 0  # rebind-ok: a count kept across the turns
    text = ""  # rebind-ok: the last answer replaces the one before it
    for prompt in USER_TURNS:
        pending: tuple[ResponseInputItemParam, ...] = ({"role": "user", "content": prompt},)
        for _ in range(MAX_REQUESTS_PER_TURN):
            response = _responses_reply(
                client,
                model,
                (*history, *pending) if resend_history else pending,
                None if resend_history else previous,
                stream=stream,
            )
            if _refused(response):
                raise ModelRefused(repr(response.output))
            assert response.status == "completed", f"response did not complete: {response!r}"
            calls = tuple(item for item in response.output if isinstance(item, ResponseFunctionToolCall))
            history = (
                *history,
                *pending,
                *(cast(ResponseInputItemParam, item.model_dump(exclude_none=True)) for item in response.output),
            )
            previous = response.id
            text = response.output_text
            tool_calls += len(calls)
            if not calls:
                break
            pending = tuple(
                {"type": "function_call_output", "call_id": call.call_id, "output": _tool_result(units)}
                for call in calls
            )
        else:
            raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")
    return Conversation(tool_calls, text, units)


def _chat_reply(
    client: openai.OpenAI, model: str, messages: Sequence[ChatCompletionMessageParam], *, stream: bool
) -> ChatCompletionMessage:
    tool: Final[ChatCompletionToolParam] = {
        "type": "function",
        "function": {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "parameters": TOOL_SCHEMA},
    }
    if not stream:
        choice: Final = client.chat.completions.create(
            model=model,
            messages=list(messages),
            tools=[tool],
            reasoning_effort="high",
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            extra_body=NO_PROXY_CACHE,
        ).choices[0]
        if choice.finish_reason == "content_filter":
            raise ModelRefused(repr(choice))
        return choice.message
    with client.chat.completions.stream(
        model=model,
        messages=list(messages),
        tools=[tool],
        reasoning_effort="high",
        max_completion_tokens=MAX_OUTPUT_TOKENS,
        extra_body=NO_PROXY_CACHE,
    ) as events:
        try:
            return events.get_final_completion().choices[0].message
        except openai.ContentFilterFinishReasonError as refusal:
            raise ModelRefused(str(refusal)) from refusal


@step("Hold a tool-calling conversation with {model} on /v1/chat/completions, stream: {stream}")
def hold_chat_conversation(client: openai.OpenAI, model: str, *, stream: bool) -> Conversation:
    history: tuple[ChatCompletionMessageParam, ...] = ()  # rebind-ok: the conversation grows by one turn per request
    units: Final = _fresh_units()
    tool_calls = 0  # rebind-ok: a count kept across the turns
    text = ""  # rebind-ok: the last answer replaces the one before it
    for prompt in USER_TURNS:
        history = (*history, {"role": "user", "content": prompt})
        for _ in range(MAX_REQUESTS_PER_TURN):
            message = _chat_reply(client, model, history, stream=stream)
            calls = tuple(message.tool_calls or ())
            history = (
                *history,
                cast(ChatCompletionMessageParam, message.model_dump(exclude_none=True, exclude={"parsed"})),
                *(
                    cast(
                        ChatCompletionMessageParam,
                        {"role": "tool", "tool_call_id": call.id, "content": _tool_result(units)},
                    )
                    for call in calls
                ),
            )
            text = message.content or ""
            tool_calls += len(calls)
            if not calls:
                break
        else:
            raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")
    return Conversation(tool_calls, text, units)


@step("Hold a streamed tool-calling conversation with {model} on /v1/messages")
def hold_messages_conversation(client: anthropic.Anthropic, model: str) -> Conversation:
    tool: Final[ToolParam] = {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": TOOL_SCHEMA}
    history: tuple[MessageParam, ...] = ()  # rebind-ok: the conversation grows by one turn per request
    units: Final = _fresh_units()
    tool_calls = 0  # rebind-ok: a count kept across the turns
    text = ""  # rebind-ok: the last answer replaces the one before it
    for prompt in USER_TURNS:
        history = (*history, {"role": "user", "content": prompt})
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
            if message.stop_reason == "refusal":
                raise ModelRefused(repr(message))
            calls = tuple(block for block in message.content if block.type == "tool_use")
            history = (
                *history,
                cast(
                    MessageParam,
                    {
                        "role": "assistant",
                        "content": [block.model_dump(exclude_none=True) for block in message.content],
                    },
                ),
            )
            text = "".join(block.text for block in message.content if block.type == "text")
            tool_calls += len(calls)
            if not calls:
                break
            history = (
                *history,
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": call.id, "content": _tool_result(units)}
                        for call in calls
                    ],
                },
            )
        else:
            raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")
    return Conversation(tool_calls, text, units)


def _with_tool_call(hold_conversation: Callable[[], Conversation], attempts: int) -> Conversation:
    try:
        conversation: Final = hold_conversation()
    except ModelRefused:
        if attempts == 1:
            raise
    else:
        if conversation.tool_calls or attempts == 1:
            return conversation
    return _with_tool_call(hold_conversation, attempts - 1)


def assert_agent_finishes(hold_conversation: Callable[[], Conversation]) -> None:
    """A refusal or an answer with no tool call is the model's choice on that run, so only those are tried again."""
    conversation: Final = _with_tool_call(hold_conversation, MODEL_CHOICE_ATTEMPTS)
    assert conversation.tool_calls, (
        f"the model never called the tool in {MODEL_CHOICE_ATTEMPTS} conversations, so no tool turn was replayed: "
        f"{conversation.last_answer!r}"
    )
    assert str(conversation.units) in conversation.last_answer, (
        f"the tool returned {conversation.units} units in the first turn, and the last answer does not repeat it, so "
        f"the model lost the tool result or the earlier turns: {conversation.last_answer!r}"
    )
