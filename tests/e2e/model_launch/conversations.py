"""Agent conversations that send the whole history back on every request, the way Open WebUI, Codex and Claude Code do.

A conversation is a script of user turns. Each turn offers its tools, and the model may call them any number of times
before it answers, so the history carries whatever order of thinking, text and tool calls the model writes. A provider
that rejects the replayed history raises the SDK's own error out of the conversation."""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, cast

import anthropic
import openai
from anthropic.types import Message, MessageParam, OutputConfigParam, ThinkingConfigParam, ToolUnionParam
from e2e_metadata import step
from llm_translation.sdk_clients import NO_PROXY_CACHE
from model_launch.replies import Call, Reply, SafeguardVerdict, chat_reply, messages_reply, responses_reply
from openai.types.chat import ChatCompletion, ChatCompletionMessage, ChatCompletionMessageParam, ChatCompletionToolParam
from openai.types.responses import (
    FunctionToolParam,
    Response,
    ResponseCompletedEvent,
    ResponseIncompleteEvent,
    ResponseInputItemParam,
    ResponseOutputMessage,
    ResponseTextConfigParam,
)
from openai.types.shared_params import Reasoning, ResponseFormatJSONSchema
from pydantic import BaseModel, ConfigDict, Field

MAX_REQUESTS_PER_TURN: Final = 6
MAX_OUTPUT_TOKENS: Final = 16000
WAREHOUSES: Final = ("Linz", "Graz", "Wels", "Steyr")
SCHEMA_NAME: Final = "stock_answer"


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    parameters: Mapping[str, object]

    def schema(self) -> dict[str, object]:
        return dict(self.parameters)


GET_INVENTORY: Final = Tool(
    "get_inventory",
    "Look up the units in stock for one warehouse.",
    MappingProxyType({"type": "object", "properties": {"warehouse": {"type": "string"}}, "required": ["warehouse"]}),
)
LIST_WAREHOUSES: Final = Tool(
    "list_warehouses",
    "List the warehouses that hold stock, with the code of today's stock report.",
    MappingProxyType({"type": "object", "properties": {}}),
)


@dataclass(frozen=True, slots=True)
class Stock:
    """What the tools answer in one conversation, drawn fresh so only the conversation itself can hold it."""

    units: Mapping[str, int]
    code: str

    @staticmethod
    def uniform() -> Stock:
        units: Final = 100 + secrets.randbelow(900)
        return Stock(MappingProxyType(dict.fromkeys(WAREHOUSES, units)), _fresh_code())

    @staticmethod
    def distinct() -> Stock:
        return Stock(MappingProxyType(dict(zip(WAREHOUSES, _distinct_counts(len(WAREHOUSES))))), _fresh_code())

    def result(self, call: Call) -> str:
        if call.name == LIST_WAREHOUSES.name:
            return json.dumps({"warehouses": list(WAREHOUSES), "report_code": self.code})
        named: Final = tuple(warehouse for warehouse in WAREHOUSES if warehouse.lower() in call.arguments.lower())
        if not named:
            return json.dumps({"error": f"unknown warehouse, use one of {', '.join(WAREHOUSES)}"})
        return json.dumps({"units": self.units[named[0]]})


def _fresh_code() -> str:
    return f"R-{secrets.token_hex(3).upper()}"


def _distinct_counts(count: int) -> tuple[int, ...]:
    drawn: Final = tuple(dict.fromkeys(100 + secrets.randbelow(900) for _ in range(count * 4)))
    return drawn[:count] if len(drawn) >= count else _distinct_counts(count)


@dataclass(frozen=True, slots=True)
class Turn:
    prompt: str
    tools: tuple[Tool, ...] = (GET_INVENTORY,)
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    answer_schema: Mapping[str, object] | None = None

    @property
    def capped(self) -> bool:
        return self.max_output_tokens < MAX_OUTPUT_TOKENS

    def schema(self) -> dict[str, object] | None:
        return dict(self.answer_schema) if self.answer_schema is not None else None


SUITE_TURNS: Final = (
    Turn(
        "Think about which warehouse to check first. Then write one sentence telling me your plan, and keep going "
        "after it: think again about whether Linz or Graz is the better first choice and call get_inventory for it. I "
        "can only read your sentence once the get_inventory call has been made, so never end the reply on the sentence."
    ),
    Turn(
        "Think about which warehouse to check next. Then write one sentence telling me your plan, and keep going after "
        "it: think again about whether Wels or Steyr is the better choice and call get_inventory for it. I can only "
        "read your sentence once the get_inventory call has been made, so never end the reply on the sentence."
    ),
    Turn(
        "Do not call any tool in this turn. Think about which of these cities suits a new warehouse. Then write one "
        "sentence with your first impression. Then think again about transport links and labour cost. Then write "
        "your final answer in two sentences."
    ),
    Turn("Thanks. Now tell me only the number of units get_inventory reported for the first warehouse you checked."),
)


@dataclass(frozen=True, slots=True)
class Transcript:
    stock: Stock
    turns: tuple[tuple[Reply, ...], ...]

    @property
    def answer(self) -> str:
        return self.answer_to(-1)

    @property
    def tool_calls(self) -> int:
        return sum(len(reply.calls) for replies in self.turns for reply in replies)

    def answer_to(self, turn: int) -> str:
        return self.turns[turn][-1].text

    def outline(self) -> str:
        """One line per turn, with one bracket per request: `turn 1: [thinking text call] [text]`."""
        return "; ".join(
            f"turn {index + 1}: {' '.join(f'[{reply.outline()}]' for reply in replies)}"
            for index, replies in enumerate(self.turns)
        )


class ConversationStalled(AssertionError):
    pass


class ModelRefused(AssertionError):
    """The model's own safety filter declined the prompt, which says nothing about the history LiteLLM replayed."""


class ShapeNotProduced(AssertionError):
    """The model never wrote the shape a case replays, so the run proves nothing about that replay."""


def _cached(part: Mapping[str, object]) -> dict[str, object]:
    return {**part, "cache_control": {"type": "ephemeral"}}


def _parts(content: object) -> tuple[Mapping[str, object], ...]:
    if isinstance(content, str):
        return ({"type": "text", "text": content},) if content else ()
    if isinstance(content, list):
        return tuple(cast(Mapping[str, object], part) for part in cast(list[object], content) if isinstance(part, dict))
    return ()


def _with_last_part_cached(message: Mapping[str, object]) -> Mapping[str, object]:
    parts: Final = _parts(message.get("content"))
    if not parts or parts[-1].get("type") in ("thinking", "redacted_thinking"):
        return message
    return {**message, "content": [*(dict(part) for part in parts[:-1]), _cached(parts[-1])]}


def _last_index(messages: Sequence[Mapping[str, object]], roles: frozenset[str]) -> int | None:
    return next((index for index in reversed(range(len(messages))) if messages[index].get("role") in roles), None)


def cache_breakpoints(
    messages: Sequence[Mapping[str, object]], user_roles: frozenset[str]
) -> tuple[Mapping[str, object], ...]:
    """Claude Code's request shape: a cache breakpoint on the last block of the newest assistant and user messages."""
    marked: Final = frozenset(
        index
        for index in (_last_index(messages, frozenset({"assistant"})), _last_index(messages, user_roles))
        if index is not None
    )
    return tuple(
        _with_last_part_cached(message) if index in marked else message for index, message in enumerate(messages)
    )


def _refused(response: Response) -> bool:
    filtered: Final = response.incomplete_details is not None and response.incomplete_details.reason == "content_filter"
    messages: Final = tuple(item for item in response.output if isinstance(item, ResponseOutputMessage))
    return filtered or any(part.type == "refusal" for message in messages for part in message.content)


def _responses_text(turn: Turn) -> ResponseTextConfigParam | openai.Omit:
    schema: Final = turn.schema()
    if schema is None:
        return openai.omit
    return {"format": {"type": "json_schema", "name": SCHEMA_NAME, "schema": schema, "strict": True}}


def _responses_reply(
    client: openai.OpenAI,
    model: str,
    turn: Turn,
    items: Sequence[ResponseInputItemParam],
    previous_response_id: str | None,
    *,
    stream: bool,
    summary: bool,
) -> tuple[Response, str | None]:
    tools: Final[list[FunctionToolParam]] = [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.schema(),
            "strict": False,
        }
        for tool in turn.tools
    ]
    reasoning: Final[Reasoning] = {"effort": "high", "summary": "auto"} if summary else {"effort": "high"}
    if not stream:
        answered: Final = client.responses.with_raw_response.create(
            model=model,
            input=list(items),
            previous_response_id=previous_response_id,
            tools=tools if tools else openai.omit,
            reasoning=reasoning,
            include=["reasoning.encrypted_content"],
            max_output_tokens=turn.max_output_tokens,
            text=_responses_text(turn),
            extra_body=NO_PROXY_CACHE,
        )
        return answered.parse(), _deployment_id(answered.headers)
    streamed: Final = client.responses.with_raw_response.create(
        model=model,
        input=list(items),
        previous_response_id=previous_response_id,
        tools=tools if tools else openai.omit,
        reasoning=reasoning,
        include=["reasoning.encrypted_content"],
        max_output_tokens=turn.max_output_tokens,
        text=_responses_text(turn),
        stream=True,
        extra_body=NO_PROXY_CACHE,
    )
    events: Final = tuple(streamed.parse())
    last: Final = events[-1] if events else None
    assert isinstance(last, (ResponseCompletedEvent, ResponseIncompleteEvent)), (
        f"responses stream did not complete: {events[-3:]!r}"
    )
    return last.response, _deployment_id(streamed.headers)


@step(
    "Hold a tool-calling conversation with {model} on /v1/responses, stream: {stream}, resend history: {resend_history}"
)
def hold_responses(
    client: openai.OpenAI,
    model: str,
    turns: Sequence[Turn],
    stock: Stock,
    *,
    stream: bool,
    resend_history: bool,
    summary: bool = True,
    before_turn: Callable[[int], None] | None = None,
) -> Transcript:
    history: tuple[ResponseInputItemParam, ...] = ()  # rebind-ok: the conversation grows by one turn per request
    previous: str | None = None  # rebind-ok: each request points at the response before it
    recorded: tuple[tuple[Reply, ...], ...] = ()  # rebind-ok: one entry per finished user turn
    for index, turn in enumerate(turns):
        if before_turn is not None:
            before_turn(index)
        pending: tuple[ResponseInputItemParam, ...] = ({"role": "user", "content": turn.prompt},)
        replies: tuple[Reply, ...] = ()  # rebind-ok: one entry per request in this turn
        for _ in range(MAX_REQUESTS_PER_TURN):
            response, deployment_id = _responses_reply(
                client,
                model,
                turn,
                (*history, *pending) if resend_history else pending,
                None if resend_history else previous,
                stream=stream,
                summary=summary,
            )
            if _refused(response):
                raise ModelRefused(repr(response.output))
            reply = responses_reply(response, deployment_id=deployment_id)
            assert response.status == "completed" or (turn.capped and reply.capped), (
                f"response did not complete: {response!r}"
            )
            history = (
                *history,
                *pending,
                *(cast(ResponseInputItemParam, item.model_dump(exclude_none=True)) for item in response.output),
            )
            previous = response.id
            replies = (*replies, reply)
            if not reply.calls:
                break
            pending = tuple(
                {"type": "function_call_output", "call_id": call.id, "output": stock.result(call)}
                for call in reply.calls
            )
        else:
            raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")
        recorded = (*recorded, replies)
    return Transcript(stock, recorded)


type Rebuild = Callable[[ChatCompletionMessage], tuple[ChatCompletionMessageParam, ...]]


def as_returned(message: ChatCompletionMessage) -> tuple[ChatCompletionMessageParam, ...]:
    return (cast(ChatCompletionMessageParam, message.model_dump(exclude_none=True, exclude={"parsed"})),)


@dataclass(frozen=True, slots=True)
class ChatClient:
    """How a chat client shapes what it sends: the assistant message it keeps, cache breakpoints, and extra fields."""

    rebuild: Rebuild = as_returned
    cache_control: bool = False
    extra_body: Mapping[str, object] = MappingProxyType({})


PLAIN_CHAT_CLIENT: Final = ChatClient()


def _chat_tools(turn: Turn) -> list[ChatCompletionToolParam]:
    return [
        {
            "type": "function",
            "function": {"name": tool.name, "description": tool.description, "parameters": tool.schema()},
        }
        for tool in turn.tools
    ]


def _chat_format(turn: Turn) -> ResponseFormatJSONSchema | openai.Omit:
    schema: Final = turn.schema()
    if schema is None:
        return openai.omit
    return {"type": "json_schema", "json_schema": {"name": SCHEMA_NAME, "schema": schema, "strict": True}}


def _chat_completion(
    client: openai.OpenAI,
    model: str,
    turn: Turn,
    messages: Sequence[ChatCompletionMessageParam],
    chat_client: ChatClient,
    *,
    stream: bool,
) -> ChatCompletion:
    tools: Final = _chat_tools(turn)
    extra_body: Final = {**NO_PROXY_CACHE, **chat_client.extra_body}
    if not stream:
        completion: Final = client.chat.completions.create(
            model=model,
            messages=list(messages),
            tools=tools if tools else openai.omit,
            reasoning_effort="high",
            max_completion_tokens=turn.max_output_tokens,
            response_format=_chat_format(turn),
            extra_body=extra_body,
        )
        if completion.choices[0].finish_reason == "content_filter":
            raise ModelRefused(repr(completion.choices[0]))
        return completion
    with client.chat.completions.stream(
        model=model,
        messages=list(messages),
        tools=tools if tools else openai.omit,
        reasoning_effort="high",
        max_completion_tokens=turn.max_output_tokens,
        response_format=_chat_format(turn),
        stream_options={"include_usage": True} if chat_client.cache_control else openai.omit,
        extra_body=extra_body,
    ) as events:
        try:
            return events.get_final_completion()
        except openai.LengthFinishReasonError as cut:
            return cut.completion
        except openai.ContentFilterFinishReasonError as refusal:
            raise ModelRefused(str(refusal)) from refusal


def _chat_sent(
    history: Sequence[ChatCompletionMessageParam], chat_client: ChatClient
) -> Sequence[ChatCompletionMessageParam]:
    if not chat_client.cache_control:
        return history
    marked: Final = cache_breakpoints(cast(Sequence[Mapping[str, object]], history), frozenset({"user", "tool"}))
    return cast(Sequence[ChatCompletionMessageParam], marked)


@step("Hold a tool-calling conversation with {model} on /v1/chat/completions, stream: {stream}")
def hold_chat(
    client: openai.OpenAI,
    model: str,
    turns: Sequence[Turn],
    stock: Stock,
    *,
    stream: bool,
    chat_client: ChatClient = PLAIN_CHAT_CLIENT,
    before_turn: Callable[[int], None] | None = None,
) -> Transcript:
    history: tuple[ChatCompletionMessageParam, ...] = ()  # rebind-ok: the conversation grows by one turn per request
    recorded: tuple[tuple[Reply, ...], ...] = ()  # rebind-ok: one entry per finished user turn
    for index, turn in enumerate(turns):
        if before_turn is not None:
            before_turn(index)
        history = (*history, {"role": "user", "content": turn.prompt})
        replies: tuple[Reply, ...] = ()  # rebind-ok: one entry per request in this turn
        for _ in range(MAX_REQUESTS_PER_TURN):
            completion = _chat_completion(
                client, model, turn, _chat_sent(history, chat_client), chat_client, stream=stream
            )
            reply = chat_reply(completion)
            history = (
                *history,
                *chat_client.rebuild(completion.choices[0].message),
                *(
                    cast(
                        ChatCompletionMessageParam,
                        {"role": "tool", "tool_call_id": call.id, "content": stock.result(call)},
                    )
                    for call in reply.calls
                ),
            )
            replies = (*replies, reply)
            if not reply.calls:
                break
        else:
            raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")
        recorded = (*recorded, replies)
    return Transcript(stock, recorded)


type ThinkingMode = Literal["adaptive", "enabled", "between_tools"]

ENABLED_THINKING_BUDGET: Final = 4096


@dataclass(frozen=True, slots=True)
class MessagesClient:
    """How a /v1/messages client shapes what it sends: its thinking mode, cache breakpoints, stop sequences, the
    provider's own server tools next to the turn's function tools, and request fields the gateway reads."""

    thinking: ThinkingMode = "adaptive"
    cache_control: bool = False
    stop_sequences: tuple[str, ...] = ()
    server_tools: tuple[ToolUnionParam, ...] = ()
    extra_body: Mapping[str, object] = MappingProxyType({})


PLAIN_MESSAGES_CLIENT: Final = MessagesClient()


def _thinking(mode: ThinkingMode) -> ThinkingConfigParam | anthropic.Omit:
    match mode:
        case "adaptive":
            return {"type": "adaptive"}
        case "enabled":
            return {"type": "enabled", "budget_tokens": ENABLED_THINKING_BUDGET}
        case "between_tools":
            return anthropic.omit


def _messages_extra_body(messages_client: MessagesClient) -> dict[str, object]:
    between_tools: Final = (
        {"thinking": {"type": "between_tools"}} if messages_client.thinking == "between_tools" else {}
    )
    return {**NO_PROXY_CACHE, **between_tools, **messages_client.extra_body}


def _output_config(turn: Turn) -> OutputConfigParam:
    schema: Final = turn.schema()
    if schema is None:
        return {"effort": "high"}
    return {"effort": "high", "format": {"type": "json_schema", "schema": schema}}


def _messages_tools(turn: Turn, messages_client: MessagesClient) -> list[ToolUnionParam]:
    return [
        *({"name": tool.name, "description": tool.description, "input_schema": tool.schema()} for tool in turn.tools),
        *messages_client.server_tools,
    ]


APPLIED_GUARDRAILS_HEADER: Final = "x-litellm-applied-guardrails"
DEPLOYMENT_ID_HEADER: Final = "x-litellm-model-id"


@dataclass(frozen=True, slots=True)
class _Answer:
    message: Message
    applied_guardrails: frozenset[str]
    safeguard_verdicts: tuple[SafeguardVerdict, ...]
    deployment_id: str | None


class _ToolUseVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    reason: str | None = None

    def label(self) -> str:
        return self.type if self.reason is None else f"{self.type} ({self.reason})"


class _SafeguardStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: str
    tool_uses: Mapping[str, _ToolUseVerdict] = Field(default_factory=dict)


class _SafeguardResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: _SafeguardStatus


class _SafeguardFields(BaseModel):
    """The `safeguard_results` the proxy stamps on a reply, or on a stream's final message_delta. A classifier that
    failed or that the proxy cannot serve still stamps them, as `unavailable` or `unsupported` instead of `evaluated`."""

    model_config = ConfigDict(frozen=True)

    safeguard_results: tuple[_SafeguardResult, ...] = ()


def _verdicts(results: Sequence[_SafeguardResult]) -> Iterator[SafeguardVerdict]:
    for result in results:
        if not result.status.tool_uses:
            yield SafeguardVerdict(result.status.type)
        yield from (SafeguardVerdict(verdict.label(), call_id) for call_id, verdict in result.status.tool_uses.items())


def safeguard_verdicts(fields: Mapping[str, object] | None) -> tuple[SafeguardVerdict, ...]:
    """One verdict per tool call the proxy's classifier looked at, keyed by that call's id, or the status itself when it
    covered no tool call."""
    return tuple(_verdicts(_SafeguardFields.model_validate(fields or {}).safeguard_results))


def _deployment_id(headers: Mapping[str, str]) -> str | None:
    return headers[DEPLOYMENT_ID_HEADER] if DEPLOYMENT_ID_HEADER in headers else None


def _guardrail_names(headers: Mapping[str, str]) -> frozenset[str]:
    header: Final = headers[APPLIED_GUARDRAILS_HEADER] if APPLIED_GUARDRAILS_HEADER in headers else ""
    return frozenset(name.strip() for name in header.split(",") if name.strip())


def _message(
    client: anthropic.Anthropic,
    model: str,
    turn: Turn,
    messages: Sequence[MessageParam],
    messages_client: MessagesClient,
    *,
    stream: bool,
) -> _Answer:
    tools: Final = _messages_tools(turn, messages_client)
    stop_sequences: Final = list(messages_client.stop_sequences)
    if not stream:
        raw: Final = client.messages.with_raw_response.create(
            model=model,
            messages=list(messages),
            tools=tools if tools else anthropic.omit,
            max_tokens=turn.max_output_tokens,
            thinking=_thinking(messages_client.thinking),
            output_config=_output_config(turn),
            stop_sequences=stop_sequences if stop_sequences else anthropic.omit,
            extra_body=_messages_extra_body(messages_client),
        )
        message: Final = raw.parse()
        return _Answer(
            message, _guardrail_names(raw.headers), safeguard_verdicts(message.model_extra), _deployment_id(raw.headers)
        )
    with client.messages.stream(
        model=model,
        messages=list(messages),
        tools=tools if tools else anthropic.omit,
        max_tokens=turn.max_output_tokens,
        thinking=_thinking(messages_client.thinking),
        output_config=_output_config(turn),
        stop_sequences=stop_sequences if stop_sequences else anthropic.omit,
        extra_body=_messages_extra_body(messages_client),
    ) as events:
        deltas: Final = tuple(event.delta for event in events if event.type == "message_delta")
        streamed: Final = events.get_final_message()
        applied: Final = _guardrail_names(events.response.headers)
        served_by: Final = _deployment_id(events.response.headers)
    stamped: Final = next(
        (delta.model_extra for delta in reversed(deltas) if "safeguard_results" in (delta.model_extra or {})), None
    )
    return _Answer(streamed, applied, safeguard_verdicts(stamped), served_by)


def _messages_sent(history: Sequence[MessageParam], messages_client: MessagesClient) -> Sequence[MessageParam]:
    if not messages_client.cache_control:
        return history
    marked: Final = cache_breakpoints(cast(Sequence[Mapping[str, object]], history), frozenset({"user"}))
    return cast(Sequence[MessageParam], marked)


@step("Hold a tool-calling conversation with {model} on /v1/messages, stream: {stream}")
def hold_messages(
    client: anthropic.Anthropic,
    model: str,
    turns: Sequence[Turn],
    stock: Stock,
    *,
    stream: bool,
    messages_client: MessagesClient = PLAIN_MESSAGES_CLIENT,
    before_turn: Callable[[int], None] | None = None,
) -> Transcript:
    history: tuple[MessageParam, ...] = ()  # rebind-ok: the conversation grows by one turn per request
    recorded: tuple[tuple[Reply, ...], ...] = ()  # rebind-ok: one entry per finished user turn
    for index, turn in enumerate(turns):
        if before_turn is not None:
            before_turn(index)
        history = (*history, {"role": "user", "content": turn.prompt})
        replies: tuple[Reply, ...] = ()  # rebind-ok: one entry per request in this turn
        for _ in range(MAX_REQUESTS_PER_TURN):
            answer = _message(
                client, model, turn, _messages_sent(history, messages_client), messages_client, stream=stream
            )
            message = answer.message
            if message.stop_reason == "refusal":
                raise ModelRefused(repr(message))
            reply = messages_reply(
                message,
                applied_guardrails=answer.applied_guardrails,
                safeguard_verdicts=answer.safeguard_verdicts,
                deployment_id=answer.deployment_id,
            )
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
            replies = (*replies, reply)
            if not reply.calls:
                break
            history = (
                *history,
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": call.id, "content": stock.result(call)}
                        for call in reply.calls
                    ],
                },
            )
        else:
            raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")
        recorded = (*recorded, replies)
    return Transcript(stock, recorded)


MODEL_CHOICE_ATTEMPTS: Final = 3

type Shape = Callable[[Transcript], str | None]


def _held(hold: Callable[[], Transcript], shape: Shape, attempts: int) -> Transcript:
    try:
        transcript: Final = hold()
    except ModelRefused:
        if attempts == 1:
            raise
        return _held(hold, shape, attempts - 1)
    missing: Final = shape(transcript)
    if missing is None:
        return transcript
    if attempts == 1:
        raise ShapeNotProduced(
            f"shape not produced in {MODEL_CHOICE_ATTEMPTS} conversations: {missing}. The last one wrote "
            f"{transcript.outline()}"
        )
    return _held(hold, shape, attempts - 1)


def hold_shaped(hold: Callable[[], Transcript], shape: Shape) -> Transcript:
    """A refusal or a conversation without the shape is the model's choice on that run, so only those are tried again."""
    return _held(hold, shape, MODEL_CHOICE_ATTEMPTS)


def called_a_tool(transcript: Transcript) -> str | None:
    return None if transcript.tool_calls else f"the model never called the tool: {transcript.answer!r}"


def assert_recalls(transcript: Transcript, value: object, *, turn: int = -1) -> None:
    answer: Final = transcript.answer_to(turn)
    number: Final = range(1, len(transcript.turns) + 1)[turn]
    assert str(value) in answer, (
        f"turn {number} should repeat {value}, which only the earlier turns hold, so the model lost the tool result or "
        f"the earlier turns: {answer!r}"
    )


def all_of(*shapes: Shape) -> Shape:
    def first_missing(transcript: Transcript) -> str | None:
        return next((missing for shape in shapes if (missing := shape(transcript)) is not None), None)

    return first_missing


def assert_agent_finishes(hold: Callable[[], Transcript], *shapes: Shape) -> Transcript:
    """The suite's pass rule: the model called the tool, and the last answer repeats the units the first call got."""
    transcript: Final = hold_shaped(hold, all_of(called_a_tool, *shapes))
    assert_recalls(transcript, transcript.stock.units[WAREHOUSES[0]])
    return transcript
