"""Conversations for the launch cases that put provider-hosted tools, documents or compaction next to get_inventory.

Each driver resends the whole history on every request and answers every client tool call through the case's
`answer`, like the suite's own conversations. After each user turn it hands that turn's replies to the case's
checkpoint, which raises ShapeNotProduced when the model did not write the shape the case needs there. That is the
model's choice on that run, so `assert_case_holds` holds the conversation again, up to MODEL_CHOICE_ATTEMPTS times."""

from __future__ import annotations

import dataclasses
import functools
import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, cast

import anthropic
import openai
import pytest
from pydantic import TypeAdapter
from anthropic.types.beta import BetaMessage, BetaMessageParam, BetaToolUnionParam, BetaToolUseBlock
from e2e_config import REQUEST_TIMEOUT, unique_marker
from e2e_metadata import Capability, Domain, Mode, Route, Subject, meta, step
from lifecycle import ResourceManager
from llm_translation.sdk_clients import NO_PROXY_CACHE
from model_launch.conversations import (
    MAX_OUTPUT_TOKENS,
    MAX_REQUESTS_PER_TURN,
    MODEL_CHOICE_ATTEMPTS,
    TOOL_DESCRIPTION,
    TOOL_NAME,
    TOOL_SCHEMA,
    ConversationStalled,
    ModelRefused,
)
from model_launch.launch_models import LAUNCH_MODELS, LaunchRoute, deployment_params, provider_for
from models import LiteLLMParamsBody, ModelInfoBody, ModelNewBody
from openai import Omit
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageParam,
    ChatCompletionToolUnionParam,
)
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseInputItemParam,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ToolParam,
)
from openai.types.shared_params import Reasoning, ReasoningEffort
from proxy_client import ProxyClient

type JsonObject = Mapping[str, object]
type Checkpoint[R] = Callable[[int, tuple[R, ...]], None]

NOTHING: Final[JsonObject] = MappingProxyType({})
SERVER_SIDE_STEPS_TIMEOUT: Final = max(REQUEST_TIMEOUT, 300.0)
HIGH_REASONING: Final[Reasoning] = {"effort": "high", "summary": "auto"}
_BLOCKS: Final = TypeAdapter(list[dict[str, object]])
_FIELDS: Final = TypeAdapter(dict[str, object])

CHAT_INVENTORY_TOOL: Final[JsonObject] = MappingProxyType(
    {"type": "function", "function": {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "parameters": TOOL_SCHEMA}}
)
CLAUDE_MODELS: Final = frozenset(model for model, routes in LAUNCH_MODELS.models.items() if "anthropic" in routes)
RESPONSES_INVENTORY_TOOL: Final[JsonObject] = MappingProxyType(
    {"type": "function", "name": TOOL_NAME, "description": TOOL_DESCRIPTION, "parameters": TOOL_SCHEMA, "strict": False}
)
MESSAGES_INVENTORY_TOOL: Final[JsonObject] = MappingProxyType(
    {"name": TOOL_NAME, "description": TOOL_DESCRIPTION, "input_schema": TOOL_SCHEMA}
)


class ShapeNotProduced(AssertionError):
    """The model did not write the shape the case replays, so the run says nothing about LiteLLM's replay of it."""


class KnownBugHit(Exception):
    pass


@dataclass(frozen=True, slots=True)
class KnownBug:
    """An open LiteLLM bug that breaks a leg. On a leg it breaks every run, the leg is a strict xfail that expects only
    this error. On a leg it breaks on some runs only, because the model writes the triggering shape only sometimes,
    the leg is skipped, since a strict xfail there would fail on every run the model avoided it. A bug that shows up as
    more than one error lists each other one with `also_seen_as`."""

    reason: str
    error: type[Exception]
    says: str
    every_run: bool = True
    other_signs: tuple[tuple[type[Exception], str], ...] = ()

    def on_some_runs(self) -> KnownBug:
        return dataclasses.replace(self, every_run=False)

    def also_seen_as(self, error: type[Exception], says: str) -> KnownBug:
        return dataclasses.replace(self, other_signs=(*self.other_signs, (error, says)))

    def errors(self) -> tuple[type[Exception], ...]:
        return (self.error, *(error for error, _ in self.other_signs))

    def matches(self, error: Exception) -> bool:
        signs: Final = ((self.error, self.says), *self.other_signs)
        return any(isinstance(error, kind) and says in str(error) for kind, says in signs)


@dataclass(frozen=True, slots=True)
class Turn:
    content: str | tuple[JsonObject, ...]
    tools: tuple[JsonObject, ...]
    extra_body: JsonObject = NOTHING


@dataclass(frozen=True, slots=True)
class Recall:
    last_answer: str
    remembered: str


def plain(value: object) -> object:
    """A JSON-ready copy, since the SDKs serialize neither MappingProxyType nor tuples inside extra_body."""
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in cast("Mapping[object, object]", value).items()}
    if isinstance(value, (tuple, list)):
        return [plain(item) for item in cast("Sequence[object]", value)]
    return value


def provider_fields(reply: ChatCompletion) -> Mapping[str, object]:
    """The `provider_specific_fields` LiteLLM adds to a chat message, an extra field the OpenAI SDK leaves untyped."""
    return _FIELDS.validate_python(reply.choices[0].message.model_dump().get("provider_specific_fields") or {})


def fresh_units() -> int:
    return 100 + secrets.randbelow(900)


def inventory_output(units: int) -> str:
    return f'{{"units": {units}}}'


def launch_legs(
    route: Route,
    mode: Mode,
    on: frozenset[LaunchRoute],
    capabilities: tuple[Capability, ...],
    bugs: Mapping[str, KnownBug | None] = MappingProxyType({}),
    among: frozenset[str] | None = None,
) -> pytest.MarkDecorator:
    """One leg per launch model on each of `on` that it lists, keyed `<model>-<route>` like the suite's own legs, for
    the models in `among` when it is given. A bug keyed by a route alone covers every model on that route, so a model
    added to the launch list later gets the mark too, and a `<model>-<route>` key overrides it for that model."""
    return pytest.mark.parametrize(
        ("model", "provider_route", "bug"),
        [
            _leg(route, mode, model, provider_route, capabilities, _bug_for(bugs, model, provider_route))
            for model, provider_route in LAUNCH_MODELS.launches(on)
            if among is None or model in among
        ],
    )


def _bug_for(bugs: Mapping[str, KnownBug | None], model: str, provider_route: LaunchRoute) -> KnownBug | None:
    leg: Final = f"{model}-{provider_route}"
    return bugs[leg] if leg in bugs else bugs.get(provider_route)


def _leg(
    route: Route,
    mode: Mode,
    model: str,
    provider_route: LaunchRoute,
    capabilities: tuple[Capability, ...],
    bug: KnownBug | None,
) -> object:
    subject: Final = meta(
        Subject(
            domain=Domain.LLM_TRANSLATION,
            route=route,
            providers=(provider_for(provider_route),),
            models=(model,),
            capabilities=capabilities,
            mode=mode,
        )
    )
    marks: Final = (subject,) if bug is None else (subject, _bug_mark(bug))
    return pytest.param(model, provider_route, bug, id=f"{model}-{provider_route}", marks=marks)


def _bug_mark(bug: KnownBug) -> pytest.MarkDecorator:
    if bug.every_run:
        return pytest.mark.xfail(raises=KnownBugHit, strict=True, reason=bug.reason)
    return pytest.mark.skip(reason=f"{bug.reason}, on some runs only")


def register(
    proxy: ProxyClient,
    resources: ResourceManager,
    params: LiteLLMParamsBody,
    model_info: ModelInfoBody | None = None,
) -> str:
    name: Final = f"e2e-model-launch-{unique_marker()}"
    model_id: Final = proxy.register_model(
        ModelNewBody(model_name=name, litellm_params=params, model_info=model_info or ModelInfoBody())
    )
    resources.defer(lambda: proxy.delete_model(model_id))
    return name


def register_launch(proxy: ProxyClient, resources: ResourceManager, model: str, provider_route: LaunchRoute) -> str:
    return register(proxy, resources, deployment_params(model, provider_route))


def _attempt(hold: Callable[[], Recall], attempts: int) -> Recall:
    try:
        return hold()
    except (ShapeNotProduced, ModelRefused):
        if attempts == 1:
            raise
    return _attempt(hold, attempts - 1)


def _expecting(bug: KnownBug | None, hold: Callable[[], Recall]) -> Recall:
    if bug is None:
        return hold()
    try:
        return hold()
    except bug.errors() as error:
        if not bug.matches(error):
            raise
        raise KnownBugHit(f"{bug.reason}: {error}") from error


def assert_case_holds(hold: Callable[[], Recall], bug: KnownBug | None = None) -> None:
    """A missing shape or a refusal is the model's choice on that run, so only those are tried again."""
    recall: Final = _expecting(bug, lambda: _attempt(hold, MODEL_CHOICE_ATTEMPTS))
    assert recall.remembered in recall.last_answer, (
        f"an earlier turn gave {recall.remembered}, and the last answer does not repeat it, so the model lost that "
        f"turn or its tool result: {recall.last_answer!r}"
    )


def chat_inventory_answer(units: int) -> Callable[[ChatCompletionMessageFunctionToolCall], JsonObject]:
    return lambda call: {"role": "tool", "tool_call_id": call.id, "content": inventory_output(units)}


def responses_inventory_answer(units: int) -> Callable[[ResponseFunctionToolCall], JsonObject]:
    return lambda call: {"type": "function_call_output", "call_id": call.call_id, "output": inventory_output(units)}


def messages_inventory_answer(units: int) -> Callable[[BetaToolUseBlock], JsonObject]:
    return lambda call: {"type": "tool_result", "tool_use_id": call.id, "content": inventory_output(units)}


def _refusing[**P, R](reply: Callable[P, R]) -> Callable[P, R]:
    """A provider's prompt filter answers 400 before the model runs, which LiteLLM reports as a content policy error."""

    @functools.wraps(reply)
    def call(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return reply(*args, **kwargs)
        except (openai.BadRequestError, anthropic.BadRequestError) as error:
            if "ContentPolicyViolationError" not in str(error):
                raise
            raise ModelRefused(str(error)) from error

    return call


def _chat_tools(turn: Turn) -> frozenset[str]:
    """The client's own functions, so a hosted call LiteLLM lists among the tool calls is never answered as one"""
    return frozenset(
        str(cast("JsonObject", tool["function"])["name"]) for tool in turn.tools if tool.get("type") == "function"
    )


@_refusing
def _chat_reply(
    client: openai.OpenAI,
    model: str,
    messages: Sequence[JsonObject],
    turn: Turn,
    *,
    stream: bool,
    reasoning_effort: ReasoningEffort | Omit,
) -> ChatCompletion:
    history: Final = cast("list[ChatCompletionMessageParam]", plain(messages))
    tools: Final = cast("list[ChatCompletionToolUnionParam]", plain(turn.tools))
    extra_body: Final = cast("dict[str, object]", plain({**NO_PROXY_CACHE, **turn.extra_body}))
    if not stream:
        completion: Final = client.chat.completions.create(
            model=model,
            messages=history,
            tools=tools,
            reasoning_effort=reasoning_effort,
            max_completion_tokens=MAX_OUTPUT_TOKENS,
            extra_body=extra_body,
        )
        if completion.choices[0].finish_reason == "content_filter":
            raise ModelRefused(repr(completion.choices[0]))
        return completion
    with client.chat.completions.stream(
        model=model,
        messages=history,
        tools=tools,
        reasoning_effort=reasoning_effort,
        max_completion_tokens=MAX_OUTPUT_TOKENS,
        extra_body=extra_body,
    ) as events:
        try:
            return events.get_final_completion()
        except openai.ContentFilterFinishReasonError as refusal:
            raise ModelRefused(str(refusal)) from refusal


@step("Hold a /v1/chat/completions conversation with {model}, stream: {stream}")
def hold_chat(
    client: openai.OpenAI,
    model: str,
    turns: Sequence[Turn],
    *,
    stream: bool,
    answer: Callable[[ChatCompletionMessageFunctionToolCall], JsonObject],
    checkpoint: Checkpoint[ChatCompletion],
    reasoning_effort: ReasoningEffort | Omit = "high",
) -> str:
    patient: Final = client.with_options(timeout=SERVER_SIDE_STEPS_TIMEOUT)
    history: tuple[JsonObject, ...] = ()  # rebind-ok: the conversation grows by one turn per request
    text = ""  # rebind-ok: the last answer replaces the one before it
    for index, turn in enumerate(turns):
        history = (*history, {"role": "user", "content": turn.content})
        replies: tuple[ChatCompletion, ...] = ()  # rebind-ok: this turn's replies, one per request
        for _ in range(MAX_REQUESTS_PER_TURN):
            reply = _chat_reply(patient, model, history, turn, stream=stream, reasoning_effort=reasoning_effort)
            message = reply.choices[0].message
            calls = tuple(
                call
                for call in message.tool_calls or ()
                if isinstance(call, ChatCompletionMessageFunctionToolCall) and call.function.name in _chat_tools(turn)
            )
            history = (
                *history,
                message.model_dump(exclude_none=True, exclude={"parsed"}),
                *(answer(call) for call in calls),
            )
            replies = (*replies, reply)
            text = message.content or ""
            if not calls:
                break
        else:
            raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")
        checkpoint(index, replies)
    return text


@_refusing
def _responses_reply(
    client: openai.OpenAI,
    model: str,
    items: Sequence[JsonObject],
    turn: Turn,
    *,
    stream: bool,
    reasoning: Reasoning,
) -> Response:
    history: Final = cast("list[ResponseInputItemParam]", plain(items))
    tools: Final = cast("list[ToolParam]", plain(turn.tools))
    extra_body: Final = cast("dict[str, object]", plain({**NO_PROXY_CACHE, **turn.extra_body}))
    if not stream:
        return client.responses.create(
            model=model,
            input=history,
            tools=tools,
            reasoning=reasoning,
            include=["reasoning.encrypted_content"],
            max_output_tokens=MAX_OUTPUT_TOKENS,
            extra_body=extra_body,
        )
    events: Final = tuple(
        client.responses.create(
            model=model,
            input=history,
            tools=tools,
            reasoning=reasoning,
            include=["reasoning.encrypted_content"],
            max_output_tokens=MAX_OUTPUT_TOKENS,
            stream=True,
            extra_body=extra_body,
        )
    )
    last: Final = events[-1] if events else None
    assert isinstance(last, (ResponseCompletedEvent, ResponseIncompleteEvent)), (
        f"responses stream did not complete: {events[-3:]!r}"
    )
    return last.response


def _responses_refused(reply: Response) -> bool:
    filtered: Final = reply.incomplete_details is not None and reply.incomplete_details.reason == "content_filter"
    messages: Final = tuple(item for item in reply.output if isinstance(item, ResponseOutputMessage))
    return filtered or any(_refusal_part(message) for message in messages)


def _refusal_part(message: ResponseOutputMessage) -> bool:
    """A persistent reasoning item can arrive parsed as a message whose content is None."""
    content: Final = cast("list[ResponseOutputText | ResponseOutputRefusal] | None", message.content) or []
    return any(part.type == "refusal" for part in content)


@step("Hold a /v1/responses conversation with {model}, stream: {stream}")
def hold_responses(
    client: openai.OpenAI,
    model: str,
    turns: Sequence[Turn],
    *,
    stream: bool,
    answer: Callable[[ResponseFunctionToolCall], JsonObject],
    checkpoint: Checkpoint[Response],
    reasoning: Reasoning = HIGH_REASONING,
) -> str:
    patient: Final = client.with_options(timeout=SERVER_SIDE_STEPS_TIMEOUT)
    history: tuple[JsonObject, ...] = ()  # rebind-ok: the conversation grows by one turn per request
    text = ""  # rebind-ok: the last answer replaces the one before it
    for index, turn in enumerate(turns):
        pending: tuple[JsonObject, ...] = ({"role": "user", "content": turn.content},)  # rebind-ok: next inputs
        replies: tuple[Response, ...] = ()  # rebind-ok: this turn's replies, one per request
        for _ in range(MAX_REQUESTS_PER_TURN):
            reply = _responses_reply(patient, model, (*history, *pending), turn, stream=stream, reasoning=reasoning)
            if _responses_refused(reply):
                raise ModelRefused(repr(reply.output))
            assert reply.status == "completed", f"response did not complete: {reply!r}"
            calls = tuple(item for item in reply.output if isinstance(item, ResponseFunctionToolCall))
            history = (*history, *pending, *(item.model_dump(exclude_none=True) for item in reply.output))
            replies = (*replies, reply)
            text = reply.output_text
            if not calls:
                break
            pending = tuple(answer(call) for call in calls)
        else:
            raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")
        checkpoint(index, replies)
    return text


@_refusing
def _messages_reply(
    client: anthropic.Anthropic,
    model: str,
    messages: Sequence[JsonObject],
    turn: Turn,
    *,
    stream: bool,
    betas: tuple[str, ...],
) -> BetaMessage:
    history: Final = cast("list[BetaMessageParam]", plain(messages))
    tools: Final = cast("list[BetaToolUnionParam]", plain(turn.tools))
    extra_body: Final = cast("dict[str, object]", plain({**NO_PROXY_CACHE, **turn.extra_body}))
    if not stream:
        return client.beta.messages.create(
            model=model,
            messages=history,
            tools=tools,
            max_tokens=MAX_OUTPUT_TOKENS,
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
            betas=list(betas),
            extra_body=extra_body,
        )
    with client.beta.messages.stream(
        model=model,
        messages=history,
        tools=tools,
        max_tokens=MAX_OUTPUT_TOKENS,
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        betas=list(betas),
        extra_body=extra_body,
    ) as events:
        return events.get_final_message()


@step("Hold a /v1/messages conversation with {model}, stream: {stream}")
def hold_messages(
    client: anthropic.Anthropic,
    model: str,
    turns: Sequence[Turn],
    *,
    stream: bool,
    answer: Callable[[BetaToolUseBlock], JsonObject],
    checkpoint: Checkpoint[BetaMessage],
    betas: tuple[str, ...] = (),
) -> str:
    patient: Final = client.with_options(timeout=SERVER_SIDE_STEPS_TIMEOUT)
    history: tuple[JsonObject, ...] = ()  # rebind-ok: the conversation grows by one turn per request
    text = ""  # rebind-ok: the last answer replaces the one before it
    for index, turn in enumerate(turns):
        history = (*history, {"role": "user", "content": turn.content})
        replies: tuple[BetaMessage, ...] = ()  # rebind-ok: this turn's replies, one per request
        for _ in range(MAX_REQUESTS_PER_TURN):
            reply = _messages_reply(patient, model, history, turn, stream=stream, betas=betas)
            if reply.stop_reason == "refusal":
                raise ModelRefused(repr(reply))
            calls = tuple(block for block in reply.content if isinstance(block, BetaToolUseBlock))
            assistant: JsonObject = {
                "role": "assistant",
                "content": _BLOCKS.validate_python(reply.model_dump(exclude_none=True)["content"]),
            }
            history = (*history, assistant)
            replies = (*replies, reply)
            text = "".join(block.text for block in reply.content if block.type == "text")
            if calls:
                history = (*history, {"role": "user", "content": [answer(call) for call in calls]})
            elif reply.stop_reason != "pause_turn":
                break
        else:
            raise ConversationStalled(f"{model} was still calling tools after {MAX_REQUESTS_PER_TURN} requests")
        checkpoint(index, replies)
    return text
