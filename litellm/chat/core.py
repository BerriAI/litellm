from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import aclosing
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import groupby
from typing import Final, TypeAlias
from uuid import uuid4

import anyio

import litellm
from litellm.types.utils import ChatCompletionDeltaToolCall, ModelResponse, ModelResponseStream

from .mcp import MCPTool
from .models import (
    DEFAULT_CHAT_TITLE,
    ChatDraft,
    ChatEvent,
    ChatRecord,
    Message,
    MessagePart,
    ModelAttribution,
    StoredTurn,
    TextPart,
    ToolPart,
    TurnRequest,
    TurnReservation,
    TurnStatus,
)
from .stores import ChatNotFound, ChatStore, create_conversation, persist_turn, reserve_turn
from .tools import ChatCompletionToolParam, ChatTool, ChatToolset

Completion: TypeAlias = Callable[
    [str, str, Sequence[Mapping[str, object]], Sequence[ChatCompletionToolParam]],
    AsyncGenerator[ModelResponseStream, None],
]


def _replay(message: Message) -> Sequence[Mapping[str, object]]:
    if message.status != "complete":
        return []
    result: Final[list[Mapping[str, object]]] = []  # mutable-ok: local replay accumulator
    text: Final[list[str]] = []  # mutable-ok: text preceding the next tool batch
    for is_tool, group in groupby(message.parts, lambda part: isinstance(part, ToolPart)):
        if is_tool:
            tools = tuple(part for part in group if isinstance(part, ToolPart))
            for _, batch in groupby(tools, lambda part: part.step):
                calls = tuple(batch)
                result.append(
                    _assistant_tool_message(
                        "".join(text), [_tool_call(part.id, part.name, part.arguments) for part in calls]
                    )
                )
                text.clear()
                result.extend({"role": "tool", "tool_call_id": part.id, "content": part.output} for part in calls)
        else:
            text.extend(part.text for part in group if isinstance(part, TextPart) and part.type == "text")
    result.extend({"role": message.role, "content": content} for content in text)
    return result


def _assistant_tool_message(content: str, calls: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    return {"role": "assistant", **({"content": content} if content else {}), "tool_calls": calls}


def _tool_call(call_id: str, name: str, arguments: str) -> Mapping[str, object]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


@dataclass
class _Call:
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)  # mutable-ok: incremental tool input


@dataclass
class _Round:
    text_id: str = field(default_factory=lambda: uuid4().hex)
    reasoning_id: str = field(default_factory=lambda: uuid4().hex)
    text: list[str] = field(default_factory=list)  # mutable-ok: incremental text
    reasoning: list[str] = field(default_factory=list)  # mutable-ok: incremental reasoning
    calls: dict[int, _Call] = field(default_factory=dict)  # mutable-ok: indexed tool fragments
    finish_reason: str | None = None
    model: str | None = None

    def consume(self, chunk: ModelResponseStream) -> Sequence[ChatEvent]:
        if chunk.model:
            self.model = chunk.model
        if not chunk.choices:
            return []
        choice: Final = chunk.choices[0]
        if choice.finish_reason is not None:
            self.finish_reason = choice.finish_reason
        delta: Final = choice.delta
        events: Final[list[ChatEvent]] = []  # mutable-ok: events for the current chunk
        reasoning: Final = getattr(delta, "reasoning_content", None)
        if isinstance(reasoning, str) and reasoning:
            if not self.reasoning:
                events.append(ChatEvent(type="reasoning-start", id=self.reasoning_id))
            self.reasoning.append(reasoning)
            events.append(ChatEvent(type="reasoning-delta", id=self.reasoning_id, delta=reasoning))
        if delta.content:
            if not self.text:
                events.append(ChatEvent(type="text-start", id=self.text_id))
            self.text.append(delta.content)
            events.append(ChatEvent(type="text-delta", id=self.text_id, delta=delta.content))
        for item in delta.tool_calls or ():
            if not isinstance(item, ChatCompletionDeltaToolCall):
                raise TypeError("Unsupported tool call type")
            call = self.calls.setdefault(item.index, _Call())
            if item.id:
                call.id = item.id
            if item.function.name:
                call.name += item.function.name
            if item.function.arguments:
                call.arguments.append(item.function.arguments)
        return events


class Chat:
    def __init__(
        self,
        *,
        default_model: str,
        store: ChatStore,
        system_prompt: str | None = None,
        tools: Sequence[ChatTool] = (),
        max_tool_rounds: int = 5,
        completion: Completion | None = None,
    ) -> None:
        if max_tool_rounds < 0:
            raise ValueError("max_tool_rounds must be nonnegative")
        validated_model: Final = ChatDraft(default_model=default_model).default_model
        assert validated_model is not None
        self.default_model = validated_model
        self.store = store
        self._system_prompt = system_prompt
        self._tools = {tool.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("Tool names must be unique")
        self._definitions = tuple(tool.definition() for tool in tools)
        self._max_tool_rounds = max_tool_rounds
        self._completion = completion

    async def create_conversation(
        self,
        *,
        owner: str,
        title: str = DEFAULT_CHAT_TITLE,
        default_model: str | None = None,
    ) -> ChatRecord:
        return await self.create(
            owner, ChatDraft(title=title, default_model=self.default_model if default_model is None else default_model)
        )

    async def create(self, owner: str, draft: ChatDraft) -> ChatRecord:
        if draft.default_model is None:
            raise ValueError("A model is required")
        return await create_conversation(self.store, owner, draft)

    async def history(self, owner: str, conversation_id: str) -> ChatRecord | None:
        record: Final = await self.store.load(owner, conversation_id)
        return record if record is not None and record.a2a_agent_id is None else None

    async def stream_turn(
        self,
        *,
        owner: str,
        conversation_id: str,
        message_id: str,
        text: str,
        model: str | None = None,
        toolsets: Sequence[ChatToolset] = (),
    ) -> AsyncGenerator[ChatEvent, None]:
        request: Final = TurnRequest(message_id=message_id, text=text, model=model)
        parts: Final[list[MessagePart]] = []  # mutable-ok: parts collected during streaming
        current: Final = await self.history(owner, conversation_id)
        if current is None:
            raise ChatNotFound("Model conversation not found")
        discovered: Final = tuple([tool async for tool in _discover_tools(toolsets)])
        tools: Final = {**self._tools, **{tool.name: tool for tool in discovered}}
        if len(tools) != len(self._tools) + len(discovered):
            raise ValueError("Tool names must be unique")
        definitions: Final = (*self._definitions, *(tool.definition() for tool in discovered))
        reservation: Final = await self._reserve(owner, current, request)
        requested: Final = reservation.requested_model
        assert requested is not None
        assistant_id: Final = f"assistant-{reservation.id}"
        resolved: str | None = None  # rebind-ok: provider reports its model during streaming
        reason: str | None = None  # rebind-ok: provider reports its finish reason during streaming
        status: TurnStatus = "aborted"  # rebind-ok: finalized when the stream terminates
        round_state: _Round | None = None  # rebind-ok: current provider stream
        try:
            yield ChatEvent(type="start", id=assistant_id, model=ModelAttribution(requested_model=requested))
            messages: Final = list(await self._messages(owner, conversation_id, request.text))
            for index in range(self._max_tool_rounds + 1):
                yield ChatEvent(type="start-step")
                round_state = _Round()
                async with aclosing(
                    self._complete(conversation_id, requested, messages, round_state, definitions)
                ) as completion:
                    async for event in completion:
                        yield event
                resolved = round_state.model or resolved
                reason = round_state.finish_reason
                if reason is None:
                    raise RuntimeError("Completion stream ended without a finish reason")
                if round_state.reasoning:
                    parts.append(TextPart(type="reasoning", text="".join(round_state.reasoning)))
                    yield ChatEvent(type="reasoning-end", id=round_state.reasoning_id)
                if round_state.text:
                    text_part = "".join(round_state.text)
                    parts.append(TextPart(text=text_part))
                    yield ChatEvent(type="text-end", id=round_state.text_id)
                if round_state.calls:
                    if reason != "tool_calls" or index == self._max_tool_rounds:
                        raise RuntimeError("Tool call did not finish within the configured limit")
                    async with aclosing(self._run_tools(round_state, messages, parts, index, tools)) as tool_events:
                        async for tool_event in tool_events:
                            yield tool_event
                elif reason in {"tool_calls", "error"}:
                    raise RuntimeError("Completion did not produce a usable result")
                yield ChatEvent(type="finish-step")
                if not round_state.calls:
                    break
            status = "complete"  # rebind-ok: successful terminal state
        except Exception:  # noqa: BLE001  # Do not disclose provider or tool exception details.
            status = "failed"  # rebind-ok: failed terminal state
        finally:
            attribution: Final = ModelAttribution(
                requested_model=requested,
                resolved_model=round_state.model if round_state and round_state.model else resolved,
            )
            with anyio.CancelScope(shield=True):
                await persist_turn(
                    self.store,
                    owner,
                    conversation_id,
                    reservation=reservation,
                    turn=StoredTurn(
                        status=status,
                        assistant=Message(
                            id=assistant_id,
                            role="assistant",
                            parts=tuple(parts) if status == "complete" else (),
                            model=attribution,
                        ),
                    ),
                )
        if status == "failed":
            yield ChatEvent(type="error", delta="The chat turn failed.")
        else:
            yield ChatEvent(type="finish", model=attribution, finish_reason=reason)

    async def _reserve(self, owner: str, chat: ChatRecord, request: TurnRequest) -> TurnReservation:
        with anyio.CancelScope(shield=True):
            return await reserve_turn(self.store, owner, chat, request)
        raise RuntimeError("Turn reservation was interrupted")

    async def _messages(self, owner: str, conversation_id: str, text: str) -> Sequence[Mapping[str, object]]:
        current: Final = await self.history(owner, conversation_id)
        if current is None:
            raise ChatNotFound("Conversation not found")
        messages: Final[list[Mapping[str, object]]] = []  # mutable-ok: local replay accumulator
        if self._system_prompt is not None:
            messages.append({"role": "system", "content": self._system_prompt})
        for message in current.messages:
            messages.extend(_replay(message))
        messages.append({"role": "user", "content": text})
        return messages

    async def _complete(
        self,
        conversation_id: str,
        model: str,
        messages: Sequence[Mapping[str, object]],
        state: _Round,
        definitions: Sequence[ChatCompletionToolParam],
    ) -> AsyncGenerator[ChatEvent, None]:
        if self._completion is not None:
            async with aclosing(self._completion(conversation_id, model, messages, definitions)) as chunks:
                async for chunk in chunks:
                    for event in state.consume(chunk):
                        yield event
            return
        response: Final = await litellm.acompletion(
            model=model,
            messages=deepcopy(list(messages)),
            stream=True,
            tools=deepcopy(list(definitions)) or None,
            fallbacks=[],
            cache={"no-cache": True, "no-store": True},
        )
        if isinstance(response, ModelResponse):
            raise TypeError("Expected a completion stream")
        try:
            async for chunk in response:
                for event in state.consume(chunk):
                    yield event
        finally:
            with anyio.CancelScope(shield=True):
                await response.aclose()

    async def _run_tools(
        self,
        round_state: _Round,
        messages: list[Mapping[str, object]],  # mutable-ok: per-turn provider transcript
        parts: list[MessagePart],  # mutable-ok: per-turn neutral transcript
        step: int,
        tools: Mapping[str, ChatTool],
    ) -> AsyncGenerator[ChatEvent, None]:
        calls: Final = tuple(round_state.calls[index] for index in sorted(round_state.calls))
        if any(not call.id or not call.name for call in calls) or len({call.id for call in calls}) != len(calls):
            raise ValueError("Incomplete or duplicate tool call")
        messages.append(
            _assistant_tool_message(
                "".join(round_state.text), [_tool_call(call.id, call.name, "".join(call.arguments)) for call in calls]
            )
        )
        for call in calls:
            tool = tools.get(call.name)
            server_id = tool.server_id if isinstance(tool, MCPTool) else None
            yield ChatEvent(type="tool-input-start", id=call.id, tool_name=call.name, mcp_server_id=server_id)
            yield ChatEvent(type="tool-input-available", id=call.id, tool_name=call.name, mcp_server_id=server_id)
            arguments = "".join(call.arguments)
            output, failed = await _execute(tool, arguments)
            parts.append(
                ToolPart(
                    id=call.id,
                    name=call.name,
                    arguments=arguments,
                    output=output,
                    step=step,
                    failed=failed,
                    mcp_server_id=server_id,
                )
            )
            messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
            yield ChatEvent(
                type="tool-output-error" if failed else "tool-output-available", id=call.id, tool_name=call.name
            )


async def _discover_tools(toolsets: Sequence[ChatToolset]) -> AsyncGenerator[ChatTool, None]:
    for toolset in toolsets:
        for tool in await toolset.tools():
            yield tool


async def _execute(tool: ChatTool | None, arguments: str) -> tuple[str, bool]:
    failure: Final = ('{"error":"Tool execution failed"}', True)
    if tool is None:
        return failure
    try:
        return await tool.execute(arguments), False
    except Exception:  # noqa: BLE001  # Do not disclose provider or tool exception details.
        return failure
