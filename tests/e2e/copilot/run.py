"""What one `copilot -p --output-format json` run did, read from the JSONL events it printed and the usage file it
wrote with `--usage-output-file`.

The event shapes are Copilot CLI's own. `package-lock.json` pins the release, and a bump can add events, so an event
type this module does not model is skipped, while one it does model is validated strictly and fails loudly when
Copilot changes it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Discriminator, JsonValue, Tag, TypeAdapter

SHELL_TOOL: Final = "bash"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class _SessionStartData(_Frozen):
    sessionId: str


class _SessionStart(_Frozen):
    type: Literal["session.start"]
    data: _SessionStartData


class _AssistantMessageData(_Frozen):
    content: str


class _AssistantMessage(_Frozen):
    type: Literal["assistant.message"]
    data: _AssistantMessageData


class _ToolStartData(_Frozen):
    toolCallId: str
    toolName: str
    arguments: JsonValue = None
    mcpServerName: str | None = None
    mcpToolName: str | None = None


class _ToolStart(_Frozen):
    type: Literal["tool.execution_start"]
    data: _ToolStartData


class _ToolResult(_Frozen):
    content: str


class _ShellExecution(_Frozen):
    exitCode: int | None = None


class _ToolCompleteData(_Frozen):
    toolCallId: str
    success: bool
    result: _ToolResult | None = None
    shellExecution: _ShellExecution | None = None


class _ToolComplete(_Frozen):
    type: Literal["tool.execution_complete"]
    data: _ToolCompleteData


class _SessionErrorData(_Frozen):
    message: str
    statusCode: int | None = None


class _SessionError(_Frozen):
    type: Literal["session.error"]
    data: _SessionErrorData


class _Unmodelled(_Frozen):
    type: str


def _known_or_unmodelled(known: frozenset[str]) -> Callable[[object], str]:
    def tag(raw: object) -> str:
        kind: Final = cast("Mapping[str, object]", raw).get("type") if isinstance(raw, Mapping) else None
        return kind if isinstance(kind, str) and kind in known else "unmodelled"

    return tag


_Event = Annotated[
    Annotated[_SessionStart, Tag("session.start")]
    | Annotated[_AssistantMessage, Tag("assistant.message")]
    | Annotated[_ToolStart, Tag("tool.execution_start")]
    | Annotated[_ToolComplete, Tag("tool.execution_complete")]
    | Annotated[_SessionError, Tag("session.error")]
    | Annotated[_Unmodelled, Tag("unmodelled")],
    Discriminator(
        _known_or_unmodelled(
            frozenset(
                {
                    "session.start",
                    "assistant.message",
                    "tool.execution_start",
                    "tool.execution_complete",
                    "session.error",
                }
            )
        )
    ),
]
_EVENT: Final = TypeAdapter[_Event](_Event)


class _Usage(_Frozen):
    inputTokens: int
    outputTokens: int
    cacheReadTokens: int = 0
    cacheWriteTokens: int = 0
    reasoningTokens: int = 0


class _ModelMetrics(_Frozen):
    usage: _Usage


class _UsageFile(_Frozen):
    modelMetrics: Mapping[str, _ModelMetrics]


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    reasoning_tokens: int


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: JsonValue
    output: str
    succeeded: bool
    exit_code: int | None
    mcp_server: str | None
    mcp_tool: str | None


@dataclass(frozen=True, slots=True)
class CopilotError:
    message: str
    status_code: int | None


@dataclass(frozen=True, slots=True)
class CopilotRun:
    exit_code: int
    session_id: str | None
    tool_calls: tuple[ToolCall, ...]
    answer: str
    model_calls: int
    usage: Mapping[str, TokenUsage]
    errors: tuple[CopilotError, ...]
    stderr: str

    @property
    def commands(self) -> tuple[ToolCall, ...]:
        return tuple(call for call in self.tool_calls if call.name == SHELL_TOOL)

    @property
    def mcp_calls(self) -> tuple[ToolCall, ...]:
        return tuple(call for call in self.tool_calls if call.mcp_server is not None)


def copilot_run(*, exit_code: int, stdout: str, stderr: str, usage_json: str | None) -> CopilotRun:
    events: Final = tuple(_EVENT.validate_json(line) for line in stdout.splitlines() if line.strip())
    answers: Final = tuple(
        event.data.content for event in events if isinstance(event, _AssistantMessage) and event.data.content.strip()
    )
    return CopilotRun(
        exit_code=exit_code,
        session_id=next((event.data.sessionId for event in events if isinstance(event, _SessionStart)), None),
        tool_calls=tuple(_tool_calls(events)),
        answer=answers[-1] if answers else "",
        model_calls=sum(1 for event in events if isinstance(event, _AssistantMessage)),
        usage=_usage(usage_json),
        errors=tuple(
            CopilotError(message=event.data.message, status_code=event.data.statusCode)
            for event in events
            if isinstance(event, _SessionError)
        ),
        stderr=stderr,
    )


def _tool_calls(events: tuple[_Event, ...]) -> Iterator[ToolCall]:
    starts: Final = MappingProxyType(
        {event.data.toolCallId: event.data for event in events if isinstance(event, _ToolStart)}
    )
    return (
        _tool_call(starts[event.data.toolCallId], event.data)
        for event in events
        if isinstance(event, _ToolComplete) and event.data.toolCallId in starts
    )


def _tool_call(start: _ToolStartData, complete: _ToolCompleteData) -> ToolCall:
    return ToolCall(
        name=start.toolName,
        arguments=start.arguments,
        output=complete.result.content if complete.result else "",
        succeeded=complete.success,
        exit_code=complete.shellExecution.exitCode if complete.shellExecution else None,
        mcp_server=start.mcpServerName,
        mcp_tool=start.mcpToolName,
    )


def _usage(usage_json: str | None) -> Mapping[str, TokenUsage]:
    if not usage_json:
        return MappingProxyType({})
    return MappingProxyType(
        {
            model: TokenUsage(
                input_tokens=metrics.usage.inputTokens,
                output_tokens=metrics.usage.outputTokens,
                cache_read_tokens=metrics.usage.cacheReadTokens,
                cache_write_tokens=metrics.usage.cacheWriteTokens,
                reasoning_tokens=metrics.usage.reasoningTokens,
            )
            for model, metrics in _UsageFile.model_validate_json(usage_json).modelMetrics.items()
        }
    )
