"""What one `agy -p --output-format stream-json` run did, read from the NDJSON events it printed.

The event shapes are Antigravity CLI's own, taken from agy 1.5.32. A release can add events and step types, so an
event this module does not model is skipped, while one it does model is validated strictly and fails loudly when
the CLI changes it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, Discriminator, JsonValue, Tag, TypeAdapter

COMMAND_TOOL: Final = "run_command"
MCP_TOOL: Final = "call_mcp_tool"
FILE_WRITE_TOOLS: Final = frozenset(
    {"write_file", "write_to_file", "edit_file", "replace_file_content", "multi_replace_file_content"}
)
_KNOWN_EVENTS: Final = frozenset({"step_update", "result"})
_FINISHED_STATES: Final = frozenset({"DONE", "ERROR"})


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class TokenUsage(_Frozen):
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    cache_read_tokens: int
    total_tokens: int


class _ToolError(_Frozen):
    type: str = ""
    message: str = ""


class _ToolInfo(_Frozen):
    name: str
    parameters: Mapping[str, JsonValue] = MappingProxyType({})
    output: str = ""
    error: _ToolError = _ToolError()


class _Step(_Frozen):
    state: str
    step_type: str
    usage: TokenUsage | None = None
    tool_info: _ToolInfo | None = None


class _Result(_Frozen):
    conversation_id: str
    status: str
    response: str
    error: str = ""
    structured_output: JsonValue = None
    usage: TokenUsage


class _StepUpdate(_Frozen):
    event: Literal["step_update"]
    step_update: _Step


class _ResultEvent(_Frozen):
    event: Literal["result"]
    result: _Result


class _Unmodelled(_Frozen):
    event: str


def _known_or_unmodelled(known: frozenset[str]) -> Callable[[object], str]:
    def tag(raw: object) -> str:
        kind: Final = cast("Mapping[str, object]", raw).get("event") if isinstance(raw, Mapping) else None
        return kind if isinstance(kind, str) and kind in known else "unmodelled"

    return tag


_Event = Annotated[
    Annotated[_StepUpdate, Tag("step_update")]
    | Annotated[_ResultEvent, Tag("result")]
    | Annotated[_Unmodelled, Tag("unmodelled")],
    Discriminator(_known_or_unmodelled(_KNOWN_EVENTS)),
]
_EVENT: Final = TypeAdapter[_Event](_Event)


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    parameters: Mapping[str, JsonValue]
    output: str
    error: str


@dataclass(frozen=True, slots=True)
class McpCall:
    server: str
    tool: str
    output: str


@dataclass(frozen=True, slots=True)
class AntigravityRun:
    exit_code: int
    conversation_id: str | None
    succeeded: bool
    tool_calls: tuple[ToolCall, ...]
    answer: str
    structured_output: JsonValue
    usage: TokenUsage | None
    request_usages: tuple[TokenUsage, ...]
    error: str
    stderr: str

    @property
    def command_outputs(self) -> tuple[str, ...]:
        return tuple(call.output for call in self.tool_calls if call.name == COMMAND_TOOL)

    @property
    def mcp_calls(self) -> tuple[McpCall, ...]:
        return tuple(
            McpCall(
                server=str(call.parameters.get("ServerName", "")),
                tool=str(call.parameters.get("ToolName", "")),
                output=call.output,
            )
            for call in self.tool_calls
            if call.name == MCP_TOOL
        )

    @property
    def written_files(self) -> tuple[Path, ...]:
        return tuple(
            Path(str(call.parameters.get("Path", "")))
            for call in self.tool_calls
            if call.name in FILE_WRITE_TOOLS and not call.error
        )


def _total(usages: tuple[TokenUsage, ...]) -> TokenUsage:
    return TokenUsage(
        input_tokens=sum(usage.input_tokens for usage in usages),
        output_tokens=sum(usage.output_tokens for usage in usages),
        thinking_tokens=sum(usage.thinking_tokens for usage in usages),
        cache_read_tokens=sum(usage.cache_read_tokens for usage in usages),
        total_tokens=sum(usage.total_tokens for usage in usages),
    )


def antigravity_run(*, exit_code: int, stdout: str, stderr: str) -> AntigravityRun:
    events: Final = tuple(_EVENT.validate_json(line) for line in stdout.splitlines() if line.strip())
    done: Final = tuple(
        event.step_update
        for event in events
        if isinstance(event, _StepUpdate) and event.step_update.state in _FINISHED_STATES
    )
    result: Final = next((event.result for event in events if isinstance(event, _ResultEvent)), None)
    request_usages: Final = tuple(step.usage for step in done if step.step_type == "agent_response" and step.usage)
    return AntigravityRun(
        exit_code=exit_code,
        conversation_id=(result.conversation_id or None) if result else None,
        succeeded=exit_code == 0 and result is not None and result.status == "SUCCESS",
        tool_calls=tuple(
            ToolCall(name=info.name, parameters=info.parameters, output=info.output, error=info.error.message)
            for info in (step.tool_info for step in done if step.step_type == "tool")
            if info is not None
        ),
        answer=result.response if result else "",
        structured_output=result.structured_output if result else None,
        usage=_total(request_usages) if result else None,
        request_usages=request_usages,
        error=result.error if result else "",
        stderr=stderr,
    )
