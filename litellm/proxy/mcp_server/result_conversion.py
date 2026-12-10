"""Compatibility-aware conversion of upstream outcomes into MCP SDK results.

Every gateway surface that turns a tool outcome (text, JSON, an SDK result, an
interim result, an exception) into the ``CallToolResult`` it sends downstream
goes through ``to_call_tool_result`` so the per-revision wire rules live in one
place. SDK 2.x serializes ``structuredContent`` as object-only on the handshake
revisions (``2024-11-05`` .. ``2025-11-25``) and admits any JSON value, plus
``input_required`` interim results, only on ``2026-07-28``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Awaitable, Sequence
from typing import Final, Protocol, TypeAlias, TypeVar, runtime_checkable

from mcp import MCPError
from mcp.types import (
    URL_ELICITATION_REQUIRED,
    CacheableResult,
    CallToolResult,
    ContentBlock,
    InputRequiredResult,
    TextContent,
    Tool,
)
from typing_extensions import ReadOnly, TypedDict, assert_never

from litellm.proxy.mcp_server.tool_outcome import (
    JsonResult,
    TextResult,
    WireCompat,
    handler_outcome,
    parse_http_body,
    wire_compat_for,
)

__all__ = (
    "INPUT_REQUIRED_UNSUPPORTED_MESSAGE",
    "JsonResult",
    "TextResult",
    "ToolOutcome",
    "WireCompat",
    "complete_call_tool_result",
    "error_text_result",
    "extract_mcp_error",
    "handler_outcome",
    "is_url_elicitation_required",
    "parse_http_body",
    "to_call_tool_result",
    "to_gateway_tool",
    "wire_compat_for",
)

ToolOutcome: TypeAlias = TextResult | JsonResult | CallToolResult | InputRequiredResult | Exception


class _Downgraded(TypedDict):
    structured_content: ReadOnly[None]
    content: ReadOnly[list[ContentBlock]]  # mutable-ok: SDK list field


class _Renamed(TypedDict):
    name: ReadOnly[str]


INPUT_REQUIRED_UNSUPPORTED_MESSAGE: Final = (
    "Error: upstream tool returned an input_required interim result, which this MCP protocol revision cannot carry"
)


@runtime_checkable
class _ExceptionGroupLike(Protocol):
    @property
    def exceptions(self) -> tuple[BaseException, ...]: ...


def extract_mcp_error(exc: BaseException) -> MCPError | None:
    current: BaseException = exc  # rebind-ok: iterative unwrap of single-child exception groups
    while True:
        if isinstance(current, MCPError):
            return current
        if not isinstance(current, _ExceptionGroupLike):
            return None
        children = current.exceptions
        if len(children) != 1:
            return None
        current = children[0]


def _format_mcp_error(exc: MCPError) -> str:
    base: Final = f"MCPError (code {exc.error.code}): {exc.error.message}"
    data: Final[object] = exc.error.data
    if data is None:
        return base
    rendered: Final = data if isinstance(data, str) else json.dumps(data, default=str)
    return f"{base} | data: {rendered}"


def error_text_result(exc: Exception) -> CallToolResult:
    mcp_error: Final = extract_mcp_error(exc)
    text: Final = _format_mcp_error(mcp_error) if mcp_error is not None else f"{type(exc).__name__}: {exc}"
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        is_error=True,
    )


def is_url_elicitation_required(exc: BaseException) -> bool:
    return isinstance(exc, MCPError) and exc.error.code == URL_ELICITATION_REQUIRED


_ToolResult = TypeVar("_ToolResult")


async def url_elicitation_as_error_result(execution: Awaitable[_ToolResult]) -> _ToolResult | CallToolResult:
    try:
        return await execution
    except MCPError as error:
        if is_url_elicitation_required(error):
            return error_text_result(error)
        raise


def to_call_tool_result(outcome: ToolOutcome, compat: WireCompat) -> CallToolResult | InputRequiredResult:
    match outcome:
        case TextResult():
            return CallToolResult(
                content=[TextContent(type="text", text=outcome.text)],
                is_error=False,
            )
        case JsonResult():
            keep_structured: Final = compat is WireCompat.MODERN or isinstance(outcome.value, dict)
            return CallToolResult(
                content=[TextContent(type="text", text=outcome.original_text)],
                is_error=False,
                structured_content=outcome.value if keep_structured else None,
            )
        case CallToolResult():
            return _downgrade_structured_content(outcome) if compat is WireCompat.LEGACY else outcome
        case InputRequiredResult():
            if compat is WireCompat.MODERN:
                return outcome
            return CallToolResult(
                content=[TextContent(type="text", text=INPUT_REQUIRED_UNSUPPORTED_MESSAGE)],
                is_error=True,
            )
        case Exception():
            return error_text_result(outcome)
    return assert_never(outcome)


def complete_call_tool_result(outcome: ToolOutcome, compat: WireCompat) -> CallToolResult:
    """``to_call_tool_result`` for callers that can never carry an interim result."""
    converted: Final = to_call_tool_result(outcome, compat)
    if isinstance(converted, InputRequiredResult):
        return CallToolResult(
            content=[TextContent(type="text", text=INPUT_REQUIRED_UNSUPPORTED_MESSAGE)],
            is_error=True,
        )
    return converted


class _StructuredContentCarrier(Protocol):
    @property
    def structured_content(self) -> object: ...


def _structured_content(result: _StructuredContentCarrier) -> object:
    return result.structured_content


def _downgrade_structured_content(result: CallToolResult) -> CallToolResult:
    structured: Final = _structured_content(result)
    if structured is None or isinstance(structured, dict):
        return result
    fallback: Final = TextContent(type="text", text=json.dumps(structured))
    update: Final[_Downgraded] = {
        "structured_content": None,
        "content": [*result.content, fallback],
    }
    return result.model_copy(update=update)


def to_gateway_tool(tool: Tool, name: str) -> Tool:
    update: Final[_Renamed] = {"name": name}
    return tool.model_copy(deep=True, update=update)


_Cacheable = TypeVar("_Cacheable", bound=CacheableResult)


def age_freshness(result: _Cacheable, elapsed: float) -> _Cacheable:
    return result.model_copy(update={"ttl_ms": max(0, result.ttl_ms - math.ceil(max(0.0, elapsed) * 1000))})


def aggregate_freshness(results: Sequence[CacheableResult]) -> CacheableResult:
    return CacheableResult(
        ttl_ms=min((result.ttl_ms for result in results), default=0),
        cache_scope="public" if results and all(result.cache_scope == "public" for result in results) else "private",
    )
