from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import BaseModel, ConfigDict, JsonValue, RootModel

if TYPE_CHECKING:
    from mcp.types import CallToolResult, ListToolsResult, PaginatedRequestParams, Tool


@dataclass(frozen=True, slots=True, repr=False)
class Connection:
    base_url: str
    alias: str
    key: str
    active: Lock = field(default_factory=Lock, compare=False)


@dataclass(frozen=True, slots=True, repr=False)
class ToolRequest:
    name: str
    arguments: Mapping[str, str]
    optional: frozenset[str] = frozenset()
    strict_result: bool = False


class DiscoveryError(ValueError):
    pass


def unique_name(expected: str, advertised: Iterable[str]) -> str:
    matches: Final = iter(name for name in advertised if name == expected)
    first: Final = next(matches, None)
    if first is None:
        raise DiscoveryError("missing tool")
    if next(matches, None) is not None:
        raise DiscoveryError("ambiguous tool")
    return first


class Catalog(Protocol):
    async def list_tools(self, *, params: PaginatedRequestParams | None = None) -> ListToolsResult: ...


class InputSchema(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)
    type: str
    required: list[str]
    properties: dict[str, dict[str, object]]


async def discover(session: Catalog, expected: str, request: ToolRequest) -> str:
    from jsonschema import Draft202012Validator, validate
    from mcp.types import PaginatedRequestParams
    from referencing.jsonschema import EMPTY_REGISTRY

    arguments: Final = request.arguments
    cursors: Final[list[str]] = []
    tools: Final[list[Tool]] = []
    for _ in range(32):
        page = await session.list_tools(params=PaginatedRequestParams(cursor=cursors[-1]) if cursors else None)
        tools.extend(page.tools)
        if page.next_cursor is None:
            break
        if not page.next_cursor or page.next_cursor in cursors:
            raise DiscoveryError("invalid cursor")
        cursors.append(page.next_cursor)
    else:
        raise DiscoveryError("incomplete listing")

    name: Final = unique_name(expected, (tool.name for tool in tools))
    schema: Final = next(tool.input_schema for tool in tools if tool.name == name)
    inputs: Final = InputSchema.model_validate(schema)
    if inputs.type != "object" or set(inputs.required) != set(arguments) - request.optional:
        raise DiscoveryError("changed required arguments")
    if any(inputs.properties.get(key, {}).get("type") != "string" for key in arguments):
        raise DiscoveryError("changed argument type")
    validate(dict(arguments), schema, cls=Draft202012Validator, registry=EMPTY_REGISTRY)
    return name


def validate_tool_result(payload: object) -> CallToolResult:
    from mcp.types import CallToolResult

    return CallToolResult.model_validate(payload, by_name=False, extra="forbid")


class InvocationError(RuntimeError):
    pass


class CleanupError(RuntimeError):
    pass


class RequestMethod(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    method: str


class ResponseStatus(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)
    request: RequestMethod
    status_code: int


async def read_native(connection: Connection, request: ToolRequest, *, timeout: float = 60) -> CallToolResult:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared._httpx_utils import create_mcp_http_client
    from mcp.types import CallToolRequest, CallToolRequestParams

    if not connection.active.acquire(blocking=False):
        raise RuntimeError("read in progress")
    try:
        headers: Final = {"Authorization": f"Bearer {connection.key}", "x-mcp-servers": connection.alias}
        url: Final = connection.base_url.rstrip("/") + "/mcp"
        # MCP 2.3 logs failed session DELETEs and returns normally.
        terminating = False
        stream_started = False

        async def sent(request: object) -> None:
            nonlocal terminating, stream_started
            method: Final = RequestMethod.model_validate(request).method
            if method == "GET":
                if stream_started:
                    raise RuntimeError("session stream reconnect disabled")
                stream_started = True
            if method == "DELETE":
                terminating = True

        async def received(response: object) -> None:
            nonlocal terminating
            status: Final = ResponseStatus.model_validate(response)
            if status.request.method == "DELETE" and status.status_code in (200, 204, 405):
                terminating = False

        stack: Final = AsyncExitStack()
        failure: BaseException | None = None
        name: str | None = None
        try:
            async with asyncio.timeout(timeout):
                client: Final = await stack.enter_async_context(create_mcp_http_client(headers=headers))
                client.event_hooks["request"].append(sent)
                client.event_hooks["response"].append(received)
                read, write = await stack.enter_async_context(streamable_http_client(url, http_client=client))
                session: Final = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                name = await discover(session, f"{connection.alias}-{request.name}", request)
                if request.strict_result:
                    params: Final = CallToolRequestParams(name=name, arguments=dict(request.arguments))
                    # call_tool drops unknown fields before a decoder can detect ambiguous resources.
                    wire: Final = await session.send_request(
                        CallToolRequest(params=params), RootModel[dict[str, JsonValue]]
                    )
                    result = validate_tool_result(wire.root)
                    await session.validate_tool_result(name, result)
                else:
                    result = await session.call_tool(name, arguments=dict(request.arguments))
                if result.is_error:
                    raise InvocationError("tool error")
                return result
        except BaseException as exc:
            if name is not None and isinstance(exc, Exception) and not isinstance(exc, InvocationError):
                failure = InvocationError("call failed")
                raise failure from exc
            failure = exc
            raise
        finally:
            try:
                async with asyncio.timeout(10):
                    await stack.aclose()
                if terminating:
                    raise CleanupError("session termination failed")
            except Exception as exc:
                if failure is None:
                    if isinstance(exc, CleanupError):
                        raise
                    raise CleanupError("session cleanup failed") from exc
                failure.add_note("session cleanup failed")
    finally:
        connection.active.release()
