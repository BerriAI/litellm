from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Iterable, Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Final, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue, RootModel, TypeAdapter, ValidationError

if TYPE_CHECKING:
    from mcp import ClientSession
    from mcp.shared.dispatcher import CallOptions
    from mcp.types import CallToolResult, ListToolsResult, PaginatedRequestParams, RequestId, Tool


def hosted_mcp_enabled(env: Mapping[str, str], *, atlassian_read: bool = False) -> bool:
    if env.get("E2E_MCP_HOSTED") != "1" or env.get("GITHUB_ACTIONS"):
        return False
    if not any(env.get(flag) for flag in ("CI", "BUILDKITE", "BUILDKITE_SOURCE", "E2E_ATLASSIAN_V1")):
        return True
    return (
        atlassian_read
        and env.get("E2E_ATLASSIAN_V1") == "1"
        and env.get("BUILDKITE") == "true"
        and env.get("BUILDKITE_SOURCE") == "schedule"
        and env.get("BUILDKITE_PIPELINE_SLUG") == "litellm-e2e"
        and env.get("BUILDKITE_BRANCH") == "main"
        and env.get("BUILDKITE_PULL_REQUEST") == "false"
        and not env.get("BUILDKITE_TAG")
        and not env.get("E2E_PERF_TESTS")
        and env.get("BUILDKITE_STEP_KEY") == "e2e-atlassian"
        and env.get("BUILDKITE_RETRY_COUNT", "0") == "0"
    )


@dataclass(frozen=True, slots=True, repr=False)
class Connection:
    base_url: str
    alias: str
    key: str
    active: Lock = field(default_factory=Lock, compare=False)


@dataclass(frozen=True, slots=True, repr=False)
class ToolRequest:
    name: str
    arguments: Mapping[str, str | int]
    strict_result: bool = False
    later_page_catalog: frozenset[str] | None = None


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


class _SuccessfulListing(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, hide_input_in_errors=True)
    status: Literal["ok"]
    tool_count: int = Field(ge=0)


_OUTCOMES: Final = TypeAdapter(dict[str, _SuccessfulListing])
_OUTCOMES_KEY: Final = "litellm.ai/server_outcomes"


def _require_complete(page: ListToolsResult) -> None:
    if page.result_type != "complete":
        raise DiscoveryError("incomplete listing")
    if not page.meta or _OUTCOMES_KEY not in page.meta:
        return
    try:
        outcomes: Final = _OUTCOMES.validate_python(page.meta[_OUTCOMES_KEY])
    except ValidationError:
        raise DiscoveryError("incomplete listing") from None
    if not outcomes or sum(outcome.tool_count for outcome in outcomes.values()) != len(page.tools):
        raise DiscoveryError("incomplete listing")


async def _tool_pages(session: Catalog, *, require_complete: bool) -> AsyncIterator[ListToolsResult]:
    from mcp.types import PaginatedRequestParams

    cursors: Final[list[str]] = []
    for _ in range(32):
        page = await session.list_tools(params=PaginatedRequestParams(cursor=cursors[-1]) if cursors else None)
        if require_complete:
            _require_complete(page)
        yield page
        if page.next_cursor is None:
            return
        if not page.next_cursor or page.next_cursor in cursors:
            raise DiscoveryError("invalid cursor")
        cursors.append(page.next_cursor)
    raise DiscoveryError("incomplete listing")


async def discover(session: Catalog, expected: str, request: ToolRequest) -> str:
    from jsonschema import Draft202012Validator, validate
    from referencing.jsonschema import EMPTY_REGISTRY

    arguments: Final = request.arguments
    catalog: Final = request.later_page_catalog
    tools: Final[list[Tool]] = []
    async for page in _tool_pages(session, require_complete=catalog is not None):
        if catalog is not None and not tools and (not page.tools or any(tool.name == expected for tool in page.tools)):
            raise DiscoveryError("expected a nonempty first page without the read tool")
        tools.extend(page.tools)

    name: Final = unique_name(expected, (tool.name for tool in tools))
    if catalog is not None and sorted(tool.name for tool in tools) != sorted(catalog):
        raise DiscoveryError("catalog differs from the independent listing")
    schema: Final = next(tool.input_schema for tool in tools if tool.name == name)
    inputs: Final = InputSchema.model_validate(schema)
    if inputs.type != "object" or set(inputs.required) != set(arguments):
        raise DiscoveryError("changed required arguments")
    if any(
        inputs.properties.get(key, {}).get("type") != ("string" if isinstance(value, str) else "integer")
        for key, value in arguments.items()
    ):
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


async def open_session(
    stack: AsyncExitStack,
    url: str,
    headers: dict[str, str],
    *,
    require_complete: bool,
    on_post_error: Callable[[int], None] | None = None,
) -> ClientSession:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    from mcp.shared._httpx_utils import create_mcp_http_client
    from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher

    class CompleteResultDispatcher(JSONRPCDispatcher):
        async def send_raw_request(
            self,
            method: str,
            params: Mapping[str, object] | None,
            opts: CallOptions | None = None,
            *,
            _related_request_id: RequestId | None = None,
        ) -> dict[str, object]:
            result: Final[dict[str, object]] = await super().send_raw_request(
                method, params, opts, _related_request_id=_related_request_id
            )
            # MCP 2.3 drops resultType on 2025 sessions before typed result validation.
            if result.get("resultType", "complete") != "complete":
                if method == "tools/list":
                    raise DiscoveryError("incomplete listing")
                if method == "tools/call":
                    raise InvocationError("incomplete tool result")
            return result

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
        if on_post_error is not None and status.request.method == "POST" and status.status_code >= 400:
            on_post_error(status.status_code)

    def check_termination() -> None:
        if terminating:
            raise CleanupError("session termination failed")

    stack.callback(check_termination)
    client: Final = await stack.enter_async_context(create_mcp_http_client(headers=headers))
    client.event_hooks["request"].append(sent)
    client.event_hooks["response"].append(received)
    read, write = await stack.enter_async_context(streamable_http_client(url, http_client=client))
    transport: Final = (
        ClientSession(dispatcher=CompleteResultDispatcher(read, write))
        if require_complete
        else ClientSession(read, write)
    )
    session: Final = await stack.enter_async_context(transport)
    await session.initialize()
    return session


async def reference_pages(url: str, token: str) -> tuple[tuple[str, ...], ...]:
    """List the upstream directly on the trusted host. Never send its credential to the member client."""
    errors: Final[list[int]] = []
    try:
        async with asyncio.timeout(60), AsyncExitStack() as stack:
            session: Final = await open_session(
                stack, url, {"Authorization": f"Bearer {token}"}, require_complete=True, on_post_error=errors.append
            )
            pages: Final = [
                tuple(tool.name for tool in page.tools) async for page in _tool_pages(session, require_complete=True)
            ]
    except CleanupError:
        raise DiscoveryError("upstream session cleanup failed") from None
    except Exception as exc:
        if any(status in (401, 403) for status in errors):
            raise DiscoveryError("upstream access denied") from None
        if any(status == 429 or status >= 500 for status in errors) or isinstance(exc, TimeoutError):
            raise DiscoveryError("upstream unavailable or rate limited") from None
        raise DiscoveryError("could not complete upstream discovery") from None
    if errors:
        raise DiscoveryError("upstream rejected a request")
    return tuple(pages)


async def read_native(connection: Connection, request: ToolRequest, *, timeout: float = 60) -> CallToolResult:
    from mcp.types import CallToolRequest, CallToolRequestParams

    if not connection.active.acquire(blocking=False):
        raise RuntimeError("read in progress")
    try:
        headers: Final = {
            "Authorization": f"Bearer {connection.key}",
            "x-mcp-servers": connection.alias,
            "x-litellm-enable-message-redaction": "true",
        }
        url: Final = connection.base_url.rstrip("/") + "/mcp"
        stack: Final = AsyncExitStack()
        failure: BaseException | None = None
        name: str | None = None
        try:
            async with asyncio.timeout(timeout):
                session: Final = await open_session(
                    stack, url, headers, require_complete=request.later_page_catalog is not None
                )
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
            except Exception as exc:
                if failure is None:
                    if isinstance(exc, CleanupError):
                        raise
                    raise CleanupError("session cleanup failed") from exc
                failure.add_note("session cleanup failed")
    finally:
        connection.active.release()
