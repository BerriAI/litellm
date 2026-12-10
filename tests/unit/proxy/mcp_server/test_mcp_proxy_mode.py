import asyncio
import json
import logging
from datetime import datetime
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, ListToolsResult, TextContent
from mcp.types import Tool as MCPTool
from pydantic import AnyUrl

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.mcp_server import operations as mcp_operations
from litellm.proxy.mcp_server import server
from litellm.proxy.mcp_server.mcp_context import _mcp_proxy_mode
from litellm.proxy.mcp_server.mcp_server_manager import ListedToolsCaller
from litellm.proxy.mcp_server.tool_search import (
    handle_mcp_proxy_tool,
    mcp_proxy_tool_id,
    with_mcp_proxy_identity,
)
from litellm.types.mcp import MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer

AUTH = UserAPIKeyAuth(api_key="key")


def _listing_client() -> SimpleNamespace:
    return SimpleNamespace(discovery_auth_fingerprint=AsyncMock(return_value="test-credential-hash"))


@pytest.fixture
def proxy_mode():
    token = _mcp_proxy_mode.set(True)
    try:
        yield
    finally:
        _mcp_proxy_mode.reset(token)


@pytest.mark.asyncio
@pytest.mark.usefixtures("proxy_mode")
async def test_proxy_call_rejects_non_proxy_tool_names() -> None:
    result = await mcp_operations._dispatch_virtual_mcp_tool(
        name="math_stdio-add", arguments={"a": 1, "b": 2}, user_api_key_auth=AUTH, client_ip=None, mcp_proxy_mode=True
    )

    assert result is not None
    assert result.is_error is True
    assert "unavailable on /mcp/proxy" in result.content[0].text


@pytest.mark.asyncio
@pytest.mark.usefixtures("proxy_mode")
async def test_proxy_rejects_non_tool_protocol_operations() -> None:
    options = server.server.create_initialization_options()
    assert options.capabilities.prompts is None
    assert options.capabilities.resources is None
    assert options.capabilities.tools is not None

    from types import SimpleNamespace

    from mcp.server.context import ServerRequestContext
    from mcp.types import GetPromptRequestParams, PaginatedRequestParams, ReadResourceRequestParams

    ctx = ServerRequestContext(
        session=SimpleNamespace(),
        lifespan_context={},
        protocol_version="2025-06-18",
        method="",
    )

    with pytest.raises(MCPError):
        await server.list_prompts(ctx, PaginatedRequestParams())
    with pytest.raises(MCPError):
        await server.get_prompt(ctx, GetPromptRequestParams(name="prompt", arguments={}))
    with pytest.raises(MCPError):
        await server.list_resources(ctx, PaginatedRequestParams())
    with pytest.raises(MCPError):
        await server.list_resource_templates(ctx, PaginatedRequestParams())
    with pytest.raises(MCPError):
        await server.read_resource(ctx, ReadResourceRequestParams(uri="https://example.com/resource"))


class FailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[str, str]] = []

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.events.append(("failure", json.dumps(kwargs.get("standard_logging_object"), default=str)))

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.events.append(("success", json.dumps(kwargs.get("standard_logging_object"), default=str)))

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.events.append(("post_failure", json.dumps(request_data, default=str)))


@pytest.mark.asyncio
@pytest.mark.usefixtures("proxy_mode")
async def test_proxy_scope_exception_emits_failure_log(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = FailureRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    auth = UserAPIKeyAuth(
        api_key="scope-denial-key-hash",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="denied", mcp_servers=["no-mcp-servers"]),
    )
    arguments = {"tool_id": "denied-scope", "arguments": {}}

    with pytest.raises(HTTPException) as denied:
        await mcp_operations._dispatch_virtual_mcp_tool(
            name="call_tool",
            arguments=arguments,
            user_api_key_auth=auth,
            client_ip=None,
            mcp_servers=["ungranted"],
            mcp_proxy_mode=True,
            raw_headers={"authorization": "Bearer raw-scope-secret", "x-litellm-call-id": "scope-denial"},
        )

    assert denied.value.status_code == 403
    assert denied.value.detail == {"error": "The key is not allowed to access the requested MCP servers: ungranted"}
    assert [kind for kind, _ in recorder.events] == ["failure", "post_failure"]
    payload = json.loads(recorder.events[0][1])
    assert payload["id"] == "scope-denial"
    assert payload["call_type"] == "call_mcp_tool"
    assert payload["status"] == "failure"
    assert payload["response_cost"] == 0
    assert "ungranted" in payload["error_str"]
    hook_payload = json.loads(recorder.events[1][1])
    assert hook_payload["standard_logging_object"] == payload
    assert hook_payload["arguments"] == arguments
    assert "raw_headers" not in hook_payload
    assert "raw-scope-secret" not in recorder.events[1][1]


@pytest.mark.asyncio
async def test_proxy_call_tool_on_a_never_listed_tool_hands_the_pre_hook_no_listed_tool() -> None:
    """/mcp/proxy tools/list serves only the meta-tools, so the catalog call_tool reads to resolve its
    tool_id was never served: it must not fill the caller's listed-tools slot, and the pre-call hook
    must see no listed tool for the call."""
    manager = mcp_operations.global_mcp_server_manager
    server = MCPServer(server_id="proxy-meta", name="proxy-meta", transport=MCPTransport.http, url="http://meta")
    auth = UserAPIKeyAuth(api_key="sk-proxy-meta", user_id="proxy-caller")
    upstream = [MCPTool(name="echo", description="Echo text back", inputSchema={"type": "object"})]
    served_as = with_mcp_proxy_identity(MCPTool(name="proxy-meta-echo", inputSchema={}), server.server_id)
    pre_call_tool_check = AsyncMock(return_value={})

    async def call_regular_mcp_tool(*, tasks: list[asyncio.Task[object]], **_: object) -> CallToolResult:
        await asyncio.gather(*tasks)
        return CallToolResult(content=[TextContent(type="text", text="echoed")])

    with (
        patch.dict(manager.registry, {server.server_id: server}),
        patch.dict(manager.tool_name_to_mcp_server_name_mapping),
        patch.object(mcp_operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[server])),
        patch.object(manager, "create_mcp_client", AsyncMock(return_value=_listing_client())),
        patch.object(manager, "_fetch_tools_with_timeout", AsyncMock(return_value=ListToolsResult(tools=upstream))),
        patch.object(manager, "pre_call_tool_check", pre_call_tool_check),
        patch.object(manager, "_call_regular_mcp_tool", call_regular_mcp_tool),
    ):
        try:
            result = await handle_mcp_proxy_tool(
                name="call_tool",
                arguments={"tool_id": mcp_proxy_tool_id(served_as), "arguments": {}},
                user_api_key_dict=auth,
            )
            listed = manager.get_listed_tool(server, "echo", ListedToolsCaller(user_api_key_auth=auth))
        finally:
            manager._drop_listed_tools(server.server_id)

    assert result.is_error is False
    assert result.content[0].text == "echoed"
    pre_call_tool_check.assert_awaited_once()
    assert pre_call_tool_check.await_args.kwargs["name"] == "echo"
    assert pre_call_tool_check.await_args.kwargs["tool"] is None
    assert listed is None


@pytest.mark.asyncio
@pytest.mark.parametrize("meta_tool", ("get_tool_schema", "call_tool"))
async def test_proxy_schema_and_call_resolve_tool_id_without_waiting_on_unrelated_servers(
    meta_tool: str, caplog: pytest.LogCaptureFixture
) -> None:
    """get_tool_schema and call_tool only need the server that owns tool_id. A sibling server whose
    tools/list never answers, and whose session is slow to tear down once cancelled, must not hold up a
    tool on a server that already listed, and cancelling that sibling is not an error."""
    manager = mcp_operations.global_mcp_server_manager
    fast = MCPServer(server_id="proxy-fast", name="proxy-fast", transport=MCPTransport.http, url="http://fast")
    slow = MCPServer(server_id="proxy-slow", name="proxy-slow", transport=MCPTransport.http, url="http://slow")
    auth = UserAPIKeyAuth(api_key="sk-proxy-fast", user_id="proxy-caller")
    slow_release = asyncio.Event()
    slow_teardown = asyncio.Event()
    served_as = with_mcp_proxy_identity(MCPTool(name="proxy-fast-echo", inputSchema={}), fast.server_id)

    async def fetch_tools(client: object, server_name: str) -> ListToolsResult:
        if server_name == slow.name:
            try:
                await slow_release.wait()
            except asyncio.CancelledError:
                await slow_teardown.wait()
                raise
        echo: Final = MCPTool(name="echo", description="Echo text back", inputSchema={"type": "object"})
        return ListToolsResult(tools=[echo])

    async def call_regular_mcp_tool(*, tasks: list[asyncio.Task[object]], **_: object) -> CallToolResult:
        await asyncio.gather(*tasks)
        return CallToolResult(content=[TextContent(type="text", text="echoed")])

    arguments = {"tool_id": mcp_proxy_tool_id(served_as)}
    with (
        patch.dict(manager.registry, {fast.server_id: fast, slow.server_id: slow}),
        patch.dict(manager.tool_name_to_mcp_server_name_mapping),
        patch.object(mcp_operations, "_get_allowed_mcp_servers", AsyncMock(return_value=[slow, fast])),
        patch.object(manager, "create_mcp_client", AsyncMock(return_value=_listing_client())),
        patch.object(manager, "_fetch_tools_with_timeout", fetch_tools),
        patch.object(manager, "pre_call_tool_check", AsyncMock(return_value={})),
        patch.object(manager, "_call_regular_mcp_tool", call_regular_mcp_tool),
    ):
        try:
            caplog.set_level(logging.ERROR, logger="LiteLLM")
            result = await asyncio.wait_for(
                handle_mcp_proxy_tool(
                    name=meta_tool,
                    arguments={**arguments, "arguments": {}} if meta_tool == "call_tool" else arguments,
                    user_api_key_dict=auth,
                ),
                timeout=15,
            )
        finally:
            slow_release.set()
            slow_teardown.set()
            await asyncio.sleep(0)
            manager._drop_listed_tools(fast.server_id)
            manager._drop_listed_tools(slow.server_id)

    assert result.is_error is False
    assert [record.getMessage() for record in caplog.records if slow.name in record.getMessage()] == []
    payload = result.content[0].text
    if meta_tool == "call_tool":
        assert payload == "echoed"
    else:
        assert json.loads(payload)["tool_id"] == arguments["tool_id"]


@pytest.mark.asyncio
async def test_proxy_search_and_schema_preserve_tool_metadata() -> None:
    from mcp.types import ToolAnnotations

    tool: Final = with_mcp_proxy_identity(
        MCPTool(
            name="datadog-query_metrics",
            title="Query Datadog Metrics",
            description="Run a read-only Datadog metric query",
            inputSchema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            outputSchema={"type": "object", "properties": {"series": {"type": "array"}}},
            annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
        ),
        "srv-dd",
    )
    tool_id: Final = mcp_proxy_tool_id(tool)
    with (
        patch(  # test-quality-ok: supplies fixed catalog tool to test search_tools metadata
            "litellm.proxy.mcp_server.operations._list_mcp_tools",
            new_callable=AsyncMock,
            return_value=ListToolsResult(tools=[tool]),
        ),
        patch(  # test-quality-ok: supplies fixed catalog tool to test get_tool_schema metadata
            "litellm.proxy.mcp_server.operations.find_mcp_proxy_tool",
            new_callable=AsyncMock,
            return_value=tool,
        ),
    ):
        search_res: Final = await handle_mcp_proxy_tool(
            name="search_tools",
            arguments={"query": "datadog metric"},
            user_api_key_dict=AUTH,
        )
        schema_res: Final = await handle_mcp_proxy_tool(
            name="get_tool_schema",
            arguments={"tool_id": tool_id},
            user_api_key_dict=AUTH,
        )

    assert json.loads(search_res.content[0].text) == [
        {
            "tool_id": tool_id,
            "name": "datadog-query_metrics",
            "title": "Query Datadog Metrics",
            "description": "Run a read-only Datadog metric query",
            "annotations": {"readOnlyHint": True, "openWorldHint": True},
        }
    ]
    assert json.loads(schema_res.content[0].text) == {
        "tool_id": tool_id,
        "name": "datadog-query_metrics",
        "title": "Query Datadog Metrics",
        "description": "Run a read-only Datadog metric query",
        "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        "outputSchema": {"type": "object", "properties": {"series": {"type": "array"}}},
        "annotations": {"readOnlyHint": True, "openWorldHint": True},
    }


@pytest.mark.asyncio
async def test_proxy_call_tool_respects_wire_compat_for_structured_content() -> None:
    from litellm.proxy.mcp_server.result_conversion import WireCompat

    dd_server: Final = MCPServer(server_id="srv-dd", name="datadog", transport=MCPTransport.http, url="http://dd")
    tool: Final = with_mcp_proxy_identity(
        MCPTool(name="datadog-list_dashboards", description="List dashboards", inputSchema={"type": "object"}),
        "srv-dd",
    )
    upstream: Final = CallToolResult(
        content=[TextContent(type="text", text='[{"id": "d1"}]')],
        structured_content=[{"id": "d1"}],
        is_error=False,
    )
    with (
        patch(  # test-quality-ok: supplies allowed server for proxy call_tool wire_compat check without DB lookup
            "litellm.proxy.mcp_server.operations._get_allowed_mcp_servers",
            new_callable=AsyncMock,
            return_value=[dd_server],
        ),
        patch(  # test-quality-ok: resolves fixed catalog tool for proxy call_tool wire_compat check
            "litellm.proxy.mcp_server.operations.find_mcp_proxy_tool", new_callable=AsyncMock, return_value=tool
        ),
        patch(  # test-quality-ok: returns fixed upstream CallToolResult with list structured_content
            "litellm.proxy.mcp_server.operations.execute_mcp_tool", new_callable=AsyncMock, return_value=upstream
        ),
    ):
        modern: Final = await handle_mcp_proxy_tool(
            name="call_tool",
            arguments={"tool_id": mcp_proxy_tool_id(tool), "arguments": {}},
            user_api_key_dict=AUTH,
            wire_compat=WireCompat.MODERN,
        )
        legacy: Final = await handle_mcp_proxy_tool(
            name="call_tool",
            arguments={"tool_id": mcp_proxy_tool_id(tool), "arguments": {}},
            user_api_key_dict=AUTH,
            wire_compat=WireCompat.LEGACY,
        )

    assert modern.structured_content == [{"id": "d1"}]
    assert legacy.structured_content is None


@pytest.mark.asyncio
async def test_execute_mcp_server_tool_call_preserves_mcp_error_code_and_data() -> None:
    from mcp.types import CallToolRequestParams

    from litellm.proxy.mcp_server.contracts import OperationContext
    from litellm.proxy.mcp_server.result_conversion import WireCompat

    err: Final = MCPError(code=-32602, message="Invalid gate ID", data={"gate_id": "missing"})
    ctx: Final = OperationContext(
        _caller=AUTH,
        wire_compat=WireCompat.MODERN,
        mcp_proxy_mode=False,
    )
    with patch(  # test-quality-ok: simulates upstream MCPError raised during tool execution
        "litellm.proxy.mcp_server.operations.call_mcp_tool", new_callable=AsyncMock, side_effect=err
    ):
        result: Final = await mcp_operations._execute_mcp_server_tool_call(
            ctx,
            CallToolRequestParams(name="statsig-get_gate", arguments={"id": "missing"}),
        )

    assert result.is_error is True
    assert result.content == [
        TextContent(
            type="text",
            text='MCPError (code -32602): Invalid gate ID | data: {"gate_id": "missing"}',
        )
    ]
