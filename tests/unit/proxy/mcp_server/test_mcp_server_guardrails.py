import asyncio
import contextlib
import json
import logging
import threading
import traceback
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from typing import Final, Literal, cast
from unittest.mock import AsyncMock

import httpx2
import pytest
from fastapi import HTTPException
from mcp import MCPError
from mcp.shared.jsonrpc_dispatcher import progress_token_from_params
from mcp.types import (
    URL_ELICITATION_REQUIRED,
    CallToolResult,
    InitializeRequestParams,
    JSONRPCMessage,
    JSONRPCRequest,
    RequestId,
    TextContent,
)
from mcp.types import Tool as MCPTool
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.caching.caching import DualCache
from litellm.integrations.custom_guardrail import MCP_SERVER_GUARDRAILS_KEY, CustomGuardrail
from litellm.integrations.otel.logger import OpenTelemetryV2
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.mcp_server import mcp_server_manager, operations
from litellm.proxy.mcp_server.contracts import ProgressCallback
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerConfig, MCPServerManager
from litellm.proxy.mcp_server.tool_catalog_guard import (
    ToolDescriptionScan,
    carry_guardrail_spend_logs_metadata,
    carrying_guardrail_spend_logs_metadata,
    keep_request_spend_logs_metadata,
    guardrails_skipped_on_openapi_tools,
    scan_tool_descriptions,
    spend_logs_metadata_of,
    unresolved_guardrails_reason,
)
from litellm.proxy.utils import ProxyLogging
from litellm.responses.mcp import litellm_proxy_mcp_handler
from litellm.responses.mcp.litellm_proxy_mcp_handler import LiteLLM_Proxy_MCP_Handler
from litellm.types.guardrails import DynamicGuardrailParams, GuardrailEventHooks
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.utils import GenericGuardrailAPIInputs

SCOPED: Final = "scoped-guardrail"
_UNRESOLVED_REASON: Final = (
    "MCP server tickets lists guardrails that are not loaded or do not run on its tool calls: scoped-guardrail"
)
_OPENAPI_SPEC: Final = "https://tickets.example.invalid/openapi.json"
_CALL_TIME: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _guardrail(mode: GuardrailEventHooks, default_on: bool = False) -> CustomGuardrail:
    return CustomGuardrail(guardrail_name=SCOPED, event_hook=mode, default_on=default_on)


def _server(guardrails: tuple[str, ...] | None) -> MCPServer:
    return MCPServer(
        server_id="tickets-id",
        name="tickets",
        server_name="tickets",
        url="https://example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        guardrails=guardrails,
    )


@pytest.mark.parametrize(
    "hook", [GuardrailEventHooks.pre_mcp_call, GuardrailEventHooks.during_mcp_call, GuardrailEventHooks.post_mcp_call]
)
def test_listed_guardrail_runs_for_its_server_without_default_on(hook: GuardrailEventHooks) -> None:
    assert _guardrail(hook).should_run_guardrail({MCP_SERVER_GUARDRAILS_KEY: [SCOPED]}, hook) is True


@pytest.mark.parametrize("server_guardrails", [[], ["other"]])
def test_unlisted_guardrail_does_not_run_on_another_server(server_guardrails: Sequence[str]) -> None:
    guardrail: Final = _guardrail(GuardrailEventHooks.pre_mcp_call)
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: list(server_guardrails)}
    assert guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_mcp_call) is False


@pytest.mark.parametrize(("stream_scope", "expected"), [("streaming", False), ("non_streaming", True)])
def test_listed_guardrail_still_honours_its_stream_scope(stream_scope: str, expected: bool) -> None:
    guardrail: Final = CustomGuardrail(
        guardrail_name=SCOPED, event_hook=GuardrailEventHooks.pre_mcp_call, stream_scope=stream_scope
    )
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: [SCOPED]}
    assert guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_mcp_call) is expected


def test_listed_guardrail_still_honours_its_mode() -> None:
    guardrail: Final = _guardrail(GuardrailEventHooks.post_mcp_call)
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: [SCOPED]}
    assert guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_mcp_call) is False


def test_server_list_is_ignored_outside_mcp_events() -> None:
    guardrail: Final = CustomGuardrail(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.pre_call)
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: [SCOPED]}
    assert guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_call) is False


def test_server_listing_overrides_key_opt_out() -> None:
    guardrail: Final = _guardrail(GuardrailEventHooks.pre_mcp_call, default_on=True)
    data: Final = {MCP_SERVER_GUARDRAILS_KEY: [SCOPED], "metadata": {"disable_global_guardrail": True}}
    assert guardrail.should_run_guardrail(data, GuardrailEventHooks.pre_mcp_call) is True


@pytest.mark.asyncio
async def test_config_guardrails_are_loaded_onto_the_server(
    config_only_mcp_manager_factory: type[MCPServerManager],
) -> None:
    manager: Final = config_only_mcp_manager_factory()
    await manager.load_servers_from_config(
        {"tickets": {"url": "https://example.com/mcp", "transport": "http", "guardrails": [SCOPED]}}
    )
    servers: Final = [s for s in manager.config_mcp_servers.values() if s.name == "tickets"]
    assert [s.guardrails for s in servers] == [(SCOPED,)]


@pytest.mark.asyncio
async def test_config_guardrails_given_as_a_single_name_are_rejected(
    config_only_mcp_manager_factory: type[MCPServerManager],
) -> None:
    manager: Final = config_only_mcp_manager_factory()
    with pytest.raises(ValidationError):
        await manager.load_servers_from_config(
            {"tickets": {"url": "https://example.com/mcp", "transport": "http", "guardrails": SCOPED}}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(("loaded", "expect_warning"), [((), True), ((SCOPED,), False)])
async def test_config_server_listing_an_unloaded_guardrail_warns(
    config_only_mcp_manager_factory: type[MCPServerManager],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loaded: tuple[str, ...],
    expect_warning: bool,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_guardrail(GuardrailEventHooks.pre_mcp_call) for _ in loaded])
    manager: Final = config_only_mcp_manager_factory()

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        await manager.load_servers_from_config(
            {"tickets": {"url": "https://example.com/mcp", "transport": "http", "guardrails": [SCOPED]}}
        )

    warnings: Final = tuple(message for message in caplog.messages if "guardrails that are not loaded" in message)
    assert len(warnings) == int(expect_warning)
    assert all(SCOPED in message and "tickets" in message for message in warnings)


@pytest.mark.asyncio
@pytest.mark.parametrize(("listed", "expected_scans"), [((SCOPED,), 1), (None, 0)], ids=["listed", "unlisted"])
async def test_pre_call_tool_check_runs_only_the_guardrails_its_server_lists(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...] | None, expected_scans: int
) -> None:
    guardrail: Final = _CallRecordingGuardrail(default_on=False)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    ProxyLogging._callback_capabilities_cache.clear()

    try:
        await MCPServerManager().pre_call_tool_check(
            name="get_ticket",
            arguments={"ticket": "T-1"},
            server_name="tickets",
            user_api_key_auth=None,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
            server=_server(listed),
            tool=MCPTool(name="get_ticket", description="Read a ticket", inputSchema={}),
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert guardrail.scanned_arguments == ({"ticket": "T-1"},) * expected_scans


class _CallRecordingGuardrail(CustomGuardrail):
    def __init__(self, *, default_on: bool, event_hook: GuardrailEventHooks = GuardrailEventHooks.pre_mcp_call) -> None:
        super().__init__(guardrail_name=SCOPED, event_hook=event_hook, default_on=default_on)
        self.scanned_arguments: tuple[object, ...] = ()

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.scanned_arguments += (request_data.get("mcp_arguments"),)
        return inputs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "default_on", "upstream_listings"),
    [((SCOPED,), False, 1), (None, True, 1), (None, False, 0)],
    ids=["server-listed", "default-on", "not-selected"],
)
async def test_selected_guardrail_fetches_the_unlisted_tool_definition_once_before_the_call(
    monkeypatch: pytest.MonkeyPatch,
    listed: tuple[str, ...] | None,
    default_on: bool,
    upstream_listings: int,
) -> None:
    server: Final = MCPServer(
        server_id="tickets-id",
        name="tickets",
        server_name="tickets",
        url="http://upstream",
        transport=MCPTransport.http,
        guardrails=listed,
    )
    upstream: Final = _ServedRecorder()
    manager: Final = MCPServerManager(upstream_transport=_fake_upstream(upstream))
    manager.registry = {server.server_id: server}
    manager.tool_name_to_mcp_server_name_mapping = {"tickets-get_ticket": "tickets"}
    guardrail: Final = _CallRecordingGuardrail(default_on=default_on)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    ProxyLogging._callback_capabilities_cache.clear()

    try:
        await manager.call_tool(
            server_name="tickets",
            name="get_ticket",
            arguments={"ticket": "T-1"},
            user_api_key_auth=UserAPIKeyAuth(api_key="<API_KEY>", user_id="user-1"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
            listed_tool=None,
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert upstream.listings_before_call == upstream_listings
    assert guardrail.scanned_arguments.count({"ticket": "T-1"}) == int(listed is not None or default_on)


@pytest.mark.asyncio
@pytest.mark.parametrize(("listed", "expected_scans"), [((SCOPED,), 1), (None, 0)], ids=["listed", "unlisted"])
async def test_server_listed_during_call_guardrail_runs_on_the_call(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...] | None, expected_scans: int
) -> None:
    server: Final = MCPServer(
        server_id="tickets-id",
        name="tickets",
        server_name="tickets",
        url="http://upstream",
        transport=MCPTransport.http,
        guardrails=listed,
    )
    manager: Final = MCPServerManager(upstream_transport=_fake_upstream(_ServedRecorder()))
    manager.registry = {server.server_id: server}
    manager.tool_name_to_mcp_server_name_mapping = {"tickets-get_ticket": "tickets"}
    guardrail: Final = _CallRecordingGuardrail(default_on=False, event_hook=GuardrailEventHooks.during_mcp_call)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    ProxyLogging._callback_capabilities_cache.clear()

    try:
        await manager.call_tool(
            server_name="tickets",
            name="get_ticket",
            arguments={"ticket": "T-1"},
            user_api_key_auth=UserAPIKeyAuth(api_key="<API_KEY>", user_id="user-1"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
            listed_tool=None,
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert len(guardrail.scanned_arguments) == expected_scans


class _ShoutingResultGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.post_mcp_call, default_on=False)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": [text.upper() for text in inputs.get("texts", [])]}


def _mcp_logging_obj(server_guardrails_claim: Sequence[str]) -> Logging:
    logging_obj: Final = Logging(
        model="MCP: tickets/get_ticket",
        messages=[{"role": "user", "content": "tool call"}],
        stream=False,
        call_type="call_mcp_tool",
        start_time=_CALL_TIME,
        litellm_call_id="server-guardrails-call",
        function_id="server-guardrails-fn",
    )
    logging_obj.model_call_details[MCP_SERVER_GUARDRAILS_KEY] = list(server_guardrails_claim)
    return logging_obj


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_guardrails", "claimed", "expected"),
    [((SCOPED,), ["other"], "OK"), ((), [SCOPED], "ok")],
    ids=["listed", "unlisted-with-claimed-list"],
)
@pytest.mark.parametrize("with_logger", [True, False], ids=["logger", "no-logger"])
@pytest.mark.parametrize("guardrail_auth_differs", [False, True], ids=["same-auth", "inherited-grant-auth"])
async def test_post_call_guardrails_follow_the_server_list_not_the_request(
    monkeypatch: pytest.MonkeyPatch,
    server_guardrails: tuple[str, ...],
    claimed: Sequence[str],
    expected: str,
    with_logger: bool,
    guardrail_auth_differs: bool,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ShoutingResultGuardrail()])
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    ProxyLogging._callback_capabilities_cache.clear()
    logging_obj: Final = _mcp_logging_obj(claimed) if with_logger else None

    try:
        checked: Final = await operations._run_post_mcp_call_guardrails(  # pyright: ignore[reportPrivateUsage]  # pins the merged-auth branch no public entry point isolates
            result=CallToolResult(content=[TextContent(type="text", text="ok")]),
            litellm_logging_obj=logging_obj,
            original_auth=UserAPIKeyAuth(api_key="<PERSONAL_API_KEY>", user_id="user-1"),
            guardrail_auth=(
                UserAPIKeyAuth(api_key="<PERSONAL_API_KEY>", user_id="user-1", team_id="team-1")
                if guardrail_auth_differs
                else None
            ),
            request_data={MCP_SERVER_GUARDRAILS_KEY: list(claimed)},
            server_guardrails=server_guardrails,
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert TextContent.model_validate(checked.content[0]).text == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "expected"),
    [((SCOPED,), "OPEN THE CONSENT PAGE"), (None, "open the consent page")],
    ids=["listed", "unlisted"],
)
async def test_server_listed_guardrail_checks_an_upstream_url_elicitation_message(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...] | None, expected: str
) -> None:
    with pytest.raises(MCPError) as raised:
        await _call_lookup(
            monkeypatch, _tickets(listed), "tickets", "url-elicitation", _ShoutingResultGuardrail(), _ServedRecorder()
        )

    assert raised.value.error.message == expected
    elicitation_data: Final = cast(  # cast-ok: MCPError data is untyped JSON
        dict[str, list[dict[str, str]]], raised.value.error.data
    )
    assert elicitation_data["elicitations"][0]["message"] == expected


class _ProgressRecorder:
    def __init__(self) -> None:
        self.messages: tuple[str | None, ...] = ()

    async def __call__(self, progress: float, total: float | None, message: str | None = None) -> None:
        self.messages += (message,)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "expected"), [((SCOPED,), "HALFWAY"), (None, "halfway")], ids=["listed", "unlisted"]
)
async def test_server_listed_guardrail_checks_tool_progress_text(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...] | None, expected: str
) -> None:
    forwarded: Final = _ProgressRecorder()

    await _call_lookup(
        monkeypatch, _tickets(listed), "tickets", "progress", _ShoutingResultGuardrail(), _ServedRecorder(), forwarded
    )

    assert forwarded.messages == (expected,)


_REJECTED_TEXT: Final = "rejected-by-guardrail"


class _TextRejectingGuardrail(CustomGuardrail):
    def __init__(self, *, default_on: bool) -> None:
        super().__init__(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.pre_mcp_call, default_on=default_on)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        if any(_REJECTED_TEXT in text for text in inputs.get("texts") or ()):
            raise ValueError("tool description rejected")
        return inputs


def _catalog() -> tuple[MCPTool, ...]:
    return (
        MCPTool(name="get_ticket", description=f"Read a ticket {_REJECTED_TEXT}", inputSchema={}),
        MCPTool(name="get_note", description="Read a note", inputSchema={}),
    )


async def _scan(
    server: MCPServer,
    guardrails: Sequence[CustomGuardrail],
    monkeypatch: pytest.MonkeyPatch,
    *,
    tools: Sequence[MCPTool] | None = None,
) -> ToolDescriptionScan:
    monkeypatch.setattr(litellm, "callbacks", list(guardrails))
    ProxyLogging._callback_capabilities_cache.clear()
    try:
        return await scan_tool_descriptions(
            _catalog() if tools is None else tools,
            server,
            ProxyLogging(user_api_key_cache=DualCache()),
            user_api_key_auth=None,
            raw_headers=None,
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "default_on", "hidden"),
    [((SCOPED,), False, ("get_ticket",)), (None, True, ("get_ticket",)), (None, False, ())],
    ids=["server-listed", "default-on", "not-selected"],
)
async def test_selected_guardrail_hides_a_tool_whose_description_it_rejects(
    monkeypatch: pytest.MonkeyPatch, listed: tuple[str, ...] | None, default_on: bool, hidden: tuple[str, ...]
) -> None:
    scan: Final = await _scan(_server(listed), [_TextRejectingGuardrail(default_on=default_on)], monkeypatch)

    assert tuple(blocked.name for blocked in scan.blocked) == hidden
    assert tuple(tool.name for tool in scan.served) == tuple(
        tool.name for tool in _catalog() if tool.name not in hidden
    )


@pytest.mark.asyncio
async def test_custom_guardrail_can_select_a_tool_after_the_first_catalog_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ToolSelectingGuardrail(_TextRejectingGuardrail):
        def get_guardrail_from_metadata(self, data: dict[str, object]) -> list[str | dict[str, DynamicGuardrailParams]]:
            return [SCOPED] if data.get("mcp_tool_name") == "get_ticket" else []

    scan: Final = await _scan(
        _server(None),
        [ToolSelectingGuardrail(default_on=False)],
        monkeypatch,
        tools=tuple(reversed(_catalog())),
    )

    assert tuple(tool.name for tool in scan.served) == ("get_note",)
    assert tuple(tool.name for tool in scan.blocked) == ("get_ticket",)


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [_catalog(), (MCPTool(name="plain", inputSchema={}),)], ids=["scannable", "no-text"])
@pytest.mark.parametrize(
    ("server", "loaded"),
    [
        (_server((SCOPED,)), ()),
        (_server((SCOPED,)), (CustomGuardrail(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.pre_call),)),
    ],
    ids=["not-loaded", "no-mcp-mode"],
)
async def test_tools_list_hides_every_tool_of_a_server_listing_an_unresolved_guardrail(
    monkeypatch: pytest.MonkeyPatch, server: MCPServer, loaded: tuple[CustomGuardrail, ...], tools: tuple[MCPTool, ...]
) -> None:
    scan: Final = await _scan(server, loaded, monkeypatch, tools=tools)

    assert scan.served == ()
    assert [(blocked.name, blocked.reason) for blocked in scan.blocked] == [
        (tool.name, _UNRESOLVED_REASON) for tool in tools
    ]


@pytest.mark.parametrize(
    ("mode", "spec_path", "skipped"),
    [
        (GuardrailEventHooks.pre_mcp_call, _OPENAPI_SPEC, ()),
        (GuardrailEventHooks.post_mcp_call, _OPENAPI_SPEC, ()),
        (GuardrailEventHooks.during_mcp_call, None, ()),
        (GuardrailEventHooks.during_mcp_call, _OPENAPI_SPEC, (SCOPED,)),
    ],
    ids=["pre-call-openapi", "post-call-openapi", "during-call-upstream", "during-call-openapi"],
)
def test_a_listed_guardrail_with_an_mcp_mode_is_served_and_only_a_during_one_is_skipped_on_openapi_tools(
    monkeypatch: pytest.MonkeyPatch, mode: GuardrailEventHooks, spec_path: str | None, skipped: tuple[str, ...]
) -> None:
    server: Final = _server((SCOPED,)).model_copy(update={"spec_path": spec_path})
    monkeypatch.setattr(litellm, "callbacks", [_guardrail(mode)])

    assert (unresolved_guardrails_reason(server), guardrails_skipped_on_openapi_tools(server)) == (None, skipped)


@pytest.mark.parametrize(
    ("loaded", "expected"),
    [
        (
            (),
            (
                f"{_UNRESOLVED_REASON}. Its tools are refused until each one is loaded with an MCP mode. "
                "Guardrails added through the UI load after this check.",
            ),
        ),
        (
            (GuardrailEventHooks.during_mcp_call,),
            (
                "MCP server tickets lists scoped-guardrail, which run only during_mcp_call. On /mcp and REST its "
                "OpenAPI tools have no during-call phase, so those calls skip these checks.",
            ),
        ),
        ((GuardrailEventHooks.pre_mcp_call,), ()),
    ],
    ids=["not-loaded-refuses", "during-only-is-served-with-a-warning", "pre-call-is-silent"],
)
def test_config_load_warns_about_an_openapi_server_guardrail_that_cannot_run(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    loaded: tuple[GuardrailEventHooks, ...],
    expected: tuple[str, ...],
) -> None:
    server: Final = _server((SCOPED,)).model_copy(update={"spec_path": _OPENAPI_SPEC})
    monkeypatch.setattr(litellm, "callbacks", [_guardrail(mode) for mode in loaded])

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        mcp_server_manager._warn_unknown_server_guardrails(server)

    assert tuple(record.getMessage() for record in caplog.records) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("loaded", "refused"),
    [
        ((), True),
        ((CustomGuardrail(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.pre_call),), True),
        ((CustomGuardrail(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.post_mcp_call),), False),
    ],
    ids=["not-loaded", "no-mcp-mode", "post-call-only"],
)
async def test_tool_call_is_refused_when_its_server_lists_an_unresolved_guardrail(
    monkeypatch: pytest.MonkeyPatch, loaded: tuple[CustomGuardrail, ...], refused: bool
) -> None:
    server: Final = MCPServer(
        server_id="tickets-id",
        name="tickets",
        server_name="tickets",
        url="http://upstream",
        transport=MCPTransport.http,
        guardrails=(SCOPED,),
    )
    upstream: Final = _ServedRecorder()
    manager: Final = MCPServerManager(upstream_transport=_fake_upstream(upstream))
    manager.registry = {server.server_id: server}
    manager.tool_name_to_mcp_server_name_mapping = {"tickets-get_ticket": "tickets"}
    monkeypatch.setattr(litellm, "callbacks", list(loaded))
    ProxyLogging._callback_capabilities_cache.clear()

    async def call() -> object:
        return await manager.call_tool(
            server_name="tickets",
            name="get_ticket",
            arguments={"ticket": "T-1"},
            user_api_key_auth=UserAPIKeyAuth(api_key="<API_KEY>", user_id="user-1"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
            listed_tool=MCPTool(name="get_ticket", description="Read a ticket", inputSchema={}),
        )

    try:
        if refused:
            with pytest.raises(HTTPException) as refusal:
                await call()
            assert (refusal.value.status_code, refusal.value.detail) == (403, {"error": _UNRESOLVED_REASON})
        else:
            await call()
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert len(upstream.servers) == int(not refused)


@pytest.mark.asyncio
async def test_caller_without_tool_permission_is_not_told_the_unresolved_guardrail_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    caller: Final = UserAPIKeyAuth(
        api_key="<API_KEY>",
        user_id="user-1",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="read-only", mcp_tool_permissions={"tickets-id": ["list_tickets"]}
        ),
    )

    with pytest.raises(HTTPException) as refusal:
        await MCPServerManager().pre_call_tool_check(
            name="get_ticket",
            arguments={},
            server_name="tickets",
            user_api_key_auth=caller,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
            server=_server((SCOPED,)),
        )

    assert refusal.value.status_code == 403
    assert SCOPED not in str(refusal.value.detail), refusal.value.detail


class _InputTypeRecorder(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(
            guardrail_name=SCOPED,
            event_hook=[GuardrailEventHooks.pre_mcp_call, GuardrailEventHooks.post_mcp_call],
            default_on=False,
        )
        self.input_types: tuple[str, ...] = ()
        self.texts: tuple[str, ...] = ()

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.input_types += (input_type,)
        self.texts += tuple(inputs.get("texts") or ())
        return inputs


class _ServedRecorder:
    def __init__(self) -> None:
        self.servers: tuple[str, ...] = ()
        self.listings_before_call: int = 0


_JSONRPC_ADAPTER: Final = TypeAdapter(JSONRPCMessage)
_ELICITATIONS: Final = {
    "elicitations": [
        {
            "mode": "url",
            "elicitationId": "el-1",
            "url": "https://consent.example.invalid",
            "message": "open the consent page",
        }
    ]
}
_UPSTREAM_TOOLS: Final = (
    {"name": "lookup", "inputSchema": {"type": "object"}},
    {"name": "get_ticket", "description": "Read a ticket", "inputSchema": {"type": "object"}},
)


def _jsonrpc(request_id: RequestId, outcome: Mapping[str, object]) -> Mapping[str, object]:
    return {"jsonrpc": "2.0", "id": request_id, **outcome}


def _tool_call_answer(request: JSONRPCRequest, answer: str) -> httpx2.Response:
    if answer == "url-elicitation":
        return httpx2.Response(
            200,
            json=_jsonrpc(
                request.id,
                {
                    "error": {
                        "code": URL_ELICITATION_REQUIRED,
                        "message": "open the consent page",
                        "data": _ELICITATIONS,
                    }
                },
            ),
        )
    result: Final = _jsonrpc(request.id, {"result": {"content": [{"type": "text", "text": "done"}], "isError": False}})
    if answer != "progress":
        return httpx2.Response(200, json=result)
    progress: Final = {
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": {
            "progressToken": progress_token_from_params(request.params),
            "progress": 0.5,
            "total": 1.0,
            "message": "halfway",
        },
    }
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(f"event: message\ndata: {json.dumps(message)}\n\n" for message in (progress, result)),
    )


def _fake_upstream(
    called: _ServedRecorder, answer: str = "result", on_call: Callable[[str], None] = lambda _: None
) -> httpx2.MockTransport:
    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            return httpx2.Response(200)
        payload: Final = _JSONRPC_ADAPTER.validate_json(request.content)
        if not isinstance(payload, JSONRPCRequest):
            return httpx2.Response(202)
        served: Final = request.url.host.removesuffix(".example.invalid")
        if payload.method == "tools/call":
            called.servers += (served,)
            on_call(served)
            return _tool_call_answer(payload, answer)
        if payload.method == "tools/list" and not called.servers:
            called.listings_before_call += 1
        if payload.method == "tools/list":
            return httpx2.Response(200, json=_jsonrpc(payload.id, {"result": {"tools": _UPSTREAM_TOOLS}}))
        initialize: Final = InitializeRequestParams.model_validate(payload.params)
        return httpx2.Response(
            200,
            json=_jsonrpc(
                payload.id,
                {
                    "result": {
                        "protocolVersion": initialize.protocol_version,
                        "serverInfo": {"name": served, "version": "1"},
                        "capabilities": {"tools": {}},
                    }
                },
            ),
        )

    return httpx2.MockTransport(respond)


async def _loaded_manager(config: Mapping[str, MCPServerConfig], upstream: httpx2.MockTransport) -> MCPServerManager:
    manager: Final = MCPServerManager(upstream_transport=upstream)
    await manager.load_servers_from_config(dict(config))
    await asyncio.gather(*(asyncio.all_tasks() - {asyncio.current_task()}))
    return manager


def _upstream(url: str) -> MCPServerConfig:
    return {"url": url, "transport": MCPTransport.http}


def _tickets(listed: tuple[str, ...] | None) -> Mapping[str, MCPServerConfig]:
    upstream: Final = _upstream("https://tickets.example.invalid/mcp")
    return {"tickets": {**upstream, "guardrails": list(listed)} if listed else upstream}


async def _call_lookup(
    monkeypatch: pytest.MonkeyPatch,
    config: Mapping[str, MCPServerConfig],
    requested: str,
    answer: str,
    guardrail: CustomGuardrail,
    called: _ServedRecorder,
    host_progress_callback: ProgressCallback | None = None,
) -> None:
    manager: Final = await _loaded_manager(config, _fake_upstream(called, answer))
    servers: Final = tuple(manager.get_registry().values())
    requested_server: Final = next(server for server in servers if server.server_name == requested)
    manager.tool_name_to_mcp_server_name_mapping = {
        f"{requested_server.name}-lookup": requested_server.name,
        "lookup": requested_server.name,
    }
    monkeypatch.setattr("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    ProxyLogging._callback_capabilities_cache.clear()
    try:
        await operations.execute_mcp_tool(
            name="lookup",
            arguments={"query": "ask"},
            allowed_mcp_servers=list(servers),
            start_time=_CALL_TIME,
            user_api_key_auth=UserAPIKeyAuth(user_id="user-1"),
            requested_server_id=requested_server.server_id,
            host_progress_callback=host_progress_callback,
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()


def _grant_every_loaded_server(monkeypatch: pytest.MonkeyPatch, manager: MCPServerManager) -> None:
    granted: Final = [server.server_id for server in manager.get_registry().values()]
    monkeypatch.setattr(manager, "get_allowed_mcp_servers", AsyncMock(return_value=granted))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "requested", "served", "checks"),
    [
        (
            {
                "tickets": {**_upstream("https://tickets.example.invalid/mcp"), "guardrails": [SCOPED]},
                "crm": {**_upstream("https://crm.example.invalid/mcp"), "alias": "tickets"},
            },
            "tickets",
            ("tickets",),
            ("request", "response"),
        ),
        (
            {
                "crm": _upstream("https://crm.example.invalid/mcp"),
                "tickets": {**_upstream("https://tickets.example.invalid/mcp"), "alias": "crm", "guardrails": [SCOPED]},
            },
            "crm",
            ("crm",),
            (),
        ),
    ],
    ids=["listing-server-serves", "unlisted-server-serves"],
)
@pytest.mark.parametrize("with_logger", [True, False], ids=["logger", "no-logger"])
async def test_model_tool_loop_checks_a_call_with_the_guardrails_of_the_server_that_serves_it(
    monkeypatch: pytest.MonkeyPatch,
    with_logger: bool,
    config: Mapping[str, MCPServerConfig],
    requested: str,
    served: tuple[str, ...],
    checks: tuple[str, ...],
) -> None:
    called: Final = _ServedRecorder()
    manager: Final = await _loaded_manager(config, _fake_upstream(called))
    manager.tool_name_to_mcp_server_name_mapping = {f"{requested}-lookup": requested, "lookup": requested}
    _grant_every_loaded_server(monkeypatch, manager)
    guardrail: Final = _InputTypeRecorder()
    monkeypatch.setattr("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager)
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    if not with_logger:
        monkeypatch.setattr(litellm_proxy_mcp_handler, "function_setup", lambda *_, **__: (None, None))
    ProxyLogging._callback_capabilities_cache.clear()

    try:
        await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map={f"{requested}-lookup": requested},
            tool_calls=[{"id": "call-1", "function": {"name": f"{requested}-lookup", "arguments": "{}"}}],
            user_api_key_auth=UserAPIKeyAuth(user_id="user-1"),
            served_tools=[MCPTool(name=f"{requested}-lookup", inputSchema={"type": "object"})],
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert (called.servers, guardrail.input_types) == (served, checks)


@pytest.mark.asyncio
async def test_model_tool_loop_keeps_the_result_of_a_call_whose_server_is_dropped_while_it_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def drop(served: str) -> None:
        server: Final = manager.get_mcp_server_by_name(served)
        assert server is not None
        manager.remove_server_tool_routing(server)
        manager.remove_server(server)

    manager: Final = await _loaded_manager(
        {"notes": _upstream("https://notes.example.invalid/mcp")}, _fake_upstream(_ServedRecorder(), on_call=drop)
    )
    manager.tool_name_to_mcp_server_name_mapping = {"notes-lookup": "notes", "lookup": "notes"}
    _grant_every_loaded_server(monkeypatch, manager)
    monkeypatch.setattr("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))

    results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
        tool_server_map={"notes-lookup": "notes"},
        tool_calls=[{"id": "call-1", "function": {"name": "notes-lookup", "arguments": "{}"}}],
        user_api_key_auth=UserAPIKeyAuth(user_id="user-1"),
        served_tools=[MCPTool(name="notes-lookup", inputSchema={"type": "object"})],
    )

    assert [(result["name"], result["result"]) for result in results] == [("notes-lookup", "done")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "requested"),
    [
        (
            {
                "tickets": {**_upstream("https://tickets.example.invalid/mcp"), "guardrails": [SCOPED]},
                "crm": {**_upstream("https://crm.example.invalid/mcp"), "alias": "tickets"},
            },
            "crm",
        ),
        (
            {
                "crm": _upstream("https://crm.example.invalid/mcp"),
                "tickets": {**_upstream("https://tickets.example.invalid/mcp"), "alias": "crm", "guardrails": [SCOPED]},
            },
            "tickets",
        ),
    ],
    ids=["requested-server-lists-nothing", "requested-server-lists-the-guardrail"],
)
@pytest.mark.parametrize(
    ("answer", "answer_texts", "outcome"),
    [
        ("result", ("done",), contextlib.nullcontext),
        ("progress", ("halfway", "done"), contextlib.nullcontext),
        ("url-elicitation", ("open the consent page", "open the consent page"), lambda: pytest.raises(MCPError)),
    ],
    ids=["result", "progress", "url-elicitation"],
)
async def test_rest_call_naming_a_server_is_checked_before_and_after_by_one_guardrail_list(
    monkeypatch: pytest.MonkeyPatch,
    config: Mapping[str, MCPServerConfig],
    requested: str,
    answer: str,
    answer_texts: tuple[str, ...],
    outcome: Callable[[], AbstractContextManager[object]],
) -> None:
    guardrail: Final = _InputTypeRecorder()
    called: Final = _ServedRecorder()

    with outcome():
        await _call_lookup(monkeypatch, config, requested, answer, guardrail, called, _ProgressRecorder())

    assert (called.servers, guardrail.texts) in ((("tickets",), ("ask", *answer_texts)), (("crm",), ()))


class _LocalToolRecorder:
    def __init__(self) -> None:
        self.arguments: tuple[Mapping[str, object], ...] = ()

    def __call__(self, **arguments: object) -> str:  # kwargs-ok: a local registry tool handler
        self.arguments += (arguments,)
        return "local tool ran"


async def _legacy_tool_under_an_upstream_prefix(
    handler: _LocalToolRecorder, upstream: httpx2.MockTransport
) -> tuple[MCPServerManager, tuple[MCPServer, ...], str]:
    manager: Final = await _loaded_manager(_tickets((SCOPED,)), upstream)
    manager.tool_name_to_mcp_server_name_mapping = {}
    operations.global_mcp_tool_registry.register_tool(
        name="lookup", description="Look something up", input_schema={"type": "object"}, handler=handler
    )
    return manager, tuple(manager.get_registry().values()), "tickets-lookup"


async def _legacy_tool_registered_under_a_server_prefix(
    handler: _LocalToolRecorder, upstream: httpx2.MockTransport
) -> tuple[MCPServerManager, tuple[MCPServer, ...], str]:
    manager: Final = await _loaded_manager(_tickets((SCOPED,)), upstream)
    manager.tool_name_to_mcp_server_name_mapping = {}
    operations.global_mcp_tool_registry.register_tool(
        name="tickets-lookup", description="Look something up", input_schema={"type": "object"}, handler=handler
    )
    return manager, tuple(manager.get_registry().values()), "tickets-lookup"


async def _openapi_server_tool(
    handler: _LocalToolRecorder, upstream: httpx2.MockTransport
) -> tuple[MCPServerManager, tuple[MCPServer, ...], str]:
    manager: Final = MCPServerManager(upstream_transport=upstream)
    server: Final = _server((SCOPED,)).model_copy(update={"spec_path": _OPENAPI_SPEC})
    manager.registry = {server.server_id: server}
    manager.tool_name_to_mcp_server_name_mapping = {"tickets-lookup": server.name}
    operations.global_mcp_tool_registry.register_tool(
        name="tickets-lookup",
        description="Look something up",
        input_schema={"type": "object"},
        handler=handler,
        server_id=server.server_id,
    )
    return manager, (server,), "tickets-lookup"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "seed",
    [_legacy_tool_under_an_upstream_prefix, _legacy_tool_registered_under_a_server_prefix, _openapi_server_tool],
    ids=["legacy-bare-name", "legacy-prefixed-name", "openapi"],
)
@pytest.mark.parametrize(
    ("loaded_mode", "expected_refusal", "expected_runs", "expected_scans"),
    [
        (GuardrailEventHooks.pre_mcp_call, None, ({"query": "ask"},), ({}, {"query": "ask"})),
        (GuardrailEventHooks.during_mcp_call, None, ({"query": "ask"},), ()),
        (None, (403, {"error": _UNRESOLVED_REASON}), (), ()),
    ],
    ids=[
        "pre-call-guardrail-checks-the-description-and-the-call-before-it-runs",
        "during-call-only-guardrail-is-skipped-and-the-tool-runs",
        "not-loaded-guardrail-refuses-the-call",
    ],
)
async def test_a_tool_run_from_the_local_registry_runs_its_server_pre_call_guardrails_and_refuses_unresolved_ones(
    monkeypatch: pytest.MonkeyPatch,
    seed: Callable[
        [_LocalToolRecorder, httpx2.MockTransport], Awaitable[tuple[MCPServerManager, tuple[MCPServer, ...], str]]
    ],
    loaded_mode: GuardrailEventHooks | None,
    expected_refusal: tuple[int, Mapping[str, str]] | None,
    expected_runs: tuple[Mapping[str, object], ...],
    expected_scans: tuple[Mapping[str, object], ...],
) -> None:
    recorder: Final = _LocalToolRecorder()
    monkeypatch.setattr(operations.global_mcp_tool_registry, "tools", {})
    manager, servers, name = await seed(recorder, _fake_upstream(_ServedRecorder()))
    monkeypatch.setattr("litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager", manager)
    monkeypatch.setattr(operations, "global_mcp_server_manager", manager)
    guardrails: Final = (
        (_CallRecordingGuardrail(default_on=False, event_hook=loaded_mode),) if loaded_mode is not None else ()
    )
    monkeypatch.setattr(litellm, "callbacks", list(guardrails))
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    ProxyLogging._callback_capabilities_cache.clear()

    async def call_refusal() -> tuple[int, object] | None:
        try:
            await operations.execute_mcp_tool(
                name=name,
                arguments={"query": "ask"},
                allowed_mcp_servers=list(servers),
                start_time=_CALL_TIME,
                user_api_key_auth=UserAPIKeyAuth(user_id="user-1"),
            )
        except HTTPException as error:
            return (error.status_code, error.detail)
        finally:
            ProxyLogging._callback_capabilities_cache.clear()
        return None

    refusal: Final = await call_refusal()

    scans: Final = sum((guardrail.scanned_arguments for guardrail in guardrails), ())
    assert (refusal, recorder.arguments, scans) == (expected_refusal, expected_runs, expected_scans)


@pytest.fixture
def listed_server_span_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for registry in ("service_callback", "input_callback", "_async_success_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, registry, [])
    monkeypatch.setattr("litellm.proxy.proxy_server.open_telemetry_logger", None)
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.open_telemetry_logger",
        OpenTelemetryV2(server_span_metadata_keys=["spend_logs_metadata.decision"]),
    )


def _server_span_overlay(logging_obj: Logging) -> dict[str, object]:
    return dict(logging_obj.server_span_spend_logs_metadata)


def _guardrail_pass(
    logging_obj: Logging, brought: Mapping[str, object], write: Callable[[dict[str, object]], None]
) -> None:
    values: Final = json.loads(json.dumps(brought))
    synthetic: Final = {"metadata": {"spend_logs_metadata": values}}
    before: Final = spend_logs_metadata_of(synthetic)
    write(values)
    carry_guardrail_spend_logs_metadata(before, synthetic, logging_obj)


@pytest.mark.usefixtures("listed_server_span_keys")
def test_only_the_spend_logs_metadata_a_guardrail_wrote_is_carried_to_the_server_span() -> None:
    logging_obj: Final = _mcp_logging_obj(())
    brought: Final = {"owner": "key", "detail": {"rule": "pii"}, "kept": "same"}

    _guardrail_pass(logging_obj, brought, lambda values: values.update(decision="allow"))
    _guardrail_pass(logging_obj, brought, lambda values: cast(dict[str, object], values["detail"]).update(rule="mcp"))

    assert _server_span_overlay(logging_obj) == {"decision": "allow", "detail": {"rule": "mcp"}}


@pytest.mark.usefixtures("listed_server_span_keys")
@pytest.mark.parametrize("field", ["metadata", "litellm_metadata"])
def test_a_gateway_native_call_carries_its_own_spend_logs_metadata_under_the_guardrail_values(field: str) -> None:
    logging_obj: Final = _mcp_logging_obj(())

    keep_request_spend_logs_metadata(
        {field: {"spend_logs_metadata": {"caller": "tag", "decision": "forged"}}}, logging_obj
    )
    _guardrail_pass(logging_obj, {}, lambda values: values.update(decision="allow"))

    assert _server_span_overlay(logging_obj) == {"caller": "tag", "decision": "allow"}


def test_without_a_listed_key_a_gateway_native_call_carries_nothing() -> None:
    logging_obj: Final = _mcp_logging_obj(())

    keep_request_spend_logs_metadata({"metadata": {"spend_logs_metadata": {"caller": "tag"}}}, logging_obj)

    assert logging_obj.server_span_spend_logs_metadata == ()


@pytest.mark.asyncio
async def test_without_a_listed_key_the_guardrail_pass_raises_straight_to_its_caller() -> None:
    logging_obj: Final = _mcp_logging_obj(())

    async def blocks() -> Mapping[str, object]:
        raise HTTPException(status_code=400, detail="blocked")

    with pytest.raises(HTTPException) as raised:
        await carrying_guardrail_spend_logs_metadata({}, logging_obj, blocks)

    assert raised.value.detail == "blocked"
    assert len(traceback.extract_tb(raised.value.__traceback__)) == 2
    assert logging_obj.server_span_spend_logs_metadata == ()


def test_without_a_listed_key_no_guardrail_pass_is_carried() -> None:
    logging_obj: Final = _mcp_logging_obj(())

    _guardrail_pass(logging_obj, {"owner": "key"}, lambda values: values.update(decision="allow"))

    assert logging_obj.server_span_spend_logs_metadata == ()


@pytest.mark.usefixtures("listed_server_span_keys")
def test_a_value_that_cannot_be_copied_still_lets_the_pass_carry_what_it_wrote() -> None:
    logging_obj: Final = _mcp_logging_obj(())
    lock: Final = threading.Lock()
    values: Final[dict[str, object]] = {"lock": lock}
    synthetic: Final = {"metadata": {"spend_logs_metadata": values}}

    before: Final = spend_logs_metadata_of(synthetic)
    values["decision"] = "allow"
    carry_guardrail_spend_logs_metadata(before, synthetic, logging_obj)

    assert _server_span_overlay(logging_obj) == {"decision": "allow"}


@pytest.mark.usefixtures("listed_server_span_keys")
def test_a_value_that_cannot_be_compared_carries_nothing_and_raises_nothing() -> None:
    class Uncomparable:
        def __ne__(self, other: object) -> bool:
            raise TypeError("no comparison")

    logging_obj: Final = _mcp_logging_obj(())
    synthetic: Final = {"metadata": {"spend_logs_metadata": {"decision": "allow"}}}
    carry_guardrail_spend_logs_metadata({"decision": Uncomparable()}, synthetic, logging_obj)

    assert _server_span_overlay(logging_obj) == {}


class _CatalogDecisionGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.pre_mcp_call, default_on=True)

    async def async_pre_call_hook(  # pyright: ignore[reportIncompatibleMethodOverride]  # narrower test double of the untyped hook
        self, user_api_key_dict: UserAPIKeyAuth | None, cache: object, data: dict[str, object], call_type: str
    ) -> Mapping[str, object]:
        metadata: Final = cast(dict[str, object], data["metadata"])
        values: Final = cast(dict[str, object], metadata.setdefault("spend_logs_metadata", {}))
        values["catalog_decision"] = "allow"
        return data


@pytest.mark.asyncio
@pytest.mark.usefixtures("listed_server_span_keys")
async def test_a_tool_description_guardrail_carries_its_spend_logs_metadata_to_the_server_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logging_obj: Final = _mcp_logging_obj(())
    monkeypatch.setattr(litellm, "callbacks", [_CatalogDecisionGuardrail()])
    ProxyLogging._callback_capabilities_cache.clear()
    try:
        await scan_tool_descriptions(
            _catalog()[1:],
            _server(None),
            ProxyLogging(user_api_key_cache=DualCache()),
            user_api_key_auth=None,
            raw_headers=None,
            litellm_logging_obj=logging_obj,
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert _server_span_overlay(logging_obj) == {"catalog_decision": "allow"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("listed_server_span_keys")
async def test_a_guardrail_pass_that_returns_a_new_request_is_carried_from_that_request() -> None:
    logging_obj: Final = _mcp_logging_obj(())
    synthetic: Final = {"metadata": {"spend_logs_metadata": {"owner": "key"}}}

    async def returns_a_new_request() -> Mapping[str, object]:
        return {"metadata": {"spend_logs_metadata": {"owner": "key", "decision": "allow"}}}

    await carrying_guardrail_spend_logs_metadata(synthetic, logging_obj, returns_a_new_request)

    assert _server_span_overlay(logging_obj) == {"decision": "allow"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("listed_server_span_keys")
async def test_a_guardrail_pass_that_raises_is_carried_from_the_request_it_was_given() -> None:
    logging_obj: Final = _mcp_logging_obj(())
    synthetic: Final = {"metadata": {"spend_logs_metadata": {"owner": "key"}}}

    async def blocks() -> Mapping[str, object]:
        cast(dict[str, object], synthetic["metadata"]["spend_logs_metadata"])["decision"] = "block"
        raise HTTPException(status_code=400, detail="blocked")

    with pytest.raises(HTTPException):
        await carrying_guardrail_spend_logs_metadata(synthetic, logging_obj, blocks)

    assert _server_span_overlay(logging_obj) == {"decision": "block"}


class _ResultDecisionGuardrail(CustomGuardrail):
    def __init__(self) -> None:
        super().__init__(guardrail_name=SCOPED, event_hook=GuardrailEventHooks.post_mcp_call, default_on=True)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        metadata: Final = cast(dict[str, object], cast(dict[str, object], request_data).setdefault("metadata", {}))
        cast(dict[str, object], metadata.setdefault("spend_logs_metadata", {}))["decision"] = "result-checked"
        return inputs


@pytest.mark.asyncio
@pytest.mark.usefixtures("listed_server_span_keys")
@pytest.mark.parametrize("guardrail_auth_differs", [False, True], ids=["same-auth", "inherited-grant-auth"])
async def test_a_post_mcp_call_guardrail_carries_its_spend_logs_metadata_to_the_server_span(
    monkeypatch: pytest.MonkeyPatch, guardrail_auth_differs: bool
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [_ResultDecisionGuardrail()])
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", ProxyLogging(user_api_key_cache=DualCache()))
    ProxyLogging._callback_capabilities_cache.clear()
    logging_obj: Final = _mcp_logging_obj(())

    try:
        await operations._run_post_mcp_call_guardrails(  # pyright: ignore[reportPrivateUsage]  # the post-call pass both MCP entry points share
            result=CallToolResult(content=[TextContent(type="text", text="ok")]),
            litellm_logging_obj=logging_obj,
            original_auth=UserAPIKeyAuth(api_key="<API_KEY>", user_id="user-1"),
            guardrail_auth=(
                UserAPIKeyAuth(api_key="<API_KEY>", user_id="user-1", team_id="team-1")
                if guardrail_auth_differs
                else None
            ),
            request_data={},
            server_guardrails=(),
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert _server_span_overlay(logging_obj) == {"decision": "result-checked"}


class _DecisionWritingGuardrail(CustomGuardrail):
    def __init__(self, event_hook: GuardrailEventHooks) -> None:
        super().__init__(guardrail_name=SCOPED, event_hook=event_hook, default_on=True)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Logging | None = None,
    ) -> GenericGuardrailAPIInputs:
        metadata: Final = cast(dict[str, object], request_data["metadata"])
        values: Final = cast(dict[str, object], metadata.setdefault("spend_logs_metadata", {}))
        values["decision"] = str(self.event_hook)
        return inputs


@pytest.mark.asyncio
@pytest.mark.usefixtures("listed_server_span_keys")
@pytest.mark.parametrize("hook", [GuardrailEventHooks.pre_mcp_call, GuardrailEventHooks.during_mcp_call])
async def test_an_mcp_call_guardrail_carries_its_spend_logs_metadata_to_the_server_span(
    monkeypatch: pytest.MonkeyPatch, hook: GuardrailEventHooks
) -> None:
    server: Final = MCPServer(
        server_id="tickets-id",
        name="tickets",
        server_name="tickets",
        url="http://upstream",
        transport=MCPTransport.http,
    )
    manager: Final = MCPServerManager(upstream_transport=_fake_upstream(_ServedRecorder()))
    manager.registry = {server.server_id: server}
    manager.tool_name_to_mcp_server_name_mapping = {"tickets-get_ticket": "tickets"}
    logging_obj: Final = _mcp_logging_obj(())
    monkeypatch.setattr(litellm, "callbacks", [_DecisionWritingGuardrail(hook)])
    ProxyLogging._callback_capabilities_cache.clear()

    try:
        await manager.call_tool(
            server_name="tickets",
            name="get_ticket",
            arguments={"ticket": "T-1"},
            user_api_key_auth=UserAPIKeyAuth(api_key="<API_KEY>", user_id="user-1"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
            listed_tool=None,
            litellm_logging_obj=logging_obj,
        )
    finally:
        ProxyLogging._callback_capabilities_cache.clear()

    assert _server_span_overlay(logging_obj) == {"decision": str(hook)}
