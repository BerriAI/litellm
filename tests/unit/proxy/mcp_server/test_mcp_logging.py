import asyncio
import json
import os
import subprocess
import sys
from collections.abc import Generator, Mapping
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException
from mcp import Client
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.context import ServerRequestContext
from mcp.server.session import ServerSession
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, EmptyResult, InitializeRequestParams, Request, RequestParams, TextContent
from mcp.types import Tool as MCPTool
from pydantic import ConfigDict, ValidationError

import litellm
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2 import CallContext, CustomLoggerV2, Field, Hook, on
from litellm.integrations.custom_logger_v2.enforcement import DeclaredView
from litellm.integrations.lens.exporter import LensExporter
from litellm.litellm_core_utils import litellm_logging
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import AlertType, LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.mcp_server.mcp_server_manager import (
    MCPServerManager,
)
from litellm.proxy.mcp_server.operations import (
    _fire_mcp_tool_call_logging,
    fire_mcp_tool_call_failure_logging,
    log_mcp_sdk_rejection,
)
from litellm.proxy.mcp_server.server import (
    _log_sdk_rejection,
    mcp_server_tool_call,
    server,
    set_auth_context,
)
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.mcp import MCPPostCallResponseObject
from tests.unit.proxy.rust_auth_stores import RustAuthStores


class SDKRejectionParams(RequestParams):
    model_config = ConfigDict(frozen=True)
    name: int | None = None
    arguments: dict[str, str] | None = None
    level: int | str | None = None


class SDKRejectionLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failures: list[dict[str, object]] = []
        self.pre_calls = 0
        self.post_failures = 0
        self.fail_post_hook = False

    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        self.pre_calls += 1
        return data

    async def async_log_failure_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.failures.append(kwargs)

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.post_failures += 1
        if self.fail_post_hook:
            raise RuntimeError("callback unavailable")


@pytest.fixture
def sdk_rejection_logger() -> Generator[SDKRejectionLogger, None, None]:
    logger: Final = SDKRejectionLogger()
    token: Final = auth_context_var.set(None)
    set_auth_context(
        user_api_key_auth=UserAPIKeyAuth(
            api_key="sk-sdk-rejection-unit-test", user_id="sdk-rejection-user", team_id="sdk-rejection-team"
        )
    )
    try:
        with patch("litellm.callbacks", [logger]):
            yield logger
    finally:
        auth_context_var.reset(token)
        litellm.logging_callback_manager._reset_all_callbacks()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,params,code,message",
    [
        ("tools/call-2", {"arguments": {"secret": "DO_NOT_LOG_THIS"}}, -32601, "Method not found"),
        ("tools/call", {"name": 123, "arguments": {"secret": "DO_NOT_LOG_THIS"}}, -32602, "Invalid request parameters"),
        ("tools/call", {"arguments": {"secret": "DO_NOT_LOG_THIS"}}, -32602, "Invalid request parameters"),
        ("logging/setLevel", {"level": 123}, -32602, "Invalid request parameters"),
        ("logging/setLevel", {"level": "info"}, -32601, "Method not found"),
        ("completion/complete", {}, -32602, "Invalid request parameters"),
        ("server/discover", {}, -32601, "Method not found"),
        ("subscriptions/listen", {}, -32601, "Method not found"),
    ],
)
async def test_sdk_rejection_emits_one_redacted_zero_cost_failure(
    sdk_rejection_logger: SDKRejectionLogger, method: str, params: dict[str, object], code: int, message: str
) -> None:
    async with Client(server, mode="legacy") as client:
        with pytest.raises(MCPError) as rejected:
            await client.session.send_request(
                Request(method=method, params=SDKRejectionParams.model_validate(params)), EmptyResult
            )
        assert rejected.value.code == code
        assert rejected.value.message == message
        await client.session.send_ping()

    assert sdk_rejection_logger.pre_calls == 0
    assert sdk_rejection_logger.post_failures == 1
    assert len(sdk_rejection_logger.failures) == 1
    payload: Final = sdk_rejection_logger.failures[0]["standard_logging_object"]
    assert payload["status"] == "failure"
    assert payload["response_cost"] == 0
    assert payload["prompt_tokens"] == 0
    assert payload["completion_tokens"] == 0
    assert payload["model"] == "MCP: request_rejected"
    assert payload["metadata"]["user_api_key_user_id"] == "sdk-rejection-user"
    assert payload["metadata"]["user_api_key_team_id"] == "sdk-rejection-team"
    rejection: Final = payload["metadata"]["spend_logs_metadata"]["mcp_sdk_rejection"]
    assert rejection["method"] == method
    assert rejection["request_id"]
    assert rejection["error_code"] == code
    assert rejection["error_message"] == message
    assert rejection["stage"] == "sdk_dispatch"
    assert "DO_NOT_LOG_THIS" not in json.dumps(payload, default=str)
    assert "sk-sdk-rejection-unit-test" not in json.dumps(payload, default=str)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_value", "team_value", "owner_allowed", "enabled"),
    (
        (None, None, True, True),
        (None, False, True, False),
        (False, True, True, False),
        (True, False, True, True),
        (True, True, False, False),
    ),
    ids=("configured-default", "team-off", "key-off", "key-overrides-team", "owner-overrides-key"),
)
async def test_sdk_rejection_obeys_lens_policy_without_disabling_audit_logging(
    sdk_rejection_logger: SDKRejectionLogger,
    key_value: bool | None,
    team_value: bool | None,
    owner_allowed: bool,
    enabled: bool,
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores: RustAuthStores,
) -> None:
    auth: Final = UserAPIKeyAuth(
        user_id="lens-policy-user",
        metadata={"lens_enabled": key_value},
        team_metadata={"lens_enabled": team_value},
    )
    rust_auth_stores.user.lens["lens-policy-user"] = {"opted_out": False, "excluded": not owner_allowed}
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", SimpleNamespace())
    received: Final = SimpleQueue[httpx.Request]()

    def accept(request: httpx.Request) -> httpx.Response:
        received.put(request)
        return httpx.Response(204)

    async with httpx.AsyncClient(base_url="http://lens", transport=httpx.MockTransport(accept)) as http:
        exporter: Final = LensExporter(http)
        exporter.start()
        with patch("litellm.callbacks", [sdk_rejection_logger, exporter]):
            await log_mcp_sdk_rejection(
                method="tools/unknown",
                request_id="lens-sdk-policy",
                error_code=-32601,
                start_time=datetime(2026, 1, 1),
                user_api_key_auth=auth,
            )
        await exporter.aclose()

    assert received.qsize() == int(enabled)
    assert len(sdk_rejection_logger.failures) == 1
    assert sdk_rejection_logger.post_failures == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,params,code",
    [
        ("tools/call-2", {}, -32601),
        ("tools/call", {"name": 123}, -32602),
    ],
)
async def test_sdk_caller_errors_do_not_trigger_llm_alerts(
    sdk_rejection_logger: SDKRejectionLogger, method: str, params: dict[str, object], code: int
) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    with (
        patch.object(proxy_logging_obj, "alert_types", [AlertType.llm_exceptions]),
        patch.object(proxy_logging_obj, "alerting_handler", new_callable=AsyncMock) as alerts,
    ):
        async with Client(server, mode="legacy") as client:
            with pytest.raises(MCPError) as rejected:
                await client.session.send_request(
                    Request(method=method, params=SDKRejectionParams.model_validate(params)), EmptyResult
                )
            assert rejected.value.code == code
        await asyncio.sleep(0)
        alerts.assert_not_awaited()
        assert len(sdk_rejection_logger.failures) == 1
        assert sdk_rejection_logger.post_failures == 1
        assert sdk_rejection_logger.pre_calls == 0

        await proxy_logging_obj.post_call_failure_hook(
            request_data={},
            original_exception=HTTPException(status_code=500, detail="upstream unavailable"),
            user_api_key_dict=UserAPIKeyAuth(),
        )
        await asyncio.sleep(0)
        alerts.assert_awaited_once()
        assert alerts.await_args.kwargs["level"] == "High"
        assert alerts.await_args.kwargs["alert_type"] == AlertType.llm_exceptions


@pytest.mark.asyncio
async def test_sdk_rejection_sync_logging_allows_concurrent_ping(
    sdk_rejection_logger: SDKRejectionLogger,
) -> None:
    loop: Final = asyncio.get_running_loop()
    ping_responses: Final = SimpleQueue[EmptyResult]()
    async with Client(server, mode="legacy") as client:
        def sync_failure(
            kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            ping_responses.put(asyncio.run_coroutine_threadsafe(client.session.send_ping(), loop).result(timeout=10))

        with patch("litellm.failure_callback", [sync_failure]):
            with pytest.raises(MCPError) as rejected:
                await client.session.send_request(Request(method="unknown/method", params=RequestParams()), EmptyResult)
            assert rejected.value.code == -32601

    assert ping_responses.qsize() == 1
    assert isinstance(ping_responses.get_nowait(), EmptyResult)
    assert len(sdk_rejection_logger.failures) == 1
    assert sdk_rejection_logger.post_failures == 1
    assert sdk_rejection_logger.pre_calls == 0


@pytest.mark.asyncio
async def test_handler_method_not_found_does_not_emit_sdk_rejection(
    sdk_rejection_logger: SDKRejectionLogger,
) -> None:
    context: Final = ServerRequestContext(
        session=MagicMock(spec=ServerSession),
        lifespan_context=None,
        protocol_version="2025-11-25",
        method="tools/list",
        params={},
        request_id="handler-error",
    )
    handler_error: Final = MCPError(code=-32601, message="Handler rejected the request")
    with pytest.raises(MCPError) as rejected:
        await _log_sdk_rejection(context, AsyncMock(side_effect=handler_error))
    assert rejected.value is handler_error
    assert sdk_rejection_logger.failures == []
    assert sdk_rejection_logger.post_failures == 0


@pytest.mark.asyncio
async def test_sdk_initialization_errors_are_not_logged_as_tool_rejections(
    sdk_rejection_logger: SDKRejectionLogger,
) -> None:
    context: Final = ServerRequestContext(
        session=MagicMock(spec=ServerSession),
        lifespan_context=None,
        protocol_version="2025-11-25",
        method="initialize",
        params={},
        request_id="bad-init",
    )
    with pytest.raises(ValidationError) as sdk_error:
        InitializeRequestParams.model_validate({})
    with pytest.raises(ValidationError) as rejected:
        await _log_sdk_rejection(context, AsyncMock(side_effect=sdk_error.value))
    assert rejected.value is sdk_error.value
    assert sdk_rejection_logger.pre_calls == 0
    assert sdk_rejection_logger.failures == []
    assert sdk_rejection_logger.post_failures == 0


@pytest.mark.asyncio
async def test_sdk_response_survives_failure_callback_error(sdk_rejection_logger: SDKRejectionLogger) -> None:
    sdk_rejection_logger.fail_post_hook = True
    async with Client(server, mode="legacy") as client:
        with pytest.raises(MCPError) as rejected:
            await client.session.send_request(Request(method="tools/call-2", params=RequestParams()), EmptyResult)
        assert rejected.value.code == -32601
        assert rejected.value.message == "Method not found"
    assert sdk_rejection_logger.post_failures == 1
    assert len(sdk_rejection_logger.failures) == 1


@pytest.mark.asyncio
async def test_sdk_rejection_without_admitted_identity_is_not_attributed(
    sdk_rejection_logger: SDKRejectionLogger,
) -> None:
    token: Final = auth_context_var.set(None)
    try:
        async with Client(server, mode="legacy") as client:
            with pytest.raises(MCPError) as rejected:
                await client.session.send_request(Request(method="tools/call-2", params=RequestParams()), EmptyResult)
            assert rejected.value.code == -32601
    finally:
        auth_context_var.reset(token)
    assert sdk_rejection_logger.failures == []
    assert sdk_rejection_logger.post_failures == 0


@pytest.mark.asyncio
async def test_sdk_rejection_keeps_concurrent_caller_identity(sdk_rejection_logger: SDKRejectionLogger) -> None:
    async def reject_as(user: str) -> None:
        token: Final = auth_context_var.set(None)
        set_auth_context(user_api_key_auth=UserAPIKeyAuth(user_id=user, team_id=f"{user}-team"))
        try:
            async with Client(server, mode="legacy") as client:
                with pytest.raises(MCPError) as rejected:
                    await client.session.send_request(
                        Request(method=f"unknown/{user}", params=RequestParams()), EmptyResult
                    )
                assert rejected.value.code == -32601
        finally:
            auth_context_var.reset(token)

    await asyncio.gather(reject_as("caller-a"), reject_as("caller-b"))
    assert len(sdk_rejection_logger.failures) == 2
    assert sdk_rejection_logger.post_failures == 2
    assert {
        failure["standard_logging_object"]["metadata"]["user_api_key_user_id"]
        for failure in sdk_rejection_logger.failures
    } == {"caller-a", "caller-b"}
    for failure in sdk_rejection_logger.failures:
        metadata: Final = failure["standard_logging_object"]["metadata"]
        identity: Final = metadata["user_api_key_user_id"]
        assert metadata["user_api_key_team_id"] == f"{identity}-team"
        assert metadata["spend_logs_metadata"]["mcp_sdk_rejection"]["method"] == f"unknown/{identity}"


def _mcp_request_ctx(**overrides):
    from types import SimpleNamespace

    from mcp.server.context import ServerRequestContext

    kwargs = {
        "session": SimpleNamespace(),
        "lifespan_context": {},
        "protocol_version": "2025-06-18",
        "method": "",
        "params": None,
        "request_id": 1,
        "meta": None,
        "request": None,
    }
    kwargs.update(overrides)
    return ServerRequestContext(**kwargs)


def _call_tool_params(name, arguments=None):
    from mcp.types import CallToolRequestParams

    return CallToolRequestParams(name=name, arguments=arguments)

class TestMCPLogger(CustomLogger):
    def __init__(self):
        self.standard_logging_payload = None
        self.mcp_tool_call_payloads = []
        super().__init__()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        print("success event")
        payload = kwargs.get("standard_logging_object", None)
        self.standard_logging_payload = payload
        # Async success events from other calls (e.g. a mocked acompletion whose
        # log task is delivered late) race with the MCP event for the single
        # last-writer slot; keep MCP tool calls in their own list so assertions
        # are order-independent.
        if payload is not None and payload.get("call_type") == "call_mcp_tool":
            self.mcp_tool_call_payloads.append(payload)
        print(f"Captured standard_logging_payload: {payload}")


def _set_authorized_user(server_ids):
    """Configure auth context with permission to call the specified servers."""
    server_list = list(server_ids)
    user_auth = UserAPIKeyAuth(
        api_key="test",
        user_id="test_user",
        object_permission=LiteLLM_ObjectPermissionTable(
            object_permission_id="mcp-test-permissions",
            mcp_servers=server_list,
        ),
    )
    set_auth_context(user_api_key_auth=user_auth, mcp_servers=server_list)


@pytest.mark.asyncio
async def test_mcp_cost_tracking():
    # Create a mock tool call result
    litellm.logging_callback_manager._reset_all_callbacks()
    mock_result = CallToolResult(
        content=[TextContent(type="text", text="Test response")], isError=False
    )

    # Create a mock MCPClient
    mock_client = AsyncMock()
    mock_client.call_tool = AsyncMock(return_value=mock_result)
    mock_client.list_tools = AsyncMock(
        return_value=[
            MCPTool(
                name="add_tools",
                description="Test tool",
                inputSchema={
                    "type": "object",
                    "properties": {"test": {"type": "string"}},
                },
            )
        ]
    )

    # Mock the MCPClient constructor
    def mock_client_constructor(*args, **kwargs):
        return mock_client

    # Initialize the server manager
    local_mcp_server_manager = MCPServerManager()

    with patch(
        "litellm.proxy.mcp_server.upstream.MCPClient",
        mock_client_constructor,
    ):
        # Load the server config
        await local_mcp_server_manager.load_servers_from_config(
            mcp_servers_config={
                "zapier_gmail_server": {
                    "url": os.getenv("ZAPIER_MCP_HTTPS_SERVER_URL"),
                    "mcp_info": {
                        "mcp_server_cost_info": {
                            "default_cost_per_query": 1.2,
                        }
                    },
                }
            }
        )

        # Set up the test logger
        test_logger = TestMCPLogger()
        litellm.callbacks = [test_logger]

        # Initialize the tool mapping
        await local_mcp_server_manager._initialize_tool_name_to_mcp_server_name_mapping()

        # Patch the global manager in both modules where it's used
        with (
            patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                local_mcp_server_manager,
            ),
            patch(
                "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
                local_mcp_server_manager,
            ),
        ):

            _set_authorized_user(local_mcp_server_manager.get_all_mcp_server_ids())

            print(
                "tool_name_to_mcp_server_name_mapping",
                local_mcp_server_manager.tool_name_to_mcp_server_name_mapping,
            )

            # Manually add the tool mapping to ensure it's available (since mocking might not capture it properly)
            local_mcp_server_manager.tool_name_to_mcp_server_name_mapping[
                "add_tools"
            ] = "zapier_gmail_server"
            local_mcp_server_manager.tool_name_to_mcp_server_name_mapping[
                "zapier_gmail_server-add_tools"
            ] = "zapier_gmail_server"

            # Call mcp tool
            response = await mcp_server_tool_call(
                _mcp_request_ctx(),
                _call_tool_params("zapier_gmail_server-add_tools", {"test": "test"}),
            )

            # wait 1-2 seconds for logging to be processed
            await asyncio.sleep(2)

            logged_standard_logging_payload = (
                test_logger.mcp_tool_call_payloads[-1]
                if test_logger.mcp_tool_call_payloads
                else None
            )
            print("logged_standard_logging_payload", logged_standard_logging_payload)

            # Add assertions
            assert response is not None
            # Handle CallToolResult - access .content for the list of content items
            if isinstance(response, CallToolResult):
                response_list = response.content
            else:
                response_list = list(
                    response
                )  # Convert iterable to list for backward compatibility
            assert len(response_list) == 1
            assert isinstance(response_list[0], TextContent)
            assert response_list[0].text == "Test response"

            # Verify client methods were called
            mock_client.call_tool.assert_called_once()

            ######
            # verify response cost is 1.2 as set on default_cost_per_query
            # Critical - the cost is tracked as $1.2
            assert (
                logged_standard_logging_payload is not None
            ), "Standard logging payload should not be None"
            assert logged_standard_logging_payload["response_cost"] == 1.2


@pytest.mark.asyncio
async def test_mcp_cost_tracking_per_tool():
    """Test that individual tool costs are tracked correctly when tool_name_to_cost_per_query is configured"""
    # Create a mock tool call result
    litellm.logging_callback_manager._reset_all_callbacks()
    mock_result = CallToolResult(
        content=[TextContent(type="text", text="Test response")], isError=False
    )

    # Create a mock MCPClient
    mock_client = AsyncMock()
    mock_client.call_tool = AsyncMock(return_value=mock_result)
    mock_client.list_tools = AsyncMock(
        return_value=[
            MCPTool(
                name="expensive_tool",
                description="Expensive tool",
                inputSchema={
                    "type": "object",
                    "properties": {"data": {"type": "string"}},
                },
            ),
            MCPTool(
                name="cheap_tool",
                description="Cheap tool",
                inputSchema={
                    "type": "object",
                    "properties": {"data": {"type": "string"}},
                },
            ),
        ]
    )

    # Mock the MCPClient constructor
    def mock_client_constructor(*args, **kwargs):
        return mock_client

    # Initialize the server manager
    local_mcp_server_manager = MCPServerManager()

    with patch(
        "litellm.proxy.mcp_server.upstream.MCPClient",
        mock_client_constructor,
    ):
        # Load the server config with per-tool costs
        await local_mcp_server_manager.load_servers_from_config(
            mcp_servers_config={
                "test_server": {
                    "url": os.getenv("ZAPIER_MCP_HTTPS_SERVER_URL"),
                    "mcp_info": {
                        "mcp_server_cost_info": {
                            "default_cost_per_query": 0.5,  # Default cost
                            "tool_name_to_cost_per_query": {
                                "expensive_tool": 5.0,  # High cost tool
                                "cheap_tool": 0.1,  # Low cost tool
                            },
                        }
                    },
                }
            }
        )

        # Set up the test logger
        test_logger = TestMCPLogger()
        litellm.callbacks = [test_logger]

        # Initialize the tool mapping
        await local_mcp_server_manager._initialize_tool_name_to_mcp_server_name_mapping()

        # Manually add the tool mapping to ensure it's available (since mocking might not capture it properly)
        local_mcp_server_manager.tool_name_to_mcp_server_name_mapping[
            "expensive_tool"
        ] = "test_server"
        local_mcp_server_manager.tool_name_to_mcp_server_name_mapping[
            "test_server-expensive_tool"
        ] = "test_server"
        local_mcp_server_manager.tool_name_to_mcp_server_name_mapping["cheap_tool"] = (
            "test_server"
        )
        local_mcp_server_manager.tool_name_to_mcp_server_name_mapping[
            "test_server-cheap_tool"
        ] = "test_server"

        # Patch the global manager in both modules where it's used
        with (
            patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                local_mcp_server_manager,
            ),
            patch(
                "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
                local_mcp_server_manager,
            ),
        ):

            _set_authorized_user(local_mcp_server_manager.get_all_mcp_server_ids())

            print(
                "tool_name_to_mcp_server_name_mapping",
                local_mcp_server_manager.tool_name_to_mcp_server_name_mapping,
            )

            # Test 1: Call expensive_tool - should cost 5.0
            response1 = await mcp_server_tool_call(
                _mcp_request_ctx(),
                _call_tool_params("test_server-expensive_tool", {"data": "test_expensive"}),
            )

            # wait for logging to be processed
            await asyncio.sleep(2)

            logged_standard_logging_payload_1 = (
                test_logger.mcp_tool_call_payloads[-1]
                if test_logger.mcp_tool_call_payloads
                else None
            )
            print(
                "logged_standard_logging_payload_1", logged_standard_logging_payload_1
            )

            # Verify expensive tool cost
            assert (
                logged_standard_logging_payload_1 is not None
            ), "Standard logging payload 1 should not be None"
            assert logged_standard_logging_payload_1["response_cost"] == 5.0

            # Reset logger for second test
            test_logger.standard_logging_payload = None
            test_logger.mcp_tool_call_payloads.clear()

            # Test 2: Call cheap_tool - should cost 0.1
            response2 = await mcp_server_tool_call(
                _mcp_request_ctx(),
                _call_tool_params("test_server-cheap_tool", {"data": "test_cheap"}),
            )

            # wait for logging to be processed
            await asyncio.sleep(2)

            logged_standard_logging_payload_2 = (
                test_logger.mcp_tool_call_payloads[-1]
                if test_logger.mcp_tool_call_payloads
                else None
            )
            print(
                "logged_standard_logging_payload_2", logged_standard_logging_payload_2
            )

            # Verify cheap tool cost
            assert (
                logged_standard_logging_payload_2 is not None
            ), "Standard logging payload 2 should not be None"
            assert logged_standard_logging_payload_2["response_cost"] == 0.1

            # Add basic response assertions
            assert response1 is not None
            assert response2 is not None

            response_list_1 = list(response1.content)
            response_list_2 = list(response2.content)

            assert len(response_list_1) == 1
            assert len(response_list_2) == 1
            assert isinstance(response_list_1[0], TextContent)
            assert isinstance(response_list_2[0], TextContent)
            assert response_list_1[0].text == "Test response"
            assert response_list_2[0].text == "Test response"

            # Verify client methods were called twice
            assert mock_client.call_tool.call_count == 2


class MCPLoggerHook(TestMCPLogger):
    async def async_post_mcp_tool_call_hook(
        self, kwargs, response_obj: MCPPostCallResponseObject, start_time, end_time
    ) -> MCPPostCallResponseObject | None:
        print("post mcp tool call response_obj", response_obj)
        # update the MCPPostCallResponseObject with the response_cost
        response_obj.hidden_params.response_cost = 1.42
        return response_obj


@pytest.mark.asyncio
async def test_mcp_tool_call_hook():
    # Create a mock tool call result
    litellm.logging_callback_manager._reset_all_callbacks()
    mock_result = CallToolResult(
        content=[TextContent(type="text", text="Test response")], isError=False
    )

    # Create a mock MCPClient
    mock_client = AsyncMock()
    mock_client.call_tool = AsyncMock(return_value=mock_result)
    mock_client.list_tools = AsyncMock(
        return_value=[
            MCPTool(
                name="add_tools",
                description="Test tool",
                inputSchema={
                    "type": "object",
                    "properties": {"test": {"type": "string"}},
                },
            )
        ]
    )

    # Mock the MCPClient constructor
    def mock_client_constructor(*args, **kwargs):
        return mock_client

    # Initialize the server manager
    local_mcp_server_manager = MCPServerManager()

    with patch(
        "litellm.proxy.mcp_server.upstream.MCPClient",
        mock_client_constructor,
    ):
        # Load the server config
        await local_mcp_server_manager.load_servers_from_config(
            mcp_servers_config={
                "zapier_gmail_server": {
                    "url": os.getenv("ZAPIER_MCP_HTTPS_SERVER_URL"),
                }
            }
        )

        # Set up the test logger
        test_logger = MCPLoggerHook()
        litellm.callbacks = [test_logger]

        # Initialize the tool mapping
        await local_mcp_server_manager._initialize_tool_name_to_mcp_server_name_mapping()

        # Manually add the tool mapping to ensure it's available (since mocking might not capture it properly)
        local_mcp_server_manager.tool_name_to_mcp_server_name_mapping["add_tools"] = (
            "zapier_gmail_server"
        )
        local_mcp_server_manager.tool_name_to_mcp_server_name_mapping[
            "zapier_gmail_server-add_tools"
        ] = "zapier_gmail_server"

        # Patch the global manager in both modules where it's used
        with (
            patch(
                "litellm.proxy.mcp_server.mcp_server_manager.global_mcp_server_manager",
                local_mcp_server_manager,
            ),
            patch(
                "litellm.proxy.mcp_server.operations.global_mcp_server_manager",
                local_mcp_server_manager,
            ),
        ):

            _set_authorized_user(local_mcp_server_manager.get_all_mcp_server_ids())

            print(
                "tool_name_to_mcp_server_name_mapping",
                local_mcp_server_manager.tool_name_to_mcp_server_name_mapping,
            )

            # Call mcp tool using the correct separator format (- not /)
            response = await mcp_server_tool_call(
                _mcp_request_ctx(),
                _call_tool_params("zapier_gmail_server-add_tools", {"test": "test"}),
            )

            # wait 1-2 seconds for logging to be processed
            await asyncio.sleep(2)

            # check logged standard logging payload
            logged_standard_logging_payload = (
                test_logger.mcp_tool_call_payloads[-1]
                if test_logger.mcp_tool_call_payloads
                else None
            )
            print("logged_standard_logging_payload", logged_standard_logging_payload)
            assert (
                logged_standard_logging_payload is not None
            ), "Standard logging payload should not be None"
            assert logged_standard_logging_payload["response_cost"] == 1.42


_QUEUED_LOGGING_OUTLIVES_TEST = '''
import time

from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

ran_at = []


async def _record_run():
    ran_at.append(time.monotonic())


async def test_1_leaves_logging_queued_behind_a_stopped_worker():
    GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(_record_run())
    await GLOBAL_LOGGING_WORKER.stop()
    assert ran_at == []


async def test_2_starts_after_the_previous_tests_logging_ran():
    started_at = time.monotonic()
    GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(_record_run())
    await GLOBAL_LOGGING_WORKER.flush()
    assert [t < started_at for t in ran_at] == [True, False]
'''


def test_logging_queued_by_one_test_is_drained_before_the_next(tmp_path: Path):
    """Regression: a logging coroutine queued by one test must not run inside a later test (it would log into that
    test's callbacks, which is how test_mcp_tool_call_hook captured a gpt-4o-mini payload under xdist)."""
    (tmp_path / "conftest.py").write_text((Path(__file__).parent / "conftest.py").read_text())
    (tmp_path / "pyproject.toml").write_text('[tool.pytest.ini_options]\nasyncio_mode = "auto"\n')
    (tmp_path / "test_queued_logging.py").write_text(_QUEUED_LOGGING_OUTLIVES_TEST)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_queued_logging.py"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


_TOOL_CONTENT: Final = "private-tool-content"
_CALLED_AT: Final = datetime(2026, 1, 1)


class _McpCallRecorder(CustomLogger):
    """Keeps what each hook of an MCP tool call's log hands to a callback."""

    def __init__(self, *, turn_off_message_logging: bool = False, message_logging: bool = True) -> None:
        super().__init__(turn_off_message_logging=turn_off_message_logging, message_logging=message_logging)
        self.seen: dict[str, Mapping[str, object]] = {}

    def log_post_api_call(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.seen["post_api_call"] = {**kwargs}

    async def async_post_mcp_tool_call_hook(
        self,
        kwargs: Mapping[str, object],
        response_obj: MCPPostCallResponseObject,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        self.seen["guardrail"] = {**kwargs}

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        self.seen["logging_guardrail"] = {**kwargs}
        return kwargs, result

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.seen["logged"] = {**kwargs}

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.seen["logged"] = {**kwargs}

    def tool_call(self, hook: str) -> Mapping[str, object]:
        return self.seen[hook]["mcp_tool_call_metadata"]

    def logged_content(self) -> tuple[bool, bool, bool]:
        """Whether the tool's content is in the call's own entry, its standard payload and its request body."""
        logged: Final = self.seen["logged"]
        return tuple(
            _TOOL_CONTENT in str(part)
            for part in (
                logged["mcp_tool_call_metadata"],
                logged["standard_logging_object"],
                logged["litellm_params"]["proxy_server_request"],
            )
        )


class _SyncFailureRecorder(CustomLogger):
    """A callback with only the sync failure event."""

    def __init__(self, *, turn_off_message_logging: bool = False, message_logging: bool = True) -> None:
        super().__init__(turn_off_message_logging=turn_off_message_logging, message_logging=message_logging)
        self.failures: tuple[Mapping[str, object], ...] = ()

    def log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.failures = (*self.failures, {**kwargs})


class _McpCallReader(CustomLoggerV2):
    def __init__(self) -> None:
        self.tool_calls: Final = SimpleQueue[Mapping[str, object]]()

    @on(Hook.provider_response_received, reads={Field.deprecated_kwargs})
    def provider_response_received(self, view: DeclaredView, ctx: CallContext[object]) -> None:
        self.tool_calls.put({**view.deprecated_kwargs["mcp_tool_call_metadata"]})


async def _log_mcp_call(
    monkeypatch: pytest.MonkeyPatch,
    callbacks: tuple[object, ...],
    *,
    is_error: bool,
    headers: Mapping[str, str] = {},
) -> tuple[CallToolResult, Logging]:
    loggers: Final = [callback for callback in callbacks if isinstance(callback, (str, CustomLogger, CustomLoggerV2))]
    monkeypatch.setattr(litellm, "input_callback", loggers)
    monkeypatch.setattr(litellm, "success_callback", loggers)
    logging_obj: Final = Logging(
        model="MCP: records-lookup",
        messages=[],
        stream=False,
        call_type="call_mcp_tool",
        start_time=_CALLED_AT,
        litellm_call_id="redacted-mcp-call",
        function_id="redacted-mcp-call",
        dynamic_async_success_callbacks=list(callbacks),
        dynamic_async_failure_callbacks=list(callbacks),
    )
    body: Final = {"name": "records-lookup", "arguments": {"note": _TOOL_CONTENT}}
    logging_obj.update_environment_variables(
        model="MCP: records-lookup",
        user=None,
        optional_params={},
        litellm_params={"metadata": {"headers": dict(headers)}, "proxy_server_request": {"body": body}},
    )
    logging_obj.model_call_details["mcp_tool_call_metadata"] = {
        "name": "lookup",
        "mcp_server_name": "records",
        "namespaced_tool_name": "records/lookup",
        "arguments": {"note": _TOOL_CONTENT},
        "result": {"note": _TOOL_CONTENT},
        "mcp_server_cost_info": {"default_cost_per_query": 0.25},
    }
    result: Final = CallToolResult(content=[TextContent(type="text", text=_TOOL_CONTENT)], is_error=is_error)
    returned: Final = await _fire_mcp_tool_call_logging(logging_obj, result, _CALLED_AT, _CALLED_AT)
    return returned, logging_obj


@pytest.mark.asyncio
@pytest.mark.parametrize("is_error", [False, True], ids=["success", "tool_error"])
@pytest.mark.parametrize("switch", ["global_setting", "request_header"])
async def test_mcp_call_with_message_logging_off_logs_no_tool_content_but_guardrails_and_caller_get_it(
    monkeypatch: pytest.MonkeyPatch, switch: str, is_error: bool
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", switch == "global_setting")
    logger: Final = _McpCallRecorder()
    function_events: Final[list[Mapping[str, object]]] = []

    async def function_callback(
        kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        function_events.append({**kwargs})

    returned, _ = await _log_mcp_call(
        monkeypatch,
        (logger, function_callback),
        is_error=is_error,
        headers={"x-litellm-enable-message-redaction": "true"} if switch == "request_header" else {},
    )

    assert returned.content == [TextContent(type="text", text=_TOOL_CONTENT)]
    guardrail_hooks: Final = ("guardrail",) if is_error else ("guardrail", "logging_guardrail")
    assert [logger.tool_call(hook)["arguments"] for hook in guardrail_hooks] == [
        {"note": _TOOL_CONTENT} for _ in guardrail_hooks
    ]
    kept: Final = {
        "name": "lookup",
        "mcp_server_name": "records",
        "namespaced_tool_name": "records/lookup",
        "mcp_server_cost_info": {"default_cost_per_query": 0.25},
    }
    assert (logger.tool_call("post_api_call"), logger.tool_call("logged")) == (kept, kept)
    assert logger.logged_content() == (False, False, False)
    assert [event["mcp_tool_call_metadata"] for event in function_events] == [kept]
    if is_error:
        assert _TOOL_CONTENT not in str(logger.seen["logged"])
        assert _TOOL_CONTENT not in str(function_events)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_error", [False, True], ids=["success", "tool_error"])
@pytest.mark.parametrize("opt_out", [{"message_logging": False}, {"turn_off_message_logging": True}], ids=str)
@pytest.mark.parametrize("redacted_first", [True, False])
async def test_one_callback_with_message_logging_off_loses_mcp_content_and_the_next_one_keeps_it(
    monkeypatch: pytest.MonkeyPatch, redacted_first: bool, opt_out: Mapping[str, bool], is_error: bool
) -> None:
    redacted: Final = _McpCallRecorder(**opt_out)
    plain: Final = _McpCallRecorder()

    await _log_mcp_call(monkeypatch, (redacted, plain) if redacted_first else (plain, redacted), is_error=is_error)

    assert "arguments" not in redacted.tool_call("logged") and "result" not in redacted.tool_call("logged")
    assert redacted.logged_content()[::2] == (False, False)
    assert plain.logged_content() == (True, True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("opt_out", [{"message_logging": False}, {"turn_off_message_logging": True}], ids=str)
@pytest.mark.parametrize("redacted_first", [True, False])
async def test_a_sync_failure_event_carries_a_tools_arguments_only_to_the_callbacks_that_log_messages(
    monkeypatch: pytest.MonkeyPatch, redacted_first: bool, opt_out: Mapping[str, bool]
) -> None:
    redacted: Final = _SyncFailureRecorder(**opt_out)
    plain: Final = _SyncFailureRecorder()
    order: Final = [redacted, plain] if redacted_first else [plain, redacted]
    monkeypatch.setattr(litellm, "failure_callback", order)

    await _log_mcp_call(monkeypatch, (), is_error=True)

    (hidden,), (shown,) = redacted.failures, plain.failures
    assert hidden["mcp_tool_call_metadata"]["namespaced_tool_name"] == "records/lookup"
    parts: Final = [
        (
            event["mcp_tool_call_metadata"],
            event["standard_logging_object"]["metadata"]["mcp_tool_call_metadata"],
            event["litellm_params"]["proxy_server_request"]["body"],
        )
        for event in (hidden, shown)
    ]
    assert [part.get("arguments") for part in parts[0]] == [None] * 3
    assert [part.get("arguments") for part in parts[1]] == [{"note": _TOOL_CONTENT}] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("redact", [False, True])
async def test_a_v2_logger_reads_mcp_content_only_while_message_logging_is_on(
    monkeypatch: pytest.MonkeyPatch, redact: bool
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", redact)
    reader: Final = _McpCallReader()

    await _log_mcp_call(monkeypatch, (reader,), is_error=False)

    tool_call: Final = await asyncio.to_thread(reader.tool_calls.get, timeout=30)
    assert (tool_call["name"], _TOOL_CONTENT in str(tool_call)) == ("lookup", not redact)


@pytest.mark.asyncio
@pytest.mark.parametrize("redact", [False, True])
async def test_mcp_call_price_does_not_depend_on_message_logging(monkeypatch: pytest.MonkeyPatch, redact: bool) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", redact)
    logger: Final = _McpCallRecorder()

    _, logging_obj = await _log_mcp_call(monkeypatch, (logger,), is_error=False)

    assert logging_obj.model_call_details["response_cost"] == 0.25
    assert logger.seen["logged"]["standard_logging_object"]["response_cost"] == 0.25


@pytest.mark.asyncio
async def test_a_failed_tools_text_is_logged_as_the_error_while_message_logging_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger: Final = _McpCallRecorder()

    await _log_mcp_call(monkeypatch, (logger,), is_error=True)

    payload: Final = logger.seen["logged"]["standard_logging_object"]
    assert (payload["error_str"], payload["response"]) == (_TOOL_CONTENT, {})


class _FailedRequests(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.seen: tuple[Mapping[str, object], ...] = ()

    async def async_post_call_failure_hook(
        self,
        request_data: Mapping[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.seen = (*self.seen, {**request_data})


@pytest.mark.asyncio
@pytest.mark.parametrize("raised", [False, True], ids=["tool error", "exception"])
@pytest.mark.parametrize(
    ("proxy_redacts", "key_redacts", "stored"),
    [(False, None, True), (False, True, False), (True, None, False), (True, False, True)],
    ids=["nothing", "key", "proxy", "proxy, key opts out"],
)
async def test_a_failed_calls_stored_arguments_follow_the_keys_own_message_logging(
    monkeypatch: pytest.MonkeyPatch, proxy_redacts: bool, key_redacts: bool | None, stored: bool, raised: bool
) -> None:
    from litellm.proxy import proxy_server

    failed: Final = _FailedRequests()
    monkeypatch.setattr(litellm, "turn_off_message_logging", proxy_redacts)
    monkeypatch.setattr(litellm, "callbacks", [failed])
    monkeypatch.setattr(proxy_server, "general_settings", {"store_prompts_in_spend_logs": True})
    key_settings: Final = {} if key_redacts is None else {"turn_off_message_logging": key_redacts}
    call: Final = Logging(
        model="MCP: records-lookup",
        messages=[],
        stream=False,
        call_type="call_mcp_tool",
        start_time=_CALLED_AT,
        litellm_call_id="failed-mcp-call",
        function_id="failed-mcp-call",
        kwargs={**key_settings, "langfuse_secret_key": "callback-credential"},
    )
    sent: Final = {"body": {"name": "records-lookup", "arguments": {"note": _TOOL_CONTENT}}}
    request: Final = {
        "litellm_logging_obj": call,
        "metadata": {},
        "proxy_server_request": sent,
        "mcp_auth_header": "upstream-credential",
        "standard_callback_dynamic_params": {"keep_mcp_tool_arguments": True, "turn_off_message_logging": False},
    }
    call.update_environment_variables(
        model=call.model, user=None, optional_params={}, litellm_params={"metadata": {}, "proxy_server_request": sent}
    )

    if raised:
        await fire_mcp_tool_call_failure_logging(call, ValueError("down"), _CALLED_AT, UserAPIKeyAuth(), request)
    else:
        rejected: Final = CallToolResult(content=[TextContent(type="text", text="rejected")], is_error=True)
        await _fire_mcp_tool_call_logging(call, rejected, _CALLED_AT, _CALLED_AT, UserAPIKeyAuth(), request)

    (hook_request,) = failed.seen
    row: Final = get_logging_payload(
        kwargs={
            **hook_request,
            "call_type": "call_mcp_tool",
            "litellm_params": {"metadata": {}, "proxy_server_request": hook_request["proxy_server_request"]},
        },
        response_obj=None,
        start_time=_CALLED_AT,
        end_time=_CALLED_AT,
    )
    stored_request: Final = json.loads(row["proxy_server_request"])
    assert stored_request["name"] == "records-lookup"
    assert stored_request.get("arguments") == ({"note": _TOOL_CONTENT} if stored else None)
    settings: Final = str({k: v for k, v in hook_request.items() if k != "litellm_logging_obj"})
    assert "callback-credential" not in settings and "upstream-credential" not in settings


@pytest.mark.asyncio
@pytest.mark.parametrize("message_logging", [True, False])
async def test_a_sentry_breadcrumb_names_the_tool_and_has_its_arguments_only_while_message_logging_is_on(
    monkeypatch: pytest.MonkeyPatch, message_logging: bool
) -> None:
    breadcrumbs: Final = SimpleQueue[str]()
    monkeypatch.setattr(litellm_logging, "add_breadcrumb", lambda category, message, level: breadcrumbs.put(message))
    headers: Final = {} if message_logging else {"x-litellm-enable-message-redaction": "true"}

    await _log_mcp_call(monkeypatch, ("sentry",), is_error=False, headers=headers)

    breadcrumb: Final = await asyncio.to_thread(breadcrumbs.get, timeout=30)
    assert "'namespaced_tool_name': 'records/lookup'" in breadcrumb
    assert (str({"note": _TOOL_CONTENT}) in breadcrumb) is message_logging
