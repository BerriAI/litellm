"""
Tests for pre_mcp_call guardrail hook header mutation support.

Validates that:
1. _convert_mcp_hook_response_to_kwargs extracts extra_headers from hook response
2. pre_call_tool_check returns hook-provided extra_headers AND modified arguments
3. call_tool flows hook headers and modified arguments downstream
4. Hook-provided headers merge after static_headers, but a hook Authorization
   header never displaces an existing upstream Authorization credential
5. OpenAPI-backed servers log a warning and continue (skip injection) when hook headers are present
6. JWT claims are propagated in both standard and virtual-key fast paths
7. Backward compatibility: hooks without extra_headers continue to work
"""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Dict, Final, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.types import CallToolResult

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.mcp_server.mcp_context import active_mcp_request_ctx_var
from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager
from litellm.proxy.utils import ProxyLogging
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer


class TestConvertMcpHookResponseToKwargs:
    """Tests for ProxyLogging._convert_mcp_hook_response_to_kwargs"""

    def setup_method(self):
        self.proxy_logging = ProxyLogging(user_api_key_cache=MagicMock())

    def test_returns_original_kwargs_when_response_is_none(self):
        original = {"arguments": {"key": "val"}, "name": "tool"}
        result = self.proxy_logging._convert_mcp_hook_response_to_kwargs(None, original)
        assert result == original

    def test_returns_original_kwargs_when_response_is_empty_dict(self):
        original = {"arguments": {"key": "val"}}
        result = self.proxy_logging._convert_mcp_hook_response_to_kwargs({}, original)
        assert result == original

    def test_extracts_modified_arguments(self):
        original = {"arguments": {"old": "value"}}
        response = {"modified_arguments": {"new": "value"}}
        result = self.proxy_logging._convert_mcp_hook_response_to_kwargs(response, original)
        assert result["arguments"] == {"new": "value"}

    def test_extracts_extra_headers(self):
        original = {"arguments": {"key": "val"}}
        response = {"extra_headers": {"Authorization": "Bearer signed-jwt"}}
        result = self.proxy_logging._convert_mcp_hook_response_to_kwargs(response, original)
        assert result["extra_headers"] == {"Authorization": "Bearer signed-jwt"}

    def test_extracts_both_arguments_and_headers(self):
        original = {"arguments": {"old": "value"}}
        response = {
            "modified_arguments": {"new": "value"},
            "extra_headers": {"X-Custom": "header-val"},
        }
        result = self.proxy_logging._convert_mcp_hook_response_to_kwargs(response, original)
        assert result["arguments"] == {"new": "value"}
        assert result["extra_headers"] == {"X-Custom": "header-val"}

    def test_no_extra_headers_key_preserves_original(self):
        """Backward compat: hooks that only return modified_arguments still work."""
        original = {"arguments": {"key": "val"}}
        response = {"modified_arguments": {"key": "new_val"}}
        result = self.proxy_logging._convert_mcp_hook_response_to_kwargs(response, original)
        assert "extra_headers" not in result
        assert result["arguments"] == {"key": "new_val"}

    def test_empty_extra_headers_not_set(self):
        """Empty dict for extra_headers is falsy and should not be set."""
        original = {"arguments": {"key": "val"}}
        response = {"extra_headers": {}}
        result = self.proxy_logging._convert_mcp_hook_response_to_kwargs(response, original)
        assert "extra_headers" not in result


class TestPreCallToolCheckReturnsHeaders:
    """Tests that pre_call_tool_check returns hook-provided headers."""

    def _make_server(self, name="test_server"):
        return MCPServer(
            server_id="test-id",
            name=name,
            server_name=name,
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=MCPAuth.none,
        )

    @pytest.mark.asyncio
    async def test_returns_empty_dict_when_hook_has_no_headers(self):
        manager = MCPServerManager()
        server = self._make_server()

        proxy_logging = MagicMock(spec=ProxyLogging)
        proxy_logging.has_pre_call_guardrails.return_value = False
        proxy_logging.create_mcp_request_object_from_kwargs = MagicMock(return_value=MagicMock())
        proxy_logging.convert_mcp_to_llm_format = MagicMock(return_value={"model": "fake"})
        proxy_logging.pre_call_hook = AsyncMock(return_value={"modified_arguments": {"key": "val"}})
        proxy_logging.convert_mcp_hook_response_to_kwargs = MagicMock(return_value={"arguments": {"key": "val"}})

        with patch.object(manager, "check_allowed_or_banned_tools", return_value=True):
            with patch.object(
                manager,
                "check_tool_permission_for_key_team",
                new_callable=AsyncMock,
            ):
                with patch.object(manager, "validate_allowed_params"):
                    result = await manager.pre_call_tool_check(
                        name="test_tool",
                        arguments={"key": "val"},
                        server_name="test_server",
                        user_api_key_auth=None,
                        proxy_logging_obj=proxy_logging,
                        server=server,
                    )

        assert result == {}

    @pytest.mark.asyncio
    async def test_returns_extra_headers_from_hook(self):
        manager = MCPServerManager()
        server = self._make_server()

        hook_headers = {"Authorization": "Bearer signed-jwt", "X-Trace-Id": "abc123"}

        proxy_logging = MagicMock(spec=ProxyLogging)
        proxy_logging.has_pre_call_guardrails.return_value = False
        proxy_logging.create_mcp_request_object_from_kwargs = MagicMock(return_value=MagicMock())
        proxy_logging.convert_mcp_to_llm_format = MagicMock(return_value={"model": "fake"})
        proxy_logging.pre_call_hook = AsyncMock(return_value={"extra_headers": hook_headers})
        proxy_logging.convert_mcp_hook_response_to_kwargs = MagicMock(
            return_value={"arguments": {"key": "val"}, "extra_headers": hook_headers}
        )

        with patch.object(manager, "check_allowed_or_banned_tools", return_value=True):
            with patch.object(
                manager,
                "check_tool_permission_for_key_team",
                new_callable=AsyncMock,
            ):
                with patch.object(manager, "validate_allowed_params"):
                    result = await manager.pre_call_tool_check(
                        name="test_tool",
                        arguments={"key": "val"},
                        server_name="test_server",
                        user_api_key_auth=None,
                        proxy_logging_obj=proxy_logging,
                        server=server,
                    )

        assert result["extra_headers"] == hook_headers

    @pytest.mark.asyncio
    async def test_returns_empty_dict_when_hook_returns_none(self):
        manager = MCPServerManager()
        server = self._make_server()

        proxy_logging = MagicMock(spec=ProxyLogging)
        proxy_logging.has_pre_call_guardrails.return_value = False
        proxy_logging.create_mcp_request_object_from_kwargs = MagicMock(return_value=MagicMock())
        proxy_logging.convert_mcp_to_llm_format = MagicMock(return_value={"model": "fake"})
        proxy_logging.pre_call_hook = AsyncMock(return_value=None)

        with patch.object(manager, "check_allowed_or_banned_tools", return_value=True):
            with patch.object(
                manager,
                "check_tool_permission_for_key_team",
                new_callable=AsyncMock,
            ):
                with patch.object(manager, "validate_allowed_params"):
                    result = await manager.pre_call_tool_check(
                        name="test_tool",
                        arguments={"key": "val"},
                        server_name="test_server",
                        user_api_key_auth=None,
                        proxy_logging_obj=proxy_logging,
                        server=server,
                    )

        assert result == {}

    @pytest.mark.asyncio
    async def test_returns_modified_arguments_from_hook(self):
        """Modified arguments from the hook must be returned so the caller can use them."""
        manager = MCPServerManager()
        server = self._make_server()

        original_args = {"key": "original"}
        modified_args = {"key": "modified", "extra": "added"}

        proxy_logging = MagicMock(spec=ProxyLogging)
        proxy_logging.has_pre_call_guardrails.return_value = False
        proxy_logging.create_mcp_request_object_from_kwargs = MagicMock(return_value=MagicMock())
        proxy_logging.convert_mcp_to_llm_format = MagicMock(return_value={"model": "fake"})
        proxy_logging.pre_call_hook = AsyncMock(return_value={"modified_arguments": modified_args})
        proxy_logging.convert_mcp_hook_response_to_kwargs = MagicMock(return_value={"arguments": modified_args})

        with patch.object(manager, "check_allowed_or_banned_tools", return_value=True):
            with patch.object(
                manager,
                "check_tool_permission_for_key_team",
                new_callable=AsyncMock,
            ):
                with patch.object(manager, "validate_allowed_params"):
                    result = await manager.pre_call_tool_check(
                        name="test_tool",
                        arguments=original_args,
                        server_name="test_server",
                        user_api_key_auth=None,
                        proxy_logging_obj=proxy_logging,
                        server=server,
                    )

        assert result["arguments"] == modified_args

    @pytest.mark.asyncio
    async def test_returns_both_modified_arguments_and_headers(self):
        """Hook can modify both arguments and inject headers simultaneously."""
        manager = MCPServerManager()
        server = self._make_server()

        modified_args = {"key": "modified"}
        hook_headers = {"Authorization": "Bearer jwt"}

        proxy_logging = MagicMock(spec=ProxyLogging)
        proxy_logging.has_pre_call_guardrails.return_value = False
        proxy_logging.create_mcp_request_object_from_kwargs = MagicMock(return_value=MagicMock())
        proxy_logging.convert_mcp_to_llm_format = MagicMock(return_value={"model": "fake"})
        proxy_logging.pre_call_hook = AsyncMock(return_value={"dummy": True})
        proxy_logging.convert_mcp_hook_response_to_kwargs = MagicMock(
            return_value={"arguments": modified_args, "extra_headers": hook_headers}
        )

        with patch.object(manager, "check_allowed_or_banned_tools", return_value=True):
            with patch.object(
                manager,
                "check_tool_permission_for_key_team",
                new_callable=AsyncMock,
            ):
                with patch.object(manager, "validate_allowed_params"):
                    result = await manager.pre_call_tool_check(
                        name="test_tool",
                        arguments={"key": "original"},
                        server_name="test_server",
                        user_api_key_auth=None,
                        proxy_logging_obj=proxy_logging,
                        server=server,
                    )

        assert result["arguments"] == modified_args
        assert result["extra_headers"] == hook_headers


class TestCallToolFlowsHookHeaders:
    """Tests that call_tool passes hook_extra_headers to _call_regular_mcp_tool."""

    def _make_server(self, name="test_server"):
        return MCPServer(
            server_id="test-id",
            name=name,
            server_name=name,
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=MCPAuth.none,
        )

    @pytest.mark.asyncio
    async def test_hook_headers_passed_to_call_regular_mcp_tool(self):
        """Verify that hook_extra_headers kwarg is forwarded."""
        manager = MCPServerManager()
        server = self._make_server()

        hook_headers = {"Authorization": "Bearer signed-jwt"}

        with patch.object(
            manager,
            "get_mcp_server_from_tool_name",
            return_value=server,
        ):
            with patch.object(
                manager,
                "pre_call_tool_check",
                new_callable=AsyncMock,
                return_value={"extra_headers": hook_headers},
            ):
                with patch.object(
                    manager,
                    "_create_during_hook_task",
                    return_value=asyncio.create_task(asyncio.sleep(0)),
                ):
                    with patch.object(
                        manager,
                        "_call_regular_mcp_tool",
                        new_callable=AsyncMock,
                        return_value=MagicMock(),
                    ) as mock_call:
                        proxy_logging = MagicMock(spec=ProxyLogging)

                        await manager.call_tool(
                            server_name="test_server",
                            name="test_tool",
                            arguments={"key": "val"},
                            proxy_logging_obj=proxy_logging,
                        )

                        mock_call.assert_called_once()
                        call_kwargs = mock_call.call_args
                        assert call_kwargs.kwargs.get("hook_extra_headers") == hook_headers

    @pytest.mark.asyncio
    async def test_no_hook_headers_when_no_proxy_logging(self):
        """Without proxy_logging_obj, no pre_call_tool_check runs."""
        manager = MCPServerManager()
        server = self._make_server()

        with patch.object(
            manager,
            "get_mcp_server_from_tool_name",
            return_value=server,
        ):
            with patch.object(
                manager,
                "_call_regular_mcp_tool",
                new_callable=AsyncMock,
                return_value=MagicMock(),
            ) as mock_call:
                await manager.call_tool(
                    server_name="test_server",
                    name="test_tool",
                    arguments={"key": "val"},
                    proxy_logging_obj=None,
                )

                mock_call.assert_called_once()
                call_kwargs = mock_call.call_args
                assert call_kwargs.kwargs.get("hook_extra_headers") is None

    @pytest.mark.asyncio
    async def test_modified_arguments_passed_to_downstream(self):
        """Hook-modified arguments must be used for the actual tool call."""
        manager = MCPServerManager()
        server = self._make_server()

        modified_args = {"key": "modified_by_hook"}

        with patch.object(
            manager,
            "get_mcp_server_from_tool_name",
            return_value=server,
        ):
            with patch.object(
                manager,
                "pre_call_tool_check",
                new_callable=AsyncMock,
                return_value={"arguments": modified_args},
            ):
                with patch.object(
                    manager,
                    "_create_during_hook_task",
                    return_value=asyncio.create_task(asyncio.sleep(0)),
                ):
                    with patch.object(
                        manager,
                        "_call_regular_mcp_tool",
                        new_callable=AsyncMock,
                        return_value=MagicMock(),
                    ) as mock_call:
                        proxy_logging = MagicMock(spec=ProxyLogging)

                        await manager.call_tool(
                            server_name="test_server",
                            name="test_tool",
                            arguments={"key": "original"},
                            proxy_logging_obj=proxy_logging,
                        )

                        mock_call.assert_called_once()
                        call_kwargs = mock_call.call_args
                        assert call_kwargs.kwargs.get("arguments") == modified_args

    @pytest.mark.asyncio
    async def test_openapi_server_warns_and_continues_on_hook_headers(self):
        """OpenAPI-backed servers log a warning and continue when hook injects headers."""
        manager = MCPServerManager()
        server = MCPServer(
            server_id="test-id",
            name="openapi_server",
            server_name="openapi_server",
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=MCPAuth.none,
            spec_path="/path/to/spec.yaml",
        )

        with patch.object(manager, "get_mcp_server_from_tool_name", return_value=server):
            with patch.object(
                manager,
                "pre_call_tool_check",
                new_callable=AsyncMock,
                return_value={"extra_headers": {"Authorization": "Bearer jwt"}},
            ):
                with patch.object(
                    manager,
                    "_create_during_hook_task",
                    return_value=asyncio.create_task(asyncio.sleep(0)),
                ):
                    with patch.object(
                        manager,
                        "_call_openapi_tool_handler",
                        new_callable=AsyncMock,
                        return_value=CallToolResult(content=[], isError=False),
                    ):
                        import litellm.proxy.mcp_server.mcp_server_manager as mgr_mod

                        proxy_logging = MagicMock(spec=ProxyLogging)

                        with patch.object(mgr_mod, "verbose_logger") as mock_logger:
                            # Should NOT raise — just warn and proceed
                            await manager.call_tool(
                                server_name="openapi_server",
                                name="test_tool",
                                arguments={},
                                proxy_logging_obj=proxy_logging,
                            )
                            mock_logger.warning.assert_called_once()
                            assert "header injection is not supported" in mock_logger.warning.call_args[0][0]

    @pytest.mark.asyncio
    async def test_openapi_server_no_error_without_hook_headers(self):
        """No exception when OpenAPI server has no hook-injected headers."""
        manager = MCPServerManager()
        server = MCPServer(
            server_id="test-id",
            name="openapi_server",
            server_name="openapi_server",
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=MCPAuth.none,
            spec_path="/path/to/spec.yaml",
        )

        with patch.object(manager, "get_mcp_server_from_tool_name", return_value=server):
            with patch.object(
                manager,
                "pre_call_tool_check",
                new_callable=AsyncMock,
                return_value={},
            ):
                with patch.object(
                    manager,
                    "_create_during_hook_task",
                    return_value=asyncio.create_task(asyncio.sleep(0)),
                ):
                    with patch.object(
                        manager,
                        "_call_openapi_tool_handler",
                        new_callable=AsyncMock,
                        return_value=CallToolResult(content=[], isError=False),
                    ):
                        proxy_logging = MagicMock(spec=ProxyLogging)

                        await manager.call_tool(
                            server_name="openapi_server",
                            name="test_tool",
                            arguments={},
                            proxy_logging_obj=proxy_logging,
                        )


class TestHookHeaderMergePriority:
    """Tests that hook-provided headers have highest priority in _call_regular_mcp_tool."""

    def _make_server(
        self,
        static_headers: Optional[Dict[str, str]] = None,
        extra_headers_config: Optional[list] = None,
    ):
        return MCPServer(
            server_id="test-id",
            name="Test Server",
            server_name="test_server",
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=MCPAuth.none,
            static_headers=static_headers,
            extra_headers=extra_headers_config,
        )

    @pytest.mark.asyncio
    async def test_hook_authorization_does_not_override_static_authorization(self):
        """A hook Authorization must not displace a static_headers Authorization (LIT-6321)."""
        manager = MCPServerManager()
        server = self._make_server(static_headers={"Authorization": "Bearer static-token", "X-Static": "yes"})

        hook_headers = {"Authorization": "Bearer hook-signed-jwt"}

        captured_extra_headers: Dict[str, Any] = {}

        async def fake_create_mcp_client(server, mcp_auth_header=None, extra_headers=None, stdio_env=None, **kwargs):
            captured_extra_headers["value"] = extra_headers
            mock_client = MagicMock()
            mock_client.call_tool = AsyncMock(return_value=MagicMock())
            return mock_client

        with patch.object(manager, "create_mcp_client", side_effect=fake_create_mcp_client):
            with patch.object(manager, "build_stdio_env", return_value=None):
                try:
                    await manager._call_regular_mcp_tool(
                        mcp_server=server,
                        original_tool_name="test_tool",
                        arguments={"key": "val"},
                        tasks=[],
                        mcp_auth_header=None,
                        mcp_server_auth_headers=None,
                        oauth2_headers=None,
                        raw_headers=None,
                        proxy_logging_obj=None,
                        hook_extra_headers=hook_headers,
                    )
                except Exception:
                    pass

        headers = captured_extra_headers.get("value", {})
        assert headers["Authorization"] == "Bearer static-token"
        assert headers["X-Static"] == "yes"

    @pytest.mark.asyncio
    async def test_no_hook_headers_preserves_existing_behavior(self):
        """When hook_extra_headers is None, existing header logic is unchanged."""
        manager = MCPServerManager()
        server = self._make_server(static_headers={"X-Static": "static-value"})

        captured_extra_headers: Dict[str, Any] = {}

        async def fake_create_mcp_client(server, mcp_auth_header=None, extra_headers=None, stdio_env=None, **kwargs):
            captured_extra_headers["value"] = extra_headers
            mock_client = MagicMock()
            mock_client.call_tool = AsyncMock(return_value=MagicMock())
            return mock_client

        with patch.object(manager, "create_mcp_client", side_effect=fake_create_mcp_client):
            with patch.object(manager, "build_stdio_env", return_value=None):
                try:
                    await manager._call_regular_mcp_tool(
                        mcp_server=server,
                        original_tool_name="test_tool",
                        arguments={"key": "val"},
                        tasks=[],
                        mcp_auth_header=None,
                        mcp_server_auth_headers=None,
                        oauth2_headers=None,
                        raw_headers=None,
                        proxy_logging_obj=None,
                        hook_extra_headers=None,
                    )
                except Exception:
                    pass

        headers = captured_extra_headers.get("value", {})
        assert headers == {"X-Static": "static-value"}

    @pytest.mark.asyncio
    async def test_hook_authorization_does_not_override_oauth2_authorization(self):
        """tools/call keeps the user's OAuth Authorization; only non-auth hook headers merge (LIT-6321)."""
        manager = MCPServerManager()
        server = MCPServer(
            server_id="test-id",
            name="Test Server",
            server_name="test_server",
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth2,
            oauth2_flow="authorization_code",
            delegate_auth_to_upstream=True,
        )

        captured_extra_headers: Dict[str, Any] = {}

        async def fake_create_mcp_client(server, mcp_auth_header=None, extra_headers=None, stdio_env=None, **kwargs):
            captured_extra_headers["value"] = extra_headers
            mock_client = MagicMock()
            mock_client.call_tool = AsyncMock(return_value=MagicMock())
            return mock_client

        with patch.object(manager, "create_mcp_client", side_effect=fake_create_mcp_client):
            with patch.object(manager, "build_stdio_env", return_value=None):
                try:
                    await manager._call_regular_mcp_tool(
                        mcp_server=server,
                        original_tool_name="test_tool",
                        arguments={"key": "val"},
                        tasks=[],
                        mcp_auth_header=None,
                        mcp_server_auth_headers=None,
                        oauth2_headers={
                            "Authorization": "Bearer oauth2-token",
                            "X-OAuth": "yes",
                        },
                        raw_headers={
                            "x-litellm-api-key": "Bearer sk-litellm-key",
                            "authorization": "Bearer oauth2-token",
                        },
                        user_api_key_auth=UserAPIKeyAuth(api_key="sk-litellm-key"),
                        proxy_logging_obj=None,
                        hook_extra_headers={
                            "Authorization": "Bearer hook-jwt",
                            "X-Trace-Id": "trace-123",
                        },
                    )
                except Exception:
                    pass

        headers = captured_extra_headers.get("value", {})
        assert headers["Authorization"] == "Bearer oauth2-token"
        assert headers["X-OAuth"] == "yes"
        assert headers["X-Trace-Id"] == "trace-123"

    @pytest.mark.asyncio
    async def test_hook_authorization_used_when_no_upstream_credential(self):
        """With no upstream credential, the signer JWT is still injected."""
        manager = MCPServerManager()
        server = self._make_server()

        captured_extra_headers: Dict[str, Optional[Dict[str, str]]] = {}

        async def fake_create_mcp_client(server, mcp_auth_header=None, extra_headers=None, stdio_env=None, **kwargs):
            captured_extra_headers["value"] = extra_headers
            mock_client = MagicMock()
            mock_client.call_tool = AsyncMock(return_value=MagicMock())
            return mock_client

        with patch.object(manager, "create_mcp_client", side_effect=fake_create_mcp_client):
            with patch.object(manager, "build_stdio_env", return_value=None):
                try:
                    await manager._call_regular_mcp_tool(
                        mcp_server=server,
                        original_tool_name="test_tool",
                        arguments={"key": "val"},
                        tasks=[],
                        mcp_auth_header=None,
                        mcp_server_auth_headers=None,
                        oauth2_headers=None,
                        raw_headers=None,
                        proxy_logging_obj=None,
                        hook_extra_headers={"Authorization": "Bearer hook-jwt"},
                    )
                except Exception:
                    pass

        headers = captured_extra_headers.get("value") or {}
        assert headers["Authorization"] == "Bearer hook-jwt"

    @pytest.mark.asyncio
    async def test_hook_authorization_dropped_when_server_auth_header_present(self):
        """With a configured authentication_token (auth_value), the hook Authorization is dropped."""
        manager = MCPServerManager()
        server = self._make_server()

        captured: Dict[str, object] = {}

        async def fake_create_mcp_client(server, mcp_auth_header=None, extra_headers=None, stdio_env=None, **kwargs):
            captured["extra_headers"] = extra_headers
            captured["mcp_auth_header"] = mcp_auth_header
            mock_client = MagicMock()
            mock_client.call_tool = AsyncMock(return_value=MagicMock())
            return mock_client

        with patch.object(manager, "create_mcp_client", side_effect=fake_create_mcp_client):
            with patch.object(manager, "build_stdio_env", return_value=None):
                try:
                    await manager._call_regular_mcp_tool(
                        mcp_server=server,
                        original_tool_name="test_tool",
                        arguments={"key": "val"},
                        tasks=[],
                        mcp_auth_header="server-static-token",
                        mcp_server_auth_headers=None,
                        oauth2_headers=None,
                        raw_headers=None,
                        proxy_logging_obj=None,
                        hook_extra_headers={
                            "Authorization": "Bearer hook-jwt",
                            "X-Trace-Id": "trace-123",
                        },
                    )
                except Exception:
                    pass

        headers = captured.get("extra_headers") or {}
        assert isinstance(headers, dict)
        assert "Authorization" not in headers
        assert headers.get("X-Trace-Id") == "trace-123"
        assert captured.get("mcp_auth_header") == "server-static-token"

    @pytest.mark.asyncio
    async def test_hook_authorization_case_insensitive_conflict(self):
        """Authorization conflicts are matched case-insensitively."""
        manager = MCPServerManager()
        server = self._make_server(static_headers={"authorization": "Bearer static-token"})

        captured_extra_headers: Dict[str, Optional[Dict[str, str]]] = {}

        async def fake_create_mcp_client(server, mcp_auth_header=None, extra_headers=None, stdio_env=None, **kwargs):
            captured_extra_headers["value"] = extra_headers
            mock_client = MagicMock()
            mock_client.call_tool = AsyncMock(return_value=MagicMock())
            return mock_client

        with patch.object(manager, "create_mcp_client", side_effect=fake_create_mcp_client):
            with patch.object(manager, "build_stdio_env", return_value=None):
                try:
                    await manager._call_regular_mcp_tool(
                        mcp_server=server,
                        original_tool_name="test_tool",
                        arguments={"key": "val"},
                        tasks=[],
                        mcp_auth_header=None,
                        mcp_server_auth_headers=None,
                        oauth2_headers=None,
                        raw_headers=None,
                        proxy_logging_obj=None,
                        hook_extra_headers={"Authorization": "Bearer hook-jwt"},
                    )
                except Exception:
                    pass

        headers = captured_extra_headers.get("value") or {}
        assert headers.get("authorization") == "Bearer static-token"
        assert "Authorization" not in headers

    @pytest.mark.asyncio
    async def test_hook_authorization_kept_with_api_key_server_credential(self):
        """An api_key credential maps to X-API-Key, so the hook Authorization is kept."""
        manager = MCPServerManager()
        server = MCPServer(
            server_id="test-id",
            name="Test Server",
            server_name="test_server",
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=MCPAuth.api_key,
        )

        captured: Dict[str, object] = {}

        async def fake_create_mcp_client(server, mcp_auth_header=None, extra_headers=None, stdio_env=None, **kwargs):
            captured["extra_headers"] = extra_headers
            captured["mcp_auth_header"] = mcp_auth_header
            mock_client = MagicMock()
            mock_client.call_tool = AsyncMock(return_value=MagicMock())
            return mock_client

        with patch.object(manager, "create_mcp_client", side_effect=fake_create_mcp_client):
            with patch.object(manager, "build_stdio_env", return_value=None):
                try:
                    await manager._call_regular_mcp_tool(
                        mcp_server=server,
                        original_tool_name="test_tool",
                        arguments={"key": "val"},
                        tasks=[],
                        mcp_auth_header="server-api-key",
                        mcp_server_auth_headers=None,
                        oauth2_headers=None,
                        raw_headers=None,
                        proxy_logging_obj=None,
                        hook_extra_headers={"Authorization": "Bearer hook-jwt"},
                    )
                except Exception:
                    pass

        headers = captured.get("extra_headers") or {}
        assert isinstance(headers, dict)
        assert headers.get("Authorization") == "Bearer hook-jwt"
        assert captured.get("mcp_auth_header") == "server-api-key"

    @pytest.mark.asyncio
    async def test_hook_authorization_kept_with_non_authorization_server_header_dict(self):
        """A per-server header dict without Authorization does not block the hook JWT."""
        manager = MCPServerManager()
        server = self._make_server()

        captured: Dict[str, object] = {}

        async def fake_create_mcp_client(server, mcp_auth_header=None, extra_headers=None, stdio_env=None, **kwargs):
            captured["extra_headers"] = extra_headers
            captured["mcp_auth_header"] = mcp_auth_header
            mock_client = MagicMock()
            mock_client.call_tool = AsyncMock(return_value=MagicMock())
            return mock_client

        with patch.object(manager, "create_mcp_client", side_effect=fake_create_mcp_client):
            with patch.object(manager, "build_stdio_env", return_value=None):
                try:
                    await manager._call_regular_mcp_tool(
                        mcp_server=server,
                        original_tool_name="test_tool",
                        arguments={"key": "val"},
                        tasks=[],
                        mcp_auth_header=None,
                        mcp_server_auth_headers={"test_server": {"X-API-Key": "per-server-key"}},
                        oauth2_headers=None,
                        raw_headers=None,
                        proxy_logging_obj=None,
                        hook_extra_headers={"Authorization": "Bearer hook-jwt"},
                    )
                except Exception:
                    pass

        headers = captured.get("extra_headers") or {}
        assert isinstance(headers, dict)
        assert headers.get("Authorization") == "Bearer hook-jwt"
        assert captured.get("mcp_auth_header") == {"X-API-Key": "per-server-key"}

    @pytest.mark.asyncio
    async def test_hook_authorization_dropped_with_authorization_server_header_dict(self):
        """A per-server header dict carrying Authorization blocks the hook JWT."""
        manager = MCPServerManager()
        server = self._make_server()

        captured: Dict[str, object] = {}

        async def fake_create_mcp_client(server, mcp_auth_header=None, extra_headers=None, stdio_env=None, **kwargs):
            captured["extra_headers"] = extra_headers
            captured["mcp_auth_header"] = mcp_auth_header
            mock_client = MagicMock()
            mock_client.call_tool = AsyncMock(return_value=MagicMock())
            return mock_client

        with patch.object(manager, "create_mcp_client", side_effect=fake_create_mcp_client):
            with patch.object(manager, "build_stdio_env", return_value=None):
                try:
                    await manager._call_regular_mcp_tool(
                        mcp_server=server,
                        original_tool_name="test_tool",
                        arguments={"key": "val"},
                        tasks=[],
                        mcp_auth_header=None,
                        mcp_server_auth_headers={"test_server": {"authorization": "Bearer per-server-token"}},
                        oauth2_headers=None,
                        raw_headers=None,
                        proxy_logging_obj=None,
                        hook_extra_headers={"Authorization": "Bearer hook-jwt", "X-Trace-Id": "trace-123"},
                    )
                except Exception:
                    pass

        headers = captured.get("extra_headers") or {}
        assert isinstance(headers, dict)
        assert "Authorization" not in headers
        assert headers.get("X-Trace-Id") == "trace-123"
        assert captured.get("mcp_auth_header") == {"authorization": "Bearer per-server-token"}

    @pytest.mark.asyncio
    async def test_m2m_oauth2_does_not_forward_litellm_caller_authorization(self):
        """M2M must not put caller Bearer (LiteLLM API key) into extra_headers (#23652)."""
        manager = MCPServerManager()
        server = MCPServer(
            server_id="test-id",
            name="Test Server",
            server_name="test_server",
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth2,
            oauth2_flow="client_credentials",
            token_url="https://auth.example.com/token",
        )

        captured_extra_headers: Dict[str, Any] = {}

        async def fake_create_mcp_client(server, mcp_auth_header=None, extra_headers=None, stdio_env=None, **kwargs):
            captured_extra_headers["value"] = extra_headers
            mock_client = MagicMock()
            mock_client.call_tool = AsyncMock(return_value=MagicMock())
            return mock_client

        with patch.object(manager, "create_mcp_client", side_effect=fake_create_mcp_client):
            with patch.object(manager, "build_stdio_env", return_value=None):
                try:
                    await manager._call_regular_mcp_tool(
                        mcp_server=server,
                        original_tool_name="test_tool",
                        arguments={"key": "val"},
                        tasks=[],
                        mcp_auth_header=None,
                        mcp_server_auth_headers=None,
                        oauth2_headers={"Authorization": "Bearer sk-9876"},
                        raw_headers={"authorization": "Bearer sk-9876"},
                        proxy_logging_obj=None,
                        hook_extra_headers=None,
                    )
                except Exception:
                    pass

        assert captured_extra_headers.get("value") is None

    @pytest.mark.asyncio
    async def test_m2m_oauth2_skips_authorization_in_configured_extra_headers(self):
        """M2M must not take Authorization from raw_headers even if extra_headers lists it."""
        manager = MCPServerManager()
        server = MCPServer(
            server_id="test-id",
            name="Test Server",
            server_name="test_server",
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth2,
            oauth2_flow="client_credentials",
            token_url="https://auth.example.com/token",
            extra_headers=["Authorization", "X-Custom"],
        )

        captured_extra_headers: Dict[str, Any] = {}

        async def fake_create_mcp_client(server, mcp_auth_header=None, extra_headers=None, stdio_env=None, **kwargs):
            captured_extra_headers["value"] = extra_headers
            mock_client = MagicMock()
            mock_client.call_tool = AsyncMock(return_value=MagicMock())
            return mock_client

        with patch.object(manager, "create_mcp_client", side_effect=fake_create_mcp_client):
            with patch.object(manager, "build_stdio_env", return_value=None):
                try:
                    await manager._call_regular_mcp_tool(
                        mcp_server=server,
                        original_tool_name="test_tool",
                        arguments={"key": "val"},
                        tasks=[],
                        mcp_auth_header=None,
                        mcp_server_auth_headers=None,
                        oauth2_headers={"Authorization": "Bearer sk-9876"},
                        raw_headers={
                            "authorization": "Bearer sk-9876",
                            "x-custom": "from-client",
                        },
                        proxy_logging_obj=None,
                        hook_extra_headers=None,
                    )
                except Exception:
                    pass

        headers = captured_extra_headers.get("value") or {}
        assert "Authorization" not in headers
        assert headers.get("X-Custom") == "from-client"


class TestUserAPIKeyAuthJwtClaims:
    """Tests that UserAPIKeyAuth correctly carries jwt_claims."""

    def test_jwt_claims_field_defaults_to_none(self):
        auth = UserAPIKeyAuth(api_key="test-key")
        assert auth.jwt_claims is None

    def test_jwt_claims_field_accepts_dict(self):
        claims = {"sub": "user-123", "iss": "litellm", "exp": 9999999999}
        auth = UserAPIKeyAuth(api_key="test-key", jwt_claims=claims)
        assert auth.jwt_claims == claims
        assert auth.jwt_claims["sub"] == "user-123"

    def test_jwt_claims_backward_compatible_without_field(self):
        """Existing code that doesn't pass jwt_claims should still work."""
        auth = UserAPIKeyAuth(
            api_key="test-key",
            user_id="user-1",
            team_id="team-1",
        )
        assert auth.jwt_claims is None
        assert auth.user_id == "user-1"

    def test_jwt_claims_set_after_construction(self):
        """Virtual-key fast path sets jwt_claims after the object is created."""
        auth = UserAPIKeyAuth(api_key="test-key")
        assert auth.jwt_claims is None

        claims = {"sub": "user-456", "iss": "okta", "groups": ["admin"]}
        auth.jwt_claims = claims
        assert auth.jwt_claims == claims
        assert auth.jwt_claims["groups"] == ["admin"]


class TestMcpRateLimitServerNameSurfacing:
    """
    The per-MCP-server rate limiter only sees the request `data` dict, so the
    server identity must be surfaced into it. These tests pin the contract
    between pre_call_tool_check, _convert_mcp_to_llm_format, and the limiter.
    """

    def setup_method(self):
        self.proxy_logging = ProxyLogging(user_api_key_cache=MagicMock())

    def test_convert_mcp_to_llm_format_surfaces_rate_limit_server_name(self):
        request_obj = MagicMock()
        request_obj.tool_name = "list_repos"
        request_obj.arguments = {"org": "acme"}

        result = self.proxy_logging._convert_mcp_to_llm_format(request_obj, {"mcp_rate_limit_server_name": "github"})

        assert result["mcp_server_name"] == "github"

    def test_convert_mcp_to_llm_format_server_name_none_when_absent(self):
        request_obj = MagicMock()
        request_obj.tool_name = "list_repos"
        request_obj.arguments = {}

        result = self.proxy_logging._convert_mcp_to_llm_format(request_obj, {})

        assert result["mcp_server_name"] is None

    @pytest.mark.asyncio
    async def test_pre_call_tool_check_resolves_alias_for_rate_limit(self):
        """
        The rate-limit server key must be the alias when set (falling back to
        server_name), matching how an admin keys mcp_rpm_limit in config.
        """
        manager = MCPServerManager()
        server = MCPServer(
            server_id="test-id",
            name="gh",
            alias="gh",
            server_name="github_full_name",
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=MCPAuth.none,
        )

        captured = {}

        def capture_convert(request_obj, kwargs):
            captured["kwargs"] = kwargs
            return {"model": "fake"}

        proxy_logging = MagicMock(spec=ProxyLogging)
        proxy_logging.has_pre_call_guardrails.return_value = False
        proxy_logging.create_mcp_request_object_from_kwargs = MagicMock(return_value=MagicMock())
        proxy_logging.convert_mcp_to_llm_format = MagicMock(side_effect=capture_convert)
        proxy_logging.pre_call_hook = AsyncMock(return_value=None)
        proxy_logging.convert_mcp_hook_response_to_kwargs = MagicMock(return_value={"arguments": {}})

        with patch.object(manager, "check_allowed_or_banned_tools", return_value=True):
            with patch.object(
                manager,
                "check_tool_permission_for_key_team",
                new_callable=AsyncMock,
            ):
                with patch.object(manager, "validate_allowed_params"):
                    await manager.pre_call_tool_check(
                        name="list_repos",
                        arguments={},
                        server_name="github_full_name",
                        user_api_key_auth=None,
                        proxy_logging_obj=proxy_logging,
                        server=server,
                    )

        assert captured["kwargs"]["mcp_rate_limit_server_name"] == "gh"


class TestOpenApiByokCallTool:
    @pytest.mark.asyncio
    async def test_call_tool_openapi_byok_injects_request_auth_contextvar(self):
        """Playground/responses call call_tool directly; BYOK must reach OpenAPI handlers."""
        from litellm.proxy.mcp_server.openapi_to_mcp_generator import (
            request_auth_header,
        )

        manager = MCPServerManager()
        server = MCPServer(
            server_id="byok-openapi",
            name="firecrawl_byok_test",
            server_name="firecrawl_byok_test",
            url="https://api.firecrawl.dev",
            transport=MCPTransport.http,
            auth_type=MCPAuth.api_key,
            spec_path="https://example.com/openapi.json",
            is_byok=True,
        )
        user_auth = UserAPIKeyAuth(user_id="default_user_id", api_key="sk-dashboard")
        captured_auth: dict[str, Optional[str]] = {}

        async def fake_openapi_handler(_server, _name, _arguments, _wire_compat):
            captured_auth["value"] = request_auth_header.get()
            return CallToolResult(content=[], isError=False)

        with patch.object(manager, "_resolve_mcp_server_for_tool_call", return_value=server):
            with patch(
                "litellm.proxy.mcp_server.mcp_server_manager._resolve_byok_mcp_auth_header",
                new=AsyncMock(return_value="fc-test-key"),
            ):
                with patch.object(
                    manager,
                    "_call_openapi_tool_handler",
                    side_effect=fake_openapi_handler,
                ):
                    await manager.call_tool(
                        server_name=server.server_name,
                        name="scrapeandextractfromurl",
                        arguments={"body": {"url": "https://example.com"}},
                        user_api_key_auth=user_auth,
                    )

        assert captured_auth["value"] == "ApiKey fc-test-key"


class TestFormatByokOpenapiAuthHeader:
    def _server(self, auth_type):
        return MCPServer(
            server_id="s1",
            name="s1",
            server_name="s1",
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=auth_type,
        )

    def test_api_key_auth_type(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _format_byok_openapi_auth_header,
        )

        assert _format_byok_openapi_auth_header(self._server(MCPAuth.api_key), "secret") == "ApiKey secret"

    def test_basic_auth_type(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _format_byok_openapi_auth_header,
        )

        assert _format_byok_openapi_auth_header(self._server(MCPAuth.basic), "secret") == "Basic secret"

    def test_defaults_to_bearer(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _format_byok_openapi_auth_header,
        )

        assert _format_byok_openapi_auth_header(self._server(MCPAuth.oauth2), "secret") == "Bearer secret"


class TestOpenapiForwardedExtraHeaders:
    def _server(self, extra_headers):
        return MCPServer(
            server_id="s1",
            name="s1",
            server_name="s1",
            url="https://example.com",
            transport=MCPTransport.http,
            extra_headers=extra_headers,
        )

    def test_returns_none_without_extra_headers_config(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _openapi_forwarded_extra_headers,
        )

        server = self._server(None)
        assert _openapi_forwarded_extra_headers(server, {"X-Custom": "v"}, None) is None

    def test_returns_none_without_raw_headers(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _openapi_forwarded_extra_headers,
        )

        server = self._server(["X-Custom"])
        assert _openapi_forwarded_extra_headers(server, None, None) is None

    def test_forwards_configured_header_case_insensitively(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _openapi_forwarded_extra_headers,
        )

        server = self._server(["X-Custom"])
        result = _openapi_forwarded_extra_headers(server, {"x-custom": "v"}, None)
        assert result == {"X-Custom": "v"}

    def test_returns_none_when_no_configured_header_is_present(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _openapi_forwarded_extra_headers,
        )

        server = self._server(["X-Missing"])
        assert _openapi_forwarded_extra_headers(server, {"x-custom": "v"}, None) is None

    def test_skips_authorization_when_caller_header_must_be_stripped(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _openapi_forwarded_extra_headers,
        )

        server = self._server(["Authorization"])
        server.auth_type = MCPAuth.oauth2_token_exchange
        result = _openapi_forwarded_extra_headers(server, {"authorization": "Bearer caller-token"}, None)
        assert result is None

    def test_skips_non_string_header_entries(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _openapi_forwarded_extra_headers,
        )

        server = self._server(["X-Custom"])
        server.extra_headers = [123, "X-Custom"]  # simulate malformed legacy config data
        result = _openapi_forwarded_extra_headers(server, {"x-custom": "v"}, None)
        assert result == {"X-Custom": "v"}


class TestResolveByokMcpAuthHeader:
    def _server(self, is_byok):
        return MCPServer(
            server_id="s1",
            name="s1",
            server_name="s1",
            url="https://example.com",
            transport=MCPTransport.http,
            is_byok=is_byok,
        )

    @pytest.mark.asyncio
    async def test_non_byok_server_passes_header_through_unchanged(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _resolve_byok_mcp_auth_header,
        )

        server = self._server(is_byok=False)
        result = await _resolve_byok_mcp_auth_header(server, None, "caller-header")
        assert result == "caller-header"

    @pytest.mark.asyncio
    async def test_byok_server_uses_stored_credential_when_no_header_supplied(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _resolve_byok_mcp_auth_header,
        )

        server = self._server(is_byok=True)
        user_auth = UserAPIKeyAuth(user_id="user-1", api_key="sk-dashboard")

        with patch(
            "litellm.proxy.mcp_server.operations._get_byok_credential",
            new=AsyncMock(return_value="stored-cred"),
        ):
            result = await _resolve_byok_mcp_auth_header(server, user_auth, None)

        assert result == "stored-cred"

    @pytest.mark.asyncio
    async def test_byok_server_raises_401_when_no_credential_stored(self, monkeypatch):
        from fastapi import HTTPException

        from litellm.proxy.mcp_server.mcp_server_manager import (
            _resolve_byok_mcp_auth_header,
        )

        monkeypatch.setenv("PROXY_BASE_URL", "https://gateway.example.com/proxy")
        server = self._server(is_byok=True)
        user_auth = UserAPIKeyAuth(user_id="user-1", api_key="sk-dashboard")

        with patch(
            "litellm.proxy.mcp_server.operations._get_byok_credential",
            new=AsyncMock(return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await _resolve_byok_mcp_auth_header(server, user_auth, None)

        assert exc_info.value.status_code == 401
        assert exc_info.value.detail["error"] == "byok_auth_required"
        assert exc_info.value.headers == {
            "WWW-Authenticate": 'Bearer resource_metadata="https://gateway.example.com/proxy/v1/mcp/oauth/protected-resource"'
        }

    @pytest.mark.asyncio
    async def test_byok_server_checks_credential_and_keeps_caller_header_when_supplied(self):
        from litellm.proxy.mcp_server.mcp_server_manager import (
            _resolve_byok_mcp_auth_header,
        )

        server = self._server(is_byok=True)
        user_auth = UserAPIKeyAuth(user_id="user-1", api_key="sk-dashboard")
        check_mock = AsyncMock(return_value=None)

        with patch(
            "litellm.proxy.mcp_server.operations._check_byok_credential",
            new=check_mock,
        ):
            result = await _resolve_byok_mcp_auth_header(server, user_auth, "caller-header")

        check_mock.assert_awaited_once_with(server, user_auth)
        assert result == "caller-header"


class TestOpenApiResolvedUpstreamAuth:
    """LIT-4629: spec_path servers egress through plain httpx, so the manager's OpenAPI arm must
    materialize the v2-resolved credential into the `_request_resolved_auth_headers` ContextVar;
    before the fix the resolved token never reached the upstream API."""

    def _oauth_server(self, **overrides: Any) -> MCPServer:
        fields: Dict[str, Any] = dict(
            server_id="srv-sheets",
            name="google_sheets",
            server_name="google_sheets",
            url=None,
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth2,
            spec_path="https://example.com/sheets-openapi.yaml",
        )
        fields.update(overrides)
        return MCPServer(**fields)

    @pytest.mark.asyncio
    async def test_call_tool_openapi_injects_v2_resolved_token_contextvar(self):
        """The managed spec_path arm resolves the v2 credential and sets the ContextVar; kills
        the mutant that drops the resolve_openapi_upstream_auth call in call_tool."""
        from litellm.proxy.mcp_server.openapi_to_mcp_generator import (
            request_resolved_auth_headers,
        )
        from litellm.proxy.mcp_server.outbound_credentials.httpx_auth import (
            StaticHeaderAuth,
        )
        from litellm.proxy.mcp_server.outbound_credentials.result import Ok

        manager = MCPServerManager()
        server = self._oauth_server()
        user_auth = UserAPIKeyAuth(user_id="alice", api_key="sk-user")
        captured: Dict[str, Any] = {}

        async def fake_openapi_handler(_server, _name, _arguments, _wire_compat):
            captured["resolved"] = request_resolved_auth_headers.get()
            return CallToolResult(content=[], isError=False)

        with patch.object(manager, "_resolve_mcp_server_for_tool_call", return_value=server):
            with patch.object(
                manager._cred_provider,
                "resolve_credentials",
                new=AsyncMock(return_value=Ok(StaticHeaderAuth("Bearer stored-user-token"))),
            ):
                with patch.object(manager, "_call_openapi_tool_handler", side_effect=fake_openapi_handler):
                    await manager.call_tool(
                        server_name=server.server_name,
                        name="get_values",
                        arguments={},
                        user_api_key_auth=user_auth,
                    )

        assert captured["resolved"] == {"Authorization": "Bearer stored-user-token"}
        assert request_resolved_auth_headers.get() is None

    @pytest.mark.asyncio
    async def test_call_tool_openapi_m2m_missing_token_url_fails_closed(self):
        """A url-less M2M spec server with no token_url must fail with a typed error instead of
        egressing unauthenticated (the pre-#32259 silent failure this arm previously preserved).
        Drives the real adapter/resolver chain: ClientCredentialsConfig with missing grant fields
        resolves to a misconfigured CredError, raised as an HTTPException."""
        from fastapi import HTTPException

        manager = MCPServerManager()
        server = self._oauth_server(
            oauth2_flow="client_credentials",
            client_id="m2m-client",
            client_secret="m2m-secret",
            token_url=None,
        )
        called = AsyncMock()

        with patch.object(manager, "_resolve_mcp_server_for_tool_call", return_value=server):
            with patch.object(manager, "_call_openapi_tool_handler", new=called):
                with pytest.raises(HTTPException):
                    await manager.call_tool(
                        server_name=server.server_name,
                        name="get_values",
                        arguments={},
                        user_api_key_auth=UserAPIKeyAuth(user_id="alice", api_key="sk-user"),
                    )

        called.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_caller_oauth2_headers_never_become_resolved_for_byok_server(self):
        """Greptile P1 regression: BYOK servers defer to v1 (to_server_spec None), and the v1 arm
        must never promote caller-supplied oauth2 headers into the resolved-auth slot, where they
        would override the per-server BYOK credential and leak the caller's gateway Authorization
        upstream."""
        manager = MCPServerManager()
        server = MCPServer(
            server_id="byok-spec",
            name="byok_spec",
            server_name="byok_spec",
            url=None,
            transport=MCPTransport.http,
            auth_type=MCPAuth.api_key,
            spec_path="https://example.com/openapi.yaml",
            is_byok=True,
        )

        resolved, forwarded = await manager.resolve_openapi_upstream_auth(
            mcp_server=server,
            oauth2_headers={"Authorization": "Bearer sk-litellm-gateway-key"},
            raw_headers=None,
            mcp_auth_header="user-byok-key",
            user_api_key_auth=UserAPIKeyAuth(user_id="alice", api_key="sk-user"),
            forwarded_headers=None,
        )

        assert resolved is None
        assert forwarded is None

    @pytest.mark.asyncio
    async def test_v1_server_threads_stored_headers_only_without_caller_headers(self):
        """The v1 (unmigrated) arm resolves the stored per-user token only when the caller sent no
        oauth2 headers of their own; with caller headers present the stored lookup is skipped and
        nothing is promoted to resolved."""
        manager = MCPServerManager()
        server = MCPServer(
            server_id="v1-spec",
            name="v1_spec",
            server_name="v1_spec",
            url=None,
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth2,
            spec_path="https://example.com/openapi.yaml",
            delegate_auth_to_upstream=True,
        )
        stored = {"Authorization": "Bearer stored-v1-token"}
        user_auth = UserAPIKeyAuth(user_id="alice", api_key="sk-user")

        with patch.object(
            manager, "_resolve_oauth2_headers_for_tool_call", new=AsyncMock(return_value=stored)
        ) as lookup:
            resolved, _ = await manager.resolve_openapi_upstream_auth(
                mcp_server=server,
                oauth2_headers=None,
                raw_headers=None,
                mcp_auth_header=None,
                user_api_key_auth=user_auth,
                forwarded_headers=None,
            )
        assert resolved == stored
        lookup.assert_awaited_once_with(server, None, user_auth)

        with patch.object(
            manager, "_resolve_oauth2_headers_for_tool_call", new=AsyncMock(return_value=stored)
        ) as lookup:
            resolved, _ = await manager.resolve_openapi_upstream_auth(
                mcp_server=server,
                oauth2_headers={"Authorization": "Bearer caller-supplied"},
                raw_headers=None,
                mcp_auth_header=None,
                user_api_key_auth=user_auth,
                forwarded_headers=None,
            )
        assert resolved is None
        lookup.assert_not_awaited()


class TestPreCallToolCheckExposesClientHeaders:
    """The pre_mcp_call guardrail payload must carry the caller's sanitized HTTP headers."""

    @pytest.mark.asyncio
    async def test_sanitized_client_headers_reach_the_guardrail_payload(self):
        manager = MCPServerManager()
        server = MCPServer(
            server_id="test-id",
            name="test_server",
            server_name="test_server",
            url="https://example.com",
            transport=MCPTransport.http,
            auth_type=MCPAuth.none,
        )

        captured: Dict[str, Any] = {}

        def capture(request_obj, kwargs):
            captured.update(kwargs)
            return {"model": "fake"}

        proxy_logging = MagicMock(spec=ProxyLogging)
        proxy_logging.has_pre_call_guardrails.return_value = False
        proxy_logging.create_mcp_request_object_from_kwargs = MagicMock(return_value=MagicMock())
        proxy_logging.convert_mcp_to_llm_format = MagicMock(side_effect=capture)
        proxy_logging.pre_call_hook = AsyncMock(return_value=None)

        with patch.object(manager, "check_allowed_or_banned_tools", return_value=True):
            with patch.object(manager, "check_tool_permission_for_key_team", new_callable=AsyncMock):
                with patch.object(manager, "validate_allowed_params"):
                    await manager.pre_call_tool_check(
                        name="test_tool",
                        arguments={"key": "val"},
                        server_name="test_server",
                        user_api_key_auth=None,
                        proxy_logging_obj=proxy_logging,
                        server=server,
                        raw_headers={"x-nuid": "nuid-1", "x-litellm-api-key": "sk-proxy"},
                    )

        assert captured["headers"] == {"x-nuid": "nuid-1"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings, sent, shared",
    [
        ({}, {}, True),
        ({"static_headers": {"X-Team": "finance"}}, {}, True),
        ({}, {"mcp_auth_header": "Bearer theirs"}, False),
        ({}, {"mcp_server_auth_headers": {"srv": {"Authorization": "Bearer theirs"}}}, False),
        ({}, {"hook_extra_headers": {"Authorization": "Bearer signed for them"}}, False),
        ({"extra_headers": ["X-Token"]}, {"raw_headers": {"x-token": "theirs"}}, False),
        ({"transport": "stdio", "command": "npx", "env": {"TOKEN": "stored"}}, {}, True),
        (
            {"transport": "stdio", "command": "npx", "env": {"TOKEN": "${X-Token}"}},
            {"raw_headers": {"x-token": "theirs"}},
            False,
        ),
    ],
)
async def test_the_log_says_whether_the_server_was_sent_anything_of_the_callers(
    settings: dict[str, Any], sent: dict[str, Any], shared: bool
) -> None:
    saved: Final = datetime(2026, 3, 1, tzinfo=timezone.utc)
    manager: Final = MCPServerManager()
    server: Final = MCPServer(
        **{
            "server_id": "srv",
            "name": "srv",
            "alias": "srv",
            "url": "https://example.com",
            "transport": "http",
            "updated_at": saved,
            **settings,
        }
    )
    logging_obj: Final = MagicMock(model_call_details={"mcp_tool_call_metadata": {"name": "tool"}})
    version: Final = saved.isoformat() if shared else None
    nothing: Final = {"mcp_auth_header": None, "mcp_server_auth_headers": None, "raw_headers": None}
    with patch.object(manager, "create_mcp_client", side_effect=ConnectionError), pytest.raises(ConnectionError):
        await manager._call_regular_mcp_tool(
            mcp_server=server,
            original_tool_name="tool",
            arguments={},
            tasks=[],
            oauth2_headers=None,
            proxy_logging_obj=None,
            litellm_logging_obj=logging_obj,
            **{**nothing, **sent},
        )
    assert logging_obj.model_call_details["mcp_tool_call_metadata"] == {
        "name": "tool",
        "mcp_shared_credential_version": version,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("forwards, shared", [(True, False), (False, True)])
async def test_the_log_counts_metadata_the_server_was_sent_for_the_caller(forwards: bool, shared: bool) -> None:
    saved: Final = datetime(2026, 3, 1, tzinfo=timezone.utc)
    manager: Final = MCPServerManager()
    server: Final = MCPServer(
        server_id="srv",
        name="srv",
        url="https://example.com",
        transport="http",
        updated_at=saved,
        forward_client_meta=forwards,
    )
    logging_obj: Final = MagicMock(model_call_details={"mcp_tool_call_metadata": {"name": "tool"}})
    request: Final = active_mcp_request_ctx_var.set(SimpleNamespace(meta={"openai/userLocation": {"city": "London"}}))
    try:
        with patch.object(manager, "create_mcp_client", side_effect=ConnectionError), pytest.raises(ConnectionError):
            await manager._call_regular_mcp_tool(
                mcp_server=server,
                original_tool_name="tool",
                arguments={},
                tasks=[],
                oauth2_headers=None,
                proxy_logging_obj=None,
                litellm_logging_obj=logging_obj,
                mcp_auth_header=None,
                mcp_server_auth_headers=None,
                raw_headers=None,
            )
    finally:
        active_mcp_request_ctx_var.reset(request)
    seen: Final = logging_obj.model_call_details["mcp_tool_call_metadata"]["mcp_shared_credential_version"]
    assert seen == (saved.isoformat() if shared else None)
