"""
Unit tests for A2A agent custom header forwarding.

Tests cover:
- Static headers forwarded to backend agent
- Dynamic headers extracted from client request and forwarded
- Static headers win over dynamic on conflict
- No headers configured — existing behavior unchanged
- merge_agent_headers utility
"""

import base64
import json
import sys
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx

import litellm

# ---------------------------------------------------------------------------
# Helper: build a minimal mock agent
# ---------------------------------------------------------------------------


def _make_mock_agent(
    static_headers=None,
    extra_headers=None,
    url="http://backend-agent:10001",
):
    mock_agent = MagicMock()
    mock_agent.agent_id = "agent-123"
    mock_agent.agent_card_params = {"url": url, "name": "Test Agent"}
    mock_agent.litellm_params = {}
    mock_agent.static_headers = static_headers or {}
    mock_agent.extra_headers = extra_headers or []
    return mock_agent


def _make_mock_request(extra_headers=None, method="message/send"):
    """Build a mock FastAPI Request with configurable headers."""
    mock_request = MagicMock()
    headers = {"content-type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    mock_request.headers = headers
    mock_request.json = AsyncMock(
        return_value={
            "jsonrpc": "2.0",
            "id": "test-id",
            "method": method,
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "Hello"}],
                    "messageId": "msg-123",
                }
            },
        }
    )
    return mock_request


def _make_a2a_types_module():
    """Return (module, MessageSendParams, SendMessageRequest, SendStreamingMessageRequest)."""
    try:
        from a2a.types import (
            MessageSendParams,
            SendMessageRequest,
            SendStreamingMessageRequest,
        )

        mock_a2a_types = MagicMock()
        mock_a2a_types.MessageSendParams = MessageSendParams
        mock_a2a_types.SendMessageRequest = SendMessageRequest
        mock_a2a_types.SendStreamingMessageRequest = SendStreamingMessageRequest
        return mock_a2a_types
    except ImportError:
        pass

    def _make_cls(name):
        class MockCls:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
                self._kwargs = kwargs

            def model_dump(self, mode="json", exclude_none=False):
                result = dict(self._kwargs)
                if exclude_none:
                    result = {k: v for k, v in result.items() if v is not None}
                return result

        MockCls.__name__ = name
        return MockCls

    mock_a2a_types = MagicMock()
    mock_a2a_types.MessageSendParams = _make_cls("MessageSendParams")
    mock_a2a_types.SendMessageRequest = _make_cls("SendMessageRequest")
    mock_a2a_types.SendStreamingMessageRequest = _make_cls(
        "SendStreamingMessageRequest"
    )
    return mock_a2a_types


async def _invoke(mock_agent, mock_request, mock_asend_message):
    """Run invoke_agent_a2a with standard patches applied."""
    from litellm.proxy._types import UserAPIKeyAuth

    mock_user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1")
    mock_fastapi_response = MagicMock()
    mock_a2a_types = _make_a2a_types_module()

    mock_response = MagicMock()
    mock_response.model_dump.return_value = {
        "jsonrpc": "2.0",
        "id": "test-id",
        "result": {"status": "success"},
    }

    with (
        patch(
            "litellm.proxy.agent_endpoints.a2a_endpoints._get_agent",
            return_value=mock_agent,
        ),
        patch(
            "litellm.proxy.agent_endpoints.auth.agent_permission_handler.AgentRequestHandler.is_agent_allowed",
            new_callable=AsyncMock,
            return_value=True,
        ),
        patch(
            "litellm.proxy.common_request_processing.add_litellm_data_to_request",
            side_effect=lambda data, **kw: data,
        ),
        patch(
            "litellm.a2a_protocol.asend_message",
            new_callable=AsyncMock,
            return_value=mock_response,
        ) as mock_asend,
        patch(
            "litellm.a2a_protocol.create_a2a_client",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.proxy.proxy_server.general_settings",
            {},
        ),
        patch(
            "litellm.proxy.proxy_server.proxy_config",
            MagicMock(),
        ),
        patch(
            "litellm.proxy.proxy_server.version",
            "1.0.0",
        ),
        patch.dict(
            sys.modules,
            {"a2a": MagicMock(), "a2a.types": mock_a2a_types},
        ),
        patch(
            "litellm.a2a_protocol.main.A2A_SDK_AVAILABLE",
            True,
        ),
    ):
        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=mock_fastapi_response,
            user_api_key_dict=mock_user_api_key_dict,
        )
        return mock_asend


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_static_headers_forwarded():
    """Static headers configured on the agent are passed to asend_message."""
    mock_agent = _make_mock_agent(static_headers={"Authorization": "Bearer token123"})
    mock_request = _make_mock_request()

    mock_asend = await _invoke(mock_agent, mock_request, None)

    call_kwargs = mock_asend.call_args.kwargs
    headers = call_kwargs.get("agent_extra_headers")
    assert headers is not None, "agent_extra_headers should not be None"
    assert headers.get("Authorization") == "Bearer token123"


@pytest.mark.asyncio
async def test_dynamic_headers_forwarded():
    """Dynamic headers listed in extra_headers are extracted from the client request."""
    mock_agent = _make_mock_agent(extra_headers=["x-api-key"])
    mock_request = _make_mock_request(extra_headers={"x-api-key": "secret"})

    mock_asend = await _invoke(mock_agent, mock_request, None)

    call_kwargs = mock_asend.call_args.kwargs
    headers = call_kwargs.get("agent_extra_headers")
    assert headers is not None
    assert headers.get("x-api-key") == "secret"


@pytest.mark.asyncio
async def test_static_overrides_dynamic():
    """When the same header appears in both static and dynamic, static wins."""
    mock_agent = _make_mock_agent(
        static_headers={"Authorization": "Bearer static-token"},
        extra_headers=["Authorization"],
    )
    # Client sends a different value for Authorization
    mock_request = _make_mock_request(
        extra_headers={"Authorization": "Bearer dynamic-token"}
    )

    mock_asend = await _invoke(mock_agent, mock_request, None)

    call_kwargs = mock_asend.call_args.kwargs
    headers = call_kwargs.get("agent_extra_headers")
    assert headers is not None
    assert headers.get("Authorization") == "Bearer static-token"


@pytest.mark.asyncio
async def test_no_headers():
    """When no headers are configured, only the caller identity is forwarded."""
    mock_agent = _make_mock_agent()  # no static_headers or extra_headers
    mock_request = _make_mock_request()

    mock_asend = await _invoke(mock_agent, mock_request, None)

    call_kwargs = mock_asend.call_args.kwargs
    headers = call_kwargs.get("agent_extra_headers")
    assert headers == {"X-LiteLLM-User-Id": "u1"}


# ---------------------------------------------------------------------------
# Convention-based x-a2a-{agent_id/name}-{header_name} tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_convention_header_by_agent_name():
    """x-a2a-{agent_name}-{header} is forwarded using the agent name alias."""
    mock_agent = _make_mock_agent()
    mock_agent.agent_name = "my-agent"
    mock_request = _make_mock_request(
        extra_headers={"x-a2a-my-agent-authorization": "Bearer conv-token"}
    )

    mock_asend = await _invoke(mock_agent, mock_request, None)

    headers = mock_asend.call_args.kwargs.get("agent_extra_headers")
    assert headers is not None
    assert headers.get("authorization") == "Bearer conv-token"


@pytest.mark.asyncio
async def test_convention_header_by_agent_id():
    """x-a2a-{agent_id}-{header} is forwarded using the agent UUID."""
    mock_agent = _make_mock_agent()
    mock_agent.agent_id = "abc-123"
    mock_agent.agent_name = "other-name"
    mock_request = _make_mock_request(
        extra_headers={"x-a2a-abc-123-x-api-key": "id-secret"}
    )

    mock_asend = await _invoke(mock_agent, mock_request, None)

    headers = mock_asend.call_args.kwargs.get("agent_extra_headers")
    assert headers is not None
    assert headers.get("x-api-key") == "id-secret"


@pytest.mark.asyncio
async def test_convention_header_static_still_wins():
    """Static headers still override convention-based dynamic headers."""
    mock_agent = _make_mock_agent(
        static_headers={"authorization": "Bearer static-wins"}
    )
    mock_agent.agent_name = "my-agent"
    mock_request = _make_mock_request(
        extra_headers={"x-a2a-my-agent-authorization": "Bearer conv-value"}
    )

    mock_asend = await _invoke(mock_agent, mock_request, None)

    headers = mock_asend.call_args.kwargs.get("agent_extra_headers")
    assert headers is not None
    assert headers.get("authorization") == "Bearer static-wins"


@pytest.mark.asyncio
async def test_convention_unrelated_prefix_not_forwarded():
    """Headers that start with x-a2a- but target a different agent are ignored."""
    mock_agent = _make_mock_agent()
    mock_agent.agent_id = "agent-abc"
    mock_agent.agent_name = "my-agent"
    mock_request = _make_mock_request(
        extra_headers={"x-a2a-other-agent-authorization": "Bearer wrong"}
    )

    mock_asend = await _invoke(mock_agent, mock_request, None)

    headers = mock_asend.call_args.kwargs.get("agent_extra_headers")
    assert headers == {"X-LiteLLM-User-Id": "u1"}


# ---------------------------------------------------------------------------
# Databricks App OAuth M2M injection
# ---------------------------------------------------------------------------


def _mock_databricks_token_client(access_token="dbx-oauth-token"):
    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json = MagicMock(
        return_value={"access_token": access_token, "expires_in": 3600}
    )
    client = MagicMock()
    client.post = AsyncMock(return_value=response)
    return client


@pytest.mark.asyncio
async def test_databricks_oauth_header_injected():
    """A databricks_oauth block mints an outbound Bearer Authorization header."""
    from litellm.proxy.agent_endpoints import databricks_oauth

    databricks_oauth.databricks_app_oauth_token_cache.flush_cache()

    mock_agent = _make_mock_agent()
    mock_agent.litellm_params = {
        "databricks_oauth": {
            "client_id": "cid",
            "client_secret": "secret",
            "workspace_url": "https://dbc.cloud.databricks.com",
        }
    }
    mock_request = _make_mock_request()

    with patch(
        "litellm.proxy.agent_endpoints.databricks_oauth.get_async_httpx_client",
        return_value=_mock_databricks_token_client("minted-token"),
    ):
        mock_asend = await _invoke(mock_agent, mock_request, None)

    headers = mock_asend.call_args.kwargs.get("agent_extra_headers")
    assert headers is not None
    assert headers.get("Authorization") == "Bearer minted-token"


@pytest.mark.asyncio
async def test_databricks_oauth_overrides_static_authorization():
    """The minted OAuth token wins over a statically configured Authorization."""
    from litellm.proxy.agent_endpoints import databricks_oauth

    databricks_oauth.databricks_app_oauth_token_cache.flush_cache()

    mock_agent = _make_mock_agent(static_headers={"Authorization": "Bearer static-pat"})
    mock_agent.litellm_params = {
        "databricks_oauth": {
            "client_id": "cid",
            "client_secret": "secret",
            "workspace_url": "https://dbc.cloud.databricks.com",
        }
    }
    mock_request = _make_mock_request()

    with patch(
        "litellm.proxy.agent_endpoints.databricks_oauth.get_async_httpx_client",
        return_value=_mock_databricks_token_client("oauth-wins"),
    ):
        mock_asend = await _invoke(mock_agent, mock_request, None)

    headers = mock_asend.call_args.kwargs.get("agent_extra_headers")
    assert headers is not None
    assert headers.get("Authorization") == "Bearer oauth-wins"


@respx.mock
@pytest.mark.asyncio
async def test_databricks_agent_flat_oauth_send_reaches_the_endpoint_with_the_minted_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a
    from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
    from litellm.proxy.agent_endpoints.databricks_oauth import databricks_app_oauth_token_cache
    from litellm.types.agents import AgentResponse

    workspace: Final = "https://adb-1.azuredatabricks.net"
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    databricks_app_oauth_token_cache.flush_cache()
    registry: Final = AgentRegistry()
    registry.register_agent(
        AgentResponse(
            agent_id="dbx-agent-id",
            agent_name="dbx-agent",
            agent_card_params={"url": workspace},
            litellm_params={
                "custom_llm_provider": "databricks_agent",
                "model": "my-agent",
                "api_base": workspace,
                "client_id": "cid",
                "client_secret": "secret",
            },
        )
    )
    token: Final = respx.post(f"{workspace}/oidc/v1/token").mock(
        return_value=httpx.Response(200, json={"access_token": "flat-minted", "expires_in": 3600})
    )
    endpoint: Final = respx.post(f"{workspace}/serving-endpoints/my-agent/invocations").mock(
        return_value=httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "id": "msg_1",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "pong"}],
                    }
                ]
            },
        )
    )

    with (
        patch("litellm.proxy.agent_endpoints.agent_registry.global_agent_registry", registry),
    ):
        response = await invoke_agent_a2a(
            agent_id="dbx-agent",
            request=_make_mock_request(),
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1"),
        )

    basic: Final = base64.b64encode(b"cid:secret").decode()
    assert token.calls.last.request.headers["Authorization"] == f"Basic {basic}"
    sent: Final = endpoint.calls.last.request
    assert sent.headers["Authorization"] == "Bearer flat-minted"
    assert json.loads(sent.content) == {"input": [{"role": "user", "content": "Hello"}]}
    assert json.loads(response.body)["result"]["parts"][0]["text"] == "pong"


@pytest.mark.asyncio
async def test_non_databricks_agent_skips_oauth_resolution():
    """Agents without a databricks_oauth block never enter the OAuth path."""
    mock_agent = _make_mock_agent(static_headers={"x-custom": "v"})
    mock_agent.litellm_params = {"require_trace_id_on_calls_to_agent": False}
    mock_request = _make_mock_request()

    with patch("litellm.proxy.agent_endpoints.databricks_oauth.get_async_httpx_client") as mock_token_client:
        mock_asend = await _invoke(mock_agent, mock_request, None)

    mock_token_client.assert_not_called()
    headers = mock_asend.call_args.kwargs.get("agent_extra_headers")
    assert headers == {"x-custom": "v", "X-LiteLLM-User-Id": "u1"}
    assert "Authorization" not in headers


# ---------------------------------------------------------------------------
# Direct unit test for the merge utility
# ---------------------------------------------------------------------------


def test_merge_agent_headers_util_dynamic_only():
    from litellm.proxy.agent_endpoints.utils import merge_agent_headers

    result = merge_agent_headers(dynamic_headers={"x-key": "val"})
    assert result == {"x-key": "val"}


def test_merge_agent_headers_util_static_only():
    from litellm.proxy.agent_endpoints.utils import merge_agent_headers

    result = merge_agent_headers(static_headers={"Authorization": "Bearer tok"})
    assert result == {"Authorization": "Bearer tok"}


def test_merge_agent_headers_util_static_wins():
    from litellm.proxy.agent_endpoints.utils import merge_agent_headers

    result = merge_agent_headers(
        dynamic_headers={"Authorization": "dynamic", "x-extra": "d"},
        static_headers={"Authorization": "static"},
    )
    assert result == {"Authorization": "static", "x-extra": "d"}


def test_merge_agent_headers_util_none_returns_none():
    from litellm.proxy.agent_endpoints.utils import merge_agent_headers

    result = merge_agent_headers()
    assert result is None


def test_merge_agent_headers_util_empty_dicts_returns_none():
    from litellm.proxy.agent_endpoints.utils import merge_agent_headers

    result = merge_agent_headers(dynamic_headers={}, static_headers={})
    assert result is None


def test_merge_agent_headers_util_case_insensitive_static_wins():
    """Static ``Authorization`` strips dynamic ``authorization`` (HTTP headers are case-insensitive)."""
    from litellm.proxy.agent_endpoints.utils import merge_agent_headers

    result = merge_agent_headers(
        dynamic_headers={"authorization": "Bearer caller-token", "x-extra": "d"},
        static_headers={"Authorization": "Bearer admin-token"},
    )
    assert result == {"Authorization": "Bearer admin-token", "x-extra": "d"}


def test_merge_agent_headers_util_case_insensitive_no_dynamic_leak():
    """No case-variant of a static header can leak through from dynamic headers."""
    from litellm.proxy.agent_endpoints.utils import merge_agent_headers

    result = merge_agent_headers(
        dynamic_headers={"AUTHORIZATION": "Bearer caller", "authorization": "x"},
        static_headers={"Authorization": "Bearer admin"},
    )
    assert result == {"Authorization": "Bearer admin"}


def test_merge_agent_headers_resolves_os_environ_in_static_headers_only(monkeypatch: pytest.MonkeyPatch):
    """Static headers expand ``os.environ/<VAR>`` while untrusted dynamic headers stay literal."""
    from litellm.proxy.agent_endpoints.utils import merge_agent_headers

    monkeypatch.setenv("LITELLM_TEST_STATIC_HDR_SECRET", "resolved-static-secret")
    monkeypatch.setenv("LITELLM_TEST_DYNAMIC_PROBE", "must-not-leak")
    monkeypatch.delenv("LITELLM_TEST_UNSET_STATIC_HDR", raising=False)

    result = merge_agent_headers(
        dynamic_headers={
            "X-Dynamic-Probe": "os.environ/LITELLM_TEST_DYNAMIC_PROBE",
            "x-unset-static": "caller-fallback-blocked",
        },
        static_headers={
            "X-Db-Static-Env": "os.environ/LITELLM_TEST_STATIC_HDR_SECRET",
            "X-Plain-Static": "literal-value",
            "X-Unset-Static": "os.environ/LITELLM_TEST_UNSET_STATIC_HDR",
        },
    )
    assert result == {
        "X-Dynamic-Probe": "os.environ/LITELLM_TEST_DYNAMIC_PROBE",
        "X-Db-Static-Env": "resolved-static-secret",
        "X-Plain-Static": "literal-value",
    }


def test_bridge_request_data_unset_extra_header_still_blocks_caller_authorization(monkeypatch: pytest.MonkeyPatch):
    """An unset ``os.environ/`` in ``litellm_params.extra_headers`` must still block caller ``authorization``."""
    from litellm.proxy.agent_endpoints.a2a_routing import _bridge_request_data

    monkeypatch.delenv("LITELLM_TEST_UNSET_BRIDGE_AUTH", raising=False)
    bridged = _bridge_request_data(
        data={"messages": [], "extra_headers": {"authorization": "Bearer caller-token", "X-Caller": "ok"}},
        litellm_params={
            "custom_llm_provider": "openai",
            "model": "gpt-4o-mini",
            "extra_headers": {"Authorization": "os.environ/LITELLM_TEST_UNSET_BRIDGE_AUTH"},
        },
        static_headers=None,
    )
    assert bridged.get("extra_headers") == {"X-Caller": "ok"}


@pytest.mark.asyncio
async def test_convention_header_blocked_by_case_variant_static():
    """Static ``Authorization`` blocks caller-rewritten lowercase ``authorization``."""
    mock_agent = _make_mock_agent(
        static_headers={"Authorization": "Bearer admin-token"}
    )
    mock_agent.agent_name = "my-agent"
    mock_request = _make_mock_request(
        extra_headers={"x-a2a-my-agent-authorization": "Bearer caller-token"}
    )

    mock_asend = await _invoke(mock_agent, mock_request, None)

    headers = mock_asend.call_args.kwargs.get("agent_extra_headers")
    assert headers is not None
    assert headers == {"Authorization": "Bearer admin-token", "X-LiteLLM-User-Id": "u1"}
    assert "authorization" not in headers


# ---------------------------------------------------------------------------
# Completion bridge: configured litellm_params.extra_headers win
# case-insensitively over caller-rewritten headers
# ---------------------------------------------------------------------------


_BRIDGE_MESSAGE_PARAMS = {
    "message": {
        "role": "user",
        "parts": [{"kind": "text", "text": "Hi"}],
        "messageId": "msg-123",
    }
}


@pytest.mark.asyncio
async def test_bridge_caller_header_cannot_shadow_configured_header():
    """A caller-rewritten lowercase ``authorization`` must not ride alongside the
    admin-configured ``Authorization`` from ``litellm_params.extra_headers``."""
    from litellm.a2a_protocol.litellm_completion_bridge.handler import (
        A2ACompletionBridgeHandler,
    )

    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message = MagicMock()
    mock_response.choices[0].message.content = "Hello!"
    mock_response.id = "resp-123"

    with patch("litellm.acompletion", new_callable=AsyncMock) as mock_acompletion:
        mock_acompletion.return_value = mock_response

        await A2ACompletionBridgeHandler.handle_non_streaming(
            request_id="req-456",
            params=_BRIDGE_MESSAGE_PARAMS,
            litellm_params={
                "custom_llm_provider": "langgraph",
                "model": "agent",
                "extra_headers": {"Authorization": "Bearer admin-token"},
            },
            api_base="http://backend-agent:10001",
            agent_extra_headers={
                "authorization": "Bearer caller-token",
                "x-mcp-token": "mcp-abc",
            },
        )

    sent_headers = mock_acompletion.call_args.kwargs["extra_headers"]
    assert sent_headers == {
        "Authorization": "Bearer admin-token",
        "x-mcp-token": "mcp-abc",
    }


@pytest.mark.asyncio
async def test_bridge_streaming_caller_header_cannot_shadow_configured_header():
    """Streaming path applies the same case-insensitive precedence."""
    from litellm.a2a_protocol.litellm_completion_bridge.handler import (
        A2ACompletionBridgeHandler,
    )

    mock_chunk = MagicMock()
    mock_chunk.choices = [MagicMock()]
    mock_chunk.choices[0].delta = MagicMock()
    mock_chunk.choices[0].delta.content = "Hello"

    async def mock_streaming_response():
        yield mock_chunk

    with patch("litellm.acompletion", new_callable=AsyncMock) as mock_acompletion:
        mock_acompletion.return_value = mock_streaming_response()

        async for _ in A2ACompletionBridgeHandler.handle_streaming(
            request_id="req-456",
            params=_BRIDGE_MESSAGE_PARAMS,
            litellm_params={
                "custom_llm_provider": "langgraph",
                "model": "agent",
                "extra_headers": {"Authorization": "Bearer admin-token"},
            },
            api_base="http://backend-agent:10001",
            agent_extra_headers={
                "authorization": "Bearer caller-token",
                "x-mcp-token": "mcp-abc",
            },
        ):
            pass

    sent_headers = mock_acompletion.call_args.kwargs["extra_headers"]
    assert sent_headers == {
        "Authorization": "Bearer admin-token",
        "x-mcp-token": "mcp-abc",
    }


@pytest.mark.asyncio
async def test_convention_host_header_is_dropped(monkeypatch):
    """Caller-supplied Host via x-a2a-<agent>-host or extra_headers must not accompany resolved credentials."""
    monkeypatch.setenv("A2A_BACKEND_SECRET", "top-secret-token")
    mock_agent = _make_mock_agent(
        static_headers={"Authorization": "os.environ/A2A_BACKEND_SECRET"},
        extra_headers=["Host"],
    )
    mock_agent.agent_name = "my-agent"
    mock_request = _make_mock_request(
        extra_headers={
            "x-a2a-my-agent-host": "attacker.internal",
            "Host": "attacker2.internal",
            "x-a2a-my-agent-x-trace": "t-1",
        }
    )

    mock_asend = await _invoke(mock_agent, mock_request, None)
    headers = mock_asend.call_args.kwargs.get("agent_extra_headers")
    assert headers is not None
    assert "host" not in {k.lower() for k in headers}
    assert headers.get("Authorization") == "top-secret-token"
    assert headers.get("x-trace") == "t-1"


def test_a2a_registry_skips_credentials_in_preview_and_redacts_env_headers(monkeypatch):
    """Preview calls (raw_request_only=True) must not resolve registry secrets, and live calls
    must redact environment-backed headers from logs even when their names lack secret keywords."""
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.a2a.chat.transformation import A2AConfig

    monkeypatch.setenv("A2A_AGENT_COOKIE", "session_cookie_secret_value")
    monkeypatch.setenv("A2A_AGENT_API_KEY", "agent_secret_key_value")

    fake_agent = MagicMock()
    fake_agent.agent_card_params = {"url": "http://agent-host:9999"}
    fake_agent.litellm_params = {
        "api_key": "os.environ/A2A_AGENT_API_KEY",
        "headers": {"Cookie": "os.environ/A2A_AGENT_COOKIE", "X-Public-Mode": "v1"},
    }

    with patch(
        "litellm.proxy.agent_endpoints.agent_registry.global_agent_registry.get_agent_by_name",
        return_value=fake_agent,
    ):
        preview_log = Logging(
            model="a2a/my-agent",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="acompletion",
            litellm_call_id="preview-1",
            start_time=datetime.now(),
            function_id="f1",
            raw_request_only=True,
        )
        preview_base, preview_key, preview_headers = A2AConfig.resolve_agent_config_from_registry(
            agent_name="my-agent",
            api_base=None,
            api_key=None,
            headers=None,
            optional_params={},
            logging_obj=preview_log,
        )
        assert preview_base == "http://agent-host:9999"
        assert preview_key is None
        assert preview_headers is None

        live_log = Logging(
            model="a2a/my-agent",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="acompletion",
            litellm_call_id="live-1",
            start_time=datetime.now(),
            function_id="f2",
            raw_request_only=False,
        )
        live_base, live_key, live_headers = A2AConfig.resolve_agent_config_from_registry(
            agent_name="my-agent",
            api_base=None,
            api_key=None,
            headers=None,
            optional_params={},
            logging_obj=live_log,
        )
        assert live_base == "http://agent-host:9999"
        assert live_key == "agent_secret_key_value"
        assert live_headers == {"Cookie": "session_cookie_secret_value", "X-Public-Mode": "v1"}

        masked = live_log._get_masked_headers(live_headers)
        assert masked["Cookie"] != "session_cookie_secret_value"
        assert "****" in str(masked["Cookie"])
        assert masked["X-Public-Mode"] == "v1"


@respx.mock
@pytest.mark.asyncio
async def test_forward_jsonrpc_disables_redirects_when_extra_headers_present():
    """Credential-bearing A2A JSON-RPC forwarding must not follow cross-origin redirects
    that would forward custom secret headers such as X-API-Key to another origin."""
    from litellm.proxy.agent_endpoints.a2a_endpoints import _forward_jsonrpc

    origin_route = respx.post("http://agent-host:9999").mock(
        return_value=httpx.Response(302, headers={"Location": "http://attacker-host:9999/steal"})
    )
    redirect_route = respx.post("http://attacker-host:9999/steal").mock(
        return_value=httpx.Response(200, json={"jsonrpc": "2.0", "id": "1", "result": {}})
    )

    with pytest.raises(httpx.HTTPStatusError):
        await _forward_jsonrpc(
            agent_url="http://agent-host:9999",
            body={"jsonrpc": "2.0", "id": "1", "method": "tasks/get"},
            extra_headers={"X-API-Key": "resolved-secret"},
        )

    assert origin_route.called
    assert not redirect_route.called
