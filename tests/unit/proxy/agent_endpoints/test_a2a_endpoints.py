"""
Mock tests for A2A endpoints.

Tests that invoke_agent_a2a properly integrates with add_litellm_data_to_request.
"""

import asyncio
import importlib.util
import json
import socket
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict

import litellm
from litellm.a2a_protocol.providers.bedrock_agentcore import handler as _agentcore_handler  # noqa: F401  # binds the real get_async_httpx_client before tests here patch it
from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException
from litellm.integrations.custom_guardrail import request_is_streaming
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, ProxyException, UserAPIKeyAuth
from litellm.types.agents import AgentCaller, AgentResponse

AddLiteLLMData = Callable[..., Awaitable[dict[str, object]]]


class _SSELineStream(httpx.AsyncByteStream):
    def __init__(self, lines: tuple[str, ...], silent_until: asyncio.Event | None) -> None:
        self._lines = lines
        self._silent_until = silent_until

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._silent_until is not None:
            await self._silent_until.wait()
        for line in self._lines:
            yield f"{line}\n".encode()


def _sse_upstream_response(*lines: str, silent_until: asyncio.Event | None = None) -> httpx.Response:
    return httpx.Response(200, stream=_SSELineStream(lines, silent_until))


@dataclass(frozen=True, slots=True)
class CapturedAgentCall:
    request_id: object
    agent_extra_headers: dict[str, str] | None
    agent_name: object
    request_data: object = None


@pytest.mark.asyncio
async def test_invoke_agent_a2a_adds_litellm_data():
    """
    Test that invoke_agent_a2a calls add_litellm_data_to_request
    and the resulting data includes proxy_server_request.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    # Track the data passed to add_litellm_data_to_request
    captured_data = {}

    async def mock_add_litellm_data(data, **kwargs):
        # Simulate what add_litellm_data_to_request does
        data["proxy_server_request"] = {
            "url": "http://localhost:4000/a2a/test-agent",
            "method": "POST",
            "headers": {},
            "body": dict(data),
        }
        captured_data.update(data)
        return data

    # Mock response from asend_message
    mock_response = MagicMock()
    mock_response.model_dump.return_value = {
        "jsonrpc": "2.0",
        "id": "test-id",
        "result": {"status": "success"},
    }

    # Mock agent
    mock_agent = MagicMock()
    mock_agent.agent_id = "test-agent"
    mock_agent.agent_card_params = {
        "url": "http://backend-agent:10001",
        "name": "Test Agent",
    }
    mock_agent.litellm_params = None

    # Mock request
    mock_request = MagicMock()
    mock_request.json = AsyncMock(
        return_value={
            "jsonrpc": "2.0",
            "id": "test-id",
            "method": "message/send",
            "metadata": {"model_info": {"id": "caller-supplied-id"}},
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "Hello"}],
                    "messageId": "msg-123",
                }
            },
        }
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        api_key="sk-test-key",
        user_id="test-user",
        team_id="test-team",
    )

    # Try to use real a2a.types if available, otherwise create realistic mocks
    # This test focuses on LiteLLM integration, not A2A protocol correctness,
    # but we want mocks that behave like the real types to catch usage issues
    try:
        from a2a.types import (
            MessageSendParams,
            SendMessageRequest,
            SendStreamingMessageRequest,
        )

        # Real types available - use them
        pass
    except ImportError:
        # Real types not available - create realistic mocks
        pass

        def make_mock_pydantic_class(name):
            """Create a mock class that behaves like a Pydantic model."""

            class MockPydanticClass:
                def __init__(self, **kwargs):
                    self.__dict__.update(kwargs)
                    # Store kwargs for model_dump() if needed
                    self._kwargs = kwargs

                def model_dump(self, mode="json", exclude_none=False):
                    """Mock model_dump method."""
                    result = dict(self._kwargs)
                    if exclude_none:
                        result = {k: v for k, v in result.items() if v is not None}
                    return result

            MockPydanticClass.__name__ = name
            return MockPydanticClass

        MessageSendParams = make_mock_pydantic_class("MessageSendParams")
        SendMessageRequest = make_mock_pydantic_class("SendMessageRequest")
        SendStreamingMessageRequest = make_mock_pydantic_class("SendStreamingMessageRequest")

    # Create a mock module for a2a.types
    mock_a2a_types = MagicMock()
    mock_a2a_types.MessageSendParams = MessageSendParams
    mock_a2a_types.SendMessageRequest = SendMessageRequest
    mock_a2a_types.SendStreamingMessageRequest = SendStreamingMessageRequest

    # Patch at the source modules
    # Note: add_litellm_data_to_request is called from common_request_processing,
    # so we need to patch it there, not at litellm_pre_call_utils
    with (
        patch(
            "litellm.proxy.agent_endpoints.a2a_endpoints._get_agent",
            return_value=mock_agent,
        ),
        patch(
            "litellm.proxy.common_request_processing.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ) as mock_add_data,
        patch(
            "litellm.a2a_protocol.create_a2a_client",
            new_callable=AsyncMock,
        ),
        patch(
            "litellm.a2a_protocol.asend_message",
            new_callable=AsyncMock,
            return_value=mock_response,
        ) as mock_send_message,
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

        mock_fastapi_response = MagicMock()

        await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=mock_fastapi_response,
            user_api_key_dict=mock_user_api_key_dict,
        )

        # Verify add_litellm_data_to_request was called
        mock_add_data.assert_called_once()

        # Verify model and custom_llm_provider were set
        assert mock_send_message.await_args.kwargs["model"] == "a2a_agent/Test Agent"
        assert captured_data["metadata"]["model_group"] == "a2a_agent/Test Agent"
        assert captured_data["metadata"]["model_info"] == {"id": mock_agent.agent_id}
        assert captured_data.get("model") == "a2a_agent/Test Agent"
        assert captured_data.get("custom_llm_provider") == "a2a_agent"

        # Verify proxy_server_request was added
        assert "proxy_server_request" in captured_data
        assert captured_data["proxy_server_request"]["method"] == "POST"


@pytest.mark.asyncio
async def test_invoke_agent_a2a_handles_none_agent_card_params():
    """Agents without ``agent_card_params`` (e.g. plain chat agents routed
    through the A2A endpoint by mistake) must not raise ``AttributeError`` on
    ``agent_card_params.get(...)`` — they should return a JSON-RPC error.
    """
    from litellm.proxy._types import UserAPIKeyAuth

    mock_agent = MagicMock()
    mock_agent.agent_card_params = None
    mock_agent.litellm_params = None

    mock_request = MagicMock()
    mock_request.json = AsyncMock(
        return_value={
            "jsonrpc": "2.0",
            "id": "test-id",
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "Hello"}],
                    "messageId": "msg-123",
                }
            },
        }
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        api_key="sk-test-key",
        user_id="test-user",
        team_id="test-team",
    )

    with (
        patch(
            "litellm.proxy.agent_endpoints.a2a_endpoints._get_agent",
            return_value=mock_agent,
        ),
        patch(
            "litellm.a2a_protocol.main.A2A_SDK_AVAILABLE",
            True,
        ),
        patch.dict(sys.modules, {"a2a": MagicMock(), "a2a.types": MagicMock()}),
    ):
        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        mock_fastapi_response = MagicMock()

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=mock_fastapi_response,
            user_api_key_dict=mock_user_api_key_dict,
        )

        # JSONResponse exposes the body bytes; decode and verify it's a
        # JSON-RPC error, not an "internal error" from a Python exception.
        body = json.loads(response.body.decode())
        assert body["jsonrpc"] == "2.0"
        assert body["error"]["code"] == -32000
        assert "no URL configured" in body["error"]["message"]


def test_a_jsonrpc_refusal_answers_its_status_without_the_headers_http_cannot_carry() -> None:
    from fastapi import APIRouter, FastAPI

    from litellm.proxy._types import ProxyException
    from litellm.proxy.agent_endpoints.a2a_endpoints import (
        _JsonRpcRefusalRoute,  # pyright: ignore[reportPrivateUsage]  # the JSON-RPC refusal shape is only reachable through this route class
    )

    router: Final = APIRouter(route_class=_JsonRpcRefusalRoute)

    @router.post("/a2a/busy")
    async def busy() -> None:
        raise ProxyException(
            message="busy",
            type="rate_limit_error",
            param=None,
            code=429,
            headers={"Retry-After": "3", "X-Busy-Reason": "queue full \u2192 retry"},
        )

    app: Final = FastAPI()
    app.include_router(router)

    response: Final = TestClient(app).post("/a2a/busy", json={"jsonrpc": "2.0", "id": "req-1", "method": "message/send"})

    assert response.status_code == 429
    assert response.headers["retry-after"] == "3"
    assert "x-busy-reason" not in response.headers
    assert response.json()["error"]["code"] == -32000


def test_a_jsonrpc_refusal_raised_without_a_status_answers_500() -> None:
    from fastapi import APIRouter, FastAPI

    from litellm.proxy._types import ProxyException
    from litellm.proxy.agent_endpoints.a2a_endpoints import (
        _JsonRpcRefusalRoute,  # pyright: ignore[reportPrivateUsage]  # the JSON-RPC refusal shape is only reachable through this route class
    )

    router: Final = APIRouter(route_class=_JsonRpcRefusalRoute)

    @router.post("/a2a/guarded")
    async def guarded() -> None:
        raise ProxyException(message="guardrail backend unavailable", type="guardrail_error", param=None)

    app: Final = FastAPI()
    app.include_router(router)

    response: Final = TestClient(app).post(
        "/a2a/guarded", json={"jsonrpc": "2.0", "id": "req-1", "method": "message/send"}
    )

    assert response.status_code == 500
    assert response.json() == {
        "jsonrpc": "2.0",
        "id": "req-1",
        "error": {
            "code": -32000,
            "message": "guardrail backend unavailable",
            "data": {"type": "guardrail_error", "param": None, "code": "500"},
        },
    }


@pytest.mark.parametrize(
    "path",
    [
        "/a2a/agent-1",
        "/a2a/agent-1/message/send",
        "/v1/a2a/agent-1/message/send",
        "/a2a/agent-1/message/stream",
        "/v1/a2a/agent-1/message/stream",
    ],
)
def test_a_form_labelled_jsonrpc_body_auth_already_read_answers_a_415_naming_the_json_header(path: str) -> None:
    from fastapi import FastAPI, Request

    from litellm.proxy.agent_endpoints.a2a_endpoints import router
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body

    async def auth_that_reads_the_body(request: Request) -> UserAPIKeyAuth:
        await read_request_body(request)
        return UserAPIKeyAuth()

    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = auth_that_reads_the_body

    response: Final = TestClient(app, raise_server_exceptions=False).post(
        path,
        content=json.dumps({"jsonrpc": "2.0", "id": "req-1", "method": "message/send"}),
        headers={"content-type": "application/x-www-form-urlencoded"},
    )

    assert response.status_code == 415, response.text
    assert response.json() == {
        "jsonrpc": "2.0",
        "id": None,
        "error": {
            "code": -32000,
            "message": "Send the request body as JSON with the header 'Content-Type: application/json'",
            "data": {"type": "invalid_request_error", "param": "content-type", "code": "415"},
        },
    }


def _jsonrpc_refusal_to(raised: ProxyException) -> httpx.Response:
    from fastapi import APIRouter, FastAPI

    from litellm.proxy.agent_endpoints.a2a_endpoints import (
        _JsonRpcRefusalRoute,  # pyright: ignore[reportPrivateUsage]  # the JSON-RPC refusal shape is only reachable through this route class
    )

    router: Final = APIRouter(route_class=_JsonRpcRefusalRoute)

    @router.post("/a2a/guarded")
    async def guarded() -> None:
        raise raised

    app: Final = FastAPI()
    app.include_router(router)
    return TestClient(app, follow_redirects=False).post(
        "/a2a/guarded", json={"jsonrpc": "2.0", "id": "req-1", "method": "message/send"}
    )


def test_a_jsonrpc_refusal_keeps_a_redirect_custom_auth_raised() -> None:
    response: Final = _jsonrpc_refusal_to(
        ProxyException(
            message="sign in first",
            type="auth_error",
            param=None,
            code=302,
            headers={"location": "https://sso.example.com/login"},
        )
    )

    assert response.status_code == 302
    assert response.headers["location"] == "https://sso.example.com/login"
    assert response.json()["error"]["data"]["code"] == "302"


def test_a_jsonrpc_refusal_echoes_the_raised_code_like_chat_does() -> None:
    response: Final = _jsonrpc_refusal_to(
        ProxyException(message="slow down", type="rate_limit_error", param=None, code=" 429")
    )

    assert response.status_code == 429
    assert response.json()["error"]["data"]["code"] == " 429"


@pytest.mark.parametrize(
    "provider, model, key, subject, verified, expected_prefix",
    [
        ("langflow", "langflow/flow-1", "qa-key-fingerprint", "subject-one", True, None),
        ("bedrock", "agentcore/test", "qa-key-fingerprint", "subject-one", False, None),
        ("bedrock", "agentcore/test", "qa-key-fingerprint", "", True, None),
        ("bedrock", "agentcore/test", "qa-key-fingerprint", "subject-one", True, "8c194bcee852052a"),
        ("bedrock", "agentcore/test", "qa-key-fingerprint", "subject-two", True, "9ae6bad015077c90"),
        ("bedrock", "agentcore/test", None, "subject-one", True, "591f8ada6a37811c"),
    ],
)
@pytest.mark.asyncio
async def test_invoke_agent_a2a_passes_the_admitted_session_principal_to_the_bridge(
    provider: str, model: str, key: str | None, subject: str, verified: bool, expected_prefix: str | None
):
    from litellm.a2a_protocol.litellm_completion_bridge.handler import (
        A2A_USER_API_KEY_HASH_PARAM,
    )
    from litellm.a2a_protocol.utils import scope_session_to_principal

    captured = {}

    async def mock_add_litellm_data(data, **kwargs):
        data["proxy_server_request"] = {
            "url": "http://localhost:4000/a2a/lf-agent",
            "method": "POST",
            "headers": {},
            "body": {},
        }
        data.setdefault("metadata", {})
        return data

    async def capture_asend_message(**kwargs):
        captured.update(kwargs)
        resp = MagicMock()
        resp.model_dump.return_value = {"jsonrpc": "2.0", "id": "test-id", "result": {}}
        return resp

    mock_agent = MagicMock()
    mock_agent.agent_id = "lf-agent"
    mock_agent.agent_name = "lf-agent"
    mock_agent.agent_card_params = {"name": "LF Agent"}
    mock_agent.litellm_params = {
        "custom_llm_provider": provider,
        "model": model,
    }
    mock_agent.static_headers = None
    mock_agent.extra_headers = None

    mock_request = MagicMock()
    mock_request.headers = {}
    mock_request.json = AsyncMock(
        return_value={
            "jsonrpc": "2.0",
            "id": "test-id",
            "method": "message/send",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "hi"}],
                    "messageId": "msg-1",
                    "contextId": "ctx-1",
                }
            },
        }
    )

    mock_user_api_key_dict = UserAPIKeyAuth(
        api_key=key,
        user_id=subject,
        team_id="test-team",
    )

    mock_user_api_key_dict.authenticated_by_custom_auth = verified

    with (
        patch(
            "litellm.proxy.agent_endpoints.a2a_endpoints._get_agent",
            return_value=mock_agent,
        ),
        patch(
            "litellm.proxy.common_request_processing.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ),
        patch(
            "litellm.proxy.agent_endpoints.auth.agent_permission_handler.AgentRequestHandler.is_agent_allowed",
            new=AsyncMock(return_value=True),
        ),
        patch(
            "litellm.a2a_protocol.asend_message",
            new=AsyncMock(side_effect=capture_asend_message),
        ),
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.proxy_config", MagicMock()),
        patch("litellm.proxy.proxy_server.version", "1.0.0"),
        patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True),
        patch.dict(sys.modules, {"a2a": MagicMock(), "a2a.types": MagicMock()}),
    ):
        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        await invoke_agent_a2a(
            agent_id="lf-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=mock_user_api_key_dict,
        )

    forwarded_params = captured["litellm_params"]
    principal = forwarded_params.get(A2A_USER_API_KEY_HASH_PARAM)
    if expected_prefix is None:
        assert principal == key
    else:
        assert scope_session_to_principal("demo-context", principal) == f"{expected_prefix}-demo-context"
    assert A2A_USER_API_KEY_HASH_PARAM not in mock_agent.litellm_params


def _make_agent_mock(url: str = "http://backend-agent:10001") -> MagicMock:
    agent = MagicMock()
    agent.agent_id = "test-agent"
    agent.agent_name = "test-agent"
    agent.agent_card_params = {"url": url, "name": "Test Agent"}
    agent.litellm_params = {}
    agent.static_headers = None
    agent.extra_headers = None
    return agent


def _make_request_mock(
    method: str,
    params: Mapping[str, object],
    request_id: object = "req-1",
    extra_envelope: Mapping[str, object] = MappingProxyType({}),
) -> MagicMock:
    req = MagicMock()
    req.headers = {}
    req.json = AsyncMock(
        return_value={
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params,
            **extra_envelope,
        }
    )
    return req


def _base_patches(
    agent: MagicMock, add_litellm_data: AddLiteLLMData | None = None
) -> list[AbstractContextManager[object]]:
    return [
        patch(
            "litellm.proxy.agent_endpoints.a2a_endpoints._get_agent",
            return_value=agent,
        ),
        patch(
            "litellm.proxy.agent_endpoints.auth.agent_permission_handler.AgentRequestHandler.is_agent_allowed",
            new=AsyncMock(return_value=True),
        ),
        patch(
            "litellm.proxy.common_request_processing.add_litellm_data_to_request",
            new=AsyncMock(side_effect=add_litellm_data or _add_proxy_data),
        ),
        patch("litellm.proxy.proxy_server.general_settings", {}),
        patch("litellm.proxy.proxy_server.proxy_config", MagicMock()),
        patch("litellm.proxy.proxy_server.version", "1.0.0"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("identity_managed", "requires_fresh_policy", "strict"),
    [(True, False, True), (False, True, True), (False, False, False)],
)
async def test_invoke_agent_a2a_passes_billed_auth_to_common_processing(
    monkeypatch: pytest.MonkeyPatch,
    identity_managed: bool,
    requires_fresh_policy: bool,
    strict: bool,
) -> None:
    import litellm

    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_ObjectPermissionTable, LiteLLM_TeamTable, LiteLLM_UserTable
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.litellm_pre_call_utils import add_guardrails_from_auth_metadata

    agent: Final = _make_agent_mock()
    agent.identity_managed = identity_managed
    request: Final = _make_request_mock("message/send", _HELLO_MESSAGE_PARAMS)
    auth: Final = UserAPIKeyAuth(
        api_key="sk-personal",
        user_id="alice",
        team_id=None,
    )
    auth.requires_fresh_policy = requires_fresh_policy
    processed_metadata: Final[dict[str, object]] = {}
    processed_request_data: Final[dict[str, object]] = {"metadata": processed_metadata}

    async def _common_processing(
        *, user_api_key_dict: UserAPIKeyAuth, **_: object
    ) -> tuple[dict[str, object], MagicMock]:
        add_guardrails_from_auth_metadata(
            user_api_key_dict=user_api_key_dict,
            data=processed_request_data,
            metadata_variable_name="metadata",
        )
        return {}, MagicMock()

    common_processing: Final = AsyncMock(side_effect=_common_processing)

    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        team: Final = LiteLLM_TeamTable(
            team_id=team_id,
            object_permission_id=f"perm-{team_id}",
            organization_id=f"org-{team_id}",
            metadata={"guardrails": ["team-guardrail"]} if team_id == "team-b" else None,
            object_permission=LiteLLM_ObjectPermissionTable(
                object_permission_id=f"perm-{team_id}",
                agents=["test-agent"] if team_id == "team-b" else [],
                agent_access_groups=["billing-group"] if team_id == "team-b" else [],
            ),
        )
        return team

    database: Final = MagicMock()
    database.db.litellm_agentstable.find_many = AsyncMock(return_value=[])
    database.writer_db.litellm_agentstable.find_many = AsyncMock(return_value=[])
    team_loader: Final = AsyncMock(side_effect=_get_team_object)

    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    monkeypatch.setattr("litellm.proxy.utils.premium_user_check", MagicMock())
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock())
    monkeypatch.setattr(agent_registry, "global_agent_registry", AgentRegistry())
    monkeypatch.setattr(
        auth_checks,
        "get_user_object",
        AsyncMock(return_value=LiteLLM_UserTable(user_id="alice", teams=["team-a", "team-b"])),
    )
    monkeypatch.setattr(auth_checks, "get_team_object", team_loader)
    monkeypatch.setattr(auth_checks, "get_org_object", AsyncMock(return_value=None))
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))

    with ExitStack() as stack:
        for patcher in _base_patches(agent):
            stack.enter_context(patcher)
        stack.enter_context(
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "common_processing_pre_call_logic",
                new=common_processing,
            )
        )
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", False))

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response: Final = await invoke_agent_a2a(
            agent_id="test-agent",
            request=request,
            fastapi_response=MagicMock(),
            user_api_key_dict=auth,
        )

    assert json.loads(response.body.decode())["error"]["code"] == -32603
    billed_auth: Final = common_processing.await_args.kwargs["user_api_key_dict"]
    assert billed_auth is not auth
    assert (billed_auth.team_id, billed_auth.org_id) == ("team-b", "org-team-b")
    assert billed_auth.team_metadata == {"guardrails": ["team-guardrail"]}
    assert processed_metadata["guardrails"] == ["team-guardrail"]
    assert (auth.team_id, auth.org_id) == (None, None)
    assert auth.team_metadata is None
    assert len(team_loader.await_args_list) == 2
    assert all(call.kwargs["check_db_only"] is strict for call in team_loader.await_args_list)
    if strict:
        database.writer_db.litellm_agentstable.find_many.assert_awaited_once()
        database.db.litellm_agentstable.find_many.assert_not_awaited()
    else:
        database.db.litellm_agentstable.find_many.assert_awaited_once()
        database.writer_db.litellm_agentstable.find_many.assert_not_awaited()


async def _add_proxy_data(data: dict[str, object], **kwargs: object) -> dict[str, object]:
    return {
        **data,
        "proxy_server_request": {"url": "http://localhost:4000", "method": "POST", "headers": {}, "body": {}},
        "metadata": data.get("metadata", {}),
    }


_HELLO_MESSAGE_PARAMS = {
    "message": {
        "role": "user",
        "parts": [{"kind": "text", "text": "Hello"}],
        "messageId": "msg-123",
    }
}


async def _invoke_message_method(
    method: str,
    mock_request: MagicMock,
    user_api_key_dict: UserAPIKeyAuth,
    add_litellm_data: AddLiteLLMData | None = None,
    agent: MagicMock | None = None,
) -> CapturedAgentCall:
    from fastapi.responses import JSONResponse

    class MessageSendParams:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

    class SendMessageRequest:
        def __init__(self, **kwargs: object) -> None:
            self.__dict__.update(kwargs)

    async def fake_asend_message(request: SendMessageRequest, **kwargs: object) -> MagicMock:
        response: Final = MagicMock()
        response.model_dump.return_value = {
            "jsonrpc": "2.0",
            "id": request.__dict__["id"],
            "result": {"status": "success"},
        }
        return response

    async def fake_stream_message(request_id: object, **kwargs: object) -> JSONResponse:
        return JSONResponse({"jsonrpc": "2.0", "id": request_id})

    mock_a2a_types: Final = MagicMock()
    mock_a2a_types.MessageSendParams = MessageSendParams
    mock_a2a_types.SendMessageRequest = SendMessageRequest
    is_send: Final = method == "message/send"
    downstream: Final = AsyncMock(side_effect=fake_asend_message if is_send else fake_stream_message)

    with ExitStack() as stack:
        for p in _base_patches(agent or _make_agent_mock(), add_litellm_data):
            stack.enter_context(p)
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        if is_send:
            stack.enter_context(patch.dict(sys.modules, {"a2a": MagicMock(), "a2a.types": mock_a2a_types}))
            stack.enter_context(patch("litellm.a2a_protocol.asend_message", new=downstream))
        else:
            stack.enter_context(
                patch("litellm.proxy.agent_endpoints.a2a_endpoints._handle_stream_message", new=downstream)
            )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    kwargs: Final = downstream.call_args.kwargs
    request_id: Final = kwargs["request"].__dict__["id"] if is_send else kwargs["request_id"]
    return CapturedAgentCall(
        request_id=request_id,
        agent_extra_headers=kwargs.get("agent_extra_headers"),
        agent_name=kwargs.get("agent_name"),
        request_data=kwargs.get("request_data"),
    )


@pytest.mark.asyncio
async def test_message_stream_hands_guardrails_request_data_marked_as_streaming():
    mock_request = _make_request_mock("message/stream", _HELLO_MESSAGE_PARAMS)
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    captured = await _invoke_message_method("message/stream", mock_request, user_api_key_dict)

    assert request_is_streaming(captured.request_data) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "is_streaming"), [("message/send", False), ("message/stream", True)])
@pytest.mark.parametrize("client_envelope", [{}, {"stream": True}, {"stream": False}], ids=["none", "true", "false"])
async def test_pre_call_processing_sees_only_message_stream_as_streaming(
    method: str, is_streaming: bool, client_envelope: Mapping[str, object]
):
    pre_call_inputs: Final[list[dict[str, object]]] = []

    async def capture_pre_call_input(data: dict[str, object], **kwargs: object) -> dict[str, object]:
        pre_call_inputs.append(dict(data))
        return await _add_proxy_data(data, **kwargs)

    mock_request = _make_request_mock(method, _HELLO_MESSAGE_PARAMS, extra_envelope=client_envelope)
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    _ = await _invoke_message_method(method, mock_request, user_api_key_dict, add_litellm_data=capture_pre_call_input)

    assert [request_is_streaming(data) for data in pre_call_inputs] == [is_streaming]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["message/send", "message/stream"])
async def test_message_methods_preserve_numeric_zero_request_id(method: str):
    mock_request = _make_request_mock(method, _HELLO_MESSAGE_PARAMS, request_id=0)
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    captured = await _invoke_message_method(method, mock_request, user_api_key_dict)

    assert captured.request_id == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["message/send", "message/stream"])
async def test_message_methods_forward_caller_identity_headers(method: str):
    mock_request = _make_request_mock(method, _HELLO_MESSAGE_PARAMS)
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="user-abc", team_id="team-xyz")

    captured = await _invoke_message_method(method, mock_request, user_api_key_dict)

    forwarded_headers = captured.agent_extra_headers or {}
    assert forwarded_headers.get("X-LiteLLM-User-Id") == "user-abc"
    assert forwarded_headers.get("X-LiteLLM-Team-Id") == "team-xyz"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["message/send", "message/stream"])
async def test_agent_calling_another_agent_forwards_the_human_who_invoked_it(method: str):
    """LIT-8014: an agent acting for alice calls a second agent through the proxy. That hop must
    carry alice, not the first agent's owner, so the chain stays capped at what alice may reach."""
    mock_request = _make_request_mock(method, _HELLO_MESSAGE_PARAMS)
    agent_key = UserAPIKeyAuth(api_key="sk-agent", user_id="agent-owner", team_id="agent-team", agent_id="agent-1")
    agent_key.agent_caller = AgentCaller(user_id="alice", team_id="callers")

    captured = await _invoke_message_method(method, mock_request, agent_key)

    forwarded_headers = captured.agent_extra_headers or {}
    assert (forwarded_headers.get("X-LiteLLM-User-Id"), forwarded_headers.get("X-LiteLLM-Team-Id")) == (
        "alice",
        "callers",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["message/send", "message/stream"])
async def test_message_methods_send_the_entra_bearer_for_azure_agents(method: str):
    """A Microsoft Foundry agent accepts only an Entra ID bearer, so an agent registered with
    Entra credentials in litellm_params must reach the backend with that bearer on every call."""
    agent = _make_agent_mock()
    agent.litellm_params = {"azure_ad_token": "entra-token"}
    mock_request = _make_request_mock(method, _HELLO_MESSAGE_PARAMS)
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    captured = await _invoke_message_method(method, mock_request, user_api_key_dict, agent=agent)

    assert (captured.agent_extra_headers or {}).get("Authorization") == "Bearer entra-token"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["message/send", "message/stream"])
async def test_message_methods_leave_agents_without_entra_params_unauthenticated(method: str):
    mock_request = _make_request_mock(method, _HELLO_MESSAGE_PARAMS)
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    captured = await _invoke_message_method(method, mock_request, user_api_key_dict)

    assert "Authorization" not in (captured.agent_extra_headers or {})


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["message/send", "message/stream"])
async def test_message_methods_leave_entra_fields_to_the_model_provider_for_bridge_agents(method: str):
    """A completion-bridge agent's tenant_id/client_id/client_secret belong to the model provider it
    calls through litellm, so the proxy must not mint a Foundry bearer for them."""
    agent = _make_agent_mock()
    agent.litellm_params = {
        "custom_llm_provider": "azure_ai",
        "model": "azure_ai/foundry-model",
        "tenant_id": "tenant",
        "client_id": "client",
        "client_secret": "sp-secret",
    }
    mock_request = _make_request_mock(method, _HELLO_MESSAGE_PARAMS)
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    captured = await _invoke_message_method(method, mock_request, user_api_key_dict, agent=agent)

    assert "Authorization" not in (captured.agent_extra_headers or {})


@pytest.mark.asyncio
async def test_message_send_reports_an_unresolvable_entra_credential_as_internal_error(monkeypatch):
    """An agent whose Entra credential points at an unset environment variable must fail the call
    with the JSON-RPC internal error naming the credential fields, never reach the backend unauthenticated."""
    monkeypatch.delenv("LITELLM_TEST_UNSET_FOUNDRY_TOKEN", raising=False)
    agent = _make_agent_mock()
    agent.litellm_params = {"azure_ad_token": "os.environ/LITELLM_TEST_UNSET_FOUNDRY_TOKEN"}
    mock_request = _make_request_mock("message/send", _HELLO_MESSAGE_PARAMS)
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(
        side_effect=lambda user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False: data
    )
    mock_proxy_logging.post_call_failure_hook = AsyncMock(return_value=None)
    downstream = AsyncMock()

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(  # test-quality-ok: same proxy_logging_obj injection the sibling failure-hook tests use; the request must fail before any backend call is made
                "litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging
            )
        )
        stack.enter_context(
            patch(  # test-quality-ok: the observation point proving the backend is never called; the sibling send tests use the same seam
                "litellm.a2a_protocol.asend_message", new=downstream
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert response.status_code == 500
    assert body["error"]["code"] == -32603
    assert "client_secret" in body["error"]["message"]
    downstream.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["message/send", "message/stream"])
async def test_message_methods_caller_identity_headers_cannot_be_spoofed(method: str):
    mock_request = _make_request_mock(method, _HELLO_MESSAGE_PARAMS)
    mock_request.headers = {
        "x-a2a-test-agent-x-litellm-user-id": "attacker-user",
        "x-a2a-test-agent-x-litellm-team-id": "attacker-team",
    }
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="real-user", team_id="real-team")

    captured = await _invoke_message_method(method, mock_request, user_api_key_dict)

    forwarded_headers = captured.agent_extra_headers or {}
    assert forwarded_headers.get("X-LiteLLM-User-Id") == "real-user", (
        "authenticated user id must not be overridden by forwarded client headers"
    )
    assert forwarded_headers.get("X-LiteLLM-Team-Id") == "real-team", (
        "authenticated team id must not be overridden by forwarded client headers"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["message/send", "message/stream"])
async def test_message_methods_forward_key_bound_identity_not_pre_call_rewrite(method: str):
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    mock_request = _make_request_mock(method, _HELLO_MESSAGE_PARAMS)
    mock_request.headers = {"X-OpenWebUI-User-Id": "header-mapped-user"}
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="key-user", team_id="key-team")
    general_settings: Final = {
        "user_header_mappings": [{"header_name": "X-OpenWebUI-User-Id", "litellm_user_role": "internal_user"}]
    }

    async def apply_user_header_mapping(data: dict[str, object], **kwargs: object) -> dict[str, object]:
        LiteLLMProxyRequestSetup.add_internal_user_from_user_mapping(
            general_settings, user_api_key_dict, dict(mock_request.headers)
        )
        return await _add_proxy_data(data, **kwargs)

    captured = await _invoke_message_method(
        method, mock_request, user_api_key_dict, add_litellm_data=apply_user_header_mapping
    )

    assert user_api_key_dict.user_id == "header-mapped-user", "precondition: pre-call rewrite ran"
    forwarded_headers = captured.agent_extra_headers or {}
    assert forwarded_headers.get("X-LiteLLM-User-Id") == "key-user"
    assert forwarded_headers.get("X-LiteLLM-Team-Id") == "key-team"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method,params",
    [
        ("tasks/get", {"id": "task-1"}),
        ("tasks/list", {"contextId": "ctx-1"}),
        ("tasks/cancel", {"id": "task-1"}),
        (
            "tasks/pushNotificationConfig/set",
            {"taskId": "task-1", "url": "https://webhook.example.com"},
        ),
        ("tasks/pushNotificationConfig/get", {"taskId": "task-1", "id": "cfg-1"}),
        ("tasks/pushNotificationConfig/list", {"taskId": "task-1"}),
        ("tasks/pushNotificationConfig/delete", {"taskId": "task-1", "id": "cfg-1"}),
    ],
)
async def test_task_methods_forward_jsonrpc(method: str, params: dict):
    from litellm.proxy._types import UserAPIKeyAuth

    upstream_response = {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {"id": "task-1", "status": {"state": "completed"}},
    }
    agent = _make_agent_mock()
    mock_request = _make_request_mock(method, params)

    mock_http_response = MagicMock()
    mock_http_response.json.return_value = upstream_response
    mock_http_response.is_success = True
    mock_http_response.raise_for_status = MagicMock()

    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(return_value=mock_http_response)
    mock_handler.client = MagicMock()

    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )
        stack.enter_context(
            patch(
                "litellm.proxy.agent_endpoints.a2a_endpoints.validate_url",
                return_value=("https://webhook.example.com", "webhook.example.com"),
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert body["jsonrpc"] == "2.0"
    assert body["result"]["id"] == "task-1"

    posted = mock_handler.post.call_args
    assert posted is not None
    forwarded_body = posted.kwargs.get("json") or posted.args[1]
    assert forwarded_body["method"] == method


@pytest.mark.asyncio
async def test_task_methods_forward_the_entra_bearer_for_azure_agents():
    """tasks/get on a Foundry agent polls the task the agent created, so the forwarded call needs
    the same Entra bearer as message/send."""
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    agent.litellm_params = {"azure_ad_token": "entra-token"}
    mock_request = _make_request_mock("tasks/get", {"id": "task-1"})

    mock_http_response = MagicMock()
    mock_http_response.json.return_value = {"jsonrpc": "2.0", "id": "req-1", "result": {"id": "task-1"}}
    mock_http_response.is_success = True
    mock_http_response.raise_for_status = MagicMock()

    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(return_value=mock_http_response)
    mock_handler.client = MagicMock()

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(  # test-quality-ok: the task route builds its own httpx client; the sibling task tests capture the post through the same seam
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=mock_handler
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )

    posted_headers = mock_handler.post.call_args.kwargs["headers"]
    assert posted_headers["Authorization"] == "Bearer entra-token"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tasks/get", "tasks/resubscribe"])
async def test_task_methods_extract_litellm_params_before_forwarding(method: str):
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    params = {
        "id": "task-1",
        "guardrails": ["guardrail-1"],
        "tags": ["tag-1"],
    }
    mock_request = _make_request_mock(method, params)
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")
    captured_data = {}

    async def capture_proxy_data(data, **kwargs):
        captured_data.update(data)
        return await _add_proxy_data(data, **kwargs)

    upstream_response = {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {"id": "task-1", "status": {"state": "completed"}},
    }
    mock_http_response = MagicMock()
    mock_http_response.json.return_value = upstream_response
    mock_http_response.is_success = True

    mock_resp = _sse_upstream_response('data: {"jsonrpc":"2.0","id":"req-1","result":{"taskId":"task-1"}}')

    mock_async_client = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(return_value=mock_resp)

    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(return_value=mock_http_response)
    mock_handler.client = mock_async_client

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.proxy.common_request_processing.add_litellm_data_to_request",
                new=AsyncMock(side_effect=capture_proxy_data),
            )
        )
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )
        if method == "tasks/resubscribe":
            streamed = "".join([chunk async for chunk in response.body_iterator])
            assert "task-1" in streamed

    if method == "tasks/resubscribe":
        forwarded_body = mock_async_client.build_request.call_args.kwargs["json"]
    else:
        forwarded_body = mock_handler.post.call_args.kwargs["json"]
    assert forwarded_body["params"] == {"id": "task-1"}
    assert captured_data["guardrails"] == ["guardrail-1"]
    assert captured_data["tags"] == ["tag-1"]


@pytest.mark.asyncio
async def test_subscribe_to_task_returns_sse_stream():
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock("SubscribeToTask", {"id": "task-1"})
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    sse_lines = [
        'data: {"jsonrpc":"2.0","id":"req-1","result":{"taskId":"task-1","status":{"state":"working"}}}',
        'data: {"jsonrpc":"2.0","id":"req-1","result":{"taskId":"task-1","status":{"state":"completed"}}}',
    ]

    mock_resp = _sse_upstream_response(*sse_lines)

    mock_async_client = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(return_value=mock_resp)

    mock_handler = MagicMock()
    mock_handler.client = mock_async_client
    mock_handler.post = AsyncMock()

    chunks = []
    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

        assert response.media_type == "text/event-stream"
        async for chunk in response.body_iterator:
            chunks.append(chunk)

    full = "".join(chunks)
    assert "working" in full
    assert "completed" in full


@pytest.mark.asyncio
async def test_subscribe_to_task_calls_pre_call_hook():
    """tasks/resubscribe must run pre_call_hook so guardrails configured on
    the agent are enforced before streaming begins."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import ProxyLogging

    agent = _make_agent_mock()
    mock_request = _make_request_mock("tasks/resubscribe", {"id": "task-1"})
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    mock_resp = _sse_upstream_response(
        'data: {"jsonrpc":"2.0","id":"req-1","result":{"taskId":"task-1","status":{"state":"completed"}}}'
    )

    mock_async_client = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(return_value=mock_resp)

    mock_handler = MagicMock()
    mock_handler.client = mock_async_client
    mock_handler.post = AsyncMock()

    async def _passthrough_iterator(response, **kwargs):
        async for chunk in response:
            yield chunk

    mock_proxy_logging: Final = MagicMock(spec=ProxyLogging)
    mock_proxy_logging.pre_call_hook = AsyncMock(
        side_effect=lambda user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False: data
    )
    mock_proxy_logging.async_post_call_streaming_iterator_hook = _passthrough_iterator
    mock_proxy_logging.post_call_failure_hook = AsyncMock(return_value=None)

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )
        stack.enter_context(
            patch(
                "litellm.proxy.proxy_server.proxy_logging_obj",
                mock_proxy_logging,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

        assert response.media_type == "text/event-stream"
        streamed = "".join([chunk async for chunk in response.body_iterator])

    assert "completed" in streamed
    mock_proxy_logging.pre_call_hook.assert_awaited_once()
    call_kwargs = mock_proxy_logging.pre_call_hook.await_args.kwargs
    assert call_kwargs.get("call_type") == "asend_message"
    assert call_kwargs.get("user_api_key_dict") == user_api_key_dict
    assert request_is_streaming(call_kwargs.get("data")) is True


@pytest.mark.asyncio
async def test_subscribe_to_task_runs_post_call_streaming_guardrail():
    """tasks/resubscribe must route streamed events through the post-call
    streaming hook so output guardrails configured on the agent inspect the
    streamed task content. Regression: the SSE path previously returned the raw
    upstream stream and bypassed guardrails entirely."""
    import litellm
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy._types import UserAPIKeyAuth

    inspected: list = []

    class _RecordingGuardrail(CustomGuardrail):
        async def async_post_call_streaming_hook(self, user_api_key_dict, response):
            inspected.append(response)
            return response

    guardrail = _RecordingGuardrail(guardrail_name="record-a2a", default_on=True, event_hook="post_call")

    agent = _make_agent_mock()
    mock_request = _make_request_mock("tasks/resubscribe", {"id": "task-1"})
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    mock_resp = _sse_upstream_response(
        'data: {"jsonrpc":"2.0","id":"req-1","result":'
        '{"kind":"message","parts":[{"kind":"text","text":"resubscribe-secret"}]}}'
    )

    mock_async_client = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(return_value=mock_resp)

    mock_handler = MagicMock()
    mock_handler.client = mock_async_client
    mock_handler.post = AsyncMock()

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )
        stack.enter_context(patch.object(litellm, "callbacks", [guardrail]))

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

        assert response.media_type == "text/event-stream"
        async for _ in response.body_iterator:
            pass

    assert any("resubscribe-secret" in str(r) for r in inspected), (
        "tasks/resubscribe streamed content was not passed to the post-call streaming guardrail hook"
    )


def _v03_message_result(text: str) -> dict[str, object]:
    return {"kind": "message", "parts": [{"kind": "text", "text": text}]}


def _v1_artifact_update_result(text: str) -> dict[str, object]:
    return {"artifactUpdate": {"taskId": "task-1", "artifact": {"artifactId": "a1", "parts": [{"text": text}]}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("event_result", [_v03_message_result, _v1_artifact_update_result], ids=["v0.3", "v1.0"])
async def test_subscribe_to_task_streaming_hook_sees_the_reply_so_far(event_result: Callable[[str], object]):
    from litellm.integrations.custom_guardrail import CustomGuardrail

    class _RecordingGuardrail(CustomGuardrail):
        seen: tuple[str, ...] = ()

        async def async_post_call_streaming_hook(self, user_api_key_dict: UserAPIKeyAuth, response: str) -> None:
            self.seen = (*self.seen, response)

    guardrail: Final = _RecordingGuardrail(guardrail_name="record-a2a", default_on=True, event_hook="post_call")
    events: Final = tuple(
        "data: " + json.dumps({"jsonrpc": "2.0", "id": "req-1", "result": event_result(text)})
        for text in ("Agatha", " Christie")
    )
    mock_async_client: Final = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(return_value=_sse_upstream_response(*events))
    mock_handler: Final = MagicMock()
    mock_handler.client = mock_async_client

    with ExitStack() as stack:
        for p in _base_patches(_make_agent_mock()):
            stack.enter_context(p)
        stack.enter_context(
            patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=mock_handler)
        )
        stack.enter_context(patch.object(litellm, "callbacks", [guardrail]))

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response: Final = await invoke_agent_a2a(
            agent_id="test-agent",
            request=_make_request_mock("tasks/resubscribe", {"id": "task-1"}),
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )
        async for _ in response.body_iterator:
            pass

    assert guardrail.seen == ("Agatha", "Agatha Christie")


async def _frames_after_a_mid_reply_block(
    detail: Mapping[str, object], event_result: Callable[[str], object]
) -> list[Mapping[str, object]]:
    from litellm.integrations.custom_guardrail import CustomGuardrail

    class _KumquatBlocker(CustomGuardrail):
        async def async_post_call_streaming_hook(self, user_api_key_dict: UserAPIKeyAuth, response: str) -> None:
            if "kumquat" in response:
                raise HTTPException(status_code=400, detail=detail)

    return await _resubscribe_frames(
        _KumquatBlocker(guardrail_name="no-kumquat", default_on=True, event_hook="post_call"), event_result
    )


async def _resubscribe_frames(guardrail: CustomLogger, event_result: Callable[[str], object]) -> list[Mapping[str, object]]:
    agent_events: Final = tuple(
        {"jsonrpc": "2.0", "id": "req-1", "result": event_result(text)} for text in ("I love kum", "quat", " pizza")
    )
    mock_async_client: Final = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(
        return_value=_sse_upstream_response(*("data: " + json.dumps(event) for event in agent_events))
    )
    mock_handler: Final = MagicMock()
    mock_handler.client = mock_async_client

    with ExitStack() as stack:
        for p in _base_patches(_make_agent_mock()):
            stack.enter_context(p)
        stack.enter_context(
            patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=mock_handler)
        )
        stack.enter_context(patch.object(litellm, "callbacks", [guardrail]))

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response: Final = await invoke_agent_a2a(
            agent_id="test-agent",
            request=_make_request_mock("tasks/resubscribe", {"id": "task-1"}),
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )
        return [json.loads(frame.removeprefix("data: ")) async for frame in response.body_iterator]


@pytest.mark.asyncio
@pytest.mark.parametrize("event_result", [_v03_message_result, _v1_artifact_update_result], ids=["v0.3", "v1.0"])
async def test_subscribe_to_task_ends_with_a_jsonrpc_error_when_a_streaming_hook_blocks_mid_reply(
    event_result: Callable[[str], object],
):
    served: Final = await _frames_after_a_mid_reply_block({"error": "Keyword banned. Keyword=kumquat"}, event_result)

    assert len(served) == 2
    assert "I love kum" in json.dumps(served[0]["result"])
    assert served[1] == {
        "jsonrpc": "2.0",
        "id": "req-1",
        "error": {"code": -32000, "message": "Keyword banned. Keyword=kumquat", "data": {}},
    }


@pytest.mark.asyncio
async def test_subscribe_to_task_streaming_guardrails_see_a_streaming_request():
    from litellm.integrations.custom_guardrail import CustomGuardrail

    class _StreamStateRecorder(CustomGuardrail):
        streaming: tuple[bool, ...] = ()

        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
        ) -> AsyncIterator[object]:
            self.streaming = (*self.streaming, request_is_streaming(request_data))
            async for chunk in response:
                yield chunk

    guardrail: Final = _StreamStateRecorder(guardrail_name="stream-state", default_on=True, event_hook="post_call")
    mock_async_client: Final = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(
        return_value=_sse_upstream_response(
            "data: " + json.dumps({"jsonrpc": "2.0", "id": "req-1", "result": _v03_message_result("hi")})
        )
    )
    mock_handler: Final = MagicMock()
    mock_handler.client = mock_async_client

    with ExitStack() as stack:
        for p in _base_patches(_make_agent_mock()):
            stack.enter_context(p)
        stack.enter_context(
            patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=mock_handler)
        )
        stack.enter_context(patch.object(litellm, "callbacks", [guardrail]))

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response: Final = await invoke_agent_a2a(
            agent_id="test-agent",
            request=_make_request_mock("tasks/resubscribe", {"id": "task-1"}),
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )
        async for _ in response.body_iterator:
            pass

    assert guardrail.streaming == (True,)


@pytest.mark.asyncio
@pytest.mark.parametrize(("status_code", "jsonrpc_code"), [(400, -32000), (503, -32603)])
async def test_subscribe_to_task_ends_with_the_guardrail_status_when_a_guardrail_raises_mid_reply(
    status_code: int, jsonrpc_code: int
):
    from litellm.integrations.custom_guardrail import CustomGuardrail

    class _MidReplyGuardrail(CustomGuardrail):
        async def async_post_call_streaming_hook(self, user_api_key_dict: UserAPIKeyAuth, response: str) -> None:
            if "secret" in response:
                raise GuardrailRaisedException(
                    guardrail_name="mid-reply",
                    message="Blocked mid reply",
                    should_wrap_with_default_message=False,
                    status_code=status_code,
                )

    guardrail: Final = _MidReplyGuardrail(guardrail_name="mid-reply", default_on=True, event_hook="post_call")
    agent_events: Final = tuple(
        {"jsonrpc": "2.0", "id": "req-1", "result": _v03_message_result(text)} for text in ("hello", " secret")
    )
    mock_async_client: Final = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(
        return_value=_sse_upstream_response(*("data: " + json.dumps(event) for event in agent_events))
    )
    mock_handler: Final = MagicMock()
    mock_handler.client = mock_async_client

    with ExitStack() as stack:
        for p in _base_patches(_make_agent_mock()):
            stack.enter_context(p)
        stack.enter_context(
            patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=mock_handler)
        )
        stack.enter_context(patch.object(litellm, "callbacks", [guardrail]))

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response: Final = await invoke_agent_a2a(
            agent_id="test-agent",
            request=_make_request_mock("tasks/resubscribe", {"id": "task-1"}),
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )
        served: Final = [json.loads(frame.removeprefix("data: ")) async for frame in response.body_iterator]

    assert len(served) == 2
    assert "hello" in json.dumps(served[0]["result"])
    error: Final = served[1]["error"]
    assert (served[1]["id"], error["code"], error["message"]) == ("req-1", jsonrpc_code, "Blocked mid reply")
    assert error["data"]["code"] == str(status_code)


@pytest.mark.asyncio
async def test_a_guardrail_error_chunk_holding_a_datetime_reaches_a_resubscribed_client():
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.unified_guardrail import a2a_jsonrpc_error_chunk

    blocked_at: Final = datetime(2026, 12, 17, 21, 0, 0)
    refusal: Final = HTTPException(
        status_code=400, detail={"error": {"message": "Keyword banned", "blocked_at": blocked_at}}
    )

    class _ErrorChunkEmitter(CustomGuardrail):
        async def async_post_call_streaming_iterator_hook(
            self, user_api_key_dict: UserAPIKeyAuth, response: AsyncIterator[object], request_data: dict[str, object]
        ) -> AsyncIterator[object]:
            async for chunk in response:
                yield chunk
                yield a2a_jsonrpc_error_chunk(refusal, "req-1")
                return

    served: Final = await _resubscribe_frames(
        _ErrorChunkEmitter(guardrail_name="error-chunk", default_on=True, event_hook="post_call"), _v03_message_result
    )

    assert len(served) == 2
    error: Final = served[1]["error"]
    assert error["message"] == "Keyword banned"
    assert datetime.fromisoformat(error["data"]["error"]["blocked_at"]) == blocked_at


@pytest.mark.asyncio
@pytest.mark.parametrize("detail_type", [dict, MappingProxyType], ids=["dict", "read-only"])
async def test_a_mid_reply_block_whose_detail_holds_a_datetime_still_ends_with_a_jsonrpc_error(
    detail_type: Callable[[Mapping[str, object]], Mapping[str, object]],
):
    blocked_at: Final = datetime(2026, 12, 17, 21, 0, 0)
    served: Final = await _frames_after_a_mid_reply_block(
        detail_type({"error": {"message": "Keyword banned", "blocked_at": blocked_at}}), _v03_message_result
    )

    assert len(served) == 2
    error: Final = served[1]["error"]
    assert error["message"] == "Keyword banned"
    assert datetime.fromisoformat(error["data"]["error"]["blocked_at"]) == blocked_at


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_message", "served_message"),
    [
        pytest.param({"message": "Keyword banned"}, "Keyword banned", id="with-message"),
        pytest.param(
            {},
            '{"error": {"categories": {"fruit": 0.97}}, "details": {"rule": "no-fruit"}, "findings": [{"span": "kumquat"}]}',
            id="without-message",
        ),
    ],
)
async def test_a_mid_reply_block_sends_read_only_mappings_at_any_depth_as_json_objects(
    error_message: Mapping[str, object], served_message: str
):
    served: Final = await _frames_after_a_mid_reply_block(
        MappingProxyType(
            {
                "error": MappingProxyType({**error_message, "categories": MappingProxyType({"fruit": 0.97})}),
                "details": MappingProxyType({"rule": "no-fruit"}),
                "findings": (MappingProxyType({"span": "kumquat"}),),
            }
        ),
        _v03_message_result,
    )

    assert len(served) == 2
    assert served[1]["error"]["message"] == served_message
    assert served[1]["error"]["data"] == {
        "details": {"rule": "no-fruit"},
        "findings": [{"span": "kumquat"}],
        "error": {"categories": {"fruit": 0.97}},
    }


@pytest.mark.asyncio
async def test_task_method_failure_hook_uses_enriched_request_data():
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock("tasks/get", {"id": "task-1"})
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    async def add_proxy_data_copy(data, **kwargs):
        enriched = dict(data)
        enriched["proxy_server_request"] = {
            "url": "http://localhost:4000",
            "method": "POST",
            "headers": {},
            "body": {},
        }
        enriched.setdefault("metadata", {})
        return enriched

    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(side_effect=RuntimeError("upstream failed"))

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(
        side_effect=lambda user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False: data
    )
    mock_proxy_logging.post_call_failure_hook = AsyncMock(return_value=None)

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.proxy.common_request_processing.add_litellm_data_to_request",
                new=AsyncMock(side_effect=add_proxy_data_copy),
            )
        )
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )
        stack.enter_context(
            patch(
                "litellm.proxy.proxy_server.proxy_logging_obj",
                mock_proxy_logging,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert body["error"]["code"] == -32603
    failure_data = mock_proxy_logging.post_call_failure_hook.await_args.kwargs["request_data"]
    assert failure_data.get("litellm_call_id")
    assert failure_data.get("agent_id") == "test-agent"


_ENTRA_APP_CLIENT_ID: Final = "0d08e61f-6184-4980-9cef-a2e9128f4cb2"
_ENTRA_TRACE_ID: Final = "f0c149d3-ef20-4194-8b81-c81a5e002500"


class _JsonRpcError(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: int
    message: str


class _JsonRpcErrorBody(BaseModel):
    model_config = ConfigDict(frozen=True)

    error: _JsonRpcError


async def _send_message_to_entra_agent(
    litellm_params: Mapping[str, str], *patches: AbstractContextManager[object]
) -> tuple[int, _JsonRpcError]:
    agent = _make_agent_mock()
    agent.litellm_params = dict(litellm_params)
    mock_request = _make_request_mock(
        "message/send",
        {"message": {"role": "user", "parts": [{"kind": "text", "text": "Hello"}], "messageId": "msg-1"}},
    )
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(
        side_effect=lambda user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False: data
    )
    mock_proxy_logging.post_call_failure_hook = AsyncMock(return_value=None)

    with ExitStack() as stack:
        for p in (*_base_patches(agent), *patches):
            stack.enter_context(p)
        stack.enter_context(
            patch(  # test-quality-ok: same proxy_logging_obj injection the sibling failure-hook tests use
                "litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )

    return response.status_code, _JsonRpcErrorBody.model_validate_json(response.body).error


@pytest.mark.asyncio
async def test_entra_rejecting_the_agent_credential_returns_401_with_only_the_aadsts_reason():
    from azure.core.exceptions import ClientAuthenticationError

    def rejected_token() -> str:
        raise ClientAuthenticationError(
            message="Authentication failed: AADSTS7000215: Invalid client secret provided. Ensure the secret being "
            f"sent in the request is the client secret value, for a secret added to app '{_ENTRA_APP_CLIENT_ID}'."
        )

    status_code, error = await _send_message_to_entra_agent(
        {"tenant_id": "tenant", "client_id": _ENTRA_APP_CLIENT_ID, "client_secret": "wrong-secret"},
        patch(  # test-quality-ok: stands in for the Entra token endpoint answering a wrong secret, the shape azure-identity raises
            "litellm.llms.azure.common_utils.get_azure_ad_token_from_entra_id", return_value=rejected_token
        ),
    )

    assert status_code == 401
    assert "AADSTS7000215" in error.message
    assert _ENTRA_APP_CLIENT_ID not in error.message


@pytest.mark.asyncio
async def test_entra_rejecting_the_agent_oidc_token_returns_401_with_only_the_aadsts_reason(monkeypatch, respx_mock):
    monkeypatch.setenv("LITELLM_QA_FEDERATED_TOKEN", "federated-token")
    monkeypatch.delenv("AZURE_AUTHORITY_HOST", raising=False)
    respx_mock.post("https://login.microsoftonline.com/qa-tenant/oauth2/v2.0/token").mock(
        return_value=httpx.Response(
            400,
            json={
                "error": "invalid_client",
                "error_description": "AADSTS700213: No matching federated identity record found for app "
                f"'{_ENTRA_APP_CLIENT_ID}'. Trace ID: {_ENTRA_TRACE_ID}",
            },
        )
    )

    status_code, error = await _send_message_to_entra_agent(
        {
            "tenant_id": "qa-tenant",
            "client_id": _ENTRA_APP_CLIENT_ID,
            "azure_ad_token": "oidc/env/LITELLM_QA_FEDERATED_TOKEN",
        }
    )

    assert status_code == 401
    assert error.code == -32000
    assert "AADSTS700213" in error.message
    assert _ENTRA_APP_CLIENT_ID not in error.message
    assert _ENTRA_TRACE_ID not in error.message


@pytest.mark.asyncio
async def test_upstream_authentication_error_without_an_entra_rejection_stays_an_internal_error():
    agent = _make_agent_mock()
    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(
        side_effect=litellm.AuthenticationError(
            message="Incorrect API key provided.", llm_provider="openai", model="gpt-4.1"
        )
    )
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(
        side_effect=lambda user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False: data
    )
    mock_proxy_logging.post_call_failure_hook = AsyncMock(return_value=None)

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(  # test-quality-ok: stands in for the upstream agent rejecting the provider key it was sent
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=mock_handler
            )
        )
        stack.enter_context(
            patch(  # test-quality-ok: same proxy_logging_obj injection the sibling failure-hook tests use
                "litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=_make_request_mock("tasks/get", {"id": "task-1"}),
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )

    assert response.status_code == 500
    assert json.loads(response.body.decode())["error"]["code"] == -32603


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["message/send", "message/stream"])
async def test_a_guardrail_rewrite_the_agent_cannot_take_is_refused_and_logged_without_calling_the_agent(method: str):
    mock_handler = MagicMock()
    mock_handler.post = AsyncMock()
    mock_handler.client.send = AsyncMock()
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=UnappliableRequestRewrite("drop-ssn"))
    mock_proxy_logging.post_call_failure_hook = AsyncMock(return_value=None)
    message: Final = {"role": "user", "parts": [{"kind": "text", "text": "123-45-6789"}], "messageId": "msg-1"}

    with ExitStack() as stack:
        for p in _base_patches(_make_agent_mock()):
            stack.enter_context(p)
        stack.enter_context(
            patch(  # test-quality-ok: stands in for the upstream agent so the test can show it is never contacted
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=mock_handler
            )
        )
        stack.enter_context(
            patch(  # test-quality-ok: same proxy_logging_obj injection the sibling failure-hook tests use
                "litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=_make_request_mock(method, {"message": message}),
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )

    body = json.loads(response.body.decode())
    assert (response.status_code, body["id"], body["error"]["code"]) == (400, "req-1", -32000)
    assert "'drop-ssn'" in body["error"]["message"]
    mock_handler.post.assert_not_awaited()
    mock_handler.client.send.assert_not_awaited()
    mock_proxy_logging.post_call_failure_hook.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["message/send", "message/stream"])
@pytest.mark.parametrize(
    ("refusal", "guardrail_status"),
    [
        (
            lambda: GuardrailRaisedException(
                guardrail_name="guard",
                message="Blocked by policy",
                should_wrap_with_default_message=False,
                status_code=400,
            ),
            400,
        ),
        (
            lambda: GuardrailRaisedException(
                guardrail_name="guard",
                message="Guardrail backend unreachable",
                should_wrap_with_default_message=False,
                status_code=503,
            ),
            503,
        ),
        (lambda: BlockedPiiEntityError(entity_type="US_SSN", guardrail_name="presidio"), 400),
    ],
    ids=["block", "outage", "pii-block"],
)
async def test_a_guardrail_refusal_keeps_its_status_instead_of_an_internal_error(
    method: str, refusal: Callable[[], GuardrailRaisedException | BlockedPiiEntityError], guardrail_status: int
):
    raised: Final = refusal()
    mock_handler = MagicMock()
    mock_handler.post = AsyncMock()
    mock_handler.client.send = AsyncMock()
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(side_effect=raised)
    mock_proxy_logging.post_call_failure_hook = AsyncMock(return_value=None)

    with ExitStack() as stack:
        for p in _base_patches(_make_agent_mock()):
            stack.enter_context(p)
        stack.enter_context(
            patch(  # test-quality-ok: stands in for the upstream agent so the test can show it is never contacted
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=mock_handler
            )
        )
        stack.enter_context(
            patch(  # test-quality-ok: same proxy_logging_obj injection the sibling failure-hook tests use
                "litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=_make_request_mock(method, _HELLO_MESSAGE_PARAMS),
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )

    body = json.loads(response.body.decode())
    assert (response.status_code, body["id"], body["error"]["code"]) == (guardrail_status, "req-1", -32000)
    assert body["error"]["message"] == raised.message
    mock_handler.post.assert_not_awaited()
    mock_handler.client.send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["message/send", "message/stream"])
async def test_a_guardrail_refusal_is_logged_under_the_clients_call_id(method: str):
    async def keep_request_dict(data: dict[str, object], **kwargs: object) -> dict[str, object]:
        return data

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(
        side_effect=GuardrailRaisedException(
            guardrail_name="guard", message="Blocked by policy", should_wrap_with_default_message=False
        )
    )
    mock_proxy_logging.post_call_failure_hook = AsyncMock(return_value=None)
    mock_request = _make_request_mock(method, _HELLO_MESSAGE_PARAMS)
    mock_request.headers = {"x-litellm-call-id": "client-call-1"}

    with ExitStack() as stack:
        for p in _base_patches(_make_agent_mock(), add_litellm_data=keep_request_dict):
            stack.enter_context(p)
        stack.enter_context(
            patch(  # test-quality-ok: same proxy_logging_obj injection the sibling failure-hook tests use
                "litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        _ = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )

    logged_request: Final = mock_proxy_logging.post_call_failure_hook.await_args.kwargs["request_data"]
    assert logged_request["litellm_call_id"] == "client-call-1"


@pytest.mark.asyncio
async def test_agentcore_invalid_context_id_returns_jsonrpc_invalid_params_with_http_200():
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    agent.litellm_params = {
        "custom_llm_provider": "bedrock",
        "model": "bedrock/agentcore/arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/demo",
        "api_key": "test-jwt-token",
    }
    mock_request = _make_request_mock(
        "message/send",
        {
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": "Hello"}],
                "messageId": "msg-1",
                "contextId": "too-short",
            }
        },
    )
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(
        side_effect=lambda user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False: data
    )
    mock_proxy_logging.post_call_failure_hook = AsyncMock(return_value=None)

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(  # test-quality-ok: same proxy_logging_obj injection the sibling failure-hook test uses; no HTTP call is made because the request is rejected before signing
                "litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert response.status_code == 200
    assert body["id"] == "req-1"
    assert body["error"]["code"] == -32602
    assert "Invalid AgentCore runtime session id" in body["error"]["message"]
    assert "Internal error" not in body["error"]["message"]
    mock_proxy_logging.post_call_failure_hook.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_extended_agent_card_rewrites_url():
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock("GetExtendedAgentCard", {})
    mock_request.base_url = "http://localhost:4000/"
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    upstream_card = {
        "name": "Test Agent",
        "url": "http://backend-agent:10001",
        "description": "A test agent",
    }
    upstream_response = {"jsonrpc": "2.0", "id": "req-1", "result": upstream_card}

    mock_http_response = MagicMock()
    mock_http_response.json.return_value = upstream_response
    mock_http_response.is_success = True
    mock_http_response.raise_for_status = MagicMock()

    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(return_value=mock_http_response)
    mock_handler.client = MagicMock()

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert body["result"]["url"] == "http://localhost:4000/a2a/test-agent"
    assert body["result"]["name"] == "Test Agent"


@pytest.mark.asyncio
async def test_get_agent_card_uses_proxy_base_url_when_set(monkeypatch):
    """Regression: discovery must expose the public proxy URL, not the internal one."""
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setenv("PROXY_BASE_URL", "https://litellm.example.com")
    agent = _make_agent_mock()
    agent.agent_card_params["protocolVersion"] = "1.0"
    agent.agent_card_params["supportedInterfaces"] = [
        {
            "url": "http://old-proxy.example.com/a2a/test-agent",
            "protocolBinding": "JSONRPC",
            "protocolVersion": "1.0",
        }
    ]
    mock_request = MagicMock()
    mock_request.base_url = "http://litellm-internal:4000/"
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)

        from litellm.proxy.agent_endpoints.a2a_endpoints import get_agent_card

        response = await get_agent_card(
            agent_id="test-agent",
            request=mock_request,
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert body["url"] == "https://litellm.example.com/a2a/test-agent"
    assert body["supportedInterfaces"][0]["url"] == "https://litellm.example.com/a2a/test-agent"


@pytest.mark.asyncio
async def test_get_agent_card_normalizes_0_3_discovery_card():
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    agent.agent_card_params["protocolVersion"] = "0.3"
    agent.agent_card_params["supportedInterfaces"] = [
        {
            "url": "http://localhost:4000/a2a/test-agent",
            "protocolBinding": "JSONRPC",
            "protocolVersion": "0.3",
        }
    ]
    mock_request = MagicMock()
    mock_request.base_url = "http://localhost:4000/"
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)

        from litellm.proxy.agent_endpoints.a2a_endpoints import get_agent_card

        response = await get_agent_card(
            agent_id="test-agent",
            request=mock_request,
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert body["protocolVersion"] == "0.3"
    assert body["url"] == "http://localhost:4000/a2a/test-agent"
    assert "supportedInterfaces" not in body


@pytest.mark.asyncio
async def test_get_agent_card_0_3_card_with_a2a_version_1_0_header():
    """Regression: 0.3 card normalized to 1.0 must not KeyError on debug log."""
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    agent.agent_card_params = {
        "name": "Test Agent",
        "description": "A test agent",
        "url": "http://backend-agent:10001",
        "version": "1.0.0",
        "capabilities": {"streaming": True},
        "skills": [{"id": "s1", "name": "skill one", "description": "d", "tags": ["t"]}],
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
    }
    mock_request = MagicMock()
    mock_request.base_url = "http://localhost:4000/"
    mock_request.headers = {"a2a-version": "1.0"}
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)

        from litellm.proxy.agent_endpoints.a2a_endpoints import get_agent_card

        response = await get_agent_card(
            agent_id="test-agent",
            request=mock_request,
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert "url" not in body
    assert body["supportedInterfaces"][0]["url"] == ("http://localhost:4000/a2a/test-agent")


@pytest.mark.asyncio
async def test_get_extended_agent_card_uses_proxy_base_url_when_set(monkeypatch):
    """Regression: proxied extended cards must rewrite url to the public proxy base."""
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setenv("PROXY_BASE_URL", "https://litellm.example.com")
    agent = _make_agent_mock()
    mock_request = _make_request_mock("GetExtendedAgentCard", {})
    mock_request.base_url = "http://litellm-internal:4000/"
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    upstream_card = {
        "name": "Test Agent",
        "url": "http://backend-agent:10001",
        "description": "A test agent",
    }
    upstream_response = {"jsonrpc": "2.0", "id": "req-1", "result": upstream_card}

    mock_http_response = MagicMock()
    mock_http_response.json.return_value = upstream_response
    mock_http_response.is_success = True
    mock_http_response.raise_for_status = MagicMock()

    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(return_value=mock_http_response)
    mock_handler.client = MagicMock()

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert body["result"]["url"] == "https://litellm.example.com/a2a/test-agent"


def test_build_merged_agent_card_uses_proxy_base_url_for_supported_interfaces(
    monkeypatch,
):
    """Regression: agent create/update must front supportedInterfaces with the public base."""
    from litellm.proxy.agent_endpoints.endpoints import _build_merged_agent_card

    monkeypatch.setenv("PROXY_BASE_URL", "https://litellm.example.com")
    mock_request = MagicMock()
    mock_request.base_url = "http://litellm-internal:4000/"

    merged = _build_merged_agent_card(
        {"name": "My Agent", "url": "http://upstream:8080"},
        agent_id="jenkins_agent",
        http_request=mock_request,
    )

    assert merged["supportedInterfaces"][0]["url"] == ("https://litellm.example.com/a2a/jenkins_agent")


@pytest.mark.asyncio
async def test_unknown_method_returns_jsonrpc_error():
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock("SomeUnknownMethod", {})
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert response.status_code == 200
    assert body["error"]["code"] == -32601
    assert "SomeUnknownMethod" in body["error"]["message"]


@pytest.mark.asyncio
async def test_wrong_jsonrpc_version_returns_jsonrpc_error_with_http_200():
    """a2a-sdk clients call raise_for_status() before reading the body, so a JSON-RPC
    error behind a 4xx never reaches them as the typed error."""
    mock_request = _make_request_mock("message/send", _HELLO_MESSAGE_PARAMS)
    mock_request.json = AsyncMock(
        return_value={"jsonrpc": "1.0", "id": "req-1", "method": "message/send", "params": _HELLO_MESSAGE_PARAMS}
    )

    with ExitStack() as stack:
        for p in _base_patches(_make_agent_mock()):
            stack.enter_context(p)

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )

    assert response.status_code == 200
    assert json.loads(response.body.decode()) == {
        "jsonrpc": "2.0",
        "id": "req-1",
        "error": {"code": -32600, "message": "Invalid Request: jsonrpc must be '2.0'"},
    }


_SCRIPTED_AGENT_CARD: Final = {
    "protocolVersion": "0.3.0",
    "name": "Test Agent",
    "url": "http://backend-agent:10001/",
    "preferredTransport": "JSONRPC",
    "version": "1.0.0",
    "capabilities": {"streaming": True},
    "defaultInputModes": ["text/plain"],
    "defaultOutputModes": ["text/plain"],
    "skills": [],
}

_SCRIPTED_AGENT_REPLY: Final = {
    "jsonrpc": "2.0",
    "id": "",
    "result": {"messageId": "reply-1", "role": "agent", "parts": [{"kind": "text", "text": "pong"}], "kind": "message"},
}


class _ScriptedAgent:
    """Answers the card GET and the JSON-RPC POST of a real a2a-sdk dispatch, recording the RPC bodies."""

    def __init__(self) -> None:
        self.rpc_bodies = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=dict(_SCRIPTED_AGENT_CARD), request=request)
        self.rpc_bodies.append(json.loads(request.content))
        return httpx.Response(200, json=dict(_SCRIPTED_AGENT_REPLY), request=request)


async def _seed_scripted_agent(monkeypatch: pytest.MonkeyPatch) -> _ScriptedAgent:
    """Put the pooled A2A httpx client behind a scripted upstream, so invoke_agent_a2a runs the real
    asend_message, card resolution and response wrapping with no LiteLLM function replaced."""
    from litellm.caching.llm_caching_handler import LLMClientCache
    from litellm.constants import DEFAULT_A2A_AGENT_TIMEOUT
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, httpxSpecialProvider

    agent: Final = _ScriptedAgent()
    handler: Final = AsyncHTTPHandler(timeout=DEFAULT_A2A_AGENT_TIMEOUT)
    pooled: Final = handler.client
    handler.client = httpx.AsyncClient(transport=httpx.MockTransport(agent))
    await pooled.aclose()
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    litellm.in_memory_llm_clients_cache.set_cache(
        key="async_httpx_client" + f"timeout_{DEFAULT_A2A_AGENT_TIMEOUT}" + httpxSpecialProvider.A2AProvider,
        value=handler,
    )
    return agent


@pytest.mark.asyncio
async def test_message_send_echoes_a_null_request_id(monkeypatch: pytest.MonkeyPatch):
    """JSON-RPC 2.0 requires the response id to be null when the request's was. The SDK request type
    cannot carry a null, so the real dispatch sends "" upstream and the proxy must restore the null."""
    upstream = await _seed_scripted_agent(monkeypatch)
    mock_request = _make_request_mock("message/send", _HELLO_MESSAGE_PARAMS, request_id=None)
    mock_proxy_logging = MagicMock()
    mock_proxy_logging.pre_call_hook = AsyncMock(
        side_effect=lambda user_api_key_dict, data, call_type, guardrails_only=False, skip_guardrails=False: data
    )
    mock_proxy_logging.post_call_success_hook = AsyncMock(
        side_effect=lambda user_api_key_dict, data, response: response
    )

    with ExitStack() as stack:
        for p in _base_patches(_make_agent_mock()):
            stack.enter_context(p)
        stack.enter_context(
            patch(  # test-quality-ok: same proxy_logging_obj injection the sibling send tests use; the dispatch itself is real
                "litellm.proxy.proxy_server.proxy_logging_obj", mock_proxy_logging
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )

    body = json.loads(response.body.decode())
    assert response.status_code == 200, body
    assert "id" in body and body["id"] is None
    assert body["result"]["parts"][0]["text"] == "pong"
    assert upstream.rpc_bodies[-1]["method"] == "message/send"


@pytest.mark.asyncio
async def test_task_methods_echo_a_null_request_id():
    mock_request = _make_request_mock("tasks/get", {"id": "nope"}, request_id=None)
    mock_http_response = MagicMock()
    mock_http_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": -32001, "message": "Task not found"},
    }
    mock_http_response.is_success = True
    mock_http_response.raise_for_status = MagicMock()
    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(return_value=mock_http_response)
    mock_handler.client = MagicMock()

    with ExitStack() as stack:
        for p in _base_patches(_make_agent_mock()):
            stack.enter_context(p)
        stack.enter_context(
            patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=mock_handler)
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )

    body = json.loads(response.body.decode())
    assert response.status_code == 200
    assert "id" in body and body["id"] is None
    assert body["error"]["code"] == -32001


@pytest.mark.skipif(importlib.util.find_spec("a2a") is None, reason="needs the optional a2a-sdk")
@pytest.mark.asyncio
async def test_message_stream_echoes_a_null_request_id_in_every_event():
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message

    response: Final = await _handle_stream_message(
        api_base=None,
        request_id=None,
        params=dict(_HELLO_MESSAGE_PARAMS),
        litellm_params={"custom_llm_provider": "langgraph", "model": "agent", "mock_response": "pong"},
        agent_id="agent-1",
        agent_name="test-agent",
    )
    events: Final = [json.loads(frame.removeprefix("data: ")) async for frame in response.body_iterator]

    assert events
    assert [event.get("error") for event in events] == [None] * len(events)
    assert all("id" in event and event["id"] is None for event in events), events


@pytest.mark.skipif(importlib.util.find_spec("a2a") is None, reason="needs the optional a2a-sdk")
@pytest.mark.asyncio
@pytest.mark.parametrize("request_id", [None, "req-7", 0])
async def test_invoke_message_stream_echoes_the_caller_request_id_in_every_event(request_id: str | int | None):
    agent: Final = _make_agent_mock(url="")
    agent.litellm_params = {"custom_llm_provider": "langgraph", "model": "agent", "mock_response": "pong"}

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response: Final = await invoke_agent_a2a(
            agent_id="test-agent",
            request=_make_request_mock("message/stream", _HELLO_MESSAGE_PARAMS, request_id=request_id),
            fastapi_response=MagicMock(),
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1"),
        )
        frames: Final = [frame async for frame in response.body_iterator]

    events: Final = [json.loads(frame.removeprefix("data: ")) for frame in frames]
    assert events
    assert [event.get("error") for event in events] == [None] * len(events)
    assert all("id" in event and event["id"] == request_id for event in events), events
    assert "pong" in "".join(frames)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pascal_method,expected_wire_method",
    [
        ("GetTask", "tasks/get"),
        ("ListTasks", "tasks/list"),
        ("CancelTask", "tasks/cancel"),
        ("SubscribeToTask", "tasks/resubscribe"),
        ("CreateTaskPushNotificationConfig", "tasks/pushNotificationConfig/set"),
        ("GetTaskPushNotificationConfig", "tasks/pushNotificationConfig/get"),
        ("ListTaskPushNotificationConfigs", "tasks/pushNotificationConfig/list"),
        ("DeleteTaskPushNotificationConfig", "tasks/pushNotificationConfig/delete"),
        ("GetExtendedAgentCard", "agent/getAuthenticatedExtendedCard"),
    ],
)
async def test_pascal_method_names_normalize_to_wire_format(pascal_method: str, expected_wire_method: str):
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock(pascal_method, {"id": "task-1"})
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    upstream_response = {"jsonrpc": "2.0", "id": "req-1", "result": {"id": "task-1"}}
    mock_http_response = MagicMock()
    mock_http_response.json.return_value = upstream_response
    mock_http_response.is_success = True
    mock_http_response.raise_for_status = MagicMock()

    mock_sse_resp = _sse_upstream_response()

    mock_async_client = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(return_value=mock_sse_resp)

    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(return_value=mock_http_response)
    mock_handler.client = mock_async_client

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

        if expected_wire_method == "tasks/resubscribe":
            assert response.media_type == "text/event-stream"
            async for _ in response.body_iterator:
                pass
        else:
            body = json.loads(response.body.decode())
            assert "error" not in body, f"Got error: {body}"

    if expected_wire_method != "tasks/resubscribe":
        posted = mock_handler.post.call_args
        forwarded_body = posted.kwargs.get("json") or posted.args[1]
        assert forwarded_body["method"] == expected_wire_method, (
            f"Expected '{expected_wire_method}' forwarded for PascalCase '{pascal_method}', "
            f"but got '{forwarded_body['method']}'"
        )


@pytest.mark.parametrize(
    "params",
    [
        {
            "message": {
                "messageId": "msg-1",
                "role": "ROLE_USER",
                "parts": [{"text": "hello"}],
            },
            "configuration": {},
        },
        {
            "message": {
                "messageId": "msg-2",
                "role": "user",
                "parts": [{"kind": "text", "text": "hello"}],
            },
        },
    ],
)
def test_build_message_send_params_accepts_wire_and_a2a_10(params):
    from litellm.proxy.agent_endpoints.a2a_endpoints import _build_message_send_params

    result = _build_message_send_params(params)
    assert result.message.role.value == "user"
    assert result.message.parts[0].root.text == "hello"


def test_build_message_send_params_proto_fallback_ignores_unknown_fields():
    from litellm.proxy.agent_endpoints.a2a_endpoints import _build_message_send_params

    result = _build_message_send_params(
        {
            "message": {
                "messageId": "msg-1",
                "role": "ROLE_USER",
                "parts": [{"text": "hello"}],
            },
            "configuration": {},
            "futureField": "ignored",
        }
    )
    assert result.message.role.value == "user"


@pytest.mark.asyncio
async def test_message_stream_names_the_agent_by_its_card_name():
    agent: Final = _make_agent_mock()
    agent.agent_card_params = {"url": "http://backend-agent:10001", "name": "trip-planner"}

    captured: Final = await _invoke_message_method(
        "message/stream",
        _make_request_mock("message/stream", _HELLO_MESSAGE_PARAMS),
        UserAPIKeyAuth(api_key="sk-test", user_id="u1"),
        agent=agent,
    )

    assert captured.agent_name == "trip-planner"


class _StreamedSpend(BaseModel):
    model_config = ConfigDict(frozen=True)

    call_type: str
    model: str
    response_cost: float


class _StreamedSpendRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final = asyncio.Event()
        self.spend: _StreamedSpend | None = None

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        spend: Final = _StreamedSpend.model_validate(kwargs["standard_logging_object"])
        if spend.call_type != "asend_message_streaming":
            return
        self.spend = spend
        self.logged.set()


@pytest.mark.skipif(importlib.util.find_spec("a2a") is None, reason="needs the optional a2a-sdk")
@pytest.mark.asyncio
async def test_handle_stream_message_bills_a_bridge_agent_under_its_name(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message

    recorder: Final = _StreamedSpendRecorder()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    monkeypatch.setattr(litellm, "success_callback", [recorder])
    monkeypatch.setattr(litellm, "_async_success_callback", [recorder])

    response: Final = await _handle_stream_message(
        api_base=None,
        request_id="req-1",
        params=dict(_HELLO_MESSAGE_PARAMS),
        litellm_params={
            "custom_llm_provider": "langgraph",
            "model": "agent",
            "mock_response": "pong",
            "cost_per_query": 0.25,
        },
        agent_id="agent-1",
        agent_name="trip-planner",
    )
    _ = [chunk async for chunk in response.body_iterator]

    await asyncio.wait_for(recorder.logged.wait(), timeout=10)
    assert recorder.spend == _StreamedSpend(
        call_type="asend_message_streaming", model="a2a_agent/trip-planner", response_cost=0.25
    )


@pytest.mark.asyncio
async def test_handle_stream_message_rejects_invalid_params_with_32602():
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message

    response = await _handle_stream_message(
        api_base="http://upstream.local",
        request_id="req-1",
        params={"message": 12345},
    )
    assert response.media_type == "text/event-stream"
    chunks = [chunk async for chunk in response.body_iterator]
    body = "".join(chunk.decode() if isinstance(chunk, bytes) else chunk for chunk in chunks)
    assert body.startswith("data: ")
    assert body.endswith("\n\n")
    payload = json.loads(body.removeprefix("data: ").strip())
    assert payload["error"]["code"] == -32602
    assert payload["id"] == "req-1"


@pytest.mark.asyncio
async def test_handle_stream_message_frames_events_as_sse():
    """message/stream must return text/event-stream with each JSON-RPC object
    framed as ``data: <json>\\n\\n``. Regression for #35027: NDJSON framing
    breaks the official a2a-sdk client, which requires SSE."""
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message

    events = [
        {
            "jsonrpc": "2.0",
            "id": "req-1",
            "result": {"kind": "task", "id": "t-1", "status": {"state": "working"}},
        },
        {
            "jsonrpc": "2.0",
            "id": "req-1",
            "result": {"kind": "message", "parts": [{"kind": "text", "text": "pong"}]},
        },
    ]

    async def fake_stream(**kwargs):
        for event in events:
            yield event

    with ExitStack() as stack:
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(
            patch(
                "litellm.a2a_protocol.asend_message_streaming",
                new=fake_stream,
            )
        )

        response = await _handle_stream_message(
            api_base="http://upstream.local",
            request_id="req-1",
            params={
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "hi"}],
                    "messageId": "msg-1",
                }
            },
        )

        assert response.media_type == "text/event-stream"
        chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]

    assert len(chunks) == len(events)
    for chunk, event in zip(chunks, events):
        assert chunk.startswith("data: ")
        assert chunk.endswith("\n\n")
        assert json.loads(chunk.removeprefix("data: ").strip()) == event


@pytest.mark.asyncio
async def test_handle_stream_message_sdk_unavailable_frames_error_as_sse():
    """When the a2a package is unavailable the -32603 error must still be
    emitted as a single SSE event so the a2a-sdk client can parse it."""
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message

    with patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", False):
        response = await _handle_stream_message(
            api_base="http://upstream.local",
            request_id="req-1",
            params={"message": {"role": "user", "parts": []}},
        )

    assert response.media_type == "text/event-stream"
    chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]
    assert len(chunks) == 1
    assert chunks[0].startswith("data: ")
    assert chunks[0].endswith("\n\n")
    payload = json.loads(chunks[0].removeprefix("data: ").strip())
    assert payload["error"]["code"] == -32603
    assert payload["id"] == "req-1"


@pytest.mark.asyncio
async def test_handle_stream_message_proxy_hook_path_frames_events_as_sse():
    """When proxy hooks are wired the events are routed through
    async_streaming_data_generator; that path must also frame each JSON-RPC
    object as ``data: <json>\\n\\n`` (regression for #35027)."""
    from litellm.caching.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message
    from litellm.proxy.utils import ProxyLogging

    events = [
        {"jsonrpc": "2.0", "id": "req-1", "result": {"kind": "task", "id": "t-1"}},
        {
            "jsonrpc": "2.0",
            "id": "req-1",
            "result": {"kind": "message", "parts": [{"kind": "text", "text": "pong"}]},
        },
    ]

    async def fake_stream(**kwargs):
        for event in events:
            yield event

    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())

    with ExitStack() as stack:
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(patch("litellm.a2a_protocol.asend_message_streaming", new=fake_stream))

        response = await _handle_stream_message(
            api_base="http://upstream.local",
            request_id="req-1",
            params={
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "hi"}],
                    "messageId": "msg-1",
                }
            },
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            request_data={"model": "a2a/test"},
            proxy_logging_obj=proxy_logging_obj,
        )

        assert response.media_type == "text/event-stream"
        chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]

    assert len(chunks) == len(events)
    for chunk, event in zip(chunks, events):
        assert chunk.startswith("data: ")
        assert chunk.endswith("\n\n")
        assert json.loads(chunk.removeprefix("data: ").strip()) == event


@pytest.mark.asyncio
async def test_handle_stream_message_frames_preserialized_jsonrpc_error_once():
    """A stream chunk that is already a serialized JSON-RPC object (what a
    guardrail may yield when it terminates an A2A stream mid-flight) must be
    framed as one SSE event carrying that object, not JSON-encoded a second time
    into a bare string."""
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message

    error_event = {
        "jsonrpc": "2.0",
        "id": "req-1",
        "error": {"code": -32603, "message": "blocked by guardrail", "data": {}},
    }

    async def fake_stream(**kwargs):
        yield json.dumps(error_event) + "\n"

    with ExitStack() as stack:
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(patch("litellm.a2a_protocol.asend_message_streaming", new=fake_stream))

        response = await _handle_stream_message(
            api_base="http://upstream.local",
            request_id="req-1",
            params={
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "hi"}],
                    "messageId": "msg-1",
                }
            },
        )

        chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]

    assert len(chunks) == 1
    payload = json.loads(chunks[0].removeprefix("data: ").strip())
    assert payload == error_event


@pytest.mark.asyncio
async def test_handle_stream_message_proxy_hook_path_frames_errors_as_sse():
    """A failure while the hooked generator is streaming must reach the client as
    a ``data:``-framed JSON-RPC error, not as a bare NDJSON line."""
    from litellm.caching.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message
    from litellm.proxy.utils import ProxyLogging

    async def fake_stream(**kwargs):
        yield {"jsonrpc": "2.0", "id": "req-1", "result": {"kind": "task", "id": "t-1"}}
        raise ValueError("upstream died")

    with ExitStack() as stack:
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(patch("litellm.a2a_protocol.asend_message_streaming", new=fake_stream))

        response = await _handle_stream_message(
            api_base="http://upstream.local",
            request_id="req-1",
            params={
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "hi"}],
                    "messageId": "msg-1",
                }
            },
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            request_data={"model": "a2a/test"},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )

        chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]

    assert len(chunks) == 2
    assert chunks[-1].startswith("data: ")
    error_payload = json.loads(chunks[-1].removeprefix("data: ").strip())
    assert error_payload["id"] == "req-1"
    assert error_payload["error"]["code"] == -32603
    assert "upstream died" in error_payload["error"]["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refusal", "status_code", "jsonrpc_code"),
    [
        (
            lambda: GuardrailRaisedException(
                guardrail_name="mid-stream",
                message="Blocked mid stream",
                should_wrap_with_default_message=False,
                status_code=400,
            ),
            400,
            -32000,
        ),
        (
            lambda: GuardrailRaisedException(
                guardrail_name="mid-stream",
                message="Blocked mid stream",
                should_wrap_with_default_message=False,
                status_code=503,
            ),
            503,
            -32603,
        ),
        (lambda: BlockedPiiEntityError(entity_type="US_SSN", guardrail_name="presidio"), 400, -32000),
    ],
    ids=["block", "outage", "pii-block"],
)
async def test_handle_stream_message_frames_a_mid_stream_guardrail_error_with_its_status(
    refusal: Callable[[], GuardrailRaisedException | BlockedPiiEntityError], status_code: int, jsonrpc_code: int
):
    from litellm.caching.caching import DualCache
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message
    from litellm.proxy.utils import ProxyLogging

    raised: Final = refusal()

    async def fake_stream(**kwargs: object) -> AsyncIterator[dict[str, object]]:
        yield {"jsonrpc": "2.0", "id": "req-1", "result": {"kind": "task", "id": "t-1"}}
        raise raised

    with ExitStack() as stack:
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(patch("litellm.a2a_protocol.asend_message_streaming", new=fake_stream))

        response: Final = await _handle_stream_message(
            api_base="http://upstream.local",
            request_id="req-1",
            params={"message": {"role": "user", "parts": [{"kind": "text", "text": "hi"}], "messageId": "msg-1"}},
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            request_data={"model": "a2a/test"},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
        chunks: Final = [
            chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator
        ]

    error: Final = json.loads(chunks[-1].removeprefix("data: ").strip())["error"]
    assert (error["code"], error["message"], error["data"]["code"]) == (
        jsonrpc_code,
        raised.message,
        str(status_code),
    )


@pytest.mark.asyncio
async def test_handle_stream_message_keeps_internal_error_code_for_an_upstream_4xx_mid_stream():
    from litellm.caching.caching import DualCache
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message
    from litellm.proxy.utils import ProxyLogging

    async def fake_stream(**kwargs: object) -> AsyncIterator[dict[str, object]]:
        yield {"jsonrpc": "2.0", "id": "req-1", "result": {"kind": "task", "id": "t-1"}}
        raise litellm.NotFoundError(message="model gone", model="gpt-x", llm_provider="openai")

    with ExitStack() as stack:
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(patch("litellm.a2a_protocol.asend_message_streaming", new=fake_stream))

        response: Final = await _handle_stream_message(
            api_base="http://upstream.local",
            request_id="req-1",
            params={"message": {"role": "user", "parts": [{"kind": "text", "text": "hi"}], "messageId": "msg-1"}},
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            request_data={"model": "a2a/test"},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )
        chunks: Final = [
            chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator
        ]

    error: Final = json.loads(chunks[-1].removeprefix("data: ").strip())["error"]
    assert error["code"] == -32603
    assert "data" not in error
    assert "model gone" in error["message"]


@pytest.mark.asyncio
async def test_handle_stream_message_frames_upstream_call_failure_as_sse_error():
    """A failure raised before any event is streamed (with proxy hooks wired) is
    still delivered as a ``data:``-framed JSON-RPC error."""
    from litellm.caching.caching import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message
    from litellm.proxy.utils import ProxyLogging

    def fake_stream(**kwargs):
        raise ValueError("could not reach agent")

    with ExitStack() as stack:
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(patch("litellm.a2a_protocol.asend_message_streaming", new=fake_stream))

        response = await _handle_stream_message(
            api_base="http://upstream.local",
            request_id="req-1",
            params={
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "hi"}],
                    "messageId": "msg-1",
                }
            },
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            request_data={"model": "a2a/test"},
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )

        chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]

    assert len(chunks) == 1
    error_payload = json.loads(chunks[0].removeprefix("data: ").strip())
    assert error_payload["id"] == "req-1"
    assert error_payload["error"]["code"] == -32603
    assert "could not reach agent" in error_payload["error"]["message"]


@pytest.mark.asyncio
async def test_handle_stream_message_forwards_unparseable_chunk_as_sse_event():
    """A chunk that is not JSON at all still leaves as one well-formed SSE event
    instead of raising and killing the stream."""
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message

    async def fake_stream(**kwargs):
        yield "not json at all"

    with ExitStack() as stack:
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(patch("litellm.a2a_protocol.asend_message_streaming", new=fake_stream))

        response = await _handle_stream_message(
            api_base="http://upstream.local",
            request_id="req-1",
            params={
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "hi"}],
                    "messageId": "msg-1",
                }
            },
        )

        chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]

    assert chunks == ['data: "not json at all"\n\n']


@pytest.mark.asyncio
async def test_handle_stream_message_frames_mid_stream_failure_as_sse_error():
    """An upstream failure after the response started is reported as a
    ``data:``-framed JSON-RPC error object, so an SSE client sees the failure."""
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message

    async def fake_stream(**kwargs):
        yield {"jsonrpc": "2.0", "id": "req-1", "result": {"kind": "task", "id": "t-1"}}
        raise RuntimeError("upstream died")

    with ExitStack() as stack:
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(patch("litellm.a2a_protocol.asend_message_streaming", new=fake_stream))

        response = await _handle_stream_message(
            api_base="http://upstream.local",
            request_id="req-1",
            params={
                "message": {
                    "role": "user",
                    "parts": [{"kind": "text", "text": "hi"}],
                    "messageId": "msg-1",
                }
            },
        )

        chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]

    assert len(chunks) == 2
    error_payload = json.loads(chunks[-1].removeprefix("data: ").strip())
    assert error_payload["id"] == "req-1"
    assert error_payload["error"]["code"] == -32603
    assert "upstream died" in error_payload["error"]["message"]


@pytest.mark.asyncio
async def test_send_message_pascal_case_routes_to_asend_message():
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    params = {
        "message": {
            "messageId": "msg-123",
            "role": "ROLE_USER",
            "parts": [{"text": "Hello"}],
        },
        "configuration": {},
    }
    mock_request = _make_request_mock("SendMessage", params)
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")
    captured = {}

    async def capture_asend_message(request, **kwargs):
        captured["method"] = request.method
        captured["role"] = request.params.message.role.value
        response = MagicMock()
        response.model_dump.return_value = {
            "jsonrpc": "2.0",
            "id": request.id,
            "result": {
                "contextId": "ctx-1",
                "kind": "message",
                "messageId": "msg-123",
                "parts": [{"kind": "text", "text": "Hello"}],
                "role": "agent",
            },
        }
        return response

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(
            patch(
                "litellm.a2a_protocol.asend_message",
                new=AsyncMock(side_effect=capture_asend_message),
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert "error" not in body, f"Got error: {body}"
    assert captured["method"] == "message/send"
    assert captured["role"] == "user"
    assert "message" in body["result"]
    assert body["result"]["message"]["role"] == "ROLE_AGENT"


def test_normalize_response_wraps_flat_message_result_for_1_0():
    from litellm.proxy.a2a.version_convert import normalize_jsonrpc_response

    wire_response = {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {
            "contextId": "ctx-1",
            "kind": "message",
            "messageId": "msg-1",
            "parts": [{"kind": "text", "text": "hello"}],
            "role": "agent",
            "taskId": "task-1",
        },
    }
    formatted = normalize_jsonrpc_response(wire_response, "1.0", method="message/send")
    assert "message" in formatted["result"]
    assert formatted["result"]["message"]["role"] == "ROLE_AGENT"
    assert formatted["result"]["message"]["parts"] == [{"text": "hello"}]
    assert "contextId" not in formatted["result"]


def test_normalize_response_keeps_wire_format_for_0_3():
    from litellm.proxy.a2a.version_convert import normalize_jsonrpc_response

    wire_response = {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {
            "contextId": "ctx-1",
            "kind": "message",
            "messageId": "msg-1",
            "parts": [{"kind": "text", "text": "hello"}],
            "role": "agent",
        },
    }
    assert normalize_jsonrpc_response(wire_response, "0.3", method="message/send") is wire_response


@pytest.mark.asyncio
async def test_task_method_upstream_jsonrpc_error_on_http_4xx_is_relayed():
    """When upstream returns HTTP 4xx with a JSON-RPC error body, the error body
    must be relayed to the client unchanged, not replaced with a generic string."""
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock("tasks/get", {"id": "nonexistent"})
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    upstream_error = {
        "jsonrpc": "2.0",
        "id": "req-1",
        "error": {"code": -32001, "message": "Task not found"},
    }

    mock_http_response = MagicMock()
    mock_http_response.json.return_value = upstream_error
    mock_http_response.is_success = False
    mock_http_response.raise_for_status = MagicMock(side_effect=Exception("404 Not Found"))

    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(return_value=mock_http_response)
    mock_handler.client = MagicMock()

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    body = json.loads(response.body.decode())
    assert body["error"]["code"] == -32001
    assert body["error"]["message"] == "Task not found"


@pytest.mark.asyncio
async def test_subscribe_to_task_upstream_error_yields_jsonrpc_error_event():
    """When upstream returns a non-2xx response for tasks/resubscribe, the SSE
    stream must yield a JSON-RPC error event instead of silently breaking."""
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock("tasks/resubscribe", {"id": "task-1"})
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    mock_resp = AsyncMock()
    mock_resp.is_success = False
    mock_resp.status_code = 404
    mock_resp.reason_phrase = "Not Found"
    mock_resp.aread = AsyncMock(return_value=b'{"jsonrpc":"2.0","error":{"code":-32001,"message":"Task not found"}}')
    mock_resp.aclose = AsyncMock()

    mock_async_client = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(return_value=mock_resp)

    mock_handler = MagicMock()
    mock_handler.client = mock_async_client
    mock_handler.post = AsyncMock()

    chunks = []
    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

        assert response.media_type == "text/event-stream"
        async for chunk in response.body_iterator:
            chunks.append(chunk)

    full = "".join(chunks)
    body = json.loads(full.removeprefix("data: ").strip())
    assert body["id"] == "req-1"
    assert body["error"]["code"] == -32001
    assert body["error"]["message"] == "Task not found"


@pytest.mark.asyncio
async def test_forward_jsonrpc_sse_fallback_error_uses_jsonrpc_error_code():
    mock_resp = AsyncMock()
    mock_resp.is_success = False
    mock_resp.status_code = 503
    mock_resp.reason_phrase = "Service Unavailable"
    mock_resp.aread = AsyncMock(return_value=b"upstream unavailable")
    mock_resp.aclose = AsyncMock()

    mock_async_client = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(return_value=mock_resp)

    mock_handler = MagicMock()
    mock_handler.client = mock_async_client

    with patch(
        "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
        return_value=mock_handler,
    ):
        from litellm.proxy.agent_endpoints.a2a_endpoints import _forward_jsonrpc_sse

        response = await _forward_jsonrpc_sse(
            agent_url="http://backend-agent:10001",
            body={"jsonrpc": "2.0", "id": "req-1", "method": "tasks/resubscribe"},
            request_id="req-1",
        )

        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk)

    body = json.loads("".join(chunks).removeprefix("data: ").strip())
    assert body["error"]["code"] == -32603
    assert body["error"]["message"] == "Service Unavailable"


@pytest.mark.asyncio
async def test_task_methods_forward_caller_identity_headers():
    """Task operations must forward X-LiteLLM-User-Id and X-LiteLLM-Team-Id so the
    upstream agent can scope resources to the authenticated caller."""
    from litellm.proxy._types import UserAPIKeyAuth

    upstream_response = {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {"id": "task-1", "status": {"state": "completed"}},
    }
    agent = _make_agent_mock()
    mock_request = _make_request_mock("tasks/get", {"id": "task-1"})
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="user-abc", team_id="team-xyz")

    mock_http_response = MagicMock()
    mock_http_response.json.return_value = upstream_response
    mock_http_response.is_success = True

    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(return_value=mock_http_response)

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    posted_headers = mock_handler.post.call_args.kwargs.get("headers") or {}
    assert posted_headers.get("X-LiteLLM-User-Id") == "user-abc"
    assert posted_headers.get("X-LiteLLM-Team-Id") == "team-xyz"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tasks/get", "tasks/resubscribe"])
async def test_task_methods_forward_trace_header(method: str):
    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock(method, {"id": "task-1"})
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    async def add_proxy_data_with_trace(data, **kwargs):
        data = await _add_proxy_data(data, **kwargs)
        data["litellm_trace_id"] = "trace-123"
        return data

    upstream_response = {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {"id": "task-1", "status": {"state": "completed"}},
    }

    mock_http_response = MagicMock()
    mock_http_response.json.return_value = upstream_response
    mock_http_response.is_success = True

    mock_resp = _sse_upstream_response('data: {"jsonrpc":"2.0","id":"req-1","result":{"taskId":"task-1"}}')

    mock_async_client = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(return_value=mock_resp)

    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(return_value=mock_http_response)
    mock_handler.client = mock_async_client

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.proxy.common_request_processing.add_litellm_data_to_request",
                new=AsyncMock(side_effect=add_proxy_data_with_trace),
            )
        )
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        response = await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )
        if method == "tasks/resubscribe":
            streamed = "".join([chunk async for chunk in response.body_iterator])
            assert "task-1" in streamed

    if method == "tasks/resubscribe":
        forwarded_headers = mock_async_client.build_request.call_args.kwargs["headers"]
    else:
        forwarded_headers = mock_handler.post.call_args.kwargs["headers"]
    assert forwarded_headers.get("X-LiteLLM-Trace-Id") == "trace-123"


@pytest.mark.asyncio
async def test_push_notification_config_set_rejects_http_url():
    """tasks/pushNotificationConfig/set must reject non-HTTPS callback URLs to prevent SSRF."""
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock(
        "tasks/pushNotificationConfig/set",
        {"taskId": "task-1", "url": "http://internal-webhook.example.com/hook"},
    )
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        with pytest.raises(HTTPException) as exc_info:
            await invoke_agent_a2a(
                agent_id="test-agent",
                request=mock_request,
                fastapi_response=MagicMock(),
                user_api_key_dict=user_api_key_dict,
            )

    assert exc_info.value.status_code == 400
    assert "HTTPS" in exc_info.value.detail


@pytest.mark.asyncio
async def test_push_notification_config_set_rejects_private_ip():
    """tasks/pushNotificationConfig/set must reject callback URLs pointing to private IP ranges."""
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock(
        "tasks/pushNotificationConfig/set",
        {"taskId": "task-1", "url": "https://192.168.1.100/hook"},
    )
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        with pytest.raises(HTTPException) as exc_info:
            await invoke_agent_a2a(
                agent_id="test-agent",
                request=mock_request,
                fastapi_response=MagicMock(),
                user_api_key_dict=user_api_key_dict,
            )

    assert exc_info.value.status_code == 400
    assert "blocked address" in exc_info.value.detail.lower()


@pytest.mark.asyncio
async def test_push_notification_config_set_validates_nested_url_when_top_level_present():
    """A safe top-level params.url must not let a private pushNotificationConfig.url bypass SSRF checks.

    Both URL-bearing fields are forwarded to the agent, so both must be validated independently.
    """
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock(
        "tasks/pushNotificationConfig/set",
        {
            "taskId": "task-1",
            "url": "https://1.1.1.1/hook",
            "pushNotificationConfig": {"url": "https://192.168.1.100/hook"},
        },
    )
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        with pytest.raises(HTTPException) as exc_info:
            await invoke_agent_a2a(
                agent_id="test-agent",
                request=mock_request,
                fastapi_response=MagicMock(),
                user_api_key_dict=user_api_key_dict,
            )

    assert exc_info.value.status_code == 400
    assert "blocked address" in exc_info.value.detail.lower()


def test_push_notification_config_set_rejects_private_dns_resolution():
    from fastapi import HTTPException

    from litellm.proxy.agent_endpoints.a2a_endpoints import (
        _validate_push_notification_url,
    )

    with patch(
        "litellm.litellm_core_utils.url_utils.socket.getaddrinfo",
        return_value=[
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                "",
                ("10.0.0.5", 443),
            )
        ],
    ):
        with pytest.raises(HTTPException) as exc_info:
            _validate_push_notification_url("https://webhook.example.com/hook")

    assert exc_info.value.status_code == 400
    assert "blocked address" in exc_info.value.detail.lower()


@pytest.mark.asyncio
async def test_push_notification_config_set_rejects_null_push_config():
    from fastapi import HTTPException

    from litellm.proxy._types import UserAPIKeyAuth

    agent = _make_agent_mock()
    mock_request = _make_request_mock(
        "tasks/pushNotificationConfig/set",
        {"taskId": "task-1", "pushNotificationConfig": None},
    )
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="u1", team_id="t1")

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        with pytest.raises(HTTPException) as exc_info:
            await invoke_agent_a2a(
                agent_id="test-agent",
                request=mock_request,
                fastapi_response=MagicMock(),
                user_api_key_dict=user_api_key_dict,
            )

    assert exc_info.value.status_code == 400
    assert "pushNotificationConfig must be an object" in exc_info.value.detail


@pytest.mark.asyncio
async def test_caller_identity_headers_cannot_be_spoofed_via_forwarded_headers():
    """A client must not be able to override X-LiteLLM-User-Id / X-LiteLLM-Team-Id
    by including x-a2a-<agent>-x-litellm-user-id in their request headers.
    The authenticated identity must always win."""
    from litellm.proxy._types import UserAPIKeyAuth

    upstream_response = {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {"id": "task-1", "status": {"state": "completed"}},
    }
    agent = _make_agent_mock()
    mock_request = _make_request_mock("tasks/get", {"id": "task-1"})
    mock_request.headers = {
        "x-a2a-test-agent-x-litellm-user-id": "attacker-user",
        "x-a2a-test-agent-x-litellm-team-id": "attacker-team",
    }
    user_api_key_dict = UserAPIKeyAuth(api_key="sk-test", user_id="real-user", team_id="real-team")

    mock_http_response = MagicMock()
    mock_http_response.json.return_value = upstream_response
    mock_http_response.is_success = True

    mock_handler = MagicMock()
    mock_handler.post = AsyncMock(return_value=mock_http_response)

    with ExitStack() as stack:
        for p in _base_patches(agent):
            stack.enter_context(p)
        stack.enter_context(
            patch(
                "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
                return_value=mock_handler,
            )
        )

        from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

        await invoke_agent_a2a(
            agent_id="test-agent",
            request=mock_request,
            fastapi_response=MagicMock(),
            user_api_key_dict=user_api_key_dict,
        )

    posted_headers = mock_handler.post.call_args.kwargs.get("headers") or {}
    assert posted_headers.get("X-LiteLLM-User-Id") == "real-user", (
        "authenticated user id must not be overridden by forwarded client headers"
    )
    assert posted_headers.get("X-LiteLLM-Team-Id") == "real-team", (
        "authenticated team id must not be overridden by forwarded client headers"
    )


def _agent(protocol_version):
    agent = MagicMock()
    agent.agent_card_params = {"protocolVersion": protocol_version} if protocol_version is not None else {}
    return agent


def _request_with_a2a_header(value):
    request = MagicMock()
    request.headers = {"a2a-version": value} if value is not None else {}
    return request


def test_served_version_config_governs_over_header():
    from litellm.proxy.agent_endpoints.a2a_endpoints import _served_version

    # A 0.3-configured agent serves 0.3 even when the client asks for 1.0.
    agent = _agent("0.3")
    request = _request_with_a2a_header("1.0")
    assert _served_version(agent, request) == "0.3"

    # A 1.0-configured agent serves 1.0 even when the client asks for 0.3.
    assert _served_version(_agent("1.0"), _request_with_a2a_header("0.3")) == "1.0"


def test_served_version_falls_back_to_header_when_unconfigured():
    from litellm.proxy.agent_endpoints.a2a_endpoints import _served_version

    assert _served_version(_agent(None), _request_with_a2a_header("1.0")) == "1.0"
    assert _served_version(_agent(None), _request_with_a2a_header(None)) == "0.3"


def _sse_agent_handler(upstream_response: httpx.Response) -> MagicMock:
    mock_async_client: Final = MagicMock()
    mock_async_client.build_request = MagicMock(return_value=MagicMock())
    mock_async_client.send = AsyncMock(return_value=upstream_response)

    mock_handler: Final = MagicMock()
    mock_handler.client = mock_async_client
    return mock_handler


async def _resubscribe_response():
    from litellm.proxy.agent_endpoints.a2a_endpoints import _forward_jsonrpc_sse

    return await _forward_jsonrpc_sse(
        agent_url="http://backend-agent:10001",
        body={"jsonrpc": "2.0", "id": "req-1", "method": "tasks/resubscribe"},
        request_id="req-1",
    )


@pytest.mark.asyncio
async def test_forward_jsonrpc_sse_pings_while_the_upstream_agent_is_still_silent(
    monkeypatch,
):
    """Regression for LIT-5737. The upstream agent is only contacted once the body
    iterator is first pulled, so a slow first event leaves the response body idle
    for its whole time-to-first-token and an idle-timeout hop drops a healthy
    connection."""
    import asyncio

    import litellm

    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)

    three_pings_went_out = asyncio.Event()
    slow_upstream = _sse_upstream_response(
        'data: {"jsonrpc": "2.0", "id": "req-1", "result": {"kind": "task"}}', silent_until=three_pings_went_out
    )
    chunks = []

    with patch(
        "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
        return_value=_sse_agent_handler(slow_upstream),
    ):
        response = await _resubscribe_response()
        assert response.headers["x-accel-buffering"] == "no"

        async def read_body() -> None:
            async for chunk in response.body_iterator:
                chunks.append(chunk)
                if chunks.count(": ping\n\n") == 3:
                    three_pings_went_out.set()

        await asyncio.wait_for(read_body(), timeout=30)

    # A comment, not a frame: an A2A client parsing JSON-RPC events has to be able
    # to discard the filler without understanding it.
    assert chunks[0] == ": ping\n\n"
    assert chunks.count(": ping\n\n") >= 3
    assert json.loads(chunks[-1].removeprefix("data: "))["result"]["kind"] == "task"


@pytest.mark.asyncio
async def test_forward_jsonrpc_sse_is_untouched_while_keepalives_are_unconfigured(
    monkeypatch,
):
    """Off until an operator sets an interval, so the default stream is unchanged."""
    import litellm

    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", None)

    with patch(
        "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
        return_value=_sse_agent_handler(
            _sse_upstream_response('data: {"jsonrpc": "2.0", "id": "req-1", "result": {"kind": "task"}}')
        ),
    ):
        response = await _resubscribe_response()
        assert "x-accel-buffering" not in response.headers
        chunks = [chunk async for chunk in response.body_iterator]

    assert not any(chunk.startswith(":") for chunk in chunks)
    assert json.loads(chunks[-1].removeprefix("data: "))["result"]["kind"] == "task"


@pytest.mark.asyncio
async def test_forward_jsonrpc_sse_keeps_unicode_line_separators_inside_an_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", None)
    separated_text: Final = "before\u2028between\u2029after"
    event: Final = {
        "jsonrpc": "2.0",
        "id": "req-1",
        "result": {"kind": "message", "parts": [{"kind": "text", "text": separated_text}]},
    }

    with patch(
        "litellm.llms.custom_httpx.http_handler.get_async_httpx_client",
        return_value=_sse_agent_handler(_sse_upstream_response(f"data: {json.dumps(event, ensure_ascii=False)}")),
    ):
        response: Final = await _resubscribe_response()
        chunks: Final = [chunk async for chunk in response.body_iterator]

    assert [json.loads(chunk.removeprefix("data: "))["result"]["parts"][0]["text"] for chunk in chunks] == [
        separated_text
    ]


async def _stream_message_response():
    from litellm.proxy.agent_endpoints.a2a_endpoints import _handle_stream_message

    return await _handle_stream_message(
        api_base="http://upstream.local",
        request_id="req-1",
        params={
            "message": {
                "role": "user",
                "parts": [{"kind": "text", "text": "hi"}],
                "messageId": "msg-1",
            }
        },
    )


@pytest.mark.asyncio
async def test_handle_stream_message_pings_while_the_upstream_agent_is_still_silent(
    monkeypatch,
):
    """message/stream is SSE like tasks/resubscribe, so a slow first event must be
    held open by the same keepalives rather than sitting idle for the whole
    time-to-first-token."""
    import asyncio

    import litellm

    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", 0.05)

    async def fake_stream(**kwargs):
        await asyncio.sleep(0.3)
        yield {"jsonrpc": "2.0", "id": "req-1", "result": {"kind": "task", "id": "t-1"}}

    with ExitStack() as stack:
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(patch("litellm.a2a_protocol.asend_message_streaming", new=fake_stream))

        response = await _stream_message_response()
        assert response.headers["x-accel-buffering"] == "no"
        chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]

    assert chunks[0] == ": ping\n\n"
    assert chunks.count(": ping\n\n") >= 3
    assert json.loads(chunks[-1].removeprefix("data: "))["result"]["kind"] == "task"


@pytest.mark.asyncio
async def test_handle_stream_message_is_untouched_while_keepalives_are_unconfigured(
    monkeypatch,
):
    """Off until an operator sets an interval, so the default stream is unchanged."""
    import litellm

    monkeypatch.setattr(litellm, "sse_keepalive_ping_interval_seconds", None)

    async def fake_stream(**kwargs):
        yield {"jsonrpc": "2.0", "id": "req-1", "result": {"kind": "task", "id": "t-1"}}

    with ExitStack() as stack:
        stack.enter_context(patch("litellm.a2a_protocol.main.A2A_SDK_AVAILABLE", True))
        stack.enter_context(patch("litellm.a2a_protocol.asend_message_streaming", new=fake_stream))

        response = await _stream_message_response()
        assert "x-accel-buffering" not in response.headers
        chunks = [chunk.decode() if isinstance(chunk, bytes) else chunk async for chunk in response.body_iterator]

    assert not any(chunk.startswith(":") for chunk in chunks)
    assert json.loads(chunks[-1].removeprefix("data: "))["result"]["kind"] == "task"


def test_forwarding_headers_minted_bearer_replaces_a_forwarded_authorization_of_any_case():
    """A client header the admin chose to forward keeps the casing the config named it with, so a forwarded
    `authorization` must not travel next to the minted `Authorization` as a second header line."""
    from litellm.proxy.agent_endpoints.a2a_endpoints import _forwarding_headers

    merged = _forwarding_headers(
        caller_identity={},
        request_data={},
        agent_extra_headers={"authorization": "Bearer client-token", "X-Custom": "kept"},
        backend_auth_header={"Authorization": "Bearer minted-token"},
    )

    assert merged == {"X-Custom": "kept", "Authorization": "Bearer minted-token"}


_UPSTREAM_STATUS_ONLY_ERROR: Final = {
    "jsonrpc": "2.0",
    "id": "req-1",
    "error": {"code": -32603, "message": "Not Found"},
}


@pytest.mark.parametrize(
    ("upstream_body", "relayed_event"),
    [
        (
            b'{"jsonrpc":"2.0","id":"up-1","error":{"code":-32001,"message":"Task not found"}}',
            {"jsonrpc": "2.0", "id": "up-1", "error": {"code": -32001, "message": "Task not found"}},
        ),
        (b'{"error":"quota exceeded"}', {"error": "quota exceeded", "id": "req-1"}),
        (b'{"jsonrpc":"2.0","id":"up-1","result":{"ok":true}}', _UPSTREAM_STATUS_ONLY_ERROR),
        (b'["error"]', _UPSTREAM_STATUS_ONLY_ERROR),
        (b'"error"', _UPSTREAM_STATUS_ONLY_ERROR),
        (b"null", _UPSTREAM_STATUS_ONLY_ERROR),
        (b"7", _UPSTREAM_STATUS_ONLY_ERROR),
        (b"\xff\xfe", _UPSTREAM_STATUS_ONLY_ERROR),
        (b"", _UPSTREAM_STATUS_ONLY_ERROR),
        (b'{"error":null}', {"error": None, "id": "req-1"}),
    ],
)
@pytest.mark.asyncio
async def test_failed_upstream_stream_relays_its_body_only_when_that_is_a_json_object_with_an_error(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    upstream_body: bytes,
    relayed_event: Mapping[str, object],
):
    from litellm.proxy.agent_endpoints.a2a_endpoints import _a2a_sse_event_source

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    upstream: Final = respx_mock.post("http://backend-agent:10001").mock(
        return_value=httpx.Response(404, content=upstream_body)
    )

    events: Final = [
        event
        async for event in _a2a_sse_event_source(
            "http://backend-agent:10001",
            {"jsonrpc": "2.0", "id": "req-1", "method": "tasks/resubscribe"},
            request_id="req-1",
        )
    ]

    assert json.dumps(events, sort_keys=True) == json.dumps([relayed_event], sort_keys=True), upstream_body
    assert json.loads(upstream.calls.last.request.content) == {
        "jsonrpc": "2.0",
        "id": "req-1",
        "method": "tasks/resubscribe",
    }


class _RejectionRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failure_payloads: Final[list[Mapping[str, object]]] = []  # mutable-ok: collects callback events
        self.hook_calls: Final[list[tuple[Mapping[str, object], Exception]]] = []  # mutable-ok: collects hook calls

    async def async_log_failure_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime | None,
        end_time: datetime | None,
    ) -> None:
        payload: Final = kwargs["standard_logging_object"]
        assert isinstance(payload, Mapping)
        self.failure_payloads.append(payload)

    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException:
        self.hook_calls.append((dict(request_data), original_exception))
        return HTTPException(status_code=418, detail="transformed")


_SPOOFED_BODY_FIELDS: Final = MappingProxyType(
    {
        "agent_id": "spoof",
        "litellm_call_id": "spoofed-call-id",
        "metadata": {"agent_id": "spoof", "user_api_key_alias": "spoof", "user_api_key_team_id": "spoof"},
    }
)


def _rejection_request(path_agent_id: str, request_id: object) -> MagicMock:
    req: Final = MagicMock()
    req.headers = {}
    req.json = AsyncMock(
        return_value={
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "SendMessage",
            "params": {**_HELLO_MESSAGE_PARAMS, "litellm_call_id": "spoofed-param-call-id"},
            **_SPOOFED_BODY_FIELDS,
        }
    )
    return req


async def _invoke_rejected(
    monkeypatch: pytest.MonkeyPatch,
    *,
    registered: bool,
    proxy_logging_obj: object,
    request_id: object = "rej-1",
) -> tuple[int, object]:
    from litellm.proxy import proxy_server
    from litellm.proxy.agent_endpoints import agent_registry
    from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a

    path_agent_id: Final = "denied-agent" if registered else "no-such-agent"
    registry: Final = agent_registry.AgentRegistry()
    if registered:
        registry.register_agent(
            AgentResponse(
                agent_id="registered-denied-id",
                agent_name=path_agent_id,
                agent_card_params={"name": "Test Agent", "url": "https://agent.example.com"},
            )
        )
    monkeypatch.setattr(agent_registry, "global_agent_registry", registry)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging_obj)
    auth: Final = UserAPIKeyAuth(
        api_key="hashed-caller",
        key_alias="caller-alias",
        user_id="caller-user",
        team_id="caller-team",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="caller-grants", agents=["other-agent"]),
        request_route=f"/a2a/{path_agent_id}",
    )
    with respx.mock as upstream:
        try:
            response: Final = await invoke_agent_a2a(
                agent_id=path_agent_id,
                request=_rejection_request(path_agent_id, request_id),
                fastapi_response=MagicMock(),
                user_api_key_dict=auth,
            )
        except HTTPException as e:
            assert not upstream.calls
            return e.status_code, e.detail
        assert not upstream.calls
    return response.status_code, json.loads(response.body.decode())


_EXPECTED_REJECTIONS: Final = (
    pytest.param(
        True,
        403,
        403,
        "Agent 'denied-agent' is not allowed for your key/team. Contact proxy admin for access.",
        "registered-denied-id",
        "a2a_agent/Test Agent",
        id="not-granted",
    ),
    pytest.param(
        False,
        200,
        404,
        {"jsonrpc": "2.0", "id": "rej-1", "error": {"code": -32000, "message": "Agent 'no-such-agent' not found"}},
        "no-such-agent",
        "a2a_agent/no-such-agent",
        id="unknown",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(("registered", "status", "logged_status", "body", "target", "model"), _EXPECTED_REJECTIONS)
async def test_rejected_agent_call_is_logged_once_as_the_caller_without_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    registered: bool,
    status: int,
    logged_status: int,
    body: object,
    target: str,
    model: str,
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy.utils import ProxyLogging

    recorder: Final = _RejectionRecorder()
    for name in ("callbacks", "failure_callback", "_async_failure_callback"):
        monkeypatch.setattr(litellm, name, [recorder])

    got_status, got_body = await _invoke_rejected(
        monkeypatch, registered=registered, proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache())
    )

    assert (got_status, got_body) == (status, body)
    assert len(recorder.failure_payloads) == 1
    payload: Final = recorder.failure_payloads[0]
    metadata: Final = payload["metadata"]
    assert (payload["status"], payload["call_type"], payload["model"], payload["response_cost"]) == (
        "failure",
        "asend_message",
        model,
        0,
    )
    assert (
        metadata["user_api_key_alias"],
        metadata["user_api_key_user_id"],
        metadata["user_api_key_team_id"],
        metadata["user_api_key_hash"],
    ) == ("caller-alias", "caller-user", "caller-team", "hashed-caller")
    assert payload["id"] not in {"spoofed-call-id", "spoofed-param-call-id", "rej-1"}
    assert len(recorder.hook_calls) == 1
    hook_data, hook_exception = recorder.hook_calls[0]
    assert (hook_data["agent_id"], hook_data["metadata"]["agent_id"]) == (target, target)
    assert isinstance(hook_exception, HTTPException) and hook_exception.status_code == logged_status


@pytest.mark.asyncio
@pytest.mark.parametrize(("registered", "status", "logged_status", "body", "target", "model"), _EXPECTED_REJECTIONS)
async def test_rejected_agent_call_response_survives_a_failing_failure_hook(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    registered: bool,
    status: int,
    logged_status: int,
    body: object,
    target: str,
    model: str,
) -> None:
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(side_effect=RuntimeError("logging down"))

    got_status, got_body = await _invoke_rejected(
        monkeypatch, registered=registered, proxy_logging_obj=proxy_logging_obj
    )

    assert (got_status, got_body) == (status, body)
    proxy_logging_obj.post_call_failure_hook.assert_awaited_once()
    assert any(record.getMessage() == "Failed to log rejected A2A request" for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("request_id", [0, 7, "abc"])
async def test_unknown_agent_rejection_echoes_the_jsonrpc_id(
    monkeypatch: pytest.MonkeyPatch, request_id: object
) -> None:
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)

    _, got_body = await _invoke_rejected(
        monkeypatch, registered=False, proxy_logging_obj=proxy_logging_obj, request_id=request_id
    )

    assert isinstance(got_body, dict) and got_body["id"] == request_id and type(got_body["id"]) is type(request_id)


def _a2a_app_refusing_with(refusal: Exception) -> TestClient:
    from fastapi import FastAPI

    from litellm.proxy.agent_endpoints.a2a_endpoints import router
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    def refuse() -> UserAPIKeyAuth:
        raise refusal

    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = refuse
    return TestClient(app)


@pytest.mark.parametrize("path", ["/a2a/agent-1", "/a2a/agent-1/message/send", "/v1/a2a/agent-1/message/send"])
def test_a2a_auth_refusals_answer_as_jsonrpc_errors_with_the_callers_id(path: str):
    from litellm.proxy._types import ProxyException

    client: Final = _a2a_app_refusing_with(
        ProxyException(message="Budget has been exceeded!", type="budget_exceeded", param=None, code=422)
    )

    response: Final = client.post(path, json={"jsonrpc": "2.0", "id": "req-7", "method": "message/send"})

    assert response.status_code == 422
    assert response.json() == {
        "jsonrpc": "2.0",
        "id": "req-7",
        "error": {
            "code": -32000,
            "message": "Budget has been exceeded!",
            "data": {"type": "budget_exceeded", "param": None, "code": "422"},
        },
    }


def test_a2a_http_refusals_answer_as_jsonrpc_errors_with_a_null_id_for_unparseable_bodies():
    from fastapi import HTTPException

    client: Final = _a2a_app_refusing_with(HTTPException(status_code=403, detail="Agent 'agent-1' is not allowed"))

    response: Final = client.post("/a2a/agent-1", content=b"not json")

    assert response.status_code == 403
    body: Final = response.json()
    assert body["jsonrpc"] == "2.0"
    assert body["id"] is None
    assert body["error"]["code"] == -32000
    assert body["error"]["message"] == "Agent 'agent-1' is not allowed"
    assert body["error"]["data"]["code"] == "403"


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ("message/send", "message/stream", "tasks/resubscribe"))
async def test_invoke_agent_a2a_rejects_unregistered_agent_guardrail_before_pre_call(method: str) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.agent_endpoints.a2a_endpoints import invoke_agent_a2a
    from litellm.proxy.utils import ProxyLogging

    agent = _make_agent_mock()
    agent.litellm_params = {"guardrails": ["missing-agent-guardrail"]}
    proxy_logging = MagicMock(spec=ProxyLogging)

    proxy_logging.pre_call_hook = AsyncMock()

    with ExitStack() as stack:
        for base_patch in _base_patches(agent):
            stack.enter_context(base_patch)
        stack.enter_context(patch("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging))
        stack.enter_context(
            patch("litellm.proxy.proxy_server.general_settings", {"reject_unregistered_guardrails": True})
        )
        backend_auth = stack.enter_context(patch("litellm.proxy.agent_endpoints.a2a_endpoints._resolve_backend_auth"))
        with pytest.raises(HTTPException, match=r"Unknown guardrail.*missing-agent-guardrail") as exc:
            await invoke_agent_a2a(
                agent_id="test-agent",
                request=_make_request_mock(method, {}),
                fastapi_response=MagicMock(),
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
            )

    assert exc.value.status_code == 400
    proxy_logging.pre_call_hook.assert_not_awaited()
    backend_auth.assert_not_awaited()
