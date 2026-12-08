import json
from collections.abc import Mapping
from datetime import datetime
from typing import Final
from uuid import uuid4

import httpx
import pytest
import respx
from fastapi import HTTPException
from fastapi.testclient import TestClient

import litellm
from litellm.caching import DualCache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy import proxy_server
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import LITELLM_SESSION_TOKEN_PREFIX, ExperimentalUIJWTToken
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import ModelResponse
from tests._master_key import MASTER_KEY

_PROXY: Final = "/antigravity/code-assist/v1internal:"
_UPSTREAM: Final = "https://cloudcode-pa.googleapis.com/v1internal:"


class _UsageLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[tuple[object, object, object]] = []

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        if isinstance(response_obj, ModelResponse):
            usage: Final = getattr(response_obj, "usage", None)
            self.events.append((kwargs.get("model"), kwargs.get("response_cost"), getattr(usage, "total_tokens", None)))


class _DenyRequest(CustomGuardrail):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict[str, object], call_type: str
    ) -> None:
        raise HTTPException(403, "Blocked by the pre-call guardrail")


@pytest.fixture
def credentials(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    monkeypatch.setattr(proxy_server, "master_key", MASTER_KEY)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    return {"Authorization": f"Bearer {uuid4().hex}", "x-litellm-api-key": MASTER_KEY}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("use_daily", [False, True])
async def test_code_assist_relays_google_wire_format_and_logs_subscription_usage(
    monkeypatch: pytest.MonkeyPatch, credentials: dict[str, str], stream: bool, use_daily: bool, httpx_transport: None
) -> None:
    if use_daily:
        credentials["x-litellm-code-assist-upstream"] = "daily-cloudcode-pa.googleapis.com"
    logger: Final = _UsageLogger()
    monkeypatch.setattr(litellm, "_async_success_callback", [logger])
    monkeypatch.setattr(litellm, "price_subscriptions_at_api_rates", False)
    payload: Final = {"model": "gemini-2.5-flash", "project": "test-project", "request": {"contents": []}}
    google_response: Final = {
        "response": {
            "candidates": [{"content": {"role": "model", "parts": [{"text": "hello"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7},
        }
    }
    wire: Final = (
        f"data: {json.dumps(google_response)}\n\n".encode() if stream else json.dumps(google_response).encode()
    )
    suffix: Final = "streamGenerateContent?alt=sse" if stream else "generateContent"
    content_type: Final = "text/event-stream" if stream else "application/json"
    upstream_url: Final = "https://daily-cloudcode-pa.googleapis.com/v1internal:" if use_daily else _UPSTREAM
    with respx.mock as upstream:
        google: Final = upstream.post(upstream_url + suffix).respond(
            200, headers={"content-type": content_type}, content=wire
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://test"
        ) as client:
            result: Final = await client.post(
                _PROXY + suffix,
                headers={**credentials, "X-Pass-X-Unapproved": "example"},
                json=payload,
            )
            await GLOBAL_LOGGING_WORKER.flush()
        assert result.status_code == 200, result.text
        assert result.content == wire
        request: Final = google.calls.last.request
        assert json.loads(request.content) == payload
        assert request.headers["authorization"] == credentials["Authorization"]
        assert "x-litellm-api-key" not in request.headers
        assert "x-litellm-code-assist-upstream" not in request.headers
        assert "x-unapproved" not in request.headers
    assert logger.events == [("gemini-2.5-flash", 0.0, 7)]


def test_code_assist_requires_authentication_even_in_no_auth_mode(
    monkeypatch: pytest.MonkeyPatch, credentials: dict[str, str], httpx_transport: None
) -> None:
    monkeypatch.setattr(proxy_server, "master_key", None)
    with respx.mock(assert_all_called=False) as upstream:
        google: Final = upstream.post(_UPSTREAM + "loadCodeAssist").respond(200)
        result: Final = TestClient(proxy_server.app).post(_PROXY + "loadCodeAssist", headers=credentials, json={})
    assert result.status_code == 401, result.text
    assert not google.called


def test_code_assist_accepts_admin_cli_session_without_relaying_its_credential(
    credentials: dict[str, str], httpx_transport: None
) -> None:
    admin: Final = LiteLLM_UserTable(user_id="cli-admin", user_role=LitellmUserRoles.PROXY_ADMIN.value)
    session: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(admin)
    with respx.mock as upstream:
        google: Final = upstream.post(_UPSTREAM + "loadCodeAssist").respond(200, json={"done": True})
        result: Final = TestClient(proxy_server.app).post(
            _PROXY + "loadCodeAssist",
            headers={**credentials, "x-litellm-api-key": session, "x-goog-api-client": session},
            json={},
        )
        assert result.status_code == 200, result.text
        assert result.json() == {"done": True}
        assert google.calls.last.request.headers["authorization"] == credentials["Authorization"]
        assert "x-litellm-api-key" not in google.calls.last.request.headers
        assert "x-goog-api-client" not in google.calls.last.request.headers


def _padded_admin_session() -> tuple[str, str]:
    admin: Final = LiteLLM_UserTable(user_id="cli-admin", user_role=LitellmUserRoles.PROXY_ADMIN.value)
    for team_alias in ("qa", "qa1", "qa12"):
        session: Final = ExperimentalUIJWTToken.get_cli_jwt_auth_token(admin, team_alias=team_alias)
        padding: Final = -len(session.removeprefix(LITELLM_SESSION_TOKEN_PREFIX)) % 4
        if padding:
            return session, session + "=" * padding
    raise AssertionError("Expected a CLI session that can be padded")


def test_code_assist_rejects_a_padded_litellm_session_as_google_authorization(
    credentials: dict[str, str], httpx_transport: None
) -> None:
    session, padded = _padded_admin_session()
    with respx.mock(assert_all_called=False) as upstream:
        google: Final = upstream.post(_UPSTREAM + "loadCodeAssist").respond(200)
        result: Final = TestClient(proxy_server.app).post(
            _PROXY + "loadCodeAssist",
            headers={**credentials, "x-litellm-api-key": session, "Authorization": f"Bearer {padded}"},
            json={},
        )
    assert result.status_code == 401, result.text
    assert result.json() == {"detail": "A Google access token is required."}
    assert not google.called


@pytest.mark.asyncio
@pytest.mark.parametrize("malformed", [False, True])
async def test_code_assist_filters_session_copies_from_logging_and_response_hooks(
    monkeypatch: pytest.MonkeyPatch, credentials: dict[str, str], httpx_transport: None, malformed: bool
) -> None:
    session, padded = _padded_admin_session()
    logged_headers: Final[list[object]] = []
    hook_headers: Final[list[object]] = []

    class HeaderLogger(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            logged_headers.append(kwargs["litellm_params"]["proxy_server_request"]["headers"])

        async def async_post_call_response_headers_hook(
            self, data, user_api_key_dict, response, request_headers=None, litellm_call_info=None
        ):
            hook_headers.append(request_headers)

    logger: Final = HeaderLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])
    monkeypatch.setattr(litellm, "_async_success_callback", [logger])
    headers: Final = {
        **credentials,
        "x-litellm-api-key": session,
        "x-goog-api-client": f"Bearer {LITELLM_SESSION_TOKEN_PREFIX}invalid!" if malformed else padded,
        "User-Agent": "antigravity",
    }
    with respx.mock as upstream:
        google: Final = upstream.post(_UPSTREAM + "generateContent").respond(
            200, json={"response": {"usageMetadata": {"totalTokenCount": 7}}}
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://test"
        ) as client:
            result: Final = await client.post(
                _PROXY + "generateContent", headers=headers, json={"model": "gemini-2.5-flash"}
            )
            await GLOBAL_LOGGING_WORKER.flush()
        assert result.status_code == 200, result.text
        assert google.calls.last.request.headers["authorization"] == credentials["Authorization"]
        assert "x-goog-api-client" not in google.calls.last.request.headers
    for observed in (logged_headers, hook_headers):
        assert len(observed) == 1
        assert isinstance(observed[0], Mapping)
        assert "x-goog-api-client" not in observed[0]
        assert observed[0]["authorization"] != credentials["Authorization"]
        assert observed[0]["user-agent"] == "antigravity"


@pytest.mark.asyncio
@pytest.mark.parametrize("with_length", [False, True])
async def test_code_assist_limits_request_size_before_forwarding(with_length: bool) -> None:
    chunk: Final = b" " * (1024 * 1024)

    async def content():
        for _ in range(17):
            yield chunk

    headers: Final = {
        "x-litellm-api-key": uuid4().hex,
        "Content-Type": "application/json",
        **({"Content-Length": str(len(chunk) * 17)} if with_length else {}),
    }
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://test") as client:
        result: Final = await client.post(_PROXY + "loadCodeAssist", headers=headers, content=content())
    assert result.status_code == 413, result.text


def test_code_assist_requires_a_litellm_key_separate_from_google_authorization(
    credentials: dict[str, str], httpx_transport: None
) -> None:
    with respx.mock(assert_all_called=False) as upstream:
        google: Final = upstream.post(_UPSTREAM + "loadCodeAssist").respond(200)
        result: Final = TestClient(proxy_server.app).post(
            _PROXY + "loadCodeAssist", headers={"Authorization": f"Bearer {credentials['x-litellm-api-key']}"}, json={}
        )
    assert result.status_code == 401
    assert not google.called


@pytest.mark.parametrize(
    "upstreams",
    [
        ["https://untrusted.example.test"],
        ["cloudcode-pa.googleapis.com", "daily-cloudcode-pa.googleapis.com"],
    ],
)
def test_code_assist_rejects_invalid_upstream_selection(
    credentials: dict[str, str], upstreams: list[str], httpx_transport: None
) -> None:
    with respx.mock as upstream:
        result: Final = TestClient(proxy_server.app).post(
            _PROXY + "loadCodeAssist",
            headers=[*credentials.items(), *(("x-litellm-code-assist-upstream", host) for host in upstreams)],
            json={},
        )
    assert result.status_code == 400, result.text
    assert "Invalid Google Code Assist upstream." in result.text
    assert not upstream.calls


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", ":fetchAdminControls"),
        ("POST", ":fetchAvailableModels"),
        ("POST", ":fetchUserInfo"),
        ("POST", ":listModelConfigs"),
        ("GET", "/operations/onboarding-123"),
    ],
)
def test_code_assist_forwards_startup_and_operation_requests(
    credentials: dict[str, str], method: str, path: str, httpx_transport: None
) -> None:
    response: Final = {"done": True}
    with respx.mock as upstream:
        upstream.request(method, _UPSTREAM.removesuffix(":") + path).respond(200, json=response)
        result: Final = TestClient(proxy_server.app).request(
            method, _PROXY.removesuffix(":") + path, headers=credentials
        )
    assert result.status_code == 200, result.text
    assert result.json() == response


@pytest.mark.parametrize("suffix", ["generateContent", "streamGenerateContent?alt=sse"])
def test_code_assist_runs_shared_pre_call_guardrails(
    monkeypatch: pytest.MonkeyPatch, credentials: dict[str, str], suffix: str, httpx_transport: None
) -> None:
    guardrail: Final = _DenyRequest(
        guardrail_name="deny-code-assist", default_on=True, event_hook=GuardrailEventHooks.pre_call
    )
    monkeypatch.setattr(litellm, "callbacks", [guardrail])
    with respx.mock(assert_all_called=False) as upstream:
        google: Final = upstream.post(_UPSTREAM + suffix).respond(200)
        result: Final = TestClient(proxy_server.app).post(
            _PROXY + suffix, headers=credentials, json={"model": "gemini-2.5-flash"}
        )
    assert result.status_code == 403, result.text
    assert "Blocked by the pre-call guardrail" in result.text
    assert not google.called


@pytest.mark.parametrize("suffix", ["generateContent", "streamGenerateContent?alt=sse"])
def test_code_assist_relays_google_error_and_retry_after(
    credentials: dict[str, str], suffix: str, httpx_transport: None
) -> None:
    error: Final = {"error": {"code": 429, "message": "Quota exhausted"}}
    with respx.mock as upstream:
        upstream.post(_UPSTREAM + suffix).respond(429, headers={"Retry-After": "30"}, json=error)
        result: Final = TestClient(proxy_server.app).post(_PROXY + suffix, headers=credentials, json={})
    assert result.status_code == 429, result.text
    assert result.headers["Retry-After"] == "30"
    assert result.json() == error


def test_code_assist_does_not_follow_upstream_redirects(credentials: dict[str, str], httpx_transport: None) -> None:
    redirect: Final = "https://another-service.example.test/receive"
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(_UPSTREAM + "loadCodeAssist").respond(307, headers={"Location": redirect}, json={})
        other_service: Final = upstream.post(redirect).respond(200)
        result: Final = TestClient(proxy_server.app, follow_redirects=False).post(
            _PROXY + "loadCodeAssist", headers=credentials, json={}
        )
    assert result.status_code == 307, result.text
    assert not other_service.called
