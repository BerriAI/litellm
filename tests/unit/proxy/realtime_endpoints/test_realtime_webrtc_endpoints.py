"""
Tests for LiteLLM proxy realtime WebRTC HTTP endpoints:
- POST /v1/realtime/client_secrets
- POST /v1/realtime/calls
"""

import asyncio
import contextlib
import contextvars
import functools
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import Final, Protocol
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from starlette.datastructures import Headers
from starlette.routing import Match
from starlette.websockets import WebSocketDisconnect

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.litellm_core_utils.core_helpers import as_str_mapping, json_loaded
from litellm.litellm_core_utils.realtime_errors import close_after_upstream_handshake_refusal
from litellm.litellm_core_utils.realtime_streaming import TRANSLATION_GUARDRAILS_UNSUPPORTED_MESSAGE
from litellm.proxy._lazy_features import LAZY_FEATURES, attach_lazy_features, reserve_lazy_slot
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_value_helper,
    encrypt_value_helper,
)
from litellm._internal_context import current_service_target
from litellm.proxy.realtime_endpoints.endpoints import (
    _ALLOWED_SESSION_TYPES,
    CallSidebandSession,
    MeteredCall,
    RealtimeCallSidebands,
    _coerce_realtime_session_type,
    _decode_realtime_token_payload,
    _encode_realtime_token_payload,
    _prepare_client_secret_session,
    realtime_call_sidebands,
)
from litellm.proxy.realtime_endpoints.sideband import (
    SIDEBAND_ATTACH_TIMEOUT_SECONDS,
    SIDEBAND_CLAIM_JOINING_POLL_SECONDS,
    SIDEBAND_CLAIM_JOINING_WAIT_SECONDS,
    SIDEBAND_CLAIM_RENEW_SECONDS,
    SIDEBAND_CLAIM_TTL_SECONDS,
    SIDEBAND_CLAIM_WAIT_SECONDS,
    CallSidebandStart,
    SidebandCallGone,
    SidebandClaim,
    SidebandClaims,
    SidebandClaimHolder,
    SidebandClaimStore,
    SidebandClientWebSocket,
    SidebandJoined,
    SidebandNotJoined,
    SidebandRefusedByProxy,
)
from litellm.proxy.utils import InternalUsageCache
from litellm.redis.stores.rate_limits import RateLimitScope
from litellm.types.realtime import (
    RealtimeAudioInputConfig,
    RealtimeAudioTranscriptionConfig,
    RealtimeClientSecretRequest,
    RealtimeSessionAudioConfig,
    RealtimeSessionConfig,
)
from tests._support.rust_parallel_request_limiter import PROXY_MaxParallelRequestsHandler_v3

# --- Unit tests: token encode/decode helpers ---


def test_encode_realtime_token_payload():
    payload = _encode_realtime_token_payload(
        ephemeral_key="epk_abc123",
        model_id="gpt-4o-realtime-preview",
        user_id="user-1",
        team_id="team-1",
        expires_at=1234567890,
    )
    decoded = json.loads(payload)
    assert decoded["v"] == "realtime_v1"
    assert decoded["ephemeral_key"] == "epk_abc123"
    assert decoded["model_id"] == "gpt-4o-realtime-preview"
    assert decoded["user_id"] == "user-1"
    assert decoded["team_id"] == "team-1"
    assert decoded["expires_at"] == 1234567890


def test_encode_realtime_token_payload_none_optional_fields():
    payload = _encode_realtime_token_payload(
        ephemeral_key="epk_xyz",
        model_id="gpt-4o-realtime",
        user_id=None,
        team_id=None,
        expires_at=None,
    )
    decoded = json.loads(payload)
    assert decoded["user_id"] == ""
    assert decoded["team_id"] == ""
    assert decoded["expires_at"] is None


def test_decode_realtime_token_payload_valid():
    future_expires_at = int(time.time()) + 3600
    payload = _encode_realtime_token_payload(
        ephemeral_key="epk_abc",
        model_id="gpt-4o",
        user_id=None,
        team_id=None,
        expires_at=future_expires_at,
    )
    decrypted = json.loads(payload)  # simulate decrypted value
    result = _decode_realtime_token_payload(json.dumps(decrypted))
    assert result is not None
    assert result["ephemeral_key"] == "epk_abc"
    assert result["model_id"] == "gpt-4o"
    assert result["expires_at"] == future_expires_at


def test_decode_realtime_token_payload_invalid_version():
    payload = json.dumps(
        {
            "v": "realtime_v2",
            "ephemeral_key": "epk",
            "model_id": "gpt-4o",
        }
    )
    assert _decode_realtime_token_payload(payload) is None


def test_decode_realtime_token_payload_invalid_json():
    assert _decode_realtime_token_payload("not-json") is None


def test_decode_realtime_token_payload_missing_ephemeral_key():
    payload = json.dumps({"v": "realtime_v1", "model_id": "gpt-4o"})
    assert _decode_realtime_token_payload(payload) is None


def test_decode_realtime_token_payload_ephemeral_key_not_string():
    payload = json.dumps(
        {
            "v": "realtime_v1",
            "ephemeral_key": 123,
            "model_id": "gpt-4o",
        }
    )
    assert _decode_realtime_token_payload(payload) is None


# --- Integration tests: proxy endpoints (mocked upstream) ---


@pytest.fixture
def proxy_app(monkeypatch):
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "master_key", "sk-test-master-key")
    return proxy_server.app


@pytest.fixture
def mock_route_request_client_secrets():
    """Mock route_request to return a fake upstream client_secrets response."""
    future_expires_at = int(time.time()) + 3600
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.text = f'{{"value":"upstream_ephemeral_key","expires_at":{future_expires_at}}}'
    mock_resp.content = f'{{"value":"upstream_ephemeral_key","expires_at":{future_expires_at}}}'.encode()
    mock_resp.headers = {}
    mock_resp.json.return_value = {
        "value": "upstream_ephemeral_key",
        "expires_at": future_expires_at,
    }

    async def _mock_route(*args, **kwargs):
        async def _inner():
            return mock_resp

        return _inner()

    return _mock_route


@pytest.fixture
def mock_route_request_realtime_calls():
    """Mock route_request to return a fake SDP answer."""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 201
    mock_resp.content = b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\ns=-\r\n"
    mock_resp.headers = {"content-type": "application/sdp"}

    async def _mock_route(*args, **kwargs):
        async def _inner():
            return mock_resp

        return _inner()

    return _mock_route


class AddLitellmDataToRequest(Protocol):
    def __call__(self, data: dict[str, object], **kwargs: object) -> Awaitable[dict[str, object]]: ...


class PreCallHook(Protocol):
    def __call__(
        self, user_api_key_dict: UserAPIKeyAuth, data: dict[str, object], call_type: str
    ) -> Awaitable[dict[str, object]]: ...


@pytest.fixture
def mock_add_litellm_data() -> AddLitellmDataToRequest:
    async def _mock(data: dict[str, object], **kwargs: object) -> dict[str, object]:
        return data

    return _mock


@pytest.fixture
def mock_pre_call_hook() -> PreCallHook:
    async def _mock(user_api_key_dict: UserAPIKeyAuth, data: dict[str, object], call_type: str) -> dict[str, object]:
        return data

    return _mock


def test_client_secrets_requires_auth(proxy_app):
    """POST /v1/realtime/client_secrets returns 401 without Authorization."""
    from fastapi import HTTPException

    def _raise_401():
        raise HTTPException(status_code=401, detail="Unauthorized")

    proxy_app.dependency_overrides[user_api_key_auth] = _raise_401
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        response = client.post(
            "/v1/realtime/client_secrets",
            json={"model": "gpt-4o-realtime-preview"},
        )
        assert response.status_code == 401
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_client_secrets_success_with_mock(
    proxy_app,
    mock_route_request_client_secrets,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """POST /v1/realtime/client_secrets returns 200 with valid auth and mocked upstream."""
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_id="test-user", team_id="test-team")
    try:
        client = TestClient(proxy_app)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=mock_route_request_client_secrets,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"model": "gpt-4o-realtime-preview"},
            )

        assert response.status_code == 200
        data = response.json()
        assert "value" in data
        assert data["expires_at"] is not None
        assert data["expires_at"] > int(time.time())  # Should be in the future
        # Proxy encrypts the upstream value, so returned value should differ
        assert data["value"] != "upstream_ephemeral_key"
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_client_secrets_transcription_rejects_disallowed_nested_model(
    proxy_app,
):
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-4o-realtime-preview"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={
                    "model": "gpt-4o-realtime-preview",
                    "session": {
                        "type": "transcription",
                        "model": "gpt-4o-realtime-preview",
                        "audio": {"input": {"transcription": {"model": "gpt-realtime-whisper"}}},
                    },
                },
            )

        assert response.status_code == 403
        assert "The requested model 'gpt-realtime-whisper' is not available for this API key" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_client_secrets_transcription_routes_on_nested_model(
    proxy_app,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-4o-realtime-preview", "gpt-realtime-whisper"],
    )
    captured = {}
    future_expires_at = int(time.time()) + 3600

    async def _capturing_route(*args, **kwargs):
        captured["data"] = kwargs.get("data")

        async def _inner():
            resp = MagicMock(spec=httpx.Response)
            resp.status_code = 200
            resp.text = f'{{"value":"upstream_ephemeral_key","expires_at":{future_expires_at}}}'
            resp.content = (f'{{"value":"upstream_ephemeral_key","expires_at":{future_expires_at}}}').encode()
            resp.headers = {}
            resp.json.return_value = {
                "value": "upstream_ephemeral_key",
                "expires_at": future_expires_at,
            }
            return resp

        return _inner()

    try:
        client = TestClient(proxy_app)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=_capturing_route,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={
                    "model": "gpt-4o-realtime-preview",
                    "session": {
                        "type": "transcription",
                        "model": "gpt-4o-realtime-preview",
                        "audio": {"input": {"transcription": {"model": "gpt-realtime-whisper"}}},
                    },
                },
            )

        assert response.status_code == 200
        assert captured["data"]["model"] == "gpt-realtime-whisper"
        session = captured["data"]["session"]
        assert session["type"] == "transcription"
        assert "model" not in session
        assert session["audio"]["input"]["transcription"]["model"] == "gpt-realtime-whisper"
        encrypted_value = response.json()["value"]
        decoded = _decode_realtime_token_payload(
            decrypt_value_helper(
                encrypted_value,
                key="client_secret.value",
                exception_type="debug",
            )
            or ""
        )
        assert decoded is not None
        assert decoded["model_id"] == "gpt-realtime-whisper"
        assert decoded["session_type"] == "transcription"
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


def test_realtime_calls_requires_auth(proxy_app):
    """POST /v1/realtime/calls returns 401 without Authorization.

    Note: /realtime/calls does NOT use the user_api_key_auth dependency —
    it checks the Bearer token manually (an encrypted ephemeral key from
    /realtime/client_secrets).  So no dependency override is needed here.
    """
    client = TestClient(proxy_app)
    response = client.post(
        "/v1/realtime/calls",
        content=b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\n",
    )
    assert response.status_code == 401


@pytest.mark.parametrize("authorization", ["Basic {token}", "bearer{token}", "bearer"])
def test_realtime_calls_without_a_bearer_credential_returns_401(proxy_app: FastAPI, authorization: str) -> None:
    token: Final = encrypt_value_helper(
        _encode_realtime_token_payload(
            ephemeral_key="fake_upstream_epk",
            model_id="gpt-4o-realtime-preview",
            user_id=None,
            team_id=None,
            expires_at=None,
        )
    )
    response: Final = TestClient(proxy_app).post(
        "/v1/realtime/calls",
        headers={"Authorization": authorization.format(token=token)},
        content=b"v=0\r\n",
    )
    assert response.status_code == 401
    assert response.json() == {"error": "Missing or invalid Authorization header"}


def test_realtime_calls_invalid_token_returns_401(proxy_app):
    """POST /v1/realtime/calls returns 401 with invalid Bearer token."""
    client = TestClient(proxy_app)
    response = client.post(
        "/v1/realtime/calls",
        headers={"Authorization": "Bearer invalid-token-not-encrypted"},
        content=b"v=0\r\n",
    )
    assert response.status_code == 401
    assert "Invalid or expired token" in response.json().get("error", "")


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER"])
async def test_realtime_calls_success_with_valid_encrypted_token(
    proxy_app,
    mock_route_request_realtime_calls,
    mock_add_litellm_data,
    mock_pre_call_hook,
    scheme: str,
):
    """POST /v1/realtime/calls returns 201 with valid encrypted token from client_secrets."""
    # Build a valid encrypted token (same format as client_secrets returns)
    future_expires_at = int(time.time()) + 3600
    token_payload = _encode_realtime_token_payload(
        ephemeral_key="fake_upstream_epk",
        model_id="gpt-4o-realtime-preview",
        user_id=None,
        team_id=None,
        expires_at=future_expires_at,
    )
    encrypted_token = encrypt_value_helper(token_payload)

    client = TestClient(proxy_app)
    with (
        patch(
            "litellm.proxy.proxy_server.route_request",
            side_effect=mock_route_request_realtime_calls,
        ),
        patch(
            "litellm.proxy.proxy_server.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()

        response = client.post(
            "/v1/realtime/calls",
            headers={"Authorization": f"{scheme} {encrypted_token}"},
            content=b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\ns=-\r\n",
        )

    assert response.status_code == 201
    assert response.content.startswith(b"v=0")
    assert b"application/sdp" in response.headers.get("content-type", "").encode()


def test_token_payload_carries_session_type():
    """The encrypted token records the session kind so /realtime/calls can replay it."""
    payload = _encode_realtime_token_payload(
        ephemeral_key="epk",
        model_id="gpt-realtime-whisper",
        user_id=None,
        team_id=None,
        expires_at=None,
        session_type="transcription",
    )
    decoded = _decode_realtime_token_payload(payload)
    assert decoded is not None
    assert decoded["session_type"] == "transcription"


@pytest.mark.asyncio
async def test_realtime_calls_replays_transcription_session_type(
    proxy_app,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """
    A token minted for a transcription session must drive /realtime/calls to send
    session.type == "transcription" upstream, not the default "realtime".
    """
    captured = {}

    async def _capturing_route(*args, **kwargs):
        captured["session"] = kwargs.get("data", {}).get("session")

        async def _inner():
            resp = MagicMock(spec=httpx.Response)
            resp.status_code = 201
            resp.content = b"v=0\r\n"
            resp.headers = {"content-type": "application/sdp"}
            return resp

        return _inner()

    token_payload = _encode_realtime_token_payload(
        ephemeral_key="epk",
        model_id="gpt-realtime-whisper",
        user_id=None,
        team_id=None,
        expires_at=int(time.time()) + 3600,
        session_type="transcription",
    )
    encrypted_token = encrypt_value_helper(token_payload)

    client = TestClient(proxy_app)
    with (
        patch(
            "litellm.proxy.proxy_server.route_request",
            side_effect=_capturing_route,
        ),
        patch(
            "litellm.proxy.proxy_server.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()

        client.post(
            "/v1/realtime/calls",
            headers={"Authorization": f"Bearer {encrypted_token}"},
            content=b"v=0\r\n",
        )

    assert captured["session"]["type"] == "transcription"
    assert captured["session"]["audio"]["input"]["transcription"]["model"] == "gpt-realtime-whisper"


# --- transcription_sessions endpoint ---


@pytest.fixture
def mock_route_request_transcription_sessions():
    """Mock route_request to return a fake transcription_sessions upstream response."""
    future_expires_at = int(time.time()) + 3600
    body = {
        "id": "sess_abc",
        "object": "realtime.transcription_session",
        "client_secret": {
            "value": "upstream_ephemeral_key",
            "expires_at": future_expires_at,
        },
    }
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.text = json.dumps(body)
    mock_resp.content = json.dumps(body).encode()
    mock_resp.headers = {}
    mock_resp.json.return_value = body

    async def _mock_route(*args, **kwargs):
        async def _inner():
            return mock_resp

        return _inner()

    return _mock_route


def test_transcription_sessions_requires_auth(proxy_app):
    """POST /v1/realtime/transcription_sessions returns 401 without Authorization."""
    from fastapi import HTTPException

    def _raise_401():
        raise HTTPException(status_code=401, detail="Unauthorized")

    proxy_app.dependency_overrides[user_api_key_auth] = _raise_401
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        response = client.post(
            "/v1/realtime/transcription_sessions",
            json={"input_audio_transcription": {"model": "gpt-realtime-whisper"}},
        )
        assert response.status_code == 401
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"input_audio_transcription": {"model": "gpt-realtime-whisper"}},
        {"audio": {"input": {"transcription": {"model": "gpt-realtime-whisper"}}}},
    ],
)
async def test_transcription_sessions_rejects_disallowed_resolved_model(
    proxy_app,
    body,
):
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-4o-realtime-preview"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json=body,
            )

        assert response.status_code == 403
        assert "The requested model 'gpt-realtime-whisper' is not available for this API key" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"input_audio_format": "pcm16"},
        {"session": {"type": "transcription", "audio": {"input": {"transcription": {"model": "gpt-live-transcribe"}}}}},
    ],
)
async def test_transcription_sessions_without_a_resolvable_model_answer_400_instead_of_a_default_model(
    proxy_app: FastAPI,
    body: dict[str, object],
) -> None:
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-live-transcribe"],
    )
    try:
        client: Final = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response: Final = client.post("/v1/realtime/transcription_sessions", json=body)

        assert response.status_code == 400, response.text
        assert response.json() == {
            "error": {
                "message": (
                    "model is required. Set model, input_audio_transcription.model, or audio.input.transcription.model "
                    "at the top level of the request body. No model was read from this request, and the caller does not "
                    "have access to the default 'gpt-realtime-whisper'."
                ),
                "type": "invalid_request_error",
                "param": "model",
                "code": "400",
            }
        }
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_without_a_model_still_route_the_default_model_for_a_key_that_can_use_it(
    proxy_app: FastAPI,
    mock_route_request_transcription_sessions: Callable[..., Awaitable[object]],
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
) -> None:
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user", models=["gpt-realtime-whisper"]
    )
    route: Final = AsyncMock(side_effect=mock_route_request_transcription_sessions)
    try:
        client: Final = TestClient(proxy_app)
        with (
            patch("litellm.proxy.proxy_server.route_request", route),
            patch("litellm.proxy.proxy_server.add_litellm_data_to_request", side_effect=mock_add_litellm_data),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response: Final = client.post("/v1/realtime/transcription_sessions", json={"input_audio_format": "pcm16"})

        assert response.status_code == 200, response.text
        route.assert_awaited_once()
        assert route.await_args.kwargs["data"]["model"] == "gpt-realtime-whisper"
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_rejects_disallowed_team_model_scope(
    proxy_app,
):
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    team = LiteLLM_TeamTableCachedObj(
        team_id="team-a",
        models=["gpt-4o-realtime-preview"],
    )
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        team_id="team-a",
        models=["*"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
            patch(
                "litellm.proxy.auth.auth_checks.get_team_object",
                new=AsyncMock(return_value=team),
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_team_membership",
                new=AsyncMock(return_value=None),
            ),
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"input_audio_transcription": {"model": "gpt-realtime-whisper"}},
            )

        assert response.status_code == 403
        assert "team" in response.text.lower()
        assert "The requested model 'gpt-realtime-whisper' is not available for this API key" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_rejects_disallowed_project_model_scope(
    proxy_app,
):
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj

    project = LiteLLM_ProjectTableCachedObj(
        project_id="project-a",
        models=["gpt-4o-realtime-preview"],
        created_by="test-user",
        updated_by="test-user",
    )
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        project_id="project-a",
        models=["*"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
            patch(
                "litellm.proxy.auth.auth_checks.get_project_object",
                new=AsyncMock(return_value=project),
            ),
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"input_audio_transcription": {"model": "gpt-realtime-whisper"}},
            )

        assert response.status_code == 403
        assert "project" in response.text.lower()
        assert "The requested model 'gpt-realtime-whisper' is not available for this API key" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_rejects_disallowed_team_member_model_scope(
    proxy_app,
):
    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        LiteLLM_TeamMembership,
        LiteLLM_TeamTableCachedObj,
    )

    team = LiteLLM_TeamTableCachedObj(team_id="team-a", models=["*"])
    membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="team-a",
        litellm_budget_table=LiteLLM_BudgetTable(
            allowed_models=["gpt-4o-realtime-preview"],
        ),
    )
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        team_id="team-a",
        models=["*"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
            patch(
                "litellm.proxy.auth.auth_checks.get_team_object",
                new=AsyncMock(return_value=team),
            ),
            patch(
                "litellm.proxy.auth.auth_checks.get_team_membership",
                new=AsyncMock(return_value=membership),
            ),
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"input_audio_transcription": {"model": "gpt-realtime-whisper"}},
            )

        assert response.status_code == 403
        assert "is not available for this API key" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_realtime_transcription_websocket_default_model_checks_key_scope():
    from litellm.proxy import proxy_server

    websocket = MagicMock()
    websocket.headers = {}
    websocket.close = AsyncMock()
    websocket.accept = AsyncMock()

    await proxy_server.realtime_websocket_endpoint(
        websocket=websocket,
        model=None,
        intent="transcription",
        user_api_key_dict=UserAPIKeyAuth(models=["gpt-4o-realtime-preview"]),
    )

    websocket.accept.assert_not_awaited()
    websocket.close.assert_awaited_once()
    _, close_kwargs = websocket.close.call_args
    assert close_kwargs["code"] == 1008
    assert "is not available for this API key" in close_kwargs["reason"]


@pytest.mark.asyncio
async def test_realtime_transcription_websocket_default_model_checks_team_scope():
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj

    team = LiteLLM_TeamTableCachedObj(
        team_id="team-a",
        models=["gpt-4o-realtime-preview"],
    )
    websocket = MagicMock()
    websocket.headers = {}
    websocket.close = AsyncMock()
    websocket.accept = AsyncMock()

    with (
        patch(
            "litellm.proxy.auth.auth_checks.get_team_object",
            new=AsyncMock(return_value=team),
        ),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new=AsyncMock(return_value=None),
        ),
    ):
        await proxy_server.realtime_websocket_endpoint(
            websocket=websocket,
            model=None,
            intent="transcription",
            user_api_key_dict=UserAPIKeyAuth(
                user_id="test-user",
                team_id="team-a",
                models=["*"],
            ),
        )

    websocket.accept.assert_not_awaited()
    websocket.close.assert_awaited_once()
    _, close_kwargs = websocket.close.call_args
    assert close_kwargs["code"] == 1008
    assert "is not available for this API key" in close_kwargs["reason"]


@pytest.mark.asyncio
async def test_realtime_websocket_phase2_failure_sends_error_event_and_reasoned_close():
    """Regression for the realtime accept-then-silence hang: a phase-2 failure
    (routing / upstream credential resolution) used to close 1011 with the bare
    reason "Internal server error" and no error event, leaving the client with
    no clue what happened. The client must get an OpenAI-style error event and
    a close reason naming the failure."""
    from litellm.proxy import proxy_server

    events = []

    websocket = MagicMock()
    websocket.headers = {}
    websocket.scope = {"headers": []}
    websocket.accept = AsyncMock()
    websocket.send_text = AsyncMock(side_effect=lambda payload: events.append(("send_text", payload)))
    websocket.close = AsyncMock(side_effect=lambda **kwargs: events.append(("close", kwargs)))

    mock_processor = MagicMock()
    mock_processor.common_processing_pre_call_logic = AsyncMock(
        return_value=({"model": "gpt-4o-realtime-preview"}, MagicMock())
    )

    with (
        patch(
            "litellm.proxy.proxy_server.can_key_call_resolved_model",
            new=AsyncMock(return_value=None),
        ),
        patch(
            "litellm.proxy.proxy_server.ProxyBaseLLMRequestProcessing",
            return_value=mock_processor,
        ),
        patch(
            "litellm.proxy.proxy_server.route_request",
            new=AsyncMock(side_effect=RuntimeError("vertex token refresh exploded")),
        ),
    ):
        await proxy_server.realtime_websocket_endpoint(
            websocket=websocket,
            model="gpt-4o-realtime-preview",
            intent=None,
            guardrails=None,
            user_api_key_dict=UserAPIKeyAuth(models=["*"]),
        )

    websocket.accept.assert_awaited_once()
    assert [name for name, _ in events] == ["send_text", "close"]

    error_event = json.loads(events[0][1])
    assert error_event["type"] == "error"
    assert error_event["error"]["type"] == "server_error"
    assert "vertex token refresh exploded" in error_event["error"]["message"]

    close_kwargs = events[1][1]
    assert close_kwargs["code"] == 1011
    assert "vertex token refresh exploded" in close_kwargs["reason"]
    assert len(close_kwargs["reason"].encode("utf-8")) <= 123


@pytest.mark.asyncio
async def test_realtime_websocket_phase2_failure_on_closed_socket_does_not_escape():
    """The lower handler layer may have already closed the client socket before
    the phase-2 handler runs (it closes on backend failures itself, then can
    re-raise). Send and close must each be guarded: the close is still
    attempted after a failed send, and neither failure escapes to the ASGI
    layer."""
    from litellm.proxy import proxy_server

    websocket = MagicMock()
    websocket.headers = {}
    websocket.scope = {"headers": []}
    websocket.accept = AsyncMock()
    websocket.send_text = AsyncMock(side_effect=RuntimeError('Cannot call "send" once a close message has been sent.'))
    websocket.close = AsyncMock(side_effect=RuntimeError('Cannot call "send" once a close message has been sent.'))

    mock_processor = MagicMock()
    mock_processor.common_processing_pre_call_logic = AsyncMock(
        return_value=({"model": "gpt-4o-realtime-preview"}, MagicMock())
    )

    with (
        patch(
            "litellm.proxy.proxy_server.can_key_call_resolved_model",
            new=AsyncMock(return_value=None),
        ),
        patch(
            "litellm.proxy.proxy_server.ProxyBaseLLMRequestProcessing",
            return_value=mock_processor,
        ),
        patch(
            "litellm.proxy.proxy_server.route_request",
            new=AsyncMock(side_effect=RuntimeError("vertex token refresh exploded")),
        ),
    ):
        await proxy_server.realtime_websocket_endpoint(
            websocket=websocket,
            model="gpt-4o-realtime-preview",
            intent=None,
            guardrails=None,
            user_api_key_dict=UserAPIKeyAuth(models=["*"]),
        )

    websocket.close.assert_awaited_once()
    _, close_kwargs = websocket.close.call_args
    assert close_kwargs["code"] == 1011
    assert "vertex token refresh exploded" in close_kwargs["reason"]


@pytest.mark.asyncio
async def test_transcription_sessions_encrypts_client_secret(
    proxy_app,
    mock_route_request_transcription_sessions,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """
    POST /v1/realtime/transcription_sessions returns 200 and the ephemeral key
    under client_secret.value must be encrypted (never the raw upstream key).
    """
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_id="test-user", team_id="test-team")
    captured_route_type = {}

    async def _capturing_route(*args, **kwargs):
        captured_route_type["route_type"] = kwargs.get("route_type")
        captured_route_type["session"] = kwargs["data"]["transcription_session"]
        return await mock_route_request_transcription_sessions(*args, **kwargs)

    try:
        client = TestClient(proxy_app)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=_capturing_route,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={
                    "model": "gpt-realtime-whisper",
                    "audio": {"input": {"transcription": {"model": "gpt-live-transcribe", "language": "en"}}},
                    "input_audio_format": "pcm16",
                    "input_audio_transcription": {"model": "gpt-realtime-whisper"},
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["client_secret"]["value"] != "upstream_ephemeral_key"
        # The encrypted value must decrypt back to a payload carrying the raw key.
        decrypted = decrypt_value_helper(
            data["client_secret"]["value"],
            key="client_secret.value",
            exception_type="debug",
        )
        assert decrypted is not None
        assert "upstream_ephemeral_key" in decrypted
        # Routed through the dedicated transcription_sessions route type.
        assert captured_route_type["route_type"] == "acreate_realtime_transcription_session"
        assert captured_route_type["session"]["input_audio_transcription"]["model"] == "gpt-realtime-whisper"
        assert captured_route_type["session"]["audio"]["input"]["transcription"] == {
            "model": "gpt-realtime-whisper",
            "language": "en",
        }
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"model": "gpt-4o-realtime-preview", "audio": {"input": {"transcription": {"model": "gpt-realtime-whisper"}}}},
        {
            "input_audio_transcription": {"model": "gpt-4o-realtime-preview"},
            "audio": {"input": {"transcription": {"model": "gpt-realtime-whisper"}}},
        },
        {"model": "gpt-4o-realtime-preview", "input_audio_transcription": {"model": "gpt-realtime-whisper"}},
    ],
)
async def test_transcription_sessions_route_the_allowed_model_over_a_nested_model_the_key_cannot_call(
    proxy_app,
    mock_route_request_transcription_sessions,
    mock_add_litellm_data,
    mock_pre_call_hook,
    body,
):
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user", models=["gpt-4o-realtime-preview"]
    )
    route: Final = AsyncMock(side_effect=mock_route_request_transcription_sessions)

    try:
        client = TestClient(proxy_app)
        with (
            patch("litellm.proxy.proxy_server.route_request", route),
            patch("litellm.proxy.proxy_server.add_litellm_data_to_request", side_effect=mock_add_litellm_data),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json=body,
            )

        assert response.status_code == 200, response.text
        route.assert_awaited_once()
        routed_session: Final = route.await_args.kwargs["data"]["transcription_session"]
        assert {
            routed_session.get("input_audio_transcription", {}).get("model"),
            routed_session.get("audio", {}).get("input", {}).get("transcription", {}).get("model"),
        } - {None} == {"gpt-4o-realtime-preview"}
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


def test_session_type_coerced_for_unknown_value():
    payload = _encode_realtime_token_payload(
        ephemeral_key="epk",
        model_id="gpt-4o",
        user_id=None,
        team_id=None,
        expires_at=None,
        session_type="INJECTED_TYPE",
    )
    decoded = json.loads(payload)
    assert decoded["session_type"] == "INJECTED_TYPE"
    assert _coerce_realtime_session_type("INJECTED_TYPE") == "realtime"
    assert _coerce_realtime_session_type(None) == "realtime"
    for allowed_session_type in _ALLOWED_SESSION_TYPES:
        assert _coerce_realtime_session_type(allowed_session_type) == allowed_session_type


@pytest.mark.asyncio
async def test_translation_client_secret_rejects_disallowed_nested_transcription_model() -> None:
    req = RealtimeClientSecretRequest(
        model="gpt-realtime-translate",
        session=RealtimeSessionConfig(
            type="translation",
            model="gpt-realtime-translate",
            audio=RealtimeSessionAudioConfig(
                input=RealtimeAudioInputConfig(
                    transcription=RealtimeAudioTranscriptionConfig(model="gpt-live-transcribe"),
                )
            ),
        ),
    )

    with pytest.raises(Exception, match=r"gpt-live-transcribe.*not available for this API key"):
        await _prepare_client_secret_session(
            req=req,
            user_api_key_dict=UserAPIKeyAuth(models=["gpt-realtime-translate"]),
            llm_model_list=None,
            llm_router=None,
            forced_session_type="translation",
        )


@pytest.mark.asyncio
async def test_translation_client_secret_binds_authorized_nested_transcription_model() -> None:
    req = RealtimeClientSecretRequest(
        model="gpt-realtime-translate",
        session=RealtimeSessionConfig(
            type="translation",
            model="gpt-realtime-translate",
            audio=RealtimeSessionAudioConfig(
                input=RealtimeAudioInputConfig(
                    transcription=RealtimeAudioTranscriptionConfig(model="gpt-realtime-whisper"),
                )
            ),
        ),
    )

    model, session_data, session_type = await _prepare_client_secret_session(
        req=req,
        user_api_key_dict=UserAPIKeyAuth(models=["gpt-realtime-translate", "gpt-realtime-whisper"]),
        llm_model_list=None,
        llm_router=None,
        forced_session_type="translation",
    )

    assert model == "gpt-realtime-translate"
    assert session_type == "translation"
    assert session_data is not None
    assert session_data["model"] == "gpt-realtime-translate"
    assert session_data["audio"]["input"]["transcription"]["model"] == "gpt-realtime-whisper"


@pytest.mark.parametrize(
    "path",
    (
        "/openai/v1/realtime/client_secrets",
        "/openai/v1/realtime/calls",
        "/openai/v1/realtime/translations/client_secrets",
        "/openai/v1/realtime/translations/calls",
    ),
)
def test_openai_prefixed_realtime_http_paths_stay_with_the_openai_pass_through(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import openai_proxy_route

    monkeypatch.setenv("LITELLM_DISABLE_LAZY_ROUTES", "true")
    features = tuple(feature for feature in LAZY_FEATURES if feature.name in ("llm_passthrough", "realtime"))
    app = FastAPI()
    reserve_lazy_slot(app, "llm_passthrough", features=features)
    attach_lazy_features(app, features)
    scope = {"type": "http", "method": "POST", "path": path, "root_path": "", "headers": [], "query_string": b""}

    with TestClient(app):
        resolved = next(route for route in app.router.routes if route.matches(scope)[0] is Match.FULL)

    assert getattr(resolved, "endpoint", None) is openai_proxy_route


@pytest.mark.parametrize(
    "path",
    [
        "/v1/realtime/translations/client_secrets",
        "/realtime/translations/client_secrets",
    ],
)
def test_translation_client_secret_aliases_bind_token_family(
    proxy_app,
    mock_route_request_client_secrets,
    mock_add_litellm_data,
    mock_pre_call_hook,
    path,
):
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-realtime-translate"],
    )
    captured = {}

    async def capture_route(*args, **kwargs):
        captured["route_type"] = kwargs["route_type"]
        captured["data"] = kwargs["data"]
        return await mock_route_request_client_secrets(*args, **kwargs)

    try:
        client = TestClient(proxy_app)
        with (
            patch(  # test-quality-ok: endpoint test captures the proxy routing boundary
                "litellm.proxy.proxy_server.route_request", side_effect=capture_route
            ),
            patch(  # test-quality-ok: endpoint test isolates request metadata enrichment
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch(  # test-quality-ok: endpoint test isolates the process-wide proxy logger
                "litellm.proxy.proxy_server.proxy_logging_obj"
            ) as logging,
        ):
            logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            logging.post_call_failure_hook = AsyncMock()
            response = client.post(
                path,
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"model": "gpt-realtime-translate"},
            )

        assert response.status_code == 200
        assert captured["route_type"] == "acreate_realtime_translation_client_secret"
        assert captured["data"]["session"] == {
            "type": "translation",
            "model": "gpt-realtime-translate",
        }
        decrypted = decrypt_value_helper(
            response.json()["value"],
            key="client_secret.value",
            exception_type="debug",
        )
        decoded = _decode_realtime_token_payload(decrypted or "")
        assert decoded is not None
        assert decoded["session_type"] == "translation"
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.parametrize(
    "path",
    [
        "/v1/realtime/translations/calls",
        "/realtime/translations/calls",
    ],
)
def test_translation_calls_aliases_route_translation_session(
    proxy_app,
    mock_route_request_realtime_calls,
    mock_add_litellm_data,
    mock_pre_call_hook,
    path,
):
    token = encrypt_value_helper(
        _encode_realtime_token_payload(
            ephemeral_key="ek_test",
            model_id="gpt-realtime-translate",
            user_id="test-user",
            team_id=None,
            expires_at=int(time.time()) + 3600,
            session_type="translation",
        )
    )
    captured = {}

    async def capture_route(*args, **kwargs):
        captured["route_type"] = kwargs["route_type"]
        captured["data"] = kwargs["data"]
        return await mock_route_request_realtime_calls(*args, **kwargs)

    client = TestClient(proxy_app)
    with (
        patch(  # test-quality-ok: endpoint test captures the proxy routing boundary
            "litellm.proxy.proxy_server.route_request", side_effect=capture_route
        ),
        patch(  # test-quality-ok: endpoint test isolates request metadata enrichment
            "litellm.proxy.proxy_server.add_litellm_data_to_request",
            side_effect=mock_add_litellm_data,
        ),
        patch(  # test-quality-ok: endpoint test isolates the process-wide proxy logger
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as logging,
    ):
        logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        logging.post_call_failure_hook = AsyncMock()
        response = client.post(
            path,
            headers={"Authorization": f"Bearer {token}"},
            content=b"v=0\r\n",
        )

    assert response.status_code == 201
    assert captured["route_type"] == "arealtime_translation_calls"
    assert captured["data"]["session"] == {
        "type": "translation",
        "model": "gpt-realtime-translate",
    }


@pytest.mark.parametrize(
    ("disable_global_guardrails", "expected_status", "expected_body"),
    [(True, 201, "v=0"), (False, 400, TRANSLATION_GUARDRAILS_UNSUPPORTED_MESSAGE)],
)
def test_translation_calls_honor_the_minting_keys_guardrail_opt_out(
    proxy_app: FastAPI,
    mock_route_request_client_secrets: object,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
    monkeypatch: pytest.MonkeyPatch,
    disable_global_guardrails: bool,
    expected_status: int,
    expected_body: str,
) -> None:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.proxy import proxy_server
    from litellm.types.guardrails import GuardrailEventHooks

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "gpt-realtime-translate",
                    "litellm_params": {"model": "openai/gpt-realtime-translate", "api_key": "sk-upstream"},
                }
            ]
        ),
    )
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [CustomGuardrail(guardrail_name="global-pre-call", event_hook=GuardrailEventHooks.pre_call, default_on=True)],
    )
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-realtime-translate"],
        metadata={"disable_global_guardrails": disable_global_guardrails},
    )
    client: Final = TestClient(proxy_app, raise_server_exceptions=False)
    try:
        with (
            patch(  # test-quality-ok: endpoint test stands in for the upstream client_secrets call
                "litellm.proxy.proxy_server.route_request", side_effect=mock_route_request_client_secrets
            ),
            patch(  # test-quality-ok: endpoint test isolates request metadata enrichment while minting
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch(  # test-quality-ok: endpoint test isolates the process-wide proxy logger while minting
                "litellm.proxy.proxy_server.proxy_logging_obj"
            ) as logging,
        ):
            logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            logging.post_call_failure_hook = AsyncMock()
            minted: Final = client.post(
                "/v1/realtime/translations/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"model": "gpt-realtime-translate"},
            )
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)

    with respx.mock(assert_all_called=False) as upstream:
        upstream.post("https://api.openai.com/v1/realtime/translations/calls").mock(
            return_value=httpx.Response(201, content=b"v=0\r\n", headers={"content-type": "application/sdp"})
        )
        answered: Final = client.post(
            "/v1/realtime/translations/calls",
            headers={"Authorization": f"Bearer {minted.json()['value']}"},
            content=b"v=0\r\n",
        )

    assert minted.status_code == 200
    assert answered.status_code == expected_status
    assert expected_body in answered.text


@pytest.mark.parametrize(
    "session_type,path",
    [
        ("realtime", "/v1/realtime/translations/calls"),
        ("translation", "/v1/realtime/calls"),
    ],
)
def test_realtime_calls_reject_cross_family_token(proxy_app, session_type, path):
    model = "gpt-realtime-translate" if session_type == "translation" else "gpt-realtime-2"
    token = encrypt_value_helper(
        _encode_realtime_token_payload(
            ephemeral_key="ek_test",
            model_id=model,
            user_id=None,
            team_id=None,
            expires_at=int(time.time()) + 3600,
            session_type=session_type,
        )
    )
    response = TestClient(proxy_app).post(
        path,
        headers={"Authorization": f"Bearer {token}"},
        content=b"v=0\r\n",
    )
    assert response.status_code == 401
    assert response.json()["error"] == "Token is not valid for this Realtime endpoint"


@pytest.mark.asyncio
async def test_client_secrets_realtime_default_model_blocked_when_not_in_key_scope(
    proxy_app,
):
    """
    Regression: omitting both model and session.model must NOT bypass the authz
    check. The endpoint defaults to gpt-4o-realtime-preview; a key that cannot
    reach that model must receive 403.
    """
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["some-other-model"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={},
            )

        assert response.status_code == 403
        assert "gpt-4o-realtime-preview" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_client_secrets_realtime_explicit_model_blocked_when_not_in_key_scope(
    proxy_app,
):
    """An explicit model not in the key's allowed list must also be rejected."""
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-4o-realtime-preview"],
    )
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch("litellm.proxy.proxy_server.route_request") as mock_route_request,
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"model": "gpt-4o-realtime-mini"},
            )

        assert response.status_code == 403
        assert "gpt-4o-realtime-mini" in response.text
        mock_route_request.assert_not_called()
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_client_secrets_realtime_default_model_allowed_when_in_key_scope(
    proxy_app,
    mock_route_request_client_secrets,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """Omitting model should succeed when the default (gpt-4o-realtime-preview) is in scope."""
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(
        user_id="test-user",
        models=["gpt-4o-realtime-preview"],
    )
    try:
        client = TestClient(proxy_app)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=mock_route_request_client_secrets,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={},
            )

        assert response.status_code == 200
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_returns_upstream_error_verbatim(
    proxy_app,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """Non-200 upstream response is forwarded unchanged (no encryption attempted)."""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 400
    mock_resp.content = b'{"error":"bad_request"}'
    mock_resp.headers = {}
    mock_resp.json.return_value = {"error": "bad_request"}
    mock_resp.text = '{"error":"bad_request"}'

    async def _mock_route(*args, **kwargs):
        async def _inner():
            return mock_resp

        return _inner()

    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_id="test-user", team_id="test-team")
    try:
        client = TestClient(proxy_app)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=_mock_route,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"input_audio_transcription": {"model": "gpt-realtime-whisper"}},
            )
        assert response.status_code == 400
        assert response.content == b'{"error":"bad_request"}'
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


@pytest.mark.asyncio
async def test_transcription_sessions_wraps_route_exception(
    proxy_app,
    mock_add_litellm_data,
    mock_pre_call_hook,
):
    """A route exception is wrapped in a ProxyException with a human-readable message."""
    from fastapi import HTTPException

    async def _raise_http(*args, **kwargs):
        raise HTTPException(status_code=403, detail="Model not allowed")

    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_id="test-user")
    try:
        client = TestClient(proxy_app, raise_server_exceptions=False)
        with (
            patch(
                "litellm.proxy.proxy_server.route_request",
                side_effect=_raise_http,
            ),
            patch(
                "litellm.proxy.proxy_server.add_litellm_data_to_request",
                side_effect=mock_add_litellm_data,
            ),
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
        ):
            mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
            mock_logging.post_call_failure_hook = AsyncMock()

            response = client.post(
                "/v1/realtime/transcription_sessions",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"input_audio_transcription": {"model": "gpt-realtime-whisper"}},
            )
        assert response.status_code == 403
        assert "Model not allowed" in response.text
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)


def test_realtime_calls_upstream_rejection_answers_an_openai_typed_error(
    proxy_app: FastAPI,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
    monkeypatch: pytest.MonkeyPatch,
):
    """A bare HTTPException carries no type or param, so the tail used to ship the
    literal string "None" in both fields of the error the browser client reads."""
    token_payload = _encode_realtime_token_payload(
        ephemeral_key="fake_upstream_epk",
        model_id="gpt-4o-realtime-preview",
        user_id=None,
        team_id=None,
        expires_at=int(time.time()) + 3600,
    )
    encrypted_token = encrypt_value_helper(token_payload)

    async def failing_route_request(*args: object, **kwargs: object) -> None:
        raise HTTPException(
            status_code=404,
            detail={"error": "realtime: Invalid model name passed in model=gpt-4o-realtime-preview"},
        )

    proxy_logging = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
    proxy_logging.post_call_failure_hook = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.route_request", failing_route_request)
    monkeypatch.setattr("litellm.proxy.proxy_server.add_litellm_data_to_request", mock_add_litellm_data)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)

    response = TestClient(proxy_app).post(
        "/v1/realtime/calls",
        headers={"Authorization": f"Bearer {encrypted_token}"},
        content=b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\ns=-\r\n",
    )

    assert response.status_code == 404
    assert (response.json()["error"]["type"], response.json()["error"]["param"]) == ("invalid_request_error", None)


def test_transcription_sessions_rejection_answers_an_openai_typed_error(
    proxy_app: FastAPI,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
    monkeypatch: pytest.MonkeyPatch,
):
    """A model the router cannot serve surfaces as a bare HTTPException, which this tail
    used to relabel with the literal string "None" for both type and param."""

    async def failing_route_request(*args: object, **kwargs: object) -> None:
        raise HTTPException(
            status_code=400,
            detail={"error": "realtime: Invalid model name passed in model=no-such-transcribe"},
        )

    proxy_logging = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
    proxy_logging.post_call_failure_hook = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.route_request", failing_route_request)
    monkeypatch.setattr("litellm.proxy.proxy_server.add_litellm_data_to_request", mock_add_litellm_data)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_id="test-user")
    try:
        response = TestClient(proxy_app, raise_server_exceptions=False).post(
            "/v1/realtime/transcription_sessions",
            headers={"Authorization": "Bearer sk-test-master-key"},
            json={"input_audio_transcription": {"model": "no-such-transcribe"}},
        )
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)

    assert response.status_code == 400
    assert (response.json()["error"]["type"], response.json()["error"]["param"]) == ("invalid_request_error", None)


_AZURE_REALTIME_DEPLOYMENTS: Final = (
    ("azure-realtime-alias", "azure/qa-realtime-deployment"),
    ("azure-transcribe-alias", "azure/qa-whisper-deployment"),
    ("azure-translate-alias", "azure/qa-translate-deployment"),
)


def _post_through_the_azure_deployments(
    proxy_app: FastAPI,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    body: object,
    deployments: tuple[tuple[str, str], ...] = _AZURE_REALTIME_DEPLOYMENTS,
) -> tuple[httpx.Response, respx.Route]:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model_list: Final = [  # mutable-ok: Router takes a list of deployments
        {
            "model_name": alias,
            "litellm_params": {
                "model": deployment,
                "api_base": "https://realtime-qa.openai.azure.com",
                "api_key": "azure-test-key",
            },
        }
        for alias, deployment in deployments
    ]
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=model_list))
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    upstream: Final = respx_mock.route(host="realtime-qa.openai.azure.com").mock(
        return_value=httpx.Response(200, json={"value": "ek_azure", "expires_at": int(time.time()) + 3600})
    )
    monkeypatch.setitem(
        proxy_app.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(user_id="test-user", models=[alias for alias, _ in deployments]),
    )
    with (
        patch(  # test-quality-ok: endpoint test isolates request metadata enrichment
            "litellm.proxy.proxy_server.add_litellm_data_to_request", side_effect=mock_add_litellm_data
        ),
        patch(  # test-quality-ok: endpoint test isolates the process-wide proxy logger
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as logging,
    ):
        logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        logging.post_call_failure_hook = AsyncMock()
        response: Final = TestClient(proxy_app).post(
            path, headers={"Authorization": "Bearer sk-test-master-key"}, json=body
        )
    return response, upstream


def _upstream_session_value(upstream: respx.Route, session_path: tuple[str, ...]) -> object:
    return functools.reduce(
        lambda node, key: node[key], session_path, json.loads(upstream.calls.last.request.content)["session"]
    )


@pytest.mark.parametrize(
    ("path", "body", "upstream_model_path", "expected_model"),
    (
        (
            "/v1/realtime/client_secrets",
            {"session": {"type": "realtime", "model": "azure-realtime-alias"}},
            ("model",),
            "qa-realtime-deployment",
        ),
        (
            "/v1/realtime/client_secrets",
            {"model": "azure-realtime-alias"},
            ("model",),
            "qa-realtime-deployment",
        ),
        (
            "/v1/realtime/client_secrets",
            {
                "session": {
                    "type": "transcription",
                    "audio": {"input": {"transcription": {"model": "azure-transcribe-alias"}}},
                }
            },
            ("audio", "input", "transcription", "model"),
            "qa-whisper-deployment",
        ),
        (
            "/v1/realtime/translations/client_secrets",
            {"model": "azure-translate-alias"},
            ("model",),
            "qa-translate-deployment",
        ),
        (
            "/v1/realtime/translations/client_secrets",
            {
                "model": "azure-translate-alias",
                "session": {"audio": {"input": {"transcription": {"model": "azure-transcribe-alias"}}}},
            },
            ("audio", "input", "transcription", "model"),
            "qa-whisper-deployment",
        ),
    ),
)
def test_client_secrets_mint_a_secret_for_the_azure_deployment_model(
    proxy_app: FastAPI,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    body: dict[str, object],
    upstream_model_path: tuple[str, ...],
    expected_model: str,
) -> None:
    response, upstream = _post_through_the_azure_deployments(
        proxy_app, mock_add_litellm_data, mock_pre_call_hook, respx_mock, monkeypatch, path, body
    )

    assert response.status_code == 200, response.text
    assert _upstream_session_value(upstream, upstream_model_path) == expected_model


@pytest.mark.parametrize(
    ("body", "session_path", "expected"),
    (
        (
            {
                "session": {
                    "type": "realtime",
                    "model": "azure-realtime-alias",
                    "audio": {"input": {"turn_detection": None}},
                }
            },
            ("audio", "input", "turn_detection"),
            None,
        ),
        (
            {
                "session": {
                    "type": "transcription",
                    "audio": {"input": {"transcription": {"model": "azure-transcribe-alias"}, "turn_detection": None}},
                }
            },
            ("audio", "input", "turn_detection"),
            None,
        ),
        ({"session": {"type": "conversation", "model": "azure-realtime-alias"}}, ("type",), "realtime"),
        (
            {
                "session": {
                    "type": "transcription",
                    "audio": {"input": {"transcription": {"model": "azure-transcribe-alias", "delay": "auto"}}},
                }
            },
            ("audio", "input", "transcription", "delay"),
            "auto",
        ),
    ),
)
def test_client_secrets_forward_every_session_value_the_caller_set(
    proxy_app: FastAPI,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    body: Mapping[str, object],
    session_path: tuple[str, ...],
    expected: object,
) -> None:
    response, upstream = _post_through_the_azure_deployments(
        proxy_app,
        mock_add_litellm_data,
        mock_pre_call_hook,
        respx_mock,
        monkeypatch,
        "/v1/realtime/client_secrets",
        body,
    )

    assert response.status_code == 200, response.text
    assert _upstream_session_value(upstream, session_path) == expected


def test_client_secrets_without_a_model_let_the_upstream_pick_its_default_through_a_wildcard_deployment(
    proxy_app: FastAPI,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream = _post_through_the_azure_deployments(
        proxy_app,
        mock_add_litellm_data,
        mock_pre_call_hook,
        respx_mock,
        monkeypatch,
        "/v1/realtime/client_secrets",
        {"session": {"type": "realtime"}},
        deployments=(("*", "openai/*"),),
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls.last.request.content)["session"] == {"type": "realtime"}


def test_client_secrets_send_the_deployment_model_in_the_flat_transcription_field(
    proxy_app: FastAPI,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, upstream = _post_through_the_azure_deployments(
        proxy_app,
        mock_add_litellm_data,
        mock_pre_call_hook,
        respx_mock,
        monkeypatch,
        "/v1/realtime/client_secrets",
        {"session": {"type": "transcription", "input_audio_transcription": {"model": "azure-transcribe-alias"}}},
    )

    assert response.status_code == 200, response.text
    assert json.loads(upstream.calls.last.request.content)["session"] == {
        "type": "transcription",
        "input_audio_transcription": {"model": "qa-whisper-deployment"},
    }


@pytest.mark.parametrize(
    ("path", "body"),
    (
        ("/v1/realtime/client_secrets", {"session": "not-a-session"}),
        ("/v1/realtime/translations/client_secrets", {"session": {"audio": {"input": "not-an-input"}}}),
        ("/v1/realtime/transcription_sessions", {"audio": {"input": {"transcription": "not-a-transcription"}}}),
    ),
)
def test_realtime_session_routes_answer_400_for_a_malformed_body(
    proxy_app: FastAPI,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    body: Mapping[str, object],
) -> None:
    response, upstream = _post_through_the_azure_deployments(
        proxy_app, mock_add_litellm_data, mock_pre_call_hook, respx_mock, monkeypatch, path, body
    )

    assert (response.status_code, response.json()["error"]["type"]) == (400, "invalid_request_error")
    assert upstream.called is False


def _upstream_sdp_answer_route(location: str | None) -> Callable[..., Awaitable[Awaitable[httpx.Response]]]:
    answer: Final = httpx.Response(
        201,
        content=b"v=0\r\n",
        headers={"content-type": "application/sdp", **({} if location is None else {"location": location})},
    )

    async def _route(*args: object, **kwargs: object) -> Awaitable[httpx.Response]:
        async def _inner() -> httpx.Response:
            return answer

        return _inner()

    return _route


@pytest.mark.parametrize(
    ("caller_auth", "location", "expected_sidebands"),
    [
        (
            {"token": "caller-key-hash", "team_id": "team-a"},
            "/v1/realtime/calls/rtc_abc",
            [("rtc_abc", "caller-key-hash", "deployment-1")],
        ),
        (None, "/v1/realtime/calls/rtc_abc", []),
        ({"token": "caller-key-hash"}, None, []),
    ],
    ids=["billed-to-the-minting-key", "token-without-a-caller-key", "no-call-id-from-upstream"],
)
def test_realtime_calls_meter_the_call_on_a_sideband_for_the_key_that_minted_the_token(
    proxy_app,
    monkeypatch: pytest.MonkeyPatch,
    mock_add_litellm_data,
    mock_pre_call_hook,
    caller_auth: dict[str, object] | None,
    location: str | None,
    expected_sidebands: list[tuple[str, str, str]],
) -> None:
    from litellm.proxy.realtime_endpoints import endpoints as realtime_endpoints

    started: Final[list[tuple[str, str | None, str | None]]] = []

    async def _record(
        call_id: str,
        model: str,
        caller_auth: UserAPIKeyAuth,
        deployment_id: str | None,
        is_translation: bool,
        *,
        fall_back_here: bool,
        sidebands: RealtimeCallSidebands,
    ) -> CallSidebandStart:
        started.append((call_id, caller_auth.token, deployment_id))
        return SidebandJoined()

    monkeypatch.setattr(realtime_endpoints, "_start_realtime_billing_sideband", _record)
    encrypted_token: Final = encrypt_value_helper(
        _encode_realtime_token_payload(
            ephemeral_key="fake_upstream_epk",
            model_id="gpt-realtime",
            user_id=None,
            team_id=None,
            expires_at=int(time.time()) + 3600,
            caller_auth=caller_auth,
            deployment_id="deployment-1",
        )
    )

    with (
        patch("litellm.proxy.proxy_server.route_request", side_effect=_upstream_sdp_answer_route(location)),
        patch("litellm.proxy.proxy_server.add_litellm_data_to_request", side_effect=mock_add_litellm_data),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()
        response: Final = TestClient(proxy_app).post(
            "/v1/realtime/calls", headers={"Authorization": f"Bearer {encrypted_token}"}, content=b"v=0\r\n"
        )

    assert response.status_code == 201, response.text
    assert response.headers.get("location") == location
    assert started == expected_sidebands


class _MeteredCall:
    """A WebRTC offer admitted by the real limiter, whose metering sideband is admitted the way the proxy's is."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, limits: Mapping[str, int], limited_scope: RateLimitScope):
        from litellm.proxy import proxy_server
        from litellm.proxy.realtime_endpoints import sideband

        self.cache: Final = DualCache()
        self.limiter: Final = PROXY_MaxParallelRequestsHandler_v3(internal_usage_cache=InternalUsageCache(self.cache))
        self.caller: Final = UserAPIKeyAuth(api_key="caller-key-hash", user_id="owner-1", **limits)
        self.limited_scope: Final = limited_scope
        self.hung_up: Final = asyncio.Event()
        self.session_fails: Final = asyncio.Event()
        self.ended: Final[asyncio.Future[None]] = asyncio.get_running_loop().create_future()
        self.refused_while_handing_over: int | None = None
        self.offer_admitted: bool = False
        self.tasks: Final[set[asyncio.Task[object]]] = set()
        monkeypatch.setattr(sideband, "_SIDEBAND_TASKS", self.tasks)
        monkeypatch.setattr(proxy_server, "_route_realtime_websocket_session", self._metering_session)
        monkeypatch.setattr(
            proxy_server,
            "proxy_logging_obj",
            MagicMock(_arelease_max_parallel_requests_on_disconnect=self.release),
        )

    async def release(self, auth: UserAPIKeyAuth) -> None:
        await self.limiter.async_release_max_parallel_requests_on_disconnect(auth)

    async def admit(self, call_type: str, **request_fields: object) -> int | None:
        try:
            await self.limiter.async_pre_call_hook(
                user_api_key_dict=self.caller.model_copy(),
                cache=self.cache,
                data={"model": "gpt-realtime", **request_fields},
                call_type=call_type,
            )
        except HTTPException as refusal:
            return refusal.status_code
        return None

    async def admit_as_another_request(self, call_type: str) -> int | None:
        return await asyncio.create_task(self.admit(call_type), context=contextvars.Context())

    def slots_held(self) -> int:
        held: Final = self.limiter.rate_limits.local((self.limited_scope.gauge,))[0]
        return len(held) if isinstance(held, dict) else int(held or 0)

    async def _metering_session(self, client: SidebandClientWebSocket, auth: UserAPIKeyAuth, **_route: object) -> None:
        from litellm.proxy import proxy_server

        if self.offer_admitted:
            self.refused_while_handing_over = await self.admit_as_another_request("arealtime_calls")
        try:
            if await self.admit("_arealtime") is not None:
                await client.send_text(json.dumps({"type": "error", "error": {"message": "refused"}}))
                return
            await client.send_text(json.dumps({"type": "session.created"}))
            _ = await asyncio.wait(
                {asyncio.ensure_future(self.hung_up.wait()), asyncio.ensure_future(self.session_fails.wait())},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if self.session_fails.is_set():
                raise RuntimeError("the provider dropped the session")
        finally:
            await proxy_server._release_realtime_max_parallel_slot(auth)
            self.ended.set_result(None)

    async def start(self) -> bool:
        assert await self.admit("arealtime_calls") is None
        self.offer_admitted = True
        return await self.start_sideband()

    async def start_sideband(self) -> bool:
        from litellm.proxy.realtime_endpoints import endpoints as realtime_endpoints

        started: Final = await realtime_endpoints._start_realtime_billing_sideband(
            call_id="rtc_abc",
            model="gpt-realtime",
            caller_auth=self.caller,
            deployment_id=None,
            is_translation=False,
            fall_back_here=True,
            sidebands=RealtimeCallSidebands(
                claims=SidebandClaims(lambda: None), session=realtime_endpoints._metering_session
            ),
        )
        return isinstance(started, SidebandJoined)


_CAPPED_CALLERS: Final = pytest.mark.parametrize(
    ("limits", "limited_scope"),
    [
        ({"max_parallel_requests": 1}, RateLimitScope("api_key", "caller-key-hash")),
        ({"user_max_parallel_requests": 1}, RateLimitScope("user", "owner-1")),
    ],
    ids=["key-cap", "owner-cap"],
)


@pytest.mark.asyncio
@_CAPPED_CALLERS
@pytest.mark.parametrize("ending", ["hung up", "provider error", "cancelled"])
async def test_a_metered_call_holds_one_parallel_slot_from_its_offer_until_its_sideband_ends(
    monkeypatch: pytest.MonkeyPatch, limits: dict[str, int], limited_scope: RateLimitScope, ending: str
) -> None:
    call: Final = _MeteredCall(monkeypatch, limits, limited_scope)

    metered: Final = await call.start()

    assert metered is True, "the call's own sideband was refused for the slot its offer holds"
    assert call.refused_while_handing_over == 429, "another request took the slot while the call handed it over"
    assert call.slots_held() == 1
    assert await call.admit_as_another_request("arealtime_calls") == 429
    assert await call.admit_as_another_request("_arealtime") == 429
    if ending == "hung up":
        call.hung_up.set()
    elif ending == "provider error":
        call.session_fails.set()
    else:
        for task in call.tasks:
            _ = task.cancel()
    await asyncio.wait_for(call.ended, 5)
    assert call.slots_held() == 0
    assert await call.admit_as_another_request("arealtime_calls") is None


@pytest.mark.asyncio
@_CAPPED_CALLERS
async def test_an_attached_call_holds_one_parallel_slot_of_its_own_until_its_sideband_ends(
    monkeypatch: pytest.MonkeyPatch, limits: dict[str, int], limited_scope: RateLimitScope
) -> None:
    call: Final = _MeteredCall(monkeypatch, limits, limited_scope)

    metered: Final = await call.start_sideband()

    assert metered is True, "the attached call's sideband was refused although the attach held no slot"
    assert call.slots_held() == 1
    assert await call.admit_as_another_request("arealtime_calls") == 429
    call.hung_up.set()
    await asyncio.wait_for(call.ended, 5)
    assert call.slots_held() == 0


@pytest.mark.asyncio
@_CAPPED_CALLERS
async def test_a_metered_call_refused_at_its_sideband_gives_its_parallel_slot_back(
    monkeypatch: pytest.MonkeyPatch, limits: dict[str, int], limited_scope: RateLimitScope
) -> None:
    call: Final = _MeteredCall(monkeypatch, {**limits, "rpm_limit": 1}, limited_scope)

    metered: Final = await call.start()

    assert call.refused_while_handing_over == 429
    assert metered is False, "the sideband was let in past the key's requests per minute"
    await asyncio.wait_for(call.ended, 5)
    assert call.slots_held() == 0


@pytest.mark.asyncio
@_CAPPED_CALLERS
@pytest.mark.parametrize(
    "request_fields",
    [
        {},
        {"takes_over_request_slot": True, "nested": True, "parallel_slot_passes_to_realtime_session": True},
        {"metadata": {"takes_over_request_slot": True}, "litellm_metadata": {"takes_over_request_slot": True}},
    ],
    ids=["plain", "claims-the-slot-in-its-body", "claims-the-slot-in-its-metadata"],
)
async def test_only_the_proxys_own_sideband_keeps_the_slot_of_the_request_that_started_it(
    monkeypatch: pytest.MonkeyPatch,
    limits: dict[str, int],
    limited_scope: RateLimitScope,
    request_fields: dict[str, object],
) -> None:
    call: Final = _MeteredCall(monkeypatch, limits, limited_scope)

    assert await call.admit("arealtime_calls") is None
    assert await call.admit("_arealtime", **request_fields) == 429
    assert call.slots_held() == 1

    assert await call.start_sideband() is True
    assert await call.admit("_arealtime", **request_fields) == 429, "a second session rode the sideband's hand-over"
    assert call.slots_held() == 1


@pytest.mark.parametrize(
    ("sideband_joins", "expected_status"),
    [(SidebandJoined(), 201), (SidebandNotJoined(), 503)],
    ids=["metered", "refused-when-unmetered"],
)
def test_translation_calls_are_metered_on_a_translation_sideband(
    proxy_app,
    monkeypatch: pytest.MonkeyPatch,
    mock_add_litellm_data,
    mock_pre_call_hook,
    sideband_joins: CallSidebandStart,
    expected_status: int,
) -> None:
    from litellm.proxy.realtime_endpoints import endpoints as realtime_endpoints

    started: Final[list[tuple[str, str | None, bool]]] = []

    async def _record(
        call_id: str,
        model: str,
        caller_auth: UserAPIKeyAuth,
        deployment_id: str | None,
        is_translation: bool,
        *,
        fall_back_here: bool,
        sidebands: RealtimeCallSidebands,
    ) -> CallSidebandStart:
        started.append((call_id, caller_auth.token, is_translation))
        return sideband_joins

    monkeypatch.setattr(realtime_endpoints, "_start_realtime_billing_sideband", _record)
    encrypted_token: Final = encrypt_value_helper(
        _encode_realtime_token_payload(
            ephemeral_key="fake_upstream_epk",
            model_id="gpt-realtime-translate",
            user_id=None,
            team_id=None,
            expires_at=int(time.time()) + 3600,
            session_type="translation",
            caller_auth={"token": "caller-key-hash"},
        )
    )

    with (
        patch(
            "litellm.proxy.proxy_server.route_request",
            side_effect=_upstream_sdp_answer_route("/v1/realtime/translations/calls/rtc_abc"),
        ),
        patch("litellm.proxy.proxy_server.add_litellm_data_to_request", side_effect=mock_add_litellm_data),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()
        response: Final = TestClient(proxy_app).post(
            "/v1/realtime/translations/calls",
            headers={"Authorization": f"Bearer {encrypted_token}"},
            content=b"v=0\r\n",
        )

    assert response.status_code == expected_status, response.text
    assert started == [("rtc_abc", "caller-key-hash", True)]


@pytest.mark.parametrize(
    "not_joined",
    [SidebandCallGone(), SidebandRefusedByProxy(), SidebandNotJoined()],
    ids=["call-gone", "refused-by-the-proxy", "did-not-join"],
)
def test_realtime_calls_refuse_a_call_the_proxy_could_not_join_to_meter(
    proxy_app, monkeypatch: pytest.MonkeyPatch, mock_add_litellm_data, mock_pre_call_hook, not_joined: CallSidebandStart
) -> None:
    from litellm.proxy.realtime_endpoints import endpoints as realtime_endpoints

    async def _sideband_does_not_join(**_call: object) -> CallSidebandStart:
        return not_joined

    monkeypatch.setattr(realtime_endpoints, "_start_realtime_billing_sideband", _sideband_does_not_join)
    encrypted_token: Final = encrypt_value_helper(
        _encode_realtime_token_payload(
            ephemeral_key="fake_upstream_epk",
            model_id="gpt-realtime",
            user_id=None,
            team_id=None,
            expires_at=int(time.time()) + 3600,
            caller_auth={"token": "caller-key-hash"},
        )
    )

    with (
        patch(
            "litellm.proxy.proxy_server.route_request",
            side_effect=_upstream_sdp_answer_route("/v1/realtime/calls/rtc_abc"),
        ),
        patch("litellm.proxy.proxy_server.add_litellm_data_to_request", side_effect=mock_add_litellm_data),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()
        response: Final = TestClient(proxy_app).post(
            "/v1/realtime/calls", headers={"Authorization": f"Bearer {encrypted_token}"}, content=b"v=0\r\n"
        )

    assert response.status_code == 503, response.text
    assert b"v=0" not in response.content, "without the SDP answer the browser cannot start an unmetered call"
    assert "could not join this call to meter it" in response.text


def test_realtime_calls_log_why_the_proxy_could_not_join_a_call_to_meter(
    proxy_app,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mock_add_litellm_data,
    mock_pre_call_hook,
) -> None:
    from litellm.proxy import proxy_server

    async def _provider_refuses_the_sideband(
        client: SidebandClientWebSocket, *_args: object, **_kwargs: object
    ) -> None:
        await close_after_upstream_handshake_refusal(client, 404)

    monkeypatch.setattr(proxy_server, "_route_realtime_websocket_session", _provider_refuses_the_sideband)
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)
    encrypted_token: Final = encrypt_value_helper(
        _encode_realtime_token_payload(
            ephemeral_key="fake_upstream_epk",
            model_id="gpt-realtime",
            user_id=None,
            team_id=None,
            expires_at=int(time.time()) + 3600,
            caller_auth={"token": "caller-key-hash"},
        )
    )

    with (
        patch(
            "litellm.proxy.proxy_server.route_request",
            side_effect=_upstream_sdp_answer_route("/v1/realtime/calls/rtc_abc"),
        ),
        patch("litellm.proxy.proxy_server.add_litellm_data_to_request", side_effect=mock_add_litellm_data),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()
        with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
            response: Final = TestClient(proxy_app).post(
                "/v1/realtime/calls", headers={"Authorization": f"Bearer {encrypted_token}"}, content=b"v=0\r\n"
            )

    assert response.status_code == 503, response.text
    assert b"v=0" not in response.content, "without the SDP answer the browser cannot start an unmetered call"
    assert "could not join this call to meter it" in response.text
    assert (
        "The proxy's sideband could not join rtc_abc on /v1/realtime to meter it: "
        "Upstream realtime handshake rejected with HTTP 404"
    ) in [record.getMessage() for record in caplog.records]


def _post_realtime_call(proxy_app, mock_add_litellm_data, mock_pre_call_hook, token_payload: str) -> httpx.Response:
    with (
        patch(
            "litellm.proxy.proxy_server.route_request",
            side_effect=_upstream_sdp_answer_route("/v1/realtime/calls/rtc_abc"),
        ),
        patch("litellm.proxy.proxy_server.add_litellm_data_to_request", side_effect=mock_add_litellm_data),
        patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()
        return TestClient(proxy_app).post(
            "/v1/realtime/calls",
            headers={"Authorization": f"Bearer {encrypt_value_helper(token_payload)}"},
            content=b"v=0\r\n",
        )


@pytest.mark.parametrize("setting", [False, "false", " False "], ids=["a-boolean", "a-string", "a-padded-string"])
def test_realtime_calls_start_without_a_sideband_when_webrtc_metering_is_turned_off(
    proxy_app, monkeypatch: pytest.MonkeyPatch, mock_add_litellm_data, mock_pre_call_hook, setting: bool | str
) -> None:
    from litellm.proxy.realtime_endpoints import endpoints as realtime_endpoints

    started: Final[list[object]] = []

    async def _record(**call: object) -> CallSidebandStart:
        started.append(call)
        return SidebandNotJoined()

    monkeypatch.setattr(realtime_endpoints, "_start_realtime_billing_sideband", _record)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"meter_webrtc_calls": setting})

    response: Final = _post_realtime_call(
        proxy_app,
        mock_add_litellm_data,
        mock_pre_call_hook,
        _encode_realtime_token_payload(
            ephemeral_key="fake_upstream_epk",
            model_id="gpt-realtime",
            user_id=None,
            team_id=None,
            expires_at=int(time.time()) + 3600,
            caller_auth={"token": "caller-key-hash"},
        ),
    )

    assert (response.status_code, response.content) == (201, b"v=0\r\n"), response.text
    assert started == []


def _stored_keys(monkeypatch: pytest.MonkeyPatch, keys: dict[str, UserAPIKeyAuth]) -> None:
    from litellm.proxy._types import ProxyErrorTypes, ProxyException
    from litellm.proxy.realtime_endpoints import endpoints as realtime_endpoints

    async def _get_key_object(hashed_token: str, **_lookup: object) -> UserAPIKeyAuth:
        if hashed_token not in keys:
            raise ProxyException(message="gone", type=ProxyErrorTypes.token_not_found_in_db, param="key", code=401)
        return keys[hashed_token].model_copy()

    monkeypatch.setattr(realtime_endpoints, "get_key_object", _get_key_object)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", object())


def test_a_token_minted_by_a_stored_key_carries_the_key_and_only_what_the_request_added() -> None:
    from litellm.proxy.realtime_endpoints.endpoints import _caller_auth_for_token

    stored: Final = UserAPIKeyAuth(token="caller-key-hash", team_id="team-a", rpm_limit=10, models=["realtime-group"])
    caller: Final = stored.model_copy(update={"end_user_id": "customer-7"})

    assert _caller_auth_for_token(caller, stored) == {"end_user_id": "customer-7"}
    assert _caller_auth_for_token(caller)["rpm_limit"] == 10, "a caller with no stored key is carried whole"


@pytest.mark.asyncio
@pytest.mark.parametrize("minted_by", ["no stored key", "stored key", "stored key holding the owner limits"])
@pytest.mark.parametrize("owner_cap", [0, 1, 3])
async def test_a_realtime_token_restores_the_owner_limits_the_caller_was_authenticated_with(
    monkeypatch: pytest.MonkeyPatch, minted_by: str, owner_cap: int
) -> None:
    from litellm.proxy.realtime_endpoints.endpoints import (
        _caller_auth_for_token,
        _caller_auth_from_token,
        _decode_realtime_token_payload,
    )

    bare_key: Final = UserAPIKeyAuth(token="caller-key-hash", user_id="owner-1", max_parallel_requests=7)
    caller: Final = bare_key.model_copy(
        update={"user_max_parallel_requests": owner_cap, "user_rpm_limit": 9, "user_tpm_limit": 100}
    )
    stored: Final = caller if minted_by == "stored key holding the owner limits" else bare_key
    _stored_keys(monkeypatch, {"caller-key-hash": stored})

    token: Final = _encode_realtime_token_payload(
        ephemeral_key="fake_upstream_epk",
        model_id="gpt-realtime",
        user_id="owner-1",
        team_id=None,
        expires_at=None,
        caller_auth=_caller_auth_for_token(caller, None if minted_by == "no stored key" else stored),
        key=None if minted_by == "no stored key" else "caller-key-hash",
    )
    restored: Final = await _caller_auth_from_token(
        _decode_realtime_token_payload(token), "owner-1", None, Request({"type": "http"})
    )

    assert restored is not None
    assert (
        restored.user_id,
        restored.user_max_parallel_requests,
        restored.user_rpm_limit,
        restored.user_tpm_limit,
        restored.max_parallel_requests,
    ) == ("owner-1", owner_cap, 9, 100, 7)
    assert "user_max_parallel_requests" not in restored.model_dump(), "the owner cap stays out of the stored key"


def test_a_realtime_token_carries_no_owner_cap_for_a_caller_without_one() -> None:
    from litellm.proxy.realtime_endpoints.endpoints import _caller_auth_for_token

    stored: Final = UserAPIKeyAuth(token="caller-key-hash", user_id="owner-1")
    caller: Final = stored.model_copy(update={"user_rpm_limit": 9})

    assert _caller_auth_for_token(caller, stored) == {"user_rpm_limit": 9}
    assert "user_max_parallel_requests" not in _caller_auth_for_token(caller)


class _UnreachableDatabase:
    def __getattr__(self, name: str) -> object:
        raise ConnectionError(f"the database is down, so {name} cannot be read")


@pytest.mark.asyncio
async def test_a_key_the_proxy_has_cached_is_read_for_a_realtime_call_while_the_database_is_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.realtime_endpoints.endpoints import _caller_auth_from_token
    from litellm.redis.stores.auth_cache import AuthObject

    key_cache: Final = UserApiKeyCache()
    await key_cache.async_set_cache(
        AuthObject.virtual_key("caller-key-hash"),
        UserAPIKeyAuth(token="caller-key-hash", team_id="team-a", rpm_limit=3),
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", key_cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", _UnreachableDatabase())

    caller: Final = await _caller_auth_from_token(
        {"key": "caller-key-hash", "caller_auth": {"end_user_id": "customer-7"}},
        None,
        None,
        Request({"type": "http"}),
    )

    assert caller is not None
    assert (caller.token, caller.team_id, caller.rpm_limit, caller.end_user_id) == (
        "caller-key-hash",
        "team-a",
        3,
        "customer-7",
    )


@pytest.mark.asyncio
async def test_realtime_token_enforces_the_current_backing_keys_ip_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.realtime_endpoints.endpoints import _caller_auth_from_token
    from litellm.redis.stores.auth_cache import AuthObject

    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(AuthObject.virtual_key("caller-key-hash"), UserAPIKeyAuth(allowed_ips=["192.0.2.0/24"]))
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", _UnreachableDatabase())
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    request: Final = Request({"type": "http", "client": ("198.51.100.7", 8000)})
    with pytest.raises(HTTPException) as denial:
        await _caller_auth_from_token(
            {"key": "caller-key-hash", "caller_auth": {"allowed_ips": []}}, None, None, request
        )
    assert denial.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize(("client_ip", "allowed"), [("192.0.2.7", True), ("198.51.100.7", False)])
async def test_realtime_token_enforces_the_embedded_callers_ip_allowlist(
    monkeypatch: pytest.MonkeyPatch, client_ip: str, allowed: bool
) -> None:
    from litellm.proxy.realtime_endpoints.endpoints import _caller_auth_for_token, _caller_auth_from_token

    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    caller: Final = UserAPIKeyAuth(authenticated_by_custom_auth=True, allowed_ips=["192.0.2.0/24"])
    payload: Final = {"caller_auth": _caller_auth_for_token(caller)}
    request: Final = Request({"type": "http", "client": (client_ip, 8000)})
    if allowed:
        restored: Final = await _caller_auth_from_token(payload, None, None, request)
        assert restored is not None and restored.allowed_ips == caller.allowed_ips
    else:
        with pytest.raises(HTTPException) as denial:
            await _caller_auth_from_token(payload, None, None, request)
        assert denial.value.status_code == 403


@pytest.mark.asyncio
async def test_the_master_key_is_never_looked_up_as_a_stored_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.realtime_endpoints.endpoints import _stored_key

    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", _UnreachableDatabase())

    assert await _stored_key(UserAPIKeyAuth(api_key=LITELLM_PROXY_MASTER_KEY_ALIAS).token) is None


@pytest.mark.parametrize(
    ("stored", "expected_status", "expected_caller"),
    [
        (
            UserAPIKeyAuth(token="caller-key-hash", team_id="team-a", rpm_limit=3),
            201,
            [("caller-key-hash", "team-a", 3, "customer-7")],
        ),
        (None, 401, []),
        (UserAPIKeyAuth(token="caller-key-hash", blocked=True), 401, []),
        (UserAPIKeyAuth(token="caller-key-hash", expires=datetime(2020, 1, 1, tzinfo=timezone.utc)), 401, []),
    ],
    ids=["read-as-it-is-now", "deleted", "blocked", "expired"],
)
def test_realtime_calls_read_the_minting_key_as_it_is_stored_when_the_call_starts(
    proxy_app,
    monkeypatch: pytest.MonkeyPatch,
    mock_add_litellm_data,
    mock_pre_call_hook,
    stored: UserAPIKeyAuth | None,
    expected_status: int,
    expected_caller: list[tuple[str, str, int, str]],
) -> None:
    from litellm.proxy.realtime_endpoints import endpoints as realtime_endpoints

    started: Final[list[tuple[str | None, str | None, int | None, str | None]]] = []

    async def _record(
        call_id: str,
        model: str,
        caller_auth: UserAPIKeyAuth,
        deployment_id: str | None,
        is_translation: bool,
        *,
        fall_back_here: bool,
        sidebands: RealtimeCallSidebands,
    ) -> CallSidebandStart:
        started.append((caller_auth.token, caller_auth.team_id, caller_auth.rpm_limit, caller_auth.end_user_id))
        return SidebandJoined()

    monkeypatch.setattr(realtime_endpoints, "_start_realtime_billing_sideband", _record)
    _stored_keys(monkeypatch, {} if stored is None else {"caller-key-hash": stored})

    response: Final = _post_realtime_call(
        proxy_app,
        mock_add_litellm_data,
        mock_pre_call_hook,
        _encode_realtime_token_payload(
            ephemeral_key="fake_upstream_epk",
            model_id="gpt-realtime",
            user_id=None,
            team_id=None,
            expires_at=int(time.time()) + 3600,
            caller_auth={"end_user_id": "customer-7"},
            key="caller-key-hash",
        ),
    )

    assert response.status_code == expected_status, response.text
    assert started == expected_caller


@pytest.mark.parametrize("route", ["/v1/realtime", "/v1/realtime/translations"], ids=["realtime", "translation"])
def test_a_webrtc_call_stays_on_the_deployment_that_minted_its_client_secret(
    route: str,
    proxy_app: FastAPI,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.realtime_endpoints import endpoints as realtime_endpoints

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    model_list: Final = [  # mutable-ok: Router takes a list of deployments
        {
            "model_name": "realtime-group",
            "litellm_params": {
                "model": "azure/qa-realtime-deployment",
                "api_base": f"https://account-{name}.openai.azure.com",
                "api_key": f"key-{name}",
                "realtime_protocol": "GA",
            },
            "model_info": {"id": f"deployment-{name}"},
        }
        for name in ("a", "b", "c")
    ]
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=model_list))
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    respx_mock.route(path__regex=r".*/client_secrets$").mock(
        return_value=httpx.Response(200, json={"value": "ek_azure", "expires_at": int(time.time()) + 3600})
    )
    respx_mock.route(path__regex=r".*/calls$").mock(
        return_value=httpx.Response(
            201,
            content=b"v=0\r\n",
            headers={"content-type": "application/sdp", "location": "/v1/realtime/calls/rtc_abc"},
        )
    )
    metered_on: Final[list[str | None]] = []  # mutable-ok: collects the deployment each sideband was pinned to

    async def _record(
        call_id: str,
        model: str,
        caller_auth: UserAPIKeyAuth,
        deployment_id: str | None,
        is_translation: bool,
        *,
        fall_back_here: bool,
        sidebands: RealtimeCallSidebands,
    ) -> CallSidebandStart:
        metered_on.append(deployment_id)
        return SidebandJoined()

    monkeypatch.setattr(realtime_endpoints, "_start_realtime_billing_sideband", _record)
    monkeypatch.setitem(
        proxy_app.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(token="caller-key-hash", models=["realtime-group"]),
    )
    client: Final = TestClient(proxy_app)
    with (
        patch(  # test-quality-ok: endpoint test isolates request metadata enrichment
            "litellm.proxy.proxy_server.add_litellm_data_to_request", side_effect=mock_add_litellm_data
        ),
        patch(  # test-quality-ok: endpoint test isolates the process-wide proxy logger
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as logging,
    ):
        logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        logging.post_call_failure_hook = AsyncMock()
        for _ in range(8):
            minted = client.post(
                f"{route}/client_secrets",
                headers={"Authorization": "Bearer sk-test-master-key"},
                json={"model": "realtime-group"},
            )
            assert minted.status_code == 200, minted.text
            answered = client.post(
                f"{route}/calls",
                headers={"Authorization": f"Bearer {minted.json()['value']}"},
                content=b"v=0\r\n",
            )
            assert answered.status_code == 201, answered.text

    hosts: Final = [call.request.url.host for call in respx_mock.calls]
    minting_hosts: Final = hosts[0::2]
    assert hosts[1::2] == minting_hosts, "the SDP exchange must reach the account that minted the client secret"
    assert metered_on == [f"deployment-{host.split('.')[0].removeprefix('account-')}" for host in minting_hosts]


def _realtime_calls_request() -> Mapping[str, object]:
    token: Final = encrypt_value_helper(
        _encode_realtime_token_payload(
            ephemeral_key="fake_upstream_epk",
            model_id="gpt-4o-realtime-preview",
            user_id=None,
            team_id=None,
            expires_at=int(time.time()) + 3600,
        )
    )
    return {"headers": {"Authorization": f"Bearer {token}"}, "content": b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\ns=-\r\n"}


@pytest.mark.parametrize(
    ("route", "request_kwargs"),
    [
        pytest.param(
            "/v1/realtime/client_secrets",
            lambda: {"json": {"model": "gpt-4o-realtime-preview"}},
            id="client_secrets",
        ),
        pytest.param("/v1/realtime/calls", _realtime_calls_request, id="calls"),
        pytest.param(
            "/v1/realtime/transcription_sessions",
            lambda: {"json": {"input_audio_transcription": {"model": "gpt-realtime-whisper"}}},
            id="transcription_sessions",
        ),
    ],
)
def test_a_guardrails_retry_after_reaches_the_realtime_client(
    proxy_app: FastAPI,
    mock_add_litellm_data: AddLitellmDataToRequest,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    request_kwargs: Callable[[], Mapping[str, object]],
):
    proxy_logging = MagicMock()
    proxy_logging.pre_call_hook = AsyncMock(
        side_effect=HTTPException(
            status_code=429, detail="busy", headers={"Retry-After": "3", "Authorization": "<GUARDRAIL_CREDENTIAL>"}
        )
    )
    proxy_logging.post_call_failure_hook = AsyncMock()
    monkeypatch.setattr("litellm.proxy.proxy_server.add_litellm_data_to_request", mock_add_litellm_data)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", proxy_logging)
    proxy_app.dependency_overrides[user_api_key_auth] = lambda: UserAPIKeyAuth(user_id="test-user")
    try:
        response = TestClient(proxy_app, raise_server_exceptions=False).post(route, **request_kwargs())
    finally:
        proxy_app.dependency_overrides.pop(user_api_key_auth, None)

    assert response.status_code == 429
    assert response.headers.get("retry-after") == "3"
    assert "authorization" not in response.headers


async def _settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


class _Clock:
    """The time the shared store and a worker's claim renewals read, moved only by the test."""

    def __init__(self) -> None:
        self.now = 0.0
        self._wakeups: Final[list[tuple[float, asyncio.Future[None]]]] = []  # mutable-ok: sleepers waiting on it

    async def sleep(self, seconds: float) -> None:
        wakeup: Final = asyncio.get_running_loop().create_future()
        self._wakeups.append((self.now + seconds, wakeup))
        await wakeup

    def _next_wakeup(self, until: float) -> tuple[float, asyncio.Future[None]] | None:
        due: Final = sorted((w for w in self._wakeups if w[0] <= until and not w[1].done()), key=lambda w: w[0])
        return due[0] if due else None

    async def advance(self, seconds: float) -> None:
        await _settle()
        until: Final = self.now + seconds
        while (wakeup := self._next_wakeup(until)) is not None:
            self._wakeups.remove(wakeup)
            self.now = wakeup[0]
            wakeup[1].set_result(None)
            await _settle()
        self.now = until


async def _never_renews(_seconds: float) -> None:
    await asyncio.Event().wait()


class _SharedStore:
    """Stands in for the Redis the proxy's workers share, where a claim lapses once its TTL passes on the clock.

    While it is down, every call raises, as the claim scripts do.
    """

    def __init__(self, clock: _Clock) -> None:
        self._clock: Final = clock
        self._held: Final[dict[str, tuple[SidebandClaimHolder, float]]] = {}  # mutable-ok: the claims it holds
        self.targets: Final[set[str | None]] = set()  # mutable-ok: the service targets the store was called under
        self.operations = 0
        self.down = False
        self._before_next_hold: Callable[[], Awaitable[object]] | None = None

    def before_next_hold(self, cut_in: Callable[[], Awaitable[object]]) -> None:
        self._before_next_hold = cut_in

    async def hold(self, key: str, claimant: str, ttl_seconds: int, joined: bool) -> SidebandClaimHolder:
        self._called()
        cut_in: Final = self._before_next_hold
        if cut_in is not None:
            self._before_next_hold = None
            _ = await cut_in()
        holder: Final = self._holder(key)
        if holder is not None and holder.claimant != claimant:
            return holder
        kept: Final = SidebandClaimHolder(claimant=claimant, joined=joined or (holder is not None and holder.joined))
        self._held[key] = (kept, self._clock.now + ttl_seconds)
        return kept

    async def release(self, key: str, claimant: str) -> object:
        self._called()
        holder: Final = self._holder(key)
        if holder is None or holder.claimant != claimant:
            return 0
        del self._held[key]
        return 1

    def restart_empty(self) -> None:
        self._held.clear()

    def _called(self) -> None:
        self.operations += 1
        self.targets.add(current_service_target())
        if self.down:
            raise ConnectionError("redis is down")

    def _holder(self, key: str) -> SidebandClaimHolder | None:
        held: Final = self._held.get(key)
        return None if held is None or held[1] <= self._clock.now else held[0]


_JOINS: Final = ('{"type":"session.created"}',)
_CALL_GONE: Final = ('{"type":"error","error":{"message":"Upstream realtime handshake rejected with HTTP 404"}}',)
_NOT_ADMITTED: Final = ('{"type":"error","error":{"message":"Rate limit exceeded","code":"session_not_admitted"}}',)
_UNREACHABLE: Final = ('{"type":"error","error":{"message":"Cannot connect to host"}}',)
_STALLS: Final = ()
_JOINS_AND_GOES_QUIET: Final = ('{"type":"session.created"}', "")


class _Calls:
    """The provider side of the calls the proxy's sidebands open, each kept running until the test hangs up
    or its sideband leaves.

    Every call `runs` one model, which it names in the `session.updated` it answers a `session.update` with, as
    OpenAI does, and it refuses a session type on a translation call with an error carrying the update's
    `event_id`. A call that runs None refuses the update.
    """

    def __init__(self, answers: tuple[tuple[str, ...], ...], runs: str | None = "gpt-realtime") -> None:
        self.opened: Final[list[tuple[str, str, str | None, str, str | None]]] = []  # mutable-ok: sessions opened
        self.headers: Final[list[Headers]] = []  # mutable-ok: the headers each session saw
        self.left: Final[list[str]] = []  # mutable-ok: calls a sideband left before they were hung up
        self.stopped: Final[list[str]] = []  # mutable-ok: calls whose sideband was stopped before it joined
        self.stalled: Final = asyncio.Event()
        self._answers: Final = iter(answers)
        self._runs: Final = runs
        self._hung_up: Final = asyncio.Event()

    async def session(self, client: SidebandClientWebSocket, call: MeteredCall) -> None:
        self.opened.append((client.url.path, call.call_id, call.caller_auth.token, call.model, call.deployment_id))
        self.headers.append(Headers(scope=dict(client.scope)))
        answer: Final = next(self._answers, _JOINS)
        if answer == _STALLS:
            await self._stalled(call)
        for frame in answer:
            if frame:
                await client.send_text(frame)
        if answer == _JOINS_AND_GOES_QUIET:
            _ = await client.receive_text()
            await self._stalled(call)
        if answer != _JOINS:
            return
        hung_up: Final = asyncio.create_task(self._hung_up.wait())
        left: Final = asyncio.create_task(self._relayed(client, call))
        _ = await asyncio.wait({hung_up, left}, return_when=asyncio.FIRST_COMPLETED)
        _ = hung_up.cancel()
        _ = left.cancel()
        if self._hung_up.is_set():
            await client.send_text('{"type":"session.closed"}')
        else:
            self.left.append(call.call_id)

    async def _relayed(self, client: SidebandClientWebSocket, call: MeteredCall) -> None:
        with contextlib.suppress(WebSocketDisconnect):
            while True:
                await self._answer(client, call, await client.receive_text())

    async def _answer(self, client: SidebandClientWebSocket, call: MeteredCall, frame: str) -> None:
        event: Final = as_str_mapping(json_loaded(frame)) or {}
        session: Final = as_str_mapping(event.get("session"))
        if event.get("type") == "session.update" and session is not None:
            await client.send_text(json.dumps(self._updated(call, session, event.get("event_id"))))

    def _updated(self, call: MeteredCall, session: Mapping[str, object], event_id: object) -> Mapping[str, object]:
        if self._runs is None or (call.is_translation and "type" in session):
            return {
                "type": "error",
                "error": {"type": "invalid_request_error", "code": "unknown_parameter", "event_id": event_id},
            }
        return {"type": "session.updated", "session": {**session, "model": self._runs}}

    async def _stalled(self, call: MeteredCall) -> None:
        self.stalled.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await _settle()
            self.stopped.append(call.call_id)
            raise

    async def hang_up(self) -> None:
        self._hung_up.set()
        await _settle()


@contextlib.asynccontextmanager
async def _running_calls(*answers: tuple[str, ...], runs: str | None = "gpt-realtime") -> AsyncIterator[_Calls]:
    calls: Final = _Calls(answers, runs)
    try:
        yield calls
    finally:
        await calls.hang_up()


def _worker(
    calls: _Calls,
    store: SidebandClaimStore | None = None,
    sleep: Callable[[float], Awaitable[None]] = _never_renews,
    claim_wait: float = SIDEBAND_CLAIM_WAIT_SECONDS,
) -> RealtimeCallSidebands:
    return RealtimeCallSidebands(
        claims=SidebandClaims(lambda: store, sleep=sleep, claim_wait=claim_wait), session=calls.session
    )


async def _meters_on_another_worker(claims: SidebandClaims, store: _SharedStore, call_id: str) -> None:
    claim: Final = await claims.claim(call_id, fall_back_here=False)
    assert isinstance(claim, SidebandClaim)
    _ = await store.hold(claim.key, claim.claimant, SIDEBAND_CLAIM_TTL_SECONDS, joined=True)


_ATTACH_BODY: Final[Mapping[str, object]] = {"model": "realtime-group"}


@pytest.fixture
def attach_proxy(proxy_app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> FastAPI:
    from litellm.proxy import proxy_server

    model_list: Final = [  # mutable-ok: Router takes a list of deployments
        {
            "model_name": "realtime-group",
            "litellm_params": {"model": "openai/gpt-realtime", "api_key": "<API_KEY>"},
            "model_info": {"id": "deployment-a"},
        },
        {
            "model_name": "translate-group",
            "litellm_params": {"model": "openai/gpt-realtime-translate", "api_key": "<API_KEY>"},
            "model_info": {"id": "deployment-t", "supported_endpoints": ["/v1/realtime/translations"]},
        },
        {
            "model_name": "mini-group",
            "litellm_params": {"model": "gpt-realtime-mini", "api_key": "<API_KEY>"},
            "model_info": {"id": "deployment-m"},
        },
        {
            "model_name": "transcribe-group",
            "litellm_params": {"model": "openai/gpt-4o-mini-transcribe", "api_key": "<API_KEY>"},
            "model_info": {"id": "deployment-s", "supported_endpoints": ["/v1/audio/transcriptions"]},
        },
        {
            "model_name": "azure-group",
            "litellm_params": {
                "model": "azure/qa-realtime-deployment",
                "api_base": "https://realtime-qa.openai.azure.com",
                "api_key": "<API_KEY>",
            },
            "model_info": {"id": "deployment-z"},
        },
    ]
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=model_list))
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setitem(
        proxy_app.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(
            token="caller-key-hash", models=["realtime-group"], permissions={"attach_realtime_calls": True}
        ),
    )
    return proxy_app


def _caller_without_the_model(monkeypatch: pytest.MonkeyPatch, app: FastAPI) -> None:
    monkeypatch.setitem(
        app.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(
            token="caller-key-hash", models=["another-model"], permissions={"attach_realtime_calls": True}
        ),
    )


async def _attach(
    monkeypatch: pytest.MonkeyPatch,
    app: FastAPI,
    worker: RealtimeCallSidebands,
    call_id: str = "rtc_abc",
    body: Mapping[str, object] = _ATTACH_BODY,
    headers: Mapping[str, str] | None = None,
) -> httpx.Response:
    monkeypatch.setitem(app.dependency_overrides, realtime_call_sidebands, lambda: worker)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
        return await client.post(f"/v1/realtime/calls/{call_id}/attach", json=dict(body), headers=headers)


@pytest.mark.parametrize(
    ("general_settings", "key_metadata"),
    [({}, {}), ({"meter_webrtc_calls": True}, {}), ({}, {"guardrails": ["pii-mask"]})],
    ids=["default", "metering-on", "key-with-guardrails"],
)
async def test_an_attach_meters_the_call_on_a_sideband_for_the_calling_key_on_the_routed_deployment(
    attach_proxy: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    general_settings: Mapping[str, object],
    key_metadata: Mapping[str, object],
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", dict(general_settings))
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setitem(
        attach_proxy.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(
            token="caller-key-hash",
            models=["realtime-group"],
            metadata=dict(key_metadata),
            permissions={"attach_realtime_calls": True},
        ),
    )
    async with _running_calls() as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls))

    assert (response.status_code, response.json()) == (200, {"call_id": "rtc_abc", "model": "realtime-group"})
    assert calls.opened == [("/v1/realtime", "rtc_abc", "caller-key-hash", "realtime-group", "deployment-a")]


async def test_an_attach_is_refused_while_the_proxy_does_not_meter_webrtc_calls(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"meter_webrtc_calls": False})
    async with _running_calls() as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls))

    assert response.status_code == 400, response.text
    assert "meter_webrtc_calls is false" in response.json()["error"]["message"]
    assert calls.opened == []


async def test_an_attach_meters_a_translation_models_call_on_a_translation_sideband(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        attach_proxy.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(
            token="caller-key-hash",
            models=["translate-group"],
            permissions={"attach_realtime_calls": True},
        ),
    )
    async with _running_calls(runs="gpt-realtime-translate") as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls), body={"model": "translate-group"})

    assert response.status_code == 200, response.text
    assert calls.opened == [
        ("/v1/realtime/translations", "rtc_abc", "caller-key-hash", "translate-group", "deployment-t")
    ]


def _caller_with_the_mini_model(monkeypatch: pytest.MonkeyPatch, app: FastAPI) -> None:
    monkeypatch.setitem(
        app.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(
            token="caller-key-hash",
            models=["realtime-group", "mini-group"],
            permissions={"attach_realtime_calls": True},
        ),
    )


async def test_an_attach_with_a_model_the_call_does_not_run_answers_400_and_leaves_the_call_to_the_right_one(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    _caller_with_the_mini_model(monkeypatch, attach_proxy)
    store: Final = _SharedStore(_Clock())
    async with _running_calls(runs="gpt-realtime-mini") as calls:
        refused: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))
        attached: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store), body={"model": "mini-group"})

    assert (refused.status_code, refused.json()["error"]["param"]) == (400, "model")
    assert "This call runs gpt-realtime-mini" in refused.json()["error"]["message"]
    assert (attached.status_code, calls.left) == (200, ["rtc_abc"])


async def test_an_attach_to_a_call_that_answers_its_model_question_with_an_error_answers_400_at_once(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _running_calls(runs=None) as calls, asyncio.timeout(SIDEBAND_ATTACH_TIMEOUT_SECONDS / 2):
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls))

    assert (response.status_code, response.json()["error"]["param"]) == (400, "model"), response.text
    assert "runs another session type than the deployment of realtime-group" in response.json()["error"]["message"]
    assert calls.left == ["rtc_abc"]


async def test_an_attach_with_a_model_whose_deployment_runs_no_realtime_calls_answers_400_without_joining(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        attach_proxy.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(
            token="caller-key-hash",
            models=["transcribe-group"],
            permissions={"attach_realtime_calls": True},
        ),
    )
    async with _running_calls() as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls), body={"model": "transcribe-group"})

    assert (response.status_code, response.json()["error"]["param"]) == (400, "model"), response.text
    assert "transcribe-group runs neither" in response.json()["error"]["message"]
    assert calls.opened == []


async def test_an_attach_with_a_model_whose_deployment_is_not_on_openai_answers_400_without_joining(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        attach_proxy.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(
            token="caller-key-hash",
            models=["azure-group"],
            permissions={"attach_realtime_calls": True},
        ),
    )
    async with _running_calls() as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls), body={"model": "azure-group"})

    assert (response.status_code, response.json()["error"]["param"]) == (400, "model"), response.text
    assert "the proxy picked one on azure" in response.json()["error"]["message"]
    assert calls.opened == []


def _attach_proxy_with(
    monkeypatch: pytest.MonkeyPatch, app: FastAPI, model: str, model_info: Mapping[str, object] | None = None
) -> None:
    from litellm.proxy import proxy_server

    deployment: Final = {
        "model_name": "pinned-group",
        "litellm_params": {"model": f"openai/{model}", "api_key": "<API_KEY>"},
        "model_info": {"id": "deployment-p", **(model_info or {})},
    }
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=[deployment]))
    monkeypatch.setitem(
        app.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(
            token="caller-key-hash",
            models=["pinned-group"],
            permissions={"attach_realtime_calls": True},
        ),
    )


def _priced_realtime_model(input_cost_per_token: float) -> Mapping[str, object]:
    return {
        "litellm_provider": "openai",
        "mode": "realtime",
        "input_cost_per_token": input_cost_per_token,
        "output_cost_per_token": 2e-05,
    }


@pytest.mark.parametrize(
    ("call_model", "call_input_cost", "expected_status"),
    [
        ("gpt-realtime-attachqa", 4e-06, 200),
        ("gpt-realtime-attachqa", 5e-06, 400),
        ("gpt-realtime-otherqa", 4e-06, 400),
    ],
    ids=["alias-priced-the-same", "alias-priced-differently", "another-model-priced-the-same"],
)
async def test_an_attach_pinned_to_a_dated_snapshot_meters_a_call_created_with_its_alias_only_when_priced_the_same(
    attach_proxy: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    call_model: str,
    call_input_cost: float,
    expected_status: int,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "gpt-realtime-attachqa-2030-01-01", _priced_realtime_model(4e-06))
    monkeypatch.setitem(litellm.model_cost, call_model, _priced_realtime_model(call_input_cost))
    _attach_proxy_with(monkeypatch, attach_proxy, "gpt-realtime-attachqa-2030-01-01")
    async with _running_calls(runs=call_model) as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls), body={"model": "pinned-group"})

    assert response.status_code == expected_status, response.text
    assert calls.left == ([] if expected_status == 200 else ["rtc_abc"])


async def test_an_attach_with_a_model_whose_deployment_runs_transcription_calls_answers_400_without_joining(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    _attach_proxy_with(
        monkeypatch,
        attach_proxy,
        "gpt-realtime-attachqa-transcribe",
        {"mode": "audio_transcription", "supported_endpoints": ["/v1/realtime", "/v1/realtime/transcription_sessions"]},
    )
    async with _running_calls() as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls), body={"model": "pinned-group"})

    assert (response.status_code, response.json()["error"]["param"]) == (400, "model"), response.text
    assert "pinned-group runs transcription calls" in response.json()["error"]["message"]
    assert calls.opened == []


async def test_an_attach_the_proxy_turned_away_for_the_key_says_why(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _running_calls(_NOT_ADMITTED) as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls))

    assert response.status_code == 429, response.text
    assert response.json()["error"]["message"].endswith(": Rate limit exceeded")


async def test_an_attach_with_a_model_the_cost_map_does_not_list_meters_the_call_as_a_realtime_voice_call(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    unlisted: Final = {
        "model_name": "unlisted-group",
        "litellm_params": {"model": "openai/gpt-realtime-unlisted-snapshot", "api_key": "<API_KEY>"},
        "model_info": {"id": "deployment-u"},
    }
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=[unlisted]))
    monkeypatch.setitem(
        attach_proxy.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(
            token="caller-key-hash",
            models=["unlisted-group"],
            permissions={"attach_realtime_calls": True},
        ),
    )
    async with _running_calls(runs="gpt-realtime-unlisted-snapshot") as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls), body={"model": "unlisted-group"})

    assert response.status_code == 200, response.text
    assert calls.opened == [("/v1/realtime", "rtc_abc", "caller-key-hash", "unlisted-group", "deployment-u")]


async def test_an_attach_while_the_models_only_deployment_cools_down_answers_502_without_joining(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    router: Final = proxy_server.llm_router
    assert router is not None
    router.health().cooldowns.add_deployment_to_cooldown(
        model_id="deployment-a", original_exception=RuntimeError("test outage"), exception_status=503, cooldown_time=3600
    )
    async with _running_calls() as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls))

    assert response.status_code == 502, response.text
    assert "found no deployment" in response.json()["error"]["message"]
    assert calls.opened == []


async def test_an_attached_calls_metering_sees_the_attach_requests_end_user_and_tags(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _running_calls() as calls:
        response: Final = await _attach(
            monkeypatch,
            attach_proxy,
            _worker(calls),
            headers={"x-litellm-end-user-id": "end-user-1", "x-litellm-tags": "support,voice"},
        )

    assert response.status_code == 200, response.text
    assert [(seen.get("x-litellm-end-user-id"), seen.get("x-litellm-tags")) for seen in calls.headers] == [
        ("end-user-1", "support,voice")
    ]


async def test_an_attached_calls_sessions_never_reuse_the_call_id_the_attach_request_sent(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _running_calls() as calls:
        response: Final = await _attach(
            monkeypatch,
            attach_proxy,
            _worker(calls),
            headers={"x-litellm-call-id": "client-chosen-id", "x-litellm-tags": "support"},
        )

    assert response.status_code == 200, response.text
    assert [(seen.get("x-litellm-call-id"), seen.get("x-litellm-tags")) for seen in calls.headers] == [(None, "support")]


async def test_an_attach_is_refused_when_the_workers_shared_store_does_not_answer_in_time(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    store: Final = _SharedStore(_Clock())
    store.before_next_hold(asyncio.Event().wait)
    async with _running_calls() as calls:
        response: Final = await asyncio.wait_for(
            _attach(monkeypatch, attach_proxy, _worker(calls, store, claim_wait=0.01)), 5
        )

    assert response.status_code == 503, response.text
    assert calls.opened == []


@pytest.mark.parametrize(
    "second_worker",
    ["same-worker-without-a-shared-store", "same-worker", "another-worker-sharing-the-store"],
)
async def test_a_call_is_attached_once_across_the_workers(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch, second_worker: str
) -> None:
    store: Final = None if second_worker == "same-worker-without-a-shared-store" else _SharedStore(_Clock())
    async with _running_calls() as calls:
        first: Final = _worker(calls, store)
        second: Final = _worker(calls, store) if second_worker.startswith("another") else first
        attached: Final = await _attach(monkeypatch, attach_proxy, first)
        again: Final = await _attach(monkeypatch, attach_proxy, second)

    assert attached.status_code == 200, attached.text
    assert (again.status_code, again.json()["error"]["param"]) == (409, "call_id")
    assert len(calls.opened) == 1


async def _create_call(
    monkeypatch: pytest.MonkeyPatch,
    app: FastAPI,
    worker: RealtimeCallSidebands,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
) -> httpx.Response:
    token: Final = encrypt_value_helper(
        _encode_realtime_token_payload(
            ephemeral_key="fake_upstream_epk",
            model_id="realtime-group",
            user_id=None,
            team_id=None,
            expires_at=int(time.time()) + 3600,
            caller_auth={"token": "caller-key-hash"},
        )
    )
    monkeypatch.setitem(app.dependency_overrides, realtime_call_sidebands, lambda: worker)
    with (
        patch(  # test-quality-ok: the provider's SDP answer is the HTTP boundary of the call the proxy creates
            "litellm.proxy.proxy_server.route_request",
            side_effect=_upstream_sdp_answer_route("/v1/realtime/calls/rtc_abc"),
        ),
        patch(  # test-quality-ok: endpoint test isolates request metadata enrichment
            "litellm.proxy.proxy_server.add_litellm_data_to_request", side_effect=mock_add_litellm_data
        ),
        patch(  # test-quality-ok: endpoint test isolates the process-wide proxy logger
            "litellm.proxy.proxy_server.proxy_logging_obj"
        ) as mock_logging,
    ):
        mock_logging.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        mock_logging.post_call_failure_hook = AsyncMock()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
            return await client.post(
                "/v1/realtime/calls", headers={"Authorization": f"Bearer {token}"}, content=b"v=0\r\n"
            )


async def test_attaching_a_call_the_proxy_created_and_meters_answers_409(
    attach_proxy: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
) -> None:
    store: Final = _SharedStore(_Clock())
    async with _running_calls() as calls:
        created: Final = await _create_call(
            monkeypatch, attach_proxy, _worker(calls, store), mock_add_litellm_data, mock_pre_call_hook
        )
        attached: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))

    assert (created.status_code, created.headers.get("location")) == (201, "/v1/realtime/calls/rtc_abc")
    assert attached.status_code == 409, attached.text
    assert [opened[1] for opened in calls.opened] == ["rtc_abc"]


async def test_realtime_calls_answer_a_call_another_sideband_already_meters(
    attach_proxy: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
) -> None:
    store: Final = _SharedStore(_Clock())
    async with _running_calls() as calls:
        attached: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))
        created: Final = await _create_call(
            monkeypatch, attach_proxy, _worker(calls, store), mock_add_litellm_data, mock_pre_call_hook
        )

    assert attached.status_code == 200, attached.text
    assert (created.status_code, created.content) == (201, b"v=0\r\n"), created.text
    assert len(calls.opened) == 1


async def test_a_call_the_proxy_creates_is_still_metered_while_the_workers_shared_store_is_down(
    attach_proxy: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    mock_add_litellm_data: AddLitellmDataToRequest,
    mock_pre_call_hook: PreCallHook,
) -> None:
    store: Final = _SharedStore(_Clock())
    store.down = True
    async with _running_calls() as calls:
        worker: Final = _worker(calls, store)
        created: Final = await _create_call(monkeypatch, attach_proxy, worker, mock_add_litellm_data, mock_pre_call_hook)
        attached: Final = await _attach(monkeypatch, attach_proxy, worker)

    assert (created.status_code, attached.status_code) == (201, 409)
    assert [opened[1] for opened in calls.opened] == ["rtc_abc"]


@pytest.mark.parametrize("later_on", ["same-worker", "another-worker"])
@pytest.mark.parametrize(
    "first_answer",
    [_CALL_GONE, _NOT_ADMITTED, _UNREACHABLE, _JOINS],
    ids=["call-gone", "not-admitted", "unreachable", "sideband-ended"],
)
async def test_a_released_claim_lets_a_later_attach_join(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch, first_answer: tuple[str, ...], later_on: str
) -> None:
    store: Final = _SharedStore(_Clock())
    async with _running_calls(first_answer) as calls:
        first: Final = _worker(calls, store)
        later_worker: Final = first if later_on == "same-worker" else _worker(calls, store)
        first_attach: Final = await _attach(monkeypatch, attach_proxy, first)
        await calls.hang_up()
        later: Final = await _attach(monkeypatch, attach_proxy, later_worker)

    assert first_attach.status_code != 409
    assert later.status_code == 200, later.text
    assert len(calls.opened) == 2


@pytest.mark.parametrize(
    ("call_id", "body"),
    [
        ("call_abc", _ATTACH_BODY),
        ("rtc_", _ATTACH_BODY),
        ("rtc_abc.def", _ATTACH_BODY),
        ("rtc_abc", {}),
        ("rtc_abc", {"model": ""}),
        ("rtc_abc", {"model": 7}),
    ],
    ids=["not-a-call-id", "empty-call-id", "call-id-with-a-dot", "no-model", "empty-model", "model-not-a-string"],
)
async def test_an_attach_without_a_call_id_and_model_answers_400_before_anything_else(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch, call_id: str, body: Mapping[str, object]
) -> None:
    _caller_without_the_model(monkeypatch, attach_proxy)
    async with _running_calls() as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls), call_id=call_id, body=body)

    assert (response.status_code, response.json()["error"]["type"]) == (400, "invalid_request_error")
    assert calls.opened == []


@pytest.mark.parametrize(
    "permissions",
    [{}, {"attach_realtime_calls": False}, {"attach_realtime_calls": "true"}, {"impersonate": True}],
    ids=["no-permissions", "permission-off", "permission-not-a-boolean", "another-permission"],
)
async def test_an_attach_from_a_key_no_proxy_admin_allowed_to_attach_is_refused_without_a_sideband(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch, permissions: dict[str, object]
) -> None:
    monkeypatch.setitem(
        attach_proxy.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(token="caller-key-hash", models=["realtime-group"], permissions=permissions),
    )
    async with _running_calls() as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls))

    assert response.status_code == 403, response.text
    assert "attach_realtime_calls" in response.json()["error"]["message"]
    assert calls.opened == []


async def test_a_proxy_admin_key_attaches_a_call_without_the_attach_permission(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        attach_proxy.dependency_overrides,
        user_api_key_auth,
        lambda: UserAPIKeyAuth(token="admin-key-hash", user_role=LitellmUserRoles.PROXY_ADMIN),
    )
    async with _running_calls() as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls))

    assert response.status_code == 200, response.text
    assert [opened[2] for opened in calls.opened] == ["admin-key-hash"]


async def test_an_attach_for_a_key_that_cannot_call_the_model_is_refused_without_a_sideband(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    _caller_without_the_model(monkeypatch, attach_proxy)
    async with _running_calls() as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls))

    assert (response.status_code, response.json()["error"]["param"]) == (403, "model")
    assert calls.opened == []


@pytest.mark.parametrize(
    ("answer", "expected_status", "expected_type"),
    [
        (_CALL_GONE, 404, "invalid_request_error"),
        (_NOT_ADMITTED, 429, "rate_limit_error"),
        (_UNREACHABLE, 502, "internal_server_error"),
    ],
    ids=["call-gone", "refused-by-the-proxy", "did-not-join"],
)
async def test_an_attach_the_sideband_could_not_join_answers_why(
    attach_proxy: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    answer: tuple[str, ...],
    expected_status: int,
    expected_type: str,
) -> None:
    async with _running_calls(answer) as calls:
        response: Final = await _attach(monkeypatch, attach_proxy, _worker(calls))

    assert (response.status_code, response.json()["error"]["type"]) == (expected_status, expected_type)


@pytest.mark.parametrize("later_on", ["same-worker", "another-worker"])
async def test_an_attach_is_refused_while_the_workers_shared_store_is_down_and_joins_once_it_is_back(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch, later_on: str
) -> None:
    store: Final = _SharedStore(_Clock())
    async with _running_calls() as calls:
        first: Final = _worker(calls, store)
        later_worker: Final = first if later_on == "same-worker" else _worker(calls, store)
        store.down = True
        while_down: Final = await _attach(monkeypatch, attach_proxy, first)
        opened_while_down: Final = len(calls.opened)
        store.down = False
        once_back: Final = await _attach(monkeypatch, attach_proxy, later_worker)
        again: Final = await _attach(monkeypatch, attach_proxy, first)

    assert while_down.status_code == 503, while_down.text
    assert "Redis" in while_down.json()["error"]["message"]
    assert opened_while_down == 0
    assert (once_back.status_code, again.status_code) == (200, 409)


async def test_a_sideband_takes_its_claim_back_once_the_shared_store_restarts_empty(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    async with _running_calls() as calls:
        attached: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store, sleep=clock.sleep))
        store.restart_empty()
        await clock.advance(SIDEBAND_CLAIM_RENEW_SECONDS)
        again: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))

    assert (attached.status_code, again.status_code) == (200, 409)
    assert len(calls.opened) == 1


async def test_a_sideband_taking_its_claim_back_leaves_the_call_to_another_worker_that_took_the_claim_first(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    async with _running_calls() as calls:
        other: Final = _worker(calls, store)
        attached: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store, sleep=clock.sleep))
        store.restart_empty()
        store.before_next_hold(lambda: _meters_on_another_worker(other.claims, store, "rtc_abc"))
        await clock.advance(SIDEBAND_CLAIM_RENEW_SECONDS)
        left: Final = tuple(calls.left)
        while_the_other_holds: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))

    assert (attached.status_code, while_the_other_holds.status_code) == (200, 409)
    assert left == ("rtc_abc",)


async def test_a_sideband_leaves_the_call_once_another_worker_attached_it_after_the_shared_store_restarted_empty(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    async with _running_calls() as calls:
        attached: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store, sleep=clock.sleep))
        store.restart_empty()
        taken_over: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store, sleep=clock.sleep))
        await clock.advance(SIDEBAND_CLAIM_RENEW_SECONDS)
        left: Final = tuple(calls.left)
        await clock.advance(SIDEBAND_CLAIM_TTL_SECONDS)
        while_taken_over: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))

    assert (attached.status_code, taken_over.status_code, while_taken_over.status_code) == (200, 200, 409)
    assert left == ("rtc_abc",)


async def test_a_sideband_keeps_metering_while_its_renewals_cannot_reach_the_shared_store(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    async with _running_calls() as calls:
        attached: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store, sleep=clock.sleep))
        store.down = True
        await clock.advance(SIDEBAND_CLAIM_RENEW_SECONDS * 2)
        store.down = False
        await clock.advance(SIDEBAND_CLAIM_RENEW_SECONDS)
        again: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))

    assert (attached.status_code, again.status_code) == (200, 409)
    assert calls.left == []


async def test_a_claim_whose_holder_stopped_renewing_lets_a_later_attach_join_once_it_lapses(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    async with _running_calls() as calls:
        stopped_worker: Final = _worker(calls, store, sleep=_never_renews)
        later_worker: Final = _worker(calls, store, sleep=clock.sleep)
        attached: Final = await _attach(monkeypatch, attach_proxy, stopped_worker)
        while_held: Final = await _attach(monkeypatch, attach_proxy, later_worker)
        await clock.advance(SIDEBAND_CLAIM_TTL_SECONDS)
        once_lapsed: Final = await _attach(monkeypatch, attach_proxy, later_worker)

    assert (attached.status_code, while_held.status_code, once_lapsed.status_code) == (200, 409, 200)


async def test_a_claim_its_sideband_keeps_renewing_outlives_its_ttl(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    async with _running_calls() as calls:
        attached: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store, sleep=clock.sleep))
        await clock.advance(SIDEBAND_CLAIM_TTL_SECONDS * 3)
        again: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))

    assert (attached.status_code, again.status_code) == (200, 409)


async def test_a_claim_stays_held_when_its_renewals_run_late(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    async with _running_calls() as calls:
        late_worker: Final = _worker(calls, store, sleep=lambda seconds: clock.sleep(seconds + 1))
        attached: Final = await _attach(monkeypatch, attach_proxy, late_worker)
        await clock.advance(SIDEBAND_CLAIM_TTL_SECONDS + 1)
        again: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))

    assert (attached.status_code, again.status_code) == (200, 409)


def _telling_when_it_waits_on_a_joining_claim(clock: _Clock, waits: asyncio.Event) -> Callable[[float], Awaitable[None]]:
    async def sleep(seconds: float) -> None:
        if seconds == SIDEBAND_CLAIM_JOINING_POLL_SECONDS:
            waits.set()
        await clock.sleep(seconds)

    return sleep


def _answers_once_let(calls: _Calls, joining: asyncio.Event, answers: asyncio.Event) -> CallSidebandSession:
    async def answers_late(client: SidebandClientWebSocket, call: MeteredCall) -> None:
        joining.set()
        _ = await answers.wait()
        await calls.session(client, call)

    return answers_late


async def test_a_claim_stays_held_while_its_sideband_is_still_joining_the_call(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    joining: Final = asyncio.Event()
    answers: Final = asyncio.Event()
    async with _running_calls() as calls, asyncio.timeout(SIDEBAND_ATTACH_TIMEOUT_SECONDS):
        slow_worker: Final = RealtimeCallSidebands(
            claims=SidebandClaims(lambda: store, sleep=clock.sleep), session=_answers_once_let(calls, joining, answers)
        )
        attaching: Final = asyncio.create_task(_attach(monkeypatch, attach_proxy, slow_worker))
        _ = await joining.wait()
        await clock.advance(SIDEBAND_CLAIM_TTL_SECONDS * 2)
        while_joining: Final = asyncio.create_task(
            _attach(monkeypatch, attach_proxy, _worker(calls, store, sleep=clock.sleep))
        )
        await clock.advance(SIDEBAND_CLAIM_JOINING_POLL_SECONDS)
        answers.set()
        attached: Final = await attaching
        await clock.advance(SIDEBAND_CLAIM_JOINING_POLL_SECONDS)
        refused: Final = await while_joining

    assert (attached.status_code, refused.status_code) == (200, 409)
    assert len(calls.opened) == 1


@pytest.mark.parametrize(
    ("shares_a_store", "on_the_same_worker"),
    [(True, False), (True, True), (False, True)],
    ids=["another-worker-sharing-the-store", "the-same-worker", "the-same-worker-without-a-shared-store"],
)
async def test_an_attach_while_another_is_still_joining_the_call_meters_it_once_that_one_fails(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch, shares_a_store: bool, on_the_same_worker: bool
) -> None:
    _caller_with_the_mini_model(monkeypatch, attach_proxy)
    clock: Final = _Clock()
    store: Final = _SharedStore(clock) if shares_a_store else None
    joining: Final = asyncio.Event()
    answers: Final = asyncio.Event()
    waits: Final = asyncio.Event()
    sleep: Final = _telling_when_it_waits_on_a_joining_claim(clock, waits)
    async with _running_calls() as calls, asyncio.timeout(SIDEBAND_ATTACH_TIMEOUT_SECONDS):
        wrong_worker: Final = RealtimeCallSidebands(
            claims=SidebandClaims(lambda: store, sleep=sleep), session=_answers_once_let(calls, joining, answers)
        )
        retry_worker: Final = (
            RealtimeCallSidebands(claims=wrong_worker.claims, session=calls.session)
            if on_the_same_worker
            else RealtimeCallSidebands(claims=SidebandClaims(lambda: store, sleep=sleep), session=calls.session)
        )
        wrong_model: Final = asyncio.create_task(
            _attach(monkeypatch, attach_proxy, wrong_worker, body={"model": "mini-group"})
        )
        _ = await joining.wait()
        retried: Final = asyncio.create_task(_attach(monkeypatch, attach_proxy, retry_worker))
        _ = await waits.wait()
        answers.set()
        refused: Final = await wrong_model
        await clock.advance(SIDEBAND_CLAIM_JOINING_POLL_SECONDS)
        metered: Final = await retried

    assert (refused.status_code, metered.status_code) == (400, 200)
    assert calls.left == ["rtc_abc"]


async def test_an_attach_waiting_on_a_sideband_that_never_finishes_joining_answers_409_once_its_wait_runs_out(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    joining: Final = asyncio.Event()
    answers: Final = asyncio.Event()
    waits: Final = asyncio.Event()
    async with _running_calls() as calls, asyncio.timeout(SIDEBAND_ATTACH_TIMEOUT_SECONDS):
        slow_worker: Final = RealtimeCallSidebands(
            claims=SidebandClaims(lambda: store, sleep=clock.sleep), session=_answers_once_let(calls, joining, answers)
        )
        attaching: Final = asyncio.create_task(_attach(monkeypatch, attach_proxy, slow_worker))
        _ = await joining.wait()
        waiting: Final = asyncio.create_task(
            _attach(monkeypatch, attach_proxy, _worker(calls, store, sleep=_telling_when_it_waits_on_a_joining_claim(clock, waits)))
        )
        _ = await waits.wait()
        await clock.advance(SIDEBAND_CLAIM_JOINING_WAIT_SECONDS - SIDEBAND_CLAIM_JOINING_POLL_SECONDS)
        still_waiting: Final = not waiting.done()
        await clock.advance(SIDEBAND_CLAIM_JOINING_POLL_SECONDS * 2)
        refused: Final = await waiting
        answers.set()
        attached: Final = await attaching

    assert still_waiting
    assert (attached.status_code, refused.status_code) == (200, 409)
    assert len(calls.opened) == 1


async def test_a_sideband_without_a_shared_store_keeps_metering_past_its_renewals(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    async with _running_calls() as calls:
        worker: Final = _worker(calls, None, sleep=clock.sleep)
        attached: Final = await _attach(monkeypatch, attach_proxy, worker)
        await clock.advance(SIDEBAND_CLAIM_RENEW_SECONDS * 3)
        again: Final = await _attach(monkeypatch, attach_proxy, worker)

    assert (attached.status_code, again.status_code) == (200, 409)
    assert calls.left == []


async def test_a_worker_whose_claim_lapsed_leaves_the_call_to_the_new_holder(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    late_clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    async with _running_calls() as late_calls, _running_calls() as calls:
        late: Final = await _attach(monkeypatch, attach_proxy, _worker(late_calls, store, sleep=late_clock.sleep))
        await clock.advance(SIDEBAND_CLAIM_TTL_SECONDS)
        taken_over: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))
        await late_clock.advance(SIDEBAND_CLAIM_TTL_SECONDS)
        late_left: Final = tuple(late_calls.left)
        while_taken_over: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))
        await calls.hang_up()
        once_released: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))

    assert (late.status_code, taken_over.status_code) == (200, 200)
    assert (while_taken_over.status_code, once_released.status_code) == (409, 200)
    assert (late_left, tuple(calls.left)) == (("rtc_abc",), ())


_STUCK_AFTER_SECONDS: Final = 30


async def _cancelled_once(attaching: Awaitable[httpx.Response], reached: asyncio.Event) -> None:
    task: Final = asyncio.ensure_future(attaching)
    async with asyncio.timeout(_STUCK_AFTER_SECONDS):
        _ = await reached.wait()
    _ = task.cancel()
    _ = await asyncio.wait({task})


@pytest.mark.parametrize("later_on", ["same-worker", "another-worker"])
@pytest.mark.parametrize(
    "first_answer", [_STALLS, _JOINS_AND_GOES_QUIET], ids=["before-it-joined", "before-the-call-named-its-model"]
)
async def test_an_attach_its_caller_stopped_waiting_for_stops_its_sideband_before_it_frees_the_call(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch, later_on: str, first_answer: tuple[str, ...]
) -> None:
    store: Final = _SharedStore(_Clock())
    async with _running_calls(first_answer) as calls:
        first: Final = _worker(calls, store)
        later_worker: Final = first if later_on == "same-worker" else _worker(calls, store)
        await _cancelled_once(_attach(monkeypatch, attach_proxy, first), calls.stalled)
        stopped_once_freed: Final = tuple(calls.stopped)
        later: Final = await _attach(monkeypatch, attach_proxy, later_worker)

    assert later.status_code == 200, later.text
    assert (stopped_once_freed, len(calls.opened)) == (("rtc_abc",), 2)


class _AnswerLost:
    """A shared store whose first hold reaches it but whose answer never comes back."""

    def __init__(self, store: _SharedStore) -> None:
        self._store: Final = store
        self.lost: Final = asyncio.Event()

    async def hold(self, key: str, claimant: str, ttl_seconds: int, joined: bool) -> SidebandClaimHolder:
        held: Final = await self._store.hold(key, claimant, ttl_seconds, joined)
        if self.lost.is_set():
            return held
        self.lost.set()
        await asyncio.Event().wait()
        return held

    async def release(self, key: str, claimant: str) -> object:
        return await self._store.release(key, claimant)


@pytest.mark.parametrize("later_on", ["same-worker", "another-worker"])
async def test_an_attach_its_caller_stopped_waiting_for_while_it_claims_the_call_frees_the_call(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch, later_on: str
) -> None:
    store: Final = _SharedStore(_Clock())
    async with _running_calls() as calls:
        answer_lost: Final = _AnswerLost(store)
        first: Final = _worker(calls, answer_lost)
        later_worker: Final = first if later_on == "same-worker" else _worker(calls, store)
        await _cancelled_once(_attach(monkeypatch, attach_proxy, first), answer_lost.lost)
        async with asyncio.timeout(_STUCK_AFTER_SECONDS):
            later: Final = await _attach(monkeypatch, attach_proxy, later_worker)

    assert later.status_code == 200, later.text
    assert len(calls.opened) == 1


async def test_a_renewal_the_shared_store_takes_only_after_the_call_ended_leaves_the_call_free_to_attach(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    renewal_reaches_the_store: Final = asyncio.Event()
    async with _running_calls() as calls:
        attached: Final = await _attach(
            monkeypatch, attach_proxy, _worker(calls, store, sleep=clock.sleep, claim_wait=0.01)
        )
        await _settle()
        store.before_next_hold(renewal_reaches_the_store.wait)
        await clock.advance(SIDEBAND_CLAIM_RENEW_SECONDS)
        await asyncio.sleep(0.05)
        await calls.hang_up()
        renewal_reaches_the_store.set()
        await _settle()
        async with asyncio.timeout(_STUCK_AFTER_SECONDS):
            later: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))

    assert (attached.status_code, later.status_code) == (200, 200), later.text


async def test_a_claim_the_shared_store_takes_only_after_its_attach_gave_up_leaves_the_call_free_to_attach(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    store: Final = _SharedStore(_Clock())
    hold_reaches_the_store: Final = asyncio.Event()
    store.before_next_hold(hold_reaches_the_store.wait)
    async with _running_calls() as calls:
        refused: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store, claim_wait=0.01))
        hold_reaches_the_store.set()
        await _settle()
        async with asyncio.timeout(_STUCK_AFTER_SECONDS):
            retried: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))

    assert (refused.status_code, retried.status_code) == (503, 200), retried.text
    assert len(calls.opened) == 1


def _slow_to_stop_renewing(stopping: asyncio.Event, stops: asyncio.Event) -> Callable[[float], Awaitable[None]]:
    async def sleep(_seconds: float) -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            stopping.set()
            _ = await stops.wait()
            raise

    return sleep


async def test_an_attach_its_caller_stopped_waiting_for_after_its_sideband_joined_keeps_the_call_metered_once(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    store: Final = _SharedStore(_Clock())
    stopping: Final = asyncio.Event()
    stops: Final = asyncio.Event()
    async with _running_calls() as calls:
        attaching: Final = asyncio.create_task(
            _attach(monkeypatch, attach_proxy, _worker(calls, store, sleep=_slow_to_stop_renewing(stopping, stops)))
        )
        async with asyncio.timeout(_STUCK_AFTER_SECONDS):
            _ = await stopping.wait()
        _ = attaching.cancel()
        _ = await asyncio.wait({attaching})
        stops.set()
        await _settle()
        async with asyncio.timeout(_STUCK_AFTER_SECONDS):
            again: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store))

    assert attaching.cancelled()
    assert again.status_code == 409, again.text
    assert (len(calls.opened), calls.left) == (1, [])


async def test_every_claim_call_is_reported_under_the_realtime_call_claims_target(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    async with _running_calls() as calls:
        attached: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store, sleep=clock.sleep))
        await clock.advance(SIDEBAND_CLAIM_RENEW_SECONDS)
        await calls.hang_up()

    assert attached.status_code == 200, attached.text
    assert (store.operations, store.targets) == (4, {"realtime_call_claims"})


async def test_a_call_stops_renewing_its_claim_once_its_sideband_ends(
    attach_proxy: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock: Final = _Clock()
    store: Final = _SharedStore(clock)
    async with _running_calls() as calls:
        attached: Final = await _attach(monkeypatch, attach_proxy, _worker(calls, store, sleep=clock.sleep))
        await calls.hang_up()
        once_ended: Final = store.operations
        await clock.advance(SIDEBAND_CLAIM_TTL_SECONDS * 3)

    assert attached.status_code == 200, attached.text
    assert store.operations == once_ended


@pytest.mark.parametrize(
    ("path", "call_type"),
    [
        ("/v1/realtime/client_secrets", "acreate_realtime_client_secret"),
        ("/v1/realtime/translations/client_secrets", "acreate_realtime_translation_client_secret"),
        ("/v1/realtime/transcription_sessions", "acreate_realtime_transcription_session"),
    ],
)
def test_a_malformed_realtime_session_request_logs_the_realtime_call_type(
    admin_proxy_client: TestClient,
    failed_spend_row: Callable[[], tuple[str, str]],
    path: str,
    call_type: str,
) -> None:
    response: Final = admin_proxy_client.post(path, json={"model": 123})

    assert response.status_code == 400, response.text
    assert failed_spend_row() == ("failure", call_type)


@pytest.mark.parametrize(
    ("path", "session_type", "call_type"),
    [
        ("/v1/realtime/calls", "realtime", "arealtime_calls"),
        ("/v1/realtime/translations/calls", "translation", "arealtime_translation_calls"),
    ],
)
def test_a_rejected_realtime_call_logs_the_realtime_call_type(
    failed_spend_row: Callable[[], tuple[str, str]],
    proxy_app: FastAPI,
    path: str,
    session_type: str,
    call_type: str,
) -> None:
    token: Final = encrypt_value_helper(
        _encode_realtime_token_payload(
            ephemeral_key="fake_upstream_epk",
            model_id="tts-1",
            user_id=None,
            team_id=None,
            expires_at=int(time.time()) + 3600,
            session_type=session_type,
        )
    )

    response: Final = TestClient(proxy_app, raise_server_exceptions=False).post(
        path,
        headers={"Authorization": f"Bearer {token}"},
        content=b"v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\ns=-\r\n",
    )

    assert response.status_code == 400, response.text
    assert failed_spend_row() == ("failure", call_type)


@pytest.mark.parametrize("path", ["/v1/realtime/calls/rtc_first/attach", "/realtime/calls/rtc_second/attach"])
def test_an_attach_its_key_is_refused_for_logs_the_realtime_call_type_whatever_call_id_it_names(
    failed_spend_row: Callable[[], tuple[str, str]], proxy_app: FastAPI, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    from litellm.proxy.auth.auth_exception_handler import UserAPIKeyAuthExceptionHandler
    from litellm.proxy.auth.auth_utils import get_request_route

    async def refused(request: Request) -> UserAPIKeyAuth:
        return await UserAPIKeyAuthExceptionHandler.handle_authentication_error(
            HTTPException(status_code=401, detail="Invalid API key"),
            request,
            {"model": "tts-1"},
            get_request_route(request=request),
            None,
            "<API_KEY>",
        )

    monkeypatch.setitem(proxy_app.dependency_overrides, user_api_key_auth, refused)

    response: Final = TestClient(proxy_app, raise_server_exceptions=False).post(path, json={"model": "tts-1"})

    assert response.status_code == 401, response.text
    assert failed_spend_row() == ("failure", "arealtime_calls")
