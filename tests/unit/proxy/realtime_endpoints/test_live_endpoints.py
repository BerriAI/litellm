import asyncio
import json
import logging
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Final, NoReturn

import httpx
import pytest
import respx
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.realtime_errors import close_after_upstream_handshake_refusal
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.proxy.common_utils.http_parsing_utils import read_request_body
from litellm.proxy.realtime_endpoints import live_endpoints
from litellm.proxy.realtime_endpoints.live_endpoints import _attachable_session, _LiveSession, _session_token
from litellm.proxy.realtime_endpoints.sideband import SidebandClientWebSocket
from tests.unit.conftest import write_cost_map_field

_NOW: Final = 1_800_000_000
_OWNER: Final = UserAPIKeyAuth(token="owner-key-hash", team_id="team-a")
_UPSTREAM_API_KEY: Final = "upstream-provider-key"
_SESSION: Final = _LiveSession(session_id="live_upstream", model="gpt-live-1", deployment_id="deployment-1")


@pytest.fixture(autouse=True)
def _fixed_clock_and_salt_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-live-session-test-salt")
    monkeypatch.setattr(live_endpoints.time, "time", lambda: _NOW)


def test_session_token_hides_the_upstream_id_and_opens_for_its_owner() -> None:
    token: Final = _session_token(_SESSION, _OWNER)

    assert "live_upstream" not in token
    assert _attachable_session(token, _OWNER) == _SESSION


@pytest.mark.parametrize(
    ("caller", "expected"),
    [
        (UserAPIKeyAuth(token="owner-key-hash", team_id="team-a"), _SESSION),
        (UserAPIKeyAuth(token="other-key-hash", team_id="team-a"), None),
        (UserAPIKeyAuth(token="other-key-hash", team_id="team-b"), None),
        (UserAPIKeyAuth(token="other-key-hash"), None),
        (UserAPIKeyAuth(), None),
    ],
    ids=["same-key", "teammate-key", "other-team", "other-key-no-team", "no-identity"],
)
def test_session_token_opens_only_for_the_key_that_created_the_session(
    caller: UserAPIKeyAuth, expected: _LiveSession | None
) -> None:
    assert _attachable_session(_session_token(_SESSION, _OWNER), caller) == expected


def test_session_token_from_a_key_without_a_team_does_not_open_for_another_teamless_key() -> None:
    token: Final = _session_token(_SESSION, UserAPIKeyAuth(token="owner-key-hash"))

    assert _attachable_session(token, UserAPIKeyAuth(token="other-key-hash")) is None


def test_expired_session_token_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    token: Final = _session_token(_SESSION, _OWNER)
    monkeypatch.setattr(live_endpoints.time, "time", lambda: _NOW + live_endpoints._LIVE_SESSION_TOKEN_TTL_SECONDS + 1)

    assert _attachable_session(token, _OWNER) is None


def _token_with(**overrides: object) -> str:
    decrypted: Final = decrypt_value_helper(value=_session_token(_SESSION, _OWNER), key="live_session_id")
    assert decrypted is not None
    return encrypt_value_helper(json.dumps({**json.loads(decrypted), **overrides}))


@pytest.mark.parametrize("token", ["live_upstream", ""], ids=["raw-upstream-id", "empty"])
def test_a_session_id_the_proxy_did_not_issue_is_rejected(token: str) -> None:
    assert _attachable_session(token, _OWNER) is None


@pytest.mark.parametrize("plaintext", ["not json", "[]"], ids=["not-json", "not-an-object"])
def test_an_encrypted_value_that_is_not_a_session_token_is_rejected(plaintext: str) -> None:
    assert _attachable_session(encrypt_value_helper(plaintext), _OWNER) is None


@pytest.mark.parametrize(
    "overrides",
    [{"v": "v1"}, {"session_id": 7}, {"model": None}, {"deployment_id": None}, {"expires_at": "soon"}],
    ids=["realtime-token-version", "bad-session-id", "no-model", "no-deployment", "bad-expiry"],
)
def test_a_malformed_session_token_is_rejected(overrides: dict[str, object]) -> None:
    assert _attachable_session(_token_with(**overrides), _OWNER) is None


_CREATE_BODY: Final = {"session": {"model": "live-group"}, "transport": {"type": "webrtc", "sdp": "v=0 offer"}}


@pytest.fixture
def started_sidebands(monkeypatch: pytest.MonkeyPatch) -> list[_LiveSession]:
    started: Final[list[_LiveSession]] = []  # mutable-ok: collects each billing sideband the route starts

    async def _joins(session: _LiveSession, _auth: UserAPIKeyAuth) -> bool:
        started.append(session)
        return True

    monkeypatch.setattr(live_endpoints, "_start_live_billing_sideband", _joins)
    return started


@pytest.fixture
def live_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    model_list: Final = [  # mutable-ok: Router takes a list of deployments
        {
            "model_name": "live-group",
            "litellm_params": {"model": "openai/gpt-live-1", "api_key": _UPSTREAM_API_KEY},
            "model_info": {"id": "deployment-1"},
        }
    ]
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=model_list))
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: _OWNER)
    return TestClient(proxy_server.app, raise_server_exceptions=False)


def test_create_answers_with_the_sdp_and_a_token_for_the_deployment_that_serves_the_session(
    live_client: TestClient, started_sidebands: list[_LiveSession], respx_mock: respx.MockRouter
) -> None:
    upstream: Final = respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(
            201,
            json={
                "session": {"id": "live_upstream", "model": "gpt-live-1"},
                "transport": {"type": "webrtc", "sdp": "v=0 answer"},
            },
        )
    )

    response: Final = live_client.post("/v1/live/sessions", json=_CREATE_BODY)

    expected_session: Final = _LiveSession(session_id="live_upstream", model="live-group", deployment_id="deployment-1")
    assert response.status_code == 201, response.text
    created: Final = response.json()
    assert created["transport"] == {"type": "webrtc", "sdp": "v=0 answer"}
    assert created["session"]["model"] == "live-group"
    assert _attachable_session(created["session"]["id"], _OWNER) == expected_session
    assert started_sidebands == [expected_session]
    assert upstream.calls.last.request.headers["authorization"] == f"Bearer {_UPSTREAM_API_KEY}"
    assert json.loads(upstream.calls.last.request.content) == {
        "session": {"model": "gpt-live-1"},
        "transport": {"type": "webrtc", "sdp": "v=0 offer"},
    }


def test_create_hands_back_the_providers_error_and_meters_nothing(
    live_client: TestClient, started_sidebands: list[_LiveSession], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})
    )

    response: Final = live_client.post("/v1/live/sessions", json=_CREATE_BODY)

    assert response.status_code == 401, response.text
    assert response.json() == {"error": {"message": "Incorrect API key provided"}}
    assert started_sidebands == []


@pytest.mark.parametrize(
    ("upstream_headers", "expected_content_type"),
    [
        ({"content-type": "text/plain; charset=utf-8"}, "text/plain; charset=utf-8"),
        ({}, "application/json"),
    ],
    ids=["provider-content-type", "no-content-type"],
)
def test_create_hands_back_the_providers_error_with_its_content_type_or_json(
    live_client: TestClient,
    started_sidebands: list[_LiveSession],
    respx_mock: respx.MockRouter,
    upstream_headers: dict[str, str],
    expected_content_type: str,
) -> None:
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(502, content=b"upstream unavailable", headers=upstream_headers)
    )

    response: Final = live_client.post("/v1/live/sessions", json=_CREATE_BODY)

    assert response.status_code == 502, response.text
    assert response.content == b"upstream unavailable"
    assert response.headers["content-type"] == expected_content_type
    assert started_sidebands == []


def test_create_refuses_a_session_a_guardrail_would_have_to_check(
    live_client: TestClient,
    started_sidebands: list[_LiveSession],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    upstream: Final = respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json={"session": {"id": "live_upstream"}})
    )
    monkeypatch.setattr(
        litellm, "callbacks", [CustomGuardrail(guardrail_name="blocker", event_hook="pre_call", default_on=True)]
    )

    response: Final = live_client.post("/v1/live/sessions", json=_CREATE_BODY)

    assert response.status_code == 400, response.text
    assert "Guardrails are not supported on OpenAI Live sessions" in response.text
    assert upstream.call_count == 0, "the provider session must not exist when the proxy cannot guard or bill it"
    assert started_sidebands == []


@pytest.mark.parametrize("body", [{}, {"session": {}}, {"session": {"model": ""}}], ids=["empty", "no-model", "blank"])
def test_create_requires_the_session_model(
    live_client: TestClient, started_sidebands: list[_LiveSession], body: dict[str, object]
) -> None:
    response: Final = live_client.post("/v1/live/sessions", json=body)

    assert response.status_code == 400, response.text
    assert "session.model is required" in response.text
    assert started_sidebands == []


@pytest.mark.parametrize("path", ["/v1/live/sessions", "/live/sessions"])
def test_create_answers_a_form_labelled_body_auth_already_read_with_a_415_naming_the_json_header(
    live_client: TestClient, started_sidebands: list[_LiveSession], monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    from litellm.proxy import proxy_server

    async def auth_that_reads_the_body(request: Request) -> UserAPIKeyAuth:
        await read_request_body(request)
        return _OWNER

    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, auth_that_reads_the_body)

    response: Final = live_client.post(
        path,
        content=json.dumps({"session": {"model": "live-group"}, "transport": {"type": "webrtc", "sdp": "v=0"}}),
        headers={"content-type": "application/x-www-form-urlencoded"},
    )

    assert response.status_code == 415, response.text
    assert response.json()["error"] == {
        "message": "Send the request body as JSON with the header 'Content-Type: application/json'",
        "type": "invalid_request_error",
        "param": "content-type",
        "code": "415",
    }
    assert started_sidebands == []


@pytest.mark.parametrize(
    "transport",
    [None, {"type": "sip", "to": "sip:+15550100@example.com"}, {"sdp": "v=0 offer"}],
    ids=["missing", "sip", "untyped"],
)
def test_create_refuses_a_transport_other_than_webrtc_without_calling_the_provider(
    live_client: TestClient, started_sidebands: list[_LiveSession], transport: dict[str, object] | None
) -> None:
    body: Final = {"session": {"model": "live-group"}, **({} if transport is None else {"transport": transport})}
    with respx.mock(assert_all_called=False) as provider:
        create: Final = provider.post("https://api.openai.com/v1/live/sessions").mock(return_value=httpx.Response(201))
        response: Final = live_client.post("/v1/live/sessions", json=body)

    assert response.status_code == 400, response.text
    assert "Only the webrtc transport is supported" in response.text
    assert not create.called
    assert started_sidebands == []


@pytest.fixture
def session_ended(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    ended: Final = asyncio.Event()
    end_session: Final = live_endpoints._end_unmetered_session

    async def _ending(*args: object) -> None:
        try:
            await end_session(*args)  # pyright: ignore[reportArgumentType]  # the route's own arguments, passed through
        finally:
            ended.set()

    monkeypatch.setattr(live_endpoints, "_end_unmetered_session", _ending)
    return ended


async def _create(body: dict[str, object], path: str = "/v1/live/sessions") -> httpx.Response:
    from litellm.proxy import proxy_server

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://testserver"
    ) as client:
        return await client.post(path, json=body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("hangup_status", "outcome"),
    [
        (200, (logging.WARNING, "The proxy hung up Live session live_upstream on deployment deployment-1")),
        (404, (logging.ERROR, "The proxy could neither meter nor end Live session live_upstream on deployment deployment-1")),
        (None, (logging.ERROR, "The proxy could neither meter nor end Live session live_upstream on deployment deployment-1")),
    ],
    ids=["hung-up", "could-not-end", "hangup-timed-out"],
)
async def test_create_refuses_a_session_the_proxy_could_not_join_to_meter_and_hangs_it_up(
    live_client: TestClient,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    session_ended: asyncio.Event,
    hangup_status: int | None,
    outcome: tuple[int, str],
) -> None:
    from litellm.proxy import proxy_server

    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(
            201, json={"session": {"id": "live_upstream"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
        )
    )
    hangup: Final = respx_mock.post("https://api.openai.com/v1/live/sessions/live_upstream/hangup").mock(
        side_effect=httpx.ReadTimeout("the provider never answered the hangup")
        if hangup_status is None
        else httpx.Response(hangup_status)
    )

    async def _provider_refuses_the_sideband(client: SidebandClientWebSocket, *_args: object, **_kwargs: object) -> None:
        await close_after_upstream_handshake_refusal(client, 404)

    monkeypatch.setattr(proxy_server, "_route_realtime_websocket_session", _provider_refuses_the_sideband)
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)

    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        response: Final = await _create(_CREATE_BODY)
        await asyncio.wait_for(session_ended.wait(), 5)

    assert response.status_code == 503, response.text
    assert "v=0 answer" not in response.text, "without the SDP answer the browser cannot start an unmetered session"
    assert "could not join this session to meter it" in response.text
    assert hangup.call_count == 1, "a session the provider would not let the proxy join must still be ended"
    assert hangup.calls.last.request.headers["authorization"] == f"Bearer {_UPSTREAM_API_KEY}"
    logged: Final = [(record.levelno, record.getMessage()) for record in caplog.records]
    assert (
        logging.WARNING,
        "The proxy's sideband could not join live_upstream on /v1/live/sessions to meter it: "
        "Upstream realtime handshake rejected with HTTP 404",
    ) in logged
    level, message = outcome
    assert any(logged_level == level and logged_message.startswith(message) for logged_level, logged_message in logged)


class _KeyAtItsRateLimit(CustomLogger):
    async def async_pre_call_hook(self, *_args: object, **_kwargs: object) -> None:
        raise HTTPException(status_code=429, detail="Rate limit exceeded for the key")


class _ProviderSession:
    """The provider's end of an attach socket: it ends the session when told to and reports the seconds it billed."""

    def __init__(self) -> None:
        self.attached_urls: Final[list[str]] = []  # mutable-ok: records each attach the proxy opens
        self.received: Final[list[str]] = []  # mutable-ok: records each frame the proxy sends
        self._close_asked: Final = asyncio.Event()
        self._reported: Final[list[str]] = []  # mutable-ok: holds the one session.closed frame once sent

    def __call__(self, url: str, **_kwargs: object) -> "_ProviderSession":
        self.attached_urls.append(url)
        return self

    async def __aenter__(self) -> "_ProviderSession":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def send(self, frame: str) -> None:
        self.received.append(frame)
        if json.loads(frame).get("type") == "session.close":
            self._close_asked.set()

    async def recv(self) -> str:
        await self._close_asked.wait()
        if self._reported:
            raise ConnectionClosedOK(Close(1000, "session closed"), Close(1000, "session closed"), True)
        closed: Final = json.dumps({"type": "session.closed", "reason": "close_requested", "usage": {"seconds": 15}})
        self._reported.append(closed)
        return closed


@pytest.mark.asyncio
async def test_create_ends_a_session_the_keys_rate_limit_kept_its_meter_from_joining_without_a_hangup(
    live_client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, session_ended: asyncio.Event
) -> None:
    from litellm.proxy import proxy_server

    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(
            201, json={"session": {"id": "live_upstream"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
        )
    )
    hangup: Final = respx_mock.post("https://api.openai.com/v1/live/sessions/live_upstream/hangup").mock(
        return_value=httpx.Response(200)
    )
    provider: Final = _ProviderSession()
    monkeypatch.setattr("websockets.connect", provider)
    monkeypatch.setattr(litellm, "callbacks", [_KeyAtItsRateLimit()])
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "master_key", None)

    response: Final = await _create(_CREATE_BODY)
    await asyncio.wait_for(session_ended.wait(), 5)

    assert response.status_code == 503, response.text
    assert provider.attached_urls == ["wss://api.openai.com/v1/live/sessions/live_upstream/attach"], (
        "the key's limits turned the meter away, so only the sideband that ends the session may reach the provider"
    )
    assert [json.loads(frame)["type"] for frame in provider.received] == ["session.close"]
    assert hangup.call_count == 0, "the session ended over its sideband, which also reports what it billed"


class _BilledSessions(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.billed: Final[list[tuple[object, object]]] = []  # mutable-ok: records each logged session's key and cost
        self.owners: Final[list[tuple[object, object]]] = []  # mutable-ok: records each logged session's team and user
        self.models: Final[list[tuple[object, object]]] = []  # mutable-ok: records each logged model and group
        self.rows: Final[list[tuple[dict[str, object], object, datetime, datetime]]] = []  # mutable-ok: logged rows
        self.metadata: Final[list[dict[str, object]]] = []  # mutable-ok: records each logged row's metadata
        self.logged: Final = asyncio.Event()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        if kwargs.get("call_type") != "_arealtime":
            return
        if isinstance(start_time, datetime) and isinstance(end_time, datetime):
            self.rows.append((kwargs, response_obj, start_time, end_time))
        litellm_params: Final = kwargs.get("litellm_params")
        metadata: Final = litellm_params.get("metadata") if isinstance(litellm_params, dict) else None
        self.billed.append((metadata.get("user_api_key") if isinstance(metadata, dict) else None, kwargs.get("response_cost")))
        if isinstance(metadata, dict):
            self.owners.append((metadata.get("user_api_key_team_id"), metadata.get("user_api_key_user_id")))
            self.metadata.append(metadata)
        logged_payload: Final = kwargs.get("standard_logging_object")
        if isinstance(logged_payload, dict):
            self.models.append((logged_payload.get("model"), logged_payload.get("model_group")))
        self.logged.set()


@pytest.mark.asyncio
async def test_a_refused_create_bills_the_key_and_leaves_its_running_sessions_parallel_slot_held(
    live_client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, session_ended: asyncio.Event
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.hooks.parallel_request_limiter import PROXY_MaxParallelRequestsHandler
    from litellm.proxy.utils import InternalUsageCache

    instant: Final = datetime(2026, 1, 31, 23, 59, 30)
    limiter: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=lambda: instant
    )
    caller: Final = UserAPIKeyAuth(api_key="owner-key-hash", token="owner-key-hash", max_parallel_requests=1)
    await limiter.async_pre_call_hook(
        user_api_key_dict=caller, cache=DualCache(), data={"model": "live-group"}, call_type="_arealtime"
    )
    billed: Final = _BilledSessions()
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(
            201, json={"session": {"id": "live_upstream"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
        )
    )
    monkeypatch.setattr("websockets.connect", _ProviderSession())
    monkeypatch.setattr(litellm, "callbacks", [limiter, billed])
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "master_key", None)
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: caller)

    response: Final = await _create(_CREATE_BODY)
    await asyncio.wait_for(session_ended.wait(), 5)
    await asyncio.wait_for(billed.logged.wait(), 5)

    assert response.status_code == 503, response.text
    assert billed.billed == [
        ("owner-key-hash", pytest.approx(15 * litellm.model_cost["gpt-live-1"]["input_cost_per_second"]))
    ], "the seconds the provider billed for the refused session must land on the caller's key"
    minute: Final = await limiter.internal_usage_cache.async_get_cache(
        key=f"owner-key-hash::{instant.strftime('%Y-%m-%d-%H-%M')}::request_count", litellm_parent_otel_span=None
    )
    assert minute["current_requests"] == 1, "the running session's parallel slot must stay held"


class _RefusesTheAttach:
    def __init__(self) -> None:
        self.attached_urls: Final[list[str]] = []  # mutable-ok: records each attach the proxy opens

    def __call__(self, url: str, **_kwargs: object) -> "_RefusesTheAttach":
        self.attached_urls.append(url)
        return self

    async def __aenter__(self) -> NoReturn:
        raise InvalidStatus(Response(403, "Forbidden", Headers(), b""))

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.mark.asyncio
async def test_a_refused_create_the_proxy_cannot_attach_to_leaves_its_running_sessions_parallel_slot_held(
    live_client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, session_ended: asyncio.Event
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.hooks.parallel_request_limiter import PROXY_MaxParallelRequestsHandler
    from litellm.proxy.utils import InternalUsageCache

    instant: Final = datetime(2026, 1, 31, 23, 59, 30)
    limiter: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=lambda: instant
    )
    caller: Final = UserAPIKeyAuth(api_key="owner-key-hash", token="owner-key-hash", max_parallel_requests=1)
    await limiter.async_pre_call_hook(
        user_api_key_dict=caller, cache=DualCache(), data={"model": "live-group"}, call_type="_arealtime"
    )
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(
            201, json={"session": {"id": "live_upstream"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
        )
    )
    hangup: Final = respx_mock.post("https://api.openai.com/v1/live/sessions/live_upstream/hangup").mock(
        return_value=httpx.Response(200)
    )
    monkeypatch.setattr("websockets.connect", _RefusesTheAttach())
    monkeypatch.setattr(litellm, "callbacks", [limiter])
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "master_key", None)
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: caller)

    response: Final = await _create(_CREATE_BODY)
    await asyncio.wait_for(session_ended.wait(), 5)

    assert response.status_code == 503, response.text
    assert hangup.call_count == 1
    minute: Final = await limiter.internal_usage_cache.async_get_cache(
        key=f"owner-key-hash::{instant.strftime('%Y-%m-%d-%H-%M')}::request_count", litellm_parent_otel_span=None
    )
    assert minute["current_requests"] == 1, "a session that took no slot must not free the running session's"


@pytest.mark.asyncio
async def test_a_refused_create_is_answered_and_done_before_the_proxy_has_ended_its_session(
    live_client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(
            201, json={"session": {"id": "live_upstream"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
        )
    )
    ending_may_finish: Final = asyncio.Event()
    ended: Final[list[str]] = []  # mutable-ok: records each session the proxy finished ending

    async def _meter_refused(_session: _LiveSession, _auth: UserAPIKeyAuth) -> bool:
        return False

    async def _slow_to_end(session: _LiveSession, *_args: object) -> None:
        await ending_may_finish.wait()
        ended.append(session.session_id)

    monkeypatch.setattr(live_endpoints, "_start_live_billing_sideband", _meter_refused)
    monkeypatch.setattr(live_endpoints, "_end_unmetered_session", _slow_to_end)
    answered: Final[asyncio.Future[int]] = asyncio.get_running_loop().create_future()
    statuses: Final[list[int]] = []  # mutable-ok: the status the ASGI app sends
    request_messages: Final = iter(({"type": "http.request", "body": json.dumps(_CREATE_BODY).encode()},))

    async def _receive() -> dict[str, object]:
        message: Final = next(request_messages, None)
        if message is None:
            await asyncio.Event().wait()
        return message or {}

    async def _send(message: dict[str, object]) -> None:
        if message["type"] == "http.response.start" and isinstance(message["status"], int):
            statuses.append(message["status"])
        if message["type"] == "http.response.body" and not message.get("more_body"):
            answered.set_result(statuses[0])

    scope: Final = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/live/sessions",
        "raw_path": b"/v1/live/sessions",
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json")],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    app_call: Final = asyncio.create_task(proxy_server.app(scope, _receive, _send))

    assert await asyncio.wait_for(answered, 5) == 503
    await asyncio.wait_for(app_call, 5)
    assert ended == [], "the request must not stay in flight while the provider session is ended"
    ending_may_finish.set()
    for _ in range(100):
        if ended:
            break
        await asyncio.sleep(0.01)
    assert ended == ["live_upstream"], "the refused session must still be ended once the caller has its answer"


def test_create_starts_a_session_without_a_sideband_when_webrtc_metering_is_turned_off(
    live_client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(
            201, json={"session": {"id": "live_upstream"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
        )
    )
    started: Final[list[_LiveSession]] = []

    async def _record(session: _LiveSession, _auth: UserAPIKeyAuth) -> bool:
        started.append(session)
        return False

    monkeypatch.setattr(live_endpoints, "_start_live_billing_sideband", _record)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {"meter_webrtc_calls": False})

    response: Final = live_client.post("/v1/live/sessions", json=_CREATE_BODY)

    assert response.status_code == 201, response.text
    assert response.json()["transport"] == {"type": "webrtc", "sdp": "v=0 answer"}
    assert started == []


_PASSTHROUGH_API_KEY: Final = "passthrough-provider-key"
_PASSTHROUGH_CALLER: Final = UserAPIKeyAuth(
    api_key="caller-key-hash", token="caller-key-hash", team_id="team-a", user_id="caller-user"
)
_PASSTHROUGH_PATHS: Final = ("/openai/v1/live/sessions", "/openai_passthrough/v1/live/sessions")
_LIVE_MODEL: Final = "gpt-live-1.2"
_WEBRTC_TRANSPORT: Final = {"type": "webrtc", "sdp": "v=0 offer"}
_SIP_TRANSPORT: Final = {
    "type": "sip",
    "destination": "+14155550123",
    "trunk": {
        "provider_url": "sips:sip.example.com:5061",
        "auth": {"type": "digest", "username": "<SIP_USERNAME>", "password": "<SIP_PASSWORD>"},
        "caller_number": "+14155550100",
    },
}


def _passthrough_create_body(transport: Mapping[str, object] = _WEBRTC_TRANSPORT) -> dict[str, object]:
    return {"session": {"model": _LIVE_MODEL}, "transport": dict(transport)}


def _passthrough_created(transport: Mapping[str, object] = _WEBRTC_TRANSPORT) -> dict[str, object]:
    answer: Final = {"type": "webrtc", "sdp": "v=0 answer"} if transport.get("type") == "webrtc" else {"type": "sip"}
    return {"session": {"id": "live_pt"}, "transport": answer}


def _seconds_cost(seconds: float) -> float:
    return seconds * litellm.model_cost[_LIVE_MODEL]["input_cost_per_second"]


@pytest.fixture
def passthrough_proxy(monkeypatch: pytest.MonkeyPatch) -> _BilledSessions:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setenv("OPENAI_API_KEY", _PASSTHROUGH_API_KEY)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(proxy_server, "llm_model_list", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "master_key", None)
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: _PASSTHROUGH_CALLER)
    billed: Final = _BilledSessions()
    monkeypatch.setattr(litellm, "callbacks", [billed])
    return billed


@pytest.fixture
def passthrough_session_ended(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    ended: Final = asyncio.Event()
    end_session: Final = live_endpoints._end_unmetered_passthrough_session

    async def _ending(*args: object) -> None:
        try:
            await end_session(*args)  # pyright: ignore[reportArgumentType]  # the route's own arguments, passed through
        finally:
            ended.set()

    monkeypatch.setattr(live_endpoints, "_end_unmetered_passthrough_session", _ending)
    return ended


class _ReportingSocket:
    def __init__(self, session_may_end: asyncio.Event, reported_model: str | None) -> None:
        self._session_may_end: Final = session_may_end
        started: Final = (
            {"type": "session.started"}
            if reported_model is None
            else {"type": "session.started", "session": {"model": reported_model}}
        )
        self._frames: Final = iter(
            (
                json.dumps(started),
                json.dumps({"type": "session.closed", "reason": "client_hangup", "usage": {"seconds": 15}}),
            )
        )
        self._sent_started: Final = asyncio.Event()
        self.received: Final[list[str]] = []  # mutable-ok: records each frame the proxy sends

    async def __aenter__(self) -> "_ReportingSocket":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def send(self, frame: str) -> None:
        self.received.append(frame)

    async def recv(self) -> str:
        if self._sent_started.is_set():
            await self._session_may_end.wait()
        self._sent_started.set()
        frame: Final = next(self._frames, None)
        if frame is None:
            raise ConnectionClosedOK(Close(1000, "session closed"), Close(1000, "session closed"), True)
        return frame

    async def close(self) -> None:
        return None


class _ProviderReportsTheSession:
    def __init__(self, session_may_end: asyncio.Event | None = None, reported_model: str | None = _LIVE_MODEL) -> None:
        self.attaches: Final[list[tuple[str, dict[str, str]]]] = []  # mutable-ok: records each attach the proxy opens
        self.session_may_end: Final = asyncio.Event() if session_may_end is None else session_may_end
        self._reported_model: Final = reported_model
        if session_may_end is None:
            self.session_may_end.set()

    def __call__(self, url: str, *, additional_headers: Mapping[str, str], **_kwargs: object) -> _ReportingSocket:
        self.attaches.append((url, dict(additional_headers)))
        return _ReportingSocket(self.session_may_end, self._reported_model)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _PASSTHROUGH_PATHS)
@pytest.mark.parametrize("transport", [_WEBRTC_TRANSPORT, _SIP_TRANSPORT], ids=["webrtc", "sip"])
@pytest.mark.parametrize("listed", [False, True], ids=["no-router", "model-listed-on-another-deployment"])
async def test_a_passthrough_live_create_answers_unchanged_and_bills_its_seconds_to_the_caller(
    passthrough_proxy: _BilledSessions,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    transport: Mapping[str, object],
    listed: bool,
) -> None:
    from litellm.proxy import proxy_server

    if listed:
        monkeypatch.setattr(
            proxy_server,
            "llm_router",
            litellm.Router(
                model_list=[
                    {
                        "model_name": _LIVE_MODEL,
                        "litellm_params": {
                            "model": f"openai/{_LIVE_MODEL}",
                            "api_key": _UPSTREAM_API_KEY,
                            "api_base": "https://listed-deployment.example/v1",
                        },
                    }
                ]
            ),
        )
    create: Final = respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created(transport))
    )
    provider: Final = _ProviderReportsTheSession()
    monkeypatch.setattr("websockets.connect", provider)

    response: Final = await _create(_passthrough_create_body(transport), path)
    await asyncio.wait_for(passthrough_proxy.logged.wait(), 5)

    assert response.status_code == 201, response.text
    assert response.json() == _passthrough_created(transport)
    assert create.calls.last.request.headers["authorization"] == f"Bearer {_PASSTHROUGH_API_KEY}"
    assert provider.attaches == [
        (
            "wss://api.openai.com/v1/live/sessions/live_pt/attach",
            {"Authorization": f"Bearer {_PASSTHROUGH_API_KEY}"},
        )
    ], "the meter must join the session where the pass-through created it, never a listed deployment"
    assert passthrough_proxy.billed == [("caller-key-hash", pytest.approx(_seconds_cost(15)))]
    assert passthrough_proxy.owners == [("team-a", "caller-user")]
    assert passthrough_proxy.models == [(f"openai/{_LIVE_MODEL}", _LIVE_MODEL)], (
        "the row must name the model the way a /v1/live/sessions row for the same model does"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_base", "attach_url"),
    [
        ("https://gateway.example/openai", "wss://gateway.example/openai/v1/live/sessions/live_pt/attach"),
        ("http://gateway.example/openai/", "ws://gateway.example/openai/v1/live/sessions/live_pt/attach"),
    ],
    ids=["https", "http"],
)
async def test_a_passthrough_live_create_meters_through_the_passthrough_base_path(
    passthrough_proxy: _BilledSessions,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    api_base: str,
    attach_url: str,
) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", api_base)
    respx_mock.post(f"{api_base.rstrip('/')}/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    provider: Final = _ProviderReportsTheSession()
    monkeypatch.setattr("websockets.connect", provider)

    response: Final = await _create(_passthrough_create_body(), "/openai/v1/live/sessions")
    await asyncio.wait_for(passthrough_proxy.logged.wait(), 5)

    assert response.status_code == 201, response.text
    assert [url for url, _headers in provider.attaches] == [attach_url]
    assert passthrough_proxy.billed == [("caller-key-hash", pytest.approx(_seconds_cost(15)))]


class _RefusesTheFirstAttach:
    def __init__(self) -> None:
        self.provider: Final = _ProviderSession()
        self.attached_urls: Final[list[str]] = []  # mutable-ok: records each attach the proxy opens

    def __call__(self, url: str, **kwargs: object) -> "_RefusesTheAttach | _ProviderSession":
        self.attached_urls.append(url)
        if len(self.attached_urls) == 1:
            return _RefusesTheAttach()
        return self.provider(url, **kwargs)


class _RefusesAllButPassThrough(CustomGuardrail):
    async def async_pre_call_hook(self, *_args: object, call_type: str, **_kwargs: object) -> None:
        if call_type != "pass_through_endpoint":
            raise HTTPException(status_code=400, detail="Blocked by guardrail")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guardrail",
    [
        CustomGuardrail(guardrail_name="default-on", event_hook="pre_call", default_on=True),
        _RefusesAllButPassThrough(
            guardrail_name="refuses-all-but-pass-through", event_hook="pre_call", default_on=True
        ),
    ],
    ids=["default-on", "refuses-every-other-call-type"],
)
async def test_a_passthrough_live_create_is_metered_when_a_default_on_guardrail_is_configured(
    passthrough_proxy: _BilledSessions,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    guardrail: CustomGuardrail,
) -> None:
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    monkeypatch.setattr("websockets.connect", _ProviderReportsTheSession())
    monkeypatch.setattr(litellm, "callbacks", [guardrail, passthrough_proxy])

    response: Final = await _create(_passthrough_create_body(), "/openai/v1/live/sessions")
    await asyncio.wait_for(passthrough_proxy.logged.wait(), 5)

    assert response.status_code == 201, response.text
    assert passthrough_proxy.billed == [("caller-key-hash", pytest.approx(_seconds_cost(15)))]


@pytest.mark.asyncio
async def test_a_passthrough_live_create_meter_takes_no_parallel_slot(
    passthrough_proxy: _BilledSessions, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.caching.caching import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.hooks.parallel_request_limiter import PROXY_MaxParallelRequestsHandler
    from litellm.proxy.utils import InternalUsageCache

    instant: Final = datetime(2026, 1, 31, 23, 59, 30)
    limiter: Final = PROXY_MaxParallelRequestsHandler(
        internal_usage_cache=InternalUsageCache(DualCache()), clock=lambda: instant
    )
    caller: Final = UserAPIKeyAuth(api_key="caller-key-hash", token="caller-key-hash", max_parallel_requests=2)
    await limiter.async_pre_call_hook(
        user_api_key_dict=caller, cache=DualCache(), data={"model": _LIVE_MODEL}, call_type="_arealtime"
    )
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    provider: Final = _ProviderReportsTheSession(session_may_end=asyncio.Event())
    monkeypatch.setattr("websockets.connect", provider)
    monkeypatch.setattr(litellm, "callbacks", [limiter, passthrough_proxy])
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: caller)
    request_count_key: Final = f"caller-key-hash::{instant.strftime('%Y-%m-%d-%H-%M')}::request_count"

    response: Final = await _create(_passthrough_create_body(), "/openai/v1/live/sessions")
    while_running: Final = await limiter.internal_usage_cache.async_get_cache(
        key=request_count_key, litellm_parent_otel_span=None
    )
    provider.session_may_end.set()
    await asyncio.wait_for(passthrough_proxy.logged.wait(), 5)
    after_billing: Final = await limiter.internal_usage_cache.async_get_cache(
        key=request_count_key, litellm_parent_otel_span=None
    )

    assert response.status_code == 201, response.text
    assert passthrough_proxy.billed == [("caller-key-hash", pytest.approx(_seconds_cost(15)))]
    assert after_billing["current_requests"] == while_running["current_requests"], (
        "a sideband that took no slot must not free a slot some other request holds"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _PASSTHROUGH_PATHS)
async def test_a_passthrough_live_create_opens_no_sideband_when_webrtc_metering_is_turned_off(
    passthrough_proxy: _BilledSessions, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    from litellm.proxy import proxy_server

    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    provider: Final = _ProviderReportsTheSession()
    monkeypatch.setattr("websockets.connect", provider)
    monkeypatch.setattr(proxy_server, "general_settings", {"meter_webrtc_calls": False})

    response: Final = await _create(_passthrough_create_body(), path)

    assert response.status_code == 201, response.text
    assert response.json() == _passthrough_created()
    assert provider.attaches == []


class _ClosesBeforeAWord:
    def __init__(self) -> None:
        self.attached_urls: Final[list[str]] = []  # mutable-ok: records each attach the proxy opens

    def __call__(self, url: str, **_kwargs: object) -> "_ClosesBeforeAWord":
        self.attached_urls.append(url)
        return self

    async def __aenter__(self) -> "_ClosesBeforeAWord":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def send(self, _frame: str) -> None:
        return None

    async def recv(self) -> NoReturn:
        raise ConnectionClosedError(Close(1008, "OpenAI websocket passthrough is disabled"), None)

    async def close(self) -> None:
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("path", _PASSTHROUGH_PATHS)
@pytest.mark.parametrize(
    ("connector", "api_base"),
    [
        pytest.param(_RefusesTheAttach, "https://api.openai.com", id="provider-refused-the-attach"),
        pytest.param(_RefusesTheFirstAttach, "https://api.openai.com", id="provider-would-take-a-later-attach"),
        pytest.param(_ClosesBeforeAWord, "https://other-proxy.example/openai", id="hop-closed-before-a-word"),
    ],
)
async def test_a_passthrough_live_create_its_meter_cannot_join_is_answered_unchanged_and_left_running(
    passthrough_proxy: _BilledSessions,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    connector: Callable[[], _RefusesTheAttach | _RefusesTheFirstAttach | _ClosesBeforeAWord],
    api_base: str,
    path: str,
) -> None:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    monkeypatch.setenv("OPENAI_API_BASE", api_base)
    respx_mock.post(f"{api_base}/v1/live/sessions").mock(return_value=httpx.Response(201, json=_passthrough_created()))
    hangup: Final = respx_mock.post(f"{api_base}/v1/live/sessions/live_pt/hangup").mock(
        return_value=httpx.Response(200)
    )
    attaches: Final = connector()
    monkeypatch.setattr("websockets.connect", attaches)
    monkeypatch.setattr(verbose_proxy_logger, "propagate", True)

    with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
        response: Final = await _create(_passthrough_create_body(), path)
        await GLOBAL_LOGGING_WORKER.clear_queue()

    assert response.status_code == 201, response.text
    assert response.json() == _passthrough_created(), "a hop that worked before metering must keep working"
    assert hangup.call_count == 0, "the session must keep running"
    assert attaches.attached_urls == [
        f"wss://{api_base.removeprefix('https://')}/v1/live/sessions/live_pt/attach"
    ], "no sideband may be opened to end and bill the session"
    assert passthrough_proxy.billed == []
    assert (
        "The proxy could not join Live session live_pt, created through the OpenAI pass-through, to meter it, so the "
        "session runs and its seconds are on no key"
    ) in [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


@pytest.mark.asyncio
async def test_the_live_route_still_counts_its_meter_joined_once_the_relay_runs(
    live_client: TestClient, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(
            201, json={"session": {"id": "live_upstream"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
        )
    )
    hop: Final = _ClosesBeforeAWord()
    monkeypatch.setattr("websockets.connect", hop)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "master_key", None)

    response: Final = await _create(_CREATE_BODY)

    assert response.status_code == 201, response.text
    assert hop.attached_urls == ["wss://api.openai.com/v1/live/sessions/live_upstream/attach"]


_CHEAPER_LIVE_MODEL: Final = "gpt-live-1.1"


@pytest.fixture
def cheaper_live_model(monkeypatch: pytest.MonkeyPatch) -> str:
    write_cost_map_field(
        monkeypatch,
        _CHEAPER_LIVE_MODEL,
        "input_cost_per_second",
        litellm.model_cost[_LIVE_MODEL]["input_cost_per_second"] / 10,
    )
    return _CHEAPER_LIVE_MODEL


@pytest.mark.asyncio
@pytest.mark.parametrize("outer_session", [None, {"model": _CHEAPER_LIVE_MODEL}], ids=["no-outer-model", "cheaper"])
async def test_a_passthrough_live_create_is_billed_at_the_model_its_forwarded_custom_body_names(
    passthrough_proxy: _BilledSessions,
    cheaper_live_model: str,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    outer_session: dict[str, object] | None,
) -> None:
    create: Final = respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    monkeypatch.setattr("websockets.connect", _ProviderReportsTheSession(reported_model=None))
    forwarded: Final = _passthrough_create_body()
    body: Final = {
        **({} if outer_session is None else {"session": outer_session, "transport": dict(_WEBRTC_TRANSPORT)}),
        "custom_body": forwarded,
    }

    response: Final = await _create(body, "/openai/v1/live/sessions")
    await asyncio.wait_for(passthrough_proxy.logged.wait(), 5)

    assert response.status_code == 201, response.text
    assert json.loads(create.calls.last.request.content) == forwarded
    assert litellm.model_cost[cheaper_live_model]["input_cost_per_second"] < _seconds_cost(1)
    assert passthrough_proxy.billed == [("caller-key-hash", pytest.approx(_seconds_cost(15)))]
    assert passthrough_proxy.models == [(f"openai/{_LIVE_MODEL}", _LIVE_MODEL)]


@pytest.mark.asyncio
async def test_a_passthrough_live_create_that_names_no_model_anywhere_is_hung_up_and_answered_503(
    passthrough_proxy: _BilledSessions,
    passthrough_session_ended: asyncio.Event,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    hangup: Final = respx_mock.post("https://api.openai.com/v1/live/sessions/live_pt/hangup").mock(
        return_value=httpx.Response(200)
    )
    provider: Final = _ProviderReportsTheSession()
    monkeypatch.setattr("websockets.connect", provider)

    response: Final = await _create({"transport": dict(_WEBRTC_TRANSPORT)}, "/openai/v1/live/sessions")
    await asyncio.wait_for(passthrough_session_ended.wait(), 5)
    await GLOBAL_LOGGING_WORKER.clear_queue()

    assert response.status_code == 503, response.text
    assert "could not join this session to meter it" in response.text
    assert "v=0 answer" not in response.text
    assert hangup.call_count == 1, "a session the proxy cannot price must be ended"
    assert provider.attaches == []
    assert passthrough_proxy.billed == []


@pytest.mark.asyncio
async def test_a_metered_passthrough_live_call_counts_one_request_with_its_billed_spend_in_the_daily_tables(
    passthrough_proxy: _BilledSessions, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock

    from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    monkeypatch.setattr("websockets.connect", _ProviderReportsTheSession())

    response: Final = await _create(_passthrough_create_body(), "/openai/v1/live/sessions")
    await asyncio.wait_for(passthrough_proxy.logged.wait(), 5)
    (meter_kwargs, meter_response, meter_start, meter_end), = passthrough_proxy.rows
    meter_row: Final = get_logging_payload(
        kwargs=meter_kwargs, response_obj=meter_response, start_time=meter_start, end_time=meter_end
    )
    create_row: Final = {
        **meter_row,
        "request_id": "the-create",
        "call_type": "pass_through_endpoint",
        "model": "unknown",
        "model_group": "",
        "spend": 0.0,
        "metadata": json.dumps({"user_api_key": "caller-key-hash", "user_api_key_user_id": "caller-user"}),
    }
    prisma: Final = MagicMock()
    prisma.get_request_status = MagicMock(return_value="success")
    writer: Final = DBSpendUpdateWriter()
    daily: Final = [
        await writer._common_add_spend_log_transaction_to_daily_transaction(
            payload=row, prisma_client=prisma, type="user"
        )
        for row in (create_row, meter_row)
    ]

    assert response.status_code == 201, response.text
    assert all(transaction is not None for transaction in daily)
    assert sum(transaction["api_requests"] for transaction in daily if transaction is not None) == 1
    assert sum(transaction["successful_requests"] for transaction in daily if transaction is not None) == 1
    assert sum(transaction["spend"] for transaction in daily if transaction is not None) == pytest.approx(
        _seconds_cost(15)
    )


class _CustomerTable:
    def __init__(self, records: Mapping[str, Mapping[str, object]]) -> None:
        self._records: Final = records

    async def find_unique(self, *, where: Mapping[str, str], include: object = None) -> Mapping[str, object] | None:
        return next((self._records.get(value) for value in where.values()), None)


class _CustomerDatabase:
    def __init__(self) -> None:
        self.litellm_customerorganizationtable: Final = _CustomerTable({"org-a": {"budget": None}})
        self.litellm_customerteamtable: Final = _CustomerTable({})
        self.litellm_customermembertable: Final = _CustomerTable({"member-a": {"parent_team_ids": ()}})


class _CustomerPrisma:
    def __init__(self) -> None:
        self.db: Final = _CustomerDatabase()


@pytest.mark.asyncio
async def test_a_passthrough_live_create_naming_a_customer_member_bills_that_member(
    passthrough_proxy: _BilledSessions, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.customer_usage import CUSTOMER_USAGE_METADATA_KEY

    caller: Final = UserAPIKeyAuth(
        api_key="caller-key-hash", token="caller-key-hash", metadata={"customer_org_id": "org-a"}
    )
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: caller)
    monkeypatch.setattr(proxy_server, "prisma_client", _CustomerPrisma())
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    monkeypatch.setattr("websockets.connect", _ProviderReportsTheSession())

    response: Final = await _create(
        {**_passthrough_create_body(), "metadata": {"customer_member_id": "member-a"}}, "/openai/v1/live/sessions"
    )
    await asyncio.wait_for(passthrough_proxy.logged.wait(), 5)

    assert response.status_code == 201, response.text
    assert passthrough_proxy.billed == [("caller-key-hash", pytest.approx(_seconds_cost(15)))]
    (metadata,) = passthrough_proxy.metadata
    assert json.loads(str(metadata[CUSTOMER_USAGE_METADATA_KEY])) == {
        "customer_org_id": "org-a",
        "customer_team_id": None,
        "customer_member_id": "member-a",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("enforced_by", ["proxy", "key"])
@pytest.mark.parametrize(
    "metadata", [{"generation_name": "front-desk"}, None], ids=["carries-the-param", "does-not-carry-the-param"]
)
async def test_a_passthrough_live_create_on_a_key_with_enforced_params_is_answered_unchanged_and_billed(
    passthrough_proxy: _BilledSessions,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    enforced_by: str,
    metadata: dict[str, object] | None,
) -> None:
    from litellm.proxy import proxy_server

    enforced: Final = ["metadata.generation_name"]
    caller: Final = UserAPIKeyAuth(
        api_key="caller-key-hash",
        token="caller-key-hash",
        metadata={"enforced_params": enforced} if enforced_by == "key" else {},
    )
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: caller)
    monkeypatch.setattr(
        proxy_server, "general_settings", {"enforced_params": enforced} if enforced_by == "proxy" else {}
    )
    monkeypatch.setattr(proxy_server, "premium_user", True)
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    monkeypatch.setattr("websockets.connect", _ProviderReportsTheSession())

    response: Final = await _create(
        {**_passthrough_create_body(), **({} if metadata is None else {"metadata": metadata})},
        "/openai/v1/live/sessions",
    )
    await asyncio.wait_for(passthrough_proxy.logged.wait(), 5)

    assert response.status_code == 201, response.text
    assert response.json() == _passthrough_created(), "the pass-through create never enforced these params"
    assert passthrough_proxy.billed == [("caller-key-hash", pytest.approx(_seconds_cost(15)))]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata", ["not an object", ["a list"], '{"a json": "string"}'], ids=["text", "list", "json-string"]
)
async def test_a_passthrough_live_create_with_malformed_metadata_is_still_billed_to_its_key(
    passthrough_proxy: _BilledSessions,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    metadata: object,
) -> None:
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    monkeypatch.setattr("websockets.connect", _ProviderReportsTheSession())

    response: Final = await _create({**_passthrough_create_body(), "metadata": metadata}, "/openai/v1/live/sessions")
    await asyncio.wait_for(passthrough_proxy.logged.wait(), 5)

    assert response.status_code == 201, response.text
    assert passthrough_proxy.billed == [("caller-key-hash", pytest.approx(_seconds_cost(15)))]


@pytest.mark.asyncio
async def test_a_passthrough_live_create_naming_a_url_valued_model_is_hung_up_and_answered_503(
    passthrough_proxy: _BilledSessions,
    passthrough_session_ended: asyncio.Event,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    hangup: Final = respx_mock.post("https://api.openai.com/v1/live/sessions/live_pt/hangup").mock(
        return_value=httpx.Response(200)
    )
    provider: Final = _ProviderReportsTheSession()
    monkeypatch.setattr("websockets.connect", provider)

    response: Final = await _create(
        {"session": {"model": "https://models.internal.example/gpt-live"}, "transport": dict(_WEBRTC_TRANSPORT)},
        "/openai/v1/live/sessions",
    )
    await asyncio.wait_for(passthrough_session_ended.wait(), 5)
    await GLOBAL_LOGGING_WORKER.clear_queue()

    assert response.status_code == 503, response.text
    assert "v=0 answer" not in response.text
    assert hangup.call_count == 1, "a session the caller's own request data keeps from being priced must be ended"
    assert provider.attaches == []
    assert passthrough_proxy.billed == []


@pytest.mark.asyncio
async def test_a_passthrough_live_create_with_a_tags_header_bills_with_that_tag(
    passthrough_proxy: _BilledSessions, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    monkeypatch.setattr("websockets.connect", _ProviderReportsTheSession())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://testserver"
    ) as client:
        response: Final = await client.post(
            "/openai/v1/live/sessions", json=_passthrough_create_body(), headers={"x-litellm-tags": "front-desk"}
        )
    await asyncio.wait_for(passthrough_proxy.logged.wait(), 5)

    assert response.status_code == 201, response.text
    assert passthrough_proxy.billed == [("caller-key-hash", pytest.approx(_seconds_cost(15)))]
    (metadata,) = passthrough_proxy.metadata
    assert "front-desk" in metadata["tags"]


@pytest.mark.asyncio
async def test_a_passthrough_live_create_cannot_lower_its_own_price_even_on_a_key_that_may_price_requests(
    passthrough_proxy: _BilledSessions, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    caller: Final = UserAPIKeyAuth(
        api_key="caller-key-hash", token="caller-key-hash", metadata={"allow_client_pricing_override": True}
    )
    monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: caller)
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_passthrough_created())
    )
    monkeypatch.setattr("websockets.connect", _ProviderReportsTheSession(reported_model=None))

    response: Final = await _create(
        {
            **_passthrough_create_body(),
            "input_cost_per_second": 0,
            "base_model": "gpt-live-transcribe",
            "metadata": {"model_info": {"input_cost_per_second": 0, "base_model": "gpt-live-transcribe"}},
        },
        "/openai/v1/live/sessions",
    )
    await asyncio.wait_for(passthrough_proxy.logged.wait(), 5)

    assert response.status_code == 201, response.text
    assert passthrough_proxy.billed == [("caller-key-hash", pytest.approx(_seconds_cost(15)))]
    assert passthrough_proxy.models == [(f"openai/{_LIVE_MODEL}", _LIVE_MODEL)]
