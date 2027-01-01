import asyncio
import json
import logging
from datetime import datetime
from typing import Final, NoReturn

import httpx
import pytest
import respx
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedOK, InvalidStatus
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
    [None, "sip", 7, {"type": "websocket"}, {"sdp": "v=0 offer"}, {"type": ["webrtc"]}],
    ids=["missing", "string", "number", "unknown-type", "untyped", "list-type"],
)
def test_create_refuses_a_transport_other_than_webrtc_or_sip_without_calling_the_provider(
    live_client: TestClient, started_sidebands: list[_LiveSession], transport: object
) -> None:
    body: Final = {"session": {"model": "live-group"}, **({} if transport is None else {"transport": transport})}
    with respx.mock(assert_all_called=False) as provider:
        create: Final = provider.post("https://api.openai.com/v1/live/sessions").mock(return_value=httpx.Response(201))
        response: Final = live_client.post("/v1/live/sessions", json=body)

    assert response.status_code == 400, response.text
    assert "transport.type must be webrtc or sip" in response.text
    assert not create.called
    assert started_sidebands == []


_TRUNK_PASSWORD: Final = "trunk-password-do-not-leak"
_SIP_TRANSPORT: Final = {
    "type": "sip",
    "destination": "tel:+15550100",
    "trunk": {"uri": "sip:trunk.example.com", "auth": {"username": "dialer", "password": _TRUNK_PASSWORD}},
}
_SIP_BODY: Final = {"session": {"model": "live-group"}, "transport": _SIP_TRANSPORT}
_SIP_ANSWER: Final = {"session": {"id": "live_upstream"}, "transport": {"type": "sip"}}


@pytest.mark.parametrize("status_code", [200, 201])
def test_a_sip_create_forwards_the_body_once_returns_a_token_and_keeps_the_status(
    live_client: TestClient, started_sidebands: list[_LiveSession], respx_mock: respx.MockRouter, status_code: int
) -> None:
    upstream: Final = respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(status_code, json=_SIP_ANSWER)
    )

    response: Final = live_client.post("/v1/live/sessions", json=_SIP_BODY)

    expected_session: Final = _LiveSession(session_id="live_upstream", model="live-group", deployment_id="deployment-1")
    assert response.status_code == status_code, response.text
    assert upstream.call_count == 1
    assert json.loads(upstream.calls.last.request.content) == {
        "session": {"model": "gpt-live-1"},
        "transport": _SIP_TRANSPORT,
    }
    assert response.json()["transport"] == {"type": "sip"}
    assert _attachable_session(response.json()["session"]["id"], _OWNER) == expected_session
    assert started_sidebands == [expected_session]


@pytest.fixture
def sideband_cannot_join(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _does_not_join(_session: _LiveSession, _auth: UserAPIKeyAuth) -> bool:
        return False

    monkeypatch.setattr(live_endpoints, "_start_live_billing_sideband", _does_not_join)


@pytest.mark.usefixtures("sideband_cannot_join")
def test_a_sip_call_whose_billing_cannot_join_is_hung_up_once_and_answers_503(
    live_client: TestClient, respx_mock: respx.MockRouter
) -> None:
    create: Final = respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(201, json=_SIP_ANSWER)
    )
    hangup: Final = respx_mock.post("https://api.openai.com/v1/live/sessions/live_upstream/hangup").mock(
        return_value=httpx.Response(200)
    )

    response: Final = live_client.post("/v1/live/sessions", json=_SIP_BODY)

    assert response.status_code == 503, response.text
    assert response.headers["x-should-retry"] == "false", "an SDK retry would place the call again"
    assert create.call_count == 1
    assert hangup.call_count == 1
    assert "session" not in response.json(), "a call that was ended leaves the caller nothing to control"


@pytest.mark.usefixtures("sideband_cannot_join")
@pytest.mark.parametrize(
    "hangup_outcome",
    [httpx.Response(500, json={"error": {"message": "failed"}}), httpx.ReadTimeout("timed out")],
    ids=["provider-error", "timeout"],
)
def test_a_sip_call_that_cannot_be_hung_up_returns_its_token_in_the_503(
    live_client: TestClient, respx_mock: respx.MockRouter, hangup_outcome: httpx.Response | Exception
) -> None:
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(return_value=httpx.Response(201, json=_SIP_ANSWER))
    hangup: Final = respx_mock.post("https://api.openai.com/v1/live/sessions/live_upstream/hangup").mock(
        side_effect=[hangup_outcome]
    )

    response: Final = live_client.post("/v1/live/sessions", json=_SIP_BODY)

    assert response.status_code == 503, response.text
    assert response.headers["x-should-retry"] == "false", "an SDK retry would drop the live call's only token"
    assert hangup.call_count == 1
    assert _attachable_session(response.json()["session"]["id"], _OWNER) == _LiveSession(
        session_id="live_upstream", model="live-group", deployment_id="deployment-1"
    )


def test_a_provider_error_keeps_the_providers_retry_headers(
    live_client: TestClient, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(
            503, json={"error": {"message": "busy"}}, headers={"x-should-retry": "false", "retry-after": "7"}
        )
    )

    response: Final = live_client.post("/v1/live/sessions", json=_SIP_BODY)

    assert response.status_code == 503, response.text
    assert response.headers["x-should-retry"] == "false", "a client behind another proxy would retry the create"
    assert response.headers["retry-after"] == "7"


@pytest.mark.parametrize("upstream_status", [400, 500])
def test_the_trunk_password_reaches_the_provider_and_no_log_or_error_body(
    live_client: TestClient,
    started_sidebands: list[_LiveSession],
    respx_mock: respx.MockRouter,
    caplog: pytest.LogCaptureFixture,
    upstream_status: int,
) -> None:
    upstream: Final = respx_mock.post("https://api.openai.com/v1/live/sessions").mock(
        return_value=httpx.Response(upstream_status, json={"error": {"message": f"bad trunk {_TRUNK_PASSWORD}"}})
    )
    loggers: Final = tuple(logging.getLogger(name) for name in ("LiteLLM", "LiteLLM Proxy", "LiteLLM Router"))
    propagated: Final = tuple(logger.propagate for logger in loggers)
    for logger in loggers:
        logger.propagate = True

    try:
        with caplog.at_level(logging.DEBUG):
            response: Final = live_client.post("/v1/live/sessions", json=_SIP_BODY)
    finally:
        for logger, value in zip(loggers, propagated, strict=True):
            logger.propagate = value

    assert _TRUNK_PASSWORD in upstream.calls.last.request.content.decode()
    assert response.status_code == upstream_status
    assert _TRUNK_PASSWORD not in response.text
    assert _TRUNK_PASSWORD not in caplog.text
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


async def _create(body: dict[str, object]) -> httpx.Response:
    from litellm.proxy import proxy_server

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy_server.app), base_url="http://testserver"
    ) as client:
        return await client.post("/v1/live/sessions", json=body)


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
    assert response.headers["x-should-retry"] == "false", "an SDK retry would start and end another session"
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
        self.logged: Final = asyncio.Event()

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        litellm_params: Final = kwargs.get("litellm_params")
        metadata: Final = litellm_params.get("metadata") if isinstance(litellm_params, dict) else None
        self.billed.append((metadata.get("user_api_key") if isinstance(metadata, dict) else None, kwargs.get("response_cost")))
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
    def __call__(self, _url: str, **_kwargs: object) -> "_RefusesTheAttach":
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
