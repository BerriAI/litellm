import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Final

import httpx
import pytest
import respx
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession
from starlette.requests import ClientDisconnect
from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import ConnectionClosedOK
from websockets.frames import Close

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.llms.openai.live.handler import OpenAILiveSessions
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth, user_api_key_auth_live_websocket
from litellm.proxy.realtime_endpoints import live_endpoints, live_session_controls
from litellm.proxy.realtime_endpoints.live_endpoints import (
    _LIVE_SESSION_RETENTION_SECONDS,
    _LIVE_SESSION_TOKEN_TTL_SECONDS,
    _LiveSession,
    _session_token,
    _usable_session,
)
from litellm.realtime_api import main as realtime_main

_NOW: Final = 1_800_000_000
_UPSTREAM: Final = "https://api.openai.com/v1/live/sessions"
_OWNER: Final = UserAPIKeyAuth(token="owner-key-hash", team_id="team-a")
_STRANGER: Final = UserAPIKeyAuth(token="other-key-hash", team_id="team-a")
_INBOUND_OPERATOR: Final = UserAPIKeyAuth(token="operator-key-hash", allowed_routes=["/v1/live/sessions/*"])
_ADMIN: Final = UserAPIKeyAuth(token="admin-key-hash", user_role=LitellmUserRoles.PROXY_ADMIN)
_SESSION: Final = _LiveSession(session_id="live_upstream", model="live-group", deployment_id="deployment-1")
_FORK_BODY: Final = {"transport": {"type": "webrtc", "sdp": "v=0 offer"}}
_ACCEPT_BODY: Final = {"session": {"type": "live", "model": "live-group"}}
_TOKEN_CONTROLS: Final = (
    ("POST", "hangup", None),
    ("POST", "refer", {"target_uri": "tel:+15550100"}),
    ("POST", "fork", _FORK_BODY),
    ("GET", "content", None),
)
_EVERY_CONTROL: Final = (
    *_TOKEN_CONTROLS,
    ("POST", "reject", {"status_code": 486}),
    ("POST", "accept", _ACCEPT_BODY),
)
_STARTED: Final = '{"type":"session.started","session":{"id":"live_primary","model":"gpt-live-1"}}'
_RINGING: Final = '{"type":"transport.ringing","session_id":"live_primary","item_id":"live_primary_item"}'
_ClientFor = Callable[[UserAPIKeyAuth], TestClient]


@pytest.fixture(autouse=True)
def _fixed_clock_and_salt_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-live-session-test-salt")
    monkeypatch.setattr(live_endpoints.time, "time", lambda: _NOW)


@pytest.fixture(autouse=True)
def _forks_read_as_started(monkeypatch: pytest.MonkeyPatch) -> None:
    _relay_through(monkeypatch, (_STARTED,), speaks_first=True)


@pytest.fixture
def started_sidebands(monkeypatch: pytest.MonkeyPatch) -> list[_LiveSession]:
    started: Final[list[_LiveSession]] = []  # mutable-ok: collects each billing sideband the route starts

    async def _joins(session: _LiveSession, _auth: UserAPIKeyAuth) -> bool:
        started.append(session)
        return True

    monkeypatch.setattr(live_endpoints, "_start_live_billing_sideband", _joins)
    return started


@pytest.fixture
def client_for(monkeypatch: pytest.MonkeyPatch) -> _ClientFor:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    model_list: Final = [  # mutable-ok: Router takes a list of deployments
        {
            "model_name": "live-group",
            "litellm_params": {"model": "openai/gpt-live-1", "api_key": "sk-upstream"},
            "model_info": {"id": "deployment-1"},
        }
    ]
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=model_list))
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)

    def _client(caller: UserAPIKeyAuth) -> TestClient:
        async def _authorized(_websocket: object, model: str = "") -> UserAPIKeyAuth:
            return caller

        monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth, lambda: caller)
        monkeypatch.setitem(proxy_server.app.dependency_overrides, user_api_key_auth_live_websocket, lambda: caller)
        monkeypatch.setitem(
            proxy_server.app.dependency_overrides, proxy_server.live_session_model_authorizer, lambda: _authorized
        )
        monkeypatch.setattr(proxy_server, "user_api_key_auth_accepted_websocket_for_model", _authorized)
        return TestClient(proxy_server.app, raise_server_exceptions=False)

    return _client


def _call(
    client: TestClient, method: str, session_id: str, action: str, body: object, query: str = ""
) -> httpx.Response:
    url: Final = f"/v1/live/sessions/{session_id}/{action}{query}"
    return client.get(url) if method == "GET" else client.post(url, json=body)


def _close_code(client: TestClient, path: str) -> int:
    with client.websocket_connect(path) as socket:
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_text()
    return closed.value.code


class _RelayUpstream:
    def __init__(self, frames: tuple[str, ...], *, speaks_first: bool = False) -> None:
        self.sent: Final[list[str]] = []  # mutable-ok: records each frame the proxy sends upstream
        self._frames: Final = iter(frames)
        self._start_sent: Final = asyncio.Event()
        if speaks_first:
            self._start_sent.set()

    async def send(self, data: str) -> None:
        self.sent.append(data)
        self._start_sent.set()

    async def recv(self) -> str:
        await self._start_sent.wait()
        frame: Final = next(self._frames, None)
        if frame is None:
            raise ConnectionClosedOK(Close(1000, "done"), Close(1000, "done"), True)
        return frame

    async def close(self) -> None:
        return None

    async def __aenter__(self) -> "_RelayUpstream":
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class _RelayConnector:
    def __init__(self, upstream: _RelayUpstream) -> None:
        self.upstream: Final = upstream
        self.urls: Final[list[str]] = []  # mutable-ok: records each upstream URL the proxy opens

    def __call__(self, url: str, **_kwargs: object) -> _RelayUpstream:
        self.urls.append(url)
        return self.upstream


class _DroppedLoggingWorker:
    def ensure_initialized_and_enqueue(self, async_coroutine: object) -> None:
        close: Final = getattr(async_coroutine, "close", None)
        if callable(close):
            close()


def _relay_through(
    monkeypatch: pytest.MonkeyPatch, frames: tuple[str, ...], *, speaks_first: bool = False
) -> _RelayConnector:
    connector: Final = _RelayConnector(_RelayUpstream(frames, speaks_first=speaks_first))
    monkeypatch.setattr(
        realtime_main,
        "openai_live_sessions",
        OpenAILiveSessions(logging_worker=_DroppedLoggingWorker(), websocket_connector=connector),
    )
    return connector


@pytest.mark.parametrize(("method", "action", "body"), _EVERY_CONTROL, ids=[control[1] for control in _EVERY_CONTROL])
@pytest.mark.parametrize("token_kind", ["foreign", "expired", "garbage"])
def test_a_bad_token_gets_the_same_404_on_every_control_and_never_reaches_the_provider(
    client_for: _ClientFor,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    action: str,
    body: object,
    token_kind: str,
) -> None:
    token: Final = {
        "foreign": _session_token(_SESSION, _STRANGER),
        "expired": _session_token(_SESSION, _OWNER),
        "garbage": "not-a-session-token",
    }[token_kind]
    if token_kind == "expired":
        monkeypatch.setattr(live_endpoints.time, "time", lambda: _NOW + _LIVE_SESSION_TOKEN_TTL_SECONDS + 1)

    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(return_value=httpx.Response(200))
        response: Final = _call(client_for(_OWNER), method, token, action, body)

    assert response.status_code == 404, response.text
    assert response.json() == {"detail": "Session not found"}
    assert not upstream.called


@pytest.mark.parametrize(("deployments", "reached"), [(1, True), (2, False)], ids=["one-deployment", "two-deployments"])
@pytest.mark.parametrize(("method", "action", "body"), _TOKEN_CONTROLS, ids=[control[1] for control in _TOKEN_CONTROLS])
def test_a_token_whose_deployment_was_edited_away_reaches_only_a_sole_deployment(
    client_for: _ClientFor,
    monkeypatch: pytest.MonkeyPatch,
    started_sidebands: list[_LiveSession],
    method: str,
    action: str,
    body: object,
    deployments: int,
    reached: bool,
) -> None:
    from litellm.proxy import proxy_server

    edited: Final = [  # mutable-ok: Router takes a list of deployments
        {
            "model_name": "live-group",
            "litellm_params": {"model": "openai/gpt-live-1", "api_key": f"sk-edited-{index}"},
            "model_info": {"id": f"deployment-edited-{index}"},
        }
        for index in range(deployments)
    ]
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=edited))
    monkeypatch.setattr(proxy_server, "llm_model_list", edited)
    token: Final = _session_token(_SESSION, _OWNER, stored=True)

    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(
            return_value=httpx.Response(
                201, json={"session": {"id": "live_forked"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
            )
        )
        response: Final = _call(client_for(_OWNER), method, token, action, body)

    assert (response.status_code < 300) is reached, response.text
    assert upstream.called is reached


@pytest.mark.parametrize(
    ("method", "action", "body"),
    [control for control in _TOKEN_CONTROLS if control[1] != "hangup"],
    ids=[control[1] for control in _TOKEN_CONTROLS if control[1] != "hangup"],
)
def test_an_owner_who_lost_the_model_cannot_control_the_session(
    client_for: _ClientFor, method: str, action: str, body: object
) -> None:
    owner_without_model: Final = UserAPIKeyAuth(token="owner-key-hash", team_id="team-a", models=["another-model"])
    token: Final = _session_token(_SESSION, owner_without_model)

    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(return_value=httpx.Response(200))
        response: Final = _call(client_for(owner_without_model), method, token, action, body)

    assert response.status_code >= 400, response.text
    assert not upstream.called


def test_an_owner_who_lost_the_model_can_still_end_a_running_call(
    client_for: _ClientFor, respx_mock: respx.MockRouter
) -> None:
    owner_without_model: Final = UserAPIKeyAuth(token="owner-key-hash", team_id="team-a", models=["another-model"])
    hangup: Final = respx_mock.post(f"{_UPSTREAM}/live_upstream/hangup").mock(return_value=httpx.Response(200))

    response: Final = _call(
        client_for(owner_without_model), "POST", _session_token(_SESSION, owner_without_model), "hangup", None
    )

    assert response.status_code == 200, response.text
    assert hangup.call_count == 1


@pytest.mark.parametrize(
    "allowed_routes",
    [None, [], ["/v1/*"], ["/*"], ["llm_api_routes"], ["/v1/live/sessions"]],
    ids=["none", "empty", "v1-wildcard", "all-wildcard", "route-group", "create-only"],
)
@pytest.mark.parametrize(("method", "action", "body"), _EVERY_CONTROL, ids=[control[1] for control in _EVERY_CONTROL])
def test_a_key_without_the_inbound_grant_cannot_use_a_raw_id(
    client_for: _ClientFor, method: str, action: str, body: object, allowed_routes: list[str] | None
) -> None:
    ordinary_key: Final = UserAPIKeyAuth(token="ordinary-key-hash", allowed_routes=allowed_routes)

    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(return_value=httpx.Response(200))
        response: Final = _call(client_for(ordinary_key), method, "live_inbound", action, body, "?model=live-group")

    if action in {"accept", "reject"}:
        assert response.status_code == 401, response.text
        assert "allowed_routes include /v1/live/sessions/*" in response.text
    else:
        assert response.status_code == 404, response.text
    assert not upstream.called


@pytest.mark.parametrize("allowed_routes", [None, [], ["/v1/*"]], ids=["none", "empty", "v1-wildcard"])
def test_a_key_without_the_inbound_grant_cannot_attach_to_a_raw_id(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch, allowed_routes: list[str] | None
) -> None:
    connector: Final = _relay_through(monkeypatch, ())
    ordinary_key: Final = UserAPIKeyAuth(token="ordinary-key-hash", allowed_routes=allowed_routes)

    code: Final = _close_code(client_for(ordinary_key), "/v1/live/sessions/live_inbound/attach?model=live-group")

    assert code == 1008
    assert connector.urls == []


@pytest.mark.parametrize("prefix", ["/live/sessions", "/v1/live/sessions"])
def test_a_control_works_on_every_route_prefix(
    client_for: _ClientFor, respx_mock: respx.MockRouter, prefix: str
) -> None:
    hangup: Final = respx_mock.post(f"{_UPSTREAM}/live_upstream/hangup").mock(return_value=httpx.Response(200))

    response: Final = client_for(_OWNER).post(f"{prefix}/{_session_token(_SESSION, _OWNER)}/hangup")

    assert response.status_code == 200, response.text
    assert hangup.call_count == 1


@pytest.mark.parametrize("caller", [_INBOUND_OPERATOR, _ADMIN], ids=["granted-key", "proxy-admin"])
def test_a_granted_caller_accepts_a_raw_id_and_the_call_is_billed_to_it(
    client_for: _ClientFor,
    started_sidebands: list[_LiveSession],
    respx_mock: respx.MockRouter,
    caller: UserAPIKeyAuth,
) -> None:
    accepted: Final = respx_mock.post(f"{_UPSTREAM}/live_inbound/accept").mock(return_value=httpx.Response(200))

    response: Final = client_for(caller).post("/v1/live/sessions/live_inbound/accept", json=_ACCEPT_BODY)

    assert response.status_code == 200, response.text
    assert response.content == b""
    assert accepted.call_count == 1
    assert json.loads(accepted.calls.last.request.content) == {"session": {"type": "live", "model": "gpt-live-1"}}
    assert started_sidebands == [
        _LiveSession(session_id="live_inbound", model="live-group", deployment_id="deployment-1")
    ]


def test_an_accepted_call_whose_billing_cannot_join_is_hung_up_once(
    client_for: _ClientFor, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _does_not_join(_session: _LiveSession, _auth: UserAPIKeyAuth) -> bool:
        return False

    monkeypatch.setattr(live_endpoints, "_start_live_billing_sideband", _does_not_join)
    respx_mock.post(f"{_UPSTREAM}/live_inbound/accept").mock(return_value=httpx.Response(200))
    hangup: Final = respx_mock.post(f"{_UPSTREAM}/live_inbound/hangup").mock(return_value=httpx.Response(200))

    response: Final = client_for(_INBOUND_OPERATOR).post("/v1/live/sessions/live_inbound/accept", json=_ACCEPT_BODY)

    assert response.status_code == 503, response.text
    assert response.headers["x-should-retry"] == "false", "the call was already answered and hung up"
    assert hangup.call_count == 1


@pytest.mark.parametrize("action", ["reject"])
def test_a_raw_id_without_the_model_query_is_a_400_that_says_so(client_for: _ClientFor, action: str) -> None:
    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(return_value=httpx.Response(200))
        response: Final = client_for(_INBOUND_OPERATOR).post(f"/v1/live/sessions/live_inbound/{action}", json={})

    assert response.status_code == 400, response.text
    assert "model query parameter" in response.text
    assert not upstream.called


@pytest.fixture
def two_deployment_group(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    model_list: Final = [  # mutable-ok: Router takes a list of deployments
        {
            "model_name": "live-group",
            "litellm_params": {"model": "openai/gpt-live-1", "api_key": f"sk-project-{project}"},
            "model_info": {"id": f"deployment-{project}"},
        }
        for project in ("a", "b")
    ]
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=model_list))
    monkeypatch.setattr(proxy_server, "llm_model_list", model_list)


@pytest.mark.parametrize(
    ("action", "query", "body"),
    [
        ("accept", "", _ACCEPT_BODY),
        ("reject", "?model=live-group", {"status_code": 486}),
    ],
)
def test_a_raw_id_control_on_a_group_of_two_deployments_reaches_neither(
    client_for: _ClientFor,
    two_deployment_group: None,
    started_sidebands: list[_LiveSession],
    action: str,
    query: str,
    body: object,
) -> None:
    client: Final = client_for(_INBOUND_OPERATOR)
    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(return_value=httpx.Response(200))
        response: Final = _call(client, "POST", "live_inbound", action, body, query)

    assert response.status_code == 400, response.text
    assert "exactly one" in response.text
    assert not upstream.called
    assert started_sidebands == []


@pytest.mark.parametrize("caller", [_INBOUND_OPERATOR, _ADMIN], ids=["granted-key", "proxy-admin"])
@pytest.mark.parametrize(
    ("method", "action", "body"),
    [
        ("POST", "hangup", None),
        ("POST", "refer", {"target_uri": "tel:+15550100"}),
        ("POST", "fork", _FORK_BODY),
        ("GET", "content", None),
    ],
)
def test_a_raw_id_reaches_no_control_but_accept_and_reject(
    client_for: _ClientFor, caller: UserAPIKeyAuth, method: str, action: str, body: object
) -> None:
    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(return_value=httpx.Response(200))
        response: Final = _call(client_for(caller), method, "live_another_keys_call", action, body, "?model=live-group")

    assert response.status_code == 404, response.text
    assert not upstream.called


@pytest.mark.parametrize("caller", [_INBOUND_OPERATOR, _ADMIN], ids=["granted-key", "proxy-admin"])
@pytest.mark.parametrize("action", ["attach", "fork"])
def test_a_raw_id_opens_no_socket_to_the_provider(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, action: str
) -> None:
    connector: Final = _relay_through(monkeypatch, (), speaks_first=True)

    code: Final = _close_code(client_for(caller), f"/v1/live/sessions/live_another_keys_call/{action}?model=live-group")

    assert code == 1008
    assert connector.urls == []


@pytest.mark.parametrize("include_litellm_headers", [True, False])
def test_an_accepted_call_hands_back_a_token_only_the_accepting_key_can_use(
    client_for: _ClientFor,
    started_sidebands: list[_LiveSession],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    include_litellm_headers: bool,
) -> None:
    monkeypatch.setattr(litellm, "include_litellm_headers", include_litellm_headers)
    respx_mock.post(f"{_UPSTREAM}/live_inbound/accept").mock(return_value=httpx.Response(200))
    hangup: Final = respx_mock.post(f"{_UPSTREAM}/live_inbound/hangup").mock(return_value=httpx.Response(200))
    respx_mock.get(f"{_UPSTREAM}/live_inbound/content").mock(
        return_value=httpx.Response(200, headers={"content-type": "audio/wav"}, content=b"RIFF....WAVE")
    )

    accepted: Final = client_for(_INBOUND_OPERATOR).post(
        "/v1/live/sessions/live_inbound/accept", json={"session": {"type": "live", "model": "live-group", "store": True}}
    )
    token: Final = accepted.headers["x-litellm-live-session-id"]
    strangers_hangup: Final = client_for(_STRANGER).post(f"/v1/live/sessions/{token}/hangup")
    strangers_hangup_reached_provider: Final = hangup.called
    recording: Final = client_for(_INBOUND_OPERATOR).get(f"/v1/live/sessions/{token}/content")
    owners_hangup: Final = client_for(_INBOUND_OPERATOR).post(f"/v1/live/sessions/{token}/hangup")

    assert accepted.status_code == 200, accepted.text
    assert accepted.content == b"", "the body stays the provider's empty answer"
    assert strangers_hangup.status_code == 404, strangers_hangup.text
    assert not strangers_hangup_reached_provider
    assert recording.content == b"RIFF....WAVE", "a stored inbound call's recording is reachable by its token"
    assert owners_hangup.status_code == 200, owners_hangup.text
    assert hangup.call_count == 1
    assert started_sidebands == [
        _LiveSession(session_id="live_inbound", model="live-group", deployment_id="deployment-1")
    ]


def test_a_granted_caller_rejects_a_raw_id_with_the_model_query(
    client_for: _ClientFor, respx_mock: respx.MockRouter
) -> None:
    rejected: Final = respx_mock.post(f"{_UPSTREAM}/live_inbound/reject").mock(return_value=httpx.Response(200))

    response: Final = client_for(_INBOUND_OPERATOR).post(
        "/v1/live/sessions/live_inbound/reject?model=live-group", json={"status_code": 486}
    )

    assert response.status_code == 200, response.text
    assert json.loads(rejected.calls.last.request.content) == {"status_code": 486}
    assert rejected.calls.last.request.headers["authorization"] == "Bearer sk-upstream"


def test_hangup_with_a_token_reaches_the_pinned_deployment_with_no_body(
    client_for: _ClientFor, respx_mock: respx.MockRouter
) -> None:
    hangup: Final = respx_mock.post(f"{_UPSTREAM}/live_upstream/hangup").mock(return_value=httpx.Response(200))

    response: Final = client_for(_OWNER).post(f"/v1/live/sessions/{_session_token(_SESSION, _OWNER)}/hangup")

    assert response.status_code == 200, response.text
    assert response.content == b""
    assert hangup.calls.last.request.content == b""
    assert hangup.calls.last.request.headers["authorization"] == "Bearer sk-upstream"


def test_refer_hands_back_the_providers_error(client_for: _ClientFor, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(f"{_UPSTREAM}/live_upstream/refer").mock(
        return_value=httpx.Response(409, json={"error": {"message": "call is not active"}})
    )

    response: Final = client_for(_OWNER).post(
        f"/v1/live/sessions/{_session_token(_SESSION, _OWNER)}/refer", json={"target_uri": "tel:+15550100"}
    )

    assert response.status_code == 409, response.text
    assert response.json() == {"error": {"message": "call is not active"}}


def test_a_stored_session_keeps_fork_and_content_after_attach_and_live_controls_expire(
    client_for: _ClientFor,
    started_sidebands: list[_LiveSession],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token: Final = _session_token(_SESSION, _OWNER, stored=True)
    respx_mock.get(f"{_UPSTREAM}/live_upstream/content").mock(
        return_value=httpx.Response(200, content=b"RIFF-wav", headers={"content-type": "audio/wav"})
    )
    respx_mock.post(f"{_UPSTREAM}/live_upstream/fork").mock(
        return_value=httpx.Response(
            201, json={"session": {"id": "live_forked"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
        )
    )
    monkeypatch.setattr(live_endpoints.time, "time", lambda: _NOW + _LIVE_SESSION_TOKEN_TTL_SECONDS + 1)
    client: Final = client_for(_OWNER)

    content: Final = client.get(f"/v1/live/sessions/{token}/content")
    fork: Final = client.post(f"/v1/live/sessions/{token}/fork", json=_FORK_BODY)
    hangup: Final = client.post(f"/v1/live/sessions/{token}/hangup")

    assert (content.status_code, content.content) == (200, b"RIFF-wav")
    assert content.headers["content-type"].startswith("audio/wav")
    assert fork.status_code == 201, fork.text
    assert hangup.status_code == 404, hangup.text
    assert _close_code(client, f"/v1/live/sessions/{token}/attach") == 1008


def test_a_stored_session_is_gone_after_its_retention(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch
) -> None:
    token: Final = _session_token(_SESSION, _OWNER, stored=True)
    monkeypatch.setattr(live_endpoints.time, "time", lambda: _NOW + _LIVE_SESSION_RETENTION_SECONDS + 1)

    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(return_value=httpx.Response(200))
        response: Final = client_for(_OWNER).get(f"/v1/live/sessions/{token}/content")

    assert response.status_code == 404, response.text
    assert not upstream.called


def test_content_hands_back_the_providers_error(client_for: _ClientFor, respx_mock: respx.MockRouter) -> None:
    respx_mock.get(f"{_UPSTREAM}/live_upstream/content").mock(
        return_value=httpx.Response(404, json={"error": {"message": "no recording"}})
    )

    token: Final = _session_token(_SESSION, _OWNER, stored=True)

    response: Final = client_for(_OWNER).get(f"/v1/live/sessions/{token}/content")

    assert response.status_code == 404, response.text
    assert response.json() == {"error": {"message": "no recording"}}


class _TrackedRecording(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.chunks_read = 0
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in (b"first", b"second", b"third"):
            self.chunks_read += 1
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_a_recording_download_stops_reading_and_closes_upstream_when_the_client_goes_away() -> None:
    recording: Final = _TrackedRecording()
    upstream: Final = httpx.Response(200, headers={"content-type": "audio/wav"}, stream=recording)

    async def _receive() -> dict[str, object]:
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def _client_gone_on_first_chunk(message: dict[str, object]) -> None:
        if message["type"] == "http.response.body":
            raise OSError("client disconnected")

    with pytest.raises(ClientDisconnect):
        await live_session_controls._UpstreamRecording(upstream)(
            {"type": "http", "asgi": {"spec_version": "2.4"}}, _receive, _client_gone_on_first_chunk
        )

    assert recording.chunks_read == 1
    assert recording.closed


def test_a_fork_gets_a_new_token_is_billed_and_sends_no_model_to_the_provider(
    client_for: _ClientFor, started_sidebands: list[_LiveSession], respx_mock: respx.MockRouter
) -> None:
    fork: Final = respx_mock.post(f"{_UPSTREAM}/live_upstream/fork").mock(
        return_value=httpx.Response(
            201, json={"session": {"id": "live_forked"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
        )
    )
    token: Final = _session_token(_SESSION, _OWNER, stored=True)

    response: Final = client_for(_OWNER).post(
        f"/v1/live/sessions/{token}/fork",
        json={**_FORK_BODY, "session": {"model": "live-group", "instructions": "Continue"}},
    )

    forked: Final = _LiveSession(session_id="live_forked", model="live-group", deployment_id="deployment-1")
    assert response.status_code == 201, response.text
    assert json.loads(fork.calls.last.request.content)["session"] == {"instructions": "Continue"}
    opened: Final = _usable_session(response.json()["session"]["id"], _OWNER, retained=True)
    assert opened is not None
    assert opened.session == forked
    assert opened.retained_until is not None, "a fork of a stored session inherits storage when it does not override it"
    assert started_sidebands == [forked]


@pytest.mark.parametrize(("spend", "refused"), [(0.5, False), (1.0, True)], ids=["under-budget", "at-budget"])
def test_a_fork_is_refused_once_its_model_is_at_the_keys_model_budget(
    client_for: _ClientFor,
    started_sidebands: list[_LiveSession],
    respx_mock: respx.MockRouter,
    spend: float,
    refused: bool,
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy._types import Litellm_EntityType
    from litellm.proxy.hooks.model_max_budget_limiter import model_budget_spend_cache_key

    fork: Final = respx_mock.post(f"{_UPSTREAM}/live_upstream/fork").mock(
        return_value=httpx.Response(
            201, json={"session": {"id": "live_forked"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
        )
    )
    owner: Final = _OWNER.model_copy(
        update={"model_max_budget": {"live-group": {"budget_limit": 1.0, "time_period": "1d"}}}
    )
    spend_key: Final = model_budget_spend_cache_key(
        entity_type=Litellm_EntityType.KEY, entity_id=owner.token, budget_model="live-group", budget_duration="1d"
    )
    proxy_server.model_max_budget_limiter.dual_cache.set_cache(spend_key, spend)
    try:
        response: Final = client_for(owner).post(
            f"/v1/live/sessions/{_session_token(_SESSION, owner, stored=True)}/fork", json=_FORK_BODY
        )
    finally:
        proxy_server.model_max_budget_limiter.dual_cache.delete_cache(spend_key)

    assert (response.status_code == 400) is refused, response.text
    assert ("Budget exceeded for model=live-group, so this session cannot be forked" in response.text) is refused
    assert fork.called is not refused
    assert (started_sidebands == []) is refused


def test_a_fork_cannot_move_to_another_model_group(
    client_for: _ClientFor, started_sidebands: list[_LiveSession]
) -> None:
    token: Final = _session_token(_SESSION, _OWNER, stored=True)

    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(return_value=httpx.Response(201))
        response: Final = client_for(_OWNER).post(
            f"/v1/live/sessions/{token}/fork", json={**_FORK_BODY, "session": {"model": "other-group"}}
        )

    assert response.status_code == 400, response.text
    assert not upstream.called
    assert started_sidebands == []


def test_a_websocket_session_without_store_keeps_every_frame_byte_identical(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch
) -> None:
    _relay_through(monkeypatch, (_STARTED, _RINGING))

    with client_for(_OWNER).websocket_connect("/v1/live/sessions") as socket:
        socket.send_json({"type": "session.start", "session": {"model": "live-group"}})
        received: Final = (socket.receive_text(), socket.receive_text())

    assert received == (_STARTED, _RINGING)


def test_a_stored_websocket_session_keeps_the_providers_id_and_adds_its_token_on_start_only(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch
) -> None:
    _relay_through(monkeypatch, (_STARTED, _RINGING))

    with client_for(_OWNER).websocket_connect("/v1/live/sessions") as socket:
        socket.send_json({"type": "session.start", "session": {"model": "live-group", "store": True}})
        started: Final = socket.receive_json()
        ringing: Final = socket.receive_text()

    assert started["session"]["id"] == "live_primary"
    opened: Final = _usable_session(started["session"]["litellm_session_id"], _OWNER, retained=True)
    assert opened is not None
    assert opened.session == _LiveSession(session_id="live_primary", model="live-group", deployment_id="deployment-1")
    assert opened.retained_until is not None
    assert ringing == _RINGING, "every frame after session.started reaches the client exactly as the provider sent it"


@pytest.mark.parametrize(
    ("store_override", "keeps_token"),
    [(None, True), (True, True), (False, False)],
    ids=["inherits-store", "store-on", "store-off"],
)
def test_a_socket_fork_relays_to_the_source_and_keeps_storage_as_asked(
    client_for: _ClientFor,
    monkeypatch: pytest.MonkeyPatch,
    store_override: bool | None,
    keeps_token: bool,
) -> None:
    connector: Final = _relay_through(monkeypatch, (_STARTED,))
    token: Final = _session_token(_SESSION, _OWNER, stored=True)
    overrides: Final = {"instructions": "Continue", **({} if store_override is None else {"store": store_override})}

    with client_for(_OWNER).websocket_connect(f"/v1/live/sessions/{token}/fork") as socket:
        socket.send_json({"type": "session.start", "session": overrides})
        started: Final = socket.receive_json()

    assert connector.urls == ["wss://api.openai.com/v1/live/sessions/live_upstream/fork"]
    assert json.loads(connector.upstream.sent[0]) == {"type": "session.start", "session": overrides}
    assert started["session"]["id"] == "live_primary"
    assert ("litellm_session_id" in started["session"]) is keeps_token


@pytest.mark.parametrize(
    "first_frame",
    ['{"type":"session.start","session":{"model":"other-group"}}', '{"type":"other"}', "not json"],
    ids=["other-model-group", "wrong-type", "not-json"],
)
def test_a_socket_fork_refuses_a_bad_first_frame(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch, first_frame: str
) -> None:
    connector: Final = _relay_through(monkeypatch, ())
    token: Final = _session_token(_SESSION, _OWNER, stored=True)

    with client_for(_OWNER).websocket_connect(f"/v1/live/sessions/{token}/fork") as socket:
        socket.send_text(first_frame)
        error: Final = socket.receive_json()
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_text()

    assert error["error"]["code"] == "invalid_session_start"
    assert closed.value.code == 1008
    assert connector.urls == []


def test_a_socket_fork_with_a_foreign_token_never_opens_upstream(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch
) -> None:
    connector: Final = _relay_through(monkeypatch, ())
    token: Final = _session_token(_SESSION, _STRANGER, stored=True)

    assert _close_code(client_for(_OWNER), f"/v1/live/sessions/{token}/fork") == 1008
    assert connector.urls == []


def test_a_stored_websocket_sessions_token_names_the_deployment_its_tags_route_to(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    tagged: Final = [  # mutable-ok: Router takes a list of deployments
        {
            "model_name": "live-group",
            "litellm_params": {"model": "openai/gpt-live-1", "api_key": f"sk-{region}", "tags": [region]},
            "model_info": {"id": f"deployment-{region}"},
        }
        for region in ("us", "eu")
    ]
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=tagged, enable_tag_filtering=True))
    monkeypatch.setattr(proxy_server, "llm_model_list", tagged)

    def _token_deployment() -> str:
        _relay_through(monkeypatch, (_STARTED,))
        with client_for(_OWNER).websocket_connect("/v1/live/sessions", headers={"x-litellm-tags": "eu"}) as socket:
            socket.send_json({"type": "session.start", "session": {"model": "live-group", "store": True}})
            started: Final = socket.receive_json()
        opened: Final = _usable_session(started["session"]["litellm_session_id"], _OWNER, retained=True)
        assert opened is not None
        return opened.session.deployment_id

    assert {_token_deployment() for _ in range(8)} == {"deployment-eu"}


@pytest.mark.parametrize("allowed_routes", [["/v1/live/sessions/*"], ["/live/sessions/*"]], ids=["v1", "bare"])
def test_a_key_granted_inbound_control_by_name_accepts_a_call(
    client_for: _ClientFor,
    started_sidebands: list[_LiveSession],
    respx_mock: respx.MockRouter,
    allowed_routes: list[str],
) -> None:
    accept: Final = respx_mock.post(f"{_UPSTREAM}/live_inbound/accept").mock(return_value=httpx.Response(200))

    response: Final = client_for(UserAPIKeyAuth(token="operator-key-hash", allowed_routes=allowed_routes)).post(
        "/v1/live/sessions/live_inbound/accept", json=_ACCEPT_BODY
    )

    assert response.status_code == 200, response.text
    assert accept.call_count == 1


def test_a_stored_websocket_session_whose_routing_lookup_fails_still_runs_without_a_token(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _refused_lookup(*_args: object) -> dict[str, object]:
        raise ValueError("an enforced param the session route refuses on its own")

    monkeypatch.setattr(live_session_controls, "_routing_data", _refused_lookup)
    connector: Final = _relay_through(monkeypatch, (_STARTED,))

    with client_for(_OWNER).websocket_connect("/v1/live/sessions") as socket:
        socket.send_json({"type": "session.start", "session": {"model": "live-group", "store": True}})
        started: Final = socket.receive_json()

    assert connector.urls == ["wss://api.openai.com/v1/live/sessions"]
    assert started["session"] == json.loads(_STARTED)["session"]


def test_a_stored_websocket_session_opened_through_a_key_alias_gets_a_token_for_its_target_group(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch
) -> None:
    _relay_through(monkeypatch, (_STARTED,))
    aliased: Final = _OWNER.model_copy(update={"aliases": {"my-live": "live-group"}})

    with client_for(aliased).websocket_connect("/v1/live/sessions") as socket:
        socket.send_json({"type": "session.start", "session": {"model": "my-live", "store": True}})
        started: Final = socket.receive_json()

    opened: Final = _usable_session(started["session"]["litellm_session_id"], aliased, retained=True)
    assert opened is not None
    assert opened.session == _LiveSession(session_id="live_primary", model="live-group", deployment_id="deployment-1")


@pytest.mark.parametrize(
    ("caller", "reached"),
    [
        (_ADMIN, True),
        (UserAPIKeyAuth(token="viewer-key-hash", user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY), False),
        (_STRANGER, False),
    ],
    ids=["proxy-admin", "view-only-admin", "another-key"],
)
def test_only_a_proxy_admin_can_end_another_keys_call_by_its_token(
    client_for: _ClientFor, caller: UserAPIKeyAuth, reached: bool
) -> None:
    with respx.mock(assert_all_called=False) as provider:
        hangup: Final = provider.post(f"{_UPSTREAM}/live_upstream/hangup").mock(return_value=httpx.Response(200))
        response: Final = client_for(caller).post(f"/v1/live/sessions/{_session_token(_SESSION, _OWNER)}/hangup")

    assert (response.status_code == 200) is reached, response.text
    assert hangup.called is reached


@pytest.fixture
def edited_deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    edited: Final = [  # mutable-ok: Router takes a list of deployments
        {
            "model_name": "live-group",
            "litellm_params": {"model": "openai/gpt-live-1", "api_key": "sk-edited"},
            "model_info": {"id": "deployment-edited"},
        }
    ]
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=edited))
    monkeypatch.setattr(proxy_server, "llm_model_list", edited)


def test_an_http_fork_of_an_edited_away_deployment_names_the_one_that_serves_it(
    client_for: _ClientFor, edited_deployment: None, started_sidebands: list[_LiveSession], respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(f"{_UPSTREAM}/live_upstream/fork").mock(
        return_value=httpx.Response(
            201, json={"session": {"id": "live_forked"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}
        )
    )

    response: Final = client_for(_OWNER).post(
        f"/v1/live/sessions/{_session_token(_SESSION, _OWNER, stored=True)}/fork", json=_FORK_BODY
    )

    forked: Final = _LiveSession(session_id="live_forked", model="live-group", deployment_id="deployment-edited")
    assert response.status_code == 201, response.text
    opened: Final = _usable_session(response.json()["session"]["id"], _OWNER, retained=True)
    assert opened is not None
    assert opened.session == forked
    assert started_sidebands == [forked]


def test_a_socket_fork_of_an_edited_away_deployment_names_the_one_that_serves_it(
    client_for: _ClientFor, edited_deployment: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _relay_through(monkeypatch, (_STARTED,))

    with client_for(_OWNER).websocket_connect(
        f"/v1/live/sessions/{_session_token(_SESSION, _OWNER, stored=True)}/fork"
    ) as socket:
        socket.send_json({"type": "session.start", "session": {}})
        started: Final = socket.receive_json()

    opened: Final = _usable_session(started["session"]["litellm_session_id"], _OWNER, retained=True)
    assert opened is not None
    assert opened.session.deployment_id == "deployment-edited"


def test_a_proxy_admin_cannot_transfer_or_join_another_keys_call(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch
) -> None:
    connector: Final = _relay_through(monkeypatch, (), speaks_first=True)
    token: Final = _session_token(_SESSION, _OWNER)
    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(return_value=httpx.Response(200))
        refer: Final = client_for(_ADMIN).post(f"/v1/live/sessions/{token}/refer", json={"target_uri": "tel:+15550100"})

    assert refer.status_code == 404, refer.text
    assert not upstream.called
    assert _close_code(client_for(_ADMIN), f"/v1/live/sessions/{token}/attach") == 1008
    assert connector.urls == []


_JWT_CALLER: Final = UserAPIKeyAuth(api_key=None, user_id="jwt-user", user_role=LitellmUserRoles.INTERNAL_USER)


@pytest.mark.parametrize(
    ("caller", "reached"),
    [
        (_JWT_CALLER, True),
        (UserAPIKeyAuth(api_key=None, user_id="another-jwt-user", user_role=LitellmUserRoles.INTERNAL_USER), False),
        (UserAPIKeyAuth(api_key=None, user_role=LitellmUserRoles.INTERNAL_USER), False),
        (_STRANGER, False),
    ],
    ids=["same-jwt-user", "other-jwt-user", "no-identity", "virtual-key"],
)
def test_a_caller_with_no_virtual_key_controls_only_the_calls_it_started(
    client_for: _ClientFor, caller: UserAPIKeyAuth, reached: bool
) -> None:
    with respx.mock(assert_all_called=False) as provider:
        hangup: Final = provider.post(f"{_UPSTREAM}/live_upstream/hangup").mock(return_value=httpx.Response(200))
        response: Final = client_for(caller).post(f"/v1/live/sessions/{_session_token(_SESSION, _JWT_CALLER)}/hangup")

    assert (response.status_code == 200) is reached, response.text
    assert hangup.called is reached


@pytest.fixture
def team_only_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    team_models: Final = [  # mutable-ok: Router takes a list of deployments
        {
            "model_name": "team-internal-name",
            "litellm_params": {"model": "openai/gpt-live-1", "api_key": "sk-team"},
            "model_info": {"id": "deployment-team", "team_id": "team-a", "team_public_model_name": "live-team"},
        }
    ]
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=team_models))
    monkeypatch.setattr(proxy_server, "llm_model_list", team_models)


@pytest.mark.parametrize("caller", [_OWNER, _ADMIN], ids=["owner", "proxy-admin"])
def test_a_call_on_a_team_only_model_can_be_ended_by_its_owner_or_a_proxy_admin(
    client_for: _ClientFor, team_only_model: None, caller: UserAPIKeyAuth
) -> None:
    team_call: Final = _LiveSession(session_id="live_upstream", model="live-team", deployment_id="deployment-team")

    with respx.mock(assert_all_called=False) as provider:
        hangup: Final = provider.post(f"{_UPSTREAM}/live_upstream/hangup").mock(return_value=httpx.Response(200))
        response: Final = client_for(caller).post(f"/v1/live/sessions/{_session_token(team_call, _OWNER)}/hangup")

    assert response.status_code == 200, response.text
    assert hangup.call_count == 1


def test_a_session_from_a_former_team_never_reaches_that_teams_deployment(
    client_for: _ClientFor, team_only_model: None
) -> None:
    team_call: Final = _LiveSession(session_id="live_upstream", model="live-team", deployment_id="deployment-team")
    moved_team: Final = _OWNER.model_copy(update={"team_id": "team-b"})

    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(
            return_value=httpx.Response(200, headers={"content-type": "audio/wav"}, content=b"RIFF....WAVE")
        )
        response: Final = client_for(moved_team).get(
            f"/v1/live/sessions/{_session_token(team_call, _OWNER, stored=True)}/content"
        )

    assert response.status_code == 404, response.text
    assert not upstream.called


def _receive_into(socket: WebSocketTestSession, received: list[str]) -> None:
    while True:
        received.append(socket.receive_text())


def _frames_until_closed(socket: WebSocketTestSession) -> tuple[tuple[str, ...], int]:
    received: Final[list[str]] = []  # mutable-ok: collects each frame the client gets before the close
    with pytest.raises(WebSocketDisconnect) as closed:
        _receive_into(socket, received)
    return tuple(received), closed.value.code


_DELEGATING_STARTED: Final = json.dumps(
    {
        "type": "session.started",
        "session": {
            "id": "live_forked",
            "model": "gpt-live-1",
            "delegation": {"type": "responses", "responses": {"model": "gpt-delegated"}},
        },
    }
)
_SESSION_CLOSED: Final = json.dumps({"type": "session.closed"})
_LOST_DELEGATED_ACCESS: Final = _OWNER.model_copy(update={"models": ["live-group"]})
_DELEGATED_ACCESS: Final = _OWNER.model_copy(update={"models": ["live-group", "delegated-group"]})


@pytest.fixture
def delegation_router(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server

    deployments: Final = [  # mutable-ok: Router takes a list of deployments
        {
            "model_name": "live-group",
            "litellm_params": {"model": "openai/gpt-live-1", "api_key": "sk-upstream"},
            "model_info": {"id": "deployment-1"},
        },
        {
            "model_name": "delegated-group",
            "litellm_params": {"model": "openai/gpt-delegated", "api_key": "sk-upstream"},
            "model_info": {"id": "deployment-delegated"},
        },
    ]
    monkeypatch.setattr(proxy_server, "llm_router", litellm.Router(model_list=deployments))
    monkeypatch.setattr(proxy_server, "llm_model_list", deployments)
_FORKED_ANSWER: Final = {"session": {"id": "live_forked"}, "transport": {"type": "webrtc", "sdp": "v=0 answer"}}


def test_a_fork_refuses_a_model_query_naming_another_model(
    client_for: _ClientFor, started_sidebands: list[_LiveSession]
) -> None:
    token: Final = _session_token(_SESSION, _OWNER, stored=True)

    with respx.mock(assert_all_called=False) as provider:
        upstream: Final = provider.route(host="api.openai.com").mock(return_value=httpx.Response(201, json=_FORKED_ANSWER))
        response: Final = client_for(_OWNER).post(f"/v1/live/sessions/{token}/fork?model=free-group", json=_FORK_BODY)

    assert response.status_code == 400, response.text
    assert not upstream.called
    assert started_sidebands == []


@pytest.mark.parametrize(
    ("caller", "forked"), [(_DELEGATED_ACCESS, True), (_LOST_DELEGATED_ACCESS, False)], ids=["allowed", "lost-access"]
)
def test_a_fork_is_ended_when_the_provider_reports_a_delegation_the_caller_may_not_use(
    client_for: _ClientFor,
    delegation_router: None,
    monkeypatch: pytest.MonkeyPatch,
    started_sidebands: list[_LiveSession],
    caller: UserAPIKeyAuth,
    forked: bool,
) -> None:
    connector: Final = _relay_through(monkeypatch, (_DELEGATING_STARTED, _SESSION_CLOSED), speaks_first=True)
    token: Final = _session_token(_SESSION, caller, stored=True)

    with respx.mock(assert_all_called=False) as provider:
        provider.post(f"{_UPSTREAM}/live_upstream/fork").mock(return_value=httpx.Response(201, json=_FORKED_ANSWER))
        hangup: Final = provider.post(f"{_UPSTREAM}/live_forked/hangup").mock(return_value=httpx.Response(200))
        response: Final = client_for(caller).post(f"/v1/live/sessions/{token}/fork", json=_FORK_BODY)

    assert (response.status_code == 201) is forked, response.text
    assert forked or "This session delegates to gpt-delegated" in response.text
    assert forked or response.headers["x-should-retry"] == "false", "an SDK retry would create another fork"
    assert connector.urls == ["wss://api.openai.com/v1/live/sessions/live_forked/attach"]
    assert (connector.upstream.sent == ['{"type": "session.close"}']) is not forked
    assert not hangup.called
    assert started_sidebands == [_LiveSession(session_id="live_forked", model="live-group", deployment_id="deployment-1")]


def test_a_refused_fork_whose_close_the_provider_never_confirms_is_hung_up(
    client_for: _ClientFor,
    delegation_router: None,
    monkeypatch: pytest.MonkeyPatch,
    started_sidebands: list[_LiveSession],
) -> None:
    connector: Final = _relay_through(monkeypatch, (_DELEGATING_STARTED,), speaks_first=True)
    token: Final = _session_token(_SESSION, _LOST_DELEGATED_ACCESS, stored=True)

    with respx.mock(assert_all_called=False) as provider:
        provider.post(f"{_UPSTREAM}/live_upstream/fork").mock(return_value=httpx.Response(201, json=_FORKED_ANSWER))
        hangup: Final = provider.post(f"{_UPSTREAM}/live_forked/hangup").mock(return_value=httpx.Response(200))
        response: Final = client_for(_LOST_DELEGATED_ACCESS).post(f"/v1/live/sessions/{token}/fork", json=_FORK_BODY)

    assert response.status_code == 403, response.text
    assert connector.upstream.sent == ['{"type": "session.close"}']
    assert hangup.call_count == 1, "a fork the provider never confirmed closed must still be ended"
    assert started_sidebands == [_LiveSession(session_id="live_forked", model="live-group", deployment_id="deployment-1")]


def test_a_fork_whose_session_the_proxy_cannot_read_is_ended(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch, started_sidebands: list[_LiveSession]
) -> None:
    _relay_through(monkeypatch, (), speaks_first=True)
    token: Final = _session_token(_SESSION, _OWNER, stored=True)

    with respx.mock(assert_all_called=False) as provider:
        provider.post(f"{_UPSTREAM}/live_upstream/fork").mock(return_value=httpx.Response(201, json=_FORKED_ANSWER))
        hangup: Final = provider.post(f"{_UPSTREAM}/live_forked/hangup").mock(return_value=httpx.Response(200))
        response: Final = client_for(_OWNER).post(f"/v1/live/sessions/{token}/fork", json=_FORK_BODY)

    assert response.status_code == 503, response.text
    assert response.headers["x-should-retry"] == "false", "an SDK retry would create another fork"
    assert hangup.called
    assert started_sidebands == [_LiveSession(session_id="live_forked", model="live-group", deployment_id="deployment-1")]


def test_a_fork_whose_delegation_check_fails_on_the_server_is_closed_and_refused_without_a_retry(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch, started_sidebands: list[_LiveSession]
) -> None:
    async def _team_policy_unavailable(*_args: object) -> None:
        raise HTTPException(status_code=503, detail="Team policy is unavailable")

    monkeypatch.setattr(live_session_controls, "authorize_reported_delegation", _team_policy_unavailable)
    connector: Final = _relay_through(monkeypatch, (_STARTED, _SESSION_CLOSED), speaks_first=True)
    token: Final = _session_token(_SESSION, _OWNER, stored=True)

    with respx.mock(assert_all_called=False) as provider:
        provider.post(f"{_UPSTREAM}/live_upstream/fork").mock(return_value=httpx.Response(201, json=_FORKED_ANSWER))
        response: Final = client_for(_OWNER).post(f"/v1/live/sessions/{token}/fork", json=_FORK_BODY)

    assert response.status_code == 503, response.text
    assert "Team policy is unavailable" in response.text
    assert response.headers["x-should-retry"] == "false", "an SDK retry would create another fork"
    assert connector.upstream.sent == ['{"type": "session.close"}']
    assert started_sidebands == [_LiveSession(session_id="live_forked", model="live-group", deployment_id="deployment-1")]


def test_a_fork_that_does_not_start_with_session_started_is_closed_and_refused_without_a_retry(
    client_for: _ClientFor, monkeypatch: pytest.MonkeyPatch, started_sidebands: list[_LiveSession]
) -> None:
    connector: Final = _relay_through(
        monkeypatch, (json.dumps({"type": "error"}), _SESSION_CLOSED), speaks_first=True
    )
    token: Final = _session_token(_SESSION, _OWNER, stored=True)

    with respx.mock(assert_all_called=False) as provider:
        provider.post(f"{_UPSTREAM}/live_upstream/fork").mock(return_value=httpx.Response(201, json=_FORKED_ANSWER))
        hangup: Final = provider.post(f"{_UPSTREAM}/live_forked/hangup").mock(return_value=httpx.Response(200))
        response: Final = client_for(_OWNER).post(f"/v1/live/sessions/{token}/fork", json=_FORK_BODY)

    assert response.status_code == 503, response.text
    assert response.headers["x-should-retry"] == "false", "an SDK retry would create another fork"
    assert connector.upstream.sent == ['{"type": "session.close"}']
    assert not hangup.called, "the provider confirmed the close, so no hangup is needed"
    assert started_sidebands == [_LiveSession(session_id="live_forked", model="live-group", deployment_id="deployment-1")]


def test_a_socket_fork_never_passes_on_a_delegation_the_caller_may_not_use(
    client_for: _ClientFor, delegation_router: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _relay_through(monkeypatch, (_DELEGATING_STARTED,))
    token: Final = _session_token(_SESSION, _LOST_DELEGATED_ACCESS, stored=True)

    with client_for(_LOST_DELEGATED_ACCESS).websocket_connect(f"/v1/live/sessions/{token}/fork") as socket:
        socket.send_json({"type": "session.start", "session": {"instructions": "Continue"}})
        received, code = _frames_until_closed(socket)

    assert code == 1008
    assert all("session.started" not in frame for frame in received)


def test_a_socket_fork_passes_on_a_delegation_the_caller_may_use_under_its_proxy_name(
    client_for: _ClientFor, delegation_router: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _relay_through(monkeypatch, (_DELEGATING_STARTED,))
    token: Final = _session_token(_SESSION, _DELEGATED_ACCESS, stored=True)

    with client_for(_DELEGATED_ACCESS).websocket_connect(f"/v1/live/sessions/{token}/fork") as socket:
        socket.send_json({"type": "session.start", "session": {"instructions": "Continue"}})
        started: Final = socket.receive_json()

    assert started["session"]["delegation"]["responses"]["model"] == "gpt-delegated"
