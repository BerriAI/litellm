"""Gradium ``/api/speech/tts`` passthrough WebSocket route: registration, auth, credential injection, target URL."""

import asyncio
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace
from typing import Final
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocketDisconnect

import litellm
from litellm.constants import WEBSOCKET_CLOSE_REASON_MAX_BYTES
from litellm.litellm_core_utils.get_model_cost_map import ModelCostMapReloaded, install_model_cost_map
from litellm.llms.gradium.common_utils import GradiumTTSSession, gradium_tts_logs_upstream_frame
from litellm.proxy._lazy_features import LAZY_FEATURES
from litellm.proxy._types import LiteLLMRoutes, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import cache_key_object
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
    _websocket_relay,
    gradium_tts_websocket_route,
    router,
)
from litellm.proxy.proxy_server import UserApiKeyCache
from litellm.proxy.utils import hash_token
from litellm.router import Router
from litellm.types.passthrough_endpoints.pass_through_endpoints import WebSocketSessionMeter
from tests.unit.proxy._prisma import prisma_with_empty_config

TTS_PATH: Final = "/gradium/api/speech/tts"
EU_TARGET: Final = "wss://eu.api.gradium.ai/api/speech/tts"
VIRTUAL_KEY: Final = "-".join(("sk", "virtual"))
MASTER_KEY: Final = "-".join(("sk", "master"))
PASS_THROUGH_DEPLOYMENT: Final[Mapping[str, object]] = MappingProxyType(
    {"api_key": "gradium-provider-key", "api_base": "https://eu.api.gradium.ai", "use_in_pass_through": True}
)
UNCONFIGURED_REASON: Final = (
    "Gradium pass-through needs a Gradium deployment with api_key, api_base, and use_in_pass_through: true"
)

pytestmark: Final = pytest.mark.usefixtures("local_model_cost_map")


class _FakeWebSocket:
    def __init__(self, query: str = "") -> None:
        self.url = SimpleNamespace(path=TTS_PATH, query=query)
        self.headers = {"authorization": f"Bearer {VIRTUAL_KEY}", "x-api-key": "sent-by-the-caller"}
        self.accepts: list[str | None] = []
        self.closed: tuple[int, str] | None = None

    async def accept(self, subprotocol: str | None = None) -> None:
        self.accepts.append(subprotocol)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed = (code, reason)


@dataclass(frozen=True, slots=True)
class _RelayCall:
    target: str
    custom_headers: Mapping[str, str]
    user_api_key_dict: UserAPIKeyAuth
    forward_headers: bool
    endpoint: str
    accept_websocket: bool
    meter: WebSocketSessionMeter | None
    client_frame_refusal: Callable[[str | bytes], str | None] | None
    logs_upstream_frame: Callable[[Mapping[str, object]], bool] | None


class _FakeRelay:
    def __init__(self) -> None:
        self.calls: list[_RelayCall] = []

    async def __call__(
        self,
        *,
        websocket: object,
        target: str,
        custom_headers: dict[str, str],
        user_api_key_dict: UserAPIKeyAuth,
        forward_headers: bool,
        endpoint: str,
        accept_websocket: bool,
        meter: WebSocketSessionMeter | None = None,
        client_frame_refusal: Callable[[str | bytes], str | None] | None = None,
        logs_upstream_frame: Callable[[Mapping[str, object]], bool] | None = None,
    ) -> None:
        self.calls.append(
            _RelayCall(
                target=target,
                custom_headers=MappingProxyType(dict(custom_headers)),
                user_api_key_dict=user_api_key_dict,
                forward_headers=forward_headers,
                endpoint=endpoint,
                accept_websocket=accept_websocket,
                meter=meter,
                client_frame_refusal=client_frame_refusal,
                logs_upstream_frame=logs_upstream_frame,
            )
        )


async def _serve(websocket: _FakeWebSocket, user_api_key_dict: UserAPIKeyAuth | None = None) -> _FakeRelay:
    relay: Final = _FakeRelay()
    await gradium_tts_websocket_route(
        websocket=websocket,
        user_api_key_dict=user_api_key_dict or UserAPIKeyAuth(),
        relay=relay,
    )
    return relay


def _configure_gradium(
    monkeypatch: pytest.MonkeyPatch, litellm_params: Mapping[str, object] = PASS_THROUGH_DEPLOYMENT
) -> None:
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[{"model_name": "gradium-tts", "litellm_params": {"model": "gradium/default", **litellm_params}}]
        ),
    )


def _setup(model_name: str) -> str:
    return json.dumps({"type": "setup", "model_name": model_name, "voice_id": "voice-1"})


def test_gradium_tts_websocket_route_is_a_lazily_loaded_mapped_pass_through_route() -> None:
    """The route must be reachable before the passthrough module is imported and must be authed and billed as a
    mapped pass-through route like the other provider prefixes."""
    feature: Final = next(feature for feature in LAZY_FEATURES if feature.name == "llm_passthrough")

    assert TTS_PATH in {route.path for route in router.routes if isinstance(route, WebSocketRoute)}
    assert feature.matches(TTS_PATH)
    assert any(TTS_PATH.startswith(prefix) for prefix in LiteLLMRoutes.mapped_pass_through_routes.value)


@pytest.mark.asyncio
async def test_gradium_tts_relays_with_provider_auth_and_meters_the_session(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_gradium(monkeypatch)
    websocket: Final = _FakeWebSocket("token=caller-token")
    caller: Final = UserAPIKeyAuth(api_key=VIRTUAL_KEY, team_id="team-tts")
    session: Final = GradiumTTSSession("default", litellm.model_cost["gradium/default"]["input_cost_per_character"])

    relay: Final = await _serve(websocket, caller)

    assert [
        (
            call.target,
            call.custom_headers,
            call.user_api_key_dict,
            call.forward_headers,
            call.endpoint,
            call.accept_websocket,
            call.meter,
            call.logs_upstream_frame,
        )
        for call in relay.calls
    ] == [
        (
            EU_TARGET,
            MappingProxyType({"x-api-key": "gradium-provider-key"}),
            caller,
            False,
            TTS_PATH,
            False,
            session,
            gradium_tts_logs_upstream_frame,
        )
    ]
    assert websocket.accepts == [None]
    assert websocket.closed is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "allowed_setup", "refused_setup"),
    [
        pytest.param("", _setup("default"), _setup("gradium-tts-beta"), id="default model"),
        pytest.param("model=gradium-tts-beta", _setup("gradium-tts-beta"), _setup("default"), id="named model"),
    ],
)
async def test_gradium_tts_holds_the_session_to_the_model_it_was_opened_for(
    query: str, allowed_setup: str, refused_setup: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_gradium(monkeypatch)

    relay: Final = await _serve(_FakeWebSocket(query))

    refusals: Final = [call.client_frame_refusal for call in relay.calls if call.client_frame_refusal is not None]
    assert [refusal(allowed_setup) for refusal in refusals] == [None]
    assert [refusal(refused_setup) is not None for refusal in refusals] == [True]


@pytest.mark.asyncio
async def test_gradium_tts_bills_at_the_connect_time_rate_after_a_cost_map_reload_drops_the_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_gradium(monkeypatch)
    rate: Final = litellm.model_cost["gradium/default"]["input_cost_per_character"]

    relay: Final = await _serve(_FakeWebSocket())
    meters: Final = [call.meter for call in relay.calls if call.meter is not None]
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
    reloaded: Final = {key: row for key, row in litellm.model_cost.items() if key != "gradium/default"}
    assert isinstance(install_model_cost_map(json.dumps(reloaded).encode()), ModelCostMapReloaded)

    assert [meter.price(47).response_cost for meter in meters] == [47 * rate]


@pytest.mark.asyncio
async def test_gradium_tts_takes_key_and_base_from_the_pass_through_deployment_and_not_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRADIUM_API_KEY", "environment-provider-key")
    _configure_gradium(
        monkeypatch,
        {"api_key": "deployment-provider-key", "api_base": "https://us.api.gradium.ai", "use_in_pass_through": True},
    )

    relay: Final = await _serve(_FakeWebSocket())

    assert [(call.target, call.custom_headers) for call in relay.calls] == [
        ("wss://us.api.gradium.ai/api/speech/tts", MappingProxyType({"x-api-key": "deployment-provider-key"}))
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "litellm_params",
    [
        pytest.param(
            {"api_key": "gradium-provider-key", "api_base": "https://eu.api.gradium.ai"},
            id="not marked for pass-through",
        ),
        pytest.param({"api_key": "gradium-provider-key", "use_in_pass_through": True}, id="no api_base"),
        pytest.param({"api_base": "https://eu.api.gradium.ai", "use_in_pass_through": True}, id="no api_key"),
    ],
)
async def test_gradium_tts_closes_cleanly_without_a_complete_pass_through_deployment(
    litellm_params: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key in the environment is not enough, since Gradium has no default host to send it to. The socket is accepted
    first, because a close before the handshake reaches the client as a bare HTTP 403 that reads like a refused key."""
    monkeypatch.setenv("GRADIUM_API_KEY", "environment-provider-key")
    _configure_gradium(monkeypatch, litellm_params)
    websocket: Final = _FakeWebSocket()

    relay: Final = await _serve(websocket)

    assert relay.calls == []
    assert websocket.accepts == [None]
    assert websocket.closed == (1011, UNCONFIGURED_REASON)
    assert len(UNCONFIGURED_REASON.encode()) <= WEBSOCKET_CLOSE_REASON_MAX_BYTES


@pytest.mark.asyncio
async def test_gradium_tts_refuses_models_it_cannot_price(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_gradium(monkeypatch)
    websocket: Final = _FakeWebSocket("model=a-model-the-cost-map-does-not-price")

    relay: Final = await _serve(websocket)

    assert relay.calls == []
    assert websocket.closed is not None
    assert websocket.closed[0] == 1008
    assert "gradium/a-model-the-cost-map-does-not-price" in websocket.closed[1]


@pytest.mark.asyncio
async def test_gradium_tts_refusal_for_a_long_unpriced_model_fits_a_close_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_gradium(monkeypatch)
    websocket: Final = _FakeWebSocket(f"model={'m' * 200}")

    await _serve(websocket)

    assert websocket.closed is not None
    assert (websocket.closed[0], len(websocket.closed[1].encode())) == (1008, WEBSOCKET_CLOSE_REASON_MAX_BYTES)


def _app_with_relay(relay: _FakeRelay) -> FastAPI:
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[_websocket_relay] = lambda: relay
    return app


async def _cache_restricted_key(virtual_key: str, models: list[str]) -> UserApiKeyCache:
    cache: Final = UserApiKeyCache()
    await cache_key_object(
        hashed_token=hash_token(virtual_key),
        user_api_key_obj=UserAPIKeyAuth(token=hash_token(virtual_key), models=models),
        user_api_key_cache=cache,
        proxy_logging_obj=None,
    )
    return cache


def _connect_with_a_key_allowed_only(models: list[str], query: str, relay: _FakeRelay) -> None:
    cache: Final = asyncio.run(_cache_restricted_key(VIRTUAL_KEY, models))
    client: Final = TestClient(_app_with_relay(relay))
    with patch.multiple(  # test-quality-ok: the real key auth path reads these proxy_server globals and has no injection seam
        "litellm.proxy.proxy_server",
        master_key=MASTER_KEY,
        prisma_client=prisma_with_empty_config(),
        user_api_key_cache=cache,
        llm_model_list=None,
    ):
        with client.websocket_connect(f"{TTS_PATH}?{query}", headers={"Authorization": f"Bearer {VIRTUAL_KEY}"}):
            pass


@pytest.mark.parametrize(
    ("models", "query"),
    [
        pytest.param(["gradium/default"], "", id="default model implied"),
        pytest.param(["gradium/default"], "model=default", id="default model named"),
        pytest.param(["gradium/gradium-tts-beta"], "model=gradium-tts-beta", id="another model named"),
    ],
)
def test_gradium_tts_relays_for_a_key_allowed_the_model_it_connects_for(
    models: list[str], query: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_gradium(monkeypatch)
    monkeypatch.setattr(litellm, "max_budget", 0.0)
    relay: Final = _FakeRelay()

    _connect_with_a_key_allowed_only(models, query, relay)

    assert [(call.target, call.endpoint) for call in relay.calls] == [(EU_TARGET, TTS_PATH)]


@pytest.mark.parametrize(
    ("models", "query"),
    [
        pytest.param(["gradium/gradium-tts-beta"], "", id="default model implied"),
        pytest.param(["gradium/default"], "model=gradium-tts-beta", id="another model named"),
        pytest.param(["default"], "", id="a bare name grants no gradium model"),
    ],
)
def test_gradium_tts_refuses_a_key_that_is_not_allowed_the_model_it_connects_for(
    models: list[str], query: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _configure_gradium(monkeypatch)
    monkeypatch.setattr(litellm, "max_budget", 0.0)
    relay: Final = _FakeRelay()

    with pytest.raises(WebSocketDisconnect) as disconnect:
        _connect_with_a_key_allowed_only(models, query, relay)

    assert disconnect.value.code == 1008
    assert relay.calls == []


def test_gradium_tts_rejects_connections_without_a_litellm_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_gradium(monkeypatch)
    relay: Final = _FakeRelay()
    client: Final = TestClient(_app_with_relay(relay))

    with pytest.raises(WebSocketDisconnect) as disconnect:
        with client.websocket_connect(TTS_PATH):
            pass

    assert disconnect.value.code == 1008
    assert relay.calls == []
