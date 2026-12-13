"""Gnani ``/gnani/api/v1/tts`` passthrough WebSocket route: deployment pick, auth, credentials, frame pin, meter."""

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace
from typing import Final
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

import litellm
from litellm.constants import WEBSOCKET_CLOSE_REASON_MAX_BYTES
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy._lazy_features import LAZY_FEATURES, attach_lazy_features
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import cache_key_object
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
    _get_llm_router,
    _websocket_relay,
    gnani_tts_user_api_key_auth,
    gnani_tts_websocket_route,
    router,
)
from litellm.proxy.proxy_server import UserApiKeyCache
from litellm.proxy.utils import hash_token
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    WebSocketClientFrameAnswer,
    WebSocketRoutedDeployment,
    WebSocketSessionMeter,
)
from litellm.types.utils import CredentialItem
from tests.unit.proxy._prisma import prisma_with_empty_config

TTS_PATH: Final = "/gnani/api/v1/tts"
ALIAS: Final = "voice-alias"
PROVIDER_MODEL: Final = "timbre-v3.0"
RATE: Final = 2e-5
VIRTUAL_KEY: Final = "-".join(("sk", "only", "voice"))
MASTER_KEY: Final = "-".join(("sk", "master"))


@pytest.fixture(autouse=True)
def gnani_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GNANI_API_KEY", raising=False)
    monkeypatch.delenv("GNANI_API_BASE", raising=False)


class _FakeWebSocket:
    def __init__(self, query: str) -> None:
        self.url = SimpleNamespace(path=TTS_PATH, query=query)
        self.scope: dict[str, object] = {
            "type": "websocket",
            "path": TTS_PATH,
            "query_string": query.encode(),
            "headers": [],
        }
        self.headers: dict[str, str] = {}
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
    client_text_rewriter: Callable[[str], str | WebSocketClientFrameAnswer] | None
    client_binary_answer: WebSocketClientFrameAnswer | None
    model: str | None
    routed_deployment: WebSocketRoutedDeployment | None
    logs_upstream_frame: Callable[[Mapping[str, object]], bool] | None
    idle_close_seconds: float | None
    on_upstream_connect_failure: Callable[[Exception], Exception] | None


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
        client_text_rewriter: Callable[[str], str | WebSocketClientFrameAnswer] | None = None,
        client_binary_answer: WebSocketClientFrameAnswer | None = None,
        model: str | None = None,
        routed_deployment: WebSocketRoutedDeployment | None = None,
        logs_upstream_frame: Callable[[Mapping[str, object]], bool] | None = None,
        idle_close_seconds: float | None = None,
        on_upstream_connect_failure: Callable[[Exception], Exception] | None = None,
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
                client_text_rewriter=client_text_rewriter,
                client_binary_answer=client_binary_answer,
                model=model,
                routed_deployment=routed_deployment,
                logs_upstream_frame=logs_upstream_frame,
                idle_close_seconds=idle_close_seconds,
                on_upstream_connect_failure=on_upstream_connect_failure,
            )
        )


def _gnani_deployment(model_name: str = ALIAS, **litellm_params: object) -> Mapping[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {
            "model": f"gnani/{PROVIDER_MODEL}",
            "api_key": "gnani-deployment-key",
            "input_cost_per_character": RATE,
            **litellm_params,
        },
    }


def _router(*deployments: Mapping[str, object]) -> litellm.Router:
    return litellm.Router(model_list=[dict(deployment) for deployment in deployments])


async def _serve(
    query: str, llm_router: litellm.Router | None, user_api_key_dict: UserAPIKeyAuth | None = None
) -> tuple[_FakeWebSocket, _FakeRelay]:
    websocket: Final = _FakeWebSocket(query)
    relay: Final = _FakeRelay()
    await gnani_tts_websocket_route(
        websocket=websocket,
        user_api_key_dict=user_api_key_dict or UserAPIKeyAuth(),
        relay=relay,
        llm_router=llm_router,
    )
    return websocket, relay


def _only_call(relay: _FakeRelay) -> _RelayCall:
    assert len(relay.calls) == 1
    return relay.calls[0]


def _served_model_group(call: _RelayCall) -> str | None:
    return None if call.routed_deployment is None else call.routed_deployment.model_group


def test_gnani_tts_loads_and_relays_on_the_first_session_when_routes_are_lazy(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_DISABLE_LAZY_ROUTES", "false")
    relay: Final = _FakeRelay()
    app: Final = FastAPI()
    attach_lazy_features(app, tuple(feature for feature in LAZY_FEATURES if feature.name == "llm_passthrough"))
    app.dependency_overrides[gnani_tts_user_api_key_auth] = UserAPIKeyAuth
    app.dependency_overrides[_websocket_relay] = lambda: relay
    app.dependency_overrides[_get_llm_router] = lambda: _router(_gnani_deployment())

    with TestClient(app) as client, client.websocket_connect(f"{TTS_PATH}?model={ALIAS}"):
        pass

    assert [call.custom_headers for call in relay.calls] == [{"X-API-Key-ID": "gnani-deployment-key"}]


@pytest.mark.asyncio
async def test_gnani_tts_relays_to_gnani_with_the_deployment_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GNANI_TEST_DEPLOYMENT_KEY", "gnani-key-from-env-reference")
    caller: Final = UserAPIKeyAuth(api_key="hashed-virtual-key")
    websocket, relay = await _serve(
        f"model={ALIAS}",
        _router(_gnani_deployment(api_key="os.environ/GNANI_TEST_DEPLOYMENT_KEY")),
        caller,
    )

    call: Final = _only_call(relay)
    assert websocket.accepts == [None]
    assert (call.target, call.custom_headers) == (
        "wss://api.vachana.ai/api/v1/tts",
        {"X-API-Key-ID": "gnani-key-from-env-reference"},
    )
    assert (call.user_api_key_dict, call.forward_headers, call.endpoint, call.accept_websocket) == (
        caller,
        False,
        TTS_PATH,
        False,
    )
    assert (call.model, _served_model_group(call)) == (ALIAS, ALIAS)
    assert call.idle_close_seconds is not None and call.idle_close_seconds > 0


@pytest.mark.asyncio
async def test_gnani_tts_keeps_audio_out_of_the_session_log():
    frames: Final = (
        {"type": "start", "data": {"request_id": "r1"}},
        {"type": "audio", "data": {"audio": "UklGRg==", "chunk_index": 0, "is_final": False}},
        {"type": "complete", "data": {"audio": "", "is_final": True}},
        {"type": "error", "message": "text is required"},
    )

    _, relay = await _serve(f"model={ALIAS}", _router(_gnani_deployment()))

    keeps: Final = _only_call(relay).logs_upstream_frame
    assert keeps is not None
    assert [frame["type"] for frame in frames if keeps(frame)] == ["start", "complete", "error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_api_base", "env_api_base", "expected_target"),
    [
        pytest.param("https://gnani.internal/edge", None, "wss://gnani.internal/edge/api/v1/tts", id="deployment"),
        pytest.param(None, "http://localhost:9300", "ws://localhost:9300/api/v1/tts", id="environment"),
        pytest.param(
            "https://gnani.internal/edge", "http://localhost:9300", "wss://gnani.internal/edge/api/v1/tts", id="both"
        ),
    ],
)
async def test_gnani_tts_honours_the_configured_api_base(
    deployment_api_base: str | None, env_api_base: str | None, expected_target: str, monkeypatch: pytest.MonkeyPatch
):
    if env_api_base is not None:
        monkeypatch.setenv("GNANI_API_BASE", env_api_base)
    deployment: Final = (
        _gnani_deployment() if deployment_api_base is None else _gnani_deployment(api_base=deployment_api_base)
    )

    _, relay = await _serve(f"model={ALIAS}", _router(deployment))

    assert _only_call(relay).target == expected_target


@pytest.mark.asyncio
async def test_gnani_tts_uses_a_named_credential_like_the_rest_speech_path(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="gnani-shared",
                credential_values={"api_key": "credential-key", "api_base": "https://credential.gnani.example"},
                credential_info={},
            )
        ],
    )
    deployment: Final = _gnani_deployment(api_key=None, litellm_credential_name="gnani-shared")

    _, relay = await _serve(f"model={ALIAS}", _router(deployment))

    call: Final = _only_call(relay)
    assert (call.target, call.custom_headers) == (
        "wss://credential.gnani.example/api/v1/tts",
        {"X-API-Key-ID": "credential-key"},
    )


@pytest.mark.asyncio
async def test_gnani_tts_falls_back_to_the_environment_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GNANI_API_KEY", "gnani-environment-key")

    _, relay = await _serve(f"model={ALIAS}", _router(_gnani_deployment(api_key=None)))

    assert _only_call(relay).custom_headers == {"X-API-Key-ID": "gnani-environment-key"}


@pytest.mark.asyncio
async def test_gnani_tts_closes_without_relaying_when_no_key_is_configured():
    websocket, relay = await _serve(f"model={ALIAS}", _router(_gnani_deployment(api_key=None)))

    assert websocket.closed is not None
    assert websocket.closed[0] == 1011
    assert relay.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [
        pytest.param(_gnani_deployment(), id="provider prefix"),
        pytest.param(
            _gnani_deployment(model=PROVIDER_MODEL, custom_llm_provider="gnani"), id="custom_llm_provider param"
        ),
    ],
)
@pytest.mark.parametrize(
    "client_frame",
    [
        pytest.param({"text": "Namaste", "voice": "Shivani"}, id="model omitted"),
        pytest.param({"model": ALIAS, "text": "Namaste", "voice": "Shivani"}, id="alias named"),
        pytest.param({"model": "timbre-v2.0", "text": "Namaste", "voice": "Shivani"}, id="other model named"),
    ],
)
async def test_gnani_tts_pins_every_frame_to_the_deployment_model(
    deployment: Mapping[str, object], client_frame: Mapping[str, object]
):
    frame: Final = {**client_frame, "language": "en-IN", "audio_config": {"sample_rate": 22050, "container": "wav"}}

    _, relay = await _serve(f"model={ALIAS}", _router(deployment))

    rewriter: Final = _only_call(relay).client_text_rewriter
    assert rewriter is not None
    pinned: Final = rewriter(json.dumps(frame))
    assert isinstance(pinned, str)
    assert json.loads(pinned) == {**frame, "model": PROVIDER_MODEL}


@pytest.mark.asyncio
@pytest.mark.parametrize("letter", ["a", "\u0927"], ids=("latin", "devanagari"))
async def test_gnani_tts_answers_text_over_gnanis_length_cap_without_forwarding_it(letter: str):
    # docs.gnani.ai/api/TTS/tts-websocket.md caps text at 2,048 characters per message (read 2026-12-12)
    _, relay = await _serve(f"model={ALIAS}", _router(_gnani_deployment()))
    rewriter: Final = _only_call(relay).client_text_rewriter
    assert rewriter is not None

    at_cap: Final = rewriter(json.dumps({"text": letter * 2048}))
    over_cap: Final = rewriter(json.dumps({"text": letter * 2049}))

    assert isinstance(at_cap, str)
    assert json.loads(at_cap) == {"text": letter * 2048, "model": PROVIDER_MODEL}
    assert isinstance(over_cap, WebSocketClientFrameAnswer)
    assert json.loads(over_cap.text)["type"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "rate"),
    [
        pytest.param(_gnani_deployment(input_cost_per_character=3e-5), 3e-5, id="litellm_params price"),
        pytest.param(
            {**_gnani_deployment(input_cost_per_character=None), "model_info": {"input_cost_per_character": 4e-5}},
            4e-5,
            id="model_info price",
        ),
    ],
)
async def test_gnani_tts_meters_text_characters_across_syntheses_at_the_deployment_rate(
    deployment: Mapping[str, object], rate: float
):
    texts: Final = ("Namaste, how are you?", "<laugh> Theek hai", "धन्यवाद")
    frames: Final = (
        *(json.dumps({"model": ALIAS, "text": text, "voice": "Shivani"}) for text in texts),
        "not a synthesis",
        json.dumps({"voice": "Shivani"}),
    )

    _, relay = await _serve(f"model={ALIAS}", _router(deployment))

    meter: Final = _only_call(relay).meter
    assert meter is not None
    total: Final = sum(meter.measure(frame) for frame in frames)
    usage: Final = meter.price(total)
    assert total == sum(len(text) for text in texts)
    assert (usage.model, usage.custom_llm_provider) == (PROVIDER_MODEL, "gnani")
    assert usage.response_cost == pytest.approx(total * rate)


@pytest.mark.asyncio
async def test_gnani_tts_spreads_sessions_across_the_alias_deployments():
    llm_router: Final = _router(
        _gnani_deployment(api_key="gnani-key-a"),
        _gnani_deployment(api_key="gnani-key-b"),
    )

    relays: Final = [(await _serve(f"model={ALIAS}", llm_router))[1] for _ in range(32)]

    assert {_only_call(relay).custom_headers["X-API-Key-ID"] for relay in relays} == {"gnani-key-a", "gnani-key-b"}


@pytest.mark.asyncio
async def test_gnani_tts_stops_picking_a_deployment_whose_upstream_never_connects_for_its_own_cooldown():
    llm_router: Final = litellm.Router(
        model_list=[
            dict(_gnani_deployment(api_key="gnani-unreachable-key", cooldown_time=300)),
            dict(_gnani_deployment(api_key="gnani-working-key")),
        ],
        allowed_fails=1,
        cooldown_time=0.1,
    )
    failed_connects = 0
    while failed_connects < 2:
        call = _only_call((await _serve(f"model={ALIAS}", llm_router))[1])
        if call.custom_headers["X-API-Key-ID"] == "gnani-unreachable-key":
            assert call.on_upstream_connect_failure is not None
            _ = call.on_upstream_connect_failure(ConnectionRefusedError(111, "Connect call failed"))
            failed_connects += 1
    await asyncio.sleep(0.5)

    relays: Final = [(await _serve(f"model={ALIAS}", llm_router))[1] for _ in range(16)]

    assert {_only_call(relay).custom_headers["X-API-Key-ID"] for relay in relays} == {"gnani-working-key"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("connect_failure", "logged_error", "still_served"),
    [
        pytest.param(
            InvalidStatus(Response(401, "Unauthorized", Headers())),
            litellm.AuthenticationError,
            False,
            id="gnani_rejects_the_key",
        ),
        pytest.param(
            ConnectionRefusedError(111, "Connect call failed"),
            litellm.InternalServerError,
            True,
            id="upstream_unreachable",
        ),
    ],
)
async def test_gnani_tts_logs_and_cools_a_lone_deployment_on_a_failed_connect_as_rest_speech_does(
    connect_failure: Exception, logged_error: type[Exception], still_served: bool
):
    llm_router: Final = _router(_gnani_deployment())
    call: Final = _only_call((await _serve(f"model={ALIAS}", llm_router))[1])
    assert call.on_upstream_connect_failure is not None
    logged: Final = call.on_upstream_connect_failure(connect_failure)

    websocket, relay = await _serve(f"model={ALIAS}", llm_router)

    assert (type(logged), len(relay.calls), websocket.closed) == (
        logged_error,
        *((1, None) if still_served else (0, (1008, f"No deployment is available for model '{ALIAS}'"))),
    )


def _team_deployment() -> Mapping[str, object]:
    return {
        **_gnani_deployment(model_name="team-voice-deployment", api_key="gnani-team-key"),
        "model_info": {"team_id": "team-voice", "team_public_model_name": ALIAS},
    }


@pytest.mark.asyncio
async def test_gnani_tts_resolves_a_team_only_deployment_for_the_keys_team():
    websocket, relay = await _serve(f"model={ALIAS}", _router(_team_deployment()), UserAPIKeyAuth(team_id="team-voice"))

    assert websocket.closed is None
    assert _only_call(relay).custom_headers == {"X-API-Key-ID": "gnani-team-key"}


@pytest.mark.asyncio
async def test_gnani_tts_keeps_a_team_only_deployment_from_keys_outside_the_team():
    websocket, relay = await _serve(f"model={ALIAS}", _router(_team_deployment()), UserAPIKeyAuth(team_id="team-other"))

    assert websocket.closed is not None
    assert websocket.closed[0] == 1008
    assert relay.calls == []


@pytest.mark.asyncio
async def test_gnani_tts_picks_the_deployment_tagged_for_the_keys_tags():
    llm_router: Final = litellm.Router(
        model_list=[
            dict(_gnani_deployment(api_key="gnani-team-a-key", tags=["team-a"])),
            dict(_gnani_deployment(api_key="gnani-team-b-key", tags=["team-b"])),
        ],
        enable_tag_filtering=True,
    )
    caller: Final = UserAPIKeyAuth(metadata={"tags": ["team-a"]})

    served_keys: Final = [
        _only_call((await _serve(f"model={ALIAS}", llm_router, caller))[1]).custom_headers["X-API-Key-ID"]
        for _ in range(10)
    ]

    assert set(served_keys) == {"gnani-team-a-key"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_hook", "refused"),
    [
        pytest.param(GuardrailEventHooks.pre_call, True, id="pre_call"),
        pytest.param(GuardrailEventHooks.during_call, True, id="during_call"),
        pytest.param(GuardrailEventHooks.post_call, False, id="post_call"),
    ],
)
async def test_gnani_tts_refuses_a_session_whose_input_guardrails_would_never_see_its_frames(
    monkeypatch: pytest.MonkeyPatch, event_hook: GuardrailEventHooks, refused: bool
):
    monkeypatch.setattr(
        litellm, "callbacks", [CustomGuardrail(guardrail_name="blocks-words", event_hook=event_hook, default_on=True)]
    )

    websocket, relay = await _serve(f"model={ALIAS}", _router(_gnani_deployment()))

    assert (websocket.closed, len(relay.calls)) == (
        ((1008, "Guardrails are not supported on Gnani TTS sockets"), 0) if refused else (None, 1)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_guardrails", "refused"),
    [
        pytest.param(["blocks-words"], True, id="guarded deployment"),
        pytest.param(["other-guardrail"], False, id="deployment guarded by another guardrail"),
        pytest.param(None, False, id="unguarded deployment"),
    ],
)
async def test_gnani_tts_refuses_a_session_whose_deployment_carries_an_input_guardrail(
    monkeypatch: pytest.MonkeyPatch, deployment_guardrails: list[str] | None, refused: bool
):
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [CustomGuardrail(guardrail_name="blocks-words", event_hook=GuardrailEventHooks.pre_call, default_on=False)],
    )

    websocket, relay = await _serve(f"model={ALIAS}", _router(_gnani_deployment(guardrails=deployment_guardrails)))

    assert (websocket.closed, len(relay.calls)) == (
        ((1008, "Guardrails are not supported on Gnani TTS sockets"), 0) if refused else (None, 1)
    )


def _team_with_its_own_gnani_credential(
    monkeypatch: pytest.MonkeyPatch, router_settings: Mapping[str, object] | None = None
) -> UserAPIKeyAuth:
    monkeypatch.setattr(litellm, "enable_model_config_credential_overrides", True)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="team-gnani",
                credential_values={"api_key": "gnani-team-key", "api_base": "https://team.gnani.example"},
                credential_info={},
            )
        ],
    )
    return UserAPIKeyAuth(
        team_id="team-voice",
        team_metadata={"model_config": {ALIAS: {"gnani": {"litellm_credentials": "team-gnani"}}}},
        router_settings=router_settings,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "router_settings"),
    [
        pytest.param(ALIAS, None, id="model group"),
        pytest.param("narrator", {"model_group_alias": {"narrator": ALIAS}}, id="key router_settings alias"),
    ],
)
async def test_gnani_tts_sends_the_teams_model_config_credential_as_rest_speech_does(
    monkeypatch: pytest.MonkeyPatch, requested: str, router_settings: Mapping[str, object] | None
):
    caller: Final = _team_with_its_own_gnani_credential(monkeypatch, router_settings)

    _, relay = await _serve(f"model={requested}", _router(_gnani_deployment()), caller)

    call: Final = _only_call(relay)
    assert (call.target, call.custom_headers) == (
        "wss://team.gnani.example/api/v1/tts",
        {"X-API-Key-ID": "gnani-team-key"},
    )


@pytest.mark.asyncio
async def test_gnani_tts_keeps_serving_other_keys_when_gnani_rejects_a_teams_own_credential(
    monkeypatch: pytest.MonkeyPatch,
):
    llm_router: Final = _router(_gnani_deployment())
    team_call: Final = _only_call(
        (await _serve(f"model={ALIAS}", llm_router, _team_with_its_own_gnani_credential(monkeypatch)))[1]
    )
    assert team_call.on_upstream_connect_failure is not None
    logged: Final = team_call.on_upstream_connect_failure(InvalidStatus(Response(401, "Unauthorized", Headers())))

    websocket, relay = await _serve(f"model={ALIAS}", llm_router)

    assert (type(logged), len(relay.calls), websocket.closed) == (litellm.AuthenticationError, 1, None)


@pytest.mark.asyncio
async def test_gnani_tts_logs_a_teams_own_credential_session_under_its_own_deployment_id_as_rest_speech_does(
    monkeypatch: pytest.MonkeyPatch,
):
    llm_router: Final = _router({**_gnani_deployment(), "model_info": {"id": "gnani-deployment-1"}})
    caller: Final = _team_with_its_own_gnani_credential(monkeypatch)

    routed: Final = [
        _only_call((await _serve(f"model={ALIAS}", llm_router, caller))[1]).routed_deployment for _ in range(2)
    ]

    assert routed[0] is not None and routed[1] is not None
    assert routed[0].model_info["id"] not in (None, "gnani-deployment-1")
    assert routed[0].model_info["id"] == routed[1].model_info["id"]
    assert routed[0].model_info["original_model_id"] == "gnani-deployment-1"


@pytest.mark.asyncio
async def test_gnani_tts_counts_each_session_against_the_deployments_rpm():
    llm_router: Final = litellm.Router(model_list=[dict(_gnani_deployment(rpm=1))], routing_strategy="usage-based-routing-v2")

    served: Final = [await _serve(f"model={ALIAS}", llm_router) for _ in range(2)]

    assert [(len(relay.calls), websocket.closed) for websocket, relay in served] == [
        (1, None),
        (0, (1008, f"The deployments for '{ALIAS}' are over their rate limit, try again shortly")),
    ]


@pytest.mark.asyncio
async def test_gnani_tts_refuses_a_key_whose_enforced_params_a_socket_cannot_send(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)

    websocket, relay = await _serve(
        f"model={ALIAS}", _router(_gnani_deployment()), UserAPIKeyAuth(metadata={"enforced_params": ["user"]})
    )

    assert websocket.closed is not None
    assert websocket.closed[0] == 1008
    assert "param=user" in websocket.closed[1]
    assert websocket.closed[1].endswith("request body.")
    assert len(websocket.closed[1].encode()) <= WEBSOCKET_CLOSE_REASON_MAX_BYTES
    assert relay.calls == []


@pytest.mark.asyncio
async def test_gnani_tts_answers_a_binary_frame_with_a_gnani_style_error_event():
    _, relay = await _serve(f"model={ALIAS}", _router(_gnani_deployment()))

    answer: Final = _only_call(relay).client_binary_answer
    assert answer is not None
    assert json.loads(answer.text)["type"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "caller",
    [
        pytest.param(UserAPIKeyAuth(aliases={"narrator": ALIAS}), id="key alias"),
        pytest.param(UserAPIKeyAuth(team_model_aliases={"narrator": ALIAS}), id="team alias"),
        pytest.param(
            UserAPIKeyAuth(router_settings={"model_group_alias": {"narrator": ALIAS}}), id="key router_settings alias"
        ),
        pytest.param(
            UserAPIKeyAuth(
                aliases={"narrator": "storyteller"}, router_settings={"model_group_alias": {"storyteller": ALIAS}}
            ),
            id="key alias then router_settings alias",
        ),
    ],
)
async def test_gnani_tts_routes_a_callers_model_alias_to_its_target(caller: UserAPIKeyAuth):
    websocket, relay = await _serve("model=narrator", _router(_gnani_deployment()), caller)

    call: Final = _only_call(relay)
    assert websocket.closed is None
    assert call.custom_headers == {"X-API-Key-ID": "gnani-deployment-key"}
    assert (call.model, _served_model_group(call)) == ("narrator", ALIAS)


@pytest.mark.asyncio
async def test_gnani_tts_logs_the_session_against_the_deployment_the_router_picked():
    websocket, relay = await _serve(
        f"model={ALIAS}", _router({**_gnani_deployment(), "model_info": {"id": "gnani-deployment-1"}})
    )

    routed: Final = _only_call(relay).routed_deployment
    assert websocket.closed is None
    assert routed is not None
    assert (routed.model_group, routed.model_info.get("id"), routed.custom_llm_provider) == (
        ALIAS,
        "gnani-deployment-1",
        "gnani",
    )


def _openai_deployment() -> Mapping[str, object]:
    return {
        "model_name": ALIAS,
        "litellm_params": {"model": "openai/gpt-4o-mini-tts", "api_key": "openai-deployment-key"},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "deployments", "reason_names"),
    [
        pytest.param("", (_gnani_deployment(),), "?model=", id="model query missing"),
        pytest.param("model=", (_gnani_deployment(),), "?model=", id="model query empty"),
        pytest.param("model=unknown-voice", (_gnani_deployment(),), "unknown-voice", id="unknown alias"),
        pytest.param(f"model={ALIAS}", (_openai_deployment(),), "Gnani", id="non-gnani alias"),
        pytest.param(
            f"model={ALIAS}",
            (_gnani_deployment(input_cost_per_character=None),),
            "input_cost_per_character",
            id="unpriced deployment",
        ),
    ],
)
async def test_gnani_tts_refuses_sessions_it_cannot_route_or_price(
    query: str, deployments: Sequence[Mapping[str, object]], reason_names: str
):
    websocket, relay = await _serve(query, _router(*deployments))

    assert websocket.closed is not None
    assert websocket.closed[0] == 1008
    assert reason_names in websocket.closed[1]
    assert relay.calls == []


@pytest.mark.asyncio
async def test_gnani_tts_refuses_when_the_proxy_has_no_router():
    websocket, relay = await _serve(f"model={ALIAS}", None)

    assert websocket.closed is not None
    assert websocket.closed[0] == 1008
    assert relay.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [
        pytest.param(None, id="unknown alias"),
        pytest.param(_openai_deployment(), id="non-gnani alias"),
        pytest.param(_gnani_deployment(input_cost_per_character=None), id="unpriced deployment"),
    ],
)
async def test_gnani_tts_refusal_for_a_long_alias_fits_a_close_frame(deployment: Mapping[str, object] | None):
    long_alias: Final = "v" * 300
    deployments: Final = () if deployment is None else ({**deployment, "model_name": long_alias},)

    websocket, relay = await _serve(f"model={long_alias}", _router(_gnani_deployment(), *deployments))

    assert websocket.closed is not None
    assert websocket.closed[0] == 1008
    assert len(websocket.closed[1].encode()) <= WEBSOCKET_CLOSE_REASON_MAX_BYTES
    assert relay.calls == []


async def _cache_restricted_key(virtual_key: str, models: list[str]) -> UserApiKeyCache:
    cache: Final = UserApiKeyCache()
    await cache_key_object(
        hashed_token=hash_token(virtual_key),
        user_api_key_obj=UserAPIKeyAuth(token=hash_token(virtual_key), models=models),
        user_api_key_cache=cache,
        proxy_logging_obj=None,
    )
    return cache


def _app(relay: _FakeRelay, llm_router: litellm.Router) -> FastAPI:
    app: Final = FastAPI()
    app.include_router(router)
    app.dependency_overrides[_websocket_relay] = lambda: relay
    app.dependency_overrides[_get_llm_router] = lambda: llm_router
    return app


@pytest.mark.parametrize(
    ("alias", "expect_relay"),
    [pytest.param(ALIAS, True, id="allowed alias"), pytest.param("other-voice", False, id="denied alias")],
)
def test_gnani_tts_opens_only_for_a_virtual_key_allowed_the_alias(
    alias: str, expect_relay: bool, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "max_budget", 0.0)
    cache: Final = asyncio.run(_cache_restricted_key(VIRTUAL_KEY, [ALIAS]))
    relay: Final = _FakeRelay()
    client: Final = TestClient(
        _app(relay, _router(_gnani_deployment(), _gnani_deployment(model_name="other-voice", api_key="other-key")))
    )
    headers: Final = {"Authorization": f"Bearer {VIRTUAL_KEY}"}

    with patch.multiple(  # test-quality-ok: the real key auth path reads these proxy_server globals and has no injection seam
        "litellm.proxy.proxy_server",
        master_key=MASTER_KEY,
        prisma_client=prisma_with_empty_config(),
        user_api_key_cache=cache,
        llm_model_list=None,
        llm_router=None,
    ):
        if expect_relay:
            with client.websocket_connect(f"{TTS_PATH}?model={alias}", headers=headers):
                pass
            assert [call.custom_headers for call in relay.calls] == [{"X-API-Key-ID": "gnani-deployment-key"}]
            return
        with pytest.raises(WebSocketDisconnect) as disconnect:
            with client.websocket_connect(f"{TTS_PATH}?model={alias}", headers=headers):
                pass

    assert disconnect.value.code == 1008
    assert relay.calls == []
