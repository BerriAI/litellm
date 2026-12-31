"""Wire-level integration tests for dynamic GitHub Copilot /models discovery."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import pytest
import yaml
from integration._support import device_login
from integration._support.client import (
    JSON_OBJECT,
    Gateway,
    gateway_from_environment,
    list_value,
    object_value,
    string_value,
)
from integration._support.process import OwnedState, graceful_stop_seconds, owned_proxy_process
from integration._support.wire import Reply, Request
from pydantic import JsonValue

pytestmark: Final = pytest.mark.timeout(2 * graceful_stop_seconds() + 180)

_CONTROL_MODEL: Final = "copilot-discovery-control"
_OPT_OUT_WILDCARD: Final = "opt-out-copilot/*"
_SHARED_WILDCARD: Final = "shared-copilot/*"
_SHARED_TOKEN: Final = "scripted-copilot-shared-discovery-token"
_USER_A_TOKEN: Final = "scripted-copilot-user-a-token"
_USER_B_TOKEN: Final = "scripted-copilot-user-b-token"
_BYOK_SHARED: Final = "acme-corp/my-byok/claude-sonnet-4"
_BYOK_USER_A: Final = "acme-corp/byok-a/claude-sonnet-4"
_UTILITY_MODEL: Final = "gpt-4o-mini-utility"
_RELOAD_SECONDS: Final = 5

_CATALOG_BY_TOKEN: Final[Mapping[str, tuple[Mapping[str, JsonValue], ...]]] = MappingProxyType(
    {
        _SHARED_TOKEN: (
            {"id": "gpt-4.1", "model_picker_enabled": True, "capabilities": {"type": "chat"}},
            {"id": _BYOK_SHARED, "model_picker_enabled": True, "capabilities": {"type": "chat"}},
            {"id": _UTILITY_MODEL, "model_picker_enabled": False, "capabilities": {"type": "chat"}},
            {"id": "text-embedding-3-small", "model_picker_enabled": False, "capabilities": {"type": "embeddings"}},
            {"id": "text-embedding-3-large", "model_picker_enabled": True, "capabilities": {"type": "embeddings"}},
        ),
        _USER_A_TOKEN: (
            {"id": "claude-opus-4", "model_picker_enabled": True, "capabilities": {"type": "chat"}},
            {"id": _BYOK_USER_A, "model_picker_enabled": True, "capabilities": {"type": "chat"}},
            {"id": _UTILITY_MODEL, "model_picker_enabled": False, "capabilities": {"type": "chat"}},
            {"id": "text-embedding-3-small", "model_picker_enabled": False, "capabilities": {"type": "embeddings"}},
        ),
        _USER_B_TOKEN: (
            {"id": "gpt-4.1", "model_picker_enabled": True, "capabilities": {"type": "chat"}},
        ),
    }
)


def _json_reply(status: int, body: Mapping[str, JsonValue]) -> Reply:
    return Reply(status=status, body=json.dumps(dict(body)).encode())


def _copilot_wire_responder(request: Request) -> Reply:
    token: Final = request.headers.get("authorization", "").removeprefix("Bearer ")
    if token not in _CATALOG_BY_TOKEN:
        return _json_reply(401, {"error": "unauthorized"})
    path: Final = urlsplit(request.target).path
    if request.method == "GET" and path == "/models":
        if request.headers.get("copilot-integration-id") != "vscode-chat":
            return _json_reply(403, {"error": "missing copilot-integration-id"})
        return _json_reply(200, {"object": "list", "data": list(_CATALOG_BY_TOKEN[token])})
    if request.method == "POST" and path == "/chat/completions":
        body: Final = JSON_OBJECT.validate_json(request.body)
        model: Final = string_value(body["model"])
        return _json_reply(
            200,
            {
                "id": f"chatcmpl-{uuid4().hex}",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"reply-from-{model}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
            },
        )
    return _json_reply(404, {"error": f"unexpected {request.method} {path}"})


def _multi_user_auth_responder(tokens_to_issue: tuple[tuple[str, str], ...]) -> Callable[[Request], Reply]:
    lock: Final = threading.Lock()
    issued_index: Final[list[int]] = [0]
    device_codes: Final[dict[str, str]] = {}
    logins_by_token: Final = {token: login for token, login in tokens_to_issue}

    def respond(request: Request) -> Reply:
        host: Final = request.headers.get("host", "")
        path: Final = urlsplit(request.target).path
        if host == device_login.GITHUB_HOST and request.method == "POST" and path == "/login/device/code":
            with lock:
                idx = issued_index[0]
                if idx >= len(tokens_to_issue):
                    return _json_reply(503, {"error": "no device login scripted"})
                issued_index[0] = idx + 1
                code = f"device-code-{idx}"
                device_codes[code] = tokens_to_issue[idx][0]
            return _json_reply(
                200,
                {
                    "device_code": code,
                    "user_code": f"CODE-{idx}",
                    "verification_uri": "https://github.com/login/device",
                    "expires_in": 900,
                    "interval": 5,
                },
            )
        if host == device_login.GITHUB_HOST and request.method == "POST" and path == "/login/oauth/access_token":
            body: Final = JSON_OBJECT.validate_json(request.body)
            code = string_value(body["device_code"])
            token = device_codes.get(code)
            if token is None:
                return _json_reply(400, {"error": "expired_token"})
            return _json_reply(200, {"access_token": token, "token_type": "bearer"})
        if host == device_login.GITHUB_API_HOST and request.method == "GET" and path == "/copilot_internal/user":
            token = request.headers.get("authorization", "").removeprefix("token ")
            if token not in _CATALOG_BY_TOKEN:
                return _json_reply(401, {"message": "Bad credentials"})
            return _json_reply(200, {"endpoints": {"api": f"https://{device_login.COPILOT_API_HOST}"}})
        if host == device_login.GITHUB_API_HOST and request.method == "GET" and path == "/user":
            token = request.headers.get("authorization", "").removeprefix("token ")
            login = logins_by_token.get(token)
            if login is None:
                return _json_reply(401, {"message": "Bad credentials"})
            return _json_reply(200, {"login": login})
        return _json_reply(503, {"error": f"unhandled auth request {host} {request.method} {path}"})

    return respond


def _write_proxy_config(
    parent: Gateway,
    directory: Path,
    *,
    deployments: list[Mapping[str, object]],
    filename: str,
) -> Path:
    configuration: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    configuration["model_list"] = [
        {
            "model_name": _CONTROL_MODEL,
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "api_key": "integration-provider-key",
                "api_base": f"{parent.upstream_url}/v1",
            },
        },
        *deployments,
    ]
    path: Final = directory / filename
    path.write_text(yaml.safe_dump(configuration))
    return path


def _connect_user(gateway: Gateway, credential_name: str, key: str) -> None:
    base: Final = f"/credentials/{credential_name}/user_connection"
    started: Final = gateway.request("POST", f"{base}/start", {}, key=key)
    assert started.status_code == 200, started.text
    finished: Final = gateway.request(
        "POST", f"{base}/poll", {"flow_handle": string_value(started.json()["flow_handle"])}, key=key
    )
    assert finished.status_code == 200, finished.text
    assert finished.json()["status"] == "connected", finished.text


def _listed_model_ids(gateway: Gateway, *, key: str | None = None, timeout: float | None = None) -> list[str]:
    if timeout is None:
        response = gateway.request("GET", "/v1/models", key=key)
    else:
        auth_key: Final = gateway.key if key is None else key
        with httpx.Client(base_url=str(gateway.client.base_url), timeout=timeout, trust_env=False) as client:
            response = client.get("/v1/models", headers={"Authorization": f"Bearer {auth_key}"})
    assert response.status_code == 200, response.text
    data: Final = list_value(JSON_OBJECT.validate_json(response.content)["data"])
    return [string_value(object_value(item)["id"]) for item in data]


def _reply_text(body: Mapping[str, JsonValue]) -> str:
    first_choice: Final = object_value(list_value(body["choices"])[0])
    return string_value(object_value(first_choice["message"])["content"])


@dataclass(frozen=True, slots=True)
class DiscoveryRig:
    gateway: Gateway
    peers: device_login.Peers
    opt_out_key: str
    shared_key: str
    user_a_key: str
    user_b_key: str
    unconnected_user_key: str


@dataclass(frozen=True, slots=True)
class UnauthenticatedRig:
    gateway: Gateway
    peers: device_login.Peers


@pytest.fixture(scope="module")
def discovery_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[DiscoveryRig]:
    directory: Final = tmp_path_factory.mktemp("copilot-model-discovery")
    credential_name: Final = f"copilot-per-user-{uuid4().hex}"
    auth_responder: Final = _multi_user_auth_responder(
        (
            (_USER_A_TOKEN, "copilot-user-a"),
            (_USER_B_TOKEN, "copilot-user-b"),
        )
    )
    with (
        gateway_from_environment() as parent,
        device_login.device_login_peers(directory, _copilot_wire_responder, auth_responder=auth_responder) as peers,
    ):
        device_login.write_copilot_access(directory, _SHARED_TOKEN)
        config: Final = _write_proxy_config(
            parent,
            directory,
            deployments=[
                {
                    "model_name": _OPT_OUT_WILDCARD,
                    "litellm_params": {"model": "github_copilot/*"},
                },
                {
                    "model_name": _SHARED_WILDCARD,
                    "litellm_params": {"model": "github_copilot/*", "check_provider_endpoint": True},
                },
            ],
            filename="copilot-discovery.yaml",
        )
        with (
            owned_proxy_process(
                parent,
                directory,
                {
                    **peers.environment(),
                    "GITHUB_COPILOT_TOKEN_DIR": str(directory),
                    "PROXY_CONFIG_RELOAD_INTERVAL_SECONDS": str(_RELOAD_SECONDS),
                },
                config=config,
                workers=2,
                state=OwnedState.PRIVATE,
            ) as owned,
            owned.gateway.scenario() as scenario,
        ):
            proxy: Final = owned.gateway
            proxy.post(
                "/credentials",
                {
                    "credential_name": credential_name,
                    "credential_values": {"github_copilot_auth_type": "per_user_oauth"},
                    "credential_info": {"custom_llm_provider": "github_copilot"},
                },
            )
            scenario.model(
                name="*",
                model="github_copilot/*",
                api_key=None,
                api_base=None,
                litellm_credential_name=credential_name,
                check_provider_endpoint=True,
            )
            opt_out_key: Final = scenario.key(models=[_CONTROL_MODEL, _OPT_OUT_WILDCARD])
            shared_key: Final = scenario.key(models=[_CONTROL_MODEL, _SHARED_WILDCARD])

            user_a: Final = scenario.user(user_role="internal_user")
            user_b: Final = scenario.user(user_role="internal_user")
            user_c: Final = scenario.user(user_role="internal_user")
            user_a_key: Final = scenario.key(user_id=user_a, models=[_CONTROL_MODEL, "*"])
            user_b_key: Final = scenario.key(user_id=user_b, models=[_CONTROL_MODEL, "*"])
            unconnected_user_key: Final = scenario.key(user_id=user_c, models=[_CONTROL_MODEL, "*"])

            _connect_user(proxy, credential_name, user_a_key)
            _connect_user(proxy, credential_name, user_b_key)
            peers.api.drain()
            peers.auth.drain()
            yield DiscoveryRig(
                gateway=proxy,
                peers=peers,
                opt_out_key=opt_out_key,
                shared_key=shared_key,
                user_a_key=user_a_key,
                user_b_key=user_b_key,
                unconnected_user_key=unconnected_user_key,
            )


@pytest.fixture(scope="module")
def unauthenticated_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[UnauthenticatedRig]:
    directory: Final = tmp_path_factory.mktemp("copilot-model-discovery-unauth")
    empty_token_dir: Final = directory / "empty-tokens"
    empty_token_dir.mkdir()
    with (
        gateway_from_environment() as parent,
        device_login.device_login_peers(directory, _copilot_wire_responder) as peers,
    ):
        config: Final = _write_proxy_config(
            parent,
            directory,
            deployments=[
                {
                    "model_name": "*",
                    "litellm_params": {"model": "github_copilot/*", "check_provider_endpoint": True},
                }
            ],
            filename="copilot-discovery-unauth.yaml",
        )
        with owned_proxy_process(
            parent,
            directory,
            {**peers.environment(), "GITHUB_COPILOT_TOKEN_DIR": str(empty_token_dir)},
            config=config,
            workers=1,
            state=OwnedState.PRIVATE,
        ) as owned:
            peers.api.drain()
            peers.auth.drain()
            peers.auth_connections()
            yield UnauthenticatedRig(gateway=owned.gateway, peers=peers)


def test_opt_in_off_preserves_static_listing_without_upstream_models_call(discovery_rig: DiscoveryRig) -> None:
    discovery_rig.peers.api.drain()

    listed: Final = _listed_model_ids(discovery_rig.gateway, key=discovery_rig.opt_out_key)

    assert _CONTROL_MODEL in listed
    assert "opt-out-copilot/gpt-4o" in listed
    assert f"opt-out-copilot/{_BYOK_SHARED}" not in listed
    models_gets: Final = [
        req for req in discovery_rig.peers.api.drain() if req.method == "GET" and urlsplit(req.target).path == "/models"
    ]
    assert models_gets == []


def test_opt_in_on_discovers_byok_filters_utility_and_routes_hidden_utility_chat(
    discovery_rig: DiscoveryRig,
) -> None:
    discovery_rig.peers.api.drain()

    listed: Final = _listed_model_ids(discovery_rig.gateway, key=discovery_rig.shared_key)

    assert listed == [
        _CONTROL_MODEL,
        "shared-copilot/gpt-4.1",
        f"shared-copilot/{_BYOK_SHARED}",
    ]
    assert f"shared-copilot/{_UTILITY_MODEL}" not in listed
    assert "shared-copilot/text-embedding-3-small" not in listed
    assert "shared-copilot/text-embedding-3-large" not in listed

    models_gets: Final = [
        req for req in discovery_rig.peers.api.drain() if req.method == "GET" and urlsplit(req.target).path == "/models"
    ]
    assert models_gets
    assert all(req.headers.get("authorization") == f"Bearer {_SHARED_TOKEN}" for req in models_gets)
    assert all(req.headers.get("copilot-integration-id") == "vscode-chat" for req in models_gets)

    utility_reply: Final = discovery_rig.gateway.chat(
        f"shared-copilot/{_UTILITY_MODEL}", key=discovery_rig.shared_key, text="ping utility"
    )
    assert _reply_text(utility_reply) == f"reply-from-{_UTILITY_MODEL}"

    byok_reply: Final = discovery_rig.gateway.chat(
        f"shared-copilot/{_BYOK_SHARED}", key=discovery_rig.shared_key, text="ping byok"
    )
    assert _reply_text(byok_reply) == f"reply-from-{_BYOK_SHARED}"

    posts: Final = [
        req
        for req in discovery_rig.peers.api.drain()
        if req.method == "POST" and urlsplit(req.target).path == "/chat/completions"
    ]
    posted_models: Final = [string_value(JSON_OBJECT.validate_json(req.body)["model"]) for req in posts]
    assert posted_models == [_UTILITY_MODEL, _BYOK_SHARED]
    assert all(req.headers.get("authorization") == f"Bearer {_SHARED_TOKEN}" for req in posts)


def test_per_user_oauth_isolates_discovered_models_and_omits_unconnected_caller(
    discovery_rig: DiscoveryRig,
) -> None:
    discovery_rig.peers.api.drain()

    listed_a: Final = _listed_model_ids(discovery_rig.gateway, key=discovery_rig.user_a_key)
    listed_b: Final = _listed_model_ids(discovery_rig.gateway, key=discovery_rig.user_b_key)
    listed_unconnected: Final = _listed_model_ids(discovery_rig.gateway, key=discovery_rig.unconnected_user_key)

    assert listed_a == [_CONTROL_MODEL, "claude-opus-4", _BYOK_USER_A]
    assert _UTILITY_MODEL not in listed_a
    assert "gpt-4.1" not in listed_a

    assert listed_b == [_CONTROL_MODEL, "gpt-4.1"]
    assert "claude-opus-4" not in listed_b
    assert _BYOK_USER_A not in listed_b

    assert listed_unconnected == [_CONTROL_MODEL]

    models_gets: Final = [
        req for req in discovery_rig.peers.api.drain() if req.method == "GET" and urlsplit(req.target).path == "/models"
    ]
    seen_bearers: Final = {req.headers.get("authorization") for req in models_gets}
    assert seen_bearers == {f"Bearer {_USER_A_TOKEN}", f"Bearer {_USER_B_TOKEN}"}

    utility_reply: Final = discovery_rig.gateway.chat(_UTILITY_MODEL, key=discovery_rig.user_a_key, text="ping utility")
    assert _reply_text(utility_reply) == f"reply-from-{_UTILITY_MODEL}"
    posts: Final = [
        req
        for req in discovery_rig.peers.api.drain()
        if req.method == "POST" and urlsplit(req.target).path == "/chat/completions"
    ]
    assert len(posts) == 1
    assert posts[0].headers.get("authorization") == f"Bearer {_USER_A_TOKEN}"
    assert string_value(JSON_OBJECT.validate_json(posts[0].body)["model"]) == _UTILITY_MODEL


def test_unauthenticated_empty_token_dir_returns_promptly_without_device_login(
    unauthenticated_rig: UnauthenticatedRig,
) -> None:
    unauthenticated_rig.peers.api.drain()
    unauthenticated_rig.peers.auth.drain()
    unauthenticated_rig.peers.auth_connections()

    listed: Final = _listed_model_ids(unauthenticated_rig.gateway, timeout=5.0)

    assert listed == [_CONTROL_MODEL]
    assert unauthenticated_rig.peers.api.drain() == ()
    assert unauthenticated_rig.peers.auth.drain() == ()
    assert unauthenticated_rig.peers.auth_connections() == ()
