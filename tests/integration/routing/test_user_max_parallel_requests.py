import base64
import dataclasses
import hashlib
import json
import secrets
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs, urlsplit

import httpx2 as httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from tests.integration._support.client import Gateway, Scenario, eventually
from tests.integration._support.mcp import McpCaller, mcp_peer, register_mcp, tool_calls
from tests.integration._support.oauth_server import oauth_server
from tests.integration._support.openai_wire import chat_reply
from tests.integration._support.process import owned_proxy
from tests.integration._support.wire import Reply, Request, wire_server

HELD_REPLY_SECONDS: Final = 30
HOLD: Final = "hold this call open"
FAIL: Final = "fail this call"
QUICK: Final = "answer this call"
HELD_TOOL_SECONDS: Final = 15
CLIENT_REDIRECT: Final = "http://127.0.0.1:9/cb"
JWT_KEY_ID: Final = "user-cap-signing-key"


def _provider(release: threading.Event) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        body: Final = json.loads(request.body)
        text: Final = body["messages"][0]["content"]
        if text == FAIL:
            assert release.wait(timeout=HELD_REPLY_SECONDS)
            return Reply(status=500, body=json.dumps({"error": {"message": "synthetic provider outage"}}).encode())
        if body.get("stream"):
            return dataclasses.replace(
                chat_reply("chatcmpl-stream", "gpt-4o-mini", "held stream", stream=True), gate_after_first=release
            )
        if text == HOLD:
            assert release.wait(timeout=HELD_REPLY_SECONDS)
        return chat_reply("chatcmpl-user-cap", "gpt-4o-mini", "served", stream=False)

    return respond


def _chat(gateway: Gateway, model: str, key: str, text: str = QUICK) -> httpx.Response:
    return gateway.request(
        "POST", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": text}]}, key=key
    )


def _status(gateway: Gateway, model: str, key: str) -> int:
    return _chat(gateway, model, key).status_code


def test_user_cap_is_shared_by_the_users_keys_and_freed_when_the_held_call_finishes(gateway: Gateway) -> None:
    release: Final = threading.Event()
    with gateway.scenario() as scenario, wire_server(_provider(release)) as wire, ThreadPoolExecutor(1) as pool:
        model: Final = scenario.model(api_base=wire.url)
        capped_user: Final = scenario.user(max_parallel_requests=1)
        first_key: Final = scenario.key(models=[model], user_id=capped_user)
        second_key: Final = scenario.key(models=[model], user_id=capped_user)
        other_user_key: Final = scenario.key(models=[model], user_id=scenario.user(max_parallel_requests=1))
        held: Final = pool.submit(_chat, gateway, model, first_key, HOLD)
        try:
            eventually(wire.received.qsize, lambda count: count == 1)
            refused: Final = _chat(gateway, model, second_key)
            assert refused.status_code == 429, refused.text
            assert wire.received.qsize() == 1, "the refused call must not reach the provider"
            other_user: Final = _chat(gateway, model, other_user_key)
            assert other_user.status_code == 200, other_user.text
        finally:
            release.set()
        assert held.result().status_code == 200
        eventually(lambda: _status(gateway, model, second_key), lambda status: status == 200)


def test_key_cap_stricter_than_the_user_cap_still_refuses_on_that_key_only(gateway: Gateway) -> None:
    release: Final = threading.Event()
    with gateway.scenario() as scenario, wire_server(_provider(release)) as wire, ThreadPoolExecutor(1) as pool:
        model: Final = scenario.model(api_base=wire.url)
        user: Final = scenario.user(max_parallel_requests=2)
        strict_key: Final = scenario.key(models=[model], user_id=user, max_parallel_requests=1)
        loose_key: Final = scenario.key(models=[model], user_id=user)
        held: Final = pool.submit(_chat, gateway, model, strict_key, HOLD)
        try:
            eventually(wire.received.qsize, lambda count: count == 1)
            refused: Final = _chat(gateway, model, strict_key)
            assert refused.status_code == 429, refused.text
            served: Final = _chat(gateway, model, loose_key)
            assert served.status_code == 200, served.text
        finally:
            release.set()
        assert held.result().status_code == 200


def test_user_without_a_cap_runs_calls_in_parallel(gateway: Gateway) -> None:
    release: Final = threading.Event()
    with gateway.scenario() as scenario, wire_server(_provider(release)) as wire, ThreadPoolExecutor(1) as pool:
        model: Final = scenario.model(api_base=wire.url)
        key: Final = scenario.key(models=[model], user_id=scenario.user())
        held: Final = pool.submit(_chat, gateway, model, key, HOLD)
        try:
            eventually(wire.received.qsize, lambda count: count == 1)
            served: Final = _chat(gateway, model, key)
            assert served.status_code == 200, served.text
        finally:
            release.set()
        assert held.result().status_code == 200


@pytest.mark.parametrize("saved_cap", [0, -1])
def test_user_with_a_saved_cap_of_zero_or_below_is_not_capped(gateway: Gateway, saved_cap: int) -> None:
    release: Final = threading.Event()
    with gateway.scenario() as scenario, wire_server(_provider(release)) as wire, ThreadPoolExecutor(1) as pool:
        model: Final = scenario.model(api_base=wire.url)
        key: Final = scenario.key(models=[model], user_id=scenario.user(max_parallel_requests=saved_cap))
        held: Final = pool.submit(_chat, gateway, model, key, HOLD)
        try:
            eventually(wire.received.qsize, lambda count: count == 1)
            served: Final = _chat(gateway, model, key)
            assert served.status_code == 200, served.text
        finally:
            release.set()
        assert held.result().status_code == 200, held.result().text


def test_user_slot_is_held_until_the_provider_fails_the_call(gateway: Gateway) -> None:
    release: Final = threading.Event()
    with gateway.scenario() as scenario, wire_server(_provider(release)) as wire, ThreadPoolExecutor(1) as pool:
        model: Final = scenario.model(api_base=wire.url)
        key: Final = scenario.key(models=[model], user_id=scenario.user(max_parallel_requests=1))
        failing: Final = pool.submit(_chat, gateway, model, key, FAIL)
        try:
            eventually(wire.received.qsize, lambda count: count == 1)
            assert _status(gateway, model, key) == 429, "the failing call must hold the user's only slot"
        finally:
            release.set()
        assert failing.result().status_code == 500
        eventually(lambda: _status(gateway, model, key), lambda status: status == 200)


def test_user_slot_is_freed_after_the_client_drops_a_stream(gateway: Gateway) -> None:
    release: Final = threading.Event()
    with gateway.scenario() as scenario, wire_server(_provider(release)) as wire:
        model: Final = scenario.model(api_base=wire.url)
        key: Final = scenario.key(models=[model], user_id=scenario.user(max_parallel_requests=1))
        try:
            with gateway.client.stream(
                "POST",
                "/v1/chat/completions",
                json={"model": model, "messages": [{"role": "user", "content": HOLD}], "stream": True},
                headers={"Authorization": f"Bearer {key}"},
            ) as stream:
                assert stream.status_code == 200
                lines: Final = stream.iter_lines()
                assert next(lines).startswith("data: ")
                assert _status(gateway, model, key) == 429, "the open stream must hold the user's only slot"
            eventually(lambda: _status(gateway, model, key), lambda status: status == 200, seconds=30)
        finally:
            release.set()


def _signed_in_browser(gateway: Gateway, scenario: Scenario, user_id: str) -> httpx.Client:
    claims: Final = {
        "user_id": user_id,
        "key": scenario.key(user_id=user_id, duration="10m"),
        "login_method": "username_password",
        "exp": int(time.time()) + 600,
    }
    return httpx.Client(
        base_url=str(gateway.client.base_url),
        cookies={"token": jwt.encode(claims, gateway.key, algorithm="HS256")},
        trust_env=False,
    )


def _dcr_login_envelope(gateway: Gateway, scenario: Scenario, alias: str, user_id: str) -> str:
    verifier: Final = secrets.token_urlsafe(48)
    challenge: Final = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    with _signed_in_browser(gateway, scenario, user_id) as browser:
        started: Final = browser.get(
            f"/{alias}/authorize",
            params={
                "client_id": "desktop-client",
                "redirect_uri": CLIENT_REDIRECT,
                "response_type": "code",
                "state": "client-state",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            },
        )
        assert started.status_code in (302, 307), started.text
        consent: Final = httpx.get(started.headers["location"], follow_redirects=False, trust_env=False)
        assert consent.status_code == 302, consent.text
        returned: Final = browser.get(
            consent.headers["location"].removeprefix(str(gateway.client.base_url).rstrip("/")),
            cookies=started.cookies,
        )
    assert returned.status_code == 302, returned.text
    assert returned.headers["location"].startswith(CLIENT_REDIRECT), returned.headers["location"]
    redeemed: Final = gateway.client.post(
        f"/{alias}/token",
        data={
            "grant_type": "authorization_code",
            "code": parse_qs(urlsplit(returned.headers["location"]).query)["code"][0],
            "code_verifier": verifier,
            "client_id": "desktop-client",
            "redirect_uri": CLIENT_REDIRECT,
        },
    )
    assert redeemed.status_code == 200, redeemed.text
    envelope: Final = redeemed.json()["access_token"]
    assert isinstance(envelope, str)
    return envelope


def test_user_cap_holds_a_dcr_login_to_one_mcp_tool_call_at_a_time(gateway: Gateway) -> None:
    started: Final = threading.Event()
    with (
        mcp_peer(rich=True, on_slow=started.set) as peer,
        oauth_server() as auth,
        gateway.scenario() as scenario,
        ThreadPoolExecutor(1) as pool,
    ):
        alias: Final = "ucap" + uuid.uuid4().hex[:8]
        register_mcp(
            scenario,
            peer,
            alias,
            auth_type="oauth_delegate",
            dcr_bridge=True,
            allow_all_keys=True,
            issuer=auth.issuer,
            authorization_url=auth.issuer + "/authorize",
            token_url=auth.issuer + "/token",
            credentials={"client_id": "gateway-client", "client_secret": "gateway-secret"},
        )
        user: Final = scenario.user(max_parallel_requests=1)
        caller: Final = McpCaller(
            gateway,
            None,
            "server_mcp",
            alias,
            headers={"Authorization": f"Bearer {_dcr_login_envelope(gateway, scenario, alias, user)}"},
        )
        assert caller.initialize().ok
        held: Final = pool.submit(caller.call, f"{alias}-slow", {"seconds": HELD_TOOL_SECONDS})
        assert started.wait(timeout=30), "the held tool call never reached the MCP server"
        assert len(tool_calls(peer.drain())) == 1
        refused: Final = caller.call(f"{alias}-add", {"a": 2, "b": 3})
        assert refused.status == 200, refused.raw
        assert "max_parallel_requests" in (refused.error or ""), refused.raw
        assert tool_calls(peer.drain()) == (), "the refused call must not reach the MCP server"
        assert held.result().ok
        served: Final = eventually(
            lambda: caller.call(f"{alias}-add", {"a": 2, "b": 3}), lambda outcome: outcome.ok, seconds=30
        )
        assert served.text == "5", served.raw


def _provider_listing_no_models(release: threading.Event) -> Callable[[Request], Reply]:
    chat: Final = _provider(release)

    def respond(request: Request) -> Reply:
        if request.method == "GET":
            return Reply(body=json.dumps({"object": "list", "data": []}).encode())
        return chat(request)

    return respond


def _jwt_proxy_config(directory: Path, model: str, provider_url: str) -> Path:
    config: Final = directory / "user_cap_jwt_config.yaml"
    config.write_text(
        json.dumps(
            {
                "model_list": [
                    {
                        "model_name": model,
                        "litellm_params": {"model": "openai/gpt-4o-mini", "api_base": provider_url, "api_key": "sk-x"},
                    }
                ],
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "enable_jwt_auth": True,
                    "litellm_jwtauth": {"user_id_jwt_field": "sub", "user_id_upsert": False},
                },
                "router_settings": {"disable_cooldowns": True},
            }
        )
    )
    return config


@pytest.mark.shares_worker_state
def test_user_cap_counts_the_users_jwt_and_key_against_one_slot(gateway: Gateway, tmp_path: Path) -> None:
    signing_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk: Final = json.loads(RSAAlgorithm.to_jwk(signing_key.public_key()))
    jwks: Final = json.dumps({"keys": [{**jwk, "kid": JWT_KEY_ID, "use": "sig", "alg": "RS256"}]}).encode()
    release: Final = threading.Event()
    model: Final = "user-cap-jwt-" + uuid.uuid4().hex
    with (
        wire_server(lambda request: Reply(body=jwks)) as issuer,
        wire_server(_provider_listing_no_models(release)) as wire,
        owned_proxy(
            gateway,
            tmp_path,
            {"JWT_PUBLIC_KEY_URL": issuer.url + "/jwks"},
            config=_jwt_proxy_config(tmp_path, model, wire.url),
        ) as candidate,
        candidate.scenario() as scenario,
        ThreadPoolExecutor(1) as pool,
    ):
        user: Final = scenario.user(max_parallel_requests=1)
        key: Final = scenario.key(models=[model], user_id=user)
        now: Final = int(time.time())
        token: Final = jwt.encode(
            {"sub": user, "iat": now, "exp": now + 600}, signing_key, algorithm="RS256", headers={"kid": JWT_KEY_ID}
        )
        other_user: Final = scenario.user(max_parallel_requests=1)
        other_token: Final = jwt.encode(
            {"sub": other_user, "iat": now, "exp": now + 600},
            signing_key,
            algorithm="RS256",
            headers={"kid": JWT_KEY_ID},
        )
        wire.drain()
        held: Final = pool.submit(_chat, candidate, model, key, HOLD)
        try:
            eventually(wire.received.qsize, lambda count: count == 1)
            refused: Final = _chat(candidate, model, token)
            assert refused.status_code == 429, refused.text
            assert wire.received.qsize() == 1, "the refused JWT call must not reach the provider"
            assert _status(candidate, model, other_token) == 200, "another user's JWT keeps its own slot"
        finally:
            release.set()
        assert held.result().status_code == 200
        eventually(lambda: _status(candidate, model, token), lambda status: status == 200)
