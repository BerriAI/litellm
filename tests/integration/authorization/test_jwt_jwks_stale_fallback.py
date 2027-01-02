import json
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from uuid import uuid4

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from pydantic import JsonValue, TypeAdapter
from redis import Redis

from tests.integration._support.anthropic_sse import message_json
from tests.integration._support.client import Gateway, eventually, gateway_from_environment
from tests.integration._support.ports import allocate_port
from tests.integration._support.process import owned_proxy
from tests.integration._support.redis_process import OwnedRedis, owned_redis
from tests.integration._support.rust_forward import EntryPoint, forwarded_proxy
from tests.integration._support.wire import Reply, Request, Wire, wire_server

_KEY_ID: Final = "stale-fallback-signing-key"
_ROTATED_KEY_ID: Final = "rotated-signing-key"
_PUBLIC_KEY_TTL_SECONDS: Final = 2
_REFRESH_WINDOW_TTL_SECONDS: Final = 5
_DURING_REFRESH_TIMEOUT_SECONDS: Final = 3
_FETCH_TIMEOUT_SECONDS: Final = 10
_JWK: Final = TypeAdapter(dict[str, JsonValue])


def _proxy_config(
    directory: Path,
    public_key_ttl: int = _PUBLIC_KEY_TTL_SECONDS,
    shared_auth_cache: bool = False,
    public_key_stale_ttl: int = 3600,
    auth_cache_max_size: int | None = None,
) -> Path:
    config: Final = directory / "jwt_jwks_stale_fallback_config.yaml"
    sized: Final = {} if auth_cache_max_size is None else {"user_api_key_cache_max_size": auth_cache_max_size}
    config.write_text(
        json.dumps(
            {
                "model_list": (),
                "litellm_settings": {"enable_redis_auth_cache": shared_auth_cache},
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "enable_jwt_auth": True,
                    "litellm_jwtauth": {"public_key_ttl": public_key_ttl, "public_key_stale_ttl": public_key_stale_ttl},
                    **sized,
                },
            }
        )
    )
    return config


_DISCOVERY_TARGET: Final = "/.well-known/openid-configuration"


def _signing_keys(private_key: rsa.RSAPrivateKey, key_id: str = _KEY_ID) -> bytes:
    public_jwk: Final = _JWK.validate_json(RSAAlgorithm.to_jwk(private_key.public_key()))
    return json.dumps({"keys": [{**public_jwk, "kid": key_id, "use": "sig", "alg": "RS256"}]}).encode()


def _idp_respond(
    private_key: rsa.RSAPrivateKey, failing: threading.Event, failing_target: str, failure_status: int
) -> Callable[[Request], Reply]:
    keys: Final = _signing_keys(private_key)

    def respond(request: Request) -> Reply:
        assert request.target in ("/jwks", _DISCOVERY_TARGET)
        if failing.is_set() and request.target == failing_target:
            return Reply(status=failure_status, body=b'{"error":"internal"}')
        if request.target == _DISCOVERY_TARGET:
            return Reply(body=json.dumps({"jwks_uri": f"http://{request.headers['host']}/jwks"}).encode())
        return Reply(body=keys)

    return respond


def _admin_jwt(private_key: rsa.RSAPrivateKey, key_id: str = _KEY_ID) -> str:
    now: Final = int(time.time())
    claims: Final = {"sub": "stale-fallback-admin", "scope": "litellm_proxy_admin", "iat": now, "exp": now + 600}
    return jwt.encode(claims, private_key, algorithm="RS256", headers={"kid": key_id})


def test_jwks_5xx_after_expiry_serves_stale_keys_and_backs_off(tmp_path: Path) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    failing: Final = threading.Event()
    token: Final = _admin_jwt(private_key)
    with (
        gateway_from_environment() as base,
        wire_server(_idp_respond(private_key, failing, "/jwks", 500)) as jwks,
        owned_proxy(
            base, tmp_path / "proxy", {"JWT_PUBLIC_KEY_URL": f"{jwks.url}/jwks"}, config=_proxy_config(tmp_path)
        ) as gateway,
    ):

        def models_then_fetches() -> tuple[httpx.Response, int]:
            response: Final = gateway.request("GET", "/v1/models", key=token)
            return response, jwks.received.qsize()

        warm, fetched = models_then_fetches()
        assert warm.status_code == 200, warm.text
        assert fetched >= 1
        failing.set()

        expired, refetched = eventually(
            models_then_fetches, lambda seen: seen[1] > fetched, seconds=_PUBLIC_KEY_TTL_SECONDS * 15
        )
        assert expired.status_code == 200, expired.text
        assert refetched == fetched + 1

        again, fetched_again = models_then_fetches()
        assert again.status_code == 200, again.text
        assert fetched_again == refetched


def test_jwt_request_during_a_jwks_refresh_is_served_the_stale_keys_without_waiting(tmp_path: Path) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    keys: Final = _signing_keys(private_key)
    token: Final = _admin_jwt(private_key)
    holding, refresh_held, released = threading.Event(), threading.Event(), threading.Event()

    def respond(request: Request) -> Reply:
        assert request.target == "/jwks"
        if holding.is_set():
            refresh_held.set()
            _ = released.wait(timeout=_DURING_REFRESH_TIMEOUT_SECONDS * 5)
        return Reply(body=keys)

    with (
        gateway_from_environment() as base,
        wire_server(respond) as jwks,
        owned_proxy(
            base,
            tmp_path / "proxy",
            {"JWT_PUBLIC_KEY_URL": f"{jwks.url}/jwks"},
            config=_proxy_config(tmp_path, _REFRESH_WINDOW_TTL_SECONDS),
        ) as gateway,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):

        def models_then_fetches() -> tuple[httpx.Response, int]:
            response: Final = gateway.request("GET", "/v1/models", key=token)
            return response, jwks.received.qsize()

        warm, fetched = models_then_fetches()
        assert warm.status_code == 200, warm.text
        holding.set()
        refreshing: Final = pool.submit(
            eventually, models_then_fetches, lambda seen: seen[1] > fetched, _REFRESH_WINDOW_TTL_SECONDS * 15
        )
        try:
            assert refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = gateway.client.get(
                "/v1/models", headers={"Authorization": f"Bearer {token}"}, timeout=_DURING_REFRESH_TIMEOUT_SECONDS
            )
        finally:
            released.set()
        refreshed, refetched = refreshing.result()

        assert during.status_code == 200, during.text
        assert refreshed.status_code == 200, refreshed.text
        assert refetched == fetched + 1


def test_jwt_request_during_a_refresh_after_a_refused_one_waits_and_is_denied(tmp_path: Path) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    keys: Final = _signing_keys(private_key)
    token: Final = _admin_jwt(private_key)
    refusing, holding, refresh_held, released = (threading.Event() for _ in range(4))

    def respond(request: Request) -> Reply:
        assert request.target == "/jwks"
        if holding.is_set():
            refresh_held.set()
            _ = released.wait(timeout=_DURING_REFRESH_TIMEOUT_SECONDS * 5)
        if refusing.is_set():
            return Reply(status=404, body=b'{"error":"not found"}')
        return Reply(body=keys)

    with (
        gateway_from_environment() as base,
        wire_server(respond) as jwks,
        owned_proxy(
            base,
            tmp_path / "proxy",
            {"JWT_PUBLIC_KEY_URL": f"{jwks.url}/jwks"},
            config=_proxy_config(tmp_path, _REFRESH_WINDOW_TTL_SECONDS),
        ) as gateway,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):

        def models_then_fetches() -> tuple[httpx.Response, int]:
            response: Final = gateway.request("GET", "/v1/models", key=token)
            return response, jwks.received.qsize()

        warm, fetched = models_then_fetches()
        assert warm.status_code == 200, warm.text
        refusing.set()
        refused, _ = eventually(
            models_then_fetches, lambda seen: seen[1] > fetched, seconds=_REFRESH_WINDOW_TTL_SECONDS * 15
        )
        assert refused.status_code == 401, refused.text
        holding.set()
        refreshing: Final = pool.submit(models_then_fetches)
        try:
            assert refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = pool.submit(models_then_fetches)
            _, pending = wait([during], timeout=_DURING_REFRESH_TIMEOUT_SECONDS)
            assert during in pending, during.result()[0].text
        finally:
            released.set()

        assert (refreshing.result()[0].status_code, during.result()[0].status_code) == (401, 401), (
            refreshing.result()[0].text,
            during.result()[0].text,
        )


@dataclass(frozen=True, slots=True)
class _HeldIdp:
    refusing: threading.Event
    holding: threading.Event
    refresh_held: threading.Event
    released: threading.Event


def _held_idp_respond(private_key: rsa.RSAPrivateKey, idp: _HeldIdp) -> Callable[[Request], Reply]:
    keys: Final = _signing_keys(private_key)

    def respond(request: Request) -> Reply:
        assert request.target == "/jwks"
        if idp.holding.is_set():
            idp.refresh_held.set()
            _ = idp.released.wait(timeout=_DURING_REFRESH_TIMEOUT_SECONDS * 5)
        if idp.refusing.is_set():
            return Reply(status=404, body=b'{"error":"not found"}')
        return Reply(body=keys)

    return respond


def test_jwt_request_during_a_jwks_refresh_behind_oidc_discovery_is_served_the_stale_keys_without_waiting(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token: Final = _admin_jwt(private_key)
    idp: Final = _HeldIdp(*(threading.Event() for _ in range(4)))
    keys_reply: Final = _held_idp_respond(private_key, idp)

    def respond(request: Request) -> Reply:
        if request.target == _DISCOVERY_TARGET:
            return Reply(body=json.dumps({"jwks_uri": f"http://{request.headers['host']}/jwks"}).encode())
        return keys_reply(request)

    with (
        gateway_from_environment() as base,
        wire_server(respond) as provider,
        owned_proxy(
            base,
            tmp_path / "proxy",
            {"JWT_PUBLIC_KEY_URL": f"{provider.url}{_DISCOVERY_TARGET}"},
            config=_proxy_config(tmp_path, _REFRESH_WINDOW_TTL_SECONDS),
        ) as gateway,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):

        def models() -> httpx.Response:
            return gateway.request("GET", "/v1/models", key=token)

        warm: Final = models()
        assert warm.status_code == 200, warm.text
        idp.holding.set()
        refreshing: Final = pool.submit(
            eventually, models, lambda _: idp.refresh_held.is_set(), _REFRESH_WINDOW_TTL_SECONDS * 15
        )
        try:
            assert idp.refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = gateway.client.get(
                "/v1/models", headers={"Authorization": f"Bearer {token}"}, timeout=_DURING_REFRESH_TIMEOUT_SECONDS
            )
        finally:
            idp.released.set()
        refreshed: Final = refreshing.result()

        assert during.status_code == 200, during.text
        assert refreshed.status_code == 200, refreshed.text


def test_messages_jwt_request_behind_the_rust_gateway_during_a_jwks_refresh_is_served_without_waiting(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    idp: Final = _HeldIdp(*(threading.Event() for _ in range(4)))
    model: Final = "claude-haiku-5-5"
    body: Final = {"model": "local", "max_tokens": 12, "messages": [{"role": "user", "content": "hello"}]}
    with (
        wire_server(_held_idp_respond(private_key, idp)) as jwks,
        wire_server(lambda _: Reply(body=message_json(f"msg_{uuid4().hex}", model, "ok"))) as provider,
        forwarded_proxy(
            EntryPoint.LITELLM,
            {
                "model_list": [
                    {
                        "model_name": "local",
                        "litellm_params": {"model": f"anthropic/{model}", "api_base": provider.url, "api_key": "local"},
                    }
                ],
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "enable_jwt_auth": True,
                    "litellm_jwtauth": {
                        "admin_allowed_routes": ["/v1/messages"],
                        "public_key_ttl": _REFRESH_WINDOW_TTL_SECONDS,
                    },
                },
            },
            tmp_path,
            environment={"JWT_PUBLIC_KEY_URL": f"{jwks.url}/jwks"},
        ) as proxy,
        httpx.Client(
            base_url=proxy.url,
            headers={"Authorization": f"Bearer {_admin_jwt(private_key)}"},
            timeout=30,
            trust_env=False,
        ) as client,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):

        def message_then_fetches() -> tuple[httpx.Response, int]:
            response: Final = client.post("/v1/messages", json=body)
            return response, jwks.received.qsize()

        warm, fetched = message_then_fetches()
        assert (warm.status_code, warm.headers["x-litellm-gateway"]) == (200, "rust"), warm.text
        idp.holding.set()
        refreshing: Final = pool.submit(
            eventually, message_then_fetches, lambda seen: seen[1] > fetched, _REFRESH_WINDOW_TTL_SECONDS * 15
        )
        try:
            assert idp.refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = client.post("/v1/messages", json=body, timeout=_DURING_REFRESH_TIMEOUT_SECONDS)
            fetches_during: Final = jwks.received.qsize()
        finally:
            idp.released.set()
        refreshed, _ = refreshing.result()

        assert (during.status_code, during.headers["x-litellm-gateway"]) == (200, "rust"), during.text
        assert fetches_during == fetched + 1
        assert (refreshed.status_code, refreshed.headers["x-litellm-gateway"]) == (200, "rust"), refreshed.text


@contextmanager
def _peers_sharing_the_auth_cache(
    tmp_path: Path, respond: Callable[[Request], Reply], public_key_ttl: int = _REFRESH_WINDOW_TTL_SECONDS
) -> Iterator[tuple[Gateway, Gateway, Wire, OwnedRedis]]:
    with (
        gateway_from_environment() as base,
        owned_redis(tmp_path / "redis") as redis,
        wire_server(respond) as jwks,
    ):
        shared: Final = {
            "JWT_PUBLIC_KEY_URL": f"{jwks.url}/jwks",
            "REDIS_HOST": redis.host,
            "REDIS_PORT": str(redis.port),
        }
        config: Final = _proxy_config(tmp_path, public_key_ttl, shared_auth_cache=True)
        with (
            owned_proxy(base, tmp_path / "first", shared, config=config) as first,
            owned_proxy(base, tmp_path / "peer", shared, config=config) as peer,
        ):
            yield first, peer, jwks, redis


def test_jwt_request_on_a_peer_during_a_shared_jwks_refresh_is_served_the_stale_keys_without_waiting(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    idp: Final = _HeldIdp(*(threading.Event() for _ in range(4)))
    with (
        _peers_sharing_the_auth_cache(tmp_path, _held_idp_respond(private_key, idp)) as (first, peer, jwks, _),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        token: Final = _admin_jwt(private_key)

        def models_then_fetches() -> tuple[httpx.Response, int]:
            response: Final = first.request("GET", "/v1/models", key=token)
            return response, jwks.received.qsize()

        warm, fetched = models_then_fetches()
        assert warm.status_code == 200, warm.text
        idp.holding.set()
        refreshing: Final = pool.submit(
            eventually, models_then_fetches, lambda seen: seen[1] > fetched, _REFRESH_WINDOW_TTL_SECONDS * 15
        )
        try:
            assert idp.refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = peer.client.get(
                "/v1/models", headers={"Authorization": f"Bearer {token}"}, timeout=_DURING_REFRESH_TIMEOUT_SECONDS
            )
            fetches_during: Final = jwks.received.qsize()
        finally:
            idp.holding.clear()
            idp.released.set()
        refreshed, _ = refreshing.result()

        assert during.status_code == 200, during.text
        assert fetches_during == fetched + 1
        assert refreshed.status_code == 200, refreshed.text


@dataclass(frozen=True, slots=True)
class _RotatingIdp:
    holding: threading.Event
    refresh_held: threading.Event
    released: threading.Event
    rotated: threading.Event
    unavailable: threading.Event


def _rotating_idp_respond(
    private_key: rsa.RSAPrivateKey, rotated_key: rsa.RSAPrivateKey, idp: _RotatingIdp
) -> Callable[[Request], Reply]:
    keys: Final = _signing_keys(private_key)
    rotated_keys: Final = _signing_keys(rotated_key, _ROTATED_KEY_ID)

    def respond(request: Request) -> Reply:
        assert request.target == "/jwks"
        if idp.holding.is_set():
            idp.refresh_held.set()
            _ = idp.released.wait(timeout=_DURING_REFRESH_TIMEOUT_SECONDS * 5)
        if idp.unavailable.is_set():
            return Reply(status=503, body=b'{"error":"unavailable"}')
        return Reply(body=rotated_keys if idp.rotated.is_set() else keys)

    return respond


def _until_redis_holds_no_live_jwks(redis: OwnedRedis) -> None:
    with Redis(host=redis.host, port=redis.port) as client:
        _ = eventually(
            lambda: (*client.scan_iter("litellm_jwks_refreshing_*"), *client.scan_iter("litellm_jwt_auth_keys_*")),
            lambda left: not left,
            _REFRESH_WINDOW_TTL_SECONDS * 3,
        )


def test_jwt_request_on_a_peer_after_a_shared_jwks_refresh_it_saw_running_is_verified_with_the_rotated_keys(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rotated_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    idp: Final = _RotatingIdp(*(threading.Event() for _ in range(5)))
    with (
        _peers_sharing_the_auth_cache(tmp_path, _rotating_idp_respond(private_key, rotated_key, idp)) as (
            first,
            peer,
            jwks,
            redis,
        ),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        token: Final = _admin_jwt(private_key)

        def models_then_fetches() -> tuple[httpx.Response, int]:
            response: Final = first.request("GET", "/v1/models", key=token)
            return response, jwks.received.qsize()

        warm, fetched = models_then_fetches()
        assert warm.status_code == 200, warm.text
        idp.holding.set()
        refreshing: Final = pool.submit(
            eventually, models_then_fetches, lambda seen: seen[1] > fetched, _REFRESH_WINDOW_TTL_SECONDS * 15
        )
        try:
            assert idp.refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = pool.submit(peer.request, "GET", "/v1/models", key=token)
            _ = wait([during], timeout=_DURING_REFRESH_TIMEOUT_SECONDS)
        finally:
            idp.holding.clear()
            idp.released.set()
        refreshed, _ = refreshing.result()
        assert (refreshed.status_code, during.result().status_code) == (200, 200), refreshed.text
        idp.rotated.set()
        _until_redis_holds_no_live_jwks(redis)

        current: Final = peer.request("GET", "/v1/models", key=_admin_jwt(rotated_key, _ROTATED_KEY_ID))
        rotated_out: Final = peer.request("GET", "/v1/models", key=token)

        assert (current.status_code, rotated_out.status_code) == (200, 401), current.text


def test_jwt_request_during_a_peers_jwks_refresh_is_denied_for_a_key_the_newer_shared_copy_rotated_out(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rotated_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    idp: Final = _RotatingIdp(*(threading.Event() for _ in range(5)))
    with (
        _peers_sharing_the_auth_cache(tmp_path, _rotating_idp_respond(private_key, rotated_key, idp)) as (
            first,
            peer,
            jwks,
            redis,
        ),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        token: Final = _admin_jwt(private_key)
        rotated_token: Final = _admin_jwt(rotated_key, _ROTATED_KEY_ID)
        warm: Final = first.request("GET", "/v1/models", key=token)
        assert warm.status_code == 200, warm.text
        idp.rotated.set()
        _until_redis_holds_no_live_jwks(redis)
        rotated: Final = peer.request("GET", "/v1/models", key=rotated_token)
        assert rotated.status_code == 200, rotated.text
        _until_redis_holds_no_live_jwks(redis)
        fetched: Final = jwks.received.qsize()

        def peer_models_then_fetches() -> tuple[httpx.Response, int]:
            response: Final = peer.request("GET", "/v1/models", key=rotated_token)
            return response, jwks.received.qsize()

        idp.holding.set()
        refreshing: Final = pool.submit(
            eventually, peer_models_then_fetches, lambda seen: seen[1] > fetched, _REFRESH_WINDOW_TTL_SECONDS * 15
        )
        try:
            assert idp.refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = pool.submit(first.request, "GET", "/v1/models", key=token)
            _ = wait([during], timeout=_DURING_REFRESH_TIMEOUT_SECONDS)
        finally:
            idp.holding.clear()
            idp.released.set()
        refreshed, _ = refreshing.result()

        assert (refreshed.status_code, during.result().status_code) == (200, 401), during.result().text


def test_jwt_request_on_a_peer_once_a_fetch_could_have_ended_uses_the_keys_a_refresh_failed_to_share(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rotated_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    idp: Final = _RotatingIdp(*(threading.Event() for _ in range(5)))
    public_key_ttl: Final = 2 * _FETCH_TIMEOUT_SECONDS
    respond: Final = _rotating_idp_respond(private_key, rotated_key, idp)
    with (
        _peers_sharing_the_auth_cache(tmp_path, respond, public_key_ttl) as (first, peer, jwks, redis),
        ThreadPoolExecutor(max_workers=1) as pool,
        Redis(host=redis.host, port=redis.port) as client,
    ):
        token: Final = _admin_jwt(private_key)
        rotated_token: Final = _admin_jwt(rotated_key, _ROTATED_KEY_ID)
        warm: Final = first.request("GET", "/v1/models", key=token)
        assert warm.status_code == 200, warm.text
        fetched: Final = jwks.received.qsize()
        idp.rotated.set()
        idp.holding.set()

        def models_then_fetches() -> tuple[httpx.Response, int]:
            response: Final = first.request("GET", "/v1/models", key=rotated_token)
            return response, jwks.received.qsize()

        refreshing: Final = pool.submit(
            eventually, models_then_fetches, lambda seen: seen[1] > fetched, public_key_ttl * 3
        )
        assert idp.refresh_held.wait(timeout=public_key_ttl * 3), "the JWKS was never refetched"
        held_at: Final = time.monotonic()
        _ = client.config_set("maxmemory-policy", "noeviction")
        _ = client.config_set("maxmemory", 1)
        idp.holding.clear()
        idp.released.set()
        refreshed, _ = refreshing.result()
        _ = client.config_set("maxmemory", 0)
        time.sleep(max(0.0, held_at + _FETCH_TIMEOUT_SECONDS + 3 - time.monotonic()))

        rotated_out: Final = peer.request("GET", "/v1/models", key=token)
        current: Final = peer.request("GET", "/v1/models", key=rotated_token)

        assert refreshed.status_code == 200, refreshed.text
        assert (rotated_out.status_code, current.status_code) == (401, 200), rotated_out.text


def test_jwks_outage_on_a_peer_served_the_stale_keys_through_a_rotating_refresh_verifies_the_rotated_keys(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    rotated_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    idp: Final = _RotatingIdp(*(threading.Event() for _ in range(5)))
    with (
        _peers_sharing_the_auth_cache(tmp_path, _rotating_idp_respond(private_key, rotated_key, idp)) as (
            first,
            peer,
            _,
            redis,
        ),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        token: Final = _admin_jwt(private_key)
        rotated_token: Final = _admin_jwt(rotated_key, _ROTATED_KEY_ID)
        warm: Final = first.request("GET", "/v1/models", key=token)
        assert warm.status_code == 200, warm.text
        _until_redis_holds_no_live_jwks(redis)
        idp.rotated.set()
        idp.holding.set()
        refreshing: Final = pool.submit(first.request, "GET", "/v1/models", key=token)
        try:
            assert idp.refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = pool.submit(peer.request, "GET", "/v1/models", key=token)
            _ = wait([during], timeout=_DURING_REFRESH_TIMEOUT_SECONDS)
        finally:
            idp.holding.clear()
            idp.released.set()
        _ = (refreshing.result(), during.result())
        _until_redis_holds_no_live_jwks(redis)
        idp.unavailable.set()

        peer_outage: Final = peer.request("GET", "/v1/models", key=rotated_token)
        first_outage: Final = first.request("GET", "/v1/models", key=rotated_token)

        assert (peer_outage.status_code, first_outage.status_code) == (200, 200), peer_outage.text


def test_jwt_request_on_a_peer_after_a_shared_jwks_refresh_was_refused_is_denied(tmp_path: Path) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    idp: Final = _HeldIdp(*(threading.Event() for _ in range(4)))
    with (
        _peers_sharing_the_auth_cache(tmp_path, _held_idp_respond(private_key, idp)) as (first, peer, jwks, _),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        token: Final = _admin_jwt(private_key)

        def models_then_fetches() -> tuple[httpx.Response, int]:
            response: Final = first.request("GET", "/v1/models", key=token)
            return response, jwks.received.qsize()

        warm, fetched = models_then_fetches()
        assert warm.status_code == 200, warm.text
        idp.refusing.set()
        idp.holding.set()
        refreshing: Final = pool.submit(
            eventually, models_then_fetches, lambda seen: seen[1] > fetched, _REFRESH_WINDOW_TTL_SECONDS * 15
        )
        try:
            assert idp.refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = pool.submit(peer.request, "GET", "/v1/models", key=token)
            _ = wait([during], timeout=_DURING_REFRESH_TIMEOUT_SECONDS)
        finally:
            idp.holding.clear()
            idp.released.set()
        refused, _ = refreshing.result()
        assert refused.status_code == 401, refused.text
        _ = during.result()

        after: Final = peer.request("GET", "/v1/models", key=token)

        assert after.status_code == 401, after.text


def test_jwt_request_on_a_peer_during_a_shared_jwks_refresh_after_a_refusal_recovered_is_served_the_stale_keys(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    idp: Final = _HeldIdp(*(threading.Event() for _ in range(4)))
    with (
        _peers_sharing_the_auth_cache(tmp_path, _held_idp_respond(private_key, idp)) as (first, peer, jwks, _),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        token: Final = _admin_jwt(private_key)

        def models_then_fetches() -> tuple[httpx.Response, int]:
            response: Final = first.request("GET", "/v1/models", key=token)
            return response, jwks.received.qsize()

        warm, fetched = models_then_fetches()
        assert warm.status_code == 200, warm.text
        idp.refusing.set()
        refused, refused_fetches = eventually(
            models_then_fetches, lambda seen: seen[1] > fetched, seconds=_REFRESH_WINDOW_TTL_SECONDS * 15
        )
        assert refused.status_code == 401, refused.text
        idp.refusing.clear()
        recovered, recovered_fetches = models_then_fetches()
        assert recovered.status_code == 200, recovered.text
        assert recovered_fetches == refused_fetches + 1
        idp.holding.set()
        refreshing: Final = pool.submit(
            eventually,
            models_then_fetches,
            lambda seen: seen[1] > recovered_fetches,
            _REFRESH_WINDOW_TTL_SECONDS * 15,
        )
        try:
            assert idp.refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = peer.client.get(
                "/v1/models", headers={"Authorization": f"Bearer {token}"}, timeout=_DURING_REFRESH_TIMEOUT_SECONDS
            )
            fetches_during: Final = jwks.received.qsize()
        finally:
            idp.holding.clear()
            idp.released.set()
        refreshed, _ = refreshing.result()

        assert during.status_code == 200, during.text
        assert fetches_during == recovered_fetches + 1
        assert refreshed.status_code == 200, refreshed.text


def test_jwt_request_during_a_refresh_is_denied_while_a_repeated_refusal_outlives_the_first_ones_window(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token: Final = _admin_jwt(private_key)
    idp: Final = _HeldIdp(*(threading.Event() for _ in range(4)))
    config: Final = _proxy_config(tmp_path, public_key_ttl=3, public_key_stale_ttl=9)
    with (
        gateway_from_environment() as base,
        wire_server(_held_idp_respond(private_key, idp)) as jwks,
        owned_proxy(base, tmp_path / "proxy", {"JWT_PUBLIC_KEY_URL": f"{jwks.url}/jwks"}, config=config) as gateway,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        warm: Final = gateway.request("GET", "/v1/models", key=token)
        warmed_at: Final = time.time()

        def status_at(seconds_after_warm: float) -> int:
            time.sleep(max(0.0, warmed_at + seconds_after_warm - time.time()))
            return gateway.request("GET", "/v1/models", key=token).status_code

        idp.refusing.set()
        first_refusal: Final = status_at(9)
        idp.refusing.clear()
        recovered: Final = status_at(13)
        idp.refusing.set()
        second_refusal: Final = status_at(17)
        time.sleep(max(0.0, warmed_at + 22.5 - time.time()))
        idp.holding.set()
        refreshing: Final = pool.submit(gateway.request, "GET", "/v1/models", key=token)
        try:
            assert idp.refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = pool.submit(gateway.request, "GET", "/v1/models", key=token)
            _ = wait([during], timeout=_DURING_REFRESH_TIMEOUT_SECONDS)
        finally:
            idp.holding.clear()
            idp.released.set()

        assert (warm.status_code, first_refusal, recovered, second_refusal) == (200, 401, 200, 401)
        assert (refreshing.result().status_code, during.result().status_code) == (401, 401), during.result().text


def test_jwt_request_on_a_peer_during_a_refresh_is_denied_when_another_proxy_refused_after_the_peers_own_refusal(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    idp: Final = _HeldIdp(*(threading.Event() for _ in range(4)))
    with (
        _peers_sharing_the_auth_cache(tmp_path, _held_idp_respond(private_key, idp)) as (first, peer, jwks, redis),
        Redis(host=redis.host, port=redis.port) as shared,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        token: Final = _admin_jwt(private_key)

        def status_then_fetches(gateway: Gateway) -> tuple[int, int]:
            return gateway.request("GET", "/v1/models", key=token).status_code, jwks.received.qsize()

        warm, fetched = status_then_fetches(peer)
        idp.refusing.set()
        own_refusal, _ = eventually(
            lambda: status_then_fetches(peer), lambda seen: seen[1] > fetched, seconds=_REFRESH_WINDOW_TTL_SECONDS * 15
        )
        idp.refusing.clear()
        recovered, _ = status_then_fetches(peer)
        _ = eventually(
            lambda: shared.exists(f"litellm_jwt_auth_keys_{jwks.url}/jwks"),
            lambda held: held == 0,
            seconds=_REFRESH_WINDOW_TTL_SECONDS * 15,
        )
        idp.refusing.set()
        other_refusal, _ = status_then_fetches(first)
        idp.holding.set()
        refreshing: Final = pool.submit(first.request, "GET", "/v1/models", key=token)
        try:
            assert idp.refresh_held.wait(timeout=_REFRESH_WINDOW_TTL_SECONDS * 15), "the JWKS was never refetched"
            during: Final = pool.submit(peer.request, "GET", "/v1/models", key=token)
            _ = wait([during], timeout=_DURING_REFRESH_TIMEOUT_SECONDS)
        finally:
            idp.holding.clear()
            idp.released.set()

        assert (warm, own_refusal, recovered, other_refusal) == (200, 401, 200, 401)
        assert (refreshing.result().status_code, during.result().status_code) == (401, 401), during.result().text


def _expired_reply_after_idp_fails(
    tmp_path: Path,
    key_path: str,
    failing_target: str,
    failure_status: int,
    public_key_ttl: int = _PUBLIC_KEY_TTL_SECONDS,
) -> tuple[httpx.Response, httpx.Response, httpx.Response]:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    failing: Final = threading.Event()
    token: Final = _admin_jwt(private_key)
    with (
        gateway_from_environment() as base,
        wire_server(_idp_respond(private_key, failing, failing_target, failure_status)) as idp,
        owned_proxy(
            base,
            tmp_path / "proxy",
            {"JWT_PUBLIC_KEY_URL": f"{idp.url}{key_path}"},
            config=_proxy_config(tmp_path, public_key_ttl),
        ) as gateway,
    ):

        def models_then_fetches() -> tuple[httpx.Response, int]:
            response: Final = gateway.request("GET", "/v1/models", key=token)
            return response, idp.received.qsize()

        warm, fetched = models_then_fetches()
        failing.set()
        expired, _ = eventually(models_then_fetches, lambda seen: seen[1] > fetched, seconds=public_key_ttl * 15)
        again, _ = models_then_fetches()
        return warm, expired, again


def test_oidc_discovery_5xx_after_expiry_serves_stale_keys(tmp_path: Path) -> None:
    warm, expired, _ = _expired_reply_after_idp_fails(tmp_path, _DISCOVERY_TARGET, _DISCOVERY_TARGET, 503)

    assert warm.status_code == 200, warm.text
    assert expired.status_code == 200, expired.text


def test_jwks_429_after_expiry_serves_stale_keys(tmp_path: Path) -> None:
    warm, expired, _ = _expired_reply_after_idp_fails(tmp_path, "/jwks", "/jwks", 429)

    assert warm.status_code == 200, warm.text
    assert expired.status_code == 200, expired.text


def test_jwks_404_after_expiry_still_denies_with_401(tmp_path: Path) -> None:
    warm, expired, again = _expired_reply_after_idp_fails(tmp_path, "/jwks", "/jwks", 404, _REFRESH_WINDOW_TTL_SECONDS)

    assert warm.status_code == 200, warm.text
    assert (expired.status_code, again.status_code) == (401, 401), (expired.text, again.text)
    assert "returned status 404" in expired.text


def test_jwks_5xx_with_nothing_cached_answers_503_and_backs_off(tmp_path: Path) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    failing: Final = threading.Event()
    failing.set()
    token: Final = _admin_jwt(private_key)
    with (
        gateway_from_environment() as base,
        wire_server(_idp_respond(private_key, failing, "/jwks", 500)) as jwks,
        owned_proxy(
            base, tmp_path / "proxy", {"JWT_PUBLIC_KEY_URL": f"{jwks.url}/jwks"}, config=_proxy_config(tmp_path)
        ) as gateway,
    ):
        first: Final = gateway.request("GET", "/v1/models", key=token)
        second: Final = gateway.request("GET", "/v1/models", key=token)

        assert (first.status_code, second.status_code) == (503, 503), (first.text, second.text)
        assert first.json()["error"]["type"] == "auth_provider_unavailable"
        assert jwks.received.qsize() == 1
        reason: Final = f"Error: JWT Auth: JWKS endpoint {jwks.url}/jwks returned status 500"
        messages: Final = tuple(reply.json()["error"]["message"] for reply in (first, second))
        assert messages[0] == messages[1]
        assert messages[0].endswith(reason), messages[0]
        assert "TransportError" not in messages[0]
        assert "internal" not in messages[0]


def test_refused_jwks_connection_with_nothing_cached_answers_503_naming_the_transport_error(tmp_path: Path) -> None:
    token: Final = _admin_jwt(rsa.generate_private_key(public_exponent=65537, key_size=2048))
    url: Final = f"http://127.0.0.1:{allocate_port()}/jwks"
    with (
        gateway_from_environment() as base,
        owned_proxy(base, tmp_path / "proxy", {"JWT_PUBLIC_KEY_URL": url}, config=_proxy_config(tmp_path)) as gateway,
    ):
        first: Final = gateway.request("GET", "/v1/models", key=token)
        second: Final = gateway.request("GET", "/v1/models", key=token)

        assert (first.status_code, second.status_code) == (503, 503), (first.text, second.text)
        assert first.json()["error"]["type"] == "auth_provider_unavailable"
        reason: Final = f"Error: TransportError fetching {url} after 3 attempts"
        assert first.json()["error"]["message"].endswith(reason), first.text
        assert second.json()["error"]["message"] == first.json()["error"]["message"]


def _discovery_idp(
    private_key: rsa.RSAPrivateKey, holding_discovery: threading.Event, discovery_held: threading.Event
) -> tuple[Callable[[Request], Reply], threading.Event, threading.Event]:
    keys: Final = _signing_keys(private_key)
    moved, release = threading.Event(), threading.Event()

    def respond(request: Request) -> Reply:
        if request.target == _DISCOVERY_TARGET:
            if holding_discovery.is_set():
                discovery_held.set()
                _ = release.wait(timeout=_DURING_REFRESH_TIMEOUT_SECONDS * 10)
            path = "/jwks-moved" if moved.is_set() else "/jwks"
            return Reply(body=json.dumps({"jwks_uri": f"http://{request.headers['host']}{path}"}).encode())
        if request.target == "/jwks" and moved.is_set():
            return Reply(status=404, body=b'{"error":"retired"}')
        return Reply(body=keys)

    return respond, moved, release


def test_jwt_request_during_a_discovery_refresh_follows_a_moved_jwks_uri(tmp_path: Path) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token: Final = _admin_jwt(private_key)
    holding_discovery, discovery_held = threading.Event(), threading.Event()
    respond, moved, release = _discovery_idp(private_key, holding_discovery, discovery_held)
    with (
        gateway_from_environment() as base,
        wire_server(respond) as idp,
        owned_proxy(
            base,
            tmp_path / "proxy",
            {"JWT_PUBLIC_KEY_URL": f"{idp.url}{_DISCOVERY_TARGET}"},
            config=_proxy_config(tmp_path),
        ) as gateway,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        warm: Final = gateway.request("GET", "/v1/models", key=token)
        assert warm.status_code == 200, warm.text
        time.sleep(_PUBLIC_KEY_TTL_SECONDS + 2)
        moved.set()
        holding_discovery.set()
        refreshing: Final = pool.submit(gateway.request, "GET", "/v1/models", key=token)
        try:
            assert discovery_held.wait(timeout=_DURING_REFRESH_TIMEOUT_SECONDS * 10), "discovery was never refetched"
            during: Final = pool.submit(gateway.request, "GET", "/v1/models", key=token)
            _ = wait([during], timeout=_DURING_REFRESH_TIMEOUT_SECONDS)
        finally:
            holding_discovery.clear()
            release.set()

        assert (refreshing.result().status_code, during.result().status_code) == (200, 200), during.result().text


def test_jwt_request_during_a_refresh_after_a_refusal_behind_a_slow_discovery_waits_and_is_denied(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    keys: Final = _signing_keys(private_key)
    token: Final = _admin_jwt(private_key)
    holding_discovery, discovery_held, release_discovery = (threading.Event() for _ in range(3))
    refusing: Final = threading.Event()
    idp_keys: Final = _HeldIdp(refusing, *(threading.Event() for _ in range(3)))

    def respond(request: Request) -> Reply:
        if request.target == _DISCOVERY_TARGET:
            if holding_discovery.is_set():
                discovery_held.set()
                _ = release_discovery.wait(timeout=_DURING_REFRESH_TIMEOUT_SECONDS * 10)
            return Reply(body=json.dumps({"jwks_uri": f"http://{request.headers['host']}/jwks"}).encode())
        if idp_keys.holding.is_set():
            idp_keys.refresh_held.set()
            _ = idp_keys.released.wait(timeout=_DURING_REFRESH_TIMEOUT_SECONDS * 10)
        if refusing.is_set():
            return Reply(status=404, body=b'{"error":"not found"}')
        return Reply(body=keys)

    with (
        gateway_from_environment() as base,
        wire_server(respond) as idp,
        owned_proxy(
            base,
            tmp_path / "proxy",
            {"JWT_PUBLIC_KEY_URL": f"{idp.url}{_DISCOVERY_TARGET}"},
            config=_proxy_config(tmp_path),
        ) as gateway,
        ThreadPoolExecutor(max_workers=4) as pool,
    ):

        def status() -> int:
            return gateway.request("GET", "/v1/models", key=token).status_code

        warm: Final = status()
        time.sleep(_PUBLIC_KEY_TTL_SECONDS + 1)
        holding_discovery.set()
        slow_refusal: Final = pool.submit(status)
        assert discovery_held.wait(timeout=_DURING_REFRESH_TIMEOUT_SECONDS * 10), "discovery was never refetched"
        later_refresh: Final = pool.submit(status)
        _ = wait([later_refresh], timeout=_DURING_REFRESH_TIMEOUT_SECONDS)
        refusing.set()
        time.sleep(_PUBLIC_KEY_TTL_SECONDS + 0.5)
        holding_discovery.clear()
        release_discovery.set()
        assert slow_refusal.result() == 401
        _ = later_refresh.result()
        idp_keys.holding.set()
        refreshing: Final = pool.submit(status)
        try:
            assert idp_keys.refresh_held.wait(timeout=_DURING_REFRESH_TIMEOUT_SECONDS * 10), "JWKS never refetched"
            during: Final = pool.submit(status)
            _, pending = wait([during], timeout=_DURING_REFRESH_TIMEOUT_SECONDS)
            assert during in pending, during.result()
        finally:
            idp_keys.holding.clear()
            idp_keys.released.set()

        assert (warm, refreshing.result(), during.result()) == (200, 401, 401)


def test_jwks_outage_fetch_that_outlives_the_stale_copy_answers_503(tmp_path: Path) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    keys: Final = _signing_keys(private_key)
    token: Final = _admin_jwt(private_key)
    failing, slowed = threading.Event(), threading.Event()
    stale_ttl: Final = 6

    def respond(request: Request) -> Reply:
        assert request.target == "/jwks"
        if not failing.is_set():
            return Reply(body=keys)
        if not slowed.is_set():
            slowed.set()
            time.sleep(stale_ttl + 0.5)
        return Reply(status=503, body=b'{"error":"unavailable"}')

    with (
        gateway_from_environment() as base,
        wire_server(respond) as idp,
        owned_proxy(
            base,
            tmp_path / "proxy",
            {"JWT_PUBLIC_KEY_URL": f"{idp.url}/jwks"},
            config=_proxy_config(tmp_path, public_key_stale_ttl=stale_ttl),
        ) as gateway,
    ):
        warm: Final = gateway.request("GET", "/v1/models", key=token)
        warmed_at: Final = time.monotonic()
        failing.set()
        time.sleep(max(0.0, warmed_at + _PUBLIC_KEY_TTL_SECONDS + 1 - time.monotonic()))
        outage: Final = gateway.request("GET", "/v1/models", key=token)
        answered: Final = time.monotonic() - warmed_at

        assert warm.status_code == 200, warm.text
        assert answered > _PUBLIC_KEY_TTL_SECONDS + stale_ttl, answered
        assert outage.status_code == 503, outage.text
        assert outage.json()["error"]["type"] == "auth_provider_unavailable"


def test_jwks_outage_on_a_peer_serves_its_refreshed_stale_copy_after_redis_loses_it(tmp_path: Path) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    failing: Final = threading.Event()
    in_memory_backfill_ttl_seconds: Final = 60
    with _peers_sharing_the_auth_cache(tmp_path, _idp_respond(private_key, failing, "/jwks", 500)) as (
        first,
        peer,
        jwks,
        redis,
    ):
        token: Final = _admin_jwt(private_key)
        warm: Final = first.request("GET", "/v1/models", key=token)
        time.sleep(_REFRESH_WINDOW_TTL_SECONDS + 1)
        fetched: Final = jwks.received.qsize()
        peer_refresh: Final = peer.request("GET", "/v1/models", key=token)
        peer_fetched: Final = jwks.received.qsize()
        time.sleep(in_memory_backfill_ttl_seconds + 5)
        failing.set()
        with Redis(host=redis.host, port=redis.port) as client:
            lost: Final = tuple(client.scan_iter("litellm_stale_*"))
            assert lost, "the stale copy never reached Redis"
            _ = client.delete(*lost)

        outage: Final = peer.request("GET", "/v1/models", key=token)

        assert (warm.status_code, peer_refresh.status_code) == (200, 200), peer_refresh.text
        assert peer_fetched == fetched + 1
        assert outage.status_code == 200, outage.text


def test_jwks_outage_serves_the_stale_keys_when_the_auth_cache_only_has_room_for_the_keys_and_their_copy(
    tmp_path: Path,
) -> None:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    failing: Final = threading.Event()
    token: Final = _admin_jwt(private_key)
    with (
        gateway_from_environment() as base,
        wire_server(_idp_respond(private_key, failing, "/jwks", 500)) as jwks,
        owned_proxy(
            base,
            tmp_path / "proxy",
            {"JWT_PUBLIC_KEY_URL": f"{jwks.url}/jwks"},
            config=_proxy_config(tmp_path, public_key_stale_ttl=20, auth_cache_max_size=3),
        ) as gateway,
    ):
        warm: Final = gateway.request("GET", "/v1/models", key=token)
        warmed_at: Final = time.monotonic()
        failing.set()
        time.sleep(max(0.0, warmed_at + _PUBLIC_KEY_TTL_SECONDS + 1 - time.monotonic()))

        outage: Final = gateway.request("GET", "/v1/models", key=token)
        during_backoff: Final = gateway.request("GET", "/v1/models", key=token)

        assert (warm.status_code, outage.status_code, during_backoff.status_code) == (200, 200, 200), outage.text
