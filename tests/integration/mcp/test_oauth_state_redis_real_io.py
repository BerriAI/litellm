import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from http.cookies import SimpleCookie
from pathlib import Path
from secrets import token_urlsafe
from time import time_ns
from typing import Final
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi import HTTPException
from fastapi.responses import Response
from redis import Redis
from starlette.requests import Request

from litellm.caching.redis_cache import RedisCache
from litellm.proxy import proxy_server
from litellm.proxy.mcp_server.discoverable_endpoints import (
    _oauth_state_cookie_name,
    authorize_with_server,
    callback,
)
from litellm.types.mcp import MCPAuth, MCPTransport
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from tests.integration._support.ports import allocate_port
from tests.integration._support.redis_process import owned_redis

_CLIENT_REDIRECT: Final = "http://127.0.0.1:6274/oauth/callback"
_OVERSIZED_CLIENT_STATE: Final = "client-state-" + "x" * 4096
_NEAR_LIMIT_CLIENT_STATE: Final = "x" * 2510
_INCOMPLETE_PAGE: Final = b"<html><body>Authentication incomplete. You can close this window.</body></html>"
_INVALID_STATE_PAGE: Final = (
    b"<html><body><h2>Authentication failed</h2><p><strong>Error:</strong> invalid_state</p>"
    b"<p>The OAuth sign-in session cookie was not found or has already expired. "
    b"Please close this window and start the sign-in flow again.</p>"
    b"<p>You can close this window and try again.</p></body></html>"
)
_SERVER: Final = MCPServer(
    server_id="tickets_server",
    name="tickets",
    transport=MCPTransport.http,
    auth_type=MCPAuth.oauth2,
    client_id="upstream-client-id",
    authorization_url="https://idp.example.com/oauth/authorize",
    token_url="https://idp.example.com/oauth/token",
)


class _BothReadsBeforeEitherDelete(RedisCache):
    def __init__(self, *, host: str, port: int) -> None:
        super().__init__(host=host, port=port)
        self.reads_done: Final = asyncio.Barrier(2)

    async def async_get_cache(
        self,
        key: str,
        *args: object,
        **kwargs: object,  # kwargs-ok: mirrors RedisCache
    ) -> object:
        value: Final = await super().async_get_cache(key, *args, **kwargs)
        await self.reads_done.wait()
        return value


class _DeleteRefusedAfterRead(RedisCache):
    def __init__(self, *, host: str, port: int) -> None:
        super().__init__(host=host, port=port)
        self.admin: Final = Redis(host=host, port=port)

    async def async_get_cache(
        self,
        key: str,
        *args: object,
        **kwargs: object,  # kwargs-ok: mirrors RedisCache
    ) -> object:
        value: Final = await super().async_get_cache(key, *args, **kwargs)
        self.admin.execute_command("ACL", "SETUSER", "default", "-del")
        return value


def _browser_request(cookie: str | None = None) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "scheme": "https",
            "server": ("proxy.example.com", 443),
            "path": "/",
            "root_path": "",
            "query_string": b"",
            "headers": [(b"host", b"proxy.example.com"), *([(b"cookie", cookie.encode())] if cookie else [])],
        }
    )


@asynccontextmanager
async def _published(cache: RedisCache | None) -> AsyncIterator[None]:
    previous_cache: Final = proxy_server.redis_usage_cache
    proxy_server._set_redis_usage_cache(cache)
    try:
        yield
    finally:
        proxy_server._set_redis_usage_cache(previous_cache)
        if cache is not None:
            await cache.disconnect()


def _proxy_redis(host: str, port: int) -> AbstractAsyncContextManager[None]:
    return _published(RedisCache(host=host, port=port))


async def _start_sign_in(client_state: str = _OVERSIZED_CLIENT_STATE) -> tuple[str, str, str, str]:
    authorize: Final = await authorize_with_server(
        request=_browser_request(),
        mcp_server=_SERVER,
        client_id="upstream-client-id",
        redirect_uri=_CLIENT_REDIRECT,
        state=client_state,
        code_challenge="challenge",
        code_challenge_method="S256",
    )
    relay_state: Final = parse_qs(urlsplit(authorize.headers["location"]).query)["state"][0]
    cookie_name: Final = _oauth_state_cookie_name(relay_state)
    set_cookie: Final = authorize.headers["set-cookie"]
    return relay_state, cookie_name, SimpleCookie(set_cookie)[cookie_name].value, set_cookie


def _client_query(response: Response) -> Mapping[str, Sequence[str]]:
    location: Final = response.headers["location"]
    assert location.startswith(_CLIENT_REDIRECT)
    return parse_qs(urlsplit(location).query)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream_reply, repeated_status, repeated_page",
    [
        ({"code": "upstream-auth-code"}, 400, _INVALID_STATE_PAGE),
        ({"error": "access_denied"}, 400, b"<p><strong>Error:</strong> access_denied</p>"),
    ],
    ids=["authorization-code", "authorization-error"],
)
async def test_oauth_state_round_trips_through_redis_exactly_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    upstream_reply: Mapping[str, str],
    repeated_status: int,
    repeated_page: bytes,
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    with owned_redis(tmp_path) as redis, Redis(host=redis.host, port=redis.port) as client:
        async with _proxy_redis(redis.host, redis.port):
            authorize_started_ms: Final = time_ns() // 1_000_000
            relay_state, cookie_name, cookie_value, _ = await _start_sign_in()
            authorize_finished_ms: Final = time_ns() // 1_000_000
            browser_nonce: Final = cookie_value.removeprefix("redis:").partition(".")[0]
            redis_key: Final = f"mcp_oauth_state:{relay_state}:{browser_nonce}"
            expires_at_ms: Final = client.execute_command("PEXPIRETIME", redis_key)
            browser: Final = _browser_request(f"{cookie_name}={cookie_value}")
            first: Final = await callback(request=browser, state=relay_state, **upstream_reply)
            key_left_after_callback: Final = client.exists(redis_key)
            repeated: Final = await callback(request=browser, state=relay_state, **upstream_reply)

    assert cookie_value.startswith("redis:")
    assert expires_at_ms - 600_000 in range(authorize_started_ms, authorize_finished_ms + 1)
    assert first.status_code == 302
    assert _client_query(first) == {
        **{name: [value] for name, value in upstream_reply.items()},
        "state": [_OVERSIZED_CLIENT_STATE],
    }
    assert key_left_after_callback == 0
    assert SimpleCookie(first.headers["set-cookie"])[cookie_name]["max-age"] == "0"
    assert repeated.status_code == repeated_status
    assert repeated_page in repeated.body


@pytest.mark.asyncio
async def test_two_callbacks_that_both_read_the_redis_state_complete_sign_in_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    with owned_redis(tmp_path) as redis:
        async with _published(_BothReadsBeforeEitherDelete(host=redis.host, port=redis.port)):
            relay_state, cookie_name, cookie_value, _ = await _start_sign_in()
            browser: Final = _browser_request(f"{cookie_name}={cookie_value}")
            async with asyncio.timeout(10):
                first, second = await asyncio.gather(
                    callback(request=browser, code="upstream-auth-code", state=relay_state),
                    callback(request=browser, code="upstream-auth-code", state=relay_state),
                )

    assert sorted([first.status_code, second.status_code]) == [302, 400]
    assert _INVALID_STATE_PAGE in (first.body + second.body)


@pytest.mark.asyncio
async def test_callback_with_a_mismatched_nonce_leaves_the_redis_state_for_the_real_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    with owned_redis(tmp_path) as redis:
        async with _proxy_redis(redis.host, redis.port):
            relay_state, cookie_name, cookie_value, _ = await _start_sign_in()
            mismatched: Final = await callback(
                request=_browser_request(f"{cookie_name}=redis:{token_urlsafe(32)}"),
                code="upstream-auth-code",
                state=relay_state,
            )
            matching: Final = await callback(
                request=_browser_request(f"{cookie_name}={cookie_value}"),
                code="upstream-auth-code",
                state=relay_state,
            )

    assert mismatched.status_code == 400
    assert mismatched.body == _INVALID_STATE_PAGE
    assert _client_query(matching) == {"code": ["upstream-auth-code"], "state": [_OVERSIZED_CLIENT_STATE]}


@pytest.mark.asyncio
async def test_state_that_fits_a_cookie_stays_in_the_cookie_even_with_redis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    with owned_redis(tmp_path) as redis, Redis(host=redis.host, port=redis.port) as client:
        async with _proxy_redis(redis.host, redis.port):
            relay_state, cookie_name, cookie_value, _ = await _start_sign_in("client-state")
            keys_after_authorize: Final = client.dbsize()
            completed: Final = await callback(
                request=_browser_request(f"{cookie_name}={cookie_value}"), code="upstream-auth-code", state=relay_state
            )

    assert not cookie_value.startswith("redis:")
    assert keys_after_authorize == 0
    assert _client_query(completed) == {"code": ["upstream-auth-code"], "state": ["client-state"]}


@pytest.mark.asyncio
async def test_near_limit_state_goes_to_redis_when_configured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    with owned_redis(tmp_path) as redis:
        async with _proxy_redis(redis.host, redis.port):
            relay_state, cookie_name, cookie_value, _ = await _start_sign_in(_NEAR_LIMIT_CLIENT_STATE)
            completed: Final = await callback(
                request=_browser_request(f"{cookie_name}={cookie_value}"), code="upstream-auth-code", state=relay_state
            )

    assert cookie_value.startswith("redis:")
    assert _client_query(completed) == {"code": ["upstream-auth-code"], "state": [_NEAR_LIMIT_CLIENT_STATE]}


@pytest.mark.asyncio
async def test_near_limit_state_with_redis_down_falls_back_to_mains_inline_cookie(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    async with _proxy_redis("127.0.0.1", allocate_port()):
        _, _, cookie_value, set_cookie = await _start_sign_in(_NEAR_LIMIT_CLIENT_STATE)

    assert not cookie_value.startswith("redis:")
    assert len(set_cookie) > 4096
    assert len(set_cookie.partition(";")[0]) <= 4096


@pytest.mark.asyncio
async def test_oversized_state_with_redis_down_is_refused_before_the_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    async with _proxy_redis("127.0.0.1", allocate_port()):
        with pytest.raises(HTTPException) as refused:
            await _start_sign_in()

    assert refused.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "nonce, redis_at_callback",
    [("", "live"), ("issued", "down"), ("issued", "not-configured")],
    ids=["empty-nonce", "redis-down", "redis-not-configured"],
)
async def test_callback_with_an_unreadable_redis_cookie_does_not_complete_sign_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nonce: str, redis_at_callback: str
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    with owned_redis(tmp_path) as redis:
        async with _proxy_redis(redis.host, redis.port):
            relay_state, cookie_name, cookie_value, _ = await _start_sign_in()
        callback_redis: Final[Mapping[str, Callable[[], AbstractAsyncContextManager[None]]]] = {
            "live": lambda: _proxy_redis(redis.host, redis.port),
            "down": lambda: _proxy_redis("127.0.0.1", allocate_port()),
            "not-configured": lambda: _published(None),
        }
        sent_cookie: Final = cookie_value if nonce == "issued" else "redis:"
        async with callback_redis[redis_at_callback]():
            response: Final = await callback(
                request=_browser_request(f"{cookie_name}={sent_cookie}"), code="upstream-auth-code", state=relay_state
            )

    assert cookie_value.startswith("redis:")
    assert response.status_code == 400
    assert response.body == _INVALID_STATE_PAGE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream_reply, fault_status, fault_page",
    [
        ({"code": "upstream-auth-code"}, 400, _INVALID_STATE_PAGE),
        ({"error": "access_denied"}, 400, b"<p><strong>Error:</strong> access_denied</p>"),
    ],
    ids=["authorization-code", "authorization-error"],
)
async def test_callback_retried_after_a_redis_fault_completes_sign_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    upstream_reply: Mapping[str, str],
    fault_status: int,
    fault_page: bytes,
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    with owned_redis(tmp_path) as redis:
        async with _proxy_redis(redis.host, redis.port):
            relay_state, cookie_name, cookie_value, _ = await _start_sign_in()
        browser: Final = _browser_request(f"{cookie_name}={cookie_value}")
        async with _proxy_redis("127.0.0.1", allocate_port()):
            during_fault: Final = await callback(request=browser, state=relay_state, **upstream_reply)
        async with _proxy_redis(redis.host, redis.port):
            retried: Final = await callback(request=browser, state=relay_state, **upstream_reply)

    assert during_fault.status_code == fault_status
    assert fault_page in during_fault.body
    assert "set-cookie" not in during_fault.headers
    assert _client_query(retried) == {
        **{name: [value] for name, value in upstream_reply.items()},
        "state": [_OVERSIZED_CLIENT_STATE],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "upstream_reply, status, page",
    [
        ({"code": "upstream-auth-code"}, 400, _INVALID_STATE_PAGE),
        ({"error": "access_denied"}, 400, b"<p><strong>Error:</strong> access_denied</p>"),
    ],
    ids=["authorization-code", "authorization-error"],
)
async def test_redis_fault_while_consuming_the_state_rejects_the_callback_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upstream_reply: Mapping[str, str], status: int, page: bytes
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    with owned_redis(tmp_path) as redis:
        cache: Final = _DeleteRefusedAfterRead(host=redis.host, port=redis.port)
        try:
            async with _published(cache):
                relay_state, cookie_name, cookie_value, _ = await _start_sign_in()
                response: Final = await callback(
                    request=_browser_request(f"{cookie_name}={cookie_value}"), state=relay_state, **upstream_reply
                )
        finally:
            cache.admin.close()

    assert response.status_code == status
    assert page in response.body


@pytest.mark.asyncio
async def test_state_above_redis_cap_is_rejected_without_writing_to_redis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    with owned_redis(tmp_path) as redis, Redis(host=redis.host, port=redis.port) as client:
        async with _proxy_redis(redis.host, redis.port):
            with pytest.raises(HTTPException) as refused:
                await _start_sign_in("x" * (128 * 1024))
            keys_after: Final = client.dbsize()

    assert refused.value.status_code == 400
    assert keys_after == 0


@pytest.mark.asyncio
async def test_forged_redis_cookie_is_rejected_before_touching_redis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    with owned_redis(tmp_path) as redis, Redis(host=redis.host, port=redis.port) as client:
        async with _proxy_redis(redis.host, redis.port):
            relay_state, cookie_name, cookie_value, _ = await _start_sign_in()
            other_state, _, other_cookie, _ = await _start_sign_in()
            assert relay_state != other_state
            misses_before: Final = int(client.info("stats")["keyspace_misses"])
            forged_cases: Final = (
                f"redis:{token_urlsafe(32)}",
                f"{cookie_value}tampered",
                other_cookie,
            )
            responses: Final = [
                await callback(
                    request=_browser_request(f"{cookie_name}={bad_cookie}"),
                    code="upstream-auth-code",
                    state=relay_state,
                )
                for bad_cookie in forged_cases
            ]
            misses_after: Final = int(client.info("stats")["keyspace_misses"])

    assert all(r.status_code == 400 and r.body == _INVALID_STATE_PAGE for r in responses)
    assert misses_after == misses_before


@pytest.mark.asyncio
async def test_redis_stored_ciphertext_cannot_be_replayed_via_legacy_state_param(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", token_urlsafe())
    with owned_redis(tmp_path) as redis, Redis(host=redis.host, port=redis.port) as client:
        async with _proxy_redis(redis.host, redis.port):
            relay_state, _, cookie_value, _ = await _start_sign_in()
            browser_nonce: Final = cookie_value.removeprefix("redis:").partition(".")[0]
            stored_raw: Final = client.get(f"mcp_oauth_state:{relay_state}:{browser_nonce}")
            assert isinstance(stored_raw, bytes)
            stored_text: Final = json.loads(stored_raw)
            assert isinstance(stored_text, str)
            assert stored_text.startswith("redis_v1:")
            stripped_inner: Final = stored_text.removeprefix("redis_v1:")
            raw_replay: Final = await callback(request=_browser_request(), code="upstream-auth-code", state=stored_text)
            stripped_replay: Final = await callback(
                request=_browser_request(), code="upstream-auth-code", state=stripped_inner
            )

    assert raw_replay.status_code == 200
    assert raw_replay.body == _INCOMPLETE_PAGE
    assert stripped_replay.status_code == 200
    assert stripped_replay.body == _INCOMPLETE_PAGE
