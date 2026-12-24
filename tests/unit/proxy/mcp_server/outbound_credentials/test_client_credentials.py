"""Tests for the client_credentials (M2M) token source and its retrying bearer auth.

These are the behavior-contract spec: grant shape (scopes / audience / client auth method),
rotation-aware cache keying, expires_in-driven expiry, error classification, and the
401 -> discard -> refetch -> retry-once recovery in ``ClientCredentialsBearerAuth``.
"""

import asyncio
import socket
from typing import Final
from unittest.mock import patch

import httpx
import httpx2
import pytest
from pydantic import SecretStr

from litellm.proxy.mcp_server.outbound_credentials.client_credentials import (
    ClientCredentialsBearerAuth,
    ClientCredentialsTokenSource,
    TokenEndpointDenied,
    TokenEndpointOutcome,
    TokenEndpointSuccess,
    TokenEndpointUnreachable,
    post_client_credentials_grant,
)
from litellm.proxy.mcp_server.outbound_credentials.oauth_token_store import InMemoryTokenCacheBackend, OAuthToken
from litellm.proxy.mcp_server.outbound_credentials.result import Error, Ok
from litellm.proxy.mcp_server.outbound_credentials.types import (
    ClientCredentialsConfig,
)


class _Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class _FakePoster:
    """Records every grant POST and returns canned outcomes (last one repeats)."""

    def __init__(self, outcomes: "list[TokenEndpointOutcome]") -> None:
        self._outcomes = outcomes
        self.calls: "list[tuple[str, dict[str, str], dict[str, str]]]" = []

    async def __call__(self, url: str, form: "dict[str, str]", headers: "dict[str, str]") -> TokenEndpointOutcome:
        self.calls.append((url, dict(form), dict(headers)))
        index = min(len(self.calls) - 1, len(self._outcomes) - 1)
        return self._outcomes[index]


def _success(access_token: str = "m2m-token", **extra: object) -> TokenEndpointSuccess:
    return TokenEndpointSuccess(body={"access_token": access_token, **extra})


def _config(**overrides: object) -> ClientCredentialsConfig:
    fields: "dict[str, object]" = {
        "client_id": "cid",
        "client_secret": SecretStr("csec"),
        "token_url": "https://idp.example.com/token",
        **overrides,
    }
    return ClientCredentialsConfig.model_validate(fields)


@pytest.mark.asyncio
async def test_default_grant_reuses_a_token_written_before_profiles_were_supported() -> None:
    backend: Final = InMemoryTokenCacheBackend()
    legacy_identity: Final = "f94bc70c267d12b2d5629a47df9aa834af605e299519b38a0919a4b908286597"
    await backend.set(legacy_identity, "server", OAuthToken(access_token="still-valid"), 300)
    poster: Final = _FakePoster([_success("named-token")])
    source: Final = ClientCredentialsTokenSource(poster, backend=backend)

    unnamed: Final = await source.get("server", _config())
    named: Final = await source.get("server", _config(profile_id="bot"))
    assert isinstance(unnamed, Ok) and unnamed.ok.access_token == "still-valid"
    assert isinstance(named, Ok) and named.ok.access_token == "named-token"
    assert len(poster.calls) == 1


@pytest.mark.asyncio
async def test_refetch_replaces_only_the_named_profiles_token_when_credentials_match() -> None:
    poster: Final = _FakePoster([_success(token, expires_in=3600) for token in ("default", "first", "other", "fresh")])
    source: Final = ClientCredentialsTokenSource(poster)
    for profile in (None, "bot", "other"):
        await source.get("server", _config(profile_id=profile))

    assert await source.refetch("server", _config(profile_id="BOT"), "first") == "fresh"
    for profile, expected in ((None, "default"), ("bot", "fresh"), ("other", "other")):
        result: Final = await source.get("server", _config(profile_id=profile))
        assert isinstance(result, Ok) and result.ok.access_token == expected
    assert len(poster.calls) == 4


@pytest.mark.asyncio
async def test_slow_grant_does_not_block_a_different_profile_with_identical_credentials() -> None:
    started: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def post(url: str, form: dict[str, str], headers: dict[str, str]) -> TokenEndpointOutcome:
        if started.is_set():
            return _success("fast")
        started.set()
        await release.wait()
        return _success("slow")

    source: Final = ClientCredentialsTokenSource(post)
    slow: Final = asyncio.create_task(source.get("server", _config(profile_id="first")))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        fast: Final = await asyncio.wait_for(source.get("server", _config(profile_id="second")), timeout=5)
    finally:
        release.set()
        resumed: Final = await slow
    assert isinstance(fast, Ok) and fast.ok.access_token == "fast"
    assert isinstance(resumed, Ok) and resumed.ok.access_token == "slow"


@pytest.mark.asyncio
async def test_grant_posts_client_credentials_with_scopes_and_audience():
    poster = _FakePoster([_success()])
    source = ClientCredentialsTokenSource(poster)
    result = await source.get("s", _config(scopes=("read", "write"), audience="https://api.example.com"))
    assert isinstance(result, Ok)
    assert result.ok.access_token == "m2m-token"
    url, form, _headers = poster.calls[0]
    assert url == "https://idp.example.com/token"
    assert form["grant_type"] == "client_credentials"
    assert form["scope"] == "read write"
    assert form["audience"] == "https://api.example.com"
    assert form["client_id"] == "cid"
    assert form["client_secret"] == "csec"


@pytest.mark.asyncio
async def test_grant_omits_scope_and_audience_when_not_configured():
    poster = _FakePoster([_success()])
    await ClientCredentialsTokenSource(poster).get("s", _config())
    _url, form, _headers = poster.calls[0]
    assert "scope" not in form
    assert "audience" not in form
    assert "resource" not in form


@pytest.mark.asyncio
async def test_grant_sends_rfc8707_resource_indicator():
    """HTTP/SSE M2M tool traffic resolves through this v2 arm, so the RFC 8707 resource must ride it
    too or a strict authorization server keeps answering invalid_target on the primary M2M path."""
    poster = _FakePoster([_success()])
    await ClientCredentialsTokenSource(poster).get("s", _config(upstream_resource="api://finance-audience"))
    _url, form, _headers = poster.calls[0]
    assert form["resource"] == "api://finance-audience"


@pytest.mark.asyncio
async def test_changing_only_the_resource_mints_a_fresh_token():
    """The resource is part of the mint identity: retargeting a live M2M server must not keep serving
    the token minted for the previous audience."""
    poster = _FakePoster(
        [_success(access_token="tok-a", expires_in=3600), _success(access_token="tok-b", expires_in=3600)]
    )
    source = ClientCredentialsTokenSource(poster)
    first = await source.get("s", _config(upstream_resource="api://one"))
    second = await source.get("s", _config(upstream_resource="api://two"))
    assert isinstance(first, Ok) and isinstance(second, Ok)
    assert first.ok.access_token == "tok-a"
    assert second.ok.access_token == "tok-b"
    assert len(poster.calls) == 2


@pytest.mark.asyncio
async def test_grant_honors_client_secret_basic():
    poster = _FakePoster([_success()])
    await ClientCredentialsTokenSource(poster).get("s", _config(token_endpoint_auth_method="client_secret_basic"))
    _url, form, headers = poster.calls[0]
    assert headers["Authorization"].startswith("Basic ")
    assert "client_secret" not in form
    assert "client_id" not in form


@pytest.mark.asyncio
async def test_missing_grant_fields_are_misconfigured_and_never_posted():
    poster = _FakePoster([_success()])
    result = await ClientCredentialsTokenSource(poster).get(
        "s", ClientCredentialsConfig(client_id="cid", client_secret=SecretStr("csec"))
    )
    assert isinstance(result, Error)
    assert result.error.tag == "misconfigured"
    assert "token_url" in result.error.summary
    assert poster.calls == []


@pytest.mark.asyncio
async def test_token_is_cached_across_gets():
    poster = _FakePoster([_success(expires_in=3600)])
    source = ClientCredentialsTokenSource(poster)
    first = await source.get("s", _config())
    second = await source.get("s", _config())
    assert isinstance(first, Ok) and isinstance(second, Ok)
    assert second.ok.access_token == first.ok.access_token
    assert len(poster.calls) == 1


@pytest.mark.asyncio
async def test_expires_in_bounds_the_cache_lifetime():
    clock = _Clock(1000.0)
    poster = _FakePoster([_success("t1", expires_in=120), _success("t2", expires_in=120)])
    source = ClientCredentialsTokenSource(poster, expiry_skew_seconds=60.0, clock=clock)
    first = await source.get("s", _config())
    assert isinstance(first, Ok)
    assert first.ok.expires_at == 1120.0
    clock.t = 1059.0  # within expires_in - skew
    assert len(poster.calls) == 1
    within = await source.get("s", _config())
    assert isinstance(within, Ok) and within.ok.access_token == "t1"
    clock.t = 1061.0  # past expires_in - skew: the entry lapsed before the real token does
    lapsed = await source.get("s", _config())
    assert isinstance(lapsed, Ok) and lapsed.ok.access_token == "t2"
    assert len(poster.calls) == 2


@pytest.mark.asyncio
async def test_short_lived_token_is_never_served_past_its_expiry():
    # expires_in below the skew must not be floored into serving an expired token: the cache
    # entry lapses with the token itself, and the next get re-fetches.
    clock = _Clock(1000.0)
    poster = _FakePoster([_success("t1", expires_in=5), _success("t2", expires_in=5)])
    source = ClientCredentialsTokenSource(poster, expiry_skew_seconds=60.0, min_cache_seconds=10.0, clock=clock)
    first = await source.get("s", _config())
    assert isinstance(first, Ok) and first.ok.access_token == "t1"
    clock.t = 1004.0  # still within the token's real lifetime
    within = await source.get("s", _config())
    assert isinstance(within, Ok) and within.ok.access_token == "t1"
    clock.t = 1006.0  # past expires_at: the floor must not keep serving t1
    lapsed = await source.get("s", _config())
    assert isinstance(lapsed, Ok) and lapsed.ok.access_token == "t2"
    assert len(poster.calls) == 2


class _RecordingBackend:
    """A TokenCacheBackend spy: records every write so a test can assert none happened."""

    def __init__(self) -> None:
        self.set_ttls: list[float] = []

    async def get(self, identity_key: str, server_id: str):
        return None

    async def set(self, identity_key: str, server_id: str, token, ttl_seconds: float) -> None:
        self.set_ttls.append(ttl_seconds)

    async def delete(self, identity_key: str, server_id: str) -> None:
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("expires_in", [0, -30])
async def test_non_positive_expires_in_writes_no_cache_entry(expires_in):
    # A dead-on-arrival entry (ttl 0) must not be written at all: it can never be served, but it
    # would occupy a slot in the bounded backend and could evict a live token. The mint itself
    # still succeeds for the current request, and the next get re-fetches.
    backend = _RecordingBackend()
    poster = _FakePoster([_success("t1", expires_in=expires_in), _success("t2", expires_in=expires_in)])
    source = ClientCredentialsTokenSource(poster, backend=backend)
    first = await source.get("s", _config())
    assert isinstance(first, Ok) and first.ok.access_token == "t1"
    again = await source.get("s", _config())
    assert isinstance(again, Ok) and again.ok.access_token == "t2"
    assert backend.set_ttls == []
    assert len(poster.calls) == 2


@pytest.mark.asyncio
async def test_profile_churn_preserves_an_inflight_grant() -> None:
    started: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def post(url: str, form: dict[str, str], headers: dict[str, str]) -> TokenEndpointOutcome:
        if started.is_set():
            return _success("other")
        started.set()
        await release.wait()
        return _success("first")

    source: Final = ClientCredentialsTokenSource(post, max_locks=1)
    first: Final = asyncio.create_task(source.get("server", _config(profile_id="first")))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.wait_for(source.get("server", _config(profile_id="second")), timeout=5)
        duplicate: Final = asyncio.create_task(source.get("server", _config(profile_id="FIRST")))
        asyncio.get_running_loop().call_soon(release.set)
        assert await duplicate == await first
    finally:
        release.set()
        await first


@pytest.mark.asyncio
async def test_missing_expires_in_is_cached_briefly_not_an_hour():
    clock = _Clock(1000.0)
    poster = _FakePoster([_success("t1"), _success("t2")])
    source = ClientCredentialsTokenSource(poster, default_ttl_seconds=300.0, clock=clock)
    first = await source.get("s", _config())
    assert isinstance(first, Ok)
    assert first.ok.expires_at is None
    clock.t = 1301.0  # past the default TTL; v1 would still be serving its 3600s-cached token
    second = await source.get("s", _config())
    assert isinstance(second, Ok) and second.ok.access_token == "t2"
    assert len(poster.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rotation",
    [
        {"client_secret": SecretStr("rotated")},
        {"client_id": "cid-2"},
        {"scopes": ("admin",)},
        {"audience": "https://other.example.com"},
        {"token_url": "https://idp2.example.com/token"},
    ],
)
async def test_credential_rotation_invalidates_the_cached_token(rotation):
    poster = _FakePoster([_success("old", expires_in=3600), _success("new", expires_in=3600)])
    source = ClientCredentialsTokenSource(poster)
    before = await source.get("s", _config())
    after = await source.get("s", _config(**rotation))
    assert isinstance(before, Ok) and before.ok.access_token == "old"
    assert isinstance(after, Ok) and after.ok.access_token == "new"
    assert len(poster.calls) == 2


@pytest.mark.asyncio
async def test_idp_4xx_is_misconfigured_and_5xx_is_unavailable():
    denied = await ClientCredentialsTokenSource(
        _FakePoster([TokenEndpointDenied(status_code=401, detail="HTTP 401")])
    ).get("s", _config())
    assert isinstance(denied, Error) and denied.error.tag == "misconfigured"
    down = await ClientCredentialsTokenSource(
        _FakePoster([TokenEndpointDenied(status_code=503, detail="HTTP 503")])
    ).get("s", _config())
    assert isinstance(down, Error) and down.error.tag == "upstream_unavailable"
    unreachable = await ClientCredentialsTokenSource(_FakePoster([TokenEndpointUnreachable(detail="dns")])).get(
        "s", _config()
    )
    assert isinstance(unreachable, Error) and unreachable.error.tag == "upstream_unavailable"


@pytest.mark.asyncio
async def test_response_without_access_token_is_misconfigured():
    poster = _FakePoster([TokenEndpointSuccess(body={"token_type": "Bearer"})])
    result = await ClientCredentialsTokenSource(poster).get("s", _config())
    assert isinstance(result, Error)
    assert result.error.tag == "misconfigured"


@pytest.mark.asyncio
async def test_error_results_are_not_cached():
    poster = _FakePoster([TokenEndpointUnreachable(detail="down"), _success("recovered")])
    source = ClientCredentialsTokenSource(poster)
    first = await source.get("s", _config())
    second = await source.get("s", _config())
    assert isinstance(first, Error)
    assert isinstance(second, Ok) and second.ok.access_token == "recovered"


@pytest.mark.asyncio
async def test_refetch_discards_the_failed_token_and_mints_a_fresh_one():
    poster = _FakePoster([_success("stale", expires_in=3600), _success("fresh", expires_in=3600)])
    source = ClientCredentialsTokenSource(poster)
    first = await source.get("s", _config())
    assert isinstance(first, Ok)
    fresh = await source.refetch("s", _config(), failed_access_token="stale")
    assert fresh == "fresh"
    assert len(poster.calls) == 2
    after = await source.get("s", _config())
    assert isinstance(after, Ok) and after.ok.access_token == "fresh"
    assert len(poster.calls) == 2


@pytest.mark.asyncio
async def test_refetch_reuses_a_concurrent_replacement_without_a_second_grant():
    poster = _FakePoster([_success("replacement", expires_in=3600)])
    source = ClientCredentialsTokenSource(poster)
    seeded = await source.get("s", _config())
    assert isinstance(seeded, Ok)
    result = await source.refetch("s", _config(), failed_access_token="some-older-token")
    assert result == "replacement"
    assert len(poster.calls) == 1


@pytest.mark.asyncio
async def test_refetch_returns_none_when_the_grant_fails():
    poster = _FakePoster([_success("stale"), TokenEndpointUnreachable(detail="down")])
    source = ClientCredentialsTokenSource(poster)
    await source.get("s", _config())
    assert await source.refetch("s", _config(), failed_access_token="stale") is None


def _upstream(responses: "list[httpx2.Response]") -> "tuple[httpx2.MockTransport, list[str]]":
    # The auth flow re-yields the same Request object on retry, so snapshot the Authorization
    # value per send; holding the Request would show the post-retry mutation for both entries.
    seen: "list[str]" = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.headers.get("Authorization", ""))
        return responses[min(len(seen) - 1, len(responses) - 1)]

    return httpx2.MockTransport(handler), seen


@pytest.mark.asyncio
async def test_bearer_auth_sends_the_token_and_leaves_a_success_alone():
    transport, seen = _upstream([httpx2.Response(200)])

    async def refetch(failed: str) -> "str | None":
        raise AssertionError("must not refetch on success")

    auth = ClientCredentialsBearerAuth("m2m-token", refetch, ClientCredentialsConfig())
    async with httpx2.AsyncClient(transport=transport, auth=auth) as client:
        response = await client.get("https://upstream.example.com/mcp")
    assert response.status_code == 200
    assert seen == ["Bearer m2m-token"]


@pytest.mark.asyncio
async def test_bearer_auth_retries_a_401_once_with_a_fresh_token():
    transport, seen = _upstream([httpx2.Response(401), httpx2.Response(200)])
    refetched: "list[str]" = []

    async def refetch(failed: str) -> "str | None":
        refetched.append(failed)
        return "fresh-token"

    auth = ClientCredentialsBearerAuth("stale-token", refetch, ClientCredentialsConfig())
    async with httpx2.AsyncClient(transport=transport, auth=auth) as client:
        response = await client.get("https://upstream.example.com/mcp")
    assert response.status_code == 200
    assert refetched == ["stale-token"]
    assert seen == ["Bearer stale-token", "Bearer fresh-token"]


@pytest.mark.asyncio
async def test_bearer_auth_remembers_the_rotated_token_for_later_requests():
    # The auth object lives for the whole MCP session (it is the httpx client's auth), so after a
    # 401 recovery it must send the fresh token first on subsequent requests; re-sending the
    # rejected one would burn a 401 round trip and the single retry on every call.
    transport, seen = _upstream([httpx2.Response(401), httpx2.Response(200), httpx2.Response(200)])
    refetched: "list[str]" = []

    async def refetch(failed: str) -> "str | None":
        refetched.append(failed)
        return "fresh-token"

    auth = ClientCredentialsBearerAuth("stale-token", refetch, ClientCredentialsConfig())
    async with httpx2.AsyncClient(transport=transport, auth=auth) as client:
        first = await client.get("https://upstream.example.com/mcp")
        second = await client.get("https://upstream.example.com/mcp")
    assert first.status_code == 200 and second.status_code == 200
    assert refetched == ["stale-token"]
    assert seen == ["Bearer stale-token", "Bearer fresh-token", "Bearer fresh-token"]


@pytest.mark.asyncio
async def test_bearer_auth_surfaces_the_401_when_the_refetch_fails():
    transport, seen = _upstream([httpx2.Response(401)])

    async def refetch(failed: str) -> "str | None":
        return None

    auth = ClientCredentialsBearerAuth("stale-token", refetch, ClientCredentialsConfig())
    async with httpx2.AsyncClient(transport=transport, auth=auth) as client:
        response = await client.get("https://upstream.example.com/mcp")
    assert response.status_code == 401
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_bearer_auth_gives_up_after_a_second_401():
    transport, seen = _upstream([httpx2.Response(401), httpx2.Response(401)])
    refetched: "list[str]" = []

    async def refetch(failed: str) -> "str | None":
        refetched.append(failed)
        return "fresh-token"

    auth = ClientCredentialsBearerAuth("stale-token", refetch, ClientCredentialsConfig())
    async with httpx2.AsyncClient(transport=transport, auth=auth) as client:
        response = await client.get("https://upstream.example.com/mcp")
    assert response.status_code == 401
    assert len(seen) == 2
    assert refetched == ["stale-token"]


def test_bearer_auth_rejects_sync_clients():
    async def refetch(failed: str) -> "str | None":
        return None

    auth = ClientCredentialsBearerAuth("token", refetch, ClientCredentialsConfig())
    with httpx2.Client(transport=httpx2.MockTransport(lambda request: httpx2.Response(200)), auth=auth) as client:
        with pytest.raises(RuntimeError):
            client.get("https://upstream.example.com/mcp")


@pytest.mark.asyncio
async def test_bearer_auth_writes_the_minted_token_to_the_configured_header():
    seen: "list[dict[str, str]]" = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(dict(request.headers))
        return httpx2.Response(200)

    async def refetch(failed: str) -> "str | None":
        raise AssertionError("must not refetch on success")

    auth = ClientCredentialsBearerAuth("m2m-token", refetch, ClientCredentialsConfig(header_name="esb-oauth"))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler), auth=auth) as client:
        await client.get("https://upstream.example.com/mcp")
    assert seen[0]["esb-oauth"] == "Bearer m2m-token"
    assert "authorization" not in seen[0]


@pytest.mark.asyncio
async def test_the_401_refetch_retry_also_targets_the_configured_header():
    # The retry is a SECOND write of the credential. Honoring the carrier only on the first write
    # would silently send the fresh token to Authorization, so the ESB rejects every recovered
    # request while the first attempt looked correct.
    seen: "list[dict[str, str]]" = []
    responses = [httpx2.Response(401), httpx2.Response(200)]

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(dict(request.headers))
        return responses[min(len(seen) - 1, len(responses) - 1)]

    async def refetch(failed: str) -> "str | None":
        return "fresh-token"

    auth = ClientCredentialsBearerAuth("stale-token", refetch, ClientCredentialsConfig(header_name="esb-oauth"))
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler), auth=auth) as client:
        response = await client.get("https://upstream.example.com/mcp")
    assert response.status_code == 200
    assert [h["esb-oauth"] for h in seen] == ["Bearer stale-token", "Bearer fresh-token"]
    assert all("authorization" not in h for h in seen)


@pytest.mark.asyncio
async def test_bearer_auth_advertises_the_header_it_will_occupy():
    # _resolve_v2_auth reads header_name off the auth object to decide which injected header
    # conflicts; an auth object that lies about its slot would drop the wrong one.
    async def refetch(failed: str) -> "str | None":
        return None

    assert ClientCredentialsBearerAuth("t", refetch, ClientCredentialsConfig()).header_name == "Authorization"
    default_carrier = ClientCredentialsConfig(header_name="esb-oauth")
    assert ClientCredentialsBearerAuth("t", refetch, default_carrier).header_name == "esb-oauth"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["denied", "invalid", "missing", "success", "timeout", "connect", "cancel"])
async def test_token_exchange_failure_diagnostics(mode, monkeypatch, caplog):
    import asyncio
    import logging

    from litellm.llms.custom_httpx import http_handler
    from litellm.proxy.mcp_server.outbound_credentials.client_credentials import post_client_credentials_grant

    class Poster:
        async def post(self, url, headers, data, follow_redirects=None):
            request = httpx.Request("POST", url, headers=headers, data=data)
            if mode == "timeout":
                raise httpx.ReadTimeout("private-transport-message", request=request)
            if mode == "connect":
                raise httpx.ConnectError("private-transport-message", request=request)
            if mode == "cancel":
                raise asyncio.CancelledError
            response = httpx.Response(
                401 if mode == "denied" else 200,
                request=request,
                content=b"not-json-private" if mode == "invalid" else None,
                json=None
                if mode == "invalid"
                else {
                    "error": "invalid_client",
                    "client_secret": "first second",
                    **({"access_token": "private-token"} if mode == "success" else {}),
                },
            )
            response.raise_for_status()
            return response

    monkeypatch.setattr(http_handler, "get_async_httpx_client", lambda **kwargs: Poster())
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        if mode == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await post_client_credentials_grant("https://idp/token", {}, {})
            assert not caplog.text
            return
        result = await post_client_credentials_grant(
            "https://idp/token?key=query-secret", {"client_secret": "first second"}, {"X-Custom": "header-secret"}
        )
    for secret in (
        "first",
        "second",
        "query-secret",
        "header-secret",
        "private-token",
        "not-json-private",
        "private-transport-message",
    ):
        assert secret not in caplog.text
    if mode == "success":
        assert isinstance(result, TokenEndpointSuccess) and result.body["access_token"] == "private-token"
        assert not caplog.text
    elif mode in {"timeout", "connect"}:
        assert isinstance(result, TokenEndpointUnreachable)
        assert "POST https://idp/ failed" in caplog.text
    else:
        assert "POST https://idp/ -> HTTP" in caplog.text
        assert {"denied": "denied", "invalid": "invalid response", "missing": "no access token"}[mode] in caplog.text


@pytest.mark.parametrize(
    "changed",
    [
        {"client_id": "other-client"},
        {"profile_id": "build"},
        {"client_secret": SecretStr("other-secret")},
        {"token_url": "https://other.example/token"},
        {"scopes": ("read",)},
        {"audience": "other-audience"},
        {"upstream_resource": "https://other.example/mcp"},
        {"token_endpoint_auth_method": "client_secret_basic"},
        {"value_prefix": "Token"},
    ],
)
def test_subscription_identity_tracks_grant_configuration(changed):
    config = ClientCredentialsConfig(
        client_id="client",
        client_secret=SecretStr("secret"),
        token_url="https://idp.example/token",
        scopes=("read", "write"),
        audience="audience",
        upstream_resource="https://upstream.example/mcp",
        token_endpoint_auth_method="client_secret_post",
    )

    async def refetch(token: str) -> str | None:
        return None

    original = ClientCredentialsBearerAuth("first", refetch, config, granted_scopes=("read", "write"))
    renewed = ClientCredentialsBearerAuth("second", refetch, config, granted_scopes=("write", "read"))
    changed_auth = ClientCredentialsBearerAuth(
        "second", refetch, config.model_copy(update=changed), granted_scopes=("read", "write")
    )
    reduced = ClientCredentialsBearerAuth("second", refetch, config, granted_scopes=("read",))
    assert original.subscription_identity is not None
    assert original.subscription_identity == renewed.subscription_identity
    assert original.subscription_identity != changed_auth.subscription_identity
    assert original.subscription_identity != reduced.subscription_identity
    assert ClientCredentialsBearerAuth("first", refetch, config).subscription_identity is None


def test_subscription_identity_requires_managed_grant_metadata():
    from litellm.proxy.mcp_server.outbound_credentials.types import HeaderCarrier

    async def refetch(token: str) -> str | None:
        return None

    auth = ClientCredentialsBearerAuth("token", refetch, HeaderCarrier(), granted_scopes=("read",))
    assert auth.subscription_identity is None


@pytest.mark.asyncio
@pytest.mark.parametrize("dns_error", [socket.gaierror(socket.EAI_AGAIN, "test DNS timeout"), None])
async def test_client_credentials_lookup_failure_is_unreachable(dns_error: socket.gaierror | None) -> None:
    with patch("socket.getaddrinfo", side_effect=dns_error, return_value=[]):
        result = await post_client_credentials_grant("https://token.test/token", {}, {})

    assert isinstance(result, TokenEndpointUnreachable)


@pytest.mark.asyncio
async def test_post_client_credentials_grant_rejects_unconfigured_local_urls_and_disables_redirects(monkeypatch):
    from unittest.mock import AsyncMock

    from litellm.llms.custom_httpx import http_handler
    from litellm.proxy.mcp_server.outbound_credentials.client_credentials import (
        TokenEndpointRefused,
    )

    mock_client = AsyncMock()
    monkeypatch.setattr(http_handler, "get_async_httpx_client", lambda **kwargs: mock_client)

    blocked = await post_client_credentials_grant("http://127.0.0.1:9/token", {}, {})
    assert blocked == TokenEndpointRefused()
    mock_client.post.assert_not_called()

    ok_resp = httpx.Response(200, content=b'{"access_token":"cc-tok","expires_in":60}')
    mock_client.post.return_value = ok_resp

    allowed = await post_client_credentials_grant("https://idp.example.com/oauth/token", {}, {})
    assert isinstance(allowed, TokenEndpointSuccess)
    assert allowed.body == {"access_token": "cc-tok", "expires_in": 60}
    assert mock_client.post.call_args.kwargs["follow_redirects"] is False


@pytest.mark.asyncio
async def test_client_credentials_source_honors_origin_and_config_trust(monkeypatch):
    from unittest.mock import AsyncMock

    from litellm.llms.custom_httpx import http_handler
    from litellm.proxy.mcp_server.outbound_credentials.adapter import to_server_spec
    from litellm.proxy.mcp_server.outbound_credentials.client_credentials import (
        ClientCredentialsTokenSource,
    )
    from litellm.proxy.mcp_server.outbound_credentials.result import Error, Ok
    from litellm.proxy.mcp_server.outbound_credentials.types import ClientCredentialsConfig
    from litellm.types.mcp import MCPAuth, MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    mock_client = AsyncMock()
    mock_client.post.return_value = httpx.Response(200, content=b'{"access_token":"priv-cc","expires_in":60}')
    monkeypatch.setattr(http_handler, "get_async_httpx_client", lambda **kwargs: mock_client)

    def _run_server(
        *,
        token_url: str,
        oauth_endpoints_from_config: bool = False,
        configured_token_url: str | None = None,
    ):
        server = MCPServer(
            server_id="srv-cc",
            name="srv-cc",
            url="http://127.0.0.1:9100/mcp",
            transport=MCPTransport.http,
            auth_type=MCPAuth.oauth2,
            oauth2_flow="client_credentials",
            client_id="cid",
            client_secret="csec",
            token_url=token_url,
            configured_token_url=configured_token_url,
            oauth_endpoints_from_config=oauth_endpoints_from_config,
        )
        spec = to_server_spec(server)
        assert spec is not None and isinstance(spec.config, ClientCredentialsConfig)
        return ClientCredentialsTokenSource().get(spec.server_id, spec.config)

    # 1. Same-origin private endpoint without explicit config is blocked
    res = await _run_server(
        token_url="http://127.0.0.1:9100/oauth/token",
    )
    assert isinstance(res, Error)
    mock_client.post.assert_not_called()

    # 2. Exact YAML-configured private endpoint on another host allowed
    mock_client.post.reset_mock()
    res = await _run_server(
        token_url="http://127.0.0.1:9200/oauth/token",
        oauth_endpoints_from_config=True,
        configured_token_url="http://127.0.0.1:9200/oauth/token",
    )
    assert isinstance(res, Ok) and res.ok.access_token == "priv-cc"
    assert mock_client.post.call_args.kwargs["follow_redirects"] is False

    # 3. Unapproved different-port private endpoint blocked
    mock_client.post.reset_mock()
    res = await _run_server(
        token_url="http://127.0.0.1:9999/oauth/token",
    )
    assert isinstance(res, Error)
    mock_client.post.assert_not_called()

    # 4. Unadmitted server (no registered origin, not from config) blocked
    mock_client.post.reset_mock()
    res = await _run_server(token_url="http://127.0.0.1:9100/oauth/token")
    assert isinstance(res, Error)
    mock_client.post.assert_not_called()
