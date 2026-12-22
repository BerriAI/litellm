"""Tests for the v2 token-endpoint collaborator.

`TokenEndpointClient.fetch` makes one authenticated POST and returns the minted token as a value;
`ExchangedTokenCache` memoizes it with per-key single-flight. These pin the grant/client-auth wire
shape, the private-key-JWT vs client_secret authentication, the error-as-value mapping, and the
cache's hit/single-flight behavior. Each assertion fails under a real mutation of the feature.
"""

import asyncio
import gc
import hmac
import json
import socket
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
from pydantic import SecretStr

import litellm
from litellm.proxy.mcp_server.outbound_credentials.result import (
    Error,
    Ok,
    Result,
)
from litellm.proxy.mcp_server.outbound_credentials.token_endpoint import (
    CLIENT_ASSERTION_TYPE,
    ExchangedToken,
    ExchangedTokenCache,
    TokenEndpointClient,
)
from litellm.proxy.mcp_server.outbound_credentials.types import (
    ClientSecretAuth,
    CredError,
    PrivateKeyJwtAuth,
)

_PATCH_TARGET = "litellm.proxy.mcp_server.outbound_credentials.token_endpoint.get_async_httpx_client"

_ENDPOINT = "https://idp.example.com/oauth2/token"
_CLIENT_ID = "litellm-client-id"

_RSA_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_PRIVATE_PEM = _RSA_KEY.private_bytes(
    serialization.Encoding.PEM,
    serialization.PrivateFormat.PKCS8,
    serialization.NoEncryption(),
).decode()
_PUBLIC_PEM = (
    _RSA_KEY.public_key()
    .public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    .decode()
)


def _resp(token="access", expires_in=3600):
    resp = MagicMock()
    resp.json.return_value = {"access_token": token, "expires_in": expires_in}
    resp.raise_for_status = MagicMock()
    return resp


def _client(response):
    client = AsyncMock()
    client.post.return_value = response
    return client


def _posted_data(client):
    return client.post.call_args.kwargs["data"]


@pytest.mark.asyncio
async def test_fetch_forwards_grant_params_and_client_secret():
    client = _client(_resp("the-token", expires_in=1200))
    with patch(_PATCH_TARGET, return_value=client):
        result = await TokenEndpointClient().fetch(
            _ENDPOINT,
            _CLIENT_ID,
            {"grant_type": "g", "subject_token": "user-jwt"},
            ClientSecretAuth(client_secret=SecretStr("shhh")),
        )

    assert isinstance(result, Ok)
    assert result.ok == ExchangedToken(access_token="the-token", expires_in=1200)
    assert client.post.call_args.args[0] == _ENDPOINT
    data = _posted_data(client)
    assert data["grant_type"] == "g"
    assert data["subject_token"] == "user-jwt"
    assert data["client_id"] == _CLIENT_ID
    assert data["client_secret"] == "shhh"
    assert "client_assertion" not in data


@pytest.mark.asyncio
async def test_fetch_private_key_jwt_client_assertion():
    client = _client(_resp())
    with patch(_PATCH_TARGET, return_value=client):
        await TokenEndpointClient().fetch(
            _ENDPOINT,
            _CLIENT_ID,
            {"grant_type": "g"},
            PrivateKeyJwtAuth(
                private_key=SecretStr(_PRIVATE_PEM),
                key_id="kid-1",
                signing_alg="RS256",
            ),
        )

    data = _posted_data(client)
    assert data["client_assertion_type"] == CLIENT_ASSERTION_TYPE
    assert "client_secret" not in data
    decoded = jwt.decode(
        data["client_assertion"],
        _PUBLIC_PEM,
        algorithms=["RS256"],
        audience=_ENDPOINT,
    )
    assert decoded["iss"] == _CLIENT_ID
    assert decoded["sub"] == _CLIENT_ID
    assert decoded["aud"] == _ENDPOINT
    assert "exp" in decoded
    assert jwt.get_unverified_header(data["client_assertion"])["kid"] == "kid-1"


@pytest.mark.asyncio
async def test_fetch_http_error_maps_to_upstream_unavailable_with_status():
    error_resp = MagicMock()
    error_resp.status_code = 403
    error_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
        "Forbidden", request=MagicMock(), response=error_resp
    )
    with patch(_PATCH_TARGET, return_value=_client(error_resp)):
        result = await TokenEndpointClient().fetch(
            _ENDPOINT,
            _CLIENT_ID,
            {"grant_type": "g"},
            ClientSecretAuth(client_secret=SecretStr("s")),
        )

    assert isinstance(result, Error)
    assert result.error.tag == "upstream_unavailable"
    assert "403" in result.error.summary


@pytest.mark.asyncio
@pytest.mark.parametrize("dns_error", [socket.gaierror(socket.EAI_AGAIN, "test DNS timeout"), None])
async def test_token_exchange_lookup_failure_is_upstream_unavailable(dns_error: socket.gaierror | None) -> None:
    with patch("socket.getaddrinfo", side_effect=dns_error, return_value=[]):
        result = await TokenEndpointClient().fetch(
            _ENDPOINT, _CLIENT_ID, {"grant_type": "g"}, ClientSecretAuth(client_secret=SecretStr("test-token"))
        )

    assert isinstance(result, Error)
    assert result.error.tag == "upstream_unavailable"
    assert isinstance(result.error.upstream_unavailable, str)


@pytest.mark.asyncio
async def test_token_exchange_logs_validation_reason(caplog: pytest.LogCaptureFixture) -> None:
    result = await TokenEndpointClient().fetch(
        "http://127.0.0.1:9/token",
        _CLIENT_ID,
        {"grant_type": "g"},
        ClientSecretAuth(client_secret=SecretStr("test-token")),
    )

    assert isinstance(result, Error)
    assert "URL targets a blocked address (127.0.0.1)" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raised",
    [
        httpx.ConnectError("connection refused", request=MagicMock()),
        httpx.ReadTimeout("timed out", request=MagicMock()),
        litellm.Timeout(
            message="Connection timed out",
            model="default-model-name",
            llm_provider="litellm-httpx-handler",
        ),
    ],
)
async def test_fetch_network_error_maps_to_upstream_unavailable(raised):
    client = AsyncMock()
    client.post.side_effect = raised
    with patch(_PATCH_TARGET, return_value=client):
        result = await TokenEndpointClient().fetch(
            _ENDPOINT,
            _CLIENT_ID,
            {"grant_type": "g"},
            ClientSecretAuth(client_secret=SecretStr("s")),
        )

    assert isinstance(result, Error)
    assert result.error.tag == "upstream_unavailable"
    assert _ENDPOINT not in result.error.summary
    assert "idp.example.com" not in result.error.summary


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "auth",
    [
        PrivateKeyJwtAuth(private_key=SecretStr("not-a-pem-key"), signing_alg="RS256"),
        PrivateKeyJwtAuth(private_key=SecretStr(_PRIVATE_PEM), signing_alg="XX999"),
    ],
    ids=["garbage-key", "unknown-alg"],
)
async def test_fetch_unsignable_client_assertion_is_misconfigured_not_a_crash(auth):
    client = AsyncMock()
    with patch(_PATCH_TARGET, return_value=client):
        result = await TokenEndpointClient().fetch(
            _ENDPOINT,
            _CLIENT_ID,
            {"grant_type": "g"},
            auth,
        )

    assert isinstance(result, Error)
    assert result.error.tag == "misconfigured"
    client.post.assert_not_called()
    assert _ENDPOINT not in result.error.summary
    assert "idp.example.com" not in result.error.summary


_HMAC_AUTH: Final = PrivateKeyJwtAuth(private_key=SecretStr("a-shared-secret-of-32-bytes-or-so"), signing_alg="HS256")
_ED25519_PEM: Final = (
    ed25519.Ed25519PrivateKey.generate()
    .private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    .decode()
)
_P521_PEM: Final = (
    ec.generate_private_key(ec.SECP521R1())
    .private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    .decode()
)


@pytest.mark.asyncio
async def test_fetch_signs_an_hmac_client_assertion_outside_fips_mode() -> None:
    client: Final = _client(_resp())
    with patch(_PATCH_TARGET, return_value=client):
        result: Final = await TokenEndpointClient().fetch(_ENDPOINT, _CLIENT_ID, {"grant_type": "g"}, _HMAC_AUTH)

    assert isinstance(result, Ok)
    assert jwt.get_unverified_header(_posted_data(client)["client_assertion"])["alg"] == "HS256"


@pytest.mark.asyncio
async def test_fetch_signs_the_same_hmac_client_assertion_in_fips_mode(fips_mode: None) -> None:
    client: Final = _client(_resp())
    with patch(_PATCH_TARGET, return_value=client):
        result: Final = await TokenEndpointClient().fetch(_ENDPOINT, _CLIENT_ID, {"grant_type": "g"}, _HMAC_AUTH)

    assert isinstance(result, Ok)
    assertion: Final = _posted_data(client)["client_assertion"]
    claims: Final = jwt.decode(
        assertion, _HMAC_AUTH.private_key.get_secret_value(), algorithms=["HS256"], audience=_ENDPOINT
    )
    assert jwt.encode(claims, _HMAC_AUTH.private_key.get_secret_value(), algorithm="HS256") == assertion


@pytest.mark.asyncio
async def test_fetch_computes_the_hmac_client_assertion_with_hmac_digest_in_fips_mode(
    fips_mode: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest: Final = MagicMock(wraps=hmac.digest)
    monkeypatch.setattr("litellm.proxy.common_utils.fips_jwt.hmac", MagicMock(digest=digest))
    client: Final = _client(_resp())
    with patch(_PATCH_TARGET, return_value=client):
        result: Final = await TokenEndpointClient().fetch(_ENDPOINT, _CLIENT_ID, {"grant_type": "g"}, _HMAC_AUTH)

    assert isinstance(result, Ok)
    assert [(call.args[0], call.args[2]) for call in digest.call_args_list] == [
        (_HMAC_AUTH.private_key.get_secret_value().encode(), "sha256")
    ]


@pytest.mark.asyncio
async def test_fetch_refuses_an_hmac_key_under_112_bits_in_fips_mode(fips_mode: None) -> None:
    client: Final = AsyncMock()
    auth: Final = PrivateKeyJwtAuth(private_key=SecretStr("thirteen-byte"), signing_alg="HS256")
    with patch(_PATCH_TARGET, return_value=client):
        result: Final = await TokenEndpointClient().fetch(_ENDPOINT, _CLIENT_ID, {"grant_type": "g"}, auth)

    assert isinstance(result, Error)
    assert result.error.tag == "misconfigured"
    client.post.assert_not_called()


@pytest.mark.asyncio
async def test_fetch_signs_an_hmac_key_under_112_bits_outside_fips_mode() -> None:
    client: Final = _client(_resp())
    auth: Final = PrivateKeyJwtAuth(private_key=SecretStr("thirteen-byte"), signing_alg="HS256")
    with patch(_PATCH_TARGET, return_value=client):
        result: Final = await TokenEndpointClient().fetch(_ENDPOINT, _CLIENT_ID, {"grant_type": "g"}, auth)

    assert isinstance(result, Ok)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pem, signing_alg",
    [(_PRIVATE_PEM, "RS256"), (_ED25519_PEM, "EdDSA"), (_P521_PEM, "ES521")],
    ids=["rsa", "eddsa", "es521"],
)
async def test_fetch_signs_a_public_key_client_assertion_in_fips_mode(
    fips_mode: None, pem: str, signing_alg: str
) -> None:
    client: Final = _client(_resp())
    with patch(_PATCH_TARGET, return_value=client):
        result: Final = await TokenEndpointClient().fetch(
            _ENDPOINT,
            _CLIENT_ID,
            {"grant_type": "g"},
            PrivateKeyJwtAuth(private_key=SecretStr(pem), signing_alg=signing_alg),
        )

    assert isinstance(result, Ok)
    assert jwt.get_unverified_header(_posted_data(client)["client_assertion"])["alg"] == signing_alg


@pytest.mark.asyncio
async def test_fetch_invalid_json_maps_to_upstream_unavailable():
    bad = MagicMock()
    bad.raise_for_status = MagicMock()
    bad.json.side_effect = json.JSONDecodeError("Expecting value", "<html>", 0)
    with patch(_PATCH_TARGET, return_value=_client(bad)):
        result = await TokenEndpointClient().fetch(
            _ENDPOINT,
            _CLIENT_ID,
            {"grant_type": "g"},
            ClientSecretAuth(client_secret=SecretStr("s")),
        )

    assert isinstance(result, Error)
    assert result.error.tag == "upstream_unavailable"
    assert _ENDPOINT not in result.error.summary
    assert "idp.example.com" not in result.error.summary


@pytest.mark.asyncio
async def test_fetch_missing_access_token_is_upstream_unavailable():
    bad = MagicMock()
    bad.json.return_value = {"token_type": "Bearer"}
    bad.raise_for_status = MagicMock()
    with patch(_PATCH_TARGET, return_value=_client(bad)):
        result = await TokenEndpointClient().fetch(
            _ENDPOINT,
            _CLIENT_ID,
            {"grant_type": "g"},
            ClientSecretAuth(client_secret=SecretStr("s")),
        )

    assert isinstance(result, Error)
    assert result.error.tag == "upstream_unavailable"


@pytest.mark.asyncio
async def test_fetch_http_error_does_not_leak_endpoint_url():
    error_resp = MagicMock()
    error_resp.status_code = 403
    error_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
        "Forbidden", request=MagicMock(), response=error_resp
    )
    with patch(_PATCH_TARGET, return_value=_client(error_resp)):
        result = await TokenEndpointClient().fetch(
            _ENDPOINT,
            _CLIENT_ID,
            {"grant_type": "g"},
            ClientSecretAuth(client_secret=SecretStr("s")),
        )

    assert isinstance(result, Error)
    assert _ENDPOINT not in result.error.summary
    assert "idp.example.com" not in result.error.summary


@pytest.mark.asyncio
async def test_fetch_missing_access_token_does_not_leak_endpoint_url():
    bad = MagicMock()
    bad.json.return_value = {"token_type": "Bearer"}
    bad.raise_for_status = MagicMock()
    with patch(_PATCH_TARGET, return_value=_client(bad)):
        result = await TokenEndpointClient().fetch(
            _ENDPOINT,
            _CLIENT_ID,
            {"grant_type": "g"},
            ClientSecretAuth(client_secret=SecretStr("s")),
        )

    assert isinstance(result, Error)
    assert _ENDPOINT not in result.error.summary
    assert "idp.example.com" not in result.error.summary


def _ok_token(value="cached") -> Result[ExchangedToken, CredError]:
    return Ok(ExchangedToken(access_token=value, expires_in=3600))


@pytest.mark.asyncio
async def test_cache_hit_skips_the_second_compute():
    cache = ExchangedTokenCache()
    calls = 0

    async def compute():
        nonlocal calls
        calls += 1
        return _ok_token("tok")

    first = await cache.get_or_compute("k", compute)
    second = await cache.get_or_compute("k", compute)

    assert isinstance(first, Ok) and first.ok == "tok"
    assert isinstance(second, Ok) and second.ok == "tok"
    assert calls == 1


@pytest.mark.asyncio
async def test_cache_single_flights_concurrent_misses():
    cache = ExchangedTokenCache()
    calls = 0

    async def compute():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.01)
        return _ok_token("shared")

    results = await asyncio.gather(
        cache.get_or_compute("k", compute),
        cache.get_or_compute("k", compute),
    )

    assert [r.ok for r in results] == ["shared", "shared"]
    assert calls == 1


@pytest.mark.asyncio
async def test_cache_invalidate_forces_the_next_compute():
    cache = ExchangedTokenCache()
    calls = 0

    async def compute():
        nonlocal calls
        calls += 1
        return _ok_token(f"tok-{calls}")

    first = await cache.get_or_compute("k", compute)
    cache.invalidate("k")
    second = await cache.get_or_compute("k", compute)

    assert isinstance(first, Ok) and first.ok == "tok-1"
    assert isinstance(second, Ok) and second.ok == "tok-2"
    assert calls == 2


@pytest.mark.asyncio
async def test_cache_invalidate_only_evicts_the_named_key():
    cache = ExchangedTokenCache()
    calls = 0

    async def compute():
        nonlocal calls
        calls += 1
        return _ok_token(f"tok-{calls}")

    await cache.get_or_compute("keep", compute)
    await cache.get_or_compute("evict", compute)
    cache.invalidate("evict")
    kept = await cache.get_or_compute("keep", compute)

    assert isinstance(kept, Ok) and kept.ok == "tok-1"
    assert calls == 2


@pytest.mark.asyncio
async def test_cache_invalidate_mid_compute_is_not_overwritten_by_that_compute():
    """A bearer minted before an invalidation must never be served after it.

    The compute is suspended at the token endpoint when the invalidation lands, so its write is
    the one that would resurrect the evicted bearer for the rest of its TTL. The caller it was
    minted for still gets it; the *cache* is what the invalidation is about.
    """
    cache = ExchangedTokenCache()
    mint_started, release_mint = asyncio.Event(), asyncio.Event()

    async def slow_mint():
        mint_started.set()
        await release_mint.wait()
        return _ok_token("bearer-minted-before-invalidation")

    async def re_mint():
        return _ok_token("bearer-minted-after-invalidation")

    in_flight = asyncio.create_task(cache.get_or_compute("slot", slow_mint, fingerprint="fp"))
    await mint_started.wait()

    assert not in_flight.done()
    cache.invalidate("slot")
    release_mint.set()

    raced = await in_flight
    assert isinstance(raced, Ok) and raced.ok == "bearer-minted-before-invalidation"

    after = await cache.get_or_compute("slot", re_mint, fingerprint="fp")
    assert isinstance(after, Ok) and after.ok == "bearer-minted-after-invalidation"


@pytest.mark.asyncio
async def test_cache_invalidate_mid_compute_survives_garbage_collection():
    """The record of an invalidation must outlive a collection cycle taken mid-compute.

    Per-key state is held weakly so idle keys do not accumulate. If the state a compute checks
    before writing were collectible while that compute is suspended, the check would read as
    "nothing was invalidated" and the stale write would land; the running compute has to pin it.
    """
    cache = ExchangedTokenCache()
    mint_started, release_mint = asyncio.Event(), asyncio.Event()

    async def slow_mint():
        mint_started.set()
        await release_mint.wait()
        return _ok_token("bearer-minted-before-invalidation")

    async def re_mint():
        return _ok_token("bearer-minted-after-invalidation")

    in_flight = asyncio.create_task(cache.get_or_compute("slot", slow_mint, fingerprint="fp"))
    await mint_started.wait()

    assert not in_flight.done()
    cache.invalidate("slot")
    gc.collect()
    release_mint.set()
    await in_flight

    after = await cache.get_or_compute("slot", re_mint, fingerprint="fp")
    assert isinstance(after, Ok) and after.ok == "bearer-minted-after-invalidation"


@pytest.mark.asyncio
async def test_cache_stores_a_compute_that_started_after_the_invalidation():
    """Only the mint that predates the invalidation loses its write.

    A caller queued behind the single-flight lock computes after the eviction, so its token is
    fresh and must be cached; otherwise the fix would trade one stale bearer for re-minting on
    every subsequent resolution.
    """
    cache = ExchangedTokenCache()
    mint_started, release_mint = asyncio.Event(), asyncio.Event()

    async def slow_mint():
        mint_started.set()
        await release_mint.wait()
        return _ok_token("bearer-minted-before-invalidation")

    async def re_mint():
        return _ok_token("bearer-minted-after-invalidation")

    async def must_not_run():
        pytest.fail("the mint that followed the invalidation should have been cached")

    in_flight = asyncio.create_task(cache.get_or_compute("slot", slow_mint, fingerprint="fp"))
    await mint_started.wait()
    queued = asyncio.create_task(cache.get_or_compute("slot", re_mint, fingerprint="fp"))
    await asyncio.sleep(0)

    assert not queued.done()
    cache.invalidate("slot")
    release_mint.set()

    raced, fresh = await asyncio.gather(in_flight, queued)
    assert isinstance(raced, Ok) and raced.ok == "bearer-minted-before-invalidation"
    assert isinstance(fresh, Ok) and fresh.ok == "bearer-minted-after-invalidation"

    served = await cache.get_or_compute("slot", must_not_run, fingerprint="fp")
    assert isinstance(served, Ok) and served.ok == "bearer-minted-after-invalidation"


@pytest.mark.asyncio
async def test_cache_does_not_store_a_failed_compute():
    cache = ExchangedTokenCache()
    calls = 0

    async def compute():
        nonlocal calls
        calls += 1
        if calls == 1:
            return Error(CredError.of_upstream_unavailable("down"))
        return _ok_token("recovered")

    first = await cache.get_or_compute("k", compute)
    second = await cache.get_or_compute("k", compute)

    assert isinstance(first, Error)
    assert isinstance(second, Ok) and second.ok == "recovered"
    assert calls == 2


@pytest.mark.asyncio
async def test_token_endpoint_client_rejects_unconfigured_local_urls_and_disables_redirects():
    mock_client = AsyncMock()
    with patch(_PATCH_TARGET, return_value=mock_client):
        blocked = await TokenEndpointClient().fetch(
            "http://127.0.0.1:9/token",
            _CLIENT_ID,
            {"grant_type": "client_credentials"},
            ClientSecretAuth(client_secret=SecretStr("s")),
        )
    assert isinstance(blocked, Error)
    assert blocked.error == CredError.of_oauth_endpoint_refused("token_exchange_endpoint")
    mock_client.post.assert_not_called()

    ok_resp = MagicMock()
    ok_resp.raise_for_status = MagicMock()
    ok_resp.json.return_value = {"access_token": "minted", "expires_in": 60}
    mock_client.post.return_value = ok_resp
    with patch(_PATCH_TARGET, return_value=mock_client):
        allowed = await TokenEndpointClient().fetch(
            _ENDPOINT,
            _CLIENT_ID,
            {"grant_type": "client_credentials"},
            ClientSecretAuth(client_secret=SecretStr("s")),
        )
    assert isinstance(allowed, Ok) and allowed.ok.access_token == "minted"
    assert mock_client.post.call_args.kwargs["follow_redirects"] is False


@pytest.mark.asyncio
async def test_token_endpoint_client_honors_origin_and_config_trust():
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy.mcp_server.outbound_credentials.types import OAuthEndpointTrust

    mock_client = AsyncMock()
    ok_resp = MagicMock()
    ok_resp.raise_for_status = MagicMock()
    ok_resp.json.return_value = {"access_token": "priv-idjag", "expires_in": 60}
    mock_client.post.return_value = ok_resp

    client = TokenEndpointClient()
    auth = ClientSecretAuth(client_secret=SecretStr("s"))

    # 1. Same-origin private endpoint without explicit configured_urls is blocked
    with patch(_PATCH_TARGET, return_value=mock_client):
        res = await client.fetch(
            "http://127.0.0.1:9100/oauth/token",
            _CLIENT_ID,
            {"grant_type": "urn:ietf:params:oauth:grant-type:token-exchange"},
            auth,
            endpoint_trust=OAuthEndpointTrust(),
        )
    assert isinstance(res, Error) and res.error == CredError.of_oauth_endpoint_refused("token_exchange_endpoint")
    mock_client.post.assert_not_called()

    # 2. Exact YAML-configured private endpoint allowed
    mock_client.post.reset_mock()
    with patch(_PATCH_TARGET, return_value=mock_client):
        res = await client.fetch(
            "http://127.0.0.1:9200/oauth/token",
            _CLIENT_ID,
            {"grant_type": "urn:ietf:params:oauth:grant-type:token-exchange"},
            auth,
            endpoint_trust=OAuthEndpointTrust(
                configured_urls=("http://127.0.0.1:9200/oauth/token",),
            ),
        )
    assert isinstance(res, Ok) and res.ok.access_token == "priv-idjag"
    assert mock_client.post.call_args.kwargs["follow_redirects"] is False

    # 3. Unapproved different-port private endpoint blocked
    mock_client.post.reset_mock()
    with patch(_PATCH_TARGET, return_value=mock_client):
        res = await client.fetch(
            "http://127.0.0.1:9999/oauth/token",
            _CLIENT_ID,
            {"grant_type": "urn:ietf:params:oauth:grant-type:token-exchange"},
            auth,
            endpoint_trust=OAuthEndpointTrust(
                configured_urls=("http://127.0.0.1:9200/oauth/token",),
            ),
        )
    assert isinstance(res, Error) and res.error == CredError.of_oauth_endpoint_refused("token_exchange_endpoint")
    mock_client.post.assert_not_called()

    # 4. Default empty trust blocks private endpoint
    mock_client.post.reset_mock()
    with patch(_PATCH_TARGET, return_value=mock_client):
        res = await client.fetch(
            "http://127.0.0.1:9100/oauth/token",
            _CLIENT_ID,
            {"grant_type": "urn:ietf:params:oauth:grant-type:token-exchange"},
            auth,
        )
    assert isinstance(res, Error) and res.error == CredError.of_oauth_endpoint_refused("token_exchange_endpoint")
    mock_client.post.assert_not_called()
