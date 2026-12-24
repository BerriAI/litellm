"""
Core tests for MCP OAuth2 machine-to-machine (client_credentials) token management.

Covers the critical path: resolve_mcp_auth(), token caching, auth priority,
fallback to static token, and the skip-condition property.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from litellm.proxy._experimental.mcp_server.oauth2_token_cache import (
    MCPOAuth2TokenCache,
    resolve_mcp_auth,
    resolved_token_header,
)
from litellm.proxy._types import MCPTransport
from litellm.types.mcp import MCPAuth
from litellm.types.mcp_server.mcp_server_manager import MCPServer


def _server(**overrides) -> MCPServer:
    defaults = dict(
        server_id="srv-1",
        name="test",
        url="https://mcp.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        client_id="cid",
        client_secret="csec",
        token_url="https://auth.example.com/token",
        oauth2_flow="client_credentials",
    )
    defaults.update(overrides)
    return MCPServer(**defaults)


def _token_response(token="tok-abc", expires_in=3600):
    resp = MagicMock()
    resp.json.return_value = {
        "access_token": token,
        "token_type": "bearer",
        "expires_in": expires_in,
    }
    resp.raise_for_status = MagicMock()
    return resp


@pytest.mark.asyncio
async def test_resolve_mcp_auth_fetches_oauth2_token():
    """resolve_mcp_auth fetches a token via client_credentials when the server has OAuth2 config."""
    server = _server()
    mock_client = AsyncMock()
    mock_client.post.return_value = _token_response("m2m-token-1")

    with patch(
        "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
        return_value=mock_client,
    ):
        result = await resolve_mcp_auth(server)

    assert result == "m2m-token-1"
    mock_client.post.assert_called_once()
    post_data = mock_client.post.call_args[1]["data"]
    assert post_data["grant_type"] == "client_credentials"
    assert post_data["client_id"] == "cid"
    assert post_data["client_secret"] == "csec"


@pytest.mark.asyncio
async def test_token_cached_across_calls():
    """Second resolve_mcp_auth call reuses the cached token — only 1 HTTP POST."""
    cache = MCPOAuth2TokenCache()
    server = _server()
    mock_client = AsyncMock()
    mock_client.post.return_value = _token_response("cached-tok")

    with (
        patch(
            "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
            return_value=mock_client,
        ),
        patch(
            "litellm.proxy._experimental.mcp_server.oauth2_token_cache.mcp_oauth2_token_cache",
            cache,
        ),
    ):
        t1 = await resolve_mcp_auth(server)
        t2 = await resolve_mcp_auth(server)

    assert t1 == t2 == "cached-tok"
    assert mock_client.post.call_count == 1


@pytest.mark.asyncio
async def test_m2m_token_not_shared_across_server_ids_with_identical_config():
    """Two servers with byte-identical client_credentials config but different server_ids must not
    share a cached M2M token: the cache is keyed by server_id, so a new server entry (even one
    recreated with the same URL and credentials) mints its own token instead of inheriting the
    sibling's. Guards against the cache key ever collapsing to the URL or the client config."""
    cache = MCPOAuth2TokenCache()
    server_a = _server(server_id="srv-a")
    server_b = _server(server_id="srv-b")
    mock_client = AsyncMock()
    mock_client.post.side_effect = [_token_response("tok-for-a"), _token_response("tok-for-b")]

    with (
        patch(
            "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
            return_value=mock_client,
        ),
        patch(
            "litellm.proxy._experimental.mcp_server.oauth2_token_cache.mcp_oauth2_token_cache",
            cache,
        ),
    ):
        token_a = await resolve_mcp_auth(server_a)
        token_b = await resolve_mcp_auth(server_b)

    assert token_a == "tok-for-a"
    assert token_b == "tok-for-b"
    assert mock_client.post.call_count == 2


@pytest.mark.asyncio
async def test_per_request_header_beats_oauth2():
    """An explicit mcp_auth_header takes priority over the OAuth2 token."""
    server = _server()
    result = await resolve_mcp_auth(server, mcp_auth_header="Bearer user-tok")
    assert result == "Bearer user-tok"


@pytest.mark.asyncio
async def test_falls_back_to_static_token():
    """When no client_credentials config, resolve_mcp_auth returns the static authentication_token."""
    server = _server(
        client_id=None,
        client_secret=None,
        token_url=None,
        oauth2_flow=None,
        authentication_token="static-tok-xyz",
    )
    result = await resolve_mcp_auth(server)
    assert result == "static-tok-xyz"


def test_needs_user_oauth_token_property():
    """needs_user_oauth_token is True only for OAuth2 servers WITHOUT client_credentials."""
    # OAuth2 with credentials → M2M, no user token needed
    assert _server().needs_user_oauth_token is False

    # OAuth2 without credentials → needs per-user token
    assert (
        _server(
            client_id=None, client_secret=None, token_url=None, oauth2_flow=None
        ).needs_user_oauth_token
        is True
    )

    # Non-OAuth2 → never needs user OAuth token
    assert _server(auth_type=MCPAuth.bearer_token).needs_user_oauth_token is False


@pytest.mark.asyncio
async def test_http_error_raises_value_error():
    """HTTP errors from the token endpoint are wrapped in a clear ValueError."""
    server = _server()
    mock_response = MagicMock()
    mock_response.status_code = 401
    mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "Unauthorized",
        request=MagicMock(),
        response=mock_response,
    )
    mock_client = AsyncMock()
    mock_client.post.return_value = mock_response

    with (
        patch(
            "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
            return_value=mock_client,
        ),
        pytest.raises(ValueError, match="failed with status 401"),
    ):
        await resolve_mcp_auth(server)


@pytest.mark.asyncio
async def test_non_dict_response_raises_value_error():
    """A non-dict JSON response raises a clear ValueError."""
    server = _server()
    resp = MagicMock()
    resp.json.return_value = ["not", "a", "dict"]
    resp.raise_for_status = MagicMock()
    mock_client = AsyncMock()
    mock_client.post.return_value = resp

    with (
        patch(
            "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
            return_value=mock_client,
        ),
        pytest.raises(ValueError, match="non-object JSON"),
    ):
        await resolve_mcp_auth(server)


@pytest.mark.asyncio
async def test_client_credentials_uses_client_secret_basic_when_configured():
    """LIT-4091: a client_credentials server with token_endpoint_auth_method=client_secret_basic
    authenticates via HTTP Basic and keeps the secret out of the form body."""
    import base64

    server = _server(server_id="srv-basic", token_endpoint_auth_method="client_secret_basic")
    mock_client = AsyncMock()
    mock_client.post.return_value = _token_response("m2m-basic")

    with patch(
        "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
        return_value=mock_client,
    ):
        result = await resolve_mcp_auth(server)

    assert result == "m2m-basic"
    _, kwargs = mock_client.post.call_args
    assert kwargs["headers"]["Authorization"] == "Basic " + base64.b64encode(b"cid:csec").decode()
    assert "client_secret" not in kwargs["data"]
    assert "client_id" not in kwargs["data"]
    assert kwargs["data"]["grant_type"] == "client_credentials"


def test_storage_ttl_capped_at_token_lifetime():
    """A token_storage_ttl_seconds longer than the token's own lifetime must be capped at
    expires_in minus the expiry buffer. Before the cap, the configured TTL won outright and the
    Redis fast path (which never re-checks expires_at) kept serving the dead token until eviction,
    while the stored refresh_token sat unused because refresh only runs on the DB read-through."""
    from litellm.constants import MCP_PER_USER_TOKEN_EXPIRY_BUFFER_SECONDS
    from litellm.proxy._experimental.mcp_server.oauth2_token_cache import (
        compute_per_user_token_ttl,
    )

    server = _server(oauth2_flow=None, token_storage_ttl_seconds=604800)
    assert compute_per_user_token_ttl(server, expires_in=86400) == 86400 - MCP_PER_USER_TOKEN_EXPIRY_BUFFER_SECONDS


def test_storage_ttl_shorter_than_token_lifetime_wins():
    """A configured TTL below the token lifetime is the operative value: the knob's purpose is to
    force earlier DB re-checks (staleness backstop), so the shorter side must win the min()."""
    from litellm.proxy._experimental.mcp_server.oauth2_token_cache import (
        compute_per_user_token_ttl,
    )

    server = _server(oauth2_flow=None, token_storage_ttl_seconds=3600)
    assert compute_per_user_token_ttl(server, expires_in=86400) == 3600


def test_storage_ttl_verbatim_when_token_lifetime_unknown():
    """With no expires_in from the upstream there is nothing to cap against, so the configured
    TTL applies as-is (matching the pre-cap behavior for lifetime-less tokens)."""
    from litellm.proxy._experimental.mcp_server.oauth2_token_cache import (
        compute_per_user_token_ttl,
    )

    server = _server(oauth2_flow=None, token_storage_ttl_seconds=604800)
    assert compute_per_user_token_ttl(server, expires_in=None) == 604800


def test_storage_ttl_floors_at_one_second_for_nearly_dead_token():
    """A token already inside the expiry buffer yields the 1-second floor, not zero or a negative
    TTL, mirroring the floor the default (unconfigured) path has always had."""
    from litellm.proxy._experimental.mcp_server.oauth2_token_cache import (
        compute_per_user_token_ttl,
    )

    server = _server(oauth2_flow=None, token_storage_ttl_seconds=3600)
    assert compute_per_user_token_ttl(server, expires_in=30) == 1


def test_default_ttl_paths_unchanged_without_storage_ttl():
    """With token_storage_ttl_seconds unset the TTL still derives from expires_in minus the
    buffer, and falls back to MCP_PER_USER_TOKEN_DEFAULT_TTL when expires_in is absent."""
    from litellm.constants import (
        MCP_PER_USER_TOKEN_DEFAULT_TTL,
        MCP_PER_USER_TOKEN_EXPIRY_BUFFER_SECONDS,
    )
    from litellm.proxy._experimental.mcp_server.oauth2_token_cache import (
        compute_per_user_token_ttl,
    )

    server = _server(oauth2_flow=None)
    assert compute_per_user_token_ttl(server, expires_in=86400) == 86400 - MCP_PER_USER_TOKEN_EXPIRY_BUFFER_SECONDS
    assert compute_per_user_token_ttl(server, expires_in=None) == MCP_PER_USER_TOKEN_DEFAULT_TTL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configured, expected",
    [
        (None, None),
        ("auto", "https://mcp.example.com/mcp"),
        ("api://m2m-audience", "api://m2m-audience"),
    ],
)
async def test_client_credentials_sends_rfc8707_resource(configured, expected):
    """The client_credentials fetch carries the RFC 8707 resource indicator too, resolved through
    the same helper the interactive legs use, so the knob means one thing for every oauth2 flow on
    a server. Unset omits it, which is the default and preserves today's request body."""
    server = _server(server_id=f"srv-{configured}", upstream_resource=configured)
    mock_client = AsyncMock()
    mock_client.post.return_value = _token_response("m2m-tok")

    with patch(
        "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
        return_value=mock_client,
    ):
        await resolve_mcp_auth(server)

    post_data = mock_client.post.call_args[1]["data"]
    assert post_data.get("resource") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changed",
    [
        {"upstream_resource": "api://new-audience"},
        {"scopes": ["other.scope"]},
        {"client_secret": "rotated-secret"},
        {"token_url": "https://auth.example.com/other/token"},
    ],
)
async def test_token_cache_mints_afresh_when_the_token_request_changes(changed):
    """A minted token is only reusable for the exact request that produced it. Keying the cache on
    server_id alone kept serving a token carrying the previous scopes, secret, or audience until it
    expired, so setting upstream_resource on a live server appeared to do nothing. Each input that
    reaches the wire must miss the cache."""
    cache = MCPOAuth2TokenCache()
    mock_client = AsyncMock()
    mock_client.post.side_effect = [_token_response("tok-before"), _token_response("tok-after")]

    with patch(
        "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
        return_value=mock_client,
    ):
        before = await cache.async_get_token(_server())
        after = await cache.async_get_token(_server(**changed))

    assert before == "tok-before"
    assert after == "tok-after"
    assert mock_client.post.call_count == 2


@pytest.mark.asyncio
async def test_token_cache_still_reuses_a_token_when_nothing_changed():
    """The flip side: an unchanged config must keep hitting the cache, so the identity key does not
    turn every call into a fresh mint."""
    cache = MCPOAuth2TokenCache()
    mock_client = AsyncMock()
    mock_client.post.return_value = _token_response("tok-reused")

    with patch(
        "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
        return_value=mock_client,
    ):
        first = await cache.async_get_token(_server(upstream_resource="auto"))
        second = await cache.async_get_token(_server(upstream_resource="auto"))

    assert first == second == "tok-reused"
    assert mock_client.post.call_count == 1


@pytest.mark.asyncio
async def test_invalidate_clears_every_identity_for_a_server():
    """A 401 invalidates the server, not one configuration of it, so entries left behind by an
    earlier config cannot be served after the eviction."""
    cache = MCPOAuth2TokenCache()
    mock_client = AsyncMock()
    mock_client.post.side_effect = [
        _token_response("tok-a"),
        _token_response("tok-b"),
        _token_response("tok-after-invalidate"),
    ]

    with patch(
        "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
        return_value=mock_client,
    ):
        await cache.async_get_token(_server())
        await cache.async_get_token(_server(upstream_resource="api://second"))
        cache.invalidate("srv-1")
        refetched = await cache.async_get_token(_server())

    assert refetched == "tok-after-invalidate"
    assert mock_client.post.call_count == 3


@pytest.mark.asyncio
async def test_per_user_token_delete_evicts_locally_and_broadcasts_to_peer_workers():
    """Revoking a user's OAuth token must not leave peer workers serving it from their in-memory layer."""
    from litellm.proxy import proxy_server
    from litellm.proxy._experimental.mcp_server.oauth2_token_cache import MCPPerUserTokenCache
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    local_cache = UserApiKeyCache()
    publish = AsyncMock()
    token_cache = MCPPerUserTokenCache()
    key = token_cache._cache_key("mallory", "srv-oauth")  # pyright: ignore[reportPrivateUsage]  # asserting the broadcast names the stored key
    local_cache.in_memory_cache.set_cache(key, "encrypted-token")

    with (
        patch.object(  # test-quality-ok: the token cache reads the module-level user_api_key_cache singleton; the suite's only seam
            proxy_server, "user_api_key_cache", local_cache
        ),
        patch(  # test-quality-ok: the redis publisher is module-level; asserting the broadcast without a redis
            "litellm.proxy.common_utils.auth_cache_invalidation_pubsub.publish_auth_cache_invalidation",
            new=publish,
        ),
    ):
        await token_cache.delete("mallory", "srv-oauth")

    assert local_cache.in_memory_cache.get_cache(key) is None
    publish.assert_awaited_once_with(cache_key=key)


@pytest.mark.asyncio
async def test_m2m_mint_uses_admin_entered_token_url_when_issuer_yield_empties_resolved():
    """A pinned issuer empties the resolved token_url while configured_token_url keeps the
    admin-entered value; the client_credentials mint must POST there instead of raising."""
    server = _server(token_url=None, configured_token_url="https://auth.example.com/token")
    cache = MCPOAuth2TokenCache()
    mock_client = AsyncMock()
    mock_client.post.return_value = _token_response("m2m-token-configured")

    with patch(
        "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
        return_value=mock_client,
    ):
        result = await cache.async_get_token(server)

    assert result == "m2m-token-configured"
    assert mock_client.post.call_args[0][0] == "https://auth.example.com/token"


def _m2m_server(**overrides):
    from litellm.types.mcp import MCPAuth, MCPTransport
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

    fields = dict(
        server_id="s",
        name="n",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        oauth2_flow="client_credentials",
        client_id="cid",
        client_secret="csec",
        token_url="https://idp.example.com/token",
    )
    fields.update(overrides)
    return MCPServer(**fields)


def test_resolved_token_header_follows_the_configured_header_for_a_gateway_resolved_token():
    # resolve_mcp_auth mints the M2M token on this branch, so the value is the gateway's own and
    # follows upstream_token_header.
    assert resolved_token_header(_m2m_server(upstream_token_header="esb-oauth")) == "esb-oauth"


def test_resolved_token_header_is_none_when_the_server_configures_nothing():
    assert resolved_token_header(_m2m_server()) is None


def test_a_caller_supplied_credential_never_moves():
    # The caller aimed their own token at the slot the upstream normally uses. Relocating it would
    # break every existing x-mcp-auth caller on a server that sets the field for its own token.
    server = _m2m_server(upstream_token_header="esb-oauth")
    assert resolved_token_header(server, "Bearer caller-token") is None
    assert resolved_token_header(server, {"Authorization": "Bearer caller-token"}) is None


def test_the_header_and_the_value_agree_on_which_branch_they_took():
    # The two helpers are read as a pair at one call site, so they must never disagree about
    # whether the credential came from the caller or from the server's own config.
    import asyncio

    server = _m2m_server(upstream_token_header="esb-oauth", authentication_token="static-tok")
    caller = "Bearer caller-token"
    assert asyncio.run(resolve_mcp_auth(server, caller)) == caller
    assert resolved_token_header(server, caller) is None


@pytest.mark.asyncio
async def test_oauth2_token_cache_blocks_ssrf_token_url_without_http_post():
    from litellm.litellm_core_utils.url_utils import SSRFError

    cache = MCPOAuth2TokenCache()
    server = _m2m_server(
        server_id="ssrf-srv",
        token_url="http://169.254.169.254/latest/meta-data/",
        client_id="cid",
        client_secret="sec",
    )
    mock_client = AsyncMock()
    with patch(
        "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
        return_value=mock_client,
    ):
        with pytest.raises(SSRFError):
            await cache.async_get_token(server)
    mock_client.post.assert_not_called()


@pytest.mark.asyncio
async def test_oauth2_token_cache_disables_redirects_on_token_post():
    cache = MCPOAuth2TokenCache()
    server = _m2m_server(
        server_id="pub-srv",
        token_url="https://idp.example.com/oauth/token",
        client_id="cid",
        client_secret="sec",
    )
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"access_token": "tok-123", "expires_in": 300}
    mock_client = AsyncMock()
    mock_client.post.return_value = mock_resp

    with patch(
        "litellm.proxy._experimental.mcp_server.oauth2_token_cache.get_async_httpx_client",
        return_value=mock_client,
    ):
        token = await cache.async_get_token(server)

    assert token == "tok-123"
    assert mock_client.post.call_args.kwargs["follow_redirects"] is False

