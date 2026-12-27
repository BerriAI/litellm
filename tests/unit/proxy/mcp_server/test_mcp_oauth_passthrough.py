"""Unit tests for MCP OAuth passthrough metadata behavior.

Covers:
- `MCPServer.is_oauth_passthrough` property semantics.
- `/.well-known/oauth-protected-resource/...` pass-through branch (proxies
  upstream metadata, normalizes the `resource` field, caches, and surfaces
  network errors as HTTP 502).
"""

import asyncio
import gzip
import time
from collections.abc import AsyncIterator, Callable, Mapping
from itertools import count
from types import MappingProxyType, SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx2 as httpx
import pytest
import pytest_asyncio
import respx
from fastapi import HTTPException, Request

from litellm.proxy._types import MCPTransport
from litellm.proxy.mcp_server import discoverable_endpoints
from litellm.proxy.mcp_server.discoverable_endpoints import (
    _OAUTH_METADATA_CACHE,
    _OAUTH_METADATA_FETCH_LOCKS,
    _build_oauth_protected_resource_response,
)
from litellm.types.mcp import MCPAuth
from litellm.types.mcp_server.mcp_server_manager import MCPServer


@pytest.fixture(autouse=True)
def _mock_mcp_client_ip():
    """Bypass IP-based access control in tests."""
    with patch(
        "litellm.proxy.mcp_server.discoverable_endpoints.IPAddressUtils.get_mcp_client_ip",
        return_value=None,
    ):
        yield


@pytest.fixture(autouse=True)
def _clear_metadata_cache():
    """Prevent cross-test cache bleed for the oauth-protected-resource TTL cache."""
    _OAUTH_METADATA_CACHE.clear()
    _OAUTH_METADATA_FETCH_LOCKS.clear()
    yield
    _OAUTH_METADATA_CACHE.clear()
    _OAUTH_METADATA_FETCH_LOCKS.clear()


def _make_request(base_url: str = "https://gateway.example.com/") -> Request:
    request = MagicMock(spec=Request)
    request.base_url = base_url
    request.headers = {}
    return request


# --------------------------------------------------------------------------
# is_oauth_passthrough property
# --------------------------------------------------------------------------


def test_is_oauth_passthrough_true_when_none_auth_and_authorization_header():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    assert server.is_oauth_passthrough is True


def test_is_oauth_passthrough_true_when_auth_type_none_and_mixed_case_header():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=None,
        extra_headers=["authorization", "x-request-id"],
        oauth_passthrough=True,
    )
    assert server.is_oauth_passthrough is True


def test_is_oauth_passthrough_false_for_oauth2_server():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    assert server.is_oauth_passthrough is False


def test_is_oauth_passthrough_false_without_authorization_header():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["x-api-key"],
        oauth_passthrough=True,
    )
    assert server.is_oauth_passthrough is False


@pytest.mark.parametrize("auth_type", [MCPAuth.true_passthrough, MCPAuth.oauth_delegate])
def test_is_dcr_bridge_true_for_flagged_client_forwarded_modes(auth_type):
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=auth_type,
        dcr_bridge=True,
    )
    assert server.is_dcr_bridge is True


@pytest.mark.parametrize("auth_type", [MCPAuth.true_passthrough, MCPAuth.oauth_delegate])
def test_is_dcr_bridge_false_when_flag_unset(auth_type):
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=auth_type,
    )
    assert server.dcr_bridge is None
    assert server.is_dcr_bridge is False


@pytest.mark.parametrize("auth_type", [MCPAuth.oauth2, MCPAuth.none, MCPAuth.api_key, None])
def test_is_dcr_bridge_false_for_non_client_forwarded_auth_types(auth_type):
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=auth_type,
        dcr_bridge=True,
    )
    assert server.is_dcr_bridge is False


def test_is_oauth_passthrough_false_without_extra_headers():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        oauth_passthrough=True,
    )
    assert server.is_oauth_passthrough is False


def test_is_oauth_passthrough_false_without_oauth_passthrough_flag():
    """The detection flag must be set explicitly. Without it, the legacy
    behavior is preserved for servers that forward Authorization for
    non-OAuth reasons (static bearer tokens, custom auth schemes)."""
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        # oauth_passthrough defaults to False
    )
    assert server.is_oauth_passthrough is False


def test_is_oauth_passthrough_false_when_oauth_passthrough_explicitly_false():
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=False,
    )
    assert server.is_oauth_passthrough is False


def test_is_oauth_passthrough_false_when_only_delegate_auth_to_upstream_set():
    """Regression guard: ``delegate_auth_to_upstream`` is the oauth2-only
    PKCE-bypass flag and must NOT, on its own, turn a non-oauth2 server into
    an OAuth pass-through server. Pass-through requires the dedicated
    ``oauth_passthrough`` opt-in. This protects existing deployments that set
    ``delegate_auth_to_upstream`` from silently gaining pass-through behavior.
    """
    server = MCPServer(
        server_id="s1",
        name="s1",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        delegate_auth_to_upstream=True,
        # oauth_passthrough intentionally left at its default (False)
    )
    assert server.is_oauth_passthrough is False


# --------------------------------------------------------------------------
# _build_oauth_protected_resource_response: pass-through branch
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_oauth_protected_resource_passthrough_proxies_upstream_metadata():
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    passthrough_server = MCPServer(
        server_id="passthrough-1",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    global_mcp_server_manager.registry[passthrough_server.server_id] = passthrough_server

    upstream_payload = {
        "resource": "https://upstream.example.com/mcp",
        "authorization_servers": ["https://okta.example.com/oauth2/default"],
        "scopes_supported": ["openid", "profile"],
        "bearer_methods_supported": ["header"],
    }
    mock_response = MagicMock(is_redirect=False)
    mock_response.status_code = 200
    mock_response.json.return_value = upstream_payload
    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        result = await _build_oauth_protected_resource_response(
            request=_make_request(),
            mcp_server_name="sample_docs",
            use_standard_pattern=True,
        )

    assert result["authorization_servers"] == ["https://okta.example.com/oauth2/default"]
    # resource is normalized to the gateway URL so bearers are sent back to us
    assert result["resource"].endswith("/mcp/sample_docs")
    assert result["scopes_supported"] == ["openid", "profile"]


@pytest.mark.asyncio
async def test_oauth_protected_resource_passthrough_cache_hit():
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    passthrough_server = MCPServer(
        server_id="passthrough-2",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    global_mcp_server_manager.registry[passthrough_server.server_id] = passthrough_server

    mock_response = MagicMock(is_redirect=False)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "authorization_servers": ["https://okta.example.com"],
    }
    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        await _build_oauth_protected_resource_response(
            request=_make_request(),
            mcp_server_name="sample_docs",
            use_standard_pattern=True,
        )
        await _build_oauth_protected_resource_response(
            request=_make_request(),
            mcp_server_name="sample_docs",
            use_standard_pattern=True,
        )

    assert mock_client.get.await_count == 1


def test_oauth_metadata_cache_prunes_to_max_size():
    now = 1_000_000.0
    max_size = discoverable_endpoints._OAUTH_METADATA_CACHE_MAX_SIZE

    for index in range(max_size + 10):
        _OAUTH_METADATA_CACHE[(f"server-{index}", f"https://upstream/{index}")] = (
            now + index + 1,
            {"index": index},
        )

    discoverable_endpoints._prune_oauth_metadata_cache(now)

    assert len(_OAUTH_METADATA_CACHE) == max_size
    assert ("server-0", "https://upstream/0") not in _OAUTH_METADATA_CACHE
    assert (
        f"server-{max_size + 9}",
        f"https://upstream/{max_size + 9}",
    ) in _OAUTH_METADATA_CACHE


def test_oauth_metadata_fetch_locks_pruned_alongside_cache():
    now = 1_000_000.0
    cached_key = ("server-active", "https://upstream/active")
    expired_key = ("server-expired", "https://upstream/expired")
    orphan_key = ("server-orphan", "https://upstream/orphan")

    _OAUTH_METADATA_CACHE[cached_key] = (now + 100, {"index": 0})
    _OAUTH_METADATA_CACHE[expired_key] = (now - 1, {"index": 1})

    _OAUTH_METADATA_FETCH_LOCKS[cached_key] = asyncio.Lock()
    _OAUTH_METADATA_FETCH_LOCKS[expired_key] = asyncio.Lock()
    _OAUTH_METADATA_FETCH_LOCKS[orphan_key] = asyncio.Lock()

    discoverable_endpoints._prune_oauth_metadata_cache(now)

    assert cached_key in _OAUTH_METADATA_FETCH_LOCKS
    assert expired_key not in _OAUTH_METADATA_FETCH_LOCKS
    assert orphan_key not in _OAUTH_METADATA_FETCH_LOCKS


@pytest.mark.asyncio
async def test_oauth_metadata_fetch_locks_held_lock_preserved_during_prune():
    held_key = ("server-busy", "https://upstream/busy")
    held_lock = asyncio.Lock()
    _OAUTH_METADATA_FETCH_LOCKS[held_key] = held_lock

    async with held_lock:
        discoverable_endpoints._prune_oauth_metadata_cache(time.time())
        assert held_key in _OAUTH_METADATA_FETCH_LOCKS


@pytest.mark.asyncio
async def test_oauth_metadata_cache_expired_entry_is_refetched():
    passthrough_server = MCPServer(
        server_id="expired-cache-server",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    _OAUTH_METADATA_CACHE[(passthrough_server.server_id, passthrough_server.url)] = (
        0,
        {"authorization_servers": ["https://stale.example.com"]},
    )

    mock_response = MagicMock(is_redirect=False)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "authorization_servers": ["https://fresh.example.com"],
    }
    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        result = await discoverable_endpoints.fetch_upstream_oauth_protected_resource(passthrough_server)

    assert result == {"authorization_servers": ["https://fresh.example.com"]}
    assert mock_client.get.await_count == 1


@pytest.mark.asyncio
async def test_oauth_protected_resource_passthrough_network_error_returns_502():
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    passthrough_server = MCPServer(
        server_id="passthrough-3",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )
    global_mcp_server_manager.registry[passthrough_server.server_id] = passthrough_server

    mock_client = MagicMock()
    mock_client.get = AsyncMock(side_effect=httpx.ConnectError("boom"))

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        with pytest.raises(HTTPException) as exc_info:
            await _build_oauth_protected_resource_response(
                request=_make_request(),
                mcp_server_name="sample_docs",
                use_standard_pattern=True,
            )

    assert exc_info.value.status_code == 502


@pytest.mark.asyncio
async def test_fetch_upstream_metadata_returns_none_when_not_all_candidates_network_fail():
    passthrough_server = MCPServer(
        server_id="passthrough-partial-network",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.none,
        extra_headers=["Authorization"],
        oauth_passthrough=True,
    )

    not_found_response = MagicMock(is_redirect=False)
    not_found_response.status_code = 404
    mock_client = MagicMock()
    mock_client.get = AsyncMock(side_effect=[not_found_response, httpx.ConnectError("path fallback failed")])

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        result = await discoverable_endpoints.fetch_upstream_oauth_protected_resource(passthrough_server)

    assert result is None
    assert mock_client.get.await_count == 2


@pytest.mark.asyncio
async def test_oauth_protected_resource_gateway_managed_unchanged():
    """Regression guard: gateway-managed OAuth2 servers advertise the gateway as AS and
    never fetch upstream metadata. Since LIT-4864 the advertised document is the gateway's
    own aggregate authorization server ({base}/mcp), which serves the keyless DCR flow for
    per-server URLs; the per-server relay endpoints remain for the keyed flow."""
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    oauth2_server = MCPServer(
        server_id="oauth2-1",
        name="keycloak_whoami",
        server_name="keycloak_whoami",
        alias="keycloak_whoami",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth2,
        client_id="cid",
        client_secret="cs",
        authorization_url="https://keycloak/auth",
        token_url="https://keycloak/token",
        scopes=["read"],
    )
    global_mcp_server_manager.registry[oauth2_server.server_id] = oauth2_server

    # If the code mistakenly fetched upstream metadata for a gateway-managed
    # server, this spy would catch it.
    mock_client = MagicMock()
    mock_client.get = AsyncMock()

    with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
        result = await _build_oauth_protected_resource_response(
            request=_make_request(),
            mcp_server_name="keycloak_whoami",
            use_standard_pattern=True,
        )

    mock_client.get.assert_not_awaited()
    assert result["authorization_servers"] == ["https://gateway.example.com/mcp"]
    assert result["scopes_supported"] == ["read"]


def _make_upstream_metadata_client() -> tuple[dict, MagicMock]:
    upstream_payload = {
        "resource": "https://upstream.example.com/mcp",
        "authorization_servers": ["https://okta.example.com/oauth2/default"],
        "scopes_supported": ["openid", "profile"],
        "bearer_methods_supported": ["header"],
    }
    mock_response = MagicMock(is_redirect=False)
    mock_response.status_code = 200
    mock_response.json.return_value = upstream_payload
    mock_client = MagicMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    return upstream_payload, mock_client


@pytest.mark.asyncio
async def test_oauth_protected_resource_oauth_delegate_returns_upstream_metadata_verbatim():
    """oauth_delegate discovery must return the upstream metadata verbatim,
    resource included. The caller's token is forwarded to and validated by the
    upstream, so its audience must be the upstream; rewriting resource to the
    gateway would make a strict IdP refuse to mint it or the upstream reject it.
    A regression that dropped oauth_delegate from the pass-through predicate would
    fall through to the gateway-AS branch and advertise LiteLLM as the AS."""
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    delegate_server = MCPServer(
        server_id="delegate-1",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
    )
    global_mcp_server_manager.registry[delegate_server.server_id] = delegate_server

    upstream_payload, mock_client = _make_upstream_metadata_client()
    try:
        with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
            result = await _build_oauth_protected_resource_response(
                request=_make_request(),
                mcp_server_name="sample_docs",
                use_standard_pattern=True,
            )

        assert result == upstream_payload
        assert result["authorization_servers"] == ["https://okta.example.com/oauth2/default"]
        assert result["resource"] == "https://upstream.example.com/mcp"
    finally:
        global_mcp_server_manager.registry.clear()


@pytest.mark.asyncio
async def test_oauth_protected_resource_true_passthrough_returns_upstream_metadata_verbatim():
    """true_passthrough discovery must return the upstream metadata verbatim,
    resource included, so the client treats the upstream as the resource and
    authorizes directly against it. A regression that rewrote resource (the
    gateway-proxied behavior) would break the transparent-proxy contract."""
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    true_passthrough_server = MCPServer(
        server_id="tp-1",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.true_passthrough,
    )
    global_mcp_server_manager.registry[true_passthrough_server.server_id] = true_passthrough_server

    upstream_payload, mock_client = _make_upstream_metadata_client()
    try:
        with patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=mock_client):
            result = await _build_oauth_protected_resource_response(
                request=_make_request(),
                mcp_server_name="sample_docs",
                use_standard_pattern=True,
            )

        assert result == upstream_payload
        assert result["resource"] == "https://upstream.example.com/mcp"
    finally:
        global_mcp_server_manager.registry.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_type", [MCPAuth.true_passthrough, MCPAuth.oauth_delegate])
@pytest.mark.parametrize("use_standard_pattern", [True, False])
async def test_oauth_protected_resource_dcr_bridge_returns_gateway_facade(auth_type, use_standard_pattern):
    """With dcr_bridge on, discovery flips from the upstream-verbatim contract to the gateway
    facade: resource is the gateway URL the client dialed and authorization_servers names the
    gateway's per-server AS, so DCR-only clients (which enforce the RFC 9728 resource match)
    can register and sign in through the gateway. No upstream metadata fetch happens."""
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    global_mcp_server_manager.registry.clear()
    bridge_server = MCPServer(
        server_id="bridge-1",
        name="sample_docs",
        server_name="sample_docs",
        alias="sample_docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=auth_type,
        dcr_bridge=True,
        scopes=["read"],
        registration_url="https://okta.example.com/register",
    )
    global_mcp_server_manager.registry[bridge_server.server_id] = bridge_server

    try:
        with patch.object(discoverable_endpoints, "get_async_httpx_client") as mock_client_factory:
            result = await _build_oauth_protected_resource_response(
                request=_make_request(),
                mcp_server_name="sample_docs",
                use_standard_pattern=use_standard_pattern,
            )
    finally:
        global_mcp_server_manager.registry.clear()

    expected_resource = (
        "https://gateway.example.com/mcp/sample_docs"
        if use_standard_pattern
        else "https://gateway.example.com/sample_docs/mcp"
    )
    assert result == {
        "authorization_servers": ["https://gateway.example.com/sample_docs"],
        "resource": expected_resource,
        "scopes_supported": ["read"],
    }
    mock_client_factory.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("issuer", ["https://upstream.example.com", "https://identity.example.com/tenant"])
@pytest.mark.parametrize("on_startup", [True, False])
async def test_delegate_configured_metadata_is_lazy_and_rewrites_only_the_requested_resource(
    issuer, on_startup, config_only_mcp_manager_factory
):
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = config_only_mcp_manager_factory()
    manager._oauth_discovery_on_startup = on_startup
    metadata_url: Final = "https://upstream.example.com/.well-known/oauth-protected-resource/tools?client_id=a%2Bb&scope=read%20docs&flag=&scope=write"
    config: Final = {
        "url": "https://upstream.example.com/tools/mcp?client_id=a%2Bb",
        "auth_type": "oauth_delegate",
        "transport": "http",
        "upstream_resource_metadata_url": metadata_url,
        "use_litellm_resource_url": True,
        "resource_metadata_cache_ttl_seconds": 20,
    }
    payload: Final = {
        "resource": config["url"],
        "authorization_servers": [issuer],
        "scopes_supported": ["read"],
        "extension": {"value": 42},
    }
    updated: Final = {**payload, "scopes_supported": ["write"]}
    requests: Final[list[str]] = []

    async def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        await asyncio.sleep(0)
        return httpx.Response(200, json=payload if len(requests) == 1 else updated)

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as http_client:
        client: Final = AsyncHTTPHandler(client=http_client)
        with (
            patch.object(mcp_server_manager, "global_mcp_server_manager", manager),
            patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=client),
            patch.object(discoverable_endpoints, "time") as clock,
            patch.object(mcp_server_manager, "get_async_httpx_client", return_value=client),
            patch.object(mcp_server_manager.verbose_logger, "warning") as warning,
        ):
            clock.time.return_value = 100
            await manager.load_servers_from_config({"docs": config})
            await asyncio.sleep(0)
            with patch.object(manager, "get_tools_from_server", return_value=[]) as list_tools:
                await manager._initialize_tool_name_to_mcp_server_name_mapping()
                list_tools.assert_not_awaited()
            assert requests == []
            assert not any("no discovery source" in str(call) for call in warning.call_args_list)

            async def read(standard: bool):
                return await _build_oauth_protected_resource_response(_make_request(), "docs", standard)

            for i in range(discoverable_endpoints._OAUTH_METADATA_CACHE_MAX_SIZE):
                _OAUTH_METADATA_CACHE[(str(i), "other")] = (400, payload)
            results: Final = await asyncio.gather(*(read(i % 2 == 0) for i in range(16)))
            assert len(_OAUTH_METADATA_CACHE) == discoverable_endpoints._OAUTH_METADATA_CACHE_MAX_SIZE
            for index, result in enumerate(results):
                path: Final = "mcp/docs" if index % 2 == 0 else "docs/mcp"
                assert result == {**payload, "resource": f"https://gateway.example.com/{path}"}
            assert requests == [metadata_url]
            clock.time.return_value = 119
            assert await read(True) == results[0]
            clock.time.return_value = 120
            assert await read(False) == {**updated, "resource": "https://gateway.example.com/docs/mcp"}
            assert requests == [metadata_url, metadata_url]


@pytest_asyncio.fixture
async def delegate_upstream():
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.mcp_server import mcp_server_manager

    router: Final = respx.Router()
    async with httpx.AsyncClient(transport=httpx.MockTransport(router.async_handler)) as http_client:
        client: Final = AsyncHTTPHandler(client=http_client)
        with (
            patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=client),
            patch.object(mcp_server_manager, "get_async_httpx_client", return_value=client),
        ):
            yield router


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(404),
        httpx.Response(302, headers={"Location": "/other-client"}),
        httpx.Response(
            200,
            json={
                "resource": "https://docs.example.com",
                "authorization_servers": ["https://docs.example.com"],
                "extra": "x" * 1048576,
            },
        ),
        httpx.Response(
            200,
            headers={"Content-Encoding": "gzip"},
            content=gzip.compress(
                b'{"resource":"https://docs.example.com","authorization_servers":["https://docs.example.com"]}'
            ),
        ),
        httpx.Response(200, text="invalid"),
        httpx.Response(200, json={}),
        httpx.ReadTimeout("timeout"),
        httpx.ConnectError("unavailable"),
    ],
)
async def test_configured_metadata_url_is_authoritative_and_isolates_clients(
    failure, config_only_mcp_manager_factory, delegate_upstream
):
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = config_only_mcp_manager_factory()
    config: Final = {"url": "https://upstream.example.com/mcp", "auth_type": "oauth_delegate", "transport": "http"}
    endpoint: Final = "https://upstream.example.com/.well-known/oauth-protected-resource?client_id="
    payload: Final = {"resource": config["url"], "authorization_servers": ["https://identity.example.com"]}
    delegate_upstream.get(endpoint + "a").mock(side_effect=[failure])
    delegate_upstream.get(endpoint + "b").respond(200, json=payload)
    with patch.object(mcp_server_manager, "global_mcp_server_manager", manager):
        await manager.load_servers_from_config({"docs": {**config, "upstream_resource_metadata_url": endpoint + "a"}})
        failures: Final = await asyncio.gather(
            *(_build_oauth_protected_resource_response(_make_request(), "docs", True) for _ in range(8)),
            return_exceptions=True,
        )
        assert all(isinstance(error, HTTPException) and error.status_code == 502 for error in failures)
        assert len(delegate_upstream.calls) == 1
        await manager.load_servers_from_config({"docs": {**config, "upstream_resource_metadata_url": endpoint + "b"}})
        assert await _build_oauth_protected_resource_response(_make_request(), "docs", True) == payload
        assert [str(call.request.url) for call in delegate_upstream.calls] == [endpoint + "a", endpoint + "b"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid",
    [
        {"use_litellm_resource_url": "false"},
        {"auth_type": "true_passthrough"},
        {"dcr_bridge": True},
        {"upstream_resource_metadata_url": "https://other.example.com/metadata"},
        {"upstream_resource_metadata_url": "relative/path"},
        {"upstream_resource_metadata_url": ""},
        {"upstream_resource_metadata_url": "https://user@upstream.example.com/metadata"},
        {"upstream_resource_metadata_url": "https://upstream.example.com/metadata#fragment"},
        {"resource_metadata_cache_ttl_seconds": 0},
        {"resource_metadata_cache_ttl_seconds": 86401},
        {"resource_metadata_cache_ttl_seconds": True},
    ],
)
async def test_invalid_delegate_discovery_settings_are_rejected(invalid):
    from litellm.proxy.mcp_server.mcp_server_manager import MCPServerManager

    config: Final = {
        "url": "https://upstream.example.com/mcp",
        "transport": "http",
        "auth_type": "oauth_delegate",
        "use_litellm_resource_url": True,
        **invalid,
    }
    with pytest.raises(ValueError, match="docs"):
        await MCPServerManager().load_servers_from_config({"docs": config})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata_url", "method", "redirect", "detail"),
    [
        (None, None, "https://gateway.example.com/callback", "authorization url is not set"),
        ("https://docs.example.com/metadata", "plain", "https://gateway.example.com/callback", "PKCE"),
        ("https://docs.example.com/metadata", "S256", "https://other.example.com/callback", "redirect_uri"),
    ],
)
async def test_delegate_rejects_invalid_requests_before_discovery(
    metadata_url, method, redirect, detail, delegate_upstream
):
    server: Final = MCPServer(
        server_id="docs",
        name="docs",
        url="https://docs.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
        upstream_resource_metadata_url=metadata_url,
    )
    with pytest.raises(HTTPException) as rejected:
        await discoverable_endpoints.resolve_ephemeral_dcr_client(
            _make_request(), server, "a" * 43 if method else None, method, redirect
        )
    assert rejected.value.status_code == 400
    assert detail in rejected.value.detail
    assert not delegate_upstream.calls


@pytest.mark.asyncio
async def test_dashboard_registers_again_when_the_registration_endpoint_changes(delegate_upstream):
    request: Final = _make_request()
    server: Final = MCPServer(
        server_id="docs-reload",
        name="docs",
        url="https://upstream.example.com/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
        upstream_resource_metadata_url="https://upstream.example.com/metadata",
    )
    with patch.object(discoverable_endpoints, "_EPHEMERAL_DCR_CLIENT_CACHE", discoverable_endpoints.InMemoryCache()):
        for tenant in ("first", "second"):
            url = f"https://upstream.example.com/{tenant}/register"
            delegate_upstream.post(url).respond(201, json={"client_id": tenant})
            resolved = server.model_copy(update={"registration_url": url})
            client = await discoverable_endpoints.mint_ephemeral_dcr_client(request, resolved)
            assert client is not None and client.client_id == tenant
    assert len(delegate_upstream.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("manual", "available"), [(False, True), (True, True), (True, False)])
async def test_delegate_browser_sign_in_discovers_endpoints_only_when_needed(
    config_only_mcp_manager_factory, manual, available, delegate_upstream
):
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = config_only_mcp_manager_factory()
    url: Final = "https://upstream.example.com/mcp"
    issuer: Final = "https://upstream.example.com/tenant"
    config: Final = {
        "url": url,
        "auth_type": "oauth_delegate",
        "transport": "http",
        "upstream_resource_metadata_url": url + "/metadata?client_id=docs",
        **(
            {
                "authorization_url": issuer + "/authorize",
                "token_url": issuer + "/token",
            }
            if manual
            else {}
        ),
    }
    document: Final = {"resource": url, "authorization_servers": [issuer], "scopes_supported": ["read"]}
    delegate_upstream.get(config["upstream_resource_metadata_url"]).respond(200 if available else 503, json=document)
    if available:
        delegate_upstream.get("https://upstream.example.com/.well-known/oauth-authorization-server/tenant").respond(
            200,
            json={
                "issuer": issuer,
                "authorization_endpoint": issuer + "/authorize",
                "token_endpoint": issuer + "/token",
                "registration_endpoint": issuer + "/register",
            },
        )
        delegate_upstream.post(issuer + "/register").respond(201, json={"client_id": "test-client"})
    with (
        patch.object(mcp_server_manager, "global_mcp_server_manager", manager),
        patch.object(discoverable_endpoints, "_EPHEMERAL_DCR_CLIENT_CACHE", discoverable_endpoints.InMemoryCache()),
    ):
        await manager.load_servers_from_config({"docs": config})
        server: Final = next(iter(manager.config_mcp_servers.values()))
        await manager.ensure_oauth_metadata_discovered(server)
        await asyncio.sleep(0)
        assert not delegate_upstream.calls
        minted: Final = await discoverable_endpoints.resolve_ephemeral_dcr_client(
            _make_request(), server, "a" * 43, "S256", "https://gateway.example.com/callback"
        )
        resolved: Final = manager.config_mcp_servers[server.server_id]
        assert resolved.effective_authorization_url == issuer + "/authorize"
        assert resolved.effective_token_url == issuer + "/token"
        if not available:
            assert resolved.effective_registration_url is None
            assert minted is None
            assert len(delegate_upstream.calls) == 1
            return
        assert resolved.effective_registration_url == issuer + "/register"
        assert list(resolved.scopes) == ["read"]
        assert minted is not None and minted.client_id == "test-client"
        assert [call.request.method for call in delegate_upstream.calls] == ["GET", "GET", "POST"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first",
    [
        "mismatched",
        "unavailable",
        "requires_ip_rewrite",
        "missing_token",
        "malformed_token",
        "malformed_registration",
        "unused_registration",
        "invalid_registration_missing_token",
        "valid_with_client",
        "overridden",
    ],
)
async def test_dashboard_uses_first_usable_issuer(config_only_mcp_manager_factory, first: str):
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = config_only_mcp_manager_factory()
    origin: Final = "https://docs.example.com"
    manual_registration: Final = origin + "/manual/register" if first == "overridden" else None
    server: Final = MCPServer(
        server_id="docs",
        name="docs",
        url=origin + "/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
        authorization_url=origin + "/authorize",
        registration_url=manual_registration,
        client_id="configured"
        if first in ("unused_registration", "invalid_registration_missing_token", "valid_with_client")
        else None,
        upstream_resource_metadata_url=origin + "/metadata",
    )
    requests: Final[list[str]] = []
    first_registration: Final = {
        "mismatched": origin + "/first/register",
        "unavailable": "https://unavailable.example.com/register",
        "overridden": "https://unavailable.example.com/register",
        "requires_ip_rewrite": "http://identity.example.com/register",
        "missing_token": origin + "/first/register",
        "malformed_token": origin + "/first/register",
        "malformed_registration": "https://identity.example.com:99999/register",
        "valid_with_client": origin + "/first/register",
        "unused_registration": "http://identity.example.com/register",
        "invalid_registration_missing_token": "http://identity.example.com/register",
    }[first]
    registration: Final = "https://identity.example.com/register"

    def resolve(host, port, *args, **kwargs):
        if host == "unavailable.example.com":
            return []
        return [(2, 1, 6, "", ("93.184.216.34", port))]

    def upstream(request: httpx.Request) -> httpx.Response:
        path: Final = request.url.path
        requests.append(path)
        if path == "/metadata":
            return httpx.Response(
                200, json={"resource": server.url, "authorization_servers": [origin + "/first", origin]}
            )
        initial: Final = path.endswith("/first")
        return httpx.Response(
            200,
            json={
                "issuer": origin + "/first" if initial else origin,
                "authorization_endpoint": origin + ("/other" if initial and first == "mismatched" else "/authorize"),
                "token_endpoint": (
                    None
                    if initial and first in ("missing_token", "invalid_registration_missing_token")
                    else "https://identity.example.com:99999/token"
                    if initial and first == "malformed_token"
                    else origin + "/token"
                ),
                "registration_endpoint": first_registration if initial else registration,
                "response_types_supported": ["code"],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as http_client:
        client: Final = AsyncHTTPHandler(client=http_client)
        with (
            patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=client),
            patch.object(mcp_server_manager, "get_async_httpx_client", return_value=client),
            patch("socket.getaddrinfo", side_effect=resolve) as dns,
            patch("litellm.ssl_verify", True),
            patch.dict("os.environ", {"SSL_VERIFY": "true"}),
        ):
            metadata: Final = await manager._discover_oauth_metadata_for_server(server)
    assert metadata is not None
    result: Final = manager._merge_discovered_oauth_metadata(server, metadata)
    if first == "valid_with_client":
        assert result.registration_url == first_registration
    elif first == "unused_registration":
        assert metadata.discovered_issuer == origin + "/first"
        assert metadata.registration_url is None
        assert result.registration_url is None
        legacy: Final = server.model_copy(update={"upstream_resource_metadata_url": None})
        raw: Final = metadata.model_copy(update={"registration_url": first_registration})
        assert manager._merge_discovered_oauth_metadata(legacy, raw).registration_url == first_registration
    else:
        assert result.registration_url == (manual_registration or registration)
    assert result.token_url == origin + "/token"
    initial_requests: Final = ["/metadata", "/.well-known/oauth-authorization-server/first"]
    # Discovery checks the token and retained registration URLs before the
    # configured override is applied. Only the selected issuer is contacted.
    docs: Final = call("docs.example.com", 443, proto=6)
    if manual_registration:
        assert dns.call_args_list == [docs, docs, call("unavailable.example.com", 443, proto=6)]
    elif first == "valid_with_client":
        assert dns.call_args_list == [docs, docs, docs]
    elif first == "unused_registration":
        assert dns.call_args_list == [docs, call("identity.example.com", 80, proto=6), docs]
    fallback_requests: Final = [
        "/.well-known/openid-configuration/first",
        "/first/.well-known/openid-configuration",
        "/.well-known/oauth-authorization-server",
        "/.well-known/openid-configuration",
        "/first",
        "/.well-known/oauth-authorization-server",
    ]
    first_usable: Final = manual_registration or first in ("valid_with_client", "unused_registration")
    assert requests == (initial_requests if first_usable else initial_requests + fallback_requests)


@pytest.mark.parametrize(("tenant_oidc", "second_issuer"), [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize(
    "fallback",
    [
        [],
        {"authorization_endpoint": "https://tools.example.com/invalid", "token_endpoint": []},
        {"authorization_endpoint": "https://tools.example.com/incomplete"},
        {"token_endpoint": "https://tools.example.com/incomplete"},
        {"registration_endpoint": "https://tools.example.com/register"},
        {"scopes_supported": ["read"]},
    ],
)
@pytest.mark.asyncio
async def test_dashboard_skips_default_issuer_and_tries_tenant_oidc_before_next_issuer(
    config_only_mcp_manager_factory, delegate_upstream, tenant_oidc, second_issuer, fallback
):
    origin: Final = "https://tools.example.com"
    server: Final = MCPServer(
        server_id="docs",
        name="docs",
        url=origin + "/mcp",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
        client_id="docs",
        upstream_resource_metadata_url=origin + "/metadata",
    )
    issuers: Final = [origin + "/first", origin + "/second"] if second_issuer else [origin + "/first"]
    delegate_upstream.get(origin + "/metadata").respond(
        200, json={"resource": server.url, "authorization_servers": issuers}
    )
    discovery: Final = origin + "/.well-known/oauth-authorization-server"
    delegate_upstream.get(origin + "/.well-known/openid-configuration/first").respond(200, json=fallback)
    tenant_documents: Final = {origin + "/first/.well-known/openid-configuration": "/first"} if tenant_oidc else {}
    candidates: Final = {discovery + "/first": "", discovery: "", discovery + "/second": "/second", **tenant_documents}
    for url, path in candidates.items():
        issuer = origin + path
        delegate_upstream.get(url).respond(
            200,
            json={
                "issuer": issuer,
                "authorization_endpoint": issuer + "/authorize",
                "token_endpoint": issuer + "/token",
                "response_types_supported": ["code"],
            },
        )
    delegate_upstream.get().respond(404)

    metadata: Final = await config_only_mcp_manager_factory()._discover_oauth_metadata_for_server(server)

    assert metadata is not None
    expected: Final = origin + ("/first" if tenant_oidc else "/second")
    assert metadata.authorization_url == expected + "/authorize"
    assert metadata.token_url == expected + "/token"


@pytest.fixture
def inline_endpoint_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep discovery and endpoint DNS checks on the fake clock without changing the event loop."""
    from litellm.litellm_core_utils import url_utils

    async def run_inline(validate: Callable[[str], object], url: str) -> object:
        return validate(url)

    monkeypatch.setattr(url_utils, "asyncio", SimpleNamespace(to_thread=run_inline))


@pytest.mark.usefixtures("inline_endpoint_validation")
@pytest.mark.asyncio
@pytest.mark.parametrize("usable_issuer", ["first", "second"])
@pytest.mark.parametrize("failure", ["slow", "malformed"])
async def test_dashboard_keeps_issuer_order_after_slow_or_malformed_fallbacks(
    config_only_mcp_manager_factory,
    delegate_upstream,
    monkeypatch: pytest.MonkeyPatch,
    usable_issuer: str,
    failure: str,
):
    from litellm.proxy.mcp_server import mcp_server_manager

    origin: Final = "https://tools.example.com"
    authorization: Final = origin + "/authorize"
    issuer: Final = f"{origin}/{usable_issuer}"
    discovery: Final = origin + "/.well-known/oauth-authorization-server"
    manager: Final = config_only_mcp_manager_factory()
    await manager.load_servers_from_config(
        {
            "docs": {
                "url": origin + "/mcp",
                "auth_type": "oauth_delegate",
                "transport": "http",
                "client_id": "docs",
                "authorization_url": authorization,
                "upstream_resource_metadata_url": origin + "/metadata",
            }
        }
    )
    server: Final = next(iter(manager.config_mcp_servers.values()))
    delegate_upstream.get(origin + "/metadata").respond(
        200, json={"resource": server.url, "authorization_servers": [origin + "/first", origin + "/second"]}
    )
    delegate_upstream.get(discovery + "/first").respond(200, json={"authorization_endpoint": authorization})
    usable_url: Final = (
        origin + "/first/.well-known/openid-configuration" if usable_issuer == "first" else discovery + "/second"
    )
    delegate_upstream.get(usable_url).respond(
        200,
        json={"issuer": issuer, "authorization_endpoint": authorization, "token_endpoint": issuer + "/token"},
    )
    if failure == "malformed":
        delegate_upstream.get(origin + "/.well-known/openid-configuration/first").respond(
            200, json={"authorization_endpoint": "https://[invalid]/authorize", "token_endpoint": origin + "/bad-token"}
        )
    loop: Final = asyncio.get_running_loop()
    clock: Final = count(loop.time(), 0.01)
    monkeypatch.setattr(loop, "time", clock.__next__)
    monkeypatch.setattr(mcp_server_manager, "MCP_METADATA_TIMEOUT", 10.0)

    async def slow_missing(request: httpx.Request) -> httpx.Response:
        if failure == "slow":
            await asyncio.sleep(12 if usable_issuer == "first" else 2)
        return httpx.Response(404)

    delegate_upstream.get().mock(side_effect=slow_missing)
    resolution: Final = asyncio.create_task(
        manager.ensure_oauth_metadata_discovered(server, needed_endpoint=lambda current: current.effective_token_url)
    )
    for _ in range(1200):
        if resolution.done():
            break
        await asyncio.sleep(0)
    assert resolution.done()
    resolved: Final = resolution.result()
    assert (resolved.effective_authorization_url, resolved.effective_token_url) == (
        authorization,
        issuer + "/token",
    )


@pytest.mark.usefixtures("inline_endpoint_validation")
@pytest.mark.asyncio
@pytest.mark.parametrize(("issuer_count", "resource_delay"), [(1, 9.64), (2, 9.64), (2, 9.95)])
async def test_dashboard_issuer_discovery_has_its_own_budget_after_slow_resource_metadata(
    config_only_mcp_manager_factory,
    delegate_upstream,
    monkeypatch: pytest.MonkeyPatch,
    issuer_count: int,
    resource_delay: float,
):
    from litellm.proxy.mcp_server import mcp_server_manager

    origin: Final = "https://tools.example.com"
    issuer: Final = origin + "/first"
    issuer_document: Final = origin + "/.well-known/oauth-authorization-server/first"
    metadata_url: Final = origin + "/metadata"
    manager: Final = config_only_mcp_manager_factory()
    await manager.load_servers_from_config(
        {
            "docs": {
                "url": origin + "/mcp",
                "auth_type": "oauth_delegate",
                "transport": "http",
                "client_id": "docs",
                "upstream_resource_metadata_url": metadata_url,
            }
        }
    )
    server: Final = next(iter(manager.config_mcp_servers.values()))

    async def resource_metadata(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(resource_delay)
        return httpx.Response(
            200, json={"resource": server.url, "authorization_servers": (issuer, origin + "/second")[:issuer_count]}
        )

    async def issuer_metadata(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.3)
        return httpx.Response(
            200,
            json={
                "issuer": issuer,
                "authorization_endpoint": issuer + "/authorize",
                "token_endpoint": issuer + "/token",
            },
        )

    delegate_upstream.get(metadata_url).mock(side_effect=resource_metadata)
    delegate_upstream.get(issuer_document).mock(side_effect=issuer_metadata)
    delegate_upstream.get().respond(404)
    loop: Final = asyncio.get_running_loop()
    clock: Final = count(loop.time(), 0.001)
    monkeypatch.setattr(loop, "time", clock.__next__)
    monkeypatch.setattr(mcp_server_manager, "MCP_METADATA_TIMEOUT", 10.0)

    resolution: Final = asyncio.create_task(
        manager.ensure_oauth_metadata_discovered(server, needed_endpoint=lambda current: current.effective_token_url)
    )
    for _ in range(12000):
        if resolution.done():
            break
        await asyncio.sleep(0)
    assert resolution.done()
    resolved: Final = resolution.result()
    assert (resolved.effective_authorization_url, resolved.effective_token_url) == (
        issuer + "/authorize",
        issuer + "/token",
    )
    assert tuple(str(call.request.url) for call in delegate_upstream.calls) == (metadata_url, issuer_document)


@pytest.mark.asyncio
async def test_default_discovery_preserves_warm_successes_when_cache_is_full(delegate_upstream):
    server: Final = MCPServer(
        server_id="other",
        name="other",
        server_name="other",
        url="https://upstream.example.com",
        transport=MCPTransport.http,
        auth_type=MCPAuth.oauth_delegate,
    )
    for i in range(discoverable_endpoints._OAUTH_METADATA_CACHE_MAX_SIZE):
        _OAUTH_METADATA_CACHE[(str(i), "warm")] = (400, {"resource": "https://upstream.example.com"})
    delegate_upstream.get("https://upstream.example.com/.well-known/oauth-protected-resource").respond(404)
    with patch.object(discoverable_endpoints, "time") as clock:
        clock.time.return_value = 100
        assert await discoverable_endpoints.fetch_upstream_oauth_protected_resource(server) is None
    assert len(_OAUTH_METADATA_CACHE) == discoverable_endpoints._OAUTH_METADATA_CACHE_MAX_SIZE
    assert all(payload is not None for _, payload in _OAUTH_METADATA_CACHE.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("on_startup", [True, False])
@pytest.mark.parametrize("available", [True, False, "malformed"])
async def test_explicit_metadata_preserves_pinned_issuer_precedence(
    on_startup, available, config_only_mcp_manager_factory, delegate_upstream
):
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = config_only_mcp_manager_factory()
    manager._oauth_discovery_on_startup = on_startup
    url: Final = "https://upstream.example.com/mcp"
    issuer: Final = "https://identity.example.com/tenant"
    config: Final = {
        "url": url,
        "auth_type": "oauth_delegate",
        "transport": "http",
        "upstream_resource_metadata_url": url + "/metadata?client_id=docs",
        "issuer": issuer,
        "authorization_url": url + "/authorize",
        "token_url": url + "/token",
        "registration_url": url + "/register",
    }
    resource: Final = delegate_upstream.get(config["upstream_resource_metadata_url"])
    resource.respond(
        200 if available else 503,
        json={"resource": url, "authorization_servers": "invalid" if available == "malformed" else [url]},
    )
    identity: Final = delegate_upstream.get(host="identity.example.com").respond(503)
    await manager.load_servers_from_config({"docs": config})
    server: Final = next(iter(manager.config_mcp_servers.values()))
    assert not delegate_upstream.calls
    assert server.issuer_is_anchored
    assert server.effective_authorization_url is None
    assert server.effective_registration_url is None
    assert server.effective_token_url is None
    assert await manager._discover_oauth_metadata_for_server(server) is None
    assert identity.called

    identity.respond(
        200,
        json={
            "issuer": issuer,
            "authorization_endpoint": issuer + "/authorize",
            "token_endpoint": issuer + "/token",
            "scopes_supported": ["profile", "email"],
        },
    )
    resolved: Final = await manager._discover_oauth_metadata_for_server(server)
    assert resolved is not None
    assert resolved.authorization_url == issuer + "/authorize"
    assert resolved.scopes is None

    async def fetch_scopes(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        return httpx.Response(200, json={"resource": url, "authorization_servers": [url], "scopes_supported": ["read"]})

    resource.mock(side_effect=fetch_scopes)
    _OAUTH_METADATA_CACHE.clear()
    with_scopes: Final = await manager._discover_oauth_metadata_for_server(server)
    assert with_scopes is not None
    assert list(with_scopes.scopes) == ["read"]
    _OAUTH_METADATA_CACHE.clear()
    with patch.object(mcp_server_manager, "MCP_METADATA_TIMEOUT", 0):
        timed_out: Final = await manager._discover_oauth_metadata_for_server(server)
    assert timed_out == resolved


@pytest.mark.asyncio
@pytest.mark.parametrize(("malformed", "minimal_issuer"), [(False, False), (True, False), (False, True)])
async def test_delegate_dashboard_retries_default_metadata_at_first_cooldown(
    config_only_mcp_manager_factory, malformed, minimal_issuer
):
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.proxy.mcp_server import mcp_server_manager

    manager: Final = config_only_mcp_manager_factory()
    origin: Final = "https://upstream.example.com"
    config: Final = {
        "url": origin + "/mcp",
        "auth_type": "oauth_delegate",
        "transport": "http",
        "upstream_resource_metadata_url": origin + "/metadata?client_id=docs",
    }
    requests: Final[list[str]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if len(requests) == 1:
            if malformed:
                return httpx.Response(200, json={"resource": origin + "/mcp", "authorization_servers": "invalid"})
            return httpx.Response(503)
        if request.url.path == "/metadata":
            return httpx.Response(200, json={"resource": origin + "/mcp", "authorization_servers": [origin]})
        if minimal_issuer:
            return httpx.Response(
                200, json={"authorization_endpoint": origin + "/authorize", "token_endpoint": origin + "/token"}
            )
        return httpx.Response(
            200,
            json={
                "issuer": origin,
                "authorization_endpoint": origin + "/authorize",
                "token_endpoint": origin + "/token",
                "registration_endpoint": origin + "/register",
                "response_types_supported": ["code"],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as http_client:
        client: Final = AsyncHTTPHandler(client=http_client)
        with (
            patch.object(discoverable_endpoints, "get_async_httpx_client", return_value=client),
            patch.object(mcp_server_manager, "get_async_httpx_client", return_value=client),
            patch.object(discoverable_endpoints, "time") as clock,
            patch.object(mcp_server_manager, "_oauth_discovery_now", return_value=100) as now,
        ):
            clock.time.return_value = 100
            await manager.load_servers_from_config({"docs": config})
            server: Final = next(iter(manager.config_mcp_servers.values()))
            endpoint: Final = discoverable_endpoints._register_flow_needed_endpoint
            failed: Final = await manager.ensure_oauth_metadata_discovered(server, needed_endpoint=endpoint)
            assert failed.effective_authorization_url is None
            assert requests == ["/metadata"]
            assert manager.oauth_discovery_slot(server.server_id).retry_not_before == 130
            now.return_value = clock.time.return_value = 130
            recovered: Final = await manager.ensure_oauth_metadata_discovered(server, needed_endpoint=endpoint)
            assert recovered.effective_authorization_url == origin + "/authorize"
            assert recovered.effective_token_url == origin + "/token"
            assert not recovered.needs_registration_discovery
            assert requests == ["/metadata", "/metadata", "/.well-known/oauth-authorization-server"]


UPSTREAM_MCP_URL: Final = "https://upstream.example.com/mcp"
UPSTREAM_CHALLENGE: Final = (
    'Bearer resource_metadata="https://upstream.example.com/.well-known/oauth-protected-resource"'
)


def _api_key_or_oauth_upstream(request: httpx.Request) -> httpx.Response:
    if request.headers.get("x-api-key") == "valid-upstream-key":
        return httpx.Response(200, headers={"mcp-session-id": "probe-session"}, json={"result": {}})
    if request.headers.get("x-api-key") == "key-without-access":
        return httpx.Response(403)
    return httpx.Response(401, headers={"www-authenticate": UPSTREAM_CHALLENGE})


async def _connect_to_true_passthrough_server(
    headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    server_fields: Mapping[str, object] = MappingProxyType({}),
) -> httpx.Response:
    from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

    from litellm.proxy.mcp_server import server as mcp_gateway
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    upstream: Final = MCPServer(
        server_id="tp-extra-headers",
        name="tp_extra_headers",
        server_name="tp_extra_headers",
        alias="tp_extra_headers",
        url=UPSTREAM_MCP_URL,
        transport=MCPTransport.http,
        auth_type=MCPAuth.true_passthrough,
        extra_headers=["X-API-KEY", "X-Trace-Id"],
        instructions="configured, so initialize needs no upstream session",
    ).model_copy(update=dict(server_fields))
    monkeypatch.setitem(global_mcp_server_manager.registry, upstream.server_id, upstream)
    monkeypatch.setattr(mcp_gateway, "_SESSION_MANAGERS_INITIALIZED", False)
    for name, stateless in (("session_manager_stateless", True), ("session_manager_stateful", False)):
        monkeypatch.setattr(mcp_gateway, name, StreamableHTTPSessionManager(mcp_gateway.server, stateless=stateless))
    initialize: Final = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "client", "version": "1"},
        },
    }
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mcp_gateway.app), base_url="http://gateway"
        ) as client:
            return await client.post(
                "/tp_extra_headers/mcp",
                json=initialize,
                headers=httpx.Headers({"Accept": "application/json, text/event-stream", **headers}, encoding="latin-1"),
            )
    finally:
        await mcp_gateway.shutdown_session_managers()


@pytest.mark.parametrize(
    ("headers", "status", "challenge", "keys_tested"),
    [
        ({"X-API-KEY": "valid-upstream-key"}, 200, None, ["valid-upstream-key"]),
        ({}, 401, UPSTREAM_CHALLENGE, [None]),
        ({"X-API-KEY": "revoked-upstream-key"}, 401, UPSTREAM_CHALLENGE, ["revoked-upstream-key", None]),
        ({"X-API-KEY": "key-without-access"}, 401, UPSTREAM_CHALLENGE, ["key-without-access", None]),
        ({"X-Trace-Id": "trace-1"}, 401, UPSTREAM_CHALLENGE, [None, None]),
        ({"X-Unlisted": "valid-upstream-key"}, 401, UPSTREAM_CHALLENGE, [None]),
        ({"X-Trace-Id": "caf\xe9"}, 401, UPSTREAM_CHALLENGE, [None]),
    ],
    ids=[
        "valid-key",
        "no-credential",
        "revoked-key",
        "key-without-access",
        "trace-id-only",
        "unlisted-header",
        "non-ascii-header",
    ],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_true_passthrough_connects_a_caller_whose_credential_is_a_listed_extra_header(
    headers: dict[str, str],
    status: int,
    challenge: str | None,
    keys_tested: list[str | None],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    tested: Final = respx_mock.post(UPSTREAM_MCP_URL).mock(side_effect=_api_key_or_oauth_upstream)
    respx_mock.delete(UPSTREAM_MCP_URL).respond(200)

    response: Final = await _connect_to_true_passthrough_server(headers, monkeypatch)

    assert (response.status_code, response.headers.get("www-authenticate")) == (status, challenge), response.text
    assert [sent.request.headers.get("x-api-key") for sent in tested.calls] == keys_tested


@pytest.mark.parametrize(
    "server_fields",
    [{}, {"extra_headers": ["X-Company-Token"]}],
    ids=["listed", "any-listed-name"],
)
@pytest.mark.asyncio
async def test_true_passthrough_sends_one_test_request_carrying_only_the_listed_headers(
    server_fields: dict[str, object], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    name: Final = "x-company-token" if server_fields else "x-api-key"
    sent: Final = respx_mock.post(UPSTREAM_MCP_URL).respond(200, json={"result": {}})

    response: Final = await _connect_to_true_passthrough_server(
        {name: "caller-value", "X-Unlisted": "kept-back"},
        monkeypatch,
        {"static_headers": {"X-Static": "admin-value"}, **server_fields},
    )

    assert response.status_code == 200, response.text
    assert [
        (
            probe.request.headers.get(name),
            probe.request.headers.get("x-unlisted"),
            probe.request.headers.get("x-static"),
        )
        for probe in sent.calls
    ] == [("caller-value", None, None)]
    assert [sent.request.method for sent in respx_mock.calls] == ["POST"]


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(200, json={"result": {}}),
        httpx.Response(401),
        httpx.Response(403),
        httpx.Response(429),
        httpx.Response(503),
        httpx.ReadTimeout,
        httpx.ConnectError,
    ],
    ids=["200", "401-without-a-challenge", "403", "429", "503", "timeout", "connection-error"],
)
@pytest.mark.asyncio
async def test_true_passthrough_connects_unless_the_upstream_challenges_the_test_request(
    answer: httpx.Response | type[httpx.TransportError],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    respx_mock.post(UPSTREAM_MCP_URL).mock(
        **({"return_value": answer} if isinstance(answer, httpx.Response) else {"side_effect": answer})
    )

    response: Final = await _connect_to_true_passthrough_server({"X-API-KEY": "valid-upstream-key"}, monkeypatch)

    assert response.status_code == 200, response.text


class _StreamHeldOpen(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        await asyncio.Event().wait()
        yield b""


@pytest.mark.asyncio
async def test_true_passthrough_does_not_wait_for_a_reply_stream_held_open(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    respx_mock.post(UPSTREAM_MCP_URL).respond(
        200, headers={"content-type": "text/event-stream"}, stream=_StreamHeldOpen()
    )

    response: Final = await asyncio.wait_for(
        _connect_to_true_passthrough_server({"X-API-KEY": "valid-upstream-key"}, monkeypatch), 30
    )

    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    ("location", "url_checks", "keys_seen_after_redirect", "status"),
    [
        ("https://upstream.example.com/v2/mcp", True, ["valid-upstream-key"], 200),
        ("https://upstream.example.com/v2/mcp", False, ["valid-upstream-key"], 200),
        ("https://elsewhere.example.net/mcp", True, [], 200),
        ("https://elsewhere.example.net/mcp", False, [None, None], 401),
    ],
    ids=["same-origin", "same-origin-checks-off", "other-origin-not-followed", "other-origin-checks-off-key-dropped"],
)
@pytest.mark.respx(assert_all_called=False)
@pytest.mark.asyncio
async def test_true_passthrough_probe_keeps_the_callers_key_on_the_server_origin(
    location: str,
    url_checks: bool,
    keys_seen_after_redirect: list[str | None],
    status: int,
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    monkeypatch.setattr("litellm.user_url_validation", url_checks)
    respx_mock.post(UPSTREAM_MCP_URL).respond(307, headers={"location": location})
    target: Final = respx_mock.post(location).mock(side_effect=_api_key_or_oauth_upstream)
    respx_mock.delete(location).respond(200)

    response: Final = await _connect_to_true_passthrough_server({"X-API-KEY": "valid-upstream-key"}, monkeypatch)

    assert [sent.request.headers.get("x-api-key") for sent in target.calls] == keys_seen_after_redirect
    assert response.status_code == status, response.text


@pytest.mark.parametrize(
    "close_outcome",
    [200, 307, 401, 405, httpx.ReadTimeout, ValueError("malformed session id")],
    ids=["200", "307-elsewhere", "401", "405", "timeout", "value-error"],
)
@pytest.mark.asyncio
async def test_true_passthrough_probe_closes_the_upstream_session_it_opened(
    close_outcome: int | type[Exception] | Exception, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    moved_url: Final = "https://upstream.example.com/v2/mcp"
    respx_mock.post(UPSTREAM_MCP_URL).respond(307, headers={"location": moved_url})
    respx_mock.post(moved_url).mock(side_effect=_api_key_or_oauth_upstream)
    closed: Final = respx_mock.delete(moved_url).mock(
        **(
            {"return_value": httpx.Response(close_outcome, headers={"location": "https://elsewhere.example.net/mcp"})}
            if isinstance(close_outcome, int)
            else {"side_effect": close_outcome}
        )
    )

    response: Final = await _connect_to_true_passthrough_server({"X-API-KEY": "valid-upstream-key"}, monkeypatch)

    assert response.status_code == 200, response.text
    assert [(sent.request.headers["mcp-session-id"], sent.request.headers["x-api-key"]) for sent in closed.calls] == [
        ("probe-session", "valid-upstream-key")
    ]
    assert closed.calls.last.request.extensions["timeout"]["read"] == 1.0


@pytest.mark.asyncio
async def test_true_passthrough_waits_at_most_a_second_for_the_session_to_close(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    respx_mock.post(UPSTREAM_MCP_URL).mock(side_effect=_api_key_or_oauth_upstream)
    respx_mock.delete(UPSTREAM_MCP_URL).respond(200, stream=_StreamHeldOpen())

    response: Final = await asyncio.wait_for(
        _connect_to_true_passthrough_server({"X-API-KEY": "valid-upstream-key"}, monkeypatch), 30
    )

    assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    "headers", [{}, {"X-API-KEY": "valid-upstream-key"}], ids=["no-caller-headers", "no-session-opened"]
)
@pytest.mark.asyncio
async def test_true_passthrough_closes_no_session_it_has_no_reason_to(
    headers: dict[str, str], respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    session: Final = {} if headers else {"mcp-session-id": "probe-session"}
    respx_mock.post(UPSTREAM_MCP_URL).respond(200, headers=session, json={"result": {}})

    response: Final = await _connect_to_true_passthrough_server(headers, monkeypatch)

    assert response.status_code == 200, response.text
    assert [sent.request.method for sent in respx_mock.calls] == ["POST"]


def _anonymous_or_api_key_upstream(request: httpx.Request) -> httpx.Response:
    if request.headers.get("x-api-key") in (None, "valid-upstream-key"):
        return httpx.Response(200, json={"result": {}})
    return httpx.Response(401, headers={"www-authenticate": UPSTREAM_CHALLENGE})


@pytest.mark.parametrize(
    ("static_headers", "status", "keys_sent"),
    [
        ({"X-API-KEY": "admin-key"}, 200, [None]),
        ({"x-api-key": "admin-key"}, 200, [None]),
        ({"X-Tenant": "acme"}, 200, ["placeholder-key", None]),
        (None, 200, ["placeholder-key", None]),
    ],
    ids=["static-header-replaces-it", "static-header-in-another-case", "other-static-header", "no-static-header"],
)
@pytest.mark.asyncio
async def test_true_passthrough_connects_a_caller_the_server_accepts_without_its_headers(
    static_headers: dict[str, str] | None,
    status: int,
    keys_sent: list[str | None],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    sent: Final = respx_mock.post(UPSTREAM_MCP_URL).mock(side_effect=_anonymous_or_api_key_upstream)

    response: Final = await _connect_to_true_passthrough_server(
        {"X-API-KEY": "placeholder-key"}, monkeypatch, {"static_headers": static_headers}
    )

    assert response.status_code == status, response.text
    assert [probe.request.headers.get("x-api-key") for probe in sent.calls] == keys_sent
