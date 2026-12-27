"""
OAuth2 client_credentials token cache for MCP servers.

Automatically fetches and refreshes access tokens for MCP servers configured
with ``client_id``, ``client_secret``, and ``token_url``.
"""

import asyncio
import hashlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

import httpx2 as httpx
from pydantic import TypeAdapter

from litellm._internal_context import with_service_target
from litellm._logging import verbose_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import (
    MCP_OAUTH2_TOKEN_CACHE_DEFAULT_TTL,
    MCP_OAUTH2_TOKEN_CACHE_MAX_SIZE,
    MCP_OAUTH2_TOKEN_CACHE_MIN_TTL,
    MCP_OAUTH2_TOKEN_EXPIRY_BUFFER_SECONDS,
    MCP_PER_USER_TOKEN_DEFAULT_TTL,
    MCP_PER_USER_TOKEN_EXPIRY_BUFFER_SECONDS,
    MCP_PER_USER_TOKEN_REDIS_KEY_PREFIX,
)
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_value_helper,
    encrypt_value_helper,
)
from litellm.proxy.mcp_server.oauth_utils import (
    build_upstream_oauth2_token_request,
    post_mcp_oauth_endpoint,
    resolve_upstream_resource,
    should_follow_mcp_oauth_redirects,
    validate_mcp_oauth_endpoint,
)
from litellm.proxy.mcp_server.outbound_credentials.oauth_token_store import OAuthToken
from litellm.proxy.mcp_server.outbound_credentials.token_cache_codec import OAuthTokenCacheCodec
from litellm.proxy.mcp_server.utils import MCP_OAUTH_TOKENS_TARGET
from litellm.types.llms.custom_http import httpxSpecialProvider

if TYPE_CHECKING:
    from litellm.types.mcp_server.mcp_server_manager import MCPServer

_DECODED_JSON: Final = TypeAdapter(object)
_CACHED_TOKEN: Final = TypeAdapter(object)


class MCPOAuth2TokenCache(InMemoryCache):
    """
    In-memory cache for OAuth2 client_credentials tokens, keyed by the identity of the token
    request rather than by server_id alone.

    A minted token is only reusable for the exact request that produced it. Keying on server_id
    alone served a token minted under the previous configuration whenever any of those inputs
    changed, so editing scopes, rotating the client secret, or setting ``upstream_resource``
    silently kept handing out a token carrying the old scopes or audience until it expired. The
    identity below covers every input ``_fetch_token`` puts on the wire, so a change to any of
    them misses the cache and mints afresh.

    Inherits from ``InMemoryCache`` for TTL-based storage and eviction.
    Adds a per-identity ``asyncio.Lock`` to prevent duplicate concurrent fetches.
    """

    def __init__(self) -> None:
        super().__init__(
            max_size_in_memory=MCP_OAUTH2_TOKEN_CACHE_MAX_SIZE,
            default_ttl=MCP_OAUTH2_TOKEN_CACHE_DEFAULT_TTL,
        )
        self._locks: dict[str, asyncio.Lock] = {}

    @staticmethod
    def _token_identity(server: "MCPServer") -> str:
        """Cache key for the token this server's config would mint, prefixed by server_id so a
        single server's entries stay greppable and invalidatable. The secret is hashed with the
        rest of the identity rather than stored in a key."""
        material: Final = "\x00".join(
            (
                server.effective_token_url or "",
                server.client_id or "",
                server.client_secret or "",
                " ".join(server.scopes or ()),
                resolve_upstream_resource(server) or "",
                server.token_endpoint_auth_method or "",
            )
        )
        return f"{server.server_id}:{hashlib.sha256(material.encode()).hexdigest()}"

    def _get_lock(self, identity: str) -> asyncio.Lock:
        return self._locks.setdefault(identity, asyncio.Lock())

    @staticmethod
    def _has_client_credentials_config(server: "MCPServer") -> bool:
        return bool(server.client_id and server.client_secret and server.effective_token_url)

    async def async_get_token(self, server: "MCPServer") -> str | None:
        """Return a valid access token, fetching or refreshing as needed.

        Returns ``None`` when the server lacks client credentials config.
        """
        if not server.has_client_credentials:
            return None
        if not self._has_client_credentials_config(server):
            return None

        identity: Final = self._token_identity(server)

        # Fast path — cached token is still valid
        cached = self.get_cache(identity)
        if cached is not None:
            return cached

        # Slow path — acquire per-identity lock then double-check
        async with self._get_lock(identity):
            cached = self.get_cache(identity)
            if cached is not None:
                return cached

            token, ttl = await self._fetch_token(server)
            self.set_cache(identity, token, ttl=ttl)
            return token

    async def _fetch_token(self, server: "MCPServer") -> tuple[str, int]:
        """POST to ``effective_token_url`` with ``grant_type=client_credentials``.

        Returns ``(access_token, ttl_seconds)`` where ttl accounts for the
        expiry buffer so the cache entry expires before the real token does.
        """
        client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.MCP)

        token_url: Final = server.effective_token_url
        if not server.client_id or not server.client_secret or not token_url:
            raise ValueError(
                f"MCP server '{server.server_id}' missing required OAuth2 fields: "
                f"client_id={bool(server.client_id)}, "
                f"client_secret={bool(server.client_secret)}, "
                f"token_url={bool(token_url)}"
            )

        token_request: Final = build_upstream_oauth2_token_request(
            server,
            auth_method=server.token_endpoint_auth_method,
            client_id=server.client_id,
            client_secret=server.client_secret,
        )
        data: Final[dict[str, str]] = {
            "grant_type": "client_credentials",
            **token_request.body,
        }
        if server.scopes:
            data["scope"] = " ".join(server.scopes)

        verbose_logger.debug(
            "Fetching OAuth2 client_credentials token for MCP server %s",
            server.server_id,
        )

        pinned_ips: Final = await validate_mcp_oauth_endpoint(token_url, server, "token")

        try:
            response: Final = await post_mcp_oauth_endpoint(
                client,
                token_url,
                pinned_ips=pinned_ips,
                data=data,
                headers=token_request.headers or None,
                follow_redirects=should_follow_mcp_oauth_redirects(),
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ValueError(
                f"OAuth2 token request for MCP server '{server.server_id}' "
                f"failed with status {exc.response.status_code}"
            ) from exc

        body: Final = _DECODED_JSON.validate_python(response.json())

        if not isinstance(body, dict):
            raise ValueError(
                f"OAuth2 token response for MCP server '{server.server_id}' "
                f"returned non-object JSON (got {type(body).__name__})"
            )

        access_token: Final = body.get("access_token")
        if not access_token:
            raise ValueError(f"OAuth2 token response for MCP server '{server.server_id}' missing 'access_token'")

        # Safely parse expires_in — providers may return null or non-numeric values
        raw_expires_in: Final = body.get("expires_in")
        try:
            expires_in = int(raw_expires_in) if raw_expires_in is not None else MCP_OAUTH2_TOKEN_CACHE_DEFAULT_TTL
        except (TypeError, ValueError):
            expires_in = MCP_OAUTH2_TOKEN_CACHE_DEFAULT_TTL

        ttl: Final = max(
            expires_in - MCP_OAUTH2_TOKEN_EXPIRY_BUFFER_SECONDS,
            MCP_OAUTH2_TOKEN_CACHE_MIN_TTL,
        )

        verbose_logger.info(
            "Fetched OAuth2 token for MCP server %s (expires in %ds)",
            server.server_id,
            expires_in,
        )
        return access_token, ttl

    def invalidate(self, server_id: str) -> None:
        """Remove every cached token for a server (e.g. after a 401).

        Entries are keyed by token identity, so one server can hold more than one entry across a
        config change; a 401 invalidates all of them rather than only the current configuration's.
        """
        prefix: Final = f"{server_id}:"
        for key in [k for k in self.cache_dict if isinstance(k, str) and k.startswith(prefix)]:
            self.delete_cache(key)


mcp_oauth2_token_cache: Final = MCPOAuth2TokenCache()


def compute_per_user_token_ttl(server: "MCPServer", expires_in: int | None) -> int:
    """Compute Redis TTL for a per-user token.

    Uses server.token_storage_ttl_seconds when configured, capped at the token's
    remaining lifetime (expires_in minus the expiry buffer) so a cached entry never
    outlives the token itself; otherwise derives TTL from expires_in minus the
    expiry buffer; falls back to the default TTL.
    """
    lifetime_bound: Final = expires_in - MCP_PER_USER_TOKEN_EXPIRY_BUFFER_SECONDS if expires_in is not None else None
    if server.token_storage_ttl_seconds is not None:
        if lifetime_bound is None:
            return max(server.token_storage_ttl_seconds, 1)
        return max(min(server.token_storage_ttl_seconds, lifetime_bound), 1)
    if lifetime_bound is not None:
        return max(lifetime_bound, 1)
    return MCP_PER_USER_TOKEN_DEFAULT_TTL


_compute_per_user_token_ttl: Final = compute_per_user_token_ttl


class MCPPerUserTokenCache:
    """Redis-backed cache for per-user OAuth2 access tokens.

    Uses the proxy's ``mcp_state_cache`` (DualCache with optional
    Redis backend).  Tokens are NaCl-encrypted with ``encrypt_value_helper``
    before storage so they are safe at rest in Redis.

    Redis key format: ``mcp:per_user_token:{user_id}:{server_id}``
    Redis value: ``encrypt_value_helper(access_token)`` — URL-safe base64
    """

    def _cache_key(self, user_id: str, server_id: str) -> str:
        return f"{MCP_PER_USER_TOKEN_REDIS_KEY_PREFIX}:{user_id}:{server_id}"

    def _codec(self) -> OAuthTokenCacheCodec:
        return OAuthTokenCacheCodec(
            encrypt_value_helper,
            lambda blob: decrypt_value_helper(blob, key="mcp_per_user_token", exception_type="debug"),
        )

    async def get(self, user_id: str, server_id: str) -> str | None:
        token: Final = await self.get_token(user_id, server_id)
        return token.access_token if token is not None else None

    @with_service_target(MCP_OAUTH_TOKENS_TARGET)
    async def get_token(self, user_id: str, server_id: str) -> OAuthToken | None:
        try:
            from litellm.proxy.proxy_server import mcp_state_cache  # noqa: PLC0415

            key: Final = self._cache_key(user_id, server_id)
            encrypted: Final = _CACHED_TOKEN.validate_python(await mcp_state_cache.async_get_cache(key))
            if not isinstance(encrypted, str):
                return None
            return self._codec().decode(encrypted)
        except Exception as exc:
            verbose_logger.debug(
                "MCPPerUserTokenCache.get failed for user=%s server=%s: %s",
                user_id,
                server_id,
                exc,
            )
            return None

    @with_service_target(MCP_OAUTH_TOKENS_TARGET)
    async def set(
        self,
        user_id: str,
        server_id: str,
        access_token: str,
        ttl: int,
        identity_binding_proof: str | None = None,
    ) -> None:
        """Store NaCl-encrypted access_token in Redis with the given TTL."""
        try:
            from litellm.proxy.proxy_server import mcp_state_cache  # noqa: PLC0415

            key: Final = self._cache_key(user_id, server_id)
            encrypted: Final = self._codec().encode(
                OAuthToken(access_token=access_token, identity_binding_proof=identity_binding_proof)
            )
            await mcp_state_cache.async_set_cache(key, encrypted, ttl=ttl)
            verbose_logger.debug(
                "MCPPerUserTokenCache.set: cached token for user=%s server=%s ttl=%ds",
                user_id,
                server_id,
                ttl,
            )
        except Exception as exc:
            verbose_logger.debug(
                "MCPPerUserTokenCache.set failed for user=%s server=%s: %s",
                user_id,
                server_id,
                exc,
            )

    async def delete(self, user_id: str, server_id: str) -> None:
        """Invalidate the cached token in Redis, here, and in every peer worker's in-memory layer."""
        try:
            from litellm.proxy.common_utils.cache_invalidation_pubsub import (  # noqa: PLC0415  # proxy import cycle
                evict_state_and_broadcast,
            )
            from litellm.proxy.proxy_server import mcp_state_cache  # noqa: PLC0415

            key: Final = self._cache_key(user_id, server_id)
            await evict_state_and_broadcast((key,), mcp_state_cache)
        except Exception as exc:
            verbose_logger.debug(
                "MCPPerUserTokenCache.delete failed for user=%s server=%s: %s",
                user_id,
                server_id,
                exc,
            )


mcp_per_user_token_cache: Final = MCPPerUserTokenCache()


async def resolve_mcp_auth(
    server: "MCPServer",
    mcp_auth_header: str | dict[str, str] | None = None,
) -> str | dict[str, str] | None:
    """Resolve the auth value for an MCP server.

    Priority:
    1. ``mcp_auth_header`` — per-request/per-user override
    2. OAuth2 client_credentials token — auto-fetched and cached
    3. ``server.authentication_token`` — static token from config/DB

    ``resolved_token_header`` answers, for the same two inputs, which header the value belongs in.
    """
    if mcp_auth_header:
        return mcp_auth_header
    if server.has_client_credentials:
        return await mcp_oauth2_token_cache.async_get_token(server)
    return server.authentication_token


def resolved_token_header(
    server: "MCPServer",
    mcp_auth_header: str | Mapping[str, str] | None = None,
) -> str | None:
    """Which upstream header the value ``resolve_mcp_auth`` just returned belongs in.

    ``None`` means keep the auth_type default. A caller-supplied ``mcp_auth_header`` is the caller's
    own credential aimed at the slot the upstream normally uses, so it never moves; only the values
    the gateway resolved from its own config (the minted M2M token, the static token) follow
    ``upstream_token_header``. Same inputs and same branch order as ``resolve_mcp_auth``, so the two
    cannot disagree about which case they are in.
    """
    return None if mcp_auth_header else server.upstream_token_header
