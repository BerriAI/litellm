import asyncio
import base64
import functools
import hashlib
import hmac
import html as _html
import itertools
import json
import secrets
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Literal,
    Optional,
    Protocol,
    SupportsIndex,
    SupportsInt,
    overload,
    runtime_checkable,
)
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import httpx
from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from mcp.client.auth.utils import get_client_metadata_scopes, union_scopes
from mcp.shared.auth import OAuthMetadata, ProtectedResourceMetadata
from pydantic import ConfigDict, Field, SecretStr, TypeAdapter, ValidationError
from typing_extensions import Buffer

from litellm._logging import verbose_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import MCP_METADATA_TIMEOUT
from litellm.litellm_core_utils.core_helpers import SupportsGet, require_get, unpackable_mapping
from litellm.litellm_core_utils.url_utils import SSRFError, async_get_configured_url
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.proxy.auth.ip_address_utils import IPAddressUtils
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    decrypt_value_helper,
    encrypt_value_helper,
    get_salt_key,
)
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)
from litellm.proxy.mcp_server.auth.token_endpoint_auth import (
    TokenEndpointAuthConfigError,
    normalize_token_endpoint_auth_method,
)
from litellm.proxy.mcp_server.bridge_token_flow import (  # noqa: F401  # legacy module exports
    _bridge_mint_error_response,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _BridgeMintReady,
    _BridgeRefreshReady,
    _extract_user_id_from_request,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _finish_bridge_mint,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _prepare_bridge_mint,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _prepare_bridge_refresh,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _reload_active_user_by_id,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    authorize_oauth_credential_request,
    bridge_mint_error_response,
    can_store_oauth_credential,
    extract_user_id_from_request,
    finish_bridge_mint,
    oauth_authorization_uses_gateway_credential,
    prepare_bridge_mint,
    prepare_bridge_refresh,
    reload_active_user_by_id,
)
from litellm.proxy.mcp_server.catalog import public_catalog_operation
from litellm.proxy.mcp_server.faults import (
    CallerRejected,
    CredentialSource,
    UpstreamProtocolFault,
    classify_upstream_dcr_rejection,
    classify_upstream_token_rejection,
    dcr_fault_detail,
    render_token_fault,
)
from litellm.proxy.mcp_server.gateway_dcr_flow import (
    JWT_BEARER_GRANT_TYPE,
    VendorCredentialState,
    aggregate_authorize,
    aggregate_token,
    complete_connect_flow,
    describe_connect_flow,
    introspect_gateway_token,
    is_gateway_dcr_client_id,
    is_proxy_api_resource,
    native_client_auth_contract,
    native_client_authorize,
    register_aggregate_client,
    relative_request_url,
    revoke_refresh_token,
    supported_grant_types,
)
from litellm.proxy.mcp_server.id_jag_grant import (
    basic_client_id,
    jwt_bearer_available,
    redeem_id_jag_assertion,
)
from litellm.proxy.mcp_server.idp_token_exchange import (
    exchange_idp_subject_token,
    token_exchange_available,
)
from litellm.proxy.mcp_server.mcp_catalog import missing_client_detail
from litellm.proxy.mcp_server.oauth_identity_binding import (
    RefreshOwnershipProven,
    RefreshTokenPresented,
    enforce_oauth_identity_binding,
)
from litellm.proxy.mcp_server.oauth_utils import (
    CIMD_METADATA_PATH,
    TOKEN_NO_CACHE_HEADERS,
    asks_for_wildcard,
    build_upstream_authorize_url,
    build_upstream_oauth2_token_request,
    configured_proxy_base_url,
    get_cimd_client_id,
    get_cimd_document_url,
    get_request_base_url,
    needs_cimd_discovery,
    oauth_client_registration_matches,
    post_mcp_oauth_endpoint,
    resolve_upstream_resource,
    should_follow_mcp_oauth_redirects,
    validate_mcp_oauth_endpoint,
    validate_trusted_redirect_uri,
    well_known_root_suffix,
)
from litellm.proxy.mcp_server.proxy_api_credentials import (
    lookup_consent_teams,
    lookup_consent_teams_from_database,
    mint_proxy_credential,
)
from litellm.secret_managers.main import get_secret_bool
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.mcp import MCPAuth, MCPCredentials
from litellm.types.mcp_server.mcp_server_manager import MCPServer, MCPTokenEndpointAuthMethod

if TYPE_CHECKING:
    from litellm.proxy._types import LiteLLM_MCPServerTable, UserAPIKeyAuth
    from litellm.proxy.mcp_server.db import OAuthCredentialPayload

# TTL cache for upstream OAuth metadata fetched from pass-through MCP servers.
# Keeps us from hammering the upstream IdP on each discovery request.
# Keyed by (server_id, resource_url) → (expires_at_epoch, payload).
# A payload of ``None`` is a negative-result entry that prevents repeated
# upstream fetches when the IdP consistently has no metadata to serve.
_OAUTH_METADATA_CACHE: Final[dict[tuple[str, str], tuple[float, dict[str, object] | None]]] = {}
_OAUTH_METADATA_CACHE_TTL_SECONDS: Final = 300
_OAUTH_METADATA_NEGATIVE_CACHE_TTL_SECONDS: Final = 60
_CONFIGURED_METADATA_FAILURE_TTL_SECONDS: Final = 30
_OAUTH_METADATA_CACHE_MAX_SIZE: Final = 128
# Per-(server_id, resource_url) async locks so concurrent discovery requests
# coalesce onto a single upstream fetch instead of issuing N parallel calls.
_OAUTH_METADATA_FETCH_LOCKS: Final[dict[tuple[str, str], asyncio.Lock]] = {}
# Callers inside ``_oauth_metadata_fetch_slot`` per cache key, lock waiters included. ``Lock.locked()``
# reads False between one holder's release and the next waiter's wake-up, so it cannot tell an
# idle lock from one being handed off.
_OAUTH_METADATA_FETCHERS: Final[dict[tuple[str, str], int]] = {}
# Per-server_id generation, bumped on invalidation so a fetch that started before the server
# definition changed cannot repopulate the cache with the stale reply. Only servers with a fetch
# in flight carry an entry; the rest are pruned with the cache.
_OAUTH_METADATA_GENERATIONS: Final[dict[str, int]] = {}

router: Final = APIRouter(
    tags=["mcp"],
)


def _prune_oauth_metadata_cache(now: float | None = None, *, keep: tuple[str, str] | None = None) -> None:
    now = now if now is not None else time.time()
    expired_cache_keys: Final = [
        cache_key for cache_key, (expires_at, _payload) in _OAUTH_METADATA_CACHE.items() if expires_at <= now
    ]
    for cache_key in expired_cache_keys:
        _OAUTH_METADATA_CACHE.pop(cache_key, None)

    if len(_OAUTH_METADATA_CACHE) > _OAUTH_METADATA_CACHE_MAX_SIZE:
        overflow: Final = len(_OAUTH_METADATA_CACHE) - _OAUTH_METADATA_CACHE_MAX_SIZE
        cache_keys_by_expiry: Final = sorted(
            _OAUTH_METADATA_CACHE,
            key=lambda cache_key: (cache_key == keep, _OAUTH_METADATA_CACHE[cache_key][0]),
        )
        for cache_key in cache_keys_by_expiry[:overflow]:
            _OAUTH_METADATA_CACHE.pop(cache_key, None)

    # Drop locks whose cache entry has been evicted and that nobody holds or
    # waits on; the rest stay so in-flight callers continue to coalesce.
    for cache_key in list(_OAUTH_METADATA_FETCH_LOCKS):
        if cache_key in _OAUTH_METADATA_CACHE or not _oauth_metadata_lock_idle(cache_key):
            continue
        _OAUTH_METADATA_FETCH_LOCKS.pop(cache_key, None)

    for server_id in [sid for sid in _OAUTH_METADATA_GENERATIONS if not _oauth_metadata_fetch_in_flight(sid)]:
        _OAUTH_METADATA_GENERATIONS.pop(server_id, None)


def _oauth_metadata_fetch_in_flight(server_id: str) -> bool:
    return any(cache_key[0] == server_id for cache_key in _OAUTH_METADATA_FETCHERS)


def _oauth_metadata_lock_idle(cache_key: tuple[str, str]) -> bool:
    if cache_key in _OAUTH_METADATA_FETCHERS:
        return False
    lock: Final = _OAUTH_METADATA_FETCH_LOCKS.get(cache_key)
    return lock is None or not lock.locked()


@asynccontextmanager
async def _oauth_metadata_fetch_slot(cache_key: tuple[str, str]) -> AsyncIterator[None]:
    _OAUTH_METADATA_FETCHERS[cache_key] = _OAUTH_METADATA_FETCHERS.get(cache_key, 0) + 1
    try:
        async with _OAUTH_METADATA_FETCH_LOCKS.setdefault(cache_key, asyncio.Lock()):
            yield
    finally:
        remaining: Final = _OAUTH_METADATA_FETCHERS.get(cache_key, 0) - 1
        if remaining > 0:
            _OAUTH_METADATA_FETCHERS[cache_key] = remaining
        else:
            _OAUTH_METADATA_FETCHERS.pop(cache_key, None)


def invalidate_oauth_metadata_cache(server_id: str) -> None:
    """Drop cached upstream IdP metadata for a server whose definition changed."""
    if _oauth_metadata_fetch_in_flight(server_id):
        _OAUTH_METADATA_GENERATIONS[server_id] = _OAUTH_METADATA_GENERATIONS.get(server_id, 0) + 1
    else:
        _OAUTH_METADATA_GENERATIONS.pop(server_id, None)
    for cache_key in [key for key in _OAUTH_METADATA_CACHE if key[0] == server_id]:
        del _OAUTH_METADATA_CACHE[cache_key]
    for cache_key in [key for key in _OAUTH_METADATA_FETCH_LOCKS if key[0] == server_id]:
        if not _oauth_metadata_lock_idle(cache_key):
            continue
        _OAUTH_METADATA_FETCH_LOCKS.pop(cache_key, None)


def encode_state_with_base_url(
    base_url: str,
    original_state: str,
    code_challenge: str | None = None,
    code_challenge_method: str | None = None,
    client_redirect_uri: str | None = None,
    litellm_user_id: str | None = None,
    mcp_server_id: str | None = None,
    dcr_client_id: str | None = None,
    dcr_client_secret: str | None = None,
    dcr_token_endpoint_auth_method: MCPTokenEndpointAuthMethod | None = None,
    expected_issuer: str | None = None,
    authorization_response_iss_parameter_supported: bool = False,
    oauth_nonce: str | None = None,
    managed_scope: str | None = None,
    scope_user_id: str | None = None,
) -> str:
    """
    Encode the base_url, original state, and PKCE parameters using encryption.

    Args:
        base_url: The base URL to encode
        original_state: The original state parameter
        code_challenge: PKCE code challenge from client
        code_challenge_method: PKCE code challenge method from client
        client_redirect_uri: Original redirect_uri from client
        litellm_user_id: The authenticated user captured for bridge or identity-bound per-user OAuth;
            the callback seals this credential owner into the authorization code
        mcp_server_id: The server the flow targets, sealed alongside litellm_user_id (bridge) or
            dcr_client_id (ephemeral mint) so the gateway code cannot be replayed against another
            server
        dcr_client_id: The ephemeral DCR client the gateway minted at authorize for a
            client-forwarded-token server with no caller-supplied client; the callback seals it
            into the forwarded authorization code so the token exchange can authenticate with it
            while the gateway stores nothing
        dcr_client_secret: The minted client's secret, when the upstream issued one
        dcr_token_endpoint_auth_method: The token-endpoint auth method the upstream's registration
            response granted the minted client, sealed alongside the credentials so the exchange
            authenticates the way the upstream expects instead of falling back to the server row's
            configured method
        expected_issuer: Issuer identifier of the authorization server this flow is being sent to,
            sealed so /callback can hold the RFC 9207 ``iss`` of the response against it

    Returns:
        An encrypted string that encodes all values
    """
    state_data: Final = {
        "oauth_nonce": oauth_nonce,
        **({"managed_scope": managed_scope, "scope_user_id": scope_user_id} if managed_scope is not None else {}),
        "base_url": base_url,
        "original_state": original_state,
        "code_challenge": code_challenge,
        "code_challenge_method": code_challenge_method,
        "client_redirect_uri": client_redirect_uri,
        "litellm_user_id": litellm_user_id,
        "mcp_server_id": mcp_server_id,
        "dcr_client_id": dcr_client_id,
        "dcr_client_secret": dcr_client_secret,
        "dcr_token_endpoint_auth_method": dcr_token_endpoint_auth_method,
        "expected_issuer": expected_issuer,
        "authorization_response_iss_parameter_supported": authorization_response_iss_parameter_supported,
    }
    state_json: Final = json.dumps(state_data, sort_keys=True)
    encrypted_state: Final = encrypt_value_helper(state_json)
    return encrypted_state


def decode_state_hash(encrypted_state: str) -> dict:
    """
    Decode an encrypted state to retrieve all OAuth session data.

    Args:
        encrypted_state: The encrypted string to decode

    Returns:
        A dict containing base_url, original_state, and optional PKCE parameters

    Raises:
        Exception: If decryption fails or data is malformed
    """
    decrypted_json: Final = decrypt_value_helper(encrypted_state, "oauth_state")
    if decrypted_json is None:
        raise ValueError("Failed to decrypt state parameter")

    state_data: Final = _DECODED_STATE.validate_python(json.loads(decrypted_json))
    return state_data


_MANAGED_AUTH_CODE_PREFIX: Final = "llm_scope_"
_REFRESH_SCOPE: Final = "offline_access"
_DECODED_JSON: Final = TypeAdapter(object)
_DECODED_STATE: Final = TypeAdapter(dict[str, object], config=ConfigDict(strict=True))


class _ManagedAuthorizationCode(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    upstream_code: str = Field(min_length=1)
    mcp_server_id: str = Field(min_length=1)
    issuer: str | None = None
    requested_scope: str | None
    scope_user_id: str | None = None


_BRIDGE_AUTH_CODE_PREFIX: Final = "llm_bcode_"


class _BridgeAuthorizationCode(LiteLLMBaseModel):
    """Authenticated caller and upstream code sealed for bridge or identity-bound per-user OAuth."""

    model_config = ConfigDict(frozen=True)
    oauth_nonce: str | None = None
    requested_scope: str | None = None
    expected_issuer: str | None = None
    upstream_code: str = Field(min_length=1)
    litellm_user_id: str = Field(min_length=1)
    mcp_server_id: str = Field(min_length=1)


def is_bridge_authorization_code(code: str) -> bool:
    """Cheap prefix check that ``code`` is a gateway-sealed bridge authorization code rather than a
    raw upstream code, so the token endpoint can route without decrypting."""
    return code.startswith(_BRIDGE_AUTH_CODE_PREFIX)


def seal_bridge_authorization_code(
    upstream_code: str,
    litellm_user_id: str,
    mcp_server_id: str,
    oauth_nonce: str | None = None,
    requested_scope: str | None = None,
    expected_issuer: str | None = None,
) -> str:
    """Seal the upstream authorization code and the SSO-captured litellm user into a gateway
    authorization code. The DCR client only echoes this opaque value back at the token endpoint; the
    gateway decrypts it there to recover the user (to bind the envelope) and the upstream code (to
    exchange with the upstream), so a litellm identity captured in the browser at authorize survives
    to the back-channel token call with nothing stored server-side. Encrypted with the repo's
    authenticated symmetric helper (the same family the OAuth state uses), so the client can neither
    read nor forge it."""
    payload: Final = json.dumps(
        {
            "upstream_code": upstream_code,
            "litellm_user_id": litellm_user_id,
            "mcp_server_id": mcp_server_id,
            "oauth_nonce": oauth_nonce,
            "requested_scope": requested_scope,
            "expected_issuer": expected_issuer,
        },
        sort_keys=True,
    )
    return _BRIDGE_AUTH_CODE_PREFIX + encrypt_value_helper(payload)


def open_bridge_authorization_code(code: str) -> _BridgeAuthorizationCode | None:
    """Recover the sealed identity and upstream code, or ``None`` when ``code`` is not a gateway
    bridge code or does not decrypt / validate. Total over hostile input: a raw upstream code (the
    scripted two-header path) returns ``None`` and the caller falls through to the existing
    behavior."""
    if not is_bridge_authorization_code(code):
        return None
    decrypted: Final = decrypt_value_helper(
        code[len(_BRIDGE_AUTH_CODE_PREFIX) :], "bridge_authorization_code", return_original_value=False
    )
    if not isinstance(decrypted, str):
        return None
    try:
        return _BridgeAuthorizationCode.model_validate_json(decrypted)
    except ValidationError:
        return None


_PASSTHROUGH_AUTH_CODE_PREFIX: Final = "llm_ptcode_"


class PassthroughAuthorizationCode(LiteLLMBaseModel):
    """The ephemeral DCR client and upstream code the gateway seals into the authorization code it
    forwards for a client-forwarded-token server (``true_passthrough`` / ``oauth_delegate``) whose
    authorize fell through to gateway-side registration. These modes forbid the gateway from storing
    an OAuth client identity, so the minted client survives only inside this sealed value: the
    client echoes it back at the token endpoint, where the gateway recovers the client to
    authenticate the upstream exchange. ``mcp_server_id`` binds the code to the server it was minted
    for so it cannot be spent at another server's token endpoint."""

    model_config = ConfigDict(frozen=True)
    upstream_code: str = Field(min_length=1)
    client_id: str = Field(min_length=1)
    client_secret: str | None = None
    token_endpoint_auth_method: MCPTokenEndpointAuthMethod | None = None
    mcp_server_id: str = Field(min_length=1)


def seal_passthrough_authorization_code(
    upstream_code: str,
    client_id: str,
    client_secret: str | None,
    mcp_server_id: str,
    token_endpoint_auth_method: MCPTokenEndpointAuthMethod | None = None,
) -> str:
    """Seal the upstream authorization code together with the ephemeral DCR client that authorized
    it. Encrypted with the same authenticated symmetric helper as the OAuth state and bridge codes,
    so the client can neither read the (possibly confidential) client credentials nor forge a
    code."""
    payload: Final = json.dumps(
        {
            "upstream_code": upstream_code,
            "client_id": client_id,
            "client_secret": client_secret,
            "token_endpoint_auth_method": token_endpoint_auth_method,
            "mcp_server_id": mcp_server_id,
        },
        sort_keys=True,
    )
    return _PASSTHROUGH_AUTH_CODE_PREFIX + encrypt_value_helper(payload)


def open_passthrough_authorization_code(code: str) -> PassthroughAuthorizationCode | None:
    """Recover the sealed ephemeral client and upstream code, or ``None`` when ``code`` is not a
    gateway passthrough code or does not decrypt / validate, so a raw upstream code falls through to
    the existing caller-supplied-client behavior."""
    if not code.startswith(_PASSTHROUGH_AUTH_CODE_PREFIX):
        return None
    decrypted: Final = decrypt_value_helper(
        code[len(_PASSTHROUGH_AUTH_CODE_PREFIX) :], "passthrough_authorization_code", return_original_value=False
    )
    if not isinstance(decrypted, str):
        return None
    try:
        return PassthroughAuthorizationCode.model_validate_json(decrypted)
    except ValidationError:
        return None


def redeem_passthrough_authorization_code(
    code: str | None, mcp_server: MCPServer, code_verifier: str | None
) -> PassthroughAuthorizationCode | None:
    """The single redemption gate for sealed passthrough codes: a raw or foreign code returns
    ``None`` so the caller keeps its existing behavior, while a genuine sealed code must be spent
    at the server it was minted for and must carry the PKCE verifier of the S256 flow that minted
    it (the mint refuses downgraded flows, so a verifier-less redemption is an interception
    attempt, not a legitimate client)."""
    if not code:
        return None
    sealed: Final = open_passthrough_authorization_code(code)
    if sealed is None:
        return None
    if sealed.mcp_server_id != mcp_server.server_id:
        raise HTTPException(
            status_code=400,
            detail="Authorization code was issued for a different MCP server",
        )
    if not code_verifier:
        raise HTTPException(
            status_code=400,
            detail="code_verifier is required to redeem this authorization code",
        )
    return sealed


async def _session_cookie_user_id(request: Request) -> str | None:
    """The signed-in litellm user for a browser request, or ``None``. Thin wrapper so the
    aggregate DCR flow's verbs receive the identity as a plain value instead of parsing
    cookies themselves."""
    from litellm.proxy.mcp_server.byok_oauth_endpoints import (  # noqa: PLC0415  # circular import at module load
        get_authenticated_browser_user_id,
    )

    return await get_authenticated_browser_user_id(request)


async def _connected_moyai_url() -> str | None:
    """The Moyai deployment a proxy admin connected: the one hosted origin a proxy-API grant may redirect to.
    Read from the primary database on every call, so a disconnect ends sign-ins on every worker at once."""
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # circular import at module load
    from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import (  # noqa: PLC0415  # circular import at module load
        ui_setting_from_primary,
    )

    moyai_url: Final = None if prisma_client is None else await ui_setting_from_primary(prisma_client, "moyai_url")
    return moyai_url if isinstance(moyai_url, str) and moyai_url else None


def _redirect_to_litellm_login(request: Request) -> RedirectResponse:
    """Send an unauthenticated browser through litellm login before the interactive bridge authorize
    can capture its identity. The bridge oauth_delegate flow seals the SSO user into the gateway code,
    so a session is required; without one there is nothing to bind. A same-origin relative
    ``return_to`` (honored by the SSO callback) brings the browser straight back to this authorize
    request after login instead of stranding it on the dashboard."""
    base_url: Final = get_request_base_url(request)
    return RedirectResponse(f"{base_url}/sso/key/generate?{urlencode({'return_to': relative_request_url(request)})}")


# LIT-4197: some upstream authorization servers reject an over-long ``state``
# (the encrypted OAuth session blob routinely exceeds their limit). The upstream
# only needs an opaque value it echoes back on ``/callback``, so we forward a
# short random handle and keep the encrypted session in a per-flow HttpOnly
# cookie bound to that handle. The browser carries the cookie across the
# upstream round trip, so the flow stays correct with no server-side session
# store (works across proxy replicas, unlike an in-process map).
_OAUTH_STATE_COOKIE_PREFIX: Final = "mcp_oauth_state_"
_OAUTH_STATE_COOKIE_TTL_SECONDS: Final = 600
_OAUTH_STATE_HANDLE_BYTES: Final = 32
_OAUTH_STATE_HANDLE_CHARS: Final = (4 * _OAUTH_STATE_HANDLE_BYTES + 2) // 3
_OAUTH_STATE_HANDLE_ALPHABET: Final = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
_BROWSER_COOKIE_BYTES: Final = 4096
_OAUTH_STATE_REDIS_KEY_PREFIX: Final = "mcp_oauth_state:"
_OAUTH_STATE_SERVER_SIDE_KEY_PREFIX: Final = "mcp_oauth_server_side_state:"
_OAUTH_STATE_REDIS_COOKIE_PREFIX: Final = "redis:"
_OAUTH_STATE_REDIS_COOKIE_SEPARATOR: Final = "."
_OAUTH_STATE_REDIS_VALUE_PREFIX: Final = "redis_v1:"
_OAUTH_STATE_REDIS_MAX_BYTES: Final = 128 * 1024
_CALLBACK_REDIRECT_URL_WARN_BYTES: Final = 8 * 1024


def _oauth_state_cookie_name(relay_state: str) -> str:
    return f"{_OAUTH_STATE_COOKIE_PREFIX}{relay_state}"


def _oauth_state_cookie_path_and_secure(request: Request) -> tuple[str, bool]:
    parsed: Final = urlparse(get_request_base_url(request))
    return parsed.path or "/", parsed.scheme == "https"


def _set_oauth_state_cookie(
    response: Response,
    request: Request,
    relay_state: str,
    encoded_state: str,
) -> None:
    path, secure = _oauth_state_cookie_path_and_secure(request)
    response.set_cookie(
        key=_oauth_state_cookie_name(relay_state),
        value=encoded_state,
        max_age=_OAUTH_STATE_COOKIE_TTL_SECONDS,
        path=path,
        secure=secure,
        httponly=True,
        samesite="lax",
    )


def _widest_scope_whose_state_fits_a_cookie(
    request: Request, relay_state: str, scope_choices: tuple[str | None, ...], seal_state: Callable[[str | None], str]
) -> tuple[str | None, str]:
    sealed: Final = tuple((choice, seal_state(choice)) for choice in scope_choices)
    return next(
        itertools.chain(
            (candidate for candidate in sealed if _fits_in_browser_cookie(request, relay_state, candidate[1])),
            (candidate for candidate in sealed if not _browser_drops_cookie(request, relay_state, candidate[1])),
        ),
        sealed[0],
    )


def _oauth_state_set_cookie_header(request: Request, relay_state: str, encoded_state: str) -> str:
    probe: Final = Response()
    _set_oauth_state_cookie(probe, request, relay_state, encoded_state)
    return probe.headers["set-cookie"]


def _fits_in_browser_cookie(request: Request, relay_state: str, encoded_state: str) -> bool:
    return len(_oauth_state_set_cookie_header(request, relay_state, encoded_state)) <= _BROWSER_COOKIE_BYTES


def _refuse_a_cookie_the_browser_drops(request: Request, relay_state: str, encoded_state: str, server_id: str) -> None:
    if _browser_drops_cookie(request, relay_state, encoded_state):
        verbose_logger.warning(
            "mcp oauth: refusing to authorize server %s, since its sealed state passes the browser's %d-byte "
            "cookie limit even at the narrowest scope; configure Redis "
            "(general_settings.coordination_redis, a Redis litellm_settings.cache, or REDIS_* env vars) "
            "to store oversized OAuth state",
            server_id,
            _BROWSER_COOKIE_BYTES,
        )
        raise HTTPException(
            status_code=400,
            detail=f"The OAuth sign-in state for this server is larger than the {_BROWSER_COOKIE_BYTES}-byte cookie "
            "browsers accept, so this sign-in cannot complete",
        )


def _browser_drops_cookie(request: Request, relay_state: str, encoded_state: str) -> bool:
    name, _, value = (
        _oauth_state_set_cookie_header(request, relay_state, encoded_state).partition(";")[0].partition("=")
    )
    return len(name) + len(value) > _BROWSER_COOKIE_BYTES


class _OAuthStateRedisCache(Protocol):
    async def async_set_cache(self, key: str | None, value: object, *, ttl: int | None = None) -> bool | None: ...
    async def async_get_cache(self, key: str) -> object: ...
    async def async_delete_cache(self, key: str) -> object: ...


def _oauth_state_redis_cache() -> _OAuthStateRedisCache | None:
    from litellm.proxy.proxy_server import redis_usage_cache  # noqa: PLC0415  # circular import at module load

    return redis_usage_cache


def _sign_oauth_state_redis_nonce(relay_state: str, browser_nonce: str) -> str | None:
    signing_key: Final = get_salt_key()
    if not signing_key:
        return None
    digest: Final = hmac.new(
        signing_key.encode(),
        f"{_OAUTH_STATE_REDIS_KEY_PREFIX}{relay_state}:{browser_nonce}".encode(),
        hashlib.sha256,
    ).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _verified_oauth_state_redis_nonce(relay_state: str, cookie_value: str) -> str | None:
    if not cookie_value.startswith(_OAUTH_STATE_REDIS_COOKIE_PREFIX):
        return None
    browser_nonce, separator, provided_sig = cookie_value.removeprefix(_OAUTH_STATE_REDIS_COOKIE_PREFIX).partition(
        _OAUTH_STATE_REDIS_COOKIE_SEPARATOR
    )
    if not separator or not browser_nonce or not provided_sig:
        return None
    expected_sig: Final = _sign_oauth_state_redis_nonce(relay_state, browser_nonce)
    if expected_sig is None or not hmac.compare_digest(provided_sig, expected_sig):
        return None
    return browser_nonce


def _seal_oauth_state_for_redis(encoded_state: str) -> str:
    return (
        f"{_OAUTH_STATE_REDIS_VALUE_PREFIX}{encrypt_value_helper(f'{_OAUTH_STATE_REDIS_VALUE_PREFIX}{encoded_state}')}"
    )


def _unseal_oauth_state_from_redis(stored: str) -> str | None:
    if not stored.startswith(_OAUTH_STATE_REDIS_VALUE_PREFIX):
        return None
    decrypted: Final = decrypt_value_helper(
        stored.removeprefix(_OAUTH_STATE_REDIS_VALUE_PREFIX),
        "oauth_state_redis",
    )
    if not isinstance(decrypted, str) or not decrypted.startswith(_OAUTH_STATE_REDIS_VALUE_PREFIX):
        return None
    return decrypted.removeprefix(_OAUTH_STATE_REDIS_VALUE_PREFIX)


async def _write_oauth_state_to_redis(redis_key: str, encoded_state: str) -> bool:
    redis_cache: Final = _oauth_state_redis_cache()
    if redis_cache is None:
        return False
    sealed_for_redis: Final = _seal_oauth_state_for_redis(encoded_state)
    sealed_bytes: Final = len(sealed_for_redis.encode())
    if sealed_bytes > _OAUTH_STATE_REDIS_MAX_BYTES:
        verbose_logger.warning(
            "mcp oauth state: refusing to stash %d-byte sealed state above the %d-byte Redis limit",
            sealed_bytes,
            _OAUTH_STATE_REDIS_MAX_BYTES,
        )
        return False
    try:
        written: Final = await redis_cache.async_set_cache(
            key=redis_key,
            value=sealed_for_redis,
            ttl=_OAUTH_STATE_COOKIE_TTL_SECONDS,
        )
    except Exception as e:  # noqa: BLE001  # the caller picks the fallback when Redis is unreachable
        verbose_logger.warning("mcp oauth state: redis write failed: %s", e)
        return False
    if not written:
        verbose_logger.warning("mcp oauth state: redis write returned no confirmation")
        return False
    verbose_logger.info(
        "mcp oauth state: stored %d-byte sealed state in Redis (ttl=%ds)",
        sealed_bytes,
        _OAUTH_STATE_COOKIE_TTL_SECONDS,
    )
    return True


async def _stash_oauth_state_in_redis(relay_state: str, encoded_state: str) -> str | None:
    browser_nonce: Final = secrets.token_urlsafe(_OAUTH_STATE_HANDLE_BYTES)
    signature: Final = _sign_oauth_state_redis_nonce(relay_state, browser_nonce)
    if signature is None:
        return None
    if not await _write_oauth_state_to_redis(
        f"{_OAUTH_STATE_REDIS_KEY_PREFIX}{relay_state}:{browser_nonce}", encoded_state
    ):
        return None
    return f"{_OAUTH_STATE_REDIS_COOKIE_PREFIX}{browser_nonce}{_OAUTH_STATE_REDIS_COOKIE_SEPARATOR}{signature}"


async def _take_oauth_state_held_server_side(relay_state: str) -> str | None:
    """Single use: the state goes only to the callback whose delete removed it."""
    redis_cache: Final = _oauth_state_redis_cache()
    if redis_cache is None:
        return None
    redis_key: Final = f"{_OAUTH_STATE_SERVER_SIDE_KEY_PREFIX}{relay_state}"
    try:
        stored: Final = await redis_cache.async_get_cache(key=redis_key)
        unsealed: Final = _unseal_oauth_state_from_redis(stored) if isinstance(stored, str) else None
        taken: Final = unsealed is not None and bool(await redis_cache.async_delete_cache(key=redis_key))
    except Exception as e:  # noqa: BLE001  # Redis fault rejects callback cleanly rather than 500
        verbose_logger.warning("mcp oauth state: redis read failed, rejecting callback: %s", e)
        return None
    return unsealed if taken else None


async def _store_oauth_state(
    request: Request,
    relay_state: str,
    scope_choices: tuple[str | None, ...],
    seal_state: Callable[[str | None], str],
) -> tuple[str | None, str]:
    widest_scope: Final = scope_choices[0]
    widest_state: Final = seal_state(widest_scope)
    if _fits_in_browser_cookie(request, relay_state, widest_state):
        return widest_scope, widest_state
    redis_cookie: Final = await _stash_oauth_state_in_redis(relay_state, widest_state)
    if redis_cookie is not None:
        return widest_scope, redis_cookie
    selected_scope, selected_state = _widest_scope_whose_state_fits_a_cookie(
        request, relay_state, scope_choices, seal_state
    )
    if selected_scope != widest_scope:
        verbose_logger.warning(
            "mcp oauth state: oversized state exceeded the %d-byte browser cookie limit and could not be stored in Redis; "
            "narrowed requested scopes to fit in a cookie (configure general_settings.coordination_redis, "
            "a Redis litellm_settings.cache, or REDIS_* env vars to preserve full scopes in Redis)",
            _BROWSER_COOKIE_BYTES,
        )
    return selected_scope, selected_state


def _is_oauth_state_handle(state: str) -> bool:
    return len(state) == _OAUTH_STATE_HANDLE_CHARS and all(ch in _OAUTH_STATE_HANDLE_ALPHABET for ch in state)


def _resolve_encoded_oauth_state(request: Request, state: str) -> str:
    """Return the encrypted OAuth session for a ``/callback`` request.

    New flows carry it in a per-flow cookie keyed by the short handle we
    forwarded upstream (the IdP echoes that handle back as ``state``). Flows
    started before this change - or in flight across a deploy - carry the
    encrypted blob directly in ``state``, so fall back to it when the cookie
    is absent.
    """
    cookie_value: Final = request.cookies.get(_oauth_state_cookie_name(state))
    return cookie_value if cookie_value else state


async def _load_encoded_oauth_state(request: Request, state: str) -> str | None:
    cookie_value: Final = request.cookies.get(_oauth_state_cookie_name(state))
    if cookie_value and cookie_value.startswith(_OAUTH_STATE_REDIS_COOKIE_PREFIX):
        cookie_nonce: Final = _verified_oauth_state_redis_nonce(state, cookie_value)
        if cookie_nonce is None:
            verbose_logger.warning(
                "mcp oauth callback: no usable Redis OAuth state for state=%s... (invalid or unsigned Redis cookie)",
                state[:8],
            )
            return None
        redis_cache: Final = _oauth_state_redis_cache()
        if redis_cache is None:
            verbose_logger.warning(
                "mcp oauth callback: no usable Redis OAuth state for state=%s... (Redis cache is not configured)",
                state[:8],
            )
            return None
        redis_key: Final = f"{_OAUTH_STATE_REDIS_KEY_PREFIX}{state}:{cookie_nonce}"
        try:
            stored: Final = await redis_cache.async_get_cache(key=redis_key)
            if isinstance(stored, str):
                unsealed: Final = _unseal_oauth_state_from_redis(stored)
                if unsealed is not None:
                    deleted: Final = await redis_cache.async_delete_cache(key=redis_key)
                    if deleted:
                        return unsealed
        except Exception as e:  # noqa: BLE001  # Redis fault rejects callback cleanly rather than 500
            verbose_logger.warning("mcp oauth state: redis read failed, rejecting callback: %s", e)
            return None
        verbose_logger.warning(
            "mcp oauth callback: no usable Redis OAuth state for state=%s... "
            "(Redis entry missing, expired, already consumed, or failed to unseal)",
            state[:8],
        )
        return None
    resolved: Final = _resolve_encoded_oauth_state(request, state)
    if resolved != state or not _is_oauth_state_handle(state):
        return resolved
    held_server_side: Final = await _take_oauth_state_held_server_side(state)
    if held_server_side is None:
        verbose_logger.warning(
            "mcp oauth callback: no usable state cookie for state=%s... "
            "(cookie not sent, already consumed by an earlier callback, dropped by the browser, "
            "or authorization server returned a different state) and no unused server-side state",
            state[:8],
        )
    return held_server_side


def _clear_oauth_state_cookie_unless_retryable(response: Response, request: Request, state: str) -> None:
    cookie_value: Final = request.cookies.get(_oauth_state_cookie_name(state), "")
    if not cookie_value.startswith(_OAUTH_STATE_REDIS_COOKIE_PREFIX):
        _clear_oauth_state_cookie(response, request, state)


def _clear_oauth_state_cookie(response: Response, request: Request, state: str) -> None:
    cookie_name: Final = _oauth_state_cookie_name(state)
    if cookie_name not in request.cookies:
        return
    path, secure = _oauth_state_cookie_path_and_secure(request)
    response.delete_cookie(
        key=cookie_name,
        path=path,
        secure=secure,
        httponly=True,
        samesite="lax",
    )


def _get_validated_client_redirect_uri(request: Request, state_data: Mapping[str, object]) -> str:
    """Return a trusted (same-origin, loopback, or ops-allowlisted)
    client redirect URI from OAuth state.
    """
    redirect_uri: Final = state_data.get("client_redirect_uri") or state_data.get("base_url")
    if not redirect_uri or not isinstance(redirect_uri, str):
        raise HTTPException(status_code=400, detail="Invalid redirect URI")
    validate_trusted_redirect_uri(request, redirect_uri)
    return redirect_uri


def _append_query_params(url: str, params: Mapping[str, str]) -> str:
    parsed: Final = urlparse(url)
    query_params: Final = parse_qsl(parsed.query, keep_blank_values=True)
    query_params.extend(params.items())
    return urlunparse(parsed._replace(query=urlencode(query_params)))


def _resolve_mcp_server_by_name_or_id(lookup: str, client_ip: str | None) -> MCPServer | None:
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    by_name: Final = global_mcp_server_manager.get_mcp_server_by_name(lookup, client_ip=client_ip)
    if by_name is not None:
        return by_name
    return global_mcp_server_manager.get_mcp_server_by_id(lookup, client_ip=client_ip)


def _resolve_oauth2_server_for_root_endpoints(
    client_ip: str | None = None,
) -> MCPServer | None:
    """
    Resolve the MCP server for root-level OAuth endpoints (no server name in path).

    When the MCP SDK hits root-level endpoints like /register, /authorize, /token
    without a server name prefix, we try to find the right server automatically.
    Returns the server if exactly one OAuth2 server is configured, else None.
    """
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    registry: Final = global_mcp_server_manager.get_filtered_registry(client_ip=client_ip)
    oauth2_servers: Final = [s for s in registry.values() if s.auth_type == MCPAuth.oauth2]
    if len(oauth2_servers) == 1:
        return oauth2_servers[0]
    return None


def _normalize_for_token_comparison(value: object) -> str:
    """Stringify ``value`` for token-rule comparison.

    Booleans are lower-cased so Python's ``True`` / ``False`` line up with
    JSON-style ``"true"`` / ``"false"`` rules from admin config.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _validate_token_response(
    token_response: SupportsGet,
    validation_rules: Mapping[str, object],
    server_id: str,
) -> None:
    """Raise HTTPException 403 if any validation rule doesn't match the token response.

    Supports dot-notation for nested fields (e.g. ``"team.enterprise_id"`` checks
    ``token_response["team"]["enterprise_id"]``).  Top-level keys are tried first,
    then dot-split traversal.  All comparisons are string-coerced so that numeric
    values in the response (e.g. ``"org_id": 12345``) match string rules
    (``"org_id": "12345"``).  Booleans are normalised to JSON-style ``"true"`` /
    ``"false"`` so admin rules written as ``{"verified": "true"}`` match upstream
    responses of ``{"verified": true}``.
    """
    for key, expected in validation_rules.items():
        actual: object | None = token_response.get(key)
        # Try dot-notation traversal when top-level lookup returns None
        if actual is None and "." in key:
            obj: object = token_response
            for part in key.split("."):
                if isinstance(obj, dict):
                    obj = obj.get(part)
                else:
                    obj = None
                    break
            actual = obj
        # Treat absent fields as a distinct failure from a mismatched value
        if actual is None:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "token_validation_failed",
                    "server_id": server_id,
                    "field": key,
                    "message": (f"OAuth token rejected: required field '{key}' is absent"),
                },
            )
        if _normalize_for_token_comparison(actual) != _normalize_for_token_comparison(expected):
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "token_validation_failed",
                    "server_id": server_id,
                    "field": key,
                    "message": (f"OAuth token rejected: '{key}' = '{actual}', expected '{expected}'"),
                },
            )


@runtime_checkable
class _SupportsTrunc(Protocol):
    def __trunc__(self) -> int: ...


class _OAuthTokenResponseFields(Protocol):
    @overload
    def get(self, key: Literal["access_token", "refresh_token"], /) -> str | None: ...
    @overload
    def get(self, key: Literal["expires_in"], /) -> object: ...
    @overload
    def get(self, key: Literal["scope"], default: str | None, /) -> object: ...


async def _store_per_user_token_server_side(
    server: MCPServer,
    user_id: str,
    token_response: _OAuthTokenResponseFields,
    identity_binding_proof: str | None = None,
    cimd_client_id: str | None = None,
    requested_scope: str | None = None,
    refreshed_from: str | None = None,
) -> bool:
    """Persist the OAuth token server-side and warm the Redis cache, reporting whether the row was written.

    Called from the token endpoint after a successful code exchange or refresh.
    Errors are logged but NOT re-raised — the token is always returned to the
    client even when server-side storage fails.
    """
    from litellm.proxy.mcp_server.oauth2_token_cache import (  # noqa: PLC0415
        compute_per_user_token_ttl,
        mcp_per_user_token_cache,
    )
    from litellm.proxy.utils import get_prisma_client_or_throw  # noqa: PLC0415

    access_token: Final[str | None] = token_response.get("access_token")
    if not access_token:
        return False

    raw_expires: Final = token_response.get("expires_in")
    try:
        expires_in: int | None = (
            int(raw_expires)
            if isinstance(raw_expires, (str, Buffer, SupportsInt, SupportsIndex, _SupportsTrunc))
            else None
        )
    except (TypeError, ValueError):
        expires_in = None

    refresh_token: Final[str | None] = token_response.get("refresh_token") or refreshed_from
    raw_scope: Final[object] = _DECODED_JSON.validate_python(token_response.get("scope", requested_scope))
    scopes: Final[list[str] | None] = raw_scope.split() if isinstance(raw_scope, str) else None

    try:
        prisma_client: Final = get_prisma_client_or_throw("Database not connected. Cannot store per-user OAuth token.")
        from litellm.proxy.mcp_server.db import (  # noqa: PLC0415
            store_user_oauth_credential,
        )

        stored: Final = await store_user_oauth_credential(
            prisma_client=prisma_client,
            user_id=user_id,
            server_id=server.server_id,
            access_token=access_token,
            refresh_token=refresh_token,
            expires_in=expires_in,
            scopes=scopes,
            identity_binding_proof=identity_binding_proof,
            **({"cimd_client_id": cimd_client_id} if cimd_client_id is not None else {}),
            **({"refreshed_from": refreshed_from} if refreshed_from is not None else {}),
        )
        if stored is False:
            return False
        verbose_logger.info(
            "_store_per_user_token_server_side: stored token for user=%s server=%s",
            user_id,
            server.server_id,
        )
    except Exception as exc:
        verbose_logger.warning(
            "_store_per_user_token_server_side: DB storage failed for user=%s server=%s: %s",
            user_id,
            server.server_id,
            exc,
        )
        return False

    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415
        global_mcp_server_manager,
    )

    try:
        await global_mcp_server_manager.invalidate_user_oauth_token_cache(user_id, server.server_id)
        # Warm the Redis cache so the first subsequent MCP call is a cache hit
        await mcp_per_user_token_cache.set(
            user_id=user_id,
            server_id=server.server_id,
            access_token=access_token,
            ttl=compute_per_user_token_ttl(server, expires_in),
            identity_binding_proof=identity_binding_proof,
        )
    except Exception as exc:  # noqa: BLE001  # the row is written, a cache fault must not report it as unsaved
        verbose_logger.warning(
            "_store_per_user_token_server_side: cache refresh failed for user=%s server=%s: %s",
            user_id,
            server.server_id,
            exc,
        )
    return True


def raise_if_not_oauth2(mcp_server: MCPServer) -> None:
    """Reject a server without upstream OAuth from the gateway's authorize/token/register flow.

    The client-forwarded token modes (``true_passthrough`` / ``oauth_delegate``) are allowed
    through: the caller owns the upstream token, and this relayed flow is how a browser obtains
    one against the upstream IdP (the admin UI's browser-only Authorize uses it). The minted
    token is upstream-audienced and held by the caller; the gateway persists nothing for these
    modes (``_persist_dcr_client_registration`` skips them unconditionally, so even the admin
    Authorize path with ``replace_stale_client`` enabled writes nothing to the server row).
    """
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # circular import with mcp_server_manager at module load
        UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES,
    )

    if mcp_server.auth_type in UPSTREAM_OAUTH_DISCOVERY_AUTH_TYPES:
        return
    raise HTTPException(
        status_code=400,
        detail={
            "error": "server_not_oauth2",
            "message": (
                f"MCP server '{mcp_server.server_name or mcp_server.name}' does not use OAuth "
                f"(auth_type={mcp_server.auth_type}). This server does not support the authorization-code "
                "flow; it has no client_id, authorize, token, or registration endpoint. "
                "Access is controlled by the server's configured auth_type and access groups"
            ),
        },
    )


_raise_if_not_oauth2: Final = raise_if_not_oauth2


def _endpoint_not_configured_detail(
    mcp_server: MCPServer,
    endpoint_label: str,
    manual_remedy: str,
    issuer_remedy: str,
) -> str:
    """The 400 detail for an unresolved OAuth endpoint, naming the likely cause for this server's
    shape (LIT-4658): an anchored issuer whose metadata fell short, a configured (possibly
    misconfigured) server url whose discovery failed, or no discovery source at all. Kept free of
    URLs and issuer values because these endpoints are reachable pre-auth."""
    if mcp_server.issuer_is_anchored:
        return (
            f"MCP server {endpoint_label} is not configured. Endpoint discovery anchored on the configured "
            f"Issuer (RFC 8414) failed or its metadata did not include this endpoint; check the proxy logs "
            f"for 'MCP OAuth' warnings from server load, verify the Issuer, or {manual_remedy}."
        )
    if mcp_server.url:
        return (
            f"MCP server {endpoint_label} is not configured. OAuth endpoint discovery against the configured "
            f"server url did not resolve it; the url may be misconfigured. Check the proxy logs for "
            f"'MCP OAuth' warnings from server load, verify the server url, or {manual_remedy}, or "
            f"{issuer_remedy}."
        )
    return (
        f"MCP server {endpoint_label} is not configured. Servers with no url (OpenAPI spec or stdio) run no "
        f"resource discovery, so {manual_remedy}, or {issuer_remedy}."
    )


async def _server_with_oauth_endpoints(
    mcp_server: MCPServer,
    needed_endpoint: Callable[[MCPServer], str | None],
) -> MCPServer:
    """Join deferred discovery for missing endpoints or unknown public-client metadata.

    Capability discovery is optional when manual endpoints already resolve; the manager
    preserves those endpoints if discovery fails. No discovery slot remains a no-op.
    """
    if needed_endpoint(mcp_server) is not None and not needs_cimd_discovery(mcp_server):
        return mcp_server
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # circular import with mcp_server_manager at module load
        global_mcp_server_manager,
    )

    if needed_endpoint(mcp_server) is None and not mcp_server.upstream_resource_metadata_url:
        return await global_mcp_server_manager.ensure_oauth_metadata_discovered(mcp_server)
    return await global_mcp_server_manager.ensure_oauth_metadata_discovered(mcp_server, needed_endpoint=needed_endpoint)


def _raise_unless_oauth2_discovery_server(
    mcp_server: MCPServer | None,
    mcp_server_name: str | None,
    description: str,
) -> None:
    """404 a NAMED discovery request unless it resolves to an oauth2 or DCR-bridge server.

    A named server that is unknown (or hidden from the caller) and one that exists
    but is non-oauth2 both return the same 404, so the well-known discovery paths
    cannot be used to enumerate non-OAuth server names. Root discovery (no name) is
    unaffected, and pass-through servers are resolved by the caller before this runs.
    DCR-bridge servers are admitted because they serve the gateway's own authorization
    server metadata (the register, authorize, and token relays).
    """
    if mcp_server_name is None:
        return
    if mcp_server is not None and mcp_server.auth_type == MCPAuth.oauth2:
        return
    if mcp_server is not None and mcp_server.is_dcr_bridge:
        return
    raise HTTPException(
        status_code=404,
        detail=f"MCP server '{mcp_server_name}' is {description}",
    )


def _dcr_bridge_relays_client_registration(mcp_server: MCPServer) -> bool:
    """True when a DCR-bridge server relays client registration to the upstream authorization
    server instead of short-circuiting to the server's own OAuth client. In the relay arm the
    upstream holds each client's own registration, so the authorize and token relays pass the
    client's ``client_id`` and ``redirect_uri`` through verbatim and the authorization code
    returns directly to the client's redirect URI without transiting the gateway. Gateway-side
    redirect trust and the ``/callback`` state relay therefore only apply to the short-circuit
    arm, where the upstream only knows the gateway's own callback.

    Authorize and token decide per request from the server's current client: once the gateway
    holds its shared client (registered at ``/register`` under ``PROXY_BASE_URL``, or entered by an
    admin) every caller runs the gateway-callback arm, while a server that still has none keeps
    relaying, so clients registered before the shared client existed keep their own binding."""
    return bool(
        mcp_server.is_dcr_bridge
        and mcp_server.effective_registration_url
        and not (
            mcp_server.client_id
            and oauth_client_registration_matches(
                mcp_server.dcr_issuer, mcp_server.dcr_server_url, mcp_server.issuer, mcp_server.url
            )
        )
    )


def _register_relays_bridge_client(mcp_server: MCPServer) -> bool:
    """Creating a shared client changes callback routing and identity binding, so it requires opt-in.
    Already configured or persisted clients retain their existing gateway-callback flow.
    """
    return _dcr_bridge_relays_client_registration(mcp_server) and (
        not get_secret_bool("LITELLM_MCP_DCR_GATEWAY_CLIENT", False)
        or configured_proxy_base_url() is None
        or not _shared_client_store_available()
    )


def _shared_client_store_available() -> bool:
    from litellm.proxy.utils import get_prisma_client_or_throw  # noqa: PLC0415  # avoids circular import

    try:
        get_prisma_client_or_throw("Database not connected. Cannot keep the shared MCP OAuth client.")
    except HTTPException:
        return False
    return True


def _require_s256_pkce(
    code_challenge: str | None,
    code_challenge_method: str | None,
) -> tuple[str, str]:
    """DCR-bridge servers serve unauthenticated public OAuth clients, so the PKCE downgrade
    paths (no challenge, or a non-S256 method; RFC 7636 defaults a missing method to ``plain``)
    are rejected at the gateway instead of relying on upstream enforcement. Returns the
    validated pair so callers get non-optional values."""
    if code_challenge and code_challenge_method == "S256":
        return code_challenge, code_challenge_method
    raise HTTPException(
        status_code=400,
        detail=(
            "This server requires PKCE: send code_challenge with "
            "code_challenge_method=S256 on the authorization request"
        ),
    )


def _redirect_to_upstream_authorize(
    *,
    mcp_server: MCPServer,
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str,
    code_challenge_method: str,
    response_type: str | None,
    scope: str | None,
) -> RedirectResponse:
    """The bridge relay arm's authorize redirect: every client-supplied parameter passes through
    to the upstream authorize endpoint verbatim, no relay state cookie is set, and the upstream
    enforces its own registered redirect binding for the client."""
    scope_value: Final = scope or (" ".join(mcp_server.scopes) if mcp_server.scopes else None)
    upstream_resource: Final = resolve_upstream_resource(mcp_server)
    passthrough_params: Final = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "response_type": response_type or "code",
        "code_challenge": code_challenge,
        "code_challenge_method": code_challenge_method,
        **({"scope": scope_value} if scope_value else {}),
        **({"resource": upstream_resource} if upstream_resource else {}),
    }
    return RedirectResponse(
        build_upstream_authorize_url(mcp_server.effective_authorization_url or "", passthrough_params)
    )


def _bridge_access_denied_redirect(redirect_uri: str, state: str, mcp_server: MCPServer) -> RedirectResponse:
    """RFC 6749 section 4.1.2.1 denial for the interactive bridge authorize, delivered to the
    already-validated client redirect_uri so a DCR client surfaces the failure at connect time."""
    server_label: Final = mcp_server.alias or mcp_server.server_name or mcp_server.server_id
    params: Final = {
        "error": "access_denied",
        "error_description": (
            f"the signed-in user has no access to MCP server '{server_label}' on this gateway; "
            "grant it through a team or user object permission, or mark the server allow_all_keys"
        ),
        **({"state": state} if state else {}),
    }
    return RedirectResponse(_append_query_params(redirect_uri, params), status_code=302)


async def _user_can_reach_mcp_server(user_id: str, server_id: str) -> bool:
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (
        MCPRequestHandler,
    )
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    try:
        admitted: Final = await MCPRequestHandler.reload_admitted_user(user_id)
    except HTTPException as exc:
        if exc.status_code >= 500:
            raise
        return False
    return server_id in await global_mcp_server_manager.get_allowed_mcp_servers(admitted)


async def _resolve_oauth_authorization_user(
    request: Request,
    mcp_server: MCPServer,
    redirect_uri: str,
    state: str,
    enforce_binding: bool,
) -> str | RedirectResponse:
    """Resolve the authorization subject without replacing denied credentials with cookie grants."""
    use_gateway_credential: Final = enforce_binding and await oauth_authorization_uses_gateway_credential(request)
    request_user_id: Final = (
        await authorize_oauth_credential_request(request, mcp_server.server_id) if use_gateway_credential else None
    )
    if use_gateway_credential and request_user_id is None:
        return _bridge_access_denied_redirect(redirect_uri, state, mcp_server)
    user_id: Final = request_user_id or await _session_cookie_user_id(request)
    if user_id is None:
        return _redirect_to_litellm_login(request)
    if not await _user_can_reach_mcp_server(user_id, mcp_server.server_id):
        return _bridge_access_denied_redirect(redirect_uri, state, mcp_server)
    return user_id


async def _managed_authorization_scope(
    request: Request, server: MCPServer, scope: str | None, authorized_user_id: str | None
) -> tuple[tuple[str | None, ...], str | None]:
    from litellm.proxy.mcp_server.db import get_user_oauth_credential, oauth_grant_state
    from litellm.proxy.proxy_server import prisma_client

    gateway_credential: Final = authorized_user_id is None and await oauth_authorization_uses_gateway_credential(
        request
    )
    session_user: Final = (
        await _session_cookie_user_id(request) if authorized_user_id is None and not gateway_credential else None
    )
    scope_user_id: Final = authorized_user_id or (
        await authorize_oauth_credential_request(request, server.server_id)
        if gateway_credential
        else session_user
        if session_user and await _user_can_reach_mcp_server(session_user, server.server_id)
        else None
    )
    prior_grant: Final = (
        await get_user_oauth_credential(prisma_client, scope_user_id, server.server_id, include_invalidated=True)
        if scope_user_id and prisma_client is not None
        else None
    )
    prior_scopes: Final = (prior_grant.get("scopes") if prior_grant is not None else None) or ()
    metadata: Final = (
        OAuthMetadata.model_validate(server.authorization_server_metadata)
        if server.authorization_server_metadata is not None and (prior_grant is not None or scope is not None)
        else None
    )
    requestable: Final = frozenset((*(server.scopes or ()), *((metadata.scopes_supported if metadata else None) or ())))
    kept_scope: Final = (
        None
        if prior_grant is None or asks_for_wildcard(scope)
        else " ".join(
            name
            for name in prior_scopes
            if not requestable or name in requestable or requestable.issuperset(name.split(","))
        )
    )
    refused_scope: Final = " ".join(prior_grant.get("needs_scopes") or ()) if prior_grant is not None else None
    merged_scope: Final = union_scopes(union_scopes(kept_scope, refused_scope), scope)
    grant_still_works: Final = oauth_grant_state(prior_grant) != "absent"
    narrower_scopes: Final = (
        () if grant_still_works else (union_scopes(refused_scope, scope), union_scopes(kept_scope, scope), scope)
    )
    return (
        tuple(
            dict.fromkeys(
                (
                    _selected_managed_scope(server, metadata, merged_scope),
                    *(_selected_managed_scope(server, metadata, narrower) or "" for narrower in narrower_scopes),
                )
            )
        ),
        scope_user_id,
    )


def _selected_managed_scope(server: MCPServer, metadata: OAuthMetadata | None, scope: str | None) -> str | None:
    selected_scope: Final = (
        get_client_metadata_scopes(scope, None, metadata, ["authorization_code", "refresh_token"])
        if scope is not None
        else None
    )
    return _with_server_refresh_scope(selected_scope, server.scopes)


def _with_server_refresh_scope(selected_scope: str | None, server_scopes: Sequence[str] | None) -> str | None:
    """Gateway resource metadata hides ``offline_access``, so a client echoing it never asks for refresh.
    Restore it when the server's effective scopes (configured, else discovered) carry it, since the SDK
    only adds it from authorization server metadata."""
    requested: Final = (selected_scope or "").split()
    if not requested or _REFRESH_SCOPE in requested or _REFRESH_SCOPE not in (server_scopes or ()):
        return selected_scope
    return f"{selected_scope} {_REFRESH_SCOPE}"


async def _hydrate_bridge_shared_client(mcp_server: MCPServer, request: Request) -> None:
    """Whichever worker served ``/register`` persisted the bridge's shared gateway client; a worker
    whose catalog snapshot predates that write still holds no ``client_id``, so the gateway-callback
    arms load the persisted client before presenting one upstream. Callers that carry their own
    client (a gateway-minted ephemeral client sealed into the state or the code) skip this, since the
    upstream bound their code to that client."""
    if not mcp_server.is_dcr_bridge or mcp_server.client_id:
        return
    await _reuse_persisted_dcr_client_if_available(mcp_server, f"{get_request_base_url(request)}/callback")


def _raise_if_client_missing(server: MCPServer) -> None:
    if detail := missing_client_detail(server):
        raise HTTPException(status_code=400, detail=dict(detail))


async def _raise_if_client_is_placeholder(server: MCPServer, client_id: str) -> None:
    """Registering a server answers with the server's own name as the client ID when the gateway keeps the real one.
    Another worker may have saved that client after this one loaded the server, so the database is read first."""
    if client_id in (server.alias, server.server_name, server.name, server.server_id) and missing_client_detail(server):
        await _reuse_persisted_dcr_client_if_available(server)
        _raise_if_client_missing(server)


def _warn_if_scope_narrowed(selected_scope: str | None, widest_scope: str | None, server_id: str) -> None:
    if selected_scope == widest_scope:
        return
    verbose_logger.warning(
        "mcp oauth: re-authorizing server %s with a narrower scope than the user's prior grant, since sealing "
        "the full scope would push the state cookie past the browser's %d-byte limit",
        server_id,
        _BROWSER_COOKIE_BYTES,
    )


async def _store_oauth_state_server_side(relay_state: str, encoded_state: str) -> None:
    if await _write_oauth_state_to_redis(f"{_OAUTH_STATE_SERVER_SIDE_KEY_PREFIX}{relay_state}", encoded_state):
        return
    raise HTTPException(
        status_code=503,
        detail={
            "error": "oauth_state_store_unavailable",
            "error_description": (
                "Starting an OAuth sign-in without a browser cookie needs Redis to hold the sign-in state. "
                "Configure general_settings.coordination_redis, a Redis litellm_settings.cache, or REDIS_* env vars, "
                "or send the browser to this server's authorize endpoint instead."
            ),
        },
    )


@dataclass(frozen=True, slots=True)
class _UpstreamAuthorization:
    url: str
    callback_url: str
    relay_state: str = ""
    state_cookie: str | None = None


async def authorize_with_server(
    request: Request,
    mcp_server: MCPServer,
    client_id: str,
    redirect_uri: str,
    state: str = "",
    code_challenge: str | None = None,
    code_challenge_method: str | None = None,
    response_type: str | None = None,
    scope: str | None = None,
    ephemeral_dcr_client: "EphemeralDcrClient | None" = None,
) -> RedirectResponse:
    started: Final = await _start_upstream_authorization(
        request=request,
        mcp_server=mcp_server,
        client_id=client_id,
        redirect_uri=redirect_uri,
        state=state,
        code_challenge=code_challenge,
        code_challenge_method=code_challenge_method,
        response_type=response_type,
        scope=scope,
        ephemeral_dcr_client=ephemeral_dcr_client,
        credential_user_id=None,
    )
    if isinstance(started, RedirectResponse):
        return started
    response: Final = RedirectResponse(started.url)
    if started.state_cookie is not None:
        _set_oauth_state_cookie(response, request, started.relay_state, started.state_cookie)
    return response


async def upstream_authorization_url(
    request: Request,
    mcp_server: MCPServer,
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str,
    caller: "UserAPIKeyAuth",
    scope: str | None = None,
    ephemeral_dcr_client: "EphemeralDcrClient | None" = None,
) -> "_UpstreamAuthorization":
    """Start the flow for a caller that holds a gateway credential and sends the person's browser
    straight to the identity provider. The browser never visits this gateway before ``/callback``,
    so the sealed state is kept server side instead of in a browser cookie, and the caller is the
    one that must tie the returned ``state`` to the browser session that started the sign-in.

    ``caller`` is the identity the route already admitted, so the person is the same one whichever
    header carried the key, and never the one a session cookie on the request names."""
    denied: Final = HTTPException(
        status_code=403,
        detail={
            "error": "access_denied",
            "error_description": "this credential cannot start an OAuth sign-in for this MCP server",
        },
    )
    # The route admitted the caller to this server. A server that seals the person into the flow also
    # needs the caller to be allowed to store that person's credential, as the browser route requires.
    binding: Final = mcp_server.oauth_identity_binding
    seals_the_person: Final = (binding is not None and binding.mode == "enforce") or (
        mcp_server.is_dcr_bridge and mcp_server.is_oauth_delegate
    )
    if not caller.user_id or (
        seals_the_person and not await can_store_oauth_credential(request, caller, mcp_server.server_id)
    ):
        raise denied
    started: Final = await _start_upstream_authorization(
        request=request,
        mcp_server=mcp_server,
        client_id=client_id,
        redirect_uri=redirect_uri,
        state=state,
        code_challenge=code_challenge,
        code_challenge_method="S256",
        response_type="code",
        scope=scope,
        ephemeral_dcr_client=ephemeral_dcr_client,
        credential_user_id=caller.user_id,
    )
    if isinstance(started, RedirectResponse):
        raise denied
    return started


async def _start_upstream_authorization(
    *,
    request: Request,
    mcp_server: MCPServer,
    client_id: str,
    redirect_uri: str,
    state: str,
    code_challenge: str | None,
    code_challenge_method: str | None,
    response_type: str | None,
    scope: str | None,
    ephemeral_dcr_client: "EphemeralDcrClient | None",
    credential_user_id: str | None,
) -> "RedirectResponse | _UpstreamAuthorization":
    """``credential_user_id`` is the person an already-admitted gateway credential names. When it is
    set the browser has not visited this gateway, so nothing is read from or written to its cookies."""
    browser_carries_state: Final = credential_user_id is None
    raise_if_not_oauth2(mcp_server)
    resolved_server: Final = await _server_with_oauth_endpoints(mcp_server, _register_flow_needed_endpoint)
    if not oauth_client_registration_matches(
        resolved_server.dcr_issuer, resolved_server.dcr_server_url, resolved_server.issuer, resolved_server.url
    ):
        raise HTTPException(status_code=400, detail="OAuth client belongs to a different issuer; register a new client")
    await _raise_if_client_is_placeholder(resolved_server, client_id)
    if resolved_server.effective_authorization_url is None:
        raise HTTPException(
            status_code=400,
            detail=_endpoint_not_configured_detail(
                resolved_server,
                "authorization url",
                "set Authorization URL and Token URL manually",
                "set Issuer to discover them from the identity provider (RFC 8414)",
            ),
        )

    binding: Final = resolved_server.oauth_identity_binding
    enforce_binding: Final = binding is not None and binding.mode == "enforce"
    cimd_client_id: Final = get_cimd_client_id(resolved_server)
    if enforce_binding or cimd_client_id:
        _require_s256_pkce(code_challenge, code_challenge_method)

    if resolved_server.is_dcr_bridge:
        # Enforce S256 PKCE on both bridge arms. The relay arm forwards the validated,
        # now-non-optional pair to the upstream authorize; the short-circuit arm keeps
        # calling this for its enforcement side effect, then falls through to the gateway
        # /callback flow below, which reads the original code_challenge names.
        bridge_challenge, bridge_method = _require_s256_pkce(code_challenge, code_challenge_method)
        if ephemeral_dcr_client is None:
            await _hydrate_bridge_shared_client(resolved_server, request)
        # A gateway-minted ephemeral client is registered against {base}/callback, so its
        # flow must run the short-circuit arm; the relay arm is only for clients that
        # registered themselves through the front door and hold their own redirect binding.
        if _dcr_bridge_relays_client_registration(resolved_server) and ephemeral_dcr_client is None:
            relayed: Final = _redirect_to_upstream_authorize(
                mcp_server=resolved_server,
                client_id=client_id,
                redirect_uri=redirect_uri,
                state=state,
                code_challenge=bridge_challenge,
                code_challenge_method=bridge_method,
                response_type=response_type,
                scope=scope,
            )
            return (
                relayed
                if browser_carries_state
                else _UpstreamAuthorization(url=relayed.headers["location"], callback_url=redirect_uri)
            )

    # Trusted redirect_uri: same-origin, loopback, or ops-allowlisted.
    # The URI is encrypted into the OAuth state and decoded on
    # /callback to redirect the user back; a non-trusted URI would be
    # an open-redirect + code-theft primitive (VERIA-57 root cause B).
    validate_trusted_redirect_uri(request, redirect_uri)
    parsed: Final = urlparse(redirect_uri)
    base_url: Final = urlunparse(parsed._replace(query=""))
    request_base_url: Final = get_request_base_url(request)

    # Seal the authenticated caller into state so the token exchange cannot select another credential owner.
    litellm_user_id: str | None = None
    if enforce_binding or (resolved_server.is_dcr_bridge and resolved_server.is_oauth_delegate):
        subject: Final = credential_user_id or await _resolve_oauth_authorization_user(
            request, resolved_server, redirect_uri, state, enforce_binding
        )
        if isinstance(subject, RedirectResponse):
            return subject
        litellm_user_id = subject

    managed_per_user: Final = resolved_server.is_gateway_managed_oauth2 and resolved_server.needs_user_oauth_token
    initial_scope: Final = union_scopes(
        "openid" if enforce_binding else None,
        scope or (" ".join(resolved_server.scopes) if resolved_server.scopes else None),
    )
    scope_choices, scope_user_id = (
        await _managed_authorization_scope(
            request, resolved_server, initial_scope, litellm_user_id or credential_user_id
        )
        if managed_per_user
        else ((initial_scope,), None)
    )

    oauth_nonce: Final = secrets.token_urlsafe(32) if enforce_binding else None
    seal_state: Final = functools.partial(
        encode_state_with_base_url,
        base_url=base_url,
        original_state=state,
        oauth_nonce=oauth_nonce,
        code_challenge=code_challenge,
        code_challenge_method=code_challenge_method,
        client_redirect_uri=redirect_uri,
        litellm_user_id=litellm_user_id,
        mcp_server_id=resolved_server.server_id
        if (litellm_user_id or ephemeral_dcr_client or managed_per_user)
        else None,
        scope_user_id=scope_user_id,
        dcr_client_id=ephemeral_dcr_client.client_id if ephemeral_dcr_client else None,
        dcr_client_secret=ephemeral_dcr_client.client_secret if ephemeral_dcr_client else None,
        dcr_token_endpoint_auth_method=ephemeral_dcr_client.token_endpoint_auth_method
        if ephemeral_dcr_client
        else None,
        expected_issuer=resolved_server.issuer,
        authorization_response_iss_parameter_supported=resolved_server.authorization_response_iss_parameter_supported,
    )
    relay_state: Final = secrets.token_urlsafe(_OAUTH_STATE_HANDLE_BYTES)

    def seal_scope(choice: str | None) -> str:
        return seal_state(managed_scope=choice if managed_per_user else None)

    selected_scope, state_cookie = (
        await _store_oauth_state(request, relay_state, scope_choices, seal_scope)
        if browser_carries_state
        else (scope_choices[0], None)
    )
    if state_cookie is None:
        await _store_oauth_state_server_side(relay_state, seal_scope(selected_scope))
    else:
        _warn_if_scope_narrowed(selected_scope, scope_choices[0], resolved_server.server_id)
        _refuse_a_cookie_the_browser_drops(request, relay_state, state_cookie, resolved_server.server_id)

    upstream_resource: Final = resolve_upstream_resource(resolved_server)
    params: Final = {
        "client_id": resolved_server.client_id or cimd_client_id or client_id,
        "redirect_uri": f"{request_base_url}/callback",
        "state": relay_state,
        "response_type": response_type or "code",
        **({"nonce": oauth_nonce} if oauth_nonce else {}),
        **({"scope": selected_scope} if selected_scope else {}),
        **({"code_challenge": code_challenge} if code_challenge else {}),
        **({"code_challenge_method": code_challenge_method} if code_challenge_method else {}),
        **({"resource": upstream_resource} if upstream_resource else {}),
    }
    return _UpstreamAuthorization(
        url=build_upstream_authorize_url(resolved_server.effective_authorization_url, params),
        callback_url=params["redirect_uri"],
        relay_state=relay_state,
        state_cookie=state_cookie,
    )


def _token_credential_source(mcp_server: MCPServer) -> CredentialSource:
    """Mirrors the resolved-client rule in :func:`exchange_token_with_server`: when the server has a
    stored client_id the gateway presents its own credentials upstream, so a credential rejection is
    the operator's fault, not the caller's."""
    return "gateway_stored" if mcp_server.client_id or get_cimd_client_id(mcp_server) else "caller_supplied"


async def _saved_refresh_credential(
    server: MCPServer, user_id: str | None, refresh_token: str | None
) -> "OAuthCredentialPayload | None":
    """Reuse only metadata bound to this caller's presented refresh grant."""
    if not user_id or not refresh_token or not server.needs_user_oauth_token or server.auth_type != MCPAuth.oauth2:
        return None
    from litellm.proxy import proxy_server
    from litellm.proxy.mcp_server.db import get_user_oauth_credential

    if proxy_server.prisma_client is None:
        return None
    try:
        credential: Final = await get_user_oauth_credential(proxy_server.prisma_client, user_id, server.server_id)
    except Exception:  # noqa: BLE001  # optional storage must not prevent a caller-owned OAuth exchange
        return None
    if credential is None:
        return None
    stored_refresh: Final = credential.get("refresh_token")
    if not stored_refresh or not secrets.compare_digest(stored_refresh.encode(), refresh_token.encode()):
        return None
    return credential


def _open_managed_authorization_code(
    code: str | None, server: MCPServer, grant_type: str, user_id: str | None
) -> _ManagedAuthorizationCode | None:
    if not isinstance(code, str) or not code.startswith(_MANAGED_AUTH_CODE_PREFIX):
        return None
    decoded_code: Final = decrypt_value_helper(
        code[len(_MANAGED_AUTH_CODE_PREFIX) :], "managed_authorization_code", return_original_value=False
    )
    if not isinstance(decoded_code, str):
        raise HTTPException(status_code=400, detail="Invalid authorization code")
    try:
        managed_code: Final = _ManagedAuthorizationCode.model_validate_json(decoded_code)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail="Invalid authorization code") from exc
    if (
        grant_type != "authorization_code"
        or not server.is_gateway_managed_oauth2
        or not server.needs_user_oauth_token
        or managed_code.mcp_server_id != server.server_id
        or managed_code.issuer != server.issuer
        or (managed_code.scope_user_id is not None and managed_code.scope_user_id != user_id)
    ):
        raise HTTPException(status_code=400, detail="Authorization code does not match this OAuth flow")
    return managed_code


async def exchange_token_with_server(
    request: Request,
    mcp_server: MCPServer,
    grant_type: str,
    code: str | None,
    redirect_uri: str | None,
    client_id: str,
    client_secret: str | None,
    code_verifier: str | None,
    refresh_token: str | None = None,
    scope: str | None = None,
    client_token_endpoint_auth_method: MCPTokenEndpointAuthMethod | None = None,
    sealed_client: bool = False,
):
    raise_if_not_oauth2(mcp_server)
    if grant_type not in ("authorization_code", "refresh_token"):
        raise HTTPException(status_code=400, detail="Unsupported grant_type")

    resolved_server: Final = await _server_with_oauth_endpoints(mcp_server, _token_flow_needed_endpoint)
    if not oauth_client_registration_matches(
        resolved_server.dcr_issuer, resolved_server.dcr_server_url, resolved_server.issuer, resolved_server.url
    ):
        raise HTTPException(status_code=400, detail="OAuth client belongs to a different issuer; register a new client")
    token_url: Final = resolved_server.effective_token_url
    if token_url is None:
        raise HTTPException(
            status_code=400,
            detail=_endpoint_not_configured_detail(
                resolved_server,
                "token url",
                "set Token URL manually",
                "set Issuer to discover it from the identity provider (RFC 8414)",
            ),
        )

    request_user_id: Final = (
        await extract_user_id_from_request(request)
        if resolved_server.needs_user_oauth_token or resolved_server.oauth_identity_binding is not None
        else None
    )
    managed_code: Final = _open_managed_authorization_code(code, resolved_server, grant_type, request_user_id)
    authorization_code: Final = managed_code.upstream_code if managed_code else code

    refresh_credential: Final = (
        await _saved_refresh_credential(resolved_server, request_user_id, refresh_token)
        if grant_type == "refresh_token"
        else None
    )
    cimd_client_id: Final = (
        refresh_credential.get("cimd_client_id")
        if refresh_credential and not resolved_server.client_id and not resolved_server.client_secret
        else None
    ) or get_cimd_client_id(resolved_server)

    # The id, secret, and token-endpoint auth method must come from the same source. When the
    # server-side client_id wins, falling back to the caller's secret pairs the persisted client
    # with a foreign secret; the register short-circuit hands clients a placeholder secret
    # ("dummy"), so a re-auth against a persisted public PKCE client (no stored secret) would send
    # that placeholder and the IdP 401s. Symmetrically, a caller-side client (an ephemeral mint
    # recovered from a sealed code) must authenticate the way its own registration was granted,
    # not the way the server row is configured; callers that carry no method keep the row's method
    # as before.
    if not sealed_client:
        await _hydrate_bridge_shared_client(resolved_server, request)
    server_client_wins: Final = bool(resolved_server.client_id) and not sealed_client
    resolved_client_id: Final = resolved_server.client_id if server_client_wins else client_id
    resolved_client_secret: Final = resolved_server.client_secret if server_client_wins else client_secret
    resolved_auth_method: Final = (
        resolved_server.token_endpoint_auth_method
        if server_client_wins
        else (client_token_endpoint_auth_method or resolved_server.token_endpoint_auth_method)
    )
    try:
        token_request: Final = build_upstream_oauth2_token_request(
            resolved_server,
            auth_method=resolved_auth_method,
            client_id=resolved_client_id,
            client_secret=resolved_client_secret,
            cimd_client_id=cimd_client_id,
        )
    except TokenEndpointAuthConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    bridge_identity: _BridgeAuthorizationCode | None = None
    bridge_mint_ready: _BridgeMintReady | None = None
    bridge_upstream_refresh: SecretStr | None = None
    bridge_upstream_scope: str | None = None
    refresh_request_scope: str | None = None
    is_bridge: Final = resolved_server.is_oauth_delegate and resolved_server.is_dcr_bridge

    if grant_type == "refresh_token":
        # Phase 1 for a bridge refresh: open the client's refresh envelope, re-validate the sealed
        # identity, and unwrap the real upstream refresh token BEFORE building token_data, so the exchange
        # sends the upstream token and never the envelope. A failure returns without touching the upstream.
        if is_bridge:
            prepared_refresh: Final = await prepare_bridge_refresh(request, resolved_server, refresh_token)
            if not isinstance(prepared_refresh, _BridgeRefreshReady):
                return bridge_mint_error_response(prepared_refresh)
            bridge_mint_ready = prepared_refresh.ready
            bridge_upstream_refresh = prepared_refresh.upstream_refresh_token
            bridge_upstream_scope = prepared_refresh.upstream_scope
        # A bridge server sends the unwrapped upstream refresh token recovered from the client's refresh
        # envelope above; every other server sends the client's own refresh token verbatim.
        upstream_refresh_token: Final = (
            bridge_upstream_refresh.get_secret_value() if bridge_upstream_refresh is not None else refresh_token
        )
        if not upstream_refresh_token:
            raise HTTPException(
                status_code=400,
                detail="refresh_token is required for refresh_token grant",
            )
        token_data: dict[str, str | None] = {
            "grant_type": "refresh_token",
            "refresh_token": upstream_refresh_token,
            **token_request.body,
        }
        refresh_request_scope = scope or bridge_upstream_scope
        if refresh_request_scope:
            token_data["scope"] = refresh_request_scope
        refresh_ownership = (  # rebind-ok: grant-specific branches assign one ownership value
            RefreshOwnershipProven()
            if bridge_upstream_refresh is not None
            else RefreshTokenPresented(upstream_refresh_token)
        )
    else:
        refresh_ownership = None  # rebind-ok: grant-specific branches assign one ownership value
        if not authorization_code:
            raise HTTPException(
                status_code=400,
                detail="code is required for authorization_code grant",
            )
        # Interactive dcr_bridge oauth_delegate: the client presents the gateway authorization code the
        # callback sealed. Recover the SSO user and the real upstream code from it; the upstream exchange
        # below uses the upstream code, and the mint binds the envelope to the recovered user. Bind the
        # sealed server to this request so a code minted for one bridge server cannot be spent at another.
        # A raw upstream code (scripted path) opens to None and the code is used as-is.
        bridge_identity = open_bridge_authorization_code(authorization_code)
        if bridge_identity is not None and (
            bridge_identity.mcp_server_id != resolved_server.server_id
            or (
                bridge_identity.requested_scope is not None
                and bridge_identity.expected_issuer != resolved_server.issuer
            )
        ):
            raise HTTPException(
                status_code=400,
                detail="Authorization code was issued for a different MCP server",
            )
        binding: Final = resolved_server.oauth_identity_binding
        if binding is not None and binding.mode == "enforce":
            if bridge_identity is None or not bridge_identity.oauth_nonce:
                raise HTTPException(status_code=403, detail={"error": "oauth_identity_binding_failed"})
            if request_user_id is not None and request_user_id != bridge_identity.litellm_user_id:
                raise HTTPException(status_code=403, detail={"error": "oauth_principal_mismatch"})
            if not code_verifier:
                raise HTTPException(status_code=403, detail={"error": "oauth_identity_binding_failed"})
        bridge_token_relay: Final = _dcr_bridge_relays_client_registration(resolved_server)
        if bridge_token_relay and not redirect_uri:
            raise HTTPException(
                status_code=400,
                detail=(
                    "redirect_uri is required for the authorization_code grant on this server; "
                    "send the same redirect_uri used on the authorization request"
                ),
            )
        proxy_base_url: Final = get_request_base_url(request)
        resolved_redirect_uri: Final = redirect_uri if bridge_token_relay else f"{proxy_base_url}/callback"
        token_data = {
            "grant_type": "authorization_code",
            "code": bridge_identity.upstream_code if bridge_identity else authorization_code,
            "redirect_uri": resolved_redirect_uri,
            **token_request.body,
        }
        if code_verifier:
            token_data["code_verifier"] = code_verifier
        # Phase 1 for a bridge authorization_code mint: resolve identity (the SSO user recovered above, or
        # the presented litellm key) and the envelope keys BEFORE the exchange consumes the single-use code.
        if is_bridge:
            prepared: Final = await prepare_bridge_mint(request, resolved_server, bridge_identity)
            if not isinstance(prepared, _BridgeMintReady):
                return bridge_mint_error_response(prepared)
            bridge_mint_ready = prepared

    refresh_binding: Final = resolved_server.oauth_identity_binding
    if grant_type == "refresh_token" and refresh_binding is not None and refresh_binding.mode == "enforce":
        await enforce_oauth_identity_binding(
            server=resolved_server,
            token_response={},
            litellm_user_id=request_user_id,
            grant_type=grant_type,
            refresh_ownership=refresh_ownership,
        )

    try:
        pinned_ips: Final = await validate_mcp_oauth_endpoint(token_url, resolved_server, "token")
    except SSRFError as exc:
        verbose_logger.warning(
            "Blocked OAuth token endpoint URL for server %s: %s",
            resolved_server.server_id,
            exc,
        )
        raise HTTPException(
            status_code=400,
            detail="Blocked OAuth token endpoint URL",
        ) from exc

    async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.Oauth2Check)
    try:
        response: Final = await post_mcp_oauth_endpoint(
            async_client,
            token_url,
            pinned_ips=pinned_ips,
            headers={"Accept": "application/json", **token_request.headers},
            data=token_data,
            follow_redirects=should_follow_mcp_oauth_redirects(),
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        fault: Final = classify_upstream_token_rejection(
            exc.response,
            credential_source="gateway_stored" if cimd_client_id else _token_credential_source(resolved_server),
            log_context=resolved_server.server_id,
        )
        upstream_rejected_bridge_refresh: Final = (
            is_bridge
            and grant_type == "refresh_token"
            and isinstance(fault, CallerRejected)
            and fault.code == "invalid_grant"
        )
        if upstream_rejected_bridge_refresh:
            verbose_logger.info(
                "bridge refresh: the upstream rejected the sealed refresh token for server=%s with "
                "invalid_grant (revoked or expired at the IdP); returning invalid_grant so the client "
                "re-runs authorization_code rather than an opaque upstream error",
                resolved_server.server_id,
            )
            return bridge_mint_error_response("invalid_refresh")
        return render_token_fault(fault)
    token_response = response.json()

    # Validate token response against server-configured rules before any storage.
    # This rejects tokens from wrong Slack workspaces, Atlassian orgs, etc.
    if resolved_server.token_validation and isinstance(resolved_server.token_validation, dict):
        _validate_token_response(
            token_response=require_get(_DECODED_JSON.validate_python(token_response)),
            validation_rules=resolved_server.token_validation,
            server_id=resolved_server.server_id,
        )

    # Bind the exchanged token to the LiteLLM caller BEFORE it is returned, stored, or cached, so a
    # token minted for a different upstream principal never becomes usable under the caller's user_id.
    resolved_user_id: Final = bridge_identity.litellm_user_id if bridge_identity else request_user_id
    binding_proof: Final = (
        await enforce_oauth_identity_binding(
            server=resolved_server,
            token_response=token_response,
            litellm_user_id=resolved_user_id,
            grant_type=grant_type,
            refresh_ownership=refresh_ownership,
            expected_nonce=bridge_identity.oauth_nonce if bridge_identity else None,
        )
        if isinstance(token_response, dict)
        else None
    )

    requested_scope: Final = (
        managed_code.requested_scope
        if managed_code is not None
        else bridge_identity.requested_scope
        if bridge_identity is not None
        else scope or " ".join(refresh_credential.get("scopes") or ())
        if refresh_credential
        else None
    )

    async def _store_relayed_token() -> bool:
        user_id: Final = resolved_user_id
        if not user_id:
            verbose_logger.warning(
                "exchange_token_with_server: could not resolve a LiteLLM user_id for the request, "
                "so the per-user token for server=%s was NOT stored. The authorization_code egress "
                "requires the stored token, so the client will be challenged with 401 on reconnect. "
                "Ensure the request carries a valid LiteLLM key or enabled JWT identity "
                "(x-litellm-api-key or Authorization), "
                "or store it via POST /v1/mcp/server/{id}/oauth-user-credential.",
                resolved_server.server_id,
            )
            return False
        try:
            # Identity binding above must retain the verified caller even when a write is
            # denied. Authorize persistence separately, immediately before its side effect.
            from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

            # A sealed code delegates a verified user for this authorized server. Raw
            # request credentials retain their own JWT/key restrictions during resolution.
            can_store: Final = (
                await can_store_oauth_credential(
                    request, await MCPRequestHandler.reload_admitted_user(user_id), resolved_server.server_id
                )
                if bridge_identity is not None
                else await authorize_oauth_credential_request(request, resolved_server.server_id) == user_id
            )
            if not can_store:
                verbose_logger.warning(
                    "OAuth credential storage not authorized for user=%s server=%s",
                    user_id,
                    resolved_server.server_id,
                )
                return False
            return await _store_per_user_token_server_side(
                server=resolved_server,
                user_id=user_id,
                token_response=token_response,
                identity_binding_proof=binding_proof,
                requested_scope=requested_scope,
                **({"refreshed_from": refresh_token} if grant_type == "refresh_token" else {}),
                **({"cimd_client_id": cimd_client_id} if cimd_client_id is not None else {}),
            )
        except Exception as exc:  # noqa: BLE001  # storage is best-effort, the token is still returned
            verbose_logger.warning(
                "exchange_token_with_server: server-side storage failed for user=%s server=%s: %s",
                user_id,
                resolved_server.server_id,
                exc,
            )
            return False

    credential_stored: Final = resolved_server.needs_user_oauth_token and await _store_relayed_token()

    # A DCR-bridge oauth_delegate server hands the client a gateway-bound envelope (identity plus the
    # upstream token) instead of the raw upstream token, so the one bearer both admits the caller and
    # forwards the upstream credential. Only this mode mints; every other server returns the raw token.
    if bridge_mint_ready is not None:
        if refresh_request_scope and isinstance(token_response, dict) and not token_response.get("scope"):
            token_response = {**token_response, "scope": refresh_request_scope}
        # Phase 3: seal the upstream grant into the client-held envelope; failures map through the same
        # OAuth-shaped response as the phase-1 preconditions.
        minted: Final = finish_bridge_mint(
            bridge_mint_ready, resolved_server, token_response, datetime.now(timezone.utc)
        )
        return minted if isinstance(minted, JSONResponse) else bridge_mint_error_response(minted)

    raw_access_token: Final = token_response.get("access_token") if isinstance(token_response, dict) else None
    if not isinstance(raw_access_token, str) or not raw_access_token:
        return render_token_fault(UpstreamProtocolFault(note="the upstream token response has no usable access_token"))

    result: Final = {
        "access_token": raw_access_token,
        "token_type": token_response.get("token_type", "Bearer"),
        **({"litellm_credential_stored": True} if credential_stored else {}),
    }

    if token_response.get("expires_in") is not None:
        result["expires_in"] = token_response["expires_in"]
    if token_response.get("refresh_token"):
        result["refresh_token"] = token_response["refresh_token"]
    token_fields: Final = TypeAdapter[dict[str, object]](dict[str, object]).validate_python(token_response)
    effective_scope: Final = token_fields.get("scope", requested_scope)
    if effective_scope is not None:
        result["scope"] = effective_scope

    # RFC 6749 §5.1: token responses must not be cached.
    return JSONResponse(result, headers=TOKEN_NO_CACHE_HEADERS)


class _DcrClientRegistration(LiteLLMBaseModel):
    """RFC 7591 dynamic client registration response, narrowed to the fields the gateway
    must persist to authenticate later token-endpoint calls. Extra members are ignored."""

    client_id: str
    client_secret: str | None = None
    token_endpoint_auth_method: str | None = None


class _PersistedDcrCredentials(LiteLLMBaseModel):
    dcr_issuer: str | None = None
    dcr_server_url: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    token_endpoint_auth_method: str | None = None
    redirect_uris: list[str] | None = None


def _redirect_uri_not_registered(credentials: _PersistedDcrCredentials, current_redirect_uri: str) -> bool:
    """Whether a persisted DCR client is positively known NOT to cover the current callback.

    A DCR client is bound to the redirect_uris it was registered with; if the proxy's
    resolved public origin has since changed, every authorize built for it will be
    rejected by the IdP. Clients persisted before ``redirect_uris`` was recorded (and
    admin-configured clients, which never get a recording) return False so they are
    grandfathered rather than re-registered, because re-minting a client_id orphans
    every user's refresh tokens for that server."""
    recorded: Final = credentials.redirect_uris
    if not recorded:
        return False
    return current_redirect_uri not in recorded


def _get_persisted_dcr_credentials(credentials: object) -> _PersistedDcrCredentials | None:
    if not credentials:
        return None
    try:
        return (
            _PersistedDcrCredentials.model_validate_json(credentials)
            if isinstance(credentials, str)
            else _PersistedDcrCredentials.model_validate(credentials)
        )
    except ValidationError:
        return None


def _decrypt_persisted_dcr_credential(value: str | None, key: str) -> str | None:
    if value is None:
        return None
    return decrypt_value_helper(
        value=value,
        key=key,
        exception_type="debug",
        return_original_value=True,
    )


def _apply_persisted_dcr_credentials(mcp_server: MCPServer, credentials: _PersistedDcrCredentials) -> bool:
    if not oauth_client_registration_matches(
        credentials.dcr_issuer, credentials.dcr_server_url, mcp_server.issuer, mcp_server.url
    ):
        return False
    client_id: Final = _decrypt_persisted_dcr_credential(credentials.client_id, "client_id")
    if not client_id:
        return False
    mcp_server.dcr_issuer = credentials.dcr_issuer  # rebind-ok: publish through the existing bool hydration contract
    mcp_server.dcr_server_url = credentials.dcr_server_url  # rebind-ok: retain binding in database-free shared state
    mcp_server.client_id = client_id
    mcp_server.client_secret = _decrypt_persisted_dcr_credential(credentials.client_secret, "client_secret")
    mcp_server.token_endpoint_auth_method = credentials.token_endpoint_auth_method
    return True


async def _load_store_dcr_credentials(
    mcp_server: MCPServer, *, for_write: bool = False
) -> _PersistedDcrCredentials | None:
    """DCR client persisted in the server-scoped OAuth-client store for a config-declared server
    (which has no LiteLLM_MCPServerTable row). Returns None when the store has no usable client_id
    or the DB is unreachable. ``for_write`` reads the primary and raises on a failed lookup, so a save
    cannot mistake a lagging or unreachable database for an absent client."""
    from litellm.proxy.mcp_server.db import (  # noqa: PLC0415  # avoids circular import
        get_mcp_server_oauth_client_credentials,
    )
    from litellm.proxy.utils import get_prisma_client_or_throw  # noqa: PLC0415  # avoids circular import

    try:
        prisma_client = get_prisma_client_or_throw("Database not connected. Cannot read MCP OAuth client registration.")
        blob: Final = await get_mcp_server_oauth_client_credentials(
            prisma_client=prisma_client, server_id=mcp_server.server_id, use_writer=for_write
        )
    except Exception as exc:  # noqa: BLE001  # best-effort read; DB may be unreachable
        if for_write:
            raise
        verbose_logger.debug(
            "register_client_with_server: failed to read stored DCR client for server_id=%s: %s",
            mcp_server.server_id,
            exc,
        )
        return None

    credentials: Final = _get_persisted_dcr_credentials(blob)
    if credentials is None or not credentials.client_id:
        return None
    return credentials


async def hydrate_config_dcr_clients(servers: Sequence[MCPServer]) -> bool:
    from litellm.proxy.mcp_server.db import (  # noqa: PLC0415  # avoids circular import
        get_mcp_server_oauth_client_credentials_by_id,
    )
    from litellm.proxy.utils import get_prisma_client_or_throw  # noqa: PLC0415  # avoids circular import

    candidates: Final = tuple(server for server in servers if not server.client_id)
    if not candidates:
        return True
    try:
        prisma_client: Final = get_prisma_client_or_throw(
            "Database not connected. Cannot read MCP OAuth client registration."
        )
        stored: Final = await get_mcp_server_oauth_client_credentials_by_id(
            prisma_client, tuple(server.server_id for server in candidates)
        )
    except Exception as exc:  # noqa: BLE001  # configuration hydration is best effort
        verbose_logger.debug("Failed to read stored MCP OAuth clients: %s", exc)
        return False

    had_error = False  # rebind-ok: accumulate best-effort credential hydration failures
    for server in candidates:
        if server.client_id:
            continue
        try:
            credentials = _get_persisted_dcr_credentials(stored.get(server.server_id))
            if (
                credentials is not None
                and credentials.client_id
                and _apply_persisted_dcr_credentials(server, credentials)
            ):
                verbose_logger.debug(
                    "hydrated persisted DCR client onto config MCP server server_id=%s", server.server_id
                )
        except Exception as exc:  # noqa: BLE001  # one bad client must not block other servers
            had_error = True
            verbose_logger.debug(
                "load_servers_from_config: failed to hydrate DCR client for server_id=%s: %s", server.server_id, exc
            )
    return not had_error


async def _resolve_persisted_dcr_client(
    mcp_server: MCPServer,
    *,
    for_write: bool = False,
) -> tuple[Optional["LiteLLM_MCPServerTable"], _PersistedDcrCredentials | None]:
    """Resolve a server's persisted DCR client using the same two-level rule the write path uses, so
    read and write always agree. First, whether the server HAS a LiteLLM_MCPServerTable row: a row is
    always resolved to that row and the store is never consulted for a server that has a row, so a
    caller-chosen server_id colliding with a config-declared server cannot inherit that config
    server's client, and a row that exists but carries no usable client_id yields (row, None) rather
    than a store fallback. Second, among rowless servers: a config-declared server keeps its client in
    the server-scoped store, while a rowless non-config server is a throwaway temp/session server with
    no persisted client. Returns (row_or_None, credentials_or_None); the row is only needed by the
    reuse path to refresh the registry for a DB-declared server.

    ``for_write`` is for the caller about to save a client: the row comes from the primary, so the save is
    neither conditioned on nor merged into a stale copy, and a failed read raises."""
    from litellm.proxy.mcp_server.db import get_mcp_server  # noqa: PLC0415  # avoids circular import
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # avoids circular import
        global_mcp_server_manager,
    )
    from litellm.proxy.utils import get_prisma_client_or_throw  # noqa: PLC0415  # avoids circular import

    try:
        prisma_client = get_prisma_client_or_throw("Database not connected. Cannot read MCP OAuth client registration.")
        row: Final = await get_mcp_server(
            prisma_client=prisma_client, server_id=mcp_server.server_id, use_writer=for_write
        )
    except Exception as exc:  # noqa: BLE001  # best-effort read; DB may be unreachable
        if for_write:
            raise
        verbose_logger.debug(
            "register_client_with_server: failed to read persisted DCR client for server_id=%s: %s",
            mcp_server.server_id,
            exc,
        )
        return None, None

    if row is not None:
        if row.url != mcp_server.url or (row.issuer and mcp_server.issuer and row.issuer != mcp_server.issuer):
            return row, None
        credentials: Final = _get_persisted_dcr_credentials(row.credentials)
        if credentials is not None and credentials.client_id:
            return row, credentials
        return row, None
    if global_mcp_server_manager.is_config_declared_server(mcp_server.server_id):
        return None, await _load_store_dcr_credentials(mcp_server, for_write=for_write)
    return None, None


async def _reuse_persisted_dcr_client_if_available(
    mcp_server: MCPServer, current_redirect_uri: str | None = None, *, for_write: bool = False
) -> bool:
    persisted_mcp_server, credentials = await _resolve_persisted_dcr_client(mcp_server, for_write=for_write)
    if credentials is None:
        return False
    if current_redirect_uri is not None and _redirect_uri_not_registered(credentials, current_redirect_uri):
        verbose_logger.debug(
            "register_client_with_server: not reusing persisted DCR client for server_id=%s; its registered "
            "redirect_uris=%s do not include the current callback %s. The operator-facing warning for this "
            "re-registration event is emitted once by _persisted_dcr_redirect_uri_is_stale.",
            mcp_server.server_id,
            credentials.redirect_uris,
            current_redirect_uri,
        )
        return False
    if not _apply_persisted_dcr_credentials(mcp_server, credentials):
        return False

    await _refresh_persisted_dcr_server(persisted_mcp_server)
    return bool(mcp_server.client_id)


async def _refresh_persisted_dcr_server(persisted_server: Optional["LiteLLM_MCPServerTable"]) -> None:
    if persisted_server is not None and persisted_server.approval_status != "draft":
        from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # avoids circular import
            global_mcp_server_manager,
        )

        try:
            await global_mcp_server_manager.update_server(persisted_server)
        except Exception as exc:  # noqa: BLE001  # best-effort registry refresh
            verbose_logger.warning(
                "register_client_with_server: failed to refresh persisted DCR client registration for server_id=%s: %s",
                persisted_server.server_id,
                exc,
            )


async def _persisted_dcr_redirect_uri_is_stale(mcp_server: MCPServer, current_redirect_uri: str) -> bool:
    """Whether the server's persisted DCR client is bound to redirect_uris that no longer
    cover the current proxy callback, meaning authorize is guaranteed to fail IdP-side.

    Consulted when the in-memory server already carries a hydrated client_id, which
    otherwise short-circuits registration before any redirect check can run. Servers
    without a persisted DCR recording (admin-configured client_id, or registered before
    redirect_uris were recorded) are never reported stale."""
    _, credentials = await _resolve_persisted_dcr_client(mcp_server)
    if credentials is None:
        return False
    if not _redirect_uri_not_registered(credentials, current_redirect_uri):
        return False
    verbose_logger.warning(
        "register_client_with_server: persisted DCR client for server_id=%s is registered with redirect_uris=%s "
        "which do not include the current callback %s (proxy origin changed); registering a replacement client. "
        "Users previously signed in to this server will need to re-authenticate.",
        mcp_server.server_id,
        credentials.redirect_uris,
        current_redirect_uri,
    )
    return True


DcrRegistrationPersistenceResult = Literal["persisted", "reused", "skipped", "failed"]
_UPSTREAM_CLIENT_MANAGEMENT_KEYS: Final = frozenset(
    {"client_secret", "client_secret_expires_at", "registration_access_token", "registration_client_uri"}
)

_UPSTREAM_REGISTRATION: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _without_upstream_client_management(registration: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in registration.items() if key not in _UPSTREAM_CLIENT_MANAGEMENT_KEYS}


async def _reuse_winning_dcr_client(mcp_server: MCPServer, current_redirect_uri: str | None = None) -> bool:
    """After a save lost to another sign-in, adopt the winner's client. The primary is read first so a
    lagging replica cannot hide the winner; when the primary cannot be read, the replica copy may still
    answer, and a replica without the winner ends in the same failed save as an unreachable primary."""
    try:
        return await _reuse_persisted_dcr_client_if_available(mcp_server, current_redirect_uri, for_write=True)
    except Exception as exc:  # noqa: BLE001  # the primary dropped after the losing save; try the replica
        verbose_logger.debug(
            "register_client_with_server: primary read of the winning DCR client failed for server_id=%s, "
            "reading the replica: %s",
            mcp_server.server_id,
            exc,
        )
        return await _reuse_persisted_dcr_client_if_available(mcp_server, current_redirect_uri)


async def _persist_dcr_client_registration(
    mcp_server: MCPServer,
    registration_response: object,
    current_redirect_uri: str,
    *,
    replace_stale_client: bool = True,
) -> DcrRegistrationPersistenceResult:
    """Persist the dynamically registered OAuth client (RFC 7591) to its single home: the server's
    ``LiteLLM_MCPServerTable`` row when it has one, otherwise the server-scoped store when the server
    is config-declared. A rowless server that is not config-declared is a throwaway temp/session
    server, so its client is overlaid in memory only and not persisted.

    The interactive authorization_code flow mints a ``client_id`` via Dynamic Client
    Registration that discovery cannot re-derive; without persisting it the autonomous
    ``refresh_token`` grant has no client identity, so an expired access token forces a
    full re-authorization instead of a silent refresh. Mirrors the ``encrypt_credentials``
    write that ``client_credentials`` and token exchange already use. Failures are logged,
    never raised here: the registration endpoint rejects a failed persistence result.

    Whoever connects first mints the server's one shared client, admin or not, because the
    ``refresh_token`` grant of every later user runs under it. Only a caller with
    ``replace_stale_client`` may replace a client whose recorded ``redirect_uris`` miss the
    current callback or overwrite the store; everyone else inserts only when the store is still
    empty and otherwise adopts whatever a concurrent registration persisted first.

    The client-forwarded token modes (``true_passthrough`` / ``oauth_delegate``) are skipped
    unless the server is a DCR bridge: the caller holds the upstream token and the gateway holds
    no OAuth client identity for these servers, so persisting would stamp ``oauth2_flow`` and a
    ``client_id`` onto a server whose mode promises the gateway stores nothing. A DCR bridge is
    the exception by design: its gateway-hosted sign-in registers one shared client bound to the
    gateway ``/callback`` (the same app an admin may enter by hand), and that client must survive
    for every later caller's authorize and token exchange. ``oauth2_flow`` is still never stamped
    on a client-forwarded row.

    ``redirect_uris`` records what the client is bound to so a later origin change can be
    detected as a positive mismatch and trigger re-registration instead of stranding the
    server on IdP-side redirect_uri rejections. ``client_secret`` and
    ``token_endpoint_auth_method`` are written explicitly (None when absent) because
    ``update_mcp_server`` merges credential blobs: a re-registered public client must not
    inherit the previous client's secret or auth method.
    """
    if mcp_server.is_client_forwarded_token and not mcp_server.is_dcr_bridge:
        return "skipped"

    try:
        registration: Final = _DcrClientRegistration.model_validate(registration_response)
    except ValidationError as exc:
        verbose_logger.warning(
            "register_client_with_server: DCR response has no usable client_id for server_id=%s; "
            "client registration not persisted (%s)",
            mcp_server.server_id,
            exc,
        )
        return "failed"

    token_endpoint_auth_method: Final = (
        "client_secret_basic" if registration.token_endpoint_auth_method == "client_secret_basic" else None
    )
    credentials: Final[MCPCredentials] = {
        "client_id": registration.client_id,
        "client_secret": registration.client_secret,
        "token_endpoint_auth_method": token_endpoint_auth_method,
        "redirect_uris": [current_redirect_uri],
        "dcr_issuer": mcp_server.issuer,
        "dcr_server_url": mcp_server.url,
    }

    from litellm.proxy._types import UpdateMCPServerRequest  # noqa: PLC0415
    from litellm.proxy.mcp_server.db import (  # noqa: PLC0415  # avoids circular import
        McpIdentifierConflict,
        McpInvalidIdentityBinding,
        create_mcp_server_oauth_client_credentials_if_absent,
        update_mcp_server,
        upsert_mcp_server_oauth_client_credentials,
    )
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415
        global_mcp_server_manager,
    )
    from litellm.proxy.utils import get_prisma_client_or_throw  # noqa: PLC0415

    try:
        prisma_client: Final = get_prisma_client_or_throw(
            "Database not connected. Cannot persist MCP OAuth client registration."
        )
    except HTTPException:
        # This getter only raises when no database is configured. The existing single-process
        # temporary-session mode keeps registrations in memory; database write errors below fail.
        _apply_persisted_dcr_credentials(mcp_server, _PersistedDcrCredentials.model_validate(credentials))
        return "persisted"

    try:
        stored, latest_credentials = await _resolve_persisted_dcr_client(mcp_server, for_write=True)
        if stored is not None and (
            stored.url != mcp_server.url
            or stored.auth_type != mcp_server.auth_type
            or (stored.issuer and mcp_server.issuer and stored.issuer != mcp_server.issuer)
        ):
            return "failed"
        if latest_credentials is not None and not replace_stale_client:
            if not _apply_persisted_dcr_credentials(mcp_server, latest_credentials):
                return "failed"
            await _refresh_persisted_dcr_server(stored)
            return "reused"
        if (
            latest_credentials is not None
            and not _redirect_uri_not_registered(latest_credentials, current_redirect_uri)
            and _apply_persisted_dcr_credentials(mcp_server, latest_credentials)
        ):
            await _refresh_persisted_dcr_server(stored)
            return "reused"
        stamped_flow: Final[Literal["authorization_code"] | None] = (
            None if mcp_server.is_client_forwarded_token else "authorization_code"
        )
        updated_row: Final = await update_mcp_server(
            prisma_client=prisma_client,
            data=(
                UpdateMCPServerRequest(
                    server_id=mcp_server.server_id,
                    credentials=credentials,
                    oauth2_flow=stamped_flow,
                    token_url=mcp_server.token_url,
                )
                if mcp_server.token_url
                else UpdateMCPServerRequest(
                    server_id=mcp_server.server_id,
                    credentials=credentials,
                    oauth2_flow=stamped_flow,
                )
            ),
            touched_by="mcp_oauth_dcr",
            expected_updated_at=stored.updated_at if stored else None,
        )
        if isinstance(updated_row, McpInvalidIdentityBinding):
            return "failed"
        if updated_row is not None and not isinstance(updated_row, McpIdentifierConflict):
            await _refresh_persisted_dcr_server(updated_row)
            _apply_persisted_dcr_credentials(mcp_server, _PersistedDcrCredentials.model_validate(credentials))
            return "persisted"
        if stored is not None:
            return "reused" if await _reuse_winning_dcr_client(mcp_server, current_redirect_uri) else "failed"
        if global_mcp_server_manager.is_config_declared_server(mcp_server.server_id):
            if replace_stale_client:
                await upsert_mcp_server_oauth_client_credentials(
                    prisma_client=prisma_client,
                    server_id=mcp_server.server_id,
                    credentials=credentials,
                )
            elif not await create_mcp_server_oauth_client_credentials_if_absent(
                prisma_client=prisma_client,
                server_id=mcp_server.server_id,
                credentials=credentials,
            ):
                return "reused" if await _reuse_winning_dcr_client(mcp_server) else "failed"
        _apply_persisted_dcr_credentials(mcp_server, _PersistedDcrCredentials.model_validate(credentials))
        return "persisted"
    except Exception as exc:  # noqa: BLE001
        verbose_logger.warning(
            "register_client_with_server: failed to persist DCR client registration for server_id=%s: %s",
            mcp_server.server_id,
            exc,
        )
        return "failed"


def client_supplied_redirect_uris(value: object) -> list[str] | None:
    """RFC 7591 redirect_uris must be a non-empty array of URI strings. Any other shape (not a list,
    an empty list, or a list holding a non-string or empty-string element) yields None so every
    register arm falls back to the gateway callback instead of echoing a malformed value back to the
    client as its redirect_uris. The redirect actually used is trust-validated later at /authorize by
    validate_trusted_redirect_uri; this guard only keeps the client-facing echo well-typed."""
    if not isinstance(value, list) or not value:
        return None
    uris: Final = [uri for uri in value if isinstance(uri, str) and uri]
    return uris if len(uris) == len(value) else None


_CLIENT_APPLICATION_TYPE: Final[TypeAdapter[Literal["native", "web"] | None]] = TypeAdapter(
    Literal["native", "web"] | None
)


def client_supplied_application_type(value: object) -> Literal["native", "web"] | None:
    try:
        return _CLIENT_APPLICATION_TYPE.validate_python(value)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail="application_type must be native or web") from exc


async def _post_dcr_registration(
    registration_url: str,
    register_data: Mapping[str, object],
    server: MCPServer,
) -> httpx.Response:
    """POST an RFC 7591 registration to the upstream and return its response, relaying a classified
    upstream rejection instead of a generic 500 and failing loud on an absent response."""
    try:
        pinned_ips: Final = await validate_mcp_oauth_endpoint(registration_url, server, "registration")
    except SSRFError as exc:
        verbose_logger.warning(
            "Blocked OAuth registration endpoint URL for server %s: %s",
            server.server_id,
            exc,
        )
        raise HTTPException(
            status_code=400,
            detail="Blocked OAuth registration endpoint URL",
        ) from exc

    headers: Final = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.Oauth2Register)
    try:
        response: Final = await post_mcp_oauth_endpoint(
            async_client,
            registration_url,
            pinned_ips=pinned_ips,
            headers=headers,
            json=register_data,
            follow_redirects=should_follow_mcp_oauth_redirects(),
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        fault: Final = classify_upstream_dcr_rejection(exc.response, log_context=server.server_id)
        if exc.response.status_code in (401, 403):
            _raise_if_client_missing(server)
        status_code, detail = dcr_fault_detail(fault)
        raise HTTPException(status_code=status_code, detail=detail) from exc
    return response


class EphemeralDcrClient(LiteLLMBaseModel):
    """A DCR client minted for a single authorize round trip and never stored by the gateway."""

    model_config = ConfigDict(frozen=True)
    client_id: str = Field(min_length=1)
    client_secret: str | None = None
    token_endpoint_auth_method: MCPTokenEndpointAuthMethod | None = None


_EPHEMERAL_DCR_CLIENT_CACHE: Final = InMemoryCache(default_ttl=_OAUTH_STATE_COOKIE_TTL_SECONDS)
_EPHEMERAL_DCR_MINT_LOCKS: Final[dict[str, asyncio.Lock]] = {}


async def mint_ephemeral_dcr_client(request: Request, mcp_server: MCPServer) -> EphemeralDcrClient | None:
    """Mint a throwaway OAuth client via the upstream's RFC 7591 registration endpoint for a
    client-forwarded-token server whose authorize arrived with no client_id. Returns ``None`` when
    the upstream exposes no registration endpoint, so the caller keeps its existing failure path.
    The minted client is deliberately not persisted anywhere: ``true_passthrough`` /
    ``oauth_delegate`` require the gateway to hold no OAuth client identity, so it survives only in
    the encrypted OAuth state and the sealed authorization code the callback forwards.

    Reloading the authorize page or retrying a flow must not register a fresh upstream client every
    time (an OAuth client identifies the application, not the user, so reuse is semantically
    correct). A per-process TTL cache bounded to the OAuth state cookie's lifetime dedupes the mint
    per (server, gateway origin), and a per-server lock single-flights concurrent mints (the
    ``_OAUTH_METADATA_FETCH_LOCKS`` pattern; keyed by server_id alone so the lock registry stays
    bounded by the server count even when the request origin varies) so parallel authorize requests
    cannot each register an upstream client; the cache stamps nothing onto the server record and
    correctness never depends on it because the sealed state carries the client through the flow."""
    registration_url: Final = mcp_server.effective_registration_url
    if registration_url is None:
        return None
    request_base_url: Final = get_request_base_url(request)
    cache_key: Final = f"mcp_ephemeral_dcr_client:{mcp_server.server_id}:{request_base_url}:{registration_url}"
    cached: Final = _EPHEMERAL_DCR_CLIENT_CACHE.get_cache(cache_key)
    if isinstance(cached, EphemeralDcrClient):
        return cached
    lock: Final = _EPHEMERAL_DCR_MINT_LOCKS.setdefault(mcp_server.server_id, asyncio.Lock())
    async with lock:
        cached_after_wait: Final = _EPHEMERAL_DCR_CLIENT_CACHE.get_cache(cache_key)
        if isinstance(cached_after_wait, EphemeralDcrClient):
            return cached_after_wait
        register_data: Final[dict[str, object]] = {
            "client_name": mcp_server.server_name or mcp_server.server_id,
            "redirect_uris": [f"{request_base_url}/callback"],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        }
        response: Final = await _post_dcr_registration(
            registration_url=registration_url,
            register_data=register_data,
            server=mcp_server,
        )
        try:
            registration: Final = _DcrClientRegistration.model_validate_json(response.text)
        except ValidationError as exc:
            raise HTTPException(
                status_code=502,
                detail="MCP upstream registration endpoint returned no usable client_id",
            ) from exc
        if not registration.client_id:
            raise HTTPException(
                status_code=502,
                detail="MCP upstream registration endpoint returned no usable client_id",
            )
        minted: Final = EphemeralDcrClient(
            client_id=registration.client_id,
            client_secret=registration.client_secret,
            token_endpoint_auth_method=normalize_token_endpoint_auth_method(registration.token_endpoint_auth_method),
        )
        _EPHEMERAL_DCR_CLIENT_CACHE.set_cache(cache_key, minted)
        return minted


async def resolve_ephemeral_dcr_client(
    request: Request,
    mcp_server: MCPServer,
    code_challenge: str | None,
    code_challenge_method: str | None,
    redirect_uri: str,
) -> EphemeralDcrClient | None:
    """The single owner of the gateway-side mint policy for a clientless authorize. Returns
    ``None`` for servers whose mode does not permit gateway minting and for upstreams without a
    registration endpoint, so those callers keep their existing failure paths: plain ``oauth2``
    keeps its persisted-client contract, and the interactive ``oauth_delegate`` dcr_bridge
    sign-in has its own sealed-identity flow. ``true_passthrough`` mints regardless of the
    ``dcr_bridge`` flag (the UI creates passthrough servers with the flag on by default): a
    minted flow runs the bridge short-circuit arm, while the relay front door remains for
    external clients that registered themselves. Flows that could never succeed fail loud
    before any upstream registration: a missing ``authorization_url``, a downgraded PKCE pair
    (without S256 the sealed code would be bearer-redeemable by any authenticated caller who
    intercepts the redirect), or an untrusted ``redirect_uri`` (a rejected redirect must not be
    usable to generate orphan IdP clients)."""
    if not (mcp_server.is_true_passthrough or (mcp_server.is_oauth_delegate and not mcp_server.is_dcr_bridge)):
        return None
    if mcp_server.upstream_resource_metadata_url or mcp_server.effective_authorization_url is not None:
        _require_s256_pkce(code_challenge, code_challenge_method)
        validate_trusted_redirect_uri(request, redirect_uri)
    resolved: Final = (
        await _server_with_oauth_endpoints(mcp_server, _register_flow_needed_endpoint)
        if mcp_server.upstream_resource_metadata_url
        else mcp_server
    )
    if resolved.effective_authorization_url is None:
        raise HTTPException(
            status_code=400,
            detail="MCP server authorization url is not set",
        )
    return await mint_ephemeral_dcr_client(request, resolved)


def _register_flow_needed_endpoint(mcp_server: MCPServer) -> str | None:
    """The register flow's deferred-discovery join gate. A DCR bridge with no admin-configured
    client can only register callers through the upstream's registration endpoint
    (``oauth_endpoints_unresolved`` keeps its discovery slot armed for exactly this shape), so
    the flow must keep joining discovery while registration is still missing instead of silently
    degrading to the dummy short-circuit. Delegated browser sign-in also needs a temporary client."""
    if mcp_server.needs_registration_discovery:
        return None
    return mcp_server.effective_authorization_url


def _token_flow_needed_endpoint(mcp_server: MCPServer) -> str | None:
    """The token exchange's deferred-discovery join gate. The exchange's relay-vs-callback arm
    (:func:`_dcr_bridge_relays_client_registration`) reads the registration url, so a clientless
    DCR bridge rebuilt without its discovered registration endpoint must keep joining discovery
    even when the token url already resolves; skipping it would select the gateway-callback arm
    and the upstream would reject the code over a redirect_uri mismatch. Every other shape only
    needs the token url."""
    if mcp_server.is_dcr_bridge and not mcp_server.client_id and mcp_server.effective_registration_url is None:
        return None
    return mcp_server.effective_token_url


async def register_client_with_server(
    request: Request,
    mcp_server: MCPServer,
    client_name: str,
    grant_types: Sequence[object] | None,
    response_types: Sequence[object] | None,
    token_endpoint_auth_method: str | None,
    fallback_client_id: str | None = None,
    replace_stale_client: bool = False,
    client_redirect_uris: list[str] | None = None,
    client_application_type: Literal["native", "web"] | None = None,
):
    raise_if_not_oauth2(mcp_server)
    request_base_url: Final = get_request_base_url(request)
    current_redirect_uri: Final = f"{request_base_url}/callback"
    client_facing_redirect_uris: Final = client_redirect_uris or [current_redirect_uri]
    dummy_return: Final = {
        "client_id": fallback_client_id or mcp_server.server_name,
        "client_secret": "dummy",
        "redirect_uris": client_facing_redirect_uris,
    }

    resolved_server: Final = await _server_with_oauth_endpoints(mcp_server, _register_flow_needed_endpoint)
    client_matches: Final = oauth_client_registration_matches(
        resolved_server.dcr_issuer, resolved_server.dcr_server_url, resolved_server.issuer, resolved_server.url
    )
    if (
        resolved_server.client_id
        and client_matches
        and not (
            replace_stale_client
            and resolved_server.registration_url
            and await _persisted_dcr_redirect_uri_is_stale(resolved_server, current_redirect_uri)
        )
    ):
        return dummy_return

    if await _reuse_persisted_dcr_client_if_available(
        resolved_server,
        current_redirect_uri=current_redirect_uri if replace_stale_client else None,
    ):
        return dummy_return

    if resolved_server.effective_registration_url is None:
        _raise_if_client_missing(resolved_server)
    if resolved_server.effective_authorization_url is None:
        raise HTTPException(
            status_code=400,
            detail=_endpoint_not_configured_detail(
                resolved_server,
                "authorization url",
                "set Authorization URL and Token URL manually",
                "set Issuer to discover them from the identity provider (RFC 8414)",
            ),
        )

    cimd_client_id: Final = get_cimd_client_id(resolved_server)
    if cimd_client_id:
        return {
            "client_id": cimd_client_id,
            "token_endpoint_auth_method": "none",
            "redirect_uris": client_facing_redirect_uris,
        }
    registration_url: Final = resolved_server.effective_registration_url
    if registration_url is None:
        if resolved_server.client_id_metadata_document_supported and resolved_server.is_gateway_managed_oauth2:
            raise HTTPException(
                status_code=400,
                detail="CIMD requires a stable HTTPS PROXY_BASE_URL and public-client authentication; "
                "configure these or provide a pre-registered OAuth client",
            )
        return dummy_return

    bridge_relay: Final = _register_relays_bridge_client(resolved_server)
    if bridge_relay and not client_redirect_uris:
        raise HTTPException(
            status_code=400,
            detail="redirect_uris is required to register a client with this server",
        )

    shared_client_persistable: Final = replace_stale_client or configured_proxy_base_url() is not None
    if not bridge_relay and not shared_client_persistable:
        verbose_logger.warning(
            "register_client_with_server: PROXY_BASE_URL is not set, so the OAuth client minted for "
            "server_id=%s is not kept as the server's shared client and token refresh will need a "
            "re-authorization; set PROXY_BASE_URL or connect the server once as a proxy admin.",
            resolved_server.server_id,
        )
    register_data: Final[Mapping[str, object]] = (
        {
            "client_name": "LiteLLM Proxy",
            "redirect_uris": [current_redirect_uri],
            "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"],
            "token_endpoint_auth_method": "none",
        }
        if shared_client_persistable and not replace_stale_client and not bridge_relay
        else {
            **(
                {"application_type": client_application_type}
                if bridge_relay and client_application_type is not None
                else {}
            ),
            "client_name": client_name,
            "redirect_uris": client_redirect_uris if bridge_relay else [current_redirect_uri],
            "grant_types": grant_types or (["authorization_code", "refresh_token"] if bridge_relay else []),
            "response_types": response_types or (["code"] if bridge_relay else []),
            "token_endpoint_auth_method": token_endpoint_auth_method or ("none" if bridge_relay else ""),
        }
    )
    response: Final = await _post_dcr_registration(
        registration_url=registration_url,
        register_data=register_data,
        server=resolved_server,
    )

    token_response: Final = _DECODED_JSON.validate_python(response.json())
    persistence_result: Final = (
        await _persist_dcr_client_registration(
            resolved_server, token_response, current_redirect_uri, replace_stale_client=replace_stale_client
        )
        if shared_client_persistable and not bridge_relay
        else None
    )
    if persistence_result == "reused":
        return dummy_return
    if persistence_result == "failed":
        raise HTTPException(status_code=503, detail="OAuth client registration could not be saved; retry authorization")
    shared_client_response: Final[object] = (
        _without_upstream_client_management(_UPSTREAM_REGISTRATION.validate_python(token_response))
        if persistence_result == "persisted" and not replace_stale_client and isinstance(token_response, dict)
        else token_response
    )
    bound_response: Final[object] = (
        {
            **_UPSTREAM_REGISTRATION.validate_python(token_response),
            "dcr_issuer": resolved_server.issuer,
            "dcr_server_url": resolved_server.url,
            "dcr_redirect_uris": [current_redirect_uri],
        }
        if persistence_result == "persisted" and replace_stale_client
        else shared_client_response
    )
    client_response: Final[object] = (
        {**unpackable_mapping(bound_response), "redirect_uris": client_facing_redirect_uris}
        if client_redirect_uris and not bridge_relay
        else bound_response
    )
    return JSONResponse(client_response)


@router.get("/authorize/mcp-session")
@public_catalog_operation
async def authorize_mcp_session(
    request: Request,
    redirect_uri: str,
    client_id: str,
    state: str = "",
    code_challenge: str | None = None,
    code_challenge_method: str | None = None,
    response_type: str | None = None,
    resource: str | None = None,
    scope: str | None = None,
) -> Response:
    return aggregate_authorize(
        request=request,
        client_id=client_id,
        redirect_uri=redirect_uri,
        state=state,
        code_challenge=code_challenge,
        code_challenge_method=code_challenge_method,
        response_type=response_type,
        session_user_id=await _session_cookie_user_id(request),
        resource=resource,
        scope=scope,
    )


@router.get("/{mcp_server_name}/authorize")
@router.get("/authorize")
@public_catalog_operation
async def authorize(
    request: Request,
    redirect_uri: str,
    client_id: str | None = None,
    state: str = "",
    mcp_server_name: str | None = None,
    code_challenge: str | None = None,
    code_challenge_method: str | None = None,
    response_type: str | None = None,
    scope: str | None = None,
    resource: str | None = None,
    team: str | None = None,
):
    # Redirect to real OAuth provider with PKCE support
    if mcp_server_name is None and client_id and is_gateway_dcr_client_id(client_id):
        if is_proxy_api_resource(request, resource):
            return await native_client_authorize(
                request=request,
                client_id=client_id,
                redirect_uri=redirect_uri,
                state=state,
                code_challenge=code_challenge,
                code_challenge_method=code_challenge_method,
                response_type=response_type,
                session_user_id=await _session_cookie_user_id(request),
                lookup_consent_teams=lookup_consent_teams,
                lookup_teams_from_database=lookup_consent_teams_from_database,
                lookup_hosted_redirect_origin=_connected_moyai_url,
                team_hint=team,
            )
        return aggregate_authorize(
            request=request,
            client_id=client_id,
            redirect_uri=redirect_uri,
            state=state,
            code_challenge=code_challenge,
            code_challenge_method=code_challenge_method,
            response_type=response_type,
            session_user_id=await _session_cookie_user_id(request),
            resource=resource,
            scope=scope,
        )

    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    lookup_name: Final[str | None] = mcp_server_name or client_id
    client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)
    mcp_server = await global_mcp_server_manager.catalog.resolve(lookup_name, client_ip) if lookup_name else None
    if mcp_server is None and mcp_server_name is None:
        mcp_server = _resolve_oauth2_server_for_root_endpoints(client_ip=client_ip)
    if mcp_server is None:
        raise HTTPException(status_code=404, detail="MCP server not found")
    raise_if_not_oauth2(mcp_server)
    # Use server's stored client_id when caller doesn't supply one.
    # Raise a clear error instead of passing an empty string — an empty
    # client_id would silently produce a broken authorization URL.
    resolved_client_id: Final[str] = mcp_server.client_id or client_id or ""
    if not resolved_client_id:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "client_id is required but was not supplied and is not "
                "stored on the MCP server record. Provide client_id as a query "
                "parameter or configure it on the server."
            },
        )
    return await authorize_with_server(
        request=request,
        mcp_server=mcp_server,
        client_id=resolved_client_id,
        redirect_uri=redirect_uri,
        state=state,
        code_challenge=code_challenge,
        code_challenge_method=code_challenge_method,
        response_type=response_type,
        scope=scope,
    )


@router.post("/{mcp_server_name}/token")
@router.post("/token")
@public_catalog_operation
async def token_endpoint(
    request: Request,
    grant_type: str = Form(...),
    code: str = Form(None),
    redirect_uri: str = Form(None),
    client_id: str | None = Form(None),
    client_secret: str | None = Form(None),
    code_verifier: str = Form(None),
    refresh_token: str | None = Form(None),
    scope: str | None = Form(None),
    resource: str | None = Form(None),
    subject_token: str | None = Form(None),
    subject_token_type: str | None = Form(None),
    requested_token_type: str | None = Form(None),
    assertion: str | None = Form(None),
    mcp_server_name: str | None = None,
):
    """
    Accept the authorization code from client and exchange it for OAuth token.
    Supports PKCE flow by forwarding code_verifier to upstream provider.

    1. Call the token endpoint with PKCE parameters
    2. Store the user's token in the db - and generate a LiteLLM virtual key
    3. Return the token
    4. Return a virtual key in this response
    """
    presented_client_id: Final = client_id or basic_client_id(request.headers.get("authorization"))
    if presented_client_id is None:
        raise HTTPException(
            status_code=400, detail={"error": "invalid_request", "error_description": "client_id is required"}
        )
    if mcp_server_name is None and (
        is_gateway_dcr_client_id(presented_client_id) or grant_type == JWT_BEARER_GRANT_TYPE
    ):
        from litellm.proxy.proxy_server import (  # noqa: PLC0415  # circular import at module load
            master_key,
            mcp_state_cache,
        )

        return await aggregate_token(
            request=request,
            grant_type=grant_type,
            code=code,
            redirect_uri=redirect_uri,
            client_id=presented_client_id,
            code_verifier=code_verifier,
            refresh_token=refresh_token,
            master_key=master_key,
            reload_user=reload_active_user_by_id,
            cache=mcp_state_cache,
            resource=resource,
            mint_proxy_credential=mint_proxy_credential,
            subject_token=subject_token,
            subject_token_type=subject_token_type,
            requested_token_type=requested_token_type,
            exchange_subject_token=exchange_idp_subject_token,
            assertion=assertion,
            client_secret=client_secret,
            redeem_assertion=redeem_id_jag_assertion,
            lookup_hosted_redirect_origin=_connected_moyai_url,
        )

    lookup_name: Final = mcp_server_name or presented_client_id
    client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)
    mcp_server = _resolve_mcp_server_by_name_or_id(lookup_name, client_ip)
    if mcp_server is None and mcp_server_name is None:
        mcp_server = _resolve_oauth2_server_for_root_endpoints(client_ip=client_ip)
    if mcp_server is None:
        raise HTTPException(status_code=404, detail="MCP server not found")
    return await exchange_token_with_server(
        request=request,
        mcp_server=mcp_server,
        grant_type=grant_type,
        code=code,
        redirect_uri=redirect_uri,
        client_id=presented_client_id,
        client_secret=client_secret,
        code_verifier=code_verifier,
        refresh_token=refresh_token,
        scope=scope,
    )


async def _vendor_credential_state(user_id: str, server: MCPServer) -> VendorCredentialState:
    """Whether the gateway itself can see a live vendor credential for this user and server.

    The one reading of "authorized" the connect page displays and the finish step enforces, so
    the button a user sees and the grant they get cannot disagree. A read fault is neither, and
    fails the scoped grant closed."""
    from litellm.proxy.mcp_server.db import (  # noqa: PLC0415  # circular import at module load
        credential_satisfies_binding,
        get_user_oauth_credential,
        oauth_grant_state,
    )
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # circular import at module load

    if prisma_client is None:
        return "unavailable"
    try:
        credential: Final = await get_user_oauth_credential(prisma_client, user_id, server.server_id)
    except Exception:  # noqa: BLE001  # a credential-read fault must fail the scoped grant closed
        return "unavailable"
    if oauth_grant_state(credential) == "absent" or credential is None or credential.get("needs_scopes"):
        return "absent"
    try:
        bound: Final = await credential_satisfies_binding(user_id, server, credential)
    except Exception:  # noqa: BLE001  # a caller-principal read fault must fail the scoped grant closed
        return "unavailable"
    return "present" if bound else "absent"


@router.get("/authorize/flow")
@public_catalog_operation
async def authorize_flow(request: Request, flow: str) -> Response:
    return await describe_connect_flow(
        request=request,
        flow_handle=flow,
        session_user_id=await _session_cookie_user_id(request),
        lookup_vendor_credential=_vendor_credential_state,
        lookup_server_reachability=_user_can_reach_mcp_server,
    )


@router.post("/authorize/complete")
@public_catalog_operation
async def authorize_complete(
    request: Request,
    flow: str = Form(...),
    delivery: str | None = Form(None),
    team_id: str | None = Form(None),
    decision: str | None = Form(None),
    server: Annotated[tuple[str, ...], Form()] = (),
) -> Response:
    """Finish an aggregate connect flow: mint the gateway authorization code for the
    signed-in user and hand it back to the DCR client, by 303 redirect (default) or, for
    a loopback client on a different machine, as a copyable callback URL
    (``delivery=manual``). POST plus the per-flow HttpOnly cookie set at /authorize; an
    anonymous or bad-flow request just 400s. The native-client consent page adds
    ``decision`` (approve or deny) and the ``team_id`` the credential is attributed to.
    Each ``server`` field is the id of a server the connect page shows as on."""
    from litellm.proxy.proxy_server import (  # noqa: PLC0415  # circular import at module load
        master_key,
        mcp_state_cache,
    )

    return await complete_connect_flow(
        request=request,
        flow_handle=flow,
        session_user_id=await _session_cookie_user_id(request),
        cache=mcp_state_cache,
        delivery=delivery,
        team_id=team_id,
        decision=decision,
        lookup_vendor_credential=_vendor_credential_state,
        lookup_server_reachability=_user_can_reach_mcp_server,
        selected_server_ids=server,
        master_key=master_key,
    )


@router.post("/revoke")
async def revoke_endpoint(request: Request, token: str = Form(...), client_id: str = Form(...)) -> Response:
    """RFC 7009 revocation for the gateway's refresh tokens (``lite logout``): 200 for a known
    client whatever the token's state, 503 when the shared single-use record cannot be written;
    access tokens expire on their own."""
    from litellm.proxy.proxy_server import (  # noqa: PLC0415  # circular import at module load
        master_key,
        mcp_state_cache,
    )

    return await revoke_refresh_token(token=token, client_id=client_id, master_key=master_key, cache=mcp_state_cache)


@router.post("/introspect", dependencies=[Depends(user_api_key_auth)])
async def introspect_endpoint(token: str = Form(...)) -> Response:
    """RFC 7662 introspection for gateway-issued session tokens (``llm_session_`` /
    ``llm_srefresh_``), so an external gateway can validate them without the signing
    secret. The caller authenticates with a LiteLLM virtual key (section 2.1, enforced by
    the route dependency); any token the gateway cannot vouch for answers
    ``{"active": false}`` with no further detail."""
    from litellm.proxy.proxy_server import (  # noqa: PLC0415  # circular import at module load
        master_key,
        mcp_state_cache,
    )

    return await introspect_gateway_token(
        token=token,
        master_key=master_key,
        reload_user=reload_active_user_by_id,
        cache=mcp_state_cache,
    )


@router.get("/.well-known/litellm-cli-auth")
async def native_client_auth_discovery(request: Request) -> JSONResponse:
    """The versioned contract a native client (``lite login --pkce``, or a CLI in any other
    language) reads to sign a user in through the browser and obtain a proxy credential."""
    return JSONResponse(
        native_client_auth_contract(request, token_exchange_available(), jwt_bearer_available()),
        headers=TOKEN_NO_CACHE_HEADERS,
    )


# Per RFC 6749 §4.1.2.1, an IdP that rejects an OAuth authorization request
# redirects back to the configured redirect URI with ``error`` /
# ``error_description`` / ``error_uri`` query params and no ``code``. The MCP
# loopback flow funnels that response through this /callback endpoint, so
# the endpoint must accept either a successful (``code``+``state``) or an
# error response. Declaring ``code``/``state`` as required would cause
# FastAPI to reject the error response with a 422 before the handler runs,
# which strands the MCP client waiting on the loopback (see LIT-2750).


def _render_oauth_error_html(error: str, description: str | None) -> HTMLResponse:
    """Render an actionable HTML page for an IdP-reported OAuth error.

    Used when we cannot propagate the error back to the registered
    ``redirect_uri`` (state missing or undecryptable). Returned with a 400
    status so the failure is observable to operators while still being a
    human-readable page for the end user.
    """
    safe_error: Final = _html.escape(error or "unknown_error")
    safe_description: Final = _html.escape(description) if description else ""
    description_html: Final = f"<p>{safe_description}</p>" if safe_description else ""
    body: Final = (
        "<html><body>"
        "<h2>Authentication failed</h2>"
        f"<p><strong>Error:</strong> {safe_error}</p>"
        f"{description_html}"
        "<p>You can close this window and try again.</p>"
        "</body></html>"
    )
    return HTMLResponse(body, status_code=400)


def _authorization_response_issuer_is_trusted(response_issuer: str | None, state_data: Mapping[str, object]) -> bool:
    expected_issuer: Final = state_data.get("expected_issuer")
    if response_issuer is None:
        return state_data.get("authorization_response_iss_parameter_supported") is not True
    return isinstance(expected_issuer, str) and bool(expected_issuer) and response_issuer == expected_issuer


async def _handle_callback_idp_error(
    *,
    request: Request,
    state: str | None,
    iss: str | None,
    error: str,
    error_description: str | None,
    error_uri: str | None,
) -> Response:
    verbose_logger.info(
        "MCP /callback received IdP error: error=%s, error_description=%s",
        error,
        error_description,
    )
    if not state:
        return _render_oauth_error_html(error, error_description)

    encoded_state: Final = await _load_encoded_oauth_state(request, state)
    if encoded_state is None:
        missing_error_state_response: Final = _render_oauth_error_html(error, error_description)
        _clear_oauth_state_cookie_unless_retryable(missing_error_state_response, request, state)
        return missing_error_state_response

    try:
        error_issuer_state: Final = TypeAdapter(dict[str, object]).validate_python(decode_state_hash(encoded_state))
        if not _authorization_response_issuer_is_trusted(iss, error_issuer_state):
            rejected_error: Final = _render_oauth_error_html("invalid_issuer", "Unexpected authorization issuer")
            _clear_oauth_state_cookie(rejected_error, request, state)
            return rejected_error
        original_state_raw: Final = error_issuer_state.get("original_state")
        original_state: Final = original_state_raw if isinstance(original_state_raw, str) else None
        redirect_uri: Final = _get_validated_client_redirect_uri(request, error_issuer_state)
    except Exception:  # noqa: BLE001  # untrusted redirect_uri or undecryptable state renders IdP error inline
        error_response: Final = _render_oauth_error_html(error, error_description)
        _clear_oauth_state_cookie_unless_retryable(error_response, request, state)
        return error_response

    error_params: Final[Mapping[str, str]] = {
        key: value
        for key, value in (
            ("error", error),
            ("error_description", error_description),
            ("error_uri", error_uri),
            ("state", original_state),
        )
        if value is not None and (key == "state" or bool(value))
    }
    complete_returned_url: Final = _append_query_params(redirect_uri, error_params)
    redirect_response: Final = RedirectResponse(url=complete_returned_url, status_code=302)
    _clear_oauth_state_cookie(redirect_response, request, state)
    return redirect_response


@router.get("/callback")
async def callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    iss: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
    error_uri: str | None = None,
) -> Response:
    """OAuth 2.0 authorization response handler for MCP loopback clients.

    Accepts either:

    - A successful authorization response (``code`` + ``state``), which is
      forwarded back to the validated client ``redirect_uri`` with the
      original (un-wrapped) ``state``, once the RFC 9207 ``iss`` (when the
      authorization server sent one) matches the issuer /authorize sealed
      into the state.
    - An error response (``error``[+``error_description``/``error_uri``]), per
      RFC 6749 §4.1.2.1. When ``state`` is present and decodes to a trusted
      ``redirect_uri``, the error params are propagated back to the client so
      its OAuth library can surface them. Otherwise we render an HTML error
      page so the user is not left on an opaque 422 / blank screen.
    """
    # 1. IdP-reported error path (e.g. ``?error=access_denied``).
    if error:
        return await _handle_callback_idp_error(
            request=request,
            state=state,
            iss=iss,
            error=error,
            error_description=error_description,
            error_uri=error_uri,
        )

    # 2. Neither success nor error parameters present — most likely a stray
    #    GET / dropped SSO redirect chain. Surface a 400 instead of 422.
    if not code or not state:
        missing: Final = [name for name, value in (("code", code), ("state", state)) if not value]
        return _render_oauth_error_html(
            "invalid_request",
            f"Missing authorization {' and '.join(repr(m) for m in missing)} parameter(s).",
        )

    # 3. Successful authorization response.
    try:
        encoded_state: Final = await _load_encoded_oauth_state(request, state)
        if encoded_state is None:
            missing_state_response: Final = _render_oauth_error_html(
                "invalid_state",
                "The OAuth sign-in session cookie was not found or has already expired. "
                "Please close this window and start the sign-in flow again.",
            )
            _clear_oauth_state_cookie_unless_retryable(missing_state_response, request, state)
            return missing_state_response
        state_data = decode_state_hash(encoded_state)
        original_state = state_data["original_state"]

        # Re-validate the client redirect URI at the sink. /authorize
        # rejects untrusted URIs before encoding them into state, but
        # encrypted states minted before that check was added have no
        # expiry and remain valid indefinitely. Validating here blocks
        # the open-redirect + code-theft primitive even for pre-fix
        # states while permitting same-origin / allowlisted clients.
        redirect_uri = _get_validated_client_redirect_uri(request, state_data)

        issuer_state: Final = TypeAdapter(dict[str, object]).validate_python(state_data)
        if not _authorization_response_issuer_is_trusted(iss, issuer_state):
            verbose_logger.warning(
                "MCP /callback rejected an authorization response: RFC 9207 iss=%r does not match the "
                "issuer this flow was sent to (%r)",
                iss,
                issuer_state.get("expected_issuer"),
            )
            issuer_error_response: Final = _render_oauth_error_html(
                "invalid_issuer",
                "This authorization response came from a different identity provider than the one this "
                "MCP server is configured to use.",
            )
            _clear_oauth_state_cookie(issuer_error_response, request, state)
            return issuer_error_response

        # Interactive dcr_bridge oauth_delegate: the state carries the litellm user the authorize step
        # captured. Instead of forwarding the raw upstream code (which the client would present at the
        # token endpoint with no way to prove who signed in), seal the user and the upstream code into a
        # gateway authorization code and forward THAT. The token endpoint decrypts it to bind the
        # envelope to this user. Every other flow forwards the raw code unchanged.
        litellm_user_id: Final = state_data.get("litellm_user_id")
        mcp_server_id: Final = state_data.get("mcp_server_id")
        dcr_client_id: Final = state_data.get("dcr_client_id")
        dcr_client_secret: Final = state_data.get("dcr_client_secret")
        managed_scope: Final = issuer_state.get("managed_scope")
        expected_issuer: Final = TypeAdapter[str | None](str | None).validate_python(
            issuer_state.get("expected_issuer")
        )
        scope_owner: Final = TypeAdapter[str | None](str | None).validate_python(issuer_state.get("scope_user_id"))
        forwarded_code = code
        if isinstance(litellm_user_id, str) and litellm_user_id and isinstance(mcp_server_id, str) and mcp_server_id:
            forwarded_code = seal_bridge_authorization_code(
                upstream_code=code,
                litellm_user_id=litellm_user_id,
                mcp_server_id=mcp_server_id,
                oauth_nonce=state_data.get("oauth_nonce"),
                requested_scope=managed_scope if isinstance(managed_scope, str) else None,
                expected_issuer=expected_issuer,
            )
        elif isinstance(dcr_client_id, str) and dcr_client_id and isinstance(mcp_server_id, str) and mcp_server_id:
            forwarded_code = seal_passthrough_authorization_code(
                upstream_code=code,
                client_id=dcr_client_id,
                client_secret=dcr_client_secret if isinstance(dcr_client_secret, str) and dcr_client_secret else None,
                mcp_server_id=mcp_server_id,
                token_endpoint_auth_method=normalize_token_endpoint_auth_method(
                    state_data.get("dcr_token_endpoint_auth_method")
                ),
            )

        managed_code: Final = (
            _ManagedAuthorizationCode(
                upstream_code=forwarded_code,
                mcp_server_id=mcp_server_id,
                issuer=expected_issuer,
                requested_scope=managed_scope or None,
                scope_user_id=scope_owner,
            )
            if isinstance(managed_scope, str) and isinstance(mcp_server_id, str) and not litellm_user_id
            else None
        )
        returned_code: Final = (
            _MANAGED_AUTH_CODE_PREFIX + encrypt_value_helper(managed_code.model_dump_json())
            if managed_code is not None
            else forwarded_code
        )
        params = {"code": returned_code, "state": original_state}
        complete_returned_url = _append_query_params(redirect_uri, params)
        redirect_url_bytes: Final = len(complete_returned_url.encode())
        if redirect_url_bytes > _CALLBACK_REDIRECT_URL_WARN_BYTES:
            scope_count: Final = len(managed_scope.split()) if isinstance(managed_scope, str) else 0
            verbose_logger.warning(
                "mcp oauth callback: redirect URL is %d bytes (%d scopes), exceeding %d bytes; "
                "reverse proxies with tight URI or header limits (for example nginx large_client_header_buffers) may reject it",
                redirect_url_bytes,
                scope_count,
                _CALLBACK_REDIRECT_URL_WARN_BYTES,
            )
        response = RedirectResponse(url=complete_returned_url, status_code=302)
        _clear_oauth_state_cookie(response, request, state)
        return response

    except HTTPException:
        # Re-raise so a non-loopback base_url surfaces as 400 instead of
        # a generic "authentication incomplete" redirect.
        raise
    except Exception:
        response = HTMLResponse("<html><body>Authentication incomplete. You can close this window.</body></html>")
        _clear_oauth_state_cookie_unless_retryable(response, request, state)
        return response


# ------------------------------
# Optional .well-known endpoints for MCP + OAuth discovery
# ------------------------------
"""
    Per SEP-985, the client MUST:
    1. Try resource_metadata from WWW-Authenticate header (if present)
    2. Fall back to path-based well-known URI: /.well-known/oauth-protected-resource/{path}
    (
    If the resource identifier value contains a path or query component, any terminating slash (/)
    following the host component MUST be removed before inserting /.well-known/ and the well-known
    URI path suffix between the host component and the path(include root path) and/or query components.
    https://datatracker.ietf.org/doc/html/rfc9728#section-3.1)
    3. Fall back to root-based well-known URI: /.well-known/oauth-protected-resource

    Dual Pattern Support:
    - Standard MCP pattern: /mcp/{server_name} (recommended, used by mcp-inspector, VSCode Copilot)
    - LiteLLM legacy pattern: /{server_name}/mcp (backward compatibility)

    The resource URL returned matches the pattern used in the discovery request.
"""


async def _fetch_configured_resource_metadata(url: str) -> Mapping[str, object] | None:
    client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.Oauth2Check)
    try:
        response: Final = await client.get_with_response_limit(
            url,
            headers=httpx.Headers({"Accept": "application/json"}),
            follow_redirects=False,
            timeout=httpx.Timeout(MCP_METADATA_TIMEOUT),
            max_bytes=1024 * 1024,
        )
        if response.status_code != 200:
            return None
        document: Final = TypeAdapter(dict[str, object]).validate_json(response.content)
        ProtectedResourceMetadata.model_validate(document)
    except (ValueError, httpx.HTTPError):
        return None
    return document


async def fetch_upstream_oauth_protected_resource(
    mcp_server: MCPServer,
) -> dict[str, object] | None:
    """Fetch the upstream MCP server's ``.well-known/oauth-protected-resource``
    metadata for a pass-through server.

    Tries host-only first, then falls back to the RFC 9728 §3.1 path-suffix
    form (e.g. ``https://host/.well-known/oauth-protected-resource/mcp``) to
    cover upstreams that scope metadata per resource path.

    Responses are cached in-process for ~5 minutes keyed on
    ``(server_id, discovery_source)`` by default. An explicit URL replaces both probes.

    Returns the parsed JSON dict on success, or ``None`` if neither form
    responds with a 2xx JSON payload. Raises on network/connection errors so
    the caller can emit HTTP 502 rather than fabricate a gateway response.
    """
    upstream: Final = urlparse(mcp_server.url or "")
    if not upstream.scheme or not upstream.netloc:
        return None

    metadata_url: Final = mcp_server.upstream_resource_metadata_url
    cache_key: Final = (mcp_server.server_id, f"prm:{metadata_url}" if metadata_url else mcp_server.url or "")
    now = time.time()
    _prune_oauth_metadata_cache(now)
    cached = _OAUTH_METADATA_CACHE.get(cache_key)
    if cached is not None and cached[0] > now:
        return cached[1]

    async with _oauth_metadata_fetch_slot(cache_key):
        now = time.time()
        cached = _OAUTH_METADATA_CACHE.get(cache_key)
        if cached is not None and cached[0] > now:
            return cached[1]
        generation: Final = _OAUTH_METADATA_GENERATIONS.get(mcp_server.server_id, 0)

        def store(payload: dict[str, object] | None, ttl_seconds: int) -> None:
            if _OAUTH_METADATA_GENERATIONS.get(mcp_server.server_id, 0) != generation:
                return
            stored_at: Final = time.time()
            _OAUTH_METADATA_CACHE[cache_key] = (stored_at + ttl_seconds, payload)
            custom: Final = metadata_url is not None or mcp_server.resource_metadata_cache_ttl_seconds is not None
            _prune_oauth_metadata_cache(stored_at, keep=cache_key if custom else None)

        ttl: Final = mcp_server.resource_metadata_cache_ttl_seconds or _OAUTH_METADATA_CACHE_TTL_SECONDS
        if metadata_url:
            configured: Final = await _fetch_configured_resource_metadata(metadata_url)
            document: Final = dict(configured) if configured is not None else None
            store(document, ttl if document is not None else min(ttl, _CONFIGURED_METADATA_FAILURE_TTL_SECONDS))
            return document

        host_base: Final = f"{upstream.scheme}://{upstream.netloc}"
        candidates: Final = [f"{host_base}/.well-known/oauth-protected-resource"]
        # RFC 9728 §3.1 path fallback
        if upstream.path and upstream.path not in ("", "/"):
            candidates.append(f"{host_base}/.well-known/oauth-protected-resource{upstream.path.rstrip('/')}")

        async_client: Final = get_async_httpx_client(llm_provider=httpxSpecialProvider.Oauth2Check)

        network_errors: Final[list[Exception]] = []
        for candidate in candidates:
            try:
                response = await async_get_configured_url(
                    async_client,
                    candidate,
                    headers={"Accept": "application/json"},
                )
            except Exception as exc:
                if is_network_error(exc):
                    network_errors.append(exc)
                else:
                    verbose_logger.warning(
                        "MCP OAuth metadata fetch for %s raised non-transport "
                        "%s: %s — treating as no metadata for this candidate",
                        candidate,
                        type(exc).__name__,
                        exc,
                    )
                continue
            if response.status_code == 200:
                try:
                    payload = _DECODED_JSON.validate_python(response.json())
                except Exception as exc:
                    verbose_logger.warning(
                        "MCP OAuth metadata at %s returned 200 but JSON "
                        "decode failed (%s: %s) — treating as no metadata",
                        candidate,
                        type(exc).__name__,
                        exc,
                    )
                    continue
                if isinstance(payload, dict):
                    store(payload, ttl)
                    return payload

        if len(network_errors) == len(candidates):
            raise network_errors[-1]

        # Negative-result caching: when no candidate yielded a usable payload,
        # remember that for a shorter TTL so we don't re-fetch on every
        # subsequent discovery request (and so the per-key lock can be pruned).
        store(None, min(ttl, _OAUTH_METADATA_NEGATIVE_CACHE_TTL_SECONDS))
        return None


def is_network_error(exc: Exception) -> bool:
    """True for transport-layer failures (connection refused, DNS, TLS, timeout) and refused
    redirect targets, as opposed to HTTP protocol errors (4xx/5xx with a valid response)."""
    return isinstance(exc, (httpx.TransportError, SSRFError))


@public_catalog_operation
async def _build_oauth_protected_resource_response(
    request: Request,
    mcp_server_name: str | None,
    use_standard_pattern: bool,
) -> Mapping[str, object]:
    """
    Build OAuth protected resource response with the appropriate URL pattern.

    For pass-through MCP servers, the gateway proxies the upstream's own
    ``oauth-protected-resource`` metadata so standards-compliant MCP clients
    discover the **upstream** IdP instead of the gateway. For ``true_passthrough``
    and default ``oauth_delegate`` the metadata is returned verbatim (``resource`` stays
    the upstream): the caller's token is forwarded to and validated by the
    upstream, so its audience must be the upstream — rewriting it to the gateway
    would make a strict IdP (e.g. Entra) refuse to mint it or the upstream reject
    it. The legacy passthrough and delegated ``use_litellm_resource_url`` opt-ins rewrite ``resource`` to
    the gateway's own URL so clients present the bearer token back to the gateway.

    An explicitly named server with gateway-owned sign-in advertises the gateway's own
    authorization server (``{base}/mcp``): a keyless DCR client that configured the
    per-server URL completes the same sign-in flow the aggregate ``/mcp`` endpoint
    supports and is admitted with a gateway session bearer. The per-server relay
    authorize/token endpoints stay registered for the keyed interactive flow (which
    is challenged with an explicit ``authorization_uri``).

    Args:
        request: FastAPI Request object
        mcp_server_name: Name of the MCP server
        use_standard_pattern: If True, use /mcp/{server_name} pattern;
                             if False, use /{server_name}/mcp pattern

    Returns:
        OAuth protected resource metadata dict
    """
    if mcp_server_name is None:
        return oauth_protected_resource_root(request)

    request_base_url: Final = get_request_base_url(request)
    client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)

    mcp_server: MCPServer | None = None
    if mcp_server_name:
        mcp_server = _resolve_mcp_server_by_name_or_id(mcp_server_name, client_ip)

    # Build resource URL based on the pattern
    if mcp_server_name:
        if use_standard_pattern:
            # Standard MCP pattern: /mcp/{server_name}
            resource_url = f"{request_base_url}/mcp/{mcp_server_name}"
        else:
            # LiteLLM legacy pattern: /{server_name}/mcp
            resource_url = f"{request_base_url}/{mcp_server_name}/mcp"
    else:
        resource_url = f"{request_base_url}/mcp"

    if mcp_server is not None and mcp_server_name and mcp_server.is_dcr_bridge:
        return {
            "authorization_servers": [f"{request_base_url}/{mcp_server_name}"],
            "resource": resource_url,
            "scopes_supported": (mcp_server.scopes if mcp_server.scopes else []),
        }

    # Pass-through branch: proxy the upstream's own metadata so discovery
    # directs the client at the real IdP (Okta, Keycloak, …) instead of us.
    if mcp_server is not None and (
        mcp_server.is_oauth_passthrough or mcp_server.is_oauth_delegate or mcp_server.is_true_passthrough
    ):
        try:
            upstream_metadata: Final = await fetch_upstream_oauth_protected_resource(mcp_server)
        except Exception as exc:
            verbose_logger.warning(
                "Failed to fetch upstream oauth-protected-resource metadata for pass-through MCP server %r: %s",
                mcp_server.name,
                type(exc).__name__ if mcp_server.upstream_resource_metadata_url else exc,
            )
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Failed to fetch upstream oauth-protected-resource metadata for MCP server {mcp_server.name!r}"
                ),
            )

        if upstream_metadata is not None:
            if mcp_server.is_client_forwarded_token and not mcp_server.use_litellm_resource_url:
                return upstream_metadata
            return {**upstream_metadata, "resource": resource_url}

        # Upstream responded but with non-200 or non-dict payload. For
        # pass-through servers the gateway is NOT the authorization server,
        # so we must not fall through to the default gateway metadata —
        # that would point clients at the wrong IdP.
        verbose_logger.warning(
            "Upstream oauth-protected-resource metadata unavailable for pass-through MCP server %r", mcp_server.name
        )
        raise HTTPException(
            status_code=502,
            detail=(f"Upstream oauth-protected-resource metadata unavailable for MCP server {mcp_server.name!r}"),
        )

    obo_response: Final = _obo_protected_resource_response(mcp_server, resource_url)
    if obo_response is not None:
        return obo_response

    resource_scopes: Final = [
        value
        for value in (mcp_server.scopes or () if mcp_server else ())
        if value != "offline_access" or not mcp_server or not mcp_server.is_gateway_managed_oauth2
    ]
    if mcp_server is not None and mcp_server.advertises_gateway_authorization_server:
        return {
            "authorization_servers": [f"{request_base_url}/mcp"],
            "resource": resource_url,
            "scopes_supported": resource_scopes,
        }

    if mcp_server is None or mcp_server.auth_type != MCPAuth.oauth2_token_exchange:
        _raise_unless_oauth2_discovery_server(mcp_server, mcp_server_name, "not an OAuth-protected resource")

    return {
        "authorization_servers": [
            (f"{request_base_url}/{mcp_server_name}" if mcp_server_name else f"{request_base_url}")
        ],
        "resource": resource_url,
        "scopes_supported": resource_scopes,
    }


def _obo_protected_resource_response(mcp_server: MCPServer | None, resource_url: str) -> dict[str, object] | None:
    """The OBO (token_exchange) PRM, or None when this server is not OBO / no issuer is configured.

    The client SSOs with the IdP to obtain a subject token, which LiteLLM then exchanges, so discovery
    points at the JWT-auth issuer(s) LiteLLM trusts (the same IdP that issues and validates the
    subject), not the gateway. None falls the caller back to the gateway default so discovery still
    returns metadata; it just can't name the IdP.
    """
    if mcp_server is None or mcp_server.auth_type != MCPAuth.oauth2_token_exchange:
        return None
    issuers: Final = _jwt_auth_issuers()
    if not issuers:
        return None
    return {
        "authorization_servers": issuers,
        "resource": resource_url,
        "scopes_supported": (mcp_server.scopes if mcp_server.scopes else []),
    }


def _jwt_auth_issuers() -> list[object]:
    """The OAuth issuer identifier(s) LiteLLM's JWT auth trusts, for the OBO PRM authorization_servers.

    In token_exchange the IdP that issues the subject JWT is the same one LiteLLM validates it
    against, so OBO discovery points clients at the JWT-auth issuer to obtain a subject token.
    Sourced from ``JWT_ISSUER`` and any configured ``litellm_jwtauth.issuers``.
    """
    import os  # noqa: PLC0415

    from litellm.proxy.proxy_server import general_settings  # noqa: PLC0415

    issuers: Final[list[object]] = []
    env_issuer: Final = os.getenv("JWT_ISSUER")
    if env_issuer:
        issuers.append(env_issuer)

    jwtauth: Final = general_settings.get("litellm_jwtauth") if isinstance(general_settings, Mapping) else None
    raw_issuers: Final = jwtauth.get("issuers") if isinstance(jwtauth, dict) else getattr(jwtauth, "issuers", None)
    for cfg in raw_issuers or []:
        issuer = cfg.get("issuer") if isinstance(cfg, dict) else getattr(cfg, "issuer", None)
        if issuer and issuer not in issuers:
            issuers.append(issuer)
    return issuers


@router.get("/.well-known/oauth-protected-resource")
def oauth_protected_resource_root(request: Request) -> dict[str, str | tuple[str, ...]]:
    request_base_url: Final = get_request_base_url(request)
    parsed: Final = urlparse(request_base_url)
    return {
        "resource": f"{parsed.scheme}://{parsed.netloc}",
        "authorization_servers": (f"{request_base_url}/mcp",),
        "scopes_supported": (),
    }


def _build_aggregate_protected_resource_response(request: Request) -> dict[str, object]:
    """RFC 9728 metadata for the aggregate /mcp resource: the gateway itself is
    the authorization server. No per-server names or scopes leak here; access
    is resolved after sign-in from the authenticated user's grants.

    The advertised authorization server is ``{base}/mcp`` (not the bare
    origin) so RFC 8414 path-insertion resolves its metadata at
    ``/.well-known/oauth-authorization-server/mcp``, a route this module
    owns. The bare-origin well-known is registered first by the BYOK OAuth
    feature and describes the BYOK flow, so it must not be the aggregate
    discovery entry point (same pattern as the per-server documents, which
    advertise ``{base}/{server_name}``)."""
    request_base_url: Final = get_request_base_url(request)
    return {
        "authorization_servers": [f"{request_base_url}/mcp"],
        "resource": f"{request_base_url}/mcp",
        "scopes_supported": _aggregate_header_scopes(request),
    }


def _aggregate_header_scopes(request: Request) -> tuple[str, ...]:
    """Gateway server-scope tokens for the ``x-mcp-servers`` header a client sends with its
    discovery request, so a client that skips the 401 challenge (Claude Code re-authenticating
    a server it already knows needs auth) still carries the selection to ``/authorize`` through
    ``scopes_supported``. Empty when the header is absent or any entry does not resolve."""
    from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import (  # noqa: PLC0415  # proxy import cycle
        MCPRequestHandler,
        gateway_dcr_challenge_scope,
    )

    header: Final = request.headers.get(MCPRequestHandler.LITELLM_MCP_SERVERS_HEADER_NAME)
    if not header:
        return ()
    names: Final = tuple(dict.fromkeys(entry.strip() for entry in header.split(",") if entry.strip()))
    scope: Final = gateway_dcr_challenge_scope("/mcp", names, IPAddressUtils.get_mcp_client_ip(request))
    return tuple(scope.split()) if scope else ()


def _build_aggregate_authorization_server_response(
    request: Request, token_exchange_available: bool, jwt_bearer_available: bool = False
) -> dict[str, object]:
    """RFC 8414 metadata for the gateway as the aggregate authorization server.

    The issuer is ``{base}/mcp`` and must stay equal to the value the
    aggregate protected-resource document advertises: spec clients verify the
    issuer in the metadata matches the one that derived the well-known URL.
    Advertises the MCP session authorize endpoint, root /token and /register endpoints, and
    ``token_endpoint_auth_methods_supported: ["none", ...]`` because DCR
    clients (Claude Desktop, MCP Inspector) register as public clients; PKCE
    S256 is mandatory in the gateway's authorize flow."""
    request_base_url: Final = get_request_base_url(request)
    return {
        "issuer": f"{request_base_url}/mcp",
        "authorization_endpoint": f"{request_base_url}/authorize/mcp-session",
        "token_endpoint": f"{request_base_url}/token",
        "introspection_endpoint": f"{request_base_url}/introspect",
        "registration_endpoint": f"{request_base_url}/register",
        "response_types_supported": ["code"],
        "scopes_supported": [],
        "grant_types_supported": supported_grant_types(token_exchange_available, jwt_bearer_available),
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": (
            ["none", "client_secret_post", "client_secret_basic"]
            if jwt_bearer_available
            else ["none", "client_secret_post"]
        ),
    }


# RFC 9728 path-appended discovery for the aggregate /mcp endpoint. A client
# pointed at {base}/mcp inserts the well-known segment before the resource
# path, so this exact route must exist for aggregate discovery to work at all.
# Declared before the parameterized well-known routes below: Starlette matches
# in registration order, and /.well-known/oauth-authorization-server/{name}
# would otherwise capture the "/mcp" suffix as a server name.
@router.get(f"/.well-known/oauth-protected-resource{well_known_root_suffix()}/mcp")
async def oauth_protected_resource_aggregate(request: Request):
    """
    OAuth protected resource discovery for the aggregate /mcp endpoint.

    The single-segment ``/mcp`` path does not collide with any per-server PRM pattern
    (those are two-segment: ``/mcp/{server}`` or ``/{server}/mcp``), so this unambiguously
    describes the aggregate resource.
    """
    return _build_aggregate_protected_resource_response(request)


@router.get(f"/.well-known/oauth-authorization-server{well_known_root_suffix()}/mcp")
async def oauth_authorization_server_aggregate(request: Request):
    """
    OAuth authorization server discovery for the aggregate /mcp endpoint, the RFC 8414
    path-inserted form for a client that treats {base}/mcp as its authorization base URL.

    The single-segment /mcp is reserved for the aggregate so the discovery chain stays
    consistent: the aggregate protected-resource document advertises {base}/mcp as its
    authorization server, so the document served here must have issuer {base}/mcp. A server
    literally named ``mcp`` therefore does not take this route; it keeps its standard
    two-segment discovery at /.well-known/oauth-authorization-server/mcp/mcp. Letting the
    per-server row win here instead would serve an issuer of {base} against a resource that
    advertised {base}/mcp, which fails the RFC 8414 issuer check and breaks the front door.
    """
    return _build_aggregate_authorization_server_response(request, token_exchange_available(), jwt_bearer_available())


# Standard MCP pattern: /.well-known/oauth-protected-resource/mcp/{server_name}
# This is the pattern expected by standard MCP clients (mcp-inspector, VSCode Copilot)
@router.get(f"/.well-known/oauth-protected-resource{well_known_root_suffix()}/mcp/{{mcp_server_name}}")
@public_catalog_operation
async def oauth_protected_resource_mcp_standard(request: Request, mcp_server_name: str):
    """
    OAuth protected resource discovery endpoint using standard MCP URL pattern.

    Standard pattern: /mcp/{server_name}
    Discovery path: /.well-known/oauth-protected-resource/mcp/{server_name}

    This endpoint is compliant with MCP specification and works with standard
    MCP clients like mcp-inspector and VSCode Copilot.
    """
    return await _build_oauth_protected_resource_response(
        request=request,
        mcp_server_name=mcp_server_name,
        use_standard_pattern=True,
    )


# LiteLLM legacy pattern: /.well-known/oauth-protected-resource/{server_name}/mcp
# Kept for backward compatibility with existing deployments
@router.get(f"/.well-known/oauth-protected-resource{well_known_root_suffix()}/{{mcp_server_name}}/mcp")
@public_catalog_operation
async def oauth_protected_resource_mcp(request: Request, mcp_server_name: str | None = None):
    """
    OAuth protected resource discovery endpoint using LiteLLM legacy URL pattern.

    Legacy pattern: /{server_name}/mcp
    Discovery path: /.well-known/oauth-protected-resource/{server_name}/mcp

    This endpoint is kept for backward compatibility. New integrations should
    use the standard MCP pattern (/mcp/{server_name}) instead.
    """
    return await _build_oauth_protected_resource_response(
        request=request,
        mcp_server_name=mcp_server_name,
        use_standard_pattern=False,
    )


def _build_oauth_authorization_server_response(
    request: Request,
    mcp_server_name: str | None,
    *,
    issuer_path: str | None = None,
) -> dict[str, object]:
    """Build OAuth authorization server metadata response (gateway-as-AS shape)."""
    request_base_url: Final = get_request_base_url(request)
    client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)
    explicitly_named: Final = mcp_server_name is not None

    # When no server name provided, try to resolve the single OAuth2 server
    if mcp_server_name is None:
        resolved: Final = _resolve_oauth2_server_for_root_endpoints(client_ip=client_ip)
        if resolved:
            mcp_server_name = resolved.server_name or resolved.name

    authorization_endpoint: Final = (
        f"{request_base_url}/{mcp_server_name}/authorize" if mcp_server_name else f"{request_base_url}/authorize"
    )
    token_endpoint = f"{request_base_url}/{mcp_server_name}/token" if mcp_server_name else f"{request_base_url}/token"

    mcp_server: MCPServer | None = None
    if mcp_server_name:
        mcp_server = _resolve_mcp_server_by_name_or_id(mcp_server_name, client_ip)

    _raise_unless_oauth2_discovery_server(mcp_server, mcp_server_name, "not an OAuth authorization server")

    issuer: Final = (
        f"{request_base_url}/{issuer_path}"
        if issuer_path is not None
        else f"{request_base_url}/{mcp_server_name}"
        if explicitly_named
        else request_base_url
    )
    # With no upstream resolved the document is the gateway's own: its issuer is the bare origin
    # and its /token serves every grant the gateway does, including the ID-JAG jwt-bearer grant.
    gateway_owned: Final = mcp_server_name is None and issuer_path is None
    jwt_bearer: Final = gateway_owned and jwt_bearer_available()

    return {
        "issuer": issuer,
        "authorization_endpoint": authorization_endpoint,
        "token_endpoint": token_endpoint,
        "response_types_supported": ["code"],
        "scopes_supported": (mcp_server.scopes if mcp_server and mcp_server.scopes else []),
        "grant_types_supported": (
            list(supported_grant_types(token_exchange_available(), jwt_bearer))
            if gateway_owned
            else ["authorization_code", "refresh_token"]
        ),
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": (
            ["none", "client_secret_post", "client_secret_basic"] if jwt_bearer else ["client_secret_post"]
        ),
        # Claude expects a registration endpoint, even if we just fake it
        "registration_endpoint": (
            f"{request_base_url}/{mcp_server_name}/register" if mcp_server_name else f"{request_base_url}/register"
        ),
    }


# Standard MCP pattern: /.well-known/oauth-authorization-server/mcp/{server_name}
@router.get(f"/.well-known/oauth-authorization-server{well_known_root_suffix()}/mcp/{{mcp_server_name}}")
@public_catalog_operation
async def oauth_authorization_server_mcp_standard(request: Request, mcp_server_name: str):
    """
    OAuth authorization server discovery endpoint using standard MCP URL pattern.

    Standard pattern: /mcp/{server_name}
    Discovery path: /.well-known/oauth-authorization-server/mcp/{server_name}
    """
    return _build_oauth_authorization_server_response(
        request=request,
        mcp_server_name=mcp_server_name,
        issuer_path=f"mcp/{mcp_server_name}",
    )


# LiteLLM legacy pattern and root endpoint
@router.get(f"/.well-known/oauth-authorization-server{well_known_root_suffix()}/{{mcp_server_name}}")
@router.get("/.well-known/oauth-authorization-server")
@public_catalog_operation
async def oauth_authorization_server_mcp(request: Request, mcp_server_name: str | None = None):
    """
    OAuth authorization server discovery endpoint.

    Supports both legacy pattern (/{server_name}) and root endpoint.
    """
    return _build_oauth_authorization_server_response(
        request=request,
        mcp_server_name=mcp_server_name,
    )


# Alias for standard OpenID discovery
@router.get("/.well-known/openid-configuration")
async def openid_configuration(request: Request):
    response = await oauth_authorization_server_mcp(request)

    # If MCPJWTSigner is active, augment the discovery doc with JWKS fields so
    # MCP servers and gateways (e.g. AWS Bedrock AgentCore Gateway) can resolve
    # the signing keys and verify liteLLM-issued tokens.
    try:
        from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
            get_all_mcp_jwt_signing_algorithms,
        )

        algorithms: Final = get_all_mcp_jwt_signing_algorithms()
        if algorithms and isinstance(response, dict):
            request_base_url: Final = get_request_base_url(request)
            response = {
                **response,
                "jwks_uri": f"{request_base_url}/.well-known/jwks.json",
                "id_token_signing_alg_values_supported": list(algorithms),
            }
    except ImportError:
        pass

    return response


@router.get("/.well-known/jwks.json")
async def jwks_json(request: Request):
    """
    JSON Web Key Set endpoint.

    Returns the public signing keys used by MCPJWTSigner to sign outbound MCP and A2A tokens.

    Returns an empty key set if MCPJWTSigner is not configured.
    """
    try:
        from litellm.proxy.guardrails.guardrail_hooks.mcp_jwt_signer.mcp_jwt_signer import (
            get_all_mcp_jwt_jwks,
            get_signing_mcp_jwt_signers,
        )

        signers: Final = get_signing_mcp_jwt_signers()
        if signers:
            return JSONResponse(
                content=get_all_mcp_jwt_jwks(),
                headers={"Cache-Control": f"public, max-age={min(signer.jwks_max_age for signer in signers)}"},
            )
    except ImportError:
        pass

    # No signer active — return empty key set; short cache so activation is picked up quickly.
    return JSONResponse(
        content={"keys": []},
        headers={"Cache-Control": "public, max-age=60"},
    )


# Additional legacy pattern support
@router.get(f"/.well-known/oauth-authorization-server{well_known_root_suffix()}/{{mcp_server_name}}/mcp")
@public_catalog_operation
async def oauth_authorization_server_legacy(request: Request, mcp_server_name: str):
    """
    OAuth authorization server discovery for legacy /{server_name}/mcp pattern.
    """
    return _build_oauth_authorization_server_response(
        request=request,
        mcp_server_name=mcp_server_name,
        issuer_path=f"{mcp_server_name}/mcp",
    )


@router.post("/{mcp_server_name}/register")
@router.post("/register")
@public_catalog_operation
async def register_client(request: Request, mcp_server_name: str | None = None):
    # Get the correct base URL considering X-Forwarded-* headers
    request_base_url: Final = get_request_base_url(request)

    request_data: Final = await read_request_body(request=request)
    data: Final[dict] = {**request_data}
    client_redirect_uris: Final = client_supplied_redirect_uris(data.get("redirect_uris"))

    if not mcp_server_name and data.get("redirect_uris"):
        return await register_aggregate_client(
            request=request, request_body=data, token_exchange_available=token_exchange_available()
        )
    client_application_type: Final = client_supplied_application_type(data.get("application_type"))
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    async with global_mcp_server_manager.catalog.operation():
        dummy_return: Final = {
            "client_id": mcp_server_name or "dummy_client",
            "client_secret": "dummy",
            "redirect_uris": client_redirect_uris or [f"{request_base_url}/callback"],
        }
        client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)
        if not mcp_server_name:
            resolved: Final = _resolve_oauth2_server_for_root_endpoints(client_ip=client_ip)
            if resolved:
                return await register_client_with_server(
                    request=request,
                    mcp_server=resolved,
                    client_name=data.get("client_name", ""),
                    grant_types=data.get("grant_types", []),
                    response_types=data.get("response_types", []),
                    token_endpoint_auth_method=data.get("token_endpoint_auth_method", ""),
                    fallback_client_id=resolved.server_name or resolved.name,
                    client_redirect_uris=client_redirect_uris,
                    client_application_type=client_application_type,
                )
            return dummy_return

        mcp_server: Final = _resolve_mcp_server_by_name_or_id(mcp_server_name, client_ip)
        if mcp_server is None:
            return dummy_return
        return await register_client_with_server(
            request=request,
            mcp_server=mcp_server,
            client_name=data.get("client_name", ""),
            grant_types=data.get("grant_types", []),
            response_types=data.get("response_types", []),
            token_endpoint_auth_method=data.get("token_endpoint_auth_method", ""),
            fallback_client_id=mcp_server_name,
            client_redirect_uris=client_redirect_uris,
            client_application_type=client_application_type,
        )


@router.get(CIMD_METADATA_PATH, include_in_schema=False)
async def oauth_client_metadata() -> JSONResponse:
    from mcp.shared.auth import OAuthClientInformationFull
    from pydantic import AnyUrl

    document_url: Final = get_cimd_document_url()
    if document_url is None:
        raise HTTPException(status_code=404, detail="CIMD requires a configured HTTPS PROXY_BASE_URL")
    base_url: Final = document_url.removesuffix(CIMD_METADATA_PATH)
    metadata: Final = OAuthClientInformationFull(
        client_id=document_url,
        client_name="LiteLLM MCP Gateway",
        redirect_uris=[AnyUrl(f"{base_url}/callback")],
        token_endpoint_auth_method="none",
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
    )
    return JSONResponse(
        metadata.model_dump(mode="json", exclude_none=True), headers={"Cache-Control": "public, max-age=300"}
    )
