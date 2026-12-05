import asyncio
import functools
import re
import secrets
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

import jwt
from fastapi import HTTPException
from pydantic import SecretStr, TypeAdapter
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.types import Scope
from typing_extensions import assert_never

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_logger
from litellm.constants import MCP_ALL_TOOLS_WILDCARD, MCP_PEEKED_BODY_SCOPE_KEY
from litellm.mcp_client.client import strip_auth_scheme
from litellm.proxy._types import (
    UI_TEAM_ID,
    LiteLLM_AccessGroupTable,
    LiteLLM_JWTAuth,
    LiteLLM_ObjectPermissionTable,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    ProxyException,
    SpecialHeaders,
    SpecialMCPServerName,
    SpecialMCPServerNames,
    UserAPIKeyAuth,
    hash_token,
    user_api_key_has_admin_view,
)
from litellm.proxy.agent_endpoints.auth.agent_access_groups import (
    AgentAccessGroupCeiling,
    CeilingResolver,
    resolve_agent_access_group_ceiling,
    resolve_managed_agent_ceilings,
)
from litellm.proxy.agent_endpoints.auth.agent_caller import agent_caller_auth
from litellm.proxy.agent_endpoints.auth.managed_authorization import managed_agent_policy
from litellm.proxy.auth.ip_address_utils import IPAddressUtils
from litellm.proxy.auth.oauth2_check import OAuth2TokenValidationError
from litellm.proxy.auth.user_api_key_auth import (  # noqa: F401  # legacy module exports
    _get_bearer_token_or_received_api_key,  # pyright: ignore[reportPrivateUsage]  # shared x-litellm-api-key parser lives with user_api_key_auth
    _run_centralized_common_checks,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    run_centralized_common_checks,
    user_api_key_auth,
)
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)
from litellm.proxy.common_utils.user_api_key_cache import (
    AUTH_OBJECTS_TARGET,
    USER_NO_MCP_PERMISSION_SENTINEL,
    UserApiKeyCache,
    get_management_object_ttl,
)
from litellm.proxy.db.db_lookup_gate import bounded_db_lookup
from litellm.proxy.mcp_server.catalog import global_manager
from litellm.proxy.mcp_server.oauth_utils import (
    get_passthrough_resource_metadata_url,
    get_passthrough_www_authenticate,
    get_request_base_url,
    get_route_relative_request_path,
    well_known_root_suffix,
)
from litellm.proxy.mcp_server.outbound_credentials.bridge_credentials import (
    BridgeEnvelopeAdmitted,
    BridgeEnvelopeInvalid,
    NotBridgeEnvelope,
    envelope_keys_from_master_key,
    is_bridge_envelope_shaped,
    resolve_bridge_envelope,
)
from litellm.proxy.mcp_server.outbound_credentials.envelope import (
    EnvelopeIdentity,
)
from litellm.proxy.mcp_server.outbound_credentials.session_credentials import (
    is_session_bearer_shaped,
)
from litellm.proxy.mcp_server.utils import (
    asgi_scope_fields,
    strip_known_server_prefix,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.table_repositories import (
    AgentsRepository,
    MCPServerRepository,
)
from litellm.rust_bridge._rust import RustAuth, RustAuthSettings
from litellm.types.mcp_server.mcp_server_manager import MCPServer
from litellm.types.proxy.auth.auth_checks import UserNotFoundError

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient


_EMPTY_TOOLSET_GRANTS: Final[Mapping[str, Sequence[str]]] = MappingProxyType({})
OPTIONAL_STRING_ADAPTER: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)
_PROXY_SETTINGS_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_CAUSE_CHAIN_MAX_DEPTH: Final = 16
_IdentityCheck: TypeAlias = Literal["oauth2", "oauth2_proxy", "jwt"]
_CACHED_VALUE: Final = TypeAdapter(object)


def _normalize_caller_admission_credential(value: str) -> str:
    return _get_bearer_token_or_received_api_key(strip_auth_scheme(value, "Bearer")).strip()


def _admission_request(scope: Scope) -> Request:
    """Request whose ``body()`` serves the peeked JSON-RPC method (``b"{}"`` when nothing is stashed)."""
    request: Final = Request(scope=scope)
    peeked_body: Final[Callable[[], Awaitable[bytes]] | None] = scope.get(MCP_PEEKED_BODY_SCOPE_KEY)

    async def mock_body() -> bytes:
        if peeked_body is None:
            return b"{}"
        return await peeked_body()

    request.body = mock_body
    return request


def _as_list(values: Sequence[str] | None) -> list[str] | None:  # mutable-ok: resolver returns a list
    """Widen a read-only allowlist back to the mutable list the resolver's own contract returns,
    preserving the ``None`` that means "no restriction"."""
    return None if values is None else list(values)


class UnloadableEntitlementError(Exception):
    """A principal's row NAMES an ``object_permission_id`` whose contents could not be read.

    Raised only where there is POSITIVE evidence an entitlement exists, so every caller must DENY
    rather than fall back to "this level places no restriction": a ceiling we know exists but cannot
    read would otherwise silently widen the caller for as long as the fault lasts.

    Deliberately distinct from a lookup that fails before the principal's entitlement is known at
    all. Not knowing whether someone is entitled is the state that existed before the level did, so
    it places no ceiling; denying there would refuse MCP to every caller during a cold-cache fault."""


@dataclass(frozen=True, slots=True)
class KeyGroupTools:
    """``owned``: tools the key's owned groups grant on a server, ``None`` when they place no bound.
    ``owns_server``: whether an owned group grants the server at all, so an unbounded owned grant is told
    apart from no owned grant. ``attached``: the bound every attached group, owned or not, places there,
    applied only when the key holds no grant of its own on the server."""

    owned: Sequence[str] | None
    owns_server: bool
    attached: Sequence[str] | None


_NO_KEY_GROUP_TOOLS: Final = KeyGroupTools(owned=None, owns_server=False, attached=None)
_UNREADABLE_KEY_GROUP_TOOLS: Final = KeyGroupTools(owned=(), owns_server=False, attached=())


def _parse_mcp_server_names_from_path(path: str, mcp_servers_header: list[str] | None = None) -> list[str] | None:
    """Resolve the single MCP server name a cold-start passthrough bypass may
    target. Delegates parsing to
    :meth:`MCPRequestHandler.extract_target_server_names_from_path` so the
    names used here always match the names downstream routing uses; returns
    ``None`` whenever the bypass must not activate (aggregate ``/mcp``,
    multi-server CSV paths, or any other unrecognized path).

    Also fails closed when the ``x-mcp-servers`` header introduces any server
    not present in the path-derived target set. Downstream routing for
    ``/mcp/...`` paths overrides the header with path-derived names, but a
    header/path mismatch here is a sign of a confused or hostile caller —
    refuse the cold-start bypass rather than admit anonymously based on the
    path while the header advertises a stricter, non-passthrough target."""
    servers: Final = MCPRequestHandler.extract_target_server_names_from_path(path)
    if len(servers) != 1:
        verbose_logger.debug(
            "MCP cold-start: path %r resolved to %r; passthrough 401 bypass "
            "requires exactly one target and will not activate",
            path,
            servers,
        )
        return None
    if mcp_servers_header is not None and (set(mcp_servers_header) - set(servers)):
        verbose_logger.debug(
            "MCP cold-start: x-mcp-servers header %r introduces target(s) not "
            "in path-derived set %r; passthrough 401 bypass will not activate",
            mcp_servers_header,
            servers,
        )
        return None
    return servers


def _is_mcp_passthrough_cold_start(mcp_servers: list[str] | None, client_ip: str | None) -> bool:
    """True only when EVERY targeted server is a pass-through server with no
    auth headers — the cold-start OAuth discovery case per RFC 9728 / MCP
    Authorization spec. Lets the route handler's 401 emitter produce the
    spec-compliant WWW-Authenticate challenge instead of surfacing a generic
    admission error.

    Uses "all" semantics: one non-passthrough target in a co-targeted set must
    not flip the bypass open for the others. Fails closed when any target
    cannot be resolved."""
    if not mcp_servers:
        return False
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    for name in mcp_servers:
        server = global_mcp_server_manager.get_mcp_server_by_name(name, client_ip=client_ip)
        if server is None or not getattr(server, "is_oauth_passthrough", False):
            return False
    return True


def _is_legacy_delegate_cold_start(mcp_servers: list[str] | None, client_ip: str | None) -> bool:
    """Allow only credential-free legacy delegates to reach the route's OAuth challenge."""
    if not mcp_servers:
        return False
    from litellm.proxy.mcp_server.mcp_server_manager import (
        MCPServerManager,
        global_mcp_server_manager,
    )
    from litellm.types.mcp import MCPAuth

    for name in mcp_servers:
        server = global_mcp_server_manager.get_mcp_server_by_name(name, client_ip=client_ip)
        if server is None or server.auth_type != MCPAuth.oauth2:
            return False
        if server.delegate_auth_to_upstream is not True:
            return False
        if MCPServerManager.effective_oauth2_flow(server) == "client_credentials":
            return False
    return True


def _cause_chain(exc: BaseException) -> Iterator[BaseException]:
    link: BaseException | None = exc  # rebind-ok: advances one link of the cause chain per iteration
    for _ in range(_CAUSE_CHAIN_MAX_DEPTH):
        if link is None:
            return
        yield link
        link = link.__cause__ or link.__context__


def _caused_by(exc: BaseException, error_type: type[BaseException]) -> bool:
    return any(isinstance(link, error_type) for link in _cause_chain(exc))


def _signed_with(token: str, secret: str) -> bool:
    """True when ``token`` is a JWT whose HS256 signature verifies with ``secret``, whatever its claims say."""
    try:
        jwt.decode(
            token,
            secret,
            algorithms=["HS256"],
            options={"verify_exp": False, "verify_nbf": False, "verify_iat": False, "verify_aud": False},
        )
    except jwt.PyJWTError:
        return False
    return True


async def _bearer_is_litellm_credential(token: str) -> bool:
    """True when ``token`` is, or may be, a credential LiteLLM issued: the master key or a JWT it signed
    (dashboard sessions, BYOK sessions), a sealed gateway bearer, or a virtual key the key table holds (a
    lookup fault counts as held). Only ``sk-`` tokens are looked up, because no other token can be a
    virtual key."""
    from litellm.proxy.mcp_server.bridge_token_flow import (  # noqa: PLC0415  # bridge flow imports this module
        is_sealed_gateway_bearer,
        virtual_key_may_exist,
    )
    from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # manager imports this module
        LITELLM_VIRTUAL_KEY_PREFIX,
    )
    from litellm.proxy.proxy_server import master_key  # noqa: PLC0415  # startup owns the master key

    if master_key and (secrets.compare_digest(token.encode(), master_key.encode()) or _signed_with(token, master_key)):
        return True
    if is_sealed_gateway_bearer(token):
        return True
    return token.startswith(LITELLM_VIRTUAL_KEY_PREFIX) and await virtual_key_may_exist(token)


def _identity_check(
    token: str, route: str, settings: Mapping[str, object], auth_settings: RustAuthSettings
) -> _IdentityCheck | None:
    """The identity check LiteLLM's own auth would run on ``token`` for ``route``, in its order: OAuth2
    introspection, then trusted reverse-proxy identity headers, then a JWT whose issuer may be LiteLLM's."""
    from litellm.proxy.auth import core as auth_core  # noqa: PLC0415  # proxy import cycle
    from litellm.proxy.auth import jwt as proxy_jwt  # noqa: PLC0415  # proxy import cycle
    from litellm.proxy.mcp_server.bridge_token_flow import (  # noqa: PLC0415  # bridge flow imports this module
        jwt_issuer_may_be_litellm,
    )
    from litellm.proxy.proxy_server import (  # noqa: PLC0415  # startup owns the active auth configuration
        premium_user,
    )

    enable_jwt_auth: Final = settings.get("enable_jwt_auth") is True
    if RustAuth.oauth2_introspection_applies(auth_core.request(token, route, None), auth_settings):
        return "oauth2" if premium_user is True else None
    if settings.get("enable_oauth2_proxy_auth") is True:
        return "oauth2_proxy"
    if enable_jwt_auth and premium_user is True and proxy_jwt.is_jwt(token) and jwt_issuer_may_be_litellm(token):
        return "jwt"
    return None


async def _verify_identity(
    check: Literal["oauth2_proxy", "jwt"], token: str, request: Request, auth_settings: RustAuthSettings
) -> None:
    from litellm.proxy.auth import jwt as proxy_jwt  # noqa: PLC0415  # proxy import cycle
    from litellm.proxy.auth.oauth2_proxy_hook import (  # noqa: PLC0415  # proxy import cycle
        handle_oauth2_proxy_request,
    )

    match check:
        case "oauth2_proxy":
            await handle_oauth2_proxy_request(request=request)
        case "jwt":
            _ = await proxy_jwt.verify(auth_settings, token)
        case _:  # pragma: no cover - exhaustiveness guard, unreachable while the Literal holds
            assert_never(check)  # pragma: no cover


async def _upstream_bearer_identity(token: str, litellm_api_key: str, request: Request) -> UserAPIKeyAuth | None:
    """The LiteLLM user an upstream bearer also proves, or ``None`` when it proves none.

    Custom auth decides alone, so any rejection is ``None``. Otherwise the identity check LiteLLM would run
    must vouch for the caller. Reverse-proxy headers and a JWT are verified first, and OAuth2 introspection
    runs once inside the full check, where a provider that does not vouch is ``None``. Past that, only a
    user LiteLLM does not know is ``None``; every other refusal (budget, blocked team, disallowed route)
    propagates."""
    from litellm.proxy.auth import core as auth_core  # noqa: PLC0415  # proxy import cycle
    from litellm.proxy.auth.auth_utils import get_request_route  # noqa: PLC0415  # proxy import cycle
    from litellm.proxy.mcp_server.bridge_token_flow import (  # noqa: PLC0415  # bridge flow imports this module
        custom_auth_configured,
    )
    from litellm.proxy.proxy_server import (  # noqa: PLC0415  # startup owns the active auth configuration
        general_settings,  # pyright: ignore[reportUnknownVariableType]  # legacy global is declared as a bare dict
    )

    if custom_auth_configured():
        try:
            return await user_api_key_auth(api_key=litellm_api_key, request=request)
        except (HTTPException, ProxyException):
            return None
    auth_settings: Final = auth_core.proxy_settings()
    check: Final = _identity_check(
        token, get_request_route(request), _PROXY_SETTINGS_ADAPTER.validate_python(general_settings), auth_settings
    )
    if check is None:
        return None
    if check != "oauth2":
        try:
            await _verify_identity(check, token, request, auth_settings)
        except Exception:  # noqa: BLE001  # any verification failure means LiteLLM does not vouch for this bearer
            return None
    try:
        return await user_api_key_auth(api_key=litellm_api_key, request=request)
    except (HTTPException, ProxyException, OAuth2TokenValidationError) as exc:
        if _caused_by(exc, UserNotFoundError) or _caused_by(exc, OAuth2TokenValidationError):
            return None
        raise


def _is_litellm_auth_admission_error(exc: Exception) -> bool:
    if isinstance(exc, HTTPException):
        return exc.status_code == 401
    if isinstance(exc, ProxyException):
        try:
            return int(exc.code) == 401
        except (TypeError, ValueError):
            return False
    return False


def _explicit_credential_matches_envelope(
    explicit_auth: UserAPIKeyAuth,
    presented_token: str,
    identity: EnvelopeIdentity,
) -> bool:
    """Match the stored key hash or user ID, including token-only mapped JWT keys."""
    match identity.subject_type:
        case "key_hash":
            return identity.subject in (hash_token(presented_token), explicit_auth.token)
        case "user_id":
            return explicit_auth.user_id is not None and explicit_auth.user_id == identity.subject
    return assert_never(identity.subject_type)


def _has_client_supplied_mcp_auth(
    mcp_auth_header: str | None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None,
) -> bool:
    return bool(mcp_auth_header) or bool(mcp_server_auth_headers)


def _agent_capped_servers(
    allowed_mcp_servers: Sequence[str],
    agent_servers: Sequence[str],
    agent_access_group_servers: frozenset[str] | None,
) -> tuple[str, ...] | None:
    if not agent_servers and agent_access_group_servers is None:
        return None
    return tuple(
        s
        for s in allowed_mcp_servers
        if (not agent_servers or s in agent_servers)
        and (agent_access_group_servers is None or s in agent_access_group_servers)
    )


def _intersect_tool_ceiling(own: Sequence[str] | None, ceiling: Sequence[str] | None) -> Sequence[str] | None:
    """The agent's own tool grants capped by its access-group ceiling, ``None`` only when neither bounds."""
    if ceiling is None:
        return own
    if own is None:
        return ceiling
    return tuple(set(own) & set(ceiling))


def is_mcp_admitted_user_subject(user_api_key_auth: UserAPIKeyAuth | None) -> bool:
    """True when this auth is a keyless subject admitted by the gateway session / bridge user
    path, as opposed to a JWT or other keyless auth that merely lacks a ``team_id``.

    Reads the server-only ``mcp_admitted_user_subject`` field, set only by ``reload_admitted_user``. It
    is deliberately NOT a ``metadata`` key, which is caller-controlled at key creation and so forgeable
    on a personal key to gain the team grant union or dodge the egress scrub; this field cannot be."""
    return user_api_key_auth is not None and user_api_key_auth.mcp_admitted_user_subject is True


_is_mcp_admitted_user_subject: Final = is_mcp_admitted_user_subject


def has_team_unbound_mcp_admin_view(user_api_key_auth: UserAPIKeyAuth | None) -> bool:
    return (
        user_api_key_auth is not None
        and user_api_key_has_admin_view(user_api_key_auth)
        and (not user_api_key_auth.team_id or user_api_key_auth.team_id == UI_TEAM_ID)
    )


def _gateway_dcr_challenge_target(
    route: str,
    mcp_servers: list[str] | None,
    client_ip: str | None,
) -> str | None:
    """Resolve a single path target whose sign-in metadata advertises the gateway."""
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    targets: Final = _parse_mcp_server_names_from_path(route, mcp_servers)
    if targets is None:
        return None
    server: Final = global_mcp_server_manager.get_mcp_server_by_identifier(targets[0], client_ip=client_ip)
    if server is None or not server.advertises_gateway_authorization_server:
        return None
    return targets[0]


def gateway_dcr_challenge_scope(
    route: str,
    mcp_servers: Sequence[str] | None,
    client_ip: str | None,
) -> str | None:
    if MCPRequestHandler.extract_target_server_names_from_path(route) or not mcp_servers:
        return None
    from litellm.proxy.mcp_server.gateway_dcr_flow import gateway_server_scope
    from litellm.proxy.mcp_server.mcp_server_manager import (
        global_mcp_server_manager,
    )

    resolved: Final = tuple(
        (entry, global_mcp_server_manager.get_mcp_server_by_identifier(entry, client_ip=client_ip))
        for entry in dict.fromkeys(mcp_servers)
    )
    if any(server is None or not server.advertises_gateway_authorization_server for _, server in resolved):
        return None
    servers: Final = tuple((entry, server) for entry, server in resolved if server is not None)
    first_by_id: Final = {server.server_id: (entry, server) for entry, server in reversed(servers)}
    unique_servers: Final = tuple(
        first_by_id[server_id] for server_id in dict.fromkeys(server.server_id for _, server in servers)
    )
    tokens: Final = tuple(
        gateway_server_scope(entry) or gateway_server_scope(server.server_id) for entry, server in unique_servers
    )
    if any(token is None for token in tokens):
        return None
    return " ".join(token for token in tokens if token is not None)


def _is_gateway_dcr_challenge_scope(
    route: str,
    mcp_servers: list[str] | None,
    mcp_auth_header: str | None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None,
    exc: Exception,
    client_ip: str | None,
) -> bool:
    """True when an unauthenticated MCP request should receive the RFC 9728 401
    challenge that advertises the gateway as the authorization server.

    Fires only for a genuine 401 with no client-supplied MCP auth headers (those mean
    the caller is not a cold-start DCR client), on the scopes the gateway's keyless
    flow serves: the aggregate ``/mcp`` endpoint, an ``x-mcp-servers``-scoped request
    (the resource the client configured is still ``/mcp``; a single eligible header
    target is also carried in the OAuth scope), or a per-server path whose single target
    advertises gateway-owned sign-in. Every other named target keeps its existing
    behavior, failing closed to the original admission error."""
    if not _is_litellm_auth_admission_error(exc):
        return False
    if _has_client_supplied_mcp_auth(mcp_auth_header, mcp_server_auth_headers):
        return False
    if len(MCPRequestHandler.extract_target_server_names_from_path(route)) == 0:
        return True
    return _gateway_dcr_challenge_target(route, mcp_servers, client_ip) is not None


def _gateway_dcr_challenge(
    request: Request,
    route: str,
    mcp_servers: list[str] | None,
    invalid_token: bool,
) -> HTTPException:
    """The RFC 9728 challenge pointing the client at the protected-resource metadata
    matching the scope it requested: the per-server document (same URL spelling the
    request arrived on) when the single target advertises gateway-owned sign-in,
    else a gateway document containing the public resource. Either way the client discovers the gateway
    as its authorization server and starts the same sign-in flow.

    ``invalid_token`` adds the RFC 6750 error code for a request that DID
    present a bearer that failed admission (expired or revoked), telling
    spec-compliant clients to re-authorize rather than retry; a request with
    no credentials at all gets the bare challenge per RFC 6750 section 3.1."""
    client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)
    target: Final = _gateway_dcr_challenge_target(route, mcp_servers, client_ip)
    server_scope: Final = gateway_dcr_challenge_scope(route, mcp_servers, client_ip) if target is None else None
    public_path: Final = get_route_relative_request_path(request.scope).rstrip("/")
    aggregate_resource: Final = public_path == "/mcp" or public_path.startswith("/mcp/")
    metadata_suffix: Final = f"{well_known_root_suffix()}/mcp" if aggregate_resource else ""
    resource_metadata_url: Final = (
        get_passthrough_resource_metadata_url(request.scope, target)
        if target is not None
        else f"{get_request_base_url(request)}/.well-known/oauth-protected-resource{metadata_suffix}"
    )
    error_attr: Final = 'error="invalid_token", ' if invalid_token else ""
    scope_attr: Final = f', scope="{server_scope}"' if server_scope is not None else ""
    return HTTPException(
        status_code=401,
        detail={
            "error": "authentication_required",
            "message": "Authenticate with the gateway to use the MCP endpoint.",
        },
        headers={"WWW-Authenticate": f'Bearer {error_attr}resource_metadata="{resource_metadata_url}"{scope_attr}'},
    )


def _admission_failure_fallback(
    request: Request,
    request_route: str,
    mcp_servers: list[str] | None,
    mcp_auth_header: str | None,
    mcp_server_auth_headers: dict[str, dict[str, str]] | None,
    exc: Exception,
    bearer_presented: bool,
) -> UserAPIKeyAuth:
    """Map a failed LiteLLM admission to its anonymous fallback or challenge.

    Two fallbacks exist, both gated on a genuine 401 with no client-supplied
    MCP auth headers. The pass-through cold start (RFC 9728 / MCP
    Authorization spec discovery return) admits anonymously so the route's
    401 emitter can produce the per-server challenge. The aggregate
    gateway-DCR scope converts the failure into the gateway's own
    resource_metadata challenge, with the RFC 6750 ``invalid_token`` error
    code when the caller DID present a bearer (an expired gateway session
    must re-authorize, not retry a dead token). Anything else re-raises the
    original admission error unchanged."""
    mcp_servers_from_path: Final = _parse_mcp_server_names_from_path(request_route, mcp_servers)
    if (
        mcp_servers_from_path is not None
        and not _has_client_supplied_mcp_auth(mcp_auth_header, mcp_server_auth_headers)
        and _is_litellm_auth_admission_error(exc)
        and (
            _is_mcp_passthrough_cold_start(
                mcp_servers_from_path,
                client_ip=IPAddressUtils.get_mcp_client_ip(request),
            )
            or (
                not bearer_presented
                and _is_legacy_delegate_cold_start(
                    mcp_servers_from_path,
                    client_ip=IPAddressUtils.get_mcp_client_ip(request),
                )
            )
        )
    ):
        verbose_logger.debug("MCP pass-through cold start: deferring admission to route 401 emitter")
        return UserAPIKeyAuth()
    if _is_gateway_dcr_challenge_scope(
        route=request_route,
        mcp_servers=mcp_servers,
        mcp_auth_header=mcp_auth_header,
        mcp_server_auth_headers=mcp_server_auth_headers,
        exc=exc,
        client_ip=IPAddressUtils.get_mcp_client_ip(request),
    ):
        raise _gateway_dcr_challenge(request, request_route, mcp_servers, invalid_token=bearer_presented) from exc
    raise exc


@dataclass(frozen=True, slots=True)
class MCPServerAccess:
    server_ids: tuple[str, ...]
    scope: Literal["unscoped", "scoped", "unresolved"] = "unscoped"


def _mcp_server_access_after_error(
    error: Exception,
    key_object_permission: LiteLLM_ObjectPermissionTable | None,
    *,
    require_readable_team_policy: bool,
) -> MCPServerAccess:
    if require_readable_team_policy:
        raise error
    if isinstance(error, UnloadableEntitlementError):
        verbose_logger.warning("Denying MCP access, entitlement unreadable: %s", error)
    else:
        verbose_logger.warning("Failed to get allowed MCP servers: %s", error)
    return MCPServerAccess(
        server_ids=(),
        scope="scoped" if getattr(key_object_permission, "mcp_servers", None) is not None else "unresolved",
    )


@dataclass(frozen=True, slots=True)
class DcrBridgeTarget:
    """The single DCR-bridge server a request targets, paired with the exact name the caller
    used to reach it (alias or server_name, whichever they typed), which is the spelling an
    ``invalid_token`` challenge must echo back."""

    requested_name: str
    server: MCPServer


class MCPRequestHandler:
    """
    Class to handle MCP request processing, including:
    1. Authentication via LiteLLM API keys
    2. MCP server configuration and routing
    3. Header extraction and validation

    Utilizes the main `user_api_key_auth` function to validate authentication

    Entitlement-fault contract (``get_allowed_mcp_servers`` / ``get_allowed_tools_for_server``)
    ------------------------------------------------------------------------------------------
    Every level (key, team, end user, agent, org) answers "which servers/tools does this level
    permit", and a level that answers nothing places no restriction. A lookup FAULT is not that
    answer, and the two callers resolve it differently on purpose:

    - A keyless gateway-admitted subject fails CLOSED on any fault at any level. Each of its grant
      sources is resolved independently and unioned, so a fault that returned "no restriction" would
      win the union as allow-all, and its per-source org ceiling is the ONLY org bound it has.
    - Key auth fails closed only where there is POSITIVE evidence an entitlement exists: a principal
      row that NAMES an ``object_permission_id`` we cannot load is a known entitlement with unknown
      contents (``UnloadableEntitlementError`` -> deny). A fault so early we cannot tell whether the
      principal is entitled at all leaves no ceiling, because that is the state that existed before
      the level did; denying there would refuse MCP to every caller, most of whom have no entitlement
      configured, for the duration of a cold-cache or DB fault.
    """

    LITELLM_API_KEY_HEADER_NAME_PRIMARY = SpecialHeaders.custom_litellm_api_key.value
    LITELLM_API_KEY_HEADER_NAME_SECONDARY = SpecialHeaders.openai_authorization.value

    # This is the header to use if you want LiteLLM to use this header for authenticating to the MCP server
    LITELLM_MCP_AUTH_HEADER_NAME = SpecialHeaders.mcp_auth.value

    LITELLM_MCP_SERVERS_HEADER_NAME = SpecialHeaders.mcp_servers.value

    LITELLM_MCP_ACCESS_GROUPS_HEADER_NAME = SpecialHeaders.mcp_access_groups.value

    @staticmethod
    def _should_use_dcr_bridge_for_oauth2(*, server: MCPServer, authorization_value: str) -> bool:
        return not (
            server.forward_authorized_token
            and not is_session_bearer_shaped(authorization_value)
            and not is_bridge_envelope_shaped(authorization_value)
        )

    @staticmethod
    async def _admit_oauth2_bearer(
        *,
        authorization_value: str,
        litellm_api_key: str,
        request: Request,
        request_route: str,
        mcp_servers: Sequence[str] | None,
        mcp_auth_header: str | None,
        mcp_server_auth_headers: Mapping[str, Mapping[str, str]] | None,
    ) -> UserAPIKeyAuth:
        mcp_servers_list: Final = list(mcp_servers) if mcp_servers is not None else None
        if is_session_bearer_shaped(authorization_value):
            return await MCPRequestHandler._admit_gateway_session(
                authorization_value=authorization_value,
                request=request,
                route=request_route,
                mcp_servers=mcp_servers_list,
            )
        client_ip: Final = IPAddressUtils.get_mcp_client_ip(request)
        if legacy_delegate_targets := MCPRequestHandler._legacy_delegate_targets(
            path=request_route,
            mcp_servers=mcp_servers_list,
            client_ip=client_ip,
        ):
            return await MCPRequestHandler._admit_legacy_delegate_bearer(
                authorization_value=authorization_value,
                litellm_api_key=litellm_api_key,
                targets=legacy_delegate_targets,
                request=request,
            )
        if forward_authorized_targets := MCPRequestHandler._forward_authorized_token_targets(
            path=request_route,
            mcp_servers=mcp_servers_list,
            client_ip=client_ip,
            authorization_value=authorization_value,
        ):
            return await MCPRequestHandler.admit_forward_authorized_token_bearer(
                authorization_value=authorization_value,
                litellm_api_key=litellm_api_key,
                targets=forward_authorized_targets,
                request=request,
                route=request_route,
                shared_route=not MCPRequestHandler._resolve_target_server_names(
                    path=request_route, mcp_servers_header=mcp_servers_list
                ),
            )
        try:
            return await user_api_key_auth(api_key=litellm_api_key, request=request)
        except (HTTPException, ProxyException) as exc:
            return _admission_failure_fallback(
                request=request,
                request_route=request_route,
                mcp_servers=mcp_servers_list,
                mcp_auth_header=mcp_auth_header,
                mcp_server_auth_headers=(
                    {k: dict(v) for k, v in mcp_server_auth_headers.items()}
                    if mcp_server_auth_headers is not None
                    else None
                ),
                exc=exc,
                bearer_presented=True,
            )

    @staticmethod
    async def process_mcp_request(
        scope: Scope,
    ) -> tuple[
        UserAPIKeyAuth,
        str | None,
        list[str] | None,
        dict[str, dict[str, str]] | None,
        dict[str, str] | None,
        dict[str, str] | None,
    ]:
        """
        Process and validate MCP request headers from the ASGI scope.
        This includes:
        1. Extracting and validating authentication headers
        2. Processing MCP server configuration
        3. Handling MCP-specific headers
        4. Handling oauth2 headers
        5. Raw headers - allows forwarding specific headers to the MCP server, specified by the admin.

        Args:
            scope: ASGI scope containing request information

        Returns:
            UserAPIKeyAuth containing validated authentication information
            mcp_auth_header: Optional[str] MCP auth header to be passed to the MCP server (deprecated)
            mcp_servers: Optional[List[str]] List of MCP servers and access groups to use
            mcp_server_auth_headers: Optional[Dict[str, str]] Server-specific auth headers in format {server_alias: auth_value}
            oauth2_headers: Optional[Dict[str, str]] OAuth2 headers
            raw_headers: Optional[Dict[str, str]] Raw headers to be forwarded to the MCP server
        Raises:
            HTTPException: If headers are invalid or missing required headers
        """
        async with global_manager().catalog.operation():
            headers: Final = MCPRequestHandler.safe_get_headers_from_scope(scope)

            # Check if there is an explicit LiteLLM API key (primary or configured custom header)
            from litellm.proxy.mcp_server.utils import (  # noqa: PLC0415  # lazy import avoids circular dependency
                _custom_litellm_key_header_name,  # pyright: ignore[reportPrivateUsage]  # reuse the shared credential-header setting
            )

            custom_key_header_name: Final = _custom_litellm_key_header_name()
            configured_key_value: Final = (
                headers.get(custom_key_header_name)
                if custom_key_header_name is not None
                and custom_key_header_name.lower() != MCPRequestHandler.LITELLM_API_KEY_HEADER_NAME_SECONDARY.lower()
                else None
            )
            has_explicit_litellm_key: Final = headers.get(
                MCPRequestHandler.LITELLM_API_KEY_HEADER_NAME_PRIMARY
            ) is not None or bool(configured_key_value)

            litellm_api_key: Final = MCPRequestHandler.get_litellm_api_key_from_headers(headers) or ""

            # Get the old mcp_auth_header for backward compatibility
            mcp_auth_header = MCPRequestHandler.get_mcp_auth_header_from_headers(  # rebind-ok: pre-existing rebinding on a rename-only line
                headers
            )

            # Get the new server-specific auth headers
            mcp_server_auth_headers = MCPRequestHandler.get_mcp_server_auth_headers_from_headers(  # rebind-ok: pre-existing rebinding on a rename-only line
                headers
            )

            # Get the oauth2 headers
            oauth2_headers = MCPRequestHandler.get_oauth2_headers_from_headers(  # rebind-ok: pre-existing rebinding on a rename-only line
                headers
            )

            # Parse MCP servers from header
            mcp_servers_header: Final = headers.get(MCPRequestHandler.LITELLM_MCP_SERVERS_HEADER_NAME)
            verbose_logger.debug("Raw MCP servers header: %s", mcp_servers_header)
            mcp_servers = None
            if mcp_servers_header is not None:
                try:
                    mcp_servers = [s.strip() for s in mcp_servers_header.split(",") if s.strip()]
                    verbose_logger.debug("Parsed MCP servers: %s", mcp_servers)
                except Exception as e:
                    verbose_logger.debug("Error parsing mcp_servers header: %s", e)
                    mcp_servers = None
                if mcp_servers_header == "" or (mcp_servers is not None and len(mcp_servers) == 0):
                    mcp_servers = []
            # Create a proper Request object with mock body method to avoid ASGI receive channel issues
            request: Final = _admission_request(scope)
            # Inline import — auth_utils participates in a proxy import cycle.
            from litellm.proxy.auth.auth_utils import (  # noqa: PLC0415
                get_request_route,
            )

            request_route: Final = get_request_route(request)
            # Only OAuth metadata routes registered under /.well-known/ are public.
            if request_route.startswith("/.well-known/"):
                validated_user_api_key_auth = UserAPIKeyAuth()
            elif (
                has_explicit_litellm_key
                and oauth2_headers
                and is_bridge_envelope_shaped(oauth2_headers["Authorization"])
                and (
                    dual_bridge_target := MCPRequestHandler._single_dcr_bridge_delegate_target(
                        path=request_route,
                        mcp_servers=mcp_servers,
                        client_ip=IPAddressUtils.get_mcp_client_ip(request),
                    )
                )
                is not None
            ):
                (
                    validated_user_api_key_auth,
                    mcp_server_auth_headers,
                ) = await MCPRequestHandler._admit_dcr_bridge_dual_credential(
                    server=dual_bridge_target.server,
                    requested_name=dual_bridge_target.requested_name,
                    authorization_value=oauth2_headers["Authorization"],
                    litellm_api_key=litellm_api_key,
                    mcp_server_auth_headers=mcp_server_auth_headers,
                    request=request,
                    route=request_route,
                )
            elif has_explicit_litellm_key:
                # An explicit x-litellm-api-key (or configured litellm_key_header_name)
                # is always a LiteLLM credential, even for a delegated server, so validate
                # it: identity / spend / rate limits resolve and any stored upstream token
                # can be forwarded.
                explicit_key_value: Final = (
                    headers.get(MCPRequestHandler.LITELLM_API_KEY_HEADER_NAME_PRIMARY)
                    or configured_key_value
                    or litellm_api_key
                )
                validated_user_api_key_auth = await user_api_key_auth(
                    api_key=f"Bearer {_get_bearer_token_or_received_api_key(explicit_key_value)}",
                    request=request,
                )
            elif MCPRequestHandler._target_servers_are_true_passthrough(
                path=request_route,
                mcp_servers=mcp_servers,
                client_ip=IPAddressUtils.get_mcp_client_ip(request),
            ) or (
                MCPRequestHandler._single_dcr_bridge_delegate_target(
                    path=request_route,
                    mcp_servers=mcp_servers,
                    client_ip=IPAddressUtils.get_mcp_client_ip(request),
                )
                is not None
                and not oauth2_headers
                and not mcp_server_auth_headers
                and not mcp_auth_header
            ):
                validated_user_api_key_auth = UserAPIKeyAuth()
            elif (
                (
                    bridge_delegate_target := MCPRequestHandler._single_dcr_bridge_delegate_target(
                        path=request_route,
                        mcp_servers=mcp_servers,
                        client_ip=IPAddressUtils.get_mcp_client_ip(request),
                    )
                )
                is not None
                and oauth2_headers
                and MCPRequestHandler._should_use_dcr_bridge_for_oauth2(
                    server=bridge_delegate_target.server,
                    authorization_value=oauth2_headers["Authorization"],
                )
            ):
                (
                    validated_user_api_key_auth,
                    mcp_server_auth_headers,
                ) = await MCPRequestHandler._admit_dcr_bridge_authorization(
                    server=bridge_delegate_target.server,
                    requested_name=bridge_delegate_target.requested_name,
                    authorization_value=oauth2_headers["Authorization"],
                    litellm_api_key=litellm_api_key,
                    mcp_server_auth_headers=mcp_server_auth_headers,
                    request=request,
                    route=request_route,
                )
            elif oauth2_headers:
                validated_user_api_key_auth = await MCPRequestHandler._admit_oauth2_bearer(
                    authorization_value=oauth2_headers["Authorization"],
                    litellm_api_key=litellm_api_key,
                    request=request,
                    request_route=request_route,
                    mcp_servers=mcp_servers,
                    mcp_auth_header=mcp_auth_header,
                    mcp_server_auth_headers=mcp_server_auth_headers,
                )
            else:
                try:
                    validated_user_api_key_auth = await user_api_key_auth(api_key=litellm_api_key, request=request)
                except (HTTPException, ProxyException) as exc:
                    validated_user_api_key_auth = _admission_failure_fallback(
                        request=request,
                        request_route=request_route,
                        mcp_servers=mcp_servers,
                        mcp_auth_header=mcp_auth_header,
                        mcp_server_auth_headers=mcp_server_auth_headers,
                        exc=exc,
                        bearer_presented=False,
                    )

            # Scrub gateway-shaped credentials and the exact LiteLLM credential that admitted this request.
            raw_headers = dict(headers)
            from litellm.proxy.proxy_server import general_settings

            custom_key_header_name: Final = OPTIONAL_STRING_ADAPTER.validate_python(
                general_settings.get("litellm_key_header_name")
            )
            admitted_credential: Final = (
                None
                if validated_user_api_key_auth.mcp_forwards_caller_authorization
                else MCPRequestHandler.caller_admission_credential(
                    headers,
                    validated_user_api_key_auth,
                    custom_key_header_name=custom_key_header_name,
                )
            )
            (
                oauth2_headers,
                raw_headers,
                mcp_auth_header,
                mcp_server_auth_headers,
            ) = MCPRequestHandler.scrub_gateway_admission_credentials(
                admitted=is_mcp_admitted_user_subject(validated_user_api_key_auth),
                oauth2_headers=oauth2_headers,
                raw_headers=raw_headers,
                mcp_auth_header=mcp_auth_header,
                mcp_server_auth_headers=mcp_server_auth_headers,
                admitted_credential=admitted_credential,
            )

            if not request_route.startswith("/.well-known/"):
                targeted_true_passthrough: Final = MCPRequestHandler._targeted_true_passthrough_servers(
                    path=request_route,
                    mcp_servers=mcp_servers,
                    client_ip=IPAddressUtils.get_mcp_client_ip(request),
                )
                if targeted_true_passthrough:
                    await MCPRequestHandler._validate_true_passthrough_jwt_if_configured(
                        targets=targeted_true_passthrough,
                        mcp_server_auth_headers=mcp_server_auth_headers,
                        mcp_auth_header=mcp_auth_header,
                        oauth2_headers=oauth2_headers,
                        request=request,
                    )

            return (
                validated_user_api_key_auth,
                mcp_auth_header,
                mcp_servers,
                mcp_server_auth_headers,
                oauth2_headers,
                raw_headers,
            )

    @staticmethod
    def _is_gateway_admission_credential(value: str | None) -> bool:
        """True when a header value is a gateway admission credential — a session bearer or bridge
        envelope. It proves who signed in to the GATEWAY, never a valid UPSTREAM token, so it must never
        be forwarded (a hostile upstream could capture and replay it against the aggregate ``/mcp`` scope)."""
        return value is not None and (is_session_bearer_shaped(value) or is_bridge_envelope_shaped(value))

    @staticmethod
    def _is_caller_admission_key(value: str | None, admitted_credential: str | None) -> bool:
        if value is None or admitted_credential is None:
            return False
        normalized_value: Final = _normalize_caller_admission_credential(value)
        normalized_admitted_credential: Final = _normalize_caller_admission_credential(admitted_credential)
        return bool(
            normalized_value
            and normalized_admitted_credential
            and secrets.compare_digest(normalized_value.encode(), normalized_admitted_credential.encode())
        )

    @staticmethod
    def scrub_gateway_admission_credentials(
        admitted: bool,
        oauth2_headers: dict[str, str] | None,
        raw_headers: dict[str, str],
        mcp_auth_header: str | None,
        mcp_server_auth_headers: dict[str, dict[str, str]] | None,
        *,
        admitted_credential: str | None,
    ) -> tuple[dict[str, str] | None, dict[str, str], str | None, dict[str, dict[str, str]] | None]:
        """Remove gateway-shaped credentials from every egress header context, and the caller's admitted
        credential from the implicitly forwarded top-level ``Authorization``. Raw headers (only forwarded
        when a server lists them in ``extra_headers``), ``x-mcp-auth`` and ``x-mcp-{alias}-authorization``
        keep the caller's LiteLLM key, since the admin or caller chose to send it there."""
        gateway_shaped: Final = MCPRequestHandler._is_gateway_admission_credential

        authz: Final = oauth2_headers.get("Authorization") if oauth2_headers else None
        if admitted or gateway_shaped(authz) or MCPRequestHandler._is_caller_admission_key(authz, admitted_credential):
            oauth2_headers = None

        raw_headers = {
            k: v
            for k, v in raw_headers.items()
            if not ((admitted and k.lower() == "authorization") or gateway_shaped(v))
        }

        if gateway_shaped(mcp_auth_header):
            mcp_auth_header = None

        if mcp_server_auth_headers:
            stripped: Final = {
                alias: {h: val for h, val in hdrs.items() if not gateway_shaped(val)}
                for alias, hdrs in mcp_server_auth_headers.items()
            }
            mcp_server_auth_headers = {alias: hdrs for alias, hdrs in stripped.items() if hdrs}

        return oauth2_headers, raw_headers, mcp_auth_header, mcp_server_auth_headers

    _scrub_gateway_admission_credentials = scrub_gateway_admission_credentials

    @staticmethod
    def extract_target_server_names_from_path(path: str) -> list[str]:
        """
        Extract the target MCP server name(s) from the standard MCP transport
        URL patterns: ``/mcp/{server_name_or_csv}[/...]`` and
        ``/{server_name}/mcp[/...]``. Returns ``[]`` for any other path so
        callers fail closed when the target cannot be resolved.

        Mirrors the regex-based parser in ``server.py::_get_mcp_servers_in_path``
        so the names used for auth gating match the names used for downstream
        filtering. Without this alignment, an attacker could craft
        ``/mcp/<delegated_server>/<garbage>`` so that auth treats the request
        as targeting the delegate server (bypassing LiteLLM auth) while
        downstream filtering sees a different (non-existent) target and falls
        back to the caller's full allowed-server set.

        REST/admin endpoints, OAuth2 server endpoints
        (``/{server_name}/authorize``, ``/token`` etc.), and ``.well-known``
        discovery routes intentionally fall through — those flows do not need
        OAuth2 token passthrough. Clients aggregating multiple servers should
        use ``x-mcp-servers`` on a path that does not encode a target.
        """
        # ``/{server_name}/mcp[/...]`` form — single server. The literal
        # ``mcp`` must be the second segment (not the first, which would be
        # the ``/mcp/...`` form handled below). This branch must stay in sync
        # with ``server.py::_get_mcp_servers_in_path``, which also accepts the
        # un-rewritten form (some entry points may skip the
        # ``dynamic_mcp_route`` rewrite).
        if path.rstrip("/") in ("/mcp/sse", "/mcp/sse/messages"):
            return []
        segments: Final = [s for s in path.split("/") if s]
        if len(segments) >= 2 and segments[1] == "mcp" and segments[0] != "mcp":
            return [segments[0]]

        # ``/mcp/...`` form — server name(s) may contain a slash (e.g.
        # ``custom_solutions/user_123``) and may be a comma-separated list.
        # Use the same parsing logic as ``_get_mcp_servers_in_path`` so the
        # parsed names match downstream routing.
        mcp_path_match: Final = re.match(r"^/mcp/([^?#]+)(?:\?.*)?(?:#.*)?$", path)
        if not mcp_path_match:
            return []
        servers_and_path: Final = mcp_path_match.group(1)
        if not servers_and_path:
            return []

        if "," in servers_and_path:
            # Comma-separated servers, possibly followed by a trailing path.
            path_match: Final = re.search(r"/([^/,]+(?:/[^/,]+)*)$", servers_and_path)
            if path_match:
                servers_part = servers_and_path[: -(len(path_match.group(1)) + 1)]
            else:
                servers_part = servers_and_path
            return [s.strip() for s in servers_part.split(",") if s.strip()]

        # Single-server case — server name may contain at most one slash.
        single_server_match: Final = re.match(r"^([^/]+(?:/[^/]+)?)(?:/.*)?$", servers_and_path)
        if single_server_match:
            return [single_server_match.group(1)]
        return [servers_and_path]

    @staticmethod
    def _targeted_true_passthrough_servers(
        path: str, mcp_servers: Sequence[str] | None, client_ip: str | None
    ) -> tuple[MCPServer, ...]:
        """Every resolved targeted server whose ``auth_type == true_passthrough``, even in mixed-target requests."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )
        from litellm.types.mcp import MCPAuth

        target_names: Final = MCPRequestHandler._resolve_target_server_names(path=path, mcp_servers_header=mcp_servers)
        if not target_names:
            return ()

        resolved: Final = tuple(
            server
            for name in target_names
            if (server := global_mcp_server_manager.get_mcp_server_by_name(name, client_ip=client_ip)) is not None
            and server.auth_type == MCPAuth.true_passthrough
        )
        return resolved

    @staticmethod
    def _target_servers_are_true_passthrough(path: str, mcp_servers: list[str] | None, client_ip: str | None) -> bool:
        """
        True only when EVERY MCP server the request targets is ``auth_type == true_passthrough``.
        Fails closed when any target does not opt in or cannot be resolved.

        Used by :meth:`process_mcp_request` to skip LiteLLM admission auth entirely: the gateway is a
        transparent proxy and the caller's ``Authorization`` is an upstream token, never a LiteLLM key.
        A mixed-target request keeps normal auth.
        """
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )
        from litellm.types.mcp import MCPAuth

        target_names: Final = MCPRequestHandler._resolve_target_server_names(path=path, mcp_servers_header=mcp_servers)
        if not target_names:
            return False

        resolved: Final = tuple(
            global_mcp_server_manager.get_mcp_server_by_name(name, client_ip=client_ip) for name in target_names
        )
        return all(server is not None and server.auth_type == MCPAuth.true_passthrough for server in resolved)

    @staticmethod
    def _true_passthrough_requires_jwt_validation(server: MCPServer) -> bool:
        return any(aud.strip() for aud in (server.accepted_audiences or ())) or any(
            scope.strip() for scope in (server.required_scopes or ())
        )

    @staticmethod
    def _resolve_true_passthrough_server_token(
        server: MCPServer,
        *,
        mcp_server_auth_headers: Mapping[str, Mapping[str, str]] | None,
        mcp_auth_header: str | None,
        oauth2_headers: Mapping[str, str] | None,
    ) -> str | None:
        """Resolve the exact bearer credential upstream forwarding will send for ``server``.

        Matches ``prepare_upstream_client`` precedence: ``_server_auth_header_for`` picks the
        per-server header map/value (if present) or else ``x-mcp-auth``; if that chosen entry
        carries an ``Authorization`` credential it wins, otherwise egress falls back to
        ``oauth2_headers["Authorization"]`` (never back to ``x-mcp-auth`` when a per-server
        header map without ``Authorization`` was supplied).
        """
        from litellm.proxy.mcp_server.utils import (
            lookup_mcp_server_auth_in_headers,  # noqa: PLC0415  # lazy proxy import avoids circular dependency
        )

        per_server: Final = (
            lookup_mcp_server_auth_in_headers(
                mcp_server_auth_headers,
                alias=server.alias,
                server_name=server.server_name,
                access_groups=server.access_groups,
            )
            if mcp_server_auth_headers
            else None
        )
        selected_header: Final = mcp_auth_header if per_server is None else per_server
        if isinstance(selected_header, Mapping):
            per_server_auth: Final = next((v for k, v in selected_header.items() if k.lower() == "authorization"), None)
            if per_server_auth is not None:
                return per_server_auth
            if server.spec_path and mcp_auth_header:
                return mcp_auth_header
        elif isinstance(selected_header, str) and selected_header:
            return selected_header
        return (oauth2_headers or {}).get("Authorization")

    @staticmethod
    def _true_passthrough_challenge_headers(
        server: MCPServer,
        *,
        request: Request | None,
        invalid_token: bool,
    ) -> Mapping[str, str] | None:
        if request is None:
            return None
        server_name: Final = server.alias or server.server_name
        if not server_name:
            return None
        resource_metadata_url: Final = get_passthrough_resource_metadata_url(request.scope, server_name)
        error_attr: Final = 'error="invalid_token", ' if invalid_token else ""
        return {"WWW-Authenticate": f'Bearer {error_attr}resource_metadata="{resource_metadata_url}"'}

    @staticmethod
    async def _validate_single_true_passthrough_server(
        server: MCPServer,
        *,
        raw_credential: str | None,
        request: Request | None = None,
    ) -> None:
        """Stateless fail-closed JWT gate for one configured ``true_passthrough`` server."""
        if not MCPRequestHandler._true_passthrough_requires_jwt_validation(server):
            return

        from litellm.proxy.auth import (
            core as auth_core,  # noqa: PLC0415  # lazy proxy import avoids circular dependency
        )
        from litellm.proxy.auth import jwt as proxy_jwt  # noqa: PLC0415  # lazy proxy import avoids circular dependency

        token: Final = _normalize_caller_admission_credential(raw_credential or "")
        if not token or not proxy_jwt.is_jwt(token):
            raise HTTPException(
                status_code=401,
                detail={
                    "error": "invalid_token",
                    "error_description": "true_passthrough JWT validation requires a verifiable JWT bearer token.",
                },
                headers=MCPRequestHandler._true_passthrough_challenge_headers(
                    server, request=request, invalid_token=bool(token)
                ),
            )

        auth_settings: Final = auth_core.proxy_settings()
        server_audiences: Final = MCPRequestHandler._resolve_forward_authorized_token_audiences((server,))
        try:
            claims: Final = await proxy_jwt.verify(auth_settings, token, audience=server_audiences)
        except (HTTPException, ProxyException):
            raise
        except Exception as e:  # noqa: BLE001  # RustDenial.Plain raises bare Exception; fail closed 401
            MCPRequestHandler._raise_503_if_db_unavailable(e)
            raise HTTPException(
                status_code=401,
                detail=f"Authentication Error, {e}",
                headers=MCPRequestHandler._true_passthrough_challenge_headers(
                    server, request=request, invalid_token=True
                ),
            ) from None

        MCPRequestHandler._enforce_target_audiences((server,), claims)
        MCPRequestHandler._enforce_required_scopes(server, claims)

    @staticmethod
    async def _validate_true_passthrough_jwt_if_configured(
        *,
        targets: Sequence[MCPServer],
        mcp_server_auth_headers: Mapping[str, Mapping[str, str]] | None = None,
        mcp_auth_header: str | None = None,
        oauth2_headers: Mapping[str, str] | None = None,
        request: Request | None = None,
    ) -> None:
        """Stateless fail-closed JWT gate for ``true_passthrough`` servers that opt into
        ``accepted_audiences`` or ``required_scopes``.

        Verifies signature, issuer, expiration, audience, and scopes against the proxy's JWKS
        for the exact credential each configured server will forward upstream, without looking up
        a LiteLLM user/team or running LiteLLM MCP permission checks. Servers that configure
        neither ``accepted_audiences`` nor ``required_scopes`` are skipped unchanged.
        """
        configured_targets: Final = tuple(
            server for server in targets if MCPRequestHandler._true_passthrough_requires_jwt_validation(server)
        )
        if not configured_targets:
            return

        for server in configured_targets:
            await MCPRequestHandler._validate_single_true_passthrough_server(
                server,
                raw_credential=MCPRequestHandler._resolve_true_passthrough_server_token(
                    server,
                    mcp_server_auth_headers=mcp_server_auth_headers,
                    mcp_auth_header=mcp_auth_header,
                    oauth2_headers=oauth2_headers,
                ),
                request=request,
            )

    @staticmethod
    def _legacy_delegate_targets(
        path: str, mcp_servers: Sequence[str] | None, client_ip: str | None
    ) -> tuple[MCPServer, ...]:
        """Every server the request targets when ALL of them are legacy ``delegate_auth_to_upstream``
        servers, else ``()``. Names resolve the way downstream routing resolves them, so a permissive
        ``x-mcp-servers`` header cannot open the gate for a stricter path target."""
        from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # manager imports this module
            global_mcp_server_manager,
            is_legacy_upstream_delegate,
        )

        servers: Final = tuple(
            global_mcp_server_manager.get_mcp_server_by_name(name, client_ip=client_ip)
            for name in MCPRequestHandler._resolve_target_server_names(path=path, mcp_servers_header=mcp_servers)
        )
        delegates: Final = tuple(
            server for server in servers if server is not None and is_legacy_upstream_delegate(server)
        )
        return delegates if servers and len(delegates) == len(servers) else ()

    @staticmethod
    async def _admit_legacy_delegate_bearer(
        authorization_value: str,
        litellm_api_key: str,
        targets: tuple[MCPServer, ...],
        request: Request,
    ) -> UserAPIKeyAuth:
        """Admit a bare ``Authorization`` bearer sent to legacy ``delegate_auth_to_upstream`` servers.

        A LiteLLM credential runs normal admission, and its errors propagate. Any other bearer is the
        upstream token and is marked for forwarding: a user it also proves who is granted every target is
        admitted as that user, and every other caller is admitted anonymously."""
        from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # manager imports this module
            global_mcp_server_manager,
        )

        token: Final = _normalize_caller_admission_credential(authorization_value)
        if await _bearer_is_litellm_credential(token):
            return await user_api_key_auth(api_key=litellm_api_key, request=request)
        identity: Final = await _upstream_bearer_identity(token, litellm_api_key, request)
        if identity is not None:
            allowed: Final = frozenset(await global_mcp_server_manager.get_allowed_mcp_servers(identity))
            if all(server.server_id in allowed for server in targets):
                return identity.model_copy(update={"mcp_forwards_caller_authorization": True})
        return UserAPIKeyAuth().model_copy(update={"mcp_forwards_caller_authorization": True})

    @staticmethod
    def _unverified_jwt_payload(authorization_value: str) -> Mapping[str, object] | None:
        import base64
        import binascii
        import json

        from litellm.proxy.auth import jwt as proxy_jwt
        from litellm.proxy.mcp_server.mcp_server_manager import LITELLM_VIRTUAL_KEY_PREFIX

        token: Final = _normalize_caller_admission_credential(authorization_value)
        if not token or token.startswith(LITELLM_VIRTUAL_KEY_PREFIX) or not proxy_jwt.is_jwt(token):
            return None
        parts: Final = token.split(".")
        if len(parts) != 3:
            return None
        try:
            padded: Final = parts[1] + "=" * (-len(parts[1]) % 4)
            payload: Final = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))
        except (ValueError, TypeError, binascii.Error, UnicodeError, RecursionError):
            return None
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _unverified_jwt_audiences(authorization_value: str) -> frozenset[str]:
        """Extract unverified ``aud`` values from a JWT solely for shared-``/mcp`` candidate selection.

        Never trusted for authentication or authorization; every candidate still goes through
        fail-closed cryptographic verification in ``admit_forward_authorized_token_bearer``.
        """
        payload: Final = MCPRequestHandler._unverified_jwt_payload(authorization_value)
        if payload is None:
            return frozenset()
        raw_aud: Final = payload.get("aud")
        if isinstance(raw_aud, str) and raw_aud.strip():
            return frozenset((raw_aud.strip(),))
        if isinstance(raw_aud, list):
            return frozenset(item.strip() for item in raw_aud if isinstance(item, str) and item.strip())
        return frozenset()

    @staticmethod
    def _forward_authorized_token_targets(
        path: str,
        mcp_servers: Sequence[str] | None,
        client_ip: str | None,
        authorization_value: str | None = None,
    ) -> tuple[MCPServer, ...]:
        """Every server the request targets when ALL of them are ``oauth_delegate`` with
        ``forward_authorized_token=True``, else ``()``.

        On the shared ``/mcp`` route (no named server in path or ``x-mcp-servers``), selects the
        registered ``forward_authorized_token=True`` servers whose ``accepted_audiences`` matches
        the caller JWT's ``aud`` claim so full cryptographic verification runs only for those servers.
        """
        from litellm.proxy import proxy_server as proxy_server_module
        from litellm.proxy.mcp_server.mcp_server_manager import (  # noqa: PLC0415  # manager imports this module
            global_mcp_server_manager,
            is_forward_authorized_token_server,
        )

        target_names: Final = MCPRequestHandler._resolve_target_server_names(path=path, mcp_servers_header=mcp_servers)
        if target_names:
            servers: Final = tuple(
                global_mcp_server_manager.get_mcp_server_by_name(name, client_ip=client_ip) for name in target_names
            )
            eligible: Final = tuple(
                server for server in servers if server is not None and is_forward_authorized_token_server(server)
            )
            return eligible if servers and len(eligible) == len(servers) else ()

        if not authorization_value:
            return ()
        payload: Final = MCPRequestHandler._unverified_jwt_payload(authorization_value)
        if payload is None:
            return ()
        raw_issuer: Final[object] = payload.get("iss")
        issuer: Final = raw_issuer if isinstance(raw_issuer, str) else None
        if (
            proxy_server_module.user_custom_auth is None
            and proxy_server_module.litellm_jwtauth.get_virtual_key_claim_field(issuer) is not None
        ):
            return ()
        token_audiences: Final = MCPRequestHandler._unverified_jwt_audiences(authorization_value)
        if not token_audiences:
            return ()
        registry_servers: Final = global_mcp_server_manager.get_registry().values()
        matched: Final = tuple(
            server
            for server in registry_servers
            if is_forward_authorized_token_server(server)
            and global_mcp_server_manager.is_server_accessible_from_ip(server, client_ip)
            and server.accepted_audiences
            and any(aud.strip() in token_audiences for aud in server.accepted_audiences if aud.strip())
        )
        return matched

    _SCOPE_SEQUENCE_ADAPTER: Final[TypeAdapter[tuple[object, ...]]] = TypeAdapter(tuple[object, ...])
    _JWT_CLAIMS_ADAPTER: Final[TypeAdapter[Mapping[object, object]]] = TypeAdapter(Mapping[object, object])
    _REQUEST_DATA_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])

    @staticmethod
    def _lookup_jwt_claim(claims: Mapping[object, object], field: str) -> object:
        if field in claims:
            return claims[field]
        if "." not in field:
            return None
        parts: Final = field.split(".", 1)
        nested: Final = claims.get(parts[0])
        if not isinstance(nested, Mapping):
            return None
        return MCPRequestHandler._lookup_jwt_claim(
            MCPRequestHandler._JWT_CLAIMS_ADAPTER.validate_python(nested), parts[1]
        )

    @staticmethod
    def _extract_jwt_scopes(claims: Mapping[object, object], scopes_jwt_field: str) -> frozenset[str]:
        """Read scopes from ``claims[scopes_jwt_field]`` (supports space-separated strings and string lists)."""
        field: Final = (scopes_jwt_field or "scp").strip() or "scp"
        raw: Final = MCPRequestHandler._lookup_jwt_claim(claims, field)
        if isinstance(raw, str):
            return frozenset(part for part in raw.split() if part)
        if isinstance(raw, (list, tuple)):
            items: Final = MCPRequestHandler._SCOPE_SEQUENCE_ADAPTER.validate_python(raw)
            return frozenset(item.strip() for item in items if isinstance(item, str) and item.strip())
        return frozenset()

    @staticmethod
    def _enforce_required_scopes(server: MCPServer, claims: Mapping[object, object]) -> None:
        required: Final = server.required_scopes
        if not required:
            return
        present: Final = MCPRequestHandler._extract_jwt_scopes(claims, server.scopes_jwt_field)
        missing: Final = [scope for scope in required if scope not in present]
        if missing:
            server_label: Final = server.alias or server.server_name or server.server_id
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "insufficient_scope",
                    "error_description": (
                        f"Token is missing required scope(s) for MCP server '{server_label}': {', '.join(missing)}"
                    ),
                },
            )

    @staticmethod
    def _resolve_forward_authorized_token_audiences(
        targets: Sequence[MCPServer],
    ) -> list[str] | None:  # mutable-ok: passed to Rust authorize_jwt audience parameter
        """Union ``accepted_audiences`` across targets that configure them; ``None`` if none configure them."""
        audiences: Final = list(
            dict.fromkeys(  # comprehension-ok: deduplicate target audiences in insertion order
                cleaned
                for server in targets
                for raw_aud in (server.accepted_audiences or ())
                if (cleaned := raw_aud.strip())
            )
        )
        return audiences or None

    @staticmethod
    def _extract_verified_jwt_audiences(claims: Mapping[object, object]) -> frozenset[str]:
        raw_aud: Final[object] = claims.get("aud")
        if isinstance(raw_aud, str):
            stripped: Final = raw_aud.strip()
            return frozenset({stripped}) if stripped else frozenset()
        if isinstance(raw_aud, Sequence) and not isinstance(raw_aud, (str, bytes)):
            items: Final = MCPRequestHandler._SCOPE_SEQUENCE_ADAPTER.validate_python(raw_aud)
            return frozenset(item.strip() for item in items if isinstance(item, str) and item.strip())
        return frozenset()

    @staticmethod
    def _enforce_target_audiences(
        targets: Sequence[MCPServer],
        claims: Mapping[object, object],
    ) -> None:
        token_audiences: Final = MCPRequestHandler._extract_verified_jwt_audiences(claims)
        for server in targets:
            allowed: Final = tuple(aud.strip() for aud in (server.accepted_audiences or ()) if aud.strip())
            if allowed and not any(aud in token_audiences for aud in allowed):
                server_label: Final = server.alias or server.server_name or server.server_id
                raise HTTPException(
                    status_code=401,
                    detail={
                        "error": "invalid_token",
                        "error_description": f"Token audience is not accepted for MCP server '{server_label}'.",
                    },
                )

    @staticmethod
    def _select_shared_forward_server_ids(
        targets: Sequence[MCPServer], claims: Mapping[object, object]
    ) -> tuple[str, ...]:
        verified_audiences: Final = MCPRequestHandler._extract_verified_jwt_audiences(claims)
        aud_matched: Final = tuple(
            server
            for server in targets
            if not server.accepted_audiences
            or any(aud.strip() in verified_audiences for aud in server.accepted_audiences if aud.strip())
        )
        authorized_ids: Final[list[str]] = []  # mutable-ok: accumulates per-server scope checks
        scope_errors: Final[list[HTTPException]] = []  # mutable-ok: preserves first scope denial
        for server in aud_matched:
            try:
                MCPRequestHandler._enforce_required_scopes(server, claims)
            except HTTPException as exc:
                scope_errors.append(exc)
                continue
            authorized_ids.append(server.server_id)
        if authorized_ids:
            return tuple(authorized_ids)
        if scope_errors:
            raise scope_errors[0]
        raise HTTPException(
            status_code=401,
            detail={
                "error": "invalid_token",
                "error_description": "Token audience does not match any authorized MCP server.",
            },
        )

    @staticmethod
    async def _maybe_run_custom_auth(
        request: Request,
        token: str,
        user_custom_auth: Callable[..., Awaitable[object]] | None,
    ) -> UserAPIKeyAuth | str | None:
        from litellm.proxy.auth import (
            user_api_key_auth as user_api_key_auth_module,  # noqa: PLC0415  # lazy proxy import avoids circular dependency
        )

        enterprise_custom_auth: Final[object] = getattr(user_api_key_auth_module, "enterprise_custom_auth", None)
        if enterprise_custom_auth is None and user_custom_auth is None:
            return None
        try:
            raw_custom_auth: Final = await user_api_key_auth_module.custom_auth(request, token, user_custom_auth)
        except (HTTPException, ProxyException):
            raise
        except Exception as e:
            raise HTTPException(
                status_code=401,
                detail={"error": f"Authentication Error: {e}"},
            ) from e
        if isinstance(raw_custom_auth, (UserAPIKeyAuth, str)):
            return raw_custom_auth
        return None

    @staticmethod
    async def _verify_forward_token_jwt_claims(
        *,
        auth_settings: RustAuthSettings,
        token: str,
        audience_override: Sequence[str] | None,
    ) -> Mapping[str, object]:
        from litellm.proxy.auth import jwt as proxy_jwt  # noqa: PLC0415  # lazy proxy import avoids circular dependency

        try:
            return await proxy_jwt.verify(auth_settings, token, audience=audience_override)
        except (HTTPException, ProxyException):
            raise
        except Exception as e:  # noqa: BLE001  # RustDenial.Plain raises bare Exception; fail closed 401
            MCPRequestHandler._raise_503_if_db_unavailable(e)
            raise HTTPException(status_code=401, detail=f"Authentication Error, {e}") from None

    @staticmethod
    async def admit_forward_authorized_token_bearer(
        authorization_value: str,
        litellm_api_key: str,
        targets: Sequence[MCPServer],
        request: Request,
        route: str,
        *,
        shared_route: bool = False,
    ) -> UserAPIKeyAuth:
        """Fail-closed single-token JWT admission for ``oauth_delegate`` + ``forward_authorized_token=True``.

        LiteLLM virtual keys (``sk-...``) or other non-JWT LiteLLM credentials run normal admission and are
        never marked for upstream forwarding. IdP JWTs are verified in Rust against per-server
        ``accepted_audiences``, checked against LiteLLM common checks and per-server ``required_scopes``,
        and then marked for byte-for-byte upstream forwarding.
        """
        from litellm.proxy.auth import (
            core as auth_core,  # noqa: PLC0415  # lazy proxy import avoids circular dependency
        )
        from litellm.proxy.auth import jwt as proxy_jwt  # noqa: PLC0415  # lazy proxy import avoids circular dependency
        from litellm.proxy.auth import (
            user_api_key_auth as user_api_key_auth_module,  # noqa: PLC0415  # lazy proxy import avoids circular dependency
        )
        from litellm.proxy.mcp_server.mcp_server_manager import (
            LITELLM_VIRTUAL_KEY_PREFIX,  # noqa: PLC0415  # lazy proxy import avoids circular dependency
        )

        token: Final = _normalize_caller_admission_credential(authorization_value)
        if not token:
            raise HTTPException(
                status_code=401,
                detail={"error": "invalid_token", "error_description": "Missing bearer token."},
            )
        if token.startswith(LITELLM_VIRTUAL_KEY_PREFIX) or await _bearer_is_litellm_credential(token):
            # LiteLLM virtual key / credential: run normal admission and NEVER forward upstream.
            return await user_api_key_auth(api_key=litellm_api_key, request=request)
        if not proxy_jwt.is_jwt(token):
            raise HTTPException(
                status_code=401,
                detail={
                    "error": "invalid_token",
                    "error_description": "forward_authorized_token requires a verifiable JWT bearer token.",
                },
            )

        from litellm.proxy import (  # noqa: PLC0415  # lazy proxy import avoids circular dependency
            proxy_server as proxy_server_module,
        )

        parsed_body: Final = MCPRequestHandler._REQUEST_DATA_ADAPTER.validate_python(
            await read_request_body(request=request)
        )
        request_data: Final[dict[str, object]] = dict(parsed_body)  # mutable-ok: proxy auth helpers expect mutable dict
        await user_api_key_auth_module.pre_db_read_auth_checks(
            request_data=request_data,
            request=request,
            route=route,
            defer_team_checks=False,
        )

        custom_auth_result: Final = await MCPRequestHandler._maybe_run_custom_auth(
            request=request, token=token, user_custom_auth=proxy_server_module.user_custom_auth
        )
        if isinstance(custom_auth_result, str):
            # Custom auth substituted a bare LiteLLM key: run the full auth/authorization
            # pipeline without re-parsing inbound headers or re-invoking custom auth, and
            # NEVER forward the caller's token upstream.
            return await user_api_key_auth_module.authenticate_custom_auth_replacement_key(
                request=request,
                api_key=custom_auth_result,
                request_data=request_data,
                route=route,
            )

        if custom_auth_result is None and not bool((proxy_server_module.general_settings or {}).get("enable_jwt_auth")):
            raise HTTPException(
                status_code=401,
                detail="Authentication Error, JWT authentication is disabled on this proxy.",
            )

        audience_override: Final = MCPRequestHandler._resolve_forward_authorized_token_audiences(targets)
        litellm_jwtauth: Final = proxy_server_module.litellm_jwtauth
        if (
            audience_override is None
            and custom_auth_result is None
            and litellm_jwtauth.is_virtual_key_mapping_configured()
        ):
            return await MCPRequestHandler._admit_virtual_key_mapped_forward_token(
                token=token,
                litellm_api_key=litellm_api_key,
                targets=targets,
                request=request,
            )

        auth_settings: Final = auth_core.proxy_settings()
        claims: Final = await MCPRequestHandler._verify_and_check_forward_token_claims(
            auth_settings=auth_settings,
            token=token,
            targets=targets,
            audience_override=audience_override,
            shared_route=shared_route,
            custom_auth_result=custom_auth_result,
            litellm_jwtauth=litellm_jwtauth,
        )
        forward_ids: Final[tuple[str, ...]] = (
            MCPRequestHandler._select_shared_forward_server_ids(targets, claims)
            if shared_route
            else tuple(s.server_id for s in targets)
        )
        auth: Final = await MCPRequestHandler._resolve_forward_token_identity(
            custom_auth_result=custom_auth_result,
            auth_settings=auth_settings,
            token=token,
            route=route,
            request=request,
            request_data=request_data,
            audience_override=audience_override,
        )
        final_auth: Final = await user_api_key_auth_module.finalize_authenticated_request(
            authenticated=auth,
            request=request,
            request_data=request_data,
            route=route,
            api_key=token,
        )
        finalized: Final = final_auth.model_copy(
            update={
                "mcp_forwards_caller_authorization": True,
                "mcp_authorized_forward_server_ids": forward_ids,
            }
        )
        user_api_key_auth_module.REQUEST_AUTH.set(finalized)
        return finalized

    @staticmethod
    async def _admit_virtual_key_mapped_forward_token(
        *,
        token: str,
        litellm_api_key: str,
        targets: Sequence[MCPServer],
        request: Request,
    ) -> UserAPIKeyAuth:
        from litellm.proxy.auth import (
            core as auth_core,  # noqa: PLC0415  # lazy proxy import avoids circular dependency
        )
        from litellm.proxy.auth import jwt as proxy_jwt  # noqa: PLC0415  # lazy proxy import avoids circular dependency

        if any(server.required_scopes for server in targets):
            try:
                pre_claims: Final = await proxy_jwt.verify(auth_core.proxy_settings(), token)
            except (HTTPException, ProxyException):
                raise
            except Exception as e:  # noqa: BLE001  # RustDenial.Plain raises bare Exception; fail closed 401
                MCPRequestHandler._raise_503_if_db_unavailable(e)
                raise HTTPException(status_code=401, detail=f"Authentication Error, {e}") from None
            for server in targets:
                MCPRequestHandler._enforce_required_scopes(server, pre_claims)
        mapped_auth: Final = await user_api_key_auth(api_key=litellm_api_key, request=request)
        return mapped_auth.model_copy(
            update={
                "mcp_forwards_caller_authorization": True,
                "mcp_authorized_forward_server_ids": tuple(s.server_id for s in targets),
            }
        )

    @staticmethod
    async def _verify_and_check_forward_token_claims(
        *,
        auth_settings: RustAuthSettings,
        token: str,
        targets: Sequence[MCPServer],
        audience_override: Sequence[str] | None,
        shared_route: bool,
        custom_auth_result: object | None,
        litellm_jwtauth: LiteLLM_JWTAuth,
    ) -> Mapping[object, object]:
        raw_claims: Final = await MCPRequestHandler._verify_forward_token_jwt_claims(
            auth_settings=auth_settings,
            token=token,
            audience_override=audience_override,
        )
        has_unset_audience_target: Final = any(
            not any(aud.strip() for aud in (server.accepted_audiences or ())) for server in targets
        )
        if not shared_route and audience_override is not None and has_unset_audience_target:
            # Mixed-target request (some servers set accepted_audiences, others inherit
            # the proxy's global/per-issuer audience policy): verify the inherited policy
            # too so adding a custom-audience target never weakens audience checks for
            # targets without accepted_audiences.
            await MCPRequestHandler._verify_forward_token_jwt_claims(
                auth_settings=auth_settings,
                token=token,
                audience_override=None,
            )
        claims: Final[Mapping[object, object]] = MCPRequestHandler._JWT_CLAIMS_ADAPTER.validate_python(raw_claims)
        raw_issuer: Final[object] = claims.get("iss")
        issuer: Final = raw_issuer if isinstance(raw_issuer, str) else None
        if custom_auth_result is None and litellm_jwtauth.get_virtual_key_claim_field(issuer) is not None:
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "jwt_mapping_unsupported_with_accepted_audiences",
                    "error_description": (
                        "Per-server accepted_audiences cannot be combined with "
                        "virtual_key_claim_field JWT-to-key mapping."
                    ),
                },
            )
        if not shared_route:
            MCPRequestHandler._enforce_target_audiences(targets, claims)
            for server in targets:
                MCPRequestHandler._enforce_required_scopes(server, claims)
        return claims

    @staticmethod
    async def _resolve_forward_token_identity(
        *,
        custom_auth_result: object | None,
        auth_settings: object,
        token: str,
        route: str,
        request: Request,
        request_data: dict[str, object],  # mutable-ok: proxy auth helpers expect mutable dict
        audience_override: Sequence[str] | None,
    ) -> UserAPIKeyAuth:
        from litellm.proxy.auth import jwt as proxy_jwt  # noqa: PLC0415  # lazy import avoids circular dependency
        from litellm.proxy.auth import (  # noqa: PLC0415  # lazy import avoids circular dependency
            user_api_key_auth as user_api_key_auth_module,
        )

        if custom_auth_result is not None:
            return await user_api_key_auth_module.custom_auth_identity(
                custom_auth_result,  # pyright: ignore[reportArgumentType]  # custom auth result object from _maybe_run_custom_auth
                request,
                request_data,
                route,
                getattr(request.state, "parent_otel_span", None),
            )
        provisioned_result: Final = await MCPRequestHandler._authorize_forward_token_jwt(
            auth_settings=auth_settings,
            token=token,
            route=route,
            request=request,
            audience_override=audience_override,
            provisioning=True,
        )
        return proxy_jwt.auth_from_result(provisioned_result)  # pyright: ignore[reportArgumentType]  # Mapping returned by Rust authorize

    @staticmethod
    async def _authorize_forward_token_jwt(
        *,
        auth_settings: object,
        token: str,
        route: str,
        request: Request,
        audience_override: Sequence[str] | None,
        provisioning: bool,
    ) -> Mapping[str, object]:
        from litellm.proxy.auth import jwt as proxy_jwt  # noqa: PLC0415  # lazy import avoids circular dependency

        try:
            return await proxy_jwt.authorize(
                auth_settings,  # pyright: ignore[reportArgumentType]  # auth_core.proxy_settings() opaque Rust handle
                token,
                route,
                request.method,
                headers=dict(request.headers),
                provisioning=provisioning,
                audience=audience_override,
            )
        except (HTTPException, ProxyException):
            raise
        except litellm.BudgetExceededError as e:
            raise HTTPException(status_code=getattr(e, "status_code", 429), detail=str(e)) from None
        except Exception as e:  # noqa: BLE001  # RustDenial.Plain raises bare Exception; surface DB outages as 503, else fail closed 401
            MCPRequestHandler._raise_503_if_db_unavailable(e)
            raise HTTPException(status_code=401, detail=f"Authentication Error, {e}") from None

    @staticmethod
    def _single_dcr_bridge_delegate_target(
        path: str, mcp_servers: list[str] | None, client_ip: str | None
    ) -> DcrBridgeTarget | None:
        """The one DCR-bridge ``oauth_delegate`` server this request targets, or ``None``.

        Returns the target only when EXACTLY ONE name resolves and its server is both
        ``is_oauth_delegate`` and ``is_dcr_bridge``. Fails closed (``None``) on a
        multi-target request, an unresolved target, or a non-matching server, so the
        envelope admission arm never fires for an aggregate scope or a server that did not
        opt into the bridge. Mirrors :meth:`_target_servers_are_true_passthrough`.
        """
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        target_names: Final = MCPRequestHandler._resolve_target_server_names(path=path, mcp_servers_header=mcp_servers)
        if len(target_names) != 1:
            return None
        server: Final = global_mcp_server_manager.get_mcp_server_by_name(target_names[0], client_ip=client_ip)
        # Both flags are security-sensitive opt-ins. Require literal booleans so
        # partially populated objects and truthy proxy values cannot enable bridge
        # admission accidentally.
        if server is None or server.is_oauth_delegate is not True or server.is_dcr_bridge is not True:
            return None
        # Egress resolves the injected per-server token only by alias / server_name; a server with
        # neither cannot receive the forwarded token, so fail closed rather than admit-and-drop.
        if not (server.server_name or server.alias):
            return None
        return DcrBridgeTarget(requested_name=target_names[0], server=server)

    @staticmethod
    async def _admit_dcr_bridge_delegate(
        server: MCPServer,
        requested_name: str,
        authorization_value: str,
        mcp_server_auth_headers: dict[str, dict[str, str]] | None,
        request: Request,
        route: str,
    ) -> tuple[UserAPIKeyAuth, dict[str, dict[str, str]] | None]:
        """Open the bridge envelope and admit the caller under the live key it references.

        The envelope's signature proves the user authenticated when it was minted, but
        authorization is resolved fresh here rather than trusted from the envelope: the
        sealed ``key_hash`` reloads the current ``UserAPIKeyAuth`` record, and the admitted
        identity then runs through the standard pipeline's centralized policy gate, so the
        key's present restrictions and revocation state gate the request instead of a
        snapshot frozen at mint time. The inner upstream token is injected under the
        server's per-server auth-header key so egress forwards it via the
        ``PassthroughConfig`` override; the envelope ``Authorization`` the leak-defense
        strips never reaches the upstream. A new headers dict is returned rather than
        mutating the input. Fails closed with a 401 on an invalid or expired envelope, or
        when the referenced key is missing, blocked, or expired, its owner is
        SCIM-deactivated, or the centralized policy gate rejects it (blocked team or
        project, org or budget limits).

        The sealed token is keyed alias-first, matching the order egress resolves
        (``lookup_mcp_server_auth_in_headers`` tries ``alias`` before ``server_name``). Keying
        under ``server_name`` would leave a caller-supplied ``x-mcp-{alias}-authorization`` at the
        higher-priority alias slot, pairing the admitted identity with an attacker's upstream
        credential; the alias-keyed injection overwrites any such caller value.
        """
        result: Final = await MCPRequestHandler._open_dcr_bridge_envelope(
            server=server,
            requested_name=requested_name,
            authorization_value=authorization_value,
            request=request,
            route=route,
        )
        header_key: Final = server.alias or server.server_name
        if header_key is None:
            raise HTTPException(status_code=500, detail="Server misconfigured: MCP server has no routable name")
        admitted: Final = await MCPRequestHandler._reload_admitted_principal(result.identity)
        await MCPRequestHandler._enforce_admitted_live_policy(admitted=admitted, request=request, route=route)
        injected: Final = {header_key: {"Authorization": result.upstream_authorization.get_secret_value()}}
        new_headers: Final = {
            **(mcp_server_auth_headers or {}),
            **injected,
        }
        return admitted, new_headers

    @staticmethod
    async def _open_dcr_bridge_envelope(
        server: MCPServer,
        requested_name: str,
        authorization_value: str,
        request: Request,
        route: str,
    ) -> BridgeEnvelopeAdmitted:
        """Open a bridge envelope after the pre-DB gates, or fail closed with the scope's challenge.

        Shared by the envelope-only arm (:meth:`_admit_dcr_bridge_delegate`) and the dual-credential
        arm (:meth:`_admit_dcr_bridge_dual_credential`): both require master_key, run the same
        proxy-wide pre-DB checks the standard pipeline applies before any key lookup, and resolve
        the envelope's crypto. Returns only the ``BridgeEnvelopeAdmitted`` result; an invalid,
        expired, tampered, or non-envelope value raises the requested scope's ``invalid_token``
        challenge instead."""
        from litellm.proxy.proxy_server import master_key

        if not master_key:
            raise HTTPException(status_code=500, detail="Server misconfigured: master_key is not set")

        await MCPRequestHandler._run_pre_db_read_auth_checks(request=request, route=route)

        keys: Final = envelope_keys_from_master_key(master_key)
        result: Final = resolve_bridge_envelope(authorization_value, keys, datetime.now(timezone.utc), server.server_id)
        match result:
            case BridgeEnvelopeAdmitted():
                return result
            case BridgeEnvelopeInvalid() | NotBridgeEnvelope():
                raise MCPRequestHandler._dcr_bridge_invalid_token_challenge(
                    requested_name=requested_name, request=request
                )
        return assert_never(result)

    @staticmethod
    async def _admit_dcr_bridge_dual_credential(
        server: MCPServer,
        requested_name: str,
        authorization_value: str,
        litellm_api_key: str,
        mcp_server_auth_headers: dict[str, dict[str, str]] | None,
        request: Request,
        route: str,
    ) -> tuple[UserAPIKeyAuth, dict[str, dict[str, str]] | None]:
        """Admit a request carrying BOTH an explicit litellm credential and a bridge envelope.

        MCP clients send ``x-litellm-api-key`` on every request, including the ``tools/list`` that
        follows the ``/{server}/token`` mint, so the envelope arrives alongside the key rather than
        alone. The explicit credential is validated first (its own pipeline, so a bad key keeps the
        normal 401/403), then the envelope is opened and its sealed identity must match the explicit
        credential's principal — a mismatch is a 403, never a fallback onto either credential alone.
        On a match the explicit credential's ``UserAPIKeyAuth`` is the admission context (key
        permissions, budgets, rate limits) and the sealed upstream token is injected under the
        server's per-server auth-header key, while the leak-defense chokepoint strips the envelope
        ``Authorization`` itself from egress."""
        presented_token: Final = _get_bearer_token_or_received_api_key(litellm_api_key)
        explicit_auth: Final = await user_api_key_auth(api_key=f"Bearer {presented_token}", request=request)
        result: Final = await MCPRequestHandler._open_dcr_bridge_envelope(
            server=server,
            requested_name=requested_name,
            authorization_value=authorization_value,
            request=request,
            route=route,
        )
        if not _explicit_credential_matches_envelope(
            explicit_auth=explicit_auth,
            presented_token=presented_token,
            identity=result.identity,
        ):
            raise HTTPException(
                status_code=403,
                detail={"error": "oauth_principal_mismatch"},
            )
        header_key: Final = server.alias or server.server_name
        if header_key is None:
            raise HTTPException(status_code=500, detail="Server misconfigured: MCP server has no routable name")
        injected: Final = {header_key: {"Authorization": result.upstream_authorization.get_secret_value()}}
        new_headers: Final = {
            **(mcp_server_auth_headers or {}),
            **injected,
        }
        return explicit_auth, new_headers

    @staticmethod
    async def _admit_dcr_bridge_authorization(
        server: MCPServer,
        requested_name: str,
        authorization_value: str,
        litellm_api_key: str,
        mcp_server_auth_headers: dict[str, dict[str, str]] | None,  # mutable-ok: existing MCP sink shape
        request: Request,
        route: str,
    ) -> tuple[UserAPIKeyAuth, dict[str, dict[str, str]] | None]:  # mutable-ok: existing MCP sink shape
        if is_bridge_envelope_shaped(authorization_value):
            return await MCPRequestHandler._admit_dcr_bridge_delegate(
                server=server,
                requested_name=requested_name,
                authorization_value=authorization_value,
                mcp_server_auth_headers=mcp_server_auth_headers,
                request=request,
                route=route,
            )
        try:
            admitted: Final = await user_api_key_auth(api_key=litellm_api_key, request=request)
        except (HTTPException, ProxyException) as exc:
            if not _is_litellm_auth_admission_error(exc):
                raise
            raise MCPRequestHandler._dcr_bridge_invalid_token_challenge(
                requested_name=requested_name, request=request
            ) from exc
        return admitted, mcp_server_auth_headers

    @staticmethod
    def _dcr_bridge_invalid_token_challenge(requested_name: str, request: Request) -> HTTPException:
        """The RFC 6750 ``invalid_token`` challenge for a failed bridge admission.

        Named by the exact spelling the caller requested, matching the per-server well-known
        document and the other challenge emitters, so ``resource_metadata`` always points at the
        resource the client actually asked for even when alias and server_name differ."""
        return HTTPException(
            status_code=401,
            detail="Invalid or expired credential",
            headers=MappingProxyType(
                {
                    "www-authenticate": get_passthrough_www_authenticate(
                        scope=request.scope,
                        server_name=requested_name,
                        invalid_token=True,
                    )
                }
            ),
        )

    @staticmethod
    async def _admit_gateway_session(
        authorization_value: str,
        request: Request,
        route: str,
        mcp_servers: list[str] | None,
    ) -> UserAPIKeyAuth:
        """Open a gateway DCR session bearer and admit the live litellm user it references.

        Identity-only sibling of :meth:`_admit_dcr_bridge_delegate`: the session token seals no
        upstream credential (those are vaulted per user, resolved at egress), so authorization is
        resolved fresh via :meth:`reload_admitted_user` + the centralized policy gate rather than a
        mint-time snapshot. Pre-DB gates (size, IP, route allowlist) run first, mirroring the standard
        pipeline. Fails closed with the requested scope's ``invalid_token`` challenge on an expired,
        tampered, foreign, or refresh token, or a missing/deactivated/policy-rejected user."""
        from litellm.proxy.mcp_server.outbound_credentials.session_credentials import (
            NotSessionBearer,
            SessionBearerAdmitted,
            SessionBearerInvalid,
            SessionSigningConfigError,
            active_session_signing_keys,
            resolve_session_bearer,
        )
        from litellm.proxy.proxy_server import master_key

        if not master_key:
            raise HTTPException(status_code=500, detail="Server misconfigured: master_key is not set")

        await MCPRequestHandler._run_pre_db_read_auth_checks(request=request, route=route)

        keys: Final = active_session_signing_keys(master_key)
        if isinstance(keys, SessionSigningConfigError):
            verbose_logger.error("mcp gateway session admission rejected: %s", keys.detail)
            raise HTTPException(status_code=500, detail="Server misconfigured: mcp_session_token_signing is invalid")
        result: Final = resolve_session_bearer(authorization_value, keys, datetime.now(timezone.utc))
        match result:
            case SessionBearerAdmitted():
                try:
                    admitted: Final = await MCPRequestHandler.reload_admitted_user(result.principal.user_id)
                    admitted.mcp_session_resource_server_ids = result.principal.resource_server_ids
                    await MCPRequestHandler._enforce_admitted_live_policy(
                        admitted=admitted, request=request, route=route
                    )
                except HTTPException as exc:
                    # A cryptographically valid bearer whose referenced user is now missing or
                    # SCIM-deactivated is an invalid_token at the requested scope: relay the RFC 9728
                    # challenge so the DCR client re-authorizes, matching the SessionBearerInvalid
                    # arm, instead of a bare 401 with no WWW-Authenticate. A 503 (DB outage) is a
                    # transient availability failure, not an auth failure, so it passes through.
                    if exc.status_code == 401:
                        raise _gateway_dcr_challenge(request, route, mcp_servers, invalid_token=True) from exc
                    raise
                return admitted
            case SessionBearerInvalid():
                raise _gateway_dcr_challenge(request, route, mcp_servers, invalid_token=True)
            case NotSessionBearer():
                # Unreachable: the arm is entered only for an is_session_bearer_shaped
                # value. Kept for match exhaustiveness and fails closed regardless.
                raise _gateway_dcr_challenge(request, route, mcp_servers, invalid_token=True)
            case _:
                assert_never(result)

    @staticmethod
    async def _run_pre_db_read_auth_checks(request: Request, route: str) -> None:
        """Run the proxy-wide gates ``user_api_key_auth`` applies before any key lookup: the
        request-size and body-safety limits, the IP allowlist, and the ``general_settings``
        route allowlist. The envelope arm bypasses ``user_api_key_auth`` (it opens the envelope
        and reloads the identity itself), so without this a caller blocked by IP or hitting a
        proxy route the allowlist forbids would be admitted through an envelope where the same
        principal presented on the normal MCP admission path would be rejected. Runs before the
        envelope crypto so a disallowed caller is turned away before any work, mirroring the
        standard pipeline's pre-DB ordering. Violations raise the gate's own status (an IP or
        route block is a 403, an oversized body its own limit error)."""
        from litellm.proxy.auth.auth_utils import pre_db_read_auth_checks

        await pre_db_read_auth_checks(
            request=request,
            request_data=await read_request_body(request=request),
            route=route,
        )

    @staticmethod
    async def _reload_admitted_principal(identity: EnvelopeIdentity) -> UserAPIKeyAuth:
        """Reload the live litellm record the envelope's subject references.

        Dispatches on the sealed subject type: a ``key_hash`` reloads the virtual key that
        minted the envelope (the scripted two-header client that presents a litellm key at the
        token endpoint), a ``user_id`` reloads the user that authenticated interactively (the
        DCR client, whose SSO login at the bridged authorize yields a user, not a key). Both
        return a ``UserAPIKeyAuth`` the caller runs through the centralized policy gate, so
        team/project/org/budget/SCIM enforcement is identical to the principal presenting
        itself directly."""
        match identity.subject_type:
            case "key_hash":
                return await MCPRequestHandler._reload_admitted_key(identity.subject)
            case "user_id":
                return await MCPRequestHandler.reload_admitted_user(identity.subject)
            case _:
                assert_never(identity.subject_type)

    @staticmethod
    async def reload_admitted_user(user_id: str, *, requires_fresh_policy: bool = False) -> UserAPIKeyAuth:
        """Reload the live user an interactively-minted envelope references and admit them as themselves.

        The user's own object permission and ``org_id`` ride on the returned ``UserAPIKeyAuth``, and the
        SAME ``get_allowed_mcp_servers`` the key path uses gates the request. The ``mcp_admitted_user_subject``
        marker (set below) makes that resolver union the servers the user reaches through ANY of their teams
        on top of these direct grants, each source bounded by ITS OWN org, so a user spanning organizations
        cannot leak one org's servers past another's ceiling.

        Error handling: ``get_user_object`` lets a database outage propagate as-is and re-raises every other
        DB failure as a bare ``ValueError`` (the cause surviving only as ``__context__``).
        ``_raise_503_if_db_unavailable`` walks the cause chain so an outage stays a retryable 503 whichever
        shape it arrives in, while any other failure fails closed as 401, not an opaque 500; the
        object-permission load shares that boundary."""
        from litellm.proxy.auth.auth_checks import get_object_permission, get_user_object
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        if prisma_client is None:
            raise HTTPException(status_code=500, detail="Server misconfigured: no database connection")
        try:
            user_object: Final = await get_user_object(
                user_id=user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_id_upsert=False,
                check_db_only=requires_fresh_policy,
            )
            # Resolve the user's own MCP object permission (get_user_object does not load it) so the shared
            # get_allowed_mcp_servers can grant the user their litellm-granted servers. Reuses the same
            # get_object_permission resolver the key and team paths use; no permission logic is duplicated.
            object_permission = user_object.object_permission if user_object is not None else None
            if user_object is not None and object_permission is None and user_object.object_permission_id:
                object_permission = await get_object_permission(
                    object_permission_id=user_object.object_permission_id,
                    check_db_only=requires_fresh_policy,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                )
        except (ProxyException, HTTPException):
            raise HTTPException(status_code=401, detail="Invalid or expired credential") from None
        except Exception as e:  # noqa: BLE001  # a DB outage anywhere in the resolution is a retryable 503, not an opaque 500; anything else fails closed as 401
            MCPRequestHandler._raise_503_if_db_unavailable(e)
            raise HTTPException(status_code=401, detail="Invalid or expired credential") from None
        if user_object is None:
            raise HTTPException(status_code=401, detail="Invalid or expired credential")
        if isinstance(user_object.metadata, dict) and user_object.metadata.get("scim_active") is False:
            raise HTTPException(status_code=401, detail="Invalid or expired credential")
        admitted: Final = UserAPIKeyAuth(
            user_id=user_object.user_id,
            user_role=user_object.user_role,
            org_id=user_object.organization_id,
            object_permission=object_permission,
            object_permission_id=user_object.object_permission_id,
            # Copy the live user's rate limits, as the standard user-subject path does: the parallel
            # limiter reads these off the auth object and treats None as unlimited, so a keyless subject
            # with them unset would outrun its user RPM/TPM. (Per-team mcp_rpm_limit is stamped below;
            # per-KEY limits do not apply, there being no key.)
            user_tpm_limit=user_object.tpm_limit,
            user_rpm_limit=user_object.rpm_limit,
        )
        # Server-only marker, set AFTER construction: the before-validator strips it from any validated
        # input, so caller-supplied data (key metadata, JWT claims) can never forge it.
        admitted.mcp_admitted_user_subject = True
        admitted.requires_fresh_policy = requires_fresh_policy
        # Carry each granting team's per-server mcp_rpm_limit: this subject reaches servers through
        # several teams under its own identity, so without this a cross-team user outruns every team's
        # limit. Resolved from the same roster-checked sources as the grant union, so a team throttles
        # only what it granted.
        admitted.mcp_source_team_rpm_limits = await MCPRequestHandler._admitted_subject_team_rpm_limits(admitted)
        return admitted

    @staticmethod
    async def _admitted_subject_team_rpm_limits(auth: UserAPIKeyAuth) -> dict[str, dict[str, int]] | None:
        """``team_id -> mcp_rpm_limit`` for every team this subject reaches servers through, each map
        filtered to the servers THAT team's grant actually reaches.

        A limit rides the same scope as the access it bounds, so a roster team is charged only for a
        server its OWN grant reaches (never one the user reaches through a different team, which would
        drain a bucket shared by that team's keys for access it never provided). Grant scope comes from
        the SAME ``get_allowed_mcp_servers(source)`` authorization uses; limit-map keys are names/aliases
        so each is resolved to an id via ``expand_permission_list`` before the membership check. Returns
        None (no descriptors) when nothing applies; a lookup failure narrows to None rather than raising,
        since rate limiting must not deny a request authorization already allowed."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        try:
            limits: Final[dict[str, dict[str, int]]] = {}
            source_grants: Final = await MCPRequestHandler.admitted_source_grants(auth)
            for source, granted_ids in source_grants:
                if not source.team_id:
                    continue
                team_obj = await MCPRequestHandler._roster_team_object(source.team_id, auth)
                team_limit = (team_obj.metadata or {}).get("mcp_rpm_limit") if team_obj is not None else None
                if not isinstance(team_limit, dict) or not team_limit:
                    continue
                applicable: dict[str, int] = {}
                for server_name, rpm in team_limit.items():
                    for server_id in global_mcp_server_manager.expand_permission_list([server_name]):
                        if server_id not in granted_ids:
                            continue
                        # Charge ONLY the source billing attributes the call to (same owner), so one
                        # cross-team user cannot drain several teams' shared buckets on a single call,
                        # and a server the user's OWN grant reaches charges no team bucket.
                        attributed = await MCPRequestHandler.attributing_source_for_server(
                            auth, server_id, source_grants=source_grants
                        )
                        if attributed is not None and attributed.team_id == source.team_id:
                            applicable[server_name] = rpm
                            break
                if applicable:
                    limits[source.team_id] = applicable
            return limits or None
        except Exception as e:  # noqa: BLE001  # throttling metadata must never fail an allowed request
            verbose_logger.warning("Failed to resolve per-team MCP rpm limits for admitted subject: %s", e)
            return None

    @staticmethod
    async def refresh_catalog_authority(auth: UserAPIKeyAuth | None) -> UserAPIKeyAuth | None:
        from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS

        if auth is None:
            return None
        refreshed: Final = auth.model_copy(update={"requires_fresh_policy": True})
        if (auth.mcp_admitted_user_subject or auth.is_session_token) and auth.user_id:
            # A session credential (``lite login`` or a redeemed ID-JAG) has no key row, its authority is
            # sealed in the token: refresh the live user policy and keep the token's team, routes and models.
            current = await MCPRequestHandler.reload_admitted_user(auth.user_id, requires_fresh_policy=True)
            refreshed.object_permission = current.object_permission
            refreshed.object_permission_id = current.object_permission_id
            refreshed.user_role = current.user_role
            refreshed.org_id = current.org_id
        elif auth.via_virtual_key and auth.api_key and auth.api_key != LITELLM_PROXY_MASTER_KEY_ALIAS:
            current = await MCPRequestHandler._reload_admitted_key(auth.api_key, check_db_only=True)
            refreshed.attach_catalog_key(current)
            refreshed.team_id = current.team_id
            refreshed.org_id = current.org_id
            refreshed.project_id = current.project_id
            refreshed.user_id = current.user_id
            refreshed.access_group_ids = current.access_group_ids
        else:
            return refreshed
        if refreshed.mcp_toolset_id is not None:
            from litellm.proxy.mcp_server.server import apply_toolset_scope

            return await apply_toolset_scope(refreshed, refreshed.mcp_toolset_id)
        return refreshed

    @staticmethod
    async def _reload_admitted_key(key_hash: str, *, check_db_only: bool = False) -> UserAPIKeyAuth:
        """Reload the live key record an admitted envelope references and re-check live policy.

        Resolving the current ``UserAPIKeyAuth`` (cache first, then DB) is what stops the
        envelope from carrying frozen authority: the key's present team/org/object-permission
        restrictions ride on the returned object, and a key that has since been deleted,
        blocked, or expired fails closed with a 401 here rather than being admitted as an
        unrestricted identity. ``get_key_object`` raises for a hash with no key row; a
        blocked or expired row is rejected explicitly because ``get_key_object`` resolves a
        row without applying those checks (the main ``user_api_key_auth`` pipeline enforces
        them downstream, which this admission path bypasses). The owner's SCIM state is the
        other builder-inline check mirrored here, so IdP offboarding revokes every envelope
        minted under the user's keys rather than leaving them live until expiry. Team,
        project, org, and budget state are NOT re-checked here; the caller runs the admitted
        identity through ``_enforce_admitted_live_policy`` for those.
        """
        from litellm.proxy.auth.auth_checks import get_key_object
        from litellm.proxy.mcp_server.bridge_token_flow import (
            master_key_admin_auth,  # noqa: PLC0415  # inline import avoids a module-load circular import
        )
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        admin: Final = master_key_admin_auth(key_hash)
        if admin is not None:
            return admin
        if prisma_client is None:
            raise HTTPException(status_code=500, detail="Server misconfigured: no database connection")
        try:
            key_object: Final = await get_key_object(
                hashed_token=key_hash,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                check_db_only=check_db_only,
            )
        except (ProxyException, HTTPException):
            raise HTTPException(status_code=401, detail="Invalid or expired credential") from None
        except Exception as e:  # noqa: BLE001  # a DB outage during reload is a retryable 503, not an opaque 500
            MCPRequestHandler._raise_503_if_db_unavailable(e)
            raise
        if not MCPRequestHandler._admitted_key_is_active(key_object):
            raise HTTPException(status_code=401, detail="Invalid or expired credential")
        await MCPRequestHandler._reject_if_admitted_owner_scim_deactivated(key_object)
        key_object.api_key = key_hash
        key_object.via_virtual_key = True
        return key_object

    @staticmethod
    def _raise_503_if_db_unavailable(e: Exception) -> None:
        """Raise a retryable 503 when ``e`` means the auth database is unreachable, else return so the
        caller applies its own fail-closed mapping. A DB outage must not masquerade as an auth failure
        (401) or surface as an opaque 500; the caller retries. Mirrors ``UserAPIKeyAuthExceptionHandler``,
        which renders a service-unavailable database error as 503 on the standard pipeline.

        Classifies across the ``__cause__``/``__context__`` chain, not just ``e`` itself, so an outage a
        caller re-raised inside a domain exception is still recognized."""
        from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler

        outage: Final = PrismaDBExceptionHandler.find_database_service_unavailable_error_in_chain(e)
        if outage is not None:
            raise HTTPException(
                status_code=503,
                detail=PrismaDBExceptionHandler.database_unavailable_message(outage),
            ) from None

    @staticmethod
    async def _reject_if_admitted_owner_scim_deactivated(key_object: UserAPIKeyAuth) -> None:
        """Fail closed with a 401 when the key's owning user was deactivated via SCIM.

        The standard pipeline enforces this inline in ``_user_api_key_auth_builder`` rather
        than in ``common_checks``, so the centralized policy gate does not cover it; without
        this mirror, IdP offboarding would leave the user's already-minted envelopes live
        until expiry. A failed user lookup skips the gate (fail-open), matching the builder:
        this is the one deliberately fail-open check in an otherwise fail-closed arm, so a
        transient DB outage during this lookup admits the request rather than rejecting it,
        keeping parity with how the standard pipeline treats the same lookup failure."""
        if key_object.user_id is None:
            return
        from litellm.proxy.auth.auth_checks import get_user_object
        from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

        try:
            user_object = await get_user_object(
                user_id=key_object.user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_id_upsert=False,
            )
        except Exception as e:  # noqa: BLE001  # mirror the builder's fail-open user lookup; DB errors are of any type
            verbose_logger.debug("bridge admission: user lookup failed, skipping SCIM gate: %s", e)
            user_object = None
        if user_object is None or not isinstance(user_object.metadata, dict):
            return
        if user_object.metadata.get("scim_active") is False:
            raise HTTPException(status_code=401, detail="Invalid or expired credential")

    @staticmethod
    async def _enforce_admitted_live_policy(admitted: UserAPIKeyAuth, request: Request, route: str) -> None:
        """Run the standard pipeline's authorization checks over the admitted identity.

        Mirrors the ``user_api_key_auth`` wrapper between the builder and its return: clear the
        request-scoped ``budget_reservation`` on the reloaded identity, run the route gate
        (``RouteChecks.should_call_route``) to enforce the identity's ``allowed_routes`` and any
        disabled/admin-only route, then run ``_run_centralized_common_checks`` (the same gate every
        builder path funnels through) for team-block, project-block, org, and budget. The route gate
        closes a bypass: a key barred from MCP routes could otherwise mint an envelope at the token
        endpoint (not itself an MCP route) and replay it against MCP, because the centralized checks
        treat MCP as an inference route and never re-check ``allowed_routes``.

        Failures surface with the status the standard pipeline would give them, mirroring
        ``UserAPIKeyAuthExceptionHandler``: a disallowed route is the route gate's own 403, an
        over-budget identity is a 422, a sub-check that raised its own ``HTTPException``/
        ``ProxyException`` keeps that status, a transient database outage is a retryable 503, and
        only a genuinely unresolvable failure (a blocked team/project raises a bare ``Exception``,
        same as the standard pipeline's fallback) becomes the fail-closed 401. Collapsing every
        failure to 401 was misleading: it told an over-budget but validly-authenticated caller their
        credential was invalid, which on a DCR client reads as broken auth and can trigger a
        pointless re-authorize loop that cannot fix a budget problem, and it masked a DB outage as an
        auth error."""
        from litellm.proxy.auth.route_checks import RouteChecks

        admitted.budget_reservation = None
        try:
            RouteChecks.should_call_route(route=route, valid_token=admitted, request=request)
            await run_centralized_common_checks(
                user_api_key_auth_obj=admitted,
                request=request,
                request_data=await read_request_body(request=request),
                route=route,
            )
        except (HTTPException, ProxyException):
            raise
        except litellm.BudgetExceededError as e:
            raise HTTPException(status_code=getattr(e, "status_code", 429), detail=str(e)) from None
        except Exception as e:  # noqa: BLE001  # untyped gate failure: retryable 503 for a DB outage, else fail closed 401
            MCPRequestHandler._raise_503_if_db_unavailable(e)
            raise HTTPException(status_code=401, detail="Invalid or expired credential") from None

    @staticmethod
    def _admitted_key_is_active(key_object: UserAPIKeyAuth) -> bool:
        """False when the referenced key is blocked or past its expiry, so a revoked key
        cannot be admitted through its still-unexpired envelope. Mirrors the active-key gate
        the bridge token endpoint applies at mint time."""
        if key_object.blocked is True:
            return False
        expires: Final = key_object.expires
        if expires is None:
            return True
        expiry = expires if isinstance(expires, datetime) else datetime.fromisoformat(expires)
        if expiry.tzinfo is None or expiry.tzinfo.utcoffset(expiry) is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        return expiry >= datetime.now(timezone.utc)

    @staticmethod
    def _resolve_target_server_names(path: str, mcp_servers_header: Sequence[str] | None) -> Sequence[str]:
        """
        Resolve the target MCP server names exactly as downstream routing
        does (``server.py::extract_mcp_auth_context``).

        For ``/mcp/...`` paths, downstream routing **overrides** any
        ``x-mcp-servers`` header value with the path-derived names. Mirror
        that here so an attacker cannot use a permissive header value to
        flip an auth gate while the path targets a stricter server
        (header/path TOCTOU). For non-``/mcp/...`` paths (where the path
        does not encode targets), fall back to the header.
        """
        path_targets: Final = MCPRequestHandler.extract_target_server_names_from_path(path)
        if path_targets:
            return path_targets
        # Path did not resolve to /mcp/... targets — trust the header
        # (including an explicitly empty list, which means "no targets").
        return mcp_servers_header if mcp_servers_header is not None else []

    @staticmethod
    def get_mcp_auth_header_from_headers(headers: Headers) -> str | None:
        """
        Get the header passed to LiteLLM to pass to downstream MCP servers

        By default litellm will check for the header `x-mcp-auth` by setting one of the following:
            1. `LITELLM_MCP_CLIENT_SIDE_AUTH_HEADER_NAME` as an environment variable
            2. `mcp_client_side_auth_header_name` in the general settings on the config.yaml file

        Support this auth: https://docs.litellm.ai/docs/mcp#using-your-mcp-with-client-side-credentials

        If you want to use a different header name, you can set the `LITELLM_MCP_CLIENT_SIDE_AUTH_HEADER_NAME` in the secret manager or `mcp_client_side_auth_header_name` in the general settings.

        DEPRECATED: This method is deprecated in favor of server-specific auth headers using the format x-mcp-{{server_alias}}-{{header_name}} instead.
        """
        mcp_client_side_auth_header_name: Final[str] = MCPRequestHandler.get_mcp_client_side_auth_header_name()
        auth_header: Final = headers.get(mcp_client_side_auth_header_name)
        if auth_header:
            verbose_logger.warning(
                "The '%s' header is deprecated. Please use server-specific auth headers in the format 'x-mcp-{server_alias}-{header_name}' instead.",
                mcp_client_side_auth_header_name,
            )
        return auth_header

    _get_mcp_auth_header_from_headers = get_mcp_auth_header_from_headers

    @staticmethod
    def get_mcp_server_auth_headers_from_headers(
        headers: Headers,
    ) -> dict[str, dict[str, str]]:
        """
        Parse server-specific MCP auth headers from the request headers.

        Looks for headers in the format: x-mcp-{server_alias}-{header_name}
        Examples:
        - x-mcp-github-authorization: Bearer token123
        - x-mcp-zapier-x-api-key: api_key_456
        - x-mcp-deepwiki-authorization: Basic base64_encoded_creds

        Returns:
            Dict[str, Dict[str, str]]: Mapping of server alias to header dict
        """
        server_auth_headers: Final[dict[str, dict[str, str]]] = {}
        prefix: Final = "x-mcp-"

        for header_name, header_value in headers.items():
            if header_name.lower().startswith(prefix):
                # Skip the access groups header as it's not a server auth header
                if (
                    header_name.lower() == MCPRequestHandler.LITELLM_MCP_ACCESS_GROUPS_HEADER_NAME.lower()
                    or header_name.lower() == MCPRequestHandler.LITELLM_MCP_SERVERS_HEADER_NAME.lower()
                ):
                    continue

                # Extract server_alias and header_name from x-mcp-{server_alias}-{header_name}
                remaining = header_name[len(prefix) :].lower()
                if "-" in remaining:
                    # Split on the first dash to separate server_alias from header_name
                    parts = remaining.split("-", 1)
                    if len(parts) == 2:
                        server_alias, auth_header_name = parts

                        # Convert common header names to proper case
                        if auth_header_name == "authorization":
                            auth_header_name = "Authorization"

                        # Initialize server dict if not exists
                        if server_alias not in server_auth_headers:
                            server_auth_headers[server_alias] = {}

                        server_auth_headers[server_alias][auth_header_name] = header_value
                        verbose_logger.debug(
                            "Found server auth header: %s -> %s: %s...",
                            server_alias,
                            auth_header_name,
                            header_value[:10],
                        )

        return server_auth_headers

    _get_mcp_server_auth_headers_from_headers = get_mcp_server_auth_headers_from_headers

    @staticmethod
    def get_incoming_bearer_token(headers: Mapping[str, str]) -> SecretStr | None:
        authorization: Final = next((value for key, value in headers.items() if key.lower() == "authorization"), "")
        return SecretStr(authorization[len("bearer ") :]) if authorization.lower().startswith("bearer ") else None

    @staticmethod
    def get_guardrail_bearer_token(headers: Headers, auth: UserAPIKeyAuth) -> SecretStr | None:
        from litellm.proxy.mcp_server.utils import (
            _custom_litellm_key_header_name,  # pyright: ignore[reportPrivateUsage]  # reuse the shared credential-header setting
        )

        bearer: Final = MCPRequestHandler.get_incoming_bearer_token(headers)
        if bearer is None:
            return None
        value: Final = bearer.get_secret_value()
        if MCPRequestHandler._is_gateway_admission_credential(value):
            return None
        if MCPRequestHandler._is_caller_admission_key(
            value, auth.api_key
        ) or MCPRequestHandler._is_caller_admission_key(hash_token(value), auth.api_key):
            return None
        admitted_credential: Final = MCPRequestHandler.caller_admission_credential(
            headers,
            auth,
            custom_key_header_name=_custom_litellm_key_header_name(),
        )
        if not auth.jwt_claims and MCPRequestHandler._is_caller_admission_key(value, admitted_credential):
            return None
        return bearer

    @staticmethod
    def guardrail_bearer_from_raw_headers(
        raw_headers: Mapping[str, str] | None, auth: UserAPIKeyAuth | None
    ) -> SecretStr | None:
        if auth is None:
            return MCPRequestHandler.get_incoming_bearer_token(raw_headers or {})
        return MCPRequestHandler.get_guardrail_bearer_token(Headers(headers=dict(raw_headers or {})), auth)

    @staticmethod
    def get_oauth2_headers_from_headers(headers: Headers) -> dict[str, str]:
        """
        Get the oauth2 headers from the request headers.
        """
        oauth2_headers: Final = {}
        for header_name, header_value in headers.items():
            if header_name.lower() == "authorization":
                oauth2_headers["Authorization"] = header_value
        return oauth2_headers

    _get_oauth2_headers_from_headers = get_oauth2_headers_from_headers

    @staticmethod
    def get_mcp_client_side_auth_header_name() -> str:
        """
        Get the header name used to pass the MCP auth header to the MCP server

        By default litellm will check for the header `x-mcp-auth` by setting one of the following:
            1. `LITELLM_MCP_CLIENT_SIDE_AUTH_HEADER_NAME` as an environment variable
            2. `mcp_client_side_auth_header_name` in the general settings on the config.yaml file
        """
        from litellm.proxy.proxy_server import general_settings
        from litellm.secret_managers.main import get_secret_str

        MCP_CLIENT_SIDE_AUTH_HEADER_NAME: str = MCPRequestHandler.LITELLM_MCP_AUTH_HEADER_NAME
        if get_secret_str("LITELLM_MCP_CLIENT_SIDE_AUTH_HEADER_NAME") is not None:
            MCP_CLIENT_SIDE_AUTH_HEADER_NAME = (
                get_secret_str("LITELLM_MCP_CLIENT_SIDE_AUTH_HEADER_NAME") or MCP_CLIENT_SIDE_AUTH_HEADER_NAME
            )
        elif general_settings.get("mcp_client_side_auth_header_name") is not None:
            MCP_CLIENT_SIDE_AUTH_HEADER_NAME = (
                general_settings.get("mcp_client_side_auth_header_name") or MCP_CLIENT_SIDE_AUTH_HEADER_NAME
            )
        return MCP_CLIENT_SIDE_AUTH_HEADER_NAME

    @staticmethod
    def get_litellm_api_key_from_headers(headers: Headers) -> str | None:
        """
        Get the Litellm API key from the headers using case-insensitive lookup

        1. Check if `x-litellm-api-key` is in the headers
        2. If not, check if `Authorization` is in the headers

        Args:
            headers: Starlette Headers object that handles case insensitivity
        """
        # Headers object handles case insensitivity automatically
        api_key: Final = headers.get(MCPRequestHandler.LITELLM_API_KEY_HEADER_NAME_PRIMARY)
        if api_key:
            return api_key

        auth_header: Final = headers.get(MCPRequestHandler.LITELLM_API_KEY_HEADER_NAME_SECONDARY)
        if auth_header:
            return auth_header

        return None

    @staticmethod
    def caller_admission_credential(
        headers: Headers,
        user_api_key_auth: UserAPIKeyAuth,
        *,
        custom_key_header_name: str | None,
    ) -> str | None:
        if user_api_key_auth.api_key is None:
            return None
        admission_header_names: Final = (
            MCPRequestHandler.LITELLM_API_KEY_HEADER_NAME_PRIMARY,
            MCPRequestHandler.LITELLM_API_KEY_HEADER_NAME_SECONDARY,
            SpecialHeaders.azure_authorization.value,
            SpecialHeaders.anthropic_authorization.value,
            SpecialHeaders.google_ai_studio_authorization.value,
            SpecialHeaders.azure_apim_authorization.value,
        )
        litellm_api_key: Final = (
            headers.get(custom_key_header_name)
            if custom_key_header_name is not None and custom_key_header_name in headers
            else next(
                (header_value for header_name in admission_header_names if (header_value := headers.get(header_name))),
                None,
            )
        )
        if litellm_api_key is None:
            return None
        admitted_credential: Final = _normalize_caller_admission_credential(litellm_api_key)
        return admitted_credential or None

    @staticmethod
    def safe_get_headers_from_scope(scope: Scope) -> Headers:
        """
        Safely extract headers from ASGI scope using Starlette's Headers class
        which handles case insensitivity and proper header parsing.

        ASGI headers are in format: List[List[bytes, bytes]]
        We need to convert them to the format Headers expects.

        Collapsing the ASGI list into a dict keeps the last value for a duplicated
        header name, so a request carrying more than one ``Authorization`` is
        rejected first: for the client-forwarded token modes the gateway relays the
        caller's ``Authorization`` upstream, so a duplicate would make which token is
        forwarded ambiguous (and diverge from what admission inspected). Multiple
        ``Authorization`` headers is malformed for bearer auth anyway (RFC 9110: not
        a comma-combinable field), so fail closed with a 400.
        """
        raw_headers: Final = asgi_scope_fields(scope).get("headers", [])
        MCPRequestHandler._reject_duplicate_authorization(raw_headers)
        try:
            # ASGI headers are list of [name: bytes, value: bytes] pairs
            # Convert bytes to strings and create dict for Headers constructor
            headers_dict: Final = {name.decode("latin-1"): value.decode("latin-1") for name, value in raw_headers}
            return Headers(headers_dict)
        except (UnicodeDecodeError, AttributeError, TypeError) as e:
            verbose_logger.exception("Error getting headers from scope: %s", e)
            # Return empty Headers object with empty dict
            return Headers({})

    _safe_get_headers_from_scope = safe_get_headers_from_scope

    @staticmethod
    def _reject_duplicate_authorization(raw_headers: object) -> None:
        """Raise 400 when the raw ASGI headers carry more than one ``Authorization`` header."""
        if not isinstance(raw_headers, (list, tuple)):
            return
        count = 0
        for entry in raw_headers:
            if not isinstance(entry, (list, tuple)) or len(entry) < 1:
                continue
            name = entry[0]
            if (
                isinstance(name, (bytes, bytearray))
                and bytes(name).lower() == b"authorization"
                or isinstance(name, str)
                and name.lower() == "authorization"
            ):
                count += 1
        if count > 1:
            raise HTTPException(
                status_code=400,
                detail="Multiple Authorization headers are not allowed",
            )

    @staticmethod
    async def get_allowed_mcp_servers(
        user_api_key_auth: UserAPIKeyAuth | None = None,
        *,
        keyless_source: bool = False,
    ) -> list[str]:
        access: Final = await MCPRequestHandler.get_mcp_server_access(
            user_api_key_auth,
            keyless_source=keyless_source,
        )
        return list(access.server_ids)

    @staticmethod
    async def _apply_agent_caller_ceiling_to_multi_source_server_access(
        access: MCPServerAccess,
        user_api_key_auth: UserAPIKeyAuth | None,
    ) -> MCPServerAccess:
        if user_api_key_auth is None or not MCPRequestHandler.is_personal_key_inheriting_team_grants(user_api_key_auth):
            return access
        caller_capped, caller_restricts = await MCPRequestHandler.apply_agent_caller_ceiling(
            access.server_ids,
            user_api_key_auth,
        )
        return MCPServerAccess(
            server_ids=caller_capped,
            scope="scoped" if caller_restricts else access.scope,
        )

    @staticmethod
    async def get_mcp_server_access(
        user_api_key_auth: UserAPIKeyAuth | None = None,
        *,
        keyless_source: bool = False,
        require_readable_team_policy: bool = False,
    ) -> MCPServerAccess:
        """
        Get list of allowed MCP servers for the given user/key based on permissions.

        Permission hierarchy (all rules are intersections):
        1. Get allowed servers from key permissions
        2. Get allowed servers from team permissions (key inherits from team, or
           intersection; or inherits nothing when require_key_mcp_access_defined
           is enabled, making the team a ceiling rather than a default)
        3. Get allowed servers from end_user permissions (intersected if set)
        4. Get allowed servers from agent permissions (intersected if set)
        5. Get allowed servers from org permissions — org acts as a ceiling: if the org
           has an explicit MCP server list, the combined key/team/end_user/agent result is
           capped to that list.  If the org has no list, no extra restriction is applied.

        A level that cannot answer is NOT a level that permits everything; see the class docstring
        for how each caller shape resolves an entitlement fault.

        Returns:
            List[str]: List of allowed MCP servers by server id
        """
        from litellm.proxy.proxy_server import general_settings

        if user_api_key_auth is not None and managed_agent_policy(user_api_key_auth) is not None:
            from litellm.proxy.mcp_server.auth.managed_agent_access import managed_agent_servers

            return MCPServerAccess(server_ids=await managed_agent_servers(user_api_key_auth), scope="scoped")

        key_object_permission: Final = MCPRequestHandler._get_key_object_permission(user_api_key_auth)

        try:
            # A keyless admitted subject resolves per source BEFORE any single-source rule here. Ordering
            # matters: the no_mcp_servers opt-out below reads the caller's own object_permission, so above
            # this branch a user's own opt-out would wrongly zero their TEAMS' grants too (each source is
            # independent; an opt-out silences only its own source, inside the recursive call).
            multi_source_access: Final = await MCPRequestHandler._multi_source_server_access(user_api_key_auth)
            if multi_source_access is not None:
                return await MCPRequestHandler._apply_agent_caller_ceiling_to_multi_source_server_access(
                    multi_source_access,
                    user_api_key_auth,
                )

            # Get allowed servers from key and team
            allowed_mcp_servers_for_key = await MCPRequestHandler._get_allowed_mcp_servers_for_key(user_api_key_auth)

            # Only an explicit opt-out overrides additive grants. An empty group
            # scope uses the same marker to restrict inheritance below.
            if SpecialMCPServerNames.no_mcp_servers.value in allowed_mcp_servers_for_key and (
                user_api_key_auth is None
                or (permission := await MCPRequestHandler._key_object_permission_hydrated(user_api_key_auth)) is None
                or SpecialMCPServerNames.no_mcp_servers.value in (permission.mcp_servers or [])
            ):
                return MCPServerAccess(server_ids=(), scope="scoped")

            allowed_mcp_servers_for_team = await MCPRequestHandler._get_allowed_mcp_servers_for_policy(
                user_api_key_auth,
                require_readable_policy=require_readable_team_policy,
            )

            key_access_group_grants = await MCPRequestHandler._get_key_access_group_mcp_server_extras(user_api_key_auth)

            #########################################################
            # Calculate key/team allowed servers using inheritance and intersection logic
            #########################################################
            key_set: Final = set(allowed_mcp_servers_for_key)
            team_set: Final = set(allowed_mcp_servers_for_team)
            grants_set: Final = set(key_access_group_grants)

            # A DECLARED toolset restricts even when it resolves to no servers: the org
            # ceiling below may only cap it, never substitute the org's full server list.
            has_lower_level_mcp_restrictions = bool(key_set or team_set or grants_set) or (
                await MCPRequestHandler._key_or_team_declares_toolsets(user_api_key_auth)
            )

            # 1. Key/team ceiling. An empty set means "this level does not restrict".
            if not team_set:
                base = key_set  # no team restriction
            elif not key_set:
                # A key that grants no MCP servers of its own inherits the
                # team's by default. With require_key_mcp_access_defined the
                # team is a ceiling rather than a default, so the key must
                # grant servers explicitly (or via an access group) to reach
                # any — it inherits none. That ceiling is for VIRTUAL KEYS that
                # can declare their own access; a keyless gateway/bridge-admitted
                # user has no key to declare access on — team membership IS their
                # only access path — so the flag must not zero their team grants.
                # A keyless admitted subject returned above and never reaches this virtual-key ceiling,
                # so require_key_mcp_access_defined can only ever zero a real key's inherited team grants.
                # ``keyless_source`` marks one grant source of an admitted subject, which has no key
                # to declare access on, so the flag must not zero its team grants.
                require_key_access: Final = (
                    general_settings.get("require_key_mcp_access_defined", False) and not keyless_source
                )
                base = team_set if not require_key_access else set()
            else:
                base = key_set & team_set  # both restrict → intersect

            # 2. Add the key's access-group grants on top. These are additive:
            # attaching a group to the key grants its servers regardless of the
            # team ceiling.
            allowed_mcp_servers: list[str] = list(base | grants_set)

            #########################################################
            # Check end_user permissions if end_user_id is set
            #########################################################
            if user_api_key_auth and user_api_key_auth.end_user_id:
                allowed_mcp_servers_for_end_user: Final = await MCPRequestHandler._get_allowed_mcp_servers_for_end_user(
                    user_api_key_auth
                )

                # If end_user has explicit MCP server permissions, apply intersection
                if len(allowed_mcp_servers_for_end_user) > 0:
                    has_lower_level_mcp_restrictions = True
                    verbose_logger.debug(
                        "End user %s has explicit MCP permissions: %s",
                        user_api_key_auth.end_user_id,
                        allowed_mcp_servers_for_end_user,
                    )

                    # Always apply intersection: key/team AND end_user
                    # This ensures end_user can only access servers that both they AND their key/team are authorized for
                    filtered_servers: Final = []
                    for _mcp_server in allowed_mcp_servers:
                        if _mcp_server in allowed_mcp_servers_for_end_user:
                            filtered_servers.append(_mcp_server)
                    allowed_mcp_servers = filtered_servers
                    verbose_logger.debug(
                        "Applied end_user intersection filter. Final allowed servers: %s", allowed_mcp_servers
                    )
                # If flag is enabled but end_user has no permissions, block all access
                elif general_settings.get("require_end_user_mcp_access_defined", False):
                    verbose_logger.debug(
                        "require_end_user_mcp_access_defined=True and end_user %s has no MCP permissions - blocking MCP access",
                        user_api_key_auth.end_user_id,
                    )
                    return MCPServerAccess(server_ids=(), scope="scoped")

            #########################################################
            # Check agent permissions if agent_id is set on the key
            #########################################################
            if user_api_key_auth and user_api_key_auth.agent_id:
                agent_capped: Final = _agent_capped_servers(
                    allowed_mcp_servers,
                    await MCPRequestHandler.get_allowed_mcp_servers_for_agent(user_api_key_auth),
                    await MCPRequestHandler._get_agent_access_group_server_ceiling(user_api_key_auth),
                )
                if agent_capped is not None:
                    has_lower_level_mcp_restrictions = True
                    allowed_mcp_servers = list(agent_capped)
                    verbose_logger.debug(
                        "Applied agent intersection filter. Final allowed servers: %s", allowed_mcp_servers
                    )

            #########################################################
            # Cap an agent key at what the user and team that invoked the agent may reach
            #########################################################
            caller_capped, caller_restricts = await MCPRequestHandler.apply_agent_caller_ceiling(
                allowed_mcp_servers, user_api_key_auth
            )

            #########################################################
            # Apply the internal user's own ceiling (the entitlement attached to the human)
            #########################################################
            capped, user_restricts = await MCPRequestHandler._apply_user_server_ceiling(
                caller_capped, user_api_key_auth, keyless_source=keyless_source
            )
            allowed_mcp_servers = list(capped)
            has_lower_level_mcp_restrictions = has_lower_level_mcp_restrictions or caller_restricts or user_restricts

            #########################################################
            # Apply org-level ceiling if org_id is set
            #########################################################
            allowed_mcp_servers, org_restricts = await MCPRequestHandler._apply_primary_org_ceiling(
                allowed_mcp_servers,
                user_api_key_auth,
                has_lower_level_mcp_restrictions,
                keyless_source=keyless_source,
            )

            declares_key_mcp_scope: Final = getattr(key_object_permission, "mcp_servers", None) is not None
            return MCPServerAccess(
                server_ids=tuple(set(allowed_mcp_servers) - {SpecialMCPServerNames.no_mcp_servers.value}),
                scope=(
                    "scoped"
                    if has_lower_level_mcp_restrictions or org_restricts or declares_key_mcp_scope
                    else "unscoped"
                ),
            )
        except Exception as e:
            return _mcp_server_access_after_error(
                e,
                key_object_permission,
                require_readable_team_policy=require_readable_team_policy,
            )

    @staticmethod
    async def _apply_primary_org_ceiling(
        allowed_mcp_servers: list[str],
        user_api_key_auth: UserAPIKeyAuth | None,
        has_lower_level_mcp_restrictions: bool,
        keyless_source: bool = False,
    ) -> tuple[list[str], bool]:
        """Cap the resolved server list by this caller's org ceiling: an explicit org list intersects
        lower-level restrictions (else becomes the ceiling); no org or an empty list leaves it unchanged.

        ``keyless_source`` governs both divergences for a keyless admitted source. An INDETERMINATE ceiling
        (we cannot tell whether the org restricts at all) fails CLOSED for it (its only org bound is this
        ceiling, so dropping it on a fault would escalate a cross-org user) while a key stays fail-open. And
        an org list may only ever INTERSECT a source (the admitted model unions grants, so a ceiling must not
        become one), whereas for a key it may substitute, that being the key ceiling model.

        The fail-open arm is reached only for an INDETERMINATE fault: a ceiling the org NAMES but that
        cannot be read raises out of ``_get_allowed_mcp_servers_for_org`` and never arrives here as
        ``None``, so key auth cannot silently shed a ceiling an operator did configure."""
        if not (user_api_key_auth and user_api_key_auth.org_id):
            return allowed_mcp_servers, False
        allowed_mcp_servers_for_org: Final = await MCPRequestHandler._get_allowed_mcp_servers_for_org(user_api_key_auth)
        if allowed_mcp_servers_for_org is None:
            verbose_logger.warning(
                "MCP org ceiling unresolved for org_id=%r; %s",
                user_api_key_auth.org_id,
                "denying (keyless admitted subject)" if keyless_source else "leaving uncapped (key auth)",
            )
            return ([] if keyless_source else allowed_mcp_servers), False
        if len(allowed_mcp_servers_for_org) == 0:
            return allowed_mcp_servers, False
        if has_lower_level_mcp_restrictions or keyless_source:
            # Org can only cap lower-level restrictions. A keyless admitted source ALWAYS takes this
            # arm: its model unions GRANTS, so an org list may only narrow a source, never become one.
            capped = [s for s in allowed_mcp_servers if s in allowed_mcp_servers_for_org]
        else:
            # No lower-level restrictions → org list becomes the ceiling.
            capped = allowed_mcp_servers_for_org
        verbose_logger.debug("Applied org ceiling filter. Final allowed servers: %s", capped)
        return capped, True

    @staticmethod
    def _scoped_source_auth(
        auth: UserAPIKeyAuth,
        *,
        team_id: str | None,
        org_id: str | None,
        carry_user_grants: bool,
    ) -> UserAPIKeyAuth:
        """A plain, UNMARKED auth describing ONE grant source of an admitted subject.

        Only the fields the resolver consults are carried; everything else is left at its default on
        purpose: no ``api_key``/``token`` (not a key), no budget/spend/rate-limit (the subject's own
        user-level limits meter the request, and per-source copies would double descriptors), no
        ``user_role`` (an admin role would grant every server at the server-manager wrapper). The
        admission marker cannot be set via the constructor (a before-validator pops it), so each source
        resolves as an ordinary caller and cannot re-enter the admitted path."""
        scoped: Final = UserAPIKeyAuth(
            user_id=auth.user_id,
            end_user_id=auth.end_user_id,
            team_id=team_id,
            org_id=org_id,
            parent_otel_span=auth.parent_otel_span,
        )
        if carry_user_grants:
            # The user's OWN grants. A team source carries none of these (the resolver loads the team's
            # own object_permission from team_id); mixing them in would widen the team with grants it never made.
            scoped.object_permission = auth.object_permission
            scoped.object_permission_id = auth.object_permission_id
            scoped.access_group_ids = auth.access_group_ids
        scoped.requires_fresh_policy = auth.requires_fresh_policy
        scoped.mcp_explicit_grants_only = auth.mcp_explicit_grants_only
        return scoped

    @staticmethod
    async def admitted_subject_sources(
        auth: UserAPIKeyAuth, *, allowed_team_ids: frozenset[str] | None = None
    ) -> list[UserAPIKeyAuth]:
        """The independent sources a keyless admitted subject reaches MCP servers through: their own
        direct grants, plus every team they are a live roster member of.

        Each team source carries that TEAM's org (falling back to the user's), so the canonical resolver
        applies the team's OWN owning-org ceiling — a cross-org user's teams are each bounded by their
        own org, not the caller's home org. Roster membership is checked HERE (not per resolution)
        because a user's cached ``teams`` array can name a team whose ``members_with_roles`` no longer
        lists them; the roster is the source of truth for revocation."""
        from litellm.proxy.proxy_server import prisma_client

        sources: Final = [
            MCPRequestHandler._scoped_source_auth(auth, team_id=None, org_id=auth.org_id, carry_user_grants=True)
        ]
        if not auth.user_id or prisma_client is None:
            return sources
        for team_id in await MCPRequestHandler._resolve_user_team_ids(auth.user_id, auth):
            if allowed_team_ids is not None and team_id not in allowed_team_ids:
                continue
            team_obj = await MCPRequestHandler._roster_team_object(team_id, auth)
            if team_obj is None:
                continue
            sources.append(
                MCPRequestHandler._scoped_source_auth(
                    auth,
                    team_id=team_id,
                    org_id=team_obj.organization_id or auth.org_id,
                    carry_user_grants=False,
                )
            )
        return sources

    @staticmethod
    async def _roster_team_object(team_id: str, auth: UserAPIKeyAuth) -> LiteLLM_TeamTable | None:
        """The team row for ``team_id``, but ONLY when ``auth``'s user is a live roster member of it.

        The single owner of "is this team really one of this subject's sources", so the grant union
        and the per-team rate limits cannot disagree about which teams count. A team lingering in the
        user's cached ``teams`` array whose ``members_with_roles`` no longer lists them returns None
        here, which is what revokes both its grants and its throttle in one place."""
        from litellm.proxy.auth.auth_checks import get_team_object
        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        if prisma_client is None or not auth.user_id:
            return None
        try:
            team_obj: Final[LiteLLM_TeamTable | None] = await get_team_object(
                team_id=team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=auth.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=bool(auth and auth.requires_fresh_policy),
            )
        except Exception as e:  # noqa: BLE001  # per-source isolation: one team's blip must not deny the others
            # Fault isolation is per SOURCE: an unresolvable team contributes nothing (fail closed for
            # it alone, access only narrows) while every other source stands. Raising would collapse the
            # whole union to deny-all over one momentarily-unreadable row.
            verbose_logger.warning("MCP admitted-subject source team %r unresolvable, skipping: %s", team_id, e)
            return None
        member_user_ids: Final = {getattr(m, "user_id", None) for m in (team_obj.members_with_roles or [])} - {None}
        if auth.user_id not in member_user_ids:
            return None
        # A team (or its owning org) over budget is not a live grantor, exactly as it is not for a key
        # pinned to it. Enforced via the SAME owners the key path uses (_team_max_budget_check /
        # _organization_max_budget_check), targeted at the TEAM's org through the scoped source view, so
        # no consumer of the source list ever sees an over-budget team. This is ENFORCEMENT of an
        # already-exceeded state; ATTRIBUTION of new spend stays with the user (documented deferral).
        from litellm.exceptions import BudgetExceededError
        from litellm.proxy.auth.auth_checks import (
            organization_max_budget_check,
            team_max_budget_check,
        )

        source_view: Final = MCPRequestHandler._scoped_source_auth(
            auth, team_id=team_id, org_id=team_obj.organization_id or auth.org_id, carry_user_grants=False
        )
        try:
            await team_max_budget_check(
                team_object=team_obj, valid_token=source_view, proxy_logging_obj=proxy_logging_obj
            )
            await organization_max_budget_check(
                valid_token=source_view,
                team_object=team_obj,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
        except BudgetExceededError as e:
            verbose_logger.info("MCP admitted-subject source team %r over budget, not a grantor: %s", team_id, e)
            return None
        except Exception as e:  # noqa: BLE001  # per-source isolation: a budget-check fault narrows, never raises
            verbose_logger.warning("MCP budget check failed for source team %r, skipping source: %s", team_id, e)
            return None
        return team_obj

    @staticmethod
    async def admitted_source_grants(
        auth: UserAPIKeyAuth, *, allowed_team_ids: frozenset[str] | None = None
    ) -> list[tuple[UserAPIKeyAuth, set[str]]]:
        """``(source, the servers that source grants)`` for every source of an admitted subject.

        THE owner of "which source reaches which server". The reachable union, the per-team throttle
        scope, the tool union and billing attribution are all just different reads of this one
        answer — computing it separately per consumer is how they drift (a throttle map scoped by
        roster instead of by grant charged unrelated teams' buckets)."""
        grants: Final = [
            (source, set(await MCPRequestHandler.get_allowed_mcp_servers(source, keyless_source=True)))
            for source in await MCPRequestHandler.admitted_subject_sources(auth, allowed_team_ids=allowed_team_ids)
        ]
        scope: Final = await MCPRequestHandler._toolset_scope(auth)
        if scope is None:
            return grants
        return [(source, granted & frozenset(scope)) for source, granted in grants]

    @staticmethod
    async def _toolset_scope(auth: UserAPIKeyAuth) -> dict[str, list[str]] | None:
        """The ``server_id -> tools`` a namespaced toolset route pinned this subject to via
        ``mcp_toolset_id``, or None on the aggregate scope. Every source's servers and tools are
        intersected with it, so the route narrows a team grant exactly as it narrows the user's own."""
        if auth.mcp_toolset_id is None:
            return None
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        return await global_mcp_server_manager.resolve_toolset_tool_permissions(
            toolset_ids=[auth.mcp_toolset_id], requires_fresh_policy=auth.requires_fresh_policy
        )

    @staticmethod
    async def _narrow_tools_to_toolset(
        tools: list[str] | None,
        server_id: str,
        auth: UserAPIKeyAuth,
    ) -> list[str] | None:
        scope: Final = await MCPRequestHandler._toolset_scope(auth)
        if scope is None:
            return tools
        scoped: Final = frozenset(scope.get(server_id, ()))
        return sorted(scoped if tools is None else scoped & frozenset(tools))

    @staticmethod
    async def resolve_admitted_subject_servers(
        auth: UserAPIKeyAuth, *, allowed_team_ids: frozenset[str] | None = None
    ) -> list[str]:
        """Union of what each of the admitted subject's sources reaches, each answered by the
        canonical resolver so no rule is reimplemented for this caller shape."""
        reachable: Final[set[str]] = set()
        for _source, granted in await MCPRequestHandler.admitted_source_grants(auth, allowed_team_ids=allowed_team_ids):
            reachable.update(granted)
        return list(reachable)

    @staticmethod
    async def billing_auth_for_tool_call(
        auth: UserAPIKeyAuth,
        tool_name: str,
        *,
        mcp_servers: Sequence[str] | None = None,
        scoped_server: MCPServer | None = None,
        native_tool_name: str | None = None,
        allowed_mcp_servers: Sequence[MCPServer] | None = None,
    ) -> UserAPIKeyAuth:
        """The auth object a tool call's SPEND should be recorded against.

        ``auth`` unchanged for callers without inherited team grants. For an admitted subject or personal
        key whose call is reached through a team's grant, a copy carrying that team's ``team_id`` and
        owning ``org_id`` so the team's budget accumulates and the right org is charged."""
        from litellm.proxy.auth.auth_checks import personal_key_inherits_team_grants

        if not is_mcp_admitted_user_subject(auth) and not personal_key_inherits_team_grants(auth):
            return auth
        try:
            from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
            from litellm.proxy.mcp_server.operations import (
                _get_allowed_mcp_servers,
                _resolve_display_name_to_original,
                resolve_scoped_mcp_server,
            )

            servers_for_name_resolution: Final = (
                allowed_mcp_servers
                if allowed_mcp_servers is not None
                else await _get_allowed_mcp_servers(auth, mcp_servers)
            )
            resolved_tool_name: Final = _resolve_display_name_to_original(tool_name, servers_for_name_resolution)
            server: Final = (
                scoped_server
                or (await resolve_scoped_mcp_server(auth, mcp_servers) if mcp_servers is not None else None)
                or global_mcp_server_manager.get_mcp_server_from_tool_name(resolved_tool_name)
                or global_mcp_server_manager.server_owning_tool_name_prefix(resolved_tool_name)
            )
            if server is None:
                return auth
            source: Final = await (
                MCPRequestHandler.attributing_source_for_server(auth, server.server_id)
                if is_mcp_admitted_user_subject(auth)
                else MCPRequestHandler.personal_key_attributing_source(
                    auth,
                    server.server_id,
                    native_tool_name
                    if native_tool_name is not None
                    else strip_known_server_prefix(resolved_tool_name, server),
                )
            )
            if source is None or not source.team_id:
                return auth
            if is_mcp_admitted_user_subject(auth):
                return auth.model_copy(
                    update=MappingProxyType(
                        {
                            "team_id": source.team_id,
                            "org_id": source.org_id,
                            "team_metadata": source.team_metadata,
                        }
                    )
                )
            source_auth_update: Final = MappingProxyType(
                {
                    "team_id": source.team_id,
                    "org_id": source.org_id,
                    "team_metadata": source.team_metadata,
                }
            )
            try:
                team_auth_context: Final = await MCPRequestHandler._personal_key_team_auth_context(auth, source)
            except Exception as e:  # noqa: BLE001  # keep the selected team's attribution on follow-up read failures
                verbose_logger.warning("MCP billing context lookup failed for team %r: %s", source.team_id, e)
                return auth.model_copy(update=source_auth_update)
            if team_auth_context is None:
                return auth.model_copy(update=source_auth_update)
            team_object, team_membership = team_auth_context
            from litellm.proxy.auth.team_grants import team_grant_auth_update, team_grant_billing_auth_update

            try:
                billed_update: Final = await team_grant_billing_auth_update(auth, team_object, team_membership)
            except Exception as e:  # noqa: BLE001  # retain team controls when organization attribution fails
                verbose_logger.warning("MCP billing controls lookup failed for team %r: %s", team_object.team_id, e)
                return auth.model_copy(
                    update=team_grant_auth_update(
                        team_object,
                        team_membership,
                        auth.user_id,
                        key_org_id=auth.org_id,
                    )
                )
            return auth.model_copy(update=billed_update)
        except Exception as e:  # noqa: BLE001  # attribution must never fail an authorized call
            verbose_logger.warning("MCP billing attribution failed for %r, billing the user: %s", tool_name, e)
            return auth

    @staticmethod
    async def guardrail_auth_for_call(
        guardrail_auth: UserAPIKeyAuth | None,
        user_api_key_auth: UserAPIKeyAuth | None,
        server: MCPServer | None,
        tool_name: str,
        allowed_mcp_servers: Sequence[MCPServer] | None = None,
    ) -> UserAPIKeyAuth | None:
        if guardrail_auth is not None or user_api_key_auth is None or server is None:
            return guardrail_auth if guardrail_auth is not None else user_api_key_auth
        if not MCPRequestHandler.is_personal_key_inheriting_team_grants(user_api_key_auth):
            return user_api_key_auth
        return await MCPRequestHandler.billing_auth_for_tool_call(
            user_api_key_auth,
            tool_name,
            scoped_server=server,
            native_tool_name=tool_name,
            allowed_mcp_servers=allowed_mcp_servers,
        )

    @staticmethod
    async def _personal_key_team_auth_context(
        auth: UserAPIKeyAuth,
        source: UserAPIKeyAuth,
    ) -> tuple[LiteLLM_TeamTable, LiteLLM_TeamMembership | None] | None:
        from litellm.proxy.auth.auth_checks import get_team_membership, get_team_object
        from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

        if prisma_client is None or source.team_id is None:
            return None
        team: Final = await get_team_object(
            team_id=source.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=auth.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=auth.requires_fresh_policy,
        )
        membership: Final = (
            await get_team_membership(
                user_id=auth.user_id,
                team_id=source.team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=auth.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=auth.requires_fresh_policy,
            )
            if auth.user_id is not None
            else None
        )
        return team, membership

    @staticmethod
    async def attributing_source_for_server(
        auth: UserAPIKeyAuth,
        server_id: str,
        source_grants: list[tuple[UserAPIKeyAuth, set[str]]] | None = None,
    ) -> UserAPIKeyAuth | None:
        """The source a billable call to ``server_id`` is attributed to, or None to bill the caller as
        themselves (their own grant reaches it, or nothing does).

        The rule: a user's OWN grant is not "through a team", so it bills the user; otherwise the call
        bills a granting team, deterministically the lowest ``team_id`` when several grant the server so
        the pick is stable rather than dict-ordering-dependent. Reads the one grant owner, so the billed
        team is always one that actually granted the server (restoring the team budget accrual and
        owning-org charge that a keyless, team_id-less subject otherwise skipped)."""
        source_grants = source_grants or await MCPRequestHandler.admitted_source_grants(auth)
        granting: Final = [(source, granted) for source, granted in source_grants if server_id in granted]
        if not granting:
            return None
        for source, _granted in granting:
            if source.team_id is None:
                return None  # the user's own grant reaches it: their spend, their org
        return min((source for source, _ in granting), key=lambda s: s.team_id or "")

    @staticmethod
    async def resolve_admitted_subject_tools(
        server_id: str, auth: UserAPIKeyAuth, *, allowed_team_ids: frozenset[str] | None = None
    ) -> list[str] | None:
        """Effective tool allowlist on ``server_id`` for an admitted subject, as the union over the
        sources that actually grant that server.

        A source that does not grant the server contributes nothing, so its tool rules cannot leak
        onto a server reached through a different source. A source that grants the server with no
        tool restriction means the user can use every tool on it, so allow-all wins the union. When
        no source grants the server the result is ``[]`` — deny all, fail closed."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        # An OPEN channel (allow_all_keys, the user's own BYOM, an unscoped admin-view role) makes the
        # server REACHABLE through the user, though no grant source names it — without this the union
        # returns [], listable but uninvokable. Reachability is ALL it confers, NOT a ceiling waiver:
        # the user's own mcp_tool_permissions and org tool ceiling still bind, exactly as a key's do
        # on an allow_all server or an admin key's do on any server.
        reachable_via_open_channel: Final = server_id in await global_mcp_server_manager.operator_open_server_ids(
            auth
        ) or await MCPRequestHandler.admin_view_unscoped(auth)

        allowed: Final[set[str]] = set()
        for source, granted in await MCPRequestHandler.admitted_source_grants(auth, allowed_team_ids=allowed_team_ids):
            # The open channel is evaluated against the user's OWN source (team_id is None), so that
            # source's restrictions apply to it; a team's rules never ride an open-channel server.
            if server_id not in granted and not (reachable_via_open_channel and source.team_id is None):
                continue
            tools = await MCPRequestHandler.get_allowed_tools_for_server(server_id, source, keyless_source=True)
            if tools is None:
                return await MCPRequestHandler._narrow_tools_to_toolset(None, server_id, auth)
            allowed.update(tools)
        return await MCPRequestHandler._narrow_tools_to_toolset(sorted(allowed), server_id, auth)

    @staticmethod
    async def _multi_source_server_access(user_api_key_auth: UserAPIKeyAuth | None) -> MCPServerAccess | None:
        """Server access for the two caller shapes pinned to no single team, each resolved per grant
        source: a keyless admitted subject (its own grants plus its teams') and, under
        ``personal_key_model_access_from_teams``, a personal key (its owner's teams). None for every
        other caller, which the single-source rules then resolve."""
        from litellm.proxy.auth.auth_checks import personal_key_inherits_team_grants

        if user_api_key_auth is None:
            return None
        if is_mcp_admitted_user_subject(user_api_key_auth):
            return MCPServerAccess(
                server_ids=tuple(await MCPRequestHandler.resolve_admitted_subject_servers(user_api_key_auth)),
            )
        if personal_key_inherits_team_grants(user_api_key_auth):
            return await MCPRequestHandler.resolve_personal_key_team_servers(user_api_key_auth)
        return None

    @staticmethod
    def is_personal_key_inheriting_team_grants(auth: UserAPIKeyAuth) -> bool:
        from litellm.proxy.auth.auth_checks import personal_key_inherits_team_grants

        return personal_key_inherits_team_grants(auth)

    @staticmethod
    async def personal_key_team_sources(auth: UserAPIKeyAuth) -> tuple[UserAPIKeyAuth, ...]:
        """One source per current team of a personal key's owner, each resolving as the same key pinned
        to that team, so key/team inheritance and intersection hold exactly as for a team key. The
        pinned ``team_id`` keeps a source out of this branch. A team of another organization grants
        nothing to a key issued under its own org, so neither org ceiling is dropped. No team, or an owner that cannot be
        loaded, yields no source: the key reaches nothing through its owner."""
        from litellm.proxy.auth.auth_checks import personal_key_owner_teams
        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        teams: Final = await personal_key_owner_teams(
            valid_token=auth,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=bool(auth.requires_fresh_policy),
        )
        return tuple(
            auth.model_copy(
                update=MappingProxyType(
                    {
                        "team_id": team.team_id,
                        "org_id": auth.org_id or team.organization_id,
                        "team_metadata": TypeAdapter(Mapping[str, object]).validate_python(
                            team.model_dump().get("metadata") or {}
                        ),
                    }
                )
            )
            for team in teams
            if MCPRequestHandler._personal_key_team_permission_is_readable(team)
            and (auth.org_id is None or team.organization_id in (None, auth.org_id))
        )

    @staticmethod
    def _personal_key_team_permission_is_readable(team: LiteLLM_TeamTable) -> bool:
        if team.object_permission_id is None or team.object_permission is not None:
            return True
        verbose_logger.warning(
            "Personal key owner team %s has an unreadable object_permission, granting nothing",
            team.team_id,
        )
        return False

    @staticmethod
    async def personal_key_team_server_grants(
        auth: UserAPIKeyAuth,
    ) -> tuple[tuple[UserAPIKeyAuth, MCPServerAccess], ...]:
        sources: Final = await MCPRequestHandler.personal_key_team_sources(auth)

        async def resolve_source(source: UserAPIKeyAuth) -> tuple[UserAPIKeyAuth, MCPServerAccess]:
            try:
                return source, await MCPRequestHandler.get_mcp_server_access(
                    source,
                    require_readable_team_policy=True,
                )
            except Exception as e:  # noqa: BLE001  # an unreadable team grant must not widen inherited access
                verbose_logger.warning("MCP access lookup failed for owner team %r: %s", source.team_id, e)
                return source, MCPServerAccess(server_ids=(), scope="scoped")

        return tuple(await asyncio.gather(*(resolve_source(source) for source in sources)))

    @staticmethod
    async def personal_key_attributing_source(
        auth: UserAPIKeyAuth,
        server_id: str,
        tool_name: str,
        grants: tuple[tuple[UserAPIKeyAuth, MCPServerAccess], ...] | None = None,
    ) -> UserAPIKeyAuth | None:
        source_grants: Final = grants or await MCPRequestHandler.personal_key_team_server_grants(auth)

        async def _source_if_tool_allowed(source: UserAPIKeyAuth, access: MCPServerAccess) -> UserAPIKeyAuth | None:
            if server_id not in access.server_ids:
                return None
            try:
                allowed_tools: Final = await MCPRequestHandler._single_credential_tools(server_id, source)
            except Exception as e:  # noqa: BLE001  # attribution metadata must not fail an authorized call
                verbose_logger.warning("MCP tool attribution failed for team %r: %s", source.team_id, e)
                return None
            return source if allowed_tools is None or tool_name in allowed_tools else None

        eligible_sources: Final = tuple(
            source
            for source in await asyncio.gather(
                *(_source_if_tool_allowed(source, access) for source, access in source_grants)
            )
            if source is not None
        )
        return min(eligible_sources, key=lambda source: source.team_id or "") if eligible_sources else None

    @staticmethod
    async def personal_key_team_rpm_limits(
        auth: UserAPIKeyAuth, server: MCPServer, tool_name: str
    ) -> Mapping[str, Mapping[str, int]] | None:
        from litellm.proxy.auth.auth_checks import get_team_object
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
        from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

        try:
            source: Final = await MCPRequestHandler.personal_key_attributing_source(auth, server.server_id, tool_name)
            if source is None or source.team_id is None or prisma_client is None:
                return None
            team: Final = await get_team_object(
                team_id=source.team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=auth.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=bool(auth.requires_fresh_policy),
            )
            team_metadata: Final[Mapping[str, object]] = TypeAdapter(Mapping[str, object]).validate_python(
                team.model_dump().get("metadata") or {}
            )
            team_limit: Final = team_metadata.get("mcp_rpm_limit")
            if not isinstance(team_limit, dict) or not team_limit:
                return None
            validated_limit: Final = TypeAdapter(dict[str, int]).validate_python(team_limit)
            applicable: Final = {
                name: rpm
                for name, rpm in validated_limit.items()
                if server.server_id in global_mcp_server_manager.expand_permission_list([name])
            }
        except Exception as e:  # noqa: BLE001  # throttling metadata must not fail an allowed request
            verbose_logger.warning("Failed to resolve per-team MCP rpm limits for personal key: %s", e)
            return None
        else:
            return {source.team_id: applicable} if applicable else None

    @staticmethod
    async def resolve_personal_key_team_servers(auth: UserAPIKeyAuth) -> MCPServerAccess:
        """Union of what the owner's teams grant the personal key, each answered by the canonical
        resolver. Unscoped only when some team leaves the key unscoped, as a team key of it would be."""
        grants: Final = await MCPRequestHandler.personal_key_team_server_grants(auth)
        server_ids: Final = tuple(dict.fromkeys(chain.from_iterable(access.server_ids for _source, access in grants)))
        unscoped: Final = any(access.scope == "unscoped" for _source, access in grants)
        return MCPServerAccess(server_ids=server_ids, scope="unscoped" if unscoped else "scoped")

    @staticmethod
    async def resolve_personal_key_team_tools(server_id: str, auth: UserAPIKeyAuth) -> tuple[str, ...] | None:
        """Effective tool allowlist on ``server_id`` for a personal key: the union over the owner's teams
        that grant the server, where a granting team without a tool rule allows every tool. A server no
        team grants is reachable only through an open channel (allow_all_keys, the owner's BYOM, the
        admin-view role) and
        then carries the key's OWN tool rules, never a team's; otherwise nothing is allowed. Each team
        resolves through the raising ``_single_credential_tools`` so one team's fault reaches the
        caller's fail-closed handler instead of becoming an allow-all ``None`` in the union."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        grants: Final = await MCPRequestHandler.personal_key_team_server_grants(auth)
        granting: Final = tuple(source for source, access in grants if server_id in access.server_ids)
        if not granting:
            reachable: Final = server_id in await global_mcp_server_manager.operator_open_server_ids(
                auth
            ) or await MCPRequestHandler.admin_view_unscoped(auth)
            if not reachable:
                return ()
            own_tools: Final = await MCPRequestHandler._single_credential_tools(server_id, auth)
            return None if own_tools is None else tuple(own_tools)
        tool_lists: Final = await asyncio.gather(
            *(MCPRequestHandler._single_credential_tools(server_id, source) for source in granting)
        )
        if any(tools is None for tools in tool_lists):
            return None
        return tuple(sorted(frozenset(chain.from_iterable(tools for tools in tool_lists if tools is not None))))

    @staticmethod
    def _get_key_object_permission(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ):
        """
        Get key object_permission - already loaded by get_key_object() in main auth flow.

        Note: object_permission is automatically populated when the key is fetched via
        get_key_object() in litellm/proxy/auth/auth_checks.py
        """
        if not user_api_key_auth:
            return None

        return user_api_key_auth.object_permission

    @staticmethod
    async def team_object_permission(user_api_key_auth: UserAPIKeyAuth) -> LiteLLM_ObjectPermissionTable | None:
        return await MCPRequestHandler._get_team_object_permission(user_api_key_auth)

    @staticmethod
    async def key_object_permission_hydrated(
        user_api_key_auth: UserAPIKeyAuth,
    ) -> LiteLLM_ObjectPermissionTable | None:
        return await MCPRequestHandler._key_object_permission_hydrated(user_api_key_auth)

    @staticmethod
    async def _get_team_object_permission(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> LiteLLM_ObjectPermissionTable | None:
        team: Final = await MCPRequestHandler.permission_team(user_api_key_auth)
        return team.object_permission if team is not None else None

    @staticmethod
    async def permission_team(user_api_key_auth: UserAPIKeyAuth | None) -> LiteLLM_TeamTable | None:
        from litellm.proxy.auth.auth_checks import get_team_object
        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        verbose_logger.debug(
            "MCP team permission lookup: team_id=%s", user_api_key_auth.team_id if user_api_key_auth else None
        )
        if not user_api_key_auth or not user_api_key_auth.team_id or not prisma_client:
            return None

        if user_api_key_auth.team_id == UI_TEAM_ID:
            return None

        # Get the team object (which has object_permission already loaded)
        return await get_team_object(
            team_id=user_api_key_auth.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=user_api_key_auth.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
        )

    @staticmethod
    async def _toolset_tool_permissions(
        object_permission: LiteLLM_ObjectPermissionTable | None,
        *,
        requires_fresh_policy: bool = False,
    ) -> Mapping[str, Sequence[str]]:
        """The ``server_id -> tool names`` grants of this permission row's toolsets, empty when it
        declares none. The shared resolver for the team, org, and internal-user levels, so a toolset
        behaves identically wherever it is attached.

        RAISES ``UnloadableEntitlementError`` when the row DECLARES toolsets but resolution yields
        nothing (deleted or unknown ids, a swallowed DB fault, or a toolset with no tools): that is a
        KNOWN restriction with unknown contents, and every caller already turns this error into deny
        rather than letting the level read as unrestricted."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        if object_permission is None or not object_permission.mcp_toolsets:
            return _EMPTY_TOOLSET_GRANTS
        resolved: Final = await global_mcp_server_manager.resolve_toolset_tool_permissions(
            toolset_ids=object_permission.mcp_toolsets,
            requires_fresh_policy=requires_fresh_policy,
        )
        if not resolved:
            raise UnloadableEntitlementError(
                f"declared mcp_toolsets {object_permission.mcp_toolsets!r} resolved to no grants"
            )
        return resolved

    @staticmethod
    async def _toolset_tools_for_server(
        object_permission: LiteLLM_ObjectPermissionTable | None,
        server_id: str,
        *,
        requires_fresh_policy: bool = False,
    ) -> Sequence[str] | None:
        """Tool names this row's toolsets grant on ``server_id``, ``None`` when its toolsets place
        no restriction on that server (it declares no toolsets, or none of them name it)."""
        grants: Final = await MCPRequestHandler._toolset_tool_permissions(
            object_permission, requires_fresh_policy=requires_fresh_policy
        )
        return grants.get(server_id)

    @staticmethod
    def _union_tool_grants(
        direct: Sequence[str] | None,
        via_toolsets: Sequence[str] | None,
        via_access_groups: Sequence[str] | None = None,
    ) -> Sequence[str] | None:
        """Union of one level's direct tool grants, its toolset-granted tools and its unified
        access-group tools on one server, ``None`` when no source restricts (allow-all from this
        level). A direct grant containing ``MCP_ALL_TOOLS_WILDCARD`` makes the level unrestricted,
        so it returns ``None`` whatever the toolsets or groups name."""
        if direct is not None and MCP_ALL_TOOLS_WILDCARD in direct:
            return None
        if direct is None and via_toolsets is None and via_access_groups is None:
            return None
        return tuple({*(direct or ()), *(via_toolsets or ()), *(via_access_groups or ())})

    @staticmethod
    def access_group_tools_for_server(
        groups: Sequence[LiteLLM_AccessGroupTable], server_id: str
    ) -> Sequence[str] | None:
        """Tools the unified access groups grant on ``server_id``: the union of each granting group's
        ``mcp_tool_permissions`` entry for it. A granting group with no entry grants every tool, so
        ``None`` wins. A group that does not grant the server contributes nothing, and an explicit
        ``[]`` entry on a granting group grants no tools. ``None`` when no group grants the server."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        def granted_tools(group: LiteLLM_AccessGroupTable) -> Sequence[str] | None:
            if not MCPRequestHandler._group_grants_server(group, server_id):
                return None
            permissions: Final = {
                server: list(allowed) for server, allowed in (group.mcp_tool_permissions or {}).items()
            }
            tools: Final = global_mcp_server_manager.expand_tool_permissions(permissions)
            return tools.get(server_id, (MCP_ALL_TOOLS_WILDCARD,))

        grants: Final = tuple(granted_tools(group) for group in groups)
        named: Final = tuple(grant for grant in grants if grant is not None)
        if not named or any(MCP_ALL_TOOLS_WILDCARD in grant for grant in named):
            return None
        return tuple({tool for grant in named for tool in grant})  # comprehension-ok: flatten

    @staticmethod
    def _group_grants_server(group: LiteLLM_AccessGroupTable, server_id: str) -> bool:
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        return server_id in global_mcp_server_manager.expand_permission_list(list(group.access_mcp_server_ids))

    @staticmethod
    def _key_tool_scope(
        direct: Sequence[str] | None,
        via_toolsets: Sequence[str] | None,
        groups: KeyGroupTools,
        grants_server: bool,
    ) -> Sequence[str] | None:
        """The key's own tool scope on a server when it holds any grant there (a direct server grant with
        or without a tool entry, a toolset or an owned group), so an unrestricted grant stays unrestricted.
        Only a key with no grant of its own takes the bound its attached groups place."""
        if grants_server or direct is not None or via_toolsets is not None or groups.owns_server:
            return MCPRequestHandler._union_tool_grants(direct, via_toolsets, groups.owned)
        return groups.attached

    @staticmethod
    def _group_authorizes_key(group: LiteLLM_AccessGroupTable, team_id: str | None, token: str | None) -> bool:
        """Mirror of ``get_authorized_resources_from_key_access_groups``: a group a key merely names
        binds only when the group lists the key's team or the key itself as an owner."""
        return bool(team_id and team_id in group.assigned_team_ids) or bool(token and token in group.assigned_key_ids)

    @staticmethod
    def _loaded_group_tools_for_server(
        groups: Sequence[LiteLLM_AccessGroupTable], requested: Sequence[str], server_id: str
    ) -> Sequence[str] | None:
        """Tool grants of the agent groups that loaded. A named agent group that did not load exists but
        could not be read (a group that does not exist never reaches the ceiling), so the level grants no
        tools on ``server_id`` rather than shedding a restriction while the fault lasts."""
        if {group.access_group_id for group in groups} != set(requested):
            return ()
        return MCPRequestHandler.access_group_tools_for_server(groups, server_id)

    @staticmethod
    async def _key_direct_servers(
        key_obj_perm: LiteLLM_ObjectPermissionTable | None, *, requires_fresh_policy: bool
    ) -> AbstractSet[str]:
        """Servers the key's object permission grants on its own: ``mcp_servers`` by id, name or alias and
        legacy ``mcp_access_groups`` by the tag the server carries, exactly as server admission resolves
        them. A tag never doubles as a server name, so a tag that collides with one grants nothing by itself."""
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

        if key_obj_perm is None:
            return frozenset()
        try:
            tagged: Final = (
                await MCPRequestHandler.get_mcp_servers_from_access_groups(
                    key_obj_perm.mcp_access_groups, requires_fresh_policy=requires_fresh_policy
                )
                if key_obj_perm.mcp_access_groups
                else ()
            )
        except Exception as e:  # noqa: BLE001  # a key naming tags we cannot resolve must deny, not widen
            raise UnloadableEntitlementError(f"key access group tags unreadable: {e}") from e
        return frozenset(global_mcp_server_manager.expand_permission_list(key_obj_perm.mcp_servers or [])) | frozenset(
            tagged
        )

    @staticmethod
    async def _key_access_group_tools_for_server(user_api_key_auth: UserAPIKeyAuth, server_id: str) -> KeyGroupTools:
        """Tool bounds the key's attached groups place on ``server_id``. Attaching a group to a key admits
        the group's servers (``_get_key_access_group_mcp_server_extras``), so an attached group the key
        does not own still carries its own tool permissions onto the servers it admits, it just cannot
        add tools to a grant the key already holds there. Only owned groups are grant sources. A named
        group that does not exist grants and bounds nothing, one that exists but cannot be read denies."""
        from litellm.proxy.auth.auth_checks import get_access_group_tables

        if not user_api_key_auth.access_group_ids:
            return _NO_KEY_GROUP_TOOLS
        try:
            groups: Final = await get_access_group_tables(
                access_group_ids=user_api_key_auth.access_group_ids,
                check_db_only=bool(user_api_key_auth.requires_fresh_policy),
                unreadable="raise",
            )
        except Exception as e:  # noqa: BLE001  # a key naming groups we cannot read must deny, not widen
            if user_api_key_auth.requires_fresh_policy:
                raise UnloadableEntitlementError(f"key access groups unreadable: {e}") from e
            return _UNREADABLE_KEY_GROUP_TOOLS
        owned: Final = tuple(
            group
            for group in groups
            if MCPRequestHandler._group_authorizes_key(group, user_api_key_auth.team_id, user_api_key_auth.token)
        )
        return KeyGroupTools(
            owned=MCPRequestHandler.access_group_tools_for_server(owned, server_id),
            owns_server=any(MCPRequestHandler._group_grants_server(group, server_id) for group in owned),
            attached=MCPRequestHandler.access_group_tools_for_server(groups, server_id),
        )

    @staticmethod
    async def _team_access_group_tools_for_server(
        user_api_key_auth: UserAPIKeyAuth, server_id: str
    ) -> Sequence[str] | None:
        from litellm.proxy.auth.auth_checks import get_access_group_tables, get_team_object
        from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

        if not user_api_key_auth.team_id or user_api_key_auth.team_id == UI_TEAM_ID or prisma_client is None:
            return None
        try:
            team_obj: Final[LiteLLM_TeamTable | None] = await get_team_object(
                team_id=user_api_key_auth.team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=user_api_key_auth.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=bool(user_api_key_auth.requires_fresh_policy),
            )
        except Exception as e:  # noqa: BLE001  # a team we cannot read must deny, not widen
            raise UnloadableEntitlementError(f"team unreadable: {e}") from e
        if not team_obj.access_group_ids:
            return None
        try:
            groups: Final = await get_access_group_tables(
                access_group_ids=team_obj.access_group_ids,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=bool(user_api_key_auth.requires_fresh_policy),
                unreadable="raise",
            )
        except Exception as e:  # noqa: BLE001  # team groups we cannot read grant no tools, they never widen
            if user_api_key_auth.requires_fresh_policy:
                raise UnloadableEntitlementError(f"team access groups unreadable: {e}") from e
            return ()
        return MCPRequestHandler.access_group_tools_for_server(groups, server_id)

    @staticmethod
    async def _key_object_permission_hydrated(
        user_api_key_auth: UserAPIKeyAuth,
    ) -> LiteLLM_ObjectPermissionTable | None:
        """The key's object_permission, loading it by ``object_permission_id`` when the main auth
        flow cached the key with the relation unhydrated (its loader swallows a failed read and
        caches the partial object)."""
        loaded: Final = MCPRequestHandler._get_key_object_permission(user_api_key_auth)
        if loaded is not None or not user_api_key_auth.object_permission_id:
            return loaded
        from litellm.proxy.auth.auth_checks import get_object_permission
        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        if prisma_client is None:
            return None
        return await get_object_permission(
            object_permission_id=user_api_key_auth.object_permission_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=user_api_key_auth.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
        )

    @staticmethod
    async def _key_or_team_declares_toolsets(user_api_key_auth: UserAPIKeyAuth | None) -> bool:
        """Whether the key or its team GRANTS any toolset, resolvable or not. A declared toolset is
        a lower-level restriction even when it resolves to no servers (deleted or unknown ids), so the
        org ceiling may only cap it; reading an empty resolution as "no restriction" would substitute
        the org's entire server list for the narrowest grant an operator can write.

        Falls back to the DB when the auth object carries ``object_permission_id`` unhydrated (the
        main auth flow swallows a failed load and caches the partial object). An INDETERMINATE fault
        answers False — no gate, org substitution as before the fault — mirroring how the org ceiling
        keeps key auth open on a fault it cannot classify."""
        if user_api_key_auth is None:
            return False
        try:
            key_obj_perm: Final = await MCPRequestHandler._key_object_permission_hydrated(user_api_key_auth)
            if key_obj_perm is not None and key_obj_perm.mcp_toolsets:
                return True
            if not user_api_key_auth.team_id:
                return False
            team_obj_perm: Final = await MCPRequestHandler._get_team_object_permission(user_api_key_auth)
            return bool(team_obj_perm is not None and team_obj_perm.mcp_toolsets)
        except Exception as e:  # noqa: BLE001  # indeterminate fault: no gate, as before this level existed
            verbose_logger.warning("Failed to check declared MCP toolsets, org ceiling unchanged: %s", e)
            return False

    @staticmethod
    async def get_allowed_tools_for_server(
        server_id: str,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        *,
        keyless_source: bool = False,
    ) -> list[str] | None:
        """
        Get list of allowed tool names for a specific server based on key/team permissions.
        Follows same inheritance logic as get_allowed_mcp_servers.

        Args:
            server_id: Server ID to check permissions for
            user_api_key_auth: User auth

        Returns:
            List[str] if restrictions exist, None if no restrictions (allow all)
        """
        if not user_api_key_auth:
            return None

        if managed_agent_policy(user_api_key_auth) is not None:
            from litellm.proxy.mcp_server.auth.managed_agent_access import managed_agent_tools

            return await managed_agent_tools(server_id, user_api_key_auth)

        from litellm.proxy.auth.auth_checks import personal_key_inherits_team_grants

        try:
            # FIRST statement, mirroring get_allowed_mcp_servers: a keyless admitted subject resolves per
            # source and shares nothing with the single-credential prelude below. Ordering is the invariant:
            # sat after the prelude, a fault in a lookup the subject never uses denied tools its teams grant.
            if is_mcp_admitted_user_subject(user_api_key_auth):
                return await MCPRequestHandler.resolve_admitted_subject_tools(server_id, user_api_key_auth)

            if personal_key_inherits_team_grants(user_api_key_auth):
                return _as_list(await MCPRequestHandler.resolve_personal_key_team_tools(server_id, user_api_key_auth))

            return await MCPRequestHandler._single_credential_tools(
                server_id, user_api_key_auth, keyless_source=keyless_source
            )

        except Exception as e:
            # An entitlement known to exist but unreadable denies for BOTH caller shapes, so [] rather
            # than the None (allow-all) key auth gets for an indeterminate fault.
            unreadable_entitlement: Final = isinstance(e, UnloadableEntitlementError)
            if unreadable_entitlement:
                verbose_logger.warning("Denying MCP tools, entitlement unreadable: %s", e)
            else:
                verbose_logger.warning("Failed to get allowed tools for server: %s", e)
            # Fail CLOSED for a keyless admitted subject: ANY error must deny the server's tools ([]),
            # not collapse to allow-all (None); key/JWT auth keeps its prior allow-all-on-error. Both
            # keyless_source AND the marker are needed: each source resolves through an UNMARKED auth, so
            # without keyless_source a fault under a source returns None and wins the union as allow-all.
            deny_all: Final = (
                unreadable_entitlement
                or keyless_source
                or is_mcp_admitted_user_subject(user_api_key_auth)
                or personal_key_inherits_team_grants(user_api_key_auth)
            )
            return [] if deny_all else None

    @staticmethod
    async def _single_credential_tools(
        server_id: str,
        user_api_key_auth: UserAPIKeyAuth,
        *,
        keyless_source: bool = False,
    ) -> list[str] | None:  # mutable-ok: resolver returns a list
        """Tool allowlist on ``server_id`` for one credential pinned to at most one team: the key's own
        and its team's tool rules under the end-user, user, agent-caller, agent and org ceilings."""
        # Get key and team object permissions (already loaded in main auth flow)
        key_obj_perm: Final = MCPRequestHandler._get_key_object_permission(user_api_key_auth)
        team_obj_perm: Final = await MCPRequestHandler._get_team_object_permission(user_api_key_auth)

        # Extract tool permissions for this server. Dict keys may be
        # server_ids OR names/aliases; normalize to server_id-keyed form
        # before lookup so a name-based key does not silently drop its
        # tool restrictions when server_id is the resolved uuid.
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        key_direct_tools: Final = (
            global_mcp_server_manager.expand_tool_permissions(key_obj_perm.mcp_tool_permissions).get(server_id)
            if key_obj_perm
            else None
        )

        # Tools granted through the key's toolsets restrict this server exactly
        # as direct tool permissions do; union with any direct grants so the
        # tool-level check sees the key's full effective tool scope
        key_toolset_ids: Final = (key_obj_perm.mcp_toolsets or []) if key_obj_perm else []
        key_toolset_tools: Final = (
            (
                await global_mcp_server_manager.resolve_toolset_tool_permissions(
                    toolset_ids=key_toolset_ids,
                    requires_fresh_policy=user_api_key_auth.requires_fresh_policy,
                )
            ).get(server_id)
            if key_toolset_ids
            else None
        )

        key_group_tools: Final = await MCPRequestHandler._key_access_group_tools_for_server(
            user_api_key_auth, server_id
        )
        key_direct_servers: Final = await MCPRequestHandler._key_direct_servers(
            key_obj_perm, requires_fresh_policy=bool(user_api_key_auth.requires_fresh_policy)
        )
        key_tools: Final = _as_list(
            MCPRequestHandler._key_tool_scope(
                key_direct_tools, key_toolset_tools, key_group_tools, server_id in key_direct_servers
            )
        )
        team_direct_tools: Final = (
            global_mcp_server_manager.expand_tool_permissions(team_obj_perm.mcp_tool_permissions).get(server_id)
            if team_obj_perm
            else None
        )

        # Tools granted through the team's toolsets restrict this server exactly
        # as the team's direct tool permissions do, mirroring the key path above
        team_toolset_tools: Final = await MCPRequestHandler._toolset_tools_for_server(
            team_obj_perm, server_id, requires_fresh_policy=user_api_key_auth.requires_fresh_policy
        )
        team_group_tools: Final = await MCPRequestHandler._team_access_group_tools_for_server(
            user_api_key_auth, server_id
        )
        team_tools: Final = MCPRequestHandler._union_tool_grants(
            team_direct_tools, team_toolset_tools, team_group_tools
        )

        # Apply same inheritance logic as get_allowed_mcp_servers. ``is not None`` so an explicit
        # empty allowlist stays a deny instead of reading as "no restriction".
        initial_allowed_tools: Final = (
            list(set(team_tools) & set(key_tools))
            if team_tools is not None and key_tools is not None
            else team_tools
            if team_tools is not None
            else key_tools
        )
        end_user_allowed_tools: Final = _as_list(
            await MCPRequestHandler._apply_end_user_tool_ceiling(initial_allowed_tools, server_id, user_api_key_auth)
        )
        user_allowed_tools: Final = _as_list(
            await MCPRequestHandler._apply_user_tool_ceiling(
                end_user_allowed_tools, server_id, user_api_key_auth, keyless_source=keyless_source
            )
        )
        caller_allowed_tools: Final = _as_list(
            await MCPRequestHandler.apply_agent_caller_tool_ceiling(user_allowed_tools, server_id, user_api_key_auth)
        )
        return await MCPRequestHandler._apply_agent_and_org_tool_ceilings(
            caller_allowed_tools, server_id, user_api_key_auth, keyless_source=keyless_source
        )

    @staticmethod
    async def _apply_agent_and_org_tool_ceilings(
        allowed_tools: list[str] | None,
        server_id: str,
        user_api_key_auth: UserAPIKeyAuth,
        keyless_source: bool = False,
    ) -> list[str] | None:
        """Narrow a key/team tool allowlist by the agent's tool permissions and the caller's org tool
        ceiling. Each level only intersects; None at a level means no restriction from it.

        An UNRESOLVABLE org ceiling is decided per caller shape, mirroring the servers axis: a key stays
        fail-open (skip the org step, keep the key/team/agent restrictions; letting the raise escape
        would collapse them to allow-all, WIDER than before the fault), while a keyless source re-raises
        so the outer handler denies that one source (its only org bound is this ceiling)."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        if user_api_key_auth.agent_id:
            # Pre-fetch agent object_permission once to avoid a duplicate DB query.
            agent_obj_perm: Final = await MCPRequestHandler._get_agent_object_permission(user_api_key_auth)
            agent_tools: Final = await MCPRequestHandler.get_agent_tool_permissions_for_server(
                server_id=server_id,
                user_api_key_auth=user_api_key_auth,
                agent_object_permission=agent_obj_perm,
            )
            if agent_tools is not None:
                allowed_tools = (
                    list(set(allowed_tools) & set(agent_tools)) if allowed_tools is not None else agent_tools
                )

        if user_api_key_auth.org_id:
            # _get_org_object_permission uses user_api_key_cache, so this is not a fresh DB round-trip
            # when get_allowed_mcp_servers was already called.
            try:
                org_obj_perm: Final = await MCPRequestHandler._get_org_object_permission(user_api_key_auth)
            except Exception as e:  # noqa: BLE001  # unresolvable org ceiling, decided per caller shape
                # A ceiling the org NAMES but that cannot be read denies at every caller shape; only an
                # INDETERMINATE fault (we cannot tell whether a ceiling exists) keeps key auth open.
                if keyless_source or isinstance(e, UnloadableEntitlementError):
                    raise
                verbose_logger.warning(
                    "MCP org tool ceiling unresolvable for org_id=%r; skipping org intersect, key/team/agent restrictions stand: %s",
                    user_api_key_auth.org_id,
                    e,
                )
                return allowed_tools
            org_direct_tools: Final = (
                global_mcp_server_manager.expand_tool_permissions(org_obj_perm.mcp_tool_permissions).get(server_id)
                if org_obj_perm and org_obj_perm.mcp_tool_permissions
                else None
            )
            org_toolset_tools: Final = await MCPRequestHandler._toolset_tools_for_server(
                org_obj_perm, server_id, requires_fresh_policy=user_api_key_auth.requires_fresh_policy
            )
            org_tools: Final = MCPRequestHandler._union_tool_grants(org_direct_tools, org_toolset_tools)
            if org_tools is not None:
                allowed_tools = (
                    list(set(allowed_tools) & set(org_tools)) if allowed_tools is not None else list(org_tools)
                )

        return allowed_tools

    @staticmethod
    def tool_is_granted(bare_tool_name: str, allowed_tool_names: list[str] | None) -> bool:
        """Whether key/team tool permissions reach ``bare_tool_name`` on one server.

        ``None`` means no tool-level restriction; an empty list grants nothing. Entries
        name a tool on a single server and every writer stores them bare, so the
        comparison is exact against the bare name rather than against the spellings
        routing accepts. Both the listing path and the call path answer through here, so
        discovery cannot advertise a tool that ``tools/call`` then refuses.
        """
        return allowed_tool_names is None or bare_tool_name in allowed_tool_names

    @staticmethod
    async def is_tool_allowed_for_server(
        tool_name: str,
        server_id: str,
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> bool:
        """
        Check if a specific tool is allowed for a server based on key/team permissions.

        Args:
            tool_name: Bare tool name, already resolved against the server's prefixes
            server_id: Server ID
            user_api_key_auth: User auth

        Returns:
            True if allowed, False if blocked
        """
        allowed_tools: Final = await MCPRequestHandler.get_allowed_tools_for_server(
            server_id=server_id,
            user_api_key_auth=user_api_key_auth,
        )
        return MCPRequestHandler.tool_is_granted(tool_name, allowed_tools)

    @staticmethod
    def is_tool_allowed(
        allowed_mcp_servers: list[str],
        server_name: str,
    ) -> bool:
        """
        Check if the tool is allowed for the given user/key based on permissions
        """
        if len(allowed_mcp_servers) == 0:
            return False
        elif server_name in allowed_mcp_servers:
            return True
        return False

    @staticmethod
    async def _get_key_access_group_mcp_server_extras(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> list[str]:
        """
        Resolve the key's unified `access_group_ids` (LiteLLM_AccessGroupTable) to
        MCP server IDs as additive grants: a group attached to the key extends the
        key's allowed servers on top of the key/team ceiling rather than being
        capped by the team. Attaching the group to the key is itself the grant —
        no `assigned_key_ids` / `assigned_team_ids` re-check. Tag-style
        `mcp_access_groups` (per-server tags) live in the key's object_permission
        scope, not here.
        """
        if user_api_key_auth is None:
            return []
        try:
            from litellm.proxy.auth.auth_checks import (
                get_mcp_server_ids_from_access_groups,
            )
            from litellm.proxy.mcp_server.mcp_server_manager import (
                global_mcp_server_manager,
            )
            from litellm.proxy.proxy_server import (
                prisma_client,
                proxy_logging_obj,
                user_api_key_cache,
            )

            raw_server_ids: Final = await get_mcp_server_ids_from_access_groups(
                access_group_ids=user_api_key_auth.access_group_ids or [],
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
            )
            if not raw_server_ids:
                return []
            # Permission entries may be server_ids OR names/aliases — expand to ids.
            return global_mcp_server_manager.expand_permission_list(raw_server_ids)
        except Exception as e:
            verbose_logger.warning("Failed to get key access group MCP server grants: %s", e)
            return []

    @staticmethod
    def _server_grants_with_group_scope(
        servers: AbstractSet[str],
        permission: LiteLLM_ObjectPermissionTable,
    ) -> AbstractSet[str]:
        """Keep a configured empty group scope distinct from an unrestricted level.

        Combine same-level grants first; the existing zero-server marker prevents
        inheritance and ceiling substitution without discarding independent grants.
        """
        if servers or not permission.mcp_access_groups:
            return servers
        return {SpecialMCPServerNames.no_mcp_servers.value}

    @staticmethod
    async def _get_allowed_mcp_servers_for_key(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> list[str]:
        """
        Get the key's own MCP ceiling from its object_permission
        (mcp_servers, tag-style mcp_access_groups, mcp_tool_permissions).

        Unified key.access_group_ids are NOT resolved here — they are additive
        grants handled by _get_key_access_group_mcp_server_extras and unioned on
        top of the key/team ceiling, so they must not enter this scope (which is
        intersected against the team).
        """
        if user_api_key_auth is None:
            return []
        try:
            from litellm.proxy.auth.auth_checks import (
                get_object_permission,
            )
            from litellm.proxy.mcp_server.mcp_server_manager import (
                global_mcp_server_manager,
            )
            from litellm.proxy.proxy_server import (
                prisma_client,
                proxy_logging_obj,
                user_api_key_cache,
            )

            # Get key object permission (already loaded in main auth flow, or fetch from DB)
            key_object_permission = MCPRequestHandler._get_key_object_permission(user_api_key_auth)
            if key_object_permission is None and user_api_key_auth.object_permission_id and prisma_client is not None:
                key_object_permission = await get_object_permission(
                    object_permission_id=user_api_key_auth.object_permission_id,
                    prisma_client=prisma_client,
                    user_api_key_cache=user_api_key_cache,
                    parent_otel_span=user_api_key_auth.parent_otel_span,
                    proxy_logging_obj=proxy_logging_obj,
                    check_db_only=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
                )
            if key_object_permission is None:
                return []

            # Sentinel opt-out: surface it unexpanded so the caller can short-circuit
            # to zero servers instead of inheriting the team.
            if SpecialMCPServerNames.no_mcp_servers.value in (key_object_permission.mcp_servers or []):
                return [SpecialMCPServerNames.no_mcp_servers.value]

            # Permission entries may be server_ids OR names/aliases — expand to ids.
            direct_mcp_servers: Final = global_mcp_server_manager.expand_permission_list(
                key_object_permission.mcp_servers or []
            )

            # Get MCP servers from access groups
            access_group_servers: Final = await MCPRequestHandler.get_mcp_servers_from_access_groups(
                key_object_permission.mcp_access_groups or [],
                requires_fresh_policy=user_api_key_auth.requires_fresh_policy,
            )

            # servers referenced in tool permissions should also be accessible
            tool_perm_servers: Final = list(
                global_mcp_server_manager.expand_tool_permissions(key_object_permission.mcp_tool_permissions).keys()
            )

            # servers referenced by the key's toolset grants are part of the key's
            # scope on every path (list, call, REST), subject to the same team/org
            # ceilings as any other key-level grant
            toolset_ids: Final = key_object_permission.mcp_toolsets or []
            toolset_servers: Final = (
                list(
                    (
                        await global_mcp_server_manager.resolve_toolset_tool_permissions(
                            toolset_ids=toolset_ids,
                            requires_fresh_policy=user_api_key_auth.requires_fresh_policy,
                        )
                    ).keys()
                )
                if toolset_ids
                else []
            )

            # Combine all lists
            all_servers: Final = direct_mcp_servers + access_group_servers + tool_perm_servers + toolset_servers
            return list(MCPRequestHandler._server_grants_with_group_scope(set(all_servers), key_object_permission))
        except Exception as e:
            verbose_logger.warning("Failed to get allowed MCP servers for key: %s", e)
            return []

    @staticmethod
    async def _get_allowed_mcp_servers_for_team(
        user_api_key_auth: UserAPIKeyAuth | None = None,
        *,
        require_readable_policy: bool = False,
    ) -> list[str]:
        """Get allowed MCP servers a caller inherits from the team it is pinned to.

        Exactly one team, or none. A subject that reaches servers through SEVERAL teams does not
        fan out here: it is resolved one source per team in ``resolve_admitted_subject_servers``,
        and each of those sources pins a single ``team_id`` before reaching this point. Keeping the
        fan-out here as well would be a second multi-team path to drift from that one.
        """
        team_ids: Final = await MCPRequestHandler._team_ids_for_mcp_grant(user_api_key_auth)
        if not team_ids:
            return []
        return await MCPRequestHandler._allowed_mcp_servers_for_single_team(
            team_ids[0],
            user_api_key_auth,
            require_readable_policy=require_readable_policy,
        )

    @staticmethod
    async def _get_allowed_mcp_servers_for_policy(
        user_api_key_auth: UserAPIKeyAuth | None,
        *,
        require_readable_policy: bool,
    ) -> list[str]:
        if require_readable_policy:
            return await MCPRequestHandler._get_allowed_mcp_servers_for_team(
                user_api_key_auth,
                require_readable_policy=True,
            )
        return await MCPRequestHandler._get_allowed_mcp_servers_for_team(user_api_key_auth)

    @staticmethod
    async def _team_ids_for_mcp_grant(user_api_key_auth: UserAPIKeyAuth | None) -> list[str]:
        """The team ids whose MCP grants a caller inherits.

        A caller with an explicit ``team_id`` uses that single team; every other caller inherits no
        team grants. That covers key auth and JWT auth (a keyless ``user_id`` auth with no team_id,
        which must NOT silently gain the union across every team the user belongs to), and it covers
        each single-source auth an admitted subject fans out into — those pin a team_id, so they land
        on the first branch. The admitted subject itself never reaches here: it resolves per source
        in ``resolve_admitted_subject_servers`` before this point. The ``UI_TEAM_ID`` sentinel
        resolves to no teams exactly as before."""
        if user_api_key_auth is None or not user_api_key_auth.team_id:
            return []
        return [] if user_api_key_auth.team_id == UI_TEAM_ID else [user_api_key_auth.team_id]

    @staticmethod
    async def _resolve_user_team_ids(user_id: str, user_api_key_auth: UserAPIKeyAuth) -> list[str]:
        """The distinct team ids a user belongs to, from the live user record. Returns [] on
        no DB, a missing user, or any resolution failure so a lookup blip narrows access
        rather than raising; the caller's direct grants still apply."""
        from litellm.proxy.auth.auth_checks import get_user_object
        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        if prisma_client is None:
            return []
        try:
            user_object: Final = await get_user_object(
                user_id=user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_id_upsert=False,
                parent_otel_span=user_api_key_auth.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
            )
        except Exception as e:  # noqa: BLE001  # a team-resolution blip narrows access, never raises
            verbose_logger.warning("Failed to resolve user teams for MCP grant: %s", e)
            return []
        if user_object is None or not user_object.teams:
            return []
        return list(dict.fromkeys(t for t in user_object.teams if t and t != UI_TEAM_ID))

    @staticmethod
    async def _team_granted_servers(
        team_obj: LiteLLM_TeamTable,
        team_access_group_servers: list[str],
        *,
        requires_fresh_policy: bool = False,
        require_readable_policy: bool = False,
    ) -> AbstractSet[str]:
        """The raw MCP-server set a team grants (before any org ceiling): its object_permission (direct
        ``mcp_servers``, the ``all_proxy_servers`` sentinel → the full registry, legacy access groups,
        tool-perm-referenced servers, toolset-referenced servers) unioned with its unified
        ``access_group_ids`` servers."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        object_permissions: Final = team_obj.object_permission
        if object_permissions is None:
            return set(team_access_group_servers)
        if SpecialMCPServerName.all_proxy_servers.value in (object_permissions.mcp_servers or []):
            return set(global_mcp_server_manager.get_registry().keys())
        legacy_access_group_servers: Final = await MCPRequestHandler.get_mcp_servers_from_access_groups(
            object_permissions.mcp_access_groups or [],
            requires_fresh_policy=requires_fresh_policy or require_readable_policy,
        )
        toolset_grants: Final = await MCPRequestHandler._toolset_tool_permissions(
            object_permissions,
            requires_fresh_policy=requires_fresh_policy or require_readable_policy,
        )
        servers: Final = (
            set(global_mcp_server_manager.expand_permission_list(object_permissions.mcp_servers or []))
            | set(legacy_access_group_servers)
            | set(global_mcp_server_manager.expand_tool_permissions(object_permissions.mcp_tool_permissions).keys())
            | toolset_grants.keys()
            | set(team_access_group_servers)
        )
        return MCPRequestHandler._server_grants_with_group_scope(servers, object_permissions)

    @staticmethod
    async def _allowed_mcp_servers_for_single_team(
        team_id: str,
        user_api_key_auth: UserAPIKeyAuth | None,
        *,
        require_readable_policy: bool = False,
    ) -> list[str]:
        """Allowed MCP servers granted by ONE team (its raw grant, then capped by the team's own org
        for a keyless admitted subject).

        Unions two sources:
        - Legacy team.object_permission (mcp_servers, mcp_access_groups,
          mcp_tool_permissions).
        - Unified team.access_group_ids → access_group.access_mcp_server_ids.
          Mirrors the model-side pattern in can_team_access_model — the group
          is already attached to the team, so the team relationship is itself
          the gate (no assigned_team_ids check needed here).
        """
        try:
            from litellm.proxy.auth.auth_checks import (
                get_mcp_server_ids_from_access_groups,
                get_team_object,
            )
            from litellm.proxy.proxy_server import (
                prisma_client,
                proxy_logging_obj,
                user_api_key_cache,
            )

            if not team_id or team_id == UI_TEAM_ID or prisma_client is None:
                return []

            parent_otel_span: Final = user_api_key_auth.parent_otel_span if user_api_key_auth is not None else None
            team_obj: Final[LiteLLM_TeamTable | None] = await get_team_object(
                team_id=team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
            )
            if team_obj is None:
                return []
            if team_obj.blocked:
                # A blocked team grants nothing. The central policy gate enforces this for a key
                # pinned to a single team_id, but a keyless admitted identity (no team_id) unions
                # across all of its teams and would otherwise inherit a blocked team's MCP grants.
                return []
            team_access_group_servers: Final = await get_mcp_server_ids_from_access_groups(
                access_group_ids=team_obj.access_group_ids or [],
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
                strict_errors=require_readable_policy,
            )

            servers: Final = await MCPRequestHandler._team_granted_servers(
                team_obj,
                team_access_group_servers,
                requires_fresh_policy=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
                require_readable_policy=require_readable_policy,
            )
            return list(servers)
        except Exception as e:
            if isinstance(e, UnloadableEntitlementError) or (
                require_readable_policy or (user_api_key_auth is not None and user_api_key_auth.requires_fresh_policy)
            ):
                raise
            verbose_logger.warning("Failed to get allowed MCP servers for team: %s", e)
            return []

    @staticmethod
    async def _load_named_object_permission(
        principal: str,
        object_permission_id: str,
        prisma_client: "PrismaClient",
        user_api_key_auth: UserAPIKeyAuth,
    ) -> LiteLLM_ObjectPermissionTable:
        """Load the object permission a principal's row NAMES, or raise ``UnloadableEntitlementError``.

        The single place that fault is minted, so end user, agent and org cannot drift on what counts
        as "known entitlement, unknown contents". ``get_object_permission`` answers None for both an
        absent row and a failed read, and neither is evidence the principal is unrestricted: the link
        proves an entitlement was configured, so both must deny."""
        from litellm.proxy.auth.auth_checks import get_object_permission
        from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

        unloadable: Final = UnloadableEntitlementError(
            f"{principal} names object_permission_id {object_permission_id!r} which could not be loaded"
        )
        try:
            object_permission: Final = await get_object_permission(
                object_permission_id=object_permission_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=user_api_key_auth.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
            )
        except Exception as e:  # noqa: BLE001  # a named entitlement we cannot read denies, whatever the read failed with
            raise unloadable from e
        if object_permission is None:
            raise unloadable
        return object_permission

    @staticmethod
    async def _get_org_object_permission(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> LiteLLM_ObjectPermissionTable | None:
        """
        Get org object_permission via the established ``get_org_object`` /
        ``get_object_permission`` helpers so MCP requests share the same
        ``user_api_key_cache`` entries as the rest of the proxy.

        ``None`` means the org places NO ceiling: no ``org_id``, no DB, or an org row naming no
        permission. A row that NAMES one it cannot load raises ``UnloadableEntitlementError``;
        every other lookup failure propagates as itself, leaving the ceiling merely unresolved.
        """
        from litellm.proxy.auth.auth_checks import (
            OrganizationNotFoundError,
            get_org_object,
        )
        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        if not user_api_key_auth or not user_api_key_auth.org_id:
            return None

        if prisma_client is None:
            verbose_logger.debug("prisma_client is None")
            return None

        # A team's organization_id can point at a deleted or not-yet-synced row; get_org_object raises
        # OrganizationNotFoundError for that. That is a determinate ABSENCE (no ceiling), handled below.
        try:
            org_obj: Final = await get_org_object(
                org_id=user_api_key_auth.org_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=user_api_key_auth.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
            )
        except OrganizationNotFoundError as e:
            # CONFIRMED absent: places no ceiling. Every OTHER exception propagates as an unresolvable
            # ceiling (denies for a keyless source, fail-open for a key); catching bare Exception here
            # would treat a DB outage as "no org" and silently drop a real ceiling for its duration.
            verbose_logger.debug("MCP org ceiling: org %r does not exist: %s", user_api_key_auth.org_id, e)
            return None

        if org_obj is None or not org_obj.object_permission_id:
            return None

        # The org NAMES a permission; failing to read it is a KNOWN ceiling with unknown contents and
        # must not collapse into the None that means "no ceiling". Raising denies at every caller shape.
        return await MCPRequestHandler._load_named_object_permission(
            principal=f"org {user_api_key_auth.org_id!r}",
            object_permission_id=org_obj.object_permission_id,
            prisma_client=prisma_client,
            user_api_key_auth=user_api_key_auth,
        )

    @staticmethod
    async def _get_allowed_mcp_servers_for_org(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> list[str] | None:
        """
        Get allowed MCP servers for an organization.

        Returns the MCP servers from the org's object_permission.
        An empty result means the org places no restriction (allow-all from this level), ``None``
        that the ceiling could not be resolved, which the caller decides per shape.

        A ceiling the org NAMES but we cannot read is neither: it raises out of here so both caller
        shapes deny, because dropping a ceiling known to exist is exactly the silent widening the
        level is there to prevent.
        """
        try:
            object_permissions: Final = await MCPRequestHandler._get_org_object_permission(user_api_key_auth)

            if object_permissions is None:
                return []

            from litellm.proxy.mcp_server.mcp_server_manager import (
                global_mcp_server_manager,
            )

            # Expand names/aliases to canonical server IDs (consistent with key/team/end-user path)
            direct_mcp_servers = global_mcp_server_manager.expand_permission_list(object_permissions.mcp_servers or [])

            access_group_servers: Final = await MCPRequestHandler.get_mcp_servers_from_access_groups(
                object_permissions.mcp_access_groups or [],
                requires_fresh_policy=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
            )

            tool_perm_servers: Final = list(
                global_mcp_server_manager.expand_tool_permissions(object_permissions.mcp_tool_permissions).keys()
            )

            # servers referenced by the org's toolset grants are part of the org ceiling,
            # exactly as servers referenced by its inline tool permissions are
            toolset_grants: Final = await MCPRequestHandler._toolset_tool_permissions(
                object_permissions,
                requires_fresh_policy=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
            )

            all_servers: Final = tuple(
                {*direct_mcp_servers, *access_group_servers, *tool_perm_servers, *toolset_grants}
            )
            return list(MCPRequestHandler._server_grants_with_group_scope(set(all_servers), object_permissions))
        except Exception as e:
            # None = ceiling UNRESOLVED, distinct from [] = org places no restriction. Collapsing them
            # let a DB fault silently drop a ceiling; the caller picks fail-open/closed from this signal.
            # A NAMED-but-unreadable ceiling is a stronger fact than "unresolved" and denies everywhere.
            if isinstance(e, UnloadableEntitlementError):
                raise
            verbose_logger.warning("Failed to get allowed MCP servers for org: %s", e)
            return None

    @staticmethod
    async def _get_end_user_object_permission(
        user_api_key_auth: UserAPIKeyAuth,
        prisma_client: "PrismaClient",
    ) -> LiteLLM_ObjectPermissionTable | None:
        """The end user's own object_permission, or ``None`` when this level places no restriction.

        ``None`` covers an end user row that is absent or names no permission, and an end user we
        could not resolve at all (``get_end_user_object`` answers None for an absent row AND for a
        failed read, so this level genuinely cannot tell those apart). A row that DOES name a
        permission we cannot load raises ``UnloadableEntitlementError``: the link is positive
        evidence of an entitlement, so its contents may not be assumed empty."""
        from litellm.proxy.auth.auth_checks import get_end_user_object
        from litellm.proxy.proxy_server import proxy_logging_obj, user_api_key_cache

        try:
            end_user_obj: Final = await get_end_user_object(
                end_user_id=user_api_key_auth.end_user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=user_api_key_auth.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
                route="/mcp",
            )
        except Exception as e:  # noqa: BLE001  # entitlement unknown, not known-absent: no ceiling, as before this level
            verbose_logger.warning("Failed to resolve end_user for MCP permissions: %s", e)
            return None

        if end_user_obj is None:
            return None
        if end_user_obj.object_permission is not None:
            return end_user_obj.object_permission
        if not end_user_obj.object_permission_id:
            return None
        # The row NAMES a permission the relation did not carry. One shared (cached) lookup decides
        # whether it is readable; an unreadable one denies rather than reading as "no restriction".
        return await MCPRequestHandler._load_named_object_permission(
            principal=f"end user {user_api_key_auth.end_user_id!r}",
            object_permission_id=end_user_obj.object_permission_id,
            prisma_client=prisma_client,
            user_api_key_auth=user_api_key_auth,
        )

    @staticmethod
    async def _get_allowed_mcp_servers_for_end_user(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> list[str]:
        """
        Get allowed MCP servers for an end user.

        Returns the MCP servers from the end_user's object_permission; an empty result means this
        level places no restriction. An entitlement the end user row NAMES but that cannot be read
        raises ``UnloadableEntitlementError`` out of here so the resolver denies.
        """
        from litellm.proxy.proxy_server import prisma_client

        if not user_api_key_auth or not user_api_key_auth.end_user_id:
            return []

        if prisma_client is None:
            verbose_logger.debug("prisma_client is None")
            return []

        object_permission = await MCPRequestHandler._get_end_user_object_permission(user_api_key_auth, prisma_client)
        if object_permission is None:
            return []

        try:
            # Permission entries may be server_ids OR names/aliases — expand to ids.
            from litellm.proxy.mcp_server.mcp_server_manager import (
                global_mcp_server_manager,
            )

            direct_mcp_servers = global_mcp_server_manager.expand_permission_list(object_permission.mcp_servers or [])

            # Get MCP servers from access groups
            access_group_servers: Final = await MCPRequestHandler.get_mcp_servers_from_access_groups(
                object_permission.mcp_access_groups or [],
                requires_fresh_policy=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
            )

            # servers referenced in tool permissions should also be accessible
            tool_perm_servers: Final = list(
                global_mcp_server_manager.expand_tool_permissions(object_permission.mcp_tool_permissions).keys()
            )

            # Combine all lists
            all_servers: Final = direct_mcp_servers + access_group_servers + tool_perm_servers
            return list(MCPRequestHandler._server_grants_with_group_scope(set(all_servers), object_permission))
        except Exception as e:
            verbose_logger.warning("Failed to get allowed MCP servers for end_user: %s", e)
            return []

    @staticmethod
    async def _get_user_object_permission(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> LiteLLM_ObjectPermissionTable | None:
        """The internal user's OWN object_permission: the entitlement attached to the HUMAN rather
        than to the credential they authenticated with.

        A key's object_permission is the credential's scope and a team's is the group's; this one
        answers "which MCP servers and tools is this person entitled to", independent of how many keys
        they hold. Caches the ``user_id -> object_permission_id`` mapping (with a sentinel for "no
        entitlement") exactly as the agent path does, then reuses the shared ``object_permission_id``
        cache, so a warm request reads no rows.

        ``None`` means the human places NO ceiling: no user row, or a row naming no permission. The
        two fault classes are deliberately NOT collapsed into that: a user row we cannot read leaves
        us unable to say whether they are entitled at all, which is exactly the state before this
        level existed, so it places no ceiling; a row that NAMES a permission we cannot read is a
        KNOWN entitlement with unknown contents, so it raises and the caller denies.
        """
        from litellm.proxy.auth.auth_checks import get_object_permission
        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        if not user_api_key_auth or not user_api_key_auth.user_id:
            return None

        if prisma_client is None:
            verbose_logger.debug("prisma_client is None")
            return None

        user_id: Final = user_api_key_auth.user_id
        object_permission_id: Final = await MCPRequestHandler._user_object_permission_id(
            user_id, prisma_client, check_db_only=user_api_key_auth.requires_fresh_policy
        )
        if object_permission_id is None:
            return None

        object_permission: Final = await get_object_permission(
            object_permission_id=object_permission_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=user_api_key_auth.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
        )
        if object_permission is None:
            raise ValueError(
                f"user {user_id!r} names object_permission_id {object_permission_id!r} which could not be loaded"
            )
        return object_permission

    @staticmethod
    @with_service_target(AUTH_OBJECTS_TARGET)
    async def _user_object_permission_id(
        user_id: str, prisma_client: "PrismaClient", *, check_db_only: bool = False
    ) -> str | None:
        """The permission row this human's user row links to, or None when they link none.

        Caches the link (with a sentinel for "links none") so a human without an entitlement costs no
        DB read per MCP request. Anything other than an id string is treated as a cache MISS rather
        than carried into the permission lookup, and a read that fails answers None: not knowing
        whether someone is entitled is the state that existed before this level, so it places no
        ceiling. Only a link we DID resolve can make the caller deny.
        """
        from litellm.proxy.auth.auth_checks import get_user_object
        from litellm.proxy.proxy_server import user_api_key_cache

        cache_key: Final = AuthObject.user_object_permission(user_id)
        try:
            cached: Final[object] = None if check_db_only else await user_api_key_cache.async_get_cache(key=cache_key)
            if cached == USER_NO_MCP_PERMISSION_SENTINEL:
                return None
            if isinstance(cached, str) and cached:
                return cached
            user_row: Final = await get_user_object(
                user_id=user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                user_id_upsert=False,
                check_db_only=check_db_only,
            )
            linked: Final[object] = getattr(user_row, "object_permission_id", None) if user_row is not None else None
            object_permission_id: Final = linked if isinstance(linked, str) and linked else None
            await user_api_key_cache.async_set_cache(
                key=cache_key,
                value=object_permission_id or USER_NO_MCP_PERMISSION_SENTINEL,
                ttl=get_management_object_ttl(user_api_key_cache),
            )
            return object_permission_id
        except UserNotFoundError:
            return None
        except Exception as e:  # noqa: BLE001  # Legacy callers retain their existing optional user-ceiling behavior
            if check_db_only:
                raise HTTPException(503, "User policy is unavailable") from e
            verbose_logger.warning("MCP user entitlement: link for %r unresolved, no ceiling: %s", user_id, e)
            return None

    @staticmethod
    async def _get_allowed_mcp_servers_for_user(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> Sequence[str] | None:
        """The MCP servers the internal user is entitled to, as server ids.

        ``[]`` means this human places no restriction (allow-all from this level); ``None`` means the
        ceiling is UNRESOLVED, which the caller denies on. Servers named only under
        ``mcp_tool_permissions`` or reached through ``mcp_toolsets`` count as entitled, exactly as
        they do for a key or a team, so granting one tool never requires naming its server twice.
        """
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        try:
            object_permissions: Final = await MCPRequestHandler._get_user_object_permission(user_api_key_auth)
            if object_permissions is None:
                return []

            direct_mcp_servers = global_mcp_server_manager.expand_permission_list(object_permissions.mcp_servers or [])
            fresh: Final = bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy)
            access_group_servers: Final = await MCPRequestHandler.get_mcp_servers_from_access_groups(
                object_permissions.mcp_access_groups or [],
                requires_fresh_policy=fresh,
            )
            tool_perm_servers: Final = list(
                global_mcp_server_manager.expand_tool_permissions(object_permissions.mcp_tool_permissions).keys()
            )
            toolset_grants: Final = await MCPRequestHandler._toolset_tool_permissions(
                object_permissions, requires_fresh_policy=fresh
            )
            return tuple(
                MCPRequestHandler._server_grants_with_group_scope(
                    {*direct_mcp_servers, *access_group_servers, *tool_perm_servers, *toolset_grants},
                    object_permissions,
                )
            )
        except Exception as e:  # noqa: BLE001  # any resolution fault is an unresolved ceiling, never "no ceiling"
            verbose_logger.warning("Failed to get allowed MCP servers for user: %s", e)
            return None

    @staticmethod
    async def _apply_user_server_ceiling(
        allowed_mcp_servers: Sequence[str],
        user_api_key_auth: UserAPIKeyAuth | None = None,
        *,
        keyless_source: bool = False,
    ) -> tuple[tuple[str, ...], bool]:
        """Narrow a resolved server list by the internal user's own entitlement.

        Returns the capped list and whether this human restricted it at all; the caller needs the
        second value because an org list may only CAP a lower-level restriction, never replace one, so
        a user ceiling has to be visible to the org step.

        RAISES when the entitlement is known but unreadable, which the resolver's own handler turns
        into deny-all. That is the point of the level: dropping a ceiling we know exists is exactly the
        silent widening it is there to prevent.
        """
        if keyless_source:
            return tuple(allowed_mcp_servers), False
        entitled: Final = await MCPRequestHandler._get_allowed_mcp_servers_for_user(user_api_key_auth)
        if entitled is None:
            raise ValueError(
                f"MCP user ceiling unresolvable for user_id="
                f"{user_api_key_auth.user_id if user_api_key_auth else None!r}"
            )
        if not entitled:
            return tuple(allowed_mcp_servers), False
        capped: Final = tuple(server for server in allowed_mcp_servers if server in set(entitled))
        verbose_logger.debug("Applied user ceiling filter. Final allowed servers: %s", capped)
        return capped, True

    @staticmethod
    async def apply_agent_caller_ceiling(
        allowed_mcp_servers: Sequence[str],
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> tuple[tuple[str, ...], bool]:
        """Narrow an agent key's servers to those the invoking user and team (echoed back by the agent
        as ``x-litellm-user-id`` / ``x-litellm-team-id``) may reach: the echoed team's grants when it
        names any, then the echoed user's own entitlement. Raises like the user ceiling when that
        entitlement is known but unreadable, so the resolver denies rather than widens."""
        caller_auth: Final = agent_caller_auth(user_api_key_auth) if user_api_key_auth else None
        if caller_auth is None:
            return tuple(allowed_mcp_servers), False
        team_servers: Final = frozenset(await MCPRequestHandler._get_allowed_mcp_servers_for_team(caller_auth))
        team_capped: Final = (
            tuple(server for server in allowed_mcp_servers if server in team_servers)
            if team_servers
            else tuple(allowed_mcp_servers)
        )
        user_capped, user_restricts = await MCPRequestHandler._apply_user_server_ceiling(team_capped, caller_auth)
        verbose_logger.debug("Applied agent caller ceiling. Final allowed servers: %s", user_capped)
        return user_capped, bool(team_servers) or user_restricts

    @staticmethod
    async def _user_places_mcp_ceiling(user_api_key_auth: UserAPIKeyAuth | None = None) -> bool:
        """Whether this human's own entitlement bounds their MCP access at all.

        True when they are entitled to a specific set of servers, and also when that entitlement is
        UNRESOLVED — a caller uses this to decide whether it may skip the resolver, and skipping it on
        a transient fault would widen access.
        """
        entitled_servers: Final = await MCPRequestHandler._get_allowed_mcp_servers_for_user(user_api_key_auth)
        return entitled_servers is None or len(entitled_servers) > 0

    @staticmethod
    async def admin_view_unscoped(user_api_key_auth: UserAPIKeyAuth | None = None) -> bool:
        """Whether this principal's admin-view role grants the unscoped MCP resolution, whatever
        credential carries it (admin key, dashboard session, or OAuth-admitted session subject).

        A credential on a real team never qualifies, a virtual key or a ``lite login`` session alike: its team
        bounds its MCP access whoever owns it, as it bounds the credential's model access. Two more bounds disqualify, one per ownership of the row. A CREDENTIAL's
        explicit ``object_permission.mcp_servers`` scope wins even for admins, including the empty list. An
        admitted subject's object_permission is the user's own row, whose ``mcp_servers`` column is [] by DB
        default, so for that shape the row binds through the entitlement ceiling instead (any non-empty
        entitlement, or an unresolved one, disqualifies), exactly as ``operator_open_server_ids`` reads the same
        row. The one owner of this predicate: the server-axis registry resolution in ``get_allowed_mcp_servers``
        and the tools-axis open channel in ``resolve_admitted_subject_tools`` both consult it, so the two axes
        cannot disagree."""
        if (
            user_api_key_auth is None
            or user_api_key_auth.mcp_explicit_grants_only
            or not has_team_unbound_mcp_admin_view(user_api_key_auth)
        ):
            return False
        object_permission: Final = user_api_key_auth.object_permission
        credential_scoped: Final = (
            not is_mcp_admitted_user_subject(user_api_key_auth)
            and object_permission is not None
            and object_permission.mcp_servers is not None
        )
        if credential_scoped:
            return False
        return not await MCPRequestHandler._user_places_mcp_ceiling(user_api_key_auth)

    @staticmethod
    async def _apply_user_tool_ceiling(
        allowed_tools: Sequence[str] | None,
        server_id: str,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        *,
        keyless_source: bool = False,
    ) -> Sequence[str] | None:
        """Narrow a key/team tool allowlist by the internal user's own tool entitlement.

        The human's entitlement can only ever narrow: a user naming tools on ``server_id`` intersects
        (and becomes the allowlist when no lower level restricts), while a user naming none places no
        restriction. Returns ``[]`` (deny every tool on this server) when the entitlement cannot be
        resolved, because the caller's own except-handler treats a raise as allow-all for key auth.
        """
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        if keyless_source:
            return allowed_tools

        try:
            object_permissions: Final = await MCPRequestHandler._get_user_object_permission(user_api_key_auth)
        except Exception as e:  # noqa: BLE001  # an unresolved human entitlement must deny, not widen
            verbose_logger.warning("MCP user tool ceiling unresolvable, denying tools on %r: %s", server_id, e)
            return []

        if object_permissions is None:
            return allowed_tools

        user_direct_tools: Final = global_mcp_server_manager.expand_tool_permissions(
            object_permissions.mcp_tool_permissions
        ).get(server_id)
        user_toolset_tools: Final = await MCPRequestHandler._toolset_tools_for_server(
            object_permissions,
            server_id,
            requires_fresh_policy=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
        )
        user_tools: Final = MCPRequestHandler._union_tool_grants(user_direct_tools, user_toolset_tools)
        if user_tools is None:
            return allowed_tools
        if allowed_tools is None:
            return list(user_tools)
        return list(set(allowed_tools) & set(user_tools))

    @staticmethod
    async def apply_agent_caller_tool_ceiling(
        allowed_tools: Sequence[str] | None,
        server_id: str,
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> Sequence[str] | None:
        """Narrow an agent key's tools on ``server_id`` to those the invoking user and team (echoed back
        by the agent as ``x-litellm-user-id`` / ``x-litellm-team-id``) may call: the echoed team's tool
        grants when it names any on this server, then the echoed user's own tool entitlement. The tools
        axis twin of ``apply_agent_caller_ceiling``, so the headers only ever narrow. Denies every tool
        on the server when the caller's team cannot be loaded, since a caller we cannot resolve must not
        read as unrestricted."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        caller_auth: Final = agent_caller_auth(user_api_key_auth) if user_api_key_auth else None
        if caller_auth is None:
            return allowed_tools
        try:
            team_obj_perm: Final = await MCPRequestHandler._get_team_object_permission(caller_auth)
            team_toolset_tools: Final = await MCPRequestHandler._toolset_tools_for_server(
                team_obj_perm, server_id, requires_fresh_policy=caller_auth.requires_fresh_policy
            )
            team_group_tools: Final = await MCPRequestHandler._team_access_group_tools_for_server(
                caller_auth, server_id
            )
        except Exception as e:  # noqa: BLE001  # an unresolved caller team must deny, not widen
            verbose_logger.warning(
                "MCP agent caller team tool ceiling unresolvable, denying tools on %r: %s", server_id, e
            )
            return ()
        team_direct_tools: Final = (
            global_mcp_server_manager.expand_tool_permissions(team_obj_perm.mcp_tool_permissions).get(server_id)
            if team_obj_perm
            else None
        )
        team_tools: Final = MCPRequestHandler._union_tool_grants(
            team_direct_tools, team_toolset_tools, team_group_tools
        )
        team_capped: Final = (
            allowed_tools
            if team_tools is None
            else tuple(team_tools)
            if allowed_tools is None
            else tuple(frozenset(allowed_tools) & frozenset(team_tools))
        )
        return await MCPRequestHandler._apply_user_tool_ceiling(team_capped, server_id, caller_auth)

    @staticmethod
    async def _apply_end_user_tool_ceiling(
        allowed_tools: Sequence[str] | None,
        server_id: str,
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> Sequence[str] | None:
        """Narrow a key/team tool allowlist by the end user's (customer's) tool entitlement."""
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )
        from litellm.proxy.proxy_server import prisma_client

        if user_api_key_auth is None or not user_api_key_auth.end_user_id or prisma_client is None:
            return allowed_tools

        object_permissions: Final = await MCPRequestHandler._get_end_user_object_permission(
            user_api_key_auth, prisma_client
        )
        if object_permissions is None:
            return allowed_tools

        end_user_direct_tools: Final = global_mcp_server_manager.expand_tool_permissions(
            object_permissions.mcp_tool_permissions
        ).get(server_id)
        end_user_toolset_tools: Final = await MCPRequestHandler._toolset_tools_for_server(
            object_permissions,
            server_id,
            requires_fresh_policy=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
        )
        end_user_tools: Final = MCPRequestHandler._union_tool_grants(end_user_direct_tools, end_user_toolset_tools)
        if end_user_tools is None:
            return allowed_tools
        if allowed_tools is None:
            return list(end_user_tools)
        return list(set(allowed_tools) & set(end_user_tools))

    # Sentinel stored in cache when an agent has no object_permission, so we
    # don't re-query the DB on every MCP request for that agent.
    AGENT_NO_PERMISSION_SENTINEL: Final = "__agent_no_mcp_permission__"
    _AGENT_NO_PERMISSION_SENTINEL = AGENT_NO_PERMISSION_SENTINEL

    @staticmethod
    @with_service_target(AUTH_OBJECTS_TARGET)
    async def _agent_object_permission_id(agent_id: str, prisma_client: "PrismaClient") -> str | None:
        """The permission row this agent's row links to, or ``None`` when it links none.

        Caches the link (with a sentinel for "links none") so an agent without an entitlement costs
        no DB read per MCP request. A read that fails also answers ``None``: not knowing whether the
        agent is entitled is the state that existed before this level, so it places no ceiling. Only
        a link we DID resolve can make the caller deny."""
        from litellm.proxy.proxy_server import user_api_key_cache

        cache_key: Final = AuthObject.agent_object_permission(agent_id)
        try:
            cached: Final = _CACHED_VALUE.validate_python(await user_api_key_cache.async_get_cache(key=cache_key))
            if cached == MCPRequestHandler._AGENT_NO_PERMISSION_SENTINEL:
                return None
            if isinstance(cached, str) and cached:
                return cached
            agent_row: Final = await AgentsRepository(prisma_client).table.find_unique(where={"agent_id": agent_id})
            linked: Final[object] = getattr(agent_row, "object_permission_id", None) if agent_row is not None else None
            object_permission_id: Final = linked if isinstance(linked, str) and linked else None
            await user_api_key_cache.async_set_cache(
                key=cache_key,
                value=object_permission_id or MCPRequestHandler._AGENT_NO_PERMISSION_SENTINEL,
                ttl=get_management_object_ttl(user_api_key_cache),
            )
            return object_permission_id
        except Exception as e:  # noqa: BLE001  # entitlement unknown, not known-absent: no ceiling, as before this level
            verbose_logger.warning("Failed to resolve object_permission_id for agent %r: %s", agent_id, e)
            return None

    @staticmethod
    @with_service_target(AUTH_OBJECTS_TARGET)
    async def agent_object_permission_id_strict(
        agent_id: str, prisma_client: "PrismaClient", user_api_key_cache: UserApiKeyCache, *, fresh: bool
    ) -> str | None:
        """Cached agent_id -> object_permission_id lookup that propagates read errors so callers fail closed."""
        cache_key: Final = AuthObject.agent_object_permission(agent_id)
        if not fresh:
            cached: Final[object] = _CACHED_VALUE.validate_python(
                await user_api_key_cache.async_get_cache(key=cache_key)
            )
            if cached == MCPRequestHandler.AGENT_NO_PERMISSION_SENTINEL:
                return None
            if isinstance(cached, str) and cached:
                return cached
        agent_row: Final = await bounded_db_lookup(
            AgentsRepository(prisma_client, use_writer=fresh).table.find_unique(where={"agent_id": agent_id}),
            name="agent_link",
        )
        linked: Final[object] = getattr(agent_row, "object_permission_id", None) if agent_row is not None else None
        object_permission_id: Final = linked if isinstance(linked, str) and linked else None
        await user_api_key_cache.async_set_cache(
            key=cache_key,
            value=object_permission_id or MCPRequestHandler.AGENT_NO_PERMISSION_SENTINEL,
            ttl=get_management_object_ttl(user_api_key_cache),
        )
        return object_permission_id

    @staticmethod
    async def _get_agent_object_permission(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> LiteLLM_ObjectPermissionTable | None:
        """
        Get agent object_permission via the established ``get_object_permission``
        helper. Caches the ``agent_id -> object_permission_id`` mapping so we
        avoid re-reading the agent row on every request, and reuses the shared
        ``object_permission_id`` cache populated by the org / team / key paths.

        ``None`` means the agent places NO restriction: no ``agent_id``, no DB, or an agent linking
        no permission. An agent that LINKS one we cannot load raises ``UnloadableEntitlementError``,
        since a known entitlement with unknown contents must deny rather than read as unrestricted.
        """
        from litellm.proxy.proxy_server import prisma_client

        if not user_api_key_auth or not user_api_key_auth.agent_id:
            return None

        managed: Final = managed_agent_policy(user_api_key_auth)
        if managed is not None:
            permission: Final = managed.object_permission
            return LiteLLM_ObjectPermissionTable.model_validate(permission) if permission is not None else None

        if prisma_client is None:
            verbose_logger.debug("prisma_client is None")
            return None

        agent_id: Final = user_api_key_auth.agent_id
        object_permission_id: Final = await MCPRequestHandler._agent_object_permission_id(agent_id, prisma_client)
        if object_permission_id is None:
            return None

        return await MCPRequestHandler._load_named_object_permission(
            principal=f"agent {agent_id!r}",
            object_permission_id=object_permission_id,
            prisma_client=prisma_client,
            user_api_key_auth=user_api_key_auth,
        )

    @staticmethod
    async def get_allowed_mcp_servers_for_agent(
        user_api_key_auth: UserAPIKeyAuth | None = None,
        agent_object_permission: LiteLLM_ObjectPermissionTable | None = None,
    ) -> list[str]:
        """
        Get allowed MCP servers for an agent (from the agent's object_permission).

        Returns the agent's direct servers, the servers in its access groups, and the servers reached
        through its toolsets, exactly as the key, team, and org levels count theirs. If agent has no
        object_permission, returns [] (no extra restriction). An entitlement the agent LINKS but that
        cannot be read, or a declared toolset that resolves to no grants, raises
        ``UnloadableEntitlementError`` out of here so the resolver denies instead of reading the
        agent as unrestricted.

        Args:
            user_api_key_auth: User auth with agent_id
            agent_object_permission: Pre-fetched object_permission to avoid duplicate DB query.
                If None, will be fetched from DB.
        """
        if not user_api_key_auth or not user_api_key_auth.agent_id:
            return []

        obj_perm: Final = (
            agent_object_permission
            if agent_object_permission is not None
            else await MCPRequestHandler._get_agent_object_permission(user_api_key_auth)
        )
        if obj_perm is None:
            return []

        try:
            from litellm.proxy.mcp_server.mcp_server_manager import (
                global_mcp_server_manager,
            )

            expanded_direct_servers: Final = global_mcp_server_manager.expand_permission_list(
                obj_perm.mcp_servers or []
            )
            access_group_servers: Final = await MCPRequestHandler.get_mcp_servers_from_access_groups(
                obj_perm.mcp_access_groups or [],
                requires_fresh_policy=user_api_key_auth.requires_fresh_policy,
            )
            toolset_grants: Final = await MCPRequestHandler._toolset_tool_permissions(
                obj_perm, requires_fresh_policy=user_api_key_auth.requires_fresh_policy
            )
            inline_tools: Final = global_mcp_server_manager.expand_tool_permissions(obj_perm.mcp_tool_permissions)
            return list(
                MCPRequestHandler._server_grants_with_group_scope(
                    {*expanded_direct_servers, *access_group_servers, *toolset_grants, *inline_tools},
                    obj_perm,
                )
            )
        except Exception as e:
            if managed_agent_policy(user_api_key_auth) is not None or isinstance(e, UnloadableEntitlementError):
                raise
            verbose_logger.warning("Failed to get allowed MCP servers for agent: %s", e)
            return []

    @staticmethod
    async def _get_agent_access_group_server_ceiling(
        user_api_key_auth: UserAPIKeyAuth,
        resolve_ceiling: CeilingResolver = resolve_agent_access_group_ceiling,
    ) -> frozenset[str] | None:
        """
        Server IDs the agent's attached unified access groups (``LiteLLM_AgentsTable.access_group_ids``)
        allow, or None when the agent has none attached. Unlike the object_permission path above, an
        attached group set that names no servers is an empty ceiling and denies every server.
        """
        from litellm.proxy.mcp_server.mcp_server_manager import (
            global_mcp_server_manager,
        )

        ceilings: Final = await MCPRequestHandler._agent_access_group_ceilings(user_api_key_auth, resolve_ceiling)
        if not ceilings:
            return None
        expanded: Final[tuple[frozenset[str], ...]] = tuple(
            frozenset(global_mcp_server_manager.expand_permission_list(sorted(ceiling.mcp_server_ids)))
            for ceiling in ceilings
        )
        return functools.reduce(lambda acc, servers: acc & servers, expanded[1:], expanded[0])

    @staticmethod
    async def _get_agent_access_group_tool_ceiling(
        user_api_key_auth: UserAPIKeyAuth,
        server_id: str,
        resolve_ceiling: CeilingResolver = resolve_agent_access_group_ceiling,
    ) -> Sequence[str] | None:
        """Ceiling the agent's attached unified access groups place on ``server_id`` tools, the tools axis
        twin of ``_get_agent_access_group_server_ceiling``. None when the agent has no groups attached or
        no attached group bounds tools on the server. The agent's own grants are intersected with it."""
        ceilings: Final = await MCPRequestHandler._agent_access_group_ceilings(user_api_key_auth, resolve_ceiling)
        if not ceilings:
            return None
        bounds: Final = tuple(
            MCPRequestHandler._loaded_group_tools_for_server(ceiling.access_groups, ceiling.access_group_ids, server_id)
            for ceiling in ceilings
        )
        return functools.reduce(_intersect_tool_ceiling, bounds[1:], bounds[0])

    @staticmethod
    async def _agent_access_group_ceilings(
        user_api_key_auth: UserAPIKeyAuth,
        resolve_ceiling: CeilingResolver,
    ) -> tuple[AgentAccessGroupCeiling, ...]:
        """A managed agent is bounded by the groups on its admitted policy, the same source server admission
        reads, never by the registry row that policy may have superseded. Empty means no groups attached."""
        if not user_api_key_auth.agent_id:
            return ()
        managed: Final = managed_agent_policy(user_api_key_auth)
        try:
            if managed is not None:
                return await resolve_managed_agent_ceilings(managed)
            ceiling: Final = await resolve_ceiling(user_api_key_auth.agent_id)
        except Exception as e:  # noqa: BLE001  # agent groups we cannot read must deny, not widen
            raise UnloadableEntitlementError(f"agent access groups unreadable: {e}") from e
        return (ceiling,) if ceiling is not None else ()

    @staticmethod
    async def get_agent_tool_permissions_for_server(
        server_id: str,
        user_api_key_auth: UserAPIKeyAuth | None = None,
        agent_object_permission: LiteLLM_ObjectPermissionTable | None = None,
    ) -> list[str] | None:
        """
        Get allowed tool names for a server from the agent's object_permission: the union of its
        direct tool permissions and the tools its toolsets grant on that server, mirroring the key and
        team levels. Returns None if agent has no tool restrictions for this server. An entitlement the
        agent LINKS but that cannot be read, or a declared toolset that resolves to no grants, raises
        ``UnloadableEntitlementError`` out of here, which the tool resolver turns into deny-all for the
        server rather than an unrestricted tool list.

        Args:
            server_id: Server ID to check permissions for
            user_api_key_auth: User auth with agent_id
            agent_object_permission: Pre-fetched object_permission to avoid duplicate DB query.
                If None, will be fetched from DB.
        """
        if not user_api_key_auth or not user_api_key_auth.agent_id:
            return None

        obj_perm: Final = (
            agent_object_permission
            if agent_object_permission is not None
            else await MCPRequestHandler._get_agent_object_permission(user_api_key_auth)
        )

        try:
            from litellm.proxy.mcp_server.mcp_server_manager import (
                global_mcp_server_manager,
            )

            group_tools: Final = await MCPRequestHandler._get_agent_access_group_tool_ceiling(
                user_api_key_auth, server_id
            )
            if obj_perm is None:
                return _as_list(group_tools)
            direct_tools: Final = (
                global_mcp_server_manager.expand_tool_permissions(obj_perm.mcp_tool_permissions).get(server_id)
                if obj_perm.mcp_tool_permissions
                else None
            )
            toolset_tools: Final = await MCPRequestHandler._toolset_tools_for_server(
                obj_perm, server_id, requires_fresh_policy=user_api_key_auth.requires_fresh_policy
            )
            own_tools: Final = MCPRequestHandler._union_tool_grants(direct_tools, toolset_tools)
            agent_tools: Final = _intersect_tool_ceiling(own_tools, group_tools)
            return list(agent_tools) if agent_tools is not None else None
        except Exception as e:
            if managed_agent_policy(user_api_key_auth) is not None or isinstance(e, UnloadableEntitlementError):
                raise
            verbose_logger.warning("Failed to get agent tool permissions for server: %s", e)
            return None

    @staticmethod
    def _get_config_server_ids_for_access_groups(
        config_mcp_servers: Mapping[str, MCPServer], access_groups: list[str]
    ) -> set[str]:
        """
        Helper to get server_ids from config-loaded servers that match any of the given access groups.
        """
        server_ids: Final[set[str]] = set()
        for server_id, server in config_mcp_servers.items():
            if server.access_groups:
                if any(group in server.access_groups for group in access_groups):
                    server_ids.add(server_id)
        return server_ids

    @staticmethod
    async def _get_db_server_ids_for_access_groups(
        prisma_client: "PrismaClient | None",
        access_groups: list[str],
        *,
        use_writer: bool = False,
    ) -> set[str]:
        """
        Helper to get server_ids from DB servers that match any of the given access groups.
        """
        server_ids: Final[set[str]] = set()
        if access_groups and prisma_client is not None:
            try:
                mcp_servers: Final = await MCPServerRepository(prisma_client, use_writer=use_writer).table.find_many(
                    where={"mcp_access_groups": {"hasSome": access_groups}}
                )
                for server in mcp_servers:
                    server_ids.add(server.server_id)
            except Exception as e:
                if use_writer:
                    raise
                verbose_logger.debug("Error getting MCP servers from access groups: %s", e)
        return server_ids

    @staticmethod
    async def get_mcp_servers_from_access_groups(
        access_groups: list[str],
        *,
        requires_fresh_policy: bool = False,
    ) -> list[str]:
        """
        Resolve MCP access groups against the operation snapshot, or database and config outside an operation.
        ``requires_fresh_policy`` reads the writer and propagates a read fault instead of resolving to no servers.
        """
        from litellm.proxy.proxy_server import prisma_client

        try:
            # Import here to avoid circular import
            from litellm.proxy.mcp_server.mcp_server_manager import (
                global_mcp_server_manager,
            )

            snapshot: Final = global_mcp_server_manager.catalog.current()
            if snapshot is not None:
                return list(MCPRequestHandler._get_config_server_ids_for_access_groups(snapshot.servers, access_groups))

            # Use the new helper for config-loaded servers
            server_ids: Final = MCPRequestHandler._get_config_server_ids_for_access_groups(
                global_mcp_server_manager.config_mcp_servers, access_groups
            )

            # Use the new helper for DB servers
            db_server_ids = await MCPRequestHandler._get_db_server_ids_for_access_groups(
                prisma_client, access_groups, use_writer=requires_fresh_policy
            )
            server_ids.update(db_server_ids)

            return list(server_ids)
        except Exception as e:
            if requires_fresh_policy:
                raise
            verbose_logger.warning("Failed to get MCP servers from access groups: %s", e)
            return []

    _get_mcp_servers_from_access_groups = get_mcp_servers_from_access_groups

    @staticmethod
    async def get_mcp_access_groups(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> list[str]:
        """
        Get list of MCP access groups for the given user/key based on permissions
        """
        access_groups: list[str] = []
        access_groups_for_key: Final = await MCPRequestHandler._get_mcp_access_groups_for_key(user_api_key_auth)
        access_groups_for_team: Final = await MCPRequestHandler._get_mcp_access_groups_for_team(user_api_key_auth)

        #########################################################
        # If team has access groups, then key must have a subset of the team's access groups
        #########################################################
        if len(access_groups_for_team) > 0:
            for access_group in access_groups_for_key:
                if access_group in access_groups_for_team:
                    access_groups.append(access_group)
        else:
            access_groups = access_groups_for_key

        return list(set(access_groups))

    @staticmethod
    async def _get_mcp_access_groups_for_key(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> list[str]:
        from litellm.proxy.auth.auth_checks import get_object_permission
        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        if user_api_key_auth is None:
            return []

        if user_api_key_auth.object_permission_id is None:
            return []

        if prisma_client is None:
            verbose_logger.debug("prisma_client is None")
            return []

        try:
            key_object_permission: Final = await get_object_permission(
                object_permission_id=user_api_key_auth.object_permission_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=user_api_key_auth.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
            )
            if key_object_permission is None:
                return []

            return key_object_permission.mcp_access_groups or []
        except Exception as e:
            verbose_logger.warning("Failed to get MCP access groups for key: %s", e)
            return []

    @staticmethod
    async def _get_mcp_access_groups_for_team(
        user_api_key_auth: UserAPIKeyAuth | None = None,
    ) -> list[str]:
        """
        Get MCP access groups for the team
        """
        from litellm.proxy.auth.auth_checks import get_team_object
        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        if user_api_key_auth is None:
            return []

        if user_api_key_auth.team_id is None:
            return []

        if prisma_client is None:
            verbose_logger.debug("prisma_client is None")
            return []

        if user_api_key_auth.team_id == UI_TEAM_ID:
            return []

        try:
            team_obj: Final[LiteLLM_TeamTable | None] = await get_team_object(
                team_id=user_api_key_auth.team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=user_api_key_auth.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
                check_db_only=bool(user_api_key_auth and user_api_key_auth.requires_fresh_policy),
            )
            if team_obj is None:
                verbose_logger.debug("team_obj is None")
                return []

            object_permissions: Final = team_obj.object_permission
            if object_permissions is None:
                return []

            return object_permissions.mcp_access_groups or []
        except Exception as e:
            verbose_logger.warning("Failed to get MCP access groups for team: %s", e)
            return []

    @staticmethod
    def get_mcp_access_groups_from_headers(headers: Headers) -> list[str] | None:
        """
        Extract and parse the x-mcp-access-groups header as a list of strings.
        """
        mcp_access_groups_header: Final = headers.get(MCPRequestHandler.LITELLM_MCP_ACCESS_GROUPS_HEADER_NAME)
        if mcp_access_groups_header is not None:
            try:
                return [s.strip() for s in mcp_access_groups_header.split(",") if s.strip()]
            except Exception:
                return None
        return None

    @staticmethod
    def get_mcp_access_groups_from_scope(scope: Scope) -> list[str] | None:
        """
        Extract and parse the x-mcp-access-groups header from an ASGI scope.
        """
        headers: Final = MCPRequestHandler.safe_get_headers_from_scope(scope)
        return MCPRequestHandler.get_mcp_access_groups_from_headers(headers)
