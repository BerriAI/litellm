from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from functools import partial
from typing import TYPE_CHECKING, Final, Literal, NoReturn, TypeAlias
from weakref import WeakValueDictionary

from fastapi import Request
from pydantic import TypeAdapter
from typing_extensions import assert_never

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.models.object_permission import LiteLLM_ObjectPermissionTable
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import ProxyErrorTypes, ProxyException, SpecialMCPServerNames
from litellm.proxy.auth.auth_checks import get_user_object
from litellm.proxy.auth.auth_utils import get_end_user_id_from_request_body, mark_authentication_failure
from litellm.proxy.auth.host.facts import EndUserRow
from litellm.proxy.auth.host.identity import end_user_stamps
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.v2.authentication import (
    Authenticated,
    Authentication,
    Expired,
    NotFound,
    OwnerDeactivated,
    OwnerGone,
    authenticate,
)
from litellm.proxy.auth.v2.authorization import Denied, authorize, operation_for
from litellm.proxy.auth.v2.token import key_alias
from litellm.proxy.common_utils.cache_invalidation_pubsub import publish_cache_invalidation
from litellm.proxy.common_utils.http_parsing_utils import safe_get_request_headers
from litellm.proxy.common_utils.user_api_key_cache import AUTH_OBJECTS_TARGET, get_management_object_ttl
from litellm.repositories.personal_access_token_repository import (
    PersonalAccessTokenRepository,
    PersonalAccessTokenRow,
)
from litellm.responses.mcp.tool_precheck import may_name_litellm_mcp_gateway
from litellm.types.proxy.auth.auth_checks import UserNotFoundError
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

if TYPE_CHECKING:
    from litellm.proxy.auth.host.python import PythonAuthHost
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import PrismaClient, ProxyLogging

Refusal: TypeAlias = Expired | OwnerGone | OwnerDeactivated | Denied


class _Fill:
    """Shared by the lookups reading one token from the store, and dropped once its cache key is evicted."""

    __slots__ = ("__weakref__",)


TOKEN_CACHE: Final = InMemoryCache()
_FILLS: Final[WeakValueDictionary[str, _Fill]] = WeakValueDictionary()
_ABSENT: Final = "absent"
_CACHED: Final[TypeAdapter[PersonalAccessTokenRow | Literal["absent"] | None]] = TypeAdapter(
    PersonalAccessTokenRow | Literal["absent"] | None
)
_ITEMS: Final = TypeAdapter(tuple[object, ...])


def cache_key(token_hash: str) -> str:
    return f"personal_access_token:{token_hash}"


def void_fill(evicted_key: str) -> None:
    """A lookup that began before its key was evicted, here or on another worker, may have read the row the
    eviction is about, so it must not cache what it read."""
    _ = _FILLS.pop(evicted_key, None)


@with_service_target(AUTH_OBJECTS_TARGET)
async def evict(token_hash: str) -> None:
    void_fill(cache_key(token_hash))
    TOKEN_CACHE.delete_cache(cache_key(token_hash))
    await publish_cache_invalidation(cache_key=cache_key(token_hash))


async def _token(host: "PythonAuthHost", token_hash: str) -> PersonalAccessTokenRow | None:
    key: Final = cache_key(token_hash)
    cached: Final = _CACHED.validate_python(
        TOKEN_CACHE.get_cache(key)  # pyright: ignore[reportUnknownMemberType]  # InMemoryCache.get_cache is untyped
    )
    if cached is not None:
        return cached if isinstance(cached, PersonalAccessTokenRow) else None
    fill: Final = _FILLS.setdefault(key, _Fill())
    row: Final = await PersonalAccessTokenRepository(host.prisma_client, use_writer=True).find_by_hash(token_hash)
    if _FILLS.get(key) is fill:
        TOKEN_CACHE.set_cache(  # pyright: ignore[reportUnknownMemberType]  # InMemoryCache.set_cache is untyped
            key, _ABSENT if row is None else row, ttl=get_management_object_ttl(host.user_api_key_cache)
        )
    return row


async def _owner(host: "PythonAuthHost", user_id: str) -> LiteLLM_UserTable | None:
    try:
        owner: Final = await get_user_object(
            user_id=user_id,
            prisma_client=host.prisma_client,
            user_api_key_cache=host.user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=host.parent_otel_span,
            proxy_logging_obj=host.proxy_logging_obj,
        )
    except UserNotFoundError:
        return None
    return owner


async def stored_owner(
    user_id: str,
    *,
    prisma_client: "PrismaClient | None",
    user_api_key_cache: "UserApiKeyCache",
    proxy_logging_obj: "ProxyLogging | None",
) -> LiteLLM_UserTable | None:
    try:
        owner: Final = await get_user_object(
            user_id=user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            proxy_logging_obj=proxy_logging_obj,
            check_db_only=True,
        )
    except UserNotFoundError:
        return None
    return owner


def _unauthenticated(message: str, error_type: ProxyErrorTypes) -> ProxyException:
    error: Final = ProxyException(message=message, type=error_type, param=None, code=401)
    mark_authentication_failure(error)
    return error


def raise_public(refusal: Refusal) -> NoReturn:
    match refusal:
        case Expired(expires_at=expires_at, now=now):
            raise _unauthenticated(
                "Authentication Error - Expired personal access token. "
                f"Expiry time {expires_at.isoformat()} and current time {now.isoformat()}",
                ProxyErrorTypes.expired_key,
            )
        case OwnerGone(user_id=user_id):
            raise _unauthenticated(
                f"Authentication Error, User={user_id} who owns this personal access token no longer exists.",
                ProxyErrorTypes.auth_error,
            )
        case OwnerDeactivated(user_id=user_id):
            raise _unauthenticated(
                f"Authentication Error, User={user_id} has been deactivated via SCIM. "
                "Personal access tokens owned by this user cannot be used.",
                ProxyErrorTypes.auth_error,
            )
        case Denied(reason=reason):
            raise ProxyException(message=reason, type=ProxyErrorTypes.auth_error, param=None, code=403)
        case _:
            assert_never(refusal)


def _items(value: object) -> tuple[object, ...]:
    return _ITEMS.validate_python(value) if isinstance(value, list) else ()


def _mcp_tools_in(value: object, depth: int = 0) -> Iterator[Mapping[str, object]]:
    """Every object shaped like an MCP tool, wherever the request body holds it. The gateway takes tools from more
    places than `tools`, such as Responses input items and tool namespaces, so no place is trusted to hold none."""
    fields: Final = as_str_mapping(value)
    if fields is not None and fields.get("type") == "mcp":
        yield fields
    if depth < DEFAULT_MAX_RECURSE_DEPTH:
        for nested in _items(value) if fields is None else fields.values():
            yield from _mcp_tools_in(nested, depth + 1)


def _anthropic_mcp_servers_as_tools(body: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    """The MCP tool the Responses adapter of `/v1/messages` makes of each `mcp_servers` entry."""
    for server in map(as_str_mapping, _items(body.get("mcp_servers"))):
        if server is not None:
            yield {"type": "mcp", "server_url": server.get("url")}


async def _gateway_runs_mcp_tools(body: Mapping[str, object]) -> bool:
    named: Final = (*_mcp_tools_in(body), *_anthropic_mcp_servers_as_tools(body))
    if not may_name_litellm_mcp_gateway(named):
        return False
    from litellm.responses.mcp.litellm_proxy_mcp_handler import (  # noqa: PLC0415  # the MCP package imports the auth stack
        LiteLLM_Proxy_MCP_Handler,
    )

    return any(await LiteLLM_Proxy_MCP_Handler.routes_through_gateway(named))


async def _end_user(host: "PythonAuthHost") -> EndUserRow:
    http: Final = host.call()
    named: Final = get_end_user_id_from_request_body(http.request_data, safe_get_request_headers(http.request))
    return await host.end_user(None if named is None else await host.validated_end_user_id(named))


async def _admit(authenticated: Authenticated, owner: LiteLLM_UserTable, host: "PythonAuthHost") -> None:
    """The steps the key path runs before it serves a personal key that sets no limit of its own, in its order,
    so a token is refused for its owner's per-model budget exactly when that key is."""
    key: Final = UserAPIKeyAuth(
        api_key=authenticated.token_hash, user_id=authenticated.user_id, key_alias=key_alias(authenticated.token_id)
    )
    await host.normalize_model(key)
    if await host.key_skips_budget_checks(key):
        return
    await host.key_budgets(key, owner, RouteChecks.runs_inference_checks(host.route))


def _no_gateway_mcp() -> LiteLLM_ObjectPermissionTable:
    """The MCP layer's own opt-out, which it reads from the caller before every other grant. The body check only
    sees MCP tools the request names, and the gateway also takes them from stored prompts, deployment defaults and
    guardrails, so the caller itself holds no MCP server. Every other grant on it stays unset."""
    return LiteLLM_ObjectPermissionTable(
        object_permission_id="personal-access-token", mcp_servers=[SpecialMCPServerNames.no_mcp_servers.value]
    )


async def _project(
    authenticated: Authenticated, owner: LiteLLM_UserTable, end_user: EndUserRow, host: "PythonAuthHost"
) -> UserAPIKeyAuth:
    from litellm.proxy.auth.user_api_key_auth import (  # noqa: PLC0415  # user_api_key_auth imports this module
        return_user_api_key_auth_obj,
    )

    key: Final = await return_user_api_key_auth_obj(
        user_obj=owner,
        api_key=authenticated.token_hash,
        parent_otel_span=host.parent_otel_span,
        valid_token_dict={
            "user_id": authenticated.user_id,
            "key_alias": key_alias(authenticated.token_id),
            "object_permission": _no_gateway_mcp(),
            **end_user_stamps(end_user),
        },
        route=host.route,
        start_time=host.call().start_time,
    )
    return key.model_copy(update={"user_role": LitellmUserRoles.INTERNAL_USER, "via_virtual_key": True})


async def _authentication(secret: str, host: "PythonAuthHost") -> Authentication:
    now: Final = datetime.now(timezone.utc)
    cached: Final = await authenticate(secret, tokens=partial(_token, host), owners=partial(_owner, host), now=now)
    if not isinstance(cached, OwnerGone):
        return cached
    stored: Final = partial(
        stored_owner,
        prisma_client=host.prisma_client,
        user_api_key_cache=host.user_api_key_cache,
        proxy_logging_obj=host.proxy_logging_obj,
    )
    return await authenticate(secret, tokens=partial(_token, host), owners=stored, now=now)


async def authenticate_request(secret: str, request: Request, host: "PythonAuthHost") -> UserAPIKeyAuth | None:
    if host.prisma_client is None:
        return None
    try:
        outcome: Final = await _authentication(secret, host)
    except Exception as error:  # noqa: BLE001  # a store that cannot answer is not an authentication result
        verbose_proxy_logger.warning(
            "Personal access token lookup failed, continuing on the virtual key path: %s", type(error).__name__
        )
        return None
    match outcome:
        case NotFound():
            return None
        case Authenticated():
            operation: Final = operation_for(
                request.method,
                host.route,
                request.query_params,
                gateway_mcp_tools=await _gateway_runs_mcp_tools(host.call().request_data),
            )
            decision: Final = authorize(outcome, operation)
            if isinstance(decision, Denied):
                raise_public(decision)
            owner: Final = await _owner(host, outcome.user_id)
            if owner is None:
                raise_public(OwnerGone(user_id=outcome.user_id))
            end_user: Final = await _end_user(host)
            await _admit(outcome, owner, host)
            request.state.authv2 = outcome  # rebind-ok: the request carries who authenticated to later readers
            request.state.requires_key_model_check = True  # rebind-ok: gated like a key with no models of its own
            return await _project(outcome, owner, end_user, host)
        case Expired() | OwnerGone() | OwnerDeactivated():
            raise_public(outcome)
        case _:
            assert_never(outcome)
