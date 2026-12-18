"""Where a personal access token meets the rest of the proxy. It holds the token cache, the public errors a
refusal becomes, and the `UserAPIKeyAuth` the pipeline after authentication still reads."""

from datetime import datetime, timezone
from functools import partial
from typing import TYPE_CHECKING, Final, Literal, NoReturn, TypeAlias

from fastapi import Request
from pydantic import TypeAdapter
from typing_extensions import assert_never

from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import ProxyErrorTypes, ProxyException
from litellm.proxy.auth.auth_checks import get_user_object
from litellm.proxy.auth.auth_utils import mark_authentication_failure
from litellm.proxy.auth.v2.authentication import (
    Authenticated,
    Expired,
    NotFound,
    OwnerDeactivated,
    OwnerGone,
    authenticate,
)
from litellm.proxy.auth.v2.authorization import Denied, authorize, operation_for
from litellm.proxy.common_utils.cache_invalidation_pubsub import publish_cache_invalidation
from litellm.proxy.common_utils.user_api_key_cache import AUTH_OBJECTS_TARGET, get_management_object_ttl
from litellm.repositories.personal_access_token_repository import (
    PersonalAccessTokenRepository,
    PersonalAccessTokenRow,
)
from litellm.types.proxy.auth.auth_checks import UserNotFoundError
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

if TYPE_CHECKING:
    from litellm.proxy.auth.host.python import PythonAuthHost
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import PrismaClient, ProxyLogging

Refusal: TypeAlias = Expired | OwnerGone | OwnerDeactivated | Denied

TOKEN_CACHE: Final = InMemoryCache()
_ABSENT: Final = "absent"
_CACHED: Final[TypeAdapter[PersonalAccessTokenRow | Literal["absent"] | None]] = TypeAdapter(
    PersonalAccessTokenRow | Literal["absent"] | None
)


def _cache_key(token_hash: str) -> str:
    return f"personal_access_token:{token_hash}"


@with_service_target(AUTH_OBJECTS_TARGET)
async def evict(token_hash: str) -> None:
    """Drops a token from this worker and tells every other worker to, so a revoke does not wait out the cache."""
    TOKEN_CACHE.delete_cache(_cache_key(token_hash))
    await publish_cache_invalidation(cache_key=_cache_key(token_hash))


async def _token(host: "PythonAuthHost", token_hash: str) -> PersonalAccessTokenRow | None:
    key: Final = _cache_key(token_hash)
    cached: Final = _CACHED.validate_python(
        TOKEN_CACHE.get_cache(key)  # pyright: ignore[reportUnknownMemberType]  # InMemoryCache.get_cache is untyped
    )
    if cached is not None:
        return cached if isinstance(cached, PersonalAccessTokenRow) else None
    row: Final = await PersonalAccessTokenRepository(host.prisma_client, use_writer=True).find_by_hash(token_hash)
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
    """The user's row as the database holds it now, read past the cache, so a new token is bound to a row that
    exists. None when there is no such user."""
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


async def _project(authenticated: Authenticated, owner: LiteLLM_UserTable, host: "PythonAuthHost") -> UserAPIKeyAuth:
    from litellm.proxy.auth.user_api_key_auth import (  # noqa: PLC0415  # user_api_key_auth imports this module
        return_user_api_key_auth_obj,
    )

    key: Final = await return_user_api_key_auth_obj(
        user_obj=owner,
        api_key=authenticated.token_hash,
        parent_otel_span=host.parent_otel_span,
        valid_token_dict={"user_id": authenticated.user_id, "key_alias": authenticated.name},
        route=host.route,
        start_time=host.call().start_time,
    )
    return key.model_copy(update={"user_role": LitellmUserRoles.INTERNAL_USER, "via_virtual_key": True})


async def authenticate_request(secret: str, request: Request, host: "PythonAuthHost") -> UserAPIKeyAuth | None:
    """The caller `secret` authenticates as when it is a personal access token allowed to make this request.

    None means it is not a known token, or the store could not say, and the request continues on the virtual
    key path. A known token that is refused raises the public error for the refusal.
    """
    if host.prisma_client is None:
        return None
    try:
        outcome: Final = await authenticate(
            secret, tokens=partial(_token, host), owners=partial(_owner, host), now=datetime.now(timezone.utc)
        )
    except Exception as error:  # noqa: BLE001  # a store that cannot answer is not an authentication result
        verbose_proxy_logger.warning(
            "Personal access token lookup failed, continuing on the virtual key path: %s", type(error).__name__
        )
        return None
    match outcome:
        case NotFound():
            return None
        case Authenticated():
            decision: Final = authorize(outcome, operation_for(request.method, host.route, request.query_params))
            if isinstance(decision, Denied):
                raise_public(decision)
            owner: Final = await _owner(host, outcome.user_id)
            if owner is None:
                raise_public(OwnerGone(user_id=outcome.user_id))
            request.state.authv2 = outcome  # rebind-ok: the request carries who authenticated to later readers
            request.state.requires_key_model_check = True  # rebind-ok: gated like a key with no models of its own
            return await _project(outcome, owner, host)
        case Expired() | OwnerGone() | OwnerDeactivated():
            raise_public(outcome)
        case _:
            assert_never(outcome)
