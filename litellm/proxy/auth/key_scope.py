import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Final

from fastapi import status
from starlette.datastructures import QueryParams

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LitellmUserRoles, ProxyErrorTypes, ProxyException
from litellm.proxy.utils import hash_token_if_needed
from litellm.repositories.verification_token_repository import STORED_KEY_SCOPE_READ_FAILURES, StoredKeyScope
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

PERSONAL_KEY_SCOPE: Final = "personal"

_MODEL_INVOCATION_ROUTES: Final = frozenset(
    {
        "/chat/completions",
        "/v1/chat/completions",
        "/completions",
        "/v1/completions",
        "/responses",
        "/v1/responses",
        "/embeddings",
        "/v1/embeddings",
        "/v1/messages",
        "/v1/messages/count_tokens",
    }
)
_MODEL_DISCOVERY_ROUTES: Final = frozenset({"/models", "/v1/models"})
_MODEL_RETRIEVE_ROUTE: Final = re.compile(r"/(?:v1/)?models/[^/]+")
_OWN_KEY_ROUTE: Final = "/key/info"
_OWN_ACTIVITY_ROUTE: Final = "/user/daily/activity"


def is_personal_model_route(route: str, method: str | None) -> bool:
    if method == "POST":
        return route in _MODEL_INVOCATION_ROUTES
    if method == "GET":
        return route in _MODEL_DISCOVERY_ROUTES or _MODEL_RETRIEVE_ROUTE.fullmatch(route) is not None
    return False


def personal_scope_denial(route: str, method: str | None, query: Mapping[str, str], key: UserAPIKeyAuth) -> str | None:
    if is_personal_model_route(route, method):
        return None
    if method == "GET" and route == _OWN_KEY_ROUTE:
        requested_key: Final = query.get("key")
        if requested_key is None or hash_token_if_needed(token=requested_key) == key.token:
            return None
        return "a personal key can only read its own key info"
    if method == "GET" and route == _OWN_ACTIVITY_ROUTE:
        requested_user: Final = query.get("user_id")
        if key.user_id is not None and requested_user in (None, key.user_id):
            return None
        return "a personal key can only read its owner's daily activity"
    return f"a personal key cannot call {method or 'this method on'} {route}"


def _refusal(message: str, code: int) -> ProxyException:
    return ProxyException(message=message, type=ProxyErrorTypes.auth_error, param="allowed_scope", code=code)


async def _stored_scope(
    token: str, read_stored_scope: Callable[[str], Awaitable[StoredKeyScope | None]]
) -> StoredKeyScope:
    try:
        stored: Final = await read_stored_scope(token)
    except (*STORED_KEY_SCOPE_READ_FAILURES, asyncio.TimeoutError) as e:
        verbose_proxy_logger.warning("Auth: key scope could not be read, refusing the request: %s", type(e).__name__)
        # Raised with no cause and as an auth error, so allow_requests_on_db_unavailable never answers it with
        # its uncapped fallback identity.
        raise _refusal("The key's allowed_scope could not be verified.", status.HTTP_503_SERVICE_UNAVAILABLE) from None
    if stored is None:
        raise _refusal("The key's stored row was not found.", status.HTTP_403_FORBIDDEN)
    return stored


def _stored_scope_denial(
    stored: StoredKeyScope,
    key: UserAPIKeyAuth,
    route: str,
    method: str | None,
    query_string: bytes,
    is_impersonating: bool,
) -> str | None:
    if stored.allowed_scope is None:
        return None
    if is_impersonating:
        return "a personal key cannot impersonate a user"
    if stored.allowed_scope != PERSONAL_KEY_SCOPE:
        return f"key scope {stored.allowed_scope!r} is not served by this proxy"
    if stored.user_id != key.user_id:
        return "the key's owner changed, retry once the key is refreshed"
    return personal_scope_denial(route, method, QueryParams(query_string), key)


async def enforce_key_scope(
    key: UserAPIKeyAuth,
    route: str,
    method: str | None,
    query_string: bytes,
    is_impersonating: bool,
    read_stored_scope: Callable[[str], Awaitable[StoredKeyScope | None]],
) -> UserAPIKeyAuth:
    """`key` with the scope its stored row holds now, or a refusal when that scope leaves this request out.

    A personal model route is allowed with or without the cap, so it is answered from the cached key with no
    read. Every other request reads the owner and scope from the database writer, because the cache may still
    hold the key as it was before the cap was set or cleared.
    """
    if key.token is None or key.is_session_token:
        return key
    if is_personal_model_route(route, method) and not is_impersonating:
        return key
    stored: Final = await _stored_scope(key.token, read_stored_scope)
    denial: Final = _stored_scope_denial(stored, key, route, method, query_string, is_impersonating)
    if denial is not None:
        raise _refusal(denial, status.HTTP_403_FORBIDDEN)
    return (
        key
        if stored.allowed_scope == key.allowed_scope
        else key.model_copy(update={"allowed_scope": stored.allowed_scope})
    )


def check_allowed_scope_change(
    caller: UserAPIKeyAuth,
    is_requested: bool,
    scope: str | None,
    user_id: str | None,
    metadata: Mapping[str, object] | None,
) -> None:
    if is_requested and (caller.user_role != LitellmUserRoles.PROXY_ADMIN or caller.allowed_scope is not None):
        raise ProxyException(
            message="Only a proxy admin whose own key has no allowed_scope can set or clear allowed_scope.",
            type=ProxyErrorTypes.auth_error,
            param="allowed_scope",
            code=status.HTTP_403_FORBIDDEN,
        )
    if scope is None:
        return
    if not user_id or (metadata or {}).get("service_account_id") is not None:
        raise ProxyException(
            message="allowed_scope needs a key owned by a user_id. Service account keys cannot hold one.",
            type=ProxyErrorTypes.bad_request_error,
            param="allowed_scope",
            code=status.HTTP_400_BAD_REQUEST,
        )
