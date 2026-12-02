"""The `allowed_scope` cap on a virtual key. A cap only ever removes access the key's owner, routes and models
already grant. `personal` leaves model invocation and discovery, the key's own `/key/info` and its owner's
`/user/daily/activity`."""

from collections.abc import Awaitable, Callable, Mapping
from typing import Final, Literal, TypeAlias

from fastapi import status

from litellm.proxy._types import LitellmUserRoles, ProxyErrorTypes, ProxyException
from litellm.proxy.utils import hash_token_if_needed
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

KeyScope: TypeAlias = Literal["personal"]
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
_MODEL_DISCOVERY_ROUTES: Final = frozenset({"/models", "/v1/models", "/model/info", "/v1/model/info"})
_MODEL_RETRIEVE_PREFIXES: Final = ("/models/", "/v1/models/")
_OWN_KEY_ROUTE: Final = "/key/info"
_OWN_ACTIVITY_ROUTE: Final = "/user/daily/activity"


def is_personal_model_route(route: str, method: str | None) -> bool:
    if method == "POST":
        return route in _MODEL_INVOCATION_ROUTES
    if method == "GET":
        return route in _MODEL_DISCOVERY_ROUTES or route.startswith(_MODEL_RETRIEVE_PREFIXES)
    return False


def personal_scope_denial(route: str, method: str | None, query: Mapping[str, str], key: UserAPIKeyAuth) -> str | None:
    """Why a personal key may not make this request, or None when it may."""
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


async def enforce_key_scope(
    key: UserAPIKeyAuth,
    route: str,
    method: str | None,
    query: Mapping[str, str],
    is_impersonating: bool,
    read_stored_scope: Callable[[str], Awaitable[str | None]],
) -> UserAPIKeyAuth:
    """`key` with the scope its stored row holds now, or a 403 when that scope leaves this request out.

    A model call is allowed with or without the cap, so it is answered from the cached key with no read. Every
    other request reads the scope from the database writer, because the cache may still hold the key as it was
    before the cap was set or cleared.
    """
    if key.token is None or key.is_session_token or (is_personal_model_route(route, method) and not is_impersonating):
        return key
    scope: Final = await read_stored_scope(key.token)
    current: Final = key if scope == key.allowed_scope else key.model_copy(update={"allowed_scope": scope})
    if scope is None:
        return current
    denial: Final = (
        "a personal key cannot impersonate a user"
        if is_impersonating
        else personal_scope_denial(route, method, query, current)
        if scope == PERSONAL_KEY_SCOPE
        else f"key scope {scope!r} is not served by this proxy"
    )
    if denial is None:
        return current
    raise ProxyException(
        message=denial, type=ProxyErrorTypes.auth_error, param="allowed_scope", code=status.HTTP_403_FORBIDDEN
    )


def check_allowed_scope_change(
    caller: UserAPIKeyAuth,
    is_requested: bool,
    scope: str | None,
    user_id: str | None,
    metadata: Mapping[str, object] | None,
) -> None:
    """Only an uncapped proxy admin sets or clears a key's scope, and only a user's own key can hold one."""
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
