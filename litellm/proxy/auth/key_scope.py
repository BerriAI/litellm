import re
from collections.abc import Mapping
from typing import Final

from fastapi import status
from starlette.datastructures import QueryParams

from litellm.proxy._types import LiteLLMRoutes, LitellmUserRoles, ProxyErrorTypes, ProxyException
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.utils import hash_token_if_needed
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

PERSONAL_KEY_SCOPE: Final = "personal"

_MODEL_CALL_MOUNTS: Final = ("", "/v1", "/engines/{model}", "/openai/deployments/{model}")
_MODEL_CALLS: Final = ("/chat/completions", "/completions", "/embeddings", "/responses")
_MODEL_INVOCATION_ROUTES: Final = tuple(
    pattern
    for pattern in LiteLLMRoutes.openai_routes.value
    if any(pattern == mount + call for mount in _MODEL_CALL_MOUNTS for call in _MODEL_CALLS)
) + tuple(
    pattern
    for pattern in LiteLLMRoutes.anthropic_routes.value
    if pattern in ("/v1/messages", "/v1/messages/count_tokens")
)
_MODEL_DISCOVERY_ROUTES: Final = frozenset({"/models", "/v1/models"})
_MODEL_RETRIEVE_ROUTE: Final = re.compile(r"/(?:v1/)?models/[^/]+")
_OWN_KEY_ROUTE: Final = "/key/info"
_OWN_ACTIVITY_ROUTE: Final = "/user/daily/activity"


def is_personal_model_route(route: str, method: str | None) -> bool:
    if method == "POST":
        return any(RouteChecks._route_matches_pattern(route, pattern) for pattern in _MODEL_INVOCATION_ROUTES)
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


def enforce_key_scope(
    key: UserAPIKeyAuth, route: str, method: str | None, query_string: bytes, is_impersonating: bool
) -> UserAPIKeyAuth:
    if key.token is None or key.is_session_token or key.allowed_scope is None:
        return key
    denial: Final = (
        "a personal key cannot impersonate a user"
        if is_impersonating
        else f"key scope {key.allowed_scope!r} is not served by this proxy"
        if key.allowed_scope != PERSONAL_KEY_SCOPE
        else personal_scope_denial(route, method, QueryParams(query_string), key)
    )
    if denial is not None:
        raise ProxyException(
            message=denial,
            type=ProxyErrorTypes.auth_error,
            param="allowed_scope",
            code=status.HTTP_403_FORBIDDEN,
        )
    return key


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
