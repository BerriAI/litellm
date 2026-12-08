import re
from collections.abc import Mapping
from itertools import product
from typing import Final

from fastapi import status
from starlette.datastructures import QueryParams

from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._types import LiteLLMRoutes, LitellmUserRoles, ProxyErrorTypes, ProxyException
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.utils import hash_token_if_needed
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

PERSONAL_KEY_SCOPE: Final = "personal"

_MODEL_CALL_MOUNTS: Final = ("", "/v1", "/engines/{model}", "/openai/deployments/{model}")
_MODEL_CALLS: Final = ("/chat/completions", "/completions", "/embeddings", "/responses")
_MODEL_INVOCATION_ROUTES: Final = (
    frozenset(LiteLLMRoutes.openai_routes.value)
    & frozenset(mount + call for mount, call in product(_MODEL_CALL_MOUNTS, _MODEL_CALLS))
) | (frozenset(LiteLLMRoutes.anthropic_routes.value) & {"/v1/messages", "/v1/messages/count_tokens"})
_MODEL_DISCOVERY_ROUTES: Final = frozenset(
    {"/models", "/v1/models", "/model/info", "/v1/model/info", "/model_group/info"}
)
_MODEL_RETRIEVE_ROUTE: Final = re.compile(r"/(?:v1/)?models/[^/]+")
_OWN_KEY_ROUTE: Final = "/key/info"
_OWN_ACTIVITY_ROUTE: Final = "/user/daily/activity"
_ADMIN_ROLES: Final = frozenset(
    {LitellmUserRoles.PROXY_ADMIN, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, LitellmUserRoles.ORG_ADMIN}
)


def is_personal_model_route(route: str, method: str | None) -> bool:
    if method == "POST":
        return RouteChecks.check_route_access(route, _MODEL_INVOCATION_ROUTES)
    if method == "GET":
        return route in _MODEL_DISCOVERY_ROUTES or _MODEL_RETRIEVE_ROUTE.fullmatch(route) is not None
    return False


def personal_scope_denial(route: str, method: str | None, query: Mapping[str, str], key: UserAPIKeyAuth) -> str | None:
    if is_personal_model_route(route, method):
        return None
    if method == "GET" and route == _OWN_KEY_ROUTE:
        requested_key: Final = query.get("key")
        if requested_key in (None, "") or hash_token_if_needed(token=requested_key) == key.token:
            return None
        return "a personal key can only read its own key info"
    if method == "GET" and route == _OWN_ACTIVITY_ROUTE:
        requested_user: Final = query.get("user_id")
        if key.user_id is not None and requested_user in (None, key.user_id):
            return None
        return "a personal key can only read its owner's daily activity"
    return f"a personal key cannot call {method or 'this method on'} {route}"


def _is_capped_to_internal_user(key: UserAPIKeyAuth, role: str | None) -> bool:
    return key.token is not None and not key.is_session_token and key.allowed_scope is not None and role in _ADMIN_ROLES


def with_scope_permissions(key: UserAPIKeyAuth) -> UserAPIKeyAuth:
    if not _is_capped_to_internal_user(key, key.user_role):
        return key
    return key.model_copy(update={"user_role": LitellmUserRoles.INTERNAL_USER})


def owner_with_scope_permissions(key: UserAPIKeyAuth, owner: LiteLLM_UserTable | None) -> LiteLLM_UserTable | None:
    if owner is None or not _is_capped_to_internal_user(key, owner.user_role):
        return owner
    return owner.model_copy(update={"user_role": LitellmUserRoles.INTERNAL_USER.value})


def key_scope_denial(
    key: UserAPIKeyAuth, route: str, method: str | None, query_string: bytes, is_impersonating: bool
) -> str | None:
    if key.token is None or key.is_session_token or key.allowed_scope is None:
        return None
    if is_impersonating:
        return "a personal key cannot impersonate a user"
    if key.allowed_scope != PERSONAL_KEY_SCOPE:
        return f"key scope {key.allowed_scope!r} is not served by this proxy"
    return personal_scope_denial(route, method, QueryParams(query_string), key)


def enforce_key_scope(
    key: UserAPIKeyAuth, route: str, method: str | None, query_string: bytes, is_impersonating: bool
) -> UserAPIKeyAuth:
    denial: Final = key_scope_denial(key, route, method, query_string, is_impersonating)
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
