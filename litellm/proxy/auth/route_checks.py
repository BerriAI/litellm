import posixpath
import re
from collections.abc import Collection, Iterable, Mapping
from itertools import accumulate, chain, pairwise, takewhile
from typing import Final, cast
from urllib.parse import unquote

import httpx
from fastapi import HTTPException, Request, status
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.file_id_codec import is_base64_encoded_unified_file_id
from litellm.proxy._types import (
    BUILTIN_OPENAI_ROUTES,
    MODEL_LIST_ROUTES,
    UI_TEAM_ID,
    CommonProxyErrors,
    KeyManagementRoutes,
    LiteLLM_UserTable,
    LiteLLMRoutes,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.agent_endpoints.change_request_flag import change_requests_enabled
from litellm.rust_bridge._rust import (
    auth_allowed_routes_grant,
    auth_first_denied_route,
    auth_jwt_team_routes_grant,
    auth_route_matches_denied,
    auth_route_matches_prefix,
    auth_route_matches_wildcard,
)

from .auth_checks_organization import (  # noqa: F401  # legacy module exports
    _user_is_org_admin,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    user_is_org_admin,
)

# Management write routes denied to PROXY_ADMIN_VIEW_ONLY. Adding a new write
# endpoint to a management router REQUIRES adding it here too — the surrounding
# check falls through to "allow" if the route is not matched, which previously
# let view-only admins call /team/block, /team/unblock, /key/bulk_update, etc.
_PROXY_ADMIN_VIEW_ONLY_BLOCKED_ROUTES: Final = frozenset(
    [
        # user
        "/user/new",
        "/management/v1/users/bulk",
        "/user/delete",
        "/management/v1/users/bulk_delete",
        "/user/bulk_update",
        # team
        "/team/new",
        "/management/v1/teams/{team_id}/members/bulk_delete",
        "/management/v1/teams/{team_id}/members/bulk_update",
        "/team/update",
        "/team/delete",
        "/team/block",
        "/team/unblock",
        "/team/permissions_update",
        "/team/permissions_bulk_update",
        # model
        "/model/new",
        "/model/update",
        "/model/delete",
        # JWT key mapping
        "/jwt/key/mapping/new",
        "/jwt/key/mapping/update",
        "/jwt/key/mapping/delete",
        # key management — keep in sync with KeyManagementRoutes write entries
        KeyManagementRoutes.KEY_GENERATE.value,
        KeyManagementRoutes.KEY_UPDATE.value,
        KeyManagementRoutes.KEY_DELETE.value,
        KeyManagementRoutes.KEY_REGENERATE.value,
        KeyManagementRoutes.KEY_GENERATE_SERVICE_ACCOUNT.value,
        KeyManagementRoutes.KEY_BLOCK.value,
        KeyManagementRoutes.KEY_UNBLOCK.value,
        KeyManagementRoutes.KEY_BULK_UPDATE.value,
        KeyManagementRoutes.TEAM_KEY_BULK_UPDATE.value,
        KeyManagementRoutes.TEAM_KEY_BULK_GENERATE.value,
    ]
)

# Suffixes for `/key/{key_id}/...` path-parameterized write routes that the
# enum templates with `{key_id}`. The blocklist above can't match templated
# paths directly because the request route carries the resolved key id.
_PROXY_ADMIN_VIEW_ONLY_BLOCKED_KEY_SUFFIXES: Final = ("/regenerate", "/reset_spend")

_CHANGE_DECISIONS: Final = (
    "/v1/change_requests/{change_id}/decide",
    "/v1/change_requests/{change_id}/withdraw",
    "/v1/agents/{agent_id}/rollback",
)
_LLM_API_ROUTE_GROUPS: Final = frozenset(("llm_api_routes", "llm_api_routes_without_mcp"))
_EU_JEV_DECISION_ROUTE: Final = "/eu_jev/v1/systemone"
_AUTH_ENFORCED_PASS_THROUGH_ROUTE_GROUPS: Final = frozenset(("openai_routes", *_LLM_API_ROUTE_GROUPS))
_METHOD_SCOPED_ROUTE_GROUPS: Final[Mapping[str, tuple[tuple[str, str], ...]]] = {
    "skill_hub_catalog_routes": (
        ("GET", "/skill-hub/skills"),
        ("GET", "/skill-hub/skills/{name}"),
        ("GET", "/skill-hub/skills/{name}/archive"),
    ),
    "skill_hub_upload_routes": (("POST", "/skill-hub/skills/upload"),),
}
"""Groups a key's ``allowed_routes`` may name that grant a path for one HTTP method alone, so reading a
skill cannot reach the update or delete on the same path. They are kept out of ``LiteLLMRoutes``
because everything else that reads that table, the JWT route lists included, matches by path only."""

# Writes that only touch the caller's own credential row (BYOK connections and
# per-user MCP credentials). Method-scoped because the generic credential CRUD
# handlers share these paths: the route check cannot admit PATCH/DELETE on a
# name like "user_connections" without also opening the admin CRUD handlers.
_SELF_SCOPED_CREDENTIAL_ROUTES: Final = (
    ("GET", "/credentials/user_connections"),
    ("POST", "/credentials/{credential_name:path}/user_connection/claude_code"),
    ("POST", "/credentials/{credential_name:path}/user_connection/start"),
    ("POST", "/credentials/{credential_name:path}/user_connection/poll"),
    ("POST", "/credentials/{credential_name:path}/user_connection"),
    ("DELETE", "/credentials/{credential_name:path}/user_connection"),
    ("POST", "/v1/mcp/server/oauth/{server_id}/register"),
    ("POST", "/v1/mcp/server/{server_id}/oauth-user-credential"),
    ("DELETE", "/v1/mcp/server/{server_id}/oauth-user-credential"),
    ("POST", "/v1/mcp/server/{server_id}/user-credential"),
    ("DELETE", "/v1/mcp/server/{server_id}/user-credential"),
    ("POST", "/v1/mcp/server/{server_id}/user-env-vars"),
    ("DELETE", "/v1/mcp/server/{server_id}/user-env-vars"),
)


_QUEUED_INFERENCE_ROUTES: Final = frozenset({"/queue/chat/completions"})

_UNBILLED_ROUTES: Final[frozenset[str]] = frozenset(
    {
        *MODEL_LIST_ROUTES,
        "/utils/token_counter",
        "/utils/transform_request",
        "/responses/input_tokens",
        "/v1/responses/input_tokens",
        "/openai/v1/responses/input_tokens",
    }
)
_TOKEN_COUNTING_SEGMENTS: Final[frozenset[str]] = frozenset({"count_tokens", "count-tokens"})
_TOKEN_COUNTING_ACTION: Final = "countTokens"
GEMINI_V1_ACTION_ROUTE: Final = re.compile(r"^/v1/models/(.*):(?:countTokens|generateContent|streamGenerateContent)$")
_V1_ROOT: Final = "/v1/"
_GEMINI_V1_ACTION_TEMPLATES: Final = frozenset(
    template for template in LiteLLMRoutes.google_routes.value if GEMINI_V1_ACTION_ROUTE.match(template)
)


_KEY_ROUTE_GRANTS: Final = TypeAdapter(tuple[str, ...])
_PROXY_CREDENTIAL_PASS_THROUGH_ROUTES: Final = ("/watsonx", "/langfuse", "/fal_ai")
_MAX_PASS_THROUGH_PATH_DECODE_ROUNDS: Final = 16
_PASS_THROUGH_PATH_DECODE_BUDGET_CHARS: Final = 65536
_QUERY_OR_FRAGMENT: Final = re.compile(r"[?#]")
_UNGRANTABLE_ROUTE: Final = "\x00"
_PROVIDER_PASS_THROUGH_PREFIXES: Final = tuple(f"{route}/" for route in LiteLLMRoutes.mapped_pass_through_routes.value)


def _unclamped_subpath(subpath: str) -> str | None:
    relative: Final = posixpath.normpath(subpath.lstrip("/"))
    return relative if relative == ".." or relative.startswith("../") else None


def _url_path(path: str) -> str:
    try:
        return httpx.URL("/" + path.lstrip("/")).path
    except httpx.InvalidURL:
        return path


def _percent_decoding_rounds(path: str) -> tuple[str, ...]:
    """
    ``path`` and each further percent-decoding of it, up to the first round that changes nothing. A long path gets
    fewer rounds, so the decoding work any one request can cause stays bounded.
    """
    affordable_rounds: Final = min(
        _MAX_PASS_THROUGH_PATH_DECODE_ROUNDS, _PASS_THROUGH_PATH_DECODE_BUDGET_CHARS // max(len(path), 1)
    )
    decodings: Final = accumulate(range(affordable_rounds), lambda decoded, _: unquote(decoded), initial=path)
    changed: Final = takewhile(lambda pair: pair[0] != pair[1], pairwise(decodings))
    return (path, *(after for _, after in changed))


def _readings(rounds: tuple[str, ...]) -> tuple[str, ...]:
    """
    Each decoding round read whole and cut at its first ``?`` or ``#``: an upstream that decodes a path it already
    split from the query keeps a decoded ``?`` in it, while one that parses the decoded path again cuts it there.
    """
    return tuple(dict.fromkeys(chain.from_iterable((path, _QUERY_OR_FRAGMENT.split(path, 1)[0]) for path in rounds)))


def _ungrantable_while_still_encoded(rounds: tuple[str, ...]) -> tuple[str, ...]:
    """
    A route no grant covers when the path still decodes after the last round: an upstream that keeps decoding could
    resolve it anywhere, so neither a grant nor a deny entry can be judged on the forms checked.
    """
    return (_UNGRANTABLE_ROUTE,) if unquote(rounds[-1]) != rounds[-1] else ()


def _resolved_path(path: str) -> str:
    resolved: Final = posixpath.normpath(path)
    return resolved + "/" if path.endswith("/") and resolved != "/" else resolved


def _upstream_routes(route: str) -> tuple[str, ...]:
    """
    ``route`` as an upstream may serve it: as is and after each further percent-decoding, each also with its dot
    segments resolved, since the forwarder leaves an escaped ``..`` in place for the upstream to decode.
    """
    rounds: Final = _percent_decoding_rounds(route) if "%" in route else (route,)
    readings: Final = _readings(rounds)
    return (
        *readings,
        *(_resolved_path(path) for path in readings),
        *_ungrantable_while_still_encoded(rounds),
    )


def is_proxy_credential_pass_through_route(route: str) -> bool:
    return any(route == prefix or route.startswith(prefix + "/") for prefix in _PROXY_CREDENTIAL_PASS_THROUGH_ROUTES)


def _allowed_passthrough_routes(metadata: Mapping[str, object] | None) -> object:
    return (metadata or {}).get("allowed_passthrough_routes")


class RouteChecks:
    @staticmethod
    def check_route_enabled(route: str) -> None:
        try:
            from litellm_enterprise.proxy.auth.route_checks import EnterpriseRouteChecks

            EnterpriseRouteChecks.should_call_route(route=route)
        except HTTPException as e:
            raise e
        except Exception:
            pass

    @staticmethod
    def should_call_route(
        route: str,
        valid_token: UserAPIKeyAuth,
        request: Request | None = None,
    ):
        """
        Check if management route is disabled and raise exception
        """
        RouteChecks.check_route_enabled(route)
        # Check if Virtual Key is allowed to call the route - Applies to all Roles
        RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=valid_token, request=request)
        return True

    @staticmethod
    def is_virtual_key_allowed_to_call_route(
        route: str,
        valid_token: UserAPIKeyAuth,
        request: Request | None = None,
    ) -> bool:
        """
        Raises Exception if Virtual Key is not allowed to call the route
        """
        if route in LiteLLMRoutes.own_spend_log_routes.value and not RouteChecks.password_reset_required(valid_token):
            return True
        return RouteChecks.assert_key_allowed_routes_grant(route=route, valid_token=valid_token, request=request)

    @staticmethod
    def password_reset_required(valid_token: UserAPIKeyAuth) -> bool:
        return valid_token.metadata.get("password_reset_required") is True

    @staticmethod
    def is_raw_provider_fine_tuning_job_route(route: str) -> bool:
        return (
            "/fine_tuning/jobs/" in route
            and any(
                RouteChecks._route_matches_pattern(route=route, pattern=pattern)
                for pattern in ("/fine_tuning/jobs/{fine_tuning_job_id}", "/v1/fine_tuning/jobs/{fine_tuning_job_id}")
            )
            and not is_base64_encoded_unified_file_id(route.rpartition("/")[2])
        )

    @staticmethod
    def key_allowed_routes_grant(route: str, valid_token: UserAPIKeyAuth) -> bool:
        try:
            return RouteChecks.assert_key_allowed_routes_grant(route=route, valid_token=valid_token)
        except HTTPException:
            return False

    @staticmethod
    def assert_key_allowed_routes_grant(
        route: str,
        valid_token: UserAPIKeyAuth,
        request: Request | None = None,
    ) -> bool:

        # Only check if valid_token.allowed_routes is set and is a list with at least one item
        if valid_token.allowed_routes is None:
            return True
        if not isinstance(valid_token.allowed_routes, list):
            return True
        if len(valid_token.allowed_routes) == 0:
            return True

        denied_auth_enforced_pass_through_route = False
        builtin_classification_only: Final = RouteChecks._served_by_builtin_handler(request)

        route_grants: Final = RouteChecks.grants_reaching_route(route=route, allowed_routes=valid_token.allowed_routes)

        if RouteChecks._key_route_entries_cover(
            forwarded_routes=RouteChecks._routes_a_key_grant_must_cover(route=route, request=request),
            allowed_routes=route_grants,
        ):
            return True

        for allowed_route in route_grants:
            if allowed_route in _METHOD_SCOPED_ROUTE_GROUPS and RouteChecks._is_method_scoped_route(
                route, request, _METHOD_SCOPED_ROUTE_GROUPS[allowed_route]
            ):
                return True

        ## check if 'allowed_route' is a field name in LiteLLMRoutes
        if any(allowed_route in LiteLLMRoutes._member_names_ for allowed_route in valid_token.allowed_routes):
            for allowed_route in valid_token.allowed_routes:
                if allowed_route in LiteLLMRoutes._member_names_:
                    if not RouteChecks.is_raw_provider_fine_tuning_job_route(
                        route=route
                    ) and RouteChecks.check_route_access(
                        route=route,
                        allowed_routes=RouteChecks.grants_reaching_route(
                            route=route,
                            allowed_routes=BUILTIN_OPENAI_ROUTES
                            if allowed_route == "openai_routes" and builtin_classification_only
                            else LiteLLMRoutes[allowed_route].value,
                        ),
                    ):
                        if (
                            allowed_route in _AUTH_ENFORCED_PASS_THROUGH_ROUTE_GROUPS
                            and RouteChecks.is_auth_enforced_pass_through_route(
                                route=route,
                                method=RouteChecks.get_request_method(request=request),
                            )
                        ):
                            if RouteChecks.check_passthrough_route_access(route=route, user_api_key_dict=valid_token):
                                return True
                            denied_auth_enforced_pass_through_route = True
                        else:
                            return True

                    ################################################
                    #  For llm_api_routes, also check registered pass-through endpoints
                    ################################################
                    if allowed_route in _LLM_API_ROUTE_GROUPS:
                        if route == "/auto_router/session" and RouteChecks.get_request_method(request) == "GET":
                            return True

                        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
                            InitPassThroughEndpointHelpers,
                        )

                        if InitPassThroughEndpointHelpers.is_registered_pass_through_route(route=route) and (
                            not builtin_classification_only
                            or InitPassThroughEndpointHelpers.is_builtin_pass_through_route(route)
                        ):
                            if RouteChecks.is_auth_enforced_pass_through_route(
                                route=route,
                                method=RouteChecks.get_request_method(request=request),
                            ):
                                if RouteChecks.check_passthrough_route_access(
                                    route=route, user_api_key_dict=valid_token
                                ):
                                    return True
                                denied_auth_enforced_pass_through_route = True
                            else:
                                return True

                        # Method-aware carve-out: allow GET on the two
                        # read-only MCP-server discovery endpoints
                        # (`/v1/mcp/server` and `/v1/mcp/server/{server_id}`)
                        # so virtual keys with allowed_routes=["llm_api_routes"]
                        # can list/inspect MCP servers. The GET handlers in
                        # mcp_management_endpoints.py sanitize the response
                        # for restricted virtual keys (stripping url,
                        # headers, env, credentials). POST/PUT/DELETE on
                        # these paths are admin-only management writes and
                        # are intentionally not covered.
                        if allowed_route == "llm_api_routes" and RouteChecks._is_get_mcp_server_discovery_route(
                            route=route, request=request
                        ):
                            return True

                        # Agent registry CRUD moved from llm_api_routes into
                        # management_routes so DISABLE_LLM_API_ENDPOINTS stops
                        # blocking it. Keys configured with
                        # allowed_routes=["llm_api_routes"] before that split
                        # could reach these paths, so keep them reachable here;
                        # the handlers in agent_endpoints/endpoints.py still
                        # enforce proxy-admin on writes and scope reads by role.
                        if allowed_route == "llm_api_routes" and RouteChecks.check_route_access(
                            route=route,
                            allowed_routes=LiteLLMRoutes.agent_management_routes.value,
                        ):
                            return True

        if denied_auth_enforced_pass_through_route:
            raise RouteChecks._auth_pass_through_denied_exception(route=route)

        if RouteChecks.password_reset_required(valid_token):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "This account's password must be changed before the session can be used: "
                    "it was either found in a known data breach or set by an admin. "
                    "Change it via POST /user/password/change (UI: /ui/change-password), then log in again."
                ),
            )

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            headers={"x-litellm-error-code": "key_route_not_allowed"},
            detail=f"Virtual key is not allowed to call this route. Only allowed to call routes: {valid_token.allowed_routes}. Tried to call route: {route}",
        )

    @staticmethod
    def _routes_a_key_grant_must_cover(route: str, request: Request | None) -> tuple[str, ...]:
        """
        A pass-through may forward ``route`` upstream in any decoded or resolved form, so a key's own route entries
        must cover each of them as well as the route as sent, which is all they matched before. Any other route is
        served as it arrived, so its own form is the only one.
        """
        if route.startswith(_PROVIDER_PASS_THROUGH_PREFIXES) or RouteChecks._served_by_configured_pass_through(
            route=route, request=request
        ):
            return tuple(dict.fromkeys((*_upstream_routes(route), *RouteChecks.forwarded_pass_through_routes(route))))
        return (route,)

    @staticmethod
    def _served_by_configured_pass_through(route: str, request: Request | None) -> bool:
        if request is not None and hasattr(request, "scope") and "endpoint" in request.scope:
            return RouteChecks._dispatched_to_configured_pass_through(request)
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (  # noqa: PLC0415  # pass-through endpoints import this module
            InitPassThroughEndpointHelpers,
        )

        return InitPassThroughEndpointHelpers.is_registered_pass_through_route(route=route)

    @staticmethod
    def _key_route_entries_cover(forwarded_routes: Iterable[str], allowed_routes: Collection[str]) -> bool:
        """Every route the request may reach falls under one of the key's own route entries."""
        return all(
            any(
                RouteChecks._route_matches_allowed_route(route=forwarded, allowed_route=allowed_route)
                or RouteChecks.route_matches_wildcard_pattern(route=forwarded, pattern=allowed_route)
                for allowed_route in allowed_routes
            )
            for forwarded in forwarded_routes
        )

    @staticmethod
    def _mask_user_id(user_id: str) -> str:
        """
        Mask user_id to prevent leaking sensitive information in error messages

        Args:
            user_id (str): The user_id to mask

        Returns:
            str: Masked user_id showing only first 2 and last 2 characters
        """
        from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker

        if not user_id or len(user_id) <= 4:
            return "***"

        # Use SensitiveDataMasker with custom configuration for user_id
        masker: Final = SensitiveDataMasker(visible_prefix=6, visible_suffix=2, mask_char="*")

        return masker.mask_value(user_id)

    @staticmethod
    def _raise_admin_only_route_exception(
        user_obj: LiteLLM_UserTable | None,
        route: str,
    ) -> None:
        """
        Raise exception for routes that require proxy admin access

        Args:
            user_obj (Optional[LiteLLM_UserTable]): The user object
            route (str): The route being accessed

        Raises:
            ProxyException: 401 with user role and masked user_id information
        """
        user_role = "unknown"
        user_id = "unknown"
        if user_obj is not None:
            user_role = user_obj.user_role or "unknown"
            user_id = user_obj.user_id or "unknown"

        masked_user_id: Final = RouteChecks._mask_user_id(user_id)
        raise ProxyException(
            message=(
                "Authentication Error, Only proxy admin can be used to generate, delete, update info for new "
                f"keys/users/teams. Route={route}. Your role={user_role}. Your user_id={masked_user_id}"
            ),
            type=ProxyErrorTypes.auth_error,
            param=None,
            code=status.HTTP_401_UNAUTHORIZED,
        )

    @staticmethod
    def non_proxy_admin_allowed_routes_check(
        user_obj: LiteLLM_UserTable | None,
        _user_role: LitellmUserRoles | None,
        route: str,
        request: Request,
        valid_token: UserAPIKeyAuth,
        request_data: Mapping[str, object],
    ):
        """
        Checks if Non Proxy Admin User is allowed to access the route
        """

        # Check user has defined custom admin routes
        RouteChecks.custom_admin_only_route_check(
            route=route,
        )
        if _user_role == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value:
            RouteChecks._hide_change_decision(route)

        if RouteChecks.is_auth_enforced_pass_through_route(
            route=route,
            method=RouteChecks.get_request_method(request=request),
        ):
            RouteChecks._require_auth_pass_through_access(
                route=route,
                valid_token=valid_token,
                jwt_team_allowed_routes=RouteChecks._jwt_team_allowed_routes(valid_token=valid_token),
            )
        elif RouteChecks._served_by_pass_through_without_auth_opt_out(route=route, request=request):
            RouteChecks._configured_pass_through_access_check(
                user_obj=user_obj,
                _user_role=_user_role,
                route=route,
                request=request,
                valid_token=valid_token,
                request_data=request_data,
            )
        elif RouteChecks.serves_llm_api_route(route=route, request=request):
            pass
        elif RouteChecks.is_info_route(route=route):
            # check if user allowed to call an info route
            if route == "/key/info":
                # handled by function itself
                pass
            elif route == "/user/info":
                # check if user can access this route
                query_params: Final = request.query_params
                user_id: Final = query_params.get("user_id")
                verbose_proxy_logger.debug("user_id: %s & valid_token.user_id: %s", user_id, valid_token.user_id)
                if (
                    user_id
                    and user_id != valid_token.user_id
                    and _user_role != LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value
                ):
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail=f"key not allowed to access this user's info. user_id={user_id}, key's user_id={valid_token.user_id}",
                    )
            elif route == "/v2/user/info":
                # handled by the endpoint itself (full RBAC in handler)
                pass
            elif route == "/model/info":
                # /model/info just shows models user has access to
                pass
            elif route == "/team/info":
                pass  # handled by function itself
        elif (
            route in LiteLLMRoutes.global_spend_tracking_routes.value
            and getattr(valid_token, "permissions", None) is not None
            and "get_spend_routes" in getattr(valid_token, "permissions", [])
        ):
            pass
        elif route == "/lens" or route.startswith("/lens/"):
            pass  # Lens authorizes the delegated role, including its POST-based read endpoints.
        elif _user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value:
            RouteChecks._check_proxy_admin_viewer_access(
                route=route,
                _user_role=_user_role,
                request_data=request_data,
                request=request,
            )
        elif (
            _user_role == LitellmUserRoles.INTERNAL_USER.value
            and (
                RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.internal_user_routes.value)
                or RouteChecks.is_self_scoped_credential_route(route=route, request=request)
            )
            or user_is_org_admin(request_data=request_data, user_object=user_obj)
            and RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.org_admin_allowed_routes.value)
            or _user_role == LitellmUserRoles.INTERNAL_USER_VIEW_ONLY.value
            and RouteChecks.check_route_access(
                route=route,
                allowed_routes=LiteLLMRoutes.internal_user_view_only_routes.value,
            )
            or RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.self_managed_routes.value)
        ):
            pass
        elif route.startswith("/v1/mcp/") or route.startswith("/mcp-rest/"):
            pass  # authN/authZ handled by api itself
        elif RouteChecks.check_passthrough_route_access(route=route, user_api_key_dict=valid_token) or (
            valid_token.is_team_service_account
            and RouteChecks.check_route_access(
                route=route, allowed_routes=LiteLLMRoutes.team_service_account_key_routes.value
            )
        ):
            pass
        elif valid_token.allowed_routes:
            if not RouteChecks._key_allowed_routes_reach(route=route, valid_token=valid_token):
                RouteChecks._raise_admin_only_route_exception(user_obj=user_obj, route=route)
        elif litellm.beta_memory_features_enabled and valid_token.user_id and re.match(r"^/v1/memory(?:/|$)", route):
            request.state.scoped_memory_only = True  # rebind-ok: request-local grant for scoped handlers
        else:
            RouteChecks._raise_admin_only_route_exception(user_obj=user_obj, route=route)

    @staticmethod
    def custom_admin_only_route_check(route: str):
        from litellm.proxy.proxy_server import general_settings, premium_user

        if "admin_only_routes" in general_settings:
            if premium_user is not True:
                verbose_proxy_logger.error(
                    "Trying to use 'admin_only_routes' this is an Enterprise only feature. %s",
                    CommonProxyErrors.not_premium_user.value,
                )
                return
            if route in general_settings["admin_only_routes"]:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"user not allowed to access this route. Route={route} is an admin only route",
                )

    @staticmethod
    def is_allowed_on_proxy(route: str) -> bool:
        from litellm.proxy.proxy_server import general_settings, premium_user

        if "allowed_routes" not in general_settings:
            return True
        if premium_user is not True:
            verbose_proxy_logger.error(
                "Trying to set allowed_routes. This is an Enterprise feature. %s",
                CommonProxyErrors.not_premium_user.value,
            )
        return route in general_settings["allowed_routes"]

    @staticmethod
    def is_unbilled_route(route: str) -> bool:
        segment: Final = route.rsplit("/", 1)[-1]
        return (
            route in _UNBILLED_ROUTES
            or segment.partition(":")[0] in _TOKEN_COUNTING_SEGMENTS
            or segment.endswith(f":{_TOKEN_COUNTING_ACTION}")
        )

    @staticmethod
    def runs_inference_checks(route: str) -> bool:
        return route in _QUEUED_INFERENCE_ROUTES or RouteChecks.is_llm_api_route(route=route)

    @staticmethod
    def is_llm_api_route(route: str) -> bool:
        """
        Helper to checks if provided route is an OpenAI route


        Returns:
            - True: if route is an OpenAI route
            - False: if route is not an OpenAI route
        """
        return RouteChecks._is_llm_api_route_among(route, LiteLLMRoutes.openai_routes.value)

    @staticmethod
    def serves_llm_api_route(route: str, request: Request | None) -> bool:
        """Pass-through entries add their paths to the OpenAI routes, which a request a built-in handler serves
        must not use: that route keeps its built-in classification."""
        if RouteChecks._served_by_builtin_handler(request):
            return RouteChecks._is_llm_api_route_among(route, BUILTIN_OPENAI_ROUTES)
        return RouteChecks.is_llm_api_route(route=route)

    @staticmethod
    def _served_by_builtin_handler(request: Request | None) -> bool:
        scope: Final[object] = getattr(request, "scope", None)
        if not isinstance(scope, dict):
            return False
        return "endpoint" in scope and not RouteChecks._dispatched_to_configured_pass_through(request)

    @staticmethod
    def _dispatched_to_configured_pass_through(request: Request | None) -> bool:
        from .auth_utils import request_dispatched_to_pass_through_endpoint  # noqa: PLC0415  # import cycle

        return request_dispatched_to_pass_through_endpoint(request)

    @staticmethod
    def _is_llm_api_route_among(route: str, openai_routes: Collection[str]) -> bool:
        # Ensure route is a string before performing checks
        if not isinstance(route, str):
            return False

        if RouteChecks.is_raw_provider_fine_tuning_job_route(route=route):
            return False

        if route in openai_routes:
            return True

        if route in LiteLLMRoutes.anthropic_routes.value:
            return True

        if route in LiteLLMRoutes.google_routes.value:
            return True

        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.mcp_inference_routes.value):
            return True

        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.agent_inference_routes.value):
            return True

        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.litellm_native_routes.value):
            return True

        # fuzzy match routes like "/v1/threads/thread_49EIN5QF32s4mH20M7GFKdlZ"
        # Check for routes with placeholders or wildcard patterns
        for openai_route in openai_routes:
            # Replace placeholders with regex pattern
            # placeholders are written as "/threads/{thread_id}"
            if "{" in openai_route:
                if RouteChecks._route_matches_pattern(route=route, pattern=openai_route):
                    return True
            # Check for wildcard patterns like "/containers/*"
            if RouteChecks.is_wildcard_pattern(pattern=openai_route):
                if RouteChecks.route_matches_wildcard_pattern(route=route, pattern=openai_route):
                    return True

        # Check for Google routes with placeholders like "/v1beta/models/{model_name}:generateContent"
        for google_route in LiteLLMRoutes.google_routes.value:
            if "{" in google_route:
                if RouteChecks._route_matches_pattern(route=route, pattern=google_route):
                    return True

        # Check for Anthropic routes with placeholders
        for anthropic_route in LiteLLMRoutes.anthropic_routes.value:
            if "{" in anthropic_route:
                if RouteChecks._route_matches_pattern(route=route, pattern=anthropic_route):
                    return True

        if RouteChecks._is_azure_openai_route(route=route):
            return True

        for _llm_passthrough_route in LiteLLMRoutes.mapped_pass_through_routes.value:
            if route == _llm_passthrough_route or route.startswith(_llm_passthrough_route + "/"):
                return True
        return RouteChecks.is_builtin_eu_jev_decision_route(route=route)

    @staticmethod
    def _serves_builtin_llm_api_route(route: str, request: Request | None) -> bool:
        return not RouteChecks._dispatched_to_configured_pass_through(request) and RouteChecks.serves_llm_api_route(
            route=route, request=request
        )

    @staticmethod
    def _key_allowed_routes_reach(route: str, valid_token: UserAPIKeyAuth) -> bool:
        return any(
            RouteChecks._route_matches_allowed_route(route=route, allowed_route=allowed_route)
            or RouteChecks.route_matches_wildcard_pattern(route=route, pattern=allowed_route)
            for allowed_route in _KEY_ROUTE_GRANTS.validate_python(valid_token.allowed_routes or ())
        )

    @staticmethod
    def _configured_pass_through_access_check(
        user_obj: LiteLLM_UserTable | None,
        _user_role: LitellmUserRoles | None,
        route: str,
        request: Request,
        valid_token: UserAPIKeyAuth,
        request_data: Mapping[str, object],
    ) -> None:
        RouteChecks._raise_if_passthrough_route_denied(route=route, valid_token=valid_token)
        if RouteChecks._granted_configured_pass_through(route=route, valid_token=valid_token):
            return
        if _user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value:
            RouteChecks._check_proxy_admin_viewer_access(
                route=route, _user_role=_user_role, request_data=request_data, request=request
            )
            return
        RouteChecks._raise_admin_only_route_exception(user_obj=user_obj, route=route)

    @staticmethod
    def _granted_configured_pass_through(route: str, valid_token: UserAPIKeyAuth) -> bool:
        forwarded: Final = RouteChecks.forwarded_pass_through_routes(route)
        return (
            RouteChecks.check_passthrough_route_access(route=route, user_api_key_dict=valid_token)
            or RouteChecks.jwt_team_routes_grant_pass_through(
                route=route, team_allowed_routes=RouteChecks._jwt_team_allowed_routes(valid_token=valid_token)
            )
            or bool(forwarded)
            and all(RouteChecks._key_allowed_routes_reach(route=path, valid_token=valid_token) for path in forwarded)
        )

    @staticmethod
    def _served_by_pass_through_without_auth_opt_out(route: str, request: Request) -> bool:
        if not RouteChecks._dispatched_to_configured_pass_through(request):
            return False
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (  # noqa: PLC0415  # pass_through_endpoints imports the auth stack
            InitPassThroughEndpointHelpers,
        )

        forwarding: Final = InitPassThroughEndpointHelpers.get_registered_pass_through_route(
            route=route, method=RouteChecks.get_request_method(request=request)
        )
        return forwarding is None or forwarding.get("auth_opt_out") is not True

    @staticmethod
    def is_builtin_eu_jev_decision_route(route: str) -> bool:
        if route.rstrip("/") != _EU_JEV_DECISION_ROUTE:
            return False
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (  # noqa: PLC0415  # pass_through_endpoints imports the auth stack
            InitPassThroughEndpointHelpers,
        )

        return not InitPassThroughEndpointHelpers.has_configured_route_ignoring_trailing_slash(
            route=_EU_JEV_DECISION_ROUTE
        )

    @staticmethod
    def _is_get_mcp_server_discovery_route(route: str, request: Request | None) -> bool:
        """
        Returns True if `request` is a GET against one of the read-only
        MCP-server discovery paths:

        - GET `/v1/mcp/discover`             (curated MCP catalog)
        - GET `/v1/mcp/server`               (list)
        - GET `/v1/mcp/server/{server_id}`   (single server, single segment)

        Multi-segment paths (`/v1/mcp/server/{id}/approve`, etc.) and any
        non-GET method return False, so admin-only management writes on the
        same path prefix are not reachable through this carve-out.
        """
        if request is None or request.method.upper() != "GET":
            return False
        if route in ("/v1/mcp/discover", "/v1/mcp/server"):
            return True
        prefix: Final = "/v1/mcp/server/"
        if not route.startswith(prefix):
            return False
        remainder: Final = route[len(prefix) :]
        return bool(remainder) and "/" not in remainder

    @staticmethod
    def is_management_route(route: str) -> bool:
        """
        Check if route is a management route
        """
        return RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.management_routes.value)

    @staticmethod
    def is_info_route(route: str) -> bool:
        """
        Check if route is an info route
        """
        return route in LiteLLMRoutes.info_routes.value

    @staticmethod
    def is_dashboard_session_info_route(route: str, team_id: str | None) -> bool:
        """
        Check if an Admin UI session key is calling an info route the dashboard polls in the background
        """
        return team_id == UI_TEAM_ID and RouteChecks.is_info_route(route)

    @staticmethod
    def _is_azure_openai_route(route: str) -> bool:
        """
        Check if route is a route from AzureOpenAI SDK client

        eg.
        route='/openai/deployments/vertex_ai/gemini-1.5-flash/chat/completions'
        """
        # Ensure route is a string before attempting regex matching
        if not isinstance(route, str):
            return False
        # Add support for deployment and engine model paths
        deployment_pattern: Final = r"^/openai/deployments/[^/]+/[^/]+/chat/completions$"
        engine_pattern: Final = r"^/engines/[^/]+/chat/completions$"

        if re.match(deployment_pattern, route) or re.match(engine_pattern, route):
            return True
        return False

    @staticmethod
    def _route_matches_pattern(route: str, pattern: str) -> bool:
        """
        Check if route matches the pattern placed in proxy/_types.py

        Example:
        - pattern: "/threads/{thread_id}"
        - route: "/threads/thread_49EIN5QF32s4mH20M7GFKdlZ"
        - returns: True


        - pattern: "/key/{token_id}/regenerate"
        - route: "/key/regenerate/82akk800000000jjsk"
        - returns: False, pattern is "/key/{token_id}/regenerate"
        """
        # Ensure route is a string before attempting regex matching
        if not isinstance(route, str):
            return False

        def _placeholder_to_regex(match: re.Match[str]) -> str:
            placeholder: Final = match.group(0).strip("{}")
            if not placeholder.endswith(":path"):
                return r"[^/]+"
            # A ":path" placeholder takes whatever the router's own path
            # converter takes, slashes and colons alike, so an id spelled with
            # either (or both) still matches the template it was mounted under.
            #
            # Before a ":" literal of the template's own (the Google routes end
            # in ":generateContent" and friends) the value may also be empty,
            # since those routes then take the model from the body. The "$"
            # anchor below keeps that suffix from matching a different verb.
            #
            # "[\s\S]" rather than ".", because "." stops at a newline and the
            # path converter does not: a %0A anywhere in the value would leave
            # the route unmatched here while still reaching the handler, which
            # turns this gate into a bypass for the lists built on it.
            return r"[\s\S]*" if ":" in match.string[match.end() :] else r"[\s\S]+"

        pattern = re.sub(r"\{[^}]+\}", _placeholder_to_regex, pattern)
        # Anchor the pattern to match the entire string
        pattern = f"^{pattern}$"
        if re.match(pattern, route):
            return True
        return False

    @staticmethod
    def is_wildcard_pattern(pattern: str) -> bool:
        """
        Check if pattern is a wildcard pattern
        """
        return pattern.endswith("*")

    _is_wildcard_pattern = is_wildcard_pattern

    @staticmethod
    def route_matches_wildcard_pattern(route: str, pattern: str) -> bool:
        """A trailing `*` matches by prefix, anything else exactly."""
        return auth_route_matches_wildcard(route, pattern)

    @staticmethod
    def grants_reaching_route(route: str, allowed_routes: Collection[str]) -> Collection[str]:
        if GEMINI_V1_ACTION_ROUTE.match(route) is None:
            return allowed_routes
        return tuple(
            allowed_route
            for allowed_route in allowed_routes
            if allowed_route == route
            or allowed_route in _GEMINI_V1_ACTION_TEMPLATES
            or allowed_route.rstrip("*") == _V1_ROOT
            or not allowed_route.startswith(_V1_ROOT)
        )

    @staticmethod
    def _route_matches_allowed_route(route: str, allowed_route: str) -> bool:
        """The route itself or anything under it, never a sibling that only shares the prefix."""
        return auth_route_matches_prefix(route, allowed_route)

    @staticmethod
    def check_route_access(route: str, allowed_routes: Collection[str]) -> bool:
        """
        Check if a route has access by checking both exact matches and patterns

        Args:
            route (str): The route to check
            allowed_routes (Sequence): Allowed routes/patterns

        Returns:
            bool: True if route is allowed, False otherwise
        """
        #########################################################
        # exact match route is in allowed_routes
        #########################################################
        if route in allowed_routes:
            return True

        #########################################################
        # wildcard match route is in allowed_routes
        # e.g calling /anthropic/v1/messages is allowed if allowed_routes has /anthropic/*
        #########################################################
        if any(
            RouteChecks.route_matches_wildcard_pattern(route=route, pattern=allowed_route)
            for allowed_route in allowed_routes
            if RouteChecks.is_wildcard_pattern(pattern=allowed_route)
        ):
            return True

        #########################################################
        # pattern match route is in allowed_routes
        # pattern: "/threads/{thread_id}"
        # route: "/threads/thread_49EIN5QF32s4mH20M7GFKdlZ"
        # returns: True
        #########################################################
        if any(  # Check pattern match
            RouteChecks._route_matches_pattern(route=route, pattern=allowed_route) for allowed_route in allowed_routes
        ):
            return True

        return False

    @staticmethod
    def get_request_method(request: Request | None) -> str | None:
        if request is None:
            return None

        try:
            method: Final = cast(  # cast-ok: request.method is str at runtime; tests hand a MagicMock
                object, request.method
            )
        except (AttributeError, KeyError):
            return None
        if not isinstance(method, str):
            return None

        return method.upper()

    _get_request_method = get_request_method

    @staticmethod
    def is_self_scoped_credential_route(route: str, request: Request | None) -> bool:
        return RouteChecks._is_method_scoped_route(route, request, _SELF_SCOPED_CREDENTIAL_ROUTES)

    @staticmethod
    def _is_method_scoped_route(route: str, request: Request | None, scoped_routes: Iterable[tuple[str, str]]) -> bool:
        method: Final = RouteChecks.get_request_method(request)
        return any(
            method == expected_method and RouteChecks.check_route_access(route=route, allowed_routes=(pattern,))
            for expected_method, pattern in scoped_routes
        )

    @staticmethod
    def is_auth_enforced_pass_through_route(route: str, method: str | None = None) -> bool:
        """
        True for config/DB pass-through endpoints registered with auth=true.

        These routes are injected into ``openai_routes`` for spend/budget hooks but
        must not inherit blanket ``openai_routes`` RBAC; access is gated by
        ``allowed_passthrough_routes`` on the key or team.
        """
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
            InitPassThroughEndpointHelpers,
        )

        if is_proxy_credential_pass_through_route(route):
            return True
        served: Final = list(InitPassThroughEndpointHelpers.registered_pass_through_routes(route=route, method=method))
        checked: Final = (
            served
            if served or method is None or method.upper() != "HEAD"
            else list(InitPassThroughEndpointHelpers.registered_pass_through_routes(route=route, method="GET"))
        )
        return any(route_info.get("auth") is True for route_info in checked)

    @staticmethod
    def _auth_pass_through_denied_exception(route: str) -> HTTPException:
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Key/team not allowed to access passthrough route {route}. "
                "Configure `allowed_passthrough_routes` on the team or key."
            ),
        )

    @staticmethod
    def _route_matches_denied_route(route: str, denied_route: str) -> bool:
        """A `/` entry denies every route, since every route sits under the root."""
        return auth_route_matches_denied(route, denied_route)

    @staticmethod
    def forwarded_pass_through_routes(route: str) -> tuple[str, ...]:
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (  # noqa: PLC0415  # pass-through endpoints import this module
            InitPassThroughEndpointHelpers,
        )

        return tuple(
            dict.fromkeys(
                chain.from_iterable(
                    RouteChecks._proxy_credential_forwarded_routes(forwarded)
                    if is_proxy_credential_pass_through_route(forwarded)
                    else _upstream_routes(forwarded)
                    for forwarded in InitPassThroughEndpointHelpers.forwarded_routes(route)
                )
            )
        )

    @staticmethod
    def _proxy_credential_forwarded_routes(route: str) -> tuple[str, ...]:
        """
        ``route`` as a proxy-credential pass-through forwards it, percent-decoded then resolved, plus every
        further decoding of it, since the upstream may decode an escape the forwarder left in place.
        """
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (  # noqa: PLC0415  # pass-through endpoints import this module
            HttpPassThroughEndpointHelpers,
        )

        prefix: Final = next(
            (prefix for prefix in _PROXY_CREDENTIAL_PASS_THROUGH_ROUTES if route.startswith(prefix + "/")), None
        )
        if prefix is None:
            return (route,)
        rounds: Final = _percent_decoding_rounds(_url_path(route[len(prefix) :]))
        readings: Final = _readings(rounds)
        resolved: Final = tuple(
            f"{prefix}/{HttpPassThroughEndpointHelpers.resolve_subpath(subpath)}" for subpath in readings
        )
        unclamped: Final = (_unclamped_subpath(subpath) for subpath in readings)
        return (
            *resolved,
            *(f"{prefix}/{subpath}" for subpath in unclamped if subpath is not None),
            *_ungrantable_while_still_encoded(rounds),
        )

    @staticmethod
    def matching_denied_passthrough_route(
        route: str, metadata_sources: Iterable[Mapping[str, object] | None]
    ) -> str | None:
        """
        First ``denied_passthrough_routes`` entry across ``metadata_sources`` that matches ``route``.
        Unlike the allowlist (key list, else team list), every source's deny list applies.
        """
        denied_sources: Final = [(metadata or {}).get("denied_passthrough_routes") for metadata in metadata_sources]
        if not any(denied_sources):
            return None
        return auth_first_denied_route(list(RouteChecks.forwarded_pass_through_routes(route)), denied_sources)

    @staticmethod
    def passthrough_route_denied_exception(route: str, denied_route: str) -> HTTPException:
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Key/team denied access to passthrough route {route}. "
                f"Matched `{denied_route}` in `denied_passthrough_routes`."
            ),
        )

    @staticmethod
    def _raise_if_passthrough_route_denied(route: str, valid_token: UserAPIKeyAuth) -> None:
        denied_route: Final = RouteChecks.matching_denied_passthrough_route(
            route=route,
            metadata_sources=(valid_token.metadata, valid_token.team_metadata),
        )
        if denied_route is not None:
            raise RouteChecks.passthrough_route_denied_exception(route=route, denied_route=denied_route)

    @staticmethod
    def jwt_team_routes_grant_pass_through(route: str, team_allowed_routes: Collection[str]) -> bool:
        """
        Explicit paths and trailing-wildcard prefixes grant auth=true pass-through. Blanket grants never do:
        a named route group like ``openai_routes`` is only ever compared as a path, and an entry that names
        no path segment (``*``, ``/*``) is skipped.
        """
        return all(
            auth_jwt_team_routes_grant(forwarded, team_allowed_routes)
            for forwarded in RouteChecks.forwarded_pass_through_routes(route)
        )

    @staticmethod
    def _jwt_team_allowed_routes(valid_token: UserAPIKeyAuth) -> Collection[str]:
        """``team_allowed_routes`` for team tokens built by JWT auth; JWT-mapped virtual keys stay key-scoped."""
        if valid_token.jwt_claims is None or valid_token.token is not None or valid_token.team_id is None:
            return ()

        from litellm.proxy.proxy_server import litellm_jwtauth

        return litellm_jwtauth.team_allowed_routes

    @staticmethod
    def _require_auth_pass_through_access(
        route: str,
        valid_token: UserAPIKeyAuth,
        jwt_team_allowed_routes: Collection[str] = (),
    ) -> None:
        """
        Require an explicit grant for auth=true pass-through: ``allowed_passthrough_routes`` on the
        key or team, or an explicit JWT ``team_allowed_routes`` entry. A key or team
        ``denied_passthrough_routes`` match blocks the route even when one of those grants it.
        """
        RouteChecks._raise_if_passthrough_route_denied(route=route, valid_token=valid_token)
        if RouteChecks.check_passthrough_route_access(route=route, user_api_key_dict=valid_token):
            return
        if RouteChecks.jwt_team_routes_grant_pass_through(route=route, team_allowed_routes=jwt_team_allowed_routes):
            return
        raise RouteChecks._auth_pass_through_denied_exception(route=route)

    @staticmethod
    def check_passthrough_route_access(route: str, user_api_key_dict: UserAPIKeyAuth) -> bool:
        """
        The key's ``allowed_passthrough_routes`` when it lists any, otherwise the team's, matched by prefix
        against every route the request is forwarded as.
        """
        key: Final = _allowed_passthrough_routes(user_api_key_dict.metadata)
        team: Final = _allowed_passthrough_routes(user_api_key_dict.team_metadata)
        return all(
            auth_allowed_routes_grant(forwarded, key=key, team=team)
            for forwarded in RouteChecks.forwarded_pass_through_routes(route)
        )

    @staticmethod
    def is_assistants_api_request(request: Request) -> bool:
        """
        Returns True if `thread` or `assistant` is in the request path

        Args:
            request (Request): The request object

        Returns:
            bool: True if `thread` or `assistant` is in the request path, False otherwise
        """
        # Inline import — auth_utils participates in a proxy import cycle.
        from .auth_utils import get_request_route  # noqa: PLC0415

        route: Final = get_request_route(request)
        if "thread" in route or "assistant" in route:
            return True
        return False

    _is_assistants_api_request = is_assistants_api_request

    @staticmethod
    def is_generate_content_route(route: str) -> bool:
        """
        Returns True if this is a google generateContent or streamGenerateContent route

        These routes from google allow passing key=api_key in the query params
        """
        if "generateContent" in route:
            return True
        if "streamGenerateContent" in route:
            return True
        return False

    # HTTP methods that are intrinsically read-only and therefore safe to
    # default-allow for PROXY_ADMIN_VIEW_ONLY. Anything else (POST/PUT/PATCH/
    # DELETE) is treated as a write attempt and goes through the explicit
    # write-allowlist below.
    _SAFE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

    # Explicit write routes that PROXY_ADMIN_VIEW_ONLY must NEVER call. The
    # role-principle is "no writes, ever" — the management_routes list is the
    # authoritative source for which non-llm routes are writes; we just need
    # to filter out the read endpoints (info / list) that share the prefix.
    # A cleaner approach is to denylist by HTTP verb (POST/PUT/PATCH/DELETE);
    # this block stays as a backstop in case a write is implemented as GET.
    _ADMIN_VIEWER_BLOCKED_WRITE_ROUTES = frozenset(
        [
            "/user/new",
            "/management/v1/users/bulk",
            "/user/delete",
            "/management/v1/users/bulk_delete",
            "/user/bulk_update",
            "/team/new",
            "/management/v1/teams/{team_id}/members/bulk_delete",
            "/management/v1/teams/{team_id}/members/bulk_update",
            "/team/update",
            "/team/delete",
            "/model/new",
            "/model/update",
            "/model/delete",
            "/key/generate",
            "/key/delete",
            "/key/update",
            "/key/regenerate",
            "/key/service-account/generate",
            "/key/block",
            "/key/unblock",
            "/team/key/bulk_update",
            "/team/key/bulk_generate",
        ]
    )

    @staticmethod
    def _hide_change_decision(route: str) -> None:
        """A viewer learns nothing about a change it cannot decide or withdraw, not even that it exists."""
        if change_requests_enabled() and RouteChecks.check_route_access(route=route, allowed_routes=_CHANGE_DECISIONS):
            raise ProxyException(message="Not Found", type=ProxyErrorTypes.auth_error, param="change_request", code=404)

    @staticmethod
    def _check_proxy_admin_viewer_access(
        route: str,
        _user_role: str,
        request_data: Mapping[str, object],
        request: Request | None = None,
    ) -> None:
        """
        Check access for PROXY_ADMIN_VIEW_ONLY role.

        Admin Viewer follows a read-parity-with-Proxy-Admin rule: anything Proxy
        Admin can read/list/get, Admin Viewer can read/list/get. The only
        exclusions are cost-incurring inference routes (Playground, /chat/
        completions, etc.) and any state-mutating request.

        Implementation:
          1. LLM/inference routes → 403 (cost-incurring).
          2. Safe HTTP method (GET/HEAD/OPTIONS) → allow by default. This is
             the read-parity guarantee — every new GET endpoint added anywhere
             in the codebase is automatically readable by Admin Viewer
             without needing to remember to add it to an allowlist.
          3. Unsafe HTTP method (POST/PUT/PATCH/DELETE):
             - Allow `/user/update` only when restricted to user_email.
             - Allow `/user/password/change` (endpoint only writes the caller's own row).
             - Block all explicit writes in `_ADMIN_VIEWER_BLOCKED_WRITE_ROUTES`.
             - Otherwise allow only if the route is in admin_viewer_routes /
               global_spend_tracking_routes (legacy explicit-allow set).
             - Else 403.
        """
        if RouteChecks._serves_builtin_llm_api_route(route=route, request=request):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"user not allowed to access this OpenAI routes, role= {_user_role}",
            )

        # Check if this is a write operation on management routes
        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.management_routes.value):
            # For management routes, only allow read operations or specific allowed updates
            if route == "/user/update":
                # Check the Request params are valid for PROXY_ADMIN_VIEW_ONLY
                if request_data is not None and isinstance(request_data, dict):
                    _params_updated: Final = request_data.keys()
                    for param in _params_updated:
                        if param != "user_email":
                            raise HTTPException(
                                status_code=status.HTTP_403_FORBIDDEN,
                                detail=f"user not allowed to access this route, role= {_user_role}. Trying to access: {route} and updating invalid param: {param}. only user_email can be updated",
                            )
            elif RouteChecks.check_route_access(route=route, allowed_routes=_PROXY_ADMIN_VIEW_ONLY_BLOCKED_ROUTES) or (
                route.startswith("/key/") and route.endswith(_PROXY_ADMIN_VIEW_ONLY_BLOCKED_KEY_SUFFIXES)
            ):
                # Block write operations for PROXY_ADMIN_VIEW_ONLY
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"user not allowed to access this route, role= {_user_role}. Trying to access: {route}",
                )
            # Allow read operations on management routes (like /user/info, /team/info, /model/info)
        method: Final = request.method.upper() if request is not None else "GET"
        is_safe_method: Final = method in RouteChecks._SAFE_HTTP_METHODS

        # ── Safe HTTP method: default-allow ──────────────────────────────
        if is_safe_method:
            return

        RouteChecks._hide_change_decision(route)

        # ── Unsafe HTTP method: explicit checks ──────────────────────────
        # Allow `/user/update` for self-service email change.
        if route == "/user/update":
            if request_data is not None and isinstance(request_data, dict):
                for param in request_data:
                    if param != "user_email":
                        raise HTTPException(
                            status_code=status.HTTP_403_FORBIDDEN,
                            detail=(
                                f"user not allowed to access this route, role= {_user_role}. "
                                f"Trying to access: {route} and updating invalid param: {param}. "
                                "only user_email can be updated"
                            ),
                        )
            return

        # Self-service password change; the endpoint only writes the caller's own row.
        if route == "/user/password/change":
            return

        # Self-service logout; the endpoint only revokes the caller's own session key.
        if route == "/session/logout":
            return

        if RouteChecks.is_self_scoped_credential_route(route=route, request=request):
            return

        # Hard-block known write routes regardless of HTTP method (defensive
        # — these are POSTs in practice, but pinning them here protects
        # against future GET-shaped writes).
        if RouteChecks.check_route_access(
            route=route, allowed_routes=RouteChecks._ADMIN_VIEWER_BLOCKED_WRITE_ROUTES
        ) or (route.startswith("/key/") and route.endswith("/regenerate")):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"user not allowed to access this route, role= {_user_role}. Trying to access: {route}",
            )

        # Legacy explicit-allow sets (kept for routes that are POST but
        # semantically read-only, e.g. /spend/calculate). Both admin_viewer_routes
        # and global_spend_tracking_routes are reads/listings.
        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.admin_viewer_routes.value):
            return
        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.global_spend_tracking_routes.value):
            return

        # NOTE: We intentionally do NOT fall back to allowing all
        # `management_routes`. That set is a mix of reads (info/list — handled
        # via the safe-method branch above) and writes (`/team/block`,
        # `/team/permissions_update`, `/jwt/key/mapping/{new,update,delete}`,
        # `/key/bulk_update`, `/key/{id}/reset_spend`). A blanket allow would
        # let Admin Viewer POST these write endpoints — violating the
        # "no writes, ever" rule. Default-deny instead.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"user not allowed to access this route, role= {_user_role}. Trying to access: {route}",
        )
