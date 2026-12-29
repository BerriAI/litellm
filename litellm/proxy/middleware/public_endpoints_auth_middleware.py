"""
Public Endpoints & API Docs Auth Middleware - Pure ASGI implementation.

Provides optional authentication, admin-only restriction, or complete disabling
for ``/public/*``, ``/routes``, and the API documentation / OpenAPI schema
surfaces (Scalar, Swagger UI, ``/openapi.json``), while keeping health probes
and Admin UI login flows untouched.

Configure via ``general_settings`` in ``proxy_config.yaml`` (or env vars):

```yaml
general_settings:
  public_endpoints_access: authenticated   # anyone | authenticated | admin_only | disabled
  api_docs_access: admin_only              # optional override; inherits public_endpoints_access
```
"""

from __future__ import annotations

import hmac
import json
import os
from collections.abc import Callable, Mapping, MutableMapping
from enum import Enum
from typing import Final

import jwt
from fastapi import Request
from starlette.routing import get_route_path
from starlette.types import ASGIApp, Receive, Scope, Send

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import LitellmUserRoles, SpecialHeaders, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.utils import get_docs_url, get_openapi_url, get_swagger_url

_AUTHORIZATION_HEADER: Final = SpecialHeaders.openai_authorization.value
_PUBLIC_PREFIX: Final = "/public"
_ROUTES_PATH: Final = "/routes"
_SCALAR_PREFIX: Final = "/scalar"
_SWAGGER_PREFIX: Final = "/swagger"
_REDOC_PATH: Final = "/redoc"
_AUTH_PROBE_ROUTE: Final = "/v1/models"

_ENV_PUBLIC_ENDPOINTS_ACCESS: Final = "LITELLM_PUBLIC_ENDPOINTS_ACCESS"
_ENV_API_DOCS_ACCESS: Final = "LITELLM_API_DOCS_ACCESS"

_ADMIN_ROLE_VALUES: Final[frozenset[str]] = frozenset(
    {
        LitellmUserRoles.PROXY_ADMIN.value,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    }
)


class PublicAccessPolicy(str, Enum):
    ANYONE = "anyone"
    AUTHENTICATED = "authenticated"
    ADMIN_ONLY = "admin_only"
    DISABLED = "disabled"


_POLICY_ALIASES: Final[Mapping[str, PublicAccessPolicy]] = {
    "anyone": PublicAccessPolicy.ANYONE,
    "public": PublicAccessPolicy.ANYONE,
    "authenticated": PublicAccessPolicy.AUTHENTICATED,
    "auth": PublicAccessPolicy.AUTHENTICATED,
    "admin_only": PublicAccessPolicy.ADMIN_ONLY,
    "admin": PublicAccessPolicy.ADMIN_ONLY,
    "admins_only": PublicAccessPolicy.ADMIN_ONLY,
    "disabled": PublicAccessPolicy.DISABLED,
    "nobody": PublicAccessPolicy.DISABLED,
    "none": PublicAccessPolicy.DISABLED,
}


def _normalize_path(path: str) -> str:
    if not path or path == "/":
        return "/"
    return path.rstrip("/") or "/"


def _parse_policy(raw: object, *, setting_name: str) -> PublicAccessPolicy | None:
    if raw is None:
        return None
    if isinstance(raw, PublicAccessPolicy):
        return raw
    if isinstance(raw, str):
        normalized: Final = raw.strip().lower()
        if not normalized:
            return None
        parsed: Final = _POLICY_ALIASES.get(normalized)
        if parsed is not None:
            return parsed
    # Fail closed on misconfiguration so a typo never accidentally exposes routes.
    verbose_proxy_logger.warning(
        "Unrecognized %s=%r; failing closed with 'disabled'. Expected one of: anyone, authenticated, admin_only, disabled.",
        setting_name,
        raw,
    )
    return PublicAccessPolicy.DISABLED


def _default_general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import current_general_settings

    settings: Final = current_general_settings()
    return settings if isinstance(settings, Mapping) else {}


def _default_master_key() -> str | None:
    from litellm.proxy.proxy_server import master_key

    return master_key if isinstance(master_key, str) and master_key else None


def resolve_public_access_policies(
    general_settings: Mapping[str, object] | None = None,
) -> tuple[PublicAccessPolicy, PublicAccessPolicy]:
    """Return ``(public_endpoints_policy, api_docs_policy)``.

    ``api_docs_access`` inherits ``public_endpoints_access`` when unset.
    Both default to ``PublicAccessPolicy.ANYONE`` for backwards compatibility.
    """
    settings: Final = general_settings if general_settings is not None else _default_general_settings()

    raw_public: Final = settings.get("public_endpoints_access") or os.getenv(_ENV_PUBLIC_ENDPOINTS_ACCESS)
    public_policy: Final = (
        _parse_policy(raw_public, setting_name="public_endpoints_access") or PublicAccessPolicy.ANYONE
    )

    raw_docs: Final = settings.get("api_docs_access") or os.getenv(_ENV_API_DOCS_ACCESS)
    docs_policy: Final = _parse_policy(raw_docs, setting_name="api_docs_access") or public_policy

    return public_policy, docs_policy


def _classify_route(route_path: str) -> str | None:
    """Return ``"docs"``, ``"public"``, or ``None`` if the path is not governed."""
    normalized: Final = _normalize_path(route_path)

    if normalized == _ROUTES_PATH or normalized == _PUBLIC_PREFIX or normalized.startswith(_PUBLIC_PREFIX + "/"):
        return "public"

    docs_url: Final = get_docs_url()
    swagger_url: Final = get_swagger_url()
    openapi_url: Final = get_openapi_url()

    if docs_url is not None and normalized == _normalize_path(docs_url):
        return "docs"
    if openapi_url is not None and normalized == _normalize_path(openapi_url):
        return "docs"
    if swagger_url is not None:
        norm_swagger: Final = _normalize_path(swagger_url)
        if normalized == norm_swagger or normalized.startswith(norm_swagger + "/"):
            return "docs"
    if normalized == _SCALAR_PREFIX or normalized.startswith(_SCALAR_PREFIX + "/"):
        return "docs"
    if normalized == _SWAGGER_PREFIX or normalized.startswith(_SWAGGER_PREFIX + "/"):
        return "docs"
    if normalized == _REDOC_PATH:
        return "docs"

    return None


def _extract_raw_api_key(request: Request) -> str | None:
    auth_header: Final = request.headers.get(_AUTHORIZATION_HEADER)
    if auth_header:
        stripped = auth_header.strip()
        if stripped.lower().startswith("bearer "):
            stripped = stripped[7:].strip()
        if stripped:
            return stripped

    for header in (
        SpecialHeaders.custom_litellm_api_key.value,
        SpecialHeaders.azure_authorization.value,
        SpecialHeaders.anthropic_authorization.value,
        SpecialHeaders.google_ai_studio_authorization.value,
        SpecialHeaders.azure_apim_authorization.value,
    ):
        val = request.headers.get(header)
        if val and val.strip():
            return val.strip()

    return None


def _is_admin_role(role: object) -> bool:
    if isinstance(role, LitellmUserRoles):
        return role.value in _ADMIN_ROLE_VALUES
    if isinstance(role, str):
        return role in _ADMIN_ROLE_VALUES
    return False


async def _authenticate_ui_cookie(
    request: Request,
    master_key: str | None,
) -> tuple[bool, bool]:
    """Validate the Admin UI ``token`` session cookie.

    Returns ``(is_authenticated, is_admin)``.
    """
    if not master_key:
        return False, False
    token: Final = request.cookies.get("token")
    if not token:
        return False, False
    try:
        payload: Final = jwt.decode(
            token,
            master_key,
            algorithms=["HS256"],
            options={"require": ["exp"]},
        )
    except jwt.InvalidTokenError:
        return False, False

    if payload.get("type") == "byok_session":
        return False, False
    if payload.get("login_method") not in ("sso", "username_password"):
        return False, False
    user_id: Final = payload.get("user_id")
    if not isinstance(user_id, str) or not user_id:
        return False, False

    session_key: Final = payload.get("key")
    from litellm.proxy.mcp_server.byok_oauth_endpoints import _session_key_is_live

    if not await _session_key_is_live(session_key if isinstance(session_key, str) and session_key else None, request):
        return False, False

    return True, _is_admin_role(payload.get("user_role"))


async def _send_json_error(
    send: Send,
    status_code: int,
    detail: str,
    *,
    www_authenticate: bool = False,
) -> None:
    body: Final = json.dumps({"detail": detail}).encode("utf-8")
    headers: list[list[bytes]] = [
        [b"content-type", b"application/json"],
        [b"content-length", str(len(body)).encode("ascii")],
    ]
    if www_authenticate:
        headers.append([b"www-authenticate", b"Bearer"])
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": headers,
        }
    )
    await send(
        {
            "type": "http.response.body",
            "body": body,
        }
    )


class PublicEndpointsAuthMiddleware:
    """ASGI middleware enforcing optional auth/RBAC on ``/public/*``, ``/routes``, and API docs."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        general_settings_getter: Callable[[], Mapping[str, object]] | None = None,
        master_key_getter: Callable[[], str | None] | None = None,
    ) -> None:
        self.app = app
        self._general_settings_getter = general_settings_getter or _default_general_settings
        self._master_key_getter = master_key_getter or _default_master_key

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Allow CORS preflight requests through so Admin UI / browser clients work.
        if str(scope.get("method", "")).upper() == "OPTIONS":
            await self.app(scope, receive, send)
            return

        surface: Final = _classify_route(get_route_path(scope))
        if surface is None:
            await self.app(scope, receive, send)
            return

        public_policy, docs_policy = resolve_public_access_policies(self._general_settings_getter())
        policy: Final = docs_policy if surface == "docs" else public_policy

        if policy == PublicAccessPolicy.ANYONE:
            await self.app(scope, receive, send)
            return

        if policy == PublicAccessPolicy.DISABLED:
            await _send_json_error(send, 404, "Not Found")
            return

        buffered_messages: Final[list[MutableMapping[str, object]]] = []

        async def receive_for_auth() -> MutableMapping[str, object]:
            message: Final = await receive()
            buffered_messages.append(message)
            return message

        request: Final = Request(scope, receive_for_auth)
        master_key: Final = self._master_key_getter()

        is_authenticated = False
        is_admin = False

        raw_api_key: Final = _extract_raw_api_key(request)
        if raw_api_key is not None:
            if master_key and hmac.compare_digest(raw_api_key, master_key):
                is_authenticated = True
                is_admin = True
            else:
                # Use a non-public probe path so gateway-auth-core does not
                # exempt the request via LiteLLMRoutes.public_routes.
                auth_scope: Final = dict(scope)
                auth_scope["path"] = _AUTH_PROBE_ROUTE
                auth_scope["raw_path"] = _AUTH_PROBE_ROUTE.encode("ascii")
                auth_scope["method"] = "GET"
                auth_request: Final = Request(auth_scope, receive_for_auth)
                try:
                    valid_token: Final = await user_api_key_auth(
                        request=auth_request,
                        api_key=request.headers.get(_AUTHORIZATION_HEADER) or "",
                        azure_api_key_header=request.headers.get(SpecialHeaders.azure_authorization.value) or "",
                        anthropic_api_key_header=request.headers.get(SpecialHeaders.anthropic_authorization.value),
                        google_ai_studio_api_key_header=request.headers.get(
                            SpecialHeaders.google_ai_studio_authorization.value
                        ),
                        azure_apim_header=request.headers.get(SpecialHeaders.azure_apim_authorization.value) or "",
                        custom_litellm_key_header=request.headers.get(SpecialHeaders.custom_litellm_api_key.value),
                    )
                    if isinstance(valid_token, UserAPIKeyAuth) and (
                        valid_token.api_key or valid_token.user_id or valid_token.user_role
                    ):
                        is_authenticated = True
                        is_admin = _is_admin_role(valid_token.user_role)
                except Exception:  # noqa: BLE001
                    is_authenticated = False
                    is_admin = False
        else:
            is_authenticated, is_admin = await _authenticate_ui_cookie(request, master_key)

        if not is_authenticated:
            await _send_json_error(
                send,
                401,
                "Authentication required to access this endpoint.",
                www_authenticate=True,
            )
            return

        if policy == PublicAccessPolicy.ADMIN_ONLY and not is_admin:
            await _send_json_error(
                send,
                403,
                "Admin access required to access this endpoint.",
            )
            return

        replay_idx = 0

        async def receive_replay() -> MutableMapping[str, object]:
            nonlocal replay_idx
            if replay_idx < len(buffered_messages):
                msg: Final = buffered_messages[replay_idx]
                replay_idx += 1
                return msg
            return await receive()

        await self.app(scope, receive_replay, send)
