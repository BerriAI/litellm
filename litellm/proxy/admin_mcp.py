import os
import re
import secrets
from collections import Counter
from collections.abc import AsyncGenerator, Iterator, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final
from urllib.parse import quote, unquote, urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.routing import APIRoute
from pydantic import JsonValue, TypeAdapter
from starlette.datastructures import Headers
from starlette.routing import Mount
from starlette.types import ASGIApp, Receive, Scope, Send

from litellm.constants import STANDARD_CUSTOMER_ID_HEADERS
from litellm.models.user import LiteLLM_UserTable
from litellm.proxy._lazy_features import LAZY_FEATURES, load_lazy_features
from litellm.proxy._types import (
    AdminMCPPermissions,
    LiteLLMRoutes,
    LitellmUserRoles,
    ProxyException,
    SpecialHeaders,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.management.roles.authorize import WITHOUT_ROLES_SCOPE_KEY
from litellm.proxy.middleware.admission_control_middleware import ADMISSION_LEASE_SCOPE_KEY
from litellm.proxy.route_metadata import RouteCategory, category_of

if TYPE_CHECKING:
    from litellm_admin_mcp.catalog import Operation  # pyright: ignore[reportMissingTypeStubs]  # optional connector
    from litellm_admin_mcp.gateway import (  # pyright: ignore[reportMissingTypeStubs]  # optional connector
        Authorization,
        Gateway,
    )
    from mcp.types import Tool


_REQUEST_HEADERS: Final = frozenset(
    {
        b"authorization",
        b"litellm-changed-by",
        b"cookie",
        b"content-length",
        b"content-type",
        b"transfer-encoding",
        b"connection",
        b"accept",
        b"accept-encoding",
        b"mcp-protocol-version",
        b"mcp-session-id",
    }
)
_CREDENTIAL_HEADERS: Final = frozenset(
    name.encode("ascii") for name in SpecialHeaders.litellm_credential_header_names()
)
_RESERVED_KEY_HEADERS: Final = (
    frozenset(
        {
            "host",
            "origin",
            "user-agent",
            "forwarded",
            "te",
            "trailer",
            "upgrade",
            "x-litellm-user-id",
            "x-litellm-team-id",
            "x-litellm-trace-id",
            "traceparent",
            "tracestate",
        }
    )
    | frozenset(STANDARD_CUSTOMER_ID_HEADERS)
    | frozenset(name.decode("ascii") for name in _REQUEST_HEADERS - {b"authorization"})
)
_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_SETTINGS: Final = TypeAdapter(Mapping[str, object])
_IDENTITY_MAPPINGS: Final[TypeAdapter[tuple[dict[str, object], ...] | dict[str, object] | None]] = TypeAdapter(
    tuple[dict[str, object], ...] | dict[str, object] | None
)
_OAUTH_MAPPINGS: Final = TypeAdapter(dict[str, str])
_ROUTE_GRANTS: Final = TypeAdapter(tuple[str, ...])
_ADMIN_FEATURES: Final = frozenset(
    feature.name for feature in LAZY_FEATURES if feature.route_category == RouteCategory.MANAGEMENT
)


def _admin_route_allowed(auth: UserAPIKeyAuth, request: Request, method: str, path: str) -> bool:
    target: Final = Request({**request.scope, "method": method, "path": path, "raw_path": path.encode()})
    try:
        RouteChecks.should_call_route(route=path, valid_token=auth, request=target)
    except HTTPException:
        return False
    return True


def _scope_app(scope: Mapping[str, object]) -> object:
    return scope["app"]


def _admin_routes(app: object) -> Iterator[tuple[tuple[str, str], APIRoute]]:
    if not isinstance(app, FastAPI):
        return
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        for method in route.methods:
            yield (method, route.path_format), route


def _admin_grant_paths(route: APIRoute, grant: str) -> Iterator[str]:
    if route.path_regex.fullmatch(grant) is not None:
        yield grant
    prefix: Final = grant[:-1] if grant.endswith("*") else grant + "/"
    representative: Final = re.sub(r"\{[^}]+\}", "_", route.path_format)
    # A matching suffix supplies the rest of a concrete route for prefix grants,
    # including grants ending inside a static segment or a path parameter.
    for candidate in (prefix + representative[offset:] for offset in range(len(representative) + 1)):
        if route.path_regex.fullmatch(candidate) is not None:
            yield candidate


def _admin_grant_allowed(auth: UserAPIKeyAuth, request: Request, method: str, route: APIRoute, grant: str) -> bool:
    return any(_admin_route_allowed(auth, request, method, path) for path in _admin_grant_paths(route, grant))


def _admin_tool_visible(auth: UserAPIKeyAuth, request: Request, method: str, route: APIRoute) -> bool:
    try:
        RouteChecks.check_route_enabled(route.path)
    except HTTPException:
        return False
    if _admin_route_allowed(auth, request, method, route.path):
        return True
    grants: Final = _ROUTE_GRANTS.validate_python(getattr(auth, "allowed_routes", None) or ())
    return bool(route.param_convertors) and any(
        _admin_grant_allowed(auth, request, method, route, grant) for grant in grants if grant.startswith("/")
    )


def _role_can_use_tool(auth: UserAPIKeyAuth, request: Request, method: str, route: APIRoute, org_admin: bool) -> bool:
    if auth.user_role == LitellmUserRoles.PROXY_ADMIN or _ROUTE_GRANTS.validate_python(
        getattr(auth, "allowed_routes", None) or ()
    ):
        return True
    target: Final = Request({**request.scope, "method": method, "path": route.path, "query_string": b""})
    try:
        RouteChecks.custom_admin_only_route_check(route.path)
        if org_admin and RouteChecks.check_route_access(route.path, LiteLLMRoutes.org_admin_allowed_routes.value):
            return True  # Organization membership depends on the selected organization.
        RouteChecks.non_proxy_admin_allowed_routes_check(None, auth.user_role, route.path, target, auth, {})
    except (HTTPException, ProxyException):
        return False
    return True


def _operations(routes: Mapping[tuple[str, str], APIRoute]) -> Mapping[str, "Operation"]:
    try:
        from litellm_admin_mcp.catalog import (  # pyright: ignore[reportMissingTypeStubs]  # optional connector
            BY_NAME,
            Operation,
        )
    except ImportError as exc:
        raise HTTPException(
            status_code=503, detail="Admin MCP permissions require the admin-mcp dependency group"
        ) from exc

    existing: Final = frozenset((item.method, item.path) for item in BY_NAME.values())

    def tool_name(method: str, path: str, route: APIRoute) -> str:
        stem: Final = re.sub(r"[^a-z0-9]+", "_", (method + path).lower()).strip("_")
        return route.name if path.startswith(("/fallback", "/router/")) or len(stem) > 56 else stem

    def extra() -> Iterator["Operation"]:
        for (method, path), route in routes.items():
            if (
                (method, path) in existing
                or not route.include_in_schema
                or method not in {"GET", "POST", "PUT", "PATCH", "DELETE"}
            ):
                continue
            if category_of(route) != RouteCategory.MANAGEMENT and (method, path) != ("PATCH", "/router/settings"):
                continue
            if path.startswith("/public/"):
                continue
            if (name := tool_name(method, path, route)) not in BY_NAME:
                yield Operation(
                    name,
                    method,
                    path,
                    route.unique_id,
                    route.summary or route.name.replace("_", " "),
                    False if path in ("/cache/ping", "/health/readiness") else None,
                )

    generated: Final = tuple(extra())
    counts: Final = Counter(op.name for op in generated)
    return MappingProxyType({**BY_NAME, **{op.name: op for op in generated if counts[op.name] == 1}})


async def get_admin_mcp_permissions(
    auth: UserAPIKeyAuth,
    request: Request,
    tool: str | None = None,
    path: str | None = None,
    *,
    scoped: bool = False,
    org_admin: bool = False,
) -> AdminMCPPermissions:
    app: Final = _scope_app(request.scope)
    if isinstance(app, FastAPI):
        await load_lazy_features(app, _ADMIN_FEATURES)
    routes: Final = dict(_admin_routes(app))
    operations: Final = _operations(routes)
    allowed: Final = tuple(
        operation.name
        for operation in operations.values()
        if (route := routes.get((operation.method, operation.path))) is not None
        and _admin_tool_visible(auth, request, operation.method, route)
        and (not scoped or _role_can_use_tool(auth, request, operation.method, route, org_admin))
    )
    if tool is None:
        return AdminMCPPermissions(tools=allowed)
    requested: Final = operations.get(tool)
    if requested is None or tool not in allowed:
        return AdminMCPPermissions(tools=allowed, action_allowed=False)
    if path is None:
        return AdminMCPPermissions(tools=allowed, action_allowed=True)
    registered: Final = routes[(requested.method, requested.path)]
    decoded_path: Final = unquote(path)
    matched: Final = next(
        (
            candidate
            for (verb, _), candidate in routes.items()
            if verb == requested.method and candidate.path_regex.fullmatch(decoded_path)
        ),
        None,
    )
    action_allowed: Final = matched is registered and _admin_route_allowed(
        auth, request, requested.method, decoded_path
    )
    return AdminMCPPermissions(tools=allowed, action_allowed=action_allowed)


def _gateway_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import general_settings

    return _SETTINGS.validate_python(general_settings)


def _configured_key_header() -> bytes | None:
    settings: Final = _gateway_settings()
    name: Final = settings.get("litellm_key_header_name")
    if name is not None and (not isinstance(name, str) or re.fullmatch(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+", name) is None):
        raise ValueError("Hosted admin MCP requires a valid litellm_key_header_name")
    raw_mappings: Final = _IDENTITY_MAPPINGS.validate_python(settings.get("user_header_mappings"))
    mappings: Final = (raw_mappings,) if isinstance(raw_mappings, dict) else raw_mappings or ()
    mapped_names: Final = tuple(mapping.get("header_name") for mapping in mappings)
    oauth_names: Final = (
        tuple(_OAUTH_MAPPINGS.validate_python(settings.get("oauth2_config_mappings") or {}).values())
        if settings.get("enable_oauth2_proxy_auth") is True
        else ()
    )
    policy_names: Final = (
        settings.get("user_header_name"),
        settings.get("mcp_client_id_header"),
        *mapped_names,
        *oauth_names,
    )
    policy_headers: Final = frozenset(value.lower() for value in policy_names if isinstance(value, str))
    overwritten_headers: Final = frozenset(value.decode("ascii") for value in _REQUEST_HEADERS | _CREDENTIAL_HEADERS)
    if policy_headers & overwritten_headers:
        raise ValueError("Hosted admin MCP cannot overwrite configured identity headers")
    if name is None:
        return None
    normalized: Final = name.lower()
    if normalized in _RESERVED_KEY_HEADERS | policy_headers or normalized.startswith("x-forwarded-"):
        raise ValueError("Hosted admin MCP litellm_key_header_name cannot replace a transport, audit, or policy header")
    return normalized.encode("ascii")


def _require_enterprise_license() -> None:
    from litellm.proxy.utils import require_enterprise_license

    require_enterprise_license("Hosted admin MCP")


async def _authorize_hosted_caller(
    request: Request, credential: str, tool: str | None, path: str | None
) -> "Authorization":
    from litellm_admin_mcp.gateway import (  # pyright: ignore[reportMissingTypeStubs]  # optional connector
        AdminError,
        Authorization,
    )

    from litellm.proxy._types import hash_token
    from litellm.proxy.auth import jwt as proxy_jwt
    from litellm.proxy.auth.auth_checks import get_user_role
    from litellm.proxy.auth.user_api_key_auth import (
        _resolve_request_principal,  # pyright: ignore[reportPrivateUsage]  # reuse the gateway principal projection
    )
    from litellm.proxy.mcp_server.bridge_token_flow import resolve_mcp_request_auth
    from litellm.proxy.proxy_server import prisma_client

    try:
        resolved: Final = await resolve_mcp_request_auth(request, report_outages=True)
        if resolved is None:
            raise AdminError("Gateway could not validate the bearer credential.", 401)
        identity: Final = (
            UserAPIKeyAuth(
                user_id=resolved.user_id,
                agent_id=resolved.agent_id,
                token=hash_token(credential),
                user_role=LitellmUserRoles.PROXY_ADMIN
                if resolved.is_proxy_admin
                else (
                    LitellmUserRoles(resolved.user_object.user_role)
                    if resolved.user_object and resolved.user_object.user_role
                    else LitellmUserRoles.INTERNAL_USER
                ),
            )
            if isinstance(resolved, proxy_jwt.JwtIdentity)
            else resolved
        )
        principal: Final = _resolve_request_principal(request, identity)
        if not principal.subject:
            raise AdminError("Hosted MCP requires an authenticated identity.", 401)
        row: Final = (
            await prisma_client.get_data(user_id=identity.user_id)
            if identity.user_id and prisma_client is not None
            else None
        )
        stored: Final = LiteLLM_UserTable.model_validate(row.model_dump()) if row is not None else None
        if stored and _SETTINGS.validate_python(getattr(stored, "metadata", None) or {}).get("scim_active") is False:
            raise AdminError("Gateway user is blocked.", 403)
        auth: Final = (
            identity.model_copy(update={"user_role": get_user_role(stored)})
            if identity.user_role is None and stored is not None
            else identity
        )
        is_org_admin: Final = bool(
            stored
            and any(
                membership.user_role == LitellmUserRoles.ORG_ADMIN
                for membership in stored.organization_memberships or ()
            )
        )
        permissions: Final = await get_admin_mcp_permissions(
            auth, request, tool, path, scoped=tool is None, org_admin=is_org_admin
        )
        if tool is not None and permissions.action_allowed is not True:
            raise AdminError("This credential cannot access this operation.", 403)
        return Authorization(
            principal=f"{principal.principal_type.value}:{principal.subject}",
            tools=frozenset(permissions.tools),
            allow_snapshots=bool(stored and stored.user_role == "proxy_admin" and auth.user_role == "proxy_admin"),
            changed_by=None,
        )
    except AdminError:
        raise
    except Exception as exc:  # noqa: BLE001  # the connector must not expose exceptions from auth backends
        status: Final = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        code: Final = {"401": 401, "403": 403}.get(str(status), 503)
        raise AdminError("Gateway could not authorize this request.", code) from None


class _CallerContext:
    def __init__(self, app: ASGIApp, caller: ContextVar[Request]) -> None:
        self.app = app
        self.caller = caller

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        _require_enterprise_license()
        token: Final = self.caller.set(Request(scope))
        try:
            await self.app(scope, receive, send)
        finally:
            self.caller.reset(token)


def _management_gateway(app: FastAPI, allowed: frozenset[str], transport: ASGIApp) -> type["Gateway"]:
    import httpx2
    from fastmcp import FastMCP
    from fastmcp.server.providers.openapi import MCPType, RouteMap
    from litellm_admin_mcp.catalog import BY_NAME  # pyright: ignore[reportMissingTypeStubs]  # optional connector
    from litellm_admin_mcp.gateway import (  # pyright: ignore[reportMissingTypeStubs]  # optional connector
        AdminError,
        Gateway,
        catalog_tool,  # pyright: ignore[reportUnknownVariableType]  # connector accepts arbitrary JSON schemas
        safe_result,
    )

    class ManagementGateway(Gateway):
        _legacy: Mapping[str, "Tool"] | None = None

        async def _load_tools(
            self, credential: str
        ) -> dict[str, "Tool"]:  # mutable-ok: matches the connector's tool cache
            legacy: Final = await super()._load_tools(credential)
            async with self._schema_lock:
                if self._legacy is not legacy:
                    operations: Final = _operations(dict(_admin_routes(app)))
                    selected: Final = {
                        item.operation_id: item
                        for item in operations.values()
                        if item.name not in BY_NAME and self._enabled(item) and (not allowed or item.name in allowed)
                    }
                    names: Final = {key: item.name for key, item in selected.items()}
                    # from_openapi accepts the authenticated ASGI client that from_fastapi would replace.
                    provider: Final = FastMCP.from_openapi(
                        app.openapi(),
                        client=self.api,
                        mcp_names=names,
                        forward_client_headers=False,
                        route_maps=[RouteMap(mcp_type=MCPType.EXCLUDE)],
                        route_map_fn=lambda route, _: (
                            MCPType.TOOL
                            if route.operation_id
                            and (item := selected.get(route.operation_id))
                            and (item.method, item.path) == (route.method, route.path)
                            else MCPType.EXCLUDE
                        ),
                        allow_path_slashes=True,
                        validate_output=False,
                    )
                    self.generated = {
                        tool.name: tool
                        for tool in await provider.list_tools()
                        if tool.name in operations and tool.name not in BY_NAME
                    }
                    self.combined = {
                        **{key: tool for key, tool in legacy.items() if not allowed or key in allowed},
                        **{key: catalog_tool(operations[key], tool.parameters) for key, tool in self.generated.items()},
                    }
                    self._legacy = legacy
                return self.combined

        async def __aenter__(self) -> "ManagementGateway":
            self.invocation = ContextVar[tuple[str, str, str]]("management_call")
            self.resource = ContextVar[str]("management_resource")

            async def authorized(scope: Scope, receive: Receive, send: Send) -> None:
                name, credential, principal = self.invocation.get()
                path: Final = quote(Request(scope).url.path, safe="/")
                auth: Final = await self._verify(credential, principal, tool=name, path=path)
                self.resource.set(path)
                headers: Final = Headers(scope=scope)
                forwarded: Final = [
                    (key, val) for key, val in headers.raw if key in (b"content-type", b"content-length")
                ]
                audit: Final = [(b"litellm-changed-by", auth.changed_by.encode())] if auth.changed_by else []
                identity: Final = [(b"authorization", f"Bearer {credential}".encode("ascii"))]
                await transport({**scope, "headers": forwarded + identity + audit}, receive, send)

            self.api = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=authorized), base_url="http://localhost")
            return self

        async def __aexit__(self, *args: object) -> None:
            await self.api.aclose()
            await super().__aexit__(*args)  # pyright: ignore[reportUnknownMemberType]  # untyped connector lifespan

        async def _execute(
            self, name: str, arguments: Mapping[str, JsonValue], credential: str, principal: str, view: str
        ) -> object:
            if name in BY_NAME:
                return await super()._execute(name, arguments, credential, principal, view)  # pyright: ignore[reportUnknownMemberType]  # untyped connector dispatch
            token: Final = self.invocation.set((name, credential, principal))
            try:
                result: Final = await self.generated[name].run(dict(arguments))
                path: Final = self.resource.get()
                auth: Final = await self._verify(credential, principal, tool=name, path=path)
                content: Final = (
                    result.structured_content
                    if result.structured_content is not None
                    else [block.model_dump(mode="json") for block in result.content]
                )
                value: Final = _JSON.validate_python(safe_result(content, credential, mcp=True))
                return _JSON.validate_python(
                    self._view(name, value, credential, principal, view if auth.allow_snapshots else "full", path=path)
                )
            except AdminError:
                raise
            except Exception as exc:  # noqa: BLE001  # FastMCP errors can include upstream credentials and response bodies
                raise AdminError("Management call failed. Check gateway state before retrying a write.", 502) from exc
            finally:
                self.invocation.reset(token)

    return ManagementGateway


@asynccontextmanager
async def admin_mcp_lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    enabled: Final = os.environ.get("LITELLM_ENABLE_ADMIN_MCP", "false").strip().lower()
    if enabled in ("false", "0", "off", "no", ""):
        yield
        return
    if enabled not in ("true", "1", "on", "yes"):
        raise ValueError("LITELLM_ENABLE_ADMIN_MCP must be true or false")
    _require_enterprise_license()
    _configured_key_header()

    try:
        import httpx2
        from litellm_admin_mcp.config import (  # pyright: ignore[reportMissingTypeStubs]  # upstream has no py.typed marker
            Config,
            env_bool,
        )
        from litellm_admin_mcp.gateway import (  # pyright: ignore[reportMissingTypeStubs]  # optional connector
            AdminError,
        )
        from litellm_admin_mcp.server import (  # pyright: ignore[reportMissingTypeStubs]  # upstream has no py.typed marker
            create_http_app,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Admin MCP requires Python 3.12+ and the admin-mcp dependency group. "
            "Use a LiteLLM image that bundles it, or run uv sync --extra proxy --group admin-mcp."
        ) from exc

    configured_url: Final = os.environ.get("LITELLM_MCP_PUBLIC_URL") or os.environ.get("PROXY_BASE_URL", "")
    public_url: Final = urlsplit(configured_url)
    allowed: Final = frozenset(
        name.strip() for name in os.environ.get("LITELLM_ADMIN_TOOLS", "").split(",") if name.strip()
    )
    config: Final = Config(
        base_url="http://localhost",
        public_url=f"{public_url.scheme}://{public_url.netloc}" if public_url.netloc else configured_url,
        read_only=env_bool("LITELLM_ADMIN_READ_ONLY"),
        response_view=os.environ.get("LITELLM_ADMIN_RESPONSE_VIEW", "full").strip(),
        schema_mode=os.environ.get("LITELLM_ADMIN_SCHEMA_MODE", "full").strip(),
    )
    caller: Final[ContextVar[Request]] = ContextVar("admin_mcp_caller")

    async def management_api(scope: Scope, receive: Receive, send: Send) -> None:
        request: Final = caller.get()
        configured_header: Final = _configured_key_header()
        excluded: Final = (
            _REQUEST_HEADERS
            | _CREDENTIAL_HEADERS
            | (frozenset({configured_header}) if configured_header is not None else frozenset())
        )
        caller_headers: Final = tuple(pair for pair in request.headers.raw if pair[0].lower() not in excluded)
        generated_headers: Final = Headers(scope=scope)
        api_headers: Final = tuple(pair for pair in generated_headers.raw if pair[0] in _REQUEST_HEADERS)
        configured_auth: Final = (
            ((configured_header, generated_headers["authorization"].encode("ascii")),)
            if configured_header is not None and configured_header != b"authorization"
            else ()
        )
        headers: Final = list(caller_headers + api_headers + configured_auth)
        gateway_scope: Final[Scope] = {
            **scope,
            "client": request.client,
            "scheme": request.url.scheme,
            "headers": headers,
            ADMISSION_LEASE_SCOPE_KEY: request.scope.get(ADMISSION_LEASE_SCOPE_KEY),
            WITHOUT_ROLES_SCOPE_KEY: True,
        }
        await app(gateway_scope, receive, send)

    def identity_request(credential: str) -> Request:
        incoming: Final = caller.get()
        return Request(
            {
                **incoming.scope,
                "app": app,
                "headers": [(b"authorization", f"Bearer {credential}".encode("ascii"))],
                "state": {},
            }
        )

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=management_api)) as client:
        from litellm.proxy import proxy_server
        from litellm.proxy.auth.user_api_key_auth import is_no_auth_dev_mode
        from litellm.proxy.mcp_server.bridge_token_flow import custom_auth_configured

        async def hosted_authorizer(credential: str, tool: str | None, path: str | None) -> "Authorization":
            settings: Final = _gateway_settings()
            master: Final = proxy_server.master_key
            if master and secrets.compare_digest(master.encode(), credential.encode()):
                return await gateway.authorize_admin(credential, tool=tool, path=path)
            if (
                is_no_auth_dev_mode(proxy_server.master_key, settings)
                or custom_auth_configured()
                or any(settings.get(key) for key in ("enable_oauth2_auth", "enable_oauth2_proxy_auth"))
            ):
                return await gateway.authorize_admin(credential, tool=tool, path=path)
            authorization: Final = await _authorize_hosted_caller(identity_request(credential), credential, tool, path)
            if authorization.allow_snapshots:
                try:
                    return await gateway.authorize_admin(credential, tool=tool, path=path)
                except AdminError as exc:
                    if exc.status not in (401, 403, 404):
                        raise
                return replace(authorization, allow_snapshots=False)
            return authorization

        gateway: Final = _management_gateway(app, allowed, management_api)(config, client, authorizer=hosted_authorizer)
        admin_app: Final = create_http_app(gateway)
        route: Final = Mount("/admin", app=_CallerContext(admin_app, caller), name="admin_mcp")
        async with admin_app.router.lifespan_context(admin_app):
            app.router.routes.insert(0, route)
            try:
                yield
            finally:
                app.router.routes[:] = [existing for existing in app.router.routes if existing is not route]
